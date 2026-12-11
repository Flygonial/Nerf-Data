import dataclasses
import json
import tempfile
import unittest
from pathlib import Path

import cv2 as cv

from shotplot.dataset import UNIT_TO_MM, DatasetRecord, Quantity
from shotplot.presets import STRATEGIES, PresetStore, build_pipeline, sync_record
from tests.synth import make_scene

DOTS = [(100, 100), (150, 110), (130, 160), (200, 120)]


def legacy_pipeline_json(corners):
    return {
        "corners": {"strategy": "ManualCorners",
                    "params": {f"corner_{i}": list(c) for i, c in enumerate(corners)}},
        "rectify": {"strategy": "LegacyEdgeLengthRectifier", "params": {}},
        "count": {"strategy": "ArithmeticSeriesCounter",
                  "params": {"reference": "min"}},
        "shots": {"strategy": "DefaultShotBuilder",
                  "params": {"integer_centroids": True}},
    }


def base_json(**over):
    d = {"version": 1, "image_path": "scene.png",
         "target": {"width": {"value": 400, "unit": "mm"}, "height": None},
         "range": {"value": 35, "unit": "ft"},
         "setup": {"blaster": "T19", "extra": {"barrel": [1, 2]}},
         "notes": "hi", "pipeline": {}}
    d.update(over)
    return d


class TestQuantity(unittest.TestCase):
    def test_quantity_units(self):
        self.assertEqual(Quantity(35, "ft").mm, 10668.0)
        self.assertEqual(Quantity(2, "cm").mm, 20)
        self.assertEqual(UNIT_TO_MM["in"], 25.4)
        with self.assertRaises(ValueError):
            Quantity(1, "furlong")
        with self.assertRaises(ValueError):
            Quantity.from_json({"value": 1, "unit": "furlong"})

    def test_quantity_json(self):
        q = Quantity(3.5, "yd")
        self.assertEqual(q.to_json(), {"value": 3.5, "unit": "yd"})
        self.assertEqual(Quantity.from_json(q.to_json()), q)


class TestRecord(unittest.TestCase):
    def test_record_roundtrip(self):
        d = base_json(target={"width": {"value": 16, "unit": "in"},
                              "height": {"value": 9, "unit": "in"}})
        r = DatasetRecord.from_json(d)
        self.assertEqual(r.to_json(), d)
        self.assertEqual(DatasetRecord.from_json(r.to_json()), r)

    def test_roundtrip_null_range(self):
        r = DatasetRecord.from_json(base_json(range=None))
        self.assertIsNone(r.range)
        self.assertEqual(DatasetRecord.from_json(r.to_json()), r)

    def test_unknown_top_key_rejected(self):
        with self.assertRaisesRegex(ValueError, "bogus"):
            DatasetRecord.from_json(base_json(bogus=1))

    def test_missing_width_rejected(self):
        for tgt in ({"height": None}, {"width": None}):
            with self.assertRaisesRegex(ValueError, "width"):
                DatasetRecord.from_json(base_json(target=tgt))

    def test_bad_target_key_and_version(self):
        with self.assertRaisesRegex(ValueError, "depth"):
            DatasetRecord.from_json(base_json(
                target={"width": {"value": 1, "unit": "mm"}, "depth": None}))
        with self.assertRaisesRegex(ValueError, "version"):
            DatasetRecord.from_json(base_json(version=2))

    def test_bad_dimensions_rejected(self):
        mm = lambda v: {"value": v, "unit": "mm"}  # noqa: E731
        cases = [
            ("target.width", {"target": {"width": mm(0), "height": None}}),
            ("target.width", {"target": {"width": mm(-411), "height": None}}),
            ("target.width", {"target": {"width": mm(float("nan")), "height": None}}),
            ("target.height", {"target": {"width": mm(400), "height": mm(0)}}),
            ("range", {"range": {"value": -1, "unit": "ft"}}),
        ]
        for key, over in cases:
            with self.subTest(over=over):
                with self.assertRaisesRegex(ValueError, key.replace(".", r"\.")):
                    DatasetRecord.from_json(base_json(**over))

    def test_quantity_requires_finite(self):
        for v in (float("nan"), float("inf"), "3", None):
            with self.subTest(v=v):
                with self.assertRaises(ValueError):
                    Quantity(v, "mm")

    def test_reserved_setup_keys_rejected(self):
        for key in ("id", "notes", "image"):
            with self.subTest(key=key):
                with self.assertRaisesRegex(ValueError, repr(key)):
                    DatasetRecord.from_json(base_json(setup={key: "x"}))

    def test_report_units_roundtrip(self):
        d = base_json(report_units="mm")
        r = DatasetRecord.from_json(d)
        self.assertEqual(r.report_units, "mm")
        self.assertEqual(r.to_json(), d)

    def test_report_units_absent_is_not_written(self):
        r = DatasetRecord.from_json(base_json())
        self.assertIsNone(r.report_units)
        self.assertNotIn("report_units", r.to_json())

    def test_bad_report_units_rejected(self):
        for bad in ("furlong", 3):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "report_units"):
                    DatasetRecord.from_json(base_json(report_units=bad))

    def test_results_roundtrip(self):
        results = {"shots": 4, "metrics": {"cep": {"label": "CEP", "value": 1.5, "unit": "mm"}},
                   "report": ["Shots: 4"]}
        d = base_json(results=results)
        r = DatasetRecord.from_json(d)
        self.assertEqual(r.results, results)
        self.assertEqual(r.to_json(), d)

    def test_results_absent_is_not_written(self):
        r = DatasetRecord.from_json(base_json())
        self.assertIsNone(r.results)
        self.assertNotIn("results", r.to_json())

    def test_results_must_be_an_object(self):
        with self.assertRaisesRegex(ValueError, "results"):
            DatasetRecord.from_json(base_json(results=[1, 2]))

    def test_setup_free_form_kept(self):
        d = base_json(setup={"a": {"b": {"c": [1, {"d": None}]}}})
        r = DatasetRecord.from_json(d)
        self.assertEqual(r.to_json()["setup"], d["setup"])


class TestBuild(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        img, self.corners = make_scene(dots_mm=DOTS, dot_radius_mm=5)
        ok, buf = cv.imencode(".png", img)
        (self.dir / "scene.png").write_bytes(buf.tobytes())

    def tearDown(self):
        self.tmp.cleanup()

    def record(self, **over):
        return DatasetRecord.from_json(base_json(
            pipeline=legacy_pipeline_json(self.corners), **over))

    def test_strategies_cover_all(self):
        self.assertEqual(len(STRATEGIES), 11)

    def test_build_pipeline_legacy(self):
        p = build_pipeline(self.record(), self.dir, record_id="rec1")
        res = p.result()
        self.assertEqual(res.group.n, len(DOTS))
        self.assertEqual(p.metadata["id"], "rec1")
        self.assertEqual(p.metadata["image"], "scene.png")
        self.assertEqual(p.metadata["blaster"], "T19")
        self.assertEqual(p.target.value("range_mm"), 10668.0)

    def test_report_units_reach_pipeline_and_sync_back(self):
        p = build_pipeline(self.record(report_units="mm"), self.dir)
        self.assertEqual(p.report_units, "mm")
        p.report_units = "in"
        self.assertEqual(sync_record(self.record(report_units="mm"), p).report_units, "in")
        self.assertIsNone(build_pipeline(self.record(), self.dir).report_units)

    def test_sync_record_writes_current_results(self):
        p = build_pipeline(self.record(report_units="mm"), self.dir)
        res = p.result()
        results = sync_record(self.record(), p).results
        self.assertEqual(results["shots"], len(DOTS))
        self.assertNotIn("count", results["metrics"])
        cep = results["metrics"]["cep"]
        self.assertEqual(cep["unit"], "mm")
        self.assertAlmostEqual(cep["value"], res.metrics["cep"].value, places=4)
        self.assertEqual(results["metrics"]["centroid"]["value"],
                         [round(v, 4) for v in res.metrics["centroid"].value])
        for name, m in res.metrics.items():  # n/a stays None
            if m.value is None:
                self.assertIsNone(results["metrics"][name]["value"])
        self.assertEqual(results["report"], res.report("mm").splitlines())
        json.dumps(results, allow_nan=False)  # plain JSON

    def test_sync_record_drops_stale_or_missing_results(self):
        p = build_pipeline(self.record(results={"shots": 99}), self.dir)
        self.assertIsNone(sync_record(self.record(), p).results)  # never run
        p.result()
        p.stage("shots").params["integer_centroids"].set(False)  # results now stale
        self.assertIsNone(sync_record(self.record(), p).results)

    def test_saved_results_are_ignored_on_load(self):
        p = build_pipeline(self.record(results={"shots": 99, "metrics": {}}), self.dir)
        self.assertEqual(p.result().group.n, len(DOTS))

    def test_defaults_for_optional_roles(self):
        pj = legacy_pipeline_json(self.corners)
        del pj["count"], pj["shots"]
        r = DatasetRecord.from_json(base_json(pipeline=pj))
        p = build_pipeline(r, self.dir)
        self.assertEqual(type(p.stage("segment")).__name__, "HSVColorSegmenter")
        self.assertEqual(type(p.stage("count")).__name__, "ArithmeticSeriesCounter")
        self.assertNotIn("id", p.metadata)

    def test_required_roles_and_unknowns(self):
        pj = legacy_pipeline_json(self.corners)

        def build(pipeline):
            return build_pipeline(
                DatasetRecord.from_json(base_json(pipeline=pipeline)), self.dir)

        for role in ("corners", "rectify"):
            bad = {k: v for k, v in pj.items() if k != role}
            with self.assertRaisesRegex(ValueError, role):
                build(bad)
        with self.assertRaisesRegex(ValueError, "wobble"):
            build({**pj, "wobble": {}})
        with self.assertRaisesRegex(ValueError, "source"):
            build({**pj, "source": {}})
        with self.assertRaisesRegex(ValueError, "Nope"):
            build({**pj, "count": {"strategy": "Nope", "params": {}}})
        with self.assertRaisesRegex(ValueError, "count"):
            build({**pj, "count": {"strategy": "DefaultShotBuilder", "params": {}}})
        with self.assertRaisesRegex(ValueError, "nope"):
            build({**pj, "count": {"strategy": "ArithmeticSeriesCounter",
                                   "params": {"nope": 1}}})

    def test_missing_corner_rejected(self):
        pj = legacy_pipeline_json(self.corners)
        del pj["corners"]["params"]["corner_2"]
        with self.assertRaisesRegex(ValueError, "corner_2"):
            build_pipeline(DatasetRecord.from_json(base_json(pipeline=pj)), self.dir)

    def test_homography_without_height_rejected(self):
        pj = legacy_pipeline_json(self.corners)
        pj["rectify"] = {"strategy": "HomographyRectifier", "params": {}}
        r = DatasetRecord.from_json(base_json(pipeline=pj))
        with self.assertRaisesRegex(
                ValueError, "target height required for HomographyRectifier"):
            build_pipeline(r, self.dir)
        r = DatasetRecord.from_json(base_json(
            pipeline=pj, target={"width": {"value": 400, "unit": "mm"},
                                 "height": {"value": 300, "unit": "mm"}}))
        self.assertEqual(build_pipeline(r, self.dir).result().group.n, len(DOTS))

    def test_override_counter_json(self):
        pj = legacy_pipeline_json(self.corners)
        pj["count"] = {"strategy": "ManualOverrideCounter",
                       "params": {"overrides": {"1": 2}},
                       "inner": {"strategy": "RoundedAreaCounter",
                                 "params": {"circularity_min": 0.7}}}
        r = DatasetRecord.from_json(base_json(pipeline=pj))
        p = build_pipeline(r, self.dir)
        out = sync_record(r, p)
        c = out.pipeline["count"]
        self.assertEqual(c["strategy"], "ManualOverrideCounter")
        self.assertEqual(c["params"], {"overrides": {"1": 2}})
        self.assertEqual(c["inner"]["strategy"], "RoundedAreaCounter")
        self.assertEqual(c["inner"]["params"]["circularity_min"], 0.7)
        self.assertNotIn("source", out.pipeline)
        p2 = build_pipeline(out, self.dir)
        self.assertEqual(sync_record(out, p2), out)

    def test_sync_units(self):
        r = self.record(target={"width": {"value": 16, "unit": "in"}, "height": None},
                        range=None)
        p = build_pipeline(r, self.dir)
        p.target.update(width_mm=508.0, height_mm=254.0, range_mm=10668.0)
        out = sync_record(r, p)
        self.assertEqual(out.target_width, Quantity(20.0, "in"))
        self.assertEqual(out.target_height, Quantity(254.0, "mm"))
        self.assertEqual(out.range, Quantity(10668.0, "mm"))
        self.assertIsNone(r.range)  # input record untouched

    def test_save_rebases_relative_image_path(self):
        src = self.dir / "a" / "b"
        src.mkdir(parents=True)
        (self.dir / "a" / "scene.png").write_bytes((self.dir / "scene.png").read_bytes())
        rec = self.record(image_path="../scene.png")
        (src / "orig.json").write_text(json.dumps(rec.to_json()), encoding="utf-8")
        r, p = PresetStore(src).load("orig")
        dest = self.dir / "elsewhere" / "deeper"
        PresetStore(dest).save("copy", r, p)
        r2, p2 = PresetStore(dest).load("copy")
        self.assertEqual(r2.image_path, "../../a/scene.png")
        self.assertEqual(p2.result().group.n, len(DOTS))
        PresetStore(src).save("same_dir", r, p)  # same directory: unchanged
        self.assertEqual(PresetStore(src).load("same_dir")[0].image_path, "../scene.png")

    def test_store_missing_name(self):
        with self.assertRaises(FileNotFoundError):
            PresetStore(self.dir).load("absent")

    def test_store_save_load_list(self):
        pdir = self.dir / "presets"
        store = PresetStore(pdir)
        self.assertEqual(store.list(), [])
        r = self.record()
        p = build_pipeline(r, self.dir)
        store.save("b_rec", r, p)
        store.save("a_rec", r, p)
        self.assertEqual(store.list(), ["a_rec", "b_rec"])
        raw = (pdir / "a_rec.json").read_text(encoding="utf-8")
        self.assertIn('\n  "version"', raw)
        # image_path is re-based so it still points at self.dir / scene.png
        rec2, p2 = store.load("a_rec")
        self.assertEqual(rec2.image_path, "../scene.png")
        self.assertEqual(rec2, dataclasses.replace(sync_record(r, p),
                                                   image_path="../scene.png"))
        self.assertEqual(p2.metadata["id"], "a_rec")
        self.assertEqual(p2.result().group.n, len(DOTS))
        rec3, p3 = store.load_path(pdir / "b_rec.json")
        self.assertEqual(rec3, rec2)
        self.assertEqual(p3.metadata["id"], "b_rec")


class TestNewSheetRecord(unittest.TestCase):
    """The README "New sheet of paper" record shape, end to end."""

    def test_inch_homography_record_recovers_dots(self):
        w_mm, h_mm = 11 * 25.4, 8.5 * 25.4
        dots = [(50, 50), (140, 100), (200, 160), (100, 180)]
        img, corners = make_scene(width_mm=w_mm, height_mm=h_mm, px_per_mm=2.0,
                                  dots_mm=dots, dot_radius_mm=5)
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "photos").mkdir()
            ok, buf = cv.imencode(".png", img)
            (d / "photos" / "sheet.png").write_bytes(buf.tobytes())
            (d / "records").mkdir()
            record = {
                "version": 1,
                "image_path": "../photos/sheet.png",
                "target": {"width": {"value": 11, "unit": "in"},
                           "height": {"value": 8.5, "unit": "in"}},
                "range": {"value": 10, "unit": "yd"},
                "setup": {"blaster": "Example"},
                "notes": "",
                "pipeline": {
                    "corners": {"strategy": "ManualCorners", "params": {
                        f"corner_{i}": list(c) for i, c in enumerate(corners)}},
                    "rectify": {"strategy": "HomographyRectifier", "params": {}},
                },
            }
            path = d / "records" / "sheet.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            _rec, p = PresetStore(d / "records").load_path(path)
            group = p.result().group
        self.assertEqual(group.n, len(dots))
        got = sorted(s.xy_mm for s in group.shots)
        for (gx, gy), (ex, ey) in zip(got, sorted(dots)):
            self.assertLess(abs(gx - ex), 1.0)
            self.assertLess(abs(gy - ey), 1.0)


if __name__ == "__main__":
    unittest.main()
