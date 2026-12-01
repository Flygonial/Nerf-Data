import json
import os
import tempfile
import unittest

import cv2 as cv
import numpy as np

from shotplot.pipeline import AnalysisResult, Pipeline, TargetSpec
from shotplot.stages.base import ROLES, ImageSource
from shotplot.stages.blobs import ContourBlobExtractor
from shotplot.stages.corners import ManualCorners
from shotplot.stages.counting import (ArithmeticSeriesCounter, ManualOverrideCounter,
                                      RoundedAreaCounter)
from shotplot.stages.rectify import HomographyRectifier
from shotplot.stages.segment import HSVColorSegmenter
from shotplot.stages.shots import DefaultShotBuilder
from shotplot.viz import draw_outline
from tests.synth import make_scene

DOTS = [(100, 100), (150, 110), (130, 160), (200, 120)]


class ArrayImageSource(ImageSource):
    def __init__(self, image):
        super().__init__()
        self.image = image

    def process(self, ctx):
        ctx.set("image", self.image, "ArrayImageSource")


def counted(stage, counts):
    role = stage.role
    counts.setdefault(role, 0)
    orig = stage.process

    def process(ctx):
        counts[role] += 1
        return orig(ctx)
    stage.process = process
    return stage


def make_pipeline(dots=DOTS, metadata=None, **kw):
    img, corners = make_scene(dots_mm=dots, dot_radius_mm=5)
    counts = {}
    stages = [
        ArrayImageSource(img), ManualCorners(corners), HomographyRectifier(px_per_mm=3.0),
        HSVColorSegmenter(), ContourBlobExtractor(), ArithmeticSeriesCounter(),
        DefaultShotBuilder(),
    ]
    stages = [counted(s, counts) for s in stages]
    target = TargetSpec(400.0, 300.0, 10000.0)
    return Pipeline(stages[::-1], target, metadata, **kw), counts


class TestPipeline(unittest.TestCase):
    def test_full_run_produces_result(self):
        p, counts = make_pipeline(metadata={"id": "g1"})
        res = p.result()
        self.assertIsInstance(res, AnalysisResult)
        self.assertEqual(res.group.n, 4)
        self.assertEqual(res.group.label, "g1")
        self.assertEqual(res.group.metadata, {"id": "g1"})
        self.assertEqual(res.metrics["count"].value, 4)
        self.assertIsNotNone(res.metrics["cep_mrad"].value)
        self.assertEqual(counts, {r: 1 for r in ROLES})
        p.result()
        self.assertEqual(counts, {r: 1 for r in ROLES})
        self.assertIn("target", res.params_snapshot)
        self.assertEqual(res.params_snapshot["segment"]["strategy"], "HSVColorSegmenter")
        self.assertIn("segment", res.previews)

    def test_segment_param_change_reruns_from_segment(self):
        p, counts = make_pipeline()
        p.run()
        p.stage("segment").params["kernel_size"].set(5)
        p.run()
        for r in ("source", "corners", "rectify"):
            self.assertEqual(counts[r], 1, r)
        for r in ("segment", "blobs", "count", "shots"):
            self.assertEqual(counts[r], 2, r)

    def test_held_result_previews_not_stale(self):
        p, _ = make_pipeline()
        r1 = p.result()
        mask1 = p.ctx.get("mask")
        corners1 = p.ctx.get("corners_px")
        p.stage("segment").params["ranges"].set([((0, 0, 0), (0, 0, 0))])
        c0 = p.stage("corners").params["corner_0"].value
        p.stage("corners").params["corner_0"].set((c0[0] + 40, c0[1] + 30))
        p.run()
        self.assertFalse(np.array_equal(p.ctx.get("mask"), mask1))
        np.testing.assert_array_equal(r1.previews["segment"],
                                      cv.cvtColor(mask1, cv.COLOR_GRAY2BGR))
        np.testing.assert_array_equal(
            r1.previews["corners"], draw_outline(p.ctx.get("image"), corners1))
        self.assertEqual(r1.group.n, 4)

    def test_manual_corners_preview_uses_ctx(self):
        p, _ = make_pipeline()
        p.run(until="corners")
        corners = p.ctx.get("corners_px")
        c0 = p.stage("corners").params["corner_0"].value
        p.stage("corners").params["corner_0"].set((c0[0] + 40, c0[1] + 30))
        p.ctx.set("corners_px", corners, "test")
        np.testing.assert_array_equal(
            p.stage("corners").preview(p.ctx), draw_outline(p.ctx.get("image"), corners))

    def test_range_change_reruns_no_stage(self):
        p, counts = make_pipeline()
        p.result()
        p.target["range_mm"].set(10668)
        res = p.result()
        self.assertEqual(counts, {r: 1 for r in ROLES})
        self.assertIsNotNone(res.metrics["cep_mrad"].value)
        self.assertAlmostEqual(res.metrics["cep_mrad"].value,
                               res.metrics["cep"].value / 10.668)

    def test_width_change_reruns_from_rectify(self):
        p, counts = make_pipeline()
        p.run()
        p.target["width_mm"].set(500)
        p.run()
        self.assertEqual((counts["source"], counts["corners"]), (1, 1))
        for r in ("rectify", "segment", "blobs", "count", "shots"):
            self.assertEqual(counts[r], 2, r)

    def test_run_until(self):
        p, counts = make_pipeline()
        ctx = p.run(until="segment")
        self.assertTrue(ctx.has("mask"))
        self.assertFalse(ctx.has("blobs_raw"))
        self.assertEqual(counts["blobs"], 0)
        p.run()
        self.assertEqual(counts["segment"], 1)
        self.assertEqual(counts["shots"], 1)

    def test_replace_stage(self):
        p, counts = make_pipeline()
        p.run()
        p.replace_stage(counted(RoundedAreaCounter(), counts))
        p.run()
        self.assertEqual(counts["blobs"], 1)
        self.assertEqual(counts["count"], 2)
        self.assertEqual(counts["shots"], 2)
        self.assertEqual(p.result().params_snapshot["count"]["strategy"],
                         "RoundedAreaCounter")

    def test_manual_override_inner_param_subscribed(self):
        p, counts = make_pipeline()
        p.replace_stage(counted(ManualOverrideCounter(ArithmeticSeriesCounter()), counts))
        p.run()
        p.stage("count").inner.params["max_hits"].set(10)
        p.run()
        self.assertEqual(counts["count"], 2)
        self.assertEqual(counts["blobs"], 1)

    def test_unmatched_override_warns(self):
        p, _ = make_pipeline()
        p.replace_stage(ManualOverrideCounter(ArithmeticSeriesCounter(), {1: 2, 99: 3}))
        res = p.result()
        self.assertEqual(res.group.n, 5)
        self.assertEqual(res.warnings, ["override for blob id 99 matches no blob"])
        self.assertIn("\nWarning: override for blob id 99 matches no blob",
                      res.report())
        p.stage("count").params["overrides"].set({1: 2})
        res = p.result()
        self.assertEqual(res.warnings, [])
        self.assertNotIn("Warning", res.report())
        p.stage("count").params["overrides"].set({99: 3})
        self.assertEqual(len(p.result().warnings), 1)
        p.replace_stage(ArithmeticSeriesCounter())
        self.assertEqual(p.result().warnings, [])

    def test_old_stage_unsubscribed(self):
        p, counts = make_pipeline()
        old = p.stage("count")
        p.replace_stage(counted(RoundedAreaCounter(), counts))
        p.run()
        self.assertEqual(counts["count"], 1)
        old.params["max_hits"].set(3)
        p.run()
        self.assertEqual(counts["count"], 1)

    def test_events(self):
        p, _ = make_pipeline()
        ev = []
        p.subscribe(lambda name, payload: ev.append(name))
        p.run()
        self.assertEqual(ev, ["stage_completed"] * 7 + ["result_ready"])
        p.run()
        self.assertEqual(len(ev), 8)
        p.target["range_mm"].set(5000)
        p.run()
        self.assertEqual(ev[8:], ["result_ready"])

    def test_report_wording(self):
        p, _ = make_pipeline(metadata={"id": "g1"})
        text = p.result().report("in")
        self.assertIn("Extreme spread", text)
        self.assertNotIn("68%", text)
        self.assertTrue(text.startswith("g1\nShots: 4\n"))
        self.assertIn("mm (", text)
        self.assertNotIn("No hits", text)
        self.assertIn("mrad", text)
        self.assertIn("Group center: (", text)
        self.assertIn("95% ellipse (semi-axes, tilt): ", text)
        mm = p.result().report("mm")
        self.assertNotIn(" in)", mm)

    def test_report_no_hits(self):
        p, _ = make_pipeline(dots=[])
        res = p.result()
        self.assertEqual(res.group.n, 0)
        text = res.report()
        self.assertIn("Shot group\nShots: 0", text)
        self.assertIn("n/a", text)
        self.assertIn("No hits found — check the colour range.", text)

    def test_to_json_and_csv(self):
        p, _ = make_pipeline()
        res = p.result()
        d = json.loads(json.dumps(res.to_json()))
        self.assertEqual(set(d), {"label", "metadata", "metrics", "params"})
        self.assertIsInstance(d["metrics"]["centroid"], list)
        self.assertIn("target", d["params"])
        with tempfile.TemporaryDirectory() as t:
            path = os.path.join(t, "o.csv")
            res.to_csv(path)
            self.assertTrue(os.path.getsize(path) > 0)

    def test_missing_key_message(self):
        class Needy(HSVColorSegmenter):
            def process(self, ctx):
                ctx.get("bogus")
        p, _ = make_pipeline()
        p.replace_stage(Needy())
        with self.assertRaises(KeyError) as cm:
            p.run()
        self.assertIn("'bogus' not produced yet (needed by segment)", str(cm.exception))

    def test_toggle_enabled_reruns_from_role(self):
        p, counts = make_pipeline()
        p.run()
        p.stage("shots").enabled = True  # no change: nothing dirtied
        p.run()
        self.assertEqual(counts, {r: 1 for r in ROLES})
        p.stage("shots").enabled = False
        p.run()
        with self.assertRaises(RuntimeError):
            p.result()
        p.stage("shots").enabled = True
        res = p.result()
        self.assertEqual(res.group.n, 4)
        self.assertEqual(counts["count"], 1)
        self.assertEqual(counts["shots"], 2)

    def test_disabled_required_stage_clear_error(self):
        p, counts = make_pipeline()
        first = p.result()
        p.stage("count").enabled = False
        with self.assertRaises(RuntimeError) as cm:
            p.run()
        self.assertEqual(str(cm.exception),
                         "stage 'count' is disabled but 'shots' needs its output 'blobs'")
        p.stage("count").enabled = True
        res = p.result()
        self.assertEqual(res.group.n, first.group.n)
        self.assertEqual(res.metrics["extreme_spread"].value,
                         first.metrics["extreme_spread"].value)
        self.assertEqual(counts["blobs"], 1)
        self.assertEqual(counts["count"], 2)

    def test_target_spec_set_before_rectify(self):
        p, _ = make_pipeline()
        stage = p.stage("rectify")
        seen = []
        orig = stage.process

        def process(ctx):
            seen.append(ctx.get("target_spec"))
            return orig(ctx)
        stage.process = process
        p.run()
        self.assertEqual(seen, [{"width_mm": 400.0, "height_mm": 300.0,
                                 "range_mm": 10000.0}])

    def test_missing_role_raises(self):
        p, _ = make_pipeline()
        stages = [p.stage(r) for r in ROLES if r != "count"]
        with self.assertRaises(ValueError):
            Pipeline(stages, TargetSpec(400.0))

    def test_duplicate_role_raises(self):
        p, _ = make_pipeline()
        stages = [p.stage(r) for r in ROLES] + [DefaultShotBuilder()]
        with self.assertRaises(ValueError):
            Pipeline(stages, TargetSpec(400.0))

    def test_target_spec_params(self):
        t = TargetSpec(400.0)
        self.assertIsNone(t.value("height_mm"))
        self.assertIsNone(t.value("range_mm"))
        t["width_mm"].set(0)
        self.assertEqual(t.value("width_mm"), 1.0)


if __name__ == "__main__":
    unittest.main()
