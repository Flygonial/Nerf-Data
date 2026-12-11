import json
import tempfile
import unittest
from pathlib import Path

import cv2 as cv

from shotplot.gui.controls import CUSTOM, preset_values
from shotplot.gui.session import GuiSession, parse_length
from shotplot.gui.steps import INSTR_CORNERS, INSTR_NO_IMAGE
from shotplot.presets import PresetStore
from tests.synth import make_scene

DOTS = [(100, 100), (150, 110), (130, 160), (200, 120)]


class SessionCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name) / "tëst dir"
        self.dir.mkdir()
        image, self.corners = make_scene(dots_mm=DOTS)
        self.path = self.dir / "scene.png"
        cv.imencode(".png", image)[1].tofile(str(self.path))
        self.logs = []
        self.s = GuiSession(log=lambda text, level: self.logs.append((text, level)))

    def tearDown(self):
        self._tmp.cleanup()

    def ready(self, n_corners=4, target=True):
        self.assertTrue(self.s.load_image(self.path))
        for c in self.corners[:n_corners]:
            self.assertTrue(self.s.add_corner(*c))
        if target:
            self.s.set_target(400, 300, "mm")

    def errors(self):
        return [t for t, lvl in self.logs if lvl == "error"]

    def advance(self, n):
        for _ in range(n):
            self.assertIsNotNone(self.s.run_next())


class TestParseLength(unittest.TestCase):
    def test_parse_length_cases(self):
        self.assertEqual(parse_length("8,5", "Target height"), 8.5)
        self.assertEqual(parse_length(" 11 ", "Target width"), 11.0)
        cases = [("", "Target width is required"),
                 ("abc", "Target width must be a number"),
                 ("0", "Target width must be greater than 0"),
                 ("-3", "Target width must be greater than 0"),
                 ("nan", "Target width must be greater than 0")]
        for text, msg in cases:
            with self.assertRaises(ValueError) as cm:
                parse_length(text, "Target width")
            self.assertEqual(str(cm.exception), msg)
        self.assertIsNone(parse_length("", "Range", required=False))

    def test_thousands_separator_rejected(self):
        for text in ("1,000", "12,500", "1.000.000"):
            with self.assertRaises(ValueError, msg=text):
                parse_length(text, "Target width")
        self.assertEqual(parse_length("1,5", "Target width"), 1.5)


class TestSession(SessionCase):
    def test_initial_instruction(self):
        self.assertEqual(self.s.instruction(), INSTR_NO_IMAGE)

    def test_load_image_non_ascii_path(self):
        self.assertTrue(self.s.load_image(self.path))
        self.assertEqual(self.s.image.shape, (800, 1000, 3))
        self.assertEqual(self.s.instruction(), INSTR_CORNERS)

    def test_load_missing_image_logs_error(self):
        self.assertFalse(self.s.load_image(self.dir / "nope.png"))
        self.assertTrue(any("image not found" in e for e in self.errors()))

    def test_corner_limits(self):
        self.ready(target=False)
        self.assertFalse(self.s.add_corner(500, 500))
        self.s.undo_corner()
        self.assertEqual(len(self.s.corners), 3)
        self.assertFalse(self.s.add_corner(-5, -5))
        self.assertEqual(len(self.s.corners), 3)

    def test_run_next_needs_corners(self):
        self.ready(n_corners=3)
        self.assertIsNone(self.s.run_next())
        self.assertIn("Select all 4 corners first.", self.errors())

    def test_run_next_needs_target(self):
        self.ready(target=False)
        self.assertIsNone(self.s.run_next())
        self.assertIn("Enter the target width and height first.", self.errors())

    def test_steps_advance_in_order(self):
        self.ready()
        self.advance(5)
        self.assertTrue(self.s.finished)
        self.assertEqual(self.logs[0], ("Loaded scene.png (1000×800 px)", "info"))
        self.assertEqual(self.logs[1], ("[1/5] Straighten target", "info"))
        results = [t for t, lvl in self.logs if lvl == "result"]
        self.assertTrue(any("Shots: 4" in r for r in results))
        n = len(self.logs)
        self.s.run_next()
        self.assertEqual(len(self.logs), n)

    def test_slider_reruns_current_step(self):
        self.ready()
        self.advance(3)
        self.assertIsNotNone(self.s.set_slider("min_area_px", 1000))
        infos = [t for t, lvl in self.logs if lvl == "info"]
        self.assertEqual(infos[-1], "Blobs: 0 found")

    def test_slider_for_later_stage_is_stored_only(self):
        self.ready()
        self.advance(1)
        n = len(self.logs)
        self.assertIsNone(self.s.set_slider("min_area_px", 50))
        self.assertEqual(len(self.logs), n)
        self.advance(2)
        self.assertEqual(self.s.pipeline.stage("blobs").params.value("min_area_px"), 50)

    def test_color_preset_finds_red_dots(self):
        image, _ = make_scene(dots_mm=DOTS, dot_bgr=(0, 0, 255))
        cv.imencode(".png", image)[1].tofile(str(self.path))
        self.ready()
        self.advance(3)
        infos = [t for t, lvl in self.logs if lvl == "info"]
        self.assertEqual(infos[-1], "Blobs: 0 found")  # blue default misses red dots
        n = len(self.logs)
        self.assertIsNotNone(self.s.set_sliders(preset_values("red")))
        reruns = [t for t, lvl in self.logs[n:] if t.startswith("Blobs:")]
        self.assertEqual(len(reruns), 1)  # one re-run, not one per slider
        self.assertTrue(reruns[0].startswith("Blobs: 4 found"), reruns[0])
        self.assertEqual(self.s.color_preset(), "red")

    def test_color_preset_before_running(self):
        self.assertEqual(self.s.color_preset(), "blue")
        self.assertIsNone(self.s.set_sliders(preset_values("green")))
        self.assertEqual(self.s.slider_value("hue_min"), 40)
        self.assertEqual(self.s.color_preset(), "green")
        self.s.set_slider("sat_min", 81)
        self.assertEqual(self.s.color_preset(), CUSTOM)

    def test_slider_persists_across_image_load(self):
        self.s.set_slider("hue_min", 90)
        self.ready()
        self.advance(2)
        self.assertEqual(self.s.slider_value("hue_min"), 90)
        self.assertEqual(
            self.s.pipeline.stage("segment").params.value("ranges")[0][0][0], 90)

    def test_undo_after_advancing(self):
        self.ready()
        self.advance(2)
        self.s.undo_corner()
        self.assertEqual(self.s.step_index, -1)
        self.assertEqual(len(self.s.corners), 3)
        self.assertEqual(self.s.instruction(), INSTR_CORNERS)
        self.s.add_corner(*self.corners[3])
        self.advance(1)
        self.assertEqual(self.s.step_index, 0)

    def test_target_change_reruns_current_step(self):
        self.ready()
        self.advance(1)
        self.s.set_target(800, 600, "mm")
        infos = [t for t, lvl in self.logs if lvl == "info"]
        self.assertTrue(infos[-1].startswith("Rectified:"), infos[-1])
        self.assertNotEqual(infos[-1], infos[-2])

    def test_runtime_error_is_logged(self):
        self.ready()
        self.path.unlink()
        self.assertIsNone(self.s.run_next())
        self.assertTrue(self.errors())
        self.assertEqual(self.s.step_index, -1)

    def test_save_record_roundtrip(self):
        self.ready()
        self.advance(5)
        out = Path(self._tmp.name) / "records"
        out.mkdir()
        self.s.save_record(out / "rec.json")
        _, pipeline = PresetStore(out).load_path(out / "rec.json")
        self.assertEqual(pipeline.result().group.n, 4)

    def results(self):
        return [t for t, lvl in self.logs if lvl == "result"]

    def test_report_defaults_to_inches_with_mm_target(self):
        self.ready()
        self.advance(5)
        self.assertEqual(self.s.report_units, "in")
        self.assertIn(" in)", self.results()[-1])

    def test_switching_to_mm_relogs_report(self):
        self.ready()
        self.advance(5)
        self.s.set_report_units("mm")
        self.assertEqual(len(self.results()), 2)
        self.assertNotIn(" in)", self.results()[-1])

    def test_switching_units_before_results_logs_nothing(self):
        self.ready()
        self.advance(1)
        n = len(self.logs)
        self.s.set_report_units("mm")
        self.assertEqual(len(self.logs), n)

    def test_save_record_writes_report_units(self):
        self.ready()
        self.advance(5)
        self.s.set_report_units("mm")
        out = Path(self._tmp.name) / "rec.json"
        self.s.save_record(out)
        self.assertEqual(json.loads(out.read_text(encoding="utf-8"))["report_units"], "mm")

    def test_save_record_writes_results(self):
        self.ready()
        self.advance(5)
        out = Path(self._tmp.name) / "rec.json"
        self.s.save_record(out)
        results = json.loads(out.read_text(encoding="utf-8"))["results"]
        self.assertEqual(results["shots"], 4)
        self.assertIn("sigma_radial", results["metrics"])
        self.assertTrue(any(line.endswith(" in)") for line in results["report"]))

    def test_save_record_before_last_step_has_no_results(self):
        self.ready()
        self.advance(2)
        out = Path(self._tmp.name) / "rec.json"
        self.s.save_record(out)
        self.assertNotIn("results", json.loads(out.read_text(encoding="utf-8")))

    def test_save_before_run_raises(self):
        self.ready()
        with self.assertRaises(RuntimeError):
            self.s.save_record(Path(self._tmp.name) / "rec.json")


if __name__ == "__main__":
    unittest.main()
