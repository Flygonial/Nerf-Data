import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2 as cv

from shotplot.workspace import Workspace
from tests.synth import make_scene

ROOT = Path(__file__).resolve().parents[1]
T19 = ROOT / "presets" / "t19_accufake_nitrofoam_fl_35ft_14bore.json"
DOTS = [(100, 100), (150, 110), (130, 160), (200, 120)]


def write_record(directory, name, blaster):
    image, corners = make_scene(dots_mm=DOTS)
    cv.imwrite(str(Path(directory) / f"{name}.png"), image)
    record = {
        "version": 1, "image_path": f"{name}.png",
        "target": {"width": {"value": 400, "unit": "mm"}, "height": None},
        "range": {"value": 35, "unit": "ft"},
        "setup": {"blaster": blaster, "foam": "Nitro"}, "notes": "",
        "pipeline": {
            "corners": {"strategy": "ManualCorners",
                        "params": {f"corner_{i}": list(c) for i, c in enumerate(corners)}},
            "rectify": {"strategy": "LegacyEdgeLengthRectifier", "params": {}},
            "count": {"strategy": "ArithmeticSeriesCounter",
                      "params": {"reference": "min"}},
            "shots": {"strategy": "DefaultShotBuilder",
                      "params": {"integer_centroids": True}}}}
    path = Path(directory) / f"{name}.json"
    path.write_text(json.dumps(record), encoding="utf-8")
    return path


def run_cli(*args):
    return subprocess.run([sys.executable, "-m", "shotplot", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True)


class CliTests(unittest.TestCase):
    def test_headless_writes_outputs(self):
        if not (T19.parent / json.loads(T19.read_text())["image_path"]).exists():
            self.skipTest("T19 image missing")
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            r = run_cli(T19, "--headless", out)
            self.assertEqual(r.returncode, 0, r.stderr)
            stem = T19.stem
            self.assertIn("Extreme spread", (out / f"{stem}_report.txt").read_text(encoding="utf-8"))
            lines = (out / f"{stem}_shots.csv").read_text().strip().splitlines()
            self.assertEqual(len(lines), 16)
            self.assertTrue((out / f"{stem}_shots.png").exists())

    def test_record_report_units_used_unless_flag_given(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = write_record(tmp, "rec", "T19")
            data = json.loads(path.read_text(encoding="utf-8"))
            data["report_units"] = "mm"
            path.write_text(json.dumps(data), encoding="utf-8")
            r = run_cli(path, "--headless", Path(tmp) / "out")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertNotIn(" in)", r.stdout)
            r = run_cli(path, "--headless", Path(tmp) / "out", "--units", "in")
            self.assertIn(" in)", r.stdout)

    def test_bad_preset_exit_2(self):
        r = run_cli("no_such_file.json")
        self.assertEqual(r.returncode, 2)
        self.assertTrue(r.stderr.startswith("error: no_such_file.json: "), r.stderr)

    def test_missing_image_message(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_record(tmp, "a", "T19")
            (Path(tmp) / "a.png").unlink()
            r = run_cli(a)
            self.assertEqual(r.returncode, 2)
            self.assertTrue(r.stderr.startswith(f"error: {a}: image not found: "),
                            r.stderr)
            self.assertIn("a.png", r.stderr)

    def test_duplicate_id_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "x").mkdir()
            (Path(tmp) / "y").mkdir()
            a = write_record(Path(tmp) / "x", "a", "T19")
            b = write_record(Path(tmp) / "y", "a", "Lynx")
            r = run_cli(a, b, "--headless", Path(tmp) / "o")
            self.assertEqual(r.returncode, 2)
            self.assertTrue(r.stderr.startswith("error:"), r.stderr)
            self.assertIn("duplicate dataset id 'a'", r.stderr)

    def test_key_error_printed_without_quotes(self):
        from unittest import mock
        import io
        from shotplot import __main__ as cli
        err = io.StringIO()
        with mock.patch.object(cli.Workspace, "open",
                               side_effect=KeyError("'mask' not produced yet")), \
                mock.patch.object(cli.sys, "stderr", err):
            self.assertEqual(cli.main(["rec.json", "--headless", "unused"]), 2)
        self.assertEqual(err.getvalue(), "error: rec.json: 'mask' not produced yet\n")

    def test_headless_compare_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = write_record(tmp, "a", "T19")
            r = run_cli(a, "--headless", Path(tmp) / "o", "--compare")
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("blaster", r.stdout)


class WorkspaceTests(unittest.TestCase):
    def test_compare_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            ws = Workspace()
            ws.open(write_record(tmp, "one", "T19"))
            ws.open(write_record(tmp, "two", "Lynx"))
            table = ws.compare()
            lines = table.splitlines()
            self.assertEqual(len(lines), 3)  # header + two rows
            self.assertIn("blaster", lines[0])
            self.assertIn("T19", lines[1])
            self.assertIn("Lynx", lines[2])
            self.assertEqual(set(ws.results()), {"one", "two"})

    def test_duplicate_id_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "x").mkdir()
            (Path(tmp) / "y").mkdir()
            ws = Workspace()
            ws.open(write_record(Path(tmp) / "x", "same", "T19"))
            with self.assertRaisesRegex(ValueError, "duplicate dataset id 'same'"):
                ws.open(write_record(Path(tmp) / "y", "same", "Lynx"))


if __name__ == "__main__":
    unittest.main()
