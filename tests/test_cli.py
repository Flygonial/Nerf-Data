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

    def test_bad_preset_exit_2(self):
        r = run_cli("no_such_file.json")
        self.assertEqual(r.returncode, 2)
        self.assertTrue(r.stderr.startswith("error:"), r.stderr)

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


if __name__ == "__main__":
    unittest.main()
