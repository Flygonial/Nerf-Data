"""Legacy regression: shotplot with the legacy configuration must reproduce the old
script (cv_nerf_accuracy_finder.py) to within 0.01 mm. Baselines come from
tests/baselines/make_baselines.py."""
import json
import unittest
from pathlib import Path

from shotplot.presets import PresetStore

ROOT = Path(__file__).resolve().parents[1]
TOL = 0.01
IDS = [
    "t19_accufake_nitrofoam_fl_35ft_14bore",
    "dbhc_14p5bore_50ft",
    "dbhc_bcar_dzmax_50ft",
    "trion_6p5deg_4bcar_dzmax",
    "lynx_5p5bcar_sfx6_dzmax",
    "lynx_kury47_sfx3_dzmax",
]
SCALARS = {"extreme_spread": "es_mm", "horizontal_spread": "h_mm",
           "vertical_spread": "v_mm", "legacy_avg_dist_to_center": "mean_radius_mm",
           "legacy_std_of_radii": "std_radii_mm"}


class LegacyRegression(unittest.TestCase):
    def check(self, rid):
        base = json.loads((ROOT / "tests" / "baselines" / f"{rid}.json").read_text())
        _record, pipeline = PresetStore(ROOT / "presets").load(rid)
        m = pipeline.result().metrics
        self.assertEqual(m["count"].value, base["n"])
        cx, cy = m["centroid"].value
        self.assertAlmostEqual(cx, base["centroid_mm"][0], delta=TOL)
        self.assertAlmostEqual(cy, base["centroid_mm"][1], delta=TOL)
        for name, key in SCALARS.items():
            self.assertAlmostEqual(m[name].value, base[key], delta=TOL, msg=name)


def _add(rid):
    image = json.loads((ROOT / "presets" / f"{rid}.json").read_text(encoding="utf-8"))["image_path"]
    exists = (ROOT / "presets" / image).exists()
    test = unittest.skipUnless(exists, f"image missing for {rid}")(
        lambda self: self.check(rid))
    setattr(LegacyRegression, f"test_{rid}", test)


for _rid in IDS:
    _add(_rid)

if __name__ == "__main__":
    unittest.main()
