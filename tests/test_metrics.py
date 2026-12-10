import math
import unittest

from shotplot.domain import Shot, ShotGroup
from shotplot.metrics import DEFAULT_REGISTRY
from shotplot.metrics.base import Metric, MetricRegistry, MetricValue

NAMES = [
    "count", "centroid",
    "extreme_spread", "horizontal_spread", "vertical_spread",
    "sigma_x", "sigma_y", "sigma_radial", "mean_radius", "cep", "r95",
    "cov_ellipse",
    "legacy_avg_dist_to_center", "legacy_std_of_radii",
    "extreme_spread_mrad", "sigma_radial_mrad", "mean_radius_mrad",
    "cep_mrad", "r95_mrad",
]


def group(points):
    return ShotGroup([Shot(i, (0.0, 0.0), (float(x), float(y)), i)
                      for i, (x, y) in enumerate(points)])


SQUARE = [(0, 0), (2, 0), (0, 2), (2, 2)]


class MetricTests(unittest.TestCase):
    def test_registry_has_all_builtins(self):
        self.assertEqual([m.name for m in DEFAULT_REGISTRY.all()], NAMES)
        self.assertEqual(list(DEFAULT_REGISTRY.compute_all(group(SQUARE), None)), NAMES)

    def test_values_match_group_methods(self):
        g = group(SQUARE)
        r = DEFAULT_REGISTRY.compute_all(g, None)
        self.assertEqual(r["count"].value, 4)
        self.assertIsInstance(r["count"].value, int)
        self.assertEqual(r["centroid"].value, (1.0, 1.0))
        for name in ["extreme_spread", "horizontal_spread", "vertical_spread",
                     "sigma_x", "sigma_y", "sigma_radial", "mean_radius", "cep",
                     "r95", "legacy_avg_dist_to_center", "legacy_std_of_radii"]:
            self.assertAlmostEqual(r[name].value, getattr(g, name)(), msg=name)
            self.assertEqual(r[name].units, "mm")
        self.assertEqual(r["cov_ellipse"].value, g.cov_ellipse())
        self.assertEqual(r["cov_ellipse"].kind, "ellipse")
        self.assertEqual(r["extreme_spread"].label, "Extreme spread (ES)")
        self.assertEqual(r["r95"].label, "R95 radius")
        self.assertEqual(r["legacy_avg_dist_to_center"].label,
                         "Average distance to center (legacy)")
        self.assertEqual(r["extreme_spread_mrad"].label, "Extreme spread (ES) (mrad)")
        for v in r.values():
            self.assertNotIn("68%", v.label)

    def test_mrad_conversion(self):
        r = DEFAULT_REGISTRY.compute_all(group(SQUARE), 10000.0)
        self.assertAlmostEqual(r["extreme_spread_mrad"].value, math.sqrt(8) / 10)
        self.assertEqual(r["extreme_spread_mrad"].units, "mrad")

    def test_mrad_none_without_range(self):
        r = DEFAULT_REGISTRY.compute_all(group(SQUARE), None)
        for n in NAMES:
            if n.endswith("_mrad"):
                self.assertIsNone(r[n].value)

    def test_mrad_none_for_nonpositive_range(self):
        for rng in (0, 0.0, -5.0):
            r = DEFAULT_REGISTRY.compute_all(group(SQUARE), rng)
            self.assertIsNone(r["extreme_spread_mrad"].value)

    def test_n1_n2_none(self):
        mins = {"count": 0, "centroid": 1, "mean_radius": 1,
                "legacy_avg_dist_to_center": 1, "legacy_std_of_radii": 1,
                "extreme_spread": 2, "horizontal_spread": 2, "vertical_spread": 2,
                "mean_radius_mrad": 1, "extreme_spread_mrad": 2}
        for pts in ([], [(0, 0)], [(0, 0), (3, 4)]):
            r = DEFAULT_REGISTRY.compute_all(group(pts), 1000.0)
            n = len(pts)
            for name, v in r.items():
                if n < mins.get(name, 3):
                    self.assertIsNone(v.value, f"{name} n={n}")
                else:
                    self.assertIsNotNone(v.value, f"{name} n={n}")

    def test_custom_metric_registers(self):
        reg = MetricRegistry()

        @reg.register
        class Twice(Metric):
            name = "twice"
            label = "Twice n"
            units = "shots"
            kind = "count"
            description = "2n"

            def compute(self, group, range_mm):
                return MetricValue(self.name, self.label, 2 * group.n,
                                   self.units, self.kind)

        out = reg.compute_all(group(SQUARE), None)
        self.assertEqual(out["twice"].value, 8)
        self.assertNotIn("twice", DEFAULT_REGISTRY.compute_all(group(SQUARE), None))


if __name__ == "__main__":
    unittest.main()
