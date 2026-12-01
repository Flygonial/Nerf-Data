import csv
import math
import os
import tempfile
import unittest

import numpy as np

from shotplot.domain import Blob, Shot, ShotGroup, Target


def group(points):
    return ShotGroup([Shot(i, (0.0, 0.0), (float(x), float(y)), i)
                      for i, (x, y) in enumerate(points)])


class DomainTests(unittest.TestCase):
    def test_group_stats_known_points(self):
        g = group([(0, 0), (2, 0), (0, 2), (2, 2)])
        self.assertEqual(g.n, 4)
        np.testing.assert_allclose(g.centroid(), (1, 1))
        self.assertAlmostEqual(g.extreme_spread(), math.sqrt(8))
        self.assertAlmostEqual(g.horizontal_spread(), 2)
        self.assertAlmostEqual(g.vertical_spread(), 2)
        s = float(np.std([0, 2, 0, 2], ddof=1))
        self.assertAlmostEqual(s, 1.1547, places=4)
        self.assertAlmostEqual(g.sigma_x(), s)
        self.assertAlmostEqual(g.sigma_y(), s)
        self.assertAlmostEqual(g.sigma_radial(), s)
        self.assertAlmostEqual(g.mean_radius(), math.sqrt(2))
        self.assertAlmostEqual(g.cep(), math.sqrt(2))
        self.assertAlmostEqual(g.r95(), 2.45 * s)
        self.assertAlmostEqual(g.legacy_avg_dist_to_center(), math.sqrt(2))
        self.assertAlmostEqual(g.legacy_std_of_radii(), 0.0)
        self.assertEqual(g.pairwise_mm().shape, (4, 4))
        self.assertAlmostEqual(g.pairwise_mm()[0, 3], math.sqrt(8))

    def test_ellipse_axis_aligned(self):
        g = group([(0, -10), (0, 10), (1, -10), (1, 10), (0.5, 0), (0.5, 5)])
        a, b, ang = g.cov_ellipse()
        self.assertGreater(a, b)
        self.assertAlmostEqual(abs(ang), 90.0, places=3)
        self.assertGreater(ang, -90.0)
        g2 = group([(-10, 0), (10, 0), (-10, 1), (10, 1), (0, 0.5)])
        self.assertAlmostEqual(g2.cov_ellipse()[2], 0.0, places=3)

    def test_small_n_returns_none(self):
        g1 = group([(3, 4)])
        self.assertIsNone(g1.extreme_spread())
        self.assertIsNone(g1.sigma_x())
        self.assertEqual(g1.mean_radius(), 0.0)
        self.assertEqual(g1.legacy_avg_dist_to_center(), 0.0)
        self.assertIsNotNone(g1.centroid())
        g2 = group([(0, 0), (3, 4)])
        self.assertAlmostEqual(g2.extreme_spread(), 5.0)
        self.assertIsNone(g2.sigma_x())
        for f in (g2.sigma_y, g2.sigma_radial, g2.cep, g2.r95, g2.cov_ellipse):
            self.assertIsNone(f())
        self.assertIsNotNone(g2.mean_radius())

    def test_empty_group(self):
        g = group([])
        self.assertEqual(g.n, 0)
        self.assertEqual(g.xy_mm.shape, (0, 2))
        for f in (g.centroid, g.extreme_spread, g.sigma_x, g.mean_radius,
                  g.cep, g.legacy_avg_dist_to_center, g.legacy_std_of_radii):
            self.assertIsNone(f())

    def test_effective_hits_override(self):
        b = Blob(1, np.zeros((3, 1, 2)), 10.0, (0.0, 0.0), 1.0, 1.0, n_hits=2)
        self.assertEqual(b.effective_hits, 2)
        b.n_hits_override = 5
        self.assertEqual(b.effective_hits, 5)
        b.n_hits_override = 0
        self.assertEqual(b.effective_hits, 0)

    def test_target_warped_to_mm(self):
        t = Target(np.zeros((4, 2)), 200.0, None, (0.5, 2.0))
        out = t.warped_to_mm(np.array([[10.0, 10.0], [4.0, 1.0]]))
        np.testing.assert_allclose(out, [[5.0, 20.0], [2.0, 2.0]])

    def test_to_csv(self):
        g = group([(1, 2), (3, 4)])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "o.csv")
            g.to_csv(p)
            with open(p, newline="") as f:
                rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["shot_id", "blob_id", "x_mm", "y_mm"])
        self.assertEqual(len(rows), 3)
        self.assertAlmostEqual(float(rows[2][2]), 3.0)


if __name__ == "__main__":
    unittest.main()
