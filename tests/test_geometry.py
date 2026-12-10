import itertools
import unittest

import cv2 as cv
import numpy as np

from shotplot.geometry import (auto_px_per_mm, homography_to_mm,
                               legacy_four_point_transform, order_points)


class GeometryTests(unittest.TestCase):
    def test_order_points_any_winding(self):
        sq = [(10, 10), (110, 10), (110, 110), (10, 110)]  # tl tr br bl
        expected = np.array(sq, dtype=np.float32)
        for seq in (sq, sq[::-1]):
            for k in range(4):
                rotated = seq[k:] + seq[:k]
                out = order_points(np.array(rotated, dtype=np.float32))
                self.assertEqual(out.shape, (4, 2))
                self.assertEqual(out.dtype, np.float32)
                np.testing.assert_array_equal(out, expected)

    def test_order_points_degenerate(self):
        with self.assertRaises(ValueError):
            order_points(np.array([(0, 0), (1, 1), (2, 5)], dtype=np.float32))
        with self.assertRaises(ValueError):
            order_points(np.array([(0, 0), (10, 10), (20, 20), (30, 30)],
                                  dtype=np.float32))

    def test_order_points_tied_sums_raise(self):
        diamond = np.array([(0, 50), (50, 0), (100, 50), (50, 100)], dtype=np.float32)
        with self.assertRaisesRegex(ValueError, "same point"):
            order_points(diamond)

    def test_homography_maps_corners_to_mm(self):
        corners = np.array([(100, 50), (500, 70), (520, 300), (90, 280)],
                           dtype=np.float32)
        H = homography_to_mm(corners, 200.0, 120.0)
        self.assertEqual(H.shape, (3, 3))
        out = cv.perspectiveTransform(corners.reshape(-1, 1, 2).astype(np.float64),
                                      H).reshape(-1, 2)
        expected = np.array([(0, 0), (200, 0), (200, 120), (0, 120)], dtype=float)
        np.testing.assert_allclose(out, expected, atol=1e-6)

    def test_auto_px_per_mm(self):
        corners = np.array([(0, 0), (400, 0), (400, 200), (0, 200)], dtype=np.float32)
        self.assertAlmostEqual(auto_px_per_mm(corners, 200.0, None), 2.0)
        self.assertAlmostEqual(auto_px_per_mm(corners, 200.0, 100.0), 2.0)
        self.assertAlmostEqual(auto_px_per_mm(corners, 200.0, 50.0), 4.0)

    def test_legacy_transform_shape(self):
        img = np.zeros((1080, 1920, 3), dtype=np.uint8)
        pts = np.array([(1095, 263), (1097, 565), (865, 564), (867, 254)],
                       dtype=np.float32)
        warped = legacy_four_point_transform(img, pts)
        # (h, w) hard-coded from running the old function's maths once.
        self.assertEqual(warped.shape, (310, 232, 3))


if __name__ == "__main__":
    unittest.main()
