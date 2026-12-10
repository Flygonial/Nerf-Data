import unittest

import numpy as np

from shotplot.gui.image_view import fit_image, fit_transform, image_to_view, view_to_image


class TestFit(unittest.TestCase):
    def test_fit_wide_image(self):
        self.assertEqual(fit_transform(2000, 1000, 500, 500), (0.25, 0.0, 125.0))

    def test_roundtrip(self):
        fit = fit_transform(2000, 1000, 640, 480)
        x, y = view_to_image(*image_to_view(300, 400, fit), fit, 2000, 1000)
        self.assertAlmostEqual(x, 300)
        self.assertAlmostEqual(y, 400)

    def test_letterbox_click_is_none(self):
        fit = fit_transform(2000, 1000, 500, 500)
        self.assertIsNone(view_to_image(250, 10, fit, 2000, 1000))
        self.assertIsNone(view_to_image(250, 490, fit, 2000, 1000))

    def test_large_photo_is_shrunk(self):
        img, fit = fit_image(np.zeros((3000, 4000, 3), np.uint8), 800, 600)
        self.assertEqual(img.shape, (600, 800, 3))
        self.assertEqual(fit, (0.2, 0.0, 0.0))

    def test_gray_becomes_bgr(self):
        img, _ = fit_image(np.zeros((10, 10), np.uint8), 20, 20)
        self.assertEqual(img.shape, (20, 20, 3))


if __name__ == "__main__":
    unittest.main()
