import tkinter as tk
import unittest
from types import SimpleNamespace

import numpy as np

from shotplot.gui.image_view import (ImageView, fit_image, fit_transform, image_to_view,
                                     view_to_image)
from shotplot.gui.zoom import STEP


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


class TestImageViewZoom(unittest.TestCase):
    """Scroll-wheel zoom on the desktop canvas (Windows delta: 120 per notch)."""

    def setUp(self):
        try:
            self.root = tk.Tk()
        except tk.TclError as e:
            self.skipTest(f"no display: {e}")
        self.root.withdraw()
        self.clicks = []
        self.view = ImageView(self.root, on_click=lambda x, y: self.clicks.append((x, y)),
                              width=500, height=500)
        self.view.pack()
        self.img = np.zeros((1000, 2000, 3), np.uint8)
        self.view.show(self.img)

    def tearDown(self):
        self.root.destroy()

    def wheel(self, x, y, delta):
        self.view._on_wheel(SimpleNamespace(x=x, y=y, delta=delta, num=None))

    def click(self, x, y):
        self.view._on_button(SimpleNamespace(x=x, y=y))

    def test_starts_at_default_fit(self):
        self.assertEqual(self.view.view, fit_transform(2000, 1000, 500, 500))

    def test_scroll_up_zooms_in_at_cursor(self):
        self.click(300, 250)
        self.wheel(300, 250, 120)
        self.assertAlmostEqual(self.view.view[0], 0.25 * STEP)
        self.click(300, 250)  # same screen spot -> same image point after zooming
        self.assertAlmostEqual(self.clicks[1][0], self.clicks[0][0])
        self.assertAlmostEqual(self.clicks[1][1], self.clicks[0][1])

    def test_scroll_down_at_default_does_nothing(self):
        self.wheel(250, 250, -120)
        self.assertEqual(self.view.view, fit_transform(2000, 1000, 500, 500))

    def test_zoomed_click_is_more_precise(self):
        for _ in range(8):
            self.wheel(100, 250, 120)
        self.click(100, 250)
        self.click(101, 250)  # one screen pixel to the right
        self.assertLess(self.clicks[1][0] - self.clicks[0][0], 1 / 0.25)

    def test_linux_buttons_zoom(self):
        self.view._on_wheel(SimpleNamespace(x=250, y=250, delta=0, num=4))
        self.assertAlmostEqual(self.view.view[0], 0.25 * STEP)
        self.view._on_wheel(SimpleNamespace(x=250, y=250, delta=0, num=5))
        self.assertEqual(self.view.view, fit_transform(2000, 1000, 500, 500))

    def test_corner_redraw_keeps_zoom_new_image_resets(self):
        self.wheel(250, 250, 120)
        self.view.show(self.img, corners=[(10, 10)])  # same photo, a corner added
        self.assertAlmostEqual(self.view.view[0], 0.25 * STEP)
        self.view.show(np.zeros((1000, 2000, 3), np.uint8))  # a different image
        self.assertEqual(self.view.view, fit_transform(2000, 1000, 500, 500))


if __name__ == "__main__":
    unittest.main()
