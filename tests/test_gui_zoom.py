"""Scroll-to-zoom on the image view: zoom anchored at the cursor, never
below the fitted (default) view, capped at MAX_PX_PER_IMAGE_PX."""
import unittest

import numpy as np

from shotplot.gui.image_view import fit_transform, image_to_view, view_to_image
from shotplot.gui.zoom import MAX_PX_PER_IMAGE_PX, STEP, render_view, zoom_at

IMG_W, IMG_H = 2000, 1000   # photo
VIEW_W, VIEW_H = 500, 500   # canvas: fitted scale 0.25, letterboxed vertically
FIT = fit_transform(IMG_W, IMG_H, VIEW_W, VIEW_H)


def zoom(view, factor, cx, cy):
    return zoom_at(view, factor, cx, cy, IMG_W, IMG_H, VIEW_W, VIEW_H)


class TestZoomAt(unittest.TestCase):
    def test_zoom_in_keeps_point_under_cursor(self):
        cx, cy = 300, 260
        before = view_to_image(cx, cy, FIT, IMG_W, IMG_H)
        view = zoom(FIT, STEP, cx, cy)
        self.assertAlmostEqual(view[0], FIT[0] * STEP)
        after = view_to_image(cx, cy, view, IMG_W, IMG_H)
        self.assertAlmostEqual(after[0], before[0])
        self.assertAlmostEqual(after[1], before[1])

    def test_repeated_zoom_keeps_point_under_cursor(self):
        # cy = 250 is the image's vertical centre, so the no-gap clamp never moves it.
        cx, cy = 120, 250
        target = view_to_image(cx, cy, FIT, IMG_W, IMG_H)
        view = FIT
        for _ in range(6):
            view = zoom(view, STEP, cx, cy)
        x, y = image_to_view(*target, view)
        self.assertAlmostEqual(x, cx)
        self.assertAlmostEqual(y, cy)

    def test_cannot_zoom_out_past_default(self):
        self.assertEqual(zoom(FIT, 1 / STEP, 250, 250), FIT)
        view = zoom(zoom(FIT, STEP, 400, 300), 1 / STEP ** 5, 400, 300)
        self.assertEqual(view, FIT)

    def test_zoom_in_is_capped(self):
        view = FIT
        for _ in range(100):
            view = zoom(view, STEP, 250, 250)
        self.assertAlmostEqual(view[0], MAX_PX_PER_IMAGE_PX)

    def test_image_already_larger_than_cap_cannot_zoom(self):
        fit = fit_transform(50, 50, 500, 500)   # tiny image: fitted at 10 px per image px
        self.assertEqual(zoom_at(fit, STEP, 250, 250, 50, 50, 500, 500), fit)

    def test_zoom_on_letterboxed_axis_follows_cursor(self):
        # Portrait photo in a landscape view: the width doesn't fill the view at first.
        img_w, img_h, view_w, view_h = 1000, 2000, 800, 500
        fit = fit_transform(img_w, img_h, view_w, view_h)
        cx, cy = 300, 100   # left of the image's centre
        target = view_to_image(cx, cy, fit, img_w, img_h)
        view = zoom_at(fit, STEP, cx, cy, img_w, img_h, view_w, view_h)
        self.assertEqual(view_to_image(cx, cy, view, img_w, img_h), target)

    def test_portrait_photo_corner_stays_under_cursor(self):
        # Found in the browser: phone photo in a wide view, cursor on the target's
        # first corner. Zooming must not slide that corner sideways.
        img_w, img_h, view_w, view_h = 1080, 1920, 801, 614
        fit = fit_transform(img_w, img_h, view_w, view_h)
        cx, cy = image_to_view(269, 374, fit)
        view = fit
        for _ in range(3):
            view = zoom_at(view, STEP, cx, cy, img_w, img_h, view_w, view_h)
        x, y = view_to_image(cx, cy, view, img_w, img_h)
        self.assertAlmostEqual(x, 269)
        self.assertAlmostEqual(y, 374)

    def test_zoom_with_cursor_in_margin_keeps_photo_on_screen(self):
        img_w, img_h, view_w, view_h = 1080, 1920, 801, 614
        fit = fit_transform(img_w, img_h, view_w, view_h)   # photo spans x 228..573
        view = fit
        for _ in range(3):  # still narrower than the view afterwards
            view = zoom_at(view, STEP, 790, 300, img_w, img_h, view_w, view_h)  # right margin
        s, ox, _ = view
        self.assertAlmostEqual(ox + img_w * s, fit[1] + img_w * fit[0])  # right edge stays put
        self.assertGreater(ox + img_w * s, 0)

    def test_no_gap_opens_at_the_edges(self):
        view = FIT
        for _ in range(5):
            view = zoom(view, STEP, 10, 250)        # zoom in near the left edge
        for _ in range(3):
            view = zoom(view, 1 / STEP, 490, 250)   # zoom out near the right edge
            s, ox, oy = view
            self.assertLessEqual(ox, 0)
            self.assertGreaterEqual(ox + IMG_W * s, VIEW_W)
            if IMG_H * s <= VIEW_H:                  # height doesn't fill: still on screen
                self.assertLess(oy, VIEW_H)
                self.assertGreater(oy + IMG_H * s, 0)
            else:                                    # height fills: covers the view
                self.assertLessEqual(oy, 0)
                self.assertGreaterEqual(oy + IMG_H * s, VIEW_H)


class TestRenderView(unittest.TestCase):
    def test_fitted_view_matches_fit_image_placement(self):
        img = np.zeros((IMG_H, IMG_W, 3), np.uint8)
        patch, x, y = render_view(img, FIT, VIEW_W, VIEW_H)
        self.assertEqual((x, y), (0, 125))
        self.assertEqual(patch.shape, (250, 500, 3))

    def test_zoomed_pixel_lands_where_transform_says(self):
        img = np.zeros((100, 100, 3), np.uint8)
        img[40, 60] = (0, 0, 255)  # one red image pixel at (x=60, y=40)
        view = (8.0, -300.0, -200.0)  # 8 screen px per image px
        patch, x, y = render_view(img, view, 200, 200)
        self.assertEqual((x, y), (0, 0))
        self.assertEqual(patch.shape, (200, 200, 3))
        vx, vy = image_to_view(60, 40, view)  # top-left of that pixel: (180, 120)
        self.assertEqual(tuple(patch[int(vy) + 4, int(vx) + 4]), (0, 0, 255))
        self.assertEqual(tuple(patch[int(vy) - 2, int(vx) + 4]), (0, 0, 0))

    def test_gray_becomes_bgr(self):
        patch, _, _ = render_view(np.zeros((10, 10), np.uint8), (2.0, 0.0, 0.0), 20, 20)
        self.assertEqual(patch.shape, (20, 20, 3))


if __name__ == "__main__":
    unittest.main()
