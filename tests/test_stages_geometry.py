import os
import tempfile
import unittest

import cv2 as cv
import numpy as np

from shotplot.context import Context
from shotplot.stages.corners import ContourCorners, ManualCorners
from shotplot.stages.rectify import HomographyRectifier, LegacyEdgeLengthRectifier
from shotplot.stages.source import FileImageSource
from tests.synth import make_scene

SPEC = {"width_mm": 400.0, "height_mm": 300.0, "range_mm": 10000.0}


def scene_ctx(height=300.0, **kw):
    img, corners = make_scene(**kw)
    ctx = Context()
    ctx.set("image", img, "test")
    ctx.set("target_spec", {**SPEC, "height_mm": height}, "test")
    return ctx, corners


class TestSource(unittest.TestCase):
    def test_file_source_missing(self):
        with self.assertRaises(FileNotFoundError):
            FileImageSource("definitely_missing.png").process(Context())

    def test_file_source_space_in_name(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "a b é.png")
            ok, buf = cv.imencode(".png", np.full((10, 12, 3), 7, np.uint8))
            buf.tofile(p)
            ctx = Context()
            FileImageSource(p).process(ctx)
            self.assertEqual(ctx.get("image").shape, (10, 12, 3))


class TestCorners(unittest.TestCase):
    def test_manual_corners_orders(self):
        ctx = Context()
        st = ManualCorners([(10, 100), (10, 10), (100, 10), (100, 100)])
        st.process(ctx)
        self.assertEqual(tuple(ctx.get("corners_px")[0]), (10.0, 10.0))

    def test_contour_corners_finds_synthetic_paper(self):
        ctx, cam = scene_ctx()
        ContourCorners().process(ctx)
        got = ctx.get("corners_px")
        for g, c in zip(got, cam):
            self.assertLess(np.hypot(*(g - np.array(c))), 6)

    def test_contour_corners_none_found(self):
        ctx = Context()
        ctx.set("image", np.full((100, 100, 3), 50, np.uint8), "t")
        with self.assertRaises(RuntimeError):
            ContourCorners().process(ctx)


class TestRectify(unittest.TestCase):
    def test_homography_rectifier_scale(self):
        ctx, cam = scene_ctx()
        ctx.set("corners_px", ManualCorners(cam)._corners(), "t")
        HomographyRectifier(px_per_mm=2.0).process(ctx)
        self.assertEqual(ctx.get("warped").shape[:2], (600, 800))
        self.assertAlmostEqual(ctx.get("target").scale_mm_per_px[0], 0.5)
        ctx2, cam = scene_ctx()
        ctx2.set("corners_px", ManualCorners(cam)._corners(), "t")
        HomographyRectifier().process(ctx2)
        s = 1 / ctx2.get("target").scale_mm_per_px[0]
        self.assertAlmostEqual(ctx2.get("warped").shape[0], 300 * s, delta=1)
        self.assertAlmostEqual(ctx2.get("warped").shape[1], 400 * s, delta=1)

    def test_homography_requires_height(self):
        ctx, cam = scene_ctx(height=None)
        ctx.set("corners_px", ManualCorners(cam)._corners(), "t")
        with self.assertRaises(ValueError):
            HomographyRectifier().process(ctx)

    def test_legacy_rectifier_uniform_scale(self):
        ctx, cam = scene_ctx()
        ctx.set("corners_px", ManualCorners(cam)._corners(), "t")
        LegacyEdgeLengthRectifier().process(ctx)
        sx, sy = ctx.get("target").scale_mm_per_px
        self.assertEqual(sx, sy)
        self.assertAlmostEqual(sx, 400.0 / ctx.get("warped").shape[1])


if __name__ == "__main__":
    unittest.main()
