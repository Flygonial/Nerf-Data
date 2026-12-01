import unittest

import cv2 as cv
import numpy as np

from shotplot.context import Context
from shotplot.domain import Blob
from shotplot.stages.blobs import ContourBlobExtractor
from shotplot.stages.corners import ManualCorners
from shotplot.stages.counting import (ArithmeticSeriesCounter, ManualOverrideCounter,
                                      RoundedAreaCounter)
from shotplot.stages.rectify import HomographyRectifier
from shotplot.stages.segment import HSVColorSegmenter
from shotplot.stages.shots import DefaultShotBuilder
from tests.synth import make_scene

SPEC = {"width_mm": 400.0, "height_mm": 300.0, "range_mm": 10000.0}
RED = (0, 0, 255)
GREEN = (0, 255, 0)


def warped_ctx(dots, px_per_mm=3.0, dot_bgr=(255, 0, 0)):
    img, corners = make_scene(dots_mm=dots, dot_radius_mm=5, dot_bgr=dot_bgr)
    ctx = Context()
    ctx.set("image", img, "t")
    ctx.set("target_spec", SPEC, "t")
    ManualCorners(corners).process(ctx)
    HomographyRectifier(px_per_mm=px_per_mm).process(ctx)
    return ctx


def run_to_blobs(ctx, segmenter=None):
    (segmenter or HSVColorSegmenter()).process(ctx)
    ContourBlobExtractor().process(ctx)
    return ctx.get("blobs_raw")


class TestDetection(unittest.TestCase):
    def test_segment_finds_blue_only(self):
        ctx = warped_ctx([(100, 100)])
        w = ctx.get("warped").copy()
        cv.circle(w, (900, 600), 15, RED, -1)
        ctx.set("warped", w, "t")
        HSVColorSegmenter().process(ctx)
        m = ctx.get("mask")
        self.assertEqual(m[600, 900], 0)
        self.assertEqual(m[300, 300], 255)

    def test_segment_red_wrap(self):
        ctx = warped_ctx([(100, 100)], dot_bgr=RED)
        seg = HSVColorSegmenter()
        seg.params.update(ranges=[((0, 80, 80), (10, 255, 255)),
                                  ((170, 80, 80), (179, 255, 255))])
        self.assertEqual(len(run_to_blobs(ctx, seg)), 1)

    def test_blob_ids_stable(self):
        dots = [(50, 50), (200, 60), (120, 150), (300, 250), (60, 240)]
        b0 = run_to_blobs(warped_ctx(dots))
        b1 = run_to_blobs(warped_ctx([(x + 1 / 3, y + 1 / 3) for x, y in dots]))
        self.assertEqual(len(b0), 5)
        self.assertEqual(len(b1), 5)
        for a, b in zip(b0, b1):
            self.assertEqual(a.id, b.id)
            self.assertLess(np.hypot(a.centroid_px[0] - b.centroid_px[0],
                                     a.centroid_px[1] - b.centroid_px[1]), 3.0)

    def test_rounded_counter_overlap(self):
        r = 5.0
        d = 1.4 * r  # 30% overlap
        dots = [(40, 40), (140, 40), (240, 40), (340, 40), (40, 250),
                (100, 150), (100 + d, 150), (250, 150), (250 + d, 150)]
        ctx = warped_ctx(dots)
        self.assertEqual(len(run_to_blobs(ctx)), 7)
        RoundedAreaCounter().process(ctx)
        self.assertEqual(sum(b.n_hits for b in ctx.get("blobs")), 9)

    def test_series_counter_matches_old_loop(self):
        areas = [100.0, 100.0, 190.0, 290.0]
        raw = [Blob(i, np.zeros((1, 1, 2), np.int32), a, (float(i), 0.0), 1.0, 1.0)
               for i, a in enumerate(areas)]
        ctx = Context()
        ctx.set("blobs_raw", raw, "t")
        ArithmeticSeriesCounter().process(ctx)
        got = [b.n_hits for b in ctx.get("blobs")]
        ref, l, m = min(areas), 0.9, 0.95
        exp = []
        for area in areas:
            n = 1
            while area > (l + m * n) * ref and n <= 50:
                n += 1
            if area <= (l + m * (n - 1)) * ref and n != 1:
                n -= 1
            exp.append(n)
        self.assertEqual(exp, [1, 1, 2, 3])
        self.assertEqual(got, exp)
        self.assertTrue(all(b.n_hits == 1 for b in raw))  # inputs untouched
        self.assertEqual(ctx.get("ref_area"), 100.0)

    def test_override(self):
        ctx = warped_ctx([(100, 100), (250, 200)])
        run_to_blobs(ctx)
        c = ManualOverrideCounter(ArithmeticSeriesCounter(), {0: 3})
        c.process(ctx)
        self.assertEqual(ctx.get("blobs")[0].effective_hits, 3)
        self.assertEqual(ctx.get("blobs")[1].effective_hits, 1)
        c.params.update(overrides={1: 0})
        c.process(ctx)
        DefaultShotBuilder().process(ctx)
        g = ctx.get("group")
        self.assertEqual(g.n, 1)
        self.assertEqual(g.shots[0].blob_id, 0)
        self.assertIsNone(ctx.get("blobs_raw")[0].n_hits_override)
        self.assertEqual(c.to_json()["inner"]["strategy"], "ArithmeticSeriesCounter")

    def test_shots_in_mm(self):
        dots = [(60, 50), (300, 80), (150, 220)]
        ctx = warped_ctx(dots)
        run_to_blobs(ctx)
        ArithmeticSeriesCounter().process(ctx)
        DefaultShotBuilder().process(ctx)
        g = ctx.get("group")
        self.assertEqual(g.n, 3)
        for p in g.xy_mm:
            self.assertLess(min(np.hypot(*(p - np.array(d))) for d in dots), 1.0)

    def test_integer_centroids(self):
        ctx = warped_ctx([(60, 50)])
        run_to_blobs(ctx)
        ArithmeticSeriesCounter().process(ctx)
        DefaultShotBuilder(integer_centroids=True).process(ctx)
        s = ctx.get("group").shots[0]
        self.assertTrue(all(isinstance(v, int) for v in s.xy_px))
        self.assertAlmostEqual(s.xy_mm[0],
                               s.xy_px[0] * ctx.get("target").scale_mm_per_px[0])

    def test_no_blobs_empty_group(self):
        ctx = warped_ctx([(100, 100)], dot_bgr=GREEN)
        run_to_blobs(ctx)
        for counter in (ArithmeticSeriesCounter(), RoundedAreaCounter()):
            counter.process(ctx)
            self.assertEqual(ctx.get("blobs"), [])
            self.assertIsNone(ctx.get("ref_area"))
            DefaultShotBuilder().process(ctx)
            self.assertEqual(ctx.get("group").n, 0)

    def test_previews(self):
        ctx = warped_ctx([(100, 100)])
        seg, ext = HSVColorSegmenter(), ContourBlobExtractor()
        seg.process(ctx)
        self.assertEqual(seg.preview(ctx).ndim, 3)
        ext.process(ctx)
        self.assertEqual(ext.preview(ctx).ndim, 3)
        c = ArithmeticSeriesCounter()
        c.process(ctx)
        self.assertEqual(c.preview(ctx).shape, ctx.get("warped").shape)


if __name__ == "__main__":
    unittest.main()
