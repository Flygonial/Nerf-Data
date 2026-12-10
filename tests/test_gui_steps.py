import unittest

import numpy as np

from shotplot.context import Context
from shotplot.domain import Blob, Target
from shotplot.gui.steps import INSTR_CORNERS, STEPS


def step(role):
    return next(s for s in STEPS if s.role == role)


def blob(i, area, hits):
    return Blob(i, np.zeros((1, 1, 2), np.int32), area, (0.0, 0.0), 1.0, 1.0, n_hits=hits)


class TestSteps(unittest.TestCase):
    def test_roles_order(self):
        self.assertEqual([s.role for s in STEPS],
                         ["rectify", "segment", "blobs", "count", "shots"])

    def test_first_instruction_exact(self):
        self.assertEqual(INSTR_CORNERS,
                         "Select the 4 corners of the target. Hit [space] to undo")

    def test_rectify_summary(self):
        ctx = Context()
        ctx.set("warped", np.zeros((300, 400, 3), np.uint8), "t")
        ctx.set("target", Target(np.zeros((4, 2)), 200, 150, (0.5, 0.5)), "t")
        self.assertEqual(step("rectify").summarize(ctx),
                         ["Rectified: 400×300 px (2.00 px/mm)"])

    def test_segment_summary(self):
        mask = np.zeros((100, 100), np.uint8)
        mask[:10, :10] = 255
        ctx = Context()
        ctx.set("mask", mask, "t")
        self.assertEqual(step("segment").summarize(ctx), ["Colour mask: 1.0% of target"])

    def test_blobs_summary_empty(self):
        ctx = Context()
        ctx.set("blobs_raw", [], "t")
        self.assertEqual(step("blobs").summarize(ctx), ["Blobs: 0 found"])

    def test_blobs_summary_area_range(self):
        ctx = Context()
        ctx.set("blobs_raw", [blob(0, 210, 1), blob(1, 890.4, 1)], "t")
        self.assertEqual(step("blobs").summarize(ctx),
                         ["Blobs: 2 found (area 210–890 px²)"])

    def test_count_summary_lists_multi_hit_blobs(self):
        ctx = Context()
        ctx.set("blobs", [blob(0, 300, 1), blob(1, 600, 2)], "t")
        ctx.set("ref_area", 300.0, "t")
        self.assertEqual(step("count").summarize(ctx),
                         ["Hits: 3 in 2 blobs (reference dot 300 px²)", "  blob 1: 2 hits"])

    def test_count_summary_empty(self):
        ctx = Context()
        ctx.set("blobs", [], "t")
        ctx.set("ref_area", None, "t")
        self.assertEqual(step("count").summarize(ctx), ["Hits: 0"])


if __name__ == "__main__":
    unittest.main()
