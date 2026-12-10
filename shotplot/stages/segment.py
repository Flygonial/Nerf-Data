"""Hit segmenters: warped image -> binary mask."""
import cv2 as cv
import numpy as np

from shotplot.parameters import ColorRangeListParameter, Parameter, ParameterSet
from shotplot.stages.base import HitSegmenter

DEFAULT_BLUE = [((100, 60, 60), (135, 255, 255))]


class HSVColorSegmenter(HitSegmenter):
    def __init__(self):
        super().__init__()
        self.params = ParameterSet("HSVColorSegmenter", [
            ColorRangeListParameter("ranges", "HSV ranges", DEFAULT_BLUE,
                                    description="Union of (lower, upper) HSV ranges"),
            Parameter("kernel_size", "Kernel size", 3, kind="int", min=1, max=31,
                      units="px"),
            Parameter("open_iters", "Open iterations", 1, kind="int", min=0, max=20),
            Parameter("close_iters", "Close iterations", 1, kind="int", min=0, max=20),
        ])

    def process(self, ctx):
        hsv = cv.cvtColor(ctx.get("warped"), cv.COLOR_BGR2HSV)
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for lo, hi in self.params.value("ranges"):
            mask = cv.bitwise_or(
                mask, cv.inRange(hsv, np.array(lo, np.uint8), np.array(hi, np.uint8)))
        k = self.params.value("kernel_size")
        kernel = np.ones((k, k), np.uint8)
        oi, ci = self.params.value("open_iters"), self.params.value("close_iters")
        if oi:
            mask = cv.morphologyEx(mask, cv.MORPH_OPEN, kernel, iterations=oi)
        if ci:
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, kernel, iterations=ci)
        ctx.set("mask", mask, "HSVColorSegmenter")

    def preview(self, ctx):
        return cv.cvtColor(ctx.get("mask"), cv.COLOR_GRAY2BGR)
