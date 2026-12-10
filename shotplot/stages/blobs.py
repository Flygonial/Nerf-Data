"""Blob extractors: mask -> Blob list."""
import math

import cv2 as cv
import numpy as np

from shotplot.domain import Blob
from shotplot.parameters import Parameter, ParameterSet
from shotplot.stages.base import BlobExtractor
from shotplot.viz import draw_blobs


class ContourBlobExtractor(BlobExtractor):
    def __init__(self):
        super().__init__()
        self.params = ParameterSet("ContourBlobExtractor", [
            Parameter("min_area_px", "Minimum area", 20.0, kind="float", min=0,
                      units="px^2"),
            Parameter("min_area_rel", "Minimum area (relative to median)", 0.0,
                      kind="float", min=0, max=1),
        ])

    def process(self, ctx):
        contours, _ = cv.findContours(ctx.get("mask"), cv.RETR_EXTERNAL,
                                      cv.CHAIN_APPROX_SIMPLE)
        min_px = self.params.value("min_area_px")
        rel = self.params.value("min_area_rel")
        cand = [(c, cv.contourArea(c)) for c in contours]
        cand = [(c, a) for c, a in cand if a >= min_px]
        thresh = min_px
        if rel > 0 and cand:
            thresh = max(min_px, rel * float(np.median([a for _, a in cand])))
        items = []
        for c, a in cand:
            if a < thresh:
                continue
            m = cv.moments(c)
            if m["m00"] == 0:
                continue
            cx, cy = m["m10"] / m["m00"], m["m01"] / m["m00"]
            perim = cv.arcLength(c, True)
            circ = 4 * math.pi * a / (perim * perim) if perim > 0 else 0.0
            hull_a = cv.contourArea(cv.convexHull(c))
            sol = a / hull_a if hull_a > 0 else 0.0
            items.append((c, a, (cx, cy), circ, sol))
        items.sort(key=lambda t: (round(t[2][1]), round(t[2][0])))
        blobs = [Blob(i, c, a, cen, circ, sol)
                 for i, (c, a, cen, circ, sol) in enumerate(items)]
        ctx.set("blobs_raw", blobs, "ContourBlobExtractor")

    def preview(self, ctx):
        return draw_blobs(ctx.get("mask"), ctx.get("blobs_raw"))
