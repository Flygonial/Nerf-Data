"""Rectifiers: warp the photo to a top-down view of the target."""
import cv2 as cv
import numpy as np

from shotplot.domain import Target
from shotplot.geometry import auto_px_per_mm, homography_to_mm, legacy_four_point_transform
from shotplot.parameters import Parameter, ParameterSet
from shotplot.stages.base import Rectifier


class LegacyEdgeLengthRectifier(Rectifier):
    def process(self, ctx):
        corners = ctx.get("corners_px")
        spec = ctx.get("target_spec")
        w_mm = spec["width_mm"]
        warped = legacy_four_point_transform(
            ctx.get("image"), np.asarray(corners).reshape(4, 2).astype(np.int32))
        s = w_mm / warped.shape[1]
        ctx.set("warped", warped, "LegacyEdgeLengthRectifier")
        ctx.set("target", Target(corners, w_mm, spec.get("height_mm"), (s, s)),
                "LegacyEdgeLengthRectifier")

    def preview(self, ctx):
        return ctx.get("warped")


class HomographyRectifier(Rectifier):
    def __init__(self, px_per_mm=None):
        super().__init__()
        self.params = ParameterSet("HomographyRectifier", [
            Parameter("px_per_mm", "Pixels per mm", px_per_mm, kind="float",
                      min=0.01, units="px/mm", allow_none=True,
                      description="None = automatic from the longest edges")])

    def process(self, ctx):
        corners = ctx.get("corners_px")
        spec = ctx.get("target_spec")
        w_mm, h_mm = spec["width_mm"], spec.get("height_mm")
        if h_mm is None:
            raise ValueError("target height required for HomographyRectifier")
        s = self.params["px_per_mm"].value
        if s is None:
            s = auto_px_per_mm(corners, w_mm, h_mm)
        M = np.diag([s, s, 1.0]) @ homography_to_mm(corners, w_mm, h_mm)
        size = (round(w_mm * s), round(h_mm * s))
        warped = cv.warpPerspective(ctx.get("image"), M, size)
        ctx.set("warped", warped, "HomographyRectifier")
        ctx.set("target", Target(corners, w_mm, h_mm, (1 / s, 1 / s)),
                "HomographyRectifier")

    def preview(self, ctx):
        return ctx.get("warped")
