"""Corner providers: manual and automatic contour detection."""
import cv2 as cv

from shotplot.geometry import order_points
from shotplot.parameters import Parameter, ParameterSet, PointParameter
from shotplot.stages.base import CornerProvider
from shotplot.viz import draw_outline


class ManualCorners(CornerProvider):
    def __init__(self, corners=((0, 0), (1, 0), (1, 1), (0, 1))):
        super().__init__()
        self.params = ParameterSet("ManualCorners", [
            PointParameter(f"corner_{i}", f"Corner {i + 1}", tuple(corners[i]))
            for i in range(4)])

    def _corners(self):
        return order_points([self.params[f"corner_{i}"].value for i in range(4)])

    def process(self, ctx):
        ctx.set("corners_px", self._corners(), "ManualCorners")

    def preview(self, ctx):
        return draw_outline(ctx.get("image"), ctx.get("corners_px"))


class ContourCorners(CornerProvider):
    def __init__(self, blur_ksize=5, canny_low=250, canny_high=255,
                 n_candidates=5, approx_eps_frac=0.02):
        super().__init__()
        self.params = ParameterSet("ContourCorners", [
            Parameter("blur_ksize", "Blur kernel", blur_ksize, kind="int", min=1, step=2),
            Parameter("canny_low", "Canny low", canny_low, kind="int", min=0, max=255),
            Parameter("canny_high", "Canny high", canny_high, kind="int", min=0, max=255),
            Parameter("n_candidates", "Candidate contours", n_candidates, kind="int", min=1),
            Parameter("approx_eps_frac", "Approx epsilon fraction", approx_eps_frac,
                      kind="float", min=0.001, max=0.2, step=0.005),
        ])

    def _edges(self, image):
        p = self.params
        k = p["blur_ksize"].value
        if k % 2 == 0:
            k += 1
        hsv = cv.cvtColor(image, cv.COLOR_BGR2HSV)
        blurred = cv.GaussianBlur(hsv, (k, k), 0)
        return cv.Canny(blurred, p["canny_low"].value, p["canny_high"].value)

    def process(self, ctx):
        edges = self._edges(ctx.get("image"))
        cnts, _ = cv.findContours(edges.copy(), cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)
        cnts = sorted(cnts, key=cv.contourArea, reverse=True)[
            :self.params["n_candidates"].value]
        eps = self.params["approx_eps_frac"].value
        for c in cnts:
            approx = cv.approxPolyDP(c, eps * cv.arcLength(c, True), True)
            if len(approx) == 4:
                ctx.set("corners_px", order_points(approx.reshape(4, 2)), "ContourCorners")
                return
        raise RuntimeError("no 4-corner target found")

    def preview(self, ctx):
        return self._edges(ctx.get("image"))
