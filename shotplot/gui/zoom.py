"""Scroll-to-zoom maths for the image view (no GUI imports).

A view is (scale, off_x, off_y): view px = image px * scale + offset. The
default view is fit_transform; zooming never goes below it, and stops at
MAX_PX_PER_IMAGE_PX view pixels per image pixel. The web page (web/app.js)
mirrors zoom_at and clamp_pan; keep the two in step."""
from __future__ import annotations

import math

import cv2 as cv
import numpy as np

View = tuple  # (scale, off_x, off_y)

STEP = 1.25               # zoom factor per mouse-wheel notch
MAX_PX_PER_IMAGE_PX = 8.0  # zoom-in limit: one image pixel becomes 8 view pixels


def fit_transform(img_w: int, img_h: int, view_w: int, view_h: int) -> View:
    """Uniform scale that fits the image in the view, centred (the default view)."""
    s = min(view_w / img_w, view_h / img_h)
    return (s, (view_w - img_w * s) / 2, (view_h - img_h * s) / 2)


def clamp_pan(view: View, img_w: int, img_h: int, view_w: int, view_h: int) -> View:
    """On an axis where the image is larger than the view, keep it covering the
    view so no gap opens at an edge. An axis it doesn't fill is left alone, so
    the point under the cursor stays put (the empty margin just shifts)."""
    s, ox, oy = view

    def axis(off, img_len, view_len):
        spare = view_len - img_len * s
        if spare >= 0:
            return off
        return min(0.0, max(spare, off))

    return (s, axis(ox, img_w, view_w), axis(oy, img_h, view_h))


def zoom_at(view: View, factor: float, cx: float, cy: float,
            img_w: int, img_h: int, view_w: int, view_h: int) -> View:
    """Zoom by `factor` keeping the image point under (cx, cy) in place."""
    fit = fit_transform(img_w, img_h, view_w, view_h)
    s, ox, oy = view
    new_s = min(max(s * factor, fit[0]), max(fit[0], MAX_PX_PER_IMAGE_PX))
    if new_s <= fit[0]:
        return fit
    # Anchor: the image point under the cursor; off the image, the nearest point
    # of its edge, held where it is on screen now.
    ix = min(max((cx - ox) / s, 0.0), img_w)
    iy = min(max((cy - oy) / s, 0.0), img_h)
    ax, ay = ox + ix * s, oy + iy * s
    return clamp_pan((new_s, ax - ix * new_s, ay - iy * new_s), img_w, img_h, view_w, view_h)


def render_view(img: np.ndarray, view: View, view_w: int, view_h: int):
    """The part of `img` visible in the view, as (BGR patch, x, y) to draw at
    view position (x, y); None if nothing is visible. Shrinking averages pixels
    (INTER_AREA); enlarging shows them as sharp squares, for precise clicking."""
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s, ox, oy = view
    x0, y0 = max(0, math.floor(ox)), max(0, math.floor(oy))
    x1, y1 = min(view_w, math.ceil(ox + w * s)), min(view_h, math.ceil(oy + h * s))
    if x1 <= x0 or y1 <= y0:
        return None
    if s < 1:
        # Crop the visible part, then average it down.
        ix0, iy0 = max(0, math.floor((x0 - ox) / s)), max(0, math.floor((y0 - oy) / s))
        ix1, iy1 = min(w, math.ceil((x1 - ox) / s)), min(h, math.ceil((y1 - oy) / s))
        patch = cv.resize(img[iy0:iy1, ix0:ix1], (x1 - x0, y1 - y0), interpolation=cv.INTER_AREA)
    else:
        # Pixel centres: view pixel x samples image pixel floor((x + 0.5 - ox) / s).
        t = 0.5 * s - 0.5
        m = np.float32([[s, 0, ox - x0 + t], [0, s, oy - y0 + t]])
        patch = cv.warpAffine(img, m, (x1 - x0, y1 - y0), flags=cv.INTER_NEAREST,
                              borderMode=cv.BORDER_REPLICATE)
    return patch, x0, y0
