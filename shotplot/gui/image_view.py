"""Canvas that shows an image fitted to the view, with corner markers."""
from __future__ import annotations

import base64
import tkinter as tk
from typing import Callable

import cv2 as cv
import numpy as np

from shotplot.gui import theme

Fit = tuple  # (scale, off_x, off_y)


def fit_transform(img_w: int, img_h: int, view_w: int, view_h: int) -> Fit:
    """Uniform scale that fits the image in the view, centred."""
    s = min(view_w / img_w, view_h / img_h)
    return (s, (view_w - img_w * s) / 2, (view_h - img_h * s) / 2)


def view_to_image(x, y, fit: Fit, img_w: int, img_h: int):
    s, ox, oy = fit
    ix, iy = (x - ox) / s, (y - oy) / s
    if 0 <= ix < img_w and 0 <= iy < img_h:
        return (ix, iy)
    return None


def image_to_view(x, y, fit: Fit):
    s, ox, oy = fit
    return (x * s + ox, y * s + oy)


def fit_image(img: np.ndarray, view_w: int, view_h: int):
    """Resize img to fit the view (BGR out) and return it with its Fit."""
    if img.ndim == 2:
        img = cv.cvtColor(img, cv.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    fit = fit_transform(w, h, view_w, view_h)
    size = (max(1, round(w * fit[0])), max(1, round(h * fit[0])))
    interp = cv.INTER_AREA if fit[0] < 1 else cv.INTER_LINEAR
    return cv.resize(img, size, interpolation=interp), fit


class ImageView(tk.Canvas):
    _MARK_R = 6

    def __init__(self, master, on_click: Callable[[float, float], None], **kw):
        kw.setdefault("background", theme.BG)
        kw.setdefault("highlightthickness", 0)
        super().__init__(master, **kw)
        self._on_click = on_click
        self._img: np.ndarray | None = None
        self._corners: list = []
        self._fit: Fit | None = None
        self._photo: tk.PhotoImage | None = None
        self._pending = None
        self.bind("<Configure>", self._on_configure)
        self.bind("<Button-1>", self._on_button)

    def show(self, img: np.ndarray | None, corners=()) -> None:
        self._img, self._corners = img, list(corners)
        self._redraw()

    def _on_configure(self, _event) -> None:
        if self._pending is not None:
            self.after_cancel(self._pending)
        self._pending = self.after(100, self._redraw)

    def _on_button(self, event) -> None:
        if self._img is None or self._fit is None:
            return
        h, w = self._img.shape[:2]
        pt = view_to_image(event.x, event.y, self._fit, w, h)
        if pt is not None:
            self._on_click(*pt)

    def _redraw(self) -> None:
        self._pending = None
        self.delete("all")
        vw, vh = self.winfo_width(), self.winfo_height()
        if self._img is None or vw < 2 or vh < 2:
            self._fit = None
            self.create_text(vw / 2, vh / 2, text="No image", fill=theme.MUTED,
                             font=theme.FONT_UI)
            return
        small, self._fit = fit_image(self._img, vw, vh)
        ok, png = cv.imencode(".png", small)
        if not ok:
            return
        self._photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        self.create_image(round(self._fit[1]), round(self._fit[2]), anchor="nw",
                          image=self._photo)
        self._draw_corners()

    def _draw_corners(self) -> None:
        pts = [image_to_view(x, y, self._fit) for x, y in self._corners]
        segments = list(zip(pts, pts[1:]))
        if len(pts) == 4:
            segments.append((pts[3], pts[0]))
        for a, b in segments:
            self.create_line(*a, *b, fill=theme.ACCENT, width=2)
        r = self._MARK_R
        for i, (x, y) in enumerate(pts):
            self.create_oval(x - r, y - r, x + r, y + r, fill=theme.ACCENT,
                             outline="white", width=2)
            self.create_text(x + r + 8, y - r - 6, text=str(i + 1), fill=theme.ACCENT,
                             font=theme.FONT_SECTION)
