"""Canvas that shows an image fitted to the view, with corner markers."""
from __future__ import annotations

import base64
import tkinter as tk
from typing import Callable

import cv2 as cv
import numpy as np

from shotplot.gui import theme
from shotplot.gui.zoom import STEP, fit_transform, render_view, zoom_at

Fit = tuple  # (scale, off_x, off_y)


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
    """Shows an image fitted to the canvas. Scrolling zooms in at the cursor
    (never out past the fitted view); clicks report full-image coordinates."""
    _MARK_R = 6

    def __init__(self, master, on_click: Callable[[float, float], None], **kw):
        kw.setdefault("background", theme.BG)
        kw.setdefault("highlightthickness", 0)
        kw.setdefault("cursor", "crosshair")
        super().__init__(master, **kw)
        self._on_click = on_click
        self._img: np.ndarray | None = None
        self._corners: list = []
        self._fit: Fit | None = None     # the view as last drawn
        self._zoom: Fit | None = None    # None: the default fitted view
        self._photo: tk.PhotoImage | None = None
        self._pending = None
        self.bind("<Configure>", self._on_configure)
        self.bind("<Button-1>", self._on_button)
        self.bind("<MouseWheel>", self._on_wheel)    # Windows, macOS
        self.bind("<Button-4>", self._on_wheel)      # Linux scroll up
        self.bind("<Button-5>", self._on_wheel)      # Linux scroll down

    @property
    def view(self) -> Fit | None:
        """(scale, off_x, off_y) currently shown, None without an image."""
        return self._fit

    def show(self, img: np.ndarray | None, corners=()) -> None:
        if img is not self._img:  # a new photo or step preview: back to the fitted view
            self._zoom = None
        self._img, self._corners = img, list(corners)
        self._redraw()

    def _size(self) -> tuple[int, int]:
        # Before the canvas is on screen Tk reports 1x1; use its requested size then.
        w, h = self.winfo_width(), self.winfo_height()
        if w < 2 or h < 2:
            w, h = self.winfo_reqwidth(), self.winfo_reqheight()
        return w, h

    def _on_configure(self, _event) -> None:
        self._zoom = None  # the fitted view changes with the canvas size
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

    def _on_wheel(self, event) -> None:
        if self._img is None or self._fit is None:
            return
        if event.num in (4, 5):
            notches = 1 if event.num == 4 else -1
        elif abs(event.delta) >= 120:
            notches = event.delta / 120
        else:  # macOS reports small deltas
            notches = 1 if event.delta > 0 else -1 if event.delta < 0 else 0
        if not notches:
            return
        h, w = self._img.shape[:2]
        vw, vh = self._size()
        new = zoom_at(self._fit, STEP ** notches, event.x, event.y, w, h, vw, vh)
        self._zoom = None if new == fit_transform(w, h, vw, vh) else new
        self._redraw()

    def _redraw(self) -> None:
        self._pending = None
        self.delete("all")
        vw, vh = self._size()
        if self._img is None or vw < 2 or vh < 2:
            self._fit = None
            self.create_text(vw / 2, vh / 2, text="No image", fill=theme.MUTED,
                             font=theme.FONT_UI)
            return
        h, w = self._img.shape[:2]
        self._fit = self._zoom or fit_transform(w, h, vw, vh)
        drawn = render_view(self._img, self._fit, vw, vh)
        if drawn is None:
            return
        patch, x, y = drawn
        ok, png = cv.imencode(".png", patch)
        if not ok:
            return
        self._photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        self.create_image(x, y, anchor="nw", image=self._photo)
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
