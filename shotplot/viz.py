"""Small drawing helpers (no GUI)."""
import cv2 as cv
import numpy as np


def fit_height(img, h=650):
    """Resize img to height h, preserving aspect ratio."""
    scale = h / img.shape[0]
    return cv.resize(img, (max(1, round(img.shape[1] * scale)), h))


def draw_outline(img, corners, color=(0, 255, 0), thickness=2):
    """Return a copy of img with the closed polygon through corners drawn."""
    out = img.copy()
    if out.ndim == 2:
        out = cv.cvtColor(out, cv.COLOR_GRAY2BGR)
    pts = np.asarray(corners).reshape(-1, 1, 2).astype(np.int32)
    cv.drawContours(out, [pts], -1, color, thickness)
    return out


def draw_blobs(mask_or_img, blobs, color=(0, 255, 0)):
    """Return a BGR copy with each blob's contour outlined and labelled 'id:n'."""
    out = mask_or_img.copy()
    if out.ndim == 2:
        out = cv.cvtColor(out, cv.COLOR_GRAY2BGR)
    for b in blobs:
        cv.drawContours(out, [b.contour], -1, color, 1)
        x, y = b.centroid_px
        cv.putText(out, f"{b.id}:{b.effective_hits}", (int(x) + 4, int(y) - 4),
                   cv.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv.LINE_AA)
    return out
