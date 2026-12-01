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


def draw_group(warped, group, target):
    """Return a BGR copy of warped with the group centroid, ES segment and
    CEP / R95 circles (mm converted to px with the target scale)."""
    out = warped.copy()
    if out.ndim == 2:
        out = cv.cvtColor(out, cv.COLOR_GRAY2BGR)
    if group.n < 1:
        return out
    px_per_mm = 1.0 / target.scale_mm_per_px[0]
    c = np.array([s.xy_px for s in group.shots], dtype=float).mean(axis=0)
    centre = (int(round(c[0])), int(round(c[1])))
    if group.n >= 2:
        i, j = np.unravel_index(np.argmax(group.pairwise_mm()), (group.n, group.n))
        p, q = group.shots[i].xy_px, group.shots[j].xy_px
        cv.line(out, (int(p[0]), int(p[1])), (int(q[0]), int(q[1])), (0, 255, 255), 2,
                cv.LINE_AA)
    for value, color in ((group.cep(), (0, 200, 0)), (group.r95(), (0, 0, 255))):
        if value is not None:
            cv.circle(out, centre, max(1, int(round(value * px_per_mm))), color, 2,
                      cv.LINE_AA)
    cv.drawMarker(out, centre, (255, 0, 255), cv.MARKER_CROSS, 14, 2)
    return out
