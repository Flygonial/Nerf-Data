"""Corner ordering, rectification and scale helpers."""
import cv2 as cv
import numpy as np


def order_points(pts):
    """Return pts as (4,2) float32 in tl, tr, br, bl order (pyimagesearch rule)."""
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 2 or pts.shape != (4, 2):
        raise ValueError(f"expected 4 points of shape (4, 2), got {pts.shape}")
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    idx = [np.argmin(s), np.argmin(diff), np.argmax(s), np.argmax(diff)]
    if len(set(int(i) for i in idx)) != 4:
        raise ValueError("ambiguous corners: two corners map to the same point "
                         "(target rotated about 45 degrees?)")
    rect = pts[idx].astype("float32")
    x, y = rect[:, 0].astype(np.float64), rect[:, 1].astype(np.float64)
    area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
    if area < 1.0:
        raise ValueError("degenerate corners: polygon area below 1 px^2")
    return rect


def legacy_four_point_transform(image, pts):
    """Behaviour-identical copy of the old script's four_point_transform."""
    rect = order_points(pts)
    (tl, tr, br, bl) = rect
    widthA = np.sqrt(((br[0] - bl[0]) ** 2) + ((br[1] - bl[1]) ** 2))
    widthB = np.sqrt(((tr[0] - tl[0]) ** 2) + ((tr[1] - tl[1]) ** 2))
    maxWidth = max(int(widthA), int(widthB))
    heightA = np.sqrt(((tr[0] - br[0]) ** 2) + ((tr[1] - br[1]) ** 2))
    heightB = np.sqrt(((tl[0] - bl[0]) ** 2) + ((tl[1] - bl[1]) ** 2))
    maxHeight = max(int(heightA), int(heightB))
    dst = np.array([
        [0, 0],
        [maxWidth - 1, 0],
        [maxWidth - 1, maxHeight - 1],
        [0, maxHeight - 1]], dtype="float32")
    M = cv.getPerspectiveTransform(rect, dst)
    return cv.warpPerspective(image, M, (maxWidth, maxHeight))


def auto_px_per_mm(corners_px, width_mm, height_mm=None):
    """Pixels per mm from the longest measured edges of the ordered corners."""
    tl, tr, br, bl = order_points(corners_px).astype(np.float64)
    top = np.linalg.norm(tr - tl)
    bottom = np.linalg.norm(br - bl)
    scale = max(top, bottom) / width_mm
    if height_mm is not None:
        left = np.linalg.norm(bl - tl)
        right = np.linalg.norm(br - tr)
        scale = max(scale, max(left, right) / height_mm)
    return float(scale)


def homography_to_mm(corners_px, width_mm, height_mm):
    """3x3 matrix mapping ordered corners to (0,0),(W,0),(W,H),(0,H) in mm."""
    rect = order_points(corners_px)
    dst = np.array([[0, 0], [width_mm, 0], [width_mm, height_mm], [0, height_mm]],
                   dtype=np.float32)
    return cv.getPerspectiveTransform(rect, dst).astype(np.float64)
