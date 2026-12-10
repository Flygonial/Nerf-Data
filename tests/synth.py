"""Synthetic scene generator shared by stage tests."""
import cv2 as cv
import numpy as np


def make_scene(width_mm=400, height_mm=300, px_per_mm=2.0, dots_mm=(),
               dot_radius_mm=5.0, dot_bgr=(255, 0, 0),
               camera_corners=((100, 80), (950, 120), (900, 700), (130, 650)),
               canvas=(1000, 800)):
    """White paper with dots (drawn in rectified space), warped into a grey
    camera canvas of size (w, h). Returns (image, camera_corners)."""
    w, h = round(width_mm * px_per_mm), round(height_mm * px_per_mm)
    paper = np.full((h, w, 3), 255, np.uint8)
    r = round(dot_radius_mm * px_per_mm)
    for x, y in dots_mm:
        cv.circle(paper, (round(x * px_per_mm), round(y * px_per_mm)), r,
                  tuple(int(c) for c in dot_bgr), -1, cv.LINE_8)
    src = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
    dst = np.array(camera_corners, np.float32)
    M = cv.getPerspectiveTransform(src, dst)
    image = np.full((canvas[1], canvas[0], 3), 90, np.uint8)
    warped = cv.warpPerspective(paper, M, canvas, flags=cv.INTER_LINEAR)
    mask = cv.warpPerspective(np.full((h, w), 255, np.uint8), M, canvas)
    image[mask > 0] = warped[mask > 0]
    return image, [tuple(c) for c in camera_corners]
