"""Regenerate legacy baselines by running the OLD script (cv_nerf_accuracy_finder.py).

This script may import the old script's dependencies (skimage, imutils, sklearn,
matplotlib); shotplot/ may not. Run from anywhere: python tests/baselines/make_baselines.py
"""
import json
import os
import re
import sys
from pathlib import Path

import cv2 as cv

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

DBHC = "39.5DBHC"
RECORDS = {
    "t19_accufake_nitrofoam_fl_35ft_14bore": (
        "t19_accufake_nitrofoam_fl_35ft_14bore.jpg", 411,
        [(1095, 263), (1097, 565), (865, 564), (867, 254)]),
    "dbhc_14p5bore_50ft": (
        "39.5DBHC 50ft 14.5Bore.jpg", 558,
        [(271, 381), (729, 339), (716, 933), (263, 922)]),
    "dbhc_bcar_dzmax_50ft": (
        "39.5DBHC BCAR 50ft.jpg", 558,
        [(269, 374), (728, 327), (714, 924), (263, 914)]),
    "trion_6p5deg_4bcar_dzmax": (
        "6.5deg4BCARTrion.jpg", 558,
        [(324, 497), (598, 540), (598, 943), (312, 945)]),
    "lynx_5p5bcar_sfx6_dzmax": (
        "Lynx18in5.5BCARTest.jpg", 558,
        [(494, 98), (835, 174), (830, 549), (491, 546)]),
    "lynx_kury47_sfx3_dzmax": (
        "lynx47cmkuryv2.jpg", 558,
        [(574, 143), (891, 204), (905, 563), (564, 573)]),
}


def _sub_line(src: str, pattern: str, replacement: str) -> str:
    new, n = re.subn(pattern, lambda m: replacement, src, count=1, flags=re.M)
    if n != 1:
        raise RuntimeError(f"no active line matched {pattern!r}")
    return new


def run_legacy(source: str, image: Path, width: int, corners) -> dict:
    src = _sub_line(source, r"^coords = \[.*$", f"coords = {list(corners)!r}")
    src = _sub_line(src, r"^target_width = [^#\n]*", f"target_width = {width} ")
    src = _sub_line(src, r"^image = cv\.imread\(.*$",
                    f"image = cv.imread({str(image)!r})")
    cv.imshow = lambda *a, **k: None
    cv.waitKey = lambda *a, **k: -1
    cv.destroyAllWindows = lambda *a, **k: None
    g = {"__name__": "__main__", "__file__": str(ROOT / "cv_nerf_accuracy_finder.py")}
    old = os.getcwd()
    os.chdir(ROOT)
    try:
        exec(compile(src, "cv_nerf_accuracy_finder.py", "exec"), g)
    finally:
        os.chdir(old)
    return {
        "n": len(g["point_array"]),
        "centroid_mm": [float(v) for v in g["centroid"]],
        "es_mm": float(g["max_spread"]),
        "h_mm": float(g["max_horizontal_spread"]),
        "v_mm": float(g["max_vertical_spread"]),
        "mean_radius_mm": float(g["average_distance_to_center"]),
        "std_radii_mm": float(g["std_dev_distance"]),
    }


def main():
    source = (ROOT / "cv_nerf_accuracy_finder.py").read_text(encoding="utf-8")
    for rid, (image, width, corners) in RECORDS.items():
        base = run_legacy(source, ROOT / image, width, corners)
        (OUT / f"{rid}.json").write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
        print(rid, base)


if __name__ == "__main__":
    sys.exit(main())
