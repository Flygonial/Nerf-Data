import unittest

import cv2 as cv
import numpy as np

from shotplot.context import Context
from shotplot.gui.controls import (COLOR_PRESETS, CUSTOM, SLIDERS, hsv_ranges, matching_preset,
                                   preset_values, read_hsv, slider)
from shotplot.stages.blobs import ContourBlobExtractor
from shotplot.stages.segment import HSVColorSegmenter


class TestHsv(unittest.TestCase):
    def test_plain_range(self):
        self.assertEqual(hsv_ranges(100, 135, 60, 60), [((100, 60, 60), (135, 255, 255))])

    def test_red_wraps(self):
        self.assertEqual(hsv_ranges(170, 10, 80, 80),
                         [((170, 80, 80), (179, 255, 255)), ((0, 80, 80), (10, 255, 255))])

    def test_read_roundtrip(self):
        for args in [(100, 135, 60, 60), (170, 10, 80, 80)]:
            self.assertEqual(read_hsv(hsv_ranges(*args)), args)


class TestSliders(unittest.TestCase):
    def test_keys_in_order(self):
        self.assertEqual([s.key for s in SLIDERS],
                         ["hue_min", "hue_max", "sat_min", "val_min",
                          "min_area_px", "min_area_rel"])

    def test_defaults_within_bounds(self):
        stages = {"segment": HSVColorSegmenter(), "blobs": ContourBlobExtractor()}
        for s in SLIDERS:
            self.assertTrue(s.minimum <= s.get(stages[s.role]) <= s.maximum, s.key)

    def test_set_hue_min_rewrites_ranges(self):
        seg = HSVColorSegmenter()
        slider("hue_min").set(seg, 90)
        self.assertEqual(seg.params.value("ranges"), [((90, 60, 60), (135, 255, 255))])

    def test_set_hue_min_above_max_wraps(self):
        seg = HSVColorSegmenter()
        slider("hue_min").set(seg, 170)
        self.assertEqual(len(seg.params.value("ranges")), 2)

    def test_set_min_area(self):
        blobs = ContourBlobExtractor()
        slider("min_area_px").set(blobs, 55)
        self.assertEqual(blobs.params.value("min_area_px"), 55.0)


if __name__ == "__main__":
    unittest.main()


# Marker colours as a video editor draws them (BGR), plus darker and paler shades.
SWATCHES = {
    "blue": (255, 0, 0),
    "red": (0, 0, 255),
    "green": (0, 200, 0),
    "magenta": (255, 0, 255),
    "cyan": (255, 255, 0),
}


def shades(bgr):
    base = np.array(bgr, float)
    return [tuple(int(c) for c in v) for v in
            (base, base * 0.7, base * 0.8 + 255 * 0.2)]  # pure, darker, paler


def mask_fraction(preset_key, bgr):
    """Share of a solid swatch the preset's colour range picks up."""
    seg = HSVColorSegmenter()
    for key, value in preset_values(preset_key).items():
        slider(key).set(seg, value)
    ctx = Context()
    ctx.set("warped", np.full((20, 20, 3), bgr, np.uint8), "test")
    seg.process(ctx)
    return np.count_nonzero(ctx.get("mask")) / ctx.get("mask").size


class TestColorPresets(unittest.TestCase):
    def test_preset_list(self):
        self.assertEqual([p.key for p in COLOR_PRESETS],
                         ["blue", "red", "green", "magenta", "cyan"])
        self.assertEqual(COLOR_PRESETS[0].label, "Blue")

    def test_blue_is_the_segmenter_default(self):
        defaults = {s.key: s.get(HSVColorSegmenter()) for s in SLIDERS if s.role == "segment"}
        self.assertEqual(preset_values("blue"), defaults)

    def test_values_cover_colour_sliders_only(self):
        self.assertEqual(set(preset_values("red")), {"hue_min", "hue_max", "sat_min", "val_min"})
        self.assertEqual(preset_values("red")["hue_min"], 170)
        self.assertEqual(preset_values("red")["hue_max"], 10)

    def test_each_preset_detects_its_colour(self):
        for key, bgr in SWATCHES.items():
            for shade in shades(bgr):
                with self.subTest(preset=key, shade=shade):
                    self.assertEqual(mask_fraction(key, shade), 1.0)

    def test_presets_ignore_other_colours_and_paper(self):
        others = dict(SWATCHES, white=(255, 255, 255), grey=(90, 90, 90), black=(0, 0, 0))
        for key in SWATCHES:
            for name, bgr in others.items():
                if name == key:
                    continue
                with self.subTest(preset=key, colour=name):
                    self.assertEqual(mask_fraction(key, bgr), 0.0)

    def test_matching_preset(self):
        self.assertEqual(matching_preset(preset_values("green")), "green")
        changed = dict(preset_values("green"), sat_min=81)
        self.assertEqual(matching_preset(changed), CUSTOM)
        self.assertEqual(CUSTOM, "custom")
