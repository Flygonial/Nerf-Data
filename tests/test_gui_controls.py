import unittest

from shotplot.gui.controls import SLIDERS, hsv_ranges, read_hsv, slider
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
