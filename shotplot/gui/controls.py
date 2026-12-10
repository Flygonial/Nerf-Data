"""Slider definitions bound to pipeline stage parameters (no GUI imports)."""
from dataclasses import dataclass
from typing import Callable

from shotplot.stages.base import Stage

_H_MAX = 179


def hsv_ranges(h_min: int, h_max: int, s_min: int, v_min: int) -> list:
    """One HSV range, or two that wrap through hue 179/0 when h_min > h_max."""
    if h_min <= h_max:
        return [((h_min, s_min, v_min), (h_max, 255, 255))]
    return [((h_min, s_min, v_min), (_H_MAX, 255, 255)),
            ((0, s_min, v_min), (h_max, 255, 255))]


def read_hsv(ranges) -> tuple:
    """Inverse of hsv_ranges: (h_min, h_max, s_min, v_min)."""
    lo0, hi0 = ranges[0]
    if (len(ranges) == 2 and hi0[0] == _H_MAX and ranges[1][0][0] == 0):
        h_max = ranges[1][1][0]
    else:
        h_max = hi0[0]
    return (lo0[0], h_max, lo0[1], lo0[2])


@dataclass(frozen=True)
class SliderSpec:
    key: str
    label: str
    group: str
    role: str
    minimum: float
    maximum: float
    step: float
    get: Callable[[Stage], float]
    set: Callable[[Stage, float], None]


def _hsv_slider(key, label, index, maximum):
    def get(stage):
        return read_hsv(stage.params.value("ranges"))[index]

    def set_(stage, value):
        parts = list(read_hsv(stage.params.value("ranges")))
        parts[index] = int(round(value))
        stage.params["ranges"].set(hsv_ranges(*parts))

    return SliderSpec(key, label, "Dot colour", "segment", 0, maximum, 1, get, set_)


def _param_slider(key, label, maximum, step):
    return SliderSpec(key, label, "Dot size filter", "blobs", 0, maximum, step,
                      lambda stage: stage.params.value(key),
                      lambda stage, value: stage.params[key].set(value))


SLIDERS = (
    _hsv_slider("hue_min", "Hue min", 0, 179),
    _hsv_slider("hue_max", "Hue max", 1, 179),
    _hsv_slider("sat_min", "Saturation min", 2, 255),
    _hsv_slider("val_min", "Value min", 3, 255),
    _param_slider("min_area_px", "Min area (px²)", 1000, 5),
    _param_slider("min_area_rel", "Min area vs median", 1, 0.05),
)

_BY_KEY = {s.key: s for s in SLIDERS}


def slider(key: str) -> SliderSpec:
    return _BY_KEY[key]
