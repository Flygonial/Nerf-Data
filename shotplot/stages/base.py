"""Stage base class and role base classes."""
from abc import ABC, abstractmethod
from typing import ClassVar, Optional

import numpy as np

from shotplot.parameters import ParameterSet

ROLES = ["source", "corners", "rectify", "segment", "blobs", "count", "shots"]


class Stage(ABC):
    role: ClassVar[str]
    REQUIRES: ClassVar[tuple] = ()
    PROVIDES: ClassVar[tuple] = ()

    def __init__(self):
        self.params = ParameterSet(type(self).__name__, [])
        self.enabled = True

    @abstractmethod
    def process(self, ctx) -> None:
        ...

    def preview(self, ctx) -> Optional[np.ndarray]:
        return None

    def to_json(self) -> dict:
        return {"strategy": type(self).__name__, "params": self.params.to_json()}


class ImageSource(Stage):
    role = "source"
    PROVIDES = ("image",)


class CornerProvider(Stage):
    role = "corners"
    REQUIRES = ("image",)
    PROVIDES = ("corners_px",)


class Rectifier(Stage):
    role = "rectify"
    REQUIRES = ("image", "corners_px", "target_spec")
    PROVIDES = ("warped", "target")


class HitSegmenter(Stage):
    role = "segment"
    REQUIRES = ("warped",)
    PROVIDES = ("mask",)


class BlobExtractor(Stage):
    role = "blobs"
    REQUIRES = ("mask",)
    PROVIDES = ("blobs_raw",)


class HitCounter(Stage):
    role = "count"
    REQUIRES = ("blobs_raw",)
    PROVIDES = ("blobs", "ref_area")


class ShotBuilder(Stage):
    role = "shots"
    REQUIRES = ("blobs", "target")
    PROVIDES = ("group",)
