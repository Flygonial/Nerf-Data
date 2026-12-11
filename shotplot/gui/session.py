"""GUI controller: image, corners, target size and slider values driving a
Pipeline one step at a time (no GUI imports, so it is testable headless)."""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable

import cv2 as cv
import numpy as np

from shotplot.dataset import UNIT_TO_MM, DatasetRecord, Quantity
from shotplot.gui.controls import SLIDERS, matching_preset, slider
from shotplot.gui.steps import INSTR_CORNERS, INSTR_CORNERS_DONE, INSTR_NO_IMAGE, STEPS
from shotplot.pipeline import Pipeline, TargetSpec
from shotplot.presets import PresetStore
from shotplot.stages.base import ROLES
from shotplot.stages.blobs import ContourBlobExtractor
from shotplot.stages.corners import ManualCorners
from shotplot.stages.counting import RoundedAreaCounter
from shotplot.stages.rectify import HomographyRectifier
from shotplot.stages.segment import HSVColorSegmenter
from shotplot.stages.shots import DefaultShotBuilder
from shotplot.stages.source import FileImageSource


# "1,000" or "1.000.000": a thousands separator, not a decimal point.
_GROUPED = re.compile(r"\d{1,3}([,.]\d{3}){2,}|\d{1,3},\d{3}")


def parse_length(text: str, what: str, required: bool = True) -> float | None:
    """Parse a user-typed positive length; a comma is accepted as the decimal point."""
    text = text.strip()
    if _GROUPED.fullmatch(text):
        raise ValueError(f"{what}: write numbers without thousands separators")
    text = text.replace(",", ".")
    if not text:
        if required:
            raise ValueError(f"{what} is required")
        return None
    try:
        v = float(text)
    except ValueError:
        raise ValueError(f"{what} must be a number") from None
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{what} must be greater than 0")
    return v


def _message(e: Exception) -> str:
    if isinstance(e, KeyError) and e.args:
        return str(e.args[0])
    if isinstance(e, OSError) and e.filename is not None and e.strerror:
        return f"{e.strerror}: {e.filename}"
    return str(e) or type(e).__name__


class GuiSession:
    def __init__(self, log: Callable[[str, str], None] = lambda text, level: None):
        self._log = log
        self.image: np.ndarray | None = None
        self.image_path: Path | None = None
        self.corners: list[tuple[float, float]] = []
        self.step_index = -1
        self.pipeline: Pipeline | None = None
        self._step_preview: np.ndarray | None = None
        self._target: tuple | None = None  # (width, height, unit, range, range_unit)
        self.report_units = "in"  # hobby standard, independent of the target's unit
        defaults = {"segment": HSVColorSegmenter(), "blobs": ContourBlobExtractor()}
        self._sliders = {s.key: s.get(defaults[s.role]) for s in SLIDERS}

    # --- state ----------------------------------------------------------
    @property
    def finished(self) -> bool:
        return self.step_index == len(STEPS) - 1

    @property
    def preview(self) -> np.ndarray | None:
        """What the view shows: the photo while picking corners, else the step preview."""
        return self.image if self.step_index < 0 else self._step_preview

    def instruction(self) -> str:
        if self.image is None:
            return INSTR_NO_IMAGE
        if len(self.corners) < 4:
            return INSTR_CORNERS
        if self.step_index < 0:
            return INSTR_CORNERS_DONE
        return STEPS[self.step_index].instruction

    def can_run_next(self) -> bool:
        return (self.image is not None and len(self.corners) == 4
                and self._target is not None and not self.finished)

    # --- inputs -----------------------------------------------------------
    def load_image(self, path) -> bool:
        path = Path(path)
        try:
            data = np.fromfile(str(path), np.uint8)
        except OSError:
            data = None
        image = cv.imdecode(data, cv.IMREAD_COLOR) if data is not None and data.size else None
        if image is None:
            self._log(f"image not found or unreadable: {path}", "error")
            return False
        self.image, self.image_path = image, path
        self.corners, self.step_index = [], -1
        self.pipeline, self._step_preview = None, None
        self._log(f"Loaded {path.name} ({image.shape[1]}×{image.shape[0]} px)", "info")
        return True

    def add_corner(self, x: float, y: float) -> bool:
        if self.image is None or len(self.corners) >= 4:
            return False
        h, w = self.image.shape[:2]
        if not (0 <= x < w and 0 <= y < h):
            return False
        self.corners.append((float(x), float(y)))
        if len(self.corners) == 4 and self.pipeline is not None:
            params = self.pipeline.stage("corners").params
            for i, c in enumerate(self.corners):
                params[f"corner_{i}"].set(c)
        return True

    def undo_corner(self) -> None:
        if self.corners:
            self.corners.pop()
        self.step_index = -1

    def set_target(self, width: float, height: float, unit: str,
                   range_value: float | None = None, range_unit: str = "ft") -> None:
        for v in (width, height) + (() if range_value is None else (range_value,)):
            if not math.isfinite(v) or v <= 0:
                raise ValueError("target size and range must be greater than 0")
        for u in (unit, range_unit):
            if u not in UNIT_TO_MM:
                raise ValueError(f"unknown unit {u!r}")
        self._target = (width, height, unit, range_value, range_unit)
        if self.pipeline is not None:
            self.pipeline.target.update(**self._target_mm())
            if self.step_index >= 0:
                self._run_step(self.step_index, announce=False)

    def _target_mm(self) -> dict:
        width, height, unit, rng, rng_unit = self._target
        return {"width_mm": width * UNIT_TO_MM[unit], "height_mm": height * UNIT_TO_MM[unit],
                "range_mm": None if rng is None else rng * UNIT_TO_MM[rng_unit]}

    def set_report_units(self, units: str) -> None:
        """Units for the results report; re-prints the report if results are shown."""
        if units not in UNIT_TO_MM:
            raise ValueError(f"unknown unit {units!r}")
        self.report_units = units
        if self.pipeline is not None:
            self.pipeline.report_units = units
            if self.finished:
                self._run_step(self.step_index, announce=False)

    def slider_value(self, key: str) -> float:
        return self._sliders[key]

    def color_preset(self) -> str:
        """The colour preset the sliders currently match, or CUSTOM."""
        return matching_preset(self._sliders)

    def set_slider(self, key: str, value: float) -> np.ndarray | None:
        return self.set_sliders({key: value})

    def set_sliders(self, values: dict) -> np.ndarray | None:
        """Set several sliders, then re-run the current step once if any affects it."""
        roles = set()
        for key, value in values.items():
            spec = slider(key)
            self._sliders[key] = value
            if self.pipeline is not None:
                spec.set(self.pipeline.stage(spec.role), value)
                self._sliders[key] = spec.get(self.pipeline.stage(spec.role))
            roles.add(spec.role)
        if self.pipeline is None or self.step_index < 0:
            return None
        current = ROLES.index(STEPS[self.step_index].role)
        if all(ROLES.index(role) > current for role in roles):
            return None
        return self._run_step(self.step_index, announce=False)

    # --- running ----------------------------------------------------------
    def _build_pipeline(self) -> Pipeline:
        stages = [FileImageSource(str(self.image_path)), ManualCorners(self.corners),
                  HomographyRectifier(), HSVColorSegmenter(), ContourBlobExtractor(),
                  RoundedAreaCounter(), DefaultShotBuilder()]
        by_role = {s.role: s for s in stages}
        for spec in SLIDERS:
            spec.set(by_role[spec.role], self._sliders[spec.key])
        pipeline = Pipeline(stages, TargetSpec(**self._target_mm()),
                            metadata={"id": self.image_path.stem})
        pipeline.report_units = self.report_units
        return pipeline

    def _run_step(self, i: int, announce: bool) -> np.ndarray | None:
        step = STEPS[i]
        try:
            self.pipeline.run(until=step.role)
            result = self.pipeline.result() if step.role == "shots" else None
            lines = step.summarize(self.pipeline.ctx)
            preview = self.pipeline.stage(step.role).preview(self.pipeline.ctx)
        except Exception as e:  # noqa: BLE001 - every failure goes to the console
            self._log(_message(e), "error")
            return None
        if announce:
            self._log(f"[{i + 1}/{len(STEPS)}] {step.title}", "info")
        for line in lines:
            self._log(line, "info")
        if result is not None:
            self._log(result.report(self.report_units), "result")
        self._step_preview = preview
        return preview

    def run_next(self) -> np.ndarray | None:
        if self.finished:
            return self._step_preview
        if self.image is None:
            self._log("Choose an image first.", "error")
            return None
        if len(self.corners) < 4:
            self._log("Select all 4 corners first.", "error")
            return None
        if self._target is None:
            self._log("Enter the target width and height first.", "error")
            return None
        if self.pipeline is None:
            self.pipeline = self._build_pipeline()
        preview = self._run_step(self.step_index + 1, announce=True)
        if preview is not None:
            self.step_index += 1
        return preview

    def save_record(self, path) -> None:
        if self.pipeline is None:
            raise RuntimeError("Run the analysis before saving.")
        path = Path(path)
        width, height, unit, rng, rng_unit = self._target
        record = DatasetRecord(
            image_path=self.image_path.name,
            target_width=Quantity(width, unit), target_height=Quantity(height, unit),
            range=None if rng is None else Quantity(rng, rng_unit))
        self.pipeline.source_dir = self.image_path.parent
        PresetStore(path.parent).save(path.stem, record, self.pipeline)
        self._log(f"Saved {path}", "info")
