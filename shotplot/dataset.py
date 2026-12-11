"""Dataset records: one JSON file per shoot, with unit-bearing lengths."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

UNIT_TO_MM = {"mm": 1, "cm": 10, "m": 1000, "in": 25.4, "ft": 304.8, "yd": 914.4}

_TOP_KEYS = ("version", "image_path", "target", "range", "setup", "notes", "pipeline",
             "report_units", "results")
_RESERVED_SETUP = ("id", "notes", "image")  # filled in by the loader


@dataclass
class Quantity:
    value: float
    unit: str

    def __post_init__(self):
        if (isinstance(self.value, bool) or not isinstance(self.value, (int, float))
                or not math.isfinite(self.value)):
            raise ValueError(f"quantity value must be a finite number, got {self.value!r}")
        if self.unit not in UNIT_TO_MM:
            raise ValueError(
                f"unknown unit {self.unit!r}; expected one of {', '.join(UNIT_TO_MM)}")

    @property
    def mm(self) -> float:
        return float(self.value * UNIT_TO_MM[self.unit])

    def to_json(self) -> dict:
        return {"value": self.value, "unit": self.unit}

    @classmethod
    def from_json(cls, d, what: str = "quantity") -> "Quantity":
        if not isinstance(d, dict) or set(d) != {"value", "unit"}:
            raise ValueError(f"{what} must be an object with 'value' and 'unit'")
        v = d["value"]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{what}.value must be a finite number")
        return cls(v, d["unit"])


def _positive(d, what):
    q = Quantity.from_json(d, what)
    if q.value <= 0:
        raise ValueError(f"{what} must be greater than 0, got {q.value}")
    return q


def _optional(d, what):
    return None if d is None else _positive(d, what)


@dataclass
class DatasetRecord:
    image_path: str
    target_width: Quantity
    target_height: Quantity | None = None
    range: Quantity | None = None
    setup: dict = field(default_factory=dict)
    notes: str = ""
    pipeline: dict = field(default_factory=dict)
    version: int = 1
    report_units: str | None = None  # optional; omitted from JSON when unset
    # Output only: the statistics as last saved. Never read back into a pipeline
    # (loading recomputes them); omitted from JSON when unset.
    results: dict | None = None

    @classmethod
    def from_json(cls, d: dict) -> "DatasetRecord":
        if not isinstance(d, dict):
            raise ValueError("record must be a JSON object")
        for k in d:
            if k not in _TOP_KEYS:
                raise ValueError(f"unknown top-level key {k!r} in record")
        version = d.get("version", 1)
        if version != 1:
            raise ValueError(f"unsupported record version {version!r} (expected 1)")
        if not isinstance(d.get("image_path"), str):
            raise ValueError("record needs a string 'image_path'")
        target = d.get("target")
        if not isinstance(target, dict):
            raise ValueError("record needs a 'target' object with 'width'")
        for k in target:
            if k not in ("width", "height"):
                raise ValueError(f"unknown key {k!r} in 'target'")
        if target.get("width") is None:
            raise ValueError("target.width is required")
        setup = d.get("setup") or {}
        pipeline = d.get("pipeline") or {}
        if not isinstance(setup, dict):
            raise ValueError("'setup' must be an object")
        for k in _RESERVED_SETUP:
            if k in setup:
                raise ValueError(f"setup key {k!r} is reserved")
        if not isinstance(pipeline, dict):
            raise ValueError("'pipeline' must be an object")
        report_units = d.get("report_units")
        if report_units is not None and (not isinstance(report_units, str)
                                         or report_units not in UNIT_TO_MM):
            raise ValueError(f"report_units must be one of {', '.join(UNIT_TO_MM)}, "
                             f"got {report_units!r}")
        results = d.get("results")
        if results is not None and not isinstance(results, dict):
            raise ValueError("'results' must be an object")
        return cls(
            image_path=d["image_path"],
            target_width=_positive(target["width"], "target.width"),
            target_height=_optional(target.get("height"), "target.height"),
            range=_optional(d.get("range"), "range"),
            setup=setup, notes=d.get("notes") or "", pipeline=pipeline,
            version=version, report_units=report_units, results=results)

    def to_json(self) -> dict:
        d = {
            "version": self.version,
            "image_path": self.image_path,
            "target": {
                "width": self.target_width.to_json(),
                "height": None if self.target_height is None
                else self.target_height.to_json(),
            },
            "range": None if self.range is None else self.range.to_json(),
            "setup": self.setup,
            "notes": self.notes,
            "pipeline": self.pipeline,
        }
        if self.report_units is not None:
            d["report_units"] = self.report_units
        if self.results is not None:
            d["results"] = self.results
        return d
