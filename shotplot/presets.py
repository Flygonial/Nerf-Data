"""Build pipelines from dataset records, and a directory-backed preset store."""
from __future__ import annotations

import copy
import dataclasses
import json
import os
from pathlib import Path

from shotplot.dataset import UNIT_TO_MM, DatasetRecord, Quantity
from shotplot.pipeline import Pipeline, TargetSpec
from shotplot.stages.base import ROLES, Stage
from shotplot.stages.blobs import ContourBlobExtractor
from shotplot.stages.corners import ContourCorners, ManualCorners
from shotplot.stages.counting import (ArithmeticSeriesCounter, ManualOverrideCounter,
                                      RoundedAreaCounter)
from shotplot.stages.rectify import HomographyRectifier, LegacyEdgeLengthRectifier
from shotplot.stages.segment import HSVColorSegmenter
from shotplot.stages.shots import DefaultShotBuilder
from shotplot.stages.source import FileImageSource

STRATEGIES: dict[str, type[Stage]] = {c.__name__: c for c in (
    FileImageSource, ManualCorners, ContourCorners, HomographyRectifier,
    LegacyEdgeLengthRectifier, HSVColorSegmenter, ContourBlobExtractor,
    ArithmeticSeriesCounter, RoundedAreaCounter, ManualOverrideCounter,
    DefaultShotBuilder)}

_REQUIRED = ("corners", "rectify")
_DEFAULTS = {"segment": HSVColorSegmenter, "blobs": ContourBlobExtractor,
             "count": ArithmeticSeriesCounter, "shots": DefaultShotBuilder}


def _build_stage(role: str, entry, allow_override: bool = True) -> Stage:
    if not isinstance(entry, dict) or "strategy" not in entry:
        raise ValueError(f"pipeline.{role} needs a 'strategy'")
    extra = set(entry) - {"strategy", "params", "inner"}
    if extra:
        raise ValueError(f"unknown key {sorted(extra)[0]!r} in pipeline.{role}")
    name = entry["strategy"]
    cls = STRATEGIES.get(name)
    if cls is None:
        raise ValueError(f"unknown strategy {name!r} for pipeline.{role}")
    if cls.role != role:
        raise ValueError(
            f"strategy {name!r} is a {cls.role!r} stage, not valid for {role!r}")
    params = entry.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError(f"pipeline.{role}.params must be an object")
    if "inner" in entry and cls is not ManualOverrideCounter:
        raise ValueError(f"pipeline.{role}: only ManualOverrideCounter takes 'inner'")
    if cls is ManualOverrideCounter:
        if not allow_override:
            raise ValueError(f"pipeline.{role}: ManualOverrideCounter cannot be nested")
        if "inner" not in entry:
            raise ValueError(f"pipeline.{role}: ManualOverrideCounter needs 'inner'")
        stage = cls(_build_stage(role, entry["inner"], allow_override=False))
    elif cls is ManualCorners:
        for i in range(4):
            if f"corner_{i}" not in params:
                raise ValueError(f"pipeline.{role}: missing corner_{i}")
        stage = cls()
    else:
        stage = cls()
    try:
        stage.params.from_json(params)
    except KeyError as e:
        raise ValueError(f"pipeline.{role}: {e.args[0]}") from None
    except (TypeError, ValueError) as e:
        raise ValueError(f"pipeline.{role}: invalid params: {e}") from None
    return stage


def build_pipeline(record: DatasetRecord, base_dir: Path,
                   record_id: str | None = None) -> Pipeline:
    entries = record.pipeline
    for role in entries:
        if role == "source" or role not in ROLES:
            raise ValueError(
                f"unknown pipeline role {role!r} (the image source is implicit)")
    for role in _REQUIRED:
        if role not in entries:
            raise ValueError(f"pipeline is missing required role {role!r}")
    stages: list[Stage] = [FileImageSource(str(Path(base_dir) / record.image_path))]
    for role in ROLES[1:]:
        if role in entries:
            stages.append(_build_stage(role, entries[role]))
        else:
            stages.append(_DEFAULTS[role]())
    rectifier = stages[ROLES.index("rectify")]
    if isinstance(rectifier, HomographyRectifier) and record.target_height is None:
        raise ValueError("target height required for HomographyRectifier")
    target = TargetSpec(
        record.target_width.mm,
        None if record.target_height is None else record.target_height.mm,
        None if record.range is None else record.range.mm)
    metadata = {**record.setup, "notes": record.notes, "image": record.image_path}
    if record_id is not None:
        metadata["id"] = record_id
    pipeline = Pipeline(stages, target, metadata)
    pipeline.source_dir = Path(base_dir)
    pipeline.report_units = record.report_units
    return pipeline


def _from_mm(mm, original: Quantity | None) -> Quantity | None:
    if mm is None:
        return None
    if original is None:
        return Quantity(mm, "mm")
    return Quantity(round(mm / UNIT_TO_MM[original.unit], 10), original.unit)


def sync_record(record: DatasetRecord, pipeline: Pipeline) -> DatasetRecord:
    """Copy the pipeline's current params and target/range back into a new record,
    with its results if they are up to date (else none: stale numbers are dropped)."""
    t = pipeline.target
    result = pipeline.current_result()
    return dataclasses.replace(
        record,
        target_width=_from_mm(t.value("width_mm"), record.target_width),
        target_height=_from_mm(t.value("height_mm"), record.target_height),
        range=_from_mm(t.value("range_mm"), record.range),
        setup=copy.deepcopy(record.setup),
        report_units=pipeline.report_units,
        results=None if result is None else result.to_record_json(pipeline.report_units or "in"),
        pipeline={role: pipeline.stage(role).to_json() for role in ROLES[1:]})


class PresetStore:
    """Dataset records stored as `<directory>/<name>.json`."""

    def __init__(self, directory: Path):
        self.directory = Path(directory)

    def _path(self, name: str) -> Path:
        return self.directory / f"{name}.json"

    def load(self, name: str) -> tuple[DatasetRecord, Pipeline]:
        return self.load_path(self._path(name))

    def load_path(self, path) -> tuple[DatasetRecord, Pipeline]:
        path = Path(path)
        record = DatasetRecord.from_json(json.loads(path.read_text(encoding="utf-8")))
        return record, build_pipeline(record, path.parent, record_id=path.stem)

    def save(self, name: str, record: DatasetRecord, pipeline: Pipeline) -> None:
        synced = sync_record(record, pipeline)
        synced.image_path = self._rebase(synced.image_path, pipeline.source_dir)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._path(name).write_text(
            json.dumps(synced.to_json(), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8")

    def _rebase(self, image_path: str, source_dir) -> str:
        """Keep a relative image_path pointing at the same file from this store."""
        if source_dir is None or Path(image_path).is_absolute():
            return image_path
        image = os.path.abspath(Path(source_dir) / image_path)
        try:
            return Path(os.path.relpath(image, os.path.abspath(self.directory))).as_posix()
        except ValueError:  # different drive on Windows: no relative path exists
            return Path(image).as_posix()

    def list(self) -> list[str]:
        if not self.directory.is_dir():
            return []
        return sorted(p.stem for p in self.directory.glob("*.json"))
