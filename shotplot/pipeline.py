"""Pipeline controller: runs stages in role order and recomputes only what is dirty."""
from __future__ import annotations

import re
from typing import Callable

from shotplot.context import Context
from shotplot.dataset import UNIT_TO_MM
from shotplot.metrics import DEFAULT_REGISTRY, MetricRegistry
from shotplot.parameters import Parameter, ParameterSet
from shotplot.stages.base import ROLES, Stage
from shotplot.stages.counting import ManualOverrideCounter

_NO_HITS = "No hits found — check the colour range."
_MISSING = re.compile(r"^'(.+)' not produced yet")


class TargetSpec(ParameterSet):
    """Physical size of the target and the shooting range."""

    def __init__(self, width_mm: float, height_mm: float | None = None,
                 range_mm: float | None = None):
        super().__init__("target", [
            Parameter("width_mm", "Target width", width_mm, kind="float", min=1,
                      units="mm"),
            Parameter("height_mm", "Target height", height_mm, kind="float", min=1,
                      units="mm", allow_none=True),
            Parameter("range_mm", "Range", range_mm, kind="float", min=0,
                      units="mm", allow_none=True),
        ])


def _jsonable(v):
    if isinstance(v, (tuple, list)):
        return [_jsonable(x) for x in v]
    if hasattr(v, "item") and not isinstance(v, (str, bytes)):
        return v.item()
    return v


class AnalysisResult:
    def __init__(self, group, metrics, params_snapshot, preview_fn=None,
                 warnings: list[str] | None = None):
        self.group = group
        self.metrics = metrics
        self.params_snapshot = params_snapshot
        self.warnings: list[str] = list(warnings) if warnings else []
        self._preview_fn = preview_fn
        self._previews = None

    @property
    def previews(self) -> dict:
        if self._previews is None:
            self._previews = self._preview_fn() if self._preview_fn else {}
        return self._previews

    def report(self, units: str = "in") -> str:
        if units not in UNIT_TO_MM:
            raise ValueError(f"unknown unit {units!r}")
        lines = [self.group.label or "Shot group", f"Shots: {self.group.n}"]
        for name, m in self.metrics.items():
            if name == "count":
                continue
            v = m.value
            if v is None:
                lines.append(f"{m.label}: n/a")
            elif m.kind == "length":
                s = f"{m.label}: {v:.2f} mm"
                if units != "mm":
                    s += f" ({v / UNIT_TO_MM[units]:.2f} {units})"
                lines.append(s)
            elif m.kind == "angle":
                lines.append(f"{m.label}: {v:.2f} mrad")
            elif m.kind == "point":
                lines.append(f"{m.label}: ({v[0]:.2f}, {v[1]:.2f}) mm")
            elif m.kind == "ellipse":
                lines.append(f"{m.label}: {v[0]:.2f} × {v[1]:.2f} mm, {v[2]:.1f}°")
            else:
                lines.append(f"{m.label}: {v:.2f} {m.units}".rstrip())
        if self.group.n == 0:
            lines.append(_NO_HITS)
        lines.extend(f"Warning: {w}" for w in self.warnings)
        return "\n".join(lines)

    def to_json(self) -> dict:
        return {
            "label": self.group.label,
            "metadata": self.group.metadata,
            "metrics": {k: _jsonable(m.value) for k, m in self.metrics.items()},
            "params": self.params_snapshot,
        }

    def to_record_json(self, units: str = "in") -> dict:
        """The statistics for a saved record: every metric in its own units
        (lengths in mm, rounded to 4 decimals; None = n/a) plus the report text
        in `units`, one line per entry."""
        def rounded(v):
            if isinstance(v, (list, tuple)):
                return [rounded(x) for x in v]
            v = _jsonable(v)
            return round(v, 4) if isinstance(v, float) else v
        metrics = {name: {"label": m.label, "value": rounded(m.value), "unit": m.units}
                   for name, m in self.metrics.items() if name != "count"}
        return {"shots": self.group.n, "metrics": metrics,
                "report": self.report(units).splitlines()}

    def to_csv(self, path) -> None:
        self.group.to_csv(path)


class Pipeline:
    def __init__(self, stages: list[Stage], target: TargetSpec,
                 metadata: dict | None = None,
                 registry: MetricRegistry = DEFAULT_REGISTRY):
        by_role: dict[str, Stage] = {}
        for s in stages:
            if s.role not in ROLES:
                raise ValueError(f"unknown stage role {s.role!r}")
            if s.role in by_role:
                raise ValueError(f"duplicate stage role {s.role!r}")
            by_role[s.role] = s
        missing = [r for r in ROLES if r not in by_role]
        if missing:
            raise ValueError(f"missing stage role(s): {', '.join(missing)}")
        self._stages = by_role
        self.target = target
        self.metadata = dict(metadata) if metadata else {}
        # Directory a record's relative image_path is resolved against (set by
        # presets.build_pipeline; used to re-base the path when saving elsewhere).
        self.source_dir = None
        # Preferred report units from the record (None = caller's default).
        self.report_units: str | None = None
        self.registry = registry
        self.ctx = Context()
        self._ran: set[str] = set()
        self._dirty_index = 0
        self._metrics_dirty = True
        self._result: AnalysisResult | None = None
        self._listeners: list[Callable[[str, object], None]] = []
        self._subs: dict[str, tuple] = {}
        for s in by_role.values():
            self._subscribe_stage(s)
        target.subscribe_all(self._on_target_param)

    # --- observation -------------------------------------------------
    def subscribe(self, fn: Callable[[str, object], None]) -> None:
        self._listeners.append(fn)

    def _emit(self, event, payload) -> None:
        for fn in list(self._listeners):
            fn(event, payload)

    # --- stage management --------------------------------------------
    def stage(self, role: str) -> Stage:
        return self._stages[role]

    @staticmethod
    def _param_sets(stage):
        sets = [stage.params]
        if isinstance(stage, ManualOverrideCounter):
            sets.append(stage.inner.params)
        return sets

    def _subscribe_stage(self, stage):
        def cb(_param, role=stage.role):
            self._dirty_from(ROLES.index(role))
        sets = self._param_sets(stage)
        for ps in sets:
            ps.subscribe_all(cb)
        stage.subscribe_enabled(cb)
        self._subs[stage.role] = (cb, sets)

    def _unsubscribe_stage(self, role):
        cb, sets = self._subs.pop(role)
        try:
            self._stages[role].unsubscribe_enabled(cb)
        except ValueError:
            pass
        for ps in sets:
            for p in ps:
                try:
                    p.unsubscribe(cb)
                except ValueError:
                    pass

    def replace_stage(self, stage: Stage) -> None:
        role = stage.role
        if role not in self._stages:
            raise ValueError(f"unknown stage role {role!r}")
        self._unsubscribe_stage(role)
        self.ctx.drop(self._stages[role].PROVIDES)  # old outputs may differ from new
        self._stages[role] = stage
        self._subscribe_stage(stage)
        self._dirty_from(ROLES.index(role))

    # --- dirtiness ---------------------------------------------------
    def _dirty_from(self, idx: int) -> None:
        self._dirty_index = min(self._dirty_index, idx)
        for role in ROLES[idx:]:
            self.ctx.drop(self._stages[role].PROVIDES)
            self._ran.discard(role)
        self._metrics_dirty = True

    def _on_target_param(self, param) -> None:
        if param.key in ("width_mm", "height_mm"):
            self._dirty_from(ROLES.index("rectify"))
        else:
            self._metrics_dirty = True

    # --- running -----------------------------------------------------
    def _check_disabled(self, role: str, last: int) -> None:
        """Raise if a later enabled stage (up to `last`) needs this stage's output."""
        provides = self._stages[role].PROVIDES
        for nxt in ROLES[ROLES.index(role) + 1:last + 1]:
            later = self._stages[nxt]
            if not later.enabled:
                continue
            for key in later.REQUIRES:
                if key in provides:
                    raise RuntimeError(
                        f"stage '{role}' is disabled but '{nxt}' needs its output '{key}'")

    def _run_stage(self, role: str, last: int = len(ROLES) - 1) -> None:
        stage = self._stages[role]
        if not stage.enabled:
            self._check_disabled(role, last)
            return
        if role == "rectify":
            self.ctx.set("target_spec", {
                "width_mm": self.target.value("width_mm"),
                "height_mm": self.target.value("height_mm"),
                "range_mm": self.target.value("range_mm"),
            }, "Pipeline")
        try:
            stage.process(self.ctx)
        except KeyError as e:
            m = _MISSING.match(str(e.args[0])) if e.args else None
            if not m:
                raise
            raise KeyError(
                f"'{m.group(1)}' not produced yet (needed by {role})") from e
        if role == "shots" and self.ctx.has("group"):
            group = self.ctx.get("group")
            group.label = self.metadata.get("id") or ""
            group.metadata = self.metadata
        self._ran.add(role)
        self._emit("stage_completed", (role, self.ctx))

    def run(self, until: str | None = None) -> Context:
        if until is not None and until not in ROLES:
            raise ValueError(f"unknown stage role {until!r}")
        last = len(ROLES) - 1 if until is None else ROLES.index(until)
        while self._dirty_index <= last:
            role = ROLES[self._dirty_index]
            self._run_stage(role, last)
            self._dirty_index += 1
        if until is None:
            self._refresh_result()
        return self.ctx

    def _refresh_result(self) -> None:
        if not self._metrics_dirty and self._result is not None:
            return
        if not self.ctx.has("group"):
            self._result = None
            return
        group = self.ctx.get("group")
        metrics = self.registry.compute_all(group, self.target.value("range_mm"))
        snapshot = {r: self._stages[r].to_json() for r in ROLES}
        snapshot["target"] = self.target.to_json()
        ctx, stages, ran = self.ctx.snapshot(), dict(self._stages), set(self._ran)
        warnings = ctx.get("override_warnings") if ctx.has("override_warnings") else []
        self._result = AnalysisResult(
            group, metrics, snapshot,
            lambda: self._collect_previews(ctx, stages, ran), warnings)
        self._metrics_dirty = False
        self._emit("result_ready", self._result)

    @staticmethod
    def _collect_previews(ctx, stages, ran) -> dict:
        """Previews drawn from the context snapshot taken with the result."""
        out = {}
        for role in ROLES:
            if role not in ran:
                continue
            try:
                img = stages[role].preview(ctx)
            except KeyError:
                continue
            if img is not None:
                out[role] = img
        return out

    def current_result(self) -> AnalysisResult | None:
        """The last result if nothing has changed since it was computed, else None.
        Never runs anything."""
        if self._dirty_index < len(ROLES) or self._metrics_dirty:
            return None
        return self._result

    def result(self) -> AnalysisResult:
        self.run()
        if self._result is None:
            raise RuntimeError("pipeline produced no shot group (shots stage disabled?)")
        return self._result
