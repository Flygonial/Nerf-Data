"""Open several datasets and compare their metrics side by side."""
from __future__ import annotations

from pathlib import Path

from shotplot.dataset import UNIT_TO_MM
from shotplot.pipeline import AnalysisResult, Pipeline
from shotplot.presets import PresetStore

DEFAULT_COMPARE = ["count", "extreme_spread", "sigma_radial", "mean_radius",
                   "cep", "r95", "cep_mrad"]


class Workspace:
    def __init__(self):
        self._pipelines: dict[str, Pipeline] = {}

    def open(self, path) -> Pipeline:
        _record, pipeline = PresetStore(Path(path).parent).load_path(path)
        rid = pipeline.metadata["id"]
        if rid in self._pipelines:
            raise ValueError(f"duplicate dataset id '{rid}'")
        self._pipelines[rid] = pipeline
        return pipeline

    def results(self) -> dict[str, AnalysisResult]:
        return {k: p.result() for k, p in self._pipelines.items()}

    def compare(self, metrics: list[str] = DEFAULT_COMPARE, units: str = "in") -> str:
        if units not in UNIT_TO_MM:
            raise ValueError(f"unknown unit {units!r}")
        results = self.results()
        setup_keys: list[str] = []
        for p in self._pipelines.values():
            for k in p.metadata:
                if k not in ("id", "notes", "image") and k not in setup_keys:
                    setup_keys.append(k)
        setup_keys.sort()
        headers = ["id"] + setup_keys
        rows = {k: [k] + [self._fmt_setup(self._pipelines[k].metadata.get(s))
                          for s in setup_keys] for k in results}
        for name in metrics:
            header = None
            for rid, res in results.items():
                if name not in res.metrics:
                    raise ValueError(f"unknown metric {name!r}")
                m = res.metrics[name]
                if header is None:
                    header = f"{m.label} [{units}]" if m.kind == "length" else m.label
                rows[rid].append(self._fmt_metric(m, units))
            headers.append(header or name)
        table = [headers] + list(rows.values())
        widths = [max(len(r[i]) for r in table) for i in range(len(headers))]
        return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip()
                         for r in table)

    @staticmethod
    def _fmt_setup(v) -> str:
        return "n/a" if v is None or v == "" else str(v)

    @staticmethod
    def _fmt_metric(m, units) -> str:
        v = m.value
        if v is None:
            return "n/a"
        if m.kind == "length":
            return f"{v / UNIT_TO_MM[units]:.2f}"
        if m.kind == "count":
            return str(int(v))
        return f"{v:.2f}"
