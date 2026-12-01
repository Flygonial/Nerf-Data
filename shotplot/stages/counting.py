"""Hit counters: estimate how many shots each blob contains."""
import dataclasses

import numpy as np

from shotplot.parameters import IntMapParameter, Parameter, ParameterSet
from shotplot.stages.base import HitCounter
from shotplot.viz import draw_blobs


class _CounterBase(HitCounter):
    def preview(self, ctx):
        return draw_blobs(ctx.get("warped"), ctx.get("blobs"))


class ArithmeticSeriesCounter(_CounterBase):
    def __init__(self, reference="min", l_area_bound=0.9, multishot_threshold=0.95,
                 max_hits=50):
        super().__init__()
        self.params = ParameterSet("ArithmeticSeriesCounter", [
            Parameter("reference", "Reference area", reference, kind="choice",
                      choices=["min", "mean"]),
            Parameter("l_area_bound", "Area bound (l)", l_area_bound, kind="float",
                      min=0),
            Parameter("multishot_threshold", "Multishot threshold (m)",
                      multishot_threshold, kind="float", min=0),
            Parameter("max_hits", "Max hits per blob", max_hits, kind="int", min=1),
        ])

    def process(self, ctx):
        raw = ctx.get("blobs_raw")
        if not raw:
            ctx.set("blobs", [], "ArithmeticSeriesCounter")
            ctx.set("ref_area", None, "ArithmeticSeriesCounter")
            return
        areas = [b.area_px for b in raw]
        if self.params.value("reference") == "min":
            ref = min(areas)
        else:
            ref = float(np.mean(areas))
        l = self.params.value("l_area_bound")
        m = self.params.value("multishot_threshold")
        mx = self.params.value("max_hits")
        out = []
        for b in raw:
            area = b.area_px
            n = 1
            while area > (l + m * n) * ref and n <= mx:
                n += 1
            if area <= (l + m * (n - 1)) * ref and n != 1:
                n -= 1
            out.append(dataclasses.replace(b, n_hits=n, n_hits_override=None))
        ctx.set("blobs", out, "ArithmeticSeriesCounter")
        ctx.set("ref_area", float(ref), "ArithmeticSeriesCounter")


class RoundedAreaCounter(_CounterBase):
    def __init__(self, circularity_min=0.80, solidity_min=0.92):
        super().__init__()
        self.params = ParameterSet("RoundedAreaCounter", [
            Parameter("circularity_min", "Minimum circularity", circularity_min,
                      kind="float", min=0, max=1),
            Parameter("solidity_min", "Minimum solidity", solidity_min,
                      kind="float", min=0, max=1),
        ])

    def process(self, ctx):
        raw = ctx.get("blobs_raw")
        if not raw:
            ctx.set("blobs", [], "RoundedAreaCounter")
            ctx.set("ref_area", None, "RoundedAreaCounter")
            return
        cmin = self.params.value("circularity_min")
        smin = self.params.value("solidity_min")
        round_areas = [b.area_px for b in raw
                       if b.circularity >= cmin and b.solidity >= smin]
        pool = round_areas if round_areas else [b.area_px for b in raw]
        ref = float(np.median(pool))
        out = [dataclasses.replace(b, n_hits=max(1, round(b.area_px / ref)),
                                   n_hits_override=None) for b in raw]
        ctx.set("blobs", out, "RoundedAreaCounter")
        ctx.set("ref_area", ref, "RoundedAreaCounter")


class ManualOverrideCounter(_CounterBase):
    def __init__(self, inner: HitCounter, overrides=None):
        super().__init__()
        self.inner = inner
        self.REQUIRES = inner.REQUIRES
        self.PROVIDES = tuple(inner.PROVIDES) + ("override_warnings",)
        self.params = ParameterSet("ManualOverrideCounter", [
            IntMapParameter("overrides", "Hit count overrides (blob id -> hits)",
                            overrides or {})])

    def process(self, ctx):
        self.inner.process(ctx)
        ov = self.params.value("overrides")
        blobs = [dataclasses.replace(b, n_hits_override=ov[b.id]) if b.id in ov else b
                 for b in ctx.get("blobs")]
        ctx.set("blobs", blobs, "ManualOverrideCounter")
        ids = {b.id for b in blobs}
        ctx.set("override_warnings",
                [f"override for blob id {i} matches no blob"
                 for i in sorted(ov) if i not in ids], "ManualOverrideCounter")

    def to_json(self):
        return {"strategy": "ManualOverrideCounter", "params": self.params.to_json(),
                "inner": self.inner.to_json()}
