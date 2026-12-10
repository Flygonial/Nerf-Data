"""Shot builders: counted blobs -> ShotGroup."""
from shotplot.domain import Shot, ShotGroup
from shotplot.parameters import Parameter, ParameterSet
from shotplot.stages.base import ShotBuilder
from shotplot.viz import draw_group


class DefaultShotBuilder(ShotBuilder):
    def __init__(self, integer_centroids=False):
        super().__init__()
        self.params = ParameterSet("DefaultShotBuilder", [
            Parameter("integer_centroids", "Integer centroids", integer_centroids,
                      kind="bool",
                      description="Truncate centroids to int pixels (legacy)")])

    def process(self, ctx):
        target = ctx.get("target")
        trunc = self.params.value("integer_centroids")
        shots = []
        for b in sorted(ctx.get("blobs"), key=lambda b: b.id):
            cx, cy = b.centroid_px
            xy_px = (int(cx), int(cy)) if trunc else (float(cx), float(cy))
            xy_mm = tuple(float(v) for v in target.warped_to_mm(xy_px))
            for _ in range(b.effective_hits):
                shots.append(Shot(len(shots), xy_px, xy_mm, b.id))
        ctx.set("group", ShotGroup(shots), "DefaultShotBuilder")

    def preview(self, ctx):
        return draw_group(ctx.get("warped"), ctx.get("group"), ctx.get("target"))
