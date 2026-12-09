"""The GUI's step sequence: one pipeline role per "Run next", with its
instruction text and the console summary of its output (no GUI imports)."""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from shotplot.context import Context

INSTR_NO_IMAGE = "Upload the annotated shot-plot image to begin."
INSTR_CORNERS = "Select the 4 corners of the target. Hit [space] to undo"
INSTR_CORNERS_DONE = "Corners set. Enter the target width and height, then press Run next."


@dataclass(frozen=True)
class Step:
    role: str
    title: str
    instruction: str
    summarize: Callable[[Context], list]


def _rectify(ctx):
    h, w = ctx.get("warped").shape[:2]
    px_per_mm = 1 / ctx.get("target").scale_mm_per_px[0]
    return [f"Rectified: {w}×{h} px ({px_per_mm:.2f} px/mm)"]


def _segment(ctx):
    mask = ctx.get("mask")
    pct = 100.0 * np.count_nonzero(mask) / mask.size
    return [f"Colour mask: {pct:.1f}% of target"]


def _blobs(ctx):
    blobs = ctx.get("blobs_raw")
    line = f"Blobs: {len(blobs)} found"
    if blobs:
        areas = [b.area_px for b in blobs]
        line += f" (area {min(areas):.0f}–{max(areas):.0f} px²)"
    return [line]


def _count(ctx):
    blobs = ctx.get("blobs")
    if not blobs:
        return ["Hits: 0"]
    total = sum(b.effective_hits for b in blobs)
    lines = [f"Hits: {total} in {len(blobs)} blobs "
             f"(reference dot {ctx.get('ref_area'):.0f} px²)"]
    lines += [f"  blob {b.id}: {b.effective_hits} hits"
              for b in blobs if b.effective_hits > 1]
    return lines


STEPS = (
    Step("rectify", "Straighten target",
         "Check the target is straight and square. Run next to detect the dots.",
         _rectify),
    Step("segment", "Detect dot colour",
         "White areas are the detected dot colour. Adjust Dot colour until only "
         "the dots are white.", _segment),
    Step("blobs", "Find dots",
         "Each outlined region is one dot. Raise Min area to drop specks.", _blobs),
    Step("count", "Count hits",
         "Labels read id:hits. Overlapping dots should show 2 or more hits.", _count),
    Step("shots", "Results",
         "Done. Results are in the console. Adjust a slider to re-run, or Save record.",
         lambda ctx: []),
)
