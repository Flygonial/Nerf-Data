# OOP Refactor — Design B (Strategy stages + observable Parameters)

Status: draft for approval · 2026-11-30
Baseline: commit `ae25895`, tag `pre-oop-refactor`, branch `backup/pre-oop-refactor`

## 1. Intent and why

`cv_nerf_accuracy_finder.py` measures how tightly a Nerf blaster setup groups. You film a string of shots and mark each impact by hand with a coloured dot in a video editor, then export the frame. The script finds the target, finds the dots and reports the group statistics. The results are used to **compare setups against each other**: blasters, barrels, bores, muzzle devices and darts. Point of aim does not matter; the only data is where the shots landed.

Today every setting is a hard-coded constant, and each dataset is chosen by commenting lines in and out. The refactor turns this into an object-oriented package where:
- every tunable value lives on the stage that uses it, as a self-describing `Parameter` with its range, step, units and description;
- changing a value re-runs only that stage and the ones after it;
- a future GUI can build its controls automatically from those parameters, and algorithms can be swapped at runtime (manual vs auto corners, legacy vs new hit counter).

## 2. Goals, non-goals, anti-goals

**Goals**
- Implement Proposal B (`docs/superpowers/specs/2026-11-30-oop-refactor-proposals.md`, §B) as a package, `shotplot/`.
- Support any rectangular sheet of paper on any surface (door, whiteboard, fence). Width and height are entered per dataset in mm.
- Map the corners straight to millimetres with a homography, so x and y are scaled correctly.
- Add a hit counter that measures its reference dot size from the median of the round blobs, plus per-blob manual overrides.
- Make parameters independent of image resolution (mm, or relative to dot size) wherever possible.
- Report dispersion correctly: σx, σy, radial σ, mean radius, CEP, R95 and the covariance ellipse, with diameters labelled as diameters.
- **Reproduce the old numbers exactly** when the legacy strategies are selected, as the correctness check.
- Save each dataset as a versioned JSON dataset record instead of commented-out lines. The record carries custom target dimensions, range and open-ended setup metadata, and can take new fields later without breaking older files.

**Non-goals (this round)**
- The GUI itself. The model must be ready for one (observable parameters, previews, no GUI imports), but no widgets are built.
- Automatic hit marking or any ML or cloud model. Hand-marked colour dots stay the input.
- Lens-distortion correction. It is accepted as measurement error.
- Point-of-aim and zero analysis.
- `CircleFitCounter`, `SampledColorSegmenter` and `VideoFrameSource`. These are the first planned plugins and the design must leave room for them, but they are not built now.

**Anti-goals (failure even if it "works")**
- New install requirements that hurt accessibility: no new third-party dependencies, and no paid services or API keys. The package runs on OpenCV and NumPy only. `skimage`, `imutils`, `sklearn` and `matplotlib` are dropped from the new code.
- Silently changed numbers. A legacy configuration that does not match the baseline is a bug.
- A framework so abstract that adding a dataset or tweaking a threshold is harder than editing the old script.

## 3. Constraints
- Python 3.10, OpenCV 4.8, NumPy 1.26 (already installed). Windows, in a OneDrive-synced folder.
- Tests use the standard library's `unittest` (pytest is not installed, and adding it would be a new dependency).
- Images stay where they are in the repo root. Presets refer to them by relative path.
- Interactive use still has to work: `cv.imshow` windows like today, plus a `--headless` flag that saves the preview images instead.

## 4. Approaches considered
| | A: dataclasses + Session facade | **B: Strategy stages + observable Parameters (chosen)** |
|---|---|---|
| Shape | ~12 classes, stateless functions, one `ShotPlotSession` with dirty flags | ~30 classes: `Parameter`/`ParameterSet`, `Stage` roles with swappable implementations, `Context`, `Pipeline`, metric plugins |
| GUI | controls written by hand per field | controls generated from parameter metadata |
| New algorithm | add an `elif` | add a class |
| Cost | low | medium–high |

**You picked B.** The reason: several algorithms per role are already planned (manual/auto corners, legacy/rounded/circle-fit counters, fixed/sampled colour), and a generated GUI is the stated next milestone. Moving to B now avoids a second refactor later.

## 5. The design (as decided)

Proposal B is adopted as written, with these specifics.

**Package layout**
```
shotplot/
  __init__.py
  __main__.py          # CLI: python -m shotplot <preset.json> [--headless OUT_DIR] [--units in|mm]
  parameters.py        # Parameter, PointParameter, ColorRangeParameter, ParameterSet
  context.py           # Context (blackboard)
  domain.py            # Blob, Shot, ShotGroup, Target
  geometry.py          # order_points, homography helpers (pure functions shared by stages)
  stages/
    base.py            # Stage ABC + role base classes
    source.py          # FileImageSource
    corners.py         # ManualCorners, ContourCorners
    rectify.py         # HomographyRectifier, LegacyEdgeLengthRectifier
    segment.py         # HSVColorSegmenter
    blobs.py           # ContourBlobExtractor
    counting.py        # ArithmeticSeriesCounter, RoundedAreaCounter, ManualOverrideCounter
    shots.py           # DefaultShotBuilder
  metrics/
    base.py            # Metric, MetricValue, MetricRegistry
    builtin.py         # the 14 built-in metrics
  pipeline.py          # Pipeline (controller), AnalysisResult
  dataset.py           # DatasetRecord, TargetSpec, Quantity{value,unit} + unit conversion
  presets.py           # PresetStore: DatasetRecord JSON ↔ Pipeline (load/save/list)
  workspace.py         # Workspace: several pipelines, compare() table
  viz.py               # drawing helpers used by stage previews
presets/               # one JSON per dataset
tests/                 # unittest: synthetic images + legacy regression
```

**Key behaviours**
- `Parameter.set()` validates and clamps, then notifies its subscribers. `Pipeline` subscribes to every stage's `ParameterSet`. A change sets the dirty index to that stage, and `run(until=…)` recomputes from the dirty index onward. `replace_stage(role, impl)` also dirties from that role onward.
- **Homography rectifier:** the four corners map to (0,0), (W,0), (W,H), (0,H) in mm. `px_per_mm` is auto by default (longest edge in px ÷ W, which keeps the source resolution). Shot coordinates in mm come from the centroids in the warped image divided by `px_per_mm`.
- **Legacy rectifier:** pyimagesearch's `four_point_transform` with the old scaling (`width_mm / warped_width` on both axes). Width only, no height needed.
- **ArithmeticSeriesCounter:** the exact old loop, including the `n_hits == 1` guard, with reference `min` (the script) or `mean` (`ImageProcessor`). Defaults: 0.9 / 0.95 / 50.
- **RoundedAreaCounter:** the reference is the median area of the blobs with circularity ≥ 0.80 and solidity ≥ 0.92, falling back to the median of all blobs if none qualify. n = max(1, round(area / ref)).
- **ManualOverrideCounter:** wraps any counter and replaces the count for listed blob ids. Blob ids follow a (y, x) sort order of the blob centroids, so ids can renumber if blobs are added or removed upstream (for example after a colour-range change). Override ids that match no blob are reported as warnings in the result and the report. Anchoring overrides to positions instead of ids is planned with the GUI.
- **ContourBlobExtractor:** the minimum area is the larger of `min_area_px` (default 20, the legacy floor) and `min_area_rel × ref`. A preliminary reference comes from the median blob area. `min_area_rel` defaults to 0, so the legacy behaviour is unchanged unless you set it.
- **Default HSV range** is the script's blue: (100,60,60)–(135,255,255). Several ranges can be OR'd together (needed for red, which wraps around hue 180).
- **Metrics:** the 14 listed in the proposal. The report prints legacy metrics under legacy names. Labels are fixed: "diameter" where a value is 2× a radius, and the "68% chance" line is removed. Metrics run in mm and are converted for display in mm or inches. A metric that needs more shots than are present (e.g. ES with n < 2) returns `None` and prints "n/a".
- **Metric definitions** (my call; all in mm, centred on the group centroid):
  - σx, σy: sample standard deviation (ddof=1) of the x and y positions.
  - Radial σ: √((σx² + σy²)/2).
  - Mean radius: the mean distance from the centroid.
  - CEP: the measured median distance from the centroid.
  - R95: 2.45 × radial σ, a model estimate, because a 95th percentile of about 15 shots isn't meaningful.
  - Covariance ellipse: 95% (k = √5.991 ≈ 2.45), reported as semi-axes and tilt.
  - Legacy metrics keep the old maths exactly (population std, ddof=0).
  - Metrics that need n ≥ 3 return n/a below that.
- **Previews:** each stage's `preview(ctx)` returns a debug image: edge map, outline, warped image, mask with blob labels and hit counts, final overlay with centroid, ES line and CEP/R95 circles.
- **Dataset records (kept lean):** one JSON file per shoot. The same file is the CLI's input and, later, the GUI's save file. It exists so that work persists, shoots can be shared as image + JSON, setups can be compared, and old shoots can be re-run when the methods improve.
  ```json
  {
    "version": 1,
    "image_path": "t19_accufake_nitrofoam_fl_35ft_14bore.jpg",
    "target": {"width": {"value": 411, "unit": "mm"}, "height": null},
    "range": {"value": 35, "unit": "ft"},
    "setup": {"blaster": "T19", "dart": "Accufake", "foam": "Nitro",
              "drive": "flywheel", "bore_mm": 14},
    "notes": "",
    "pipeline": {"<role>": {"strategy": "<ClassName>", "params": {"<key>": "<value>"}}}
  }
  ```
  - **Units:** target size and range are stored as `{value, unit}` and converted to mm internally. The target can be entered in mm, cm or in, and the range in ft, m or yd.
  - **Height is optional.** When it's missing, only the legacy rectifier can run, and selecting the homography rectifier raises a clear error.
  - **No global default target size or range.** Every record states its own width. A new record without one is an error at load time, not silently 411 mm or 558 mm.
  - **`setup` and `notes` are free-form.** Any new descriptor (barrel length, muzzle device, motor, FPS) can be added without a code change, and `Workspace.compare()` can group by any `setup` key.
  - **Corners, per-blob hit overrides and every other setting** live under `pipeline`, as the parameters of the stage that uses them.
  - **Target size and range are editable parameters too.** They live in a `TargetSpec` `ParameterSet` that the pipeline subscribes to. Editing the size re-runs from the rectifier onward. Editing the range re-runs only the metrics.
  - **Version:** `version` is just an integer that is checked on load. An upgrade function is written only if the format ever actually changes.
  - **Errors:** an unknown top-level key or parameter key is an error, so typos are caught. Unknown keys inside `setup` are kept as-is.
  - **Not included (judged extraneous):** a stored results snapshot (a CSV/report export covers archiving), a target-shape field, and typed setup fields.
- **Range-aware metrics:** when `range` is set, angular versions of the spread metrics are also reported. These are radial σ, mean radius, CEP, R95 and ES in milliradians (mm ÷ m), so groups shot at 35 ft and 50 ft can be compared. Without a range, they print n/a.
- **Old files:** `cv_nerf_accuracy_finder.py`, `ImageProcessor.py`, `ShotPlotQuantifier.py` and `nerf_cv_acc_plot_mapper.py` stay in place untouched as the reference implementation. They are also preserved at the tag. Nothing imports them.

**Dataset records migrated now:** the range and setup fields are filled in from the file names and comments where they're clear (e.g. T19 → 35 ft, 14 mm bore; the 39.5DBHC files → 50 ft) and left null otherwise. The records are: the active T19 dataset, plus the five commented `coords` lines that name their image (14.5 bore DBHC, BCAR DZ Max, 6.5° Trion, Lynx 5.5 SF-X6, Lynx Kury). All six use the legacy rectifier and legacy counter, so their numbers match what the old script would print. They switch to the homography rectifier once each paper height is known. The unlabeled coords lines are not migrated.

Confirmed pairings and widths (confirmed by you, 2026-11-30). The 558 mm width is set only in the five DZ Max records, the ones whose script comment says "DZ Max shoot". It is not a default:

| Record | Image | Width |
|---|---|---|
| T19 Accufake | `t19_accufake_nitrofoam_fl_35ft_14bore.jpg` | 411 mm |
| 14.5 bore DBHC (DZ Max) | `39.5DBHC 50ft 14.5Bore.jpg` | 558 mm |
| BCAR DZ Max | `39.5DBHC BCAR 50ft.jpg` | 558 mm |
| 6.5° Trion (DZ Max) | `6.5deg4BCARTrion.jpg` | 558 mm |
| Lynx SF-X6 (DZ Max) | `Lynx18in5.5BCARTest.jpg` | 558 mm |
| Lynx Kury SF-X3 (DZ Max) | `lynx47cmkuryv2.jpg` | 558 mm |

**Verification**
- Regression: the T19 preset with the legacy strategies must reproduce the saved baseline: 15 shots; ES 309.98 mm; H 205.50 mm; V 263.96 mm; mean radius 96.06 mm; std of radii 43.66 mm; center (215.42, 216.96) mm.
- The other five presets (my call): their baselines come from running the old script headless with that preset's corners, image and width swapped in. They are frozen as JSON under `tests/baselines/`. A match means equal to the 2 decimals the old script prints, with a tolerance of ±0.01 mm.
- Unit tests on synthetic images: a white rectangle of known mm size, warped by a known perspective, with dots at known mm positions. The homography rectifier must recover the dot positions to within 1 mm, and the rounded counter must count overlapping pairs correctly.
- Unit tests that changing a parameter re-runs only the downstream stages (check stage call counts).

## 6. Left to the builder
- Internal helper names, how `MetricValue` is formatted, and the exact drawing style of the previews.
- Whether `Target` is filled in by the rectifier or by the corner stage (it must end up in the `Context`).
- CLI niceties beyond the flags above.

## 7. Open items for you
- **Paper height for each dataset.** Optional. Until you enter one, a record stays on the legacy rectifier.
- Image pairings and the 558 mm DZ Max width are resolved (see the table in §5).
