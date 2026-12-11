# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this repo is

Tools for measuring Nerf blaster grouping ("accuracy") from photos of a target. You film a string of shots, hand-mark each impact with a coloured dot in a video editor, export the frame, then run the analysis here. Results are used to **compare setups** (blasters, barrels, bores, muzzle devices, darts) against each other — point of aim doesn't matter, only shot dispersion.

The repo root is also a working data folder: it's full of source photos/videos, CSVs and one-off scripts (`ImageProcessor.py`, `ShotPlotQuantifier.py`, `gpt_prototype_*.py`, `coldplate.m`, the `.ipynb`, media files, etc.) that are **not** part of the `shotplot` package and are not imported by it. Treat them as reference/data, not code to refactor, unless asked. They are **not tracked in git** (`.gitignore`): only `39.5DBHC BCAR 50ft.jpg` is published as a sample image. Never `git add` photos, videos or the old scripts, and never delete them locally — they exist only on this machine.

The current, maintained tool is the `shotplot/` package. The original monolithic script `cv_nerf_accuracy_finder.py` (plus `ImageProcessor.py`) is kept untouched locally (untracked) as the reference implementation that `shotplot`'s legacy strategies must numerically reproduce — nothing in `shotplot` imports it. `tests/baselines/make_baselines.py` needs it and the six preset photos; `tests/test_regression.py` skips any preset whose photo is missing, so a fresh clone runs only the BCAR DZ Max regression.

## Commands

Install dependencies (only two, by design — see Constraints below):

    pip install opencv-python numpy

Run an analysis (opens a preview window per pipeline stage; press a key to advance):

    python -m shotplot presets/t19_accufake_nitrofoam_fl_35ft_14bore.json

Headless (writes `<id>_<role>.png` previews, `<id>_shots.csv`, `<id>_report.txt` to a dir instead of opening windows):

    python -m shotplot presets/t19_accufake_nitrofoam_fl_35ft_14bore.json --headless out

Multiple records at once, with a comparison table:

    python -m shotplot presets/*.json --compare

Other flags: `--units in|mm` (report units, default `in`).

Interactive GUI (tkinter, single window; optional image to preload):

    python -m shotplot.gui [IMAGE]

Web version (static site under `_site/`, gitignored; serve and open http://localhost:8000/):

    python web/build.py
    python -m http.server 8000 -d _site

Run the full test suite from the repo root:

    python -m unittest discover -s tests -t . -v

Run a single test module/case:

    python -m unittest tests.test_regression -v
    python -m unittest tests.test_pipeline.TestPipeline.test_run_until -v

Regenerate the frozen regression baselines under `tests/baselines/` (only when the legacy math is intentionally changing):

    python tests/baselines/make_baselines.py

## Architecture

`shotplot` is a Strategy-pattern pipeline with observable parameters (see `docs/superpowers/specs/2026-11-30-oop-refactor-design.md` for the full design rationale and `docs/superpowers/specs/2026-11-30-oop-refactor-proposals.md` for alternatives considered).

**Pipeline roles, in order** (`shotplot/stages/base.py: ROLES`): `source → corners → rectify → segment → blobs → count → shots`. Each role is an abstract base class (`ImageSource`, `CornerProvider`, `Rectifier`, `HitSegmenter`, `BlobExtractor`, `HitCounter`, `ShotBuilder`) declaring `REQUIRES`/`PROVIDES` context keys; concrete strategies live in `shotplot/stages/*.py` (e.g. `ManualCorners`/`ContourCorners`, `HomographyRectifier`/`LegacyEdgeLengthRectifier`, `ArithmeticSeriesCounter`/`RoundedAreaCounter`/`ManualOverrideCounter`).

**Data flow**: `Pipeline` (`pipeline.py`) runs each enabled stage in role order, passing a `Context` (`context.py`) — a simple keyed blackboard (`get`/`set`/`has`/`drop`, tracks which stage produced each key). Each stage reads its `REQUIRES` keys and writes its `PROVIDES` keys; stages never mutate context values in place.

**Dirty tracking / incremental recompute**: every `Stage` owns a `ParameterSet` (`parameters.py`) of self-describing `Parameter` objects (range, step, units, description). `Parameter.set()` validates, clamps, and notifies subscribers. `Pipeline` subscribes to every stage's parameters and to `Stage.enabled`; any change marks that stage's role as the dirty point, and `run()`/`result()` only recomputes from there onward — this is what will let a future GUI re-run just the affected stages instead of the whole pipeline. `replace_stage(role, impl)` does the same for swapping strategies at runtime.

**Datasets**: one JSON "record" per shoot lives in `presets/`, loaded/saved by `presets.py` (`PresetStore`) into `dataset.py`'s `DatasetRecord`/`TargetSpec`/`Quantity` types. A record has a `version`, `image_path` (resolved relative to the record file, not cwd), `target` (`{width, height}`, each `{value, unit}`, units `mm|cm|m|in|ft|yd`), `range`, free-form `setup`/`notes`, and a `pipeline` map of `{role: {strategy, params}}`. Roles left out of `pipeline` get the defaults listed in `README.md`; `corners` and `rectify` are required. Unknown top-level or parameter keys are load-time errors (catches typos); unknown keys inside `setup` pass through as-is. Optional top-level `report_units` (`in`/`mm`…) is carried on `Pipeline.report_units`, used by the CLI when `--units` is absent, and only written to JSON when set, so records without it are unchanged. Code older than this field rejects files that contain it (unknown top-level key). Optional top-level `results` is output only: `sync_record` writes `AnalysisResult.to_record_json()` when `Pipeline.current_result()` is up to date (else drops it), and loading never reads it back. Any new top-level key must be added to `_TOP_KEYS` in `dataset.py`.

**Metrics**: `metrics/base.py` defines `Metric`/`MetricValue`/`MetricRegistry`; the 14 built-in dispersion metrics (σx, σy, radial σ, mean radius, CEP, R95, covariance ellipse, legacy equivalents, range-aware milliradian variants, etc.) are in `metrics/builtin.py`. Metrics needing more shots than are present return `None` → printed as "n/a". Legacy metrics intentionally use population stats (ddof=0) to match the old script; new metrics use sample stats (ddof=1).

**Workspace** (`workspace.py`): holds several open `Pipeline`s and produces the `--compare` table across datasets/setups.

**Geometry/viz**: `geometry.py` has pure helpers (point ordering, homography math) shared across stages; `viz.py` has preview-drawing helpers (each stage's `preview(ctx)` returns a debug image — edge map, warped image, mask with blob ids, final overlay with centroid/ES/CEP/R95).

**GUI** (`shotplot/gui/`, plan in `docs/superpowers/plans/2026-12-08-shotplot-gui.md`): `session.py` (`GuiSession`) is the Tk-free controller — it holds image, corners, target size and slider values, builds a `Pipeline` (ManualCorners → HomographyRectifier → HSVColorSegmenter → ContourBlobExtractor → RoundedAreaCounter → DefaultShotBuilder) and advances one role per `run_next()`, logging to a callback instead of raising. `steps.py` holds the step order, instruction copy and console summaries; `controls.py` maps sliders onto stage parameters (hue min > max writes two wrapped HSV ranges) and holds `COLOR_PRESETS`, the dot-colour menu shared by both GUIs (blue must equal `HSVColorSegmenter`'s `DEFAULT_BLUE`; `GuiSession.set_sliders` applies a preset with one re-run). `app.py`/`image_view.py`/`theme.py` are the only tkinter modules — keep logic out of them so it stays testable headless. Images reach Tk as PNG bytes via `cv.imencode` (no Pillow). Scroll-to-zoom maths is in `zoom.py` (Tk-free): `zoom_at` anchors the point under the cursor, never zooms out past `fit_transform`, caps at `MAX_PX_PER_IMAGE_PX`, and only clamps an axis the image overfills; `render_view` draws just the visible part. `web/app.js` mirrors `zoomAt`/`clampPan` — change both together.

**Web version** (`web/`, `shotplot/gui/bridge.py`, plan in `docs/superpowers/plans/2026-12-09-shotplot-web.md`): a static page that runs `shotplot` in the browser under Pyodide and is deployed to GitHub Pages by `.github/workflows/pages.yml` (tests on every PR with NumPy 2, deploy on push to `main`). `web/build.py` copies the page and zips every `shotplot` module except the four tkinter ones into `_site/shotplot.zip`; that zip must stay importable without tkinter (`tests/test_web_build.py` checks it). The build adds `?v=<hash of the sources>` to the page's `style.css`, `app.js` and `shotplot.zip` references (`VERSIONED_REFS`), so cached copies are never mixed across deploys; it fails if one of those references is renamed. `WebBridge` wraps `GuiSession`, returns JSON strings, downsizes photos over 4096 px (scaling corners back in saved records) and builds the downloads. `web/app.js` is view code only: keep logic in `bridge.py`, where it's tested headless. Pyodide is pinned (`PYODIDE_VERSION` in `web/build.py`, plus the URLs in `web/index.html` and `web/app.js`); bump all three together. Pyodide is a browser runtime the visitor downloads, not a `pip` dependency, so the OpenCV + NumPy rule below still holds for the package. Browser Python is 3.14 with NumPy 2, so `shotplot` must work on NumPy 1.26 and 2.x.

## Invariants to preserve

- **No new third-party dependencies.** OpenCv + NumPy only — this is a stated anti-goal, not an oversight. Don't reach for `skimage`, `imutils`, `sklearn`, `matplotlib`, or `pytest`.
- **Legacy strategies must reproduce the old script's numbers exactly** (to ±0.01 mm / the old script's 2-decimal printing). `tests/test_regression.py` + `tests/baselines/*.json` enforce this — a legacy-path regression is a bug, not an acceptable drift.
- `cv_nerf_accuracy_finder.py`, `ImageProcessor.py`, `ShotPlotQuantifier.py`, `nerf_cv_acc_plot_mapper.py` are frozen reference code — don't edit or import them from `shotplot`.
- Blob ids follow a `(y, x)` sort of centroids, so `ManualOverrideCounter` overrides can silently renumber if an upstream change (e.g. a colour-range tweak) changes which blobs exist; an override id matching no blob is a warning, not an error.
