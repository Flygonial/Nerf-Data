# OOP Refactor Proposals — Nerf Shot Plot Analyzer

Saved from an earlier chat session for reference. Proposal B was chosen; see `2026-11-30-oop-refactor-design.md`.

Two designs for refactoring `cv_nerf_accuracy_finder.py` (plus the partial `ImageProcessor.py` / `ShotPlotQuantifier.py` refactor) into an object-oriented codebase. Shared goal: every tunable value (corners, target size, color thresholds, cleanup kernel, calibration factors, per-blob overrides) lives in one editable place, and changing it re-runs only the stages after it.

Both designs build in:
- real-dimension homography (corners map straight to mm, separate width and height);
- robust single-dot reference area (median of round blobs);
- dispersion statistics (σx, σy, radial σ, mean radius, CEP, R95);
- scale-independent parameters (mm or relative to dot size).

## Shared domain objects
- `Blob` (dataclass): `id`, `contour`, `area_px`, `centroid_px`, `circularity` (4πA/P²), `solidity`, `n_hits`, `n_hits_override`; `effective_hits` property.
- `Shot` (dataclass): `id`, `xy_px`, `xy_mm`, `blob_id`.
- `ShotGroup`: `shots`, `label`, `metadata`; `xy_mm`, `n`, `centroid`, `pairwise_mm()`, `extreme_spread()`, `horizontal_spread()`, `vertical_spread()`, `sigma_x()`, `sigma_y()`, `sigma_radial()`, `mean_radius()`, `cep()`, `r95()`, `cov_ellipse(k)`, `legacy_avg_dist_to_center()`, `legacy_std_of_radii()`, `summary(units)`, `to_csv(path)`.

## Proposal A: Parameter dataclasses + staged pipeline behind a single Session facade
Settings are `@dataclass`es grouped into `PipelineParams` (`TargetGeometry`, `CornerDetectParams`, `ColorRange`, `SegmentationParams`, `BlobFilterParams`, `HitCountParams`, `DisplayParams`) with JSON save/load. The algorithms are stateless functions in `geometry.py`, `corners.py`, `detection.py`, `counting.py` and `viz.py`. A `ShotPlotSession` owns the image and the params, caches each stage's output (`corners → homography → warped → mask → blobs → counts → shots → group`) and tracks which stages are out of date. `update(section, **fields)` marks the stages after that section as out of date, and `run(until)` recomputes them. Pros: few concepts, fast to build. Cons: a new algorithm means another `elif`, and GUI controls are written by hand.

## Proposal B: Strategy stages + observable Parameter objects
- **Parameters:** `Parameter[T]` (key, label, value, default, min, max, step, units, choices, description, listeners; `set`/`reset`/`subscribe`/`to_json`), `PointParameter`, `ColorRangeParameter`, `ParameterSet`.
- **Stages:** a `Stage` ABC (`name`, `params`, `enabled`, `requires()`, `provides()`, `process(ctx)`, `preview(ctx)`). The roles and their implementations:
  - `ImageSource`: `FileImageSource`, later `VideoFrameSource`
  - `CornerProvider`: `ManualCorners`, `ContourCorners`
  - `Rectifier`: `HomographyRectifier`, `LegacyEdgeLengthRectifier`
  - `HitSegmenter`: `HSVColorSegmenter`, later `SampledColorSegmenter`
  - `BlobExtractor`: `ContourBlobExtractor`
  - `HitCounter`: `ArithmeticSeriesCounter`, `RoundedAreaCounter`, `CircleFitCounter`, with the `ManualOverrideCounter` decorator
  - `ShotBuilder`: `DefaultShotBuilder`
- **Containers:** `Context` (blackboard with `get`/`set`/`invalidate_from`), `Target`, `AnalysisResult`.
- **Metrics:** a `Metric` ABC and a `MetricRegistry`, with the built-ins Count, Centroid, ExtremeSpread, HorizontalSpread, VerticalSpread, SigmaX, SigmaY, RadialSigma, MeanRadius, CEP, R95, CovarianceEllipse, LegacyAvgDistToCenter and LegacyStdOfRadii.
- **Controller:** `Pipeline` (`add_stage`, `replace_stage`, `on_param_changed`, `run(until)`, `subscribe`, `result`), `PresetStore`, and `Session`/`Workspace` with `compare()`.
- **GUI (future):** `ParameterPanel` is generated from `stage.params`, `ImageView` shows `stage.preview()`, `StatsTable` shows `AnalysisResult.metrics`. The Pipeline never imports GUI code.

Pros: GUI generated from the model, new algorithms plug in, strategies can be swapped and compared. Cons: about 2–3 times the classes, more indirection.
