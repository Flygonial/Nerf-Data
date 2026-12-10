# Shot Plot Analyzer — Design B OOP Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the procedural `cv_nerf_accuracy_finder.py` workflow with a `shotplot/` package built from swappable stages and observable parameters, loaded from JSON dataset records, that reproduces the old numbers exactly in legacy mode.

**Architecture:** A `Pipeline` runs an ordered list of role stages (source → corners → rectify → segment → blobs → count → shots) over a shared `Context`, then computes plugin `Metric`s on the resulting `ShotGroup`. Each stage owns a `ParameterSet` of self-describing `Parameter`s. When a parameter changes, the pipeline marks that stage dirty, so the next `run()` recomputes only from that stage onward. `DatasetRecord` JSON files (one per shoot) store the facts of the shoot plus each role's strategy and parameters.

**Tech Stack:** Python 3.10, OpenCV 4.8 (`cv2`), NumPy 1.26, stdlib `unittest`.

**Spec:** `docs/superpowers/specs/2026-11-30-oop-refactor-design.md`. Read it before starting any task.

## Global Constraints

- No new third-party dependencies. The `shotplot/` and `tests/` code imports only `cv2`, `numpy` and the stdlib. Never import `skimage`, `imutils`, `sklearn` or `matplotlib`.
- Tests use `unittest`. Run them all with: `python -m unittest discover -s tests -t . -v` from the repo root.
- `shotplot/` never imports GUI code. `cv.imshow` is allowed only in `shotplot/__main__.py`.
- Do not modify `cv_nerf_accuracy_finder.py`, `ImageProcessor.py`, `ShotPlotQuantifier.py` or `nerf_cv_acc_plot_mapper.py`.
- Lengths are mm internally. Accepted units are `mm, cm, m, in, ft, yd`.
- There is no global default target width or range. Every record states its own width.
- Legacy configuration = `ManualCorners` + `LegacyEdgeLengthRectifier` + `HSVColorSegmenter` (defaults) + `ContourBlobExtractor` (defaults) + `ArithmeticSeriesCounter(reference="min")` + `DefaultShotBuilder(integer_centroids=True)`. It must match the old script to ±0.01 mm.
- Default HSV range: lower (100,60,60), upper (135,255,255). Morphology: 3×3 kernel, open ×1, then close ×1.
- Metric definitions are exactly those in spec §5 "Metric definitions":
  - σ uses ddof=1; radial σ = √((σx²+σy²)/2).
  - CEP = measured median radius.
  - R95 = 2.45·radial σ.
  - Ellipse k = √5.991.
  - Legacy metrics use ddof=0.
  - Statistics need n ≥ 3, except: ES/H/V need n ≥ 2; count, centroid, mean radius and the legacy metrics need n ≥ 1.
- Commit messages end with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **Images whose path contains spaces or non-ASCII characters.** `cv.imread` on Windows returns `None` silently for non-ASCII paths. Load with `np.fromfile` + `cv.imdecode`. A missing file raises `FileNotFoundError` naming the path. *(Task 3 tests)*
2. **Corners given in any order or winding.** The result must equal the canonical tl, tr, br, bl ordering. Degenerate corners (fewer than 4, collinear, or zero area) raise `ValueError`, not a garbage warp. *(Task 2 tests)*
3. **Wrong colour range so no blobs are found.** The old code crashes on `min([])`. The new code returns an empty `ShotGroup`, every metric prints "n/a", and the report says no hits were found. *(Task 4 and Task 6 tests)*
4. **Groups of 1–2 shots.** Each metric returns `None` below its minimum n, never NaN or an exception. *(Task 5 tests)*
5. **Homography selected with no target height.** Raises `ValueError("target height required for HomographyRectifier")` at build time, not deep inside the warp. *(Task 7 tests)*

---

### Task 1: Parameter system

**Files:**
- Create: `shotplot/__init__.py` (empty docstring only), `shotplot/parameters.py`
- Test: `tests/__init__.py` (empty), `tests/test_parameters.py`

**Interfaces:**
- Produces:
  - `Parameter(key: str, label: str, default, *, kind: str = "float", min=None, max=None, step=None, units: str = "", choices: list | None = None, description: str = "", allow_none: bool = False)`
    - `kind` is one of `"float","int","bool","str","choice"`.
    - Attributes: `.value`, `.default`.
    - Methods: `.set(v) -> None`, `.reset()`, `.subscribe(fn: Callable[[Parameter], None])`, `.unsubscribe(fn)`, `.to_json()`, `.from_json(v)` (same as `set`).
  - `PointParameter(key, label, default: tuple[float, float], **kw)`. Value is a tuple of 2 floats; `to_json` returns a list.
  - `ColorRangeListParameter(key, label, default: list[tuple[tuple[int,int,int], tuple[int,int,int]]], **kw)`. H is clamped to 0–179 and S/V to 0–255.
  - `IntMapParameter(key, label, default: dict[int, int], **kw)`. JSON keys are strings, converted back to int. Values must be ≥ 0.
  - `ParameterSet(name: str, params: list[Parameter])`:
    - `__getitem__(key) -> Parameter`, `__iter__`
    - `value(key)`, `values() -> dict`, `update(**kw)`
    - `subscribe_all(fn: Callable[[Parameter], None])`
    - `to_json() -> dict`, `from_json(d: dict)`: an unknown key raises `KeyError` naming the key and the set.

- [ ] **Step 1: Write failing tests** in `tests/test_parameters.py`:
  - `test_float_clamps`: `Parameter("k","K",1.0,min=0,max=2).set(5)` → `.value == 2.0`.
  - `test_int_kind_casts`: `kind="int"`, `set(3.7)` → `3`.
  - `test_choice_rejects_unknown`: `set("x")` with `choices=["a","b"]` → `ValueError`.
  - `test_none_rejected_unless_allowed`: `set(None)` → `ValueError`; with `allow_none=True` → `.value is None`.
  - `test_notifies_only_on_change`: subscriber called once for `set(2)`, not called again for a second `set(2)`.
  - `test_reset`: returns to the default and notifies.
  - `test_color_range_clamps`: `[((200,-5,60),(135,300,255))]` → `[((179,0,60),(135,255,255))]`.
  - `test_int_map_json_roundtrip`: `from_json({"3": 2})` → `{3: 2}`; `to_json()` → `{"3": 2}`.
  - `test_set_from_json_unknown_key`: `ParameterSet("s",[p]).from_json({"nope":1})` → `KeyError`.
  - `test_subscribe_all`: one callback fires for changes to any member.
- [ ] **Step 2: Run** `python -m unittest tests.test_parameters -v` → expect `ModuleNotFoundError: shotplot.parameters`.
- [ ] **Step 3: Implement** `shotplot/parameters.py` with the interfaces above. Subclasses override one `_coerce(v)` hook. `set` calls `_coerce`, compares to the old value, assigns, and notifies.
- [ ] **Step 4: Run** the same command → all pass.
- [ ] **Step 5: Commit** `feat(shotplot): observable Parameter and ParameterSet`.

---

### Task 2: Geometry and domain objects

**Files:**
- Create: `shotplot/geometry.py`, `shotplot/domain.py`
- Test: `tests/test_geometry.py`, `tests/test_domain.py`

**Interfaces:**
- Produces, in `geometry.py`:
  - `order_points(pts) -> np.ndarray` returns (4,2) float32 in tl, tr, br, bl order, using pyimagesearch's sum/diff rule as in the old script. It raises `ValueError` if `pts` is not 4 points, or if the polygon area is below 1 px².
  - `legacy_four_point_transform(image, pts) -> np.ndarray`: copied byte-for-byte in behaviour from `cv_nerf_accuracy_finder.py:127-158`, including the `int()` truncation of edge lengths.
  - `auto_px_per_mm(corners_px, width_mm, height_mm | None) -> float`. It returns max(top, bottom edge) / width_mm. When the height is given, it returns max of that and max(left, right edge) / height_mm.
  - `homography_to_mm(corners_px, width_mm, height_mm) -> np.ndarray`: a 3×3 matrix mapping ordered corners to (0,0), (W,0), (W,H), (0,H).
- Produces, in `domain.py`:
  - `@dataclass Blob(id: int, contour: np.ndarray, area_px: float, centroid_px: tuple[float,float], circularity: float, solidity: float, n_hits: int = 1, n_hits_override: int | None = None)` with property `effective_hits`.
  - `@dataclass Shot(id: int, xy_px: tuple[float,float], xy_mm: tuple[float,float], blob_id: int)`.
  - `@dataclass Target(corners_px: np.ndarray, width_mm: float, height_mm: float | None, scale_mm_per_px: tuple[float,float])` with `warped_to_mm(pts_px: np.ndarray) -> np.ndarray`, which multiplies x by `sx` and y by `sy`.
  - `ShotGroup(shots: list[Shot], label: str = "", metadata: dict | None = None)` with:
    - `xy_mm` (N×2 array), `n`, `centroid()`, `radii()`, `pairwise_mm()`
    - `extreme_spread()`, `horizontal_spread()`, `vertical_spread()`
    - `sigma_x()`, `sigma_y()`, `sigma_radial()`, `mean_radius()`, `cep()`, `r95()`
    - `cov_ellipse(k=math.sqrt(5.991)) -> (semi_major, semi_minor, angle_deg)`
    - `legacy_avg_dist_to_center()`, `legacy_std_of_radii()`
    - `to_csv(path)`, which writes columns `shot_id,blob_id,x_mm,y_mm`.
  - Each statistic returns `None` below its minimum n (see Global Constraints).

- [ ] **Step 1: Write failing tests.**
  - `test_order_points_any_winding`: all 4 rotations and the reversed winding of a square give the same tl, tr, br, bl.
  - `test_order_points_degenerate`: 3 points, or 4 collinear points → `ValueError`.
  - `test_homography_maps_corners_to_mm`: `cv.perspectiveTransform` of the corners equals the mm rectangle within 1e-6.
  - `test_auto_px_per_mm`: a 400×200 px axis-aligned rect with W=200 mm → 2.0.
  - `test_legacy_transform_shape`: the T19 corners `[(1095,263),(1097,565),(865,564),(867,254)]` on a blank 1920×1080 image give the warped shape the old function produces. Compute the expected shape by calling the same maths inline in the test, or hard-code it after first running the old function once.
  - `test_group_stats_known_points`: shots at mm (0,0), (2,0), (0,2), (2,2):
    - centroid (1,1); ES = √8; H = V = 2
    - sigma_x = sigma_y = std([0,2,0,2], ddof=1) = 1.1547; sigma_radial = 1.1547
    - mean_radius = √2 = cep; r95 = 2.45 × 1.1547
    - legacy_std_of_radii = 0
  - `test_ellipse_axis_aligned`: points stretched along y → angle ≈ 90° (or −90°), and semi_major > semi_minor.
  - `test_small_n_returns_none`: n=1 → ES None and sigma_x None; mean_radius 0.0. n=2 → ES defined, sigma_x None.
  - `test_effective_hits_override`.
- [ ] **Step 2: Run** `python -m unittest tests.test_geometry tests.test_domain -v` → import failures.
- [ ] **Step 3: Implement** both modules. `pairwise_mm` uses NumPy broadcasting, not nested dicts.
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(shotplot): geometry helpers and ShotGroup statistics`.

---

### Task 3: Context, stage base, and the source, corner and rectify stages

**Files:**
- Create: `shotplot/context.py`, `shotplot/stages/__init__.py`, `shotplot/stages/base.py`, `shotplot/stages/source.py`, `shotplot/stages/corners.py`, `shotplot/stages/rectify.py`, `shotplot/viz.py`
- Test: `tests/synth.py` (fixture helper), `tests/test_stages_geometry.py`

**Interfaces:**
- Produces:
  - `Context`: `get(key)`, which raises `KeyError(f"'{key}' not produced yet (needed by ...)")`; `set(key, value, producer: str)`; `has(key)`; `drop(keys: Iterable[str])`.
  - `Stage(ABC)`:
    - class attributes `role: ClassVar[str]`, `REQUIRES: ClassVar[tuple[str, ...]]`, `PROVIDES: ClassVar[tuple[str, ...]]`
    - instance attributes `params: ParameterSet`, `enabled = True`
    - methods `process(ctx) -> None` (abstract), `preview(ctx) -> np.ndarray | None` (default None), `to_json() -> dict` (`{"strategy": cls.__name__, "params": ...}`)
  - Role base classes, with their `role` strings:
    - `ImageSource` = `"source"`
    - `CornerProvider` = `"corners"`
    - `Rectifier` = `"rectify"`
    - `HitSegmenter` = `"segment"`
    - `BlobExtractor` = `"blobs"`
    - `HitCounter` = `"count"`
    - `ShotBuilder` = `"shots"`
  - `ROLES = ["source","corners","rectify","segment","blobs","count","shots"]`.
  - Context keys:
    - `image` (BGR ndarray)
    - `corners_px` ((4,2) float32, ordered)
    - `target_spec` (dict with `width_mm`, `height_mm`, `range_mm`; set by the Pipeline)
    - `warped`
    - `target` (`Target`)
    - `mask`
    - `blobs_raw` (list[Blob])
    - `blobs` (list[Blob], counted)
    - `ref_area` (float)
    - `group` (`ShotGroup`)
  - `FileImageSource(path: str)`, with a param `path` (`kind="str"`). It loads via `cv.imdecode(np.fromfile(path, np.uint8), cv.IMREAD_COLOR)` and raises `FileNotFoundError(path)` if the file is missing or can't be decoded.
  - `ManualCorners(corners: list[tuple[float,float]])`. Params `corner_0..corner_3` are `PointParameter`s. It provides `corners_px = order_points(...)`, and its preview is the outline drawn on the image.
  - `ContourCorners()`. Params: `blur_ksize` (int, 5), `canny_low` (int, 250), `canny_high` (int, 255), `n_candidates` (int, 5), `approx_eps_frac` (float, 0.02). It reproduces `cv_nerf_accuracy_finder.py:94-96,162-175`, including converting to HSV before the blur. If no 4-point contour is found it raises `RuntimeError("no 4-corner target found")`. Its preview is the edge map.
  - `LegacyEdgeLengthRectifier()`, with no params. It provides `warped = legacy_four_point_transform(image, corners)` and `target` with `scale = (W/warped_w, W/warped_w)`. It ignores the height.
  - `HomographyRectifier()`. Param `px_per_mm` (float, `allow_none=True`, default None = auto via `auto_px_per_mm`). It warps with `diag(s,s,1) @ H` to size `(round(W*s), round(Hmm*s))` and sets the scale to `(1/s, 1/s)`. A `None` height raises `ValueError("target height required for HomographyRectifier")`.
  - `viz.fit_height(img, h=650)`, `viz.draw_outline(img, corners)`.
  - `tests/synth.py`: `make_scene(width_mm=400, height_mm=300, px_per_mm=2.0, dots_mm=[...], dot_radius_mm=5.0, dot_bgr=(255,0,0), camera_corners=[(100,80),(950,120),(900,700),(130,650)], canvas=(1000,800)) -> (image, camera_corners)`. It draws white paper with blue dots in rectified space, then warps the result into the camera canvas, which has a grey background.

- [ ] **Step 1: Write failing tests.**
  - `test_file_source_missing`: → `FileNotFoundError`.
  - `test_file_source_space_in_name`: writes a temp PNG named `"a b é.png"` with `cv.imencode(...).tofile`, and the stage loads it.
  - `test_manual_corners_orders`: corners given bottom-left first → `corners_px[0]` is the top-left.
  - `test_contour_corners_finds_synthetic_paper`: on `make_scene`, the 4 detected corners are each within 6 px of `camera_corners`.
  - `test_homography_rectifier_scale`: on `make_scene(...)` the warped shape is about (300·s, 400·s), and `target.scale_mm_per_px` is about 1/s.
  - `test_homography_requires_height`: → `ValueError`.
  - `test_legacy_rectifier_uniform_scale`: sx == sy == W / warped width.
- [ ] **Step 2: Run** `python -m unittest tests.test_stages_geometry -v` → import failures.
- [ ] **Step 3: Implement** the files listed above.
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(shotplot): context, stage roles, source/corner/rectify stages`.

---

### Task 4: Segmentation, blobs, counters and shot builder

**Files:**
- Create: `shotplot/stages/segment.py`, `shotplot/stages/blobs.py`, `shotplot/stages/counting.py`, `shotplot/stages/shots.py`
- Modify: `shotplot/viz.py` (add `draw_blobs(mask_or_img, blobs)`, which labels each blob with `id:n`)
- Test: `tests/test_stages_detection.py`

**Interfaces:**
- Consumes: the Task 3 context keys, `Blob`, `Shot`, `ShotGroup`, `Target.warped_to_mm`.
- Produces:
  - `HSVColorSegmenter()`. Params: `ranges` (`ColorRangeListParameter`, default blue), `kernel_size` (int 3, min 1, max 31), `open_iters` (int 1), `close_iters` (int 1). It ORs `inRange` over the ranges, then runs open and close with `np.ones((k,k), uint8)`. It provides `mask`.
  - `ContourBlobExtractor()`. Params: `min_area_px` (float 20), `min_area_rel` (float 0.0, min 0, max 1). It uses `findContours(RETR_EXTERNAL, CHAIN_APPROX_SIMPLE)` and keeps contours with `contourArea >= max(min_area_px, min_area_rel × median_area)`. It skips `m00 == 0`. The centroid is the float `(m10/m00, m01/m00)`. It assigns ids after sorting by `(round(cy), round(cx))` and provides `blobs_raw`.
  - `ArithmeticSeriesCounter()`. Params: `reference` (choice `["min","mean"]`, `"min"`), `l_area_bound` (0.9), `multishot_threshold` (0.95), `max_hits` (int 50). It copies the blobs and applies exactly the loop at `cv_nerf_accuracy_finder.py:279-292` (including `n_hits <= max_hits` in the while condition and the `n_hits == 1` guard). It provides `blobs` and `ref_area`.
  - `RoundedAreaCounter()`. Params: `circularity_min` (0.80), `solidity_min` (0.92). The reference is the median area of the round blobs, or the median of all blobs if none are round. Each blob's count is `max(1, round(area / ref))`.
  - `ManualOverrideCounter(inner: HitCounter)`. Its `params` holds `overrides` (`IntMapParameter`), and `inner.params` stays reachable as `.inner.params`. It runs the inner counter, then sets `n_hits_override` for the listed ids; an override of 0 removes that blob from the shots. Its `to_json()` returns `{"strategy": "ManualOverrideCounter", "params": {...}, "inner": inner.to_json()}`.
  - `DefaultShotBuilder()`. Param: `integer_centroids` (bool, False). When true, it applies `int()` to the centroid coordinates, matching the old `int(M["m10"]/M["m00"])`. For each blob it emits `effective_hits` shots with `xy_mm = target.warped_to_mm(...)`, and provides `group`.
  - Empty blobs: the counters set `ref_area = None` and `blobs = []`, and the builder produces an empty `ShotGroup`. No exception.
  - Previews:
    - the segmenter shows the mask;
    - the blob extractor shows `draw_blobs` of the raw blobs on the mask;
    - the counters show `draw_blobs` of the counted blobs on `warped`, labelled with each blob's `id:n`, so you can choose overrides from it.

- [ ] **Step 1: Write failing tests**, using `tests/synth.py` with `dot_radius_mm=5` and the stages chained by hand on a `Context`:
  - `test_segment_finds_blue_only`: a red dot is absent from the mask.
  - `test_segment_red_wrap`: ranges `[((0,80,80),(10,255,255)), ((170,80,80),(179,255,255))]` capture a red dot.
  - `test_blob_ids_stable`: shifting all dots by 1 px keeps each id on the same dot.
  - `test_rounded_counter_overlap`: 5 separate dots plus 2 pairs overlapping by 30% → counts sum to 9.
  - `test_series_counter_matches_old_loop`: blobs with areas `[100, 100, 190, 290]` and reference min → `[1, 1, 2, 3]`. Compute the expected values by running the old loop inline in the test.
  - `test_override`: `{id: 3}` → that blob's `effective_hits == 3`; `{id: 0}` → it is excluded from the group.
  - `test_shots_in_mm`: homography path, dots at known mm → each shot within 1.0 mm of its true position.
  - `test_no_blobs_empty_group`: a green-only scene → `group.n == 0`, no exception.
- [ ] **Step 2: Run** `python -m unittest tests.test_stages_detection -v` → import failures.
- [ ] **Step 3: Implement** the four stage files and `viz.draw_blobs`.
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(shotplot): segmentation, blob extraction, hit counters, shot builder`.

---

### Task 5: Metric plugins

**Files:**
- Create: `shotplot/metrics/__init__.py`, `shotplot/metrics/base.py`, `shotplot/metrics/builtin.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: the `ShotGroup` methods (Task 2).
- Produces:
  - `@dataclass MetricValue(name: str, label: str, value: float | tuple | None, units: str, kind: str)`. `kind` is `"length"`, `"angle"`, `"count"`, `"point"` or `"ellipse"`.
  - `Metric(ABC)`: `name`, `label`, `units`, `kind`, `description`, and `compute(group: ShotGroup, range_mm: float | None) -> MetricValue`.
  - `MetricRegistry`: `register(cls)` (also usable as a decorator), `all() -> list[Metric]`, `compute_all(group, range_mm) -> dict[str, MetricValue]`, with `DEFAULT_REGISTRY`.
  - Built-in metric names, in registration order:
    - `count`, `centroid`
    - `extreme_spread`, `horizontal_spread`, `vertical_spread`
    - `sigma_x`, `sigma_y`, `sigma_radial`, `mean_radius`, `cep`, `r95`, `cov_ellipse`
    - `legacy_avg_dist_to_center`, `legacy_std_of_radii`
    - `extreme_spread_mrad`, `sigma_radial_mrad`, `mean_radius_mrad`, `cep_mrad`, `r95_mrad`
  - The `*_mrad` metrics are `value_mm / (range_mm / 1000)` and are None when the range is None.
  - Labels: `extreme_spread` is "Extreme spread (ES)", `r95` is "R95 radius", and `legacy_avg_dist_to_center` is "Average distance to center (legacy)". No label contains "68%".

- [ ] **Step 1: Write failing tests.**
  - `test_registry_has_all_builtins`: exactly the 19 names, in order.
  - `test_values_match_group_methods` on the 4-point square.
  - `test_mrad_conversion`: ES √8 mm at range 10 000 mm → √8/10 mrad.
  - `test_mrad_none_without_range`.
  - `test_n1_n2_none`: n=1 and n=2 groups → every metric is `None` below its minimum n, and no exception.
  - `test_custom_metric_registers`: a local subclass decorated with a fresh `MetricRegistry().register` appears in `compute_all`.
- [ ] **Step 2: Run** `python -m unittest tests.test_metrics -v` → fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(shotplot): metric plugin registry and built-in metrics`.

---

### Task 6: Pipeline controller and AnalysisResult

**Files:**
- Create: `shotplot/pipeline.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes: the stages, `ROLES` and `Context` (Task 3), the metrics (Task 5).
- Produces:
  - `TargetSpec(width_mm: float, height_mm: float | None, range_mm: float | None)`, a `ParameterSet` subclass with params `width_mm` (min 1), `height_mm` (`allow_none`), `range_mm` (`allow_none`).
  - `Pipeline(stages: list[Stage], target: TargetSpec, metadata: dict | None = None, registry: MetricRegistry = DEFAULT_REGISTRY)`.
    - It sorts the stages by `ROLES`, and raises `ValueError` on a missing or duplicated role.
    - Methods: `stage(role) -> Stage`, `replace_stage(stage)`, `run(until: str | None = None) -> Context`, `result() -> AnalysisResult`, `subscribe(fn: Callable[[str, object], None])`.
    - Events: `"stage_completed"` with payload `(role, ctx)`, and `"result_ready"` with an `AnalysisResult`.
  - Dirty rules:
    - A stage-param change dirties from that role onward.
    - A `width_mm` or `height_mm` change dirties from `"rectify"`.
    - A `range_mm` change dirties only the metrics, so no stage re-runs.
    - `replace_stage` dirties from its role.
    - Dirtying drops the `PROVIDES` keys of every stage from that point onward.
    - For `ManualOverrideCounter`, both its own params and `inner.params` changes are subscribed.
  - `AnalysisResult`: `group`, `metrics: dict[str, MetricValue]`, `params_snapshot: dict` (role → `stage.to_json()`, plus `"target"`), and `previews: dict[str, np.ndarray]` (collected lazily via `stage.preview(ctx)`).
    - Methods: `report(units: str = "in") -> str`, `to_json() -> dict`, `to_csv(path)`.
  - `report()` prints:
    - the label, then each metric as `f"{label}: {value:.2f} {unit}"`, or `"n/a"` when the value is None;
    - lengths in both mm and the chosen unit;
    - when `group.n == 0`, the line `"No hits found — check the colour range."`.

- [ ] **Step 1: Write failing tests**, on a synthetic scene with stub-wrapped stages that count their `process` calls:
  - `test_full_run_produces_result`.
  - `test_segment_param_change_reruns_from_segment`: after `pipeline.stage("segment").params["kernel_size"].set(5)` and `run()`, the source, corners and rectify counts are unchanged, and segment through shots are +1.
  - `test_range_change_reruns_no_stage`: `target["range_mm"].set(10668)` → no stage count changes, and `result().metrics["cep_mrad"].value` is not None.
  - `test_width_change_reruns_from_rectify`.
  - `test_run_until`: `run(until="segment")` leaves `blobs` absent.
  - `test_replace_stage`: swapping to `RoundedAreaCounter` re-runs from count.
  - `test_report_wording`: contains "Extreme spread", contains no "68%", and n=0 gives the no-hits line.
  - `test_missing_role_raises`.
- [ ] **Step 2: Run** `python -m unittest tests.test_pipeline -v` → fail.
- [ ] **Step 3: Implement.** Keep `_dirty_index: int` (`len(ROLES)` = clean) and `_metrics_dirty: bool`.
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(shotplot): Pipeline controller with dirty-stage recompute`.

---

### Task 7: Dataset records and preset store

**Files:**
- Create: `shotplot/dataset.py`, `shotplot/presets.py`
- Test: `tests/test_dataset.py`

**Interfaces:**
- Produces, in `dataset.py`:
  - `UNIT_TO_MM = {"mm":1, "cm":10, "m":1000, "in":25.4, "ft":304.8, "yd":914.4}`.
  - `@dataclass Quantity(value: float, unit: str)` with `.mm`, `to_json()` and `from_json(d)`. An unknown unit raises `ValueError`.
  - `@dataclass DatasetRecord(image_path: str, target_width: Quantity, target_height: Quantity | None, range: Quantity | None, setup: dict, notes: str, pipeline: dict, version: int = 1)` with:
    - `from_json(d: dict) -> DatasetRecord`. It raises `ValueError` on: an unknown top-level key; a missing or null `target.width`; `version != 1`; or a `target` sub-key other than `width`/`height`.
    - `to_json() -> dict`, matching the spec's JSON shape exactly: keys `version, image_path, target{width,height}, range, setup, notes, pipeline`.
- Produces, in `presets.py`:
  - `STRATEGIES: dict[str, type[Stage]]`, covering all 11 concrete stage classes.
  - `build_pipeline(record, base_dir: Path) -> Pipeline`:
    - It resolves `image_path` relative to `base_dir` and passes it to `FileImageSource`.
    - For each role it builds the stage from `{"strategy", "params", "inner"?}`, then calls `stage.params.from_json(params)`.
    - It raises `ValueError` for an unknown strategy, and `ValueError("target height required for HomographyRectifier")` when the rectifier is `HomographyRectifier` and the height is None.
    - It sets `metadata = {**setup, "notes": notes, "image": image_path}`.
  - `sync_record(record, pipeline) -> DatasetRecord`, which copies the current stage params and the target width, height and range back into the record. Values are stored in the record's original units.
  - `PresetStore(directory: Path)` with `load(name) -> tuple[DatasetRecord, Pipeline]`, `save(name, record, pipeline)` (indent 2, UTF-8) and `list() -> list[str]`.
- The source role is implicit: the record has no `"source"` entry. `build_pipeline` adds `FileImageSource` itself.

- [ ] **Step 1: Write failing tests.**
  - `test_quantity_units`: 35 ft → 10668.0 mm; `"furlong"` → `ValueError`.
  - `test_record_roundtrip`: `from_json(to_json(r)) == r`.
  - `test_unknown_top_key_rejected`.
  - `test_missing_width_rejected`.
  - `test_setup_free_form_kept`: an arbitrary nested `setup` key survives the round trip.
  - `test_build_pipeline_legacy`: a record with the legacy config and a synthetic PNG in a temp dir → `pipeline.result().group.n` equals the number of dots.
  - `test_homography_without_height_rejected`.
  - `test_override_counter_json`: the nested `inner` round-trips through `sync_record`.
  - `test_store_save_load_list` in a temp dir.
- [ ] **Step 2: Run** `python -m unittest tests.test_dataset -v` → fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(shotplot): dataset records with units and preset store`.

---

### Task 8: Legacy baselines, the six migrated records, and regression tests

**Files:**
- Create: `tests/baselines/make_baselines.py`, `tests/baselines/*.json` (6 files), `presets/*.json` (6 files), `tests/test_regression.py`
- Add to git: the six images in the table below. They are untracked today, and the regression tests need them.

**Records** (id → image, width, corners from the `coords` lines in `cv_nerf_accuracy_finder.py`):

| id | image | width mm | corners |
|---|---|---|---|
| `t19_accufake_nitrofoam_fl_35ft_14bore` | `t19_accufake_nitrofoam_fl_35ft_14bore.jpg` | 411 | `(1095,263),(1097,565),(865,564),(867,254)` |
| `dbhc_14p5bore_50ft` | `39.5DBHC 50ft 14.5Bore.jpg` | 558 | `(271,381),(729,339),(716,933),(263,922)` |
| `dbhc_bcar_dzmax_50ft` | `39.5DBHC BCAR 50ft.jpg` | 558 | `(269,374),(728,327),(714,924),(263,914)` |
| `trion_6p5deg_4bcar_dzmax` | `6.5deg4BCARTrion.jpg` | 558 | `(324,497),(598,540),(598,943),(312,945)` |
| `lynx_5p5bcar_sfx6_dzmax` | `Lynx18in5.5BCARTest.jpg` | 558 | `(494,98),(835,174),(830,549),(491,546)` |
| `lynx_kury47_sfx3_dzmax` | `lynx47cmkuryv2.jpg` | 558 | `(574,143),(891,204),(905,563),(564,573)` |

- `image_path` is `"../<image>"` (relative to `presets/`).
- `height` is null for all six.
- `range`: T19 35 ft; both 39.5DBHC 50 ft; the others null.
- `setup` comes from the names. T19: `{"blaster":"T19","dart":"Accufake","foam":"Nitro","drive":"flywheel","bore_mm":14}`. The others get the blaster and barrel/muzzle descriptors from their comments, for example `{"blaster":"Lynx","barrel":"5.5° 3-BCAR","dart":"DZ Max","motors":"SF-X6"}`.
- `pipeline` is the legacy configuration from Global Constraints.

- [ ] **Step 1: Write `make_baselines.py`.** For each record it:
  - reads `cv_nerf_accuracy_finder.py` and swaps in the record's values using regexes on the active lines:
    - the line starting `coords = [`
    - the line starting `target_width = `
    - the uncommented line starting `image = cv.imread(`
  - runs the modified source via `exec` with `cv2.imshow`, `cv2.waitKey` and `cv2.destroyAllWindows` stubbed;
  - reads `len(point_array)`, `centroid`, `max_spread`, `max_horizontal_spread`, `max_vertical_spread`, `average_distance_to_center` and `std_dev_distance` from the exec globals;
  - writes `tests/baselines/<id>.json` with keys `n, centroid_mm, es_mm, h_mm, v_mm, mean_radius_mm, std_radii_mm`.

  Note: this script may import the old dependencies, because it runs the old code; `shotplot/` may not.
- [ ] **Step 2: Run** `python tests/baselines/make_baselines.py` → 6 JSON files. Check `t19...json`:
  - n = 15
  - es 309.98, h 205.50, v 263.96
  - mean_radius 96.06, std_radii 43.66
  - centroid (215.42, 216.96)

  If T19 does not match these, stop: the substitution is wrong.
- [ ] **Step 3: Write the 6 `presets/*.json` records**, and `tests/test_regression.py`. For each preset it loads the record with `PresetStore("presets")`, runs it, and asserts each baseline value is within 0.01, mapping:
  - `count` → n
  - `centroid` → centroid_mm
  - `extreme_spread` → es_mm
  - `horizontal_spread` → h_mm
  - `vertical_spread` → v_mm
  - `legacy_avg_dist_to_center` → mean_radius_mm
  - `legacy_std_of_radii` → std_radii_mm

  Use `unittest.skipUnless(image exists)` for each case.
- [ ] **Step 4: Run** `python -m unittest tests.test_regression -v` → 6 pass. If a case fails, debug the shotplot stage (most likely the int truncation or the blob order). Do not loosen the tolerance.
- [ ] **Step 5: Commit** the baselines, presets, test and the 6 images: `test(shotplot): legacy regression against old script on six datasets`.

---

### Task 9: CLI, previews and workspace comparison

**Files:**
- Create: `shotplot/__main__.py`, `shotplot/workspace.py`
- Modify: `shotplot/viz.py` (add `draw_group(warped, group, target)`: the centroid, the ES segment, and the CEP and R95 circles in px, converted with the target scale). Also modify `shotplot/stages/shots.py`, whose `DefaultShotBuilder.preview` returns `draw_group(...)`.
- Create or modify: `README.md`
- Test: `tests/test_cli.py`

**Interfaces:**
- Produces:
  - CLI: `python -m shotplot PRESET.json [PRESET.json ...] [--headless OUT_DIR] [--units in|mm] [--compare]`.
    - **Interactive, no `--headless`:** for each stage that has a preview, in role order, `cv.imshow(role, fit_height(img))` and `cv.waitKey(0)`, then print the report.
    - **`--headless OUT_DIR`:** write `<id>_<role>.png` for each preview, plus `<id>_shots.csv` and `<id>_report.txt`, and print the report. No windows.
    - **`--compare`:** print the `Workspace.compare()` table after the reports.
    - Exit code 0 on success. An error prints one line `error: <message>` and exits 2.
  - `Workspace()`: `open(path) -> Pipeline`, `results() -> dict[str, AnalysisResult]`, `compare(metrics: list[str] = ["count","extreme_spread","sigma_radial","mean_radius","cep","r95","cep_mrad"], units="in") -> str`. One row per dataset, with the dataset id and every `setup` key as columns, and "n/a" for None.

- [ ] **Step 1: Write failing tests.**
  - `test_headless_writes_outputs`: run `subprocess` with `sys.executable -m shotplot presets/t19_accufake_nitrofoam_fl_35ft_14bore.json --headless <tmp>`. Exit code is 0, `_report.txt` contains "Extreme spread", and `_shots.csv` has 16 lines. Skip if the image is missing.
  - `test_bad_preset_exit_2`: a nonexistent file → exit code 2, and stderr starts with "error:".
  - `test_compare_table`: two synthetic records → two rows, and the T19 `setup` column `blaster` is present.
- [ ] **Step 2: Run** `python -m unittest tests.test_cli -v` → fail.
- [ ] **Step 3: Implement** the CLI with `argparse`, plus the workspace and `viz.draw_group`.
- [ ] **Step 4: Run** the whole suite: `python -m unittest discover -s tests -t . -v` → everything passes. Then run `python -m shotplot presets/t19_accufake_nitrofoam_fl_35ft_14bore.json --headless out_check` and look at `out_check/*_shots.png` to confirm the overlay is sane. Delete `out_check/` afterwards.
- [ ] **Step 5: Add a short `README.md` section** "Running shotplot": install (`pip install opencv-python numpy`), the run command, the headless command, how to make a new record by copying a preset, and how to run the tests.
- [ ] **Step 6: Commit** `feat(shotplot): CLI, previews and dataset comparison`.
