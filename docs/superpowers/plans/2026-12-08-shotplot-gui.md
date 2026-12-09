# shotplot GUI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A single-window tkinter app that loads an annotated shot-plot photo, lets the user click the 4 target corners, then steps through the `shotplot` pipeline one stage per "Run next" click, with live-tuning sliders and a console showing each stage's output.

**Architecture:** A Tk-free controller (`GuiSession`) owns the image, corners, target size, slider values and a `shotplot.Pipeline`, and advances one pipeline role per `run_next()`. Thin tkinter view code (`ImageView`, `ShotPlotApp`) only renders the controller's state and forwards clicks/keys. Slider definitions and step copy live in their own small modules so they're unit-testable without a display.

**Tech Stack:** Python 3.10, tkinter/ttk (Tk 8.6, stdlib), OpenCV 4.8, NumPy 1.26. Images go to Tk as PNG bytes (`cv.imencode` → `tk.PhotoImage(data=...)`): **no Pillow**.

**Spec:** the user's request (quoted in "Request" below) plus `docs/superpowers/specs/2026-11-30-oop-refactor-design.md` (constraints the GUI inherits).

## Request (verbatim intent)

One screen, no splash or page flow. A vertical bar on the left holds: an upload input for the annotated image; sliders for colour-detection and area-filtering parameters; a "Run next" button in a different colour below them; a terminal-style stdout below that. The image display is to the right of that bar. Instructions run along the bottom, the first being `Select the 4 corners of the target. Hit [space] to undo`. Each "Run next" click loads the next pipeline step, then reports its output in the stdout.

## Design decisions (made in planning; the user reviews these)

1. **tkinter + ttk `clam` theme**, custom palette. No new dependency: PNG previews go straight into `tk.PhotoImage`. Resizing for display uses `cv.resize` before encoding.
2. **Target size inputs are added to the sidebar** (width, height, unit `in|mm|cm`; optional range with unit `ft|m|yd`). The pipeline can't report mm without them. Fields start **empty** because the spec forbids a silent default target size. Comma decimals (`8,5`) are accepted.
3. **Rectifier = `HomographyRectifier`** (needs width + height). **Counter = `RoundedAreaCounter`** (the spec's newer, speck-tolerant counter). The legacy strategies stay CLI/preset-only.
4. **Step sequence.** Clicking 4 corners is the first step, then each Run next shows one stage: `rectify` (straightened target) → `segment` (colour mask) → `blobs` (outlined regions) → `count` (`id:hits` labels) → `shots` (overlay plus full report). After `shots` the button reads **Finished** and is disabled.
5. **Sliders re-run live.** Moving a slider (debounced 150 ms) re-runs the pipeline up to the *current* step and refreshes the preview and console. Sliders for stages not reached yet just store their value.
6. **Sliders (6):** Dot colour, which sets `HSVColorSegmenter.ranges`: Hue min, Hue max, Saturation min, Value min (S/V max fixed at 255). If Hue min > Hue max, two ranges are written that wrap through 179/0, so **red dots work**. Dot size filter, which sets `ContourBlobExtractor`: Min area (px², 0–1000, step 5) and Min area vs median (0–1, step 0.05).
7. **Undo = Space** (as requested), also **Ctrl+Z**. Both are ignored while the cursor is in a text field. Undo always removes the last corner and returns to the corner step, so it's also how you redo the corners after advancing.
8. **"stdout" is a read-only console widget** fed by the session's log callback, not a `sys.stdout` redirect. Errors (bad corners, unreadable file, invalid size) appear there in red and never as exception dialogs.
9. **Save record…** button writes a normal dataset record JSON, the same format the CLI and `presets/` use. Work isn't lost, and a GUI session can be re-run with `python -m shotplot`.
10. Launch: `python -m shotplot.gui [IMAGE]`.

## Global Constraints

- No new third-party dependencies: tkinter (stdlib), `cv2`, `numpy` only. Do not import `PIL`.
- Tests use `unittest` only (no pytest). Run from repo root: `python -m unittest discover -s tests -t . -v`.
- Do not modify anything outside `shotplot/gui/`, `tests/test_gui_*.py`, `README.md`, `CLAUDE.md`; the existing pipeline/regression tests must keep passing untouched.
- `shotplot/gui/session.py`, `controls.py`, `steps.py` must not import `tkinter`.
- Image files are read with `np.fromfile` + `cv.imdecode` (handles OneDrive/non-ASCII paths), never `cv.imread`.
- Instruction copy is exact as given in Task 2.
- Work on a new branch `feature/gui` cut from `refactor/oop-design-b`.

## Review Focus

1. **Clicks in the letterbox area around the image, or a 5th click**: ignored, with no corner added and no crash (tests in Tasks 3 and 4).
2. **Pressing Space while typing in a size field**: types nothing odd and must *not* undo a corner (test in Task 5).
3. **Large phone photos (4000×3000 JPEG)**: the displayed image is resized to the view before encoding. A PNG of the full-resolution photo must never be sent to Tk (test in Task 4).
4. **Paths with spaces/non-ASCII (OneDrive)**: the image loads (test in Task 3).
5. **Size fields left blank, `8,5`, `abc`, `0`**: give a clear console error or parse correctly, with no exception (test in Task 3).

---

### Task 1: Slider bindings

**Files:**
- Create: `shotplot/gui/__init__.py` (empty), `shotplot/gui/controls.py`
- Test: `tests/test_gui_controls.py`

**Interfaces:**
- Produces:
  - `hsv_ranges(h_min: int, h_max: int, s_min: int, v_min: int) -> list[tuple[tuple[int,int,int], tuple[int,int,int]]]`
  - `read_hsv(ranges) -> tuple[int, int, int, int]` (inverse of `hsv_ranges`; for a single range read `lo.h, hi.h, lo.s, lo.v`; for the wrapped pair read `r0.lo.h, r1.hi.h, r0.lo.s, r0.lo.v`)
  - `@dataclass(frozen=True) SliderSpec(key: str, label: str, group: str, role: str, minimum: float, maximum: float, step: float, get: Callable[[Stage], float], set: Callable[[Stage, float], None])`
  - `SLIDERS: tuple[SliderSpec, ...]` with keys, in order: `hue_min, hue_max, sat_min, val_min` (group `"Dot colour"`, role `"segment"`, 0–179 / 0–179 / 0–255 / 0–255, step 1), `min_area_px` (group `"Dot size filter"`, role `"blobs"`, 0–1000, step 5), `min_area_rel` (same group/role, 0–1, step 0.05)
  - `slider(key: str) -> SliderSpec`

- [ ] **Step 1: Write the failing tests**

```python
class TestHsv(unittest.TestCase):
    def test_plain_range(self):
        self.assertEqual(hsv_ranges(100, 135, 60, 60), [((100, 60, 60), (135, 255, 255))])
    def test_red_wraps(self):
        self.assertEqual(hsv_ranges(170, 10, 80, 80),
                         [((170, 80, 80), (179, 255, 255)), ((0, 80, 80), (10, 255, 255))])
    def test_read_roundtrip(self):
        for args in [(100, 135, 60, 60), (170, 10, 80, 80)]:
            self.assertEqual(read_hsv(hsv_ranges(*args)), args)

class TestSliders(unittest.TestCase):
    def test_keys_in_order(self):
        self.assertEqual([s.key for s in SLIDERS],
                         ["hue_min", "hue_max", "sat_min", "val_min", "min_area_px", "min_area_rel"])
    def test_defaults_within_bounds(self):
        stages = {"segment": HSVColorSegmenter(), "blobs": ContourBlobExtractor()}
        for s in SLIDERS:
            self.assertTrue(s.minimum <= s.get(stages[s.role]) <= s.maximum, s.key)
    def test_set_hue_min_rewrites_ranges(self):
        seg = HSVColorSegmenter()
        slider("hue_min").set(seg, 90)
        self.assertEqual(seg.params.value("ranges"), [((90, 60, 60), (135, 255, 255))])
    def test_set_hue_min_above_max_wraps(self):
        seg = HSVColorSegmenter()
        slider("hue_min").set(seg, 170)
        self.assertEqual(len(seg.params.value("ranges")), 2)
    def test_set_min_area(self):
        blobs = ContourBlobExtractor()
        slider("min_area_px").set(blobs, 55)
        self.assertEqual(blobs.params.value("min_area_px"), 55.0)
```

- [ ] **Step 2: Run, expect ImportError**

Run: `python -m unittest tests.test_gui_controls -v` → FAIL (`No module named 'shotplot.gui'`)

- [ ] **Step 3: Implement `shotplot/gui/controls.py`**

HSV setters: `read_hsv` the current ranges, replace the one component, write `hsv_ranges(...)` back with `stage.params["ranges"].set(...)`. Area setters call `stage.params[key].set(value)`.

- [ ] **Step 4: Run, expect PASS**

Run: `python -m unittest tests.test_gui_controls -v`

- [ ] **Step 5: Commit**

```bash
git add shotplot/gui/__init__.py shotplot/gui/controls.py tests/test_gui_controls.py
git commit -m "feat(gui): slider bindings for colour and area parameters"
```

---

### Task 2: Step definitions and console summaries

**Files:**
- Create: `shotplot/gui/steps.py`
- Test: `tests/test_gui_steps.py`

**Interfaces:**
- Produces:
  - `INSTR_NO_IMAGE = "Upload the annotated shot-plot image to begin."`
  - `INSTR_CORNERS = "Select the 4 corners of the target. Hit [space] to undo"`
  - `INSTR_CORNERS_DONE = "Corners set. Enter the target width and height, then press Run next."`
  - `@dataclass(frozen=True) Step(role: str, title: str, instruction: str, summarize: Callable[[Context], list[str]])`
  - `STEPS: tuple[Step, ...]`, roles in order `rectify, segment, blobs, count, shots`, titles `"Straighten target"`, `"Detect dot colour"`, `"Find dots"`, `"Count hits"`, `"Results"` (the session logs each as `f"[{i + 1}/5] {title}"`), with exactly these instructions:
    - rectify: `"Check the target is straight and square. Run next to detect the dots."`
    - segment: `"White areas are the detected dot colour. Adjust Dot colour until only the dots are white."`
    - blobs: `"Each outlined region is one dot. Raise Min area to drop specks."`
    - count: `"Labels read id:hits. Overlapping dots should show 2 or more hits."`
    - shots: `"Done. Results are in the console. Adjust a slider to re-run, or Save record."`
  - Summary lines (exact formats):
    - rectify: `f"Rectified: {w}×{h} px ({1/scale_x:.2f} px/mm)"` from `ctx["warped"].shape` and `ctx["target"].scale_mm_per_px`
    - segment: `f"Colour mask: {pct:.1f}% of target"`, the share of nonzero pixels in `ctx["mask"]`
    - blobs: `f"Blobs: {n} found"`, plus `f" (area {min:.0f}–{max:.0f} px²)"` when n > 0
    - count: `f"Hits: {total} in {n} blobs (reference dot {ref:.0f} px²)"`, then one line `f"  blob {id}: {hits} hits"` per blob with `effective_hits > 1`. With no blobs: `"Hits: 0"`
    - shots: `[]` (the session appends the full report)

- [ ] **Step 1: Write the failing tests** using a hand-built `Context` (no images on disk):

```python
def test_roles_order(self):
    self.assertEqual([s.role for s in STEPS], ["rectify", "segment", "blobs", "count", "shots"])
def test_first_instruction_exact(self):
    self.assertEqual(INSTR_CORNERS, "Select the 4 corners of the target. Hit [space] to undo")
def test_rectify_summary(self):   # warped zeros (300, 400, 3); Target(..., scale_mm_per_px=(0.5, 0.5))
    self.assertEqual(step("rectify").summarize(ctx), ["Rectified: 400×300 px (2.00 px/mm)"])
def test_segment_summary(self):   # 100×100 mask with a 10×10 white square
    self.assertEqual(step("segment").summarize(ctx), ["Colour mask: 1.0% of target"])
def test_blobs_summary_empty(self):
    self.assertEqual(step("blobs").summarize(ctx), ["Blobs: 0 found"])
def test_count_summary_lists_multi_hit_blobs(self):  # blobs n_hits [1, 2], ref_area 300
    self.assertEqual(step("count").summarize(ctx),
                     ["Hits: 3 in 2 blobs (reference dot 300 px²)", "  blob 1: 2 hits"])
```
(`step(role)` is a local test helper over `STEPS`.)

- [ ] **Step 2: Run, expect FAIL**: `python -m unittest tests.test_gui_steps -v`
- [ ] **Step 3: Implement `shotplot/gui/steps.py`**
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit**: `git commit -m "feat(gui): step instructions and per-stage console summaries"`

---

### Task 3: GuiSession controller

**Files:**
- Create: `shotplot/gui/session.py`
- Test: `tests/test_gui_session.py`

**Interfaces:**
- Consumes: `SLIDERS`, `slider` (Task 1); `STEPS`, `INSTR_*` (Task 2); `Pipeline`, `TargetSpec` (`shotplot/pipeline.py`); stage classes; `DatasetRecord`, `Quantity`, `UNIT_TO_MM` (`shotplot/dataset.py`); `PresetStore` (`shotplot/presets.py`).
- Produces:
  - `parse_length(text: str, what: str, required: bool = True) -> float | None`. Strips whitespace and turns `,` into `.`. Blank gives `ValueError(f"{what} is required")`, or `None` if not required. A non-number gives `ValueError(f"{what} must be a number")`. ≤ 0 or non-finite gives `ValueError(f"{what} must be greater than 0")`.
  - `class GuiSession`:
    - `__init__(self, log: Callable[[str, str], None] = lambda text, level: None)`, where level is one of `"info" | "error" | "result"`
    - attributes: `image: np.ndarray | None`, `image_path: Path | None`, `corners: list[tuple[float, float]]`, `step_index: int` (−1 = picking corners; i = `STEPS[i]` shown last), `pipeline: Pipeline | None`
    - `load_image(path) -> bool`. Resets corners, step and pipeline, and keeps slider values. Logs an error and returns False if unreadable.
    - `add_corner(x: float, y: float) -> bool`. False if there's no image, there are already 4 corners, or the point is outside the image bounds.
    - `undo_corner() -> None`. Pops the last corner (if any) and sets `step_index = -1`.
    - `set_target(width: float, height: float, unit: str, range_value: float | None = None, range_unit: str = "ft") -> None`. Stores the values in mm. If a pipeline exists, updates `pipeline.target` and re-runs the current step when `step_index >= 0`.
    - `can_run_next() -> bool`, `finished: bool` (property)
    - `run_next() -> np.ndarray | None`. Returns the preview of the step reached. Logs `f"[{i + 1}/5] {STEPS[i].title}"`, then the summary lines (`"info"`). On `shots` it logs `result.report(units)` as `"result"`, with units `"in"` if the target unit is `"in"`, else `"mm"`. Every exception is logged as `"error"` and returns None with `step_index` unchanged. Precondition errors: `"Select all 4 corners first."`, `"Enter the target width and height first."`
    - `set_slider(key: str, value: float) -> np.ndarray | None`. Stores the value and applies it to the live stage. Returns a fresh preview (and logs the summary) only when the slider's role is at or before the current step. Otherwise it returns None and logs nothing.
    - `slider_value(key: str) -> float`
    - `instruction() -> str`. Returns `INSTR_NO_IMAGE`, then `INSTR_CORNERS` (fewer than 4 corners), `INSTR_CORNERS_DONE` (4 corners, step −1), then `STEPS[step_index].instruction`.
    - `save_record(path) -> None`. Raises `RuntimeError("Run the analysis before saving.")` if there's no pipeline.
- Pipeline build (inside `run_next` when `pipeline is None`): stages are `FileImageSource(str(image_path))`, `ManualCorners(corners)`, `HomographyRectifier()`, `HSVColorSegmenter()`, `ContourBlobExtractor()`, `RoundedAreaCounter()` and `DefaultShotBuilder()`. Apply the stored slider values to each stage. `metadata={"id": image_path.stem}`. When corners change and a pipeline exists, set `corner_0..3` on `pipeline.stage("corners").params`. Each step runs `pipeline.run(until=role)`; the `shots` step then calls `pipeline.result()`. Preview is `pipeline.stage(role).preview(pipeline.ctx)`.
- `save_record`: `DatasetRecord(image_path=image_path.name, target_width=Quantity(w, unit), target_height=Quantity(h, unit), range=Quantity(r, range_unit) or None)`. Set `pipeline.source_dir = image_path.parent`, then call `PresetStore(path.parent).save(path.stem, record, pipeline)`. The image path then ends up relative to the record.

Test fixture: `make_scene(dots_mm=[(100, 100), (150, 110), (130, 160), (200, 120)])` written with `cv.imencode(".png", img)[1].tofile(...)` into a `tempfile.TemporaryDirectory()` **subfolder named `"tëst dir"`**. Corners come from `make_scene`. Target is `set_target(400, 300, "mm")`. Logs are captured into a list of `(text, level)`.

- [ ] **Step 1: Write the failing tests**

```python
test_parse_length_cases:  parse_length("8,5","Target height")==8.5; "" -> "Target width is required";
                          "abc" -> "... must be a number"; "0" -> "... must be greater than 0";
                          parse_length("", "Range", required=False) is None
test_initial_instruction:            instruction() == INSTR_NO_IMAGE
test_load_image_non_ascii_path:      load_image(...) is True; instruction() == INSTR_CORNERS
test_load_missing_image_logs_error:  False; an "error" log contains "image not found"
test_corner_limits:                  4 adds True; 5th False; add outside bounds (-5, -5) False; undo -> 3 corners
test_run_next_needs_corners:         3 corners -> run_next() is None; error "Select all 4 corners first."
test_run_next_needs_target:          4 corners, no set_target -> error "Enter the target width and height first."
test_steps_advance_in_order:         5 run_next() all non-None; finished; a "result" log contains "Shots: 4";
                                     a 6th run_next() logs nothing new
test_slider_reruns_current_step:     advance to blobs; set_slider("min_area_px", 1000) non-None;
                                     last info log == "Blobs: 0 found"
test_slider_for_later_stage_is_stored_only: at rectify; set_slider("min_area_px", 50) is None; no new logs;
                                     advancing to blobs uses 50 (pipeline.stage("blobs").params.value("min_area_px")==50)
test_slider_persists_across_image_load: set_slider("hue_min", 90) before load; run to segment;
                                     pipeline.stage("segment").params.value("ranges")[0][0][0] == 90
test_undo_after_advancing:           advance 2 steps; undo -> step_index -1, 3 corners, instruction INSTR_CORNERS;
                                     re-add corner, run_next -> step_index 0
test_runtime_error_is_logged:        load, then delete the file, add corners, set target, run_next() is None;
                                     an "error" log; step_index still -1
test_save_record_roundtrip:          finish; save_record(tmp/"rec.json"); PresetStore.load_path gives a pipeline
                                     whose result().group.n == 4
```

- [ ] **Step 2: Run, expect FAIL**: `python -m unittest tests.test_gui_session -v`
- [ ] **Step 3: Implement `shotplot/gui/session.py`**
- [ ] **Step 4: Run, expect PASS**. Then run the full suite: `python -m unittest discover -s tests -t . -v`.
- [ ] **Step 5: Commit**: `git commit -m "feat(gui): Tk-free GuiSession stepping the pipeline"`

---

### Task 4: Image view (fit/transform + canvas)

**Files:**
- Create: `shotplot/gui/image_view.py`
- Test: `tests/test_gui_image_view.py`

**Interfaces:**
- Produces:
  - `Fit = tuple[float, float, float]` (scale, off_x, off_y)
  - `fit_transform(img_w: int, img_h: int, view_w: int, view_h: int) -> Fit`. Uniform scale `min(view_w/img_w, view_h/img_h)` (upscaling allowed), image centred.
  - `view_to_image(x, y, fit, img_w, img_h) -> tuple[float, float] | None`. None outside the image.
  - `image_to_view(x, y, fit) -> tuple[float, float]`
  - `fit_image(img: np.ndarray, view_w: int, view_h: int) -> tuple[np.ndarray, Fit]`. Resized with `cv.INTER_AREA` when shrinking, else `INTER_LINEAR`. Grayscale is converted to BGR.
  - `class ImageView(tk.Canvas)`: `__init__(master, on_click: Callable[[float, float], None], **kw)`. `show(img: np.ndarray | None, corners: list[tuple[float, float]] = ())` draws the fitted image plus numbered corner markers (radius 6, accent colour) and the lines between consecutive corners, closing the polygon at 4. `None` shows a centred `"No image"` text. It redraws on `<Configure>`, debounced 100 ms. A left click calls `on_click` with image coordinates, and only when they're inside the image. The PNG is encoded with `cv.imencode` and passed as `tk.PhotoImage(data=...)`. Keep a reference to the PhotoImage on `self`.

- [ ] **Step 1: Write the failing tests** (pure functions, no Tk):

```python
test_fit_wide_image:  fit_transform(2000, 1000, 500, 500) == (0.25, 0.0, 125.0)
test_roundtrip:       view_to_image(*image_to_view(300, 400, fit), fit, 2000, 1000) == approx (300, 400)
test_letterbox_click_is_none:  view_to_image(250, 10, fit_transform(2000,1000,500,500), 2000, 1000) is None
test_large_photo_is_shrunk:    fit_image(np.zeros((3000,4000,3),np.uint8), 800, 600)[0].shape == (600, 800, 3)
test_gray_becomes_bgr:         fit_image(np.zeros((10,10),np.uint8), 20, 20)[0].shape == (20, 20, 3)
```

- [ ] **Step 2: Run, expect FAIL**: `python -m unittest tests.test_gui_image_view -v`
- [ ] **Step 3: Implement `shotplot/gui/image_view.py`**
- [ ] **Step 4: Run, expect PASS**
- [ ] **Step 5: Commit**: `git commit -m "feat(gui): fitted image canvas with corner markers"`

---

### Task 5: Main window, theme, entry point, docs

**Files:**
- Create: `shotplot/gui/theme.py`, `shotplot/gui/app.py`, `shotplot/gui/__main__.py`
- Modify: `README.md` (add a "GUI" section after "Running shotplot"), `CLAUDE.md` (add the GUI command; describe `shotplot/gui/` in Architecture; fix the single-test example to `python -m unittest tests.test_pipeline.TestPipeline.test_run_until -v`. The current example names a class and test that don't exist.)
- Test: `tests/test_gui_app.py`

**Interfaces:**
- Consumes: `GuiSession`, `parse_length` (Task 3); `ImageView` (Task 4); `SLIDERS` (Task 1).
- Produces:
  - `theme.py`: palette constants `BG="#f5f6f8"`, `PANEL="#ffffff"`, `BORDER="#e2e5ea"`, `TEXT="#1f2937"`, `MUTED="#6b7280"`, `ACCENT="#2563eb"`, `ACCENT_ACTIVE="#1d4ed8"`, `CONSOLE_BG="#1e1e1e"`, `CONSOLE_FG="#d4d4d4"`, `CONSOLE_ERROR="#f48771"`, `CONSOLE_RESULT="#9cdcfe"`, `INSTR_BG="#eef2ff"`, `INSTR_FG="#1e3a8a"`. Fonts: UI `("Segoe UI", 10)`, section header `("Segoe UI Semibold", 10)`, console `("Consolas", 9)`, instruction `("Segoe UI Semibold", 11)`. `apply_theme(root: tk.Tk) -> None` uses theme `clam` and defines the styles `Sidebar.TFrame`, `Section.TLabel`, `Accent.TButton` (white on ACCENT, ACCENT_ACTIVE when active, disabled greyed) and `Instruction.TLabel`.
  - `app.py`: `class ShotPlotApp(tk.Tk)`, `__init__(self, image_path: str | None = None)`, title `"shotplot"`, min size 1000×640, start 1280×800.
    - Layout: `grid` with sidebar column (fixed 320 px) | `ImageView` (weight 1). An instruction bar spans the full bottom row.
    - Sidebar, top to bottom:
      - Image section: `Choose image…` and `Save record…` buttons side by side, filename label (muted).
      - Target section: Width / Height entries + unit combobox (`in`, `mm`, `cm`; default `in`, readonly), Range entry + unit combobox (`ft`, `m`, `yd`; default `ft`). Entries commit on `<Return>`/`<FocusOut>` via `parse_length` → `session.set_target`. A `ValueError` is logged to the console as an error.
      - One labelled section per `SliderSpec.group`, holding a `ttk.Scale` + right-aligned value label per slider. The `command` is debounced 150 ms → `session.set_slider`.
      - Full-width `Accent.TButton` "Run next" (text becomes "Finished" and the button disables when `session.finished`).
      - Console: `tk.Text` (CONSOLE colours, read-only, with scrollbar) filling the remaining height. Tags `error`/`result` use their colours.
    - Public methods (also used by tests): `load_image(path: str) -> None`, `run_next() -> None`, `undo() -> None`, `console_text() -> str`, `refresh() -> None` (re-renders view + instruction + button state from the session).
    - Key bindings on the root: `<space>` and `<Control-z>` → `_on_undo_key(event)`, which returns without acting when `event.widget` is a `tk.Entry`/`ttk.Entry`/`ttk.Combobox`.
    - File dialogs: `filedialog.askopenfilename` with filetypes `("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff")`; `asksaveasfilename(defaultextension=".json", initialfile=f"{stem}.json")`.
  - `__main__.py`: `main(argv=None) -> int` parses optional `IMAGE`, runs `ShotPlotApp(image).mainloop()`, returns 0.

- [ ] **Step 1: Write the failing smoke tests.** Each creates `ShotPlotApp()` in `setUp`, calls `self.skipTest` on `tk.TclError` (no display), then `withdraw()`, and `destroy()` in `tearDown`. Synthetic image as in Task 3.

```python
test_walkthrough:  app.load_image(p); 4x app.session.add_corner(*c); app.session.set_target(400, 300, "mm");
                   5x app.run_next(); "Rectified:" in console_text() and "Shots: 4" in console_text();
                   run-next button state is disabled and text == "Finished"
test_space_in_entry_does_not_undo:  4 corners; app._on_undo_key(SimpleNamespace(widget=<width entry>));
                   len(app.session.corners) == 4
test_space_on_canvas_undoes:        app._on_undo_key(SimpleNamespace(widget=app.view)); 3 corners
test_bad_width_logs_error:          set width entry to "abc", call its commit handler; "must be a number" in console_text()
test_instruction_bar_first_text:    after load_image -> instruction label text == INSTR_CORNERS
```

- [ ] **Step 2: Run, expect FAIL**: `python -m unittest tests.test_gui_app -v`
- [ ] **Step 3: Implement `theme.py`, `app.py`, `__main__.py`**
- [ ] **Step 4: Run, expect PASS**. Then run the full suite: `python -m unittest discover -s tests -t . -v`.
- [ ] **Step 5: Manual check.** Run `python -m shotplot.gui t19_accufake_nitrofoam_fl_35ft_14bore.jpg`. Click 4 corners, enter `411` × the sheet height in mm, step through all 5 stages, drag Hue min, resize the window, press Space in the Width field (no undo) and on the image (undo), then Save record… and run the saved JSON with `python -m shotplot <saved>.json --headless out`. Confirm it reports the same shot count.
- [ ] **Step 6: Update `README.md` and `CLAUDE.md` as listed above**
- [ ] **Step 7: Commit**: `git commit -m "feat(gui): single-window tkinter app (python -m shotplot.gui)"`
