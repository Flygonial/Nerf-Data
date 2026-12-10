# shotplot Web Version Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Publish the shotplot GUI as a free static website (GitHub Pages) that runs the existing Python analysis inside the visitor's browser via Pyodide, with no server, login or upload.

**Architecture:** A build script packs the Tk-free part of `shotplot/` into `shotplot.zip` next to a plain HTML/CSS/JS page. The page loads Pyodide from a pinned CDN URL, installs NumPy and OpenCV, unpacks the zip, and talks to a new Python `WebBridge`. The bridge wraps the existing `GuiSession` and returns JSON strings. The JS layer only renders state and forwards clicks and keys, mirroring the desktop split of `session.py` (logic) and `app.py` (view). A GitHub Actions workflow runs the tests and deploys `_site/` to Pages on every push to `main`.

**Tech Stack:** Pyodide **v314.0.8** (Python 3.14, numpy 2.4.6, opencv-python 4.11.0.86) from `https://cdn.jsdelivr.net/pyodide/v314.0.8/full/`; vanilla HTML/CSS/JS (no framework, no bundler); GitHub Actions + GitHub Pages; Python stdlib for the build script.

**Spec:** the user's request ("host this GUI on a website to improve accessibility", modelled on https://raymondchien.github.io/Pneumatic-Gun-Simulators/, a static, browser-only Pages site), plus the decisions below. The desktop GUI plan `docs/superpowers/plans/2026-12-08-shotplot-gui.md` defines the behaviour being mirrored.

## Design decisions (for the user to review)

1. **Browser-only, no server.** Photos never leave the visitor's machine. There are no accounts, cookies, analytics or stored data, so there is nothing to secure server-side. The page footer says so: `Your photo never leaves your computer: everything runs in this browser tab.`
2. **Pyodide is a runtime the visitor's browser downloads, not a Python dependency of `shotplot`.** `pip install` requirements stay opencv + numpy. This is the one place the "no new dependencies" rule bends, and it serves the rule's accessibility goal: visitors install nothing. Pyodide is pinned to an exact version, and there are no other third-party scripts.
3. **Same analysis as the desktop GUI.** The bridge reuses `GuiSession`, `SLIDERS`, `STEPS` and `parse_length` unchanged, and the slider controls are generated from `SLIDERS` metadata so desktop and web can't drift.
4. **Big photos.** The input is downscaled to at most **4096 px** on the long side on upload, with a console note. Previews are sent to the page as JPEG (quality 90), at most **1600 px** on the long side. Clicks are mapped back to full-image pixels.
5. **Touch support.** An **Undo corner** button sits beside Run next, because phones have no Space key. Space and Ctrl+Z still work on desktops. Below 900 px width the layout stacks: image on top, controls below.
6. **Downloads** are generated in the browser. Three buttons:
   - **Save record**: `<stem>.json`, with `image_path` set to the uploaded file name, so it runs with `python -m shotplot` when placed beside the photo.
   - **Download CSV**: `<stem>_shots.csv`.
   - **Download overlay**: `<stem>_overlay.png`, at full resolution.
7. **Main thread, no Web Worker** in v1. Each step takes well under a second after Pyodide has loaded. A worker is a later improvement if the page feels sluggish.
8. **Hosting:** GitHub Pages from Actions at `https://flygonial.github.io/Nerf-Data/`. It costs $0, and the only setup is a one-time switch in the repo settings (Task 4).

## Global Constraints

- The desktop code paths must keep working on Python 3.10 / numpy 1.26 (local) **and** run on Python 3.14 / numpy 2.4 (Pyodide). CI tests with numpy ≥ 2.
- Modules shipped in `shotplot.zip` must not import `tkinter`. These are excluded: `shotplot/gui/app.py`, `shotplot/gui/image_view.py`, `shotplot/gui/theme.py`, `shotplot/gui/__main__.py`.
- Python tests use `unittest` only. The JS gets no test framework; it's verified by the scripted browser checks in Task 3.
- The page loads only `https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.js` (pinned, never `latest` or `dev`) plus its own files.
- `_site/` is build output: gitignored, never committed.
- Work on branch `feature/web` cut from `refactor/oop-design-b`. Commit trailer: `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.

## Review Focus

1. **iPhone photos (HEIC) or any file that isn't an image** must give a clear console error (`Couldn't read this image. Export it as JPEG or PNG and try again.`), not a crash or silence (test in Task 2).
2. **Pyodide fails to load** (offline, CDN blocked, old browser): the loading panel must turn into a visible error with the reason, not spin forever (check in Task 3).
3. **Tapping corners on a phone** with a CSS-scaled canvas and `devicePixelRatio` > 1 must land where tapped, in full-image pixels (scale test in Task 2; device-emulation check in Task 3).
4. **Uploading a second photo mid-run** resets corners, steps and preview, while slider values carry over (test in Task 2).
5. **File names with spaces or non-ASCII** (`tëst shot.jpg`) round-trip into download names and the record's `image_path` (test in Task 2).

---

### Task 1: Build script and Pyodide boot page

**Files:**
- Create: `web/build.py`, `web/index.html`, `web/app.js`, `web/style.css`
- Modify: `.gitignore` (add `/_site/`)
- Test: `tests/test_web_build.py`

**Interfaces:**
- Produces:
  - `build(out_dir: Path) -> Path` in `web/build.py`, also runnable as `python web/build.py [OUT_DIR]` (default `_site`). It:
    - empties `out_dir`;
    - copies `web/index.html`, `web/app.js` and `web/style.css`;
    - writes an empty `.nojekyll`;
    - writes `shotplot.zip` containing every `shotplot/**/*.py` except the four Tk modules (Global Constraints), stored with paths starting `shotplot/` and no `__pycache__`.
    - Returns `out_dir`.
  - `PYODIDE_VERSION = "314.0.8"` constant in `web/build.py`. The test checks `index.html` uses the same version.
  - In `app.js`, `async function boot()`:
    - loads `pyodide.js`, then `loadPyodide({indexURL})`, then `loadPackage(["numpy", "opencv-python"])`;
    - fetches `shotplot.zip` and calls `pyodide.unpackArchive(buf, "zip")` into the default cwd (`/home/pyodide`, which is on `sys.path`);
    - imports `shotplot`;
    - logs `Ready: Python <x.y>, NumPy <v>, OpenCV <v>` to the page console.
    - On any failure it shows `Couldn't start the analysis engine: <message>. Check your connection and reload.` in the loading panel.

- [ ] **Step 1: Write the failing tests**

```python
class TestBuild(unittest.TestCase):  # build into tempfile.TemporaryDirectory()
    def test_site_files_present(self):        # index.html, app.js, style.css, .nojekyll, shotplot.zip exist
    def test_zip_has_core_not_tk(self):       # names include shotplot/gui/session.py, shotplot/pipeline.py;
                                              # exclude shotplot/gui/app.py, image_view.py, theme.py, gui/__main__.py; no "__pycache__"
    def test_zip_imports_without_tkinter(self):
        # subprocess: sys.modules["tkinter"] = None; sys.path.insert(0, <zip>); import every module in the zip
        # (e.g. importlib.import_module per name) -> returncode 0
    def test_index_pins_pyodide(self):
        html = (site / "index.html").read_text(encoding="utf-8")
        self.assertIn(f"cdn.jsdelivr.net/pyodide/v{PYODIDE_VERSION}/full/pyodide.js", html)
        self.assertNotRegex(html, r"pyodide/(latest|dev)/")
    def test_rebuild_removes_stale_files(self):  # put junk.txt in out_dir, build -> gone
```

- [ ] **Step 2: Run, expect FAIL**: `python -m unittest tests.test_web_build -v` → `ModuleNotFoundError` / missing files. The test imports `build` via `importlib.util.spec_from_file_location("web_build", ROOT / "web" / "build.py")` so `web/` needs no `__init__.py`.
- [ ] **Step 3: Implement `web/build.py`** with `zipfile.ZipFile(..., "w", zipfile.ZIP_DEFLATED)` and `shutil`. Write a minimal `index.html`: a loading panel, a `<pre id="console">`, and `<script src="https://cdn.jsdelivr.net/pyodide/v314.0.8/full/pyodide.js"></script>` + `<script src="app.js"></script>`. `app.js` holds just `boot()`. `style.css` can be empty for now.
- [ ] **Step 4: Run, expect PASS**, then run the full suite: `python -m unittest discover -s tests -t .`
- [ ] **Step 5: Browser boot check.** Create `.claude/launch.json` with config `web` running `python -m http.server 8000 -d _site` on port 8000. Run `python web/build.py`, start the preview, open `http://localhost:8000/`, and wait up to 90 s. Expected: the console shows `Ready: Python 3.14…, NumPy 2.4…, OpenCV 4.11…` and no errors in the browser console. **If OpenCV or shotplot fails to import under Pyodide, stop and report.** This is the plan's main risk, and Tasks 2–4 depend on it.
- [ ] **Step 6: Commit**: `git commit -m "feat(web): build script and Pyodide boot page"` (with `.claude/launch.json` and `.gitignore`).

---

### Task 2: WebBridge (Python side of the page)

**Files:**
- Create: `shotplot/gui/bridge.py`
- Test: `tests/test_gui_bridge.py`

**Interfaces:**
- Consumes: `GuiSession`, `parse_length` (`shotplot/gui/session.py`); `SLIDERS` (`controls.py`); `fit_transform` is **not** used. The bridge does its own `cv.resize`.
- Produces `class WebBridge` (Tk-free). Every public method returns a **JSON string** (the page calls `JSON.parse`).
  - `__init__(self, work_dir: str | None = None)`. Defaults to `<tempfile.gettempdir()>/shotplot`.
  - `sliders() -> str`: `[{"key","label","group","min","max","step","value"}...]` in `SLIDERS` order.
  - `load_image(name: str, data: bytes) -> str`. Decodes with `cv.imdecode`; on failure logs the error text from Review Focus 1 and keeps the old state. If the long side is over 4096 px, it downscales with `INTER_AREA` to exactly 4096 (logging `Resized from W×H to w×h px.`) and stores `self._input_scale` = original px per analysed px (1.0 when not resized). It writes the analysed image to `work_dir/_input.png` and calls `session.load_image` on it. It remembers the original `name` for download names and the record's `image_path`.
  - `click(x: float, y: float) -> str`: x, y in **preview** pixels. Multiply by `state.preview_scale`, then `session.add_corner` only while `step_index < 0`.
  - `undo() -> str`, `run_next() -> str`, `set_slider(key: str, value: float) -> str`, `set_inches(on: bool) -> str`
  - `set_target(width: str, height: str, unit: str, range_text: str, range_unit: str, quiet: bool) -> str`. Desktop `_commit_target` semantics: `quiet` skips silently while width or height is blank. A `ValueError` is logged as an error. Unchanged values aren't re-sent.
  - `export(kind: str) -> str`. `kind` is `"record"`, `"csv"` or `"overlay"`. Returns `{"ok": true, "filename", "mime", "base64"}`, or `{"ok": false}` after logging `Run the analysis before saving.` (record: no pipeline) or `Finish all steps first.` (csv/overlay: not `finished`).
    - Filenames: `<stem>.json`, `<stem>_shots.csv`, `<stem>_overlay.png`, where `<stem>` is the uploaded name's stem.
    - The record is written via `session.save_record(work_dir/_record.json)`, then the bridge edits the JSON before returning it:
      - `image_path` becomes the uploaded file name;
      - if `_input_scale != 1`, each `pipeline.corners.params.corner_i` is multiplied by `_input_scale` and `pipeline.blobs.params.min_area_px` by `_input_scale²`, so the record describes the user's **original** full-size photo. The CLI's numbers then match the browser's to within resampling error.
    - The overlay is the full-resolution `shots` stage preview, PNG-encoded.
  - State JSON (returned by every method except `sliders` and `export`):
    `{"instruction", "step", "finished", "run_label" ("Run next" | "Finished"), "corners" ([[x, y]...] in preview px, only while step < 0), "preview" (JPEG data URL, or null when unchanged since the last state), "preview_size" ([w, h]), "preview_scale" (float, image px per preview px), "logs" ([[text, level]...] new since the last state)}`

- [ ] **Step 1: Write the failing tests.** Use the fixture from `tests/test_gui_session.py`: `make_scene(dots_mm=DOTS)` PNG-encoded to bytes, target `400 × 300 mm`, the given corners, and `tempfile` work dirs.

```python
test_sliders_match_controls:      [s["key"] for s in json.loads(b.sliders())] == [s.key for s in SLIDERS]
test_load_returns_state:          st["instruction"] == INSTR_CORNERS; st["preview"].startswith("data:image/jpeg;base64,")
test_not_an_image_logs_error:     b.load_image("x.heic", b"not an image") -> error log text exactly
                                  "Couldn't read this image. Export it as JPEG or PNG and try again."; st["step"] == -1
test_large_image_downscaled:      4000x6000 synthetic -> log "Resized from 4000×6000 to 2731×4096 px."; preview_size long side == 1600
test_click_maps_preview_to_image: load a 3200x1600 image; preview_scale == 2.0; click(100, 50) -> session.corners[0] == (200.0, 100.0)
test_preview_only_when_changed:   after load, undo() with no corners -> st["preview"] is None
test_full_walkthrough:            4 clicks (corners / preview_scale), set_target("400","300","mm","","ft",False), 5x run_next ->
                                  st["finished"] and st["run_label"] == "Finished"; a "result" log contains "Shots: 4"
test_second_upload_resets_keeps_sliders: set_slider("hue_min", 90); walk 2 steps; load again ->
                                  st["step"] == -1, st["corners"] == []; json.loads(b.sliders())[0]["value"] == 90
test_bad_target_logged:           set_target("abc","300","mm","","ft",False) -> error log "Target width must be a number"
test_quiet_target_incomplete:     set_target("400","","mm","","ft",True) -> no logs
test_exports_before_ready:        export("csv") -> {"ok": False}; error log "Finish all steps first."
test_export_names_non_ascii:      upload as "tëst shot.png", finish; export("record")["filename"] == "tëst shot.json";
                                  decoded JSON image_path == "tëst shot.png"; export("csv")["filename"] == "tëst shot_shots.csv";
                                  export("overlay") base64 decodes to a PNG of the full warped size
test_record_runs_with_cli_loader: write the exported record and the original bytes into a temp dir;
                                  PresetStore.load_path(...)[1].result().group.n == 4
test_downscaled_record_maps_to_original: make_scene with canvas (8000, 6400) and corners ×8 of the defaults,
                                  px_per_mm=16 -> walk all steps -> exported record corners are within 1 px of the
                                  original-photo corners, and loading it next to the original bytes gives group.n == 4
```

- [ ] **Step 2: Run, expect FAIL**: `python -m unittest tests.test_gui_bridge -v`
- [ ] **Step 3: Implement `shotplot/gui/bridge.py`.** Track whether the preview changed by keeping the id of the last-sent preview array plus `step_index`. Previews go through `cv.resize(INTER_AREA)` to ≤ 1600 px, then `cv.imencode(".jpg", img, [cv.IMWRITE_JPEG_QUALITY, 90])`, then base64.
- [ ] **Step 4: Run, expect PASS**, then run the full suite.
- [ ] **Step 5: Rebuild and re-run the Task 1 browser check.** In the browser console, run `pyodide.runPython("from shotplot.gui.bridge import WebBridge; WebBridge().sliders()")`. Expected: a JSON string of 6 sliders. Also confirm `bridge.py` is inside `shotplot.zip`; `test_web_build` covers that.
- [ ] **Step 6: Commit**: `git commit -m "feat(web): WebBridge exposing GuiSession as JSON"`

---

### Task 3: The page (layout, interaction, downloads)

**Files:**
- Modify: `web/index.html`, `web/app.js`, `web/style.css`
- Modify: `tests/test_web_build.py` (one test, below)

**Interfaces:**
- Consumes: the `WebBridge` methods and state JSON (Task 2), and `boot()` (Task 1).
- Produces: the finished page. `app.js` keeps one `bridge` proxy (`pyodide.runPython("from shotplot.gui.bridge import WebBridge; WebBridge()")`) and routes every call through `call(method, ...args) -> state`. That helper `JSON.parse`s the result, appends `logs` to the console (classes `log-info`, `log-error`, `log-result`), updates the instruction bar and Run button, and redraws when `preview` is non-null.

**Layout and copy** (mirrors the desktop app and `shotplot/gui/theme.py` colours):
- **Header:** `shotplot`, with the tagline `Shot-group analysis · runs entirely in your browser`.
- **Sidebar (left, 320 px), top to bottom:**
  - **Image:** an `Choose image…` file input (`accept="image/*"`), then `Save record` · `Download CSV` · `Download overlay` buttons.
  - **Target:** Width / Height inputs with a unit select (`in`, `mm`, `cm`), then Range (optional) with a unit select (`ft`, `m`, `yd`), then a `Show results in inches` checkbox (checked by default).
  - **Dot colour** and **Dot size filter:** generated from `sliders()`, each a label, an `<input type=range>` and a value readout. The `input` event is debounced 150 ms before calling `set_slider`.
  - **`Undo corner`** (secondary button) and **`Run next`** (accent `#2563eb`, full width).
  - **Console:** `<pre>`, dark `#1e1e1e`, auto-scrolls.
- **Main area:** a `<canvas>` showing the preview fitted inside it, with corner markers drawn by JS: accent dots of radius 6, numbered 1–4, joined by lines, and the polygon closed at 4.
- **Instruction bar:** across the bottom, `#eef2ff` on `#1e3a8a`.
- **Footer:** the privacy line from Design decision 1, plus a link to the GitHub repo.
- **Narrow screens:** below 900 px, `flex-direction: column`, with the canvas first at 60 vh.

**Behaviour:**
- **Canvas clicks:** a click in CSS px → `(e.offsetX * canvas.width / canvas.clientWidth)` minus the image offset → divided by the drawn scale → preview px → `call("click", x, y)`. Clicks outside the drawn image are ignored. Set `canvas.width/height` from `clientWidth/Height × devicePixelRatio` on resize.
- **Size fields:** `change` and `blur` → `set_target(..., quiet=true)`; `Enter` → `quiet=false`. Run next first calls `set_target(..., true)`.
- **Keyboard:** Space and Ctrl+Z call `undo()` unless `document.activeElement` is an `input`, `select`, `textarea` or `button`; `preventDefault` stops Space from scrolling.
- **Downloads:** `export(kind)` returns base64 → `Uint8Array` → `Blob` → a temporary `<a download>` + `URL.createObjectURL`, then revoked.
- **Before boot finishes,** every control except the file input is disabled. Choosing a file before then queues it and loads it once ready.

- [ ] **Step 1: Write the failing test** in `tests/test_web_build.py`:

```python
def test_page_has_controls(self):
    html = (site / "index.html").read_text(encoding="utf-8")
    for needle in ('id="file"', 'id="run"', 'id="undo"', 'id="console"', 'id="view"', 'id="instruction"',
                   'id="inches"', "Your photo never leaves your computer"):
        self.assertIn(needle, html)
```

- [ ] **Step 2: Run, expect FAIL**, then implement the page until it passes.
- [ ] **Step 3: Scripted browser check, desktop size** (built-in browser, `python web/build.py` then `preview_start web`):
  - Upload `39.5DBHC BCAR 50ft.jpg` (via `file_upload` or a JS `DataTransfer` on `#file`).
  - Click its 4 corners. Read them from `presets/dbhc_bcar_dzmax_50ft.json` and convert them with `preview_scale`.
  - Enter 558 × 432 mm and a range of 50 ft, then Run next ×5.
  - Expected: the console ends with a report containing `Shots:`; Run shows `Finished`; the three downloads produce files (check via `read_network_requests` or by hooking `URL.createObjectURL`). No browser console errors.
- [ ] **Step 4: Scripted browser check, phone size** (`resize_window` preset `mobile`, reload):
  - The layout stacks, with the image first.
  - Tapping the canvas adds a corner where tapped: compare the marker position against the tap within 3 CSS px.
  - Undo corner removes it.
  - Reset with preset `desktop` afterwards.
- [ ] **Step 5: Failure check:** temporarily change the Pyodide URL in the built `_site/index.html` to a bad version (don't edit `web/`) and reload. Expected: the loading panel shows `Couldn't start the analysis engine: …`.
- [ ] **Step 6: Run the full suite, then commit**: `git commit -m "feat(web): browser page for the shotplot GUI"`

---

### Task 4: Pages deployment, CI and docs

**Files:**
- Create: `.github/workflows/pages.yml`
- Modify: `README.md` (new "Web version" section after "GUI"), `CLAUDE.md` (Commands: build/serve; Architecture: a `web/` + `bridge.py` paragraph)
- Test: the workflow itself (it runs on the PR)

**Interfaces:**
- Consumes: `python web/build.py _site` (Task 1), the test suite.
- Produces: the workflow `pages.yml`:
  - **Triggers:** `push` to `main`, `pull_request`, `workflow_dispatch`.
  - **Job `test`** (`ubuntu-latest`): `actions/checkout@v4`, `actions/setup-python@v5` with `python-version: "3.12"`, `pip install "numpy>=2" opencv-python-headless`, `python -m unittest discover -s tests -t . -v`. The Tk tests skip themselves without a display, and the regression tests skip without photos.
  - **Job `deploy`**, only on `push` to `main` or `workflow_dispatch`: `needs: test`; `permissions: {pages: write, id-token: write, contents: read}`; `environment: {name: github-pages, url: ${{ steps.deployment.outputs.page_url }}}`. Steps: checkout, setup-python, `python web/build.py _site`, `actions/configure-pages@v5`, `actions/upload-pages-artifact@v3` (path `_site`), `actions/deploy-pages@v4` (id `deployment`). If GitHub warns that any of these action versions is deprecated, use the current major version.
  - `concurrency: {group: pages, cancel-in-progress: false}`.

- [ ] **Step 1: Push `feature/web` and open a PR into `refactor/oop-design-b`** (or into `main` if PR #1 has merged by then). Expected: the `test` job runs and passes, and `deploy` is skipped on the PR. A numpy-2 failure here is a real bug: fix it in `shotplot/` with a failing test first.
- [ ] **Step 2: Write the docs.**
  - README "Web version":
    - the site URL `https://flygonial.github.io/Nerf-Data/`;
    - that it runs locally in the browser and the first visit downloads the engine;
    - local preview: `python web/build.py` then `python -m http.server 8000 -d _site`;
    - the one-time owner setup: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
  - CLAUDE.md:
    - the same two commands;
    - `web/` holds only view code, and all logic belongs in `shotplot/gui/bridge.py`, which is tested headless;
    - `shotplot.zip` must stay free of tkinter;
    - Pyodide is pinned in `web/build.py` + `index.html`, so bump both together.
- [ ] **Step 3: Commit and push**: `git commit -m "ci: test on numpy 2 and deploy the web version to GitHub Pages"`. Expected: the PR's `test` job is green again.
- [ ] **Step 4: Owner hand-off (not automatable):** the site goes live only after the user switches Pages to "GitHub Actions" and the work reaches `main`. Report both clearly rather than attempting them.
