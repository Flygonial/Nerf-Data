# Nerf Data

GUI tools to help measure blaster accuracy from a shot plot. Quantifies plot size, average spread, standard deviation radius, 95% CEP. The `shotplot/` package does the analysis, presets is where data is saved out to, tests contains some AI generated unit tests. Docs is mostly the "superpowers" skill collection that was used to guide Claude development of the refactor and GUI features. A lot of the underlying image processing pipeline, color detection algorithm, and outlier filtering mechanism was written back in the GPT-4 days. Homography, and a few other improvements in data analysis were more Opus 5.5 than myself.

Though the need to annotate a shot plot yourself is still a significant time investment, AI coding tools have made it trivial to create the app I wanted back in 2023. The goal of having automated image processing to quantify shot plot data with respect to a known target size was meant to be accessible. Measuring the hit points yourself and manually churning out an analysis takes way too long, and specialized targets both cost a lot and don't really exist in this form yet. This is one step closer, a distributable executable and hosting a website are possible next steps.

## Running shotplot

Install the two dependencies:

    pip install opencv-python numpy

Analyse one or more dataset records (a window opens per stage preview; press a key to advance):

    python -m shotplot presets/dbhc_bcar_dzmax_50ft.json

Write results to files instead of opening windows (PNG previews, `<id>_shots.csv`, `<id>_report.txt`):

    python -m shotplot presets/dbhc_bcar_dzmax_50ft.json --headless out

Useful options: `--units in|mm` (report units) and `--compare` (table of all given datasets).

To make a new record, copy a file in `presets/`, then edit the image path, the target width and range, the `setup` notes, and the four corner pixel positions. Record files are plain JSON.

## GUI

    python -m shotplot.gui [IMAGE]

One window: choose the annotated photo, click the 4 corners of the target (Space or Ctrl+Z undoes the last one), enter the target width and height (and optionally the range), then press **Run next** to step through straightening, colour detection, dot finding, hit counting and the results. Each step's output appears in the console under the button. The sliders tune the dot colour and minimum dot size and re-run the current step as you drag. **Show results in inches** (on by default) adds inch values to the report even when the target size is entered in mm. **Save record…** writes a dataset record JSON that `python -m shotplot` can re-run.

## Web version

**https://flygonial.github.io/Nerf-Data/** is the same GUI in the browser, with nothing to install. It runs the shotplot Python code inside the browser tab (via [Pyodide](https://pyodide.org)), so your photo never leaves your computer and there is no account or server. The first visit downloads the engine (about 20 MB); later visits load it from the browser's cache. On a phone, tap the corners and use **Undo corner**. **Save record** downloads a record JSON that names your photo: put it next to the photo and run `python -m shotplot <record>.json`. **Download CSV** and **Download overlay** save the shot positions and the results image.

To try it locally:

    python web/build.py
    python -m http.server 8000 -d _site

then open http://localhost:8000/.

Publishing (repo owner, once): **Settings → Pages → Build and deployment → Source: GitHub Actions**. After that, every push to `main` runs the tests and redeploys the site (`.github/workflows/pages.yml`).

## Example .json for letter-sized paper:

A record for a photo of a fresh 11 × 8.5 in sheet, rectified with a full homography:

```json
{
  "version": 1,
  "image_path": "../photos/letter_sheet_10yd.jpg",
  "target": {
    "width": {"value": 11, "unit": "in"},
    "height": {"value": 8.5, "unit": "in"}
  },
  "range": {"value": 10, "unit": "yd"},
  "setup": {"blaster": "T19", "dart": "Accufake"},
  "notes": "",
  "pipeline": {
    "corners": {
      "strategy": "ManualCorners",
      "params": {
        "corner_0": [412, 233],
        "corner_1": [1510, 251],
        "corner_2": [1498, 1102],
        "corner_3": [405, 1090]
      }
    },
    "rectify": {"strategy": "HomographyRectifier", "params": {}}
  }
}
```

- `image_path` is resolved relative to the record file, not the current directory.
- Lengths are `{"value": ..., "unit": ...}` with unit one of `mm`, `cm`, `m`, `in`, `ft`, `yd`. Width, height and range must be greater than 0. `width` is the side running left to right in the photo.
- `HomographyRectifier` needs the target height. `LegacyEdgeLengthRectifier` (the old script's warp) needs only the width. This should help reduce measurement error.
- Corner positions are pixel `[x, y]` coordinates in the original photo, in any order. Read them from any image viewer or editor that shows the cursor's pixel position (for example Paint, GIMP or Photoshop) by hovering over each corner of the sheet.
- On a high-contrast background (white sheet on a dark surface), `"corners": {"strategy": "ContourCorners", "params": {}}` finds the sheet automatically instead.
- Roles you leave out get defaults: `segment` = `HSVColorSegmenter` (blue darts), `blobs` = `ContourBlobExtractor`, `count` = `ArithmeticSeriesCounter` (the legacy arithmetic counter), `shots` = `DefaultShotBuilder`. `corners` and `rectify` are required.
- `setup` is free-form, except that the keys `id`, `notes` and `image` are reserved.
- Optional `"report_units": "in"` or `"mm"` sets the units the report is printed in, whatever unit the target size uses. `--units` on the command line overrides it; without either, reports are in inches. The GUI's **Show results in inches** checkbox writes this field when you save. Records without it load exactly as before.

Run the tests from the repository root:

    python -m unittest discover -s tests -t . -v

A note on the unit tests: the other shoot photos and the original scripts are kept offline, so the presets other than `dbhc_bcar_dzmax_50ft.json` need their photo placed next to the repo root before they run, and their regression tests are skipped without it.
