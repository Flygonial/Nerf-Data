# Nerf Data

Tools for measuring blaster accuracy from photos of a target. The `shotplot/` package does the analysis; the original script `cv_nerf_accuracy_finder.py` remains in the repo for reference.

## Running shotplot

Install the two dependencies:

    pip install opencv-python numpy

Analyse one or more dataset records (a window opens per stage preview; press a key to advance):

    python -m shotplot presets/t19_accufake_nitrofoam_fl_35ft_14bore.json

Write results to files instead of opening windows (PNG previews, `<id>_shots.csv`, `<id>_report.txt`):

    python -m shotplot presets/t19_accufake_nitrofoam_fl_35ft_14bore.json --headless out

Useful options: `--units in|mm` (report units) and `--compare` (table of all given datasets).

To make a new record, copy a file in `presets/`, then edit the image path, the target width and range, the `setup` notes, and the four corner pixel positions. Record files are plain JSON.

Run the tests from the repository root:

    python -m unittest discover -s tests -t . -v
