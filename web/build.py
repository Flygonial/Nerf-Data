"""Build the static web version of shotplot into a folder (default ``_site``).

Usage: python web/build.py [OUT_DIR]

The folder holds the page (index.html, app.js, style.css), an empty .nojekyll
and shotplot.zip: every shotplot module except the tkinter ones, which Pyodide
unpacks in the visitor's browser.
"""
import shutil
import sys
import zipfile
from pathlib import Path

PYODIDE_VERSION = "314.0.8"

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
PAGE_FILES = ("index.html", "app.js", "style.css")
TK_MODULES = {"gui/app.py", "gui/image_view.py", "gui/theme.py", "gui/__main__.py"}


def check_out_dir(out_dir) -> None:
    """Refuse any folder build() must not empty: the repo, its parents, or a
    non-empty folder that is not an earlier build (it may hold the user's photos)."""
    out = Path(out_dir).resolve()
    if out == ROOT or out in ROOT.parents:
        raise ValueError(f"refusing to build into {out}: it contains the repository")
    if out.is_dir() and any(out.iterdir()) and not (out / "shotplot.zip").is_file():
        raise ValueError(f"refusing to empty {out}: it is not an earlier web build")


def build(out_dir) -> Path:
    check_out_dir(out_dir)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Empty it rather than delete it: a local server serving it keeps the folder open on Windows.
    for child in out.iterdir():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child)
        else:
            child.unlink()
    for name in PAGE_FILES:
        shutil.copyfile(WEB / name, out / name)
    (out / ".nojekyll").write_bytes(b"")

    package = ROOT / "shotplot"
    with zipfile.ZipFile(out / "shotplot.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(package.rglob("*.py")):
            rel = path.relative_to(package).as_posix()
            if "__pycache__" in rel or rel in TK_MODULES:
                continue
            zf.write(path, f"shotplot/{rel}")
    return out


if __name__ == "__main__":
    target = build(sys.argv[1] if len(sys.argv) > 1 else ROOT / "_site")
    print(f"Built {target}")
