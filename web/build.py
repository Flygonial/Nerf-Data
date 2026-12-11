"""Build the static web version of shotplot into a folder (default ``_site``).

Usage: python web/build.py [OUT_DIR]

The folder holds the page (index.html, app.js, style.css), an empty .nojekyll
and shotplot.zip: every shotplot module except the tkinter ones, which Pyodide
unpacks in the visitor's browser.

The page loads app.js, style.css and shotplot.zip with ``?v=<version>``, a hash
of their sources, so a browser holding cached copies fetches new ones after a
deploy instead of mixing an old file with a new one.
"""
import hashlib
import shutil
import sys
import zipfile
from pathlib import Path

PYODIDE_VERSION = "314.0.8"

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
PAGE_FILES = ("index.html", "app.js", "style.css")
TK_MODULES = {"gui/app.py", "gui/image_view.py", "gui/theme.py", "gui/__main__.py"}


# (file, text in it, the same text with the version tag; {v} is the version)
VERSIONED_REFS = (
    ("index.html", 'href="style.css"', 'href="style.css?v={v}"'),
    ("index.html", 'src="app.js"', 'src="app.js?v={v}"'),
    ("app.js", 'fetch("shotplot.zip")', 'fetch("shotplot.zip?v={v}")'),
)


def package_files():
    """(path in the zip, source path) for every module the browser gets."""
    package = ROOT / "shotplot"
    for path in sorted(package.rglob("*.py")):
        rel = path.relative_to(package).as_posix()
        if "__pycache__" in rel or rel in TK_MODULES:
            continue
        yield f"shotplot/{rel}", path


def version(web_dir=WEB) -> str:
    """Ten hex digits that change whenever the page or the package changes."""
    h = hashlib.sha256()
    files = [(name, Path(web_dir) / name) for name in PAGE_FILES]
    for name, path in files + list(package_files()):
        h.update(name.encode() + b"\0" + path.read_bytes() + b"\0")
    return h.hexdigest()[:10]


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
    v = version()
    texts = {name: (WEB / name).read_text(encoding="utf-8") for name in PAGE_FILES}
    for name, plain, tagged in VERSIONED_REFS:
        if texts[name].count(plain) != 1:
            raise ValueError(f"{name}: expected {plain} exactly once, to add the version tag")
        texts[name] = texts[name].replace(plain, tagged.format(v=v))
    for name, text in texts.items():
        (out / name).write_bytes(text.encode("utf-8"))
    (out / ".nojekyll").write_bytes(b"")

    with zipfile.ZipFile(out / "shotplot.zip", "w", zipfile.ZIP_DEFLATED) as zf:
        for arcname, path in package_files():
            zf.write(path, arcname)
    return out


if __name__ == "__main__":
    target = build(sys.argv[1] if len(sys.argv) > 1 else ROOT / "_site")
    print(f"Built {target}")
