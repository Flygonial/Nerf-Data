"""Command line entry point: python -m shotplot PRESET.json [...]."""
import argparse
import sys
from pathlib import Path

import cv2 as cv

from shotplot.viz import fit_height
from shotplot.workspace import Workspace


def _parser():
    p = argparse.ArgumentParser(prog="shotplot",
                                description="Analyse a shot group from dataset records.")
    p.add_argument("presets", nargs="+", metavar="PRESET.json")
    p.add_argument("--headless", metavar="OUT_DIR",
                   help="write PNG previews, CSV and report to OUT_DIR; no windows")
    p.add_argument("--units", choices=["in", "mm"], default=None,
                   help="report units (default: the record's report_units, else in)")
    p.add_argument("--compare", action="store_true",
                   help="print a comparison table of all datasets")
    return p


class _RecordError(Exception):
    """An error raised while handling one record file."""

    def __init__(self, path, error: Exception):
        super().__init__(str(error))
        self.path = path
        self.error = error


def _message(e: Exception) -> str:
    if isinstance(e, KeyError) and e.args:
        return str(e.args[0])  # no repr quotes
    if isinstance(e, OSError) and e.filename is not None and e.strerror:
        return f"{e.strerror}: {e.filename}"
    return str(e)


def _run(args):
    ws = Workspace()
    out_dir = Path(args.headless) if args.headless else None
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
    for path in args.presets:
        try:
            _run_one(ws, path, args, out_dir)
        except Exception as e:  # noqa: BLE001 - attach the record path
            raise _RecordError(path, e) from e
    if args.compare:
        print()
        print(ws.compare(units=args.units or "in"))


def _run_one(ws, path, args, out_dir):
    pipeline = ws.open(path)
    rid = pipeline.metadata["id"]
    result = pipeline.result()
    report = result.report(args.units or pipeline.report_units or "in")
    previews = result.previews
    if out_dir is None:
        for role, img in previews.items():
            cv.imshow(f"{rid} {role}", fit_height(img))
        if previews:
            cv.waitKey(0)
            cv.destroyAllWindows()
    else:
        for role, img in previews.items():
            ok, buf = cv.imencode(".png", img)
            if not ok:
                raise RuntimeError(f"could not encode {role} preview")
            buf.tofile(str(out_dir / f"{rid}_{role}.png"))
        result.to_csv(out_dir / f"{rid}_shots.csv")
        (out_dir / f"{rid}_report.txt").write_text(report + "\n", encoding="utf-8")
    print(f"== {rid} ==")
    print(report)


def _safe_streams():
    """Never crash on characters (sigma, x) the console code page lacks."""
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream.isatty():
                stream.reconfigure(errors="replace")
            else:
                stream.reconfigure(encoding="utf-8")
        except (AttributeError, ValueError):
            pass


def main(argv=None):
    _safe_streams()
    args = _parser().parse_args(argv)
    try:
        _run(args)
    except _RecordError as e:
        print(f"error: {e.path}: {_message(e.error)}", file=sys.stderr)
        return 2
    except Exception as e:  # noqa: BLE001 - top-level CLI boundary
        print(f"error: {_message(e)}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
