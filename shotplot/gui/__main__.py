"""Launch the GUI: python -m shotplot.gui [IMAGE]."""
import argparse
import sys

from shotplot.gui.app import ShotPlotApp


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m shotplot.gui",
                                description="Interactive shot-group analysis.")
    p.add_argument("image", nargs="?", help="annotated shot-plot image to open")
    args = p.parse_args(argv)
    ShotPlotApp(args.image).mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
