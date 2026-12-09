import tempfile
import tkinter as tk
import unittest
from pathlib import Path
from types import SimpleNamespace

import cv2 as cv

from shotplot.gui.steps import INSTR_CORNERS
from tests.synth import make_scene

DOTS = [(100, 100), (150, 110), (130, 160), (200, 120)]


class TestApp(unittest.TestCase):
    def setUp(self):
        from shotplot.gui.app import ShotPlotApp
        try:
            self.app = ShotPlotApp()
        except tk.TclError as e:
            self.skipTest(f"no display: {e}")
        self.app.withdraw()
        self._tmp = tempfile.TemporaryDirectory()
        image, self.corners = make_scene(dots_mm=DOTS)
        self.path = Path(self._tmp.name) / "scene.png"
        cv.imencode(".png", image)[1].tofile(str(self.path))

    def tearDown(self):
        self.app.destroy()
        self._tmp.cleanup()

    def load_with_corners(self):
        self.app.load_image(str(self.path))
        for c in self.corners:
            self.app.session.add_corner(*c)

    def test_walkthrough(self):
        self.load_with_corners()
        self.app.session.set_target(400, 300, "mm")
        for _ in range(5):
            self.app.run_next()
        text = self.app.console_text()
        self.assertIn("Rectified:", text)
        self.assertIn("Shots: 4", text)
        self.assertIn("disabled", self.app.run_button.state())
        self.assertEqual(self.app.run_button.cget("text"), "Finished")

    def test_space_in_entry_does_not_undo(self):
        self.load_with_corners()
        self.app._on_undo_key(SimpleNamespace(widget=self.app.width_entry))
        self.assertEqual(len(self.app.session.corners), 4)

    def test_space_on_canvas_undoes(self):
        self.load_with_corners()
        self.app._on_undo_key(SimpleNamespace(widget=self.app.view))
        self.assertEqual(len(self.app.session.corners), 3)

    def test_bad_width_logs_error(self):
        self.app.width_entry.insert(0, "abc")
        self.app.height_entry.insert(0, "8.5")
        self.app._commit_target()
        self.assertIn("Target width must be a number", self.app.console_text())

    def test_instruction_bar_first_text(self):
        self.app.load_image(str(self.path))
        self.assertEqual(self.app.instruction_label.cget("text"), INSTR_CORNERS)


if __name__ == "__main__":
    unittest.main()
