"""JSON bridge between the web page (web/app.js, running under Pyodide) and
GuiSession. Every public method returns a JSON string; no tkinter, no JS
imports, so it is tested headless like the session itself."""
from __future__ import annotations

import base64
import json
import tempfile
from pathlib import Path

import cv2 as cv
import numpy as np

from shotplot.gui.controls import COLOR_PRESETS, CUSTOM, SLIDERS, preset_values
from shotplot.gui.session import GuiSession, parse_length

READ_ERROR = "Couldn't read this image. Export it as JPEG or PNG and try again."
MAX_INPUT_PX = 4096    # longest side of the analysed image
MAX_PREVIEW_PX = 1600  # longest side of step previews sent to the page
# The photo itself (while placing corners) goes at full analysed size, so the
# page can zoom in on real detail; it is sent once per upload.
JPEG_QUALITY = 90


def _fit(image: np.ndarray, limit: int) -> np.ndarray:
    h, w = image.shape[:2]
    if max(h, w) <= limit:
        return image
    k = limit / max(h, w)
    return cv.resize(image, (round(w * k), round(h * k)), interpolation=cv.INTER_AREA)


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


class WebBridge:
    def __init__(self, work_dir: str | None = None):
        self.work_dir = Path(work_dir or Path(tempfile.gettempdir()) / "shotplot")
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self._logs: list[list[str]] = []
        self.session = GuiSession(log=lambda text, level: self._logs.append([text, level]))
        self._name: str | None = None       # uploaded file name
        self._input_scale = (1.0, 1.0)      # original px per analysed px (x, y)
        self._sent_preview = None           # last preview array sent to the page
        self._preview_scale = 1.0           # analysed px per preview px
        self._preview_size = [0, 0]
        self._committed_target = None

    # --- state ------------------------------------------------------------
    def _state(self) -> str:
        s = self.session
        preview_url = None
        current = s.preview
        if current is not None and current is not self._sent_preview:
            limit = MAX_INPUT_PX if s.step_index < 0 else MAX_PREVIEW_PX
            small = _fit(current, limit)
            ok, buf = cv.imencode(".jpg", small, [cv.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok:
                preview_url = "data:image/jpeg;base64," + _b64(buf.tobytes())
                self._sent_preview = current
                self._preview_size = [small.shape[1], small.shape[0]]
                self._preview_scale = current.shape[1] / small.shape[1]
        k = self._preview_scale
        corners = [[x / k, y / k] for x, y in s.corners] if s.step_index < 0 else []
        logs, self._logs = self._logs, []
        return json.dumps({
            "instruction": s.instruction(),
            "step": s.step_index,
            "finished": s.finished,
            "run_label": "Finished" if s.finished else "Run next",
            "corners": corners,
            "preview": preview_url,
            "preview_size": self._preview_size,
            "preview_scale": k,
            "logs": logs,
            "color_preset": s.color_preset(),
            "sliders": {spec.key: s.slider_value(spec.key) for spec in SLIDERS},
        }, ensure_ascii=False)

    def sliders(self) -> str:
        return json.dumps([{"key": s.key, "label": s.label, "group": s.group,
                            "min": s.minimum, "max": s.maximum, "step": s.step,
                            "value": self.session.slider_value(s.key)} for s in SLIDERS],
                          ensure_ascii=False)

    def color_presets(self) -> str:
        items = [{"key": p.key, "label": p.label} for p in COLOR_PRESETS]
        return json.dumps(items + [{"key": CUSTOM, "label": "Custom"}], ensure_ascii=False)

    # --- inputs -----------------------------------------------------------
    def load_image(self, name: str, data: bytes) -> str:
        raw = np.frombuffer(bytes(data), np.uint8)
        image = cv.imdecode(raw, cv.IMREAD_COLOR) if raw.size else None
        if image is None:
            self._logs.append([READ_ERROR, "error"])
            return self._state()
        name = Path(name).name or "image.png"
        h, w = image.shape[:2]
        small = _fit(image, MAX_INPUT_PX)
        # One upload at a time, in its own folder: old ones would pile up in browser memory.
        folder = self.work_dir / "input"
        if folder.is_dir():
            for old in folder.iterdir():
                old.unlink()
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / name
        if small is image:
            path.write_bytes(bytes(data))
            self._input_scale = (1.0, 1.0)
        else:
            sh, sw = small.shape[:2]
            self._logs.append([f"Resized from {w}×{h} to {sw}×{sh} px.", "info"])
            path.write_bytes(cv.imencode(".png", small)[1].tobytes())
            self._input_scale = (w / sw, h / sh)
        if self.session.load_image(path):
            self._name = name
            self._sent_preview = None
        return self._state()

    def click(self, x: float, y: float) -> str:
        if self.session.step_index < 0:
            k = self._preview_scale
            self.session.add_corner(float(x) * k, float(y) * k)
        return self._state()

    def undo(self) -> str:
        self.session.undo_corner()
        return self._state()

    def run_next(self) -> str:
        self.session.run_next()
        return self._state()

    def set_slider(self, key: str, value: float) -> str:
        self.session.set_slider(key, float(value))
        return self._state()

    def set_color_preset(self, key: str) -> str:
        """Set the four colour sliders at once; "custom" leaves them as they are."""
        if key != CUSTOM:
            try:
                values = preset_values(key)
            except KeyError:
                self._logs.append([f"Unknown colour preset: {key}", "error"])
                return self._state()
            self.session.set_sliders(values)
        return self._state()

    def set_inches(self, on: bool) -> str:
        self.session.set_report_units("in" if on else "mm")
        return self._state()

    def set_target(self, width: str, height: str, unit: str, range_text: str,
                   range_unit: str, quiet: bool) -> str:
        """Same rules as the desktop size fields; quiet skips while incomplete."""
        if quiet and not (width.strip() and height.strip()):
            return self._state()
        try:
            target = (parse_length(width, "Target width"),
                      parse_length(height, "Target height"), unit,
                      parse_length(range_text, "Range", required=False), range_unit)
            if target != self._committed_target:
                self.session.set_target(*target)
                self._committed_target = target
        except ValueError as e:
            self._logs.append([str(e), "error"])
        return self._state()

    # --- downloads --------------------------------------------------------
    def export(self, kind: str) -> str:
        s = self.session
        try:
            if kind == "record":
                payload = self._record_bytes()
                filename, mime = f"{self._stem()}.json", "application/json"
            elif kind in ("csv", "overlay"):
                if not s.finished:
                    raise RuntimeError("Finish all steps first.")
                if kind == "csv":
                    tmp = self.work_dir / "_shots.csv"
                    s.pipeline.result().to_csv(tmp)
                    payload = tmp.read_bytes()
                    filename, mime = f"{self._stem()}_shots.csv", "text/csv"
                else:
                    payload = cv.imencode(".png", s.preview)[1].tobytes()
                    filename, mime = f"{self._stem()}_overlay.png", "image/png"
            else:
                raise ValueError(f"unknown export {kind!r}")
        except (RuntimeError, ValueError) as e:
            return json.dumps({"ok": False, "logs": [[str(e), "error"]]}, ensure_ascii=False)
        return json.dumps({"ok": True, "filename": filename, "mime": mime,
                           "base64": _b64(payload)}, ensure_ascii=False)

    def _stem(self) -> str:
        return Path(self._name).stem if self._name else "shotplot"

    def _record_bytes(self) -> bytes:
        """The saved record, describing the user's original (un-resized) photo."""
        before = len(self._logs)
        tmp = self.work_dir / "_record.json"
        self.session.save_record(tmp)   # raises RuntimeError before the first run
        self._logs = self._logs[:before]  # drop "Saved <tmp path>"
        record = json.loads(tmp.read_text(encoding="utf-8"))
        record["image_path"] = self._name
        sx, sy = self._input_scale
        if (sx, sy) != (1.0, 1.0):
            pipe = record.get("pipeline", {})
            corners = pipe.get("corners", {}).get("params", {})
            for key, value in corners.items():
                if key.startswith("corner_") and value is not None:
                    corners[key] = [value[0] * sx, value[1] * sy]
            blobs = pipe.get("blobs", {}).get("params", {})
            if blobs.get("min_area_px"):
                blobs["min_area_px"] = blobs["min_area_px"] * sx * sy
        return (json.dumps(record, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
