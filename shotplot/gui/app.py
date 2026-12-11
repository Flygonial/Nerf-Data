"""Single-window tkinter app: sidebar of inputs, image view, instruction bar."""
from __future__ import annotations

import tkinter as tk
from pathlib import Path
from tkinter import filedialog, ttk

from shotplot.gui import theme
from shotplot.gui.controls import COLOR_PRESETS, CUSTOM, SLIDERS, preset_values
from shotplot.gui.image_view import ImageView
from shotplot.gui.session import GuiSession, parse_length

_IMAGE_TYPES = [("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")]
_TEXT_WIDGETS = (tk.Entry, ttk.Entry, ttk.Combobox)
_SIDEBAR_WIDTH = 320
_SLIDER_DELAY_MS = 150
_PRESET_LABELS = {p.key: p.label for p in COLOR_PRESETS} | {CUSTOM: "Custom"}


class ShotPlotApp(tk.Tk):
    def __init__(self, image_path: str | None = None):
        super().__init__()
        self.title("shotplot")
        self.minsize(1000, 640)
        self.geometry("1280x800")
        theme.apply_theme(self)
        self.session = GuiSession(log=self._log)
        self._committed_target = None
        self._slider_jobs: dict[str, str] = {}
        self._slider_widgets: dict[str, tuple] = {}  # key -> (DoubleVar, value label)
        self._build()
        self.bind("<space>", self._on_undo_key)
        self.bind("<Control-z>", self._on_undo_key)
        self.refresh()
        if image_path:
            self.load_image(image_path)

    # --- layout -----------------------------------------------------------
    def _build(self) -> None:
        self.columnconfigure(2, weight=1)
        self.rowconfigure(0, weight=1)
        side = ttk.Frame(self, style="Sidebar.TFrame", width=_SIDEBAR_WIDTH, padding=14)
        side.grid(row=0, column=0, sticky="ns")
        side.pack_propagate(False)
        ttk.Separator(self, orient="vertical").grid(row=0, column=1, sticky="ns")
        self.view = ImageView(self, on_click=self._on_canvas_click)
        self.view.grid(row=0, column=2, sticky="nsew", padx=12, pady=12)
        self.instruction_label = ttk.Label(self, style="Instruction.TLabel", anchor="w")
        self.instruction_label.grid(row=1, column=0, columnspan=3, sticky="ew")

        self._section(side, "Image", top=0)
        row = ttk.Frame(side)
        row.pack(fill="x")
        ttk.Button(row, text="Choose image…", command=self._choose_image,
                   takefocus=False).pack(
            side="left", fill="x", expand=True)
        ttk.Button(row, text="Save record…", command=self._save,
                   takefocus=False).pack(
            side="left", fill="x", expand=True, padx=(6, 0))
        self.file_label = ttk.Label(side, text="No image loaded", style="Muted.TLabel")
        self.file_label.pack(anchor="w", pady=(4, 0))

        self._build_target(side)
        groups = []
        for spec in SLIDERS:
            if spec.group not in groups:
                groups.append(spec.group)
        for group in groups:
            self._section(side, group)
            if group == "Dot colour":
                self._build_color_presets(side)
            for spec in SLIDERS:
                if spec.group == group:
                    self._build_slider(side, spec)

        self.run_button = ttk.Button(side, text="Run next", style="Accent.TButton",
                                     command=self.run_next, takefocus=False)
        self.run_button.pack(fill="x", pady=(16, 10))
        self._build_console(side)

    @staticmethod
    def _section(parent, title, top=12) -> None:
        ttk.Label(parent, text=title, style="Section.TLabel").pack(anchor="w", pady=(top, 4))

    def _build_target(self, parent) -> None:
        self._section(parent, "Target")
        grid = ttk.Frame(parent)
        grid.pack(fill="x")
        for col, text in enumerate(("Width", "Height", "Unit")):
            ttk.Label(grid, text=text, style="Muted.TLabel").grid(row=0, column=col, sticky="w")
        self.width_entry = ttk.Entry(grid, width=8)
        self.height_entry = ttk.Entry(grid, width=8)
        self.unit_box = ttk.Combobox(grid, values=("in", "mm", "cm"), width=5, state="readonly")
        self.unit_box.set("in")
        ttk.Label(grid, text="Range (optional)", style="Muted.TLabel").grid(
            row=2, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.range_entry = ttk.Entry(grid, width=8)
        self.range_unit_box = ttk.Combobox(grid, values=("ft", "m", "yd"), width=5,
                                           state="readonly")
        self.range_unit_box.set("ft")
        for col, w in enumerate((self.width_entry, self.height_entry, self.unit_box)):
            w.grid(row=1, column=col, sticky="w", padx=(0, 6))
        self.range_entry.grid(row=3, column=0, sticky="w", padx=(0, 6))
        self.range_unit_box.grid(row=3, column=1, sticky="w")
        self.inches_var = tk.BooleanVar(value=self.session.report_units == "in")
        self.inches_check = ttk.Checkbutton(
            grid, text="Show results in inches", variable=self.inches_var,
            takefocus=False, command=lambda: self.session.set_report_units(
                "in" if self.inches_var.get() else "mm"))
        self.inches_check.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))
        for entry in (self.width_entry, self.height_entry, self.range_entry):
            entry.bind("<Return>", lambda e: self._commit_target())
            entry.bind("<FocusOut>", lambda e: self._commit_target(quiet=True))
        for box in (self.unit_box, self.range_unit_box):
            box.bind("<<ComboboxSelected>>", lambda e: self._commit_target(quiet=True))

    def _build_color_presets(self, parent) -> None:
        self.color_box = ttk.Combobox(parent, values=tuple(_PRESET_LABELS.values()),
                                      state="readonly", takefocus=False)
        self.color_box.set(_PRESET_LABELS[self.session.color_preset()])
        self.color_box.pack(fill="x", pady=(0, 6))
        self.color_box.bind("<<ComboboxSelected>>", self._on_color_preset)

    def _on_color_preset(self, _event=None) -> None:
        key = next(k for k, label in _PRESET_LABELS.items() if label == self.color_box.get())
        if key == CUSTOM:  # nothing to apply: Custom just means "as the sliders are"
            self.color_box.set(_PRESET_LABELS[self.session.color_preset()])
            return
        values = preset_values(key)
        for k in values:  # a pending drag must not overwrite the preset
            job = self._slider_jobs.pop(k, None)
            if job is not None:
                self.after_cancel(job)
        preview = self.session.set_sliders(values)
        self._sync_sliders()
        if preview is not None:
            self.refresh()

    def _sync_sliders(self) -> None:
        """Move slider widgets and the preset box to the session's values."""
        for spec in SLIDERS:
            var, label = self._slider_widgets[spec.key]
            value = self.session.slider_value(spec.key)
            var.set(value)
            label.configure(text=self._fmt(spec, value))
        self.color_box.set(_PRESET_LABELS[self.session.color_preset()])

    def _build_slider(self, parent, spec) -> None:
        head = ttk.Frame(parent)
        head.pack(fill="x")
        ttk.Label(head, text=spec.label).pack(side="left")
        value_label = ttk.Label(head, style="Muted.TLabel")
        value_label.pack(side="right")
        var = tk.DoubleVar(value=self.session.slider_value(spec.key))
        value_label.configure(text=self._fmt(spec, var.get()))
        self._slider_widgets[spec.key] = (var, value_label)
        ttk.Scale(parent, from_=spec.minimum, to=spec.maximum, variable=var,
                  command=lambda raw, s=spec, lbl=value_label:
                  self._on_slider(s, float(raw), lbl)).pack(fill="x", pady=(0, 4))

    def _build_console(self, parent) -> None:
        frame = ttk.Frame(parent)
        frame.pack(fill="both", expand=True)
        self.console = tk.Text(frame, height=8, wrap="word", state="disabled",
                               background=theme.CONSOLE_BG, foreground=theme.CONSOLE_FG,
                               insertbackground=theme.CONSOLE_FG, font=theme.FONT_CONSOLE,
                               relief="flat", borderwidth=0, padx=8, pady=6)
        bar = ttk.Scrollbar(frame, orient="vertical", command=self.console.yview)
        self.console.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.console.pack(side="left", fill="both", expand=True)
        self.console.tag_configure("error", foreground=theme.CONSOLE_ERROR)
        self.console.tag_configure("result", foreground=theme.CONSOLE_RESULT)

    # --- actions ----------------------------------------------------------
    def load_image(self, path: str) -> None:
        if self.session.load_image(path):
            self.file_label.configure(text=Path(path).name)
        self.refresh()

    def run_next(self) -> None:
        self._commit_target(quiet=True)
        self.session.run_next()
        self.refresh()

    def undo(self) -> None:
        self.session.undo_corner()
        self.refresh()

    def console_text(self) -> str:
        return self.console.get("1.0", "end-1c")

    def refresh(self) -> None:
        s = self.session
        self.view.show(s.preview, s.corners if s.step_index < 0 else ())
        self.instruction_label.configure(text=s.instruction())
        if s.finished:
            self.run_button.configure(text="Finished")
            self.run_button.state(["disabled"])
        else:
            self.run_button.configure(text="Run next")
            self.run_button.state(["!disabled"])

    # --- handlers ---------------------------------------------------------
    def _log(self, text: str, level: str) -> None:
        self.console.configure(state="normal")
        tags = (level,) if level in ("error", "result") else ()
        self.console.insert("end", text + "\n", tags)
        self.console.see("end")
        self.console.configure(state="disabled")

    def _on_undo_key(self, event) -> None:
        if isinstance(event.widget, _TEXT_WIDGETS):
            return
        self.undo()

    def _on_canvas_click(self, x: float, y: float) -> None:
        self.view.focus_set()  # so Space undoes instead of typing into a field
        if self.session.step_index < 0 and self.session.add_corner(x, y):
            self.refresh()

    def _commit_target(self, quiet: bool = False) -> None:
        """Send the size fields to the session. quiet: skip while still incomplete."""
        width, height = self.width_entry.get(), self.height_entry.get()
        if quiet and not (width.strip() and height.strip()):
            return
        try:
            target = (parse_length(width, "Target width"),
                      parse_length(height, "Target height"), self.unit_box.get(),
                      parse_length(self.range_entry.get(), "Range", required=False),
                      self.range_unit_box.get())
        except ValueError as e:
            self._log(str(e), "error")
            return
        if target == self._committed_target:
            return
        self.session.set_target(*target)
        self._committed_target = target
        self.refresh()

    @staticmethod
    def _fmt(spec, value: float) -> str:
        return f"{value:.0f}" if spec.step >= 1 else f"{value:.2f}"

    def _on_slider(self, spec, raw: float, value_label) -> None:
        value = round(raw / spec.step) * spec.step
        value_label.configure(text=self._fmt(spec, value))
        job = self._slider_jobs.pop(spec.key, None)
        if job is not None:
            self.after_cancel(job)
        self._slider_jobs[spec.key] = self.after(
            _SLIDER_DELAY_MS, lambda: self._apply_slider(spec.key, value))

    def _apply_slider(self, key: str, value: float) -> None:
        self._slider_jobs.pop(key, None)
        preview = self.session.set_slider(key, value)
        self.color_box.set(_PRESET_LABELS[self.session.color_preset()])
        if preview is not None:
            self.refresh()

    def _choose_image(self) -> None:
        path = filedialog.askopenfilename(parent=self, title="Choose shot-plot image",
                                          filetypes=_IMAGE_TYPES)
        if path:
            self.load_image(path)

    def _save(self) -> None:
        s = self.session
        if s.pipeline is None:
            self._log("Run the analysis before saving.", "error")
            return
        path = filedialog.asksaveasfilename(
            parent=self, title="Save dataset record", defaultextension=".json",
            initialfile=f"{s.image_path.stem}.json", filetypes=[("Dataset record", "*.json")])
        if not path:
            return
        try:
            s.save_record(path)
        except Exception as e:  # noqa: BLE001 - show any save failure in the console
            self._log(f"Could not save: {e}", "error")
