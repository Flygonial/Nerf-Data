"""Palette, fonts and ttk styles for the GUI."""
import tkinter as tk
from tkinter import ttk

BG = "#f5f6f8"
PANEL = "#ffffff"
BORDER = "#e2e5ea"
TEXT = "#1f2937"
MUTED = "#6b7280"
ACCENT = "#2563eb"
ACCENT_ACTIVE = "#1d4ed8"
CONSOLE_BG = "#1e1e1e"
CONSOLE_FG = "#d4d4d4"
CONSOLE_ERROR = "#f48771"
CONSOLE_RESULT = "#9cdcfe"
INSTR_BG = "#eef2ff"
INSTR_FG = "#1e3a8a"

FONT_UI = ("Segoe UI", 10)
FONT_SECTION = ("Segoe UI Semibold", 10)
FONT_CONSOLE = ("Consolas", 9)
FONT_INSTRUCTION = ("Segoe UI Semibold", 11)

_BUTTON = "#f3f4f6"
_BUTTON_ACTIVE = "#e5e7eb"
_DISABLED = "#cbd5e1"


def _flat(style, name, color, **kw):
    style.configure(name, background=color, bordercolor=color, lightcolor=color,
                    darkcolor=color, **kw)


def apply_theme(root: tk.Tk) -> None:
    root.configure(background=BG)
    root.option_add("*Font", FONT_UI)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=PANEL, foreground=TEXT, font=FONT_UI)
    style.configure("Sidebar.TFrame", background=PANEL)
    style.configure("Section.TLabel", font=FONT_SECTION, foreground=TEXT)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("TEntry", fieldbackground="white", bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, padding=3)
    style.configure("TCombobox", fieldbackground="white", bordercolor=BORDER,
                    lightcolor=BORDER, darkcolor=BORDER, arrowsize=12)
    style.map("TCombobox", fieldbackground=[("readonly", "white")])
    _flat(style, "TButton", _BUTTON, padding=(10, 5), foreground=TEXT)
    style.map("TButton", background=[("active", _BUTTON_ACTIVE)],
              lightcolor=[("active", _BUTTON_ACTIVE)], darkcolor=[("active", _BUTTON_ACTIVE)])
    _flat(style, "Accent.TButton", ACCENT, padding=(10, 9), foreground="white",
          font=FONT_SECTION)
    state_colors = [("disabled", _DISABLED), ("active", ACCENT_ACTIVE)]
    style.map("Accent.TButton", background=state_colors, lightcolor=state_colors,
              darkcolor=state_colors, bordercolor=state_colors,
              foreground=[("disabled", "#f8fafc")])
    style.configure("Horizontal.TScale", background=ACCENT, troughcolor=BORDER,
                    bordercolor=PANEL, lightcolor=ACCENT, darkcolor=ACCENT, sliderthickness=14)
    style.configure("Instruction.TLabel", background=INSTR_BG, foreground=INSTR_FG,
                    font=FONT_INSTRUCTION, padding=(16, 10))
