"""One dark look for the whole application: widgets and figures."""

from __future__ import annotations

from tkinter import ttk

import matplotlib

BG = "#14171c"
PANEL = "#1c2027"
FIELD = "#252b34"
LINE = "#343b47"
TEXT = "#e8ebf0"
MUTED = "#98a2b3"
ACCENT = "#4c9dff"
ACCENT_DARK = "#2f6fbd"


def darken_toolbar(toolbar) -> None:
    """Matplotlib's toolbar uses classic Tk widgets, which ignore ttk styles."""
    toolbar.configure(background=BG)
    for child in toolbar.winfo_children():
        # View history buttons are rarely used and render poorly while disabled.
        if child.winfo_class() == "Button" and str(child.cget("text")) in ("Back", "Forward"):
            child.pack_forget()
        for option, value in (("background", BG), ("foreground", TEXT), ("activebackground", LINE),
                              ("selectcolor", ACCENT_DARK), ("highlightbackground", BG), ("relief", "flat")):
            try:
                child.configure(**{option: value})
            except Exception:  # noqa: BLE001 - separators and labels lack some options
                pass
    # Re-tint the icons for the dark background.
    for child in toolbar.winfo_children():
        if hasattr(toolbar, "_set_image_for_button") and child.winfo_class() in ("Button", "Checkbutton"):
            toolbar._set_image_for_button(child)


def apply(root) -> None:
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=TEXT, fieldbackground=FIELD, bordercolor=LINE,
                    lightcolor=LINE, darkcolor=LINE, troughcolor=PANEL, focuscolor=ACCENT,
                    selectbackground=ACCENT_DARK, selectforeground=TEXT, insertcolor=TEXT, font=("Segoe UI", 9))
    style.configure("TNotebook", background=BG, borderwidth=0, tabmargins=(0, 4, 0, 0))
    style.configure("TNotebook.Tab", background=BG, foreground=MUTED, padding=(18, 8), borderwidth=0,
                    font=("Segoe UI Semibold", 10))
    style.map("TNotebook.Tab", background=[("selected", ACCENT_DARK)], foreground=[("selected", TEXT)],
              padding=[("selected", (18, 8))], expand=[("selected", (0, 0, 0, 0))])
    style.configure("TButton", background=FIELD, padding=(12, 5), borderwidth=0)
    style.map("TButton", background=[("pressed", ACCENT_DARK), ("active", LINE)])
    style.configure("Accent.TButton", background=ACCENT_DARK, font=("Segoe UI Semibold", 10))
    style.map("Accent.TButton", background=[("pressed", ACCENT_DARK), ("active", ACCENT)])
    style.configure("Treeview", background=PANEL, fieldbackground=PANEL, rowheight=22, borderwidth=0)
    style.map("Treeview", background=[("selected", ACCENT_DARK)])
    style.configure("Treeview.Heading", background=FIELD, foreground=MUTED, borderwidth=0, padding=4)
    style.configure("TLabelframe", bordercolor=LINE)
    style.configure("TLabelframe.Label", foreground=ACCENT, font=("Segoe UI Semibold", 9))
    style.configure("TCombobox", arrowcolor=TEXT, padding=3)
    style.map("TCombobox", fieldbackground=[("readonly", FIELD)], foreground=[("readonly", TEXT)],
              selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", TEXT)])
    style.configure("TEntry", padding=3)
    style.configure("TCheckbutton", indicatorbackground=FIELD, indicatorforeground=TEXT)
    style.map("TCheckbutton", background=[("active", BG)], indicatorbackground=[("selected", ACCENT_DARK)])
    style.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL)
    style.configure("Status.TLabel", background=PANEL, foreground=MUTED, padding=(8, 3))
    for option, value in (("background", FIELD), ("foreground", TEXT), ("selectBackground", ACCENT_DARK),
                          ("selectForeground", TEXT)):
        root.option_add(f"*TCombobox*Listbox.{option}", value)

    matplotlib.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": PANEL, "savefig.facecolor": BG,
        "text.color": TEXT, "axes.labelcolor": MUTED, "axes.titlecolor": TEXT,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": LINE,
        "grid.color": LINE, "legend.facecolor": PANEL, "legend.edgecolor": LINE,
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    })
