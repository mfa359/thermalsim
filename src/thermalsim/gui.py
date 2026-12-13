"""ThermalSim desktop app. Run with:  python -m thermalsim.gui

Work left to right: 1 Package, 2 Materials, 3 Analyse, 4 Results. The 2D tab
and CAD / board import are separate routes to a result.
"""

from __future__ import annotations

import csv
import dataclasses
import inspect
import json
import re
import threading
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.patches import Patch, Rectangle

from thermalsim import catalog, compute, jedec, matlib, theme
from thermalsim.designer2d import Designer2D
from thermalsim.flowpanel import AirflowPanel
from thermalsim.materials import Material
from thermalsim.packages import MM, Die, power_map_csv
from thermalsim.plots import save_figure
from thermalsim.project import Project
from thermalsim.projectio import load_project, save_project
from thermalsim.render import COLOURMAPS, QUANTITIES, draw_slice
from thermalsim.session import load_session, save_session
from thermalsim.model2d import Model2D
from thermalsim.view3d import Viewer3D

RESOURCES = ("100%", "90%", "75%", "50%", "25%")
DIE_FIELDS = ("name", "width", "depth", "thickness", "power", "x", "y", "material")
LABELS = {"width": "Width (mm)", "depth": "Depth (mm)", "thickness": "Thickness (mm)", "power": "Power (W)",
          "x": "Offset X (mm)", "y": "Offset Y (mm)", "name": "Name", "material": "Material"}


def _label(name: str) -> str:
    text = name.replace("_", " ").capitalize()
    dimensionless = ("fraction", "per_side", "count")
    materials = ("mold", "tim1", "underfill", "leadframe", "die_attach", "lid_material", "film",
                 "ceramic", "baseplate", "encapsulant", "bond", "lid", "name")
    if name in materials or any(word in name for word in dimensionless):
        return text
    if name == "power":
        return "Power (W)"
    return f"{text} (mm)"


LEGEND = {"Effective": "Balls, bumps, substrate", "Solder": "Solder / solder TIM", "User": "Your material"}


def part_table(result) -> str:
    """Hottest temperature per part, with repeated leads and ring pieces merged."""
    groups: dict[str, list[float]] = {}
    for name, stats in result.objects.items():
        short = name.split(".", 1)[-1]
        short = re.sub(r"^(lead|joint)\d.*", r"\1s", short)
        short = re.sub(r"^(glue|foot|edge)_.*", r"lid \1" if not short.startswith("edge") else "edge balls", short)
        short = re.sub(r"\.hot\d+$", " hotspots", short).replace(".active", " junction layer")
        groups.setdefault(short, []).append(stats.maximum - 273.15)
    rows = sorted(groups.items(), key=lambda item: -max(item[1]))
    return "\n".join([f"{'Part':<28}{'Max C':>9}"] + [f"{name:<28}{max(v):9.2f}" for name, v in rows])


def _scroll_tree(parent, columns, widths, **options):
    frame = ttk.Frame(parent)
    tree = ttk.Treeview(frame, columns=columns, **options)
    bar = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
    tree.configure(yscrollcommand=bar.set)
    for column, width in zip(columns, widths):
        tree.heading(column, text=column)
        tree.column(column, width=width, anchor="w")
    tree.pack(side="left", fill="both", expand=True)
    bar.pack(side="right", fill="y")
    return frame, tree


def _plot_area(parent, toolbar=False):
    figure = Figure(figsize=(6, 4.5), layout="constrained")
    canvas = FigureCanvasTkAgg(figure, master=parent)
    if toolbar:
        bar = NavigationToolbar2Tk(canvas, parent, pack_toolbar=False)
        theme.darken_toolbar(bar)
        bar.pack(side="bottom", fill="x")
    canvas.get_tk_widget().pack(fill="both", expand=True)
    return figure, canvas


def draw_package(figure: Figure, package) -> None:
    """Cross-section through the middle (top) and plan view (bottom)."""
    figure.clear()
    section, plan = figure.subplots(2, 1, height_ratios=[1, 1.4])
    materials = {**matlib.library(), **package.materials}
    used = {}
    cut = package.depth / 2 * MM
    for index, solid in sorted(enumerate(package.solids), key=lambda item: (item[1].priority, item[0])):
        (x, y, z), (w, d, h) = solid.origin, solid.size
        category = materials[solid.material].category
        colour = catalog._COLOURS.get(category, (0.6, 0.6, 0.6))
        if y <= cut <= y + d:
            section.add_patch(Rectangle((x / MM, z / MM), w / MM, h / MM, color=colour, linewidth=0))
            used[category] = colour
    section.set_xlim(0, package.width)
    section.set_ylim(0, package.height * 1.05)
    section.set_title(f"{package.kind}: cross-section (height stretched)", fontsize=10)
    section.set_xlabel("x (mm)")
    section.set_ylabel("z (mm)")
    plan.add_patch(Rectangle((0, 0), package.width, package.depth, fill=False, edgecolor=theme.MUTED))
    for die, names in package.active.items():
        boxes = [s for s in package.solids if s.name in names]
        x0 = min(s.origin[0] for s in boxes) / MM
        y0 = min(s.origin[1] for s in boxes) / MM
        x1 = max(s.origin[0] + s.size[0] for s in boxes) / MM
        y1 = max(s.origin[1] + s.size[1] for s in boxes) / MM
        watts = sum(s.power for s in boxes)
        plan.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=theme.TEXT))
        for s in boxes:
            if ".hot" in s.name and s.power > 0:
                plan.add_patch(Rectangle((s.origin[0] / MM, s.origin[1] / MM), s.size[0] / MM,
                                         s.size[1] / MM, color="#f47230", alpha=0.7))
        plan.text((x0 + x1) / 2, (y0 + y1) / 2, f"{die}\n{watts:g} W", ha="center", va="center", fontsize=8)
    plan.set_xlim(-0.03 * package.width, 1.03 * package.width)
    plan.set_ylim(-0.03 * package.depth, 1.03 * package.depth)
    plan.set_aspect("equal")
    plan.set_title("Plan view: dies and hotspots", fontsize=10)
    figure.legend(handles=[Patch(color=c, label=LEGEND.get(n, n)) for n, c in used.items()], loc="outside right upper",
                  fontsize=8, frameon=False)


class App(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.geometry("1400x860")
        self.minsize(1100, 700)
        theme.apply(self)
        self.path: Path | None = None
        self.saved_state = None
        self.restoring = False
        self._title()
        self.materials = matlib.library()
        self.package = None
        self.package_kind_shown = None
        self.dies: list[Die] = []
        self.die_key = None
        self.fields: dict[str, tk.StringVar] = {}
        self.metrics: dict[str, float] = {}
        self.zth_data = None
        self.project: Project | None = None
        self.focus_box = None
        self.bodies = []
        self.status = tk.StringVar(value="Step 1: choose a package on the left, then press Build.")
        bar = ttk.Frame(self, padding=(8, 6, 8, 0))
        bar.pack(fill="x", side="top")
        ttk.Label(bar, text="ThermalSim", font=("Segoe UI Semibold", 15), foreground=theme.ACCENT).pack(side="left")
        ttk.Label(bar, text="chip package and board thermal", foreground=theme.MUTED).pack(side="left", padx=10)
        for label, key, action in (("Save as...", None, self.save_as), ("Save", "s", self.save),
                                   ("Open...", "o", self.open_file), ("New", "n", self.new_file)):
            self.button(bar, label, action).pack(side="right", padx=2)
            if key:
                self.bind_all(f"<Control-{key}>", lambda _e, a=action: self.guarded(a))
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=8, pady=6)
        self.protocol("WM_DELETE_WINDOW", lambda: self.guarded(self.close))
        footer = ttk.Frame(self)
        footer.pack(fill="x", side="bottom", padx=6, pady=(0, 4), before=self.tabs)
        ttk.Label(footer, text="Computer resources").pack(side="left")
        self.resources = ttk.Combobox(footer, state="readonly", width=6, values=RESOURCES)
        self.resources.set("75%")
        self.resources.pack(side="left", padx=4)
        self.resources.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self.set_resources))
        self.resource_text = ttk.Label(footer, width=34)
        self.resource_text.pack(side="left")
        ttk.Label(footer, textvariable=self.status, anchor="w", style="Status.TLabel").pack(
            side="left", fill="x", expand=True)
        self.set_resources()
        self._package_tab()
        self._materials_tab()
        self._analyse_tab()
        self._results_tab()
        self.designer = Designer2D(self.tabs, self)
        self.tabs.add(self.designer, text="2D designer")
        self._import_tab()
        self.library.selection_set("FCBGA")
        self.update()  # let the first package build before recording the clean state
        self._mark_saved()

    def set_resources(self):
        if getattr(self, "busy", False):
            raise ValueError("Wait for the running simulation before changing resources.")
        count, cases = compute.set_resources(int(self.resources.get().rstrip("%")))
        self.resource_text.configure(text=f"{count} of {compute.TOTAL} threads, {cases} cases at once")

    # -- files ------------------------------------------------------------------
    def _title(self):
        name = self.path.name if self.path else "Untitled"
        self.title(f"{name} - ThermalSim")

    def _snapshot(self) -> str:
        """Everything the user can change, for telling whether work would be lost."""
        state = self.session_state()
        del state["tab"]
        state["parts"] = [(b["body"].name, b["material"], b["power"]) for b in self.bodies]
        if self.project is not None:
            state["objects"] = [(o.name, o.material, o.power) for o in self.project.objects]
        return json.dumps(state, default=str)

    def _mark_saved(self):
        self.saved_state = self._snapshot()

    @property
    def dirty(self) -> bool:
        return self.saved_state is not None and self._snapshot() != self.saved_state

    def _discard_ok(self) -> bool:
        if not self.dirty:
            return True
        answer = messagebox.askyesnocancel("ThermalSim", "Save the current work first?")
        if answer is None:
            return False
        if answer:
            self.save()
            return not self.dirty
        return True

    def close(self):
        if self._discard_ok():
            self.destroy()

    def session_state(self) -> dict:
        chosen = self.library.selection()
        try:
            design = self.designer.read_settings().to_dict()
        except ValueError:
            design = self.designer.model.to_dict()
        return {
            "package_key": chosen[0] if chosen else None,
            "preset": self.preset.get(),
            "built": self.package is not None,
            "fields": {name: var.get() for name, var in self.fields.items()},
            "dies": [dataclasses.asdict(die) for die in self.dies],
            "materials": [dataclasses.asdict(m) for m in self.materials.values() if m.category == "User"],
            "analysis": {"ambient": self.ambient.get(), "velocity": self.velocity.get(),
                         "airspeed": self.airspeed.get(), "cell": self.cell.get(),
                         "board": self.board_kind.get(), "cooling": self.cooling.get()},
            "report": self.report.get("1.0", "end-1c"),
            "metrics": self.metrics,
            "zth": None if self.zth_data is None else [list(map(float, v)) for v in self.zth_data],
            "focus_box": None if self.focus_box is None else [list(map(float, p)) for p in self.focus_box],
            "design2d": design,
            "design2d_solved": self.designer.result is not None,
            "tab": self.tabs.index("current"),
        }

    def save(self):
        if self.path is None:
            return self.save_as()
        project = self.project
        if project is None and self.bodies:
            project = self._project_from_bodies()
        save_session(self.path, self.session_state(), project)
        self._mark_saved()
        self._title()
        solved = project is not None and project.result is not None
        self.status.set(f"Saved {self.path.name}" + (" with solved results" if solved else ""))

    def save_as(self):
        chosen = filedialog.asksaveasfilename(defaultextension=".tsim",
                                              filetypes=[("ThermalSim session", "*.tsim")])
        if chosen:
            self.path = Path(chosen)
            self.save()

    def _reset(self):
        """Return every part of the window to the start-up state."""
        self.path = None
        self._title()
        self.package, self.package_kind_shown, self.dies, self.die_key, self.fields = None, None, [], None, {}
        self.package_figure.clear()
        self.package_canvas.draw()
        self.project, self.bodies, self.metrics, self.zth_data, self.focus_box = None, [], {}, None, None
        self.probe, self.slice_at = None, None
        self.materials = matlib.library()
        self._fill_materials()
        self.report.delete("1.0", "end")
        self.result_figure.clear()
        self.result_canvas.draw()
        self.body_tree.delete(*self.body_tree.get_children())
        self.designer.set_model(Model2D(cell=0.1))
        self.library.selection_set("FCBGA")
        self._select_package()
        self.update()
        self.tabs.select(0)

    def new_file(self):
        if not self._discard_ok():
            return
        self._reset()
        self._mark_saved()
    def open_file(self):
        if not self._discard_ok():
            return
        chosen = filedialog.askopenfilename(filetypes=[("ThermalSim session", "*.tsim")])
        if chosen:
            self.load(Path(chosen))

    def load(self, path: Path):
        state, project = load_session(path)  # a bad file fails here, before anything changes
        self._reset()
        try:
            self._restore(state, project)
        except Exception:
            self._reset()
            self._mark_saved()
            raise
        self.path = path
        self._title()
        self._mark_saved()
        self.status.set(f"Opened {path.name}")

    def _restore(self, state, project):
        self.materials = matlib.library()
        for item in state["materials"]:
            item = {k: tuple(v) if isinstance(v, list) else v for k, v in item.items()}
            self.materials[item["name"]] = Material(**item)
        self._fill_materials()
        if state["package_key"] in catalog.CATALOG:
            self.restoring = True
            try:
                self.library.selection_set(state["package_key"])
                self.update()
                self.preset["values"] = list(catalog.CATALOG[state["package_key"]].presets)
                self.preset.set(state["preset"])
                self._load_parameters()
                for name, value in state["fields"].items():
                    if name in self.fields:
                        self.fields[name].set(value)
                self.dies = [Die(**{**d, "hotspots": tuple(tuple(h) for h in d["hotspots"])})
                             for d in state["dies"]]
                self._refresh_dies()
                if state["built"]:
                    self.build_package()
            finally:
                self.restoring = False
        analysis = state["analysis"]
        for var, key in ((self.ambient, "ambient"), (self.velocity, "velocity"), (self.airspeed, "airspeed"),
                         (self.cell, "cell")):
            var.set(analysis[key])
        self.board_kind.set(analysis["board"])
        self.cooling.set(analysis["cooling"])
        self.metrics = state["metrics"]
        self.zth_data = None if state["zth"] is None else tuple(np.array(v) for v in state["zth"])
        self.focus_box = None if state["focus_box"] is None else tuple(tuple(p) for p in state["focus_box"])
        self.project, self.bodies = project, []
        self.body_tree.delete(*self.body_tree.get_children())
        if project is not None:
            self._fill_objects()
        self.report.delete("1.0", "end")
        self.report.insert("1.0", state["report"])
        self.designer.set_model(Model2D.from_dict(state["design2d"]))
        self.tabs.select(state["tab"])
        self.update_idletasks()
        if project is not None and project.result is not None:
            self._show_slice("y" if self.focus_box else "z")
            self.show_result_3d()
        else:
            self.result_figure.clear()
            self.result_canvas.draw()
        if state["design2d_solved"]:
            self.designer.solve()

    # -- shared -----------------------------------------------------------------
    def guarded(self, action):
        """Run a GUI action and show errors in a dialog instead of the console."""
        try:
            return action()
        except Exception as error:  # noqa: BLE001 - shown to the user
            traceback.print_exc()
            self.status.set(f"Error: {error}")
            messagebox.showerror("ThermalSim", str(error))
            return None

    def button(self, parent, text, action):
        return ttk.Button(parent, text=text, command=lambda: self.guarded(action))

    def in_background(self, message, work, done):
        """Run a solve off the UI thread so the window stays responsive."""
        if getattr(self, "busy", False):
            messagebox.showinfo("ThermalSim", "A simulation is already running.")
            return
        self.busy = True
        self.status.set(message)
        self.progress.start(12)
        box = {}

        def run():
            try:
                box["value"] = work()
            except Exception as error:  # noqa: BLE001
                traceback.print_exc()
                box["error"] = error

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def poll():
            if thread.is_alive():
                self.after(150, poll)
                return
            self.busy = False
            self.progress.stop()
            if "error" in box:
                self.status.set(f"Error: {box['error']}")
                messagebox.showerror("ThermalSim", str(box["error"]))
            else:
                self.guarded(lambda: done(box["value"]))

        poll()

    # -- 1. package -------------------------------------------------------------
    def _package_tab(self):
        page = ttk.Frame(self.tabs)
        self.tabs.add(page, text="1. Package")
        left = ttk.Frame(page)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Package library").pack(anchor="w")
        self.library = ttk.Treeview(left, show="tree", selectmode="browse")
        self.library.column("#0", width=270)
        self.library.pack(fill="y", expand=True)
        for entry in catalog.CATALOG.values():
            if not self.library.exists(entry.family):
                self.library.insert("", "end", entry.family, text=entry.family, open=True)
            self.library.insert(entry.family, "end", entry.key, text=f"{entry.key} - {entry.title}")
        self.library.bind("<<TreeviewSelect>>", lambda _e: self.guarded(self._select_package))

        middle = ttk.Frame(page, padding=(8, 0))
        middle.pack(side="left", fill="y")
        row = ttk.Frame(middle)
        row.pack(fill="x")
        ttk.Label(row, text="Size preset").pack(side="left")
        self.preset = ttk.Combobox(row, state="readonly", width=14)
        self.preset.pack(side="left", padx=4)
        self.preset.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self._load_parameters))
        self.button(row, "Build", self.build_package).pack(side="right")

        holder = ttk.LabelFrame(middle, text="Dimensions and materials")
        holder.pack(fill="both", expand=True, pady=4)
        canvas = tk.Canvas(holder, width=330, highlightthickness=0, bg=theme.BG)
        bar = ttk.Scrollbar(holder, orient="vertical", command=canvas.yview)
        self.form = ttk.Frame(canvas)
        self.form.bind("<Configure>", lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=self.form, anchor="nw")
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")

        die_box = ttk.LabelFrame(middle, text="Dies (select a row to edit)")
        die_box.pack(fill="x")
        frame, self.die_tree = _scroll_tree(die_box, ("die", "size mm", "W", "hotspots"), (80, 110, 50, 70),
                                            show="headings", height=3)
        frame.pack(fill="x")
        self.die_tree.bind("<<TreeviewSelect>>", lambda _e: self._show_die())
        grid = ttk.Frame(die_box)
        grid.pack(fill="x")
        self.die_vars = {name: tk.StringVar() for name in DIE_FIELDS}
        for index, name in enumerate(DIE_FIELDS):
            ttk.Label(grid, text=LABELS[name]).grid(row=index // 2, column=2 * (index % 2), sticky="w")
            ttk.Entry(grid, textvariable=self.die_vars[name], width=11).grid(
                row=index // 2, column=2 * (index % 2) + 1, padx=2, pady=1)
        row = ttk.Frame(die_box)
        row.pack(fill="x")
        self.button(row, "Apply to die", self._apply_die).pack(side="left")
        self.button(row, "Power map (CSV)...", self._load_power_map).pack(side="left", padx=4)

        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True)
        row = ttk.Frame(right)
        row.pack(fill="x", side="bottom", pady=(4, 0))
        self.button(row, "Export 3D CAD (STEP)...", self.export_step).pack(side="left")
        ttk.Button(row, text="Next: analyse >", style="Accent.TButton",
                   command=lambda: self.tabs.select(2)).pack(side="right")
        self.views = ttk.Notebook(right)
        self.views.pack(fill="both", expand=True)
        flat = ttk.Frame(self.views)
        self.views.add(flat, text="Drawing")
        self.package_figure, self.package_canvas = _plot_area(flat)
        solid = ttk.Frame(self.views)
        self.views.add(solid, text="3D view")
        options = ttk.Frame(solid)
        options.pack(fill="x", pady=4)
        self.show_mold = tk.BooleanVar(value=False)
        ttk.Checkbutton(options, text="Show mold / lid", variable=self.show_mold,
                        command=lambda: self.guarded(self.show_package_3d)).pack(side="left", padx=4)
        ttk.Label(options, text="Cut away").pack(side="left", padx=(12, 4))
        self.package_cut = tk.DoubleVar(value=1.0)
        scale = ttk.Scale(options, from_=0.1, to=1.0, variable=self.package_cut, length=220)
        scale.pack(side="left")
        scale.bind("<ButtonRelease-1>", lambda _e: self.guarded(self.show_package_3d))
        self.package_view = Viewer3D(solid)
        self.package_view.pack(fill="both", expand=True)
        self.views.bind("<<NotebookTabChanged>>", lambda _e: self.after(60, lambda: self.guarded(self.show_package_3d)))

    def _entry(self):
        chosen = self.library.selection()
        if not chosen or chosen[0] not in catalog.CATALOG:
            return None
        return catalog.CATALOG[chosen[0]]

    def _select_package(self):
        entry = self._entry()
        if entry is None or self.restoring:
            return
        self.preset["values"] = list(entry.presets)
        self.preset.set(next(iter(entry.presets), ""))
        self._load_parameters()
        self.build_package()

    def _load_parameters(self):
        entry = self._entry()
        if entry is None:
            return
        values = {name: p.default for name, p in inspect.signature(entry.build).parameters.items()}
        values.update(entry.presets.get(self.preset.get(), {}))
        for child in self.form.winfo_children():
            child.destroy()
        self.fields, self.die_key, self.dies = {}, None, []
        for name, value in values.items():
            if name in ("die", "memory") and isinstance(value, Die):
                self.dies.append(value)
                self.die_key = (self.die_key or ()) + (name,)
            elif name == "dies":
                self.dies.extend(value)
                self.die_key = "dies"
            elif isinstance(value, (bool, int, float, str)) or (value is None and name == "mold"):
                row = len(self.fields)
                ttk.Label(self.form, text=_label(name)).grid(row=row, column=0, sticky="w", padx=2)
                var = tk.StringVar(value="" if value is None else str(value))
                if isinstance(value, bool):
                    widget = ttk.Combobox(self.form, textvariable=var, values=("True", "False"),
                                          state="readonly", width=20)
                elif isinstance(value, str) and value in self.materials:
                    widget = ttk.Combobox(self.form, textvariable=var, values=sorted(self.materials), width=20)
                else:
                    widget = ttk.Entry(self.form, textvariable=var, width=23)
                widget.grid(row=row, column=1, sticky="w", pady=1)
                var.kind = type(value)
                self.fields[name] = var
        self._refresh_dies()

    def _refresh_dies(self):
        self.die_tree.delete(*self.die_tree.get_children())
        for index, die in enumerate(self.dies):
            self.die_tree.insert("", "end", str(index), values=(
                die.name, f"{die.width:g} x {die.depth:g} x {die.thickness:g}", f"{die.power:g}", len(die.hotspots)))
        if self.dies:
            self.die_tree.selection_set("0")
        else:
            for var in self.die_vars.values():
                var.set("")

    def _selected_die(self):
        chosen = self.die_tree.selection()
        return int(chosen[0]) if chosen else None

    def _show_die(self):
        index = self._selected_die()
        if index is not None:
            for name in DIE_FIELDS:
                self.die_vars[name].set(str(getattr(self.dies[index], name)))

    def _apply_die(self):
        index = self._selected_die()
        if index is None:
            raise ValueError("This package sets its die through the fields above (no die list).")
        old = self.dies[index]
        values = {name: self.die_vars[name].get().strip() for name in DIE_FIELDS}
        for name in DIE_FIELDS[1:-1]:
            values[name] = float(values[name])
        hotspots = old.hotspots
        if hotspots and (values["width"], values["depth"], values["power"]) != (old.width, old.depth, old.power):
            hotspots = ()  # a resized or re-powered die needs its power map again
        self.dies[index] = Die(hotspots=hotspots, **values)
        self._refresh_dies()
        self.die_tree.selection_set(str(index))
        self.build_package()

    def _load_power_map(self):
        index = self._selected_die()
        if index is None:
            raise ValueError("Select a die first.")
        path = filedialog.askopenfilename(filetypes=[("CSV grid of watts", "*.csv")])
        if path:
            power_map_csv(path, self.dies[index])
            self._refresh_dies()
            self.build_package()

    def build_package(self):
        entry = self._entry()
        if entry is None:
            raise ValueError("Choose a package in the library first.")
        arguments = dict(entry.presets.get(self.preset.get(), {}))
        for name, var in self.fields.items():
            text = var.get().strip()
            if var.kind is bool:
                arguments[name] = text == "True"
            elif var.kind is int:
                arguments[name] = int(float(text))
            elif var.kind is float:
                arguments[name] = float(text)
            else:
                arguments[name] = text or None
        if self.die_key == "dies":
            arguments["dies"] = tuple(self.dies)
        elif self.die_key:
            arguments.update(zip(self.die_key, self.dies))
        custom = {k: v for k, v in self.materials.items() if v.category == "User"}
        self.package = entry.build(**arguments)
        self.package.materials.update(custom)
        draw_package(self.package_figure, self.package)
        self.package_canvas.draw()
        self.show_package_3d()
        p = self.package
        self.status.set(f"Built {p.kind} {p.width:g} x {p.depth:g} x {p.height:.2f} mm, {p.power:g} W, "
                        f"{len(p.solids)} parts. Next: step 3, Analyse.")

    def show_package_3d(self):
        if self.package is None or self.views.index("current") != 1:
            return
        package = self.package
        materials = {**matlib.library(), **package.materials}
        colours = {i: catalog._COLOURS.get(materials[s.material].category, (0.6, 0.6, 0.6))
                   for i, s in enumerate(package.solids)}
        # Voxelise the boxes on their own faces, so the picture is exact.
        order = sorted(range(len(package.solids)), key=lambda i: (package.solids[i].priority, i))
        edges = [np.unique(np.round([v / MM for s in package.solids for v in (s.origin[a], s.origin[a] + s.size[a])], 7))
                 for a in range(3)]
        edges = [np.unique(np.concatenate([e, np.linspace(e[0], e[-1], 90)])) if a < 2 else e
                 for a, e in enumerate(edges)]
        centres = [0.5 * (e[1:] + e[:-1]) for e in edges]
        ids = np.full([len(c) for c in centres], -1)
        for index in order:
            solid = package.solids[index]
            inside = [(c > solid.origin[a] / MM) & (c < (solid.origin[a] + solid.size[a]) / MM)
                      for a, c in enumerate(centres)]
            ids[np.ix_(*inside)] = index
        hide = () if self.show_mold.get() else ("mold", ".lid", "encapsulant", "tim1", "foot_", "glue_")
        scene = dict(edges_mm=edges, ids=ids, names=[s.name for s in package.solids], colours=colours,
                     cut=float(self.package_cut.get()), hide=hide)
        same = self.package_kind_shown == (package.kind, package.width, package.depth)
        self.package_view.show(scene, keep_view=same)
        self.package_kind_shown = (package.kind, package.width, package.depth)

    def export_step(self):
        self.build_package()
        path = filedialog.asksaveasfilename(defaultextension=".step", filetypes=[("STEP", "*.step")])
        if path:
            catalog.to_step(self.package, path)
            self.status.set(f"Saved {path}")

    # -- 2. materials -----------------------------------------------------------
    def _materials_tab(self):
        page = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(page, text="2. Materials")
        row = ttk.Frame(page)
        row.pack(fill="x")
        ttk.Label(row, text="Search").pack(side="left")
        self.search = tk.StringVar()
        ttk.Entry(row, textvariable=self.search, width=24).pack(side="left", padx=4)
        ttk.Label(row, text="Category").pack(side="left")
        self.category = ttk.Combobox(row, state="readonly", width=16, values=["All", *matlib.categories(), "User"])
        self.category.set("All")
        self.category.pack(side="left", padx=4)
        self.search.trace_add("write", lambda *_: self._fill_materials())
        self.category.bind("<<ComboboxSelected>>", lambda _e: self._fill_materials())
        columns = ("name", "category", "k in-plane", "k through", "usual k range", "density", "cp", "note")
        frame, self.material_tree = _scroll_tree(page, columns, (170, 90, 80, 80, 100, 65, 55, 300), show="headings")
        frame.pack(fill="both", expand=True, pady=4)
        add = ttk.LabelFrame(page, text="Add or override a material (then rebuild the package)")
        add.pack(fill="x")
        self.new_material = {}
        for index, name in enumerate(("name", "k", "density", "cp")):
            ttk.Label(add, text=name).grid(row=0, column=2 * index, padx=2)
            self.new_material[name] = tk.StringVar()
            ttk.Entry(add, textvariable=self.new_material[name], width=16).grid(row=0, column=2 * index + 1)
        self.button(add, "Add", self._add_material).grid(row=0, column=8, padx=8)
        ttk.Label(page, text="Typical handbook and datasheet values for early design. "
                             "Use supplier data for sign-off.").pack(anchor="w")
        self._fill_materials()

    def _fill_materials(self):
        category = self.category.get()
        self.material_tree.delete(*self.material_tree.get_children())
        for m in matlib.find(self.search.get(), None if category == "All" else category, materials=self.materials):
            kx, _ky, kz = m.conductivity()
            spread = f"{m.k_range[0]:g} - {m.k_range[1]:g}" if m.k_range else ""
            self.material_tree.insert("", "end", values=(
                m.name, m.category, f"{kx:g}", f"{kz:g}", spread, f"{m.rho:g}", f"{m.cp:g}", m.note))

    def _add_material(self):
        values = {name: var.get().strip() for name, var in self.new_material.items()}
        if not values["name"]:
            raise ValueError("Give the material a name.")
        material = Material(values["name"], float(values["k"]), float(values["density"]), float(values["cp"]))
        material.validate()
        self.materials[material.name] = material
        self._fill_materials()
        self.status.set(f"Added {material.name}. Choose it in step 1 and press Build.")

    # -- 3. analyse -------------------------------------------------------------
    def _analyse_tab(self):
        page = ttk.Frame(self.tabs, padding=12)
        self.tabs.add(page, text="3. Analyse")
        settings = ttk.LabelFrame(page, text="Settings", padding=8)
        settings.pack(fill="x")
        self.ambient = tk.StringVar(value="25")
        self.velocity = tk.StringVar(value="0, 1, 2")
        self.airspeed = tk.StringVar(value="0")
        self.cell = tk.StringVar(value="auto")
        self.board_kind = tk.StringVar(value="2s2p (four layer)")
        rows = (("Ambient temperature (C)", self.ambient), ("Air speeds for theta-JA (m/s)", self.velocity),
                ("Air speed for temperature map (m/s)", self.airspeed), ("Finest cell (mm), or auto", self.cell))
        for index, (text, var) in enumerate(rows):
            ttk.Label(settings, text=text).grid(row=index, column=0, sticky="w")
            ttk.Entry(settings, textvariable=var, width=20).grid(row=index, column=1, sticky="w", padx=6, pady=2)
        ttk.Label(settings, text="Test board").grid(row=4, column=0, sticky="w")
        ttk.Combobox(settings, textvariable=self.board_kind, state="readonly", width=20,
                     values=("2s2p (four layer)", "1s0p (single layer)")).grid(row=4, column=1, sticky="w", padx=6)

        choices = (
            ("Temperature map", "The package on its test board: see where the heat goes.", self.run_map),
            ("JEDEC metrics", "theta-JA, theta-JB, theta-JC, psi-JT, psi-JB.", self.run_metrics),
            ("Transient Zth", "How fast the junction heats up after power-on.", self.run_zth),
        )
        for title, text, action in choices:
            box = ttk.Frame(page, padding=(0, 10))
            box.pack(fill="x")
            self.button(box, f"Run {title}", action).pack(side="left", ipadx=8, ipady=4)
            ttk.Label(box, text=text).pack(side="left", padx=10)
        self.progress = ttk.Progressbar(page, mode="indeterminate")
        self.progress.pack(fill="x", pady=10)
        self.airflow = AirflowPanel(page, self, _plot_area)
        self.airflow.pack(fill="both", expand=True)

    def _settings(self):
        if self.package is None:
            raise ValueError("Build a package in step 1 first.")
        if self.package.power <= 0:
            raise ValueError("The dies have no power. Set a power in step 1.")
        cell = None if self.cell.get().strip().lower() in ("", "auto") else float(self.cell.get())
        copper = jedec.JEDEC_1S0P if self.board_kind.get().startswith("1s0p") else jedec.JEDEC_2S2P
        return cell, jedec.TestBoard(copper=copper), float(self.ambient.get())

    def run_map(self):
        cell, board, ambient = self._settings()
        package, speed = self.package, float(self.airspeed.get())

        def work():
            return jedec.theta_ja(package, speed, board=board, ambient_c=ambient, cell=cell)

        def done(metrics):
            self.project = metrics["theta_ja"].project
            self.focus_box = self._package_box(self.project, package)
            self.zoom.set(True)
            tj = metrics["theta_ja"].junction_c
            result = self.project.result
            self._report(f"Temperature map: {package.kind}, {package.power:g} W\n"
                         f"Ambient {ambient:g} C, air speed {speed:g} m/s\n\n"
                         f"JUNCTION TEMPERATURE  {tj:.1f} C\n\n{part_table(result)}\n\n"
                         f"Energy balance error {result.balance_w:.1g} W, "
                         f"{'converged' if result.converged else 'NOT CONVERGED'}")
            self._show_slice("y")
            self.show_result_3d()

        self.in_background("Solving the temperature map...", work, done)

    def _package_box(self, project, package):
        """The region around the package, used to zoom temperature maps."""
        parts = [o for o in project.objects if o.name.startswith(f"{package.name}.")]
        low = np.min([o.origin for o in parts], axis=0)
        high = np.max([np.add(o.origin, o.size) for o in parts], axis=0)
        margin = 0.35 * max(high[0] - low[0], high[1] - low[1])
        board_bottom = project.objects[0].origin[2]
        return ((low[0] - margin, low[1] - margin, board_bottom),
                (high[0] + margin, high[1] + margin, high[2] + 0.1 * (high[2] - board_bottom)))

    def run_metrics(self):
        cell, board, _ambient = self._settings()
        package = self.package
        speeds = tuple(float(v) for v in self.velocity.get().replace(";", ",").split(",") if v.strip())
        if not speeds:
            raise ValueError("Give at least one air speed.")

        def done(values):
            self.metrics = values
            side = "theta_jc (" + package.case_side + ")"
            values = {side if name == "theta_jc" else name: value for name, value in values.items()}
            self.metrics = values
            table = "\n".join(f"  {name:<24}{value:10.2f} K/W" for name, value in values.items())
            self._report(f"{package.kind} {package.width:g} x {package.depth:g} mm, {package.power:g} W, "
                         f"{self.board_kind.get()}\n\n{table}\n\n"
                         "theta-JC uses an ideal cold surface.\n"
                         "Convection uses correlations.\n"
                         "These are design estimates, not measurements.")

        self.in_background("Running JEDEC cases (several solves)...",
                           lambda: jedec.characterise(package, velocities=speeds, cell=cell, board=board), done)

    def run_zth(self):
        cell, _board, _ambient = self._settings()
        package = self.package

        def done(data):
            self.zth_data = data
            times, z = data
            self._report("Transient junction-to-case impedance\n\n  time (s)      Zth (K/W)\n" + "\n".join(
                f"  {t:10.2e}  {v:10.4f}" for t, v in zip(times[::10], z[::10])))
            self._show_zth()

        self.in_background("Solving the transient response...", lambda: jedec.zth(package, cell=cell), done)

    # -- 4. results -------------------------------------------------------------
    def _results_tab(self):
        page = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(page, text="4. Results")
        left = ttk.Frame(page)
        left.pack(side="left", fill="y")
        self.report = tk.Text(left, width=46, font=("Consolas", 9), wrap="none", bg=theme.PANEL, fg=theme.TEXT,
                              insertbackground=theme.TEXT, relief="flat", padx=10, pady=8)
        self.report.pack(fill="y", expand=True)
        for text, action in (("Save report...", self.save_report), ("Save metrics or Zth (CSV)...", self.save_csv),
                             ("Save plot (PNG)...", self.save_plot), ("Save 3D field (VTK)...", self.save_vtk),
                             ("Save project (JSON)...", self.save_json)):
            self.button(left, text, action).pack(fill="x")
        right = ttk.Frame(page, padding=(8, 0, 0, 0))
        right.pack(side="left", fill="both", expand=True)
        self.result_views = ttk.Notebook(right)
        self.result_views.pack(fill="both", expand=True)

        flat = ttk.Frame(self.result_views)
        self.result_views.add(flat, text="Heat map")
        row = ttk.Frame(flat)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Cut").pack(side="left")
        self.axis = ttk.Combobox(row, state="readonly", width=3, values=("x", "y", "z"))
        self.axis.set("z")
        self.axis.pack(side="left", padx=4)
        self.axis.bind("<<ComboboxSelected>>", lambda _e: self.guarded(lambda: self._show_slice(self.axis.get())))
        self.position = tk.DoubleVar(value=0.5)
        ttk.Scale(row, from_=0.0, to=1.0, variable=self.position, length=180,
                  command=lambda _v: self.guarded(self._move_slice)).pack(side="left", padx=4)
        self.button(row, "Hottest", lambda: self._show_slice(self.axis.get())).pack(side="left", padx=2)
        self.cmap = ttk.Combobox(row, state="readonly", width=16, values=list(COLOURMAPS))
        self.cmap.set("Inferno")
        self.cmap.pack(side="left", padx=6)
        self.cmap.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self._recolour))
        self.quantity = ttk.Combobox(row, state="readonly", width=12, values=list(QUANTITIES))
        self.quantity.set("Temperature")
        self.quantity.pack(side="left", padx=(0, 4))
        self.quantity.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self._redraw_slice))
        self.zoom, self.isotherms, self.arrows = (tk.BooleanVar(value=v) for v in (True, True, False))
        for label, var in (("Zoom", self.zoom), ("Isotherms", self.isotherms), ("Arrows", self.arrows)):
            ttk.Checkbutton(row, text=label, variable=var,
                            command=lambda: self.guarded(self._redraw_slice)).pack(side="left", padx=4)
        self.button(row, "Zth curve", self._show_zth).pack(side="left", padx=4)
        self.readout = ttk.Label(flat, text="Move the pointer over the map to read values",
                                 foreground=theme.ACCENT)
        self.readout.pack(anchor="e")
        self.result_figure, self.result_canvas = _plot_area(flat, toolbar=True)
        self.result_canvas.mpl_connect("motion_notify_event", self._hover)
        self.probe = None
        self.slice_at = None

        solid = ttk.Frame(self.result_views)
        self.result_views.add(solid, text="3D temperature")
        row = ttk.Frame(solid)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Cut away").pack(side="left")
        self.result_cut = tk.DoubleVar(value=1.0)
        scale = ttk.Scale(row, from_=0.05, to=1.0, variable=self.result_cut, length=240)
        scale.pack(side="left", padx=4)
        scale.bind("<ButtonRelease-1>", lambda _e: self.guarded(lambda: self.show_result_3d(keep=True)))
        self.hide_board, self.hide_mold = tk.BooleanVar(value=False), tk.BooleanVar(value=False)
        self.streamlines = tk.BooleanVar(value=True)
        self.show_cells = tk.BooleanVar(value=False)
        for label, var in (("Hide board", self.hide_board), ("Hide mold / lid", self.hide_mold),
                           ("Show mesh", self.show_cells), ("Streamlines", self.streamlines)):
            ttk.Checkbutton(row, text=label, variable=var,
                            command=lambda: self.guarded(lambda: self.show_result_3d(keep=True))).pack(
                                side="left", padx=6)
        self.button(row, "Save 3D picture...", self.save_picture).pack(side="right")
        ttk.Label(row, text="drag, right-drag, wheel", foreground=theme.MUTED).pack(
            side="right", padx=8)
        self.result_view = Viewer3D(solid)
        self.result_view.pack(fill="both", expand=True)
        self.result_views.bind("<<NotebookTabChanged>>",
                               lambda _e: self.after(60, lambda: self.guarded(self.show_result_3d)))

    part_table = staticmethod(part_table)

    def show_result_3d(self, keep=False):
        project = self.project
        if project is None or project.result is None or self.result_views.index("current") != 1:
            return
        mesh = project.mesh
        edges = [mesh.x_edges / MM, mesh.y_edges / MM, mesh.z_edges / MM]
        ids = mesh.object_id
        names = [s.name for s in mesh.sources]
        hide = []
        if self.hide_board.get():
            hide += ["board", "vias"]
        if self.hide_mold.get():
            hide += ["mold", ".lid", "encapsulant", "foot_", "glue_"]
        temperature = project.result.temperature - 273.15
        velocity = getattr(project.result, "velocity", None) if self.streamlines.get() else None
        if self.zoom.get() and self.focus_box:
            keep_cells = [np.where((0.5 * (e[1:] + e[:-1]) >= self.focus_box[0][a] / MM)
                                   & (0.5 * (e[1:] + e[:-1]) <= self.focus_box[1][a] / MM))[0]
                          for a, e in enumerate(edges)]
            edges = [e[k[0]: k[-1] + 2] for e, k in zip(edges, keep_cells)]
            ids, temperature = (v[np.ix_(*keep_cells)] for v in (ids, temperature))
            if velocity is not None:
                velocity = velocity[np.ix_(range(3), *keep_cells)]
        self.result_view.show(dict(edges_mm=edges, ids=ids, names=names, temperature=temperature,
                                   cmap=COLOURMAPS[self.cmap.get()], cut=float(self.result_cut.get()),
                                   hide=tuple(hide), show_edges=self.show_cells.get(), velocity=velocity),
                              keep_view=keep)

    def save_picture(self):
        path = self._ask_save(".png", "PNG")
        if path:
            self.result_view.save_image(path)

    def _report(self, text):
        self.report.delete("1.0", "end")
        self.report.insert("1.0", text)
        self.tabs.select(3)
        self.status.set("Done.")

    def _show_slice(self, axis, position=None):
        if self.project is None or self.project.result is None:
            return
        if getattr(self.project.result, "velocity", None) is None:
            self.quantity.set("Temperature")  # only CFD results have air speed and pressure
        self.axis.set(axis)
        self.slice_at = position
        window = self.focus_box if self.zoom.get() else None
        self.probe = draw_slice(self.project, axis, position, figure=self.result_figure, window=window,
                                cmap=COLOURMAPS[self.cmap.get()], isotherms=12 if self.isotherms.get() else 0,
                                arrows=self.arrows.get(), quantity=self.quantity.get())
        self.result_canvas.draw()

    def _redraw_slice(self):
        self._show_slice(self.axis.get(), self.slice_at)

    def _recolour(self):
        self._redraw_slice()
        self.show_result_3d(keep=True)

    def _hover(self, event):
        value = self.probe(event.xdata, event.ydata) if self.probe and event.xdata is not None else None
        self.readout.configure(text="" if value is None else
                               f"{event.xdata:.2f}, {event.ydata:.2f} mm    "
                               f"{value:.3g} {QUANTITIES[self.quantity.get()]}" if self.quantity.get() != "Temperature"
                               else f"{event.xdata:.2f}, {event.ydata:.2f} mm    {value:.2f} °C")

    def _move_slice(self):
        if self.project is None:
            return
        index = "xyz".index(self.axis.get())
        low, high = 0.0, self.project.size[index]
        if self.zoom.get() and self.focus_box:
            low, high = self.focus_box[0][index], self.focus_box[1][index]
        self._show_slice(self.axis.get(), low + self.position.get() * (high - low))

    def _show_zth(self):
        if self.zth_data is None:
            raise ValueError("Run Transient Zth in step 3 first.")
        times, z = self.zth_data
        self.probe = None
        self.result_views.select(0)
        self.result_figure.clear()
        ax = self.result_figure.add_subplot()
        ax.semilogx(times, z, color="#257de0", linewidth=2)
        ax.set_title("Junction-to-case transient impedance")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Zth (K/W)")
        ax.grid(True, which="both", alpha=0.5)
        self.result_canvas.draw()

    def _ask_save(self, extension, label):
        return filedialog.asksaveasfilename(defaultextension=extension, filetypes=[(label, f"*{extension}")])

    def save_report(self):
        path = self._ask_save(".txt", "Text")
        if path:
            Path(path).write_text(self.report.get("1.0", "end"), encoding="utf-8")

    def save_csv(self):
        if not self.metrics and self.zth_data is None:
            raise ValueError("Run JEDEC metrics or Zth first.")
        path = self._ask_save(".csv", "CSV")
        if path:
            with open(path, "w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if self.metrics:
                    writer.writerow(["metric", "K/W"])
                    writer.writerows(self.metrics.items())
                if self.zth_data is not None:
                    writer.writerow(["time_s", "zth_K_per_W"])
                    writer.writerows(zip(*self.zth_data))

    def save_plot(self):
        path = self._ask_save(".png", "PNG")
        if path:
            save_figure(self.result_figure, path)

    def save_vtk(self):
        if self.project is None:
            raise ValueError("Run a temperature map or solve a model first.")
        path = self._ask_save(".vtk", "VTK")
        if path:
            self.project.write_vtk(path)

    def save_json(self):
        if self.project is None:
            raise ValueError("Run a temperature map or solve a model first.")
        path = self._ask_save(".json", "Project")
        if path:
            save_project(self.project, path)

    # -- CAD and board import ----------------------------------------------------
    def _import_tab(self):
        page = ttk.Frame(self.tabs, padding=6)
        self.tabs.add(page, text="CAD / board import")
        row = ttk.Frame(page)
        row.pack(fill="x")
        self.button(row, "Open 3D model...", self.open_model).pack(side="left")
        self.button(row, "Open board (IDF)...", self.open_idf).pack(side="left", padx=4)
        self.button(row, "Open board (KiCad)...", self.open_kicad).pack(side="left", padx=(0, 4))
        self.button(row, "Open project (JSON)...", self.open_json).pack(side="left")
        ttk.Label(row, text="Model units").pack(side="left", padx=(16, 2))
        self.units = ttk.Combobox(row, state="readonly", width=6, values=("auto", "mm", "cm", "m", "inch"))
        self.units.set("auto")
        self.units.pack(side="left")
        ttk.Label(page, text="STEP, IGES, BREP, STL, OBJ, PLY, OFF, glTF/GLB, 3MF. "
                             "SolidWorks and other native files: export as STEP first.").pack(anchor="w", pady=4)
        frame, self.body_tree = _scroll_tree(page, ("part", "size mm", "material", "power W"),
                                             (200, 220, 200, 80), show="headings", height=12)
        frame.pack(fill="both", expand=True)
        edit = ttk.Frame(page)
        edit.pack(fill="x", pady=4)
        ttk.Label(edit, text="For selected parts:  material").pack(side="left")
        self.body_material = ttk.Combobox(edit, width=24, values=sorted(self.materials))
        self.body_material.pack(side="left", padx=4)
        ttk.Label(edit, text="power (W)").pack(side="left")
        self.body_power = tk.StringVar()
        ttk.Entry(edit, textvariable=self.body_power, width=8).pack(side="left", padx=4)
        self.button(edit, "Apply", self.apply_body).pack(side="left")
        row = ttk.Frame(page)
        row.pack(fill="x")
        ttk.Label(row, text="Cooling").pack(side="left")
        self.cooling = ttk.Combobox(row, state="readonly", width=32,
                                    values=("Still air", "Bottom face held at ambient"))
        self.cooling.set("Still air")
        self.cooling.pack(side="left", padx=4)
        self.button(row, "Solve model", self.solve_model).pack(side="left")

    def open_model(self):
        from thermalsim import cad

        path = filedialog.askopenfilename(filetypes=[
            ("3D models", " ".join(f"*{s}" for s in cad.BREP_FORMATS + cad.MESH_FORMATS)), ("All files", "*.*")])
        if not path:
            return
        units = None if self.units.get() == "auto" else self.units.get()
        self.bodies = [{"body": b, "material": "aluminum_6061", "power": 0.0} for b in cad.load(path, units)]
        self.project = None
        self._fill_bodies()

    def _fill_bodies(self):
        self.body_tree.delete(*self.body_tree.get_children())
        for index, item in enumerate(self.bodies):
            low, high = item["body"].bounds()
            size = " x ".join(f"{v:.3g}" for v in high - low)
            self.body_tree.insert("", "end", str(index), values=(
                item["body"].name, size, item["material"], f"{item['power']:g}"))

    def apply_body(self):
        chosen = self.body_tree.selection()
        if not chosen:
            raise ValueError("Select one or more parts first.")
        for key in chosen:
            if self.bodies:
                if self.body_material.get():
                    self.bodies[int(key)]["material"] = self.body_material.get()
                if self.body_power.get().strip():
                    self.bodies[int(key)]["power"] = float(self.body_power.get())
            else:
                obj = self.project.objects[int(key)]
                if self.body_material.get():
                    obj.material = self.body_material.get()
                if self.body_power.get().strip():
                    obj.power = float(self.body_power.get())
        if self.bodies:
            self._fill_bodies()
        else:
            self._fill_objects()
        self.body_tree.selection_set(chosen)

    def _fill_objects(self):
        self.body_tree.delete(*self.body_tree.get_children())
        for index, obj in enumerate(self.project.objects):
            size = " x ".join(f"{v / MM:.3g}" for v in obj.size)
            self.body_tree.insert("", "end", str(index), values=(obj.name, size, obj.material, f"{obj.power:g}"))

    def open_idf(self):
        from thermalsim.idf import import_idf

        board = filedialog.askopenfilename(title="Board file", filetypes=[("IDF board", "*.emn *.brd")])
        if not board:
            return
        library = filedialog.askopenfilename(title="Library file", filetypes=[("IDF library", "*.emp *.pro")])
        if not library:
            return
        self.project, report = import_idf(board, library, ambient_c=float(self.ambient.get()))
        self.focus_box = None
        self.bodies = []
        self._fill_objects()
        self.status.set(f"Imported {len(report.imported)} parts, skipped {len(report.skipped)}. "
                        "Set component powers, then Solve model.")

    def open_kicad(self):
        from thermalsim.kicad import import_kicad

        path = filedialog.askopenfilename(title="Board file", filetypes=[("KiCad board", "*.kicad_pcb")])
        if not path:
            return
        self.project, report = import_kicad(path, ambient_c=float(self.ambient.get()))
        self.focus_box = None
        self.bodies = []
        self._fill_objects()
        self.status.set(f"Imported {len(report.imported)} parts, skipped {len(report.skipped)}. "
                        "Set component powers, then Solve model.")
        if report.notes:
            messagebox.showinfo("Board import", "\n".join(report.notes))

    def open_json(self):
        path = filedialog.askopenfilename(filetypes=[("Project", "*.json")])
        if path:
            self.project, self.bodies, self.focus_box = load_project(path), [], None
            self._fill_objects()

    def _project_from_bodies(self) -> Project:
        bounds = [item["body"].bounds() for item in self.bodies]
        low = np.min([b[0] for b in bounds], axis=0)
        high = np.max([b[1] for b in bounds], axis=0)
        span = high - low
        margin = 0.25 * span.max()
        bottom = 0.0 if self.cooling.get().startswith("Bottom") else margin
        offset = np.array([margin, margin, bottom]) - low
        size = (span + [2 * margin, 2 * margin, bottom + margin]) * MM
        project = Project(tuple(size), ambient_c=float(self.ambient.get()),
                          max_cell=max(span.max() / 60, 0.05) * MM, name="imported")
        project.materials.update(self.materials)
        for index, item in enumerate(self.bodies):
            body = item["body"].translate(*offset)
            project.add(body.to_solid(f"{item['body'].name}_{index + 1}", item["material"],
                                      power=item["power"], priority=30 + index))
        return project

    def solve_model(self):
        if self.bodies:
            project = self._project_from_bodies()
        elif self.project is not None:
            project = self.project
        else:
            raise ValueError("Open a model, board or project first.")
        if not any(o.power > 0 for o in project.objects):
            raise ValueError("Give at least one part some power.")
        held = self.cooling.get().startswith("Bottom")
        options = dict(dirichlet_sides={"-z": project.ambient_c}) if held else {}

        def done(_result):
            self.project, self.focus_box = project, None
            self._report(project.result.summary())
            self._show_slice("z")
            self.show_result_3d()

        self.in_background("Solving the model...", lambda: project.solve(**options), done)


def main() -> None:
    try:
        App().mainloop()
    finally:
        compute.close_pool()


if __name__ == "__main__":
    main()
