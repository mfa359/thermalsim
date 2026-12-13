"""ThermalSim desktop app. Run with:  python -m thermalsim.gui

Work left to right: 1 Package, 2 Materials, 3 Analyse, 4 Results.
"""

from __future__ import annotations

import csv
import inspect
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

from thermalsim import catalog, compute, jedec, matlib
from thermalsim.materials import Material
from thermalsim.packages import MM, Die, power_map_csv
from thermalsim.plots import plot_slice, save_figure
from thermalsim.project import Project
from thermalsim.projectio import load_project, save_project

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
        NavigationToolbar2Tk(canvas, parent, pack_toolbar=False).pack(side="bottom", fill="x")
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
    plan.add_patch(Rectangle((0, 0), package.width, package.depth, fill=False, edgecolor="#666666"))
    for die, names in package.active.items():
        boxes = [s for s in package.solids if s.name in names]
        x0 = min(s.origin[0] for s in boxes) / MM
        y0 = min(s.origin[1] for s in boxes) / MM
        x1 = max(s.origin[0] + s.size[0] for s in boxes) / MM
        y1 = max(s.origin[1] + s.size[1] for s in boxes) / MM
        watts = sum(s.power for s in boxes)
        plan.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="#191919"))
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
        self.title("ThermalSim - chip package thermal simulation")
        self.geometry("1180x780")
        self.materials = matlib.library()
        self.package = None
        self.dies: list[Die] = []
        self.die_key = None
        self.fields: dict[str, tk.StringVar] = {}
        self.metrics: dict[str, float] = {}
        self.zth_data = None
        self.project: Project | None = None
        self.focus_box = None
        self.bodies = []
        self.status = tk.StringVar(value="Step 1: choose a package on the left, then press Build.")
        self.tabs = ttk.Notebook(self)
        self.tabs.pack(fill="both", expand=True, padx=6, pady=6)
        footer = ttk.Frame(self)
        footer.pack(fill="x", side="bottom", padx=6, pady=(0, 4), before=self.tabs)
        ttk.Label(footer, text="Computer resources").pack(side="left")
        self.resources = ttk.Combobox(footer, state="readonly", width=6, values=RESOURCES)
        self.resources.set("75%")
        self.resources.pack(side="left", padx=4)
        self.resources.bind("<<ComboboxSelected>>", lambda _e: self.guarded(self.set_resources))
        self.resource_text = ttk.Label(footer, width=34)
        self.resource_text.pack(side="left")
        ttk.Label(footer, textvariable=self.status, anchor="w", relief="sunken").pack(
            side="left", fill="x", expand=True)
        self.set_resources()
        self._package_tab()
        self._materials_tab()
        self._analyse_tab()
        self._results_tab()
        self._import_tab()
        self.library.selection_set("FCBGA")

    def set_resources(self):
        if getattr(self, "busy", False):
            raise ValueError("Wait for the running simulation before changing resources.")
        count, cases = compute.set_resources(int(self.resources.get().rstrip("%")))
        self.resource_text.configure(text=f"{count} of {compute.TOTAL} threads, {cases} cases at once")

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
        canvas = tk.Canvas(holder, width=330, highlightthickness=0)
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
        self.package_figure, self.package_canvas = _plot_area(right)
        row = ttk.Frame(right)
        row.pack(fill="x")
        self.button(row, "Export 3D CAD (STEP)...", self.export_step).pack(side="left")
        self.button(row, "Next: analyse >", lambda: self.tabs.select(2)).pack(side="right")

    def _entry(self):
        chosen = self.library.selection()
        if not chosen or chosen[0] not in catalog.CATALOG:
            return None
        return catalog.CATALOG[chosen[0]]

    def _select_package(self):
        entry = self._entry()
        if entry is None:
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
        p = self.package
        self.status.set(f"Built {p.kind} {p.width:g} x {p.depth:g} x {p.height:.2f} mm, {p.power:g} W, "
                        f"{len(p.solids)} parts. Next: step 3, Analyse.")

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
        self.report = tk.Text(left, width=62, font=("Consolas", 9), wrap="none")
        self.report.pack(fill="y", expand=True)
        for text, action in (("Save report...", self.save_report), ("Save metrics or Zth (CSV)...", self.save_csv),
                             ("Save plot (PNG)...", self.save_plot), ("Save 3D field (VTK)...", self.save_vtk),
                             ("Save project (JSON)...", self.save_json)):
            self.button(left, text, action).pack(fill="x")
        right = ttk.Frame(page)
        right.pack(side="left", fill="both", expand=True)
        row = ttk.Frame(right)
        row.pack(fill="x")
        ttk.Label(row, text="Cut plane normal to").pack(side="left")
        self.axis = ttk.Combobox(row, state="readonly", width=3, values=("x", "y", "z"))
        self.axis.set("z")
        self.axis.pack(side="left", padx=4)
        self.axis.bind("<<ComboboxSelected>>", lambda _e: self.guarded(lambda: self._show_slice(self.axis.get())))
        self.position = tk.DoubleVar(value=0.5)
        ttk.Scale(row, from_=0.0, to=1.0, variable=self.position,
                  command=lambda _v: self.guarded(self._move_slice)).pack(side="left", fill="x", expand=True)
        self.button(row, "Hottest plane", lambda: self._show_slice(self.axis.get())).pack(side="left", padx=4)
        self.button(row, "Zth curve", self._show_zth).pack(side="left")
        self.zoom = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="Zoom to package", variable=self.zoom,
                        command=lambda: self.guarded(lambda: self._show_slice(self.axis.get()))).pack(side="left", padx=4)
        self.result_figure, self.result_canvas = _plot_area(right, toolbar=True)

    def _report(self, text):
        self.report.delete("1.0", "end")
        self.report.insert("1.0", text)
        self.tabs.select(3)
        self.status.set("Done.")

    def _show_slice(self, axis, position=None):
        if self.project is None or self.project.result is None:
            return
        self.axis.set(axis)
        window = self.focus_box if self.zoom.get() else None
        plot_slice(self.project, axis, position, figure=self.result_figure, window=window)
        self.result_canvas.draw()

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
        self.result_figure.clear()
        ax = self.result_figure.add_subplot()
        ax.semilogx(times, z, color="#257de0", linewidth=2)
        ax.set_title("Junction-to-case transient impedance")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Zth (K/W)")
        ax.grid(color="#e7e7e7")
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

        self.in_background("Solving the model...", lambda: project.solve(**options), done)


def main() -> None:
    try:
        App().mainloop()
    finally:
        compute.close_pool()


if __name__ == "__main__":
    main()
