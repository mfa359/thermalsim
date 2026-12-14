"""The airflow (CFD) panel on the Analyse tab."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

from thermalsim import jedec, theme
from thermalsim.airflow import FanCurve
from thermalsim.cfd import FlowResult
from thermalsim.objects import Fan, Opening

MM = 1e-3
PACKAGE, MODEL = "Package on test board", "Imported or opened model"
NATURAL, FORCED, SEALED = "Natural convection (open room)", "Forced air along +x", "Sealed box"
VENTED, FANNED = "Box with two vents", "Box with fan and vent"
_ADDED = ("cfd_vent_in", "cfd_vent_out", "cfd_fan")

NOTE = ("Wall functions apply only to k-epsilon. Check\n"
        "the mesh by refining the air and package cells.\n"
        "Compare with measurements before relying on\n"
        "these estimates.")


def auto_air(project) -> tuple[float, float]:
    """(around and below, above) in metres, from the size of the model."""
    low = np.min([o.origin for o in project.objects], axis=0)
    high = np.max([np.add(o.origin, o.size) for o in project.objects], axis=0)
    length = float(max(high[0] - low[0], high[1] - low[1]))
    return min(max(0.2 * length, 0.01), 0.04), min(max(0.5 * length, 0.02), 0.08)


def add_vents(project, cell: float, percent: float, curve: FanCurve | None = None) -> None:
    """Cut a centred vent in the -x and +x walls, with a fan in the -x one if a curve is given."""
    if not 0 < percent <= 100:
        raise ValueError("Vent area must be above 0 and at most 100 %")
    project.objects = [o for o in project.objects if o.name not in _ADDED]
    project.fans = [f for f in project.fans if f.name not in _ADDED]
    length, width, height = project.size
    share = (percent / 100) ** 0.5
    size = (cell, share * width, share * height)
    y, z = 0.5 * (width - size[1]), 0.5 * (height - size[2])
    project.add(Opening("cfd_vent_in", (0.0, y, z), size))
    project.add(Opening("cfd_vent_out", (length - cell, y, z), size))
    if curve is not None:
        project.add(Fan("cfd_fan", curve, axis="+x", origin=(0.0, y, z), size=(1e-7, size[1], size[2])))


def auto_cell(project) -> float:
    return min(max(max(project.size) / 20, 0.002), 0.01)


class AirflowPanel(ttk.LabelFrame):
    def __init__(self, master, app, plot_area) -> None:
        super().__init__(master, text="Airflow (CFD)", padding=8)
        self.app = app
        self.halt = threading.Event()
        self.history: list = []
        self.running = False

        left = ttk.Frame(self)
        left.pack(side="left", fill="y")
        self.source = tk.StringVar(value=PACKAGE)
        self.cooling = tk.StringVar(value=NATURAL)
        self.speed = tk.StringVar(value="1.0")
        self.air = tk.StringVar(value="auto")
        self.cell = tk.StringVar(value="auto")
        self.turbulence = tk.StringVar(value="Mixing length")
        self.radiation = tk.BooleanVar(value=True)
        self.iterations = tk.StringVar(value="600")
        self.accuracy = tk.StringVar(value="Standard")
        self.vent = tk.StringVar(value="25")
        self.fan_pressure = tk.StringVar(value="20")
        self.fan_flow = tk.StringVar(value="2")
        self.duration = tk.StringVar(value="0")
        self.time_step = tk.StringVar(value="5")
        rows = (("Model", self.source, (PACKAGE, MODEL)),
                ("Cooling", self.cooling, (NATURAL, FORCED, SEALED, VENTED, FANNED)),
                ("Air speed (m/s), forced only", self.speed, None), ("Vent area (% of wall)", self.vent, None),
                ("Fan max pressure (Pa)", self.fan_pressure, None), ("Fan max flow (litre/s)", self.fan_flow, None),
                ("Air added round model (mm)", self.air, None), ("Largest air cell (mm)", self.cell, None),
                ("Turbulence", self.turbulence, ("Mixing length", "k-epsilon", "Laminar")),
                ("Accuracy", self.accuracy, ("Standard", "Second order")),
                ("Duration (s), 0 = steady", self.duration, None), ("Time step (s)", self.time_step, None),
                ("Most iterations (steady)", self.iterations, None))
        for index, (text, var, values) in enumerate(rows):
            row, column = index % 7, 2 * (index // 7)
            ttk.Label(left, text=text).grid(row=row, column=column, sticky="w", padx=(0 if column == 0 else 10, 0))
            if values:
                widget = ttk.Combobox(left, textvariable=var, values=values, state="readonly", width=22)
            else:
                widget = ttk.Entry(left, textvariable=var, width=12)
            widget.grid(row=row, column=column + 1, sticky="w", padx=6, pady=1)
        ttk.Checkbutton(left, text="Surface radiation", variable=self.radiation).grid(
            row=6, column=3, sticky="w", padx=6)
        buttons = ttk.Frame(left)
        buttons.grid(row=7, column=0, columnspan=2, sticky="w", pady=(6, 0))
        app.button(buttons, "Run airflow", self.run).pack(side="left", ipadx=8, ipady=3)
        app.button(buttons, "Stop", self.stop).pack(side="left", padx=6, ipady=3)
        self.state_text = ttk.Label(left, text="", foreground=theme.ACCENT)
        self.state_text.grid(row=8, column=0, columnspan=2, sticky="w")

        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True, padx=(12, 0))
        self.figure, self.canvas = plot_area(right)

    # -- setting up ----------------------------------------------------------
    def _number(self, var, name: str, *, auto: bool = False) -> float | None:
        text = var.get().strip().lower()
        if auto and text in ("", "auto"):
            return None
        value = float(text)
        if value <= 0:
            raise ValueError(f"{name} must be positive")
        return value

    def _build(self):
        """The cabinet to solve, the box to zoom on, and the model before air was added."""
        app = self.app
        box = None
        if self.source.get() == PACKAGE:
            requested, board, ambient = app._settings()
            package = app.package
            cell = requested if requested is not None else max(min(package.width, package.depth) / 10, 0.5)
            if not np.isfinite(cell) or cell <= 0:
                raise ValueError("Choose a positive package cell size.")
            base = jedec.board_model(package, board, ambient_c=ambient, cell=cell)
        else:
            if app.bodies:
                base = app._project_from_bodies()
            elif app.project is not None:
                previous = app.project
                base = getattr(previous, "air_base", None)
                if base is None:
                    if isinstance(previous.result, FlowResult):
                        return previous.with_air(0.0, 0.0, 0.0), None, None  # reopened file: the air is already there
                    base = previous
            else:
                raise ValueError("Open a model, board or project first.")
            if not any(o.power > 0 for o in base.objects):
                raise ValueError("Give at least one part some power.")
        given = self._number(self.air, "Added air", auto=True)
        around, above = auto_air(base) if given is None else (given * MM, given * MM)
        project = base.with_air(around, around, above)
        if self.source.get() == PACKAGE:
            box = app._package_box(project, app.package)
        return project, box, base

    def run(self):
        app = self.app
        if getattr(app, "busy", False):
            raise ValueError("Wait for the running simulation to finish.")
        project, box, base = self._build()
        package = app.package if self.source.get() == PACKAGE else None
        cell = self._number(self.cell, "Air cell", auto=True)
        cooling = self.cooling.get()
        cell = auto_cell(project) if cell is None else cell * MM
        options = dict(
            max_cell=cell,
            turbulence={"Laminar": "laminar", "k-epsilon": "k-epsilon"}.get(self.turbulence.get(), "zero-equation"),
            scheme="second" if self.accuracy.get() == "Second order" else "hybrid",
            radiation=self.radiation.get(),
            max_iter=int(self._number(self.iterations, "Most iterations")),
        )
        duration = float(self.duration.get() or 0)
        if duration > 0:
            options.update(t_end=duration, dt=min(self._number(self.time_step, "Time step"), duration))
        project.objects = [o for o in project.objects if o.name not in _ADDED]
        project.fans = [f for f in project.fans if f.name not in _ADDED]
        if cooling in (VENTED, FANNED):
            curve = None
            if cooling == FANNED:
                curve = FanCurve(p0=self._number(self.fan_pressure, "Fan pressure"),
                                 qmax=self._number(self.fan_flow, "Fan flow") * 1e-3)
            add_vents(project, cell, self._number(self.vent, "Vent area"), curve)
            options.update(sides={}, outside_h=10.0)
        elif cooling == FORCED:
            speed = self._number(self.speed, "Air speed")
            options["sides"] = {"-x": ("inlet", speed), "+x": "open", "-y": "symmetry", "+y": "symmetry",
                                "-z": "symmetry", "+z": "symmetry"}
        elif cooling == SEALED:
            options.update(sides={}, outside_h=10.0)
        self.halt.clear()
        self.history = []
        self.running = True

        def progress(iteration, continuity, change):
            if iteration == 1:  # the solver starts again when it has to add damping
                self.history.clear()
            self.history.append((iteration, continuity, change))

        def work():
            try:
                return project.solve_flow(progress=progress, stop=self.halt.is_set, **options)
            finally:
                self.running = False

        def done(result):
            project.air_base = base
            app.project, app.focus_box = project, box
            app.zoom.set(False)
            stopped = "Stopped before it converged.\n" if self.halt.is_set() else ""
            table = result.summary()
            if package is not None:  # lead with the junction and group the leads and joints
                head = table.split("\n\n")[0]
                junction = jedec._junction_c(project, package)[0]
                table = f"{head}\n\nJUNCTION TEMPERATURE  {junction:.1f} C\n\n{app.part_table(result)}"
            if result.times is not None:
                hot = max(result.object_mean_history, key=lambda n: result.object_mean_history[n][-1])
                trace = result.object_mean_history[hot]
                pick = np.unique(np.linspace(0, len(trace) - 1, 15).astype(int))
                table += f"\n\nTransient, mean of {hot}\n  time (s)     C\n" + "\n".join(
                    f"{result.times[i]:10.4g} {trace[i] - 273.15:7.2f}" for i in pick)
            if result.fan_flow_m3s is not None:
                table += f"\n\nFan: {result.fan_flow_m3s * 1e3:.3g} litre/s at {result.fan_pressure_pa:.3g} Pa"
            app._report(f"{cooling}\n{stopped}{table}\n\n{NOTE}")
            self.state_text.configure(text=("Converged" if result.converged else "NOT converged")
                                      + f" after {result.iterations} iterations")
            app.arrows.set(True)
            app._show_slice("y")
            app.show_result_3d()

        app.in_background("Solving airflow and temperature...", work, done)
        self._watch()

    def stop(self):
        self.halt.set()

    # -- live residuals -------------------------------------------------------
    def _watch(self):
        history = list(self.history)
        if history:
            if self.running:  # leave the final verdict in place
                self.state_text.configure(text=f"Iteration {history[-1][0]}")
            self._draw(history)
        if self.running:
            self.after(700, self._watch)

    def _draw(self, history):
        self.figure.clear()
        ax = self.figure.add_subplot()
        step, continuity, change = (np.array(v, dtype=float) for v in zip(*history))
        ax.semilogy(step, np.maximum(continuity, 1e-16), label="mass imbalance", color="#4aa8ff")
        ax.semilogy(step, np.maximum(change, 1e-6), label="temperature change (K)", color="#ffb04a")
        ax.set_xlabel("Iteration")
        ax.set_title("Convergence", loc="left", fontsize=10, fontweight="bold")
        ax.grid(True, which="major", alpha=0.3)
        ax.legend(frameon=False, fontsize=8)
        self.canvas.draw()
