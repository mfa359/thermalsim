"""The airflow (CFD) panel on the Analyse tab."""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import ttk

import numpy as np

from thermalsim import jedec, theme
from thermalsim.cfd import FlowResult

MM = 1e-3
PACKAGE, MODEL = "Package on test board", "Imported or opened model"
NATURAL, FORCED, SEALED = "Natural convection (open room)", "Forced air along +x", "Sealed box"

NOTE = ("CFD uses first-order differencing and no\n"
        "wall functions, and is not validated against\n"
        "measurements. Halve the air cell to check\n"
        "the mesh, and compare with the Temperature\n"
        "map.")


def auto_air(project) -> tuple[float, float]:
    """(around and below, above) in metres, from the size of the model."""
    low = np.min([o.origin for o in project.objects], axis=0)
    high = np.max([np.add(o.origin, o.size) for o in project.objects], axis=0)
    length = float(max(high[0] - low[0], high[1] - low[1]))
    return min(max(0.2 * length, 0.01), 0.04), min(max(0.5 * length, 0.02), 0.08)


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
        rows = (("Model", self.source, (PACKAGE, MODEL)), ("Cooling", self.cooling, (NATURAL, FORCED, SEALED)),
                ("Air speed (m/s), forced only", self.speed, None), ("Air added round the model (mm)", self.air, None),
                ("Largest air cell (mm)", self.cell, None),
                ("Turbulence", self.turbulence, ("Mixing length", "Laminar")),
                ("Most iterations", self.iterations, None))
        for index, (text, var, values) in enumerate(rows):
            ttk.Label(left, text=text).grid(row=index, column=0, sticky="w")
            if values:
                widget = ttk.Combobox(left, textvariable=var, values=values, state="readonly", width=28)
            else:
                widget = ttk.Entry(left, textvariable=var, width=14)
            widget.grid(row=index, column=1, sticky="w", padx=6, pady=1)
        ttk.Checkbutton(left, text="Surface radiation", variable=self.radiation).grid(
            row=len(rows), column=1, sticky="w", padx=6)
        buttons = ttk.Frame(left)
        buttons.grid(row=len(rows) + 1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        app.button(buttons, "Run airflow", self.run).pack(side="left", ipadx=8, ipady=3)
        app.button(buttons, "Stop", self.stop).pack(side="left", padx=6, ipady=3)
        self.state_text = ttk.Label(left, text="", foreground=theme.ACCENT)
        self.state_text.grid(row=len(rows) + 2, column=0, columnspan=2, sticky="w")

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
            _cell, board, ambient = app._settings()
            package = app.package
            cell = max(min(package.width, package.depth) / 10, 0.5)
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
        options = dict(
            max_cell=auto_cell(project) if cell is None else cell * MM,
            turbulence="laminar" if self.turbulence.get() == "Laminar" else "zero-equation",
            radiation=self.radiation.get(),
            max_iter=int(self._number(self.iterations, "Most iterations")),
        )
        if cooling == FORCED:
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
