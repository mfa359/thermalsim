"""The 2D tab: draw a cross-section, set cooling, solve, read the heat map."""

from __future__ import annotations

import tkinter as tk
from tkinter import ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from thermalsim import catalog, model2d, theme
from thermalsim.model2d import Edge, Model2D, Rect
from thermalsim.render import COLOURMAPS, draw_field

_FIELDS = (("name", "Name"), ("x", "Left x (mm)"), ("z", "Bottom z (mm)"), ("width", "Width (mm)"),
           ("height", "Height (mm)"), ("material", "Material"), ("power", "Power (W)"))


class Designer2D(ttk.Frame):
    def __init__(self, master, app) -> None:
        super().__init__(master, padding=6)
        self.app = app
        self.model = Model2D(cell=0.1)
        self.result = None
        self.selected = None
        self.drag = None
        self.view = (0.0, 0.0, 20.0, 10.0)  # x, z, width, height in mm
        self.probe = None

        side = ttk.Frame(self)
        side.pack(side="left", fill="y", padx=(0, 6))
        tools = ttk.Frame(side)
        tools.pack(fill="x")
        app.button(tools, "New", self.clear).pack(side="left")
        app.button(tools, "From package", self.from_package).pack(side="left", padx=4)
        app.button(tools, "Fit view", self.fit).pack(side="left")

        box = ttk.LabelFrame(side, text="Selected rectangle", padding=4)
        box.pack(fill="x", pady=4)
        self.vars = {}
        for row, (name, label) in enumerate(_FIELDS):
            ttk.Label(box, text=label).grid(row=row, column=0, sticky="w")
            var = tk.StringVar()
            if name == "material":
                widget = ttk.Combobox(box, textvariable=var, width=21, values=sorted(app.materials))
                var.set("silicon")
            else:
                widget = ttk.Entry(box, textvariable=var, width=24)
            widget.grid(row=row, column=1, pady=1)
            widget.bind("<Return>", lambda _e: app.guarded(self.apply))
            self.vars[name] = var
        row = ttk.Frame(box)
        row.grid(row=len(_FIELDS), column=0, columnspan=2, sticky="w", pady=(4, 0))
        app.button(row, "Apply", self.apply).pack(side="left")
        app.button(row, "Add", self.add).pack(side="left", padx=4)
        app.button(row, "Delete", self.delete).pack(side="left")

        cooling = ttk.LabelFrame(side, text="Cooling on each side", padding=4)
        cooling.pack(fill="x", pady=4)
        self.edge_vars = {}
        for index, side_name in enumerate(model2d.SIDES):
            ttk.Label(cooling, text=side_name.capitalize()).grid(row=index, column=0, sticky="w")
            kind, value = tk.StringVar(), tk.StringVar()
            ttk.Combobox(cooling, textvariable=kind, state="readonly", width=12,
                         values=("insulated", "convection", "temperature")).grid(row=index, column=1, padx=4, pady=1)
            ttk.Entry(cooling, textvariable=value, width=8).grid(row=index, column=2)
            self.edge_vars[side_name] = (kind, value)
        ttk.Label(cooling, text="convection: h in W/m²K\ntemperature: °C", foreground=theme.MUTED).grid(
            row=4, column=0, columnspan=3, sticky="w")

        settings = ttk.LabelFrame(side, text="Model", padding=4)
        settings.pack(fill="x", pady=4)
        self.depth, self.ambient, self.cell = tk.StringVar(), tk.StringVar(), tk.StringVar()
        for row, (label, var) in enumerate((("Depth into page (mm)", self.depth), ("Ambient (°C)", self.ambient),
                                            ("Cell size (mm)", self.cell))):
            ttk.Label(settings, text=label).grid(row=row, column=0, sticky="w")
            ttk.Entry(settings, textvariable=var, width=10).grid(row=row, column=1, padx=4, pady=1)
        ttk.Button(side, text="Solve 2D", style="Accent.TButton",
                   command=lambda: app.guarded(self.solve)).pack(fill="x", pady=6)
        ttk.Label(side, foreground=theme.MUTED, wraplength=300, justify="left",
                  text="Drag on empty space to draw. Click to select, drag to move, Delete to remove. "
                       "2D ignores spreading into the page, so it runs hotter than 3D.").pack(anchor="w")

        right = ttk.Frame(self)
        right.pack(side="left", fill="both", expand=True)
        self.canvas = tk.Canvas(right, height=300, bg=theme.PANEL, highlightthickness=1,
                                highlightbackground=theme.LINE, cursor="crosshair")
        self.canvas.pack(fill="x")
        row = ttk.Frame(right)
        row.pack(fill="x", pady=4)
        ttk.Label(row, text="Colour map").pack(side="left")
        self.cmap = ttk.Combobox(row, state="readonly", width=18, values=list(COLOURMAPS))
        self.cmap.set("Inferno")
        self.cmap.pack(side="left", padx=4)
        self.arrows = tk.BooleanVar(value=True)
        ttk.Checkbutton(row, text="Heat-flow arrows", variable=self.arrows).pack(side="left", padx=8)
        self.cmap.bind("<<ComboboxSelected>>", lambda _e: app.guarded(self.draw_result))
        self.arrows.trace_add("write", lambda *_: app.guarded(self.draw_result))
        self.readout = ttk.Label(row, text="", foreground=theme.ACCENT)
        self.readout.pack(side="right")
        self.figure = Figure(figsize=(6, 3.5), layout="constrained")
        self.plot = FigureCanvasTkAgg(self.figure, master=right)
        bar = NavigationToolbar2Tk(self.plot, right, pack_toolbar=False)
        theme.darken_toolbar(bar)
        bar.pack(side="bottom", fill="x")
        self.plot.get_tk_widget().pack(fill="both", expand=True)
        self.plot.mpl_connect("motion_notify_event", self._hover)

        self.canvas.bind("<Configure>", lambda _e: self.redraw())
        self.canvas.bind("<ButtonPress-1>", self._press)
        self.canvas.bind("<B1-Motion>", self._motion)
        self.canvas.bind("<ButtonRelease-1>", self._release)
        self.canvas.bind("<Delete>", lambda _e: app.guarded(self.delete))
        self.set_model(self.model)

    # -- model <-> widgets ------------------------------------------------------
    def set_model(self, model: Model2D) -> None:
        self.model, self.result, self.selected, self.probe = model, None, None, None
        self.app.materials.update(model.custom_materials())
        for side_name, (kind, value) in self.edge_vars.items():
            edge = model.edges.get(side_name, Edge())
            kind.set(edge.kind)
            value.set(f"{edge.value:g}")
        self.depth.set(f"{model.depth:g}")
        self.ambient.set(f"{model.ambient_c:g}")
        self.cell.set(f"{model.cell:g}")
        self.figure.clear()
        self.plot.draw()
        self.fit()

    def read_settings(self) -> Model2D:
        self.model.depth = float(self.depth.get())
        self.model.ambient_c = float(self.ambient.get())
        self.model.cell = float(self.cell.get())
        self.model.edges = {name: Edge(kind.get(), float(value.get() or 0))
                            for name, (kind, value) in self.edge_vars.items()}
        return self.model

    def _values(self) -> dict:
        values = {name: var.get().strip() for name, var in self.vars.items()}
        for name in ("x", "z", "width", "height", "power"):
            values[name] = float(values[name] or 0)
        if values["width"] <= 0 or values["height"] <= 0:
            raise ValueError("Width and height must be positive")
        if values["material"] not in self.app.materials:
            raise ValueError(f"Unknown material '{values['material']}'")
        return values

    def _show_selected(self) -> None:
        if self.selected is None:
            return
        rect = self.model.rects[self.selected]
        for name, var in self.vars.items():
            value = getattr(rect, name)
            var.set(value if isinstance(value, str) else f"{value:g}")

    def apply(self) -> None:
        if self.selected is None:
            raise ValueError("Click a rectangle first, or use Add.")
        values = self._values()
        if any(r.name == values["name"] for i, r in enumerate(self.model.rects) if i != self.selected):
            raise ValueError(f"Another rectangle is already called '{values['name']}'")
        self.model.rects[self.selected] = Rect(**values)
        self.redraw()

    def add(self) -> None:
        values = self._values()
        values["name"] = self._unique(values["name"] or "part")
        self.model.rects.append(Rect(**values))
        self.selected = len(self.model.rects) - 1
        self._show_selected()
        self.fit()

    def delete(self) -> None:
        if self.selected is not None:
            del self.model.rects[self.selected]
            self.selected = None
            self.redraw()

    def clear(self) -> None:
        self.set_model(Model2D(cell=0.1))

    def from_package(self) -> None:
        if self.app.package is None:
            raise ValueError("Build a package in step 1 first.")
        self.set_model(model2d.from_package(self.app.package, ambient_c=float(self.app.ambient.get())))

    def _unique(self, base: str) -> str:
        names = {r.name for r in self.model.rects}
        name, index = base, 1
        while name in names:
            index += 1
            name = f"{base}{index}"
        return name

    # -- drawing ----------------------------------------------------------------
    def fit(self) -> None:
        rects = self.model.rects
        if rects:
            x0, z0 = min(r.x for r in rects), min(r.z for r in rects)
            x1, z1 = max(r.x + r.width for r in rects), max(r.z + r.height for r in rects)
            mx, mz = 0.05 * (x1 - x0), 0.15 * (z1 - z0)
            self.view = (x0 - mx, z0 - mz, x1 - x0 + 2 * mx, z1 - z0 + 2 * mz)
        else:
            self.view = (0.0, 0.0, 20.0, 8.0)
        self.redraw()

    def _scale(self):
        x, z, w, h = self.view
        cw, ch = max(self.canvas.winfo_width(), 200), max(self.canvas.winfo_height(), 100)
        return x, z, cw / w, ch / h, ch

    def _to_canvas(self, x, z):
        x0, z0, sx, sz, height = self._scale()
        return (x - x0) * sx, height - (z - z0) * sz

    def _to_model(self, cx, cz):
        x0, z0, sx, sz, height = self._scale()
        return x0 + cx / sx, z0 + (height - cz) / sz

    def redraw(self) -> None:
        canvas = self.canvas
        canvas.delete("all")
        x, z, w, h = self.view
        step = 10.0 ** (len(str(int(w))) - 1) / 10 if w >= 1 else 0.1
        for i in range(int(x / step) - 1, int((x + w) / step) + 2):
            px = self._to_canvas(i * step, 0)[0]
            canvas.create_line(px, 0, px, canvas.winfo_height(), fill=theme.FIELD)
            if i % 5 == 0:
                canvas.create_text(px + 2, 8, text=f"{i * step:g}", fill=theme.MUTED, anchor="w", font=("Segoe UI", 7))
        materials = self.app.materials
        for index, r in enumerate(self.model.rects):
            category = materials[r.material].category if r.material in materials else "Other"
            rgb = catalog._COLOURS.get(category, (0.6, 0.6, 0.6))
            colour = "#" + "".join(f"{int(255 * c):02x}" for c in rgb)
            a = self._to_canvas(r.x, r.z)
            b = self._to_canvas(r.x + r.width, r.z + r.height)
            selected = index == self.selected
            canvas.create_rectangle(*a, *b, fill=colour, outline=theme.ACCENT if selected else "#d7dce5",
                                    width=3 if selected else 1)
            if abs(b[0] - a[0]) > 45 and abs(b[1] - a[1]) > 12:
                text = r.name + (f"  {r.power:g} W" if r.power else "")
                canvas.create_text((a[0] + b[0]) / 2, (a[1] + b[1]) / 2, text=text, fill="#ffffff",
                                   font=("Segoe UI", 8, "bold" if r.power else "normal"))
        canvas.create_text(8, canvas.winfo_height() - 8, anchor="w", fill=theme.MUTED, font=("Segoe UI", 8),
                           text="x (mm) across, z up. Height is stretched to fill the view.")

    def _hit(self, x, z):
        for index in range(len(self.model.rects) - 1, -1, -1):
            r = self.model.rects[index]
            if r.x <= x <= r.x + r.width and r.z <= z <= r.z + r.height:
                return index
        return None

    def _snap(self, value, axis):
        step = self.view[2 + axis] / 200
        nice = 10.0 ** int(f"{step:e}".split("e")[1])
        nice *= 1 if step / nice < 2 else (2 if step / nice < 5 else 5)
        return round(round(value / nice) * nice, 6)

    def _press(self, event) -> None:
        self.canvas.focus_set()
        x, z = self._to_model(event.x, event.y)
        hit = self._hit(x, z)
        self.selected = hit
        if hit is None:
            self.drag = ("draw", x, z, event.x, event.y)
        else:
            r = self.model.rects[hit]
            self.drag = ("move", x - r.x, z - r.z, event.x, event.y)
            self._show_selected()
        self.redraw()

    def _motion(self, event) -> None:
        if not self.drag:
            return
        mode, a, b, sx, sy = self.drag
        if mode == "draw":
            self.canvas.delete("band")
            self.canvas.create_rectangle(sx, sy, event.x, event.y, outline=theme.ACCENT, dash=(4, 2), tags="band")
        elif abs(event.x - sx) + abs(event.y - sy) > 3:
            x, z = self._to_model(event.x, event.y)
            r = self.model.rects[self.selected]
            r.x, r.z = self._snap(x - a, 0), self._snap(z - b, 1)
            self._show_selected()
            self.redraw()

    def _release(self, event) -> None:
        if self.drag and self.drag[0] == "draw" and abs(event.x - self.drag[3]) > 6 and abs(event.y - self.drag[4]) > 4:
            x0, z0 = self.drag[1], self.drag[2]
            x1, z1 = self._to_model(event.x, event.y)
            material = self.vars["material"].get()
            self.model.rects.append(Rect(
                self._unique("part"), self._snap(min(x0, x1), 0), self._snap(min(z0, z1), 1),
                max(self._snap(abs(x1 - x0), 0), 1e-3), max(self._snap(abs(z1 - z0), 1), 1e-3),
                material if material in self.app.materials else "silicon"))
            self.selected = len(self.model.rects) - 1
            self._show_selected()
        self.drag = None
        self.redraw()

    # -- solving ----------------------------------------------------------------
    def solve(self) -> None:
        self.read_settings()
        self.result = model2d.solve(self.model, self.app.materials)
        self.draw_result()
        hottest = max(self.result.maxima, key=self.result.maxima.get)
        self.app.status.set(f"2D solved: hottest is {hottest} at {self.result.maxima[hottest]:.1f} °C, "
                            f"{self.result.power_w:g} W in, {self.result.heat_out_w:g} W out.")

    def draw_result(self) -> None:
        r = self.result
        if r is None:
            return
        self.probe = draw_field(
            self.figure, r.x_edges, r.z_edges, r.celsius, r.ids, labels=("x (mm)", "z (mm)"),
            title="2D cross-section", cmap=COLOURMAPS[self.cmap.get()],
            flux=(r.qx, r.qz) if self.arrows.get() else None, equal=False)
        self.plot.draw()

    def _hover(self, event) -> None:
        value = self.probe(event.xdata, event.ydata) if self.probe and event.xdata is not None else None
        self.readout.configure(text="" if value is None else
                               f"x {event.xdata:.2f}  z {event.ydata:.2f}   {value:.2f} °C")
