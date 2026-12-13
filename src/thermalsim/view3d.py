"""3D rendering with PyVista (VTK), drawn off screen and shown inside the app."""

from __future__ import annotations

import tkinter as tk

import numpy as np

from thermalsim import theme


def _pv():
    try:
        import pyvista
    except ImportError as error:
        raise ImportError('The 3D view needs PyVista: pip install "thermalsim[plot]"') from error
    return pyvista


def build_scene(plotter, *, edges_mm, ids, names, temperature=None, colours=None, cmap="inferno",
                cut: float = 1.0, hide: tuple[str, ...] = (), show_edges: bool = False, velocity=None) -> None:
    """Add a voxel model to a plotter.

    temperature is a Celsius cell array (NaN in air); without it parts are
    coloured by `colours` (object index -> RGB). cut keeps that fraction of the
    model along y, opening it for a look inside. Parts whose name contains a
    string in `hide` are left out. velocity (3, nx, ny, nz) in m/s adds airflow
    streamlines.
    """
    pv = _pv()
    grid = pv.RectilinearGrid(*edges_mm)
    hidden = [i for i, name in enumerate(names) if any(word in name for word in hide)]
    keep = (ids >= 0) & ~np.isin(ids, hidden)
    ey = edges_mm[1]
    if cut < 1.0:
        shown = np.where(keep.any(axis=(0, 2)))[0]
        if shown.size:
            limit = ey[shown[0]] + cut * (ey[shown[-1] + 1] - ey[shown[0]])
            keep = keep & (ey[:-1] < limit - 1e-9)[None, :, None]
    if not keep.any():
        raise ValueError("Nothing left to show")
    grid.cell_data["keep"] = keep.ravel(order="F").astype(np.int8)
    if temperature is not None:
        grid.cell_data["Temperature (°C)"] = np.nan_to_num(temperature, nan=0.0).ravel(order="F")
    else:
        rgb = np.array([colours.get(i, (0.6, 0.6, 0.6)) for i in range(len(names))] + [(0, 0, 0)])
        grid.cell_data["colour"] = (rgb[ids.ravel(order="F")] * 255).astype(np.uint8)
    body = grid.threshold(0.5, scalars="keep")
    if temperature is not None:
        # Point values give smooth shading instead of one flat colour per cell.
        smooth = body.cell_data_to_point_data().extract_surface(algorithm="dataset_surface")
        low = float(np.nanmin(temperature[keep]))
        high = float(np.nanmax(temperature[keep]))
        plotter.add_mesh(
            smooth, scalars="Temperature (°C)", cmap=cmap, clim=(low, max(high, low + 1e-6)),
            show_edges=show_edges, edge_color="#404652", ambient=0.35, diffuse=0.7, specular=0.15,
            scalar_bar_args={"title": "Temperature (°C)", "color": theme.TEXT, "n_labels": 6, "fmt": "%.1f",
                             "vertical": True, "position_x": 0.88, "position_y": 0.18, "height": 0.64,
                             "width": 0.05, "title_font_size": 15, "label_font_size": 13})
    else:
        surface = body.extract_surface(algorithm="dataset_surface")
        plotter.add_mesh(surface, scalars="colour", rgb=True, show_edges=show_edges, edge_color="#404652",
                         ambient=0.3, diffuse=0.75, specular=0.25, specular_power=20)
    plotter.add_mesh(body.extract_surface(algorithm="dataset_surface").extract_feature_edges(45),
                     color="#cfd6e4", line_width=1, opacity=0.35)
    if velocity is not None:
        _streamlines(plotter, pv, edges_mm, ids, velocity)


def _streamlines(plotter, pv, edges_mm, ids, velocity) -> None:
    grid = pv.RectilinearGrid(*edges_mm)
    grid.cell_data["v"] = np.stack([v.ravel(order="F") for v in velocity], axis=1)
    points = grid.cell_data_to_point_data()
    # Seeds spread evenly through the air.
    picks = [np.unique(np.linspace(0, n - 1, m).astype(int)) for n, m in zip(ids.shape, (5, 5, 3))]
    centres = [0.5 * (e[1:] + e[:-1]) for e in edges_mm]
    seeds = np.array([[centres[0][i], centres[1][j], centres[2][k]]
                      for i in picks[0] for j in picks[1] for k in picks[2] if ids[i, j, k] < 0])
    if not len(seeds):
        return
    size = float(np.linalg.norm([e[-1] - e[0] for e in edges_mm]))
    lines = points.streamlines_from_source(pv.PolyData(seeds), vectors="v", integration_direction="both",
                                           max_length=2.0 * size, max_steps=600)
    if lines.n_points == 0:
        return
    lines["Air speed (m/s)"] = np.linalg.norm(lines["v"], axis=1)
    plotter.add_mesh(lines.tube(radius=0.0015 * size), scalars="Air speed (m/s)", cmap="cool", opacity=0.85,
                     scalar_bar_args={"title": "Air speed (m/s)", "color": theme.TEXT, "n_labels": 4, "fmt": "%.2f",
                                      "vertical": True, "position_x": 0.03, "position_y": 0.18, "height": 0.64,
                                      "width": 0.05, "title_font_size": 15, "label_font_size": 13})


def new_plotter(size):
    plotter = _pv().Plotter(off_screen=True, window_size=list(size))
    plotter.set_background("#0b0d11", top="#252c38")
    plotter.enable_anti_aliasing("ssaa")
    plotter.add_axes(color=theme.TEXT)
    return plotter


class Viewer3D(tk.Frame):
    """A rotatable 3D picture: drag to turn, wheel to zoom, right-drag to pan."""

    def __init__(self, master) -> None:
        super().__init__(master, bg=theme.BG)
        self.label = tk.Label(self, bg="#0b0d11", fg=theme.MUTED, text="Build a package to see it in 3D")
        self.label.pack(fill="both", expand=True)
        self.plotter = None
        self.scene = None
        self.photo = None
        self.pending = None
        self.drag = None
        self.label.bind("<ButtonPress-1>", lambda e: self._press(e, "turn"))
        self.label.bind("<ButtonPress-3>", lambda e: self._press(e, "pan"))
        self.label.bind("<B1-Motion>", self._move)
        self.label.bind("<B3-Motion>", self._move)
        self.label.bind("<MouseWheel>", self._wheel)
        self.label.bind("<Configure>", lambda _e: self._later())

    def show(self, scene: dict, *, keep_view: bool = False) -> None:
        """scene holds the keyword arguments of build_scene."""
        camera = self.plotter.camera_position if keep_view and self.plotter else None
        size = self._size()
        if self.plotter is not None:
            self.plotter.close()
        self.plotter = new_plotter(size)
        self.scene = scene
        build_scene(self.plotter, **scene)
        if camera is None:
            self.plotter.view_vector((-0.6, -1.0, 0.75), viewup=(0, 0, 1))
            self.plotter.camera.zoom(1.15)
        else:
            self.plotter.camera_position = camera
        self.render()

    def _size(self):
        return max(self.label.winfo_width(), 320), max(self.label.winfo_height(), 240)

    def render(self) -> None:
        self.pending = None
        if self.plotter is None:
            return
        from PIL import Image, ImageTk

        size = self._size()
        if list(self.plotter.window_size) != list(size):
            self.plotter.window_size = list(size)
        self.photo = ImageTk.PhotoImage(Image.fromarray(self.plotter.screenshot(return_img=True)), master=self)
        self.label.configure(image=self.photo, text="")

    def _later(self) -> None:
        if self.pending is None and self.plotter is not None:
            self.pending = self.after(25, self.render)

    def _press(self, event, mode) -> None:
        self.drag = (event.x, event.y, mode)

    def _move(self, event) -> None:
        if self.plotter is None or self.drag is None:
            return
        x, y, mode = self.drag
        camera = self.plotter.camera
        dx, dy = event.x - x, event.y - y
        if mode == "turn":
            camera.Azimuth(-0.4 * dx)
            camera.Elevation(0.4 * dy)
            camera.OrthogonalizeViewUp()
        else:
            position, focus, up = (np.array(v) for v in self.plotter.camera_position)
            forward = focus - position
            right = np.cross(forward, up)
            right /= np.linalg.norm(right)
            true_up = np.cross(right, forward)
            true_up /= np.linalg.norm(true_up)
            step = np.linalg.norm(forward) * 0.0012
            shift = (-dx * right + dy * true_up) * step
            self.plotter.camera_position = [tuple(position + shift), tuple(focus + shift), tuple(up)]
        self.plotter.renderer.ResetCameraClippingRange()
        self.drag = (event.x, event.y, mode)
        self._later()

    def _wheel(self, event) -> None:
        if self.plotter is None:
            return
        self.plotter.camera.zoom(1.12 if event.delta > 0 else 1 / 1.12)
        self._later()

    def save_image(self, path: str) -> None:
        if self.plotter is None:
            raise ValueError("There is no 3D picture yet")
        camera = self.plotter.camera_position
        big = new_plotter((2400, 1600))
        build_scene(big, **self.scene)
        big.camera_position = camera
        big.screenshot(path)
        big.close()
