"""Matplotlib plots. Install with the `plot` extra.

Temperature is a magnitude, so it uses a single-hue light-to-dark ramp.
"""

from __future__ import annotations

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

_RAMP = ["#fde3d3", "#f9bc99", "#f47230", "#c94f12", "#8f3305", "#4d1a00"]
TEMPERATURE_CMAP = LinearSegmentedColormap.from_list("heat", _RAMP)
_INK, _MUTED, _SOLID_EDGE = "#191919", "#666666", "#3a3a3a"
_SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def plot_slice(project, axis: str = "z", position: float | None = None, *, figure: Figure | None = None,
               window: tuple | None = None):
    """Temperature (C) on a plane normal to `axis`, with airflow arrows if solved.

    window ((x0, y0, z0), (x1, y1, z1)) in metres zooms the view and colour scale.
    Side cuts stretch the height, since electronics are thin.
    """
    mesh, result = project.mesh, project.result
    if mesh is None or result is None:
        raise RuntimeError("Solve the project before plotting")
    normal = "xyz".index(axis)
    edges = (mesh.x_edges, mesh.y_edges, mesh.z_edges)
    if position is None:
        hottest = np.unravel_index(np.nanargmax(result.temperature), mesh.shape)
        k = int(hottest[normal])
    else:
        k = int(np.clip(np.searchsorted(edges[normal], position) - 1, 0, mesh.shape[normal] - 1))
    a, b = [i for i in range(3) if i != normal]
    field = np.take(result.temperature, k, axis=normal) - 273.15
    figure = figure or Figure(figsize=(7, 5), layout="constrained")
    figure.clear()
    ax = figure.add_subplot()
    limits = {}
    if window is not None:
        shown = field
        for index, direction in enumerate((a, b)):
            low, high = window[0][direction], window[1][direction]
            centres = 0.5 * (edges[direction][:-1] + edges[direction][1:])
            inside = np.where((centres >= low) & (centres <= high))[0]
            shown = np.take(shown, inside, axis=index)
            limits[index] = (low * 1e3, high * 1e3)
        if np.any(np.isfinite(shown)):
            limits["colour"] = (np.nanmin(shown), np.nanmax(shown))
    low, high = limits.get("colour", (None, None))
    picture = ax.pcolormesh(edges[a] * 1e3, edges[b] * 1e3, np.ma.masked_invalid(field).T,
                            cmap=TEMPERATURE_CMAP, vmin=low, vmax=high)
    bar = figure.colorbar(picture, ax=ax)
    bar.set_label("Temperature (°C)", color=_MUTED)

    # Outline each object so the parts can be told apart.
    ids = np.take(mesh.object_id, k, axis=normal)
    ea, eb = edges[a] * 1e3, edges[b] * 1e3
    lines = []
    for i, j in zip(*np.where(ids[:-1, :] != ids[1:, :])):
        lines.append([(ea[i + 1], eb[j]), (ea[i + 1], eb[j + 1])])
    for i, j in zip(*np.where(ids[:, :-1] != ids[:, 1:])):
        lines.append([(ea[i], eb[j + 1]), (ea[i + 1], eb[j + 1])])
    ax.add_collection(LineCollection(lines, colors=_SOLID_EDGE, linewidths=0.6))

    velocity = getattr(result, "velocity", None)
    if velocity is not None:
        ca, cb = 0.5 * (ea[:-1] + ea[1:]), 0.5 * (eb[:-1] + eb[1:])
        va = np.take(velocity[a], k, axis=normal).T
        vb = np.take(velocity[b], k, axis=normal).T
        step = (max(1, len(ca) // 30), max(1, len(cb) // 30))
        ax.quiver(ca[:: step[0]], cb[:: step[1]], va[:: step[1], :: step[0]], vb[:: step[1], :: step[0]],
                  color="#257de0", width=0.0022)

    value = 0.5 * (edges[normal][k] + edges[normal][k + 1]) * 1e3
    ax.set_title(f"{project.name}: {axis} = {value:.2f} mm", color=_INK)
    ax.set_xlabel(f"{'xyz'[a]} (mm)", color=_MUTED)
    ax.set_ylabel(f"{'xyz'[b]} (mm)", color=_MUTED)
    ax.set_aspect("equal" if normal == 2 else "auto")
    if window is not None:
        ax.set_xlim(*limits[0])
        ax.set_ylim(*limits[1])
    return figure


def plot_history(result, *, figure: Figure | None = None):
    """Junction (or mean object) temperatures against time for a transient run."""
    if result.times is None:
        raise ValueError("History plots need a transient result")
    series = result.junction_history or result.object_mean_history
    # Eight fixed colours; with more parts, show the eight that end hottest.
    chosen = sorted(series, key=lambda name: -series[name][-1])[:8]
    figure = figure or Figure(figsize=(7, 4.5), layout="constrained")
    figure.clear()
    ax = figure.add_subplot()
    for color, name in zip(_SERIES, [n for n in series if n in chosen]):
        ax.plot(result.times, series[name] - 273.15, color=color, linewidth=2, label=name)
    ax.set_xlabel("Time (s)", color=_MUTED)
    ax.set_ylabel("Temperature (°C)", color=_MUTED)
    ax.grid(color="#e7e7e7", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    if len(chosen) > 1:
        ax.legend(frameon=False)
    return figure


def save_figure(figure: Figure, path: str) -> None:
    figure.savefig(path, dpi=150)
