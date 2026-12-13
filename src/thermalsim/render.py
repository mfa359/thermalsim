"""Publication-quality temperature maps, shared by 2D models and 3D slices.

Cell temperatures are interpolated onto a fine raster for smooth shading while
material boundaries stay sharp. Isotherms, heat-flow arrows, a hot-spot marker
and a probe function come with it.
"""

from __future__ import annotations

import numpy as np
from matplotlib import colormaps, patheffects
from matplotlib.colors import ListedColormap
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from scipy.ndimage import distance_transform_edt
from scipy.interpolate import RegularGridInterpolator

def _lifted(name: str) -> ListedColormap:
    """Drop the near-black end, so the coldest solid never looks like empty space."""
    return ListedColormap(colormaps[name](np.linspace(0.16, 1.0, 256)), name=f"{name}_lifted")


COLOURMAPS = {"Inferno": _lifted("inferno"), "Turbo (CFD style)": colormaps["turbo"],
              "Magma": _lifted("magma"), "Viridis": colormaps["viridis"], "Cool to warm": colormaps["coolwarm"]}


def _outlines(ex, ey, ids):
    lines = []
    for i, j in zip(*np.where(ids[:-1, :] != ids[1:, :])):
        lines.append([(ex[i + 1], ey[j]), (ex[i + 1], ey[j + 1])])
    for i, j in zip(*np.where(ids[:, :-1] != ids[:, 1:])):
        lines.append([(ex[i], ey[j + 1]), (ex[i + 1], ey[j + 1])])
    # Solid meeting air at the edge of the domain also gets an outline.
    for i in range(ids.shape[0]):
        for j, y in ((0, ey[0]), (ids.shape[1] - 1, ey[-1])):
            if ids[i, j] >= 0:
                lines.append([(ex[i], y), (ex[i + 1], y)])
    for j in range(ids.shape[1]):
        for i, x in ((0, ex[0]), (ids.shape[0] - 1, ex[-1])):
            if ids[i, j] >= 0:
                lines.append([(x, ey[j]), (x, ey[j + 1])])
    return lines


def draw_field(figure: Figure, x_edges, y_edges, celsius, ids, *, labels=("x (mm)", "y (mm)"), title="",
               cmap="inferno", isotherms=12, flux=None, window=None, equal=True, resolution=700,
               quantity="Temperature", unit="°C", digits=1):
    """Draw a (nx, ny) Celsius field; NaN marks air. Edges are in millimetres.

    flux is (qx, qy) cell arrays for heat-flow arrows. window is
    ((x0, x1), (y0, y1)) in millimetres. Returns probe(x, y) -> temperature or None.
    """
    ex, ey = np.asarray(x_edges, float), np.asarray(y_edges, float)
    solid = ~np.isnan(celsius)
    if not solid.any():
        raise ValueError("This cut plane passes through air only")
    cx, cy = 0.5 * (ex[:-1] + ex[1:]), 0.5 * (ey[:-1] + ey[1:])
    # Extend temperatures into the air cells so interpolation at a surface stays sensible.
    nearest = distance_transform_edt(~solid, return_distances=False, return_indices=True)
    filled = celsius[tuple(nearest)]
    px = np.concatenate([[ex[0]], cx, [ex[-1]]])
    py = np.concatenate([[ey[0]], cy, [ey[-1]]])
    interpolate = RegularGridInterpolator((px, py), np.pad(filled, 1, mode="edge"))

    (x0, x1), (y0, y1) = window or ((ex[0], ex[-1]), (ey[0], ey[-1]))
    x0, x1 = max(x0, ex[0]), min(x1, ex[-1])
    y0, y1 = max(y0, ey[0]), min(y1, ey[-1])
    nx = ny = resolution
    gx = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    gy = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    ix = np.clip(np.searchsorted(ex, gx) - 1, 0, len(cx) - 1)
    iy = np.clip(np.searchsorted(ey, gy) - 1, 0, len(cy) - 1)
    mask = solid[np.ix_(ix, iy)]
    mesh_x, mesh_y = np.meshgrid(gx, gy, indexing="ij")
    values = np.where(mask, interpolate((mesh_x, mesh_y)), np.nan)
    if not mask.any():
        raise ValueError("There is nothing solid inside this view")
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if high - low < 1e-6:
        high = low + 1e-6

    figure.clear()
    ax = figure.add_subplot()
    ax.set_facecolor("#171a20")  # air
    image = ax.imshow(np.ma.masked_invalid(values).T, extent=(x0, x1, y0, y1), origin="lower", cmap=cmap,
                      vmin=low, vmax=high, interpolation="bilinear", aspect="equal" if equal else "auto")
    bar = figure.colorbar(image, ax=ax, fraction=0.046, pad=0.02, aspect=30)
    bar.set_label(f"{quantity} ({unit})")
    bar.outline.set_visible(False)
    bar.set_ticks(np.linspace(low, high, 7))
    bar.ax.set_yticklabels([f"{v:.{digits}f}" for v in np.linspace(low, high, 7)])

    halo = [patheffects.withStroke(linewidth=2.5, foreground="#000000aa")]
    if isotherms and high - low > 1e-3:
        levels = np.linspace(low, high, isotherms + 2)[1:-1]
        contours = ax.contour(gx, gy, np.ma.masked_invalid(values).T, levels=levels, colors="#ffffff",
                              linewidths=0.6, alpha=0.55)
        for text in ax.clabel(contours, levels=levels[1::3], fmt=f"%.{digits}f", fontsize=7):
            text.set_path_effects(halo)
    ax.add_collection(LineCollection(_outlines(ex, ey, ids), colors="#ffffff", linewidths=0.7, alpha=0.45))

    if flux is not None:
        sx = x0 + (np.arange(26) + 0.5) * (x1 - x0) / 26
        sy = y0 + (np.arange(18) + 0.5) * (y1 - y0) / 18
        si = np.clip(np.searchsorted(ex, sx) - 1, 0, len(cx) - 1)
        sj = np.clip(np.searchsorted(ey, sy) - 1, 0, len(cy) - 1)
        qx, qy = (np.where(solid, q, 0.0)[np.ix_(si, sj)] for q in flux)
        size = np.hypot(qx, qy)
        keep = size > 0.03 * size.max() if size.max() > 0 else size > 0
        if keep.any():
            # Square-root length keeps weak flow visible next to strong flow.
            scale = np.where(keep, 1.0 / np.sqrt(np.maximum(size, 1e-30) * size.max()), 0.0)
            grid_x, grid_y = np.meshgrid(sx, sy, indexing="ij")
            ax.quiver(grid_x[keep], grid_y[keep], (qx * scale)[keep], (qy * scale)[keep], color="#7fe7ff",
                      alpha=0.85, width=0.0018, scale=30, pivot="middle")

    hot = np.unravel_index(np.nanargmax(values), values.shape)
    ax.plot(gx[hot[0]], gy[hot[1]], marker="o", markersize=9, markerfacecolor="none",
            markeredgecolor="#ffffff", markeredgewidth=1.6)
    ax.annotate(f"max {high:.{digits}f} {unit}", (gx[hot[0]], gy[hot[1]]), textcoords="offset points", xytext=(12, 12),
                color="#ffffff", fontsize=9, fontweight="bold",
                arrowprops={"arrowstyle": "-", "color": "#ffffff"},
                bbox={"boxstyle": "round,pad=0.3", "fc": "#000000bb", "ec": "none"})
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xlabel(labels[0])
    ax.set_ylabel(labels[1])
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")

    def probe(x: float, y: float):
        i, j = np.searchsorted(ex, x) - 1, np.searchsorted(ey, y) - 1
        if not (0 <= i < len(cx) and 0 <= j < len(cy)) or not solid[i, j]:
            return None
        return float(interpolate((x, y)))

    return probe


# Slice views and their units. All but temperature need a CFD result.
QUANTITIES = {"Temperature": "°C", "Air speed": "m/s", "Pressure": "Pa"}


def cell_flux(x_edges_m, y_edges_m, celsius, kx, ky):
    """Heat flux (W/m^2) at cell centres from temperature differences between solid neighbours."""
    out = []
    for axis, (edges, k) in enumerate(((x_edges_m, kx), (y_edges_m, ky))):
        t = np.moveaxis(celsius, axis, 0)
        conductivity = np.moveaxis(k, axis, 0)
        centres = 0.5 * (edges[:-1] + edges[1:])
        with np.errstate(invalid="ignore"):
            slope = np.diff(t, axis=0) / np.diff(centres)[:, None]
        side = np.full((2, *t.shape), np.nan)
        side[0, :-1], side[1, 1:] = slope, slope
        count = np.sum(~np.isnan(side), axis=0)
        mean = np.where(count > 0, np.nansum(side, axis=0) / np.maximum(count, 1), 0.0)
        out.append(np.moveaxis(-conductivity * mean, 0, axis))
    return tuple(out)


def draw_slice(project, axis: str, position: float | None, *, figure: Figure, window=None, cmap="inferno",
               isotherms=12, arrows=False, quantity="Temperature"):
    """draw_field for a cut through a solved 3D project. window is in metres, as in plots.plot_slice.

    A CFD result can also show air speed or pressure, and its arrows are the air velocity."""
    mesh, result = project.mesh, project.result
    if mesh is None or result is None:
        raise RuntimeError("Solve the model before plotting")
    normal = "xyz".index(axis)
    edges = (mesh.x_edges, mesh.y_edges, mesh.z_edges)
    if position is None:
        k = int(np.unravel_index(np.nanargmax(result.temperature), mesh.shape)[normal])
    else:
        k = int(np.clip(np.searchsorted(edges[normal], position) - 1, 0, mesh.shape[normal] - 1))
    a, b = [i for i in range(3) if i != normal]
    celsius = np.take(result.temperature, k, axis=normal) - 273.15
    ids = np.take(mesh.object_id, k, axis=normal)
    velocity = getattr(result, "velocity", None)
    values, digits = celsius, 1
    if velocity is not None and quantity != "Temperature":
        field = np.sqrt(np.sum(velocity**2, axis=0)) if quantity == "Air speed" else result.pressure_field
        values = np.where(ids < 0, np.take(field, k, axis=normal), np.nan)
        digits = 3
    flux = None
    conductivities = (getattr(mesh, "kx", None), getattr(mesh, "ky", None), getattr(mesh, "kz", None))
    if arrows and velocity is not None:
        flux = tuple(np.take(velocity[d], k, axis=normal) for d in (a, b))
    elif arrows and conductivities[0] is not None:
        flux = cell_flux(edges[a], edges[b], celsius, np.take(conductivities[a], k, axis=normal),
                         np.take(conductivities[b], k, axis=normal))
    view = None
    if window is not None:
        view = tuple((window[0][d] * 1e3, window[1][d] * 1e3) for d in (a, b))
    where = 0.5 * (edges[normal][k] + edges[normal][k + 1]) * 1e3
    return draw_field(figure, edges[a] * 1e3, edges[b] * 1e3, values, ids,
                      labels=(f"{'xyz'[a]} (mm)", f"{'xyz'[b]} (mm)"),
                      title=f"{project.name}   cut at {axis} = {where:.2f} mm", cmap=cmap,
                      isotherms=isotherms, flux=flux, window=view, equal=normal == 2,
                      quantity=quantity, unit=QUANTITIES[quantity], digits=digits)
