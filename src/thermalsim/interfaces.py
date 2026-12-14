"""Inspect solid-to-solid conduction in a solved Cartesian temperature field.

Every interior grid face is visited once. A row combines all patches shared by
two objects, including steps in voxelised surfaces. Air, compact junction links,
radiation and coolant sinks are separate paths and do not enter these totals.
"""
from __future__ import annotations

import csv
from dataclasses import astuple, dataclass, fields
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Contact:
    """Positive heat and area-averaged flux point from a to b, in mesh source order.

    Both temperatures are signed area means. delta_k includes the half-cells
    on either side, while contact_drop_k isolates the explicit areal resistance.
    Axis lists the grid normals contributing to the shared area.
    """

    a: str
    b: str
    area_mm2: float
    heat_w: float
    delta_k: float
    flux_w_cm2: float
    contact_drop_k: float
    axis: str


def _grid_field(obj, key, shape):
    values = getattr(obj, key, None)
    if values is None or np.shape(values) != shape:
        raise ValueError(f"Cannot verify interface heat flow without the solved {key} field. Solve again.")
    return np.asarray(values)


def contacts(project) -> list[Contact]:
    """Read the current field (last step for transients) without rebuilding a mesh.

    Use the actual normal conductivity in each cell, including any adjustments
    from the solver or local copper maps. Missing conductivities cannot be
    inferred from the nominal material. Check result.converged separately.
    """
    mesh, result = getattr(project, "mesh", None), getattr(project, "result", None)
    if mesh is None or result is None:
        raise ValueError("Solve a model before inspecting thermal contacts.")
    ids = np.asarray(getattr(mesh, "object_id", None))
    if getattr(mesh, "sources", None) is None:
        raise ValueError("Cannot verify contact pairs without the solved object list.")
    count = len(mesh.sources)
    if ids.ndim != 3 or ids.dtype.kind not in "iu" or np.any(ids >= count):
        raise ValueError("Cannot verify contact pairs from the saved object IDs.")
    temperature = _grid_field(result, "temperature", ids.shape)
    widths = []
    for axis, n in zip("xyz", ids.shape):
        edges = _grid_field(mesh, axis + "_edges", (n + 1,))
        w = np.diff(edges)
        if not np.all(np.isfinite(w) & (w > 0)):
            raise ValueError(f"Cannot verify contact area from invalid {axis} edges.")
        widths.append(w)

    # Project archives store areal resistance on each solid, without the
    # redundant cell array. Live meshes may also contain local values.
    contact_r = getattr(mesh, "contact_r", None)
    if contact_r is None:
        by_source = np.array([getattr(s, "contact_resistance", np.nan) for s in mesh.sources], dtype=float)
    else:
        contact_r = _grid_field(mesh, "contact_r", ids.shape)

    totals = {}
    normals = {}
    for axis, name in enumerate("xyz"):
        labels = np.moveaxis(ids, axis, 0)
        lower, upper = labels[:-1], labels[1:]
        mask = (lower >= 0) & (upper >= 0) & (lower != upper)
        i, j, k = np.nonzero(mask)
        if not i.size:
            continue
        left, right = lower[mask], upper[mask]
        forward = left < right
        a = np.minimum(left, right).astype(np.int64)
        b = np.maximum(left, right).astype(np.int64)
        groups, index = np.unique(a * count + b, return_inverse=True)

        t = np.moveaxis(temperature, axis, 0)
        delta = np.where(forward, 1.0, -1.0) * (t[i, j, k] - t[i + 1, j, k])
        if not np.isfinite(delta).all():
            raise ValueError("Cannot verify temperature drop across an interface with missing temperatures.")
        conductivity = np.moveaxis(_grid_field(mesh, "k" + name, ids.shape), axis, 0)
        kl, kr = conductivity[i, j, k], conductivity[i + 1, j, k]
        if not np.all(np.isfinite(kl) & np.isfinite(kr) & (kl > 0) & (kr > 0)):
            raise ValueError(f"Cannot verify interface heat flow with invalid k{name} conductivity.")
        if contact_r is None:
            rl, rr = by_source[left], by_source[right]
        else:
            resistance = np.moveaxis(contact_r, axis, 0)
            rl, rr = resistance[i, j, k], resistance[i + 1, j, k]
        if not np.all(np.isfinite(rl) & np.isfinite(rr) & (rl >= 0) & (rr >= 0)):
            raise ValueError("Cannot verify the explicit contact resistance across this interface.")

        # Same two half-cell resistances in series with both surface terms
        # as solver.conduction_pairs and the CFD energy equation (m² K/W).
        normal = widths[axis]
        u, v = [widths[d] for d in range(3) if d != axis]
        area = u[j] * v[k]
        explicit = rl + rr
        total_r = normal[i] / (2 * kl) + normal[i + 1] / (2 * kr) + explicit
        heat = area / total_r * delta

        columns = [np.bincount(index, weights=w) for w in (area, heat, area * delta, heat * explicit)]
        for key, sums in zip(groups, np.column_stack(columns)):
            if key not in totals:
                totals[key] = sums
                normals[key] = [name.upper()]
            else:
                totals[key] += sums
                normals[key].append(name.upper())

    rows = []
    for key in sorted(totals):
        i, j = divmod(int(key), count)
        area, heat, delta_area, drop_area = map(float, totals[key])
        rows.append(Contact(mesh.sources[i].name, mesh.sources[j].name, area * 1e6, heat,
                            delta_area / area, heat / (area * 1e4), drop_area / area,
                            "+".join(normals[key])))
    return rows


def export_csv(rows, path):
    """Save the current order and explicit units, including a header for an empty report."""
    with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(field.name for field in fields(Contact))
        writer.writerows(astuple(row) for row in rows)
