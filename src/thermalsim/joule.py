"""DC current flow and Joule heating in conducting solids.

Solves div(sigma grad V) = 0 on the cells of the listed conductors, with a given
total current entering one terminal face and leaving another at 0 V. The
resistive loss in each cell follows the local temperature:

    rho(T) = rho_20 * (1 + alpha (T - 20 C))
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

_SIDES = {"-x": (0, 0), "+x": (0, 1), "-y": (1, 0), "+y": (1, 1), "-z": (2, 0), "+z": (2, 1)}


@dataclass
class Current:
    """A current path. Terminals are (object name, side), for example ("bar", "-x")."""

    name: str
    conductors: tuple[str, ...]
    amps: float
    source: tuple[str, str]
    sink: tuple[str, str]

    def validate(self) -> None:
        if not self.name or not self.conductors:
            raise ValueError("A current path needs a name and at least one conductor")
        if self.amps <= 0:
            raise ValueError(f"{self.name}: current must be positive")
        for label, (obj, side) in (("source", self.source), ("sink", self.sink)):
            if obj not in self.conductors:
                raise ValueError(f"{self.name}: {label} object '{obj}' is not one of the conductors")
            if side not in _SIDES:
                raise ValueError(f"{self.name}: {label} side must be one of {sorted(_SIDES)}")


@dataclass
class CurrentSolution:
    name: str
    power: np.ndarray  # W per cell, mesh shape
    potential: np.ndarray  # V per cell, NaN outside the conductors
    voltage_drop: float
    resistance: float


def solve_current(mesh, materials, current: Current, temperature: np.ndarray) -> CurrentSolution:
    """temperature is a cell array in kelvin; NaN cells are treated as 20 C."""
    names = [source.name for source in mesh.sources]
    shape = mesh.shape
    widths = [np.diff(mesh.x_edges), np.diff(mesh.y_edges), np.diff(mesh.z_edges)]
    sigma = np.zeros(shape)
    member = np.zeros(shape, dtype=bool)
    celsius = np.where(np.isnan(temperature), 293.15, temperature) - 273.15
    for name in current.conductors:
        if name not in names:
            raise KeyError(f"{current.name}: '{name}' is not a meshed solid")
        solid = mesh.sources[names.index(name)]
        material = materials[solid.material]
        if material.resistivity is None:
            raise ValueError(f"{current.name}: material '{material.name}' has no electrical resistivity")
        mask = mesh.object_id == names.index(name)
        member |= mask
        factor = np.clip(1.0 + material.resistivity_alpha * (celsius[mask] - 20.0), 0.1, None)
        sigma[mask] = 1.0 / (material.resistivity * factor)
    count = int(member.sum())
    if count == 0:
        raise RuntimeError(f"{current.name}: the conductors have no mesh cells")
    index = np.full(shape, -1)
    index[member] = np.arange(count)

    rows, cols, data = [], [], []
    pairs = []
    for axis in range(3):
        other = [a for a in range(3) if a != axis]
        area = np.outer(widths[other[0]], widths[other[1]])
        idx = np.moveaxis(index, axis, 0)
        sig = np.moveaxis(sigma, axis, 0)
        both = (idx[:-1] >= 0) & (idx[1:] >= 0)
        d = widths[axis]
        with np.errstate(divide="ignore", invalid="ignore"):
            resistance = d[:-1, None, None] / (2.0 * sig[:-1]) + d[1:, None, None] / (2.0 * sig[1:])
            g = np.broadcast_to(area, resistance.shape) / resistance
        left, right, g = idx[:-1][both], idx[1:][both], g[both]
        pairs.append((left, right, g))
        rows += [left, right, left, right]
        cols += [left, right, right, left]
        data += [g, g, -g, -g]

    def terminal(spec):
        name, side = spec
        axis, high = _SIDES[side]
        mask = mesh.object_id == names.index(name)
        cells = np.argwhere(mask)
        if cells.size == 0:
            raise RuntimeError(f"{current.name}: terminal object '{name}' has no cells")
        extreme = cells[:, axis].max() if high else cells[:, axis].min()
        cells = cells[cells[:, axis] == extreme]
        other = [a for a in range(3) if a != axis]
        area = widths[other[0]][cells[:, other[0]]] * widths[other[1]][cells[:, other[1]]]
        ids = index[tuple(cells.T)]
        half = widths[axis][cells[:, axis]] / 2.0
        return ids, area, sigma[tuple(cells.T)] * area / half

    source_ids, source_area, source_g = terminal(current.source)
    sink_ids, _, sink_g = terminal(current.sink)
    rows.append(sink_ids)
    cols.append(sink_ids)
    data.append(sink_g)
    matrix = coo_matrix(
        (np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(count, count)
    ).tocsr()
    labels = connected_components(matrix, directed=False)[1]
    if np.unique(labels[np.concatenate([source_ids, sink_ids])]).size != 1:
        raise RuntimeError(f"{current.name}: source and sink terminals are not connected")
    # Conductor islands that carry no current get a weak tie so the system stays solvable.
    floating = ~np.isin(labels, labels[sink_ids])
    if floating.any():
        ties = coo_matrix(
            (np.ones(floating.sum()), (np.where(floating)[0],) * 2), shape=(count, count)
        )
        matrix = (matrix + ties).tocsr()
    rhs = np.zeros(count)
    np.add.at(rhs, source_ids, current.amps * source_area / source_area.sum())
    volts = np.atleast_1d(spsolve(matrix, rhs))

    # Split each face loss between its two cells in proportion to their half resistances.
    cell_power = np.zeros(count)
    for left, right, g in pairs:
        loss = g * (volts[left] - volts[right]) ** 2
        np.add.at(cell_power, left, 0.5 * loss)
        np.add.at(cell_power, right, 0.5 * loss)
    np.add.at(cell_power, sink_ids, sink_g * volts[sink_ids] ** 2)
    # The half cell between each terminal face and the cell centre also conducts.
    injected = current.amps * source_area / source_area.sum()
    np.add.at(cell_power, source_ids, injected**2 / source_g)

    power = np.zeros(shape)
    power[member] = cell_power[index[member]]
    potential = np.full(shape, np.nan)
    potential[member] = volts[index[member]]
    face_volts = volts[source_ids] + injected / source_g
    drop = float(np.sum(face_volts * source_area) / source_area.sum())
    return CurrentSolution(current.name, power, potential, drop, drop / current.amps)
