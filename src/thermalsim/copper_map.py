"""Area-weighted copper maps for a homogenized PCB on a nonuniform thermal mesh.

Raster pixels are local to the lower-left corner of the PCB. Moving the board or
adding air around it therefore requires no map changes. Only the material fields
change, with no extra mesh planes or overlapping synthetic copper blocks.
"""
from __future__ import annotations

import base64
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import csr_matrix


def encode_fraction(values):
    """Portable JSON string. Round only once, to 1/65535 of a pixel."""
    pixels = np.rint(np.clip(values, 0, 1) * 65535).astype("<u2")
    return base64.b64encode(pixels.tobytes()).decode("ascii")


def _edges(length, count, pitch):
    edges = np.arange(count + 1) * pitch
    edges[-1] = length  # partial pixel along the far edge
    return edges


def _overlap(source, target):
    """Sparse area-transfer factor for one axis. Each covered row sums to one."""
    # Split the board at every mesh and pixel boundary. Each resulting interval
    # belongs to just one row and one column, even for highly nonuniform cells.
    cuts = np.union1d(source, np.clip(target, source[0], source[-1]))
    row = np.searchsorted(target, cuts[:-1], side="right") - 1
    col = np.searchsorted(source, cuts[:-1], side="right") - 1
    row = np.clip(row, 0, len(target) - 2)
    values = np.diff(cuts) / np.diff(target)[row]
    return csr_matrix((values, (row, col)), shape=(len(target) - 1, len(source) - 1))


@dataclass(frozen=True)
class CopperMap:
    """Per-foil and through-barrel fractions. Array indices follow thermal x,y."""

    pitch: float
    shape: tuple[int, int]
    names: tuple[str, ...]
    layers: tuple[str, ...] = field(repr=False)
    barrels: str = field(repr=False)

    def _decode(self, data):
        raw = base64.b64decode(data, validate=True)
        return np.frombuffer(raw, dtype="<u2").reshape(self.shape) / 65535.0

    def layer(self, name):
        """Local copper fill, from zero to one, with y increasing upwards."""
        return self._decode(self.layers[self.names.index(name)])

    def validate(self, size, copper):
        if not math.isfinite(self.pitch) or self.pitch <= 0:
            raise ValueError("Invalid copper map pitch")
        expected = tuple(max(1, math.ceil(d / self.pitch - 1e-9)) for d in size[:2])
        if tuple(self.shape) != expected:
            raise ValueError("Copper map dimensions do not match the board")
        if len(self.layers) != len(copper) or len(self.names) != len(copper):
            raise ValueError("Copper map layers do not match the stackup")
        for data in (*self.layers, self.barrels):
            if len(base64.b64decode(data, validate=True)) != 2 * math.prod(expected):
                raise ValueError("Invalid copper map data")

    def properties(self, board, dielectric, copper, x_edges, y_edges, mask):
        """Return kx, ky, kz, density, specific heat for board cells in mesh order."""
        wx, wy = (
            _overlap(_edges(board.size[a], self.shape[a], self.pitch), edges - board.origin[a])
            for a, edges in enumerate((x_edges, y_edges))
        )

        def transfer(data):
            # Separable integration of pixel area in every xy mesh cell.
            return np.clip((wy @ (wx @ self._decode(data)).T).T, 0, 1)

        thickness = board.size[2]
        kx, ky, kz = dielectric.conductivity()
        metal = copper.conductivity()[0]
        foil = sum(layer.thickness for layer in board.copper)
        share = np.zeros((wx.shape[0], wy.shape[0]))
        resistance = np.full_like(share, (thickness - foil) / kz)
        for layer, data in zip(board.copper, self.layers):
            fill = transfer(data)
            share += layer.thickness / thickness * fill
            resistance += layer.thickness / (kz + (metal - kz) * fill)
        # Foils spread heat in parallel in plane, in series through the stack.
        # Plated barrels bypass the stack in z only. Keep the same local copper
        # volume fraction for both mass and volumetric heat capacity.
        vias = transfer(self.barrels)
        fraction = share + (1 - share) * vias
        rho = (1 - fraction) * dielectric.rho + fraction * copper.rho
        capacity = (1 - fraction) * dielectric.rho * dielectric.cp + fraction * copper.rho * copper.cp
        fields = (kx + (metal - kx) * share, ky + (metal - ky) * share,
                  (1 - vias) * thickness / resistance + vias * metal, rho, capacity / rho)
        i, j, _ = np.nonzero(mask)
        return tuple(data[i, j] for data in fields)


def barrel_map(layout, grid, outline, notes, plating=25e-6):
    """Distribute each through-barrel's metal area around its annular centreline."""
    names = layout.copper_layers
    holes = [via for via in layout.vias if set(via.layers) == {names[0], names[-1]}]
    partial = len(layout.vias) - len(holes)
    if partial:
        notes.append(f"{partial} blind or buried vias contribute pads only, without through-board plating")
    holes.extend(p for p in layout.pads if p.drill > 0)
    area = np.zeros(outline.shape)
    if not holes:
        return encode_fraction(area)
    left, bottom, right, top = layout.bbox
    xe = _edges(right - left, grid.nx, grid.pitch)
    ye = _edges(top - bottom, grid.ny, grid.pitch)
    x, y, d = np.array([(p.x - left, p.y - bottom, p.drill) for p in holes]).T
    t = np.minimum(plating, d * 0.5)
    r = 0.5 * (d - t)
    # Offset angular samples from pixel axes. Splitting the ring avoids
    # assigning an entire via to one side of a thermal cell boundary.
    samples = 64
    weight = 2 * np.pi * r * t / samples
    for angle in (np.arange(samples) + 0.5) * (2 * np.pi / samples):
        i = np.searchsorted(xe, x + r * np.cos(angle)) - 1
        j = np.searchsorted(ye, y + r * np.sin(angle)) - 1
        valid = (i >= 0) & (i < grid.nx) & (j >= 0) & (j < grid.ny)
        np.add.at(area, (i[valid], j[valid]), weight[valid])
    area[~outline] = 0
    notes.append(f"{len(holes)} through vias and plated holes use {plating * 1e6:g} µm plating")
    return encode_fraction(area / np.outer(np.diff(xe), np.diff(ye)))
