"""Two-dimensional conduction on a cross-section, for fast what-if studies.

x is horizontal and z vertical, in millimetres. Rectangles are drawn in order, so
a later one covers an earlier one; space not covered is air and does not conduct.
`depth` is the size of the model into the page and only sets watts to W/m^2.

A 2D model has no heat spreading in the third direction, so a compact source
runs hotter here than in the 3D solve. Use it to compare stacks and layouts.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from thermalsim.materials import Material
from thermalsim.matlib import library

MM = 1e-3
SIDES = ("top", "bottom", "left", "right")


@dataclass
class Rect:
    name: str
    x: float
    z: float
    width: float
    height: float
    material: str = "silicon"
    power: float = 0.0


@dataclass
class Edge:
    """Cooling on one side of the model: heat transfer coefficient, held temperature, or insulated."""

    kind: str = "insulated"  # 'insulated', 'convection' or 'temperature'
    value: float = 0.0  # W/m^2K for convection, Celsius for temperature


@dataclass
class Model2D:
    rects: list[Rect] = field(default_factory=list)
    depth: float = 10.0
    ambient_c: float = 25.0
    cell: float = 0.1
    edges: dict[str, Edge] = field(default_factory=lambda: {
        "top": Edge("convection", 10.0), "bottom": Edge("temperature", 25.0),
        "left": Edge(), "right": Edge()})
    custom: list[dict] = field(default_factory=list)  # materials that travel with the model

    def custom_materials(self) -> dict[str, Material]:
        return {item["name"]: Material(**{k: tuple(v) if isinstance(v, list) else v for k, v in item.items()})
                for item in self.custom}

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Model2D:
        data = dict(data)
        data["rects"] = [Rect(**r) for r in data.get("rects", [])]
        if "edges" in data:
            data["edges"] = {side: Edge(**e) for side, e in data["edges"].items()}
        return cls(**data)


@dataclass
class Result2D:
    x_edges: np.ndarray  # mm
    z_edges: np.ndarray  # mm
    celsius: np.ndarray  # (nx, nz), NaN in air
    ids: np.ndarray
    qx: np.ndarray  # W/m^2
    qz: np.ndarray
    maxima: dict[str, float]
    power_w: float
    heat_out_w: float


def _axis(planes, cell: float) -> np.ndarray:
    ordered = np.unique(np.round(np.array(planes, float), 9))
    out = [ordered[:1]]
    for left, right in zip(ordered[:-1], ordered[1:]):
        pieces = max(1, int(np.ceil((right - left) / cell - 1e-9)))
        out.append(np.linspace(left, right, pieces + 1)[1:])
    return np.concatenate(out)


def solve(model: Model2D, materials=None) -> Result2D:
    materials = {**library(), **model.custom_materials(), **(materials or {})}
    if not model.rects:
        raise ValueError("Draw at least one rectangle first")
    if model.cell <= 0 or model.depth <= 0:
        raise ValueError("Cell size and depth must be positive")
    for rect in model.rects:
        if rect.width <= 0 or rect.height <= 0 or rect.power < 0:
            raise ValueError(f"{rect.name}: size must be positive and power not negative")
        if rect.material not in materials:
            raise KeyError(f"{rect.name}: unknown material '{rect.material}'")
    names = [r.name for r in model.rects]
    repeated = sorted({n for n in names if names.count(n) > 1})
    if repeated:
        raise ValueError(f"Rectangle names must be unique; repeated: {', '.join(repeated)}")
    x = _axis([v for r in model.rects for v in (r.x, r.x + r.width)], model.cell)
    z = _axis([v for r in model.rects for v in (r.z, r.z + r.height)], model.cell)
    nx, nz = len(x) - 1, len(z) - 1
    if nx * nz > 600_000:
        raise ValueError(f"{nx * nz} cells is too many; use a larger cell size")
    cx, cz = 0.5 * (x[:-1] + x[1:]), 0.5 * (z[:-1] + z[1:])
    ids = np.full((nx, nz), -1)
    for index, r in enumerate(model.rects):
        ids[np.ix_((cx > r.x) & (cx < r.x + r.width), (cz > r.z) & (cz < r.z + r.height))] = index
    solid = ids >= 0
    dx, dz, depth = np.diff(x) * MM, np.diff(z) * MM, model.depth * MM
    kx, kz, power = np.zeros((nx, nz)), np.zeros((nx, nz)), np.zeros((nx, nz))
    area = np.outer(dx, dz)
    for index, r in enumerate(model.rects):
        mask = ids == index
        if not mask.any():
            if r.power > 0:
                raise ValueError(f"{r.name} is completely covered, so its power has nowhere to go")
            continue
        conductivity = materials[r.material].conductivity()
        kx[mask], kz[mask] = conductivity[0], conductivity[2]
        power[mask] = r.power * area[mask] / area[mask].sum()

    n = int(solid.sum())
    dof = np.full((nx, nz), -1)
    dof[solid] = np.arange(n)
    rows, cols, data = [], [], []
    diagonal, rhs = np.zeros(n), power[solid].copy()

    with np.errstate(divide="ignore", invalid="ignore"):
        gx = depth * dz[None, :] / (dx[:-1, None] / (2 * kx[:-1]) + dx[1:, None] / (2 * kx[1:]))
        gz = depth * dx[:, None] / (dz[None, :-1] / (2 * kz[:, :-1]) + dz[None, 1:] / (2 * kz[:, 1:]))
    for g, a, b in ((gx, dof[:-1], dof[1:]), (gz, dof[:, :-1], dof[:, 1:])):
        both = (a >= 0) & (b >= 0)
        left, right, value = a[both], b[both], g[both]
        rows += [left, right]
        cols += [right, left]
        data += [-value, -value]
        np.add.at(diagonal, left, value)
        np.add.at(diagonal, right, value)

    # Outer faces of the bounding box take the side's cooling condition.
    boundaries = []
    for side, cells, k, half, faces in (
        ("left", dof[0, :], kx[0, :], dx[0] / 2, dz), ("right", dof[-1, :], kx[-1, :], dx[-1] / 2, dz),
        ("bottom", dof[:, 0], kz[:, 0], dz[0] / 2, dx), ("top", dof[:, -1], kz[:, -1], dz[-1] / 2, dx),
    ):
        edge = model.edges.get(side, Edge())
        use = cells >= 0
        if edge.kind == "insulated" or not use.any():
            continue
        face_area = faces[use] * depth
        if edge.kind == "temperature":
            g, reference = k[use] * face_area / half, edge.value
        elif edge.kind == "convection":
            if edge.value <= 0:
                continue
            g, reference = face_area / (1.0 / edge.value + half / k[use]), model.ambient_c
        else:
            raise ValueError(f"Unknown cooling type '{edge.kind}'")
        np.add.at(diagonal, cells[use], g)
        np.add.at(rhs, cells[use], g * reference)
        boundaries.append((cells[use], g, reference))
    if not boundaries:
        raise RuntimeError("No side of the model is cooled. Set a held temperature or convection.")

    rows.append(np.arange(n))
    cols.append(np.arange(n))
    data.append(diagonal)
    matrix = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
    with np.errstate(all="ignore"):
        temperature = np.atleast_1d(spsolve(matrix, rhs))
    heat_out = float(sum(np.sum(g * (temperature[cells] - ref)) for cells, g, ref in boundaries))
    total = float(power.sum())
    # An island with no path to a cooled side makes the system singular.
    if not np.all(np.isfinite(temperature)) or abs(heat_out - total) > 1e-6 * max(total, 1.0):
        raise RuntimeError("Some part is not connected to any cooled side. Check for gaps between rectangles.")

    celsius = np.full((nx, nz), np.nan)
    celsius[solid] = temperature
    from thermalsim.render import cell_flux

    qx, qz = cell_flux(x * MM, z * MM, celsius, kx, kz)
    maxima = {r.name: float(celsius[ids == i].max()) for i, r in enumerate(model.rects) if (ids == i).any()}
    return Result2D(x, z, celsius, ids, qx, qz, maxima, total, heat_out)


def from_package(package, *, at: float | None = None, ambient_c: float = 25.0) -> Model2D:
    """The x-z cross-section of a package at depth `at` (mm, default: middle)."""
    cut = (package.depth / 2 if at is None else at) * MM
    order = sorted(range(len(package.solids)), key=lambda i: (package.solids[i].priority, i))
    crossed = [package.solids[i] for i in order
               if package.solids[i].origin[1] <= cut <= package.solids[i].origin[1] + package.solids[i].size[1]]
    die_depths = [s.size[1] for s in crossed if s.power > 0]
    depth = max(die_depths, default=package.depth * MM)
    rects = [Rect(s.name.split(".", 1)[-1], round(s.origin[0] / MM, 6), round(s.origin[2] / MM, 6),
                  round(s.size[0] / MM, 6), round(s.size[2] / MM, 6), s.material, round(s.power, 6))
             for s in crossed]
    face = "top" if package.case_side == "top" else "bottom"
    edges = {side: Edge() for side in SIDES}
    edges[face] = Edge("temperature", ambient_c)
    seen: dict[str, int] = {}
    for rect in rects:
        seen[rect.name] = seen.get(rect.name, 0) + 1
        if seen[rect.name] > 1:
            rect.name = f"{rect.name}_{seen[rect.name]}"
    used = {r.material for r in rects}
    custom = [asdict(m) for name, m in package.materials.items() if name in used]
    return Model2D(rects, depth=round(depth / MM, 6), ambient_c=ambient_c,
                   cell=max(round(package.width / 200, 3), 0.01), edges=edges, custom=custom)
