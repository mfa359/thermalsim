"""Cartesian mesh snapped to every solid face.

Thin layers stay one cell thick. Gaps larger than max_cell are split so the
grid can still resolve gradients in bulky parts. Cell centers pick the solid
with the highest priority, and a later object wins a tie.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from thermalsim.materials import Material, pcb_conductivity
from thermalsim.objects import PCB, Opening, Solid

_SIDES = ("+x", "-x", "+y", "-y", "+z", "-z")


@dataclass
class Face:
    """One exposed face of a solid cell."""

    dof: int
    area: float
    object_id: int
    side: str
    family: str
    dest: str
    k_over_half: float
    emissivity: float
    heatsink: bool
    h: float = 0.0
    h_rad: float = 0.0
    extra_g: float = 0.0
    tref: float = 0.0
    g_used: float = 0.0
    ref_mode: str = "none"
    ref_value: float = 0.0


@dataclass
class Mesh:
    x_edges: np.ndarray
    y_edges: np.ndarray
    z_edges: np.ndarray
    object_id: np.ndarray
    dof: np.ndarray
    kx: np.ndarray
    ky: np.ndarray
    kz: np.ndarray
    rho: np.ndarray
    cp: np.ndarray
    emissivity: np.ndarray
    contact_r: np.ndarray
    power: np.ndarray
    sources: list[Solid]
    faces: list[Face]
    n_dof: int
    fluid_volume: float
    gravity: tuple[float, float, float]
    cell_volume: np.ndarray = field(repr=False)
    sinks: list = field(default_factory=list, repr=False)
    solver_cache: dict = field(default_factory=dict, repr=False)
    arrays: object = field(default=None, repr=False)  # solver.FaceArrays

    @property
    def shape(self) -> tuple[int, int, int]:
        return tuple(self.object_id.shape)  # type: ignore[return-value]

    @property
    def n_cells(self) -> int:
        return int(self.object_id.size)

    @property
    def n_solid(self) -> int:
        return int(self.n_dof)


def _unique(values: list[float], tol: float = 1e-9) -> np.ndarray:
    ordered = np.array(sorted(values), dtype=float)
    if ordered.size == 0:
        return ordered
    kept = [float(ordered[0])]
    for value in ordered[1:]:
        if value - kept[-1] > tol:
            kept.append(float(value))
    return np.array(kept, dtype=float)


def _subdivide(edges: np.ndarray, max_cell: float) -> np.ndarray:
    out = [float(edges[0])]
    for left, right in zip(edges[:-1], edges[1:]):
        span = right - left
        pieces = max(1, int(np.ceil(span / max_cell - 1e-12)))
        step = span / pieces
        for index in range(1, pieces + 1):
            out.append(left + step * index)
    return np.array(out, dtype=float)


def _axis_edges(length: float, planes: list[float], max_cell: float, fine=()) -> np.ndarray:
    """fine holds (low, high, cell) intervals that need a smaller cell."""
    planes = [*planes, *(v for low, high, _ in fine for v in (low, high))]
    inside = [plane for plane in planes if 1e-12 < plane < length - 1e-12]
    edges = _unique([0.0, length, *inside])
    out = [edges[:1]]
    for left, right in zip(edges[:-1], edges[1:]):
        middle = 0.5 * (left + right)
        cell = min([max_cell, *(c for low, high, c in fine if low <= middle <= high)])
        out.append(_subdivide(np.array([left, right]), cell)[1:])
    return np.concatenate(out)


def _family(side: str, gravity: tuple[float, float, float]) -> str:
    normals = {
        "+x": np.array([1.0, 0.0, 0.0]),
        "-x": np.array([-1.0, 0.0, 0.0]),
        "+y": np.array([0.0, 1.0, 0.0]),
        "-y": np.array([0.0, -1.0, 0.0]),
        "+z": np.array([0.0, 0.0, 1.0]),
        "-z": np.array([0.0, 0.0, -1.0]),
    }
    direction = np.array(gravity, dtype=float)
    norm = np.linalg.norm(direction)
    if norm == 0:
        raise ValueError("Gravity vector must be non-zero")
    direction = direction / norm
    dot = float(np.dot(normals[side], direction))
    if abs(dot) <= 0.5:
        return "vertical"
    if dot < 0:
        return "up"
    return "down"


def _contains(centers: tuple[np.ndarray, np.ndarray, np.ndarray], solid: Solid) -> np.ndarray:
    xc, yc, zc = centers
    if hasattr(solid, "contains"):
        return solid.contains(centers)
    x0, y0, z0 = solid.origin
    x1, y1, z1 = (x0 + solid.size[0], y0 + solid.size[1], z0 + solid.size[2])
    tol = 1e-12
    return (
        (xc[:, None, None] >= x0 - tol)
        & (xc[:, None, None] <= x1 + tol)
        & (yc[None, :, None] >= y0 - tol)
        & (yc[None, :, None] <= y1 + tol)
        & (zc[None, None, :] >= z0 - tol)
        & (zc[None, None, :] <= z1 + tol)
    )


def _add_faces_on_side(
    faces: list[Face],
    *,
    dof: np.ndarray,
    ii: np.ndarray,
    jj: np.ndarray,
    kk: np.ndarray,
    side: str,
    external: bool,
    dx: np.ndarray,
    dy: np.ndarray,
    dz: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    kz: np.ndarray,
    emissivity: np.ndarray,
    object_id: np.ndarray,
    sources: list[Solid],
    z_edges: np.ndarray,
    gravity: tuple[float, float, float],
    dirichlet_sides: dict[str, float] | None,
) -> None:
    from thermalsim.objects import Heatsink

    dirichlet_sides = dirichlet_sides or {}
    family = _family(side, gravity)
    for i, j, k in zip(ii.tolist(), jj.tolist(), kk.tolist()):
        if side in ("+x", "-x"):
            area = float(dy[j] * dz[k])
            k_over_half = float(kx[i, j, k] / (dx[i] / 2.0))
        elif side in ("+y", "-y"):
            area = float(dx[i] * dz[k])
            k_over_half = float(ky[i, j, k] / (dy[j] / 2.0))
        else:
            area = float(dx[i] * dy[j])
            k_over_half = float(kz[i, j, k] / (dz[k] / 2.0))
        oid = int(object_id[i, j, k])
        heatsink = False
        source = sources[oid]
        if isinstance(source, Heatsink) and source.fins is not None and side == "+z":
            top = source.origin[2] + source.size[2]
            if abs(float(z_edges[k + 1]) - top) <= 1e-8:
                heatsink = True
        if external and side in dirichlet_sides:
            dest = "dirichlet"
            tref = float(dirichlet_sides[side])
        elif external:
            dest = "ambient"
            tref = 0.0
        else:
            dest = "internal"
            tref = 0.0
        faces.append(
            Face(
                dof=int(dof[i, j, k]),
                area=area,
                object_id=oid,
                side=side,
                family=family,
                dest=dest,
                k_over_half=k_over_half,
                emissivity=float(emissivity[i, j, k]),
                heatsink=heatsink,
                tref=tref,
            )
        )


def build_mesh(
    domain: tuple[float, float, float],
    solids: list[Solid],
    materials: dict[str, Material],
    *,
    max_cell: float,
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
    dirichlet_sides: dict[str, float] | None = None,
    cell_budget: int = 400_000,
    refinements: list | None = None,
) -> Mesh:
    if max_cell <= 0:
        raise ValueError("max_cell must be positive")
    if any(length <= 0 for length in domain):
        raise ValueError("Domain size must be positive")
    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    for solid in solids:
        xs.extend((solid.origin[0], solid.origin[0] + solid.size[0]))
        ys.extend((solid.origin[1], solid.origin[1] + solid.size[1]))
        zs.extend((solid.origin[2], solid.origin[2] + solid.size[2]))
        for axis, values in enumerate(getattr(solid, "grid_planes", ())):
            (xs, ys, zs)[axis].extend(solid.origin[axis] + v for v in values
                                      if 0 < v < solid.size[axis])
    x_edges, y_edges, z_edges = (
        _axis_edges(domain[a], planes, max_cell,
                    [(low[a], high[a], cell) for (low, high), cell in (refinements or [])])
        for a, planes in enumerate((xs, ys, zs))
    )
    nx, ny, nz = len(x_edges) - 1, len(y_edges) - 1, len(z_edges) - 1
    if nx * ny * nz > cell_budget:
        raise ValueError(
            f"Mesh has {nx * ny * nz} cells, above the budget of {cell_budget}. "
            "Increase max_cell or cell_budget."
        )
    dx = np.diff(x_edges)
    dy = np.diff(y_edges)
    dz = np.diff(z_edges)
    centers = (x_edges[:-1] + 0.5 * dx, y_edges[:-1] + 0.5 * dy, z_edges[:-1] + 0.5 * dz)
    object_id = np.full((nx, ny, nz), -1, dtype=int)
    priority = np.full((nx, ny, nz), -10**9, dtype=int)
    order = np.full((nx, ny, nz), -1, dtype=int)
    for index, solid in enumerate(solids):
        mask = _contains(centers, solid)
        take = mask & ((solid.priority > priority) | ((solid.priority == priority) & (index >= order)))
        object_id[take] = index
        priority[take] = solid.priority
        order[take] = index
    for index, solid in enumerate(solids):
        if isinstance(solid, Opening):
            object_id[object_id == index] = -1

    kx = np.zeros((nx, ny, nz))
    ky = np.zeros((nx, ny, nz))
    kz = np.zeros((nx, ny, nz))
    rho = np.zeros((nx, ny, nz))
    cp = np.zeros((nx, ny, nz))
    emissivity = np.zeros((nx, ny, nz))
    contact_r = np.zeros((nx, ny, nz))
    power = np.zeros((nx, ny, nz))
    pcb_k: dict[int, tuple[float, float, float]] = {}
    for index, solid in enumerate(solids):
        if isinstance(solid, Opening):
            continue
        material = materials.get(solid.material)
        if material is None:
            raise KeyError(f"{solid.name}: unknown material '{solid.material}'")
        material.validate()
        if isinstance(solid, PCB):
            copper_k = materials.get("copper")
            if copper_k is None:
                raise KeyError("PCB homogenization needs a 'copper' material in the library")
            layers = tuple((layer.coverage, layer.thickness) for layer in solid.copper)
            pcb_k[index] = pcb_conductivity(
                solid.size[2], material.conductivity(), copper_k.conductivity()[0], layers
            )
    for index, solid in enumerate(solids):
        mask = object_id == index
        if not np.any(mask):
            if solid.power > 0 and not _power_on_junction(solid):
                raise ValueError(f"{solid.name} has power but no mesh cells. Check overlap and refine the grid.")
            continue
        material = materials[solid.material]
        if isinstance(solid, PCB) and solid.copper_map is not None:
            kx[mask], ky[mask], kz[mask], rho[mask], cp[mask] = solid.copper_map.properties(
                solid, material, materials["copper"], x_edges, y_edges, mask
            )
        else:
            kx[mask], ky[mask], kz[mask] = pcb_k[index] if index in pcb_k else material.conductivity()
            rho[mask] = material.rho
            cp[mask] = material.cp
        emissivity[mask] = material.emissivity
        contact_r[mask] = solid.contact_resistance
        volumetric = solid.power > 0 and not _power_on_junction(solid)
        if volumetric:
            volumes = (dx[:, None, None] * dy[None, :, None] * dz[None, None, :])[mask]
            power[mask] = solid.power * volumes / volumes.sum()

    solid_mask = object_id >= 0
    dof = np.full((nx, ny, nz), -1, dtype=int)
    dof[solid_mask] = np.arange(int(solid_mask.sum()))
    cell_volume = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    fluid_volume = float(cell_volume[~solid_mask].sum()) if np.any(~solid_mask) else 0.0

    faces: list[Face] = []
    _collect_faces(
        faces,
        dof=dof,
        dx=dx,
        dy=dy,
        dz=dz,
        kx=kx,
        ky=ky,
        kz=kz,
        emissivity=emissivity,
        object_id=object_id,
        sources=solids,
        z_edges=z_edges,
        gravity=gravity,
        dirichlet_sides=dirichlet_sides,
    )
    return Mesh(
        x_edges=x_edges,
        y_edges=y_edges,
        z_edges=z_edges,
        object_id=object_id,
        dof=dof,
        kx=kx,
        ky=ky,
        kz=kz,
        rho=rho,
        cp=cp,
        emissivity=emissivity,
        contact_r=contact_r,
        power=power,
        sources=solids,
        faces=faces,
        n_dof=int(solid_mask.sum()),
        fluid_volume=fluid_volume,
        gravity=gravity,
        cell_volume=cell_volume,
    )


def _power_on_junction(solid: Solid) -> bool:
    from thermalsim.objects import Component

    return isinstance(solid, Component) and (solid.theta_jc is not None or solid.theta_jb is not None)


def _where2(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return np.where(mask)


def _where_fixed(kind: str, dof: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nx, ny, nz = dof.shape
    if kind == "y+":
        ii, kk = np.where(dof[:, -1, :] >= 0)
        return ii, np.full(ii.shape, ny - 1), kk
    if kind == "y-":
        ii, kk = np.where(dof[:, 0, :] >= 0)
        return ii, np.zeros(ii.shape, dtype=int), kk
    if kind == "z+":
        ii, jj = np.where(dof[:, :, -1] >= 0)
        return ii, jj, np.full(ii.shape, nz - 1)
    if kind == "z-":
        ii, jj = np.where(dof[:, :, 0] >= 0)
        return ii, jj, np.zeros(ii.shape, dtype=int)
    raise AssertionError(kind)


def _where3(mask: np.ndarray, shift: str | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ii, jj, kk = np.where(mask)
    if shift == "i":
        ii = ii + 1
    elif shift == "j":
        jj = jj + 1
    elif shift == "k":
        kk = kk + 1
    return ii, jj, kk


def _collect_faces(faces: list[Face], **kwargs) -> None:
    dof = kwargs["dof"]
    nx, ny, nz = dof.shape
    specs: list[tuple[str, bool, np.ndarray, np.ndarray, np.ndarray]] = [
        ("+x", True, np.full(int(np.sum(dof[-1] >= 0)), nx - 1), *_where2(dof[-1] >= 0)),
        ("-x", True, np.zeros(int(np.sum(dof[0] >= 0)), dtype=int), *_where2(dof[0] >= 0)),
        ("+y", True, *_where_fixed("y+", dof)),
        ("-y", True, *_where_fixed("y-", dof)),
        ("+z", True, *_where_fixed("z+", dof)),
        ("-z", True, *_where_fixed("z-", dof)),
        ("+x", False, *_where3((dof[:-1] >= 0) & (dof[1:] < 0), None)),
        ("-x", False, *_where3((dof[1:] >= 0) & (dof[:-1] < 0), "i")),
        ("+y", False, *_where3((dof[:, :-1, :] >= 0) & (dof[:, 1:, :] < 0), None)),
        ("-y", False, *_where3((dof[:, 1:, :] >= 0) & (dof[:, :-1, :] < 0), "j")),
        ("+z", False, *_where3((dof[:, :, :-1] >= 0) & (dof[:, :, 1:] < 0), None)),
        ("-z", False, *_where3((dof[:, :, 1:] >= 0) & (dof[:, :, :-1] < 0), "k")),
    ]
    for side, external, ii, jj, kk in specs:
        if len(ii) == 0:
            continue
        _add_faces_on_side(faces, ii=ii, jj=jj, kk=kk, side=side, external=external, **kwargs)
