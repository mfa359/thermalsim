"""Package thermal metrics under JEDEC-style conditions.

theta_ja  JESD51-2 / -6   package on a test board in still or moving air
theta_jb  JESD51-8        board clamped to a cold ring, package top insulated
theta_jc  (ideal)         case face (package.case_side) held cold, all else insulated
psi_jt, psi_jb            from the theta_ja run
zth                       transient response of junction temperature to a power step

These follow the geometry and boundary conditions of the standards closely
enough to compare designs. They are not a substitute for measured values:
convection uses correlations, theta_jc uses an ideal cold surface, and the test
chamber is not meshed. Junction temperature is the hottest active-layer cell.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import diags
from scipy.sparse.linalg import splu

from thermalsim import compute
from thermalsim.materials import pcb_conductivity
from thermalsim.objects import PCB, Block, CopperLayer
from thermalsim.packages import MM, Package
from thermalsim.project import Project
from thermalsim.solver import _assemble, build_junctions, conduction_pairs

BOARD_THICKNESS = 1.6  # mm
EXPOSED_PAD_VIAS = 0.02  # plated copper area fraction under an exposed pad

# (coverage, foil) for the JEDEC test boards; top and bottom signal layers are sparse.
JEDEC_2S2P = (CopperLayer(0.2, 70e-6), CopperLayer(0.95, 35e-6),
              CopperLayer(0.95, 35e-6), CopperLayer(0.2, 70e-6))
JEDEC_1S0P = (CopperLayer(0.2, 70e-6),)


def default_cell(package: Package) -> float:
    """Finest in-plane cell in mm when none is given."""
    return max(min(package.width, package.depth) / 24, 0.2)


@dataclass
class TestBoard:
    """width and depth default to JESD51-7: 76.2 x 76.2 mm below 27 mm packages, else 101.5 x 114.5."""

    width: float | None = None
    depth: float | None = None
    copper: tuple[CopperLayer, ...] = JEDEC_2S2P
    via_fraction: float = 0.0  # plated via area fraction under the package

    def size_for(self, package: Package) -> tuple[float, float]:
        large = max(package.width, package.depth) > 27
        width = self.width or (101.5 if large else 76.2)
        depth = self.depth or (114.5 if large else 76.2)
        if width <= package.width or depth <= package.depth:
            raise ValueError("The test board must be larger than the package")
        return width, depth


def board_model(package: Package, board: TestBoard = TestBoard(), *, ambient_c: float = 25.0,
                cell: float | None = None, gap: float = 6.0) -> Project:
    """A Project holding the package centred on a test board."""
    width, depth = board.size_for(package)
    z_board = gap
    z_top = z_board + BOARD_THICKNESS
    size = ((width + 2 * gap) * MM, (depth + 2 * gap) * MM, (z_top + package.height + gap) * MM)
    cell = cell or default_cell(package)
    project = Project(size, ambient_c=ambient_c, max_cell=max(4.0, cell) * MM, name=package.name)
    project.materials.update(package.materials)
    project.add(PCB("board", (gap * MM, gap * MM, z_board * MM),
                    (width * MM, depth * MM, BOARD_THICKNESS * MM), "fr4", copper=board.copper))
    x0 = gap + (width - package.width) / 2
    y0 = gap + (depth - package.depth) / 2
    fraction = board.via_fraction
    area = (0.0, 0.0, package.width, package.depth)
    if package.via_pad and board.via_fraction == 0:
        fraction, area = EXPOSED_PAD_VIAS, package.via_pad  # JESD51-5
    if fraction > 0:
        fr4 = project.materials["fr4"]
        layers = tuple((layer.coverage, layer.thickness) for layer in board.copper)
        kx, ky, kz = pcb_conductivity(BOARD_THICKNESS * MM, fr4.conductivity(), 385.0, layers)
        project.materials["via_field"] = dataclasses.replace(
            fr4, name="via_field", k=(kx, ky, (1 - fraction) * kz + fraction * 385.0))
        project.add(Block("vias", ((x0 + area[0]) * MM, (y0 + area[1]) * MM, z_board * MM),
                          (area[2] * MM, area[3] * MM, BOARD_THICKNESS * MM), "via_field", priority=25))
    shift = np.array([x0, y0, z_top]) * MM
    for solid in package.solids:
        placed = copy.copy(solid)
        placed.origin = tuple(float(v) for v in np.array(solid.origin) + shift)
        project.add(placed)
    margin = 0.15 * max(package.width, package.depth)
    project.refine((((x0 - margin) * MM, (y0 - margin) * MM, z_board * MM),
                    ((x0 + package.width + margin) * MM, (y0 + package.depth + margin) * MM,
                     (z_top + package.height) * MM)), cell * MM)
    return project


@dataclass
class Metric:
    name: str
    value: float  # K/W
    junction_c: float
    reference_c: float
    power_w: float
    project: Project = field(repr=False, default=None)


def _junction_c(project: Project, package: Package) -> tuple[float, str]:
    best, die = -np.inf, ""
    for name, solids in package.active.items():
        for solid in solids:
            stats = project.result.objects.get(solid)
            if stats and stats.maximum - 273.15 > best:
                best, die = stats.maximum - 273.15, name
    if not die:
        raise RuntimeError("No die cells were meshed; use a smaller cell size")
    return best, die


def _surface_c(project: Project, x: float, y: float, z: float) -> float:
    """Temperature of the solid cell just below height z at (x, y), in metres."""
    mesh = project.mesh
    i = int(np.clip(np.searchsorted(mesh.x_edges, x) - 1, 0, mesh.shape[0] - 1))
    j = int(np.clip(np.searchsorted(mesh.y_edges, y) - 1, 0, mesh.shape[1] - 1))
    column = project.result.temperature[i, j, mesh.z_edges[:-1] < z - 1e-9]
    solid = column[~np.isnan(column)]
    if solid.size == 0:
        raise RuntimeError("No solid under the probe point")
    return float(solid[-1]) - 273.15


def _probe_points(project: Project, package: Package):
    board = project.objects[0]
    board_top = board.origin[2] + board.size[2]
    x0 = min(o.origin[0] for o in project.objects if o.name.startswith(f"{package.name}."))
    y0 = min(o.origin[1] for o in project.objects if o.name.startswith(f"{package.name}."))
    centre = (x0 + package.width * MM / 2, y0 + package.depth * MM / 2)
    top = (*centre, board_top + package.height * MM)
    edge = (x0 - 0.5 * MM, centre[1], board_top)
    return top, edge


def theta_ja(package: Package, velocity: float = 0.0, *, board: TestBoard = TestBoard(),
             ambient_c: float = 25.0, cell: float | None = None) -> dict[str, Metric]:
    """Return theta_ja, psi_jt and psi_jb. velocity is the air speed in m/s (0 = still air)."""
    project = board_model(package, board, ambient_c=ambient_c, cell=cell)
    options = dict(air="ambient")
    if velocity > 0:
        options["volume_flow"] = velocity * project.size[1] * project.size[2]
    project.solve(**options)
    tj, _die = _junction_c(project, package)
    top, edge = _probe_points(project, package)
    power = package.power
    values = {"theta_ja": ambient_c, "psi_jt": _surface_c(project, *top), "psi_jb": _surface_c(project, *edge)}
    return {name: Metric(name, (tj - ref) / power, tj, ref, power, project) for name, ref in values.items()}


def theta_jb(package: Package, *, board: TestBoard = TestBoard(), cell: float | None = None,
             cold_c: float = 25.0) -> Metric:
    project = board_model(package, board, ambient_c=cold_c, cell=cell)
    board_solid = project.objects[0]
    # Cold ring: the outer 6 mm of the board, both faces.
    ring = 6.0 * MM
    project.hold_temperature("board", cold_c, outside=(
        (board_solid.origin[0] + ring, board_solid.origin[1] + ring),
        (board_solid.origin[0] + board_solid.size[0] - ring, board_solid.origin[1] + board_solid.size[1] - ring)))
    project.solve(convection=("fixed", 0.0), radiation=False)
    tj, _die = _junction_c(project, package)
    _top, edge = _probe_points(project, package)
    tb = _surface_c(project, *edge)
    return Metric("theta_jb", (tj - tb) / package.power, tj, tb, package.power, project)


def _top_cold_model(package: Package, cold_c: float, cell: float | None) -> Project:
    cell = cell or default_cell(package)
    size = (package.width * MM, package.depth * MM, package.height * MM)
    project = Project(size, ambient_c=cold_c, max_cell=cell * MM, name=package.name)
    project.materials.update(package.materials)
    for solid in package.solids:
        project.add(copy.copy(solid))
    return project


def theta_jc(package: Package, *, cell: float | None = None, cold_c: float = 25.0) -> Metric:
    project = _top_cold_model(package, cold_c, cell)
    face = "+z" if package.case_side == "top" else "-z"
    project.solve(dirichlet_sides={face: cold_c}, convection=("fixed", 0.0), radiation=False)
    tj, _die = _junction_c(project, package)
    return Metric("theta_jc", (tj - cold_c) / package.power, tj, cold_c, package.power, project)


def zth(package: Package, *, t_end: float = 100.0, t_start: float = 1e-5, points_per_decade: int = 10,
        cell: float | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Junction-to-case transient impedance: (time s, Zth K/W) for a power step at t = 0."""
    project = _top_cold_model(package, 25.0, cell)
    face = "+z" if package.case_side == "top" else "-z"
    options = dict(dirichlet_sides={face: 25.0}, convection=("fixed", 0.0), radiation=False)
    project.solve(**options)
    mesh = project.mesh
    pairs = conduction_pairs(mesh)
    junctions = build_junctions(mesh, [])
    from thermalsim.solver import FlowState

    still = FlowState(0.0, 0.0, 1006.0, None, None, "+x", 0.0)
    matrix, rhs = _assemble(mesh, pairs, junctions, None, still, 298.15, 298.15, dt=None, t_old=None)
    solid = mesh.dof >= 0
    capacity = (mesh.rho * mesh.cp * mesh.cell_volume)[solid]
    source = rhs - matrix @ np.full(mesh.n_dof, 298.15)  # driving power only, rise above the case
    probes = np.concatenate([
        mesh.dof[mesh.object_id == index].ravel()
        for index, obj in enumerate(mesh.sources)
        if any(obj.name in names for names in package.active.values())
    ])
    decades = int(np.ceil(np.log10(t_end / t_start) - 1e-9))
    times, values = [], []
    rise = np.zeros(mesh.n_dof)
    now = 0.0
    for decade in range(decades):
        low = 0.0 if decade == 0 else t_start * 10**decade
        high = min(t_start * 10 ** (decade + 1), t_end)
        # A fixed step inside each decade, so one factorisation serves it.
        steps = points_per_decade * 2
        dt = (high - low) / steps
        solve = splu((matrix + diags(capacity / dt)).tocsc()).solve
        for _ in range(steps):
            rise = solve(source + capacity / dt * rise)
            now += dt
            times.append(now)
            values.append(float(rise[probes].max()) / package.power)
    return np.array(times), np.array(values)


def _case(kind: str, package: Package, velocity: float, board: TestBoard, cell) -> dict[str, float]:
    """One independent run, returning plain numbers so it can cross processes."""
    if kind == "ja":
        return {name: metric.value for name, metric in
                theta_ja(package, velocity, board=board, cell=cell).items()}
    if kind == "jb":
        return {"theta_jb": theta_jb(package, board=board, cell=cell).value}
    return {"theta_jc": theta_jc(package, cell=cell).value}


def characterise(package: Package, *, velocities=(0.0, 1.0, 2.0), cell: float | None = None,
                 board: TestBoard = TestBoard()) -> dict[str, float]:
    """All steady metrics in K/W. Runs cases in parallel after compute.set_resources."""
    cases = [("ja", package, velocity, board, cell) for velocity in velocities]
    cases += [("jb", package, 0.0, board, cell), ("jc", package, 0.0, board, cell)]
    results = compute.run_cases(_case, cases)
    out = {}
    for index, (velocity, values) in enumerate(zip(velocities, results)):
        label = "still air" if velocity == 0 else f"{velocity:g} m/s"
        out[f"theta_ja ({label})"] = values["theta_ja"]
        if index == 0:
            out["psi_jt"], out["psi_jb"] = values["psi_jt"], values["psi_jb"]
    out.update(results[-2])
    out.update(results[-1])
    return out
