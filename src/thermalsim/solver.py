"""Finite-volume conduction with compact junctions and a lumped air node.

Solid cells conduct. Solid/fluid faces exchange heat by convection and
linearized radiation. Package junctions are extra nodes. In an enclosure the
air is one well-mixed temperature; flow through it carries enthalpy out.
"""

from __future__ import annotations

from concurrent.futures import CancelledError
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import LinearOperator, cg, spsolve

from thermalsim import compute
from thermalsim.airprops import air_at
from thermalsim.correlations import (
    h_fin_channel,
    h_mixed,
    heatsink_conductance,
    radiation_coefficient,
)
from thermalsim.mesh import Face, Mesh
from thermalsim.objects import PCB, Component, Fan, Heatsink
from thermalsim.results import ObjectTemperature, SolveResult


@dataclass
class Junction:
    name: str
    power: float
    links: list[tuple[int, float]]
    dof: int = -1


@dataclass
class FlowState:
    volume_flow: float
    mass_flow: float
    cp: float
    fan_flow: float | None
    fan_pressure: float | None
    axis: str
    bulk_velocity: float


def solve_model(
    mesh: Mesh,
    *,
    components: list[Component],
    fan: Fan | None,
    domain: tuple[float, float, float],
    ambient: float,
    pressure: float,
    air_mode: str,
    convection: str | tuple,
    radiation: bool,
    mass_flow: float | None,
    volume_flow: float | None,
    t_inlet: float,
    max_iter: int,
    tol: float,
    relaxation: float,
    dt: float | None = None,
    t_end: float | None = None,
    initial: float | None = None,
    store_fields: bool = False,
    verbose: bool = False,
    sinks: list | None = None,
    progress=None,
    stop=None,
) -> SolveResult:
    if stop is not None and stop():
        raise CancelledError()
    if air_mode not in ("ambient", "enclosure"):
        raise ValueError("air must be 'ambient' or 'enclosure'")
    fixed_h = _fixed_h(convection)
    coefficients_fixed = fixed_h is not None and not radiation
    flow = _flow_state(
        fan, mass_flow, volume_flow, pressure, t_inlet, domain, air_mode
    )
    junctions = build_junctions(mesh, components)
    n_zone = 1 if air_mode == "enclosure" else 0
    n = mesh.n_dof + len(junctions) + n_zone
    if n == 0:
        raise RuntimeError("The model has no temperatures to solve")
    zone = n - 1 if n_zone else None
    for offset, junction in enumerate(junctions):
        junction.dof = mesh.n_dof + offset
    pairs = conduction_pairs(mesh)
    # A sink is (cell dofs, conductance per dof, fixed temperature), for example coolant.
    mesh.sinks = list(sinks or [])
    if not mesh.sinks and not _has_anchor(mesh, air_mode, flow.mass_flow, fixed_h, radiation):
        raise RuntimeError(
            "The air has no path to a fixed temperature. Add cabinet walls, "
            "coolant flow, a fixed-temperature face, or use air='ambient'."
        )

    if dt is None:
        temperature = np.full(n, ambient)
        if coefficients_fixed:
            solved, delta = _one_iteration(
                mesh, pairs, junctions, temperature, t_old=None, dt=None, zone=zone, flow=flow,
                ambient=ambient, pressure=pressure, air_mode=air_mode, fixed_h=fixed_h,
                radiation=radiation, t_inlet=t_inlet,
            )
            if progress is not None:
                progress(1, delta, None)
            if stop is not None and stop():
                raise CancelledError()
            return _pack(mesh, solved, junctions, zone, flow, ambient, 1, True, t_inlet)
        temperature[: mesh.n_dof] += 5.0
        temperature, iterations, converged = _nonlinear_solve(
            mesh, pairs, junctions, temperature, t_old=None, dt=None, zone=zone, flow=flow,
            ambient=ambient, pressure=pressure, air_mode=air_mode, fixed_h=fixed_h,
            radiation=radiation, t_inlet=t_inlet, max_iter=max_iter, tol=tol,
            relaxation=relaxation, verbose=verbose, progress=progress, stop=stop,
        )
        return _pack(mesh, temperature, junctions, zone, flow, ambient, iterations, converged, t_inlet)

    if t_end is None or dt <= 0 or t_end <= 0:
        raise ValueError("Transient solves need dt > 0 and t_end > 0")
    n_steps = int(round(t_end / dt))
    if n_steps < 1 or abs(n_steps * dt - t_end) > 1e-6 * max(t_end, 1.0):
        raise ValueError("t_end must be an integer multiple of dt")
    start = ambient if initial is None else initial
    temperature = np.full(n, start)
    times = [0.0]
    means = [_object_means(mesh, _field(mesh, temperature))]
    junction_trace = [{junction.name: temperature[junction.dof] for junction in junctions}]
    air_trace = [temperature[zone] if zone is not None else np.nan]
    fields = [_field(mesh, temperature)] if store_fields else None
    total_iterations = 0
    converged = True
    inner_max = 1 if coefficients_fixed else max_iter
    for step in range(1, n_steps + 1):
        frozen = temperature.copy()
        guess = temperature.copy()
        step_converged = False
        iterations = 0
        delta = 0.0
        solved = temperature
        for _ in range(inner_max):
            if stop is not None and stop():
                raise CancelledError()
            iterations += 1
            solved, delta = _one_iteration(
                mesh, pairs, junctions, guess, t_old=frozen, dt=dt, zone=zone, flow=flow,
                ambient=ambient, pressure=pressure, air_mode=air_mode, fixed_h=fixed_h,
                radiation=radiation, t_inlet=t_inlet,
            )
            if coefficients_fixed or delta < tol:
                step_converged = True
                break
            guess = guess + relaxation * (solved - guess)
        temperature = solved
        total_iterations += iterations
        converged = converged and step_converged
        times.append(step * dt)
        means.append(_object_means(mesh, _field(mesh, temperature)))
        junction_trace.append({junction.name: temperature[junction.dof] for junction in junctions})
        air_trace.append(temperature[zone] if zone is not None else np.nan)
        if fields is not None:
            fields.append(_field(mesh, temperature))
        if verbose:
            print(f"t={step * dt:.4g} s  inner={iterations}  dT={delta:.4g} K")
        if progress is not None:
            progress(total_iterations, delta, step * dt)
        if stop is not None and stop():
            raise CancelledError()
    result = _pack(
        mesh,
        temperature,
        junctions,
        zone,
        flow,
        ambient,
        total_iterations,
        converged,
        t_inlet,
    )
    # Report the residual of the final backward-Euler interval. Storage can be
    # most of the input power during warm-up and varies cell by cell on PCBs.
    capacity = _heat_capacity(mesh, n, zone, t_inlet)
    result.balance_w -= float(capacity @ (temperature - frozen) / dt)
    result.times = np.array(times)
    names = means[0].keys()
    result.object_mean_history = {
        name: np.array([frame[name] for frame in means if name in frame]) for name in names
    }
    result.junction_history = {
        junction.name: np.array([frame[junction.name] for frame in junction_trace])
        for junction in junctions
    }
    result.air_history = np.array(air_trace)
    return result


def build_junctions(mesh: Mesh, components: list[Component]) -> list[Junction]:
    dx = np.diff(mesh.x_edges)
    dy = np.diff(mesh.y_edges)
    dz = np.diff(mesh.z_edges)
    xc = mesh.x_edges[:-1] + 0.5 * dx
    yc = mesh.y_edges[:-1] + 0.5 * dy
    zc = mesh.z_edges[:-1] + 0.5 * dz
    junctions: list[Junction] = []
    for component in components:
        if component.theta_jc is None and component.theta_jb is None:
            continue
        links: list[tuple[int, float]] = []
        if component.theta_jc is not None:
            links.extend(_case_links(mesh, component, dx, dy, dz))
        if component.theta_jb is not None:
            links.extend(_board_links(mesh, component, dx, dy, xc, yc, zc))
        junctions.append(Junction(component.name, component.power, links))
    return junctions


@np.errstate(divide="ignore")  # empty cells have k = 0 and are masked out
def conduction_pairs(mesh: Mesh) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dof = mesh.dof
    dx = np.diff(mesh.x_edges)
    dy = np.diff(mesh.y_edges)
    dz = np.diff(mesh.z_edges)
    chunks: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    def take(mask: np.ndarray, conductance: np.ndarray, left: np.ndarray, right: np.ndarray) -> None:
        if not np.any(mask):
            return
        chunks.append((left[mask].astype(int), right[mask].astype(int), conductance[mask].astype(float)))

    left, right = dof[:-1, :, :], dof[1:, :, :]
    area = dy[None, :, None] * dz[None, None, :]
    denom = (
        dx[:-1][:, None, None] / (2.0 * mesh.kx[:-1])
        + dx[1:][:, None, None] / (2.0 * mesh.kx[1:])
        + _interface_resistance(mesh.object_id[:-1, :, :], mesh.object_id[1:, :, :], mesh.contact_r[:-1], mesh.contact_r[1:])
    )
    take((left >= 0) & (right >= 0), area / denom, left, right)

    left, right = dof[:, :-1, :], dof[:, 1:, :]
    area = dx[:, None, None] * dz[None, None, :]
    denom = (
        dy[:-1][None, :, None] / (2.0 * mesh.ky[:, :-1])
        + dy[1:][None, :, None] / (2.0 * mesh.ky[:, 1:])
        + _interface_resistance(mesh.object_id[:, :-1, :], mesh.object_id[:, 1:, :], mesh.contact_r[:, :-1], mesh.contact_r[:, 1:])
    )
    take((left >= 0) & (right >= 0), area / denom, left, right)

    left, right = dof[:, :, :-1], dof[:, :, 1:]
    area = dx[:, None, None] * dy[None, :, None]
    denom = (
        dz[:-1][None, None, :] / (2.0 * mesh.kz[:, :, :-1])
        + dz[1:][None, None, :] / (2.0 * mesh.kz[:, :, 1:])
        + _interface_resistance(mesh.object_id[:, :, :-1], mesh.object_id[:, :, 1:], mesh.contact_r[:, :, :-1], mesh.contact_r[:, :, 1:])
    )
    take((left >= 0) & (right >= 0), area / denom, left, right)

    if not chunks:
        empty = np.array([], dtype=float)
        return empty.astype(int), empty.astype(int), empty
    return (
        np.concatenate([item[0] for item in chunks]),
        np.concatenate([item[1] for item in chunks]),
        np.concatenate([item[2] for item in chunks]),
    )


def _interface_resistance(left_id, right_id, left_r, right_r) -> np.ndarray:
    """Contact resistance belongs on the surface between two objects, not inside one object."""
    same = left_id == right_id
    return np.where(same, 0.0, left_r + right_r)


def _nonlinear_solve(
    mesh, pairs, junctions, temperature, *, t_old, dt, zone, flow, ambient, pressure,
    air_mode, fixed_h, radiation, t_inlet, max_iter, tol, relaxation, verbose, progress=None, stop=None,
):
    guess = temperature
    solved = temperature
    converged = False
    iterations = 0
    for iterations in range(1, max_iter + 1):
        solved, delta = _one_iteration(
            mesh, pairs, junctions, guess, t_old=t_old, dt=dt, zone=zone, flow=flow,
            ambient=ambient, pressure=pressure, air_mode=air_mode, fixed_h=fixed_h,
            radiation=radiation, t_inlet=t_inlet,
        )
        if verbose:
            print(f"iteration {iterations}: max |dT| = {delta:.4g} K")
        if progress is not None:
            progress(iterations, delta, None)
        if stop is not None and stop():
            raise CancelledError()
        if delta < tol:
            converged = True
            break
        guess = guess + relaxation * (solved - guess)
    return solved, iterations, converged


def _one_iteration(
    mesh, pairs, junctions, temperature, *, t_old, dt, zone, flow, ambient, pressure,
    air_mode, fixed_h, radiation, t_inlet,
):
    t_zone = float(temperature[zone]) if zone is not None else ambient
    _apply_face_coefficients(
        mesh, temperature, t_zone, flow, ambient, pressure, air_mode, fixed_h, radiation
    )
    matrix, rhs = _assemble(
        mesh, pairs, junctions, zone, flow, ambient, t_inlet, dt=dt, t_old=t_old
    )
    solved = _solve_linear(matrix, rhs, mesh.solver_cache)
    delta = float(np.max(np.abs(solved - temperature))) if solved.size else 0.0
    return solved, delta


def _assemble(mesh, pairs, junctions, zone, flow, ambient, t_inlet, *, dt, t_old):
    n = mesh.n_dof + len(junctions) + (0 if zone is None else 1)
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []
    rhs = np.zeros(n)

    def add(i: int, j: int, value: float) -> None:
        if value == 0.0:
            return
        rows.append(int(i))
        cols.append(int(j))
        data.append(float(value))

    for dofs, conductances, reference in mesh.sinks:
        for cell, conductance in zip(dofs, conductances):
            add(cell, cell, conductance)
            rhs[cell] += conductance * reference

    for junction in junctions:
        rhs[junction.dof] += junction.power
        for cell, conductance in junction.links:
            add(junction.dof, junction.dof, conductance)
            add(cell, cell, conductance)
            add(junction.dof, cell, -conductance)
            add(cell, junction.dof, -conductance)

    if zone is not None and flow.mass_flow > 0:
        conductance = flow.mass_flow * flow.cp
        add(zone, zone, conductance)
        rhs[zone] += conductance * t_inlet

    solid = mesh.dof >= 0
    rhs[: mesh.n_dof] += mesh.power[solid]

    face_rows, face_cols, face_data = _assemble_faces(face_arrays(mesh), rhs, zone, ambient)

    left, right, conductance = pairs
    all_rows = np.concatenate([left, right, left, right, np.array(rows, dtype=int), face_rows])
    all_cols = np.concatenate([left, right, right, left, np.array(cols, dtype=int), face_cols])
    all_data = np.concatenate([conductance, conductance, -conductance, -conductance, np.array(data), face_data])
    matrix = coo_matrix((all_data, (all_rows, all_cols)), shape=(n, n)).tocsr()
    if dt is not None:
        if t_old is None:
            raise ValueError("Transient assembly needs the temperature at the start of the step")
        capacity = _heat_capacity(mesh, n, zone, t_inlet) / dt
        matrix = matrix + diags(capacity)
        rhs = rhs + capacity * t_old
    return matrix, rhs


def _heat_capacity(mesh, n, zone, t_inlet):
    """J/K at every degree of freedom, including mixed air and massless junctions."""
    capacity = np.zeros(n)
    capacity[: mesh.n_dof] = (mesh.rho * mesh.cp * mesh.cell_volume)[mesh.dof >= 0]
    if zone is not None and mesh.fluid_volume > 0:
        state = air_at(t_inlet)
        capacity[zone] = state.rho * state.cp * mesh.fluid_volume
    return capacity


class FaceArrays:
    """The exposed faces as arrays, so coefficients and assembly run without a Python loop."""

    def __init__(self, mesh: Mesh) -> None:
        faces = mesh.faces
        n = len(faces)
        self.dof = np.fromiter((f.dof for f in faces), int, n)
        self.area = np.fromiter((f.area for f in faces), float, n)
        self.k_over_half = np.fromiter((f.k_over_half for f in faces), float, n)
        self.tref = np.fromiter((f.tref for f in faces), float, n)
        self.emissivity = np.fromiter((f.emissivity for f in faces), float, n)
        self.object_id = np.fromiter((f.object_id for f in faces), int, n)
        self.dirichlet = np.fromiter((f.dest == "dirichlet" for f in faces), bool, n)
        self.internal = np.fromiter((f.dest == "internal" for f in faces), bool, n)
        self.heatsink = np.fromiter((f.heatsink for f in faces), bool, n)
        families = ("vertical", "up", "down")
        self.family = np.fromiter((families.index(f.family) for f in faces), int, n)
        self.h = np.zeros(n)
        self.h_rad = np.zeros(n)
        self.extra_g = np.zeros(n)
        self.g_used = np.zeros(n)
        self.fixed = np.zeros(n, dtype=bool)
        self.reference = np.zeros(n)
        self._groups: dict = {}

    def groups(self, air_mode: str) -> list:
        """(object, family, faces the zone air?, face indices) sharing one convection coefficient."""
        if air_mode not in self._groups:
            use = np.where(~self.dirichlet & ~self.heatsink)[0]
            zone = self.internal[use] & (air_mode == "enclosure")
            keys = self.object_id[use] * 6 + self.family[use] * 2 + zone
            order = np.argsort(keys, kind="stable")
            unique, start = np.unique(keys[order], return_index=True)
            self._groups[air_mode] = [
                (int(key // 6), ("vertical", "up", "down")[key % 6 // 2], bool(key % 2), use[chunk])
                for key, chunk in zip(unique, np.split(order, start[1:]))
            ]
        return self._groups[air_mode]


def face_arrays(mesh: Mesh) -> FaceArrays:
    if mesh.arrays is None:
        mesh.arrays = FaceArrays(mesh)
    return mesh.arrays


def _assemble_faces(faces: FaceArrays, rhs: np.ndarray, zone: int | None, ambient: float):
    """Matrix triplets for every exposed face; adds their fixed-temperature terms to rhs."""
    g = np.where(faces.dirichlet, faces.k_over_half * faces.area,
                 faces.extra_g + (faces.h + faces.h_rad) * faces.area)
    to_zone = (faces.internal & (g != 0)) if zone is not None else np.zeros(g.shape, dtype=bool)
    faces.g_used = g
    faces.fixed = faces.dirichlet | (~to_zone & (g != 0))
    faces.reference = np.where(faces.dirichlet, faces.tref, ambient)
    np.add.at(rhs, faces.dof[faces.fixed], (g * faces.reference)[faces.fixed])
    dof, gz = faces.dof[to_zone], g[to_zone]
    zones = np.full(dof.size, -1 if zone is None else zone)
    return (np.concatenate([faces.dof, dof, zones, zones]),
            np.concatenate([faces.dof, zones, dof, zones]),
            np.concatenate([g, -gz, -gz, gz]))


def _apply_face_coefficients(
    mesh, temperature, t_zone, flow, ambient, pressure, air_mode, fixed_h, radiation
) -> None:
    faces = face_arrays(mesh)
    surface = temperature[faces.dof]
    for object_id, family, to_zone, index in faces.groups(air_mode):
        areas = faces.area[index]
        t_surf = float(surface[index] @ areas / areas.sum())
        t_fluid = t_zone if to_zone else ambient
        if fixed_h is None:
            natural, horizontal, along = _lengths(mesh.sources[object_id], mesh.gravity, flow.axis)
            length = natural if family == "vertical" else horizontal
            coefficient = h_mixed(family, t_surf, t_fluid, length, along, flow.bulk_velocity, pressure)
        else:
            coefficient = fixed_h
        faces.h[index] = coefficient
        faces.extra_g[index] = 0.0
        faces.h_rad[index] = (
            radiation_coefficient(faces.emissivity[index], surface[index], t_fluid) if radiation else 0.0
        )

    _apply_heatsinks(mesh, temperature, t_zone, flow, ambient, pressure, air_mode, radiation)


def _apply_heatsinks(mesh, temperature, t_zone, flow, ambient, pressure, air_mode, radiation) -> None:
    faces = face_arrays(mesh)
    finned = faces.heatsink & ~faces.dirichlet
    for object_id in np.unique(faces.object_id[finned]):
        heatsink = mesh.sources[object_id]
        if not isinstance(heatsink, Heatsink) or heatsink.fins is None:
            continue
        fins = heatsink.fins
        index = np.where(finned & (faces.object_id == object_id))[0]
        areas = faces.area[index]
        t_surf = float(temperature[faces.dof[index]] @ areas / areas.sum())
        internal = air_mode == "enclosure" and faces.internal[index[0]]
        t_fluid = t_zone if internal else ambient
        width = heatsink.size[0] if fins.spacing_axis == "x" else heatsink.size[1]
        depth = heatsink.size[1] if fins.spacing_axis == "x" else heatsink.size[0]
        gap = fins.gap(heatsink.size)
        flow_area = (fins.n_fins - 1) * gap * fins.height
        velocity = fins.flow_fraction * flow.volume_flow / flow_area if flow.volume_flow > 0 else 0.0
        h_conv = h_fin_channel(gap, fins.height, depth, t_surf, t_fluid, velocity, pressure)
        emissivity = float(np.mean(faces.emissivity[index]))
        h_rad = radiation_coefficient(emissivity, t_surf, t_fluid) if radiation else 0.0
        mask = mesh.object_id == object_id
        k_fin = float(np.mean(mesh.kz[mask])) if np.any(mask) else 200.0
        conductance, _eta = heatsink_conductance(
            h_conv + h_rad, k_fin, fins.n_fins, fins.thickness, fins.height, depth, width
        )
        faces.h[index] = 0.0
        faces.h_rad[index] = 0.0
        faces.extra_g[index] = conductance * areas / areas.sum()


def _sparse_solve(matrix, rhs: np.ndarray, cache: dict | None = None) -> np.ndarray:
    """Direct solve for small systems; multigrid-preconditioned CG for large ones.

    The thermal matrix is symmetric positive definite, so CG applies. A direct
    factorisation of a 3D mesh grows far too slowly past a few tens of thousands.
    cache keeps the multigrid hierarchy and last answer between nonlinear
    iterations, where only the boundary coefficients change.
    """
    if matrix.shape[0] > 4_000:
        try:
            import pyamg
        except ImportError:
            return spsolve(matrix, rhs)
        matrix = matrix.tocsr()
        compute.apply()
        operator = LinearOperator(matrix.shape, matvec=lambda v: compute.matvec(matrix, v))
        cache = {} if cache is None else cache
        for _attempt in range(2):
            fresh = cache.get("shape") != matrix.shape
            if fresh:
                hierarchy = pyamg.smoothed_aggregation_solver(
                    matrix, symmetry="symmetric", strength=("symmetric", {"theta": 0.02}))
                multigrid = compute.Multigrid(hierarchy)
                cache.update(shape=matrix.shape, x=None,
                             preconditioner=LinearOperator(matrix.shape, matvec=multigrid.cycle))
            solution, info = cg(operator, rhs, x0=cache["x"], rtol=1e-10, maxiter=200,
                                M=cache["preconditioner"])
            if info == 0:
                cache["x"] = solution
                return solution
            cache.clear()
            if fresh:
                break
    return spsolve(matrix, rhs)


def _solve_linear(matrix, rhs: np.ndarray, cache: dict | None = None) -> np.ndarray:
    diagonal = np.asarray(matrix.diagonal()).ravel()
    if diagonal.size == 0 or np.any(diagonal <= 0.0):
        raise RuntimeError(
            "A temperature is insulated from every other temperature. "
            "Add convection, radiation, coolant flow, or a fixed-temperature face."
        )
    solution = _sparse_solve(matrix, rhs, cache)
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("The thermal system returned a non-finite temperature.")
    return np.asarray(solution, dtype=float).reshape(-1)


def _pack(mesh, temperature, junctions, zone, flow, ambient, iterations, converged, t_inlet) -> SolveResult:
    balance, heat_fixed, enthalpy, power = _balance(mesh, temperature, junctions, zone, flow, t_inlet)
    field = _field(mesh, temperature)
    return SolveResult(
        temperature=field,
        ambient=ambient,
        air_temperature=None if zone is None else float(temperature[zone]),
        junctions={junction.name: float(temperature[junction.dof]) for junction in junctions},
        objects=_object_stats(mesh, field),
        converged=converged,
        iterations=iterations,
        balance_w=balance,
        power_w=power,
        heat_to_fixed_w=heat_fixed,
        enthalpy_w=enthalpy,
        volume_flow_m3s=flow.volume_flow,
        fan_flow_m3s=flow.fan_flow,
        fan_pressure_pa=flow.fan_pressure,
    )


def _balance(mesh, temperature, junctions, zone, flow, t_inlet):
    faces = face_arrays(mesh)
    fixed = faces.fixed
    heat_fixed = float(faces.g_used[fixed] @ (temperature[faces.dof[fixed]] - faces.reference[fixed]))
    for dofs, conductances, reference in mesh.sinks:
        heat_fixed += float(np.sum(conductances * (temperature[dofs] - reference)))
    enthalpy = 0.0
    if zone is not None and flow.mass_flow > 0:
        enthalpy = flow.mass_flow * flow.cp * (temperature[zone] - t_inlet)
    power = float(mesh.power.sum() + sum(junction.power for junction in junctions))
    return power - heat_fixed - enthalpy, heat_fixed, enthalpy, power


def _field(mesh: Mesh, temperature: np.ndarray) -> np.ndarray:
    field = np.full(mesh.shape, np.nan)
    solid = mesh.dof >= 0
    field[solid] = temperature[mesh.dof[solid]]
    return field


def _object_means(mesh: Mesh, field: np.ndarray) -> dict[str, float]:
    means = {}
    for index, source in enumerate(mesh.sources):
        mask = mesh.object_id == index
        if not np.any(mask):
            continue
        volume = mesh.cell_volume[mask]
        means[source.name] = float(np.sum(field[mask] * volume) / np.sum(volume))
    return means


def _object_stats(mesh: Mesh, field: np.ndarray) -> dict[str, ObjectTemperature]:
    stats = {}
    for index, source in enumerate(mesh.sources):
        mask = mesh.object_id == index
        if not np.any(mask):
            continue
        values = field[mask]
        volume = mesh.cell_volume[mask]
        stats[source.name] = ObjectTemperature(
            name=source.name,
            minimum=float(np.min(values)),
            maximum=float(np.max(values)),
            mean=float(np.sum(values * volume) / np.sum(volume)),
            power=float(source.power),
        )
    return stats


def _case_links(mesh, component: Component, dx, dy, dz) -> list[tuple[int, float]]:
    object_id = _index_of(mesh, component.name)
    cells = np.where(mesh.object_id == object_id)
    if cells[0].size == 0:
        raise RuntimeError(f"{component.name}: the package body has no cells for theta_jc")
    dofs = []
    volumes = []
    for i, j, k in zip(*cells):
        dofs.append(int(mesh.dof[i, j, k]))
        volumes.append(float(dx[i] * dy[j] * dz[k]))
    total = sum(volumes)
    conductance = 1.0 / component.theta_jc
    return [(dof, conductance * volume / total) for dof, volume in zip(dofs, volumes)]


def _board_links(mesh, component, dx, dy, xc, yc, zc) -> list[tuple[int, float]]:
    board_name = component.board
    if board_name is None:
        boards = [source.name for source in mesh.sources if isinstance(source, PCB)]
        if len(boards) != 1:
            raise RuntimeError(f"{component.name}: set board to the PCB name used by theta_jb")
        board_name = boards[0]
    board_id = _index_of(mesh, board_name)
    x0, y0, z0 = component.origin
    x1 = x0 + component.size[0]
    y1 = y0 + component.size[1]
    mask = (
        (mesh.object_id == board_id)
        & (xc[:, None, None] >= x0 - 1e-12)
        & (xc[:, None, None] <= x1 + 1e-12)
        & (yc[None, :, None] >= y0 - 1e-12)
        & (yc[None, :, None] <= y1 + 1e-12)
        & (zc[None, None, :] <= z0 + 1e-8)
    )
    if not np.any(mask):
        raise RuntimeError(f"{component.name}: no board cells under the footprint")
    k_top = int(np.where(mask.any(axis=(0, 1)))[0].max())
    layer = np.zeros_like(mask)
    layer[:, :, k_top] = mask[:, :, k_top]
    ii, jj, _kk = np.where(layer)
    areas = [float(dx[i] * dy[j]) for i, j in zip(ii, jj)]
    total = sum(areas)
    conductance = 1.0 / component.theta_jb
    links = []
    for i, j, area in zip(ii, jj, areas):
        links.append((int(mesh.dof[i, j, k_top]), conductance * area / total))
    return links


def _index_of(mesh: Mesh, name: str) -> int:
    for index, source in enumerate(mesh.sources):
        if source.name == name:
            return index
    raise KeyError(f"'{name}' is not a meshed solid")


def _lengths(solid, gravity, flow_axis: str) -> tuple[float, float, float]:
    size = solid.convection_size or solid.size
    direction = np.abs(np.array(gravity, dtype=float))
    vertical_axis = int(np.argmax(direction))
    horizontal_axes = [axis for axis in (0, 1, 2) if axis != vertical_axis]
    length_a = size[horizontal_axes[0]]
    length_b = size[horizontal_axes[1]]
    horizontal = (length_a * length_b) / (2.0 * (length_a + length_b))
    flow_index = "xyz".index(flow_axis[-1])
    return size[vertical_axis], horizontal, size[flow_index]


def _fixed_h(convection) -> float | None:
    if convection == "auto":
        return None
    if isinstance(convection, tuple) and len(convection) == 2 and convection[0] == "fixed":
        value = float(convection[1])
        if value < 0:
            raise ValueError("Fixed heat transfer coefficient must be >= 0")
        return value
    raise ValueError("convection must be 'auto' or ('fixed', h)")


def _flow_state(fan, mass_flow, volume_flow, pressure, t_inlet, domain, air_mode) -> FlowState:
    state = air_at(t_inlet, pressure)
    fan_flow = None
    fan_pressure = None
    axis = fan.axis if fan is not None else "+x"
    if mass_flow is not None or volume_flow is not None:
        if volume_flow is None:
            volume_flow = mass_flow / state.rho
        if mass_flow is None:
            mass_flow = state.rho * volume_flow
    elif fan is not None:
        fan_flow, fan_pressure = fan.operating_point()
        volume_flow = fan_flow
        mass_flow = state.rho * fan_flow
    else:
        volume_flow = 0.0
        mass_flow = 0.0
    if air_mode == "ambient":
        # Open air stays at ambient. Flow still sets velocities, but it does not
        # accumulate heat in a floating air node.
        mass_for_energy = 0.0
    else:
        mass_for_energy = mass_flow
    return FlowState(
        volume_flow=float(volume_flow),
        mass_flow=float(mass_for_energy),
        cp=state.cp,
        fan_flow=fan_flow,
        fan_pressure=fan_pressure,
        axis=axis,
        bulk_velocity=_bulk_velocity(float(volume_flow), domain, axis),
    )


def _bulk_velocity(volume_flow: float, domain: tuple[float, float, float], axis: str) -> float:
    if volume_flow <= 0:
        return 0.0
    index = "xyz".index(axis[-1])
    area = 1.0
    for axis_index, length in enumerate(domain):
        if axis_index != index:
            area *= length
    return volume_flow / area


def _has_anchor(mesh, air_mode, mass_flow, fixed_h, radiation) -> bool:
    if air_mode == "enclosure" and mass_flow > 0:
        return True
    for face in mesh.faces:
        if face.dest == "dirichlet":
            return True
        exposed_to_room = face.dest == "ambient" or air_mode == "ambient"
        if not exposed_to_room:
            continue
        if fixed_h is None or fixed_h > 0:
            return True
        if radiation and face.emissivity > 0:
            return True
    return False
