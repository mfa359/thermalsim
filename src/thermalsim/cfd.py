"""Airflow and heat together (conjugate heat transfer) on the cartesian mesh.

Steady incompressible Navier-Stokes with Boussinesq buoyancy, solved by SIMPLE
on a staggered grid with hybrid differencing. Turbulence is laminar or the
algebraic zero-equation (mixing length) model or standard k-epsilon with
wall functions. Radiation is exchanged between
surfaces through one mean radiant temperature. Solids conduct in the same
energy equation.

Domain sides are "-x", "+x", "-y", "+y", "-z", "+z", each one of
  "wall"             no-slip
  "open"             air at room pressure may enter or leave
  "symmetry"         slip, nothing crosses
  ("inlet", speed)   air blown in at speed m/s
Opening objects cut a vent through a wall side.

scheme="second" adds a van Leer correction to first-order upwinding; the default
hybrid scheme is more robust and smears sharp gradients. dt and t_end give a
time-accurate run (backward Euler).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pyamg
from scipy.sparse import coo_matrix, diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import bicgstab, spsolve
from scipy.spatial import cKDTree

from thermalsim import compute
from thermalsim.airprops import air_at
from thermalsim.correlations import G as GRAVITY
from thermalsim.correlations import SIGMA
from thermalsim.objects import Opening
from thermalsim.results import SolveResult
from thermalsim.solver import _object_stats, _sparse_solve, build_junctions

SIDES = ("-x", "+x", "-y", "+y", "-z", "+z")
_WALL, _INTERIOR, _OPEN_LOW, _OPEN_HIGH, _INLET = 0, 1, 2, 3, 4


@dataclass
class FlowResult(SolveResult):
    """`temperature` covers every cell, air included (kelvin)."""

    velocity: np.ndarray | None = None  # (3, nx, ny, nz) cell centres, m/s
    pressure_field: np.ndarray | None = None  # Pa relative to the room
    history: list = field(default_factory=list)  # (iteration, continuity, dT)
    max_speed: float = 0.0
    air_out_w: float = 0.0  # heat carried out by the air

    def summary(self) -> str:
        lines = [
            f"CFD {'converged' if self.converged else 'NOT CONVERGED'} after {self.iterations} iterations",
            f"Power in: {self.power_w:.4g} W",
            f"Carried out by air: {self.air_out_w:.4g} W",
            f"Out by walls, radiation and coolant: {self.heat_to_fixed_w:.4g} W",
            f"Energy balance error: {self.balance_w:.2g} W",
            f"Peak air speed: {self.max_speed:.3g} m/s",
            f"Ambient: {self.ambient - 273.15:.2f} C",
            "",
            f"{'Object':<22}{'Power W':>9}{'Tmean C':>10}{'Tmax C':>10}",
        ]
        for item in self.objects.values():
            lines.append(f"{item.name:<22}{item.power:9.4g}{item.mean - 273.15:10.2f}{item.maximum - 273.15:10.2f}")
        for name, value in self.junctions.items():
            lines.append(f"Junction {name}: {value - 273.15:.2f} C")
        return "\n".join(lines)


class _Flow:
    def __init__(self, mesh, sides, openings, fans):
        self.mesh = mesh
        self.n = mesh.shape
        self.fluid = mesh.object_id < 0
        if not self.fluid.any():
            raise ValueError("The model has no air cells, so there is nothing for CFD to solve")
        self.widths = [np.diff(mesh.x_edges), np.diff(mesh.y_edges), np.diff(mesh.z_edges)]
        self.centres = [0.5 * (e[1:] + e[:-1]) for e in (mesh.x_edges, mesh.y_edges, mesh.z_edges)]
        self.volume = mesh.cell_volume
        self.sides = sides
        self.kind, self.u, self.loss = [], [], []
        for axis in range(3):
            self._classify(axis, openings)
        self.fans = [self._place_fan(fan) for fan in fans]

    def turned(self, array, axis):
        """View with `axis` first and the other two following in x, y, z order."""
        return np.moveaxis(array, axis, 0)

    def _classify(self, a, openings):
        fluid = self.turned(self.fluid, a)
        na, nb, nc = fluid.shape
        kind = np.zeros((na + 1, nb, nc), dtype=np.int8)
        u = np.zeros((na + 1, nb, nc))
        loss = np.zeros((na + 1, nb, nc))
        kind[1:-1][fluid[:-1] & fluid[1:]] = _INTERIOR
        others = [i for i in range(3) if i != a]
        for high in (0, 1):
            side = ("+" if high else "-") + "xyz"[a]
            spec = self.sides[side]
            face, cell = (na, na - 1) if high else (0, 0)
            open_here = fluid[cell] if spec == "open" else np.zeros((nb, nc), dtype=bool)
            if spec == "wall":
                edge = self.mesh.x_edges, self.mesh.y_edges, self.mesh.z_edges
                plane = edge[a][-1] if high else edge[a][0]
                for hole in openings:
                    low, top = hole.origin[a], hole.origin[a] + hole.size[a]
                    if not low - 1e-9 <= plane <= top + 1e-9:
                        continue
                    inside = [(self.centres[i] > hole.origin[i]) & (self.centres[i] < hole.origin[i] + hole.size[i])
                              for i in others]
                    patch = fluid[cell] & np.outer(*inside)
                    open_here |= patch
                    loss[face][patch] = hole.loss_coefficient
            kind[face][open_here] = _OPEN_HIGH if high else _OPEN_LOW
            if isinstance(spec, tuple):
                blow = fluid[cell]
                kind[face][blow] = _INLET
                u[face][blow] = -spec[1] if high else spec[1]
        self.kind.append(kind)
        self.u.append(u)
        self.loss.append(loss)

    def _place_fan(self, fan):
        a = "xyz".index(fan.axis[-1])
        sign = 1.0 if fan.axis[0] == "+" else -1.0
        others = [i for i in range(3) if i != a]
        edges = (self.mesh.x_edges, self.mesh.y_edges, self.mesh.z_edges)[a]
        plane = int(np.argmin(np.abs(edges - (fan.origin[a] + 0.5 * fan.size[a]))))
        inside = [(self.centres[i] > fan.origin[i]) & (self.centres[i] < fan.origin[i] + fan.size[i]) for i in others]
        faces = np.outer(*inside) & (self.kind[a][plane] != _WALL)
        if not faces.any():
            raise ValueError(f"{fan.name}: the fan does not cover any open air faces")
        area = np.outer(self.widths[others[0]], self.widths[others[1]]) * faces
        return dict(axis=a, sign=sign, plane=plane, faces=faces, area=area, curve=fan.curve, dp=0.0, name=fan.name)

    def side_kind(self, axis, high):
        spec = self.sides[("+" if high else "-") + "xyz"[axis]]
        return "inlet" if isinstance(spec, tuple) else spec

    def cell_velocity(self):
        out = np.empty((3, *self.n))
        for a in range(3):
            mean = 0.5 * (self.u[a][1:] + self.u[a][:-1])
            out[a] = np.where(self.fluid, np.moveaxis(mean, 0, a), 0.0)
        return out


def _correction(phi, flux, axis):
    """Second-order (van Leer) face value minus the upwind one, on the interior faces along axis.

    flux is positive towards increasing index and has one entry fewer than phi along axis.
    """
    phi, flux = np.moveaxis(phi, axis, 0), np.moveaxis(flux, axis, 0)
    step = np.diff(phi, axis=0)
    pad = np.zeros((1, *step.shape[1:]))
    behind = np.concatenate([pad, step[:-1]])
    ahead = -np.concatenate([step[1:], pad])

    def limit(a, b):
        product = a * b
        return np.where(product > 0, product / np.where(product > 0, a + b, 1.0), 0.0)

    value = np.where(flux >= 0, limit(behind, step), limit(ahead, -step))
    return np.moveaxis(value, 0, axis)


def _momentum(flow: _Flow, a, mu, pressure, buoyancy, rho, relax, false_dt, second=False,
              mu_wall=None, dt=None, u_old=None):
    """Assemble one velocity component. Returns matrix, rhs, ids and the SIMPLE d coefficient."""
    others = [i for i in range(3) if i != a]
    kind, u = flow.kind[a], flow.u[a]
    na, nb, nc = kind.shape[0] - 1, kind.shape[1], kind.shape[2]
    da, db, dc = (flow.widths[i] for i in (a, *others))
    length = np.zeros(na + 1)
    length[:-1] += da / 2
    length[1:] += da / 2
    area = np.outer(db, dc)
    mu_cell = flow.turned(mu, a)
    padded = np.pad(mu_cell, ((1, 1), (0, 0), (0, 0)), mode="edge")
    mu_face = 0.5 * (padded[:-1] + padded[1:])
    wall_face = mu_face
    if mu_wall is not None:
        padded = np.pad(flow.turned(mu_wall, a), ((1, 1), (0, 0), (0, 0)), mode="edge")
        wall_face = 0.5 * (padded[:-1] + padded[1:])

    solved = (kind == _INTERIOR) | (kind == _OPEN_LOW) | (kind == _OPEN_HIGH)
    ids = np.full(kind.shape, -1)
    count = int(solved.sum())
    ids[solved] = np.arange(count)
    if count == 0:
        return None, None, ids, np.zeros(kind.shape)
    idp = np.pad(ids, 1, constant_values=-1)
    up = np.pad(u, 1)
    kp = np.pad(kind, 1)

    links = []  # (coefficient, neighbour ids, neighbour values)
    net = np.zeros(kind.shape)

    def link(coefficient, shift_axis, shift):
        window = [slice(1, -1)] * 3
        window[shift_axis] = slice(2, None) if shift > 0 else slice(None, -2)
        window = tuple(window)
        links.append((coefficient, idp[window], up[window]))

    def add(out_flux, diffusion, shift_axis, shift, mask):
        nonlocal net
        net = net + out_flux
        if second:
            coefficient = diffusion + np.maximum(-out_flux, 0.0)
        else:
            coefficient = np.maximum(np.maximum(-out_flux, diffusion - out_flux / 2.0), 0.0)
        link(np.where(mask, coefficient, 0.0), shift_axis, shift)

    # Along the velocity direction: control-volume faces sit at cell centres.
    mean = 0.5 * (u[:-1] + u[1:])
    west = np.zeros(kind.shape)
    east = np.zeros(kind.shape)
    d_west = np.zeros(kind.shape)
    d_east = np.zeros(kind.shape)
    west[1:] = -rho * mean * area
    east[:-1] = rho * mean * area
    west[0] = -rho * u[0] * area
    east[-1] = rho * u[-1] * area
    d_west[1:] = mu_cell * area / da[:, None, None]
    d_east[:-1] = mu_cell * area / da[:, None, None]
    index = np.arange(na + 1)[:, None, None]
    add(west, d_west, 0, -1, index > 0)
    add(east, d_east, 0, 1, index < na)

    extra = np.zeros(kind.shape)  # deferred second-order correction

    def correct(flux, axis):
        nonlocal extra
        low = [slice(None)] * 3
        high = [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        low, high = tuple(low), tuple(high)
        carried = flux * _correction(u, flux, axis) * (solved[low] & solved[high])
        extra[low] -= carried
        extra[high] += carried

    if second:
        correct(rho * mean * area, 0)

    # Across: flux is the transverse velocity averaged over the two half cells.
    for position, t in ((1, others[0]), (2, others[1])):
        v = flow.u[t]  # stored with t first, then the other two in x,y,z order
        axes_now = [t] + [i for i in range(3) if i != t]
        v = np.transpose(v, [axes_now.index(i) for i in (a, *others)])
        half = 0.5 * da[:, None, None] * v
        through = np.zeros((na + 1, *v.shape[1:]))
        through[:-1] += half
        through[1:] += half
        other_width = dc if position == 1 else db
        through = rho * through * (other_width[None, None, :] if position == 1 else other_width[None, :, None])
        if second:
            inner = [slice(None)] * 3
            inner[position] = slice(1, -1)
            correct(through[tuple(inner)], position)
        width = db if position == 1 else dc
        shape = [1, 1, 1]
        shape[position] = -1
        j = np.arange(len(width)).reshape(shape)
        cross = length.reshape(-1, 1, 1) * (dc[None, None, :] if position == 1 else db[None, :, None])
        for shift in (-1, 1):
            flux = np.take(through, np.arange(len(width)) + (1 if shift > 0 else 0), axis=position) * shift
            window = [slice(1, -1)] * 3
            window[position] = slice(2, None) if shift > 0 else slice(None, -2)
            neighbour = kp[tuple(window)]
            edge = j == (len(width) - 1 if shift > 0 else 0)
            spacing = 0.5 * (width + np.roll(width, -shift))
            # Both cells sharing a face must use the same viscosity on it, or momentum is not conserved.
            full = 0.5 * (mu_face + np.roll(mu_face, -shift, axis=position)) * cross / spacing.reshape(shape)
            half_cell = wall_face * cross / (width / 2.0).reshape(shape)
            diffusion = np.where(neighbour == _WALL, half_cell, full)
            side = flow.side_kind(t, shift > 0)
            no_slip = side in ("wall", "inlet")
            diffusion = np.where(edge, half_cell if no_slip else 0.0, diffusion)
            # At an open or symmetry side the neighbour repeats this value: no link.
            add(flux, diffusion, position, shift, ~edge | no_slip)

    diagonal = sum(c for c, _i, _v in links) + np.maximum(net, 0.0)
    rhs = np.maximum(-net, 0.0) * u + extra

    cell_p = flow.turned(pressure, a)
    pp = np.pad(cell_p, ((1, 1), (0, 0), (0, 0)))
    rhs = rhs + (pp[:-1] - pp[1:]) * area
    gd = flow.gravity[a]
    if gd != 0.0:
        theta = np.pad(flow.turned(buoyancy, a), ((1, 1), (0, 0), (0, 0)), mode="edge")
        rhs = rhs - rho * flow.beta * 0.5 * (theta[:-1] + theta[1:]) * GRAVITY * gd * length[:, None, None] * area

    # Grille loss at openings, implicit.
    diagonal = diagonal + 0.5 * rho * flow.loss[a] * np.abs(u) * area

    for fan in flow.fans:
        if fan["axis"] != a:
            continue
        total = float(np.sum(fan["area"]))
        q = max(float(np.sum(fan["sign"] * u[fan["plane"]] * fan["area"])), 0.0)
        step = max(total * 0.05, 1e-7)
        curve = fan["curve"]
        slope = max((curve.pressure(q) - curve.pressure(q + step)) / step, 0.0)
        # A fan curve is flat near zero flow. Damping by at least its average slope stops overshoot.
        full = curve.table[-1][0] if curve.table is not None else curve.qmax
        slope = max(slope, curve.pressure(0.0) / full)
        fan["dp"] += 0.3 * (fan["curve"].pressure(q) - fan["dp"])
        fan["flow"] = q
        force = fan["sign"] * fan["dp"] * area * fan["faces"]
        # The curve slope goes on the diagonal; it cancels once u stops changing.
        damping = slope * total * area * fan["faces"]
        plane = fan["plane"]
        diagonal[plane] += damping
        rhs[plane] += force + damping * u[plane]

    if false_dt:
        inertia = rho * length[:, None, None] * area / false_dt
        diagonal = diagonal + inertia
        rhs = rhs + inertia * u
    if dt:
        inertia = rho * length[:, None, None] * area / dt
        diagonal = diagonal + inertia
        rhs = rhs + inertia * u_old
    diagonal = np.maximum(diagonal, 1e-20)
    relaxed = diagonal / relax
    rhs = rhs + (relaxed - diagonal) * u

    rows = [ids[solved]]
    cols = [ids[solved]]
    data = [relaxed[solved]]
    b = rhs[solved].copy()
    for coefficient, neighbour, value in links:
        c = coefficient[solved]
        other = neighbour[solved]
        known = other < 0
        b += np.where(known, c * value[solved], 0.0)
        rows.append(ids[solved][~known])
        cols.append(other[~known])
        data.append(-c[~known])
    matrix = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                        shape=(count, count)).tocsr()
    d = np.where(solved, area / relaxed, 0.0)
    return matrix, b, ids, d


def _solve_momentum(matrix, rhs, guess):
    """Solve for the change from `guess`, so the tolerance is relative to what is still wrong."""
    residual = rhs - matrix @ guess
    inverse = diags(1.0 / matrix.diagonal())
    step, info = bicgstab(matrix, residual, rtol=0.05, maxiter=40, M=inverse)
    # SIMPLE only needs an improvement here: keep a partial answer if it is one.
    if info != 0 and not (np.all(np.isfinite(step))
                          and np.linalg.norm(residual - matrix @ step) < 0.5 * np.linalg.norm(residual)):
        step = spsolve(matrix.tocsc(), residual)
    return guess + step, float(np.abs(residual).sum()), float(np.abs(matrix.diagonal() * guess).sum())


def _pressure_correction(flow: _Flow, d, rho, cache):
    """Make the face velocities conserve mass. Returns the correction and the imbalance."""
    fluid = flow.fluid
    ids = np.full(flow.n, -1)
    count = int(fluid.sum())
    ids[fluid] = np.arange(count)
    diagonal = np.zeros(flow.n)
    imbalance = np.zeros(flow.n)  # net mass leaving each cell
    anchored = np.zeros(flow.n, dtype=bool)
    rows, cols, data = [], [], []
    for a in range(3):
        others = [i for i in range(3) if i != a]
        area = np.outer(flow.widths[others[0]], flow.widths[others[1]])
        mass = rho * flow.u[a] * area
        coefficient = rho * d[a] * area
        out = np.moveaxis(mass[1:] - mass[:-1], 0, a)
        imbalance += out
        diagonal += np.moveaxis(coefficient[1:] + coefficient[:-1], 0, a)
        turned = np.moveaxis(ids, a, 0)
        link = coefficient[1:-1] > 0
        left, right, value = turned[:-1][link], turned[1:][link], coefficient[1:-1][link]
        rows += [left, right]
        cols += [right, left]
        data += [-value, -value]
        opening = np.zeros(flow.turned(fluid, a).shape, dtype=bool)
        opening[0] |= flow.kind[a][0] == _OPEN_LOW
        opening[-1] |= flow.kind[a][-1] == _OPEN_HIGH
        anchored |= np.moveaxis(opening, 0, a)
    imbalance = np.where(fluid, imbalance, 0.0)

    values = np.concatenate(data)
    r, c = np.concatenate(rows), np.concatenate(cols)
    adjacency = coo_matrix((np.ones(r.size), (r, c)), shape=(count, count))
    _n, labels = connected_components(adjacency, directed=False)
    diag = diagonal[fluid].copy()
    rhs = -imbalance[fluid]
    # A sealed pocket fixes pressure only up to a constant: pin one cell in each.
    open_labels = np.unique(labels[anchored[fluid]])
    closed = ~np.isin(labels, open_labels)
    if closed.any():
        _u, first = np.unique(labels[closed], return_index=True)
        pins = np.where(closed)[0][first]
        diag[pins] += np.maximum(diag[pins], 1e-12)
    diag = np.maximum(diag, 1e-20)
    matrix = coo_matrix((np.concatenate([diag, values]),
                         (np.concatenate([np.arange(count), r]), np.concatenate([np.arange(count), c]))),
                        shape=(count, count)).tocsr()
    correction = np.zeros(flow.n)
    correction[fluid] = _sparse_solve(matrix, rhs, cache)
    return correction, imbalance


def _k_epsilon(flow, state, rho, mu_air, strain2, distance, at_wall, inlet, relax=0.5):
    """One pass of the standard k-epsilon equations. Returns eddy and wall viscosity."""
    cmu, c1, c2, kappa, e = 0.09, 1.44, 1.92, 0.41, 9.8
    k, eps = state["k"], state["eps"]
    mu_t = np.minimum(rho * cmu * k**2 / eps, 1e4 * mu_air)
    nu = mu_air / rho
    # Scalable wall function: never read y+ below the edge of the log layer, or turbulence can die out.
    y_plus = np.maximum(cmu**0.25 * np.sqrt(k) * distance / nu, 11.2)
    logged = at_wall
    mu_wall = np.where(logged, np.maximum(mu_air * y_plus * kappa / np.log(e * y_plus), mu_air), mu_air)
    production = mu_t * strain2
    speed = np.sqrt(np.sum(flow.cell_velocity()**2, axis=0))
    wall_eps = cmu**0.75 * k**1.5 / (kappa * distance)
    shear = mu_wall * speed / distance
    production = np.where(logged, shear**2 / (rho * kappa * cmu**0.25 * np.sqrt(k) * distance), production)
    for name, sigma in (("k", 1.0), ("eps", 1.3)):
        phi = state[name]
        if name == "k":
            source, sink, fixed, value = production, rho * eps / k, np.zeros(flow.n, bool), phi
        else:
            source, sink = c1 * eps / k * production, c2 * rho * eps / k
            fixed, value = at_wall, wall_eps
        solved = _scalar(flow, rho, mu_air + mu_t / sigma, source, sink, phi, inlet[name], fixed, value)
        state[name] = np.where(flow.fluid, np.maximum(relax * solved + (1 - relax) * phi, 1e-10), phi)
    mu_t = np.minimum(rho * cmu * state["k"]**2 / state["eps"], 1e4 * mu_air)
    return np.where(flow.fluid, mu_t, 0.0), mu_wall


def _scalar(flow, rho, gamma, source, sink, previous, inflow, fixed, value):
    """Upwind transport of a turbulence quantity through the air, with no flux into solids."""
    index = np.arange(flow.fluid.size).reshape(flow.n)
    diagonal = (sink * flow.volume).astype(float)
    rhs = source * flow.volume
    rows, cols, data = [], [], []
    for a in range(3):
        others = [i for i in range(3) if i != a]
        area = np.outer(flow.widths[others[0]], flow.widths[others[1]])
        width = flow.widths[a][:, None, None]
        cells, gas = np.moveaxis(index, a, 0), np.moveaxis(flow.fluid, a, 0)
        g = np.moveaxis(gamma, a, 0)
        open_link = gas[:-1] & gas[1:]
        d = np.where(open_link, area * 0.5 * (g[:-1] + g[1:]) / (0.5 * (width[:-1] + width[1:])), 0.0)
        f = np.where(open_link, rho * flow.u[a][1:-1] * area, 0.0)
        left, right = cells[:-1][open_link], cells[1:][open_link]
        ahead, behind = (d + np.maximum(-f, 0.0))[open_link], (d + np.maximum(f, 0.0))[open_link]
        rows += [left, right]
        cols += [right, left]
        data += [-ahead, -behind]
        np.add.at(diagonal.reshape(-1), left, ahead)
        np.add.at(diagonal.reshape(-1), right, behind)
        for face, layer, sign in ((0, 0, -1.0), (-1, -1, 1.0)):
            kind = flow.kind[a][face]
            through = (kind == _INLET) | (kind == _OPEN_LOW) | (kind == _OPEN_HIGH)
            if through.any():
                entering = np.maximum(-sign * rho * flow.u[a][face] * area, 0.0)[through]
                which = cells[layer][through]
                np.add.at(diagonal.reshape(-1), which, entering)
                np.add.at(rhs.reshape(-1), which, entering * inflow)
    diagonal, rhs = diagonal.ravel(), rhs.ravel()
    held = (fixed | ~flow.fluid).ravel()
    target = np.where(flow.fluid, value, previous).ravel()
    big = 1e10 * np.maximum(diagonal[held], 1e-6)
    diagonal[held] += big
    rhs[held] += big * target[held]
    every = np.arange(diagonal.size)
    matrix = coo_matrix((np.concatenate([np.maximum(diagonal, 1e-30), *data]),
                         (np.concatenate([every, *rows]), np.concatenate([every, *cols]))),
                        shape=(every.size, every.size)).tocsr()
    guess = np.where(held, target, previous.ravel())  # held cells start right, so they do not swamp the residual
    return _solve_momentum(matrix, rhs, guess)[0].reshape(flow.n)


def _strain_squared(flow):
    velocity = flow.cell_velocity()
    gradient = np.array([[np.gradient(velocity[i], flow.centres[j], axis=j) if flow.n[j] > 1
                          else np.zeros(flow.n) for j in range(3)] for i in range(3)])
    strain = 0.5 * (gradient + gradient.transpose(1, 0, 2, 3, 4))
    return 2.0 * np.sum(strain**2, axis=(0, 1))


def _wall_distance(flow: _Flow):
    """Distance from each air cell to the nearest no-slip surface."""
    points = []
    for a in range(3):
        others = [i for i in range(3) if i != a]
        fluid = flow.turned(flow.fluid, a)
        edges = (flow.mesh.x_edges, flow.mesh.y_edges, flow.mesh.z_edges)[a]
        wall = np.zeros((fluid.shape[0] + 1, *fluid.shape[1:]), dtype=bool)
        wall[1:-1] = fluid[:-1] != fluid[1:]
        for face, cell, high in ((0, 0, False), (fluid.shape[0], -1, True)):
            if flow.side_kind(a, high) == "wall":
                wall[face] = fluid[cell] & (flow.kind[a][face] == _WALL)
        i, j, k = np.nonzero(wall)
        xyz = np.empty((i.size, 3))
        xyz[:, a], xyz[:, others[0]], xyz[:, others[1]] = edges[i], flow.centres[others[0]][j], flow.centres[others[1]][k]
        points.append(xyz)
    points = np.concatenate(points)
    if len(points) == 0:
        return np.full(flow.n, 1.0)
    grid = np.stack(np.meshgrid(*flow.centres, indexing="ij"), axis=-1)
    return cKDTree(points).query(grid.reshape(-1, 3))[0].reshape(flow.n)


def _eddy_viscosity(flow: _Flow, mixing_length):
    return np.where(flow.fluid, mixing_length**2 * np.sqrt(_strain_squared(flow)), 0.0)


class _Diverged(RuntimeError):
    pass


# (velocity relaxation, pressure relaxation, false time step in s): fast first, then safer.
_SETTINGS = ((0.8, 0.2, None), (0.5, 0.3, 0.02), (0.3, 0.2, 0.005))


def solve_flow(mesh, *, relax_u: float | None = None, relax_p: float | None = None,
               false_dt: float | None = None, **options) -> FlowResult:
    """Solve on a built mesh. See _simple for the options.

    With no relaxation or false time step given, a run that diverges is started
    again with stronger damping.
    """
    if relax_u is not None or relax_p is not None or false_dt is not None:
        return _simple(mesh, relax_u=relax_u or 0.8, relax_p=relax_p or 0.2, false_dt=false_dt, **options)
    for u, p, dt in _SETTINGS:
        try:
            return _simple(mesh, relax_u=u, relax_p=p, false_dt=dt, **options)
        except _Diverged as error:
            last = error
    raise last


def _simple(
    mesh, *, sides: dict, ambient: float, pressure: float = 101325.0, gravity=(0.0, 0.0, -1.0),
    fans=(), openings=(), components=(), turbulence: str = "zero-equation", radiation: bool = True,
    outside_h: float = 0.0, side_temperature: dict | None = None, sinks=(), max_iter: int = 600,
    tol: float = 1e-3, relax_u: float = 0.8, relax_p: float = 0.2, false_dt: float | None = None,
    progress=None, stop=None, scheme: str = "hybrid", dt: float | None = None, t_end: float | None = None,
    inner: int = 30,
) -> FlowResult:
    """SIMPLE iterations. progress(iteration, continuity, dT) is called each pass;
    stop() returning True ends early with converged False. With dt and t_end the
    run is transient: max_iter is ignored and each time step takes up to `inner` passes.
    A step that exhausts its passes before settling marks the whole run unconverged."""
    if turbulence not in ("laminar", "zero-equation", "k-epsilon"):
        raise ValueError("turbulence must be 'laminar', 'zero-equation' or 'k-epsilon'")
    if scheme not in ("hybrid", "second"):
        raise ValueError("scheme must be 'hybrid' or 'second'")
    if (dt is None) != (t_end is None) or (dt is not None and not 0 < dt <= t_end):
        raise ValueError("A transient run needs 0 < dt <= t_end")
    second = scheme == "second"
    sides = {**{s: "wall" for s in SIDES}, **sides}
    unknown = set(sides) - set(SIDES)
    if unknown:
        raise ValueError(f"Unknown domain sides: {sorted(unknown)}")
    for name, spec in sides.items():
        if isinstance(spec, tuple):
            if len(spec) != 2 or spec[0] != "inlet" or spec[1] < 0:
                raise ValueError(f"{name}: use ('inlet', speed) with speed >= 0")
        elif spec not in ("wall", "open", "symmetry"):
            raise ValueError(f"{name}: use 'wall', 'open', 'symmetry' or ('inlet', speed)")
    compute.apply()
    flow = _Flow(mesh, sides, openings, fans)
    g = np.array(gravity, float)
    flow.gravity = g / np.linalg.norm(g) if np.linalg.norm(g) > 0 else g * 0.0
    air = air_at(ambient, pressure)
    rho, cp, mu_air = air.rho, air.cp, air.rho * air.nu
    flow.beta = 1.0 / ambient
    fluid = flow.fluid
    solid = ~fluid
    inlet_speed = max([s[1] for s in sides.values() if isinstance(s, tuple)], default=0.0)
    has_outlet = any(np.isin(k, (_OPEN_LOW, _OPEN_HIGH)).any() for k in flow.kind)
    if inlet_speed > 0 and not has_outlet:
        raise ValueError("There is an inlet but no open side for the air to leave by")

    junctions = build_junctions(mesh, list(components))
    cell_of_dof = np.flatnonzero(mesh.dof.ravel() >= 0)[np.argsort(mesh.dof.ravel()[mesh.dof.ravel() >= 0])]
    conductivity = [mesh.kx, mesh.ky, mesh.kz]
    power_total = float(mesh.power.sum() + sum(j.power for j in junctions))

    theta = np.zeros(flow.n)  # temperature above ambient
    buoyancy = np.zeros(flow.n)
    p = np.zeros(flow.n)
    nu_t = np.zeros(flow.n)
    mixing = None
    if turbulence == "zero-equation":
        distance = _wall_distance(flow)
        mixing = np.minimum(0.419 * distance, 0.09 * float(distance[fluid].max()))
    mu_wall = state = None
    if turbulence == "k-epsilon":
        distance = np.maximum(_wall_distance(flow), 1e-6)
        at_wall = np.zeros(flow.n, bool)
        for axis in range(3):
            turned = np.moveaxis(fluid, axis, 0)
            near = np.zeros(turned.shape, bool)
            near[1:] |= ~turned[:-1]
            near[:-1] |= ~turned[1:]
            for side, layer, high in (("-", 0, False), ("+", -1, True)):
                near[layer] |= flow.side_kind(axis, high) == "wall"
            at_wall |= np.moveaxis(near & turned, 0, axis)
        reference_speed = max(inlet_speed, 0.3)
        # A direction only one or two cells thick is a symmetry slab, not a duct size.
        length = 0.07 * min(np.ptp(e) for e in (mesh.x_edges, mesh.y_edges, mesh.z_edges) if len(e) > 3)
        k0 = 1.5 * (0.05 * reference_speed) ** 2
        inlet = {"k": k0, "eps": 0.09**0.75 * k0**1.5 / length}
        state = {name: np.full(flow.n, value) for name, value in inlet.items()}
    # A starting guess for the through-flow speeds convergence.
    for a in range(3):
        for high, sign in ((False, 1.0), (True, -1.0)):
            spec = sides[("+" if high else "-") + "xyz"[a]]
            if isinstance(spec, tuple):
                along = flow.kind[a] == _INTERIOR
                flow.u[a][along] = sign * spec[1]

    cache_p: dict = {}
    energy_cache: dict = {}
    history: list = []
    converged = False
    turbulent_change = 1.0
    reference = 0.0
    out = dict(air=0.0, fixed=0.0)
    junction_values: dict = {}

    steps = int(round(t_end / dt)) if dt else 0
    step = 1
    taken = 0
    all_steps_ok = True
    u_old = [u.copy() for u in flow.u] if dt else None
    theta_old = theta.copy() if dt else None
    times, means, peaks = [0.0], {s.name: [ambient] for s in mesh.sources}, {j.name: [ambient] for j in junctions}

    for iteration in range(1, (steps * inner if dt else max_iter) + 1):
        if stop is not None and stop():
            break
        if state is not None and iteration > 3:
            nu_new, mu_wall = _k_epsilon(flow, state, rho, mu_air, _strain_squared(flow), distance, at_wall, inlet)
            turbulent_change = float(np.max(np.abs(nu_new / rho - nu_t))) / max(float(nu_t.max()), mu_air / rho)
            nu_t = nu_new / rho
        if mixing is not None and iteration > 3:
            nu_t = 0.5 * nu_t + 0.5 * _eddy_viscosity(flow, mixing)
        mu = np.where(fluid, mu_air + rho * nu_t, mu_air)

        change = 0.0
        d = []
        updates = []
        unbalanced = scale_u = 0.0
        for a in range(3):
            matrix, b, ids, coefficient = _momentum(flow, a, mu, p, buoyancy, rho, relax_u, false_dt, second,
                                                    mu_wall, dt, u_old[a] if dt else None)
            d.append(coefficient)
            if matrix is None:
                updates.append(None)
                continue
            mask = ids >= 0
            values, residual, size = _solve_momentum(matrix, b, flow.u[a][mask])
            unbalanced += residual
            scale_u += size
            updates.append((mask, values))
        for a, update in enumerate(updates):
            if update is None:
                continue
            mask, values = update
            change = max(change, float(np.max(np.abs(values - flow.u[a][mask]), initial=0.0)))
            flow.u[a][mask] = values

        correction, _ = _pressure_correction(flow, d, rho, cache_p)
        for a in range(3):
            pp = np.pad(np.moveaxis(correction, a, 0), ((1, 1), (0, 0), (0, 0)))
            flow.u[a] += d[a] * (pp[:-1] - pp[1:])
        p += relax_p * correction
        speed = max(float(np.max(np.abs(u), initial=0.0)) for u in flow.u)
        if not np.isfinite(speed) or speed > max(50.0, 10.0 * inlet_speed):  # not physical here
            raise _Diverged("The airflow solution diverged. Try a finer mesh.")

        # Continuity residual, scaled by the largest mass flow seen so far.
        imbalance = np.zeros(flow.n)
        throughput = 0.0
        for a in range(3):
            others = [i for i in range(3) if i != a]
            mass = rho * flow.u[a] * np.outer(flow.widths[others[0]], flow.widths[others[1]])
            imbalance += np.moveaxis(mass[1:] - mass[:-1], 0, a)
            throughput += float(np.abs(mass).sum())
        imbalance = np.where(fluid, imbalance, 0.0)
        reference = max(reference, throughput / max(min(flow.n), 1))
        continuity = float(np.abs(imbalance).sum()) / max(reference, 1e-30)

        theta_new, junction_values, out = _energy(
            flow, conductivity, junctions, cell_of_dof, rho, cp, air, nu_t, theta, ambient,
            radiation, outside_h, side_temperature or {}, sinks, energy_cache, second,
            None if mu_wall is None else (mu_wall, at_wall, mu_air), (dt, theta_old) if dt else None)
        delta = float(np.max(np.abs(theta_new - theta)))
        theta = theta_new
        buoyancy = np.where(fluid, buoyancy + 0.5 * (theta - buoyancy), 0.0)

        momentum = unbalanced / max(scale_u, 1e-30)
        history.append((iteration, continuity, delta))
        if progress is not None:
            progress(iteration, continuity, delta)
        heat_out = out["air"] + out["fixed"]
        # Boundaries held at a temperature can pass heat with no source inside.
        scale = max(abs(power_total), out["through"], 1e-12)
        balance_ok = abs(power_total - heat_out) <= 0.01 * scale + 1e-9  # rounding noise when unheated
        settled = state is None or (iteration > 50 and turbulent_change < 0.005)
        if dt:
            taken += 1
            step_ok = taken >= 3 and continuity < tol and delta < 0.01 and change < 0.01 * max(speed, 0.01)
            if step_ok or taken >= inner:
                all_steps_ok = all_steps_ok and step_ok
                times.append(step * dt)
                for index, source in enumerate(mesh.sources):
                    mask = mesh.object_id == index
                    if mask.any():
                        means[source.name].append(float(np.average(theta[mask], weights=flow.volume[mask])) + ambient)
                for name in peaks:
                    peaks[name].append(junction_values[name])
                if step >= steps:
                    converged = all_steps_ok
                    break
                step, taken = step + 1, 0
                u_old = [u.copy() for u in flow.u]
                theta_old = theta.copy()
                energy_cache["junction_old"] = energy_cache["extra"].copy()
            continue
        if iteration > 8 and settled and continuity < tol and momentum < tol and delta < 0.02 and change < 0.01 * max(speed, 0.01) and balance_ok:
            converged = True
            break
        # No progress over the last hundred passes: add inertia, which stops the flow from hunting.
        if false_dt is None and iteration >= 150 and iteration % 50 == 0:
            recent = min(entry[2] for entry in history[-50:])
            before = min(entry[2] for entry in history[-100:-50])
            if recent > 0.02 and recent > 0.5 * before:
                false_dt, relax_u, relax_p = 0.02, 0.5, 0.3

    temperature = theta + ambient
    heat_out = out["air"] + out["fixed"]
    result = FlowResult(
        temperature=temperature, ambient=ambient, air_temperature=None, junctions=junction_values,
        objects=_object_stats(mesh, temperature), converged=converged, iterations=len(history),
        balance_w=power_total - heat_out, power_w=power_total, heat_to_fixed_w=out["fixed"],
        enthalpy_w=out["air"], volume_flow_m3s=0.0, velocity=flow.cell_velocity(),
        pressure_field=np.where(fluid, p, np.nan), history=history, air_out_w=out["air"],
    )
    if dt:
        result.times = np.array(times)
        result.object_mean_history = {n: np.array(v) for n, v in means.items() if len(v) == len(times)}
        result.junction_history = {n: np.array(v) for n, v in peaks.items()}
        stored = np.where(fluid, rho * cp, mesh.rho * mesh.cp) * flow.volume
        result.balance_w = power_total - heat_out - float(np.sum(stored * (theta - theta_old)) / dt)
    result.max_speed = float(np.sqrt(np.sum(result.velocity**2, axis=0)).max())
    for fan in flow.fans:
        result.fan_flow_m3s, result.fan_pressure_pa = fan.get("flow", 0.0), fan["dp"]
    result.volume_flow_m3s = result.fan_flow_m3s or 0.0
    return result


def _energy(flow, conductivity, junctions, cell_of_dof, rho, cp, air, nu_t, previous, ambient,
            radiation, outside_h, side_temperature, sinks, cache, second=False, wall=None, unsteady=None):
    """One linear solve for temperature above ambient in every cell."""
    mesh, fluid = flow.mesh, flow.fluid
    n_cells = fluid.size
    index = np.arange(n_cells).reshape(flow.n)
    k = [np.where(fluid, air.k + rho * cp * nu_t / 0.9, kk) for kk in conductivity]
    if wall is not None:  # wall function: heat crosses the near-wall layer as momentum does
        mu_wall, at_wall, mu_air = wall
        near = air.k * mu_wall / mu_air
        k = [np.where(at_wall, near, kk) for kk in k]
    radiating = radiation
    node = n_cells + len(junctions)
    total = node + 1
    rows, cols, data = [], [], []
    diagonal = np.zeros(total)
    rhs = np.zeros(total)
    rhs[:n_cells] += mesh.power.ravel()
    net_mass = np.zeros(n_cells)
    boundary = []  # (cells, conductance, reference theta): heat leaving by a fixed path
    stream = []  # (cells, mass*cp flux out, inflow theta)
    surface_t = np.clip(previous + ambient, 150.0, 1500.0)
    radiant_t = cache.get("radiant", ambient)
    open_area = 0.0
    surfaces = 0.0

    for a in range(3):
        others = [i for i in range(3) if i != a]
        area = np.outer(flow.widths[others[0]], flow.widths[others[1]])
        width = flow.widths[a]
        cells = np.moveaxis(index, a, 0)
        kk = np.moveaxis(k[a], a, 0)
        gas = np.moveaxis(fluid, a, 0)
        ids = np.moveaxis(mesh.object_id, a, 0)
        contact = np.moveaxis(mesh.contact_r, a, 0)
        u = flow.u[a]

        resistance = width[:-1, None, None] / (2.0 * kk[:-1]) + width[1:, None, None] / (2.0 * kk[1:])
        # Contact is an interface between two different solids. Air next to a
        # surface already has its own conductive / near-wall thermal resistance.
        interface = ~gas[:-1] & ~gas[1:] & (ids[:-1] != ids[1:])
        resistance = resistance + np.where(interface, contact[:-1] + contact[1:], 0.0)
        conduction = area / resistance
        flux = np.where(gas[:-1] & gas[1:], rho * cp * u[1:-1] * area, 0.0)
        left, right = cells[:-1].ravel(), cells[1:].ravel()
        d, f = conduction.ravel(), flux.ravel()
        if second:
            forward, backward = d + np.maximum(-f, 0.0), d + np.maximum(f, 0.0)
            carried = f * _correction(np.moveaxis(previous, a, 0), flux, 0).ravel()
            np.add.at(rhs, left, -carried)
            np.add.at(rhs, right, carried)
        else:
            forward = np.maximum(np.maximum(-f, d - f / 2.0), 0.0)  # coefficient of right in left
            backward = np.maximum(np.maximum(f, d + f / 2.0), 0.0)
        rows += [left, right]
        cols += [right, left]
        data += [-forward, -backward]
        np.add.at(diagonal, left, forward + f)
        np.add.at(diagonal, right, backward - f)
        np.add.at(net_mass, left, f)
        np.add.at(net_mass, right, -f)

        if radiating:
            # Solid-air surfaces exchange with the mean radiant node.
            for solid_side, gas_side, emis_side in ((0, 1, slice(None, -1)), (1, 0, slice(1, None))):
                face = (~gas[:-1] & gas[1:]) if solid_side == 0 else (gas[:-1] & ~gas[1:])
                if not face.any():
                    continue
                emissivity = np.moveaxis(mesh.emissivity, a, 0)[emis_side][face]
                which = cells[emis_side][face]
                t_s = surface_t.ravel()[which]
                g = emissivity * SIGMA * (t_s**2 + radiant_t**2) * (t_s + radiant_t) * np.broadcast_to(area, face.shape)[face]
                np.add.at(diagonal, which, g)
                diagonal[node] += g.sum()
                surfaces += g.sum()
                rows += [which, np.full(which.size, node)]
                cols += [np.full(which.size, node), which]
                data += [-g, -g]

        for high, layer, face_index, sign in ((False, 0, 0, -1.0), (True, -1, -1, 1.0)):
            side = ("+" if high else "-") + "xyz"[a]
            which = cells[layer]
            kind = flow.kind[a][face_index]
            half = width[layer] / 2.0
            held = side_temperature.get(side)
            if held is not None:
                g = kk[layer] * area / half
                boundary.append((which.ravel(), g.ravel(), np.full(which.size, held - ambient)))
            elif outside_h > 0 and flow.side_kind(a, high) == "wall":
                g = area / (1.0 / outside_h + half / kk[layer])  # solid or air against the wall
                wall_here = kind == _WALL  # vent faces exchange with the room separately below
                boundary.append((which[wall_here], g[wall_here], np.zeros(int(wall_here.sum()))))
            through = (kind == _INLET) | (kind == _OPEN_LOW) | (kind == _OPEN_HIGH)
            opened = (kind == _OPEN_LOW) | (kind == _OPEN_HIGH)
            if opened.any():
                flux_out = sign * rho * cp * u[face_index] * area
                direct = kk[layer] * area / half
                # Hybrid scheme: whatever conduction the through-flow has not overtaken.
                conduct = np.maximum(np.maximum(-flux_out, direct - flux_out / 2.0), 0.0) - np.maximum(-flux_out, 0.0)
                boundary.append((which[opened], conduct[opened], np.zeros(int(opened.sum()))))
            if through.any():
                f = sign * rho * cp * u[face_index] * area  # heat capacity flow leaving
                stream.append((which[through], f[through]))
                np.add.at(net_mass, which[through], f[through])
                open_area += float(np.broadcast_to(area, through.shape)[through & (kind != _INLET)].sum())

    for which, f in stream:
        # Outflow carries the cell's temperature; inflow arrives at ambient (theta 0) and adds nothing.
        np.add.at(diagonal, which, np.maximum(f, 0.0))
    for which, g, reference in boundary:
        np.add.at(diagonal, which, g)
        np.add.at(rhs, which, g * reference)
    for dofs, conductance, reference in sinks:
        which = cell_of_dof[dofs]
        np.add.at(diagonal, which, conductance)
        np.add.at(rhs, which, conductance * (reference - ambient))
        boundary.append((which, conductance, np.full(which.size, reference - ambient)))
    for offset, junction in enumerate(junctions):
        row = n_cells + offset
        rhs[row] += junction.power
        for dof, g in junction.links:
            cell = cell_of_dof[dof]
            diagonal[row] += g
            diagonal[cell] += g
            rows.append(np.array([row, cell]))
            cols.append(np.array([cell, row]))
            data.append(np.array([-g, -g]))

    if radiating:
        opening = open_area * SIGMA * 4.0 * ambient**3
        diagonal[node] += opening
        if surfaces + opening == 0:
            diagonal[node] = 1.0
    else:
        opening = 0.0
        diagonal[node] = 1.0
    # While mass is not yet conserved, keep each row dominant without biasing the answer.
    extra = np.maximum(-net_mass, 0.0)
    diagonal[:n_cells] += extra
    rhs[:n_cells] += extra * previous.ravel()

    if unsteady is not None:
        dt, old = unsteady
        stored = (np.where(fluid, rho * cp, mesh.rho * mesh.cp) * flow.volume).ravel() / dt
        diagonal[:n_cells] += stored
        rhs[:n_cells] += stored * old.ravel()
    diagonal = np.where(np.abs(diagonal) < 1e-20, 1e-20, diagonal)
    every = np.arange(total)
    matrix = coo_matrix((np.concatenate([diagonal, *data]),
                         (np.concatenate([every, *rows]), np.concatenate([every, *cols]))),
                        shape=(total, total)).tocsc()
    guess = np.zeros(total)
    guess[:n_cells] = previous.ravel()
    guess[n_cells:] = cache.get("extra", np.zeros(total - n_cells))
    solution = None
    if total > 1500:
        # Multigrid copes with the jump from copper to air, which defeats simpler preconditioners.
        residual = rhs - matrix @ guess
        rows_first = matrix.tocsr()
        for attempt in range(2):
            if "amg" not in cache or cache["age"] >= 25 or attempt:
                cache["amg"] = pyamg.ruge_stuben_solver(rows_first).aspreconditioner(cycle="V")
                cache["age"] = 0
            step, info = bicgstab(rows_first, residual, rtol=1e-3, maxiter=60, M=cache["amg"])
            cache["age"] += 1
            if info == 0:
                solution = guess + step
                break
    if solution is None:
        solution = spsolve(matrix, rhs)
    if not np.all(np.isfinite(solution)):
        raise RuntimeError("The temperature solution is not finite. Is there any path for heat to leave?")

    cells = solution[:n_cells]
    air_out = float(sum(np.sum(np.maximum(f, 0.0) * cells[w]) for w, f in stream))
    fixed = float(sum(np.sum(g * (cells[w] - r)) for w, g, r in boundary))
    through = float(sum(np.sum(np.abs(g * (cells[w] - r))) for w, g, r in boundary)) / 2.0 + abs(air_out)
    if radiating:
        fixed += opening * float(solution[node])
        cache["radiant"] = ambient + float(solution[node]) if surfaces + opening > 0 else ambient
    cache["extra"] = solution[n_cells:]
    junction_values = {j.name: float(solution[n_cells + i] + ambient) for i, j in enumerate(junctions)}
    return cells.reshape(flow.n), junction_values, dict(air=air_out, fixed=fixed, through=through)
