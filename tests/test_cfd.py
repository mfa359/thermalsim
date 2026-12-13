"""Airflow solver against analytic and published benchmark results."""
import numpy as np
import pytest

from thermalsim.airprops import air_at
from thermalsim.cfd import solve_flow
from thermalsim.correlations import G
from thermalsim.materials import default_library
from thermalsim.mesh import build_mesh
from thermalsim.objects import Block

ROOM = 300.0


def test_developed_channel_flow_matches_poiseuille():
    height, length, speed = 0.01, 0.12, 0.2
    mesh = build_mesh((length, 0.005, height), [], default_library(), max_cell=0.001)
    result = solve_flow(
        mesh, ambient=ROOM, gravity=(0, 0, 0), turbulence="laminar", radiation=False, tol=1e-5,
        sides={"-x": ("inlet", speed), "+x": "open", "-y": "symmetry", "+y": "symmetry"}, max_iter=600)
    assert result.converged
    u = result.velocity[0]
    station = u.shape[0] * 3 // 4
    assert u[station, 0].max() == pytest.approx(1.5 * speed, rel=0.02)
    air = air_at(ROOM)
    x = 0.5 * (mesh.x_edges[1:] + mesh.x_edges[:-1])
    p = result.pressure_field[:, 0, :].mean(axis=1)
    i, j = u.shape[0] // 2, u.shape[0] * 5 // 6
    gradient = (p[i] - p[j]) / (x[j] - x[i])
    assert gradient == pytest.approx(12 * air.rho * air.nu * speed / height**2, rel=0.04)


def _cavity(rayleigh, cells):
    """Square cavity, hot left wall, cold right wall: de Vahl Davis benchmark."""
    air = air_at(ROOM)
    delta = 10.0
    side = (rayleigh * air.nu * air.alpha / (G * delta / ROOM)) ** (1.0 / 3.0)
    mesh = build_mesh((side, side / cells, side), [], default_library(), max_cell=side / cells * (1 + 1e-9))
    result = solve_flow(
        mesh, ambient=ROOM, turbulence="laminar", radiation=False, tol=1e-4, max_iter=1500,
        sides={"-y": "symmetry", "+y": "symmetry"},
        side_temperature={"-x": ROOM + delta / 2, "+x": ROOM - delta / 2})
    assert result.converged
    dx = side / mesh.shape[0]
    wall = result.temperature[0].mean(axis=0)
    flux = air.k * np.mean(ROOM + delta / 2 - wall) / (dx / 2)
    return flux * side / (air.k * delta)


@pytest.mark.parametrize("rayleigh,nusselt,cells", [(1e4, 2.243, 32), (1e5, 4.519, 40)])
def test_heated_cavity_nusselt_number(rayleigh, nusselt, cells):
    assert _cavity(rayleigh, cells) == pytest.approx(nusselt, rel=0.05)


def test_heated_block_in_open_air_balances_energy():
    block = Block("chip", (0.015, 0.015, 0.02), (0.01, 0.01, 0.004), "aluminum_6061", power=0.5)
    mesh = build_mesh((0.04, 0.04, 0.06), [block], default_library(), max_cell=0.0025)
    result = solve_flow(mesh, ambient=ROOM, sides={s: "open" for s in ("-x", "+x", "-y", "+y", "-z", "+z")})
    assert result.converged, result.history[-3:]
    assert abs(result.balance_w) < 0.01 * 0.5
    assert 15 < result.objects["chip"].maximum - ROOM < 150
    # Buoyancy: the plume above the block rises.
    assert result.velocity[2][mesh.shape[0] // 2, mesh.shape[1] // 2, -3] > 0.02


def test_bad_boundary_settings_are_refused():
    mesh = build_mesh((0.02, 0.02, 0.02), [], default_library(), max_cell=0.01)
    with pytest.raises(ValueError, match="leave"):
        solve_flow(mesh, ambient=ROOM, sides={"-x": ("inlet", 1.0)})
    with pytest.raises(ValueError, match="use"):
        solve_flow(mesh, ambient=ROOM, sides={"-x": "window"})
