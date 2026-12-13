"""Airflow solver against analytic and published benchmark results."""
import numpy as np
import pytest

from thermalsim import Project
from thermalsim.airflow import FanCurve
from thermalsim.airprops import air_at
from thermalsim.cfd import solve_flow
from thermalsim.correlations import G
from thermalsim.materials import default_library
from thermalsim.mesh import build_mesh
from thermalsim.objects import PCB, Block, Component, CopperLayer, Fan
from thermalsim.session import load_session, save_session

ROOM = 300.0


def test_developed_channel_flow_matches_poiseuille():
    height, length, speed = 0.01, 0.12, 0.2
    mesh = build_mesh((length, 0.005, height), [], default_library(), max_cell=0.0005)  # 20 cells across the gap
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


def _box():
    project = Project((0.1, 0.06, 0.03), max_cell=0.004)
    project.add(Block("chip", (0.045, 0.025, 0.0), (0.012, 0.012, 0.004), "aluminum_6061", power=2.0))
    return project


def test_fan_without_resistance_runs_near_free_delivery():
    project = _box()
    project.add(Fan("fan", FanCurve(p0=20, qmax=0.002), axis="+x", origin=(0.0, 0.0, 0.0), size=(0.008, 0.06, 0.03)))
    result = project.solve_flow(sides={"-x": "open", "+x": "open"})
    assert result.converged
    assert 0.9 * 0.002 < result.fan_flow_m3s <= 0.002
    assert abs(result.balance_w) < 0.02


def test_sealed_box_circulates_and_loses_heat_through_its_walls():
    result = _box().solve_flow(sides={}, outside_h=10.0)
    assert result.converged and result.max_speed > 0.05
    assert abs(result.balance_w) < 0.02


def test_compact_package_junction_and_more_air():
    project = Project((0.05, 0.05, 0.004), max_cell=0.005)
    project.add(PCB("board", (0.01, 0.01, 0.0), (0.03, 0.03, 0.0016), "fr4", copper=(CopperLayer(0.5, 35e-6),)))
    project.add(Component("u1", (0.02, 0.02, 0.0016), (0.01, 0.01, 0.002), "mold_compound", power=0.5,
                          theta_jc=5.0, theta_jb=10.0, board="board"))
    bigger = project.with_air(0.01, 0.02, 0.03)
    assert bigger.size == pytest.approx((0.07, 0.07, 0.054))
    assert bigger.objects[0].origin == pytest.approx((0.02, 0.02, 0.02))
    assert project.objects[0].origin == (0.01, 0.01, 0.0)  # the original is untouched
    result = bigger.solve_flow()
    assert result.converged
    assert result.junctions["u1"] > result.objects["u1"].mean


def test_flow_results_survive_save_and_export(tmp_path):
    project = _box()
    solved = project.solve_flow(sides={"-x": ("inlet", 1.0), "+x": "open"})
    save_session(tmp_path / "a.tsim", {}, project)
    _state, again = load_session(tmp_path / "a.tsim")
    assert np.array_equal(again.result.velocity, solved.velocity)
    assert again.result.summary() == solved.summary()
    project.write_vtk(tmp_path / "a.vtk")
    assert "VECTORS velocity_m_per_s" in (tmp_path / "a.vtk").read_text()


def test_stop_ends_a_run_early():
    result = _box().solve_flow(stop=lambda: True)
    assert not result.converged and result.iterations == 0
