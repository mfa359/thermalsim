import math

import pytest

from thermalsim import Project
from thermalsim.coldplate import ColdPlate
from thermalsim.joule import Current
from thermalsim.objects import Block
from thermalsim.projectio import load_materials_csv, load_powers_csv, load_project, save_project
from thermalsim.sweep import sweep

FIXED = dict(convection=("fixed", 0.0), radiation=False)


def _plate(power=50.0, flow=1.0):
    p = Project((0.1, 0.1, 0.02), max_cell=0.01)
    p.add(ColdPlate("plate", (0, 0, 0), (0.1, 0.1, 0.008), "copper", flow_lpm=flow, inlet_c=30.0))
    p.add(Block("source", (0.03, 0.03, 0.008), (0.04, 0.04, 0.004), "copper", power=power))
    return p


def test_cold_plate_heat_leaves_through_the_coolant():
    p = _plate()
    result = p.solve(**FIXED)
    perf = p.objects[0].performance()
    assert result.heat_to_fixed_w == pytest.approx(50.0)
    # Copper plate is nearly isothermal, so T - T_in is close to Q / G.
    mean = result.objects["plate"].mean - 273.15
    assert mean - 30.0 == pytest.approx(50.0 / perf["conductance"], rel=0.03)


def test_more_coolant_flow_runs_cooler():
    low = _plate(flow=0.5).solve(**FIXED).objects["source"].maximum
    high = _plate(flow=4.0).solve(**FIXED).objects["source"].maximum
    assert high < low


def _busbar(amps, alpha_override=None):
    p = Project((0.1, 0.01, 0.002), max_cell=0.005)
    if alpha_override is not None:
        import dataclasses
        p.materials["copper"] = dataclasses.replace(p.materials["copper"], resistivity_alpha=alpha_override)
    p.add(Block("bar", (0, 0, 0), (0.1, 0.01, 0.002), "copper"))
    p.add_current(Current("i", ("bar",), amps, ("bar", "-x"), ("bar", "+x")))
    return p


def test_busbar_resistance_and_loss():
    p = _busbar(20.0, alpha_override=0.0)
    result = p.solve(dirichlet_sides={"-x": 25.0, "+x": 25.0}, **FIXED)
    resistance = 1.72e-8 * 0.1 / (0.01 * 0.002)
    assert p.current_results["i"].resistance == pytest.approx(resistance, rel=1e-6)
    assert result.power_w == pytest.approx(20.0**2 * resistance, rel=1e-6)
    # Uniform heating, both ends held: parabolic profile, peak rise P L / (8 k A).
    rise = result.objects["bar"].maximum - 273.15 - 25.0
    assert rise == pytest.approx(result.power_w * 0.1 / (8 * 385.0 * 0.01 * 0.002), rel=0.02)


def test_hot_copper_dissipates_more():
    cold = _busbar(60.0, alpha_override=0.0).solve(dirichlet_sides={"-x": 25.0}, **FIXED)
    hot = _busbar(60.0).solve(dirichlet_sides={"-x": 25.0}, **FIXED)
    assert hot.converged
    assert hot.power_w > cold.power_w


def test_save_load_round_trip_gives_the_same_answer(tmp_path):
    p = _plate()
    path = tmp_path / "plate.json"
    save_project(p, path)
    q = load_project(path)
    assert q.solve(**FIXED).objects["source"].maximum == pytest.approx(
        p.solve(**FIXED).objects["source"].maximum
    )


def test_csv_import(tmp_path):
    p = _plate()
    (tmp_path / "power.csv").write_text("name,power_w\nsource,12.5\n")
    (tmp_path / "mat.csv").write_text("name,k,rho,cp\nfoam,0.03,40,1400\n")
    assert load_powers_csv(p, tmp_path / "power.csv") == 1
    assert load_materials_csv(p, tmp_path / "mat.csv") == 1
    assert p.objects[1].power == 12.5 and p.materials["foam"].k == 0.03


def test_sweep_keeps_failed_points(tmp_path):
    rows = sweep(lambda power: _plate(power), {"power": [10.0, -1.0, 20.0]},
                 csv_path=tmp_path / "s.csv", **FIXED)
    assert "error" in rows[1]
    assert rows[2]["Tmax source"] > rows[0]["Tmax source"]
    assert (tmp_path / "s.csv").exists()


def test_plots_render(tmp_path):
    pytest.importorskip("matplotlib")
    from thermalsim.plots import plot_history, plot_slice, save_figure

    p = _plate()
    p.solve(**FIXED)
    save_figure(plot_slice(p, "z"), str(tmp_path / "a.png"))
    result = p.solve(mode="transient", dt=1.0, t_end=5.0, **FIXED)
    save_figure(plot_history(result), str(tmp_path / "b.png"))
    assert math.isfinite(result.times[-1])
