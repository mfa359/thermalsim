import numpy as np
import pytest

from thermalsim import MM, Block, Component, Fan, FanCurve, FinBank, Heatsink, Material, PCB, Project
from thermalsim.airprops import air_at
from thermalsim.mesh import build_mesh


def _filled(name, size, material, power=0.0, contact=0.0, priority=10):
    return Block(name, (0.0, 0.0, 0.0), size, material, priority=priority, power=power, contact_resistance=contact)


def test_uniform_bar_matches_the_linear_profile():
    length = 0.1
    project = Project((length, 0.01, 0.01), ambient_c=25.0, max_cell=0.01)
    project.materials["bar"] = Material("bar", 10.0, 1000.0, 1000.0, 0.0)
    project.add(_filled("bar", (length, 0.01, 0.01), "bar"))
    hot_c = 400.0 - 273.15
    cold_c = 300.0 - 273.15
    result = project.solve(
        convection=("fixed", 0.0),
        radiation=False,
        dirichlet_sides={"-x": hot_c, "+x": cold_c},
    )
    hot = hot_c + 273.15
    cold = cold_c + 273.15
    centers = 0.5 * (project.mesh.x_edges[:-1] + project.mesh.x_edges[1:])
    expected = hot + (cold - hot) * centers / length
    assert result.temperature[:, 0, 0] == pytest.approx(expected, abs=1e-6)
    assert result.balance_w == pytest.approx(0.0, abs=1e-8)
    assert result.converged


def test_contact_resistance_is_only_on_the_interface():
    project = Project((0.1, 0.01, 0.01), max_cell=0.01)
    project.materials["a"] = Material("a", 10.0, 1000.0, 1000.0, 0.0)
    project.materials["b"] = Material("b", 40.0, 1000.0, 1000.0, 0.0)
    project.add(Block("left", (0.0, 0.0, 0.0), (0.05, 0.01, 0.01), "a", contact_resistance=1.0e-3))
    project.add(Block("right", (0.05, 0.0, 0.0), (0.05, 0.01, 0.01), "b"))
    hot_c = 400.0 - 273.15
    cold_c = 300.0 - 273.15
    result = project.solve(
        convection=("fixed", 0.0),
        radiation=False,
        dirichlet_sides={"-x": hot_c, "+x": cold_c},
    )
    area = 0.01 * 0.01
    resistance = 0.05 / (10.0 * area) + 0.05 / (40.0 * area) + 1.0e-3 / area
    delta = (hot_c + 273.15) - (cold_c + 273.15)
    flow = delta / resistance
    dx = np.diff(project.mesh.x_edges)
    k_cold = project.mesh.kx[-1, 0, 0]
    conductance = k_cold * area / (dx[-1] / 2.0)
    numerical = conductance * (result.temperature[-1, 0, 0] - (cold_c + 273.15))
    assert numerical == pytest.approx(flow, rel=1e-6)
    assert result.balance_w == pytest.approx(0.0, abs=1e-8)


def test_two_resistor_junction_on_a_fixed_board():
    project = Project((0.02, 0.02, 0.004), max_cell=0.02)
    project.materials["boardmat"] = Material("boardmat", 1.0, 1000.0, 1000.0, 0.0)
    board = project.add(PCB("pcb", (0.0, 0.0, 0.0), (0.02, 0.02, 0.002), "boardmat"))
    project.add(
        Component(
            "U1",
            (0.0, 0.0, 0.0),
            (0.02, 0.02, 0.002),
            "mold_compound",
            power=2.0,
            theta_jb=5.0,
            include_body=False,
        ).place_on(board, 0.0, 0.0)
    )
    result = project.solve(
        convection=("fixed", 0.0),
        radiation=False,
        dirichlet_sides={"-z": 25.0},
    )
    face = 25.0 + 273.15
    # G = 2 k A / thickness for the half-cell face resistance.
    conductance = 2.0 * 1.0 * (0.02 * 0.02) / 0.002
    board_t = face + 2.0 / conductance
    assert result.objects["pcb"].mean == pytest.approx(board_t, abs=1e-6)
    assert result.junctions["U1"] == pytest.approx(board_t + 2.0 * 5.0, abs=1e-6)
    assert result.balance_w == pytest.approx(0.0, abs=1e-8)


def test_radiation_only_cube_matches_the_lumped_balance():
    project = Project((0.02, 0.02, 0.02), ambient_c=25.0, max_cell=0.02)
    project.materials["body"] = Material("body", 200.0, 2700.0, 900.0, 0.8)
    project.add(_filled("cube", (0.02, 0.02, 0.02), "body", power=1.0))
    result = project.solve(
        convection=("fixed", 0.0),
        radiation=True,
        max_iter=80,
        tol=0.005,
        relaxation=0.7,
    )
    ambient = 25.0 + 273.15
    area = 6.0 * 0.02 * 0.02
    sigma = 5.670374419e-8

    def imbalance(temperature):
        return 0.8 * sigma * area * (temperature**4 - ambient**4) - 1.0

    low, high = ambient, ambient + 200.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        if imbalance(mid) > 0:
            high = mid
        else:
            low = mid
    assert result.converged
    assert result.objects["cube"].mean == pytest.approx(0.5 * (low + high), abs=0.05)
    assert result.balance_w == pytest.approx(0.0, abs=1e-6)


def test_enclosure_flow_carries_the_power_away():
    project = Project((0.06, 0.06, 0.06), ambient_c=26.85, max_cell=0.02)
    project.materials["body"] = Material("body", 200.0, 2700.0, 900.0, 0.0)
    project.add(Block("block", (0.02, 0.02, 0.02), (0.02, 0.02, 0.02), "body", power=10.0))
    mass_flow = 0.01
    result = project.solve(
        air="enclosure",
        convection=("fixed", 1000.0),
        radiation=False,
        mass_flow=mass_flow,
    )
    inlet = 26.85 + 273.15
    cp = air_at(inlet, project.pressure).cp
    air = inlet + 10.0 / (mass_flow * cp)
    solid = air + 10.0 / (1000.0 * 6.0 * 0.02 * 0.02)
    assert result.air_temperature == pytest.approx(air, abs=1e-5)
    assert result.objects["block"].mean == pytest.approx(solid, abs=1e-4)
    assert result.enthalpy_w == pytest.approx(10.0, rel=1e-6)
    assert result.balance_w == pytest.approx(0.0, abs=1e-6)


def test_transient_backward_euler_matches_the_recurrence():
    project = Project((0.02, 0.02, 0.02), ambient_c=25.0, max_cell=0.02)
    project.add(_filled("cube", (0.02, 0.02, 0.02), "aluminum_6061"))
    dt = 5.0
    result = project.solve(
        mode="transient",
        dt=dt,
        t_end=50.0,
        initial_c=75.0,
        convection=("fixed", 10.0),
        radiation=False,
    )
    material = project.materials["aluminum_6061"]
    capacity = material.rho * material.cp * (0.02**3)
    conductance = 10.0 * 6.0 * 0.02 * 0.02
    ambient = 25.0 + 273.15
    temperature = 75.0 + 273.15
    history = [temperature]
    for _ in range(10):
        temperature = (capacity / dt * temperature + conductance * ambient) / (capacity / dt + conductance)
        history.append(temperature)
    assert result.object_mean_history["cube"] == pytest.approx(history, abs=1e-6)
    assert result.converged


def test_heatsink_lowers_the_source_temperature():
    def run(with_sink: bool) -> float:
        project = Project((0.06, 0.05, 0.03), ambient_c=25.0, max_cell=0.01)
        board = project.add(PCB("pcb", (0.005, 0.005, 0.0), (0.05, 0.04, 0.0016), "fr4"))
        chip = project.add(
            Component(
                "U1",
                (0.0, 0.0, 0.0),
                (0.012, 0.012, 0.002),
                "mold_compound",
                power=2.0,
                theta_jc=2.0,
                theta_jb=8.0,
            ).place_on(board, 0.02, 0.015)
        )
        if with_sink:
            project.add(
                Heatsink(
                    "hs",
                    (0.0, 0.0, 0.0),
                    (0.02, 0.02, 0.003),
                    "aluminum_6061",
                    fins=FinBank(n_fins=6, thickness=0.001, height=0.01),
                ).place_on(chip, center=True)
            )
        result = project.solve(radiation=False, max_iter=30, tol=0.05)
        assert result.converged
        assert abs(result.balance_w) < 1e-6
        return result.junctions["U1"]

    assert run(True) < run(False) - 2.0


def test_insulated_model_is_rejected():
    project = Project((0.02, 0.02, 0.02), max_cell=0.02)
    project.materials["body"] = Material("body", 10.0, 1000.0, 1000.0, 0.0)
    project.add(_filled("cube", (0.02, 0.02, 0.02), "body", power=1.0))
    with pytest.raises(RuntimeError, match="no path"):
        project.solve(convection=("fixed", 0.0), radiation=False)


def test_mesh_priority_and_thin_layer():
    domain = (0.02, 0.02, 0.01)
    low = Block("low", (0.0, 0.0, 0.0), (0.02, 0.02, 0.01), "plastic_abs", priority=1)
    high = Block("high", (0.004, 0.004, 0.004), (0.008, 0.008, 0.002), "copper", priority=5)
    film = Block("film", (0.0, 0.0, 0.004), (0.02, 0.02, 0.0001), "tim", priority=3)
    mesh = build_mesh(domain, [low, film, high], __import__("thermalsim").default_library(), max_cell=0.005)
    center = mesh.object_id[mesh.shape[0] // 2, mesh.shape[1] // 2, :]
    assert "high" in {mesh.sources[index].name for index in center if index >= 0}
    thickness = np.diff(mesh.z_edges)
    assert np.any(np.isclose(thickness, 0.0001))
    outside = Project(domain)
    with pytest.raises(ValueError, match="outside"):
        outside.add(Block("nope", (0.0, 0.0, 0.0), (0.03, 0.01, 0.01), "copper"))


def test_fan_operating_point_is_reported_for_an_enclosure():
    project = Project((0.08, 0.06, 0.04), ambient_c=25.0, max_cell=0.02)
    project.add_cabinet_walls(0.002)
    project.materials["body"] = Material("body", 50.0, 2700.0, 900.0, 0.0)
    project.add(Block("block", (0.03, 0.02, 0.015), (0.02, 0.02, 0.01), "body", power=5.0))
    project.add(Fan("blower", FanCurve(p0=40.0, qmax=0.004), axis="+x", system_k=40.0 / 0.004**2))
    result = project.solve(air="enclosure", radiation=False, convection=("fixed", 15.0))
    assert result.fan_flow_m3s == pytest.approx(0.004 / np.sqrt(2.0))
    assert result.enthalpy_w > 0.0
    assert result.air_temperature > 25.0 + 273.15
    assert abs(result.balance_w) < 1e-6
