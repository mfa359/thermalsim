import numpy as np
import pytest

from thermalsim import Project, jedec, matlib, packages
from thermalsim.objects import Block
from thermalsim.packages import Die


def test_every_library_material_is_valid():
    lib = matlib.library()
    for material in lib.values():
        material.validate()
        if material.k_range:
            low, high = material.k_range
            assert low <= max(material.conductivity()) <= high, material.name
    assert [m.name for m in matlib.find(category="Ceramic", min_k=100)] == ["ceramic_aln", "ceramic_beo"]


def test_silicon_conductivity_falls_with_temperature():
    def rise(flag):
        p = Project((0.01, 0.01, 0.002), max_cell=0.001)
        p.add(Block("s", (0, 0, 0), (0.01, 0.01, 0.002), "silicon", power=100.0))
        r = p.solve(dirichlet_sides={"-z": 125.0}, convection=("fixed", 0.0), radiation=False,
                    temperature_dependent=flag, tol=1e-4)
        assert r.converged
        return r.objects["s"].maximum - 398.15

    constant, varying = rise(False), rise(True)
    # Exact answer by Kirchhoff transform: the constant-k rise C (at 298 K) equals
    # the integral of (T/298)^-1.3 dT from the base temperature.
    n, t0, tr = 1.3, 398.15, 298.15
    exact = (t0 ** (1 - n) - (n - 1) * constant / tr**n) ** (1 / (1 - n)) - t0
    assert varying == pytest.approx(exact, rel=0.01)


def test_bump_layer_between_filler_and_solder():
    lib = matlib.library()
    layer = packages.bump_layer("b", 0.1, 0.2, lib["solder_sac"], lib["underfill"])
    fraction = np.pi * 0.01 / 4 / 0.04
    assert layer.conductivity()[2] == pytest.approx(fraction * 58 + (1 - fraction) * 0.6)
    assert 0.6 < layer.conductivity()[0] < layer.conductivity()[2]


@pytest.mark.parametrize("name", sorted(packages.TEMPLATES))
def test_templates_keep_the_die_power(name):
    package = packages.TEMPLATES[name]()
    project = jedec._top_cold_model(package, 25.0, cell=max(package.width / 16, 0.3))
    result = project.solve(dirichlet_sides={"+z": 25.0}, convection=("fixed", 0.0), radiation=False)
    assert result.power_w == pytest.approx(package.power)
    assert result.balance_w == pytest.approx(0.0, abs=1e-6 * package.power)


def test_hotspot_raises_junction_temperature():
    even = packages.flip_chip_bga(dies=(Die(width=10, depth=10, thickness=0.5, power=20),))
    spot = packages.flip_chip_bga(dies=(Die(width=10, depth=10, thickness=0.5, power=20,
                                           hotspots=((4, 4, 2, 2, 10),)),))
    assert spot.power == pytest.approx(20)
    assert jedec.theta_jc(spot, cell=1.0).value > 1.3 * jedec.theta_jc(even, cell=1.0).value


def test_power_map_csv(tmp_path):
    (tmp_path / "m.csv").write_text("1,2\n3,4\n")
    die = packages.power_map_csv(tmp_path / "m.csv", Die(width=4, depth=4))
    assert die.power == 10
    assert die.hotspots[0] == (0.0, 2.0, 2.0, 2.0, 1.0)


def test_jedec_metrics_have_the_expected_order():
    package = packages.wire_bond_bga()
    values = jedec.characterise(package, velocities=(0.0, 2.0), cell=1.0)
    assert values["theta_ja (2 m/s)"] < values["theta_ja (still air)"]
    assert values["theta_jb"] < values["theta_ja (still air)"]
    assert 0 < values["psi_jt"] < values["theta_ja (still air)"]
    assert values["theta_jc"] > 0


def test_zth_rises_to_theta_jc():
    package = packages.qfn()
    times, z = jedec.zth(package, t_end=100.0, cell=0.5)
    steady = jedec.theta_jc(package, cell=0.5).value
    assert np.all(np.diff(z) > -1e-9)
    assert z[0] < 0.2 * steady
    assert z[-1] == pytest.approx(steady, rel=0.02)
