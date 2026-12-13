import pytest

from thermalsim import catalog, jedec


def _cases():
    for key, entry in catalog.CATALOG.items():
        for preset in entry.presets or [None]:
            yield pytest.param(key, preset, id=f"{key}-{preset}")


@pytest.mark.parametrize("key,preset", list(_cases()))
def test_every_package_builds_and_conducts(key, preset):
    package = catalog.make(key, preset)
    cell = max(min(package.width, package.depth) / 14, 0.2)
    project = jedec._top_cold_model(package, 25.0, cell)
    face = "+z" if package.case_side == "top" else "-z"
    result = project.solve(dirichlet_sides={face: 25.0}, convection=("fixed", 0.0), radiation=False)
    assert result.converged
    assert result.power_w == pytest.approx(package.power)
    assert result.balance_w == pytest.approx(0.0, abs=1e-5 * package.power)
    hottest = max(s.maximum for s in result.objects.values()) - 273.15
    assert 25.0 < hottest < 500.0


@pytest.mark.parametrize("key", ["QFP", "WLCSP", "3D-IC"])
def test_board_level_metrics(key):
    package = catalog.make(key)
    metrics = jedec.theta_ja(package, cell=max(package.width / 16, 0.3))
    assert metrics["theta_ja"].value > metrics["psi_jb"].value > 0


def test_step_export(tmp_path):
    cad = pytest.importorskip("thermalsim.cad")
    pytest.importorskip("cadquery")
    package = catalog.make("WB-BGA")
    catalog.to_step(package, tmp_path / "p.step")
    bodies = cad.load(tmp_path / "p.step")
    # Trimmed parts fill the outline exactly once.
    die = 7 * 7 * 0.28
    total = sum(body.volume for body in bodies)
    assert total == pytest.approx(17 * 17 * (0.35 + 0.56 + 0.8), rel=1e-6)
    assert die < total
