"""Desktop study API, physics checks and a headless Qt form round-trip."""
import csv
import json
from dataclasses import replace

import numpy as np
import pytest

from thermalsim import Block, Project
from thermalsim.studies import MODES, Settings, run


def sample():
    p = Project((0.012, 0.012, 0.004), ambient_c=32, max_cell=0.003)
    p.add(Block("die", (0.001, 0.001, 0), (0.010, 0.010, 0.002), "copper", power=0.25))
    return p


def test_thermal_power_sweep_leaves_input_alone_and_records_failed_points(tmp_path):
    p = sample()
    settings = Settings(mode="fixed_h", monitor="die", h=50, radiation=False,
                        parameter="power_w", values=(0, 0.1, -1, 0.2))
    study = run(p, settings)
    assert p.result is None and p.mesh is None
    assert p.ambient_c == 32 and p.objects[0].power == 0.25
    a, b, bad, c = study.cases
    assert a["peak_c"] == pytest.approx(25)
    assert b["change_k"] == pytest.approx(c["monitor_c"] / 2 - 12.5)
    assert b["monitor_c"] == b["peak_c"]
    assert bad["status"] == "Failed" and "negative" in bad["error"]
    assert "change_k" not in c
    json.dumps(study.cases, allow_nan=False)
    path = tmp_path / "study.csv"
    study.export_csv(path)
    with path.open(encoding="utf-8-sig") as stream:
        table = list(csv.DictReader(stream))
    assert table[2]["error"] == bad["error"] and table[3]["Tmax die (°C)"] == str(c["peak_c"])


def test_mesh_comparison_and_stop_between_cases():
    p = sample()
    progress = []
    s = Settings(mode="bottom", bottom_c=20, monitor="die", parameter="cell_mm", values=(4, 2, 1))
    def interrupted():
        return bool(progress and progress[-1].startswith("Case 3/"))

    result = run(p, s, progress=progress.append, stop=interrupted)
    assert result.cancelled
    a, b = result.cases
    assert a["cells"] < b["cells"] and b["monitor_c"] < 25
    assert a["energy_ok"] and b["energy_ok"]
    finer = run(p, replace(s, local_mm=1, parameter=""))
    assert finer.cases[0]["cells"] > b["cells"]
    assert not p.refinements
    stopped = run(p, s, stop=lambda: True)
    assert stopped.cancelled and stopped.project is None


@pytest.mark.parametrize("mode", MODES)
def test_transient_all_boundaries_have_an_energy_check(mode, tmp_path):
    p = sample()
    if mode == "enclosure":
        from thermalsim import Fan, FanCurve
        p.add(Fan("existing", FanCurve(p0=15, qmax=0.0003), system_k=2e6))
    update = []
    s = Settings(mode=mode, dt=0.5, duration=1, cell_mm=3, air_mm=4, fan_lps=0.2)
    result = run(p, s, progress=update.append)
    case, = result.cases
    assert case["energy_ok"] and case["peak_c"] > 25
    assert case["residual_w"] == pytest.approx(0, abs=1e-5)
    if mode.startswith("cfd"):
        assert len(update) > 1 and "Iteration" in update[1]
        assert case["max_speed_mps"] > 0
        assert result.project.size[0] == pytest.approx(0.020)
    if mode in ("fan", "cfd_fan", "enclosure"):
        assert case["fan_lps"] > 0 and case["fan_pa"] > 0
    assert len(p.objects) == 1 and len(p.fans) == int(mode == "enclosure")
    result.export_history(tmp_path / "trace.csv")
    rows = (tmp_path / "trace.csv").read_text(encoding="utf-8-sig").splitlines()
    assert len(rows) == 4 and "Mean die (°C)" in rows[0]


@pytest.mark.parametrize("air", ["ambient", "enclosure"])
def test_transient_solver_balance_includes_solid_and_mixed_air_storage(air):
    from thermalsim.airprops import air_at

    p = Project((0.06, 0.06, 0.06), max_cell=0.01)
    p.add(Block("resistor", (0.02, 0.02, 0.02), (0.02, 0.02, 0.02), "copper", power=10))
    dt = 2
    r = p.solve(mode="transient", dt=dt, t_end=3 * dt, radiation=False, convection=("fixed", 1000),
                air=air, mass_flow=0.001, initial_c=45, inlet_c=30)
    trace = r.object_mean_history["resistor"]
    material = p.materials["copper"]
    storage = material.rho * material.cp * 0.02**3 * (trace[-1] - trace[-2]) / dt
    if air == "enclosure":
        state = air_at(30 + 273.15)
        air_storage = state.rho * state.cp * p.mesh.fluid_volume * (r.air_history[-1] - r.air_history[-2]) / dt
        assert abs(air_storage) > 1e-3
        storage += air_storage
    assert storage < 0  # initial temperature exceeds equilibrium
    assert r.power_w - storage - r.heat_to_fixed_w - r.enthalpy_w == pytest.approx(0, abs=1e-8)
    assert r.balance_w == pytest.approx(0, abs=1e-8)


def test_study_archive_preserves_transient_history(tmp_path):
    from thermalsim.session import load_session, save_session
    from thermalsim.studies import StudyResult

    original = run(sample(), Settings(mode="fan", duration=2.0))
    path = tmp_path / "case.tsim"
    save_session(path, {"cases": original.cases}, original.project)
    state, project = load_session(path)
    restored = StudyResult(project, state["cases"])
    restored.export_history(tmp_path / "trace.csv")
    assert restored.cases == original.cases
    assert np.allclose(restored.project.result.air_history, original.project.result.air_history)


def test_cfd_stop_does_not_publish_partial_field():
    update = []
    result = run(sample(), Settings(mode="cfd_forced", air_mm=4), progress=update.append,
                 stop=lambda: len(update) >= 2)
    assert result.cancelled and not result.cases and result.project is None


@pytest.mark.parametrize("settings", [Settings(), Settings(mode="fixed_h", radiation=False), Settings(duration=10)])
def test_thermal_stop_does_not_publish_partial_field(settings):
    update = []
    result = run(sample(), settings, progress=update.append, stop=lambda: len(update) >= 2)
    assert result.cancelled and not result.cases and result.project is None
    assert ("Time 1 / 10" if settings.duration else "Iteration 1") in update[1]


def test_thermal_progress_and_cancel_through_project_api():
    from concurrent.futures import CancelledError

    p = sample()
    p.solve()
    progress = []
    with pytest.raises(CancelledError):
        p.solve(mode="transient", dt=0.25, t_end=10, progress=lambda *args: progress.append(args),
                stop=lambda: len(progress) >= 3)
    assert p.result is None
    assert [row[2] for row in progress] == [0.25, 0.5, 0.75]


def test_swept_current_produces_joule_heat():
    p = sample()
    s = Settings(mode="bottom", monitor="die", parameter="amps", values=(10, 20))
    first, second = run(p, s).cases
    assert second["Loss study_dc (W)"] == pytest.approx(first["Loss study_dc (W)"] * 4, rel=1e-3)
    assert second["total_w"] > first["total_w"] > 0.25
    assert not p.currents


@pytest.mark.parametrize("kwargs", [
    dict(mode="bottom", cell_mm=-1),
    dict(duration=2, dt=0.7),
    dict(mode="cfd", monitor="die", amps=2),
    dict(mode="cfd", parameter="speed", values=(1,)),
    dict(mode="fan", fan_lps=0),
    dict(monitor="missing"),
    dict(local_mm=1),
    dict(mode="cfd_vents", air_mm=0),
    dict(ambient_c=np.nan),
    dict(parameter="cell_mm", values=(0, -1)),
])
def test_bad_study_settings(kwargs):
    with pytest.raises(ValueError):
        run(sample(), Settings(**kwargs))


def test_qt_study_editor(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    from thermalsim.study_panel import StudyPanel
    app = widgets.QApplication.instance() or widgets.QApplication([])
    panel = StudyPanel()
    panel.resize(340, 640)
    panel.show()
    panel.set_project(sample())
    panel.restore({"monitor": "die", "parameter": "cell_mm", "values": "4, 3, 2", "duration": "2"})
    state = json.loads(json.dumps(panel.state()))
    panel.restore({})
    assert panel.settings() == Settings()
    panel.restore(state)
    assert panel.settings().values == (4, 3, 2)
    panel.set_busy(True)
    assert panel.stop.isEnabled() and not panel.start.isEnabled()
    panel.set_busy(False)
    study = run(sample(), panel.settings())
    study.cases[-1]["Volume error die (%)"] = -0.125
    panel.show_result(study)
    app.processEvents()
    assert panel.table.rowCount() == 3 and panel.history.isEnabled()
    assert "Monitor change" in panel.detail.toPlainText()
    assert "Volume error die (%)   -0.125" in panel.detail.toPlainText()
    panel.table.selectRow(0)
    assert "Monitor change" not in panel.detail.toPlainText()
    panel.show_result(None)
    assert panel.table.rowCount() == 0 and not panel.csv.isEnabled()
    panel.close()
