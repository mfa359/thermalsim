"""Cross-check the desktop's diagnostics against the actual thermal mesh."""
import numpy as np
import pytest

from thermalsim import Block, Project
from thermalsim.interfaces import contacts
from thermalsim.mesh_report import inspect_mesh
from thermalsim.studies import Settings, preview_project, run

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")
from thermalsim.studio.viewport import contact_surface, grid_surface


def model():
    p = Project((0.025, 0.02, 0.01))
    p.add(Block("base", (0.005, 0.005, 0.002), (0.015, 0.01, 0.001), "copper"))
    p.add(Block("chip", (0.010, 0.008, 0.003), (0.005, 0.004, 0.002), "silicon"))
    return p


def test_preview_accepts_unpowered_geometry_while_solver_requires_power():
    p = model()
    report = inspect_mesh(preview_project(p, Settings()))
    assert report.mapped_w == 0
    assert report.mesh.n_solid > 0 and p.mesh is None
    with pytest.raises(ValueError, match="power"):
        run(p, Settings())


def test_preview_of_first_sweep_case_and_3d_shared_surface():
    p = model()
    settings = Settings(parameter="power_w", monitor="chip", values=(1, 2), local_mm=0.7)
    report = inspect_mesh(preview_project(p, settings))
    assert report.mapped_w == pytest.approx(1)
    solved = run(p, settings).project
    assert np.array_equal(solved.mesh.object_id, report.mesh.object_id)
    assert solved.result.power_w == pytest.approx(2)
    row, = contacts(solved)
    surface = contact_surface(solved.mesh, 0, 1)
    assert row.area_mm2 == pytest.approx(20)
    assert surface.area == pytest.approx(row.area_mm2)
    assert np.allclose(surface.points[:, 2], 3)
    assert p.objects[1].power == 0 and p.refinements == []


def test_cfd_preview_preserves_air_vents_and_consistent_cell_identifiers():
    p = model()
    p.objects[1].power = 0.1
    case = Settings(mode="cfd_vents", air_mm=5, cell_mm=3, turbulence="laminar", iterations=5)
    report = inspect_mesh(preview_project(p, case))
    actual = run(p, case).project.mesh
    assert np.array_equal(actual.object_id, report.mesh.object_id)
    assert len(actual.sources) == len(p.objects) + 2
    for axis in "XYZ":
        surface = grid_surface(report.mesh, axis, 0.45)
        assert np.array_equal(actual.object_id.ravel(order="F")[surface["cell"]], surface["part"])
