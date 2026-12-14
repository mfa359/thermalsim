"""Mesh previews should diagnose loss of geometry or power without solving."""
import csv
from pathlib import Path

import numpy as np
import pytest

from thermalsim import PCB, Block, Component, Project, catalog, jedec
from thermalsim.kicad import import_kicad
from thermalsim.mesh_report import inspect_mesh
from thermalsim.objects import Opening


def test_preview_matches_solver_and_leaves_solved_model_untouched(tmp_path):
    project = Project((0.012, 0.008, 0.006), max_cell=0.004)
    project.add(Block("chip, top", (0, 0, 0), (0.006, 0.004, 0.002), "copper", power=0.8))
    project.refine(((0, 0, 0), (0.006, 0.004, 0.002)), 0.001)
    result = project.solve()
    previous = project.mesh
    report = inspect_mesh(project)
    assert project.mesh is previous and project.result is result
    assert report.mesh is not previous
    np.testing.assert_array_equal(report.mesh.object_id, previous.object_id)
    np.testing.assert_allclose(report.mesh.power, previous.power)
    chip, = report.objects
    assert (chip.nx, chip.ny, chip.nz, chip.cells) == (6, 4, 2, 48)
    assert chip.occupied_mm3 == pytest.approx(48)
    assert report.power_w == pytest.approx(report.mapped_w)
    assert not report.warnings
    assert inspect_mesh(project, max_cell=0.001).mesh.n_cells > report.mesh.n_cells
    assert project.max_cell == 0.004
    path = tmp_path / "quality.csv"
    report.export_csv(path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        row, = csv.DictReader(stream)
    assert row["name"] == "chip, top"
    assert int(row["grid_cells"]) == report.mesh.n_cells
    assert float(row["mapped_w"]) == pytest.approx(0.8)


def test_missing_powered_solids_are_reported_but_solver_remains_strict():
    p = Project((0.01, 0.01, 0.01))
    for name, power in (("covered", 1), ("hidden", 0), ("visible", 2)):
        p.add(Block(name, (0, 0, 0), p.size, "copper", power=power))
    report = inspect_mesh(p)
    assert [item.cells for item in report.objects] == [0, 0, 8]
    assert report.power_w == 3 and report.mapped_w == pytest.approx(2)
    assert "covered maps 0 of 1 W" in report.summary()
    assert "hidden has no mesh cells" in report.summary()
    assert p.objects[0].power == 1 and p.mesh is p.result is None
    with pytest.raises(ValueError, match="has power but no mesh cells"):
        p.solve()


def test_intentional_package_overlap_is_separate_from_shape_error():
    report = inspect_mesh(jedec.board_model(catalog.make("QFN"), cell=1))
    mold = next(row for row in report.objects if row.name == "U1.mold")
    assert mold.occupied_mm3 < mold.voxel_mm3
    assert mold.error_pct == 0 and "overlaps" in mold.note
    assert not any("mold" in line for line in report.warnings)
    assert report.mapped_w == pytest.approx(report.power_w)


def test_compact_power_and_opening_are_not_missing_solids():
    p = Project((0.01, 0.01, 0.01))
    p.add(PCB("board", (0, 0, 0), (0.01, 0.01, 0.002), "fr4"))
    p.add(Component("die", (0, 0, 0.002), (0.005, 0.005, 0.001), "silicon", power=3,
                    include_body=False, theta_jb=2, board="board"))
    p.add(Opening("inlet", (0, 0, 0.005), (0.001, 0.005, 0.005)))
    report = inspect_mesh(p)
    assert not report.warnings
    assert report.mesh.power.sum() == 0 and report.mapped_w == 3
    assert report.objects[1].cells == 0 and "Junction" in report.objects[1].note
    assert "opening" in report.objects[2].note
    p.objects[1].board = "missing"
    failed = inspect_mesh(p)
    assert failed.mapped_w == 0 and "Unconnected junction" in failed.summary()


def test_cad_volume_uses_the_surface_instead_of_the_bounds():
    pytest.importorskip("cadquery")
    from thermalsim.assembly import Assembly, part
    from thermalsim.cad_thermal import to_project

    p = to_project(Assembly([part("pin", "Cylinder", radius=2, height=3)]), cell_mm=5)
    report = inspect_mesh(p)
    pin, = report.objects
    assert pin.model_mm3 == pytest.approx(np.pi * 2**2 * 3, rel=0.005)
    assert pin.voxel_mm3 == pytest.approx(48, rel=0.005)
    assert pin.error_pct > 20
    assert any("pin" in w for w in report.warnings)
    finer, = inspect_mesh(p, max_cell=0.00025).objects
    assert abs(finer.error_pct) < 5


def test_kicad_uses_the_real_local_material_mesh():
    path = Path(__file__).parent / "data" / "mini_v7.kicad_pcb"
    p, _ = import_kicad(path, local_copper=True)
    p.objects[1].power = 0.25
    report = inspect_mesh(p)
    assert report.objects[0].name == "board"
    assert np.ptp(report.mesh.kx[report.mesh.object_id == 0]) > 1
    assert report.mapped_w == pytest.approx(0.25)


def test_aspect_ratios_and_guard_against_unreasonable_spacing():
    p = Project((0.01, 0.01, 0.01), max_cell=0.01)
    p.add(Block("film", (0, 0, 0), (0.01, 0.01, 0.00001), "tim"))
    report = inspect_mesh(p)
    assert report.stretched_cells == 1
    assert report.max_aspect == pytest.approx(1000)
    assert "thin layers" in report.summary()
    for size in (0, float("nan"), -1, 1e-14):
        with pytest.raises(ValueError, match="cell|Cell"):
            inspect_mesh(p, size)
