from pathlib import Path

import numpy as np
import pytest

from thermalsim.kicad import import_kicad
from thermalsim.materials import pcb_conductivity
from thermalsim.projectio import load_project, save_project
from thermalsim.session import load_session, save_session

SAMPLE = Path(__file__).parent / "data" / "mini_v7.kicad_pcb"


def _board(tmp_path, body):
    """A 40 x 20 mm two-layer board with the given items."""
    path = tmp_path / "t.kicad_pcb"
    path.write_text(f"""(kicad_pcb (version 20221018)
  (general (thickness 1.6))
  (layers (0 "F.Cu" signal) (31 "B.Cu" signal) (44 "Edge.Cuts" user))
  (gr_rect (start 0 0) (end 40 20) (stroke (width 0.1)) (fill none) (layer "Edge.Cuts"))
  {body})""")
    return path


def _part(reference, x, y, size, layer="F.Cu"):
    return (f'(footprint "p" (layer "{layer}") (at {x} {y}) (fp_text reference "{reference}" (at 0 0))'
            f' (pad "1" smd rect (at 0 0) (size {size} {size}) (layers "{layer}")))')


def test_sample_board(tmp_path):
    project, report = import_kicad(SAMPLE)
    board, *parts = project.objects
    parts = [p for p in parts if not p.name.startswith("vias_")]
    assert board.size == pytest.approx((0.04, 0.02, 0.00158))
    assert sorted(report.imported) == ["J1", "R1"] and not report.skipped
    top, bottom = board.copper
    assert top.thickness == bottom.thickness == pytest.approx(35e-6)
    # Top layer: a 28.7 x 5 mm zone is 0.18 of the board, plus tracks and pads.
    assert 0.18 < top.coverage < 0.22
    assert 0 < bottom.coverage < 0.05
    parts[0].power = 0.25
    assert project.solve().converged
    save_project(project, tmp_path / "p.json")
    assert load_project(tmp_path / "p.json").objects[0].copper == board.copper


def test_zone_coverage_and_part_positions(tmp_path):
    zone = ('(zone (net 0) (layer "F.Cu") (filled_polygon (layer "F.Cu")'
            " (pts (xy 0 0) (xy 20 0) (xy 20 20) (xy 0 20))))")
    project, _ = import_kicad(_board(tmp_path, zone + _part("U1", 10, 5, 4) + _part("U2", 30, 15, 4, "B.Cu")))
    board = project.objects[0]
    assert board.copper[0].coverage == pytest.approx(0.5, abs=0.01)
    u1, u2 = sorted(project.objects[1:], key=lambda o: o.name)
    # KiCad counts y downwards, so y = 5 mm is 15 mm above the lower edge.
    assert (u1.origin[0] - board.origin[0], u1.origin[1] - board.origin[1]) == pytest.approx((0.008, 0.013), abs=4e-4)
    assert u1.origin[2] == pytest.approx(board.origin[2] + board.size[2])
    assert u2.origin[2] + u2.size[2] == pytest.approx(board.origin[2])


def test_busy_board_still_meshes(tmp_path):
    body = "".join(_part(f"R{i}_{j}", 1.3 + 1.93 * i, 1.1 + 1.87 * j, 0.3) for i in range(20) for j in range(10))
    project, report = import_kicad(_board(tmp_path, body))
    assert len(report.imported) == 200
    project.objects[1].power = 0.1
    result = project.solve()
    assert result.converged and result.power_w == pytest.approx(0.1)


def test_vias_under_a_part_cool_it(tmp_path):
    part = _part("U1", 20, 10, 4)
    vias = "".join(f'(via (at {19 + i} {9 + j}) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu"))'
                   for i in range(3) for j in range(3))

    def peak(body):
        project, _ = import_kicad(_board(tmp_path, body))
        project.objects[1].power = 0.5
        save_project(project, tmp_path / "v.json")
        result = load_project(tmp_path / "v.json").solve(dirichlet_sides={"-z": 25.0})
        return result.objects["U1"].maximum, [o.name for o in project.objects]

    bare, _ = peak(part)
    cooled, names = peak(part + vias)
    assert "vias_U1" in names and cooled < bare - 0.5


LEFT_PLANE = ('(zone (net 0) (layer "F.Cu") (filled_polygon (layer "F.Cu")'
              ' (pts (xy 0 0) (xy 20 0) (xy 20 20) (xy 0 20))))')


def test_local_copper_changes_temperature_at_equal_power(tmp_path):
    board_file = _board(tmp_path, LEFT_PLANE + _part("U1", 10, 10, 4) + _part("U2", 30, 10, 4))

    def compare(detailed):
        project, _ = import_kicad(board_file, local_copper=detailed, max_cell=0.0025)
        for component in project.objects[1:]:
            component.power = 0.25
        result = project.solve(convection=("fixed", 10), radiation=False)
        assert result.converged and abs(result.balance_w) < 1e-8
        assert result.power_w == pytest.approx(0.5)
        return result.objects["U2"].maximum - result.objects["U1"].maximum

    assert compare(False) == pytest.approx(0, abs=1e-6)
    assert compare(True) > 5  # the plane beneath U1 spreads heat better


def test_local_copper_follows_pcb_after_move_and_refinement(tmp_path):
    project, _ = import_kicad(_board(tmp_path, LEFT_PLANE), local_copper=True, max_cell=0.007)
    board = project.objects[0]
    board.power = 0.1
    project.refine(((0.0171, 0.0113, 0.01), (0.0283, 0.0261, 0.0116)), 0.0011)
    for model in (project, project.with_air(0.0073, 0.005, 0.008)):
        result = model.solve(convection=("fixed", 10), radiation=False)
        assert result.converged
        mesh = model.mesh
        mask = mesh.object_id == 0
        expected = pcb_conductivity(board.size[2], model.materials["fr4"].conductivity(),
                                    model.materials["copper"].conductivity()[0],
                                    [(layer.coverage, layer.thickness) for layer in board.copper])
        # Rebinning onto cells of unequal widths preserves total foil volume.
        assert np.average(mesh.kx[mask], weights=mesh.cell_volume[mask]) == pytest.approx(expected[0])
        assert np.ptp(mesh.kx[mask]) > 5
        assert np.ptp((mesh.rho * mesh.cp)[mask]) > 0
        assert mesh.kx[~mask].sum() == 0


def test_local_copper_counts_vias_outside_parts_once(tmp_path):
    via = '(via (at 10 5) (size 0.8) (drill 0.4) (layers "F.Cu" "B.Cu"))'
    project, _ = import_kicad(_board(tmp_path, via), local_copper=True, max_cell=0.005)
    assert len(project.objects) == 1
    board = project.objects[0]
    board.power = 0.25
    project.solve()
    mesh = project.mesh
    x, y, z = np.where((mesh.object_id == 0) & (mesh.kz > 0.35))
    # A via on a grid crossing contributes to all four cells in the correct quadrant.
    assert len(x) == 4
    assert np.all(mesh.x_edges[x] < board.origin[0] + 0.02)
    assert np.all(mesh.y_edges[y] >= board.origin[1] + 0.01 - 1e-10)
    area = 4 * 0.005**2
    fraction = np.pi * 25e-6 * (0.4e-3 - 25e-6) / area
    copper_k = project.materials["copper"].conductivity()[0]
    foil = [(layer.coverage * board.size[0] * board.size[1] / area, layer.thickness) for layer in board.copper]
    kz = pcb_conductivity(board.size[2], project.materials["fr4"].conductivity(), copper_k, foil)[2]
    assert mesh.kz[x, y, z] == pytest.approx((1 - fraction) * kz + fraction * copper_k, abs=1e-5)


def test_local_copper_round_trips_and_retains_y_orientation(tmp_path):
    project, report = import_kicad(SAMPLE, local_copper=True)
    assert any("Local copper" in note for note in report.notes)
    assert not any(obj.name.startswith("vias_") for obj in project.objects)
    detail = project.objects[0].copper_map
    assert detail.layer("F.Cu")[250, 30] == 1  # zone at x=25 mm and y=17 mm in KiCad
    assert detail.layer("F.Cu")[250, 170] == 0
    project.objects[1].power = 0.25
    save_project(project, tmp_path / "board.json")
    loaded = load_project(tmp_path / "board.json")
    assert loaded.objects[0].copper_map == detail
    before = loaded.solve()
    save_session(tmp_path / "board.tsim", {}, loaded)
    _, again = load_session(tmp_path / "board.tsim")
    assert again.objects[0].copper_map == detail
    assert np.array_equal(again.mesh.kx, loaded.mesh.kx)
    assert again.solve().objects["J1"].maximum == pytest.approx(before.objects["J1"].maximum)


def test_local_copper_in_airflow(tmp_path):
    board_file = _board(tmp_path, LEFT_PLANE + _part("U1", 10, 10, 4))
    project, _ = import_kicad(board_file, local_copper=True, margin=0.005)
    project.objects[1].power = 0.01
    result = project.solve_flow(sides={"-x": ("inlet", 0.5), "+x": "open"}, turbulence="laminar",
                                radiation=False, tol=1e-4)
    assert result.converged and abs(result.balance_w) < 1e-5
    assert result.objects["U1"].maximum > result.ambient
    assert np.ptp(project.mesh.kx[project.mesh.object_id == 0]) > 5
