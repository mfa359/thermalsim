from pathlib import Path

import pytest

from thermalsim.kicad import import_kicad
from thermalsim.projectio import load_project, save_project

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
