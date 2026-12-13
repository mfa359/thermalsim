import math

import numpy as np
import pytest

from thermalsim import Project
from thermalsim.geometry import MeshSolid, points_inside
from thermalsim.idf import import_idf
from thermalsim.projectio import load_project, save_project

cad = pytest.importorskip("thermalsim.cad")
pytest.importorskip("cadquery")
pytest.importorskip("trimesh")


def test_modelling_operations_give_expected_volumes():
    plate = cad.box(10, 10, 2)
    assert (plate - cad.cylinder(2, 2, at=(5, 5, 0))).volume == pytest.approx(200 - math.pi * 8, rel=1e-6)
    assert (plate + cad.box(10, 10, 2, at=(0, 0, 2))).volume == pytest.approx(400)
    assert (plate & cad.box(5, 10, 2)).volume == pytest.approx(100)
    assert cad.box(1, 1, 1).linear_pattern(3, (2, 0, 0)).volume == pytest.approx(3)
    assert cad.box(1, 1, 1, at=(3, 0, 0)).circular_pattern(4).volume == pytest.approx(4)
    assert cad.extrude([(0, 0), (4, 0), (0, 3)], 2).volume == pytest.approx(12)
    assert cad.revolve([(0, 0), (2, 0), (2, 3), (0, 3)]).volume == pytest.approx(12 * math.pi)
    assert cad.sweep([(0, 0, 0), (10, 0, 0)], 1).volume == pytest.approx(10 * math.pi, rel=1e-3)
    assert plate.shell(0.5).volume < 200
    assert plate.fillet(0.5, "|Z").volume < 200
    assert plate.chamfer(0.3).volume < 200


def test_voxel_volume_of_a_cylinder():
    tris = cad.cylinder(5, 4, at=(5, 5, 0)).triangles_mm(0.01)
    c = np.arange(0.05, 10, 0.1)
    inside = points_inside(tris, c, c, np.arange(0.25, 4, 0.5))
    assert inside.sum() * 0.1 * 0.1 * 0.5 == pytest.approx(math.pi * 100, rel=0.01)


@pytest.mark.parametrize("suffix", [".step", ".stl", ".brep"])
def test_export_then_load(tmp_path, suffix):
    path = tmp_path / f"part{suffix}"
    cad.box(10, 8, 3).export(path)
    (body,) = cad.load(path)
    low, high = body.bounds()
    assert high - low == pytest.approx([10, 8, 3])


@pytest.mark.parametrize("suffix", [".obj", ".ply", ".off", ".glb", ".3mf"])
def test_mesh_formats(tmp_path, suffix):
    import trimesh

    path = tmp_path / f"part{suffix}"
    mesh = trimesh.creation.box((10, 8, 3))
    mesh.export(path)
    (body,) = cad.load(path, units="mm")
    low, high = body.bounds()
    assert high - low == pytest.approx([10, 8, 3], rel=1e-4)


def test_iges(tmp_path):
    from OCP.IGESControl import IGESControl_Writer

    writer = IGESControl_Writer()
    writer.AddShape(cad.box(10, 8, 3).shape.wrapped)
    writer.ComputeModel()
    assert writer.Write(str(tmp_path / "p.igs"))
    (body,) = cad.load(tmp_path / "p.igs")
    assert body.volume == pytest.approx(240, rel=1e-3)


def test_solidworks_files_are_refused_with_advice(tmp_path):
    with pytest.raises(ValueError, match="STEP"):
        cad.load(tmp_path / "a.sldprt")


def test_cad_shape_solves_like_a_block(tmp_path):
    from thermalsim.objects import Block

    def solve(obj):
        p = Project((0.02, 0.02, 0.004), max_cell=0.002)
        p.add(obj)
        return p, p.solve(dirichlet_sides={"-z": 25.0}, convection=("fixed", 0.0), radiation=False)

    _, a = solve(Block("s", (0.005, 0.005, 0.0), (0.01, 0.01, 0.002), "copper", power=5.0))
    p, b = solve(cad.box(10, 10, 2, at=(5, 5, 0)).to_solid("s", "copper", power=5.0))
    assert isinstance(p.objects[0], MeshSolid)
    assert b.objects["s"].maximum == pytest.approx(a.objects["s"].maximum, rel=1e-9)
    save_project(p, tmp_path / "m.json")
    again = load_project(tmp_path / "m.json").solve(
        dirichlet_sides={"-z": 25.0}, convection=("fixed", 0.0), radiation=False)
    assert again.objects["s"].maximum == pytest.approx(b.objects["s"].maximum)


EMN = """.HEADER
BOARD_FILE 3.0 "test" 2026/12/13.00:00:00 1
board MM
.END_HEADER
.BOARD_OUTLINE MCAD
1.6
0 0 0 0
0 50 0 0
0 50 40 0
0 0 40 0
0 0 0 0
.END_BOARD_OUTLINE
.PLACEMENT
"QFN32" "p1" U1
10 10 0 90 TOP PLACED
"QFN32" "p1" U2
30 20 0 0 BOTTOM PLACED
"NOPE" "x" R1
1 1 0 0 TOP PLACED
.END_PLACEMENT
"""
EMP = """.HEADER
LIBRARY_FILE 3.0 "test" 2026/12/13.00:00:00 1
.END_HEADER
.ELECTRICAL
"QFN32" "p1" MM 0.9
0 -3 -2 0
0 3 -2 0
0 3 2 0
0 -3 2 0
0 -3 -2 0
.END_ELECTRICAL
"""


def test_idf_board(tmp_path):
    (tmp_path / "b.emn").write_text(EMN)
    (tmp_path / "b.emp").write_text(EMP)
    project, report = import_idf(tmp_path / "b.emn", tmp_path / "b.emp")
    assert report.imported == ["U1", "U2"] and len(report.skipped) == 1
    board, u1, u2 = project.objects
    assert board.size == pytest.approx((0.05, 0.04, 0.0016))
    assert u1.size == pytest.approx((0.004, 0.006, 0.0009))  # rotated 90 degrees
    assert u2.origin[2] == pytest.approx(board.origin[2] - 0.0009)
    u1.power = 0.5
    assert project.solve().converged
