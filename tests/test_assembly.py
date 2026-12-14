"""Parametric assembly regressions independent of the Qt workbench."""
import csv
import json
import math
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from thermalsim import MM, cad
from thermalsim.assembly import Assembly, History, demo, part
from thermalsim.cad_thermal import to_project, volume_check
from thermalsim.features import bounds, feature, imported
from thermalsim.projectio import load_project, save_project

pytest.importorskip("cadquery")


@pytest.mark.parametrize("kind,values,volume", [
    ("Cylinder", dict(radius=2, height=8, axis="y"), 32 * math.pi),
    ("Cone", dict(r1=3, r2=0, height=4), 12 * math.pi),
    ("Sphere", dict(radius=3), 36 * math.pi),
    ("Extrude", dict(points="0,0 6,0 6,2", height=5, plane="XZ"), 30),
    ("Revolve", dict(points="1,0 3,0 3,5 1,5", degrees=180), 20 * math.pi),
    ("Sweep", dict(points="0,0,0 3,4,0", radius=2), 20 * math.pi),
    ("Loft", dict(points="0,0 6,0 6,6 0,6", top="0,0 3,0 3,3 0,3", height=4), 84),
])
def test_parametric_features_match_analytic_volumes(kind, values, volume):
    model = Assembly([part("test", kind, material="copper", **values)])
    info = model.measure("test")
    assert info["volume"] == pytest.approx(volume)
    assert info["mass_g"] == pytest.approx(volume * 0.00896)
    if kind == "Extrude":
        low, high = bounds(model.active["test"])
        assert low == pytest.approx((0, -5, 0))
        assert high == pytest.approx((6, 0, 2))


@pytest.mark.parametrize("operation,expected", [
    (feature("Shell", thickness=0.5, face="+z"), 900 - 19 * 14 * 2.5),
    (feature("Chamfer", distance=0.5, edges="|Z"), 900 - 4 * 3 * 0.5**2 / 2),
    (feature("Pocket", width=5, depth=2, height=1), 890),
    (feature("Boss", points="0,0 5,0 5,4 0,4", z=3, height=2), 940),
    (feature("Cut sketch", points="0,0 5,0 5,4 0,4", height=2), 860),
    (feature("Linear array", count=3, dx=22), 2700),
    (feature("Polar array", count=4, axis="z", x=-10), 3600),
])
def test_feature_operations_on_plate(operation, expected):
    model = Assembly([part("plate", "Box", width=20, depth=15, height=3, operations=[operation])])
    assert model.measure("plate")["volume"] == pytest.approx(expected)


def test_transform_order_and_suppression():
    ops = [feature("Move", x=4), feature("Rotate", degrees=90, axis="z"),
           feature("Mirror", plane="XY"), feature("Scale", factor=2),
           feature("Move", x=10, suppressed=True)]
    model = Assembly([part("pad", "Box", width=4, depth=2, height=1, operations=ops)])
    info = model.measure("pad")
    assert info["centre"] == pytest.approx((-2, 12, -1))
    assert info["size"] == pytest.approx((4, 8, 2))
    assert info["area"] == pytest.approx(112)


def test_linked_assembly_rebuilds_after_upstream_edit_and_undo():
    design = demo()
    # Consumers can appear before the source they depend on.
    design.insert(0, part("Spare", "Copy", source="Heat sink", x=55))
    history = History(Assembly(design))
    original = history.model
    assert original.clearance("Board", "Heat sink") == pytest.approx((1.75, 0))
    assert not list(original.interferences())
    assert original.measure("Board")["volume"] == pytest.approx(
        (50 * 40 - 4 * (4 - math.pi) - 4 * math.pi * 1.6**2) * 1.6)
    design[1]["base"]["height"] += 2
    design[-1]["base"]["count"] = 6
    history.apply(design)
    rebuilt = history.model
    for name in ("Chip", "Thermal pad", "Heat sink", "Spare"):
        assert bounds(rebuilt.active[name])[0][2] - bounds(original.active[name])[0][2] == pytest.approx(2)
    assert rebuilt.measure("Spare")["volume"] == pytest.approx(30 * 24 * 2 + 6 * 24 * 10)
    history.step()
    assert history.model.parts == original.parts
    design[-1]["base"]["count"] = 35
    with pytest.raises(ValueError, match="Fins"):
        history.apply(design)
    assert history.model.parts == original.parts
    history.step(redo=True)
    assert history.model.parts == rebuilt.parts


@pytest.mark.parametrize("op,expected", [("Union", 1350), ("Subtract", 450), ("Intersect", 450)])
def test_boolean_consumes_tool_and_protects_power(op, expected):
    design = [part("base", "Box", power=3, operations=[feature(op, source="tool")]),
              part("tool", "Box", x=10)]
    model = Assembly(design)
    assert list(model.active) == ["base"]
    assert model.measure("base")["volume"] == pytest.approx(expected)
    assert [o.power for o in to_project(model).objects] == [3]
    design[1]["power"] = 1
    with pytest.raises(ValueError, match="consumed"):
        Assembly(design)
    design[0]["operations"][0]["suppressed"] = True
    assert list(Assembly(design).active) == ["base", "tool"]


def test_mate_negative_face_offsets_and_containment_collision():
    model = Assembly([part("box", "Box", width=10, depth=10, height=10),
                      part("insert", "Box", width=2, depth=2, height=2, x=4, y=4, z=4),
                      part("side", "Box", width=2, depth=2, height=2,
                           operations=[feature("Mate", source="box", face="-x", gap=1, u=2, v=-1)])])
    assert model.measure("side")["centre"] == pytest.approx((-2, 7, 4))
    assert model.clearance("side", "box") == pytest.approx((1, 0))
    assert model.clearance("box", "insert") == pytest.approx((0, 8))
    (collision,) = model.interferences()
    assert collision[:2] == ("box", "insert") and collision[2] == pytest.approx(8)
    with pytest.raises(ValueError, match="overlap"):
        to_project(model)


@pytest.mark.parametrize("design,problem", [
    ([part("first", "Copy", source="second"), part("second", "Copy", source="first")], "Circular"),
    ([part("child", "Copy", source="missing")], "Missing"),
    ([part("A", "Box"), part(" A ", "Box")], "unique"),
    ([part("A", "Box", power=-3)], "power"),
    ([part("A", "Box", contact=math.inf)], "contact"),
    ([part("A", "Box", cell=math.nan)], "cell"),
    ([part("A", "Box", material="unknown")], "material"),
    ([part("A", "Box", operations=[feature("Hole", x=100)])], "misses"),
    ([part("A", "Box", operations=[feature("Pocket")])], "entire"),
    ([part("A", "Revolve", degrees=400)], "360"),
    ([part("A", "Extrude", points="0,0 5,0 nan,0")], "points"),
])
def test_rebuild_rejects_invalid_specifications(design, problem):
    with pytest.raises(ValueError, match=problem):
        Assembly(design)


def test_coarse_thermal_grid_keeps_thin_features_and_round_trips(tmp_path):
    model = Assembly(demo())
    project = to_project(model, cell_mm=4, ambient=31)
    assert project.size == pytest.approx((0.060, 0.050, 0.02035))
    assert project.max_cell == pytest.approx(0.004)
    assert project.ambient_c == 31
    result = project.solve()
    assert result.converged
    assert result.power_w == pytest.approx(3)
    assert result.balance_w == pytest.approx(0, abs=1e-6)
    assert result.objects["Chip"].maximum > result.objects["Heat sink"].maximum
    # All 1 mm fins and the 0.25 mm pad must survive on a nominal 4 mm grid.
    errors = volume_check(model, project)
    for name in ("Chip", "Thermal pad", "Heat sink"):
        assert errors[name] == pytest.approx(0, abs=1e-5)
    # The round holes and fillets remain stair-stepped.
    assert abs(errors["Board"]) < 3

    path = tmp_path / "assembly.json"
    save_project(project, path)
    restored = load_project(path)
    again = restored.solve()
    assert again.converged
    assert volume_check(model, restored) == pytest.approx(errors, abs=1e-6)
    assert np.array_equal(restored.mesh.object_id, project.mesh.object_id)
    assert np.allclose(again.temperature, result.temperature, equal_nan=True)


def test_local_refinement_contact_and_shifted_pocket_floor():
    body = part("pocketed", "Box", width=10, depth=10, height=3, x=-15, contact=0.0002, cell=2, power=1,
                operations=[feature("Pocket", width=3, depth=4, height=2.8, x=-13, y=3, z=0.2)])
    model = Assembly([body])
    project = to_project(model, cell_mm=6)
    assert project.objects[0].contact_resistance == pytest.approx(0.0002)
    assert project.refinements[0][1] == pytest.approx(2 * MM)
    assert project.solve().converged
    assert volume_check(model, project)["pocketed"] == pytest.approx(0, abs=1e-7)
    assert np.min(np.diff(project.mesh.z_edges)) == pytest.approx(0.2 * MM)


def test_grid_too_coarse_to_capture_powered_ring_is_rejected():
    model = Assembly([part("ring", "Revolve", points="2,0 3,0 3,2 2,2", power=1)])
    project = to_project(model, cell_mm=10)
    # The only candidate cell is centred in the hole. Silently dropping 1 W is invalid.
    with pytest.raises(ValueError, match="ring.*no mesh cells"):
        project.solve()
    result = project.solve(max_cell=0.5 * MM)
    assert result.converged and result.power_w == pytest.approx(1)


@pytest.mark.parametrize("suffix", [".step", ".brep"])
def test_exchange_formats_and_embedded_solid_rebuild(tmp_path, suffix):
    model = Assembly([part("left", "Box", width=10, depth=6, height=1),
                      part("right", "Cylinder", x=20, radius=2, height=4)])
    path = tmp_path / ("assembly" + suffix)
    model.export(path)
    solids = cad.load(path)
    assert sorted(b.volume for b in solids) == pytest.approx([16 * math.pi, 60])
    parts = [part(f"body{i}", **imported(s)) for i, s in enumerate(solids)]
    restored = Assembly(json.loads(json.dumps(parts)))
    assert sorted(b.volume for b in restored.active.values()) == pytest.approx([16 * math.pi, 60])
    assert restored.clearance("body0", "body1") == pytest.approx((8, 0))


def test_bom_and_orthographic_sheet_after_preview(tmp_path):
    model = Assembly(demo())
    model.active["Board"].triangles_mm()
    model.export(tmp_path / "parts.csv")
    with (tmp_path / "parts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = {row["part"]: row for row in csv.DictReader(stream)}
    assert set(rows) == set(model.active)
    assert float(rows["Chip"]["power_W"]) == pytest.approx(3)
    assert float(rows["Heat sink"]["volume_mm3"]) == pytest.approx(3360)
    assert float(rows["Heat sink"]["mass_g"]) == pytest.approx(9.072)

    model.export(tmp_path / "drawing.svg")
    sheet = ET.parse(tmp_path / "drawing.svg").getroot()
    titles = [node.text for node in sheet.findall("{*}text")]
    assert {"TOP", "ISOMETRIC", "FRONT", "RIGHT"} <= set(titles)
    assert any("50.000 × 40.000 × 15.350 mm" in t for t in titles)
    views = sheet.findall("{*}svg")
    assert len(views) == 4 and all(v.findall(".//{*}path") for v in views)
