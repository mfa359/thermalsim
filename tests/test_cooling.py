"""Geometry and heat flow through CAD hardware attached to thermal objects."""
from pathlib import Path

import numpy as np
import pytest

from thermalsim import MM, catalog, jedec
from thermalsim.cad_thermal import volume_check
from thermalsim.cooling import Mount, build
from thermalsim.features import bounds
from thermalsim.kicad import import_kicad
from thermalsim.objects import Opening
from thermalsim.projectio import to_dict
from thermalsim.studies import Settings, run

pytest.importorskip("cadquery")
SAMPLE = Path(__file__).parent / "data" / "mini_v7.kicad_pcb"


def test_qfn_cooling_on_coarse_grid_conserves_power_and_fin_volume():
    package = catalog.make("QFN")
    source = jedec.board_model(package, cell=1)
    original = to_dict(source)
    hardware, project = build(source, [Mount("U1.mold", width=15, depth=12, base=1.5,
                                           count=6, thickness=0.8, height=6, pad=0.25)])
    assert to_dict(source) == original
    assert set(hardware.active) == {"U1.mold pad", "U1.mold sink"}
    assert hardware.active["U1.mold pad"].volume == pytest.approx(5 * 5 * 0.25)
    assert hardware.active["U1.mold sink"].volume == pytest.approx(12 * (15 * 1.5 + 6 * 0.8 * 6))
    assert hardware.clearance("U1.mold pad", "U1.mold sink") == pytest.approx((0, 0))

    settings = Settings(mode="fixed_h", h=20, radiation=False, cell_mm=4, monitor="U1.die.active")
    bare, cooled = (run(p, settings) for p in (source, project))
    for study in (bare, cooled):
        case, = study.cases
        assert case["converged"] and case["total_w"] == pytest.approx(package.power)
        assert case["residual_w"] == pytest.approx(0, abs=1e-6)
    assert cooled.cases[0]["monitor_c"] < bare.cases[0]["monitor_c"]
    temperatures = cooled.project.result.objects
    assert temperatures["U1.die.active"].maximum > temperatures["U1.mold pad"].maximum
    assert temperatures["U1.mold pad"].maximum > temperatures["U1.mold sink"].maximum > 298.15
    assert volume_check(hardware, cooled.project) == pytest.approx({"U1.mold pad": 0, "U1.mold sink": 0}, abs=1e-5)

    # Attaching to the buried die would replace mold material with cooling hardware.
    with pytest.raises(ValueError):
        build(source, [Mount("U1.die.active")])


def test_underside_sink_faces_away_from_board_after_cabinet_growth(tmp_path):
    path = tmp_path / SAMPLE.name
    path.write_text(SAMPLE.read_text().replace('"Connector:Pin_1x02" (layer "F.Cu")',
                                               '"Connector:Pin_1x02" (layer "B.Cu")'))
    source, _ = import_kicad(path, local_copper=True)
    next(o for o in source.objects if o.name == "J1").power = 0.25
    original = to_dict(source)
    mounts = [Mount("J1", pad=0, width=10, depth=7, base=1, height=12, count=4, thickness=0.5,
                    material="copper", contact=1e-5), Mount("R1", sink=False, pad=0.2)]
    hardware, project = build(source, mounts)
    assert to_dict(source) == original
    assert set(hardware.active) == {"J1 sink", "R1 pad"}
    objects = {o.name: o for o in project.objects}
    board, top, bottom = (objects[name] for name in ("board", "R1", "J1"))
    assert board.copper_map == source.objects[0].copper_map
    assert board.origin[2] > source.objects[0].origin[2]
    assert bottom.origin[2] + bottom.size[2] == pytest.approx(board.origin[2])
    assert objects["R1 pad"].size == pytest.approx((*top.size[:2], 0.2 * MM))
    assert objects["R1 pad"].origin[2] == pytest.approx(top.origin[2] + top.size[2])
    low, high = bounds(hardware.active["J1 sink"])
    assert high[2] * MM == pytest.approx(bottom.origin[2])
    assert low[2] >= -1e-8
    assert objects["J1 sink"].material == "copper"
    assert objects["J1 sink"].contact_resistance == pytest.approx(1e-5)

    result = project.solve(convection=("fixed", 20), radiation=False)
    assert result.converged and result.power_w == pytest.approx(0.25)
    mesh = project.mesh
    names = [o.name for o in mesh.sources]
    assert np.ptp(mesh.kx[mesh.object_id == names.index("board")]) > 0
    # Cross-sectional area should change from fin tips below to the full base next to J1.
    sink = mesh.object_id == names.index("J1 sink")
    area = (mesh.cell_volume * sink).sum(axis=(0, 1)) / np.diff(mesh.z_edges) / MM**2
    occupied = area[area > 0]
    assert occupied[[0, -1]] == pytest.approx([4 * 0.5 * 7, 10 * 7])


def test_rebuild_after_height_edit_keeps_pad_centered_and_clips_to_sink():
    source, _ = import_kicad(SAMPLE)
    host = next(o for o in source.objects if o.name == "J1")
    mount = Mount("J1", width=10, depth=3, contact=1e-5)
    first, project = build(source, [mount])
    objects = {o.name: o for o in project.objects}
    assert objects["J1 pad"].contact_resistance == pytest.approx(mount.contact)
    assert objects["J1 sink"].contact_resistance == 0
    host.size = (*host.size[:2], host.size[2] + 1.1 * MM)
    second, _ = build(source, [mount])
    pad = second.measure("J1 pad")
    assert pad["size"] == pytest.approx((host.size[0] / MM, 3, mount.pad))
    for name in ("J1 pad", "J1 sink"):
        centre = second.measure(name)["centre"]
        assert centre[:2] == pytest.approx([(host.origin[i] + host.size[i] / 2) / MM for i in (0, 1)])
        assert centre[2] - first.measure(name)["centre"][2] == pytest.approx(1.1)


def test_oversize_sink_cannot_move_a_cabinet_vent():
    source, _ = import_kicad(SAMPLE)
    source.add(Opening("vent", (0, 0, 0), (MM, MM, MM)))
    original = to_dict(source)
    with pytest.raises(ValueError):
        build(source, [Mount("R1", height=12)])
    assert to_dict(source) == original
    _, fitted = build(source, [Mount("R1", height=4)])
    assert fitted.size == source.size


@pytest.mark.parametrize("specs", [
    [{"target": "missing"}],
    [{"target": "R1", "pad": -0.1}],
    [{"target": "R1", "pad": 0, "sink": False}],
    [{"target": "R1", "count": 2.5}],
    [{"target": "R1", "width": 4, "count": 5, "thickness": 1}],
    [{"target": "R1", "material": "unknown"}],
    [{"target": "R1"}, {"target": "R1"}],
    [{"target": "R1", "width": 24}, {"target": "J1", "width": 24}],
])
def test_invalid_or_overlapping_mounts_leave_source_unchanged(specs):
    source, _ = import_kicad(SAMPLE)
    original = to_dict(source)
    with pytest.raises(ValueError):
        build(source, [Mount(**spec) for spec in specs])
    assert to_dict(source) == original
