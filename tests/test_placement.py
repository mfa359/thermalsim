"""Contact clipping, physical orientation and persistence for linked cooling."""
from dataclasses import replace

import numpy as np
import pytest

from thermalsim import Block, MM, Project
from thermalsim.cad_thermal import volume_check
from thermalsim.cooling import Mount, build, footprint
from thermalsim.session import load_session
from thermalsim.studio.document import Document

pytest.importorskip("cadquery")


def source():
    p = Project((0.032, 0.032, 0.032), max_cell=0.005)
    p.add(Block("chip", (0.010, 0.011, 0.012), (0.012, 0.010, 0.008), "silicon", power=1))
    return p


@pytest.mark.parametrize("face", ["+x", "-x", "+y", "-y", "+z", "-z"])
@pytest.mark.parametrize("pad", [0.0, 0.23])
def test_oriented_sink_with_partial_contact(face, pad):
    p = source()
    n = "xyz".index(face[1])
    sign = 1 if face[0] == "+" else -1
    uv = [i for i in range(3) if i != n]
    host = p.objects[0]
    w, d = np.asarray(host.size)[uv] / MM
    mount = Mount("chip", width=8, depth=6, base=1, height=4, count=4, thickness=0.5,
                  face=face, offset_u=w / 2 - 1, offset_v=2 - d / 2, pad=pad, contact=1e-5)
    f = footprint(p, mount)
    assert f.face == face and f.axes == tuple("xyz"[i] for i in uv)
    assert f.host_size == pytest.approx((w, d))
    assert f.area_mm2 == pytest.approx(5 * 5)
    assert f.coverage == pytest.approx(25 / (w * d))
    hardware, model = build(p, [mount])
    sink = model.objects[-1]
    assert np.array(sink.size)[uv] / MM == pytest.approx((8, 6))
    host_face = host.origin[n] + (host.size[n] if sign == 1 else 0)
    base_face = sink.origin[n] + (sink.size[n] if sign == -1 else 0)
    assert (base_face - host_face) / MM == pytest.approx(pad * sign)
    if pad:
        assert hardware.active["chip pad"].volume == pytest.approx(25 * pad)
        assert hardware.clearance("chip pad", "chip sink") == pytest.approx((0, 0))
    answer = model.solve(convection=("fixed", 20), radiation=False)
    assert answer.converged and abs(answer.balance_w) < 1e-7
    assert volume_check(hardware, model)["chip sink"] == pytest.approx(0, abs=1e-6)
    m = model.mesh
    ids = np.moveaxis(m.object_id, n, 0)
    if sign == -1:
        ids = ids[::-1]
    area = np.outer(*(np.diff(getattr(m, "xyz"[i] + "_edges")) / MM for i in uv))
    # Count actual material interfaces, not merely overlapping bounding boxes.
    for i in range(len(model.objects) - 1):
        assert np.sum((ids[:-1] == i) * (ids[1:] == i + 1) * area) == pytest.approx(25)
    layers = ((ids == len(model.objects) - 1) * area).sum(axis=(1, 2))
    assert layers[layers > 0][[0, -1]] == pytest.approx((48, 4 * 0.5 * 6))


def test_pad_only_rebuild_tracks_host_and_checks_area():
    p = source()
    m = Mount("chip", sink=False, face="+x", offset_u=-3, offset_v=2)
    hardware, _ = build(p, [m])
    assert hardware.measure("chip pad")["size"] == pytest.approx((0.25, 7, 6))
    p.objects[0].size = (0.012, 0.008, 0.007)
    assert footprint(p, m).area_mm2 == pytest.approx(25)
    assert build(p, [m])[0].active["chip pad"].volume == pytest.approx(25 * 0.25)


@pytest.mark.parametrize("kwargs", [{"face": "xyz"}, {"offset_u": float("nan")}, {"offset_v": float("inf")},
                                    {"offset_u": 13.5}, {"offset_v": -13}, {"offset_u": 1e6}])
def test_invalid_placement(kwargs):
    with pytest.raises(ValueError):
        build(source(), [Mount("chip", **kwargs)])


def test_clearance_inside_fin_channels_and_obstructed_face():
    p = source()
    p.add(Block("sensor", (0.015, 0.015, 0.022), (0.002, 0.002, 0.001), "copper"))
    mount = Mount("chip", width=10, depth=10, count=2, thickness=1, height=4, base=1, pad=0)
    hardware, _ = build(p, [mount])
    assert "chip sink" in hardware.active
    with pytest.raises(ValueError, match="overlaps sensor"):
        build(p, [replace(mount, count=3)])
    with pytest.raises(ValueError, match="overlaps sensor"):
        build(p, [replace(mount, base=3)])


@pytest.mark.parametrize("version", [2, 3])
def test_save_preserves_old_format_where_possible(version, tmp_path):
    mount = Mount("chip")
    if version == 3:
        mount = replace(mount, face="-y", offset_v=2)
    path = tmp_path / "test.tstudio"
    Document(source=source(), mounts=(mount,)).save(path)
    state, _ = load_session(path)
    assert state["studio"] == version
    assert ("face" in state["mounts"][0]) == (version == 3)
    assert Document.load(path).mounts == (mount,)
