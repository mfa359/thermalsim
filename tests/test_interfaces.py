"""Analytical and saved-field checks for post-solve interface reports."""
import csv
from types import SimpleNamespace

import numpy as np
import pytest

from thermalsim import MM, Block, Material, Project
from thermalsim.interfaces import contacts, export_csv
from thermalsim.studies import StudyResult
from thermalsim.studio.document import Document


def _stack(transient=False):
    p = Project((0.005, 0.004, 0.00145), max_cell=0.0025)
    p.materials["pad"] = Material("pad", (6, 3, 2), 1500, 800)
    p.add(Block("base", (0, 0, 0), (0.005, 0.004, 0.001), "copper", contact_resistance=1e-5))
    p.add(Block("TIM, 50 µm", (0, 0, 0.001), (0.005, 0.004, 0.00005), "pad", contact_resistance=2e-5))
    p.add(Block("chip", (0, 0, 0.00105), (0.005, 0.004, 0.0004), "silicon", power=2))
    options = dict(mode="transient", dt=0.0001, t_end=0.0004) if transient else {}
    p.solve(convection=("fixed", 0), radiation=False, dirichlet_sides={"-z": 25}, **options)
    return p


def test_thin_layers_signed_heat_flux_and_explicit_drop(tmp_path):
    p = _stack()
    rows = contacts(p)
    first, second = rows
    assert [(row.a, row.b) for row in rows] == [("base", "TIM, 50 µm"), ("TIM, 50 µm", "chip")]
    for row in rows:
        assert row.axis == "Z"
        assert row.area_mm2 == pytest.approx(20)
        assert row.heat_w == pytest.approx(-2)
        assert row.flux_w_cm2 == pytest.approx(-10)
    assert first.contact_drop_k == pytest.approx(-3)
    assert second.contact_drop_k == pytest.approx(-2)
    k = p.materials["copper"].conductivity()[2]
    assert first.delta_k == pytest.approx(-1e5 * (0.0005 / k + 0.000025 / 2 + 3e-5))

    path = tmp_path / "contacts.csv"
    export_csv(rows, path)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        a, b = csv.DictReader(stream)
    assert a["b"] == b["a"] == "TIM, 50 µm"
    assert float(a["heat_w"]) == pytest.approx(-2)


@pytest.mark.parametrize("transient", [True, False])
def test_studio_reload_reconstructs_only_the_per_object_resistance(tmp_path, transient):
    p = _stack(transient)
    path = tmp_path / "sandwich.tstudio"
    Document(source=p, result=StudyResult(p, [])).save(path)
    loaded = Document.load(path).result.project
    assert not hasattr(loaded.mesh, "contact_r")
    assert contacts(loaded) == contacts(p)
    if transient:
        # The upper chip stores some of the 2 W. Only the rest reaches the pad.
        history = loaded.result.object_mean_history["chip"]
        chip = loaded.materials["silicon"]
        stored = chip.rho * chip.cp * 0.005 * 0.004 * 0.0004 * (history[-1] - history[-2]) / 0.0001
        assert 0 < stored < 2
        assert contacts(loaded)[1].heat_w == pytest.approx(stored - 2)


def _field(labels, temps, x, y, z):
    ids = np.array(labels)[:, :, None]
    sources = [SimpleNamespace(name="Zinc"), SimpleNamespace(name="Aluminum")]
    k = np.ones(ids.shape)
    mesh = SimpleNamespace(object_id=ids, sources=sources, x_edges=np.array(x) * MM, y_edges=np.array(y) * MM,
                           z_edges=np.array(z) * MM, kx=k, ky=k, kz=k, contact_r=np.zeros_like(k))
    return SimpleNamespace(mesh=mesh, result=SimpleNamespace(temperature=np.array(temps, float)[:, :, None]))


def test_disjoint_patches_and_opposite_signed_contributions_ignore_air():
    # Same two materials touch on each side of a gap, with 3x more area on the right.
    p = _field([[0, 1], [-1, -1], [1, 0]], [[320, 300], [np.nan, np.nan], [310, 300]],
               [0, 1, 2, 5], [0, 1, 2], [0, 2])
    row, = contacts(p)
    assert (row.a, row.b, row.axis) == ("Zinc", "Aluminum", "Y")
    assert row.area_mm2 == pytest.approx(8)
    assert row.delta_k == pytest.approx((20 - 30) / 4)
    assert row.heat_w == pytest.approx((2e-6 * 20 - 6e-6 * 10) / 0.001)
    assert row.contact_drop_k == 0
    p.mesh.object_id[0, 1, 0] = 0
    p.mesh.object_id[2, 0, 0] = 0
    assert contacts(p) == []


def test_nonuniform_anisotropic_checkerboard_weights_each_face_before_combining():
    p = _field([[0, 1], [1, 0]], [[303, 298], [293, 292]], [0, 1, 3], [0, 3, 7], [0, 5])
    p.mesh.kx = np.array([[10, 20], [30, 40]], float)[:, :, None]
    p.mesh.ky = np.array([[2, 4], [8, 16]], float)[:, :, None]
    p.mesh.contact_r = np.array([[100, 200], [300, 400]])[:, :, None] * 1e-6
    # X faces (two rows), then Y faces (two columns).
    area = np.array([15, 20, 5, 10]) * 1e-6
    jump = np.array([10, -6, 5, -1])
    explicit = np.array([400, 600, 300, 700]) * 1e-6
    halves = np.array([0.5 / 10 + 1 / 30, 0.5 / 20 + 1 / 40,
                       1.5 / 2 + 2 / 4, 1.5 / 8 + 2 / 16]) * MM
    flow = jump * area / (halves + explicit)
    row, = contacts(p)
    assert row.axis == "X+Y"
    assert row.area_mm2 == pytest.approx(50)
    assert row.heat_w == pytest.approx(flow.sum())
    assert row.delta_k == pytest.approx(np.average(jump, weights=area))
    assert row.contact_drop_k == pytest.approx(flow @ explicit / area.sum())


def test_cfd_heat_goes_through_joint_before_reaching_air(tmp_path):
    p = Project((0.01, 0.01, 0.003), max_cell=0.001)
    p.add(Block("heater", (0, 0, 0), (0.01, 0.01, 0.001), "copper", power=0.01, contact_resistance=0.002))
    p.add(Block("lid", (0, 0, 0.001), (0.01, 0.01, 0.001), "aluminum_6061", contact_resistance=0.01))
    p.solve_flow(sides={}, turbulence="laminar", radiation=False, dirichlet_sides={"+z": 25})
    assert p.result.converged
    row, = contacts(p)
    assert row.area_mm2 == pytest.approx(100)
    assert row.heat_w == pytest.approx(0.01)
    assert row.contact_drop_k == pytest.approx(1.2)
    path = tmp_path / "air.tstudio"
    Document(source=p, result=StudyResult(p, [])).save(path)
    assert contacts(Document.load(path).result.project) == [row]


def test_joule_heat_reaches_the_plate_even_with_no_assigned_part_power():
    from thermalsim.joule import Current

    p = Project((0.04, 0.01, 0.002), max_cell=0.005)
    p.add(Block("bar", (0, 0, 0.001), (0.04, 0.01, 0.001), "copper"))
    p.add(Block("plate", (0, 0, 0), (0.04, 0.01, 0.001), "aluminum_6061"))
    p.add_current(Current("supply", ("bar",), 20, ("bar", "-x"), ("bar", "+x")))
    p.solve(convection=("fixed", 0), radiation=False, dirichlet_sides={"-z": 25})
    row, = contacts(p)
    assert row.heat_w > 0
    assert row.heat_w == pytest.approx(20 ** 2 * p.current_results["supply"].resistance)
    assert row.contact_drop_k == 0


def test_missing_data_is_never_replaced_with_nominal_conductivity():
    with pytest.raises(ValueError, match="Solve"):
        contacts(Project((1, 1, 1)))
    p = _stack()
    p.mesh.kz = None
    with pytest.raises(ValueError, match="kz"):
        contacts(p)
    p = _field([[0], [1]], [[300], [310]], [0, 1, 2], [0, 1], [0, 1])
    p.mesh.contact_r = None
    with pytest.raises(ValueError, match="contact resistance"):
        contacts(p)
