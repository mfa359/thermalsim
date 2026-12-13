import numpy as np
import pytest

from thermalsim import Project, model2d, packages
from thermalsim.model2d import Edge, Model2D, Rect
from thermalsim.objects import Block
from thermalsim.session import load_session, save_session

INSULATED = {side: Edge() for side in model2d.SIDES}


def test_2d_wall_matches_series_resistance():
    # 10 mm wide, 1 mm silicon on 2 mm copper, heated layer on top, base held at 20 C.
    model = Model2D(
        [Rect("base", 0, 0, 10, 2, "copper"), Rect("si", 0, 2, 10, 1, "silicon"),
         Rect("heat", 0, 3, 10, 0.01, "silicon", power=50.0)],
        depth=10, cell=0.1, edges={**INSULATED, "bottom": Edge("temperature", 20.0)})
    result = model2d.solve(model)
    area = 0.01 * 0.01
    expected = 50.0 * (0.002 / (385 * area) + 0.001 / (148 * area))
    assert result.maxima["heat"] - 20.0 == pytest.approx(expected, rel=0.005)
    assert result.heat_out_w == pytest.approx(50.0)


def test_2d_convection_side():
    model = Model2D([Rect("a", 0, 0, 10, 10, "copper", power=1.0)], depth=10, cell=1.0, ambient_c=25.0,
                    edges={**INSULATED, "top": Edge("convection", 100.0)})
    hottest = model2d.solve(model).maxima["a"]
    assert hottest - 25.0 == pytest.approx(1.0 / (100.0 * 1e-4), rel=0.01)


def test_2d_needs_cooling_and_connection():
    with pytest.raises(RuntimeError, match="No side"):
        model2d.solve(Model2D([Rect("a", 0, 0, 1, 1, power=1)], edges=INSULATED))
    floating = Model2D([Rect("a", 0, 0, 1, 1), Rect("b", 0, 3, 1, 1, power=1)],
                       edges={**INSULATED, "bottom": Edge("temperature", 25)})
    with pytest.raises(RuntimeError, match="not connected"):
        model2d.solve(floating)


def test_2d_from_package_conserves_power_and_round_trips():
    model = model2d.from_package(packages.flip_chip_bga())
    result = model2d.solve(model)
    assert result.power_w == pytest.approx(10.0)
    again = Model2D.from_dict(model.to_dict())
    assert model2d.solve(again).maxima == pytest.approx(result.maxima)


def test_session_keeps_the_solved_field(tmp_path):
    project = Project((0.02, 0.02, 0.004), max_cell=0.002)
    project.add(Block("s", (0.005, 0.005, 0.0), (0.01, 0.01, 0.002), "copper", power=5.0))
    project.solve(dirichlet_sides={"-z": 25.0}, convection=("fixed", 0.0), radiation=False)
    path = tmp_path / "a.tsim"
    save_session(path, {"note": "x"}, project)
    state, loaded = load_session(path)
    assert state == {"note": "x"}
    np.testing.assert_allclose(loaded.result.temperature, project.result.temperature)
    np.testing.assert_array_equal(loaded.mesh.object_id, project.mesh.object_id)
    assert loaded.result.objects["s"].maximum == project.result.objects["s"].maximum
    assert loaded.result.summary() == project.result.summary()
    loaded.write_vtk(str(tmp_path / "a.vtk"))
    (tmp_path / "bad.tsim").write_text("nope")
    with pytest.raises(ValueError):
        load_session(tmp_path / "bad.tsim")


def test_render_and_3d_scene(tmp_path):
    pytest.importorskip("pyvista")
    from matplotlib.figure import Figure

    from thermalsim.render import draw_slice
    from thermalsim.view3d import build_scene, new_plotter

    project = Project((0.02, 0.02, 0.004), max_cell=0.001)
    project.add(Block("s", (0.005, 0.005, 0.0), (0.01, 0.01, 0.002), "copper", power=5.0))
    project.solve(dirichlet_sides={"-z": 25.0}, convection=("fixed", 0.0), radiation=False)
    figure = Figure()
    probe = draw_slice(project, "y", None, figure=figure, arrows=True)
    assert probe(10.0, 1.0) > 25.0 and probe(1.0, 1.0) is None
    figure.savefig(tmp_path / "m.png")
    mesh = project.mesh
    plotter = new_plotter((300, 200))
    build_scene(plotter, edges_mm=[mesh.x_edges * 1e3, mesh.y_edges * 1e3, mesh.z_edges * 1e3],
                ids=mesh.object_id, names=["s"], temperature=project.result.temperature - 273.15, cut=0.5)
    assert plotter.screenshot(return_img=True).std() > 5
    plotter.close()
