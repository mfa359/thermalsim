"""Polygon geometry, dimensional edits and Qt pointer interaction."""

import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QTimer, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from thermalsim import features, sketcher  # noqa: E402


def test_closed_concave_profile_round_trips_and_extrudes():
    pytest.importorskip("cadquery")
    poly = ((0, 0), (10, 0), (10, 4), (4, 4), (4, 6), (0, 6))
    assert sketcher.checked_area(poly) == sketcher.checked_area(poly[::-1]) == 48
    text = sketcher.profile_text(poly)
    assert features.points(text) == list(poly)
    f = features.feature("Extrude", points=text, height=3)
    assert features.create(f, None).volume == pytest.approx(144)


@pytest.mark.parametrize("bad", [
    [(0, 0), (1, 0)],
    [(0, 0), (1, 1), (float("inf"), 3)],
    [(0, 0), (1, 1), (1, 1), (1, 0)],
    [(0, 0), (2, 0), (1, 0), (1, 1)],  # folds back along an edge
    [(0, 0), (3, 0), (1, 0)],
    [(0, 0), (8, 5), (2, 5), (6, 0)],  # unequal bowtie
    [(0, 0), (8, 0), (8, 5), (4, 0), (0, 5)],  # touches another edge
])
def test_profile_rejects_invalid_geometry(bad):
    with pytest.raises(ValueError):
        sketcher.checked_area(bad)


def test_orthogonal_snap_and_size_anchored_at_negative_corner():
    assert sketcher.snap(1.7, 8.2, 0.5, (0.4, 0)) == (0.4, 8)
    assert sketcher.snap(-1.6, 1.4, 0.25) == (-1.5, 1.5)
    poly = ((-1, -2), (3, -2), (-1, 0))
    assert sketcher.resize_profile(poly, 10, 1) == ((-1, -2), (9, -2), (-1, -1))
    with pytest.raises(ValueError, match="Radius"):
        sketcher.checked_area(poly, revolve=True)
    with pytest.raises(ValueError):
        sketcher.resize_profile(poly, 0, 5)


def test_ortho_preserves_aligned_edges_and_midpoints():
    rect = [(0, 0), (4, 0), (4, 2), (4, 4), (0, 4)]
    assert sketcher.move_vertex(rect, 3, (6, 5), True) == [(0, 0), (6, 0), (6, 2), (6, 5), (0, 5)]
    assert sketcher.move_vertex(rect, 3, (6, 5), False) == [(0, 0), (4, 0), (4, 2), (6, 5), (0, 4)]


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def dialog(app):
    widget = sketcher.ProfileDialog(None, "0,0 20,0 20,10 0,10 0,0", "Extrude")
    widget.show()
    app.processEvents()
    yield widget
    widget.close()


def test_coordinate_and_length_edit_undo_redo(dialog):
    c = dialog.canvas
    assert len(c.vertices) == 4
    dialog.table.item(0, 2).setText("12")
    assert c.vertices[1] == (12, 0)
    dialog.table.item(1, 0).setText("0")
    assert not dialog.ok.isEnabled()
    dialog.back.click()
    assert c.vertices[1] == (12, 0) and dialog.ok.isEnabled()
    dialog.forward.click()
    assert not dialog.ok.isEnabled()
    dialog.back.click()
    dialog.table.item(0, 1).setText("NaN")
    assert c.vertices[0] == (0, 0)
    assert dialog.ok.isEnabled()
    c.select(0)
    dialog._action("Insert")
    assert c.vertices[1] == (6, 0)
    dialog._action("Delete")
    assert c.vertices[1] == (12, 0)


def test_draw_drag_and_close_profile(dialog):
    c = dialog.canvas
    dialog.modes.buttons()[1].click()
    for p in ((0, 0), (20, 0), (15, 9), (0, 0)):
        QTest.mouseClick(c, Qt.LeftButton, pos=c.screen(*p).toPoint())
    assert c.mode == "Edit" and dialog.ok.isEnabled()
    assert c.vertices == ((0, 0), (20, 0), (15, 9))
    QTest.mousePress(c, Qt.LeftButton, pos=c.screen(15, 9).toPoint())
    QTest.mouseMove(c, c.screen(12.1, 7.9).toPoint())
    QTest.mouseRelease(c, Qt.LeftButton, pos=c.screen(12.1, 7.9).toPoint())
    assert c.vertices[2] == (12, 8)
    dialog.modes.buttons()[2].click()
    QTest.mousePress(c, Qt.LeftButton, pos=c.screen(1, 1).toPoint())
    QTest.mouseRelease(c, Qt.LeftButton, pos=c.screen(8, 5).toPoint())
    assert sketcher.checked_area(c.vertices) == 28
    dialog.width_edit.setText("14")
    dialog._resize()
    assert sketcher.checked_area(c.vertices) == 56


def test_public_dialog_accept_cancel_contract(app):
    text = "0,0 5,0 5,5 0,5"
    QTimer.singleShot(0, lambda: app.activeModalWidget().ok.click())
    assert features.points(sketcher.edit_profile(None, text, "Loft")) == features.points(text)
    QTimer.singleShot(0, lambda: app.activeModalWidget().reject())
    assert sketcher.edit_profile(None, text, "Loft") is None
