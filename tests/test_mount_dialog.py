"""Qt placement checks. The CAD collision check runs only after Apply."""
import pytest

pytest.importorskip("PySide6")
from PySide6.QtCore import QPointF, QTimer, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from thermalsim import Block, Project  # noqa: E402
from thermalsim.cooling import Mount  # noqa: E402
from thermalsim.studio.forms import edit_cooling  # noqa: E402
from thermalsim.studio.mount_dialog import MountDialog  # noqa: E402


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    return QApplication.instance() or QApplication([])


@pytest.fixture
def source():
    p = Project((0.1, 0.1, 0.1))
    p.add(Block("IC", (0.01, 0.01, 0.01), (0.012, 0.008, 0.004), "copper"))
    return p


@pytest.fixture
def dialog(app, source):
    d = MountDialog(None, source, Mount("IC", width=8, depth=10, offset_u=4, offset_v=1))
    d.show()
    app.processEvents()
    yield d
    d.close()


def test_contact_preview_tracks_face_and_pad_clipping(dialog):
    d = dialog
    assert d.view.footprint.face == "+z" and d.candidate.face == "auto"
    assert d.view.footprint.area_mm2 == pytest.approx(48)
    assert "50.0%" in d.summary.text()
    d.inputs["face"].setCurrentText("-x")
    assert d.view.footprint.axes == ("y", "z")
    assert d.view.footprint.area_mm2 == pytest.approx(16)
    assert "(Y)" in d.u_label.text() and "(Z)" in d.v_label.text()
    d.inputs["kind"].setCurrentIndex(2)
    assert not d.candidate.sink and not d.sink_section.isVisible()
    assert d.view.footprint.area_mm2 == pytest.approx(12)
    d.inputs["offset_u"].setText("8")
    assert not d.view.contact and not d.ok.isEnabled() and d.candidate is None
    d.centre.click()
    assert d.ok.isEnabled() and d.view.footprint.coverage == pytest.approx(1)
    assert d.candidate.offset_u == d.candidate.offset_v == 0
    d.inputs["kind"].setCurrentIndex(1)
    assert d.candidate.sink and not d.candidate.pad and not d.pad_section.isVisible()


@pytest.mark.parametrize("field,value", [
    ("depth", "1e-9"), ("contact", "-5"), ("offset_v", "nan"), ("count", "3.5"),
    ("pad", "0"), ("width", "4"), ("height", ""),
])
def test_invalid_values_disable_apply_and_clear_metrics(dialog, field, value):
    widget = dialog.inputs[field]
    saved = widget.text()
    widget.setText(value)
    assert dialog.candidate is None and not dialog.ok.isEnabled()
    assert dialog.status.text() and "mm²" not in dialog.summary.text()
    widget.setText(saved)
    assert dialog.ok.isEnabled()


def test_preview_drag_uses_positive_world_axes(dialog):
    d = dialog
    d.inputs["face"].setCurrentText("-y")
    d.centre.click()
    d.view.repaint()
    pos = d.view.origin.toPoint()
    end = pos + (QPointF(1, -1) * d.view.scale).toPoint()
    QTest.mousePress(d.view, Qt.LeftButton, pos=pos)
    QTest.mouseMove(d.view, end)
    QTest.mouseRelease(d.view, Qt.LeftButton, pos=end)
    assert d.candidate.offset_u == d.candidate.offset_v == 1
    assert d.candidate.face == "-y"


def test_public_callback_commits_once_and_cancel_does_nothing(app, source):
    mounts = []

    def place():
        editor = app.activeModalWidget()
        editor.inputs["face"].setCurrentText("+x")
        editor.inputs["offset_v"].setText("1.25")
        editor.accept()

    QTimer.singleShot(0, place)
    edit_cooling(None, source, Mount("IC"), mounts.append)
    QTimer.singleShot(0, lambda: app.activeModalWidget().reject())
    edit_cooling(None, source, mounts[0], mounts.append)
    assert mounts == [Mount("IC", face="+x", offset_v=1.25)]
