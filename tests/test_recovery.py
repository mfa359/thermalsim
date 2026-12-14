"""Exercise Studio's real document lifecycle with a headless Qt viewport substitute."""
from types import SimpleNamespace

import pytest

pytest.importorskip("PySide6")
pytest.importorskip("pyvista")
from PySide6 import QtCore as C, QtWidgets as W

from thermalsim import Block, Project
from thermalsim.cooling import Mount
from thermalsim.studio import window
from thermalsim.studio.document import Document


class Viewport(W.QWidget):
    picked = C.Signal(str, str)
    widget = SimpleNamespace(Finalize=lambda: None)

    def design(self, *args, **kwargs):
        pass

    def select(self, names):
        pass

    def view(self, name):
        pass


buttons = W.QMessageBox.StandardButton


@pytest.fixture
def studio(tmp_path, monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    app = W.QApplication.instance() or W.QApplication([])
    monkeypatch.setattr(window.layout, "Viewport", Viewport)
    monkeypatch.setattr(window.compute, "set_resources", lambda _: None)
    monkeypatch.setattr(window, "demo", lambda: [])
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: pytest.fail("Unexpected prompt"))
    monkeypatch.setattr(W.QMessageBox, "warning", lambda *args: pytest.fail(str(args[2])))
    ui = window.Studio(recovery_dir=tmp_path / "recovery")
    yield ui
    ui.setWindowModified(False)
    ui.close()
    app.processEvents()


def test_timer_preserves_user_file_and_only_writes_after_edits(studio, tmp_path):
    project = Project((0.01, 0.01, 0.005))
    project.add(Block("IC", (0, 0, 0), (0.01, 0.01, 0.002), "silicon", power=1))
    studio.change_source(project)
    path = tmp_path / "board.tstudio"
    studio.write_document(path)
    original = path.read_bytes()
    recovery = studio.recovery
    assert not recovery.timer.isActive() and recovery.path is None
    recovery.timer.setInterval(0)
    studio.studies.fields["cell_mm"].setText("0.5")
    assert recovery.timer.isActive()
    W.QApplication.processEvents()
    copy = recovery.path
    assert copy.parent == tmp_path / "recovery"
    doc = Document.load(copy)
    assert doc.settings["cell_mm"] == "0.5" and doc.source.objects[0].power == 1
    assert not recovery.timer.isActive()
    assert studio.isWindowModified() and studio.path == path and path.read_bytes() == original
    studio.save()
    assert not copy.exists() and not studio.isWindowModified()
    assert Document.load(path).settings["cell_mm"] == "0.5"


def test_restore_as_untitled_until_save_or_discard(studio, tmp_path, monkeypatch):
    copy = tmp_path / "recovery" / "recovery-test.tstudio"
    copy.parent.mkdir()
    Document(settings={"cell_mm": 7}).save(copy)
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: buttons.Yes)
    assert studio.recovery.restore()
    assert studio.path is None and studio.isWindowModified()
    assert studio.studies.state()["cell_mm"] == "7" and copy.exists()
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: buttons.Cancel)
    assert not studio.close() and copy.exists()
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: buttons.Discard)
    studio.new()
    assert not copy.exists() and not studio.isWindowModified()


def test_cancel_defers_restore_discard_removes_copy(studio, tmp_path, monkeypatch):
    copy = tmp_path / "recovery" / "recovery-test.tstudio"
    copy.parent.mkdir()
    Document().save(copy)
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: buttons.Cancel)
    assert not studio.recovery.restore() and copy.exists()
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: buttons.Discard)
    assert not studio.recovery.restore() and not copy.exists()


def test_live_windows_never_claim_each_others_copy(studio):
    studio.dirty()
    studio.recovery.save()
    other = window.Studio(recovery_dir=studio.recovery.directory)
    assert not other.recovery.restore()
    other.dirty()
    other.recovery.save()
    assert other.recovery.path != studio.recovery.path
    other.setWindowModified(False)
    other.close()
    assert studio.recovery.path.exists()


def test_corrupt_copy_warns_and_remains_available(studio, tmp_path, monkeypatch):
    copy = tmp_path / "recovery" / "recovery-test.tstudio"
    copy.parent.mkdir()
    copy.write_bytes(b"incomplete")
    warnings = []
    monkeypatch.setattr(W.QMessageBox, "warning", lambda _, title, text: warnings.append(text))
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: buttons.Yes)
    assert not studio.recovery.restore() and not studio.isWindowModified()
    assert copy.exists() and str(copy) in warnings[0]


def test_failed_writes_retain_good_copy_and_retry(studio, tmp_path, monkeypatch):
    studio.dirty()
    studio.recovery.save()
    copy = studio.recovery.path
    original = copy.read_bytes()
    studio.studies.fields["cell_mm"].setText("4")
    with monkeypatch.context() as patch:
        def fail(*_):
            raise OSError("disk full")

        patch.setattr(Document, "save", fail)
        studio.recovery.save()
        assert "disk full" in studio.statusBar().currentMessage()
        with pytest.raises(OSError):
            studio.write_document(tmp_path / "failed.tstudio")
    assert studio.isWindowModified() and studio.recovery.timer.isActive()
    assert copy.read_bytes() == original
    studio.recovery.save()
    assert Document.load(copy).settings["cell_mm"] == "4"


def test_linked_recovery_preserves_base_and_edit_history_is_atomic(studio, tmp_path, monkeypatch):
    pytest.importorskip("cadquery")
    source = Project((0.03, 0.03, 0.01))
    source.add(Block("IC", (0.01, 0.01, 0), (0.01, 0.01, 0.002), "silicon", power=1))
    source.add(Block("wall", (0.025, 0.01, 0), (0.002, 0.01, 0.01), "copper"))
    studio.load_document(Document(source=source))
    mount = Mount("IC", width=14, pad=0.3, contact=1e-5)
    studio.update_mount(mount)
    studio.monitor()
    studio.recovery.save()
    backup = studio.recovery.path
    doc = Document.load(backup)
    assert doc.mounts == (mount,) and doc.settings["monitor"] == "IC sink"
    assert not doc.model.parts and len(doc.source.objects) == 2

    # Discard the live session, then restore the same bytes as an abandoned copy.
    abandoned = backup.with_name("recovery-abandoned.tstudio")
    abandoned.write_bytes(backup.read_bytes())
    studio.load_document(Document())
    monkeypatch.setattr(W.QMessageBox, "question", lambda *_: buttons.Yes)
    assert studio.recovery.restore()
    assert studio.mounts == (mount,) and len(studio.project.objects) == 4
    assert studio.studies.state()["monitor"] == "IC sink"
    assert studio.project.objects[-2].contact_resistance == mount.contact
    path = tmp_path / "mounted.tstudio"
    studio.write_document(path)
    previous = studio.project
    with pytest.raises(ValueError, match="overlaps wall"):
        studio.update_mount(Mount("IC", width=24))
    assert studio.project is previous and not studio.isWindowModified()
    assert not studio.source_undo and not studio.source_redo

    studio.select_part("IC pad")
    studio.remove()
    assert studio.names() == ["IC", "wall", "IC sink"] and studio.mounts[0].pad == 0
    studio.step(False)
    studio.select_part("IC sink")
    studio.remove()
    assert studio.names() == ["IC", "wall", "IC pad"] and not studio.mounts[0].sink
    studio.remove()
    assert not studio.mounts and studio.project is studio.source
    studio.load_document(Document.load(path))
    assert studio.mounts == (mount,) and studio.names() == ["IC", "wall", "IC pad", "IC sink"]
