"""Run the Qt and VTK desktop through a complete design, study and reload cycle."""
import sys
import time
import traceback
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PySide6 import QtCore, QtWidgets as W
from thermalsim import projectio
from thermalsim.studio.window import Studio
from thermalsim.studio.document import Document
from thermalsim.assembly import Assembly, part


def main():
    out = Path(sys.argv[1])
    out.mkdir(exist_ok=True, parents=True)
    errors = []

    def failure(kind, error, tb):
        errors.append(str(error))
        traceback.print_exception(kind, error, tb)

    sys.excepthook = failure
    W.QMessageBox.warning = lambda parent, title, text, *args: errors.append(text)
    app = W.QApplication([])
    app.setStyle("Fusion")
    recovery = TemporaryDirectory(dir=out)
    window = Studio(recovery_dir=recovery.name)
    window.resize(1380, 820)
    window.show()

    def pump(delay=0.2):
        limit = time.monotonic() + 120
        until = time.monotonic() + delay
        while time.monotonic() < until or window.worker:
            app.processEvents()
            time.sleep(0.01)
            if time.monotonic() > limit:
                raise TimeoutError("The desktop did not finish the study.")
        assert not errors, errors

    def capture(name):
        pump()
        assert window.screen().grabWindow(int(window.winId())).save(str(out / f"{name}.png"))
        window.viewport.save_image(out / f"{name}_scene.png")

    def accept_dialog(action, image=None, **edits):
        def accept():
            dialog = app.activeModalWidget()
            try:
                if isinstance(dialog, W.QMessageBox):
                    dialog.button(W.QMessageBox.StandardButton.Yes).click()
                    return
                for key, value in edits.items():
                    field = dialog.inputs[key]
                    if isinstance(field, W.QComboBox):
                        field.setCurrentText(str(value))
                    else:
                        field.setText(str(value))
                if image:
                    assert dialog.grab().save(str(out / f"{image}.png"))
                dialog.accept()
            except Exception:
                if dialog:
                    dialog.reject()
                raise

        QtCore.QTimer.singleShot(150, accept)
        action()
        pump()

    pump()
    window.viewport.view("Iso")
    capture("studio")
    window.tree.setCurrentItem(window.tree.topLevelItem(3))
    window.isolate()
    assert list(window.viewport.actors) == ["Heat sink"]
    window.show_all()
    window.viewport.view("Top")
    w, h = window.viewport.window.GetSize()
    window.viewport.pick(w//2, h//2)
    assert "Surface" in window.statusBar().currentMessage()
    window.tree.setCurrentItem(window.tree.topLevelItem(0).child(0))
    window.suppress()
    window.step(False)
    assert not window.model.parts[0]["operations"][0].get("suppressed")
    window.viewport.view("Iso")
    window.studies.restore({"monitor": "Chip", "parameter": "power_w", "values": "1, 2, 3"})
    window.studies.preview.click()
    pump()
    assert window.field.currentText() == "Mesh"
    preview = window.mesh_panel.report
    assert abs(preview.mapped_w - 1) < 1e-7 and window.studies.result is None
    window.viewport.view("Top")
    w, h = window.viewport.window.GetSize()
    window.viewport.pick(w//2, h//2)
    assert "Cell" in window.statusBar().currentMessage()
    window.axis.setCurrentIndex(2)
    window.cut.setValue(50)
    window.viewport.view("Iso")
    capture("mesh_preview")
    window.studies.tabs.setCurrentIndex(0)
    window.studies.start.click()
    pump()
    assert len(window.studies.result.cases) == 3
    project = window.solved_project()
    print("thermal", window.statusBar().currentMessage())
    assert project.result.converged
    assert project.mesh.shape == preview.mesh.shape
    capture("thermal")
    def choose_contact():
        dialog = app.activeModalWidget()
        try:
            dialog.search.setText("Thermal pad")
            assert len(dialog.visible()) == 2
            assert dialog.grab().save(str(out / "contacts.png"))
            dialog.locate.click()
        except Exception:
            dialog.reject()
            raise
    QtCore.QTimer.singleShot(150, choose_contact)
    window.studies.contacts.click()
    pump()
    assert window.field.currentText() == "Contact" and window.interface_row.area_mm2 > 0
    capture("interface")
    window.field.setCurrentText("Temperature")
    window.axis.setCurrentIndex(2)
    window.cut.setValue(45)
    window.edges.setChecked(True)
    capture("cut")
    path = out / "test.tstudio"
    window.write_document(path)
    window.new()
    window.open_path(path)
    assert window.solved_project().result.summary() == project.result.summary()
    assert len(window.model.active) == 4 and window.studies.fields["monitor"].currentData() == "Chip"
    print("reload matches: True")

    # Exercise the real property dialogs, VTK scene and edit history on a public fixture.
    sample = Path(__file__).resolve().parents[1] / "tests" / "data" / "mini_v7.kicad_pcb"
    with patch.object(W.QFileDialog, "getOpenFileName", return_value=(str(sample), "")), \
            patch.object(W.QMessageBox, "information"):
        window.board()
    window.select_part("J1")
    accept_dialog(window.edit, height=1.5, power=0.25)
    accept_dialog(window.attach, "cooling_dialog", width=12, depth=10, pad=0.2, face="+z", offset_u=6)
    assert window.chosen() == ["J1 sink"] and "J1 pad" in window.viewport.actors
    assert window.mounts[0].offset_u == 6
    accept_dialog(window.edit, count=5, offset_u=0)
    assert window.mounts[0].count == 5
    z = window.hardware.measure("J1 sink")["centre"][2]
    window.select_part("J1")
    accept_dialog(window.edit, height=2.5)
    assert abs(window.hardware.measure("J1 sink")["centre"][2] - z - 1) < 1e-7
    window.pick("J1 sink", "Surface")
    window.monitor()
    window.detach()
    assert "J1 sink" not in window.names()
    window.step(False)
    window.step(True)
    assert not window.mounts
    window.step(False)
    window.select_part("J1 sink")
    window.monitor()
    window.edges.setChecked(False)
    capture("cooling")
    with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(out / "cooling.json"), "")):
        window.export_model()
    assert [obj.name for obj in projectio.load_project(out / "cooling.json").objects] == window.names()
    with patch.object(W.QFileDialog, "getSaveFileName", return_value=(str(out / "cooling.step"), "")):
        window.export_design()
    assert (out / "cooling.step").stat().st_size > 0
    window.run()
    pump()
    row = window.studies.result.cases[0]
    assert row["converged"] and row["energy_ok"] and row["monitor"] == "J1 sink"
    assert abs(row["Volume error J1 sink (%)"]) < 1e-5
    print("linked KiCad", window.statusBar().currentMessage())
    capture("cooling_result")

    # Simulate an abandoned, unlocked backup without accessing the user's recovery folder.
    window.recovery.save()
    abandoned = Path(recovery.name) / "recovery-check.tstudio"
    abandoned.write_bytes(window.recovery.path.read_bytes())
    window.load_document(Document())
    accept_dialog(window.recovery.restore)
    assert window.path is None and window.isWindowModified()
    assert window.mounts[0].count == 5 and window.studies.result.cases[0] == row
    assert window.mounts[0].face == "+z"
    linked = out / "linked.tstudio"
    window.write_document(linked)
    assert not abandoned.exists()
    window.new()
    window.open_path(linked)
    assert len(window.source.objects) == 3 and len(window.project.objects) == 5
    assert window.studies.fields["monitor"].currentData() == "J1 sink"
    assert window.studies.result.cases[0] == row and window.source.objects[0].copper_map
    print("recovery and linked reload match: True")
    window.load_document(Document(Assembly([part("Chip", "Box", "silicon", 1, width=10, depth=10, height=3)])))
    window.studies.restore({"mode": "cfd_forced", "cell_mm": 3, "air_mm": 6, "turbulence": "laminar"})
    window.run()
    pump()
    print("CFD", window.statusBar().currentMessage())
    window.field.setCurrentText("Air speed")
    window.axis.setCurrentIndex(2)
    window.edges.setChecked(False)
    window.lines.setChecked(True)
    capture("air")
    window.field.setCurrentText("Pressure")
    pump()
    assert window.solved_project().result.converged
    window.setWindowModified(False)
    window.close()
    recovery.cleanup()
    print("errors:", errors)
    assert not errors


if __name__ == "__main__":
    main()
