"""Run the Qt and VTK desktop through a complete design, study and reload cycle."""
import sys
import time
import traceback
from pathlib import Path

from PySide6 import QtCore, QtWidgets as W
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
    window = Studio()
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
        window.screen().grabWindow(int(window.winId())).save(str(out / f"{name}.png"))
        window.viewport.save_image(out / f"{name}_scene.png")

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
    window.studies.start.click()
    pump()
    assert len(window.studies.result.cases) == 3
    project = window.solved_project()
    print("thermal", window.statusBar().currentMessage())
    assert project.result.converged
    capture("thermal")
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
    print("errors:", errors)
    assert not errors


if __name__ == "__main__":
    main()
