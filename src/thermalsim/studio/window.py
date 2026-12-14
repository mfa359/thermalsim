"""ThermalSim Studio. Connect the CAD document, study runner and native viewport."""
from __future__ import annotations

import copy
import threading
import traceback
from dataclasses import replace

from PySide6 import QtCore as C, QtWidgets as W

from thermalsim import compute, cooling, studies
from thermalsim.assembly import Assembly, History, demo
from thermalsim.cad_thermal import to_project, volume_check
from thermalsim.studio import forms, layout
from thermalsim.studio.document import Document
from thermalsim.studio.files import Files
from thermalsim.studio.inspection import ContactDialog, MeshPanel
from thermalsim.studio.recovery import Recovery


class SolveThread(C.QThread):
    progress = C.Signal(str)

    def __init__(self, model, source, settings, *, preview=False):
        super().__init__()
        self.model, self.source, self.settings = model, source, settings
        self.preview = preview
        self.stop = threading.Event()
        self.result = self.error = None

    def run(self):
        try:
            project = self.source or to_project(self.model)
            if self.preview:
                from thermalsim.mesh_report import inspect_mesh
                if not self.stop.is_set():
                    self.result = inspect_mesh(studies.preview_project(project, self.settings))
                return
            self.result = studies.run(project, self.settings, progress=self.progress.emit, stop=self.stop.is_set)
            if self.result.project and self.model.active:
                errors = volume_check(self.model, self.result.project)
                last = next(row for row in reversed(self.result.cases) if "peak_c" in row)
                for name, error in errors.items():
                    last[f"Volume error {name} (%)"] = float(error)
        except Exception as error:
            traceback.print_exc()
            self.error = error


class Studio(W.QMainWindow, Files):
    def __init__(self, recovery_dir=None):
        super().__init__()
        self.recovery = Recovery(self, recovery_dir)
        self.worker = None
        self.path = None
        self.source = None
        self.hidden = set()
        self.history = History()
        self.source_undo, self.source_redo = [], []
        self.solved_settings = {}
        self.interface_row = None
        layout.build(self)
        self.mesh_panel = MeshPanel()
        self.mesh_panel.selected.connect(self.select_part)
        compute.set_resources(75)
        self.load_document(Document(Assembly(demo()), settings={"monitor": "Chip"}))

    @property
    def model(self):
        return self.history.model

    def guard(self, action):
        try:
            return action()
        except Exception as error:
            traceback.print_exc()
            W.QMessageBox.warning(self, "ThermalSim Studio", str(error))
            return None

    def title(self):
        self.setWindowTitle(f"{self.path.name if self.path else 'Untitled'}[*]    —    ThermalSim Studio")

    def dirty(self):
        self.setWindowModified(True)
        self.recovery.schedule()

    def closeEvent(self, event):
        if self.worker:
            event.ignore()
            self.statusBar().showMessage("Stop the running study before closing.")
        elif self.guard(self.discard_ok):
            self.recovery.clear()
            self.viewport.widget.Finalize()
            event.accept()
        else:
            event.ignore()

    def load_document(self, doc, path=None):
        self.set_source(doc.source, doc.mounts)
        self.history = History(doc.model)
        self.path = path
        self.source_undo, self.source_redo = [], []
        self.solved_settings = doc.solved_settings
        self.hidden.clear()
        self.studies.restore(doc.settings)
        self.populate()
        self.title()
        self.output(doc.result)
        if doc.result and self.solved_settings != self.studies.state():
            self.studies.set_progress("Showing previous results. Run again to apply the edited setup.")
        self.setWindowModified(False)
        self.viewport.view("Iso")
        self.recovery.clear()

    def populate(self):
        self.tree.clear()
        self.properties.setText("Double-click a part to edit. Select two parts with Ctrl to measure clearance.")
        if self.source:
            self.properties.setText("Select a component or exposed package block and choose Add part → Attach cooling.")
            self.studies.set_project(self.project)
            linked = {m.target: m.names for m in self.mounts}
            for obj in self.source.objects:
                node = W.QTreeWidgetItem([obj.name, f"{obj.power:.3g}"])
                self.tree.addTopLevelItem(node)
                for name in linked.get(obj.name, ()):
                    child = W.QTreeWidgetItem([name, "0"])
                    child.setToolTip(0, f"Double-click to edit cooling on {obj.name}")
                    node.addChild(child)
                node.setExpanded(bool(node.childCount()))
            self.design_dock.setWindowTitle("THERMAL MODEL")
        else:
            self.studies.set_objects(self.model.active)
            for name, item in self.model.specs.items():
                node = W.QTreeWidgetItem([name, f"{item['power']:.3g}"])
                self.tree.addTopLevelItem(node)
                node.setToolTip(0, item["base"]["kind"] + "  ·  " + item["material"])
                if name in self.model.tools:
                    node.setText(1, "Tool")
                for op in item["operations"]:
                    suffix = "  ·  off" if op.get("suppressed") else ""
                    label = op["kind"] + (" → " + op["source"] if "source" in op else "") + suffix
                    node.addChild(W.QTreeWidgetItem([label]))
            self.design_dock.setWindowTitle("ASSEMBLY")
        self.hidden.intersection_update(self.names())

    def names(self):
        return [o.name for o in self.project.objects] if self.source else list(self.model.active)

    def selection_info(self):
        node = self.tree.currentItem()
        if node is None or not node.isSelected():
            raise ValueError("Select a part or a feature in the model tree.")
        if node.parent() and not self.source:
            return node.parent().text(0), node.parent().indexOfChild(node)
        return node.text(0), None

    def chosen(self):
        if self.source:
            return [node.text(0) for node in self.tree.selectedItems()]
        return list(dict.fromkeys((node.parent() or node).text(0) for node in self.tree.selectedItems()))

    def selection(self):
        names = self.chosen()
        if self.worker:
            return
        self.viewport.select(names)
        if not names:
            return
        if len(names) > 1:
            self.properties.setText(f"{len(names)} parts selected")
            return
        name = names[0]
        if self.source:
            obj = next(o for o in self.project.objects if o.name == name)
            size, material, power = [v * 1000 for v in obj.size], obj.material, obj.power
            extra = "Detailed copper map" if getattr(obj, "copper_map", None) else ""
            if self.hardware and name in self.hardware.active:
                extra = f"Linked cooling    ·    {self.hardware.measure(name)['mass_g']:.4g} g"
            mount = next((m for m in self.mounts if name in m.names or name == m.target), None)
            if mount:
                footprint = cooling.footprint(self.source, mount)
                extra += (f"\n{footprint.face.upper()} contact    {footprint.area_mm2:.5g} mm²"
                          f"   ·   {100 * footprint.coverage:.1f}% of face")
        else:
            spec, info = self.model.specs[name], self.model.measure(name)
            size, material, power = info["size"], spec["material"], spec["power"]
            extra = f"{info['volume']:.3f} mm³     {info['mass_g']:.4g} g"
        dims = " × ".join(f"{v:.4g}" for v in size)
        self.properties.setText(f"{name}\n{material}    ·    {power:g} W\n{dims} mm\n{extra}")

    def select_part(self, name):
        flags = C.Qt.MatchFlag.MatchExactly
        if self.source:
            flags |= C.Qt.MatchFlag.MatchRecursive
        matches = self.tree.findItems(name, flags)
        if matches:
            self.tree.setCurrentItem(matches[0])

    def pick(self, name, text):
        if not self.worker:
            self.select_part(name)
        self.statusBar().showMessage(f"{name}     {text}")

    def context(self, point):
        if not self.chosen():
            return
        menu = W.QMenu(self)
        actions = [("Edit…", self.edit), ("Monitor in study", self.monitor), ("Hide", self.hide_parts),
                   ("Isolate", self.isolate)]
        if self.source:
            actions.append(("Attach or edit cooling…", self.attach))
            if self.selected_mount():
                actions.append(("Remove cooling", self.detach))
        else:
            actions.extend([("Suppress / resume", self.suppress), ("Delete", self.remove)])
        for label, action in actions:
            menu.addAction(label).triggered.connect(lambda _, fn=action: self.guard(fn))
        menu.exec(self.tree.viewport().mapToGlobal(point))

    def monitor(self):
        combo = self.studies.fields["monitor"]
        index = combo.findData(self.selection_info()[0])
        if index < 0:
            raise ValueError("Select an active solid.")
        combo.setCurrentIndex(index)
        self.studies.tabs.setCurrentIndex(0)

    def require_cad(self):
        if self.source:
            raise ValueError("This is a thermal model. Start a new assembly for exact CAD features.")

    def change(self, parts):
        self.history.apply(parts)
        self.updated()

    def set_source(self, source, mounts):
        # Rebuild before changing any live state. A collision must leave the
        # current project, its solved result and both history stacks intact.
        hardware, project = cooling.build(source, mounts) if mounts else (None, source)
        self.source, self.mounts = source, mounts
        self.hardware, self.project = hardware, project

    def change_source(self, project, mounts=None):
        previous = self.source, self.mounts
        self.set_source(project, self.mounts if mounts is None else tuple(mounts))
        self.source_undo = self.source_undo[-24:] + [previous]
        self.source_redo.clear()
        self.updated()

    def selected_mount(self):
        name, _ = self.selection_info()
        return next((m for m in self.mounts if m.target == name or name in m.names), None)

    def update_mount(self, mount):
        mounts = {m.target: m for m in self.mounts}
        mounts[mount.target] = mount
        self.change_source(self.source, mounts.values())
        self.select_part(mount.names[-1])

    def attach(self):
        if not self.source:
            raise ValueError("Open a KiCad board or package first. For an assembly, add a Fin sink and a Mate.")
        current = self.selected_mount()
        if current is None:
            current = cooling.Mount(self.selection_info()[0])

        forms.edit_cooling(self, self.source, current, self.update_mount)

    def detach(self):
        mount = self.selected_mount()
        if not mount:
            raise ValueError("Select a component with linked cooling, its pad or its sink.")
        self.change_source(self.source, [m for m in self.mounts if m != mount])
        self.select_part(mount.target)

    def updated(self):
        self.solved_settings = {}
        self.populate()
        self.output(None)
        self.dirty()

    def step(self, redo):
        if self.source:
            src, dst = self.source_undo, self.source_redo
            if redo:
                src, dst = dst, src
            if not src:
                return
            previous = self.source, self.mounts
            self.set_source(*src[-1])
            dst.append(previous)
            src.pop()
        else:
            if not (self.history.redo_stack if redo else self.history.undo_stack):
                return
            self.history.step(redo)
        self.updated()

    def add_part(self, kind):
        self.require_cad()
        item = forms.edit_feature(self, kind, list(self.model.specs), self.model.materials)
        if item:
            self.change([*self.model.parts, item])
            self.tree.setCurrentItem(self.tree.topLevelItem(len(self.model.parts) - 1))

    def add_op(self, kind):
        self.require_cad()
        name, _ = self.selection_info()
        parts = copy.deepcopy(self.model.parts)
        index = list(self.model.specs).index(name)
        item = parts[index]
        op = forms.edit_feature(self, kind, list(self.model.specs), self.model.materials, item)
        if op:
            item["operations"].append(op)
            self.change(parts)
            node = self.tree.topLevelItem(index)
            node.setExpanded(True)
            self.tree.setCurrentItem(node.child(node.childCount() - 1))

    def edit(self):
        name, index = self.selection_info()
        if self.source:
            if self.hardware and name in self.hardware.active:
                return self.attach()
            i = next(i for i, o in enumerate(self.source.objects) if o.name == name)
            obj = forms.edit_model_object(self, self.source, self.source.objects[i])
            if obj:
                project = copy.copy(self.source)
                project.objects = list(project.objects)
                project.objects[i] = obj
                project.result = project.mesh = None
                self.change_source(project)
                self.select_part(name)
            return
        parts = copy.deepcopy(self.model.parts)
        i = list(self.model.specs).index(name)
        item = parts[i]
        kind = (item["base"] if index is None else item["operations"][index])["kind"]
        updated = forms.edit_feature(self, kind, list(self.model.specs), self.model.materials, item, index)
        if updated is None:
            return
        if index is None:
            parts[i] = updated
            for other in parts:
                for op in [other["base"], *other["operations"]]:
                    if op.get("source") == name:
                        op["source"] = updated["name"]
        else:
            item["operations"][index] = updated
        self.change(parts)
        self.tree.setCurrentItem(self.tree.topLevelItem(i))

    def suppress(self):
        self.require_cad()
        name, index = self.selection_info()
        if index is None:
            raise ValueError("Expand a part and select its operation.")
        parts = copy.deepcopy(self.model.parts)
        op = parts[list(self.model.specs).index(name)]["operations"][index]
        op["suppressed"] = not op.get("suppressed")
        self.change(parts)

    def remove(self):
        name, index = self.selection_info()
        if self.hardware and name in self.hardware.active:
            mount = self.selected_mount()
            if mount.pad and mount.sink:
                remaining = replace(mount, pad=0) if name == mount.names[0] else replace(mount, sink=False)
                return self.update_mount(remaining)
            return self.detach()
        self.require_cad()
        parts = copy.deepcopy(self.model.parts)
        i = list(self.model.specs).index(name)
        if index is None:
            parts.pop(i)
        else:
            parts[i]["operations"].pop(index)
        self.change(parts)

    def hide_parts(self):
        self.hidden.update(self.chosen())
        self.design_view()

    def isolate(self):
        if not self.chosen():
            raise ValueError("Select one or more parts to isolate.")
        self.hidden = set(self.names()) - set(self.chosen())
        self.design_view()

    def show_all(self):
        self.hidden.clear()
        self.design_view()

    def design_view(self):
        if self.field.currentIndex():
            self.field.setCurrentIndex(0)
        else:
            self.refresh()

    def measure(self):
        self.require_cad()
        lines = []
        for name in self.chosen() or self.names():
            info = self.model.measure(name)
            lines.append(f"{name}   ·   {info['mass_g']:.5g} g\n"
                         f"Volume {info['volume']:.5g} mm³     Area {info['area']:.5g} mm²\n"
                         f"Centroid {', '.join(f'{v:.5g}' for v in info['centre'])} mm")
        W.QMessageBox.information(self, "Mass and dimensions", "\n\n".join(lines) or "No parts")

    def distance(self):
        self.require_cad()
        names = self.chosen()
        if len(names) != 2:
            raise ValueError("Ctrl-select two parts in the model tree.")
        gap, overlap = self.model.clearance(*names)
        W.QMessageBox.information(self, "Clearance", f"Gap   {gap:.6g} mm\nOverlap   {overlap:.6g} mm³")

    def collisions(self):
        self.require_cad()
        lines = [f"{a} / {b}    {v:.6g} mm³" for a, b, v in self.model.interferences()]
        W.QMessageBox.information(self, "Interferences", "\n".join(lines) or "No overlapping volumes.")

    def resources(self):
        share, ok = W.QInputDialog.getInt(self, "Resources", "CPU share (%)", round(compute.threads()*100/compute.TOTAL),
                                          1, 100)
        if ok:
            n, _ = compute.set_resources(share)
            self.statusBar().showMessage(f"Up to {n} Numba threads")

    def check_mesh(self):
        self.run(preview=True)

    def run(self, *, preview=False):
        if self.worker:
            return
        settings = self.studies.settings()
        if not (self.source or self.model.active):
            raise ValueError("Create parts or open a model before running.")
        self.running_settings = self.studies.state()
        self.worker = SolveThread(self.hardware or self.model, self.project, settings, preview=preview)
        self.worker.progress.connect(self.studies.set_progress)
        self.worker.finished.connect(self.finished)
        self.busy(True)
        self.worker.start()

    def busy(self, state):
        self.studies.set_busy(state)
        for command in self.commands:
            command.setEnabled(not state)
        self.design_dock.setEnabled(not state)
        self.centralWidget().setEnabled(not state)

    def stop(self):
        if self.worker:
            self.worker.stop.set()
            self.studies.set_progress("Stopping after the current mesh operation or solver iteration…")

    @C.Slot()
    def finished(self):
        worker, self.worker = self.worker, None
        self.busy(False)
        worker.deleteLater()
        if worker.error:
            title = "Mesh check failed" if worker.preview else "Study failed"
            self.studies.set_progress(title + ". Previous results, if any, are unchanged.")
            W.QMessageBox.warning(self, title, str(worker.error))
        elif worker.preview:
            if worker.stop.is_set():
                self.studies.set_progress("Mesh check stopped.")
            else:
                self.guard(lambda: self.show_mesh(worker.result, worker.settings))
        elif worker.result.project is not None:
            self.solved_settings = self.running_settings
            self.dirty()
            self.guard(lambda: self.output(worker.result))
        else:
            self.studies.set_progress("Stopped. No new cases completed.")

    def solved_project(self):
        result = self.studies.result
        if not result or not result.project:
            raise ValueError("Run a study first.")
        return result.project

    def clear_mesh(self):
        if self.mesh_panel.report is None:
            return
        index = self.field.findText("Mesh")
        if index >= 0:
            if self.field.currentIndex() == index:
                self.field.setCurrentIndex(0)
            self.field.removeItem(index)
        self.mesh_panel.report = None
        self.studies.tabs.removeTab(self.studies.tabs.indexOf(self.mesh_panel))

    def show_mesh(self, report, settings):
        label = studies.MODES[settings.mode]
        if settings.parameter:
            label += f"\nFirst case    {studies.PARAMETERS[settings.parameter]} = {settings.values[0]:g}"
        self.mesh_panel.display(report, label)
        if self.studies.tabs.indexOf(self.mesh_panel) == -1:
            self.studies.tabs.addTab(self.mesh_panel, "Mesh")
        self.studies.tabs.setCurrentWidget(self.mesh_panel)
        self.studies.set_progress(f"Mesh check complete. {len(report.warnings)} warnings. No new solve.")
        self.diagnostic_view("Mesh")

    def diagnostic_view(self, name):
        with C.QSignalBlocker(self.field), C.QSignalBlocker(self.axis):
            if self.field.findText(name) < 0:
                self.field.addItem(name)
            self.field.setCurrentText(name)
            self.axis.setCurrentIndex(0)
        self.refresh(fit=True)

    def show_contacts(self):
        project = self.solved_project()
        case = next(row for row in reversed(self.studies.result.cases) if "peak_c" in row)
        dialog = ContactDialog(self, project, case)
        if dialog.exec() and dialog.pair:
            self.interface_row = dialog.pair
            self.diagnostic_view("Contact")

    def report(self):
        self.solved_project()
        dialog = W.QDialog(self)
        dialog.setWindowTitle("Study report")
        text = W.QPlainTextEdit()
        text.setReadOnly(True)
        text.setStyleSheet("font-family: Consolas")
        text.setPlainText(self.studies.result.summary())
        W.QVBoxLayout(dialog).addWidget(text)
        dialog.resize(760, 510)
        dialog.exec()

    def output(self, result):
        self.clear_mesh()
        self.interface_row = None
        self.studies.show_result(result)
        with C.QSignalBlocker(self.field), C.QSignalBlocker(self.axis), C.QSignalBlocker(self.lines):
            self.field.clear()
            self.field.addItem("Design")
            self.axis.setCurrentIndex(0)
            self.lines.setChecked(False)
            if result and result.project:
                self.field.addItem("Temperature")
                if hasattr(result.project.result, "velocity"):
                    self.field.addItems(["Air speed", "Pressure"])
                self.field.setCurrentIndex(1)
        self.refresh(fit=True)

    def refresh(self, fit=False):
        quantity = self.field.currentText()
        design = quantity == "Design"
        diagnostic = quantity in ("Mesh", "Contact")
        self.edges.setEnabled(not diagnostic)
        self.axis.setEnabled(not design and quantity != "Contact")
        self.cut.setEnabled(self.axis.isEnabled() and self.axis.currentIndex() > 0)
        self.lines.setEnabled(not design and not diagnostic and self.field.findText("Air speed") >= 0)
        section = self.axis.currentText()[-1] if self.axis.currentIndex() else None
        if quantity == "Mesh":
            mesh = self.mesh_panel.report.mesh
            self.viewport.preview(mesh, section=section, fraction=self.cut.value()/100, fit=fit)
            self.statusBar().showMessage(f"Mesh preview    •    {mesh.n_cells:,} cells    •    Click a cell for its dimensions")
            return
        if quantity == "Contact":
            row = self.interface_row
            self.viewport.interface(self.solved_project().mesh, row, fit=fit)
            a, b = (row.a, row.b) if row.heat_w >= 0 else (row.b, row.a)
            self.statusBar().showMessage(f"{a} → {b}    •    {abs(row.heat_w):.5g} W    •    "
                                         f"Amber contact area   {row.area_mm2:.5g} mm²")
            return
        if design:
            self.viewport.design(self.model, self.project, hidden=self.hidden, fit=fit, edges=self.edges.isChecked())
            self.viewport.select(self.chosen())
            self.statusBar().showMessage(f"{len(self.names())} parts    •    Click to select    •    Drag to orbit    •    F to fit")
        else:
            project = self.solved_project()
            self.viewport.results(project, self.field.currentText(), section=section, fraction=self.cut.value()/100,
                                  edges=self.edges.isChecked(), lines=self.lines.isChecked(), fit=fit)
            last = next(row for row in reversed(self.studies.result.cases) if "peak_c" in row)
            errors = {k: abs(v) for k, v in last.items() if k.startswith("Volume error ")}
            error = f"    •    Max volume error {max(errors.values()):.2f}%" if errors else ""
            self.statusBar().showMessage(f"{last['status']}    •    {last['hottest']}   {last['peak_c']:.2f} °C"
                                         f"    •    {last['cells']:,} cells{error}    •    Click to probe")
