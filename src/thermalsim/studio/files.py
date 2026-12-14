"""File commands shared by Studio's menu, shortcuts and launch arguments."""
from __future__ import annotations

import copy
import csv
from pathlib import Path

from PySide6 import QtWidgets as W

from thermalsim import cad, features, projectio
from thermalsim.assembly import Assembly, demo, part
from thermalsim.studio import forms
from thermalsim.studio.document import Document


class Files:
    def discard_ok(self):
        if not self.isWindowModified():
            return True
        buttons = W.QMessageBox.StandardButton
        answer = W.QMessageBox.question(self, "Unsaved work", "Save your changes before continuing?",
                                        buttons.Save | buttons.Discard | buttons.Cancel, buttons.Save)
        return answer == buttons.Discard or (answer == buttons.Save and self.save())

    def new(self):
        if self.discard_ok():
            self.load_document(Document())

    def demo(self):
        if self.discard_ok():
            self.load_document(Document(Assembly(demo()), settings={"monitor": "Chip"}))

    def open(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Open workspace", "", "Studio (*.tstudio)")
        if path:
            self.open_path(Path(path))

    def open_path(self, path):
        doc = Document.load(path)
        if self.discard_ok():
            self.load_document(doc, path)

    def save(self):
        if not self.path:
            return self.save_as()
        self.write_document(self.path)
        return True

    def save_as(self):
        path, _ = W.QFileDialog.getSaveFileName(self, "Save workspace", "assembly.tstudio", "Studio (*.tstudio)")
        if path:
            self.write_document(Path(path))
            return True
        return False

    def current_document(self):
        return Document(self.model, self.source, self.studies.state(), self.studies.result,
                        self.solved_settings, self.mounts)

    def write_document(self, path):
        if path == self.recovery.path:
            raise ValueError("Choose a workspace outside the recovery folder.")
        self.current_document().save(path)
        self.path = path
        self.setWindowModified(False)
        self.title()
        self.statusBar().showMessage(f"Saved {path.name}")
        self.recovery.clear()

    def import_cad(self):
        self.require_cad()
        path, _ = W.QFileDialog.getOpenFileName(self, "Add exact solids", "", "Solids (*.step *.stp *.brep *.brp *.igs *.iges)")
        if path:
            self.add_bodies(cad.load(path))

    def add_bodies(self, bodies):
        parts = list(self.model.parts)
        used = set(self.model.specs)
        for body in bodies:
            name, n = body.name, 1
            while name in used:
                n += 1
                name = f"{body.name} {n}"
            used.add(name)
            parts.append(part(name, **features.imported(body)))
        self.change(parts)

    def board(self):
        from thermalsim.kicad import import_kicad
        path, _ = W.QFileDialog.getOpenFileName(self, "Open KiCad board", "", "KiCad (*.kicad_pcb)")
        if path and self.discard_ok():
            model, report = import_kicad(path, local_copper=True)
            self.load_document(Document(source=model, settings={"cell_mm": 1}))
            self.dirty()
            if report.notes:
                W.QMessageBox.information(self, "Board approximations", "\n".join(report.notes))

    def package(self):
        project = forms.package_dialog(self)
        if project and self.discard_ok():
            self.load_document(Document(source=project, settings={"cell_mm": 4}))
            self.dirty()

    def import_project(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Open thermal model", "",
            "Thermal projects (*.json *.tsim *.emn *.brd *.stl *.obj *.ply *.off *.3mf *.gltf *.glb)")
        if not path or not self.discard_ok():
            return
        suffix = Path(path).suffix.lower()
        if suffix == ".tsim":
            from thermalsim.session import load_session
            _, source = load_session(path)
            if source is None:
                raise ValueError("The classic session has no 3D project. Solve and save it in the original app first.")
            source.result = source.mesh = None
        elif suffix in (".emn", ".brd"):
            from thermalsim.idf import import_idf
            lib, _ = W.QFileDialog.getOpenFileName(self, "Choose IDF library", "", "IDF (*.emp *.pro)")
            if not lib:
                return
            source, _ = import_idf(path, lib)
        elif suffix in cad.MESH_FORMATS:
            import numpy as np
            from thermalsim import Project, matlib
            objects = cad.load(path)
            lo = np.min([obj.bounds()[0] for obj in objects], axis=0)
            hi = np.max([obj.bounds()[1] for obj in objects], axis=0)
            source = Project(tuple((hi - lo + [10, 10, 5]) / 1000), max_cell=0.002)
            source.materials.update(matlib.library())
            for obj in objects:
                source.add(obj.translate(*([5, 5, 0] - lo)).to_solid())
        else:
            source = projectio.load_project(path)
        self.load_document(Document(source=source, settings={"cell_mm": 1000*source.max_cell,
                                                               "mode": "enclosure" if source.fans else "thermal",
                                                               "ambient_c": source.ambient_c}))
        self.dirty()

    def powers(self):
        path, _ = W.QFileDialog.getOpenFileName(self, "Load name,power_w columns", "", "Part power (*.csv)")
        if not path:
            return
        if self.source:
            changed = copy.deepcopy(self.source)
            projectio.load_powers_csv(changed, path)
            for obj in changed.objects:
                obj.validate()
            self.change_source(changed)
        else:
            parts = copy.deepcopy(self.model.parts)
            by_name = {d["name"]: d for d in parts}
            with open(path, encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream):
                    by_name[row["name"].strip()]["power"] = float(row["power_w"])
            self.change(parts)

    def export_design(self):
        if not self.hardware:
            self.require_cad()
        title, name = ("Export attached cooling hardware only", "cooling") if self.hardware else (
            "Export active parts", "assembly")
        path, _ = W.QFileDialog.getSaveFileName(self, title, name,
            "STEP assembly (*.step);;Drawing sheet (*.svg);;Bill of materials (*.csv);;STL (*.stl);;BREP (*.brep)")
        if path:
            (self.hardware or self.model).export(path)
            self.statusBar().showMessage(f"Exported {Path(path).name}")

    def export_image(self):
        path, _ = W.QFileDialog.getSaveFileName(self, "Save view", "view.png", "PNG (*.png)")
        if path:
            self.viewport.save_image(path)

    def export_field(self):
        project = self.solved_project()
        path, _ = W.QFileDialog.getSaveFileName(self, "Export results", "field.vtk", "VTK (*.vtk)")
        if path:
            project.write_vtk(path)

    def export_model(self):
        from thermalsim.cad_thermal import to_project
        project = self.project or to_project(self.model)
        path, _ = W.QFileDialog.getSaveFileName(self, "Export base project", "model.json", "Project (*.json)")
        if path:
            projectio.save_project(project, path)
