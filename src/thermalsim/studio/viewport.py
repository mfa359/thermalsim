"""Interactive VTK scene. All coordinates presented to the user are mm."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets as W

import pyvista as pv
import vtk
from vtkmodules.qt.QVTKRenderWindowInteractor import QVTKRenderWindowInteractor

VIEWS = {"Iso": ((0.7, -1, 0.78), (0, 0, 1)), "Top": ((0, 0, 1), (0, 1, 0)),
         "Front": ((0, -1, 0), (0, 0, 1)), "Right": ((1, 0, 0), (0, 0, 1)),
         "Back": ((0, 1, 0), (0, 0, 1)), "Left": ((-1, 0, 0), (0, 0, 1)),
         "Bottom": ((0, 0, -1), (0, -1, 0))}
COLOURS = {"fr4": "#259d87", "copper": "#ea9858", "silicon": "#6579bd", "tim": "#e7dfa5",
           "aluminum_6061": "#a7c7df", "mold_compound": "#5e7286", "solder_sac": "#b8c4ca"}


def shape_mesh(body):
    triangles = body.triangles_mm()
    points, index = np.unique(triangles.reshape(-1, 3), axis=0, return_inverse=True)
    faces = np.column_stack((np.full(len(triangles), 3), index.reshape(-1, 3)))
    return pv.PolyData(points, faces.ravel())


def model_meshes(assembly, project):
    if project is None:
        for name, body in assembly.active.items():
            yield name, shape_mesh(body), assembly.specs[name]["material"]
    else:
        for obj in project.objects:
            if hasattr(obj, "placed_triangles"):
                from thermalsim.cad import Mesh3D
                mesh = shape_mesh(Mesh3D(obj.placed_triangles() * 1000))
            else:
                lo = np.array(obj.origin) * 1000
                hi = lo + np.array(obj.size) * 1000
                mesh = pv.Box(bounds=np.column_stack((lo, hi)).ravel())
            yield obj.name, mesh, obj.material


def field_mesh(project, quantity, plane=None, fraction=0.5):
    mesh, result = project.mesh, project.result
    edges = [a * 1000 for a in (mesh.x_edges, mesh.y_edges, mesh.z_edges)]
    grid = pv.RectilinearGrid(*edges)
    ids = mesh.object_id
    if quantity == "Temperature":
        values, unit = result.temperature - 273.15, "deg C"
    elif quantity == "Air speed":
        values, unit = np.linalg.norm(result.velocity, axis=0), "m/s"
    elif quantity == "Pressure":
        values, unit = result.pressure_field, "Pa"
    else:
        raise ValueError("Choose temperature, speed or pressure.")
    mask = (ids >= 0) if quantity == "Temperature" else (ids < 0)
    if plane is not None:
        axis = "XYZ".index(plane)
        index = min(int(ids.shape[axis] * fraction), ids.shape[axis] - 1)
        if quantity == "Temperature":
            mask = np.isfinite(values)
        mask = mask & (np.ogrid[tuple(slice(0, n) for n in ids.shape)][axis] == index)
    mask &= np.isfinite(values)
    if not mask.any():
        raise ValueError("This section has no values. Choose another position or axis.")
    grid.cell_data["value"] = values.ravel(order="F")
    grid.cell_data["part"] = ids.ravel(order="F")
    grid.cell_data["cell"] = np.arange(ids.size)
    shown = grid.extract_cells(mask.ravel(order="F"))
    surface = shown.extract_surface(algorithm="dataset_surface")
    surface.field_data["limits"] = [values[mask].min(), values[mask].max()]
    return surface, unit


def flow_lines(project):
    mesh = project.mesh
    edges = [a * 1000 for a in (mesh.x_edges, mesh.y_edges, mesh.z_edges)]
    grid = pv.RectilinearGrid(*edges)
    grid.cell_data["velocity"] = np.stack([a.ravel(order="F") for a in project.result.velocity], axis=1)
    steps = np.argwhere(mesh.object_id < 0)
    if len(steps) == 0:
        return None
    indices = steps[np.linspace(0, len(steps) - 1, min(len(steps), 120), dtype=int)]
    seeds = np.column_stack([((e[1:] + e[:-1]) / 2)[i] for e, i in zip(edges, indices.T)])
    points = grid.cell_data_to_point_data()
    span = np.linalg.norm([e[-1] - e[0] for e in edges])
    lines = points.streamlines_from_source(pv.PolyData(seeds), vectors="velocity", integration_direction="both",
                                          max_length=2 * span, max_steps=500)
    return lines.tube(radius=0.001 * span) if lines.n_lines else None


class Viewport(W.QFrame):
    picked = QtCore.Signal(str, str)

    def __init__(self):
        super().__init__()
        layout = W.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.widget = QVTKRenderWindowInteractor(self)
        layout.addWidget(self.widget)
        self.window = self.widget.GetRenderWindow()
        self.window.SetMultiSamples(4)
        self.renderer = vtk.vtkRenderer()
        self.renderer.SetBackground(0.058, 0.078, 0.109)
        self.renderer.SetBackground2(0.154, 0.205, 0.272)
        self.renderer.GradientBackgroundOn()
        self.window.AddRenderer(self.renderer)
        self.interactor = self.window.GetInteractor()
        self.interactor.SetInteractorStyle(vtk.vtkInteractorStyleTrackballCamera())
        self.axes = vtk.vtkOrientationMarkerWidget()
        self.axes.SetOrientationMarker(vtk.vtkAxesActor())
        self.axes.SetInteractor(self.interactor)
        self.axes.SetViewport(0, 0, 0.18, 0.18)
        self.axes.EnabledOn()
        self.axes.InteractiveOff()
        self.press = None
        self.widget.installEventFilter(self)
        self.actors = {}
        self.project = None
        self.field = None
        self.widget.Initialize()
        self.camera = self.renderer.GetActiveCamera()
        self.camera.ParallelProjectionOn()
        self.view("Iso")

    def eventFilter(self, watched, event):
        if watched is self.widget and event.type() in (event.Type.MouseButtonPress, event.Type.MouseButtonRelease):
            if event.button() == QtCore.Qt.MouseButton.LeftButton:
                pos = event.position()
                if event.type() == event.Type.MouseButtonPress:
                    self.press = pos
                elif self.press is not None and (pos - self.press).manhattanLength() < 5:
                    ratio = self.widget.devicePixelRatioF()
                    self.pick(round(pos.x() * ratio), self.window.GetSize()[1] - 1 - round(pos.y() * ratio))
        return super().eventFilter(watched, event)

    def pick(self, x, y):
        picker = vtk.vtkCellPicker()
        picker.SetTolerance(0.00025)
        if not picker.Pick(x, y, 0, self.renderer):
            return
        actor = picker.GetActor()
        name = next((n for n, pair in self.actors.items() if pair[0] == actor), "")
        point = ", ".join(f"{v:.3f}" for v in picker.GetPickPosition())
        text = f"Surface   ({point}) mm"
        if self.field is not None and picker.GetCellId() >= 0 and actor == self.field_actor:
            data, unit = self.field
            cell = picker.GetCellId()
            index = int(data["part"][cell])
            name = self.project.mesh.sources[index].name if index >= 0 else "Air"
            text += f"     Cell value   {data['value'][cell]:.5g} {unit}"
        if name:
            self.picked.emit(name, text)

    def view(self, key):
        if key != "Fit":
            direction, up = VIEWS[key]
            self.camera.SetFocalPoint(0, 0, 0)
            self.camera.SetPosition(*direction)
            self.camera.SetViewUp(*up)
        self.renderer.ResetCamera()
        self.camera.Zoom(0.90 if self.field is not None else 1.05)
        self.window.Render()

    def clear(self):
        self.renderer.RemoveAllViewProps()
        self.actors.clear()
        self.field = self.project = None

    def add(self, data, colour, *, edges=False):
        mapper = vtk.vtkDataSetMapper()
        mapper.SetInputData(data)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*pv.Color(colour).float_rgb)
        prop.SetAmbient(0.23)
        prop.SetDiffuse(0.79)
        prop.SetSpecular(0.16)
        prop.SetSpecularPower(32)
        prop.SetEdgeVisibility(edges)
        prop.SetEdgeColor(0.12, 0.18, 0.24)
        self.renderer.AddActor(actor)
        return actor

    def design(self, assembly, project=None, *, hidden=(), fit=True, edges=False):
        self.clear()
        for name, poly, material in model_meshes(assembly, project):
            if name not in hidden:
                colour = COLOURS.get(material, "#92adbf")
                actor = self.add(poly, colour, edges=edges)
                self.actors[name] = actor, colour
        if fit:
            self.view("Fit")
        else:
            self.renderer.ResetCameraClippingRange()
            self.window.Render()

    def select(self, names):
        for name, (actor, colour) in self.actors.items():
            actor.GetProperty().SetColor(*pv.Color("#ffb34a" if name in names else colour).float_rgb)
        self.window.Render()

    def results(self, project, quantity, *, section=None, fraction=0.5, edges=False, lines=False, fit=True):
        field, unit = field_mesh(project, quantity, section, fraction)
        stream = flow_lines(project) if lines and hasattr(project.result, "velocity") else None
        self.clear()
        self.project = project
        self.field = field, unit
        self.field_actor = actor = self.add(field, "white", edges=edges)
        mapper = actor.GetMapper()
        mapper.SetScalarModeToUseCellFieldData()
        mapper.SelectColorArray("value")
        mapper.ScalarVisibilityOn()
        low, high = field.field_data["limits"]
        lut = pv.LookupTable(cmap="inferno" if quantity == "Temperature" else "viridis")
        lut.scalar_range = (low, max(high, low + 1e-6))
        mapper.SetLookupTable(lut)
        mapper.UseLookupTableScalarRangeOn()
        actor.GetProperty().LightingOff()
        if not edges:
            # Outline sharp boundaries without shading the temperature colours.
            outline = field.extract_feature_edges(55)
            if outline.n_cells:
                lines_actor = self.add(outline, "#627286")
                lines_actor.GetProperty().SetOpacity(0.46)
                lines_actor.PickableOff()
        bar = vtk.vtkScalarBarActor()
        bar.SetLookupTable(lut)
        bar.SetTitle(unit)
        bar.SetNumberOfLabels(6)
        bar.SetLabelFormat("%.4g")
        bar.SetWidth(0.105)
        bar.SetHeight(0.6)
        bar.SetPosition(0.885, 0.2)
        for style in (bar.GetLabelTextProperty(), bar.GetTitleTextProperty()):
            style.ItalicOff()
            style.BoldOff()
            style.ShadowOff()
        self.renderer.AddViewProp(bar)
        if stream is not None:
            self.add(stream, "#70e4ff").PickableOff()
        if fit:
            self.view("Fit")
        else:
            self.renderer.ResetCameraClippingRange()
            self.window.Render()

    def save_image(self, path):
        grab = vtk.vtkWindowToImageFilter()
        grab.SetInput(self.window)
        grab.SetScale(2)
        grab.ReadFrontBufferOff()
        grab.Update()
        writer = vtk.vtkPNGWriter()
        writer.SetInputConnection(grab.GetOutputPort())
        writer.SetFileName(str(path))
        writer.Write()
