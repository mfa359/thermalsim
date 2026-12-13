"""3D solid modelling and CAD/mesh file import.

Modelling uses the OpenCascade kernel through cadquery, so shapes are exact
B-rep solids. Mesh files are read with trimesh. Install with the `cad` extra.

CAD lengths are MILLIMETRES, as in most mechanical CAD. `to_solid` converts to
the metres used by the thermal model.

    from thermalsim import cad
    sink = cad.box(40, 40, 4)
    for i in range(8):
        sink += cad.box(1, 40, 20, at=(i * 39 / 7, 0, 4))
    project.add(sink.to_solid("sink", "aluminum_6061"))
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from thermalsim.geometry import MeshSolid

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
_UNIT_MM = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "inch": 25.4, "in": 25.4, "um": 0.001, "thou": 0.0254}

BREP_FORMATS = (".step", ".stp", ".iges", ".igs", ".brep", ".brp")
MESH_FORMATS = (".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf")
PROPRIETARY = (".sldprt", ".sldasm", ".x_t", ".x_b", ".ipt", ".iam", ".catpart", ".catproduct",
               ".prt", ".asm", ".f3d", ".3dm", ".skp", ".dwg")


def _cq():
    try:
        import cadquery
    except ImportError as error:
        raise ImportError('CAD modelling needs cadquery: pip install "thermalsim[cad]"') from error
    return cadquery


class Body:
    """Common operations for exact shapes and imported meshes."""

    name = "body"

    def triangles_mm(self, tolerance: float = 0.05) -> np.ndarray:
        raise NotImplementedError

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        points = self.triangles_mm().reshape(-1, 3)
        return points.min(axis=0), points.max(axis=0)

    def to_solid(self, name: str | None = None, material: str = "aluminum_6061", *,
                 tolerance: float = 0.05, **options) -> MeshSolid:
        """Thermal object for Project.add. tolerance is the tessellation error in mm."""
        return MeshSolid.from_triangles(name or self.name, self.triangles_mm(tolerance) * 1e-3,
                                        material, **options)


class Shape(Body):
    """An exact solid. Operations return new shapes and leave this one unchanged."""

    def __init__(self, shape, name: str = "body") -> None:
        self.shape = shape
        self.name = name

    # boolean operations
    def __add__(self, other: Shape) -> Shape:
        return Shape(self.shape.fuse(other.shape).clean(), self.name)

    def __sub__(self, other: Shape) -> Shape:
        return Shape(self.shape.cut(other.shape).clean(), self.name)

    def __and__(self, other: Shape) -> Shape:
        return Shape(self.shape.intersect(other.shape).clean(), self.name)

    # placement
    def translate(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Shape:
        return Shape(self.shape.translate(_cq().Vector(x, y, z)), self.name)

    def rotate(self, degrees: float, axis: str = "z", about=(0.0, 0.0, 0.0)) -> Shape:
        cq = _cq()
        start = cq.Vector(*about)
        return Shape(self.shape.rotate(start, start + cq.Vector(*_AXES[axis]), degrees), self.name)

    def mirror(self, plane: str = "YZ", about=(0.0, 0.0, 0.0)) -> Shape:
        return Shape(self.shape.mirror(plane, _cq().Vector(*about)), self.name)

    def scale(self, factor: float) -> Shape:
        return Shape(self.shape.scale(factor), self.name)

    def linear_pattern(self, count: int, step: tuple[float, float, float]) -> Shape:
        result = self
        for index in range(1, count):
            result = result + self.translate(*(index * value for value in step))
        return result

    def circular_pattern(self, count: int, axis: str = "z", about=(0.0, 0.0, 0.0)) -> Shape:
        result = self
        for index in range(1, count):
            result = result + self.rotate(360.0 * index / count, axis, about)
        return result

    # features
    def _workplane(self):
        return _cq().Workplane("XY").add(self.shape)

    def fillet(self, radius: float, edges: str | None = None) -> Shape:
        """edges is a cadquery selector such as '|Z' (parallel to Z); None means all."""
        return Shape(self._workplane().edges(edges).fillet(radius).val(), self.name)

    def chamfer(self, distance: float, edges: str | None = None) -> Shape:
        return Shape(self._workplane().edges(edges).chamfer(distance).val(), self.name)

    def shell(self, thickness: float, open_face: str = ">Z") -> Shape:
        """Hollow the solid, leaving walls of the given thickness and one open face."""
        return Shape(self._workplane().faces(open_face).shell(-thickness).val(), self.name)

    # measurement and output
    @property
    def volume(self) -> float:
        """mm^3"""
        return float(sum(solid.Volume() for solid in self.shape.Solids()) or self.shape.Volume())

    def triangles_mm(self, tolerance: float = 0.05) -> np.ndarray:
        vertices, faces = self.shape.tessellate(tolerance)
        points = np.array([[v.x, v.y, v.z] for v in vertices], dtype=float)
        return points[np.array(faces, dtype=int)]

    def export(self, path: str | Path) -> None:
        """Write .step, .stl or .brep."""
        cq = _cq()
        suffix = Path(path).suffix.lower()
        if suffix in (".step", ".stp"):
            cq.exporters.export(self.shape, str(path), cq.exporters.ExportTypes.STEP)
        elif suffix == ".stl":
            cq.exporters.export(self.shape, str(path), cq.exporters.ExportTypes.STL)
        elif suffix in (".brep", ".brp"):
            self.shape.exportBrep(str(path))
        else:
            raise ValueError("Export supports .step, .stl and .brep")


class Mesh3D(Body):
    """A triangle mesh read from a file. It can be moved and scaled but not filleted or cut."""

    def __init__(self, triangles_mm: np.ndarray, name: str = "body") -> None:
        self._triangles = np.asarray(triangles_mm, dtype=float).reshape(-1, 3, 3)
        self.name = name

    def triangles_mm(self, tolerance: float = 0.05) -> np.ndarray:
        return self._triangles

    def translate(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> Mesh3D:
        return Mesh3D(self._triangles + np.array([x, y, z]), self.name)

    def scale(self, factor: float) -> Mesh3D:
        return Mesh3D(self._triangles * factor, self.name)

    def rotate(self, degrees: float, axis: str = "z", about=(0.0, 0.0, 0.0)) -> Mesh3D:
        angle = np.radians(degrees)
        k = np.array(_AXES[axis])
        cross = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        matrix = np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross
        centre = np.array(about, dtype=float)
        return Mesh3D((self._triangles - centre) @ matrix.T + centre, self.name)


# -- primitives and sketch features ---------------------------------------------

def box(dx: float, dy: float, dz: float, at=(0.0, 0.0, 0.0)) -> Shape:
    """Box with its minimum corner at `at`."""
    cq = _cq()
    return Shape(cq.Solid.makeBox(dx, dy, dz, cq.Vector(*at)), "box")


def cylinder(radius: float, height: float, at=(0.0, 0.0, 0.0), axis: str = "z") -> Shape:
    """`at` is the centre of the starting face."""
    cq = _cq()
    return Shape(cq.Solid.makeCylinder(radius, height, cq.Vector(*at), cq.Vector(*_AXES[axis])), "cylinder")


def cone(radius1: float, radius2: float, height: float, at=(0.0, 0.0, 0.0), axis: str = "z") -> Shape:
    cq = _cq()
    return Shape(cq.Solid.makeCone(radius1, radius2, height, cq.Vector(*at), cq.Vector(*_AXES[axis])), "cone")


def sphere(radius: float, at=(0.0, 0.0, 0.0)) -> Shape:
    cq = _cq()
    solid = cq.Solid.makeSphere(radius, cq.Vector(*at), angleDegrees1=-90, angleDegrees2=90, angleDegrees3=360)
    return Shape(solid, "sphere")


def extrude(points, height: float, at=(0.0, 0.0, 0.0), holes=()) -> Shape:
    """Extrude a closed XY polygon along +z. holes is a list of (x, y, radius)."""
    cq = _cq()
    solid = cq.Workplane("XY").polyline(list(points)).close().extrude(height).val()
    shape = Shape(solid, "extrusion")
    for x, y, radius in holes:
        shape = shape - cylinder(radius, height, (x, y, 0.0))
    return shape.translate(*at)


def revolve(points, degrees: float = 360.0) -> Shape:
    """Revolve a closed (radius, z) profile about the z axis."""
    cq = _cq()
    profile = cq.Workplane("XZ").polyline(list(points)).close()
    return Shape(profile.revolve(degrees, (0, 0, 0), (0, 1, 0)).val(), "revolution")


def sweep(path, radius: float) -> Shape:
    """A round rod or pipe of the given radius along a 3D polyline, for example a heat pipe."""
    cq = _cq()
    points = [cq.Vector(*p) for p in path]
    wire = cq.Wire.makePolygon(points, close=False)
    profile = cq.Wire.makeCircle(radius, points[0], (points[1] - points[0]).normalized())
    solid = cq.Solid.sweep(cq.Face.makeFromWires(profile), wire, transitionMode="right")
    return Shape(solid, "sweep")


def loft(profiles) -> Shape:
    """Loft through polygons given as [(z, [(x, y), ...]), ...]."""
    cq = _cq()
    wires = [cq.Wire.makePolygon([cq.Vector(x, y, z) for x, y in points], close=True)
             for z, points in profiles]
    return Shape(cq.Solid.makeLoft(wires, True), "loft")


def extrude_dxf(path: str | Path, height: float) -> Shape:
    """Extrude the closed outlines of a 2D DXF drawing (drawing units are mm)."""
    cq = _cq()
    wires = cq.importers.importDXF(str(path)).wires().toPending()
    return Shape(wires.extrude(height).val(), Path(path).stem)


# -- import ----------------------------------------------------------------------

def load(path: str | Path, units: str | None = None) -> list[Body]:
    """Read a model file and return one Body per part.

    STEP, IGES and BREP carry their own units. STL, OBJ, PLY and OFF do not, so
    they are read as millimetres unless `units` says otherwise. glTF is metres.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in PROPRIETARY:
        raise ValueError(
            f"{suffix} is a proprietary format that open libraries cannot read. "
            "Export the model as STEP (.step) from your CAD program and load that."
        )
    if suffix not in BREP_FORMATS + MESH_FORMATS:
        raise ValueError(f"Unsupported file type {suffix}. Supported: {', '.join(BREP_FORMATS + MESH_FORMATS)}")
    if not path.exists():
        raise FileNotFoundError(path)
    if units is not None and units not in _UNIT_MM:
        raise ValueError(f"units must be one of {sorted(_UNIT_MM)}")
    return _load_brep(path, suffix) if suffix in BREP_FORMATS else _load_mesh(path, suffix, units)


def _load_brep(path: Path, suffix: str) -> list[Body]:
    cq = _cq()
    if suffix in (".step", ".stp"):
        shapes = cq.importers.importStep(str(path)).vals()
    elif suffix in (".brep", ".brp"):
        shapes = [cq.Shape.importBrep(str(path))]
    else:
        shapes = [_read_iges(cq, path)]
    solids = [solid for shape in shapes for solid in shape.Solids()]
    if not solids:
        raise ValueError(f"{path.name} contains no solid bodies (surface-only models cannot be simulated)")
    return [Shape(solid, path.stem if len(solids) == 1 else f"{path.stem}_{n + 1}")
            for n, solid in enumerate(solids)]


def _read_iges(cq, path: Path):
    """IGES often holds loose surfaces, so sew them and make solids where they close."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.IGESControl import IGESControl_Reader
    from OCP.TopoDS import TopoDS, TopoDS_Compound

    reader = IGESControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise ValueError(f"Could not read {path.name}")
    reader.TransferRoots()
    shape = cq.Shape.cast(reader.OneShape())
    if shape.Solids():
        return shape
    sewing = BRepBuilderAPI_Sewing(1e-3)
    sewing.Add(shape.wrapped)
    sewing.Perform()
    builder, compound = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(compound)
    for shell in cq.Shape.cast(sewing.SewedShape()).Shells():
        builder.Add(compound, BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(shell.wrapped)).Solid())
    return cq.Shape.cast(compound)


def _load_mesh(path: Path, suffix: str, units: str | None) -> list[Body]:
    try:
        import trimesh
    except ImportError as error:
        raise ImportError('Mesh import needs trimesh: pip install "thermalsim[cad]"') from error
    scene = trimesh.load_scene(str(path))
    meshes = [m for m in scene.dump() if hasattr(m, "faces") and len(m.faces)]
    if not meshes:
        raise ValueError(f"{path.name} contains no triangles")
    declared = units or getattr(scene, "units", None) or ("m" if suffix in (".glb", ".gltf") else "mm")
    names = {"millimeter": "mm", "millimeters": "mm", "meter": "m", "meters": "m",
             "centimeter": "cm", "inches": "inch", "micron": "um"}
    factor = _UNIT_MM.get(names.get(str(declared).lower(), str(declared).lower()))
    if factor is None:
        raise ValueError(f"{path.name}: unknown units '{declared}', pass units=")
    return [Mesh3D(np.asarray(m.triangles) * factor,
                   path.stem if len(meshes) == 1 else f"{path.stem}_{n + 1}")
            for n, m in enumerate(meshes)]
