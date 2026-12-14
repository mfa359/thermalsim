"""Parametric part features. Dimensions are mm, angles degrees, power W.

A design is plain data. No evaluation of Python expressions, paths or macros.
To add a feature, give its editable defaults here and implement its operation.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np

from thermalsim import cad


@dataclass(frozen=True)
class Field:
    label: str
    default: str | float
    choices: tuple = ()
    positive: bool = False


def length(label, value):
    return Field(label, value, positive=True)


XYZ = dict(x=Field("X", 0), y=Field("Y", 0), z=Field("Z", 0))
SIZE = dict(width=length("Width X", 20), depth=length("Depth Y", 15), height=length("Height Z", 3))
AXIS = Field("Axis", "z", ("x", "y", "z"))
FACE = Field("Face", "+z", ("+x", "-x", "+y", "-y", "+z", "-z"))
EDGES = Field("Edges", "|Z", ("|X", "|Y", "|Z", ">X", "<X", ">Y", "<Y", ">Z", "<Z", "All"))
RADIUS = length("Radius", 3)
COUNT = length("Count", 4)
STEP = dict(dx=Field("Step X", 5), dy=Field("Step Y", 0), dz=Field("Step Z", 0))
PROFILE = Field("Points (x,y)", "0,0 20,0 20,8 10,14 0,8")
SOURCE = Field("Reference part", "", ("@parts",))
HEIGHT = length("Height", 10)
PLANE = Field("Plane", "XY", ("XY", "XZ", "YZ"))
PARTS = {
    "Box": dict(**SIZE, **XYZ),
    "Cylinder": dict(radius=RADIUS, height=HEIGHT, axis=AXIS, **XYZ),
    "Cone": dict(r1=length("Start radius", 6), r2=Field("End radius", 2), height=HEIGHT, axis=AXIS, **XYZ),
    "Sphere": dict(radius=RADIUS, **XYZ),
    "Extrude": dict(points=PROFILE, height=HEIGHT, plane=PLANE, **XYZ),
    "Revolve": dict(points=Field("Profile (r,z)", "3,0 8,0 8,4 5,4 5,8 3,8"),
                    degrees=length("Angle", 360), **XYZ),
    "Sweep": dict(points=Field("Path (x,y,z)", "0,0,0 0,0,10 20,0,10"), radius=length("Radius", 1), **XYZ),
    "Loft": dict(points=PROFILE, top=Field("Top (x,y)", "2,2 18,2 18,7 10,10 2,7"), height=HEIGHT, **XYZ),
    "Fin sink": dict(width=length("Width X", 30), depth=length("Depth Y", 24), base=length("Base", 2),
                     count=length("Fin count", 8), thickness=length("Fin width", 1), height=HEIGHT, **XYZ),
    "Copy": dict(source=SOURCE, **XYZ),
    "Imported": {},
}
OPERATIONS = {
    "Move": XYZ, "Rotate": dict(degrees=Field("Angle", 90), axis=AXIS, **XYZ),
    "Mate": dict(source=SOURCE, face=FACE, gap=Field("Offset", 0), u=Field("Shift U", 0), v=Field("Shift V", 0)),
    "Hole": dict(radius=RADIUS, height=HEIGHT, axis=AXIS, **XYZ),
    "Pocket": dict(**SIZE, **XYZ),
    "Cut sketch": dict(points=PROFILE, height=HEIGHT, plane=PLANE, **XYZ),
    "Boss": dict(points=PROFILE, height=HEIGHT, plane=PLANE, **XYZ),
    "Fillet": dict(radius=length("Radius", 1), edges=EDGES),
    "Chamfer": dict(distance=length("Distance", 0.5), edges=EDGES),
    "Shell": dict(thickness=length("Wall", 0.5), face=FACE),
    "Linear array": dict(count=COUNT, **STEP),
    "Polar array": dict(count=COUNT, axis=AXIS, **XYZ),
    "Mirror": dict(plane=PLANE, **XYZ), "Scale": dict(factor=length("Factor", 1.5)),
    "Union": dict(source=SOURCE), "Subtract": dict(source=SOURCE), "Intersect": dict(source=SOURCE),
}
BOOLEAN = ("Union", "Subtract", "Intersect")


def feature(kind, **values):
    fields = (PARTS | OPERATIONS)[kind]
    data = {"kind": kind}
    for key, field in fields.items():
        value = values.get(key, field.default)
        if isinstance(field.default, str):
            value = str(value).strip()
            if not value or (field.choices and field.choices != ("@parts",) and value not in field.choices):
                raise ValueError(f"Choose {field.label}.")
        else:
            value = float(value)
            if not math.isfinite(value) or (field.positive and value <= 0):
                raise ValueError(f"Check {field.label}. Use a finite " + ("positive " if field.positive else "") + "number.")
            if key == "count":
                if not value.is_integer() or not 2 <= value <= 256:
                    raise ValueError("Count must be a whole number from 2 to 256.")
                value = int(value)
        data[key] = value
    if kind == "Imported":
        data["brep"] = values["brep"]
    if values.get("suppressed"):
        data["suppressed"] = True
    return data


def points(text, dimension=2):
    try:
        vertices = [tuple(map(float, item.split(","))) for item in text.replace(";", " ").split()]
        if (len(vertices) >= (3 if dimension == 2 else 2)
                and all(len(p) == dimension for p in vertices) and np.isfinite(vertices).all()):
            return vertices
    except ValueError:
        pass
    raise ValueError("Separate points with spaces, coordinates with commas. "
                     "Use three or more x,y points for a profile or two or more x,y,z points for a path.")


def imported(body):
    buffer = io.BytesIO()
    if not body.shape.exportBrep(buffer):
        raise ValueError("Could not embed solid.")
    return feature("Imported", brep=buffer.getvalue().decode("ascii"))


def _xyz(f):
    return tuple(f[k] for k in "xyz")


def _extrusion(f):
    plane = f["plane"]
    solid = cad._cq().Workplane(plane).polyline(points(f["points"])).close().extrude(f["height"]).val()
    return cad.Shape(solid).translate(*_xyz(f))


def create(f, resolve):
    op = f["kind"]
    if op == "Imported":
        return cad.Shape(cad._cq().Shape.importBrep(io.BytesIO(f["brep"].encode("ascii"))))
    at = _xyz(f)
    if op == "Box":
        return cad.box(f["width"], f["depth"], f["height"], at)
    if op == "Cylinder":
        return cad.cylinder(f["radius"], f["height"], at, f["axis"])
    if op == "Cone":
        if f["r2"] < 0 or f["r2"] == f["r1"]:
            raise ValueError("Use a non-negative end radius different from the start.")
        return cad.cone(f["r1"], f["r2"], f["height"], at, f["axis"])
    if op == "Sphere":
        return cad.sphere(f["radius"], at)
    if op == "Extrude":
        return _extrusion(f)
    if op == "Revolve":
        profile = points(f["points"])
        if f["degrees"] > 360 or min(x for x, _ in profile) < 0:
            raise ValueError("Use non-negative radii and at most 360 degrees.")
        return cad.revolve(profile, f["degrees"]).translate(*at)
    if op == "Sweep":
        return cad.sweep(points(f["points"], 3), f["radius"]).translate(*at)
    if op == "Loft":
        return cad.loft([(0, points(f["points"])), (f["height"], points(f["top"]))]).translate(*at)
    if op == "Copy":
        return resolve(f["source"]).translate(*at)
    if op == "Fin sink":
        w, d, b, t, n = (f[k] for k in ("width", "depth", "base", "thickness", "count"))
        if n * t >= w:
            raise ValueError("Fins must fit on the base with a gap between them.")
        fins = [cad.box(t, d, f["height"], (x, 0, b)).shape for x in np.linspace(0, w - t, n)]
        return cad.Shape(cad.box(w, d, b).shape.fuse(*fins).clean()).translate(*at)
    raise ValueError(f"Unknown part type {op}")


def bounds(body):
    # Ignore cached tessellation, which can expand the box after previewing a fillet.
    from OCP.Bnd import Bnd_Box
    from OCP.BRepBndLib import BRepBndLib

    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(body.shape.wrapped, box, False, False)
    values = np.array(box.Get())
    return values[:3], values[3:]


def modify(body, f, resolve):
    op = f["kind"]
    if op == "Move":
        return body.translate(*_xyz(f))
    if op == "Rotate":
        return body.rotate(f["degrees"], f["axis"], _xyz(f))
    if op == "Scale":
        return body.scale(f["factor"])
    if op == "Mirror":
        return body.mirror(f["plane"], _xyz(f))
    if op == "Mate":
        # Centre on an axis-aligned bounding face, then shift on the two remaining axes.
        lo, hi = bounds(body)
        a, b = bounds(resolve(f["source"]))
        sign, axis = f["face"]
        i = "xyz".index(axis)
        delta = (a + b - lo - hi) / 2
        delta[i] = b[i] - lo[i] + f["gap"] if sign == "+" else a[i] - hi[i] - f["gap"]
        delta[np.arange(3) != i] += [f["u"], f["v"]]
        return body.translate(*delta)
    if op in ("Fillet", "Chamfer"):
        edges = None if f["edges"] == "All" else f["edges"]
        return body.fillet(f["radius"], edges) if op == "Fillet" else body.chamfer(f["distance"], edges)
    if op == "Shell":
        sign, axis = f["face"]
        return body.shell(f["thickness"], (">" if sign == "+" else "<") + axis.upper())
    if op == "Linear array":
        step = tuple(f["d" + k] for k in "xyz")
        if not any(step):
            raise ValueError("Provide a non-zero step.")
        return body.linear_pattern(f["count"], step)
    if op == "Polar array":
        return body.circular_pattern(f["count"], f["axis"], _xyz(f))
    if op == "Hole":
        tool = cad.cylinder(f["radius"], f["height"], _xyz(f), f["axis"])
    elif op == "Pocket":
        tool = cad.box(f["width"], f["depth"], f["height"], _xyz(f))
    elif op in ("Cut sketch", "Boss"):
        tool = _extrusion(f)
    elif op in BOOLEAN:
        tool = resolve(f["source"])
    else:
        raise ValueError(f"Unknown operation {op}")
    if op in ("Union", "Boss"):
        return body + tool
    if op == "Intersect":
        return body & tool
    result = body - tool
    if result.volume >= body.volume - 1e-9:
        raise ValueError("The cut misses the part. Check the position and depth.")
    return result
