"""Rebuildable plate-fin heat sinks and pads on rectangular thermal objects.

Mount dimensions and CAD coordinates are in mm. Only the input Project and
the mounts are design data. Rebuild both outputs after changing a component.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from thermalsim import MM, Block, Component, PCB, Project
from thermalsim.assembly import Assembly, part
from thermalsim.cad_thermal import add_solids
from thermalsim.features import feature
from thermalsim.objects import Opening


@dataclass(frozen=True)
class Mount:
    target: str
    width: float = 15
    depth: float = 15
    base: float = 1.5
    count: int = 6
    thickness: float = 0.8
    height: float = 6
    pad: float = 0.25
    material: str = "aluminum_6061"
    pad_material: str = "tim"
    contact: float = 0  # m² K/W at each pad interface, or on the directly mounted sink
    sink: bool = True
    face: str = "auto"
    offset_u: float = 0
    offset_v: float = 0

    @property
    def names(self):
        names = []
        if self.pad:
            names.append(f"{self.target} pad")
        if self.sink:
            names.append(f"{self.target} sink")
        return names


@dataclass(frozen=True)
class Footprint:
    """Contact in the face plane, measured from its centre along positive world axes."""
    face: str
    axes: tuple[str, str]
    host_size: tuple[float, float]
    size: tuple[float, float]
    overlap: tuple[float, float, float, float]

    @property
    def area_mm2(self):
        u0, v0, u1, v1 = self.overlap
        return (u1 - u0) * (v1 - v0)

    @property
    def coverage(self):
        return self.area_mm2 / math.prod(self.host_size)


def mounting_face(source, name):
    """Return the host and outward Z direction. Package layers face up."""
    obj = next((o for o in source.objects if o.name == name), None)
    if isinstance(obj, Component) and obj.include_body:
        board = next((o for o in source.objects if isinstance(o, PCB) and o.name == obj.board), None)
        return obj, -1 if board and obj.origin[2] < board.origin[2] else 1
    if isinstance(obj, Block):
        return obj, 1
    raise ValueError(f"{name}: select a component with a body or an exposed package block.")


def footprint(source, mount):
    """Intersect the requested base with the host. Pads fill just this intersection."""
    host, auto = mounting_face(source, mount.target)
    face = ("+z" if auto == 1 else "-z") if mount.face == "auto" else mount.face
    if face not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError("Choose auto or a face such as +x or -z.")
    axes = tuple(k for k in "xyz" if k != face[1])
    w, d = (float(host.size["xyz".index(k)] / MM) for k in axes)
    width, depth = (mount.width, mount.depth) if mount.sink else (w, d)
    u, v = mount.offset_u, mount.offset_v
    if not all(math.isfinite(n) for n in (u, v, width, depth)) or min(width, depth) <= 0:
        raise ValueError("Use finite offsets and positive, finite base dimensions.")
    u0, v0 = max(-w / 2, u - width / 2), max(-d / 2, v - depth / 2)
    u1, v1 = min(w / 2, u + width / 2), min(d / 2, v + depth / 2)
    if min(u1 - u0, v1 - v0) <= 1e-6:
        raise ValueError(f"No usable contact with {host.name}. Reduce the offset or enlarge the footprint.")
    return Footprint(face, axes, (w, d), (width, depth), (u0, v0, u1, v1))


def _placement(face, centre):
    """Transform a centred XY profile growing along local Z onto an axial face.

    Base and fins are symmetric about local Y=0. For faces where a proper
    rotation flips Y, the placed hardware is identical. Offsets are always
    applied in positive world axes, independent of that rotation.
    """
    sign = 1 if face[0] == "+" else -1
    ops = []
    if face[1] == "x":
        ops.extend([feature("Rotate", axis="z", degrees=90), feature("Rotate", axis="y", degrees=sign * 90)])
    elif face[1] == "y":
        ops.append(feature("Rotate", axis="x", degrees=-sign * 90))
    elif sign < 0:
        ops.append(feature("Mirror", plane="XY"))
    return [*ops, feature("Move", **dict(zip("xyz", centre)))]


def _parts(source, mount):
    host, _ = mounting_face(source, mount.target)
    f = footprint(source, mount)
    if not math.isfinite(mount.pad) or mount.pad < 0 or (not mount.pad and not mount.sink):
        raise ValueError("Use a positive pad thickness, or zero with a heat sink.")
    if 0 < mount.pad <= 1e-6:
        raise ValueError("Pad is thinner than the mesh plane tolerance.")
    axis = "xyz".index(f.face[1])
    uv = ["xyz".index(k) for k in f.axes]
    direction = 1 if f.face[0] == "+" else -1
    host_size = np.asarray(host.size) / MM
    centre = np.asarray(host.origin) / MM + host_size / 2
    centre[axis] += direction * host_size[axis] / 2

    def locate(u, v, normal):
        xyz = centre.copy()
        xyz[uv] += [u, v]
        xyz[axis] += direction * normal
        return xyz

    def box(u, v, normal, width, depth, height):
        a = locate(u, v, normal)
        b = locate(u + width, v + depth, normal + height)
        return np.minimum(a, b), np.maximum(a, b)

    if mount.pad:
        u0, v0, u1, v1 = f.overlap
        width, depth = u1 - u0, v1 - v0
        origin = locate((u0 + u1) / 2, (v0 + v1) / 2, 0)
        pad = part(f"{host.name} pad", "Box", mount.pad_material, contact=mount.contact,
                   width=width, depth=depth, height=mount.pad, x=-width / 2, y=-depth / 2,
                   operations=_placement(f.face, origin))
        yield pad, [box(u0, v0, 0, width, depth, mount.pad)]
    if mount.sink:
        origin = locate(mount.offset_u, mount.offset_v, mount.pad)
        sink = part(f"{host.name} sink", "Fin sink", mount.material, contact=0 if mount.pad else mount.contact,
                    width=mount.width, depth=mount.depth, base=mount.base, count=mount.count,
                    thickness=mount.thickness, height=mount.height, operations=_placement(f.face, origin),
                    x=-mount.width / 2, y=-mount.depth / 2)
        # Test the base and each fin independently. An adjacent part may fit in a channel.
        u, v = mount.offset_u - mount.width / 2, mount.offset_v - mount.depth / 2
        boxes = [box(u, v, mount.pad, mount.width, mount.depth, mount.base)]
        for du in np.linspace(0, mount.width - mount.thickness, sink["base"]["count"]):
            boxes.append(box(u + du, v, mount.pad + mount.base, mount.thickness, mount.depth, mount.height))
        yield sink, boxes


def _fit(source, parts):
    boxes = []
    for obj in source._raster_solids():
        low = np.array(obj.origin) / MM
        boxes.append((obj.name, low, low + np.array(obj.size) / MM))
    around = below = above = 0.
    size = np.array(source.size) / MM
    for item, regions in parts:
        for low, high in regions:
            for name, a, b in boxes:
                if np.all(np.minimum(high, b) - np.maximum(low, a) > 1e-7):
                    raise ValueError(f"{item['name']} overlaps {name}. Choose an exposed face or reduce the size.")
            # Leave at least one mm of air beyond the hardware on open boards.
            around = max(around, 1 - min(low[:2]), 1 + max(high[:2] - size[:2]))
            below = max(below, 1 - low[2])
            above = max(above, 1 + high[2] - size[2])
        boxes.extend((item["name"], a, b) for a, b in regions)
    if source.fans or any(isinstance(o, Opening) for o in source.objects):
        # Never move a vent or fan away from its cabinet wall.
        around = below = above = 0.
    if around or below:
        for item, _ in parts:
            item["operations"].append(feature("Move", x=around, y=around, z=below))
    return source.with_air(around * MM, below * MM, above * MM)


def build(source: Project, mounts) -> tuple[Assembly, Project]:
    """Place linked hardware and mesh planes in a fresh copy of the source cabinet."""
    parts, targets = [], set()
    for mount in mounts:
        if mount.target in targets:
            raise ValueError(f"Duplicate cooling attachment for {mount.target}. Edit the existing one.")
        targets.add(mount.target)
        parts.extend(_parts(source, mount))
    project = _fit(source, parts)
    hardware = Assembly([item for item, _ in parts], source.materials)
    add_solids(project, hardware)
    return hardware, project
