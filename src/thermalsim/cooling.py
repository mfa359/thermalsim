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

    @property
    def names(self):
        names = []
        if self.pad:
            names.append(f"{self.target} pad")
        if self.sink:
            names.append(f"{self.target} sink")
        return names


def mounting_face(source, name):
    """Return the host and outward Z direction. Package layers face up."""
    obj = next((o for o in source.objects if o.name == name), None)
    if isinstance(obj, Component) and obj.include_body:
        board = next((o for o in source.objects if isinstance(o, PCB) and o.name == obj.board), None)
        return obj, -1 if board and obj.origin[2] < board.origin[2] else 1
    if isinstance(obj, Block):
        return obj, 1
    raise ValueError(f"{name}: select a component with a body or an exposed package block.")


def _parts(source, mount):
    host, direction = mounting_face(source, mount.target)
    if not math.isfinite(mount.pad) or mount.pad < 0 or (not mount.pad and not mount.sink):
        raise ValueError("Use a positive pad thickness, or zero with a heat sink.")
    x, y, z = np.array(host.origin) / MM
    w, d, h = np.array(host.size) / MM
    cx, cy = x + w / 2, y + d / 2
    face = z + h if direction == 1 else z
    if mount.pad:
        pw, pd = (min(w, mount.width), min(d, mount.depth)) if mount.sink else (w, d)
        yield part(f"{host.name} pad", "Box", mount.pad_material, contact=mount.contact,
                   width=pw, depth=pd, height=mount.pad, x=cx - pw / 2, y=cy - pd / 2,
                   z=face if direction == 1 else face - mount.pad)
        face += direction * mount.pad
    if mount.sink:
        total = mount.base + mount.height
        ops = [] if direction == 1 else [feature("Mirror", plane="XY", z=face - total / 2)]
        yield part(f"{host.name} sink", "Fin sink", mount.material, contact=0 if mount.pad else mount.contact,
                   width=mount.width, depth=mount.depth, base=mount.base, count=mount.count,
                   thickness=mount.thickness, height=mount.height, operations=ops,
                   x=cx - mount.width / 2, y=cy - mount.depth / 2, z=face if direction == 1 else face - total)


def _fit(source, parts):
    # Reserve the full envelope, including the fin channels. Existing package
    # layers may intentionally overlap each other, but never new hardware.
    boxes = []
    for obj in source.objects:
        low = np.array(obj.origin) / MM
        boxes.append((obj.name, low, low + np.array(obj.size) / MM))
    around = below = above = 0.
    size = np.array(source.size) / MM
    for item in parts:
        f = item["base"]
        low = np.array([f[k] for k in "xyz"])
        high = low + [f["width"], f["depth"], f["height"] + f.get("base", 0)]
        for name, a, b in boxes:
            if np.all(np.minimum(high, b) - np.maximum(low, a) > 1e-7):
                raise ValueError(f"{item['name']} overlaps {name}. Choose an exposed face or reduce the size.")
        boxes.append((item["name"], low, high))
        # Leave at least one mm of air beyond the hardware on open boards.
        around = max(around, 1 - min(low[:2]), 1 + max(high[:2] - size[:2]))
        below = max(below, 1 - low[2])
        above = max(above, 1 + high[2] - size[2])
    if source.fans or any(isinstance(o, Opening) for o in source.objects):
        # Never move a vent or fan away from its cabinet wall.
        around = below = above = 0.
    if around or below:
        for item in parts:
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
    hardware = Assembly(parts, source.materials)
    add_solids(project, hardware)
    return hardware, project
