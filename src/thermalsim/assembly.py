"""Rebuildable, UI-independent assemblies for the desktop and scripts."""
from __future__ import annotations

import copy
import csv
import itertools
import math
from pathlib import Path

import numpy as np

from thermalsim import cad, features, matlib
from thermalsim.features import BOOLEAN, bounds, feature


def part(name, kind, material="aluminum_6061", power=0, *, operations=(), contact=0, cell=0, **values):
    return dict(name=name, base=feature(kind, **values), operations=list(operations),
                material=material, power=power, contact=contact, cell=cell)


def demo():
    """Small assembly with associative placement and explicit fins."""
    return [
        part("Board", "Box", "fr4", width=50, depth=40, height=1.6,
             operations=[feature("Fillet", edges="|Z", radius=2),
                         *[feature("Hole", radius=1.6, x=x, y=y, height=2) for x in (4, 46) for y in (4, 36)]]),
        part("Chip", "Box", "silicon", 3, width=14, depth=14, height=1.5,
             operations=[feature("Mate", source="Board")]),
        part("Thermal pad", "Box", "tim", width=14, depth=14, height=0.25,
             operations=[feature("Mate", source="Chip")]),
        part("Heat sink", "Fin sink", operations=[feature("Mate", source="Thermal pad")]),
    ]


class Assembly:
    """Rebuild dependencies before consumers. A failed rebuild never changes the source design."""

    def __init__(self, parts=(), materials=None):
        self.materials = matlib.library() if materials is None else materials
        self.parts = copy.deepcopy(list(parts))
        self.specs = {}
        self.tools = set()
        self.bodies = {}
        self._visiting = set()
        for item in self.parts:
            name = item["name"].strip()
            if not name or name in self.specs:
                raise ValueError("Each part needs a unique name.")
            item["name"] = name
            if item["material"] not in self.materials:
                raise ValueError(f"{name} has unknown material {item['material']}.")
            for key in ("power", "contact", "cell"):
                value = float(item.get(key, 0))
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"{name} needs a finite, non-negative {key}.")
                item[key] = value
            item["base"] = feature(**item["base"])
            item["operations"] = [feature(**f) for f in item["operations"]]
            self.specs[name] = item
        for name in self.specs:
            self._resolve(name)
        for name in self.tools:
            if self.specs[name]["power"]:
                raise ValueError(f"{name} is consumed by a Boolean operation. Put its power on the result.")
        self.active = {n: self.bodies[n] for n in self.specs if n not in self.tools}

    def _resolve(self, name):
        if name in self.bodies:
            return self.bodies[name]
        if name in self._visiting:
            raise ValueError(f"Circular reference involving {name}.")
        if name not in self.specs:
            raise ValueError(f"Missing reference part {name}.")
        self._visiting.add(name)
        item = self.specs[name]
        f = item["base"]
        try:
            body = features.create(f, self._resolve)
            for f in item["operations"]:
                if f.get("suppressed"):
                    continue
                if f["kind"] in BOOLEAN:
                    self.tools.add(f["source"])
                body = features.modify(body, f, self._resolve)
                if not body.shape.Solids():
                    raise ValueError("Operation removed the entire part.")
            if not body.shape.isValid() or body.volume <= 1e-10:
                raise ValueError("Invalid solid. Check the profile and feature dimensions.")
        except Exception as error:
            raise ValueError(f"{name} / {f['kind']} — {error}") from error
        self._visiting.remove(name)
        body.name = name
        self.bodies[name] = body
        return body

    def measure(self, name):
        body = self.bodies[name]
        low, high = bounds(body)
        volume = body.volume
        return dict(size=tuple(high - low), centre=body.shape.Center().toTuple(), volume=volume,
                    area=body.shape.Area(), mass_g=volume * self.materials[self.specs[name]["material"]].rho * 1e-6)

    def clearance(self, a, b):
        """Shortest surface gap (mm) and common material (mm³), including full containment."""
        first, second = self.bodies[a], self.bodies[b]
        common = first.shape.intersect(second.shape)
        volume = sum(s.Volume() for s in common.Solids())
        return (0.0 if volume > 1e-8 else first.shape.distance(second.shape)), volume

    def interferences(self):
        boxes = {name: bounds(body) for name, body in self.active.items()}
        for a, b in itertools.combinations(self.active, 2):
            lo, hi = boxes[a]
            low, high = boxes[b]
            if np.all(np.minimum(hi, high) - np.maximum(lo, low) > 1e-7):
                _, volume = self.clearance(a, b)
                if volume > 1e-8:
                    yield a, b, volume

    def export(self, path):
        if not self.active:
            raise ValueError("Create a part first.")
        suffix = Path(path).suffix.lower()
        if suffix == ".csv":
            with open(path, "w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.writer(stream)
                writer.writerow(["part", "material", "power_W", "x_mm", "y_mm", "z_mm",
                                 "volume_mm3", "surface_mm2", "mass_g"])
                for name in self.active:
                    item, info = self.specs[name], self.measure(name)
                    writer.writerow([name, item["material"], item["power"], *info["size"],
                                     info["volume"], info["area"], info["mass_g"]])
        elif suffix in (".step", ".stp"):
            group = cad._cq().Assembly(name="ThermalSim")
            for name, body in self.active.items():
                group.add(body.shape, name=name)
            group.export(str(path), exportType="STEP")
        else:
            compound = cad._cq().Compound.makeCompound([body.shape for body in self.active.values()])
            if suffix == ".svg":
                from thermalsim.drawing import save_sheet
                save_sheet(compound, path)
            else:
                cad.Shape(compound).export(path)


class History:
    """Atomic edits. The undo stack stores feature data, never kernel objects or GUI handles."""

    def __init__(self, model=None):
        self.model = model if model is not None else Assembly()
        self.undo_stack = []
        self.redo_stack = []

    def apply(self, parts):
        new = Assembly(parts, self.model.materials)
        self.undo_stack = self.undo_stack[-49:] + [self.model.parts]
        self.redo_stack.clear()
        self.model = new

    def step(self, redo=False):
        source, dest = self.undo_stack, self.redo_stack
        if redo:
            source, dest = dest, source
        if source:
            model = Assembly(source[-1], self.model.materials)
            source.pop()
            dest.append(self.model.parts)
            self.model = model
