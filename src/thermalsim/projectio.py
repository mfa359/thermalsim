"""Project files (JSON) and CSV import of powers and materials.

All lengths in project files are metres, the same as the Python API.
"""

from __future__ import annotations

import csv
import dataclasses
import json
from pathlib import Path

from thermalsim.airflow import FanCurve
from thermalsim.coldplate import ColdPlate
from thermalsim.copper_map import CopperMap
from thermalsim.joule import Current
from thermalsim.materials import Material
from thermalsim.objects import PCB, Block, Component, CopperLayer, Fan, FinBank, Heatsink, Opening
from thermalsim.project import Project

_TYPES = {
    cls.__name__: cls
    for cls in (Block, PCB, Component, Heatsink, ColdPlate, Opening)
}


def _tuple(value):
    return tuple(_tuple(v) for v in value) if isinstance(value, list) else value


def _object_to_dict(obj) -> dict:
    if type(obj).__name__ == "MeshSolid":
        data = {f.name: getattr(obj, f.name) for f in dataclasses.fields(obj) if f.name != "triangles"}
        data["triangles"] = obj.triangles.tolist()
    else:
        data = dataclasses.asdict(obj)
    if isinstance(obj, PCB) and obj.copper_map is None:
        data.pop("copper_map")
    return {"type": type(obj).__name__, **data}


def _object_from_dict(data: dict):
    data = dict(data)
    kind = data.pop("type")
    if kind == "MeshSolid":
        from thermalsim.geometry import MeshSolid

        triangles = data.pop("triangles")
        data["origin"], data["size"] = _tuple(data["origin"]), _tuple(data["size"])
        return MeshSolid(triangles=triangles, **data)
    if kind not in _TYPES:
        raise ValueError(f"Unknown object type '{kind}'")
    data = {key: _tuple(value) if isinstance(value, list) else value for key, value in data.items()}
    if kind == "PCB":
        data["copper"] = tuple(CopperLayer(**layer) for layer in data.get("copper", ()))
        if data.get("copper_map") is not None:
            data["copper_map"] = CopperMap(**{k: _tuple(v) for k, v in data["copper_map"].items()})
    if kind == "Heatsink" and data.get("fins"):
        data["fins"] = FinBank(**data["fins"])
    return _TYPES[kind](**data)


def to_dict(project: Project) -> dict:
    return {
        "name": project.name,
        "size": project.size,
        "ambient_c": project.ambient_c,
        "pressure": project.pressure,
        "gravity": project.gravity,
        "max_cell": project.max_cell,
        "materials": [dataclasses.asdict(m) for m in project.materials.values()],
        "objects": [_object_to_dict(o) for o in project.objects],
        "fans": [dataclasses.asdict(f) for f in project.fans],
        "currents": [dataclasses.asdict(c) for c in project.currents],
        "refinements": project.refinements,
        "held": project.held,
    }


def from_dict(data: dict) -> Project:
    project = Project(
        _tuple(data["size"]),
        ambient_c=data.get("ambient_c", 25.0),
        pressure=data.get("pressure", 101325.0),
        gravity=_tuple(data.get("gravity", [0.0, 0.0, -1.0])),
        name=data.get("name", "project"),
        max_cell=data.get("max_cell", 0.005),
    )
    for item in data.get("materials", []):
        item = {key: _tuple(value) if isinstance(value, list) else value for key, value in item.items()}
        project.materials[item["name"]] = Material(**item)
    for item in data.get("objects", []):
        project.add(_object_from_dict(item))
    for item in data.get("fans", []):
        item = dict(item)
        curve = dict(item.pop("curve"))
        if curve.get("table") is not None:
            curve["table"] = _tuple(curve["table"])
        item["origin"], item["size"] = _tuple(item["origin"]), _tuple(item["size"])
        project.add(Fan(curve=FanCurve(**curve), **item))
    for item in data.get("currents", []):
        item = {key: _tuple(value) if isinstance(value, list) else value for key, value in item.items()}
        project.add_current(Current(**item))
    for box, cell in data.get("refinements", []):
        project.refine(_tuple(box), cell)
    for name, celsius, outside in data.get("held", []):
        project.hold_temperature(name, celsius, outside=_tuple(outside) if outside else None)
    return project


def save_project(project: Project, path: str | Path) -> None:
    Path(path).write_text(json.dumps(to_dict(project), indent=1), encoding="utf-8")


def load_project(path: str | Path) -> Project:
    return from_dict(json.loads(Path(path).read_text(encoding="utf-8")))


def load_powers_csv(project: Project, path: str | Path) -> int:
    """Columns: name, power_w. Returns the number of objects updated."""
    by_name = {obj.name: obj for obj in project.objects}
    updates = []
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            name = row["name"].strip()
            if name not in by_name:
                raise KeyError(f"{path}: no object named '{name}'")
            power = float(row["power_w"])
            if power < 0:
                raise ValueError(f"{path}: {name} has negative power")
            updates.append((by_name[name], power))
    for obj, power in updates:
        obj.power = power
    project.result = project.mesh = None
    return len(updates)


def load_materials_csv(project: Project, path: str | Path) -> int:
    """Columns: name, k (or kx, ky, kz), rho, cp, and optionally emissivity, resistivity."""
    count = 0
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            row = {key.strip(): (value or "").strip() for key, value in row.items()}
            k = tuple(float(row[a]) for a in ("kx", "ky", "kz")) if row.get("kx") else float(row["k"])
            material = Material(
                row["name"],
                k,
                float(row["rho"]),
                float(row["cp"]),
                float(row.get("emissivity") or 0.8),
                float(row["resistivity"]) if row.get("resistivity") else None,
                float(row.get("resistivity_alpha") or 0.0),
            )
            material.validate()
            project.materials[material.name] = material
            count += 1
    project.result = project.mesh = None
    return count
