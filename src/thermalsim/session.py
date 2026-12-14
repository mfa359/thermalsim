"""Save and reopen work, including solved temperature fields (.tsim files).

A .tsim file is a zip holding session.json (what was set up and the numbers that
came out) and arrays.npz (the temperature field), so results open without
solving again.
"""

from __future__ import annotations

import dataclasses
import io
import json
import types
import zipfile
from pathlib import Path

import numpy as np

from thermalsim.cfd import FlowResult
from thermalsim.projectio import from_dict, to_dict
from thermalsim.results import ObjectTemperature, SolveResult

FORMAT, VERSION = "thermalsim-session", 1
_ARRAYS = ("temperature", "object_id", "x_edges", "y_edges", "z_edges", "kx", "ky", "kz")


def _result_to_dict(result: SolveResult) -> dict:
    data = {}
    for field in dataclasses.fields(SolveResult):
        value = getattr(result, field.name)
        if field.name in ("temperature", "times", "object_mean_history", "junction_history", "air_history"):
            continue
        if field.name == "objects":
            value = {name: dataclasses.asdict(stats) for name, stats in value.items()}
        data[field.name] = value
    return data


def save_session(path: str | Path, state: dict, project=None) -> None:
    """state is any JSON-able dictionary; project adds its model and, if solved, its field."""
    arrays = {}
    document = {"format": FORMAT, "version": VERSION, "state": state, "project": None, "result": None}
    if project is not None:
        document["project"] = to_dict(project)
        if project.result is not None and project.mesh is not None:
            document["result"] = _result_to_dict(project.result)
            arrays["temperature"] = project.result.temperature
            if project.result.times is not None and not isinstance(project.result, FlowResult):
                trace = project.result
                document["trace"] = dict(times=trace.times.tolist(),
                    object_mean_history={k: v.tolist() for k, v in (trace.object_mean_history or {}).items()},
                    junction_history={k: v.tolist() for k, v in (trace.junction_history or {}).items()})
                if trace.air_history is not None:
                    arrays["air_history"] = trace.air_history
            if isinstance(project.result, FlowResult):
                flow = project.result
                document["flow"] = {"history": flow.history, "max_speed": flow.max_speed,
                                    "air_out_w": flow.air_out_w}
                if flow.times is not None:
                    document["flow"].update(
                        times=flow.times.tolist(),
                        object_mean_history={k: v.tolist() for k, v in flow.object_mean_history.items()},
                        junction_history={k: v.tolist() for k, v in flow.junction_history.items()})
                arrays.update(velocity=flow.velocity, pressure_field=flow.pressure_field)
            for name in _ARRAYS[1:]:
                value = getattr(project.mesh, name, None)
                if value is not None:
                    arrays[name] = value
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    with zipfile.ZipFile(partial, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("session.json", json.dumps(document, default=float))
        archive.writestr("arrays.npz", buffer.getvalue())
    partial.replace(path)  # never leave a half-written file over a good one


def load_session(path: str | Path) -> tuple[dict, object | None]:
    """Returns (state, project). A solved project comes back with its mesh and result."""
    try:
        with zipfile.ZipFile(path) as archive:
            document = json.loads(archive.read("session.json"))
            with np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False) as stored:
                arrays = {name: stored[name] for name in stored.files}
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError) as error:
        raise ValueError(f"{Path(path).name} is not a ThermalSim session file") from error
    if document.get("format") != FORMAT:
        raise ValueError(f"{Path(path).name} is not a ThermalSim session file")
    if document.get("version", 0) > VERSION:
        raise ValueError("This file was written by a newer version of ThermalSim")
    project = None
    if document["project"] is not None:
        project = from_dict(document["project"])
        if document["result"] is not None:
            data = dict(document["result"])
            data["objects"] = {k: ObjectTemperature(**v) for k, v in data["objects"].items()}
            if "flow" in document:
                extra = document["flow"]
                if "times" in extra:
                    extra["times"] = np.array(extra["times"])
                    for key in ("object_mean_history", "junction_history"):
                        extra[key] = {k: np.array(v) for k, v in extra[key].items()}
                project.result = FlowResult(temperature=arrays["temperature"], velocity=arrays["velocity"],
                                            pressure_field=arrays["pressure_field"], **document["flow"], **data)
            else:
                if "trace" in document:
                    trace = document["trace"]
                    data.update(times=np.array(trace["times"]), air_history=arrays.get("air_history"))
                    for key in ("object_mean_history", "junction_history"):
                        data[key] = {k: np.array(v) for k, v in trace[key].items()}
                project.result = SolveResult(temperature=arrays["temperature"], **data)
            mesh = types.SimpleNamespace(**{name: arrays.get(name) for name in _ARRAYS[1:]})
            mesh.shape = mesh.object_id.shape
            mesh.sources = project._raster_solids()
            project.mesh = mesh
    return document["state"], project
