"""Portable workspace files. Retain the input model separately from a swept or padded solution."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

from thermalsim.assembly import Assembly
from thermalsim.cooling import Mount
from thermalsim.projectio import from_dict, to_dict
from thermalsim.session import load_session, save_session
from thermalsim.studies import StudyResult


@dataclass
class Document:
    model: Assembly = field(default_factory=Assembly)
    source: object = None
    settings: dict = field(default_factory=dict)
    result: StudyResult | None = None
    solved_settings: dict = field(default_factory=dict)
    mounts: tuple[Mount, ...] = ()

    def save(self, path):
        state = dict(studio=1, parts=self.model.parts, settings=self.settings,
                     source=to_dict(self.source) if self.source else None, solved_settings=self.solved_settings)
        if self.mounts:
            # Older readers must not silently drop hardware and solve the bare board.
            positioned = any(m.face != "auto" or m.offset_u or m.offset_v for m in self.mounts)
            records = [asdict(m) for m in self.mounts]
            if not positioned:
                for record in records:
                    for field_name in ("face", "offset_u", "offset_v"):
                        del record[field_name]
            state.update(studio=3 if positioned else 2, mounts=records)
        if self.result:
            state.update(cases=self.result.cases, cancelled=self.result.cancelled)
        save_session(path, state, self.result.project if self.result else None)

    @classmethod
    def load(cls, path):
        state, project = load_session(path)
        if state.get("studio") not in (1, 2, 3):
            raise ValueError("Choose a ThermalSim Studio workspace (.tstudio). Import classic projects from File.")
        model = Assembly(state["parts"])
        source = from_dict(state["source"]) if state["source"] else None
        mounts = tuple(Mount(**m) for m in state["mounts"]) if state["studio"] >= 2 else ()
        if mounts and source is None:
            raise ValueError("Cooling attachments require a thermal model.")
        result = None
        if project is not None and project.result is not None:
            result = StudyResult(project, state["cases"], state.get("cancelled", False))
        return cls(model, source, state["settings"], result, state.get("solved_settings", {}), mounts)
