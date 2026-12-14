"""Portable workspace files. Retain the input model separately from a swept or padded solution."""
from __future__ import annotations

from dataclasses import dataclass, field

from thermalsim.assembly import Assembly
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

    def save(self, path):
        state = dict(studio=1, parts=self.model.parts, settings=self.settings,
                     source=to_dict(self.source) if self.source else None, solved_settings=self.solved_settings)
        if self.result:
            state.update(cases=self.result.cases, cancelled=self.result.cancelled)
        save_session(path, state, self.result.project if self.result else None)

    @classmethod
    def load(cls, path):
        state, project = load_session(path)
        if state.get("studio") != 1:
            raise ValueError("Choose a ThermalSim Studio workspace (.tstudio). Import classic projects from File.")
        model = Assembly(state["parts"])
        source = from_dict(state["source"]) if state["source"] else None
        result = None
        if project is not None and project.result is not None:
            result = StudyResult(project, state["cases"], state.get("cancelled", False))
        return cls(model, source, state["settings"], result, state.get("solved_settings", {}))
