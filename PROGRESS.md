# Progress

Focus: **chip packaging and small boards.** Each milestone is a git commit.

- [x] Conduction solver with correlation-based cooling
- [x] Project files, CSV import, cold plates, Joule heating, sweeps
- [x] CAD modelling; STEP/IGES/BREP/STL/OBJ/PLY/3MF/glTF import; IDF boards
- [x] Packaging material library (temperature-dependent)
- [x] Package library, including fan-out, 2.5D and 3D-IC; STEP export
- [x] JEDEC-style metrics and transient Zth
- [x] Numba multi-threaded solver, resource selector
- [x] App: save/open with results, 3D viewer, 2D designer, heat maps
- [x] Code review of the last GUI milestone (earlier code not reviewed)
- [x] KiCad board import (reader from fem-pcb-sim, MIT)
- [x] Airflow (CFD) solver, benchmarked, in the app with streamlines
- [ ] 3D modeller inside the app
- [ ] 3D navigation and airflow streamlines
- [ ] Validation against a measured or Icepak-simulated package
- [ ] Code review of the solver, mesher and package templates

## Start here next session

The user asked for "CFD similar to Icepak". A first version is done; all tests
pass. What would bring it closer, most useful first:

1. Accuracy: second-order differencing and wall functions (or a k-epsilon or
   LVEL turbulence model). Default FCBGA junction: CFD 144.3 C with 10 mm air
   cells, 146.2 C with 3 mm; correlations 116.3 C. So the air mesh is not the
   cause. Not yet tried: in-plane cell near the package, radiation model,
   turbulence setting.
2. Thermal vias for KiCad boards (`jedec.board_model` has the via-block pattern).
3. Fans, vents and openings placed from the app (the solver supports them; the
   app only offers open room, forced air along +x and sealed box).
4. Transient CFD.

Not done: 3D modeller tab; 3D preset views, zoom to fit, click to select;
`physics-verifier` review of `cfd.py`.

## Borrowing from other projects

User rule: extend the tool, do not change its structure or objective. Third-party
code goes in `src/thermalsim/thirdparty/` with its licence.

Possible next steps for KiCad boards: thermal vias (through-plane conductivity),
local copper maps in place of one average per layer, per-part heights.

Checked 2026-12-13 and not copied: PACT and thermca (GPL-3.0); ARTSim and
PCB-Thermal-Simulator-v2 (no licence file). lh-pcb-thermal-sim (Apache-2.0)
labels its trace formula IPC-2152, but the constants look like IPC-2221.

## Working notes

- `python` is not on PATH. Use the venv above; `.\setup.ps1` rebuilds it.
- Snapshot: `.\checkpoint.ps1 <name>`. Git is in `C:\Program Files\Git\cmd`.
- All 109 tests passed after the CFD milestone.
- Project skills (`.claude/skills/`): `verify-app`, `save-milestone`.
- Project agents (`.claude/agents/`): `physics-verifier` (written here);
  `code-architect`, `code-reviewer`, `pr-test-analyzer` (unchanged from
  github.com/anthropics/claude-plugins-official, licences alongside).
- GUI check: `tools/gui_check.py`.
