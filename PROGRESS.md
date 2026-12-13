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

CFD now has second-order, k-epsilon with scalable wall functions, transient,
vents and a fan in the app; KiCad vias count under parts. 115 tests pass.

Open:
1. k-epsilon does not converge for natural convection on the default FCBGA
   (works on the forced channel, within 15 % of Dean).
2. FCBGA junction, natural convection: CFD 145 C (138 with half the in-plane
   cell, 191 without radiation), correlations 116 C. Not mesh-converged in
   plane; radiation uses one mean radiant temperature. Needs a measured or
   Icepak case.
3. 3D modeller tab; 3D preset views, zoom to fit, click to select.
4. `physics-verifier` review of `cfd.py`.

## Setting up on another PC

1. Install Git, and Python 3.12 from python.org (keeps the `py` launcher).
2. `git clone https://github.com/mfa359/thermalsim.git`, then open that folder.
   In that folder, before the first commit:
   `git config user.email 359493785+mfa359@users.noreply.github.com`
3. `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
4. Check: `& "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe" -m pytest`
5. When you stop, commit and `git push`; on the other PC, `git pull` first.

`checkpoints/` is not in the repository; the git history replaces it.

## Borrowing from other projects

User rule: extend the tool, do not change its structure or objective. Third-party
code goes in `src/thermalsim/thirdparty/` with its licence.

Possible next steps for KiCad boards: local copper maps in place of one average per layer, per-part heights.

Checked 2026-12-13 and not copied: PACT and thermca (GPL-3.0); ARTSim and
PCB-Thermal-Simulator-v2 (no licence file). lh-pcb-thermal-sim (Apache-2.0)
labels its trace formula IPC-2152, but the constants look like IPC-2221.

## Working notes

- `python` is not on PATH. Use the venv above; `.\setup.ps1` rebuilds it.
- Snapshot: `.\checkpoint.ps1 <name>`. Git is in `C:\Program Files\Git\cmd`.
- All 115 tests passed at the last CFD milestone.
- Project skills (`.claude/skills/`): `verify-app`, `save-milestone`.
- Project agents (`.claude/agents/`): `physics-verifier` (written here);
  `code-architect`, `code-reviewer`, `pr-test-analyzer` (unchanged from
  github.com/anthropics/claude-plugins-official, licences alongside).
- GUI check: `tools/gui_check.py`.
