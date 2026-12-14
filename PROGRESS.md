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
- [x] Qt 6 Studio alongside classic, linked solid features, profile editor, exchange and drawings
- [x] Live VTK viewport, presets, fit, pick, isolate, sections and airflow streamlines
- [x] Local PCB copper maps, 11 study modes, sweeps, monitors and trace export
- [x] Thermal storage balance, transient CFD completion, contact and vent corrections
- [ ] Validation against a measured or Icepak-simulated package
- [ ] Code review of the solver, mesher and package templates

## Start here next session

Latest local milestone 7a00293 delivered Studio. After that the owner
requested automatic saves, continuity after clearing chat and a fresh run
after the 5h usage window resets. Windows task ThermalSim-Resume-1797268883
was registered for one fresh CLI run at 01:23 MYT on 15 Dec 2026. Do not
duplicate it. The task output goes to checkpoints/resume-1797268883.md.
Use tools/quota.py as in AGENTS.md. It reads only current-thread rate-limit
metadata and saves ZIPs locally. No automatic pushes or deletions.

First implement Studio recovery of unsaved edits in a separate app-local
recovery file with restore prompt and tests. This was promised and remains
pending at 96% usage. Next support attaching parametric heat sinks and pads
to KiCad or package thermal objects. Test the GUI with tools/studio_check.py.
Keep working from disk if no chat history is available.

2026-12-14. Read AGENTS.md first. The owner wants modular CAD and electronics
cooling developed together. Qt 6 alongside the existing app is the approved
direction. No size constraint. Preserve both launchers and the Python API.
Keep automatic local milestones and this handoff current. No remote push requested.

Studio launches via **Start ThermalSim Studio.bat**. Qt Essentials is installed
in this PC's existing virtual environment. A fresh machine needs setup.ps1.
Run these in PowerShell from the repo root to check the milestone.

```powershell
$py = "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe"
& $py -B -m pytest tests -q -rs -p no:cacheprovider -W ignore
& $py -B -u tools\studio_check.py "$env:TEMP\thermalsim-studio-check"
```

206 tests passed with Windows GUI access. Inside a restricted sandbox, two Tk
tests can skip due to Tcl initialisation. Studio check observed "errors: []"
and "reload matches: True", with thermal and forced laminar CFD both converging.
The default demo gives a 56.65 °C chip peak at 3 W, 25 °C ambient and a 2 mm
maximum cell. This is a software regression reference, not measured data.

Code map and next engineering work

* features.py and assembly.py implement B-rep operations, dependencies and history.
  sketcher.py edits profile vertices. cad_thermal.py preserves axial planes.
  drawing.py exports reference views. Next extend geometric constraints, selectable
  faces and drawing dimension annotations. Mates currently use bounding faces.
* studio/ contains Qt UI, document I/O, viewport and controller. studies.py and
  study_panel.py handle solves. Studio opens classic models as thermal inputs.
  A future goal is editable cooling hardware attached directly to KiCad parts.
* copper_map.py handles local material transfer. PCB outlines are rectangular,
  vias assume 25 µm plating and copper is homogenized on each thermal cell.
* Keep exact CAD and calculations independent of Qt. Relevant GitHub examples
  informed the design without copied code, including Kitware/VTK's Qt widget,
  CadQuery/CQ-editor's object tree and ansys/pyaedt-examples' component_3d study.

Open:
1. k-epsilon does not converge for natural convection on the default FCBGA
   (works on the forced channel, within 15 % of Dean).
2. FCBGA junction, natural convection: CFD 145 C (138 with half the in-plane
   cell, 191 without radiation), correlations 116 C. Not mesh-converged in
   plane; radiation uses one mean radiant temperature. Needs a measured or
   Icepak case.
3. Review remaining solver, mesher and package assumptions. The focused CFD
   review corrected contact resistance at air, wall heat loss at vents and
   false transient convergence. Full validation is still pending.

## Setting up on another PC

1. Install Git, and Python 3.12 from python.org (keeps the `py` launcher).
2. `git clone https://github.com/mfa359/thermalsim.git`, then open that folder.
   In that folder, before the first commit:
   `git config user.email 359493785+mfa359@users.noreply.github.com`
3. `powershell -ExecutionPolicy Bypass -File .\setup.ps1`
4. Check: `& "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe" -m pytest`
5. Save locally. Push only on explicit request, then pull on the other PC.

`checkpoints/` is not in the repository; the git history replaces it.

## Borrowing from other projects

User rule: extend the tool, do not change its structure or objective. Third-party
code goes in `src/thermalsim/thirdparty/` with its licence.

Studio supports local copper maps and per-part height edits.

Checked 2026-12-13 and not copied: PACT and thermca (GPL-3.0); ARTSim and
PCB-Thermal-Simulator-v2 (no licence file). lh-pcb-thermal-sim (Apache-2.0)
labels its trace formula IPC-2152, but the constants look like IPC-2221.

## Working notes

- `python` is not on PATH. Use the venv above; `.\setup.ps1` rebuilds it.
- Snapshot: `.\checkpoint.ps1 <name>`. Git is in `C:\Program Files\Git\cmd`.
- The last classic-only milestone had 115 passing tests.
- Project skills (`.claude/skills/`): `verify-app`, `save-milestone`.
- Project agents (`.claude/agents/`): `physics-verifier` (written here);
  `code-architect`, `code-reviewer`, `pr-test-analyzer` (unchanged from
  github.com/anthropics/claude-plugins-official, licences alongside).
- GUI check: `tools/gui_check.py`.
