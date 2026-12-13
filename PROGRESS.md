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
- [ ] Airflow (CFD) solver, checked against benchmarks  ← **in progress, see below**
- [ ] 3D modeller inside the app
- [ ] 3D navigation and airflow streamlines
- [ ] Validation against a measured or Icepak-simulated package
- [ ] Code review of the solver, mesher and package templates

## Start here next session

Latest request: "put CFD, make it 3D modeling, simulation and navigation".

### 1. CFD (written, not yet working)

`src/thermalsim/cfd.py` and `tests/test_cfd.py` exist. **4 tests fail, 1 passes.**
Nothing else imports `cfd`, so the rest of the app is unaffected.

Known cause: in `_momentum`, transverse loop, `flow.u[t]` is already stored with
axis `t` first. Replace `v = np.moveaxis(flow.u[t], t, 0)` with `v = flow.u[t]`.
No benchmark has run yet, so expect more bugs after this one.

Run: `& "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe" -m pytest tests/test_cfd.py -q`

Targets: Poiseuille u_max = 1.5 U (2%) and dp/dx (4%); heated cavity Nusselt
2.243 at Ra 1e4 and 4.519 at Ra 1e5 (5%); heated block energy balance (1%).

Then: `Project.solve_flow()`, save/open of velocity and pressure in `session.py`,
VTK velocity export, a CFD option in the app with a live residual plot and Stop
button, and remove "No airflow (CFD) solution yet" from `README.md`.

### 2. 3D modeller tab

Use the shapes in `cad.py`: add primitives, move/rotate/scale, combine and cut,
pattern, part tree, assign material and power, then simulate.

### 3. 3D navigation (`view3d.py`)

Preset views, orthographic toggle, zoom to fit, click to select a part,
streamlines.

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
- All tests other than CFD passed (96) before `cfd.py` was added.
- Project skills (`.claude/skills/`): `verify-app`, `save-milestone`.
- Project agents (`.claude/agents/`): `physics-verifier` (written here);
  `code-architect`, `code-reviewer`, `pr-test-analyzer` (unchanged from
  github.com/anthropics/claude-plugins-official, licences alongside).
- GUI check: `tools/gui_check.py`.
