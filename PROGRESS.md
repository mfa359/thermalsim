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
- [x] Studio recovery of unsaved work and editable heat sinks and pads on thermal objects
- [x] Mounts on six faces, offset and contact preview, clearance between fins
- [x] Pre-solve mesh inspection and post-solve thermal contacts in 3D and CSV
- [ ] Validation against a measured or Icepak-simulated package
- [ ] Code review of the solver, mesher and package templates

## Start here next session

**2026-12-15 handoff.** Read AGENTS.md first. GitHub master and the local
working tree matched at `bafc8b5` before this documentation update. Access
was interrupted during planning. There are no partial code changes to recover.
That revision already includes six-face cooling placement, offsets, mesh
inspection and thermal contact reporting. The previous Studio check covered
50% overlap on J1 and a 196 mm² chip-to-pad interface in the demo.

On another PC follow “Setting up on another PC” below. For a clean existing
clone on master run `git pull --ff-only origin master`, then rerun setup.ps1
if the environment needs updating. The one-shot resume task finished.
Local checkpoints, recovery files and private projects stay on the original PC.

### Proposed next milestones

Develop parametric CAD and electronics cooling together. Keep both desktops
and the Python API. Use OpenCascade for exact geometry and VTK for display.
Choose dependencies for capability and maintainability. Profile expensive
operations before moving more work into compiled kernels.

1. **Pick a mounting face in Studio.** Map a viewport pick on a rectangular
   thermal object to its target and signed axial face. Preselect it in
   `studio/mount_dialog.py`. Keep manual selection available. Test all six
   faces, overlapping objects, cancellation and undo/redo. Reject ambiguous
   picks instead of silently mounting on another surface.
2. **Choose fin direction.** Add U or V to `cooling.Mount` and the dialog.
   Preserve old workspace geometry by default. Rebuild the exact solid,
   collision boxes and thermal regions from the same dimensions. Test an
   asymmetric base on side and bottom faces, saved reload, STEP export and
   clearance between fins. Compare both directions under identical forced flow.
3. **Check actual contact before solving.** Compare the preview footprint
   with shared solid cell faces in the first study mesh. Report missing or
   partial contact separately at each pad interface. Test a clipped footprint,
   an intervening package layer and a coarse grid. Compare with the solved
   contacts report on the same grid and check the power balance.
4. **Extend editable CAD.** Start with persistent sketch constraints for
   horizontal, vertical and dimensional relations. Report conflicts and
   preserve the last valid solid on failed rebuild. Test dependent cuts,
   mates and patterns through edits and reload. Follow with drawing dimensions.
5. **Validate cooling predictions.** Reproduce the FCBGA discrepancy under
   “Open” below. Record mesh refinement, residuals, heat balance and boundary
   conditions. Compare against a measured or Icepak reference when available.
   Keep private input data outside Git. Review mesher, solver and package
   assumptions independently.

Run the commands below at each milestone, add GUI coverage to the appropriate
check script and inspect the screenshots. Record numerical differences and
remaining limitations here. Save a local commit and checkpoint ZIP.

Completed the promised Studio recovery and linked cooling milestone after
5b2b71f. Studio writes a separate .tstudio copy under Qt AppLocalDataLocation
in Studio/recovery about 30 seconds after the first unsaved edit. The copy
includes the solved field. A per-window lock protects other running sessions.
Launching without a file argument offers recovery as modified Untitled.
Recovery writes currently run on the UI thread. Profile large CFD workspaces
before deciding whether to move compression off that thread.

Studio launches via **Start ThermalSim Studio.bat**. Qt Essentials is installed
in this PC's existing virtual environment. A fresh machine needs setup.ps1.
Run these in PowerShell from the repo root to check the milestone.

```powershell
$py = "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe"
& $py -B -m pytest tests -q -rs -p no:cacheprovider -W ignore
& $py -B -m pytest tests/test_gui.py -q -rs -p no:cacheprovider
& $py -B -u tools\studio_check.py "$env:TEMP\thermalsim-studio-check"
```

Verification on 15 Dec 2026 covered 225 distinct tests. The full sandbox run
passed 223 and skipped two Tk tests for lack of a display. All three tests in
test_gui.py passed with Windows GUI access, including those two. The separate
classic screenshot script could not launch because the approval request failed.
To repeat it with desktop access, create `$env:TEMP\thermalsim-shots` and run
`& $py -B -u tools\gui_check.py "$env:TEMP\thermalsim-shots"`.

Studio check reported "errors: []", "reload matches: True" and "recovery and
linked reload match: True". Inspected the dialog, 3D scene and results views.
The original 3 W demo reached 56.65 °C and forced laminar CFD converged.
The mini_v7 KiCad test with 0.25 W on J1, 2.5 mm body, 0.2 mm pad and five fins
reached 54.65 °C at J1 on 67,200 cells. The check also exports STEP and JSON.

QFN regression in tests/test_cooling.py uses 0.8 W at 25 °C, fixed h of
20 W/m²K, radiation off and a 0.25 mm TIM pad on U1.mold. The 15 × 12 mm
sink has a 1.5 mm base and six 0.8 × 6 mm fins running along Y. With 4 mm
global and 1 mm local cells, peak active temperatures were 43.51 °C bare
and 39.66 °C cooled. Repeating at 2 and 0.5 mm gave 42.67 and 39.21 °C.
All four cases converged with absolute power imbalance below 2e-11 W.
These are mesh-sensitive software comparisons without measured validation.

Code map and next engineering work

* features.py and assembly.py implement B-rep operations, dependencies and history.
  sketcher.py edits profile vertices. cad_thermal.py preserves axial planes.
  drawing.py exports reference views. Next extend geometric constraints, selectable
  faces and drawing dimension annotations. Mates currently use bounding faces.
* studio/ contains Qt UI, document I/O, recovery, viewport and controller.
  studies.py and study_panel.py handle solves. Studio reads versions 1–3.
  Plain models still save as v1 and automatic centred mounts as v2.
  Explicit faces or offsets require v3. studio/mount_dialog.py edits placement.
* cooling.py rebuilds hardware in mm and a combined Project in metres from
  an unchanged source and Mount records. Auto places KiCad hardware outwards,
  package hardware on +Z. Manual faces use positive world axes in XYZ order
  excluding the normal. Base and fin boxes are checked separately against
  source bounding boxes. Cabinet growth leaves 1 mm of air around hardware
  unless a fan or opening fixes the domain.
  Thermal JSON includes generated solids. Exact export includes hardware alone.
* mesh_report.py inspects the first configured case without solving. Volume
  error uses the triangle surface before priority overlaps. interfaces.py
  integrates signed heat flow over actual shared cell faces of the last solved
  field. studio/inspection.py presents both reports. Mesh volume error above
  5% and aspect ratios over 100 are prompts for investigation only.
* copper_map.py handles local material transfer. PCB outlines are rectangular,
  vias assume 25 µm plating and copper is homogenized on each thermal cell.
* Keep exact CAD and calculations independent of Qt. Relevant GitHub examples
  informed the design without copied code, including Kitware/VTK's Qt widget,
  CadQuery/CQ-editor's object tree and ansys/pyaedt-examples' component_3d study.
  For this milestone reviewed [CadQuery assembly placement](https://github.com/CadQuery/cadquery/blob/master/doc/primer.rst)
  and the [PyAEDT Icepak PCB examples](https://github.com/ansys/pyaedt-examples/blob/main/examples/aedt/icepak/index.rst).
  No external code or data was imported.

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
