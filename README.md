# ThermalSim

Thermal simulation for chip packages and small boards, with a desktop app and a
Python library.

## Start

1. Once: right-click `setup.ps1` and choose **Run with PowerShell** (needs Python 3.12).
2. For the new Qt 6 desktop, double-click **Start ThermalSim Studio.bat**.
   For the original guided desktop, use **Start ThermalSim.bat**.
   Existing installations can rerun setup.ps1 to install the Qt dependency.

## ThermalSim Studio

Studio opens an editable PCB, chip, pad and finned heat sink. Click **Run study**
to solve it. To compare powers, choose Chip as the monitored part, vary Part power
and enter `1, 2, 3`. Compare keeps the case summaries and displays the last
solved field. Click a surface to probe it. Use the bottom section selector for
one layer of cells. CFD adds speed, pressure and streamline views.

* **New** starts a blank assembly. Use **Add part** for primitives, a sketched
  extrusion, revolve, sweep, loft, a finned heat sink or a linked copy.
  In the sketch editor, draw or drag points, snap to a grid, use Ortho or Shift,
  and enter coordinates or edge lengths. Edits commit to the profile coordinates.
* **Feature** adds linked bounding-face mates, holes, pockets, sketch cuts,
  bosses, fillets, chamfers, shells, transforms, arrays and Boolean operations.
  Double-click parts and features to edit them. Ctrl+Z / Ctrl+Y undo and redo.
  Hide and isolate affect the display only. Boolean tools are consumed.
* **Inspect** shows mass, centroid, clearances, overlapping volumes and study
  reports. Ctrl-select two parts for clearance. Overlapping active CAD solids
  must be resolved before a thermal solve. Curved surfaces are voxelised.
* **File** adds STEP/IGES/BREP solids or opens a separate thermal model from
  a package, KiCad, IDF, classic project or surface mesh. Assign materials,
  power and contact resistance by double-clicking an object. KiCad component
  heights are editable. A CSV with columns `name,power_w` sets multiple powers.
* **Attach cooling** links a finned heat sink, a pad or both to a thermal
  object. Open a KiCad board or **Package on board**, select a component or
  an exposed layer such as `U1.mold` on a QFN, then choose **Add part →
  Attach cooling**. Enter dimensions in mm. On KiCad boards, check the body
  height and assign power before solving. The hardware follows height edits.
  Double-click either child to change the attachment. Delete removes the
  selected child. **Simulation → Remove cooling** removes the whole attachment.
  **Export design** exports the attached hardware alone. Project JSON includes
  the combined geometry. Save a `.tstudio` workspace to keep the editable links.
  Select **auto** for the outward face of a KiCad part or the top of a block.
  Choose any of the six axial faces to override it. Drag the base, hold Shift
  for a finer step or enter U and V offsets in mm. The preview shows geometric
  contact. Pads are clipped to the shared rectangle. Apply checks clearances
  against the base and individual fins. A side mount on a thin part may need
  a smaller heat sink to clear the board.
* **Check mesh** (F4) previews the first study case, including local refinements
  and CFD air space. You can inspect the grid before assigning power. Click
  cells for dimensions, choose a section and inspect the Mesh tab for missing
  parts, volume error and mapped power. Use **Full report** or **Mesh CSV**
  to review individual parts. A clean report does not establish convergence.
* After solving, **Inspect → Thermal contacts** shows the last solved case.
  Filter or sort the table, export the visible rows, or select a pair and
  choose **Show interface in 3D** to see the shared mesh faces in amber.
  Positive watts flow from part A to part B. ΔT includes both half cells.
  Contact ΔT measures only explicit interface resistance. These values cover
  direct solid conduction and exclude air, radiation and compact network paths.
  The table sums all shared patches on the voxel grid. Compare it with the
  rectangular placement preview when other layers or cut-outs are present.
* **Analysis** supports steady or transient thermal and CFD studies, fixed
  convection, cold bottom, forced air, fans, enclosures, vents, local mesh
  controls and steady DC loss in a conductor. Vary mesh size, part power, air
  speed, temperature, fan flow, convection or current. Check convergence,
  power balance and CAD volume error. Sweep parameters apply independently.
* **Save** writes an editable `.tstudio` workspace with embedded exact imports,
  study settings, comparisons and the last solved field. Keep the original
  `.tsim` for classic projects. Studio imports the thermal model from a solved
  classic project. Export STEP, STL, BREP, an SVG reference drawing, a CSV
  bill of materials, PNG, VTK, project JSON, cases or temperature histories.
* **Recovery** writes an app-local copy about 30 seconds after an edit. If
  Studio exits unexpectedly, launch it without a file argument. Choose **Yes**
  to restore an untitled copy, **Cancel** to defer, or **Discard** to delete
  that backup. Save the recovered workspace to a location you choose. Edits
  since the last recovery write can be lost.

Studio is under development. Bounding-face placements and editable coordinates
do not provide a general constraint solver. SVG sheets are independently fitted
reference views. Native SolidWorks files, full manufacturing drawings, structural
FEA, automatic mesh adaptivity and commercial multiphysics coupling remain open.
The classic app still owns the 2D designer and dedicated JEDEC and Zth screens.

## Using the app

| Step | What you do |
|---|---|
| 1. Package | Pick a template and size preset, edit dimensions, dies and power. See it as a drawing or in 3D. |
| 2. Materials | Search the library, or add your own material. |
| 3. Analyse | Temperature map, JEDEC metrics, or transient Zth. |
| Airflow (CFD), on the Analyse tab | Solve air and solids together: natural convection, forced air, sealed or vented box, box with a fan; steady or transient; live convergence plot and Stop. |
| 4. Results | Heat map (cut plane, isotherms, arrows, pointer readout; air speed and pressure after CFD) and rotatable 3D with streamlines. |
| 2D designer | Draw a cross-section, or take one from a package, and solve it in seconds. |
| CAD / board import | STEP, IGES, BREP, STL, OBJ, PLY, OFF, glTF, 3MF, or an IDF or KiCad board. |

**Save** writes a `.tsim` file with the setup and the solved results. **Computer
resources** (bottom left) sets how many processor threads are used.

For a die with uneven power, use **Power map (CSV)**: a grid of watts, top row
at the +y edge.

## Package library

QFN, QFP, SOIC, DPAK/D2PAK, power module, wire-bond BGA, LGA, flip-chip BGA,
FC-CSP, WLCSP, fan-out, stacked die, package-on-package, SiP, 2.5D interposer,
2.5D silicon bridge, 3D-IC.

Presets are typical body sizes, not a vendor's drawing. Check dimensions against
your datasheet.

## Python

```python
from thermalsim import catalog, jedec
from thermalsim.packages import Die

die = Die(width=4, depth=4, thickness=0.2, power=1.5)   # millimetres and watts
package = catalog.make("QFN", preset="7x7-48", die=die)
print(jedec.characterise(package))                       # K/W
catalog.to_step(package, "qfn.step")                     # 3D CAD
```

Use `Mount` to link cooling hardware to a package on a test board. Dimensions are in millimetres.

```python
from thermalsim import catalog, jedec
from thermalsim.cooling import Mount, build

board = jedec.board_model(catalog.make("QFN"), cell=1)
mount = Mount("U1.mold", width=15, depth=12, pad=0.25)
hardware, combined = build(board, [mount])
print(combined.solve(convection=("fixed", 20), radiation=False).summary())
hardware.export("cooling.step")
```

Modelling your own parts (millimetres):

```python
from thermalsim import cad
sink = cad.box(20, 20, 2)
for i in range(6):
    sink += cad.box(1, 20, 8, at=(i * 3.8, 0, 2))
sink.export("sink.step")
```

CFD from Python:

```python
project = jedec.board_model(package).with_air(0.015, 0.015, 0.04)
result = project.solve_flow(max_cell=0.01)            # open room
project.solve_flow(sides={"-x": ("inlet", 2.0), "+x": "open"})
```

`examples/fan_cooled_box.py` shows the lower-level cabinet API (metres), which
also has cold plates, Joule heating, fans and parameter sweeps.

The KiCad file reader comes from
[fem-pcb-sim](https://github.com/Melihakbulut221/fem-pcb-sim) (MIT, licence in
`src/thermalsim/thirdparty/fempcb`).

## How far to trust the numbers

The normal analyses compute heat conduction in the solids, with cooling to air
from standard convection and radiation formulas. **Airflow (CFD)** computes the
air as well.

- CFD is steady or transient, with laminar, mixing-length or k-epsilon
  turbulence, first- or second-order differencing, and wall functions with
  k-epsilon only. There is no non-uniform body-fitted mesh, so it is well short of Icepak.
- k-epsilon is meant for forced flow; it may not converge in natural convection.
- CFD is checked against channel flow and heated-cavity benchmarks, not against
  measured electronics. On the default QFN it gave a junction temperature close
  to the correlation model (48 vs 46 C). On the default FCBGA it ran much hotter
  (145 vs 116 C), and refining the air mesh did not close the gap. Which is
  nearer the truth is not known.
- **Not validated** against measurements, Icepak or published package data. The
  tests check the solver against hand-calculable cases and energy balance.
- Solder balls, bumps and laminates are replaced by equivalent layers.
- KiCad boards use a rectangular outline and start with 1 mm components.
  Studio and `import_kicad(path, local_copper=True)` retain regional copper
  coverage averaged onto thermal cells, with 25 µm assumed through-hole
  plating. Blind and buried vias contribute pad copper only. Classic import
  defaults to layer averages and via corrections under parts.
- Material values are typical handbook figures, not Ansys Granta data.
- theta-JC assumes a perfect cold surface.
- Curved CAD surfaces become stair steps on the grid.
- Attached cooling is centred on the top of a rectangular package block or
  the outward face of a KiCad component. The pad spans the shared footprint.
  Contact resistance applies at each pad interface or the direct sink contact.
  Collision checks reserve the full fin envelope, including gaps. The air
  domain can grow to leave 1 mm around new hardware unless the model has a
  fan or vent. Check the actual clearances and air domain for your study.
- 2D results run hotter than 3D, since heat cannot spread into the page.
- SolidWorks, Parasolid, CATIA and Inventor files cannot be read: export STEP.

Before using a number for a design decision, compare one package you know with
this tool.

## Development

```powershell
$py = "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe"
& $py -m pytest
```
