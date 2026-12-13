# ThermalSim

Thermal simulation for chip packages and small boards, with a desktop app and a
Python library.

## Start

1. Once: right-click `setup.ps1` and choose **Run with PowerShell** (needs Python 3.12).
2. Every time: double-click **Start ThermalSim.bat**.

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
- KiCad boards get one average copper coverage per layer, a rectangular outline,
  vias counted only under parts, and 1 mm tall parts.
- Material values are typical handbook figures, not Ansys Granta data.
- theta-JC assumes a perfect cold surface.
- Curved CAD surfaces become stair steps on the grid.
- 2D results run hotter than 3D, since heat cannot spread into the page.
- SolidWorks, Parasolid, CATIA and Inventor files cannot be read: export STEP.

Before using a number for a design decision, compare one package you know with
this tool.

## Development

```powershell
$py = "$env:LOCALAPPDATA\thermalsim\venv\Scripts\python.exe"
& $py -m pytest
```
