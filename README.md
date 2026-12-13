# thermalsim

Python modules for electronics thermal simulation, using an Icepak-style workflow:
place objects in a cabinet, mesh, solve, and inspect temperatures.

This is a **conduction solver with correlation-based cooling, not a CFD code**.
It does not solve for the air velocity or temperature field. Use it for early
design trade-offs, and check important numbers against measurement or CFD.

## Install

Needs Python 3.11 or newer. In PowerShell, from this folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\python examples\fan_cooled_box.py
```

## Quick start

```python
from thermalsim import MM, PCB, Component, CopperLayer, Project

p = Project((100*MM, 80*MM, 30*MM), ambient_c=25)
board = p.add(PCB("board", (10*MM, 10*MM, 10*MM), (80*MM, 60*MM, 1.6*MM), "fr4",
                  copper=(CopperLayer(0.8, 35e-6), CopperLayer(0.8, 35e-6))))
chip = Component("chip", (0, 0, 0), (10*MM, 10*MM, 1.5*MM), "mold_compound",
                 power=1.0, theta_jc=10.0, theta_jb=15.0)
p.add(chip.place_on(board, 35*MM, 25*MM))
result = p.solve()          # open air, natural convection and radiation
print(result.summary())
p.write_vtk("board.vtk")    # open in ParaView
```

Inputs are SI (metres, watts). `ambient_c` and other `_c` arguments are Celsius.
Temperatures on the result object are **kelvin**; `summary()` prints Celsius.

## What is modelled

| Feature | How |
|---|---|
| Geometry | Axis-aligned boxes on a cartesian mesh snapped to every face |
| Conduction | 3D finite volume, orthotropic, with contact resistance |
| PCB | Homogenized in-plane and through-plane k from the copper stackup |
| Packages | Two-resistor junction model (theta_jc, theta_jb) |
| Heatsinks | Solid base plus a compact plate-fin channel model |
| Fans | One fan curve against one quadratic system loss |
| Air | Fixed ambient, or one well-mixed enclosure temperature |
| Convection | Natural, forced and mixed correlations, or a fixed h |
| Radiation | Linearized, from each surface to the local air or ambient temperature |
| Solve | Steady or transient (backward Euler) |
| Output | Text summary and VTK |

## Limits compared with Ansys Icepak

- No Navier-Stokes solution: no flow field, recirculation, hot spots in the air,
  or turbulence models. Forced convection uses one bulk velocity.
- No surface-to-surface radiation or view factors.
- Boxes only: no cylinders, angled parts or CAD / ECAD import.
- No Joule heating, liquid cold plates, Delphi multi-resistor networks,
  parametric studies or GUI.
- Meshes are limited to 400,000 cells by default and use a direct solver.

## Verification

The tests compare against closed-form conduction, junction-network and energy
balance cases. The convection correlations have not been compared with test data
or with CFD for a complete product.
