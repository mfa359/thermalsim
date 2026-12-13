"""Electronics thermal simulation.

Place boards, packages, heatsinks, and fans in a cabinet, mesh them on a
cartesian grid, and solve steady or transient temperatures. The thermal model
is 3D anisotropic conduction with compact package networks, fan operating
points, and correlation-based convection and radiation.
"""

from thermalsim.airflow import FanCurve
from thermalsim.materials import Material, default_library
from thermalsim.objects import Block, Component, CopperLayer, Fan, FinBank, Heatsink, PCB
from thermalsim.project import Project

__version__ = "0.1.0"

MM = 1e-3

__all__ = [
    "MM",
    "Block",
    "Component",
    "CopperLayer",
    "Fan",
    "FanCurve",
    "FinBank",
    "Heatsink",
    "Material",
    "PCB",
    "Project",
    "default_library",
]
