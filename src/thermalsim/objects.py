"""Icepak-style model objects.

A project is a cabinet (the domain) filled with solid blocks: walls, boards,
packages, thermal interface material, and heatsink bases. Fans are not meshed.
They set the airflow used by the convection model.
"""

from __future__ import annotations

from dataclasses import dataclass

from thermalsim.airflow import FanCurve
from thermalsim.copper_map import CopperMap


def _positive_size(name: str, size: tuple[float, float, float]) -> None:
    if any(value <= 0 for value in size):
        raise ValueError(f"{name}: size must be positive")


@dataclass
class CopperLayer:
    coverage: float
    thickness: float

    def validate(self) -> None:
        if not 0 <= self.coverage <= 1:
            raise ValueError("Copper coverage must be between 0 and 1")
        if self.thickness <= 0:
            raise ValueError("Copper foil thickness must be positive")


@dataclass
class FinBank:
    """Plate fins standing on the +z face of a heatsink base.

    spacing_axis is the axis along which fins are repeated ('x' or 'y').
    Air between the fins flows along the other horizontal axis. flow_fraction
    is the share of the system volume flow that is assumed to pass through
    those channels. Use 1 when the heatsink is ducted, and a lower value when
    cabinet air can bypass it.
    """

    n_fins: int
    thickness: float
    height: float
    spacing_axis: str = "x"
    flow_fraction: float = 1.0

    def validate(self, base_size: tuple[float, float, float]) -> None:
        if self.n_fins < 2:
            raise ValueError("A fin bank needs at least 2 fins")
        if self.thickness <= 0 or self.height <= 0:
            raise ValueError("Fin thickness and height must be positive")
        if self.spacing_axis not in ("x", "y"):
            raise ValueError("spacing_axis must be 'x' or 'y'")
        if not 0 < self.flow_fraction <= 1:
            raise ValueError("flow_fraction must be in (0, 1]")
        width = base_size[0] if self.spacing_axis == "x" else base_size[1]
        if self.n_fins * self.thickness >= width:
            raise ValueError("Fins do not fit on the heatsink base")

    def gap(self, base_size: tuple[float, float, float]) -> float:
        width = base_size[0] if self.spacing_axis == "x" else base_size[1]
        return (width - self.n_fins * self.thickness) / (self.n_fins - 1)


@dataclass
class Solid:
    name: str
    origin: tuple[float, float, float]
    size: tuple[float, float, float]
    material: str
    priority: int = 10
    power: float = 0.0
    contact_resistance: float = 0.0
    # Overall size used for convection correlations when this is one layer of an assembly.
    convection_size: tuple[float, float, float] | None = None

    def validate(self) -> None:
        _positive_size(self.name, self.size)
        if not self.name:
            raise ValueError("Object name must not be empty")
        if not self.material:
            raise ValueError(f"{self.name}: material name must not be empty")
        if self.power < 0:
            raise ValueError(f"{self.name}: power must be >= 0")
        if self.contact_resistance < 0:
            raise ValueError(f"{self.name}: contact resistance must be >= 0")

    def place_on(
        self,
        other: Solid,
        x: float | None = None,
        y: float | None = None,
        *,
        gap: float = 0.0,
        center: bool = False,
    ) -> Solid:
        """Sit this object on the +z face of another object."""
        z = other.origin[2] + other.size[2] + gap
        if center:
            x = other.origin[0] + 0.5 * (other.size[0] - self.size[0])
            y = other.origin[1] + 0.5 * (other.size[1] - self.size[1])
        else:
            if x is None:
                x = self.origin[0]
            if y is None:
                y = self.origin[1]
        self.origin = (x, y, z)
        return self


@dataclass
class Block(Solid):
    """A rectangular solid. Use it for walls, TIM pads, lids, and spreaders."""


@dataclass
class Opening(Solid):
    """A vent or cut-out: removes whatever solid it overlaps and leaves air.

    For the airflow solver, fluid touching the cabinet boundary inside an
    opening exchanges air with the room. loss_coefficient is the grille loss,
    dP = K * rho * V^2 / 2.
    """

    material: str = "air_solid"
    priority: int = 1000
    loss_coefficient: float = 0.0


@dataclass
class PCB(Solid):
    """A board homogenized into orthotropic conductivity from its copper stackup.

    material is the dielectric (default library name 'fr4'). copper layers are
    foils inside the board thickness; they are not meshed on their own.
    An optional copper map supplies local fill instead of the layer averages.
    """

    copper: tuple[CopperLayer, ...] = ()
    priority: int = 20
    copper_map: CopperMap | None = None

    def validate(self) -> None:
        super().validate()
        for layer in self.copper:
            layer.validate()
        foil = sum(layer.thickness for layer in self.copper)
        if foil > self.size[2]:
            raise ValueError(f"{self.name}: copper foils are thicker than the board")
        if self.copper_map is not None:
            self.copper_map.validate(self.size, self.copper)


@dataclass
class Component(Solid):
    """A package.

    With theta_jc and theta_jb in K/W, power enters a junction node. theta_jc
    ties it to the package body cells and theta_jb ties it to the board cells
    under the footprint (JEDEC two-resistor compact model). Without either
    theta, power is spread through the body volume.

    Set include_body False for a pure network part that has no meshed mold.
    theta_jc then cannot be used, because there is no case to tie it to.
    """

    priority: int = 40
    theta_jc: float | None = None
    theta_jb: float | None = None
    board: str | None = None
    include_body: bool = True

    def validate(self) -> None:
        super().validate()
        for label, theta in (("theta_jc", self.theta_jc), ("theta_jb", self.theta_jb)):
            if theta is not None and theta <= 0:
                raise ValueError(f"{self.name}: {label} must be positive")
        if self.theta_jc is not None and not self.include_body:
            raise ValueError(f"{self.name}: theta_jc needs a meshed package body")
        if (self.theta_jc is not None or self.theta_jb is not None) and self.power < 0:
            raise ValueError(f"{self.name}: power must be >= 0")

    def place_on(
        self,
        other: Solid,
        x: float | None = None,
        y: float | None = None,
        *,
        gap: float = 0.0,
        center: bool = False,
    ) -> Component:
        super().place_on(other, x, y, gap=gap, center=center)
        if isinstance(other, PCB):
            self.board = other.name
        return self


@dataclass
class Heatsink(Solid):
    """An extruded base. Fins are a compact channel model on the +z face, not meshed plates."""

    priority: int = 50
    fins: FinBank | None = None

    def validate(self) -> None:
        super().validate()
        if self.fins is not None:
            self.fins.validate(self.size)


@dataclass
class Fan:
    """A fan or blower described by its curve and a single system loss.

    axis is the bulk flow direction: '+x', '-x', '+y', '-y', '+z', or '-z'.
    system_k is the cabinet impedance in Pa / (m^3/s)^2, from dP = system_k * Q^2.
    system_k = 0 is free delivery.
    """

    name: str
    curve: FanCurve
    axis: str = "+x"
    system_k: float = 0.0
    origin: tuple[float, float, float] = (0.0, 0.0, 0.0)
    size: tuple[float, float, float] = (0.04, 0.04, 0.02)

    def validate(self) -> None:
        if not self.name:
            raise ValueError("Fan name must not be empty")
        if self.axis not in ("+x", "-x", "+y", "-y", "+z", "-z"):
            raise ValueError(f"{self.name}: axis must be +x, -x, +y, -y, +z, or -z")
        if self.system_k < 0:
            raise ValueError(f"{self.name}: system_k must be >= 0")
        _positive_size(self.name, self.size)

    def operating_point(self) -> tuple[float, float]:
        return self.curve.operating_point(self.system_k)
