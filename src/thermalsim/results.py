"""Temperatures, heat balance, and a text report."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ObjectTemperature:
    name: str
    minimum: float
    maximum: float
    mean: float
    power: float


@dataclass
class SolveResult:
    """Steady result, or the last step of a transient run.

    Temperatures on this object are kelvin. The text report converts to Celsius.
    Fluid cells in `temperature` are NaN. Junctions are not cells; they are in
    `junctions`.
    """

    temperature: np.ndarray
    ambient: float
    air_temperature: float | None
    junctions: dict[str, float]
    objects: dict[str, ObjectTemperature]
    converged: bool
    iterations: int
    balance_w: float
    power_w: float
    heat_to_fixed_w: float
    enthalpy_w: float
    volume_flow_m3s: float
    fan_flow_m3s: float | None = None
    fan_pressure_pa: float | None = None
    times: np.ndarray | None = None
    object_mean_history: dict[str, np.ndarray] | None = None
    junction_history: dict[str, np.ndarray] | None = None
    air_history: np.ndarray | None = None

    def temperature_c(self) -> np.ndarray:
        return self.temperature - 273.15

    def summary(self) -> str:
        lines = [
            f"Converged: {'yes' if self.converged else 'no'} in {self.iterations} iterations",
            f"Power: {self.power_w:.6g} W",
            f"Heat to fixed boundaries: {self.heat_to_fixed_w:.6g} W",
            f"Enthalpy rise of the airstream: {self.enthalpy_w:.6g} W",
            f"Energy balance residual: {self.balance_w:.3g} W",
            f"Ambient: {_c(self.ambient):.2f} C",
        ]
        if self.air_temperature is not None:
            lines.append(f"Enclosure air: {_c(self.air_temperature):.2f} C")
        if self.fan_flow_m3s is not None:
            lines.append(
                f"Fan operating point: {self.fan_flow_m3s:.6g} m^3/s, {self.fan_pressure_pa:.4g} Pa"
            )
        elif self.volume_flow_m3s > 0:
            lines.append(f"Volume flow: {self.volume_flow_m3s:.6g} m^3/s")
        lines.append("")
        lines.append(f"{'Object':<16} {'Power W':>10} {'Tmin C':>10} {'Tmean C':>10} {'Tmax C':>10}")
        for item in self.objects.values():
            lines.append(
                f"{item.name:<16} {item.power:10.4g} {_c(item.minimum):10.2f} "
                f"{_c(item.mean):10.2f} {_c(item.maximum):10.2f}"
            )
        if self.junctions:
            lines.append("")
            lines.append(f"{'Junction':<16} {'T C':>10}")
            for name, value in self.junctions.items():
                lines.append(f"{name:<16} {_c(value):10.2f}")
        return "\n".join(lines)


def _c(kelvin: float) -> float:
    return kelvin - 273.15
