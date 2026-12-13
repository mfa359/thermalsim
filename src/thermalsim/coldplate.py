"""Compact liquid cold plate.

The plate is an ordinary solid. Its cells exchange heat with coolant through
parallel rectangular channels, without meshing the channels. For a plate at a
uniform temperature the heat removed is

    Q = mdot * cp * (1 - exp(-h A / (mdot cp))) * (T_plate - T_inlet)

so the coolant appears to the solver as a fixed conductance to the inlet
temperature. Coolant properties are constants at about 40 C.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from thermalsim.correlations import nusselt_channel
from thermalsim.objects import Solid

# name: (rho kg/m^3, cp J/kgK, k W/mK, mu Pa s)
COOLANTS = {
    "water": (992.0, 4179.0, 0.631, 6.5e-4),
    "egw50": (1064.0, 3340.0, 0.40, 2.2e-3),
    "pgw50": (1030.0, 3590.0, 0.37, 3.6e-3),
}


@dataclass
class ColdPlate(Solid):
    """A block with coolant flowing inside it.

    flow_lpm is the total flow in litres per minute, split over n_channels.
    Channel length defaults to the longer in-plane side of the plate.
    """

    priority: int = 50
    coolant: str = "water"
    flow_lpm: float = 1.0
    inlet_c: float = 25.0
    n_channels: int = 4
    channel_width: float = 3e-3
    channel_height: float = 2e-3
    channel_length: float | None = None

    def validate(self) -> None:
        super().validate()
        if self.coolant not in COOLANTS:
            raise ValueError(f"{self.name}: coolant must be one of {sorted(COOLANTS)}")
        if self.flow_lpm <= 0 or self.n_channels < 1:
            raise ValueError(f"{self.name}: flow and channel count must be positive")
        if self.channel_width <= 0 or self.channel_height <= 0:
            raise ValueError(f"{self.name}: channel dimensions must be positive")

    def performance(self) -> dict[str, float]:
        """h (W/m^2K), conductance (W/K), mdot (kg/s), velocity, Re, pressure_drop (Pa)."""
        rho, cp, k, mu = COOLANTS[self.coolant]
        length = self.channel_length or max(self.size[0], self.size[1])
        flow = self.flow_lpm / 60000.0
        area = self.channel_width * self.channel_height
        velocity = flow / (self.n_channels * area)
        dh = 2.0 * area / (self.channel_width + self.channel_height)
        re = rho * velocity * dh / mu
        h = nusselt_channel(re, mu * cp / k, dh / length) * k / dh
        wetted = self.n_channels * 2.0 * (self.channel_width + self.channel_height) * length
        mdot = rho * flow
        conductance = mdot * cp * (1.0 - math.exp(-h * wetted / (mdot * cp)))
        # Darcy friction: laminar 64/Re, turbulent Blasius. Channel only, no manifolds.
        friction = 64.0 / re if re <= 2300.0 else 0.316 * re**-0.25
        drop = friction * length / dh * 0.5 * rho * velocity**2
        return {
            "h": h,
            "conductance": conductance,
            "mdot": mdot,
            "cp": cp,
            "velocity": velocity,
            "reynolds": re,
            "pressure_drop": drop,
        }
