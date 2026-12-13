"""Dry-air properties at low pressure.

Viscosity, conductivity, Prandtl number, and specific heat are interpolated
from a 1 atm table. Density follows the ideal gas law, so kinematic viscosity
and thermal diffusivity scale with pressure. That is the dependence buoyancy
and Reynolds number need.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R_AIR = 287.058

# Incropera-range dry air at 1 atm: T (K), k, mu, Pr, cp.
_T = np.array([250.0, 275.0, 300.0, 325.0, 350.0, 375.0, 400.0, 450.0])
_K = np.array([0.0223, 0.0243, 0.0263, 0.0282, 0.0300, 0.0319, 0.0338, 0.0373])
_MU = np.array([1.596e-5, 1.725e-5, 1.846e-5, 1.962e-5, 2.075e-5, 2.181e-5, 2.286e-5, 2.484e-5])
_PR = np.array([0.720, 0.713, 0.707, 0.703, 0.700, 0.695, 0.690, 0.686])
_CP = np.array([1006.0, 1007.0, 1007.0, 1008.0, 1009.0, 1011.0, 1014.0, 1021.0])


@dataclass(frozen=True)
class AirState:
    temperature: float
    pressure: float
    k: float
    mu: float
    pr: float
    cp: float
    rho: float
    nu: float
    alpha: float


def air_at(temperature: float, pressure: float = 101325.0) -> AirState:
    if temperature <= 0:
        raise ValueError("Air temperature must be in kelvin and positive")
    if pressure <= 0:
        raise ValueError("Pressure must be positive")
    t_eval = float(np.clip(temperature, _T[0], _T[-1]))
    k = float(np.interp(t_eval, _T, _K))
    mu = float(np.interp(t_eval, _T, _MU))
    pr = float(np.interp(t_eval, _T, _PR))
    cp = float(np.interp(t_eval, _T, _CP))
    rho = pressure / (R_AIR * temperature)
    return AirState(
        temperature=temperature,
        pressure=pressure,
        k=k,
        mu=mu,
        pr=pr,
        cp=cp,
        rho=rho,
        nu=mu / rho,
        alpha=k / (rho * cp),
    )
