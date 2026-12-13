"""Convection correlations used on solid/fluid faces.

Natural convection uses Churchill and Chu for vertical plates and the standard
Ra^1/4 / Ra^1/3 horizontal-plate correlations. Heatsink channels use the
Elenbaas / Bar-Cohen vertical-channel correlation and a laminar duct Nusselt
number with a Dittus-Boelter turbulent branch. These are average coefficients,
not a Navier-Stokes solution.
"""

from __future__ import annotations

import math

import numpy as np

from thermalsim.airprops import air_at

G = 9.80665
SIGMA = 5.670374419e-8


def nusselt_vertical(ra: float, pr: float) -> float:
    """Churchill-Chu average Nusselt number for a vertical plate."""
    ra = max(ra, 0.0)
    if pr <= 0:
        raise ValueError("Prandtl number must be positive")
    denominator = (1.0 + (0.492 / pr) ** (9.0 / 16.0)) ** (8.0 / 27.0)
    return (0.825 + 0.387 * ra ** (1.0 / 6.0) / denominator) ** 2


def nusselt_horizontal(ra: float, hot_side: str) -> float:
    """Average Nusselt number for a hot plate facing up or down.

    hot_side 'up' is the stronger side (buoyant plumes leave the surface).
    'down' is the stably stratified side.
    """
    ra = max(ra, 0.0)
    if hot_side == "up":
        if ra < 1.0e7:
            return 0.54 * ra**0.25
        return 0.15 * ra ** (1.0 / 3.0)
    if hot_side == "down":
        return 0.27 * ra**0.25
    raise ValueError("hot_side must be 'up' or 'down'")


def nusselt_forced_plate(re: float, pr: float) -> float:
    """Average flat-plate Nusselt number. Laminar below Re = 5e5, mixed after that."""
    if re <= 0 or pr <= 0:
        return 0.0
    pr_term = pr ** (1.0 / 3.0)
    if re < 5.0e5:
        return 0.664 * math.sqrt(re) * pr_term
    return (0.037 * re**0.8 - 871.0) * pr_term


def nusselt_channel(re_dh: float, pr: float, dh_over_l: float) -> float:
    """Duct Nusselt number based on hydraulic diameter.

    Laminar flow uses Nu = 7.54 with a thermal-entry correction of the same
    shape as the circular-tube correlation. Above Re = 10_000 the correlation
    is Dittus-Boelter heating (0.023 Re^0.8 Pr^0.4). The gap between 2_300 and
    10_000 is a linear blend.
    """
    if pr <= 0:
        raise ValueError("Prandtl number must be positive")
    re_dh = max(re_dh, 0.0)
    x = max(dh_over_l, 0.0) * re_dh * pr
    nu_lam = 7.54 + (0.0668 * x) / (1.0 + 0.04 * x ** (2.0 / 3.0))
    if re_dh <= 2300.0:
        return nu_lam
    nu_turb = 0.023 * re_dh**0.8 * pr**0.4
    if re_dh >= 10000.0:
        return nu_turb
    weight = (re_dh - 2300.0) / (10000.0 - 2300.0)
    return (1.0 - weight) * nu_lam + weight * nu_turb


def nusselt_elenbaas(elenbaas: float) -> float:
    """Bar-Cohen and Rohsenow form of the Elenbaas vertical-channel Nusselt number.

    Nu is based on the channel spacing. As El -> 0, Nu -> El/24 (fully developed).
    As El -> infinity, Nu approaches the isolated-plate limit.
    """
    el = max(elenbaas, 1.0e-12)
    return (576.0 / el**2 + 2.873 / math.sqrt(el)) ** -0.5


def fin_efficiency(h: float, k: float, thickness: float, height: float) -> float:
    """Straight-fin efficiency with the adiabatic-tip length correction."""
    if h <= 0 or height <= 0:
        return 1.0
    if k <= 0 or thickness <= 0:
        raise ValueError("Fin conductivity and thickness must be positive")
    m = math.sqrt(2.0 * h / (k * thickness))
    length = height + thickness / 2.0
    x = m * length
    if x < 1.0e-4:
        return 1.0
    return math.tanh(x) / x


def rayleigh(delta_t: float, length: float, t_film: float, pressure: float) -> float:
    if length <= 0 or t_film <= 0:
        return 0.0
    props = air_at(t_film, pressure)
    beta = 1.0 / t_film
    return G * beta * abs(delta_t) * length**3 / (props.nu * props.alpha)


def _film(t_surf: float, t_fluid: float) -> float:
    return 0.5 * (t_surf + t_fluid)


def h_natural(family: str, length: float, t_surf: float, t_fluid: float, pressure: float) -> float:
    """family is the geometric face: 'vertical', 'up', or 'down'."""
    length = max(length, 1.0e-5)
    delta = t_surf - t_fluid
    film = _film(t_surf, t_fluid)
    ra = rayleigh(delta, length, film, pressure)
    props = air_at(film, pressure)
    if family == "vertical":
        nu = nusselt_vertical(ra, props.pr)
    else:
        hot_side = family
        if delta < 0:
            hot_side = "down" if family == "up" else "up"
        nu = nusselt_horizontal(ra, hot_side)
    return nu * props.k / length


def h_forced_plate(length: float, velocity: float, t_surf: float, t_fluid: float, pressure: float) -> float:
    if velocity <= 0:
        return 0.0
    length = max(length, 1.0e-5)
    props = air_at(_film(t_surf, t_fluid), pressure)
    re = velocity * length / props.nu
    return nusselt_forced_plate(re, props.pr) * props.k / length


def h_mixed(
    family: str,
    t_surf: float,
    t_fluid: float,
    length_natural: float,
    length_flow: float,
    velocity: float,
    pressure: float,
) -> float:
    natural = h_natural(family, length_natural, t_surf, t_fluid, pressure)
    forced = h_forced_plate(length_flow, velocity, t_surf, t_fluid, pressure)
    if forced <= 0:
        return natural
    return (natural**3 + forced**3) ** (1.0 / 3.0)


def h_fin_channel(
    gap: float,
    height: float,
    depth: float,
    t_base: float,
    t_fluid: float,
    velocity: float,
    pressure: float,
) -> float:
    """Heat transfer coefficient inside a vertical fin channel, based on gap area.

    Natural convection uses Elenbaas with the fin height as the chimney length.
    Forced flow is used only when the channel Reynolds number exceeds 100, so a
    near-zero fan flow does not pick up the fully developed Nu = 7.54 floor.
    """
    gap = max(gap, 1.0e-5)
    height = max(height, 1.0e-5)
    film = _film(t_base, t_fluid)
    props = air_at(film, pressure)
    el = rayleigh(t_base - t_fluid, gap, film, pressure) * gap / height
    # rayleigh() already has L^3. Elenbaas is g*beta*dT*s^4 / (nu*alpha*H) = Ra(s) * s / H.
    h_nat = nusselt_elenbaas(el) * props.k / gap
    if velocity <= 0 or depth <= 0:
        return h_nat
    dh = 2.0 * gap * height / (gap + height)
    re = velocity * dh / props.nu
    if re < 100.0:
        return h_nat
    nu = nusselt_channel(re, props.pr, dh / max(depth, 1.0e-5))
    h_for = nu * props.k / dh
    return (h_nat**3 + h_for**3) ** (1.0 / 3.0)


def radiation_coefficient(emissivity: float, t_surf: float, t_ref: float) -> float:
    """Linearized h such that q = h (T_surf - T_ref) matches eps*sigma*(T^4 - Tref^4)."""
    # Works on single values and on arrays of faces.
    return np.maximum(emissivity, 0.0) * SIGMA * (t_surf**2 + t_ref**2) * (t_surf + t_ref)


def heatsink_conductance(
    h: float,
    k_fin: float,
    n_fins: int,
    thickness: float,
    height: float,
    depth: float,
    width: float,
) -> tuple[float, float]:
    """Return (conductance W/K, fin efficiency) from base temperature to channel air.

    Fin sides use the efficiency. The exposed base between fins is unfinned.
    The adiabatic-tip correction inside the efficiency accounts for the fin tip,
    so tip area is not added again.
    """
    if n_fins < 1:
        raise ValueError("n_fins must be positive")
    eta = fin_efficiency(h, k_fin, thickness, height)
    a_fins = n_fins * 2.0 * height * depth
    a_base = max(0.0, width * depth - n_fins * thickness * depth)
    return h * (eta * a_fins + a_base), eta
