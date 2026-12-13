import math

import pytest

from thermalsim.airprops import air_at
from thermalsim.correlations import (
    fin_efficiency,
    h_natural,
    heatsink_conductance,
    nusselt_channel,
    nusselt_elenbaas,
    nusselt_forced_plate,
    nusselt_horizontal,
    nusselt_vertical,
)
from thermalsim.materials import pcb_conductivity


def test_churchill_chu_reference_point():
    # Ra = 1e8, Pr = 0.707. Evaluated from the textbook expression.
    assert nusselt_vertical(1.0e8, 0.707) == pytest.approx(61.06, abs=0.05)


def test_horizontal_and_forced_plate_nusselt():
    assert nusselt_horizontal(1.0e6, "up") == pytest.approx(0.54 * 1.0e6**0.25)
    assert nusselt_horizontal(1.0e8, "up") == pytest.approx(0.15 * 1.0e8 ** (1.0 / 3.0))
    assert nusselt_horizontal(1.0e6, "down") == pytest.approx(0.27 * 1.0e6**0.25)
    re = 1.0e5
    pr = 0.7
    assert nusselt_forced_plate(re, pr) == pytest.approx(0.664 * math.sqrt(re) * pr ** (1.0 / 3.0))


def test_channel_and_elenbaas_limits():
    assert nusselt_channel(0.0, 0.7, 0.01) == pytest.approx(7.54)
    assert nusselt_channel(20000.0, 0.7, 0.01) == pytest.approx(0.023 * 20000.0**0.8 * 0.7**0.4)
    el = 1.0e-8
    assert nusselt_elenbaas(el) == pytest.approx(el / 24.0, rel=1e-3)
    large = 1.0e8
    assert nusselt_elenbaas(large) == pytest.approx(large**0.25 / math.sqrt(2.873), rel=1e-3)


def test_fin_efficiency_matches_tanh_definition():
    h, k, thickness, height = 100.0, 200.0, 0.001, 0.02
    m = math.sqrt(2.0 * h / (k * thickness))
    length = height + thickness / 2.0
    expected = math.tanh(m * length) / (m * length)
    eta = fin_efficiency(h, k, thickness, height)
    assert eta == pytest.approx(expected)
    conductance, reported = heatsink_conductance(h, k, 8, thickness, height, 0.03, 0.03)
    assert reported == pytest.approx(expected)
    a_fins = 8 * 2.0 * height * 0.03
    a_base = 0.03 * 0.03 - 8 * thickness * 0.03
    assert conductance == pytest.approx(h * (expected * a_fins + a_base))


def test_vertical_plate_coefficient_is_in_the_electronics_range():
    # 100 mm plate, 20 K above 300 K air: a few W/m^2K, not tens.
    h = h_natural("vertical", 0.1, 320.0, 300.0, 101325.0)
    assert 3.0 < h < 8.0


def test_air_density_is_ideal_gas_and_pressure_scales_it():
    room = air_at(300.0, 101325.0)
    assert room.rho == pytest.approx(101325.0 / (287.058 * 300.0))
    assert air_at(300.0, 202650.0).rho == pytest.approx(2.0 * room.rho)


def test_pcb_stackup_limits():
    bare = pcb_conductivity(0.0016, (0.8, 0.8, 0.3), 385.0, ())
    assert bare == pytest.approx((0.8, 0.8, 0.3))
    k = pcb_conductivity(0.0016, 0.3, 400.0, ((1.0, 35e-6),))
    t_diel = 0.0016 - 35e-6
    k_ip = (0.3 * t_diel + 400.0 * 35e-6) / 0.0016
    k_tp = 0.0016 / (t_diel / 0.3 + 35e-6 / 400.0)
    assert k == pytest.approx((k_ip, k_ip, k_tp))
