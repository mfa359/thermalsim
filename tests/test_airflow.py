import math

import pytest

from thermalsim.airflow import FanCurve


def test_quadratic_fan_matches_a_known_intersection():
    p0 = 50.0
    qmax = 0.02
    system_k = p0 / qmax**2
    curve = FanCurve(p0=p0, qmax=qmax)
    flow, pressure = curve.operating_point(system_k)
    assert flow == pytest.approx(qmax / math.sqrt(2.0))
    assert pressure == pytest.approx(p0 / 2.0)
    assert pressure == pytest.approx(system_k * flow**2)


def test_free_delivery_and_table_curve():
    curve = FanCurve(p0=40.0, qmax=0.01)
    flow, pressure = curve.operating_point(0.0)
    assert flow == pytest.approx(0.01)
    assert pressure == pytest.approx(0.0)

    table = FanCurve(table=((0.0, 50.0), (0.02, 0.0)))
    flow, pressure = table.operating_point(50.0 / 0.02**2)
    # Two table points give a straight line, dP = 50 - 2500 Q, so the crossing
    # with k Q^2 is the positive root of 125000 Q^2 + 2500 Q - 50 = 0.
    assert flow == pytest.approx(0.01 * (math.sqrt(5.0) - 1.0), rel=1e-3)
    assert pressure == pytest.approx(50.0 - 2500.0 * flow)
    assert pressure == pytest.approx(table.pressure(flow))
