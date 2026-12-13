"""Fan curve and system impedance.

The system is a single quadratic restriction, dP = k Q^2. That is the
compact cabinet model: one fan, one loss coefficient, one operating point.
It is not a multi-branch flow network.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class FanCurve:
    """Fan performance.

    Quadratic form: dP = p0 * (1 - (Q/qmax)^2), with p0 in Pa and qmax in m^3/s.
    A table is a sequence of (Q, dP) points and replaces the quadratic.
    """

    p0: float = 0.0
    qmax: float = 0.0
    table: tuple[tuple[float, float], ...] | None = None

    def __post_init__(self) -> None:
        if self.table is not None:
            if len(self.table) < 2:
                raise ValueError("A fan table needs at least two (Q, dP) points")
            flows = [point[0] for point in self.table]
            if flows != sorted(flows) or len(set(flows)) != len(flows):
                raise ValueError("Fan table flow rates must be strictly increasing")
            if any(q < 0 or dp < 0 for q, dp in self.table):
                raise ValueError("Fan table values must be non-negative")
            return
        if self.p0 <= 0 or self.qmax <= 0:
            raise ValueError("Fan p0 and qmax must be positive")

    def pressure(self, flow: float) -> float:
        if flow < 0:
            raise ValueError("Flow must be non-negative")
        if self.table is None:
            if flow >= self.qmax:
                return 0.0
            return self.p0 * (1.0 - (flow / self.qmax) ** 2)
        points = self.table
        if flow <= points[0][0]:
            return points[0][1]
        if flow >= points[-1][0]:
            return points[-1][1]
        for (q0, p_left), (q1, p_right) in zip(points, points[1:]):
            if q0 <= flow <= q1:
                weight = (flow - q0) / (q1 - q0)
                return p_left + weight * (p_right - p_left)
        return points[-1][1]

    def operating_point(self, system_k: float) -> tuple[float, float]:
        """Return (Q m^3/s, dP Pa) where the fan curve meets dP = system_k * Q^2."""
        if system_k < 0:
            raise ValueError("system_k must be non-negative")
        if self.table is None:
            return _quadratic_operating_point(self.p0, self.qmax, system_k)
        return _table_operating_point(self, system_k)


def _quadratic_operating_point(p0: float, qmax: float, system_k: float) -> tuple[float, float]:
    if system_k == 0:
        return qmax, 0.0
    flow = math.sqrt(p0 / (system_k + p0 / qmax**2))
    flow = min(flow, qmax)
    pressure = p0 * (1.0 - (flow / qmax) ** 2)
    return flow, pressure


def _table_operating_point(curve: FanCurve, system_k: float) -> tuple[float, float]:
    assert curve.table is not None
    if system_k == 0:
        q_free = curve.table[-1][0]
        return q_free, curve.pressure(q_free)

    def gap(flow: float) -> float:
        return curve.pressure(flow) - system_k * flow**2

    q_hi = curve.table[-1][0]
    if gap(0.0) <= 0:
        return 0.0, curve.pressure(0.0)
    if gap(q_hi) >= 0:
        return q_hi, curve.pressure(q_hi)
    q_lo = 0.0
    for _ in range(60):
        mid = 0.5 * (q_lo + q_hi)
        if gap(mid) > 0:
            q_lo = mid
        else:
            q_hi = mid
    flow = 0.5 * (q_lo + q_hi)
    return flow, curve.pressure(flow)
