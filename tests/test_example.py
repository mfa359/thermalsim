import runpy
from pathlib import Path

import pytest

EXAMPLE = Path(__file__).parents[1] / "examples" / "fan_cooled_box.py"


def test_example_transient_converges_to_the_steady_answer():
    build = runpy.run_path(str(EXAMPLE))["build"]
    steady = build().solve(air="enclosure")
    transient = build().solve(air="enclosure", mode="transient", dt=60.0, t_end=3600.0)
    assert steady.converged
    assert transient.converged
    assert steady.balance_w == pytest.approx(0.0, abs=1e-6)
    assert transient.junctions["cpu"] == pytest.approx(steady.junctions["cpu"], abs=0.2)
