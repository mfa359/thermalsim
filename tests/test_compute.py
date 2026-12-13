import numpy as np
import pytest
from scipy.sparse import diags, identity, kron

from thermalsim import compute, jedec, packages


def test_parallel_matvec_and_multigrid_solve():
    pyamg = pytest.importorskip("pyamg")
    from scipy.sparse.linalg import LinearOperator, cg

    line = diags([-1, 2, -1], [-1, 0, 1], (30, 30))
    eye = identity(30)
    a = (kron(kron(line, eye), eye) + kron(kron(eye, line), eye) + kron(kron(eye, eye), line)).tocsr()
    b = np.random.default_rng(0).random(a.shape[0])
    np.testing.assert_allclose(compute.matvec(a, b), a @ b)
    cycle = compute.Multigrid(pyamg.smoothed_aggregation_solver(a)).cycle
    x, info = cg(a, b, rtol=1e-10, maxiter=60, M=LinearOperator(a.shape, matvec=cycle))
    assert info == 0
    assert np.linalg.norm(b - a @ x) < 1e-8 * np.linalg.norm(b)


def test_resource_share():
    threads, cases = compute.set_resources(50)
    assert threads == max(1, round(compute.TOTAL / 2)) and 1 <= cases <= 6
    with pytest.raises(ValueError):
        compute.set_resources(0)


def test_parallel_cases_match_serial():
    package = packages.wire_bond_bga()
    compute.set_resources(100)
    try:
        parallel = jedec.characterise(package, velocities=(0.0,), cell=1.0)
    finally:
        compute._state["explicit"] = False
    serial = jedec.characterise(package, velocities=(0.0,), cell=1.0)
    compute.close_pool()
    assert parallel == pytest.approx(serial, rel=1e-6)
