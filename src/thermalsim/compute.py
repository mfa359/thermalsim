"""Numba kernels and the control of how much of the computer is used.

set_resources(percent) chooses the share of logical processors. Linear solves
run multi-threaded. After an explicit call, independent cases (JEDEC metrics)
also run in separate processes. A script that uses this needs the usual
`if __name__ == "__main__":` guard on Windows.
"""

from __future__ import annotations

import atexit
import os
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool

import numba
import numpy as np
from numba import njit, prange

TOTAL = os.cpu_count() or 1
_state = {"percent": 100, "explicit": False, "pool": None, "shape": None}


def set_resources(percent: float) -> tuple[int, int]:
    """Use about this percentage of the processors. Returns (threads, parallel cases)."""
    if not 1 <= percent <= 100:
        raise ValueError("Resource share must be between 1 and 100 percent")
    _state.update(percent=percent, explicit=True)
    apply()
    return threads(), workers()


def apply() -> None:
    """Numba's thread count is per calling thread, so solves set it where they run."""
    if _state["explicit"]:
        numba.set_num_threads(min(threads(), numba.config.NUMBA_NUM_THREADS))


def threads() -> int:
    return max(1, round(TOTAL * _state["percent"] / 100))


def workers() -> int:
    """Cases run side by side. More than a few only contend for memory bandwidth."""
    return max(1, min(6, threads() // 2)) if _state["explicit"] else 1


def _start_worker(count: int) -> None:
    numba.set_num_threads(min(count, numba.config.NUMBA_NUM_THREADS))


def close_pool() -> None:
    if _state["pool"] is not None:
        _state["pool"].shutdown(cancel_futures=True)
        _state.update(pool=None, shape=None)


atexit.register(close_pool)


def run_cases(function, arguments: list[tuple]) -> list:
    """function(*args) for each tuple, in parallel when resources allow. Keeps order."""
    count = min(workers(), len(arguments))
    if count <= 1:
        return [function(*args) for args in arguments]
    shape = (workers(), max(1, threads() // workers()))
    if _state["shape"] != shape:
        close_pool()
        _state["pool"] = ProcessPoolExecutor(shape[0], initializer=_start_worker, initargs=(shape[1],))
        _state["shape"] = shape
    try:
        futures = [_state["pool"].submit(function, *args) for args in arguments]
        return [future.result() for future in futures]
    except (BrokenProcessPool, RuntimeError) as error:
        # Workers could not start (for example an unguarded script). Finish one at a time.
        if not isinstance(error, BrokenProcessPool) and "bootstrapping" not in str(error):
            raise
        close_pool()
        return [function(*args) for args in arguments]


# -- multigrid -------------------------------------------------------------------

@njit(parallel=True, fastmath=True, cache=True)
def _matvec(data, indices, indptr, x, out):
    for i in prange(len(indptr) - 1):
        total = 0.0
        for k in range(indptr[i], indptr[i + 1]):
            total += data[k] * x[indices[k]]
        out[i] = total


def matvec(matrix, x: np.ndarray) -> np.ndarray:
    """Multi-threaded CSR matrix times vector."""
    out = np.empty(matrix.shape[0])
    _matvec(matrix.data, matrix.indices, matrix.indptr, np.ascontiguousarray(x, dtype=float).ravel(), out)
    return out


class Multigrid:
    """V-cycle on a pyamg hierarchy using Chebyshev smoothing.

    Chebyshev needs only matrix-vector products, so it uses every thread, unlike
    Gauss-Seidel. Pre- and post-smoothing are identical, keeping CG valid.
    """

    def __init__(self, hierarchy) -> None:
        self.levels = []
        random = np.random.default_rng(1)
        for level in hierarchy.levels[:-1]:
            a, p = level.A.tocsr(), level.P.tocsr()
            inverse = 1.0 / a.diagonal()
            v = random.random(a.shape[0])
            radius = 1.0
            for _ in range(12):  # power iteration for the largest eigenvalue of D^-1 A
                w = inverse * matvec(a, v)
                radius = np.linalg.norm(w) / np.linalg.norm(v)
                v = w / np.linalg.norm(w)
            self.levels.append((a, p, p.T.tocsr(), inverse, 1.1 * radius))
        self.coarse = np.linalg.pinv(hierarchy.levels[-1].A.toarray())

    @staticmethod
    def _smooth(a, inverse, radius, rhs, x):
        low = radius / 8.0
        centre, half = (radius + low) / 2.0, (radius - low) / 2.0
        residual = rhs.copy() if x is None else rhs - matvec(a, x)
        step = inverse * residual / centre
        x = step.copy() if x is None else x + step
        sigma = centre / half
        residual -= matvec(a, step)
        current = 1.0 / (2.0 * sigma - 1.0 / sigma)
        return x + current / sigma * step + 2.0 * current / half * (inverse * residual)

    def cycle(self, rhs: np.ndarray, depth: int = 0) -> np.ndarray:
        rhs = np.asarray(rhs, dtype=float).ravel()
        if depth == len(self.levels):
            return self.coarse @ rhs
        a, p, restrict, inverse, radius = self.levels[depth]
        x = self._smooth(a, inverse, radius, rhs, None)
        x = x + matvec(p, self.cycle(matvec(restrict, rhs - matvec(a, x)), depth + 1))
        return self._smooth(a, inverse, radius, rhs, x)


# -- voxelisation ----------------------------------------------------------------

@njit(cache=True)
def ray_hits(triangles, xs, ys, zc, hits, tiny):
    """Count, per grid column, the surface crossings between successive cell centres."""
    for t in range(triangles.shape[0]):
        ax, ay, az = triangles[t, 0]
        bx, by, bz = triangles[t, 1]
        cx, cy, cz = triangles[t, 2]
        denom = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
        if abs(denom) < tiny:
            continue
        i0 = np.searchsorted(xs, min(ax, bx, cx))
        i1 = np.searchsorted(xs, max(ax, bx, cx))
        j0 = np.searchsorted(ys, min(ay, by, cy))
        j1 = np.searchsorted(ys, max(ay, by, cy))
        for i in range(i0, i1):
            for j in range(j0, j1):
                wa = ((by - cy) * (xs[i] - cx) + (cx - bx) * (ys[j] - cy)) / denom
                wb = ((cy - ay) * (xs[i] - cx) + (ax - cx) * (ys[j] - cy)) / denom
                wc = 1.0 - wa - wb
                if wa >= 0 and wb >= 0 and wc >= 0:
                    hits[i, j, np.searchsorted(zc, wa * az + wb * bz + wc * cz)] += 1
