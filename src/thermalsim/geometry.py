"""Arbitrary solids for the cartesian mesh, described by a closed triangle surface.

A cell belongs to the solid when its centre is inside the surface (ray parity),
so curved and angled faces become stair steps at the cell size. The stair steps
overstate wetted area by up to about 40 % on slanted or curved surfaces.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from thermalsim.compute import ray_hits
from thermalsim.objects import Solid


def open_edge_count(triangles: np.ndarray) -> int:
    """Edges not shared by an even number of triangles; 0 for a closed surface."""
    span = float(np.ptp(triangles.reshape(-1, 3), axis=0).max()) or 1.0
    keys = np.round(triangles.reshape(-1, 3) / (span * 1e-7)).astype(np.int64)
    _, ids = np.unique(keys, axis=0, return_inverse=True)
    ids = ids.reshape(-1, 3)
    edges = np.sort(np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]), axis=1)
    edges = edges[edges[:, 0] != edges[:, 1]]
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return int(np.sum(counts % 2 == 1))


def points_inside(triangles: np.ndarray, xc: np.ndarray, yc: np.ndarray, zc: np.ndarray) -> np.ndarray:
    """Boolean (len(xc), len(yc), len(zc)): which grid points are inside the surface."""
    span = float(np.ptp(triangles.reshape(-1, 3), axis=0).max()) or 1.0
    # Tiny offsets keep rays from running exactly along triangle edges.
    xs = xc + 1.31e-7 * span
    ys = yc + 2.17e-7 * span
    hits = np.zeros((len(xc), len(yc), len(zc) + 1), dtype=np.int32)
    ray_hits(np.ascontiguousarray(triangles, dtype=float), np.ascontiguousarray(xs, dtype=float),
             np.ascontiguousarray(ys, dtype=float), np.ascontiguousarray(zc, dtype=float), hits,
             1e-14 * span * span)
    above = np.cumsum(hits[:, :, ::-1], axis=2)[:, :, ::-1][:, :, 1:]
    return above % 2 == 1


@dataclass(eq=False)
class MeshSolid(Solid):
    """A solid of any shape. Build it with from_triangles or thermalsim.cad.

    Coordinates are metres. Changing `origin` (or place_on) moves the shape.
    """

    priority: int = 30
    triangles: np.ndarray | None = None
    grid_planes: tuple = ()  # interior CAD planes by axis, relative to origin, metres

    def __post_init__(self) -> None:
        self.triangles = np.asarray(self.triangles, dtype=float).reshape(-1, 3, 3)

    @classmethod
    def from_triangles(cls, name: str, triangles, material: str, **options) -> MeshSolid:
        triangles = np.asarray(triangles, dtype=float).reshape(-1, 3, 3)
        if len(triangles) == 0:
            raise ValueError(f"{name}: the shape has no triangles")
        gaps = open_edge_count(triangles)
        if gaps:
            warnings.warn(f"{name}: surface is not closed ({gaps} open edges); cells may be misfilled")
        low = triangles.reshape(-1, 3).min(axis=0)
        high = triangles.reshape(-1, 3).max(axis=0)
        return cls(
            name,
            tuple(float(v) for v in low),
            tuple(float(v) for v in high - low),
            material,
            triangles=triangles,
            **options,
        )

    def placed_triangles(self) -> np.ndarray:
        return self.triangles + (np.array(self.origin) - self.triangles.reshape(-1, 3).min(axis=0))

    def contains(self, centers) -> np.ndarray:
        return points_inside(self.placed_triangles(), *centers)
