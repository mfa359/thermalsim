"""Inspect a Project on the solver's Cartesian grid without solving it.

The geometric error is measured *before* material priority and openings.
Keep replaced volume separate so the intentional overlap of a package mold
with the silicon inside it is never mistaken for a discretisation error.
"""
from __future__ import annotations

import copy
import csv
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np

from thermalsim.geometry import MeshSolid, open_edge_count
from thermalsim.mesh import Mesh, _power_on_junction, build_mesh
from thermalsim.objects import Component, Opening
from thermalsim.project import Project
from thermalsim.solver import build_junctions


@dataclass
class ObjectReport:
    name: str
    material: str
    cells: int = 0
    nx: int = 0
    ny: int = 0
    nz: int = 0
    model_mm3: float | None = None
    voxel_mm3: float | None = None
    occupied_mm3: float = 0.0
    error_pct: float | None = None
    power_w: float = 0.0
    mapped_w: float = 0.0
    note: str = ""


@dataclass
class MeshReport:
    mesh: Mesh
    objects: list[ObjectReport]
    warnings: list[str]
    max_aspect: float
    stretched_cells: int
    has_currents: bool

    @property
    def power_w(self):
        return sum(item.power_w for item in self.objects)

    @property
    def mapped_w(self):
        return sum(item.mapped_w for item in self.objects)

    def summary(self) -> str:
        m = self.mesh
        sizes = [np.diff(e) * 1e3 for e in (m.x_edges, m.y_edges, m.z_edges)]
        lines = [
            f"Grid   {' × '.join(map(str, m.shape))}   {m.n_cells:,} cells",
            f"Solid   {m.n_solid:,}     Air   {m.n_cells - m.n_solid:,}",
            f"Cell edges   {min(a.min() for a in sizes):.4g} to {max(a.max() for a in sizes):.4g} mm",
            f"Max aspect ratio   {self.max_aspect:.4g}     Above 100   {self.stretched_cells:,} cells",
            f"Assigned power   {self.power_w:.6g} W     Mapped   {self.mapped_w:.6g} W including junctions",
        ]
        if self.has_currents:
            lines.append("Joule losses are calculated during the solve and excluded here.")
        if self.warnings:
            lines += ["", "Review"] + [f"• {warning}" for warning in self.warnings]
        lines += ["", "X, Y and Z count occupied slices. Volume error compares the full voxel shape",
                  "to the box or closed triangle surface before overlaps and cut-outs.",
                  "A single slice can represent a thin layer. Refine to check temperature sensitivity.",
                  "", f"{'Object':<24} {'Cells':>8} {'X × Y × Z':>16} {'Vol err':>10} {'Power W':>10}"]
        for item in self.objects:
            counts = f"{item.nx} × {item.ny} × {item.nz}"
            error = "—" if item.error_pct is None else f"{item.error_pct:+.2f}%"
            lines.append(f"{item.name:<24} {item.cells:>8,} {counts:>16} {error:>10} {item.mapped_w:>10.4g}"
                         f"  {item.note}".rstrip())
        return "\n".join(lines)

    def export_csv(self, path: str | Path):
        """One record per model object, with shared mesh totals on each row."""
        totals = dict(grid_cells=self.mesh.n_cells, solid_cells=self.mesh.n_solid,
                      max_aspect=self.max_aspect, cells_over_100=self.stretched_cells)
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=[f.name for f in fields(ObjectReport)] + list(totals))
            writer.writeheader()
            for item in self.objects:
                writer.writerow({**asdict(item), **totals})


def _preview(project, max_cell):
    # Never alter a running or solved project. In particular, do not cache this
    # diagnostic mesh as though it had produced a result.
    sources = [copy.copy(obj) for obj in project._raster_solids()]
    limits = [(project.size, max_cell)]
    limits.extend((np.subtract(hi, lo), cell) for (lo, hi), cell in project.refinements)
    for span, cell in limits:
        if not math.isfinite(cell) or cell <= 0:
            raise ValueError("Cell size must be finite and positive.")
        if max(span) / cell > 400_000:
            raise ValueError("Requested grid exceeds the 400,000 cell budget. Increase the cell size.")

    def build():
        return build_mesh(project.size, sources, project.materials, max_cell=max_cell,
                          gravity=project.gravity, refinements=project.refinements)

    try:
        return build()
    except ValueError as error:
        # The live solver correctly refuses a source that disappears. Run the
        # same mesher once without those powers to diagnose all missing parts.
        if "has power but no mesh cells" not in str(error):
            raise
        powers = [obj.power for obj in sources]
        for obj in sources:
            obj.power = 0
        occupied = set(np.unique(build().object_id))
        for i, obj in enumerate(sources):
            if i in occupied or _power_on_junction(obj):
                obj.power = powers[i]
        mesh = build()
        for obj, power in zip(sources, powers):
            obj.power = power
        return mesh


def _volume(obj, edges, centres, volumes):
    """Nominal and voxel volume before material assignment, in mm³."""
    if not isinstance(obj, MeshSolid):
        nominal = math.prod(obj.size) * 1e9
        # Usually a perfect match. A pair of faces closer than the mesher's
        # merge tolerance can move or erase a very thin rectangular layer.
        spans = []
        for start, size, axis, mid in zip(obj.origin, obj.size, edges, centres):
            lo, hi = np.searchsorted(mid, [start - 1e-12, start + size + 1e-12])
            spans.append(axis[hi] - axis[lo])
        return nominal, math.prod(spans) * 1e9
    voxel = float(volumes[obj.contains(centres)].sum()) * 1e9
    if open_edge_count(obj.triangles):
        return None, voxel
    # Signed tetrahedral volumes, recentered to reduce cancellation when the
    # model's original CAD coordinate system is far from the world origin.
    triangles = obj.triangles - obj.triangles[0, 0]
    a, b, c = triangles.transpose(1, 0, 2)
    normals = np.cross(b, c)
    volume = abs(float(np.einsum("ij,ij->", a, normals))) * 1e9 / 6
    # An inconsistent winding can invalidate the integral even on closed shells.
    area_vectors = np.cross(b - a, c - a)
    if not volume or np.linalg.norm(area_vectors.sum(axis=0)) > 1e-7 * np.linalg.norm(area_vectors, axis=1).sum():
        return None, voxel
    return volume, voxel


def inspect_mesh(project: Project, max_cell: float | None = None) -> MeshReport:
    """Inspect the supplied domain, objects and refinements. max_cell is in metres."""
    mesh = _preview(project, project.max_cell if max_cell is None else max_cell)
    if not mesh.n_cells:
        raise ValueError("Empty mesh. Check model dimensions and units.")
    edges = (mesh.x_edges, mesh.y_edges, mesh.z_edges)
    centres = tuple(0.5 * (e[1:] + e[:-1]) for e in edges)
    x, y, z = np.ix_(*(np.diff(e) for e in edges))
    aspect = np.maximum(np.maximum(x, y), z) / np.minimum(np.minimum(x, y), z)
    report = MeshReport(mesh, [], [], float(aspect.max()), int((aspect > 100).sum()), bool(project.currents))
    if report.stretched_cells:
        report.warnings.append("Aspect ratios above 100 can occur in thin layers. Inspect abrupt spacing changes.")
    if not mesh.n_solid:
        report.warnings.append("No solid cells. Check model dimensions, openings and overlaps.")

    indices = {obj.name: i for i, obj in enumerate(mesh.sources)}
    for obj in project.objects:
        row = ObjectReport(obj.name, obj.material, power_w=obj.power)
        report.objects.append(row)
        if isinstance(obj, Opening):
            row.note = "Air opening"
            if obj.power:
                report.warnings.append(f"{obj.name} is an opening and cannot dissipate {obj.power:.6g} W.")
            continue

        notes = []
        if obj.name in indices:
            mask = mesh.object_id == indices[obj.name]
            row.cells = int(mask.sum())
            row.nx, row.ny, row.nz = (int(mask.any(axis=axes).sum()) for axes in ((1, 2), (0, 2), (0, 1)))
            row.occupied_mm3 = float(mesh.cell_volume[mask].sum()) * 1e9
            row.mapped_w = float(mesh.power[mask].sum())
            row.model_mm3, row.voxel_mm3 = _volume(obj, edges, centres, mesh.cell_volume)
            if row.model_mm3:
                error = 100 * (row.voxel_mm3 / row.model_mm3 - 1)
                row.error_pct = 0.0 if abs(error) < 1e-9 else error
                if abs(error) > 5:
                    report.warnings.append(f"{obj.name} differs by {error:+.2f}% in volume. Refine the geometry.")
            else:
                notes.append("Volume unavailable")
                report.warnings.append(f"{obj.name} needs a closed, consistently oriented triangle surface.")
            if not row.cells:
                notes.append("Missing solid")
                report.warnings.append(f"{obj.name} has no mesh cells. Check overlaps and refine locally.")
            elif row.occupied_mm3 < row.voxel_mm3 * (1 - 1e-7):
                removed = 100 * (1 - row.occupied_mm3 / row.voxel_mm3)
                notes.append(f"{removed:.2f}% replaced by overlaps or openings")
                if row.power_w > 0 and not _power_on_junction(obj):
                    notes.append("Power spread over remaining cells")
        elif isinstance(obj, Component):
            notes.append("No body requested")
            if not _power_on_junction(obj):
                report.warnings.append(f"{obj.name} needs a junction connection or a body.")

        if _power_on_junction(obj):
            try:
                junction, = build_junctions(mesh, [obj])
                row.mapped_w += junction.power
                notes.append("Junction")
            except (KeyError, RuntimeError) as error:
                report.warnings.append(str(error))
                notes.append("Unconnected junction")
        if not math.isclose(row.power_w, row.mapped_w, rel_tol=1e-9, abs_tol=1e-12):
            report.warnings.append(f"{obj.name} maps {row.mapped_w:.6g} of {row.power_w:.6g} W.")
        row.note = " / ".join(notes)
    return report
