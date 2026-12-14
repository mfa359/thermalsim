"""Transfer millimetre B-rep geometry to a cabinet in metres."""
from __future__ import annotations

import numpy as np

from thermalsim import MM, Project
from thermalsim.assembly import Assembly


def _planes(body, low):
    # Preserve the base and sides of thin fins and pocket floors even on coarse grids.
    levels = [set(), set(), set()]
    for face in body.shape.Faces():
        if face.geomType() == "PLANE":
            n = np.abs(face.normalAt().toTuple())
            axis = int(n.argmax())
            if n[axis] > 1 - 1e-12:
                offset = face.Center().toTuple()[axis] - low[axis]
                levels[axis].add(round(float(offset) * MM, 11))
    return tuple(tuple(sorted(values)) for values in levels)


def to_project(assembly: Assembly, *, cell_mm=2, ambient=25, margin_mm=5):
    if not assembly.active:
        raise ValueError("Add at least one part.")
    collision = next(assembly.interferences(), None)
    if collision:
        first, second, volume = collision
        raise ValueError(f"{first} and {second} overlap by {volume:.5g} mm³. Move, mate or cut them before solving.")
    limits = [body.bounds() for body in assembly.active.values()]
    minimum = np.min([lo for lo, hi in limits], axis=0)
    maximum = np.max([hi for lo, hi in limits], axis=0)
    margin = np.array([margin_mm, margin_mm, 0.0])
    size = (maximum - minimum + margin + margin_mm) * MM
    model = Project(tuple(size), name="Assembly", ambient_c=ambient, max_cell=cell_mm * MM)
    model.materials.update(assembly.materials)
    add_solids(model, assembly, margin - minimum)
    return model


def add_solids(model, assembly, offset_mm=None):
    """Append exact parts to an existing cabinet, retaining its materials and frame."""
    for name, body in assembly.active.items():
        spec = assembly.specs[name]
        # Compute planes before translating. Coordinates are relative to this body's lower bound.
        planes = _planes(body, body.bounds()[0])
        moved = body if offset_mm is None else body.translate(*offset_mm)
        solid = moved.to_solid(name, spec["material"], power=spec["power"], contact_resistance=spec["contact"])
        solid.grid_planes = planes
        model.add(solid)
        if spec["cell"] > 0:
            top = tuple(a + b for a, b in zip(solid.origin, solid.size))
            model.refine((solid.origin, top), spec["cell"] * MM)


def volume_check(assembly, project):
    """Report volume errors introduced by tessellation and voxelisation."""
    mesh = project.mesh
    dx, dy, dz = (np.diff(a) / MM for a in (mesh.x_edges, mesh.y_edges, mesh.z_edges))
    cells = dx[:, None, None] * dy[None, :, None] * dz[None, None, :]
    errors = {}
    for index, obj in enumerate(mesh.sources):
        if obj.name in assembly.active:
            mesh_volume = cells[mesh.object_id == index].sum()
            errors[obj.name] = 100 * (mesh_volume / assembly.active[obj.name].volume - 1)
    return errors
