"""Import a KiCad board (.kicad_pcb, KiCad 6 or newer).

The board becomes a PCB with one average copper coverage per layer, taken from
the tracks, zones, pads and vias in the file. Each footprint becomes a block the
size of its courtyard (or its pads). Not kept: where the copper is within a
layer, cut-outs and non-rectangular outlines. Vias and plated holes under a part
raise the through-board conductivity there; vias elsewhere are not counted.
KiCad files hold no part heights or powers.

The file reader is from fem-pcb-sim, see thirdparty/fempcb.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from thermalsim.idf import IdfReport
from thermalsim.materials import pcb_conductivity
from thermalsim.objects import PCB, Block, Component, CopperLayer
from thermalsim.project import Project
from thermalsim.thirdparty.fempcb.kicad import read_kicad
from thermalsim.thirdparty.fempcb.raster import Grid, raster_layer, raster_outline


def import_kicad(
    board_file: str | Path,
    *,
    margin: float = 0.01,
    ambient_c: float = 25.0,
    max_cell: float = 0.005,
    material: str = "mold_compound",
    part_height: float = 1e-3,
) -> tuple[Project, IdfReport]:
    """Build a project with the board centred in a box `margin` metres larger all round.

    Every part gets `part_height`. Set powers afterwards, in the app or with
    projectio.load_powers_csv using the reference names.
    """
    layout = read_kicad(str(board_file))
    report = IdfReport(notes=list(layout.warnings))
    left, bottom, right, top = layout.bbox
    width, depth = right - left, top - bottom
    thickness = layout.thickness

    grid = Grid.for_layout(layout, max(1e-4, (width * depth / 250_000) ** 0.5))
    board = raster_outline(layout, grid)
    if not board.any():
        raise ValueError(f"{board_file}: the board outline encloses no area")
    copper = tuple(
        CopperLayer(float(np.clip(raster_layer(layout, name, grid)[board].mean(), 0.0, 1.0)),
                    layout.layer(name).thickness)
        for name in layout.copper_layers
    )
    if layout.outline and (len(layout.outline) > 1 or board.mean() < 0.98):
        report.notes.append("The board is modelled as its bounding rectangle")
    plating, copper_k = 25e-6, 385.0
    holes = [(v.x, v.y, v.drill) for v in layout.vias] + [(p.x, p.y, p.drill) for p in layout.pads]
    holes = [(x - left, y - bottom, np.pi * max(d - plating, plating) * plating) for x, y, d in holes if d > 0]

    # Part edges are rounded to this step, which keeps the mesh small on a busy board.
    step = max(width, depth) / 100

    def snapped(low: float, high: float, limit: float) -> tuple[float, float]:
        low, high = max(low, 0.0), min(high, limit)
        if high <= low:
            return 0.0, 0.0
        count = max(round(limit / step), 1)
        cell = limit / count
        first = min(round(low / cell), count - 1)
        return first * cell, max(round(high / cell), first + 1) * cell

    parts = []
    for reference, part in layout.components.items():
        if part.bbox is None:
            report.skipped.append(f"{reference}: no courtyard or pads")
            continue
        x0, x1 = snapped(part.bbox[0] - left, part.bbox[2] - left, width)
        y0, y1 = snapped(part.bbox[1] - bottom, part.bbox[3] - bottom, depth)
        if x1 <= x0 or y1 <= y0:
            report.skipped.append(f"{reference}: outside the board outline")
            continue
        parts.append((reference, x0, y0, x1 - x0, y1 - y0, part.side))
    # Large first: where blocks overlap the later one wins, so small parts stay visible.
    parts.sort(key=lambda p: -p[3] * p[4])
    if parts:
        report.notes.append(f"KiCad has no part heights: every part is {part_height * 1e3:g} mm tall")

    z_board = margin + (part_height if any(p[5] == "bottom" for p in parts) else 0.0)
    above = part_height if any(p[5] == "top" for p in parts) else 0.0
    size = (width + 2 * margin, depth + 2 * margin, z_board + thickness + above + margin)
    project = Project(size, ambient_c=ambient_c, max_cell=max_cell, name=Path(board_file).stem)
    project.add(PCB("board", (margin, margin, z_board), (width, depth, thickness), "fr4", copper=copper))

    used = {"board"}
    for reference, x0, y0, dx, dy, side in parts:
        name, count = reference, 1
        while name in used:
            count += 1
            name = f"{reference}_{count}"
        used.add(name)
        z = z_board - part_height if side == "bottom" else z_board + thickness
        project.add(Component(name, (margin + x0, margin + y0, z), (dx, dy, part_height),
                              material, board="board"))
        report.imported.append(name)

    fr4 = project.materials["fr4"]
    kx, ky, kz = pcb_conductivity(thickness, fr4.conductivity(), copper_k,
                                  tuple((layer.coverage, layer.thickness) for layer in copper))
    fields = 0
    for reference, x0, y0, dx, dy, _side in parts:
        plated = sum(a for x, y, a in holes if x0 <= x <= x0 + dx and y0 <= y <= y0 + dy)
        fraction = min(plated / (dx * dy), 0.5)
        if fraction < 0.001:
            continue
        name = f"vias_{reference}"
        project.materials[name] = dataclasses.replace(
            fr4, name=name, k=(kx, ky, (1 - fraction) * kz + fraction * copper_k))
        project.add(Block(name, (margin + x0, margin + y0, z_board), (dx, dy, thickness), name, priority=25))
        fields += 1
    if holes:
        report.notes.append(f"Vias and plated holes are counted under parts only ({fields} areas)")
    return project, report
