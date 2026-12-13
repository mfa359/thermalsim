"""Import a board from IDF files (.emn board plus .emp library), an ECAD exchange format.

The board outline and each component footprint become their bounding boxes, so
cut-outs and non-rectangular shapes are not kept. Powers are not part of IDF;
load them afterwards with projectio.load_powers_csv using the reference names.
"""

from __future__ import annotations

import math
import shlex
from dataclasses import dataclass, field
from pathlib import Path

from thermalsim.objects import PCB, Component, CopperLayer
from thermalsim.project import Project

_UNITS = {"MM": 1e-3, "THOU": 25.4e-6, "TNM": 1e-8}


@dataclass
class IdfReport:
    imported: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def _sections(path: str | Path):
    name, lines = None, []
    for raw in Path(path).read_text(encoding="latin-1").splitlines():
        text = raw.strip()
        if not text or text.startswith("#"):
            continue
        word = text.split()[0].upper()
        if word.startswith(".END_"):
            yield name, lines
            name, lines = None, []
        elif word.startswith("."):
            name, lines = word[1:], []
        else:
            lines.append(shlex.split(text, posix=True))


def _bounds(points: list[tuple[int, float, float, float]]) -> tuple[float, float, float, float] | None:
    """Bounding box of an outline loop. An angle of 360 marks a circle (centre, then rim)."""
    if not points:
        return None
    if len(points) == 2 and abs(abs(points[1][3]) - 360.0) < 1e-6:
        (_, cx, cy, _), (_, px, py, _) = points
        r = math.hypot(px - cx, py - cy)
        return cx - r, cy - r, cx + r, cy + r
    xs = [p[1] for p in points]
    ys = [p[2] for p in points]
    return min(xs), min(ys), max(xs), max(ys)


def _point(tokens) -> tuple[int, float, float, float]:
    return int(tokens[0]), float(tokens[1]), float(tokens[2]), float(tokens[3])


def _library(path) -> dict[tuple[str, str], tuple[float, list]]:
    parts = {}
    for section, lines in _sections(path):
        if section not in ("ELECTRICAL", "MECHANICAL") or not lines:
            continue
        geometry, number, units, height = lines[0][:4]
        unit = _UNITS[units.upper()]
        points = [(lab, x * unit, y * unit, ang) for lab, x, y, ang in map(_point, lines[1:])
                  if lab == 0]
        parts[(geometry, number)] = (float(height) * unit, points)
    return parts


def import_idf(
    board_file: str | Path,
    library_file: str | Path,
    *,
    margin: float = 0.01,
    copper: tuple[CopperLayer, ...] = (CopperLayer(0.5, 35e-6), CopperLayer(0.5, 35e-6)),
    ambient_c: float = 25.0,
    max_cell: float = 0.005,
    material: str = "mold_compound",
) -> tuple[Project, IdfReport]:
    """Build a project with the board centred in a box `margin` metres larger all round."""
    report = IdfReport()
    unit, thickness, outline, placements = None, None, [], []
    for section, lines in _sections(board_file):
        if section == "HEADER":
            unit = _UNITS[lines[1][-1].upper()]
        elif section == "BOARD_OUTLINE":
            rows = [row for row in lines]
            start = next(i for i, row in enumerate(rows) if len(row) == 1 and _is_number(row[0]))
            thickness = float(rows[start][0])
            outline = [_point(row) for row in rows[start + 1:]]
        elif section == "PLACEMENT":
            for head, data in zip(lines[::2], lines[1::2]):
                placements.append((head, data))
    if unit is None or thickness is None or not outline:
        raise ValueError(f"{board_file}: missing header or board outline")
    if any(label != 0 for label, *_ in outline):
        report.notes.append("Board cut-outs were ignored")
    box = _bounds([(l, x * unit, y * unit, a) for l, x, y, a in outline if l == 0])
    thickness *= unit
    width, depth = box[2] - box[0], box[3] - box[1]
    library = _library(library_file)

    parts = []
    for head, data in placements:
        package, number, reference = head[:3]
        x, y = float(data[0]) * unit, float(data[1]) * unit
        offset = float(data[2]) * unit if len(data) >= 6 else 0.0
        angle = math.radians(float(data[3] if len(data) >= 6 else data[2]))
        side = (data[4] if len(data) >= 6 else data[3]).upper()
        entry = library.get((package, number))
        if entry is None or entry[0] <= 0 or not entry[1]:
            report.skipped.append(f"{reference}: no usable outline in the library")
            continue
        height, points = entry
        mirror = -1.0 if side == "BOTTOM" else 1.0
        if len(points) == 2 and abs(abs(points[1][3]) - 360.0) < 1e-6:
            x0, y0, x1, y1 = _bounds(points)
            points = [(0, x0, y0, 0), (0, x1, y0, 0), (0, x1, y1, 0), (0, x0, y1, 0)]
        turned = [(0, x + mirror * px * math.cos(angle) - py * math.sin(angle),
                   y + mirror * px * math.sin(angle) + py * math.cos(angle), 0.0)
                  for _, px, py, _ in points]
        parts.append((reference, _bounds(turned), height, offset, side))

    below = max([h + o for _, _, h, o, s in parts if s == "BOTTOM"], default=0.0)
    above = max([h + o for _, _, h, o, s in parts if s != "BOTTOM"], default=0.0)
    z_board = margin + below
    size = (width + 2 * margin, depth + 2 * margin, z_board + thickness + above + margin)
    project = Project(size, ambient_c=ambient_c, max_cell=max_cell, name=Path(board_file).stem)
    project.add(PCB("board", (margin, margin, z_board), (width, depth, thickness), "fr4", copper=copper))

    used = {"board"}
    for reference, (x0, y0, x1, y1), height, offset, side in parts:
        x0, x1 = max(x0 - box[0], 0.0), min(x1 - box[0], width)
        y0, y1 = max(y0 - box[1], 0.0), min(y1 - box[1], depth)
        if x1 - x0 <= 1e-9 or y1 - y0 <= 1e-9:
            report.skipped.append(f"{reference}: outside the board outline")
            continue
        name, count = reference, 1
        while name in used:
            count += 1
            name = f"{reference}_{count}"
        used.add(name)
        z = z_board - offset - height if side == "BOTTOM" else z_board + thickness + offset
        project.add(Component(name, (margin + x0, margin + y0, z), (x1 - x0, y1 - y0, height),
                              material, board="board"))
        report.imported.append(name)
    return project, report


def _is_number(text: str) -> bool:
    try:
        float(text)
    except ValueError:
        return False
    return True
