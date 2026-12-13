"""Ready-made IC package models: flip-chip BGA, wire-bond BGA, QFN and 2.5D.

Every dimension argument is in MILLIMETRES, as on a package drawing. Thin
arrays (solder balls, bumps, microbumps) and laminate substrates are replaced by
layers with equivalent orthotropic conductivity. Bond wires are neglected unless
a wire fraction is given.
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path

from thermalsim.materials import Material, pcb_conductivity
from thermalsim.matlib import library
from thermalsim.objects import Block

MM = 1e-3


@dataclass
class Die:
    """A silicon die and where its power is generated.

    x, y place the die centre relative to the package centre. hotspots are
    (x, y, width, depth, watts) with x, y from the die's lower-left corner; the
    rest of `power` is spread over the remaining active area.
    """

    name: str = "die"
    width: float = 8.0
    depth: float = 8.0
    thickness: float = 0.3
    power: float = 1.0
    x: float = 0.0
    y: float = 0.0
    hotspots: tuple[tuple[float, float, float, float, float], ...] = ()
    material: str = "silicon"


def power_map_csv(path: str | Path, die: Die) -> Die:
    """Read a grid of watts (rows from the +y edge down to -y) as hotspot tiles."""
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        grid = [[float(v) for v in row if v.strip()] for row in csv.reader(handle) if row]
    if not grid or len({len(row) for row in grid}) != 1:
        raise ValueError(f"{path}: the power map must be a rectangular grid of numbers")
    ny, nx = len(grid), len(grid[0])
    w, d = die.width / nx, die.depth / ny
    die.hotspots = tuple(
        (i * w, (ny - 1 - j) * d, w, d, grid[j][i]) for j in range(ny) for i in range(nx)
    )
    die.power = sum(map(sum, grid))
    return die


def bump_layer(name: str, diameter: float, pitch: float, solder: Material, fill: Material,
               count: int | None = None, area: float | None = None) -> Material:
    """Equivalent material for an array of solder cylinders in a filler.

    Through-plane: parallel paths by area fraction. In-plane: cylinders in a
    matrix (Maxwell-Garnett). Give count and area (mm^2) for depopulated arrays.
    """
    one = math.pi * diameter**2 / 4.0
    fraction = count * one / area if count and area else one / pitch**2
    if not 0 < fraction <= math.pi / 4 + 1e-9:
        raise ValueError(f"{name}: diameter {diameter} mm does not fit pitch {pitch} mm")
    ks, kf = solder.conductivity()[2], fill.conductivity()[2]
    beta = (ks - kf) / (ks + kf)
    in_plane = kf * (1 + fraction * beta) / (1 - fraction * beta)
    through = fraction * ks + (1 - fraction) * kf
    rho = fraction * solder.rho + (1 - fraction) * fill.rho
    cp = (fraction * solder.rho * solder.cp + (1 - fraction) * fill.rho * fill.cp) / rho
    return Material(name, (in_plane, in_plane, through), rho, cp, fill.emissivity,
                    category="Effective", note=f"{fraction:.1%} solder by area")


def substrate_material(name: str, thickness: float, copper_layers, dielectric: Material,
                       via_fraction: float = 0.005) -> Material:
    """Laminate with copper planes, given as (coverage, foil mm), plus plated vias."""
    copper = library()["copper"]
    layers = [(coverage, foil * MM) for coverage, foil in copper_layers]
    kx, ky, kz = pcb_conductivity(thickness * MM, dielectric.conductivity(), 385.0, layers)
    kz = (1 - via_fraction) * kz + via_fraction * 385.0
    share = sum(c * f for c, f in copper_layers) / thickness
    rho = share * copper.rho + (1 - share) * dielectric.rho
    cp = (share * copper.rho * copper.cp + (1 - share) * dielectric.rho * dielectric.cp) / rho
    return Material(name, (kx, ky, kz), rho, cp, dielectric.emissivity,
                    category="Effective", note=f"{len(layers)} copper layers")


@dataclass
class Package:
    """A built package: solids in package coordinates (metres), base at z = 0.

    Outline corner is at (0, 0). active maps die name to the names of the solids
    that carry its power; junction temperature is read from those.
    """

    name: str
    kind: str
    width: float  # mm
    depth: float  # mm
    solids: list = field(default_factory=list)
    materials: dict = field(default_factory=dict)
    active: dict = field(default_factory=dict)
    height: float = 0.0  # mm
    case_side: str = "top"  # face that theta_jc is measured through
    # Exposed pad (x, y, width, depth in mm) that needs thermal vias in the test board.
    via_pad: tuple | None = None

    def layer(self, name, z, thickness, material, *, x=0.0, y=0.0, width=None, depth=None,
              priority=10, power=0.0):
        width = self.width if width is None else width
        depth = self.depth if depth is None else depth
        solid = Block(f"{self.name}.{name}", (x * MM, y * MM, z * MM),
                      (width * MM, depth * MM, thickness * MM), material,
                      priority=priority, power=power)
        self.solids.append(solid)
        self.height = max(self.height, z + thickness)
        return solid

    def custom(self, material: Material) -> str:
        unique = f"{self.name}:{material.name}"
        self.materials[unique] = Material(unique, material.k, material.rho, material.cp,
                                          material.emissivity, category=material.category,
                                          note=material.note)
        return unique

    def add_die(self, die: Die, z: float, *, face_down: bool, priority: int = 30) -> None:
        x = self.width / 2 + die.x - die.width / 2
        y = self.depth / 2 + die.y - die.depth / 2
        active = min(0.02, die.thickness / 5)
        bulk_z = z + active if face_down else z
        active_z = z if face_down else z + die.thickness - active
        place = dict(x=x, y=y, width=die.width, depth=die.depth)
        self.layer(die.name, bulk_z, die.thickness - active, die.material, priority=priority, **place)

        hot = sum(h[4] for h in die.hotspots)
        if hot > die.power * (1 + 1e-9):
            raise ValueError(f"{die.name}: hotspot power exceeds the die power")
        names = []
        hot_area = sum(h[2] * h[3] for h in die.hotspots)
        if hot_area < die.width * die.depth * (1 - 1e-6):
            solid = self.layer(f"{die.name}.active", active_z, active, die.material,
                               priority=priority, power=max(die.power - hot, 0.0), **place)
            names.append(solid.name)
        elif die.power - hot > 1e-9 * die.power:
            raise ValueError(f"{die.name}: hotspots cover the die but do not add up to its power")
        for index, (hx, hy, hw, hd, watts) in enumerate(die.hotspots):
            if hx < -1e-9 or hy < -1e-9 or hx + hw > die.width + 1e-9 or hy + hd > die.depth + 1e-9:
                raise ValueError(f"{die.name}: hotspot {index + 1} is outside the die")
            solid = self.layer(f"{die.name}.hot{index + 1}", active_z, active, die.material,
                               x=x + hx, y=y + hy, width=hw, depth=hd,
                               priority=priority + 1, power=watts)
            names.append(solid.name)
        self.active[die.name] = names

    def finish(self) -> Package:
        for solid in self.solids:
            solid.convection_size = (self.width * MM, self.depth * MM, self.height * MM)
        return self

    @property
    def power(self) -> float:
        return sum(solid.power for solid in self.solids)


def _ball_field(package: Package, z: float, ball_diameter: float, ball_pitch: float, height: float):
    lib = library()
    effective = bump_layer("balls", ball_diameter, ball_pitch, lib["solder_sac"], lib["air_solid"])
    package.layer("balls", z, height, package.custom(effective))


def _lid(package: Package, z_top_of_die: float, substrate_top: float, *, tim1: str, tim1_thickness: float,
         lid_thickness: float, lid_material: str, dies) -> None:
    lib = library()
    for die in dies:
        package.layer(f"tim1_{die.name}", z_top_of_die, tim1_thickness, tim1,
                      x=package.width / 2 + die.x - die.width / 2,
                      y=package.depth / 2 + die.y - die.depth / 2,
                      width=die.width, depth=die.depth, priority=25)
    lid_z = z_top_of_die + tim1_thickness
    package.layer("lid", lid_z, lid_thickness, lid_material)
    # Lid foot: a ring around the edge, glued to the substrate.
    foot = 0.08 * min(package.width, package.depth)
    glue = 0.05
    adhesive = "tim_adhesive" if "tim_adhesive" in lib else lid_material
    for label, x, y, w, d in (
        ("w", 0, 0, foot, package.depth),
        ("e", package.width - foot, 0, foot, package.depth),
        ("s", foot, 0, package.width - 2 * foot, foot),
        ("n", foot, package.depth - foot, package.width - 2 * foot, foot),
    ):
        package.layer(f"glue_{label}", substrate_top, glue, adhesive, x=x, y=y, width=w, depth=d, priority=15)
        package.layer(f"foot_{label}", substrate_top + glue, lid_z - substrate_top - glue, lid_material,
                      x=x, y=y, width=w, depth=d, priority=15)


def flip_chip_bga(
    name: str = "U1",
    width: float = 27.0,
    depth: float = 27.0,
    dies: tuple[Die, ...] = (Die(width=12, depth=12, thickness=0.6, power=10),),
    *,
    ball_pitch: float = 1.0,
    ball_diameter: float = 0.6,
    ball_height: float = 0.45,
    substrate_thickness: float = 1.0,
    substrate_copper=((0.8, 0.018),) * 6,
    via_fraction: float = 0.005,
    bump_pitch: float = 0.15,
    bump_diameter: float = 0.08,
    bump_height: float = 0.07,
    underfill: str = "underfill",
    lid: bool = True,
    tim1: str = "tim_gel",
    tim1_thickness: float = 0.08,
    lid_thickness: float = 0.8,
    lid_material: str = "nickel_plated_copper",
    mold: str | None = None,
) -> Package:
    lib = library()
    package = Package(name, "FCBGA", width, depth)
    z = 0.0
    _ball_field(package, z, ball_diameter, ball_pitch, ball_height)
    z += ball_height
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper,
                                  lib["bt_laminate"], via_fraction)
    package.layer("substrate", z, substrate_thickness, package.custom(laminate))
    top = z + substrate_thickness
    bumps = package.custom(bump_layer("bumps", bump_diameter, bump_pitch, lib["solder_sac"], lib[underfill]))
    for die in dies:
        package.layer(f"bumps_{die.name}", top, bump_height, bumps,
                      x=width / 2 + die.x - die.width / 2, y=depth / 2 + die.y - die.depth / 2,
                      width=die.width, depth=die.depth, priority=20)
        package.add_die(die, top + bump_height, face_down=True)
    thickest = max(die.thickness for die in dies)
    if any(abs(die.thickness - thickest) > 1e-9 for die in dies):
        raise ValueError("Dies under one lid or mold need the same thickness")
    die_top = top + bump_height + thickest
    if lid:
        _lid(package, die_top, top, tim1=tim1, tim1_thickness=tim1_thickness,
             lid_thickness=lid_thickness, lid_material=lid_material, dies=dies)
    elif mold:
        package.layer("mold", top, die_top - top, mold, priority=5)
    return package.finish()


def wire_bond_bga(
    name: str = "U1",
    width: float = 17.0,
    depth: float = 17.0,
    die: Die = Die(width=7, depth=7, thickness=0.28, power=2),
    *,
    ball_pitch: float = 0.8,
    ball_diameter: float = 0.45,
    ball_height: float = 0.35,
    substrate_thickness: float = 0.56,
    substrate_copper=((0.6, 0.025), (0.9, 0.018), (0.9, 0.018), (0.6, 0.025)),
    via_fraction: float = 0.008,
    die_attach: str = "die_attach_epoxy",
    die_attach_thickness: float = 0.03,
    mold: str = "mold_compound",
    mold_thickness: float = 0.8,
    wire_fraction: float = 0.0,
) -> Package:
    lib = library()
    package = Package(name, "WB-BGA", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper,
                                  lib["bt_laminate"], via_fraction)
    package.layer("substrate", ball_height, substrate_thickness, package.custom(laminate))
    top = ball_height + substrate_thickness
    if mold_thickness <= die_attach_thickness + die.thickness:
        raise ValueError("The mold cap must be thicker than the die and die attach")
    if wire_fraction > 0:
        base, gold = lib[mold], lib["gold"]
        k = base.conductivity()[2] + wire_fraction / 3 * gold.conductivity()[2]
        mold = package.custom(Material("mold_with_wires", k, base.rho, base.cp, base.emissivity,
                                       category="Encapsulant"))
    package.layer("mold", top, mold_thickness, mold, priority=5)
    package.layer("die_attach", top, die_attach_thickness, die_attach,
                  x=width / 2 + die.x - die.width / 2, y=depth / 2 + die.y - die.depth / 2,
                  width=die.width, depth=die.depth, priority=20)
    package.add_die(die, top + die_attach_thickness, face_down=False)
    return package.finish()


def qfn(
    name: str = "U1",
    width: float = 5.0,
    depth: float = 5.0,
    die: Die = Die(width=2.5, depth=2.5, thickness=0.2, power=0.8),
    *,
    height: float = 0.85,
    pad_width: float = 3.4,
    pad_depth: float = 3.4,
    leadframe: str = "leadframe_c194",
    leadframe_thickness: float = 0.2,
    leads_per_side: int = 8,
    lead_width: float = 0.25,
    lead_length: float = 0.4,
    die_attach: str = "die_attach_epoxy",
    die_attach_thickness: float = 0.025,
    mold: str = "mold_compound",
    solder_thickness: float = 0.05,
) -> Package:
    package = Package(name, "QFN", width, depth)
    z = solder_thickness
    if z + height <= z + leadframe_thickness + die_attach_thickness + die.thickness:
        raise ValueError("The package is too thin for this leadframe and die")
    if die.width > pad_width or die.depth > pad_depth:
        raise ValueError("The die is larger than the exposed pad")
    pad = dict(x=(width - pad_width) / 2, y=(depth - pad_depth) / 2, width=pad_width, depth=pad_depth)
    package.case_side = "bottom"
    package.via_pad = (pad["x"], pad["y"], pad_width, pad_depth)
    package.layer("mold", z, height, mold, priority=5)
    package.layer("pad_solder", 0.0, solder_thickness, "solder_sac", **pad)
    package.layer("pad", z, leadframe_thickness, leadframe, priority=15, **pad)
    for side in range(4):
        along = width if side < 2 else depth
        pitch = along / (leads_per_side + 1)
        for i in range(leads_per_side):
            at = (i + 1) * pitch - lead_width / 2
            x, y, w, d = [
                (at, 0.0, lead_width, lead_length),
                (at, depth - lead_length, lead_width, lead_length),
                (0.0, at, lead_length, lead_width),
                (width - lead_length, at, lead_length, lead_width),
            ][side]
            label = f"{side}_{i}"
            package.layer(f"lead{label}", z, leadframe_thickness, leadframe, x=x, y=y, width=w, depth=d, priority=15)
            package.layer(f"joint{label}", 0.0, solder_thickness, "solder_sac", x=x, y=y, width=w, depth=d)
    package.layer("die_attach", z + leadframe_thickness, die_attach_thickness, die_attach,
                  x=width / 2 + die.x - die.width / 2, y=depth / 2 + die.y - die.depth / 2,
                  width=die.width, depth=die.depth, priority=20)
    package.add_die(die, z + leadframe_thickness + die_attach_thickness, face_down=False)
    return package.finish()


def interposer_2p5d(
    name: str = "U1",
    width: float = 45.0,
    depth: float = 45.0,
    dies: tuple[Die, ...] = (
        Die("logic", 18, 18, 0.7, 120.0),
        Die("hbm1", 8, 11, 0.7, 8.0, x=-13.5),
        Die("hbm2", 8, 11, 0.7, 8.0, x=13.5),
    ),
    *,
    interposer_width: float = 37.0,
    interposer_depth: float = 24.0,
    interposer_thickness: float = 0.1,
    tsv_fraction: float = 0.01,
    microbump_pitch: float = 0.045,
    microbump_diameter: float = 0.025,
    microbump_height: float = 0.04,
    bump_pitch: float = 0.15,
    bump_diameter: float = 0.09,
    bump_height: float = 0.08,
    ball_pitch: float = 1.0,
    ball_diameter: float = 0.6,
    ball_height: float = 0.45,
    substrate_thickness: float = 1.4,
    substrate_copper=((0.8, 0.018),) * 10,
    tim1: str = "indium",
    tim1_thickness: float = 0.2,
    lid_thickness: float = 2.0,
    lid_material: str = "nickel_plated_copper",
) -> Package:
    lib = library()
    package = Package(name, "2.5D", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper, lib["bt_laminate"])
    package.layer("substrate", ball_height, substrate_thickness, package.custom(laminate))
    top = ball_height + substrate_thickness
    inter = dict(x=(width - interposer_width) / 2, y=(depth - interposer_depth) / 2,
                 width=interposer_width, depth=interposer_depth, priority=20)
    c4 = bump_layer("c4_bumps", bump_diameter, bump_pitch, lib["solder_sac"], lib["underfill"])
    package.layer("c4_bumps", top, bump_height, package.custom(c4), **inter)
    si = lib["silicon"]
    kz = (1 - tsv_fraction) * si.conductivity()[2] + tsv_fraction * 385.0
    interposer = Material("interposer", (148.0, 148.0, kz), si.rho, si.cp, si.emissivity, category="Die")
    package.layer("interposer", top + bump_height, interposer_thickness, package.custom(interposer), **inter)
    level = top + bump_height + interposer_thickness
    micro = package.custom(bump_layer("microbumps", microbump_diameter, microbump_pitch,
                                      lib["solder_sac"], lib["underfill"]))
    for die in dies:
        if abs(die.x) + die.width / 2 > interposer_width / 2 + 1e-9 or abs(die.y) + die.depth / 2 > interposer_depth / 2 + 1e-9:
            raise ValueError(f"{die.name} does not fit on the interposer")
        package.layer(f"microbumps_{die.name}", level, microbump_height, micro,
                      x=width / 2 + die.x - die.width / 2, y=depth / 2 + die.y - die.depth / 2,
                      width=die.width, depth=die.depth, priority=20)
        package.add_die(die, level + microbump_height, face_down=True)
    thickest = max(die.thickness for die in dies)
    if any(abs(die.thickness - thickest) > 1e-9 for die in dies):
        raise ValueError("Dies under one lid need the same thickness")
    _lid(package, level + microbump_height + thickest, top, tim1=tim1, tim1_thickness=tim1_thickness,
         lid_thickness=lid_thickness, lid_material=lid_material, dies=dies)
    return package.finish()


TEMPLATES = {"FCBGA": flip_chip_bga, "WB-BGA": wire_bond_bga, "QFN": qfn, "2.5D": interposer_2p5d}
