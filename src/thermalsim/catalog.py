"""The package library: every template, grouped by family, with common size presets.

    from thermalsim import catalog
    print(catalog.describe())
    package = catalog.make("QFN", preset="7x7-48", die=Die(width=4, depth=4, power=1.5))
    catalog.to_step(package, "qfn.step")

All dimensions are millimetres. Presets are typical body sizes, not a particular
vendor's drawing: check them against the datasheet and override what differs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from thermalsim.materials import Material
from thermalsim.matlib import library
from thermalsim.packages import (
    MM, Die, Package, _ball_field, _lid, bump_layer, flip_chip_bga, interposer_2p5d, qfn,
    substrate_material, wire_bond_bga,
)


def _centre(package: Package, die: Die) -> dict:
    return dict(x=package.width / 2 + die.x - die.width / 2, y=package.depth / 2 + die.y - die.depth / 2,
                width=die.width, depth=die.depth)


def _inset(package: Package, width: float, depth: float) -> dict:
    return dict(x=(package.width - width) / 2, y=(package.depth - depth) / 2, width=width, depth=depth)


def _bumps(name: str, diameter: float, pitch: float, fill: str = "underfill") -> Material:
    lib = library()
    return bump_layer(name, diameter, pitch, lib["solder_sac"], lib[fill])


# -- leaded packages -------------------------------------------------------------

def _gull_wing(name, kind, body_width, body_depth, die, sides, leads_per_side, *, lead_span, lead_width,
               body_height, standoff, pad_width, pad_depth, leadframe, die_attach, mold) -> Package:
    """Molded body with gull-wing leads. sides: 0 left, 1 right, 2 bottom, 3 top."""
    reach = lead_span
    width = body_width + 2 * reach
    depth = body_depth + (2 * reach if len(sides) == 4 else 0.0)
    package = Package(name, kind, width, depth)
    ox, oy = reach, (depth - body_depth) / 2
    frame = 0.15
    pad_z = standoff + 0.35 * body_height
    attach = 0.025
    if pad_z + frame + attach + die.thickness >= standoff + body_height:
        raise ValueError("The body is too thin for this die")
    package.layer("mold", standoff, body_height, mold, x=ox, y=oy, width=body_width, depth=body_depth, priority=5)
    package.layer("pad", pad_z, frame, leadframe, priority=15, **_inset(package, pad_width, pad_depth))
    package.layer("die_attach", pad_z + frame, attach, die_attach, priority=20, **_centre(package, die))
    package.add_die(die, pad_z + frame + attach, face_down=False)
    lead_z = pad_z
    for side in sides:
        along = body_depth if side < 2 else body_width
        pitch = along / leads_per_side
        for i in range(leads_per_side):
            at = (i + 0.5) * pitch - lead_width / 2
            # (inner part in the mold, vertical leg, foot) as (start, length) measured inwards
            pieces = (("in", reach - 0.1, 0.1 + 0.6, lead_z, frame),
                      ("leg", reach - 0.35, 0.25, 0.05, lead_z + frame - 0.05),
                      ("foot", 0.0, reach - 0.35, 0.05, frame))
            for label, start, length, z, height in pieces:
                if side < 2:
                    x = start if side == 0 else width - start - length
                    box = dict(x=x, y=oy + at, width=length, depth=lead_width)
                else:
                    y = start if side == 2 else depth - start - length
                    box = dict(x=ox + at, y=y, width=lead_width, depth=length)
                package.layer(f"lead{side}_{i}_{label}", z, height, leadframe, priority=16, **box)
            foot = dict(x=(0.0 if side == 0 else width - reach + 0.35), y=oy + at, width=reach - 0.35,
                        depth=lead_width) if side < 2 else dict(
                x=ox + at, y=(0.0 if side == 2 else depth - reach + 0.35), width=lead_width, depth=reach - 0.35)
            package.layer(f"joint{side}_{i}", 0.0, 0.05, "solder_sac", **foot)
    return package.finish()


def qfp(name="U1", body_width=14.0, body_depth=14.0, die=Die(width=6, depth=6, thickness=0.28, power=1.5), *,
        leads_per_side=25, lead_span=1.0, lead_width=0.22, body_height=1.4, standoff=0.1,
        pad_width=8.0, pad_depth=8.0, leadframe="leadframe_c7025", die_attach="die_attach_epoxy",
        mold="mold_compound") -> Package:
    return _gull_wing(name, "QFP", body_width, body_depth, die, (0, 1, 2, 3), leads_per_side,
                      lead_span=lead_span, lead_width=lead_width, body_height=body_height, standoff=standoff,
                      pad_width=pad_width, pad_depth=pad_depth, leadframe=leadframe,
                      die_attach=die_attach, mold=mold)


def soic(name="U1", body_width=3.9, body_depth=4.9, die=Die(width=2, depth=2.5, thickness=0.25, power=0.4), *,
         leads_per_side=4, lead_span=1.05, lead_width=0.4, body_height=1.45, standoff=0.15,
         pad_width=2.4, pad_depth=3.1, leadframe="leadframe_c194", die_attach="die_attach_epoxy",
         mold="mold_compound") -> Package:
    return _gull_wing(name, "SOIC", body_width, body_depth, die, (0, 1), leads_per_side,
                      lead_span=lead_span, lead_width=lead_width, body_height=body_height, standoff=standoff,
                      pad_width=pad_width, pad_depth=pad_depth, leadframe=leadframe,
                      die_attach=die_attach, mold=mold)


# -- power packages --------------------------------------------------------------

def dpak(name="Q1", body_width=6.5, body_depth=6.1, die=Die(width=3.5, depth=3, thickness=0.2, power=3), *,
         body_height=2.3, tab_thickness=0.5, die_attach="solder_high_pb", die_attach_thickness=0.05,
         leadframe="leadframe_c194", mold="mold_compound", lead_length=2.8) -> Package:
    """TO-252 / TO-263 style: die soldered to a copper tab that is the thermal path."""
    package = Package(name, "DPAK", body_width + lead_length, body_depth)
    package.case_side = "bottom"
    package.via_pad = (0.0, 0.0, body_width, body_depth)
    package.layer("tab_solder", 0.0, 0.08, "solder_sac", width=body_width, depth=body_depth)
    package.layer("tab", 0.08, tab_thickness, leadframe, width=body_width, depth=body_depth, priority=15)
    top = 0.08 + tab_thickness
    package.layer("mold", top, body_height - tab_thickness, mold, width=body_width, depth=body_depth, priority=5)
    offset = (body_width / 2 + die.x - die.width / 2, body_depth / 2 + die.y - die.depth / 2)
    package.layer("die_attach", top, die_attach_thickness, die_attach, x=offset[0], y=offset[1],
                  width=die.width, depth=die.depth, priority=20)
    shift = Die(die.name, die.width, die.depth, die.thickness, die.power, die.x - lead_length / 2, die.y,
                die.hotspots, die.material)
    package.add_die(shift, top + die_attach_thickness, face_down=False)
    for i, y in enumerate((body_depth * 0.2, body_depth * 0.65)):
        package.layer(f"lead{i}", top, tab_thickness, leadframe, x=body_width, y=y, width=lead_length,
                      depth=body_depth * 0.15, priority=15)
    return package.finish()


def power_module(name="M1", width=40.0, depth=30.0, dies=(
        Die("sw1", 5, 5, 0.18, 60.0, x=-8, material="silicon_carbide"),
        Die("sw2", 5, 5, 0.18, 60.0, x=8, material="silicon_carbide")), *,
        ceramic="ceramic_aln", ceramic_thickness=0.63, copper_thickness=0.3, baseplate="copper",
        baseplate_thickness=3.0, die_attach="sintered_silver", die_attach_thickness=0.05,
        encapsulant="silicone_encapsulant", encapsulant_thickness=4.0) -> Package:
    """Dies on a DBC/AMB ceramic substrate on a baseplate, potted."""
    package = Package(name, "Power module", width, depth)
    package.case_side = "bottom"
    package.layer("baseplate", 0.0, baseplate_thickness, baseplate)
    z = baseplate_thickness
    package.layer("substrate_solder", z, 0.15, "solder_sac", **_inset(package, width - 4, depth - 4))
    z += 0.15
    for label, material, thickness, margin in (("cu_bottom", "copper", copper_thickness, 2.0),
                                              ("ceramic", ceramic, ceramic_thickness, 1.5),
                                              ("cu_top", "copper", copper_thickness, 2.5)):
        package.layer(label, z, thickness, material, **_inset(package, width - 2 * margin, depth - 2 * margin))
        z += thickness
    package.layer("encapsulant", z, encapsulant_thickness, encapsulant, priority=5)
    for die in dies:
        package.layer(f"attach_{die.name}", z, die_attach_thickness, die_attach, priority=20,
                      **_centre(package, die))
        package.add_die(die, z + die_attach_thickness, face_down=False)
    return package.finish()


# -- array, chip-scale and wafer-level packages ----------------------------------

def lga(name="U1", width=10.0, depth=10.0, die=Die(width=4, depth=4, thickness=0.2, power=1.5), *,
        land_pitch=0.65, land_diameter=0.35, land_height=0.08, substrate_thickness=0.36,
        substrate_copper=((0.6, 0.018),) * 4, mold="mold_compound", mold_thickness=0.53) -> Package:
    package = wire_bond_bga(name, width, depth, die, ball_pitch=land_pitch, ball_diameter=land_diameter,
                            ball_height=land_height, substrate_thickness=substrate_thickness,
                            substrate_copper=substrate_copper, mold=mold, mold_thickness=mold_thickness)
    package.kind = "LGA"
    return package


def fc_csp(name="U1", width=12.0, depth=12.0, die=Die(width=8, depth=8, thickness=0.2, power=3), *,
           ball_pitch=0.4, ball_diameter=0.25, ball_height=0.2, substrate_thickness=0.3,
           substrate_copper=((0.7, 0.015),) * 4, bump_pitch=0.13, bump_diameter=0.07, bump_height=0.06,
           mold="mold_compound_high_k", overmold=0.1) -> Package:
    package = Package(name, "FCCSP", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper, library()["bt_laminate"])
    package.layer("substrate", ball_height, substrate_thickness, package.custom(laminate))
    top = ball_height + substrate_thickness
    package.layer("mold", top, bump_height + die.thickness + overmold, mold, priority=5)
    package.layer("bumps", top, bump_height, package.custom(_bumps("bumps", bump_diameter, bump_pitch)),
                  priority=20, **_centre(package, die))
    package.add_die(die, top + bump_height, face_down=True)
    return package.finish()


def wlcsp(name="U1", width=3.0, depth=3.0, die=None, *, die_thickness=0.35, power=0.5,
          ball_pitch=0.4, ball_diameter=0.25, ball_height=0.2, rdl_thickness=0.03,
          rdl_copper=((0.4, 0.008), (0.4, 0.008))) -> Package:
    """Wafer-level chip-scale package: the die is the package."""
    die = die or Die(width=width, depth=depth, thickness=die_thickness, power=power)
    if abs(die.width - width) > 1e-9 or abs(die.depth - depth) > 1e-9:
        raise ValueError("A WLCSP die is the same size as the package")
    package = Package(name, "WLCSP", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    rdl = substrate_material("rdl", rdl_thickness, rdl_copper, library()["polyimide"], via_fraction=0.02)
    package.layer("rdl", ball_height, rdl_thickness, package.custom(rdl))
    package.add_die(die, ball_height + rdl_thickness, face_down=True)
    return package.finish()


def fan_out(name="U1", width=15.0, depth=15.0, dies=(Die(width=9, depth=9, thickness=0.2, power=4),), *,
            ball_pitch=0.4, ball_diameter=0.25, ball_height=0.2, rdl_thickness=0.06,
            rdl_copper=((0.6, 0.008),) * 3, mold="mold_compound_high_k", overmold=0.1) -> Package:
    """Fan-out wafer-level package (eWLB / InFO style), single die or side-by-side chiplets."""
    package = Package(name, "Fan-out WLP", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    rdl = substrate_material("rdl", rdl_thickness, rdl_copper, library()["polyimide"], via_fraction=0.02)
    package.layer("rdl", ball_height, rdl_thickness, package.custom(rdl))
    top = ball_height + rdl_thickness
    package.layer("mold", top, max(d.thickness for d in dies) + overmold, mold, priority=5)
    for die in dies:
        package.add_die(die, top, face_down=True)
    return package.finish()


# -- multi-die and advanced packages ---------------------------------------------

def stacked_die_bga(name="U1", width=12.0, depth=12.0, dies=(
        Die("die1", 8, 8, 0.08, 0.8), Die("die2", 7, 7, 0.08, 0.3), Die("die3", 6, 6, 0.08, 0.3)), *,
        ball_pitch=0.65, ball_diameter=0.35, ball_height=0.27, substrate_thickness=0.3,
        substrate_copper=((0.7, 0.015),) * 4, film="die_attach_film", film_thickness=0.02,
        mold="mold_compound", overmold=0.25) -> Package:
    """Wire-bonded die stack (memory style). dies are listed bottom first."""
    package = Package(name, "Stacked-die BGA", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper, library()["bt_laminate"])
    package.layer("substrate", ball_height, substrate_thickness, package.custom(laminate))
    z = ball_height + substrate_thickness
    stack = sum(d.thickness + film_thickness for d in dies)
    package.layer("mold", z, stack + overmold, mold, priority=5)
    for die in dies:
        package.layer(f"film_{die.name}", z, film_thickness, film, priority=20, **_centre(package, die))
        package.add_die(die, z + film_thickness, face_down=False)
        z += film_thickness + die.thickness
    return package.finish()


def stack_3d(name="U1", width=30.0, depth=30.0, dies=(
        Die("logic", 10, 10, 0.1, 25.0), Die("sram", 10, 10, 0.05, 4.0), Die("top", 10, 10, 0.4, 2.0)), *,
        bond="hybrid", ball_pitch=0.8, ball_diameter=0.45, ball_height=0.35, substrate_thickness=0.9,
        substrate_copper=((0.8, 0.018),) * 8, microbump_pitch=0.04, microbump_diameter=0.022,
        microbump_height=0.03, tim1="indium", tim1_thickness=0.2, lid_thickness=1.5,
        lid_material="nickel_plated_copper", tsv_fraction=0.01) -> Package:
    """3D-IC: dies stacked with through-silicon vias. dies are listed bottom first.

    bond is 'hybrid' (Cu-to-oxide, direct) or 'microbump'.
    """
    if bond not in ("hybrid", "microbump"):
        raise ValueError("bond must be 'hybrid' or 'microbump'")
    lib = library()
    package = Package(name, "3D-IC", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper, lib["bt_laminate"])
    package.layer("substrate", ball_height, substrate_thickness, package.custom(laminate))
    top = ball_height + substrate_thickness
    z = top + 0.07
    package.layer("c4_bumps", top, 0.07, package.custom(_bumps("c4_bumps", 0.08, 0.15)), priority=20,
                  **_centre(package, dies[0]))
    if bond == "hybrid":
        # Copper pads in oxide: about 20 % copper by area.
        joint = Material("hybrid_bond", (2.0, 2.0, 0.2 * 385 + 0.8 * 1.4), 3500, 650, 0.8,
                         category="Effective")
        gap = 0.005
    else:
        joint = _bumps("microbumps", microbump_diameter, microbump_pitch)
        gap = microbump_height
    joint_name = package.custom(joint)
    si = lib["silicon"]
    kz = (1 - tsv_fraction) * 148 + tsv_fraction * 385
    tsv_silicon = package.custom(Material("silicon_tsv", (148.0, 148.0, kz), si.rho, si.cp, si.emissivity,
                                          category="Die", k_exponent=si.k_exponent))
    for index, die in enumerate(dies):
        if index:
            package.layer(f"bond_{die.name}", z, gap, joint_name, priority=20, **_centre(package, die))
            z += gap
        if die.material == "silicon" and index < len(dies) - 1:
            die = Die(die.name, die.width, die.depth, die.thickness, die.power, die.x, die.y,
                      die.hotspots, tsv_silicon)
        package.add_die(die, z, face_down=True)
        z += die.thickness
    _lid(package, z, top, tim1=tim1, tim1_thickness=tim1_thickness, lid_thickness=lid_thickness,
         lid_material=lid_material, dies=(dies[-1],))
    return package.finish()


def bridge_2p5d(name="U1", width=40.0, depth=40.0, dies=(
        Die("cpu", 12, 16, 0.7, 70.0, x=-6.5), Die("gpu", 12, 16, 0.7, 70.0, x=6.5)), *,
        bridge_width=4.0, bridge_depth=10.0, bridge_thickness=0.075, ball_pitch=1.0, ball_diameter=0.6,
        ball_height=0.45, substrate_thickness=1.2, substrate_copper=((0.8, 0.018),) * 8,
        bump_pitch=0.13, bump_diameter=0.07, bump_height=0.07, tim1="indium", tim1_thickness=0.2,
        lid_thickness=1.8, lid_material="nickel_plated_copper") -> Package:
    """2.5D with a silicon bridge embedded in the substrate (EMIB / bridge style)."""
    lib = library()
    package = Package(name, "2.5D bridge", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper, lib["bt_laminate"])
    package.layer("substrate", ball_height, substrate_thickness, package.custom(laminate))
    top = ball_height + substrate_thickness
    package.layer("bridge", top - bridge_thickness, bridge_thickness, "silicon", priority=20,
                  **_inset(package, bridge_width, bridge_depth))
    bumps = package.custom(_bumps("bumps", bump_diameter, bump_pitch))
    for die in dies:
        package.layer(f"bumps_{die.name}", top, bump_height, bumps, priority=20, **_centre(package, die))
        package.add_die(die, top + bump_height, face_down=True)
    thickest = max(d.thickness for d in dies)
    if any(abs(d.thickness - thickest) > 1e-9 for d in dies):
        raise ValueError("Dies under one lid need the same thickness")
    _lid(package, top + bump_height + thickest, top, tim1=tim1, tim1_thickness=tim1_thickness,
         lid_thickness=lid_thickness, lid_material=lid_material, dies=dies)
    return package.finish()


def pop(name="U1", width=14.0, depth=14.0, die=Die("soc", 9, 9, 0.1, 4.0),
        memory=Die("dram", 8, 10, 0.1, 0.5), *, ball_pitch=0.4, ball_diameter=0.25, ball_height=0.2,
        substrate_thickness=0.3, interposer_height=0.25, top_substrate_thickness=0.2,
        mold="mold_compound_high_k", top_mold_thickness=0.35) -> Package:
    """Package-on-package: flip-chip processor below, wire-bonded memory on top."""
    lib = library()
    package = Package(name, "PoP", width, depth)
    _ball_field(package, 0.0, ball_diameter, ball_pitch, ball_height)
    bottom = substrate_material("substrate", substrate_thickness, ((0.7, 0.015),) * 4, lib["bt_laminate"])
    package.layer("substrate", ball_height, substrate_thickness, package.custom(bottom))
    top = ball_height + substrate_thickness
    if 0.06 + die.thickness >= interposer_height:
        raise ValueError("interposer_height must clear the bottom die")
    package.layer("mold", top, interposer_height, mold, priority=5)
    package.layer("bumps", top, 0.06, package.custom(_bumps("bumps", 0.07, 0.13)), priority=20,
                  **_centre(package, die))
    package.add_die(die, top + 0.06, face_down=True)
    # Two rows of balls around the edge join the two packages.
    ring = 2 * 0.4
    via = package.custom(bump_layer("edge_balls", 0.25, 0.4, lib["solder_sac"], lib["mold_compound_high_k"]))
    for label, x, y, w, d in (("w", 0, 0, ring, depth), ("e", width - ring, 0, ring, depth),
                              ("s", ring, 0, width - 2 * ring, ring),
                              ("n", ring, depth - ring, width - 2 * ring, ring)):
        package.layer(f"edge_{label}", top, interposer_height, via, x=x, y=y, width=w, depth=d, priority=10)
    z = top + interposer_height
    upper = substrate_material("top_substrate", top_substrate_thickness, ((0.6, 0.015),) * 2, lib["bt_laminate"])
    package.layer("top_substrate", z, top_substrate_thickness, package.custom(upper))
    z += top_substrate_thickness
    package.layer("top_mold", z, top_mold_thickness, "mold_compound", priority=5)
    package.layer("top_film", z, 0.02, "die_attach_film", priority=20, **_centre(package, memory))
    package.add_die(memory, z + 0.02, face_down=False)
    return package.finish()


def sip(name="U1", width=16.0, depth=16.0, dies=(
        Die("mcu", 4, 4, 0.2, 0.8, x=-3.5, y=2), Die("rf", 3, 3, 0.2, 0.6, x=3.5, y=2),
        Die("pmic", 2.5, 2.5, 0.2, 1.0, y=-4)), *,
        passives=((3.0, 3.0, 1.0, 0.5), (12.0, 3.0, 1.6, 0.8)), substrate_thickness=0.4,
        substrate_copper=((0.7, 0.018),) * 4, mold="mold_compound", mold_thickness=0.8) -> Package:
    """System-in-package module: several dies and passives on one laminate, overmolded.

    passives are (x, y, width, depth) from the lower-left corner.
    """
    package = Package(name, "SiP", width, depth)
    _ball_field(package, 0.0, 0.4, 0.8, 0.08)
    laminate = substrate_material("substrate", substrate_thickness, substrate_copper, library()["bt_laminate"])
    package.layer("substrate", 0.08, substrate_thickness, package.custom(laminate))
    top = 0.08 + substrate_thickness
    package.layer("mold", top, mold_thickness, mold, priority=5)
    for index, (x, y, w, d) in enumerate(passives):
        package.layer(f"passive{index + 1}", top, 0.5, "ceramic_al2o3", x=x, y=y, width=w, depth=d, priority=15)
    for die in dies:
        package.layer(f"attach_{die.name}", top, 0.025, "die_attach_epoxy", priority=20, **_centre(package, die))
        package.add_die(die, top + 0.025, face_down=False)
    return package.finish()


# -- catalogue -------------------------------------------------------------------

@dataclass(frozen=True)
class Entry:
    key: str
    family: str
    title: str
    build: object
    presets: dict = field(default_factory=dict)


def _sized(*specs) -> dict:
    return {label: values for label, values in specs}


def _die(side, power, thickness=0.2):
    return Die(width=side, depth=side, thickness=thickness, power=power)


CATALOG: dict[str, Entry] = {e.key: e for e in (
    Entry("QFN", "Leadframe", "Quad flat no-lead with exposed pad", qfn, _sized(
        ("3x3-16", dict(width=3, depth=3, pad_width=1.7, pad_depth=1.7, leads_per_side=4, die=_die(1.2, 0.3))),
        ("5x5-32", dict(width=5, depth=5, pad_width=3.4, pad_depth=3.4, leads_per_side=8)),
        ("7x7-48", dict(width=7, depth=7, pad_width=5.2, pad_depth=5.2, leads_per_side=12, die=_die(4, 1.5))))),
    Entry("QFP", "Leadframe", "Quad flat package, gull-wing leads", qfp, _sized(
        ("7x7-48", dict(body_width=7, body_depth=7, leads_per_side=12, pad_width=4, pad_depth=4, die=_die(3, 0.6, 0.28))),
        ("14x14-100", dict()),
        ("20x20-144", dict(body_width=20, body_depth=20, leads_per_side=36, pad_width=10, pad_depth=10, die=_die(8, 2.5, 0.28))))),
    Entry("SOIC", "Leadframe", "Small-outline, two sides", soic, _sized(
        ("SOIC-8", dict()),
        ("SOIC-16", dict(body_depth=9.9, leads_per_side=8)))),
    Entry("DPAK", "Power", "TO-252 / TO-263 power package", dpak, _sized(
        ("DPAK", dict()),
        ("D2PAK", dict(body_width=10.2, body_depth=9, body_height=4.4, tab_thickness=1.3, die=_die(5.5, 8))))),
    Entry("POWER_MODULE", "Power", "Dies on DBC/AMB ceramic and baseplate", power_module),
    Entry("WB-BGA", "Array", "Wire-bond ball grid array", wire_bond_bga, _sized(
        ("17x17", dict()),
        ("27x27", dict(width=27, depth=27, ball_pitch=1.0, ball_diameter=0.6, ball_height=0.45, die=_die(10, 4, 0.28))))),
    Entry("LGA", "Array", "Land grid array", lga),
    Entry("FCBGA", "Array", "Flip-chip BGA with lid", flip_chip_bga, _sized(
        ("27x27", dict()),
        ("45x45", dict(width=45, depth=45, substrate_thickness=1.4, substrate_copper=((0.8, 0.018),) * 10,
                       dies=(Die(width=20, depth=20, thickness=0.6, power=60),))))),
    Entry("FCCSP", "Chip-scale", "Flip-chip chip-scale package, molded", fc_csp),
    Entry("WLCSP", "Wafer level", "Wafer-level chip-scale package", wlcsp, _sized(
        ("2x2", dict(width=2, depth=2, power=0.2)), ("3x3", dict()), ("5x5", dict(width=5, depth=5, power=1.0)))),
    Entry("FANOUT", "Wafer level", "Fan-out wafer-level package", fan_out),
    Entry("STACKED", "Multi-die", "Wire-bonded die stack", stacked_die_bga),
    Entry("POP", "Multi-die", "Package-on-package", pop),
    Entry("SIP", "Multi-die", "System-in-package module", sip),
    Entry("2.5D", "Advanced", "Silicon interposer with logic and HBM", interposer_2p5d),
    Entry("2.5D-BRIDGE", "Advanced", "Embedded silicon bridge", bridge_2p5d),
    Entry("3D-IC", "Advanced", "Stacked dies with TSV, hybrid bond or microbump", stack_3d),
)}


def make(key: str, preset: str | None = None, **overrides) -> Package:
    """Build a package from the catalogue; keyword arguments override the preset."""
    if key not in CATALOG:
        raise KeyError(f"Unknown package '{key}'. Choose from: {', '.join(CATALOG)}")
    entry = CATALOG[key]
    if preset is not None and preset not in entry.presets:
        raise KeyError(f"{key} presets are: {', '.join(entry.presets) or 'none'}")
    return entry.build(**{**entry.presets.get(preset, {}), **overrides})


def describe() -> str:
    lines, family = [], None
    for entry in CATALOG.values():
        if entry.family != family:
            family = entry.family
            lines.append(f"\n{family}")
        presets = f"  [{', '.join(entry.presets)}]" if entry.presets else ""
        lines.append(f"  {entry.key:<13}{entry.title}{presets}")
    return "\n".join(lines).lstrip()


_COLOURS = {"Die": (0.20, 0.22, 0.28), "Metal": (0.80, 0.55, 0.30), "Solder": (0.70, 0.72, 0.75),
            "Encapsulant": (0.12, 0.12, 0.12), "Substrate": (0.15, 0.45, 0.25), "TIM": (0.55, 0.55, 0.85),
            "Ceramic": (0.90, 0.90, 0.85), "Die attach": (0.75, 0.70, 0.45), "Effective": (0.45, 0.60, 0.40),
            "Other": (0.6, 0.6, 0.6), "User": (0.6, 0.6, 0.6)}


def to_step(package: Package, path: str | Path) -> None:
    """Write the package as a coloured STEP assembly (millimetres), one body per part.

    Overlaps are trimmed the same way the mesher resolves them. Ball and bump
    arrays appear as their equivalent slabs.
    """
    import cadquery as cq

    materials = {**library(), **package.materials}
    boxes = []
    for index, solid in enumerate(package.solids):
        low = [v / MM for v in solid.origin]
        size = [v / MM for v in solid.size]
        boxes.append((solid, index, low, [a + b for a, b in zip(low, size)],
                      cq.Solid.makeBox(*size, cq.Vector(*low))))
    assembly = cq.Assembly(name=package.name)
    for solid, index, low, high, shape in boxes:
        for other, other_index, other_low, other_high, other_shape in boxes:
            above = (other.priority, other_index) > (solid.priority, index)
            touching = all(other_low[a] < high[a] - 1e-9 and other_high[a] > low[a] + 1e-9 for a in range(3))
            if above and touching:
                shape = shape.cut(other_shape)
        if not shape.Solids():
            continue
        material = materials[solid.material]
        assembly.add(cq.Workplane().add(shape.Solids()), name=solid.name,
                     color=cq.Color(*_COLOURS.get(material.category, (0.6, 0.6, 0.6))))
    write = getattr(assembly, "export", None) or assembly.save
    write(str(path))
