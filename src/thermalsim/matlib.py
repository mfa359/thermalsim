"""Thermal material library for IC packaging and small boards.

Values are TYPICAL room-temperature handbook and datasheet figures, meant for
early design. They are not vendor-specific, not certified, and not taken from
any commercial database. Replace them with supplier data for sign-off.

k is in W/mK (in-plane x, y and through-plane z when anisotropic), density in
kg/m^3, specific heat in J/kgK. k_exponent gives temperature dependence
k(T) = k(298 K) * (T / 298)^k_exponent. k_range is the spread you can expect
between products, useful for sensitivity sweeps.
"""

from __future__ import annotations

from thermalsim.materials import Material

# name, category, k, rho, cp, emissivity, resistivity(ohm m), alpha, k_exponent, k_range, note
_ROWS = [
    # -- semiconductors
    ("silicon", "Die", 148, 2330, 700, 0.70, None, 0, -1.30, (130, 150), "Lightly doped; heavy doping lowers k"),
    ("silicon_carbide", "Die", 370, 3210, 690, 0.80, None, 0, -1.29, (300, 450), "4H-SiC"),
    ("gallium_nitride", "Die", 150, 6150, 490, 0.80, None, 0, -1.40, (130, 230), "Bulk GaN; thin epi is lower"),
    ("gallium_arsenide", "Die", 46, 5320, 330, 0.80, None, 0, -1.25, (44, 55), ""),
    ("indium_phosphide", "Die", 68, 4810, 310, 0.80, None, 0, -1.40, (65, 70), ""),
    ("germanium", "Die", 60, 5320, 320, 0.70, None, 0, -1.25, (58, 65), ""),
    ("diamond_cvd", "Die", 1800, 3520, 510, 0.70, None, 0, -1.0, (1000, 2200), "Heat spreader grade"),
    ("sapphire", "Die", 35, 3980, 760, 0.70, None, 0, -1.1, (30, 42), ""),
    # -- die attach and interconnect
    ("die_attach_epoxy", "Die attach", 2.0, 3000, 800, 0.90, None, 0, 0, (0.8, 6), "Silver-filled epoxy"),
    ("die_attach_epoxy_high_k", "Die attach", 20, 4500, 500, 0.80, None, 0, 0, (10, 30), ""),
    ("die_attach_film", "Die attach", 0.3, 1200, 1100, 0.90, None, 0, 0, (0.2, 1.0), "Non-conductive DAF"),
    ("sintered_silver", "Die attach", 200, 8500, 235, 0.10, 3.0e-8, 0.0038, 0, (120, 250), "Porosity dependent"),
    ("solder_sac", "Solder", 58, 7400, 230, 0.40, 1.3e-7, 0.0042, 0, (55, 64), "SnAgCu (SAC305)"),
    ("solder_snpb", "Solder", 50, 8400, 180, 0.40, 1.45e-7, 0.0042, 0, (48, 52), "63Sn37Pb"),
    ("solder_high_pb", "Solder", 35, 11000, 130, 0.40, 2.0e-7, 0.0040, 0, (30, 36), "95Pb5Sn"),
    ("solder_ausn", "Solder", 57, 14500, 150, 0.20, 1.6e-7, 0.0030, 0, (55, 59), "80Au20Sn"),
    ("indium", "Solder", 82, 7310, 233, 0.10, 8.4e-8, 0.0047, 0, (80, 86), "Also used as TIM1"),
    # -- thermal interface materials (bulk k; set contact resistance separately)
    ("tim", "TIM", 5.0, 2500, 1000, 0.90, None, 0, 0, (1, 8), "Generic TIM"),
    ("tim_grease", "TIM", 3.5, 2500, 900, 0.90, None, 0, 0, (1, 8), "Thermal grease"),
    ("tim_gel", "TIM", 3.0, 2800, 900, 0.90, None, 0, 0, (1.5, 7), "Cured gel, common TIM1"),
    ("tim_phase_change", "TIM", 2.5, 2200, 1000, 0.90, None, 0, 0, (0.7, 5), ""),
    ("tim_gap_pad", "TIM", 3.0, 3000, 1000, 0.90, None, 0, 0, (1, 12), "Board-level gap filler"),
    ("tim_adhesive", "TIM", 1.0, 2000, 1000, 0.90, None, 0, 0, (0.5, 2), "Thermal tape or glue"),
    ("graphite_sheet", "TIM", (700, 700, 10), 1900, 710, 0.85, None, 0, 0, (300, 1500), "Pyrolytic graphite spreader"),
    # -- encapsulants and underfill
    ("mold_compound", "Encapsulant", 0.9, 1900, 900, 0.92, None, 0, 0, (0.6, 1.2), "Standard epoxy mold"),
    ("mold_compound_high_k", "Encapsulant", 3.0, 2200, 800, 0.92, None, 0, 0, (2, 7), ""),
    ("underfill", "Encapsulant", 0.6, 1700, 1000, 0.90, None, 0, 0, (0.3, 1.5), "Silica-filled capillary underfill"),
    ("silicone_encapsulant", "Encapsulant", 0.2, 1100, 1400, 0.90, None, 0, 0, (0.15, 2), "Glob top or potting"),
    # -- substrate, board and wafer-level dielectrics
    ("fr4", "Substrate", (0.81, 0.81, 0.29), 1850, 1100, 0.90, None, 0, 0, (0.25, 0.9), "Laminate without copper"),
    ("bt_laminate", "Substrate", (0.7, 0.7, 0.35), 1900, 1100, 0.90, None, 0, 0, (0.3, 0.8), "BT core without copper"),
    ("abf_film", "Substrate", 0.2, 1500, 1200, 0.90, None, 0, 0, (0.18, 0.7), "Build-up film"),
    ("solder_mask", "Substrate", 0.2, 1400, 1100, 0.90, None, 0, 0, (0.18, 0.3), ""),
    ("polyimide", "Substrate", 0.2, 1420, 1090, 0.90, None, 0, 0, (0.12, 0.35), "RDL or flex dielectric"),
    ("rogers_4350b", "Substrate", 0.69, 1860, 900, 0.90, None, 0, 0, (0.62, 0.72), "RF laminate"),
    ("glass", "Substrate", 1.1, 2500, 750, 0.90, None, 0, 0, (0.8, 1.4), "Glass core or interposer"),
    ("silicon_dioxide", "Substrate", 1.4, 2200, 730, 0.80, None, 0, 0, (1.0, 1.4), "Thermal oxide"),
    # -- ceramics
    ("ceramic_al2o3", "Ceramic", 25, 3900, 780, 0.70, None, 0, -1.0, (20, 30), "96 % alumina"),
    ("ceramic_aln", "Ceramic", 170, 3260, 740, 0.80, None, 0, -1.0, (140, 220), ""),
    ("ceramic_si3n4", "Ceramic", 80, 3200, 700, 0.80, None, 0, -0.5, (60, 90), "Substrate grade"),
    ("ceramic_beo", "Ceramic", 250, 2900, 1000, 0.70, None, 0, -1.0, (220, 300), "Toxic if machined"),
    ("ceramic_ltcc", "Ceramic", 3.0, 3100, 750, 0.80, None, 0, 0, (2, 5), ""),
    # -- metals and composites
    ("copper", "Metal", 385, 8960, 385, 0.05, 1.72e-8, 0.0039, 0, (340, 400), "Pure or plated copper"),
    ("copper_oxidised", "Metal", 385, 8960, 385, 0.65, 1.72e-8, 0.0039, 0, (340, 400), "Dull surface"),
    ("leadframe_c194", "Metal", 260, 8900, 385, 0.30, 2.65e-8, 0.0030, 0, (250, 265), "Copper-iron leadframe"),
    ("leadframe_c7025", "Metal", 170, 8820, 385, 0.30, 4.3e-8, 0.0025, 0, (150, 190), "Cu-Ni-Si leadframe"),
    ("alloy42", "Metal", 15, 8100, 500, 0.40, 5.7e-7, 0.0012, 0, (12, 16), "Fe-Ni leadframe"),
    ("kovar", "Metal", 17, 8360, 440, 0.40, 4.9e-7, 0.0015, 0, (16, 18), "Hermetic packages"),
    ("aluminum_6061", "Metal", 167, 2700, 896, 0.80, 3.99e-8, 0.0039, 0, (150, 170), "Anodised"),
    ("aluminum_polished", "Metal", 200, 2700, 896, 0.05, 2.82e-8, 0.0039, 0, (167, 230), "Bare"),
    ("gold", "Metal", 317, 19300, 129, 0.03, 2.44e-8, 0.0034, 0, (300, 318), "Bond wire"),
    ("silver", "Metal", 420, 10500, 235, 0.03, 1.59e-8, 0.0038, 0, (400, 429), ""),
    ("nickel", "Metal", 90, 8900, 444, 0.10, 7.0e-8, 0.0060, 0, (60, 91), "Lid plating or barrier"),
    ("nickel_plated_copper", "Metal", 370, 8960, 385, 0.15, 1.8e-8, 0.0039, 0, (340, 390), "Typical lid"),
    ("tungsten", "Metal", 170, 19300, 134, 0.10, 5.6e-8, 0.0045, 0, (160, 175), ""),
    ("molybdenum", "Metal", 138, 10220, 250, 0.10, 5.3e-8, 0.0046, 0, (135, 140), ""),
    ("copper_tungsten", "Metal", 185, 17000, 160, 0.20, 3.4e-8, 0.0030, 0, (170, 210), "10-20 % Cu"),
    ("copper_moly", "Metal", 170, 10000, 280, 0.20, 3.4e-8, 0.0030, 0, (160, 200), "30 % Cu"),
    ("alsic", "Metal", 180, 3000, 750, 0.40, None, 0, 0, (160, 220), "Al-SiC composite lid or baseplate"),
    ("steel", "Metal", 15, 8000, 500, 0.70, None, 0, 0, (14, 17), "Stainless 304"),
    # -- other
    ("plastic_abs", "Other", 0.18, 1050, 1400, 0.92, None, 0, 0, (0.15, 0.35), "Housing"),
    ("air_solid", "Other", 0.026, 1.18, 1007, 0.0, None, 0, 0, (0.024, 0.03), "Trapped still air or void"),
]


def library() -> dict[str, Material]:
    return {
        name: Material(name, k, rho, cp, emissivity, resistivity, alpha,
                       category=category, k_exponent=exponent, k_range=spread, note=note)
        for name, category, k, rho, cp, emissivity, resistivity, alpha, exponent, spread, note in _ROWS
    }


def categories() -> list[str]:
    return list(dict.fromkeys(row[1] for row in _ROWS))


def find(text: str = "", category: str | None = None, min_k: float = 0.0, materials=None) -> list[Material]:
    """Search the library (or `materials`) by name or note, category and minimum through-plane k."""
    text = text.lower()
    found = [
        m for m in (materials or library()).values()
        if (text in m.name.lower() or text in m.note.lower())
        and (category is None or m.category == category)
        and m.conductivity()[2] >= min_k
    ]
    return sorted(found, key=lambda m: (m.category, m.name))
