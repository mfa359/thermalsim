"""Solid materials and effective PCB conductivity.

Conductivity may be a single number or (kx, ky, kz) in W/mK. Values in the
built-in library are nominal handbook data for dry, typical electronics
materials, not lot-specific vendor data.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Material:
    name: str
    k: float | tuple[float, float, float]
    rho: float
    cp: float
    emissivity: float = 0.8
    resistivity: float | None = None  # ohm m at 20 C; None means not a conductor
    resistivity_alpha: float = 0.0  # 1/K

    def conductivity(self) -> tuple[float, float, float]:
        return as_conductivity(self.k)

    def validate(self) -> None:
        kx, ky, kz = self.conductivity()
        if min(kx, ky, kz) <= 0:
            raise ValueError(f"{self.name}: conductivity must be positive")
        if self.rho <= 0 or self.cp <= 0:
            raise ValueError(f"{self.name}: density and specific heat must be positive")
        if not 0 <= self.emissivity <= 1:
            raise ValueError(f"{self.name}: emissivity must be between 0 and 1")


def as_conductivity(k: float | tuple[float, float, float]) -> tuple[float, float, float]:
    if isinstance(k, (int, float)):
        value = float(k)
        return (value, value, value)
    if len(k) != 3:
        raise ValueError("Conductivity must be a number or (kx, ky, kz)")
    return (float(k[0]), float(k[1]), float(k[2]))


def pcb_conductivity(
    thickness: float,
    dielectric_k: float | tuple[float, float, float],
    copper_k: float,
    copper_layers: tuple[tuple[float, float], ...] | list[tuple[float, float]],
) -> tuple[float, float, float]:
    """Return (kx, ky, kz) for a homogenized PCB.

    Each copper layer is (coverage, foil thickness). Coverage is the copper
    area fraction. In-plane conductivity treats the layers as parallel paths.
    Through-plane conductivity treats them as series paths. Inside one foil
    layer, copper and dielectric share the area in parallel.
    """
    if thickness <= 0:
        raise ValueError("PCB thickness must be positive")
    if copper_k <= 0:
        raise ValueError("Copper conductivity must be positive")
    kx_d, ky_d, kz_d = as_conductivity(dielectric_k)
    t_cu = 0.0
    for coverage, foil in copper_layers:
        if not 0 <= coverage <= 1:
            raise ValueError("Copper coverage must be between 0 and 1")
        if foil <= 0:
            raise ValueError("Copper thickness must be positive")
        t_cu += foil
    if t_cu > thickness * (1 + 1e-9):
        raise ValueError("Copper thickness exceeds the board thickness")
    t_diel = thickness - t_cu
    ip_x = kx_d * t_diel
    ip_y = ky_d * t_diel
    r_z = 0.0 if t_diel == 0 else t_diel / kz_d
    for coverage, foil in copper_layers:
        k_layer_x = coverage * copper_k + (1.0 - coverage) * kx_d
        k_layer_y = coverage * copper_k + (1.0 - coverage) * ky_d
        k_layer_z = coverage * copper_k + (1.0 - coverage) * kz_d
        ip_x += k_layer_x * foil
        ip_y += k_layer_y * foil
        r_z += foil / k_layer_z
    return (ip_x / thickness, ip_y / thickness, thickness / r_z)


def default_library() -> dict[str, Material]:
    """Nominal electronics materials. Replace any entry on a project to override it."""
    items = [
        Material("aluminum_6061", 167.0, 2700.0, 896.0, 0.80, 3.99e-8, 0.0039),  # anodized
        Material("aluminum_polished", 200.0, 2700.0, 896.0, 0.05, 2.82e-8, 0.0039),
        Material("copper", 385.0, 8960.0, 385.0, 0.05, 1.72e-8, 0.0039),
        Material("fr4", (0.81, 0.81, 0.29), 1850.0, 1100.0, 0.90),
        Material("silicon", 148.0, 2330.0, 700.0, 0.70),
        Material("mold_compound", 0.9, 1900.0, 900.0, 0.92),
        Material("solder_sac", 58.0, 7400.0, 230.0, 0.40),
        Material("tim", 5.0, 2500.0, 1000.0, 0.90),
        Material("steel", 15.0, 8000.0, 500.0, 0.70),
        Material("plastic_abs", 0.18, 1050.0, 1400.0, 0.92),
        Material("ceramic_al2o3", 25.0, 3900.0, 780.0, 0.70),
        Material("air_solid", 0.026, 1.18, 1007.0, 0.0),
    ]
    return {item.name: item for item in items}
