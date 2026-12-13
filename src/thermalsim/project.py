"""Project: the cabinet, its parts, the mesh, and the solve."""

from __future__ import annotations

import numpy as np

from thermalsim.coldplate import ColdPlate
from thermalsim.export import write_vtk
from thermalsim.joule import Current, solve_current
from thermalsim.materials import Material, default_library
from thermalsim.mesh import Mesh, build_mesh
from thermalsim.objects import Block, Component, Fan, Solid
from thermalsim.results import SolveResult
from thermalsim.solver import solve_model


class Project:
    """An electronics model in a rectangular cabinet.

    Lengths are metres, power is watts, and temperatures on this object are
    Celsius. `ambient_c` is the room temperature. `max_cell` is the largest
    cell edge in metres; object faces are always grid lines, so boards and TIM
    layers stay one cell thick even when they are thinner than `max_cell`.
    """

    def __init__(
        self,
        size: tuple[float, float, float],
        *,
        ambient_c: float = 25.0,
        pressure: float = 101325.0,
        gravity: tuple[float, float, float] = (0.0, 0.0, -1.0),
        name: str = "project",
        max_cell: float = 0.005,
    ) -> None:
        if any(length <= 0 for length in size):
            raise ValueError("Cabinet size must be positive")
        self.name = name
        self.size = (float(size[0]), float(size[1]), float(size[2]))
        self.ambient_c = float(ambient_c)
        self.pressure = float(pressure)
        self.gravity = gravity
        self.max_cell = float(max_cell)
        self.materials: dict[str, Material] = default_library()
        self.objects: list[Solid] = []
        self.fans: list[Fan] = []
        self.currents: list[Current] = []
        self.current_results: dict = {}
        self.mesh: Mesh | None = None
        self.result: SolveResult | None = None

    def add(self, obj: Solid | Fan):
        obj.validate()
        names = [item.name for item in self.objects] + [fan.name for fan in self.fans]
        if obj.name in names:
            raise ValueError(f"Duplicate object name '{obj.name}'")
        if isinstance(obj, Fan):
            self.fans.append(obj)
        else:
            self._require_inside(obj)
            self.objects.append(obj)
        self.mesh = None
        self.result = None
        return obj

    def add_current(self, current: Current) -> Current:
        """Add a DC current path; its Joule loss is solved together with temperature."""
        current.validate()
        if any(item.name == current.name for item in self.currents):
            raise ValueError(f"Duplicate current name '{current.name}'")
        self.currents.append(current)
        self.result = None
        return current

    def add_cabinet_walls(
        self,
        thickness: float,
        material: str = "aluminum_6061",
        name: str = "wall",
    ) -> list[Block]:
        """Six slabs that form a closed cabinet shell. Corners are not doubled."""
        if thickness <= 0:
            raise ValueError("Wall thickness must be positive")
        length, width, height = self.size
        if min(length, width, height) <= 2.0 * thickness:
            raise ValueError("Walls are too thick for this cabinet")
        specs = (
            ("bottom", (0.0, 0.0, 0.0), (length, width, thickness)),
            ("top", (0.0, 0.0, height - thickness), (length, width, thickness)),
            ("xmin", (0.0, 0.0, thickness), (thickness, width, height - 2.0 * thickness)),
            ("xmax", (length - thickness, 0.0, thickness), (thickness, width, height - 2.0 * thickness)),
            ("ymin", (thickness, 0.0, thickness), (length - 2.0 * thickness, thickness, height - 2.0 * thickness)),
            ("ymax", (thickness, width - thickness, thickness), (length - 2.0 * thickness, thickness, height - 2.0 * thickness)),
        )
        return [
            self.add(Block(f"{name}_{label}", origin, wall_size, material, priority=10))
            for label, origin, wall_size in specs
        ]

    def solve(
        self,
        *,
        air: str = "ambient",
        convection: str | tuple = "auto",
        radiation: bool = True,
        mass_flow: float | None = None,
        volume_flow: float | None = None,
        inlet_c: float | None = None,
        dirichlet_sides: dict[str, float] | None = None,
        max_cell: float | None = None,
        max_iter: int = 40,
        tol: float = 0.02,
        relaxation: float = 0.5,
        mode: str = "steady",
        dt: float | None = None,
        t_end: float | None = None,
        initial_c: float | None = None,
        store_fields: bool = False,
        verbose: bool = False,
    ) -> SolveResult:
        """Solve steady or transient temperatures.

        air='ambient' holds the surrounding air at the room temperature. Use
        this for a board in a large room. air='enclosure' adds one well-mixed
        air temperature. That air is heated by the parts and, when a fan or
        mass_flow is set, cooled by the air leaving the cabinet.

        convection='auto' uses natural, forced, and mixed correlations.
        convection=('fixed', h) sets every exposed face to h in W/m^2K.

        dirichlet_sides fixes domain-boundary faces, in Celsius, for example
        {'-z': 25.0}. mode='transient' needs dt and t_end in seconds.
        """
        if mode not in ("steady", "transient"):
            raise ValueError("mode must be 'steady' or 'transient'")
        if len(self.fans) > 1:
            raise ValueError("This solver accepts one fan. Combine extra fans into one curve.")
        self._validate_network_parts()
        sides = _dirichlet_kelvin(dirichlet_sides)
        self.mesh = build_mesh(
            self.size,
            self._raster_solids(),
            self.materials,
            max_cell=self.max_cell if max_cell is None else max_cell,
            gravity=self.gravity,
            dirichlet_sides=sides,
        )
        ambient = self.ambient_c + 273.15
        inlet = ambient if inlet_c is None else inlet_c + 273.15
        initial = None if initial_c is None else initial_c + 273.15
        components = [obj for obj in self.objects if isinstance(obj, Component)]
        if self.currents and mode == "transient":
            raise ValueError("Current paths are supported in steady solves only")
        options = dict(
            components=components,
            fan=self.fans[0] if self.fans else None,
            domain=self.size,
            ambient=ambient,
            pressure=self.pressure,
            air_mode=air,
            convection=convection,
            radiation=radiation,
            mass_flow=mass_flow,
            volume_flow=volume_flow,
            t_inlet=inlet,
            max_iter=max_iter,
            tol=tol,
            relaxation=relaxation,
            dt=dt if mode == "transient" else None,
            t_end=t_end if mode == "transient" else None,
            initial=initial,
            store_fields=store_fields,
            verbose=verbose,
            sinks=self._coolant_sinks(self.mesh),
        )
        if not self.currents:
            self.result = solve_model(self.mesh, **options)
            return self.result
        self.result = self._solve_with_currents(options, ambient, tol, max_iter)
        return self.result

    def _solve_with_currents(self, options, ambient, tol, max_iter):
        base = self.mesh.power.copy()
        temperature = np.full(self.mesh.shape, ambient)
        previous = None
        for _ in range(max_iter):
            self.current_results = {
                c.name: solve_current(self.mesh, self.materials, c, temperature) for c in self.currents
            }
            self.mesh.power = base + sum(s.power for s in self.current_results.values())
            result = solve_model(self.mesh, **options)
            temperature = result.temperature
            solid = self.mesh.dof >= 0
            change = np.inf if previous is None else np.max(np.abs(temperature[solid] - previous[solid]))
            previous = temperature
            if change < tol:
                return result
            if np.nanmax(temperature) > 2000.0:
                break
        result.converged = False
        return result

    def _coolant_sinks(self, mesh: Mesh) -> list:
        sinks = []
        for index, source in enumerate(mesh.sources):
            if not isinstance(source, ColdPlate):
                continue
            mask = mesh.object_id == index
            if not np.any(mask):
                raise RuntimeError(f"{source.name}: the cold plate has no mesh cells")
            volume = mesh.cell_volume[mask]
            share = source.performance()["conductance"] * volume / volume.sum()
            sinks.append((mesh.dof[mask], share, source.inlet_c + 273.15))
        return sinks

    def write_vtk(self, path: str) -> None:
        if self.mesh is None or self.result is None:
            raise RuntimeError("Solve the project before writing a VTK file")
        write_vtk(path, self.mesh, self.result)

    def _raster_solids(self) -> list[Solid]:
        solids = []
        for obj in self.objects:
            if isinstance(obj, Component) and not obj.include_body:
                continue
            solids.append(obj)
        return solids

    def _validate_network_parts(self) -> None:
        for obj in self.objects:
            if isinstance(obj, Component) and not obj.include_body:
                if obj.theta_jc is None and obj.theta_jb is None:
                    raise ValueError(f"{obj.name}: a part without a body needs theta_jc or theta_jb")

    def _require_inside(self, obj: Solid) -> None:
        tolerance = 1e-9
        for index, (start, length, limit) in enumerate(
            zip(obj.origin, obj.size, self.size)
        ):
            if start < -tolerance or start + length > limit + tolerance:
                axis = "xyz"[index]
                raise ValueError(f"{obj.name} extends outside the cabinet on {axis}")


def _dirichlet_kelvin(sides: dict[str, float] | None) -> dict[str, float] | None:
    if not sides:
        return None
    allowed = {"+x", "-x", "+y", "-y", "+z", "-z"}
    unknown = set(sides) - allowed
    if unknown:
        raise ValueError(f"dirichlet_sides keys must be faces like '-z', not {sorted(unknown)}")
    return {face: temperature + 273.15 for face, temperature in sides.items()}
