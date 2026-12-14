"""Project: the cabinet, its parts, the mesh, and the solve."""

from __future__ import annotations

import copy

import numpy as np

from thermalsim.coldplate import ColdPlate
from thermalsim.export import write_vtk
from thermalsim.joule import Current, solve_current
from thermalsim.materials import Material, default_library
from thermalsim.mesh import Mesh, build_mesh
from thermalsim.objects import Block, Component, Fan, Opening, Solid
from thermalsim.results import SolveResult
from thermalsim.solver import face_arrays, solve_model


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
        self.refinements: list = []
        self.held: list = []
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

    def refine(self, box: tuple, cell: float) -> None:
        """Use cells no larger than `cell` inside box ((x0, y0, z0), (x1, y1, z1))."""
        if cell <= 0:
            raise ValueError("Refinement cell size must be positive")
        self.refinements.append((box, float(cell)))

    def hold_temperature(self, name: str, celsius: float, *, outside=None) -> None:
        """Hold an object's cells at a temperature, like an ideal cold plate.

        outside ((x0, y0), (x1, y1)) restricts this to cells outside that rectangle.
        """
        self.held.append((name, float(celsius), outside))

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
        temperature_dependent: bool = True,
        progress=None,
        stop=None,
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

        progress(iteration, max_change_k, time_s) runs after a steady iteration
        (time_s is None) or completed time step. A true stop() raises
        concurrent.futures.CancelledError at an iteration boundary.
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
            refinements=self.refinements,
        )
        self.result = None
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
            progress=progress,
            stop=stop,
            sinks=self._coolant_sinks(self.mesh) + self._held_sinks(self.mesh),
        )
        varying = temperature_dependent and any(
            self.materials[o.material].k_exponent for o in self.mesh.sources
            if o.material in self.materials
        )
        if varying and mode == "steady":
            self.result = self._solve_varying_k(options, ambient, tol, max_iter)
        elif self.currents:
            self.result = self._solve_with_currents(options, ambient, tol, max_iter)
        else:
            self.result = solve_model(self.mesh, **options)
        return self.result

    def with_air(self, around: float, below: float, above: float) -> Project:
        """A copy of this project in a cabinet with this much extra air (metres) on each side."""
        if min(around, below, above) < 0:
            raise ValueError("The added air must not be negative")
        shift = (around, around, below)

        def moved(item):
            item = copy.copy(item)
            item.origin = tuple(float(v + s) for v, s in zip(item.origin, shift))
            return item

        def point(values):
            return tuple(float(v + s) for v, s in zip(values, shift))

        other = copy.copy(self)
        other.size = (self.size[0] + 2 * around, self.size[1] + 2 * around, self.size[2] + below + above)
        other.objects = [moved(item) for item in self.objects]
        other.fans = [moved(item) for item in self.fans]
        other.refinements = [((point(low), point(high)), cell) for (low, high), cell in self.refinements]
        other.held = [(name, celsius, None if outside is None else tuple(point(p) for p in outside))
                      for name, celsius, outside in self.held]
        other.mesh = other.result = None
        return other

    def solve_flow(
        self,
        *,
        sides: dict | None = None,
        turbulence: str = "zero-equation",
        radiation: bool = True,
        max_cell: float | None = None,
        max_iter: int = 600,
        tol: float = 1e-3,
        outside_h: float = 0.0,
        dirichlet_sides: dict[str, float] | None = None,
        progress=None,
        stop=None,
        scheme: str = "hybrid",
        dt: float | None = None,
        t_end: float | None = None,
    ) -> SolveResult:
        """Solve airflow and temperatures together (CFD) inside the cabinet.

        sides maps cabinet faces to 'open', 'wall', 'symmetry' or ('inlet', m/s);
        faces left out are walls. Without sides every face is open, as for a part
        standing in a large room. outside_h cools the outside of wall faces where
        a solid touches them. See thermalsim.cfd for the rest.
        """
        from thermalsim import cfd

        if self.currents:
            raise ValueError("Current paths are not supported with airflow yet")
        self._validate_network_parts()
        self.mesh = build_mesh(
            self.size,
            self._raster_solids(),
            self.materials,
            max_cell=self.max_cell if max_cell is None else max_cell,
            gravity=self.gravity,
            refinements=self.refinements,
        )
        self.result = None
        self.result = cfd.solve_flow(
            self.mesh,
            sides={side: "open" for side in cfd.SIDES} if sides is None else sides,
            ambient=self.ambient_c + 273.15,
            pressure=self.pressure,
            gravity=self.gravity,
            fans=self.fans,
            openings=[item for item in self.objects if isinstance(item, Opening)],
            components=[item for item in self.objects if isinstance(item, Component)],
            turbulence=turbulence,
            radiation=radiation,
            outside_h=outside_h,
            side_temperature=_dirichlet_kelvin(dirichlet_sides),
            sinks=self._coolant_sinks(self.mesh) + self._held_sinks(self.mesh),
            max_iter=max_iter,
            tol=tol,
            progress=progress,
            stop=stop,
            scheme=scheme,
            dt=dt,
            t_end=t_end,
        )
        return self.result

    def _solve_varying_k(self, options, ambient, tol, max_iter):
        """Repeat the solve, updating k(T) cell by cell, until temperatures settle."""
        mesh = self.mesh
        base = (mesh.kx.copy(), mesh.ky.copy(), mesh.kz.copy())
        exponent = np.zeros(mesh.shape)
        for index, source in enumerate(mesh.sources):
            if source.material in self.materials:
                exponent[mesh.object_id == index] = self.materials[source.material].k_exponent
        faces = face_arrays(mesh)
        half = faces.k_over_half.copy()
        cell_of = np.zeros((mesh.n_dof, 3), dtype=int)
        cell_of[mesh.dof[mesh.dof >= 0]] = np.argwhere(mesh.dof >= 0)
        previous = None
        for _ in range(max_iter):
            if self.currents:
                result = self._solve_with_currents(options, ambient, tol, max_iter)
            else:
                result = solve_model(mesh, **options)
            solid = mesh.dof >= 0
            temperature = result.temperature
            if previous is not None and np.max(np.abs(temperature[solid] - previous)) < tol:
                return result
            previous = temperature[solid].copy()
            factor = np.ones(mesh.shape)
            factor[solid] = (np.clip(temperature[solid], 150.0, 900.0) / 298.15) ** exponent[solid]
            mesh.kx, mesh.ky, mesh.kz = (k * factor for k in base)
            faces.k_over_half = half * factor[tuple(cell_of[faces.dof].T)]
        result.converged = False
        return result

    def _held_sinks(self, mesh: Mesh) -> list:
        sinks = []
        names = [source.name for source in mesh.sources]
        x = 0.5 * (mesh.x_edges[:-1] + mesh.x_edges[1:])
        y = 0.5 * (mesh.y_edges[:-1] + mesh.y_edges[1:])
        for name, celsius, outside in self.held:
            mask = mesh.object_id == names.index(name)
            if outside is not None:
                (x0, y0), (x1, y1) = outside
                inner = ((x > x0) & (x < x1))[:, None] & ((y > y0) & (y < y1))[None, :]
                mask = mask & ~inner[:, :, None]
            if not mask.any():
                raise RuntimeError(f"{name}: no cells to hold at a temperature")
            # A conductance far above any conduction path makes these cells isothermal.
            share = 1e5 * mesh.cell_volume[mask] / mesh.cell_volume[mask].sum()
            sinks.append((mesh.dof[mask], share, celsius + 273.15))
        return sinks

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
