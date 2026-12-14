"""Desktop and script studies built on the public Project solvers.

Study dimensions are in millimetres, temperatures in Celsius. An independent
project per case prevents parameter sweeps from compounding edits. Keep only
the last field in memory, but retain every case's temperatures and diagnostics.
"""
from __future__ import annotations

import csv
import math
from concurrent.futures import CancelledError
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from thermalsim import MM, Fan, FanCurve, Project
from thermalsim.joule import Current
from thermalsim.objects import Opening

MODES = {
    "thermal": "Thermal · still air",
    "forced": "Thermal · forced air",
    "fixed_h": "Thermal · fixed convection",
    "bottom": "Thermal · cold bottom",
    "fan": "Thermal · fan enclosure",
    "enclosure": "Thermal · existing enclosure",
    "cfd": "CFD · open room",
    "cfd_forced": "CFD · forced air",
    "cfd_box": "CFD · sealed box",
    "cfd_vents": "CFD · vented box",
    "cfd_fan": "CFD · fan and vent",
}
PARAMETERS = {"": "Single run", "cell_mm": "Mesh size (mm)", "ambient_c": "Ambient (°C)",
              "power_w": "Part power (W)", "speed": "Air speed (m/s)", "h": "Convection (W/m²K)",
              "fan_lps": "Fan flow (L/s)", "amps": "Current (A)"}


@dataclass(frozen=True)
class Settings:
    mode: str = "thermal"
    ambient_c: float = 25
    cell_mm: float = 2
    radiation: bool = True
    duration: float = 0
    dt: float = 1
    speed: float = 1
    h: float = 10
    bottom_c: float = 25
    air_mm: float = 10
    vent_pct: float = 25
    fan_lps: float = 2
    fan_pa: float = 20
    system_k: float = 8e5
    turbulence: str = "zero-equation"
    scheme: str = "hybrid"
    iterations: int = 600
    monitor: str = ""
    local_mm: float = 0
    amps: float = 0
    current_axis: str = "x"
    parameter: str = ""
    values: tuple[float, ...] = ()

    @property
    def cfd(self):
        return self.mode.startswith("cfd")

    def validate(self):
        for key, value in asdict(self).items():
            if isinstance(value, (float, int)) and not math.isfinite(value):
                raise ValueError(f"{key} must be a finite number.")
        if self.mode not in MODES or self.parameter not in PARAMETERS:
            raise ValueError("Choose a supported solver and parameter.")
        if self.turbulence not in ("laminar", "zero-equation", "k-epsilon") or self.scheme not in ("hybrid", "second"):
            raise ValueError("Check turbulence and differencing scheme.")
        if self.current_axis not in ("x", "y", "z"):
            raise ValueError("Choose an axis for the current.")
        if self.ambient_c <= -273.15 or self.bottom_c <= -273.15:
            raise ValueError("Temperatures must exceed absolute zero.")
        if min(self.duration, self.system_k, self.local_mm, self.air_mm, self.amps) < 0:
            raise ValueError("Time, system loss, mesh size, air margin and current cannot be negative.")
        if min(self.dt, self.cell_mm, self.h, self.speed, self.fan_pa, self.fan_lps, self.iterations) <= 0:
            raise ValueError("Use positive values for cell size, time step, cooling and iteration settings.")
        if not 0 < self.vent_pct <= 100 or int(self.iterations) != self.iterations:
            raise ValueError("Use a vent area up to 100% and a whole iteration count.")
        if self.duration:
            steps = self.duration / self.dt
            if steps < 1 or not math.isclose(steps, round(steps), abs_tol=1e-9, rel_tol=0):
                raise ValueError("Duration must be a whole multiple of the time step.")
        if (self.local_mm or self.amps or self.parameter in ("power_w", "amps")) and not self.monitor:
            raise ValueError("Choose a monitored part first.")
        if (self.amps or self.parameter == "amps") and (self.duration or self.cfd):
            raise ValueError("DC current is available for steady thermal studies only.")
        modes = {"speed": ("forced", "cfd_forced"), "h": ("fixed_h", "cfd_box", "cfd_vents", "cfd_fan"),
                 "fan_lps": ("fan", "cfd_fan")}
        if self.parameter in modes and self.mode not in modes[self.parameter]:
            raise ValueError("Choose a cooling mode that uses this parameter.")
        if self.parameter and (not self.values or not all(math.isfinite(v) for v in self.values)):
            raise ValueError("Enter a comma-separated list of finite sweep values.")


@dataclass
class StudyResult:
    project: Project | None
    cases: list[dict]
    cancelled: bool = False

    def summary(self):
        lines = []
        if self.cancelled:
            lines.append("Stopped. Only completed cases appear below.")
        for row in self.cases:
            if "error" in row:
                lines.append(f"{row['label']}   Failed — {row['error']}")
            else:
                lines.append(f"{row['label']}   {row['status']}   Peak {row['peak_c']:.2f} °C   "
                             f"Balance {row['residual_w']:.3g} W   {row['cells']:,} cells")
        if any(r.get("parameter") == "cell_mm" for r in self.cases):
            lines.append("Compare the change in peak temperature between successive grids. "
                         "Check actual cell counts and refine the monitored region as needed.")
        if self.project is not None:
            lines.append("\nLast solved case")
            lines.append(self.project.result.summary())
        return "\n".join(lines)

    def export_csv(self, path):
        if not self.cases:
            raise ValueError("Run a study before exporting.")
        fields = list(dict.fromkeys(key for row in self.cases for key in row))
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(self.cases)

    def export_history(self, path):
        if self.project is None or self.project.result.times is None:
            raise ValueError("Run a transient study first.")
        r = self.project.result
        traces = {f"Mean {n} (°C)": v - 273.15 for n, v in (r.object_mean_history or {}).items()}
        traces.update({f"Junction {n} (°C)": v - 273.15 for n, v in (r.junction_history or {}).items()})
        if r.air_history is not None and np.isfinite(r.air_history).all():
            traces["Air (°C)"] = r.air_history - 273.15
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.writer(stream)
            writer.writerow(["Time (s)", *traces])
            writer.writerows(zip(r.times, *traces.values(), strict=True))


def _setup(base, s, value, *, preview=False):
    # with_air shifts copied objects, cabinet controls and refinement boxes together.
    pad = s.air_mm * MM if s.cfd else 0
    p = base.with_air(pad, pad, pad)
    p.currents = list(base.currents)
    p.current_results = {}
    p.max_cell = s.cell_mm * MM
    p.ambient_c = s.ambient_c
    if s.monitor:
        obj = next((o for o in p.objects if o.name == s.monitor and not isinstance(o, Opening)), None)
        if obj is None:
            raise ValueError(f"Monitored part {s.monitor} is missing.")
        if s.local_mm:
            upper = tuple(a + b for a, b in zip(obj.origin, obj.size))
            p.refine((obj.origin, upper), s.local_mm * MM)
        if s.parameter == "power_w":
            if value < 0:
                raise ValueError("Part power cannot be negative.")
            obj.power = value
        if s.amps:
            p.add_current(Current("study_dc", (obj.name,), s.amps, (obj.name, "-" + s.current_axis),
                                  (obj.name, "+" + s.current_axis)))
    if not preview and not any(o.power for o in p.objects) and not p.currents and not p.held and s.mode != "bottom":
        if s.parameter not in ("power_w", "amps"):
            raise ValueError("Assign power to a part, or specify a DC current.")
    if p.currents and (s.cfd or s.duration):
        raise ValueError("A project with DC currents requires a steady thermal study.")
    if p.fans and s.mode in ("fan", "cfd_fan", "forced", "thermal"):
        raise ValueError("The project already has a fan. Choose Thermal · existing enclosure to retain its curve.")
    options = dict(radiation=s.radiation)
    if s.duration:
        options.update(dt=s.dt, t_end=s.duration)
    if s.cfd:
        options.update(turbulence=s.turbulence, scheme=s.scheme, max_iter=int(s.iterations))
    elif s.duration:
        options["mode"] = "transient"

    if s.mode == "forced":
        options["volume_flow"] = s.speed * p.size[1] * p.size[2]
    elif s.mode == "fixed_h":
        options["convection"] = ("fixed", s.h)
    elif s.mode == "bottom":
        if not any(abs(o.origin[2]) < 1e-12 and not isinstance(o, Opening) for o in p.objects):
            raise ValueError("Cold bottom needs a solid touching the cabinet floor (z = 0).")
        options["dirichlet_sides"] = {"-z": s.bottom_c}
    elif s.mode == "fan":
        p.add(Fan("study_fan", FanCurve(p0=s.fan_pa, qmax=s.fan_lps * 1e-3), system_k=s.system_k))
        options["air"] = "enclosure"
    elif s.mode == "enclosure":
        options["air"] = "enclosure"
    elif s.mode == "cfd_forced":
        options["sides"] = {"-x": ("inlet", s.speed), "+x": "open", "-y": "symmetry",
                            "+y": "symmetry", "-z": "symmetry", "+z": "symmetry"}
    elif s.mode in ("cfd_box", "cfd_vents", "cfd_fan"):
        options.update(sides={}, outside_h=s.h)
        if s.mode != "cfd_box":
            _vents(p, s, pad)
    # Avoid allocating huge axis arrays on millimetre/metre input mistakes.
    if any(n / p.max_cell > 400_000 for n in p.size):
        raise ValueError("Requested mesh is too fine. Increase the maximum cell size.")
    for (low, high), cell in p.refinements:
        if any((a - b) / cell > 400_000 for a, b in zip(high, low)):
            raise ValueError("Local mesh is too fine. Increase the local cell size.")
    return p, options


def preview_project(base, settings):
    """Prepare the exact domain of the first requested case, even before assigning power."""
    settings.validate()
    key = settings.parameter
    value = settings.values[0] if key else None
    case = replace(settings, **{key: value}) if key and key != "power_w" else settings
    case.validate()
    return _setup(base, case, value, preview=True)[0]


def _vents(p, s, pad):
    if pad <= 0:
        raise ValueError("Add air around the model before adding vents.")
    x, y, z = p.size
    scale = math.sqrt(s.vent_pct / 100)
    corner = (y * (1 - scale) / 2, z * (1 - scale) / 2)
    size = (min(p.max_cell, pad), y * scale, z * scale)
    p.add(Opening("study_inlet", (0, *corner), size))
    p.add(Opening("study_outlet", (x - size[0], *corner), size))
    if s.mode == "cfd_fan":
        curve = FanCurve(p0=s.fan_pa, qmax=s.fan_lps * 1e-3)
        p.add(Fan("study_fan", curve, axis="+x", origin=(0, *corner), size=(1e-7, *size[1:])))


def _record(p, s):
    r = p.result
    observed = {name: stat.maximum for name, stat in r.objects.items()}
    missing = [o.name for o in p.objects if o.power and o.name not in observed and o.name not in r.junctions]
    if missing:
        raise ValueError("No mesh cells for powered parts " + ", ".join(missing) + ". Check overlaps and mesh size.")
    for name, temperature in r.junctions.items():
        observed[name] = max(temperature, observed.get(name, -math.inf))
    if not observed or not np.isfinite(list(observed.values()) + [r.balance_w]).all():
        raise ValueError("No finite solid temperatures or energy balance. Check boundaries and mesh.")
    warning = abs(r.balance_w) > 0.01 * abs(r.power_w) + 1e-9
    status = "Converged"
    if not r.converged:
        status = "Unconverged"
    elif warning:
        status = "Check balance"
    hot = max(observed, key=observed.get)
    row = dict(status=status, converged=bool(r.converged), cells=math.prod(p.mesh.shape), iterations=r.iterations,
               peak_c=float(observed[hot] - 273.15), hottest=hot, total_w=float(r.power_w),
               residual_w=float(r.balance_w), energy_ok=not warning, ambient_c=s.ambient_c,
               cell_mm=s.cell_mm, duration_s=s.duration, radiation=s.radiation)
    if s.monitor:
        if s.monitor not in observed:
            raise ValueError(f"No mesh cells for monitor {s.monitor}. Check the local mesh.")
        row.update(monitor=s.monitor, monitor_c=float(observed[s.monitor] - 273.15))
    if r.fan_flow_m3s is not None:
        row.update(fan_lps=float(r.fan_flow_m3s * 1000), fan_pa=float(r.fan_pressure_pa))
    if s.cfd:
        row.update(max_speed_mps=float(r.max_speed))
    for name, stat in r.objects.items():
        row[f"Tmin {name} (°C)"] = float(stat.minimum - 273.15)
        row[f"Tmax {name} (°C)"] = float(stat.maximum - 273.15)
        row[f"Tmean {name} (°C)"] = float(stat.mean - 273.15)
    for name, temp in r.junctions.items():
        row[f"Tj {name} (°C)"] = float(temp - 273.15)
    for name, current in p.current_results.items():
        row[f"Loss {name} (W)"] = float(current.power.sum())
        row[f"Voltage {name} (V)"] = float(current.voltage_drop)
    return row


def run(project: Project, settings: Settings, *, progress=None, stop=None) -> StudyResult:
    """Call in a worker thread. Stop between iterations without retaining partial fields."""
    settings.validate()
    result = StudyResult(None, [])
    values = settings.values if settings.parameter else (None,)
    report = progress or (lambda text: None)
    halted = stop or (lambda: False)
    previous = None
    for i, value in enumerate(values, 1):
        if halted():
            result.cancelled = True
            break
        parameter = settings.parameter
        label = f"{PARAMETERS[parameter]} = {value:g}" if parameter else MODES[settings.mode]
        row = dict(label=label, mode=settings.mode, parameter=parameter, value=value)
        prefix = f"Case {i}/{len(values)} · {label}"
        report(prefix)

        def update(iteration, mass, change):
            if iteration == 1 or iteration % 10 == 0:
                report(f"{prefix}\nIteration {iteration} · mass {mass:.2g} · ΔT {change:.3g} K")

        def thermal_update(iteration, change, elapsed):
            if elapsed is None:
                if iteration == 1 or iteration % 5 == 0:
                    report(f"{prefix}\nIteration {iteration} · ΔT {change:.3g} K")
            else:
                stride = max(1, int(s.duration / s.dt / 100))
                if round(elapsed / s.dt) % stride == 0 or math.isclose(elapsed, s.duration):
                    report(f"{prefix}\nTime {elapsed:g} / {s.duration:g} s · iteration {iteration}")

        try:
            s = replace(settings, **{parameter: value}) if parameter and parameter != "power_w" else settings
            s.validate()
            p, options = _setup(project, s, value)
            if s.cfd:
                p.solve_flow(**options, progress=update, stop=halted)
            else:
                p.solve(**options, progress=thermal_update, stop=halted)
            if halted() and s.cfd and not p.result.converged:
                result.cancelled = True
                break
            row.update(_record(p, s))
            if previous is not None:
                row["change_k"] = row["peak_c"] - previous["peak_c"]
                if s.monitor:
                    row["monitor_change_k"] = row["monitor_c"] - previous["monitor_c"]
            previous = row
            result.project = p
        except CancelledError:
            result.cancelled = True
            break
        except (ValueError, RuntimeError, KeyError, ArithmeticError) as exc:
            if len(values) == 1:
                raise
            row.update(status="Failed", error=str(exc))
            previous = None
        result.cases.append(row)
        if halted():
            result.cancelled = True
            break
    if result.project is None and not result.cancelled:
        raise ValueError("No case solved.\n" + result.summary())
    return result
