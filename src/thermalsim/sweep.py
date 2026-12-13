"""Parametric studies: solve every combination of parameter values."""

from __future__ import annotations

import csv
import itertools
from pathlib import Path


def sweep(build, parameters: dict[str, list], *, csv_path: str | Path | None = None, **solve_kwargs) -> list[dict]:
    """Call build(**values) for each combination and solve it.

    Each row holds the parameter values, `converged`, `air_c`, and the junction
    temperature or object maximum temperature in Celsius. A failed case is kept
    with its message in `error` so one bad point does not lose the study.
    """
    names = list(parameters)
    rows = []
    for combo in itertools.product(*(parameters[name] for name in names)):
        row = dict(zip(names, combo))
        try:
            result = build(**row).solve(**solve_kwargs)
        except (ValueError, RuntimeError, KeyError) as error:
            row["error"] = str(error)
        else:
            row["converged"] = result.converged
            if result.air_temperature is not None:
                row["air_c"] = result.air_temperature - 273.15
            for name, stats in result.objects.items():
                row[f"Tmax {name}"] = stats.maximum - 273.15
            for name, value in result.junctions.items():
                row[f"Tj {name}"] = value - 273.15
        rows.append(row)
    if csv_path is not None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with Path(csv_path).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    return rows
