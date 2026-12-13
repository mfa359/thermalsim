"""Write a rectilinear VTK file for ParaView or another viewer."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from thermalsim.mesh import Mesh
from thermalsim.results import SolveResult


def write_vtk(path: str | Path, mesh: Mesh, result: SolveResult) -> None:
    """Write cell-centered temperature (K) and a solid mask.

    Fluid cells are filled with the air temperature used by the solve so the
    file has no NaN values. Use the `solid` mask to hide them.
    """
    air = result.ambient if result.air_temperature is None else result.air_temperature
    temperature = np.where(np.isnan(result.temperature), air, result.temperature)
    solid = (mesh.object_id >= 0).astype(np.float64)
    nx, ny, nz = mesh.shape
    with Path(path).open("w", encoding="ascii", newline="\n") as handle:
        handle.write("# vtk DataFile Version 3.0\n")
        handle.write("thermalsim\n")
        handle.write("ASCII\n")
        handle.write("DATASET RECTILINEAR_GRID\n")
        handle.write(f"DIMENSIONS {nx + 1} {ny + 1} {nz + 1}\n")
        _coords(handle, "X", mesh.x_edges)
        _coords(handle, "Y", mesh.y_edges)
        _coords(handle, "Z", mesh.z_edges)
        handle.write(f"CELL_DATA {nx * ny * nz}\n")
        _scalars(handle, "temperature", temperature.ravel(order="F"))
        _scalars(handle, "solid", solid.ravel(order="F"))
        velocity = getattr(result, "velocity", None)
        if velocity is not None:  # airflow results
            _scalars(handle, "pressure_Pa", np.nan_to_num(result.pressure_field).ravel(order="F"))
            handle.write("VECTORS velocity_m_per_s float\n")
            np.savetxt(handle, np.stack([v.ravel(order="F") for v in velocity], axis=1), fmt="%.8g")


def _coords(handle, axis: str, values: np.ndarray) -> None:
    handle.write(f"{axis}_COORDINATES {values.size} float\n")
    handle.write(" ".join(f"{value:.8g}" for value in values))
    handle.write("\n")


def _scalars(handle, name: str, values: np.ndarray) -> None:
    handle.write(f"SCALARS {name} float 1\n")
    handle.write("LOOKUP_TABLE default\n")
    for index in range(0, values.size, 9):
        chunk = values[index : index + 9]
        handle.write(" ".join(f"{value:.8g}" for value in chunk))
        handle.write("\n")
