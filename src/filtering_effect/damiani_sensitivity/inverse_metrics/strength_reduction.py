"""Strength-reduction helpers tied to an elastic benchmark response."""

from __future__ import annotations

import numpy as np

from .ductility import _safe_divide


PILOT_R_GRID = np.asarray([1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0], dtype=float)


def yield_displacement_from_benchmark(
    u_e_max_benchmark: float | np.ndarray,
    R: float | np.ndarray,
) -> float | np.ndarray:
    """Return ``u_y = u_e_max(T_C^0) / R``."""

    _validate_positive_R(R)
    return _safe_divide(u_e_max_benchmark, R)


def yield_force_from_benchmark(
    f_e_max_benchmark: float | np.ndarray,
    R: float | np.ndarray,
) -> float | np.ndarray:
    """Return ``F_y = F_e_max(T_C^0) / R``."""

    _validate_positive_R(R)
    return _safe_divide(f_e_max_benchmark, R)


def build_R_grid(mode: str = "pilot") -> np.ndarray:
    """Build to default positive increasing grid of strength-reduction factors."""

    if mode == "pilot":
        return PILOT_R_GRID.copy()
    if mode == "dense":
        return np.arange(1.0, 8.01, 0.25, dtype=float)
    raise ValueError("mode must be 'pilot' or 'dense'.")


def validate_R_grid(R_grid: np.ndarray) -> np.ndarray:
    """Validate that ``R_grid`` is one-dimensional, positive, increasing, and anchored at ``R=1``."""

    values = np.asarray(R_grid, dtype=float)
    if values.ndim != 1:
        raise ValueError("R_grid must be one-dimensional.")
    if values.size == 0:
        raise ValueError("R_grid must not be empty.")
    if not np.all(np.isfinite(values)):
        raise ValueError("R_grid must contain only finite values.")
    if not np.all(values > 0.0):
        raise ValueError("R_grid must contain only positive values.")
    diffs = np.diff(values)
    if not np.all(diffs > 0.0):
        raise ValueError("R_grid must be strictly increasing and contain no duplicates.")
    if not np.any(np.isclose(values, 1.0, rtol=0.0, atol=1.0e-12)):
        raise ValueError("R_grid must include R=1.0 as elastic benchmark anchor.")
    return values


def _validate_positive_R(R: float | np.ndarray) -> None:
    values = np.asarray(R, dtype=float)
    if not np.all(np.isfinite(values)):
        raise ValueError("R must contain only finite values.")
    if not np.all(values > 0.0):
        raise ValueError("R must contain only positive values.")
