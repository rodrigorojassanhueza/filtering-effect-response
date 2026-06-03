"""Inverse ductility metrics solved from synthetic or tabular ``mu(R)`` grids."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .strength_reduction import validate_R_grid


MONOTONIC = "monotonic"
MINOR_OSCILLATION = "minor_oscillation"
STRONG_NON_MONOTONIC = "strong_non_monotonic"
INVALID_RESPONSE = "invalid_response"

RANGE_OK = "ok"
BELOW_RANGE = "below_range"
ABOVE_RANGE = "above_range"


def classify_monotonicity(
    R_grid: np.ndarray,
    mu_grid: np.ndarray,
    tol_abs: float = 0.05,
    tol_rel: float = 0.02,
) -> str:
    """Classify monotonicity of to ``mu(R)`` curve.

    A curve is ``monotonic`` if every local drop is less than or equal to
    ``tol_abs``. Larger drops are ``minor_oscillation`` if they remain small
    relative to the finite ``mu`` range; otherwise they are
    ``strong_non_monotonic``.
    """

    return _monotonicity_diagnostics(R_grid, mu_grid, tol_abs=tol_abs, tol_rel=tol_rel)["monotonicity_flag"]


def find_first_crossing_R_mu(
    R_grid: np.ndarray,
    mu_grid: np.ndarray,
    mu_target: float,
) -> dict[str, float] | None:
    """Return the first finite bracket where ``mu`` crosses ``mu_target``."""

    r_values, mu_values = _finite_curve(R_grid, mu_grid)
    target = _validate_mu_target(mu_target)
    return _first_crossing_from_finite(r_values, mu_values, target)


def _first_crossing_from_finite(
    r_values: np.ndarray,
    mu_values: np.ndarray,
    target: float,
) -> dict[str, float] | None:
    if r_values.size < 2:
        return None
    for index, mu_value in enumerate(mu_values):
        if mu_value < target:
            continue
        if math.isclose(mu_value, target, rel_tol=0.0, abs_tol=1.0e-12):
            r_value = float(r_values[index])
            return {
                "R_lower": r_value,
                "R_upper": r_value,
                "mu_lower": float(mu_value),
                "mu_upper": float(mu_value),
                "R_mu": r_value,
                "interpolation_method": "exact_grid",
            }
        if index == 0:
            return None
        r_lower = float(r_values[index - 1])
        r_upper = float(r_values[index])
        mu_lower = float(mu_values[index - 1])
        mu_upper = float(mu_value)
        if mu_lower <= target <= mu_upper:
            return {
                "R_lower": r_lower,
                "R_upper": r_upper,
                "mu_lower": mu_lower,
                "mu_upper": mu_upper,
                "R_mu": interpolate_R_mu(r_lower, r_upper, mu_lower, mu_upper, target),
                "interpolation_method": "linear",
            }
    return None


def interpolate_R_mu(
    R_lower: float,
    R_upper: float,
    mu_lower: float,
    mu_upper: float,
    mu_target: float,
) -> float:
    """Linearly interpolate ``R_mu`` between two bracketing points."""

    r_lower = float(R_lower)
    r_upper = float(R_upper)
    lower = float(mu_lower)
    upper = float(mu_upper)
    target = _validate_mu_target(mu_target)
    if not all(math.isfinite(value) for value in [r_lower, r_upper, lower, upper]):
        raise ValueError("Interpolation inputs must be finite.")
    if r_upper < r_lower:
        raise ValueError("R_upper must be greater than or equal to R_lower.")
    if math.isclose(upper, lower, rel_tol=0.0, abs_tol=1.0e-15):
        if math.isclose(target, lower, rel_tol=0.0, abs_tol=1.0e-12):
            return r_lower
        raise ValueError("Cannot interpolate without to change in mu.")
    if not (min(lower, upper) <= target <= max(lower, upper)):
        raise ValueError("mu_target must be bracketed by mu_lower and mu_upper.")
    return r_lower + (target - lower) * (r_upper - r_lower) / (upper - lower)


def solve_R_mu_from_grid(
    R_grid: np.ndarray,
    mu_grid: np.ndarray,
    mu_target: float,
    monotonic_strategy: str = "first_crossing",
    *,
    collapse_flags: np.ndarray | None = None,
    solver_status: np.ndarray | None = None,
) -> dict[str, Any]:
    """Solve ``R_mu`` from a sampled ``mu(R)`` curve using first crossing and linear interpolation."""

    if monotonic_strategy != "first_crossing":
        raise ValueError("Only monotonic_strategy='first_crossing' is implemented.")
    target = _validate_mu_target(mu_target)
    diagnostics = _monotonicity_diagnostics(R_grid, mu_grid)
    finite_points = int(diagnostics["finite_points"])
    invalid_points = int(diagnostics["invalid_points"])
    base_result = {
        "R_mu": math.nan,
        "R_mu_first_crossing": math.nan,
        "R_lower": math.nan,
        "R_upper": math.nan,
        "mu_lower": math.nan,
        "mu_upper": math.nan,
        "interpolation_method": "none",
        "monotonicity_flag": diagnostics["monotonicity_flag"],
        "range_flag": INVALID_RESPONSE,
        "finite_points": finite_points,
        "invalid_points": invalid_points,
        "max_negative_drop": diagnostics["max_negative_drop"],
    }
    if finite_points < 2:
        return base_result

    r_values = validate_R_grid(R_grid)
    mu_values = np.asarray(mu_grid, dtype=float)
    if not np.isfinite(mu_values[0]):
        return base_result
    if mu_values[0] >= target:
        return {**base_result, "range_flag": BELOW_RANGE}

    crossing = _first_crossing_from_adjacent_finite_points(r_values, mu_values, target)
    if crossing is None:
        if invalid_points:
            return base_result
        if mu_values[-1] < target:
            return {**base_result, "range_flag": ABOVE_RANGE}
        return {**base_result, "range_flag": INVALID_RESPONSE}
    return {
        **base_result,
        **crossing,
        "R_mu_first_crossing": crossing["R_mu"],
        "range_flag": RANGE_OK,
    }


def _first_crossing_from_adjacent_finite_points(
    r_values: np.ndarray,
    mu_values: np.ndarray,
    target: float,
) -> dict[str, float] | None:
    if r_values.size < 2:
        return None
    for index in range(mu_values.size - 1):
        mu_lower = mu_values[index]
        mu_upper = mu_values[index + 1]
        if not (np.isfinite(mu_lower) and np.isfinite(mu_upper)):
            continue
        if math.isclose(mu_lower, target, rel_tol=0.0, abs_tol=1.0e-12):
            r_value = float(r_values[index])
            return {
                "R_lower": r_value,
                "R_upper": r_value,
                "mu_lower": float(mu_lower),
                "mu_upper": float(mu_lower),
                "R_mu": r_value,
                "interpolation_method": "exact_grid",
            }
        if math.isclose(mu_upper, target, rel_tol=0.0, abs_tol=1.0e-12):
            r_value = float(r_values[index + 1])
            return {
                "R_lower": r_value,
                "R_upper": r_value,
                "mu_lower": float(mu_upper),
                "mu_upper": float(mu_upper),
                "R_mu": r_value,
                "interpolation_method": "exact_grid",
            }
        if mu_lower <= target <= mu_upper:
            return {
                "R_lower": float(r_values[index]),
                "R_upper": float(r_values[index + 1]),
                "mu_lower": float(mu_lower),
                "mu_upper": float(mu_upper),
                "R_mu": interpolate_R_mu(
                    float(r_values[index]),
                    float(r_values[index + 1]),
                    float(mu_lower),
                    float(mu_upper),
                    target,
                ),
                "interpolation_method": "linear",
            }
    if math.isclose(mu_values[-1], target, rel_tol=0.0, abs_tol=1.0e-12):
        r_value = float(r_values[-1])
        return {
            "R_lower": r_value,
            "R_upper": r_value,
            "mu_lower": float(mu_values[-1]),
            "mu_upper": float(mu_values[-1]),
            "R_mu": r_value,
            "interpolation_method": "exact_grid",
        }
    return None


def _monotonicity_diagnostics(
    R_grid: np.ndarray,
    mu_grid: np.ndarray,
    *,
    tol_abs: float = 0.05,
    tol_rel: float = 0.02,
) -> dict[str, Any]:
    if tol_abs < 0.0:
        raise ValueError("tol_abs must be non-negative.")
    if tol_rel < 0.0:
        raise ValueError("tol_rel must be non-negative.")
    r_values = validate_R_grid(R_grid)
    mu_values = np.asarray(mu_grid, dtype=float)
    if mu_values.ndim != 1:
        raise ValueError("mu_grid must be one-dimensional.")
    if mu_values.size != r_values.size:
        raise ValueError("R_grid and mu_grid must have the same length.")
    finite_mask = np.isfinite(mu_values)
    finite_points = int(np.sum(finite_mask))
    invalid_points = int(mu_values.size - finite_points)
    if finite_points < 2:
        return {
            "monotonicity_flag": INVALID_RESPONSE,
            "finite_points": finite_points,
            "invalid_points": invalid_points,
            "max_negative_drop": math.nan,
        }
    finite_mu = mu_values[finite_mask]
    drops = finite_mu[:-1] - finite_mu[1:]
    negative_drops = drops[drops > 0.0]
    max_negative_drop = float(np.max(negative_drops)) if negative_drops.size else 0.0
    if max_negative_drop <= tol_abs:
        flag = MONOTONIC
    else:
        mu_range = float(np.max(finite_mu) - np.min(finite_mu))
        relative_drop = max_negative_drop / mu_range if mu_range > 0.0 else math.inf
        flag = MINOR_OSCILLATION if relative_drop <= tol_rel else STRONG_NON_MONOTONIC
    return {
        "monotonicity_flag": flag,
        "finite_points": finite_points,
        "invalid_points": invalid_points,
        "max_negative_drop": max_negative_drop,
    }


def _finite_curve(R_grid: np.ndarray, mu_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r_values = validate_R_grid(R_grid)
    mu_values = np.asarray(mu_grid, dtype=float)
    if mu_values.ndim != 1:
        raise ValueError("mu_grid must be one-dimensional.")
    if mu_values.size != r_values.size:
        raise ValueError("R_grid and mu_grid must have the same length.")
    finite_mask = np.isfinite(mu_values)
    return r_values[finite_mask], mu_values[finite_mask]


def _validate_mu_target(mu_target: float) -> float:
    target = float(mu_target)
    if not math.isfinite(target):
        raise ValueError("mu_target must be finite.")
    return target
