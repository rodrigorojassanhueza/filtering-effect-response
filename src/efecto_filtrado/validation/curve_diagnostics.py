"""Diagnostics for plotting curve availability and overlap."""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd


def diagnose_curve_availability(
    curves: dict[str, Any],
    x_arrays: dict[str, Any] | None = None,
    log_y: bool = False,
) -> pd.DataFrame:
    """Return point-count and plot-validity diagnostics for expected curves."""
    rows: list[dict[str, Any]] = []
    x_arrays = x_arrays or {}
    for curve_name, values in curves.items():
        y = _to_float_array(values)
        exists = values is not None
        x = _to_float_array(x_arrays.get(curve_name)) if curve_name in x_arrays else None
        x_reason = ""
        if exists and x is not None:
            if x.size == 0:
                x_reason = "x_missing_or_empty"
            elif x.size != y.size:
                x_reason = "length_mismatch"

        finite_y = np.isfinite(y) if y.size else np.array([], dtype=bool)
        n_points = int(y.size) if exists else 0
        n_finite = int(finite_y.sum()) if exists else 0
        n_nan = int(np.isnan(y).sum()) if exists else 0
        n_inf = int(np.isinf(y).sum()) if exists else 0
        finite_values = y[finite_y] if exists and finite_y.any() else np.array([], dtype=float)
        n_zero = int((finite_values == 0.0).sum())
        n_negative = int((finite_values < 0.0).sum())
        min_value = float(np.min(finite_values)) if finite_values.size else math.nan
        max_value = float(np.max(finite_values)) if finite_values.size else math.nan
        all_zero = bool(finite_values.size > 0 and np.all(finite_values == 0.0))
        all_nan = bool(exists and n_points > 0 and n_nan == n_points)

        valid_linear = bool(exists and n_points > 0 and n_finite > 0 and not x_reason)
        if valid_linear and x is not None:
            valid_linear = bool(_linear_mask(x, y).any())

        valid_log = bool(exists and n_points > 0 and n_finite > 0 and not x_reason)
        if valid_log:
            if x is None:
                valid_log = bool(np.isfinite(y).any() and (y[np.isfinite(y)] > 0.0).any())
            else:
                valid_log = bool(_log_mask(x, y).any())

        plotted = valid_log if log_y else valid_linear
        reason = ""
        if not plotted:
            if not exists:
                reason = "missing_curve"
            elif n_points == 0:
                reason = "empty_curve"
            elif x_reason:
                reason = x_reason
            elif log_y and not valid_log:
                reason = "non_positive_or_nan_for_log_axis"
            elif n_finite == 0:
                reason = "no_finite_values"
            else:
                reason = "no_valid_points"

        rows.append(
            {
                "curve_name": curve_name,
                "exists": bool(exists),
                "n_points": n_points,
                "n_finite": n_finite,
                "n_nan": n_nan,
                "n_inf": n_inf,
                "n_zero": n_zero,
                "n_negative": n_negative,
                "min_value": min_value,
                "max_value": max_value,
                "all_zero": all_zero,
                "all_nan": all_nan,
                "valid_for_linear_plot": bool(valid_linear),
                "valid_for_log_plot": bool(valid_log),
                "plotted_boolean": bool(plotted),
                "not_plotted_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def diagnose_curve_overlap(
    curve_a: Any,
    curve_b: Any,
    tolerance_relative: float = 0.02,
    tolerance_absolute: float | None = None,
) -> dict[str, Any]:
    """Compare two curves and flag near-identity on their common finite samples."""
    a = _to_float_array(curve_a)
    b = _to_float_array(curve_b)
    n = min(a.size, b.size)
    if n == 0:
        return _empty_overlap("insufficient_common_finite_points")
    a = a[:n]
    b = b[:n]
    finite = np.isfinite(a) & np.isfinite(b)
    if finite.sum() < 2:
        return _empty_overlap("insufficient_common_finite_points")

    aa = a[finite]
    bb = b[finite]
    diff = aa - bb
    max_abs = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff**2)))
    scale = float(max(np.sqrt(np.mean(aa**2)), np.sqrt(np.mean(bb**2)), np.max(np.abs(aa)), np.max(np.abs(bb))))
    if scale > 0.0:
        relative_rms = float(rms / scale)
    else:
        relative_rms = 0.0 if rms == 0.0 else math.inf

    if np.nanstd(aa) == 0.0 or np.nanstd(bb) == 0.0:
        correlation = 1.0 if max_abs == 0.0 else math.nan
    else:
        correlation = float(np.corrcoef(aa, bb)[0, 1])

    abs_ok = tolerance_absolute is not None and max_abs <= float(tolerance_absolute)
    rel_ok = relative_rms <= float(tolerance_relative)
    identical = max_abs == 0.0
    nearly = bool(identical or abs_ok or rel_ok)
    if identical:
        reason = "identical"
    elif abs_ok:
        reason = "absolute_difference_below_tolerance"
    elif rel_ok:
        reason = "relative_rms_below_tolerance"
    else:
        reason = "not_nearly_identical"

    return {
        "max_abs_difference": max_abs,
        "rms_difference": rms,
        "relative_rms_difference": relative_rms,
        "correlation": correlation,
        "curves_nearly_identical_boolean": nearly,
        "overlap_reason": reason,
    }


def diagnose_pairwise_overlaps(
    curves: dict[str, Any],
    *,
    tolerance_relative: float = 0.02,
    tolerance_absolute: float | None = None,
) -> pd.DataFrame:
    """Return pairwise overlap diagnostics for all provided curves."""
    rows: list[dict[str, Any]] = []
    for curve_a, curve_b in combinations(curves, 2):
        result = diagnose_curve_overlap(
            curves[curve_a],
            curves[curve_b],
            tolerance_relative=tolerance_relative,
            tolerance_absolute=tolerance_absolute,
        )
        rows.append({"curve_a": curve_a, "curve_b": curve_b, **result})
    return pd.DataFrame(rows)


def _to_float_array(values: Any) -> np.ndarray:
    if values is None:
        return np.array([], dtype=float)
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)
    return np.ravel(arr)


def _linear_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = min(x.size, y.size)
    if n == 0 or x.size != y.size:
        return np.array([], dtype=bool)
    return np.isfinite(x[:n]) & np.isfinite(y[:n])


def _log_mask(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n = min(x.size, y.size)
    if n == 0 or x.size != y.size:
        return np.array([], dtype=bool)
    xx = x[:n]
    yy = y[:n]
    return np.isfinite(xx) & np.isfinite(yy) & (xx > 0.0) & (yy > 0.0)


def _empty_overlap(reason: str) -> dict[str, Any]:
    return {
        "max_abs_difference": math.nan,
        "rms_difference": math.nan,
        "relative_rms_difference": math.nan,
        "correlation": math.nan,
        "curves_nearly_identical_boolean": False,
        "overlap_reason": reason,
    }
