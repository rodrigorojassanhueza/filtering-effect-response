"""Shared numeric coercion and comparison helpers."""

from __future__ import annotations

from typing import Any

import numpy as np


TRUE_STRINGS = {"true", "1", "yes", "y", "si"}
FALSE_STRINGS = {"false", "0", "no", "n", "", "nan", "none"}


def safe_float(value: Any) -> float:
    """Return a finite float or ``nan`` for invalid/non-finite input."""

    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if np.isfinite(number) else float("nan")


def safe_float_or_none(value: Any) -> float | None:
    """Return a finite float or ``None`` for invalid/non-finite input."""

    number = safe_float(value)
    return number if np.isfinite(number) else None


def is_finite_number(value: Any) -> bool:
    """Return True when ``value`` can be represented as a finite float."""

    return bool(np.isfinite(safe_float(value)))


def safe_bool(value: Any, *, default: bool = False) -> bool:
    """Parse common truthy/falsey scalar values."""

    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in TRUE_STRINGS:
        return True
    if text in FALSE_STRINGS:
        return False
    return default


def as_float_array(values: Any) -> np.ndarray:
    """Return ``values`` as to float array, or an empty array when invalid."""

    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def median_dt(time: np.ndarray) -> float:
    """Return median sample spacing or ``nan`` when unavailable."""

    values = np.asarray(time, dtype=float)
    return float(np.nanmedian(np.diff(values))) if values.size >= 2 else float("nan")


def abs_peak(values: np.ndarray) -> float:
    """Return absolute peak over finite values or ``nan`` when empty."""

    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(np.abs(finite))) if finite.size else float("nan")


def rmse(a: np.ndarray, b: np.ndarray) -> float:
    """Return RMSE over the common finite prefix of two arrays."""

    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    n = min(left.size, right.size)
    if n == 0:
        return float("nan")
    left = left[:n]
    right = right[:n]
    finite = np.isfinite(left) & np.isfinite(right)
    if not finite.any():
        return float("nan")
    return float(np.sqrt(np.mean((left[finite] - right[finite]) ** 2)))


def correlation(a: np.ndarray, b: np.ndarray) -> float:
    """Return Pearson correlation over common finite samples."""

    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    n = min(left.size, right.size)
    if n < 2:
        return float("nan")
    left = left[:n]
    right = right[:n]
    finite = np.isfinite(left) & np.isfinite(right)
    if finite.sum() < 2:
        return float("nan")
    left = left[finite]
    right = right[finite]
    if np.nanstd(left) == 0 or np.nanstd(right) == 0:
        return float("nan")
    return float(np.corrcoef(left, right)[0, 1])


def common_time_arrays(
    candidate_time: np.ndarray,
    candidate_values: np.ndarray,
    reference_time: np.ndarray,
    reference_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return common candidate/reference samples on the candidate time base."""

    cand_t = as_float_array(candidate_time)
    cand_y = as_float_array(candidate_values)
    ref_t = as_float_array(reference_time)
    ref_y = as_float_array(reference_values)
    if cand_t.size < 2 or ref_t.size < 2 or cand_y.size != cand_t.size or ref_y.size != ref_t.size:
        return np.array([]), np.array([]), np.array([])
    start = max(float(np.nanmin(cand_t)), float(np.nanmin(ref_t)))
    end = min(float(np.nanmax(cand_t)), float(np.nanmax(ref_t)))
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return np.array([]), np.array([]), np.array([])
    mask = (cand_t >= start) & (cand_t <= end) & np.isfinite(cand_t) & np.isfinite(cand_y)
    common_t = cand_t[mask]
    common_candidate = cand_y[mask]
    if common_t.size < 2:
        return np.array([]), np.array([]), np.array([])
    order = np.argsort(ref_t)
    ref_t_sorted = ref_t[order]
    ref_y_sorted = ref_y[order]
    ref_mask = np.isfinite(ref_t_sorted) & np.isfinite(ref_y_sorted)
    ref_t_sorted = ref_t_sorted[ref_mask]
    ref_y_sorted = ref_y_sorted[ref_mask]
    if ref_t_sorted.size < 2:
        return np.array([]), np.array([]), np.array([])
    common_reference = np.interp(common_t, ref_t_sorted, ref_y_sorted)
    finite = np.isfinite(common_t) & np.isfinite(common_candidate) & np.isfinite(common_reference)
    return common_t[finite], common_candidate[finite], common_reference[finite]
