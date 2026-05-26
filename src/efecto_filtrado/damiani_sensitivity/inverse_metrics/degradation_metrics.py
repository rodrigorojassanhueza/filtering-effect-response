"""Degradation ratios and acceptability flags for inverse metrics."""

from __future__ import annotations

import numpy as np

from .ductility import _as_scalar_if_scalar, _safe_divide


def safe_ratio(numerator: float | np.ndarray, denominator: float | np.ndarray) -> float | np.ndarray:
    """Return ``numerator / denominator`` with invalid divisions mapped to ``nan``."""

    return _safe_divide(numerator, denominator)


def log_ratio(numerator: float | np.ndarray, denominator: float | np.ndarray) -> float | np.ndarray:
    """Return natural logarithm of ``safe_ratio``; non-positive ratios map to ``nan``."""

    ratio = np.asarray(safe_ratio(numerator, denominator), dtype=float)
    result = np.full(ratio.shape, np.nan, dtype=float)
    valid = np.isfinite(ratio) & (ratio > 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.log(ratio, out=result, where=valid)
    return _as_scalar_if_scalar(result)


def compute_theta_R_mu(
    R_mu_filtered: float | np.ndarray,
    R_mu_benchmark: float | np.ndarray,
) -> float | np.ndarray:
    """Return ``theta_R_mu = R_mu_filtered / R_mu_benchmark``."""

    return safe_ratio(R_mu_filtered, R_mu_benchmark)


def compute_theta_R_c(
    R_c_filtered: float | np.ndarray,
    R_c_benchmark: float | np.ndarray,
) -> float | np.ndarray:
    """Return ``theta_R_c = R_c_filtered / R_c_benchmark``."""

    return safe_ratio(R_c_filtered, R_c_benchmark)


def compute_acceptability(theta: float | np.ndarray, tolerance: float = 0.10) -> dict[str, object]:
    """Classify degradation ratio using the simple symmetric interval ``1±tolerance``.

    The default project convention for this stage is ``0.90 <= theta <= 1.10``.
    ``theta > 1.10`` is labeled ``underestimation_fail`` and ``theta < 0.90`` is
    labeled ``overestimation_fail``.
    """

    tolerance_value = float(tolerance)
    if not np.isfinite(tolerance_value) or tolerance_value < 0.0 or tolerance_value >= 1.0:
        raise ValueError("tolerance must be finite and satisfy 0 <= tolerance < 1.")
    values = np.asarray(theta, dtype=float)
    lower = 1.0 - tolerance_value
    upper = 1.0 + tolerance_value
    finite = np.isfinite(values)
    acceptable = finite & (values >= lower) & (values <= upper)
    underestimation = finite & (values > upper)
    overestimation = finite & (values < lower)
    flags = np.full(values.shape, "invalid_response", dtype=object)
    flags[acceptable] = "acceptable"
    flags[underestimation] = "underestimation_fail"
    flags[overestimation] = "overestimation_fail"
    return {
        "acceptable_symmetric": _as_bool_scalar_if_scalar(acceptable),
        "underestimation_fail": _as_bool_scalar_if_scalar(underestimation),
        "overestimation_fail": _as_bool_scalar_if_scalar(overestimation),
        "acceptability_flag": _as_string_scalar_if_scalar(flags),
    }


def _as_bool_scalar_if_scalar(value: np.ndarray) -> bool | np.ndarray:
    if value.ndim == 0:
        return bool(value)
    return value


def _as_string_scalar_if_scalar(value: np.ndarray) -> str | np.ndarray:
    if value.ndim == 0:
        return str(value)
    return value
