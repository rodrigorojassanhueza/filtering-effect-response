"""Ductility and displacement-ratio metrics for inverse Damiani analyses."""

from __future__ import annotations

import numpy as np


def compute_mu(u_max: float | np.ndarray, u_y: float | np.ndarray) -> float | np.ndarray:
    """Return ductility ``mu = u_max / u_y``.

    Scalars and arrays are accepted with NumPy broadcasting. Division by zero,
    non-finite numerator values, and non-finite denominator values return
    ``nan`` at the affected positions instead of raising to warning.
    """

    return _safe_divide(u_max, u_y)


def compute_C_R(u_max: float | np.ndarray, u_e_max_filtered: float | np.ndarray) -> float | np.ndarray:
    """Return local nonlinear-to-elastic ratio for the same filtered signal."""

    return _safe_divide(u_max, u_e_max_filtered)


def compute_C_R0(u_max: float | np.ndarray, u_e_max_benchmark: float | np.ndarray) -> float | np.ndarray:
    """Return nonlinear displacement ratio relative to the benchmark elastic response."""

    return _safe_divide(u_max, u_e_max_benchmark)


def compute_mu_identity_error(
    mu: float | np.ndarray,
    R: float | np.ndarray,
    C_R0: float | np.ndarray,
    *,
    relative: bool = False,
) -> float | np.ndarray:
    """Return the absolute or relative error of the identity ``mu = R C_R0``.

    By default the absolute residual ``abs(mu - R*C_R0)`` is returned. With
    ``relative=True``, the residual is normalized by ``max(abs(mu), abs(R*C_R0))``
    at each position; zero or non-finite denominators return ``nan``.
    """

    mu_values, r_values, c_r0_values = np.broadcast_arrays(
        np.asarray(mu, dtype=float),
        np.asarray(R, dtype=float),
        np.asarray(C_R0, dtype=float),
    )
    expected = r_values * c_r0_values
    residual = np.abs(mu_values - expected)
    if relative:
        denominator = np.maximum(np.abs(mu_values), np.abs(expected))
        return _safe_divide(residual, denominator)
    return _as_scalar_if_scalar(residual)


def _safe_divide(numerator: float | np.ndarray, denominator: float | np.ndarray) -> float | np.ndarray:
    numerator_values, denominator_values = np.broadcast_arrays(
        np.asarray(numerator, dtype=float),
        np.asarray(denominator, dtype=float),
    )
    result = np.full(numerator_values.shape, np.nan, dtype=float)
    valid = np.isfinite(numerator_values) & np.isfinite(denominator_values) & (denominator_values != 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.divide(numerator_values, denominator_values, out=result, where=valid)
    return _as_scalar_if_scalar(result)


def _as_scalar_if_scalar(value: np.ndarray) -> float | np.ndarray:
    if value.ndim == 0:
        return float(value)
    return value
