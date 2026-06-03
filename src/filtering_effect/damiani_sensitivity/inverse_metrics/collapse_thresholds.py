"""Collapse-threshold helpers for inverse ductility metrics."""

from __future__ import annotations

from typing import Any

import numpy as np

from .inverse_r_mu import solve_R_mu_from_grid


def compute_collapse_flag(mu: float | np.ndarray, mu_c: float = 8.0) -> bool | np.ndarray:
    """Return ``True`` where finite ductility is greater than or equal to ``mu_c``."""

    if not np.isfinite(float(mu_c)):
        raise ValueError("mu_c must be finite.")
    values = np.asarray(mu, dtype=float)
    result = np.isfinite(values) & (values >= float(mu_c))
    if result.ndim == 0:
        return bool(result)
    return result


def solve_R_c_from_grid(R_grid: np.ndarray, mu_grid: np.ndarray, mu_c: float = 8.0) -> dict[str, Any]:
    """Solve ``R_c`` as ``R_mu`` evaluated at ``mu_target=mu_c``."""

    result = solve_R_mu_from_grid(R_grid, mu_grid, float(mu_c))
    collapse_flags = compute_collapse_flag(mu_grid, mu_c=float(mu_c))
    return {
        **result,
        "R_c": result["R_mu"],
        "R_c_first_crossing": result["R_mu_first_crossing"],
        "mu_c": float(mu_c),
        "collapse_flag": bool(np.any(collapse_flags)),
    }
