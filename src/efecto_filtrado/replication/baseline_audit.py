"""Polynomial baseline-correction audit utilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.baseline import (
    apply_polynomial_baseline_correction,
    evaluate_polynomial,
    fit_displacement_polynomial,
    integrate_acceleration,
)
from efecto_filtrado.replication.compare_processed_signals import compare_time_series


def run_baseline_audit(record: dict[str, Any], component: str, config: dict[str, Any]) -> pd.DataFrame:
    """Run configured baseline variants for one record/component."""
    processing = config.get("processing", config)
    audit_cfg = processing.get("integrated_processing_audit", {}).get("baseline", {})
    time = np.asarray(record.get("time", []), dtype=float)
    acc_filtered = np.asarray(record.get("acc_filtered", record.get("acc", [])), dtype=float)
    h5_dis = record.get("h5_processed_dis", {})
    h5_time = np.asarray(h5_dis.get("time", []), dtype=float)
    h5_values = np.asarray(h5_dis.get("values", []), dtype=float)
    return audit_baseline_variants(
        time,
        acc_filtered,
        h5_time,
        h5_values,
        order=int(audit_cfg.get("polynomial_order", processing.get("baseline", {}).get("polynomial_order", 6))),
        time_origin_options=audit_cfg.get("compare_time_origin_options", ["record_start", "zero_based"]),
        constrain_default=bool(audit_cfg.get("constrain_constant_and_linear_terms_to_zero", True)),
        record_id=record.get("RecordID", ""),
        component=component,
    )


def audit_baseline_variants(
    time: np.ndarray,
    acc_filtered: np.ndarray,
    h5_time: np.ndarray | None = None,
    h5_displacement: np.ndarray | None = None,
    *,
    order: int = 6,
    time_origin_options: list[str] | tuple[str, ...] = ("record_start", "zero_based", "centered"),
    constrain_default: bool = True,
    record_id: str = "",
    component: str = "",
) -> pd.DataFrame:
    """Compare baseline polynomial variants for a filtered acceleration signal."""
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc_filtered, dtype=float)
    if time_arr.size < 2 or acc_arr.size != time_arr.size:
        return pd.DataFrame([{"RecordID": record_id, "component": component, "baseline_status": "FAILED_INVALID_SIGNAL"}])
    dt = float(np.nanmedian(np.diff(time_arr)))
    h5_t = np.asarray(h5_time if h5_time is not None else [], dtype=float)
    h5_y = np.asarray(h5_displacement if h5_displacement is not None else [], dtype=float)
    rows: list[dict[str, Any]] = []
    for origin in time_origin_options:
        t_fit = _time_for_origin(time_arr, origin)
        for constrain in [constrain_default, not constrain_default]:
            try:
                corrected = apply_polynomial_baseline_correction(
                    t_fit,
                    acc_arr,
                    dt,
                    order=order,
                    constrain_0_1=bool(constrain),
                )
                fit_rmse = _rmse(corrected["disp_raw"], corrected["poly_disp"])
                comparison = compare_time_series(
                    time_arr,
                    corrected["disp_corrected"],
                    h5_t,
                    h5_y,
                )
                rows.append(
                    {
                        "RecordID": record_id,
                        "component": component,
                        "time_origin_option": origin,
                        "constrain_constant_and_linear_terms_to_zero": bool(constrain),
                        "polynomial_fit_rmse": fit_rmse,
                        "final_displacement_before": _last(corrected["disp_raw"]),
                        "final_displacement_after": _last(corrected["disp_corrected"]),
                        "max_abs_displacement_before": _abs_peak(corrected["disp_raw"]),
                        "max_abs_displacement_after": _abs_peak(corrected["disp_corrected"]),
                        "comparison_to_h5_displacement_rmse": comparison["rmse"],
                        "comparison_to_h5_displacement_correlation": comparison["correlation"],
                        "baseline_status": comparison["status"] if h5_y.size >= 2 else "OK_NO_H5_DISPLACEMENT",
                    }
                )
            except Exception as exc:  # noqa: BLE001 - diagnostic variants should not stop the audit.
                rows.append(
                    {
                        "RecordID": record_id,
                        "component": component,
                        "time_origin_option": origin,
                        "constrain_constant_and_linear_terms_to_zero": bool(constrain),
                        "baseline_status": "FAILED",
                        "notes": str(exc),
                    }
                )
    return pd.DataFrame(rows)


def polynomial_fit_diagnostics(
    time: np.ndarray,
    acc_filtered: np.ndarray,
    *,
    order: int = 6,
    constrain_0_1: bool = True,
) -> dict[str, np.ndarray]:
    """Return displacement, polynomial fit and corrected displacement for plotting."""
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc_filtered, dtype=float)
    dt = float(np.nanmedian(np.diff(time_arr)))
    vel_raw, disp_raw = integrate_acceleration(acc_arr, dt)
    coeffs = fit_displacement_polynomial(time_arr, disp_raw, order=order, constrain_0_1=constrain_0_1)
    poly_disp = evaluate_polynomial(time_arr, coeffs)
    corrected = apply_polynomial_baseline_correction(time_arr, acc_arr, dt, order=order, constrain_0_1=constrain_0_1)
    return {
        "time": time_arr,
        "disp_raw": disp_raw,
        "poly_disp": poly_disp,
        "disp_corrected": corrected["disp_corrected"],
        "coeffs": coeffs,
    }


def _time_for_origin(time: np.ndarray, origin: str) -> np.ndarray:
    if origin == "record_start":
        return time
    if origin == "window_start" or origin == "zero_based":
        return time - time[0]
    if origin == "centered":
        return time - np.nanmean(time)
    raise ValueError(f"Unsupported time origin option: {origin}")


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))) if mask.sum() else math.nan


def _last(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    return float(finite[-1]) if finite.size and np.isfinite(finite[-1]) else math.nan


def _abs_peak(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(np.abs(finite))) if finite.size else math.nan
