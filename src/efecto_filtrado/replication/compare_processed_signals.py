"""Comparacion de senales reprocesadas contra Processed_data del H5."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.process_bastias_single import ComponentProcessingResult


def compare_time_series(
    time_rep: np.ndarray,
    y_rep: np.ndarray,
    time_ref: np.ndarray,
    y_ref: np.ndarray,
) -> dict[str, Any]:
    """Compare two time series on their common time interval."""
    rep_t = np.asarray(time_rep, dtype=float)
    rep_y = np.asarray(y_rep, dtype=float)
    ref_t = np.asarray(time_ref, dtype=float)
    ref_y = np.asarray(y_ref, dtype=float)
    if rep_t.size < 2 or ref_t.size < 2 or rep_y.size < 2 or ref_y.size < 2:
        return _empty_metrics("SKIPPED_PLACEHOLDER")
    start = max(float(np.nanmin(rep_t)), float(np.nanmin(ref_t)))
    end = min(float(np.nanmax(rep_t)), float(np.nanmax(ref_t)))
    if end <= start:
        return _empty_metrics("SKIPPED_NO_COMMON_TIME")
    mask = (rep_t >= start) & (rep_t <= end)
    common_time = rep_t[mask]
    common_rep = rep_y[mask]
    if common_time.size < 2:
        return _empty_metrics("SKIPPED_NO_COMMON_TIME")
    common_ref = np.interp(common_time, ref_t, ref_y)
    diff = common_rep - common_ref
    peak_rep = _abs_peak(common_rep)
    peak_ref = _abs_peak(common_ref)
    correlation = _correlation(common_rep, common_ref)
    dt_rep = _median_dt(rep_t)
    dt_ref = _median_dt(ref_t)
    return {
        "status": "OK",
        "n_common_samples": int(common_time.size),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "max_abs_error": float(np.max(np.abs(diff))),
        "peak_rep": peak_rep,
        "peak_ref": peak_ref,
        "relative_peak_error": (peak_rep - peak_ref) / peak_ref if peak_ref != 0 else math.nan,
        "correlation": correlation,
        "time_start_difference": float(rep_t[0] - ref_t[0]),
        "time_end_difference": float(rep_t[-1] - ref_t[-1]),
        "dt_difference": dt_rep - dt_ref,
    }


def compare_component_against_h5(
    result_component: ComponentProcessingResult,
    h5_processed_signals: dict[str, dict[str, Any]],
    min_samples_valid: int = 10,
) -> pd.DataFrame:
    """Compare one processed component against H5 processed acc/vel/dis signals."""
    rows: list[dict[str, Any]] = []
    component = result_component.component
    signal_map = {
        "acc": result_component.acc_corrected,
        "vel": result_component.vel_corrected,
        "dis": result_component.disp_corrected,
    }
    for signal_type, values in signal_map.items():
        key = f"processed_{component}_{signal_type}"
        if result_component.status != "OK":
            metrics = _empty_metrics("SKIPPED_COMPONENT_FAILED")
        elif key not in h5_processed_signals:
            metrics = _empty_metrics("SKIPPED_MISSING_H5")
        else:
            ref = h5_processed_signals[key]
            if np.asarray(ref["values"]).size < min_samples_valid:
                metrics = _empty_metrics("SKIPPED_PLACEHOLDER")
            else:
                metrics = compare_time_series(result_component.time, values, ref["time"], ref["values"])
        rows.append({"component": component, "signal_type": signal_type, **metrics})
    return pd.DataFrame(rows)


def compare_record_against_h5(
    components: dict[str, ComponentProcessingResult],
    h5_processed_signals: dict[str, dict[str, Any]],
    min_samples_valid: int = 10,
) -> pd.DataFrame:
    """Compare all components against H5 processed signals."""
    frames = [
        compare_component_against_h5(component, h5_processed_signals, min_samples_valid=min_samples_valid)
        for component in components.values()
    ]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _empty_metrics(status: str) -> dict[str, Any]:
    return {
        "status": status,
        "n_common_samples": 0,
        "rmse": math.nan,
        "mae": math.nan,
        "max_abs_error": math.nan,
        "peak_rep": math.nan,
        "peak_ref": math.nan,
        "relative_peak_error": math.nan,
        "correlation": math.nan,
        "time_start_difference": math.nan,
        "time_end_difference": math.nan,
        "dt_difference": math.nan,
    }


def _abs_peak(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return math.nan
    return float(np.max(np.abs(finite)))


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return math.nan
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _median_dt(time: np.ndarray) -> float:
    if time.size < 2:
        return math.nan
    return float(np.median(np.diff(time)))
