"""Metricas de impacto asociadas a diferencias en f_lc."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.baseline import apply_polynomial_baseline_correction
from efecto_filtrado.processing.filters import butterworth_bandpass_frequency_domain, butterworth_bandpass_gain


def compute_usable_period_from_flc(flc: float, factor: float = 1.25) -> float:
    """Compute usable period as 1 / (factor * f_lc)."""
    try:
        flc_value = float(flc)
        factor_value = float(factor)
    except (TypeError, ValueError):
        return math.nan
    if not np.isfinite(flc_value) or flc_value <= 0 or factor_value <= 0:
        return math.nan
    return 1.0 / (factor_value * flc_value)


def compare_filter_gain(
    frequencies: np.ndarray,
    flc_a: float,
    flc_b: float,
    fhc: float,
    order: int,
    *,
    periods_for_gain_check_sec: list[float] | None = None,
) -> pd.DataFrame:
    """Compare Butterworth gains for two low-cut frequencies."""
    freq = np.asarray(frequencies, dtype=float)
    periods = periods_for_gain_check_sec or [1, 2, 5, 10]
    if freq.size == 0 or not (_finite(flc_a) and _finite(flc_b) and _finite(fhc)):
        return pd.DataFrame([_empty_gain_row(flc_a, flc_b, fhc, order, periods)])
    gain_a = butterworth_bandpass_gain(freq, flc_a, fhc, order=order)
    gain_b = butterworth_bandpass_gain(freq, flc_b, fhc, order=order)
    diff = gain_b - gain_a
    low_band = freq <= max(float(flc_a), float(flc_b), 1.0)
    row = {
        "flc_a": float(flc_a),
        "flc_b": float(flc_b),
        "fhc": float(fhc),
        "order": int(order),
        "max_abs_gain_difference": float(np.nanmax(np.abs(diff))),
        "mean_abs_gain_difference_low_frequency_band": float(np.nanmean(np.abs(diff[low_band])))
        if low_band.any()
        else math.nan,
    }
    for period in periods:
        f_check = 1.0 / float(period)
        gain_a_p = float(np.interp(f_check, freq, gain_a, left=np.nan, right=np.nan))
        gain_b_p = float(np.interp(f_check, freq, gain_b, left=np.nan, right=np.nan))
        row[f"gain_difference_at_period_{_period_label(period)}s"] = gain_b_p - gain_a_p
    return pd.DataFrame([row])


def process_signal_with_flc(
    time: np.ndarray,
    acc: np.ndarray,
    *,
    flc: float,
    fhc: float,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Filter and baseline-correct one acceleration signal using a supplied f_lc."""
    processing = config.get("processing", config)
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    dt = _median_dt(time_arr)
    filter_cfg = processing.get("filter", {})
    baseline_cfg = processing.get("baseline", {})
    integration_cfg = processing.get("integration", {})
    acc_filtered = butterworth_bandpass_frequency_domain(
        acc_arr,
        dt,
        flc,
        fhc,
        order=int(filter_cfg.get("order", 4)),
    )
    corrected = apply_polynomial_baseline_correction(
        time_arr,
        acc_filtered,
        dt,
        order=int(baseline_cfg.get("polynomial_order", 6)),
        constrain_0_1=bool(baseline_cfg.get("constrain_constant_and_linear_terms_to_zero", True)),
        initial_velocity=float(integration_cfg.get("initial_velocity", 0.0)),
        initial_displacement=float(integration_cfg.get("initial_displacement", 0.0)),
    )
    return {
        "time": time_arr,
        "acc": corrected["acc_corrected"],
        "vel": corrected["vel_corrected"],
        "dis": corrected["disp_corrected"],
    }


def compare_processed_signal_sets(
    reference: dict[str, np.ndarray],
    candidate: dict[str, np.ndarray],
    *,
    record_id: str,
    component: str,
    variant_label: str,
) -> list[dict[str, Any]]:
    """Compare candidate acc/vel/dis arrays against a reference processed with H5 f_lc."""
    rows = []
    for signal_type in ["acc", "vel", "dis"]:
        metrics = _compare_arrays(reference.get(signal_type, np.array([])), candidate.get(signal_type, np.array([])))
        rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "variant_label": variant_label,
                "signal_type": signal_type,
                **metrics,
            }
        )
    return rows


def _compare_arrays(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(a, dtype=float)
    cand = np.asarray(b, dtype=float)
    n = min(ref.size, cand.size)
    if n < 2:
        return _empty_signal_metrics("SKIPPED_TOO_SHORT")
    ref = ref[:n]
    cand = cand[:n]
    mask = np.isfinite(ref) & np.isfinite(cand)
    if mask.sum() < 2:
        return _empty_signal_metrics("SKIPPED_NONFINITE")
    ref = ref[mask]
    cand = cand[mask]
    diff = cand - ref
    peak_ref = _abs_peak(ref)
    peak_cand = _abs_peak(cand)
    return {
        "status": "OK",
        "n_samples": int(ref.size),
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "max_abs_error": float(np.max(np.abs(diff))),
        "correlation": _correlation(ref, cand),
        "relative_peak_error": (peak_cand - peak_ref) / peak_ref if peak_ref != 0 else math.nan,
        "pgd_reference": peak_ref,
        "pgd_candidate": peak_cand,
        "pgd_difference": peak_cand - peak_ref,
        "final_displacement_difference": float(cand[-1] - ref[-1]),
    }


def _empty_gain_row(flc_a: float, flc_b: float, fhc: float, order: int, periods: list[float]) -> dict[str, Any]:
    row = {
        "flc_a": flc_a,
        "flc_b": flc_b,
        "fhc": fhc,
        "order": order,
        "max_abs_gain_difference": math.nan,
        "mean_abs_gain_difference_low_frequency_band": math.nan,
    }
    for period in periods:
        row[f"gain_difference_at_period_{_period_label(period)}s"] = math.nan
    return row


def _empty_signal_metrics(status: str) -> dict[str, Any]:
    return {
        "status": status,
        "n_samples": 0,
        "rmse": math.nan,
        "max_abs_error": math.nan,
        "correlation": math.nan,
        "relative_peak_error": math.nan,
        "pgd_reference": math.nan,
        "pgd_candidate": math.nan,
        "pgd_difference": math.nan,
        "final_displacement_difference": math.nan,
    }


def _period_label(period: float) -> str:
    return str(period).replace(".", "p").rstrip("0").rstrip("p")


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _median_dt(time: np.ndarray) -> float:
    if time.size < 2:
        raise ValueError("At least two time samples are required.")
    diffs = np.diff(time)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    if diffs.size == 0:
        raise ValueError("Invalid time vector.")
    return float(np.median(diffs))


def _abs_peak(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.max(np.abs(finite))) if finite.size else math.nan


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])
