"""Empirical raw-to-processed transfer and filter implementation audits."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.filters import (
    butterworth_bandpass_frequency_domain,
    butterworth_bandpass_gain,
)
from efecto_filtrado.replication.compare_processed_signals import compare_time_series


def compute_empirical_transfer(
    raw_acc: np.ndarray,
    h5_processed_acc: np.ndarray,
    dt: float,
    config: dict[str, Any] | None = None,
    *,
    flc_h5: float = math.nan,
    flc_recomputed: float = math.nan,
    fhc: float = math.nan,
    order: int = 4,
) -> pd.DataFrame:
    """Compute empirical FAS transfer H_emp = FAS_processed / FAS_raw."""
    raw = np.asarray(raw_acc, dtype=float)
    processed = np.asarray(h5_processed_acc, dtype=float)
    n = min(raw.size, processed.size)
    if n < 2 or not np.isfinite(dt) or dt <= 0:
        return pd.DataFrame()
    raw = raw[:n]
    processed = processed[:n]
    freq = np.fft.rfftfreq(n, d=float(dt))
    fas_raw = np.abs(np.fft.rfft(raw))
    fas_h5 = np.abs(np.fft.rfft(processed))
    with np.errstate(divide="ignore", invalid="ignore"):
        h_emp = fas_h5 / fas_raw
    h_emp[~np.isfinite(h_emp)] = np.nan
    gain_h5 = butterworth_bandpass_gain(freq, flc_h5, fhc, order=order) if _finite(flc_h5) and _finite(fhc) else np.nan
    gain_recomputed = (
        butterworth_bandpass_gain(freq, flc_recomputed, fhc, order=order)
        if _finite(flc_recomputed) and _finite(fhc)
        else np.nan
    )
    return pd.DataFrame(
        {
            "frequency_hz": freq,
            "FAS_raw": fas_raw,
            "FAS_H5_processed": fas_h5,
            "H_empirical": h_emp,
            "butterworth_gain_h5_flc": gain_h5,
            "butterworth_gain_recomputed_flc": gain_recomputed,
        }
    )


def summarize_empirical_transfer(
    transfer_df: pd.DataFrame,
    *,
    flc_h5: float = math.nan,
    flc_recomputed: float = math.nan,
) -> dict[str, Any]:
    """Summarize empirical transfer against H5 and recomputed Butterworth gains."""
    if transfer_df.empty:
        return _empty_transfer_summary("EMPTY_TRANSFER")
    freq = pd.to_numeric(transfer_df["frequency_hz"], errors="coerce").to_numpy(dtype=float)
    h_emp = pd.to_numeric(transfer_df["H_empirical"], errors="coerce").to_numpy(dtype=float)
    gain_h5 = pd.to_numeric(transfer_df.get("butterworth_gain_h5_flc"), errors="coerce").to_numpy(dtype=float)
    gain_rec = pd.to_numeric(transfer_df.get("butterworth_gain_recomputed_flc"), errors="coerce").to_numpy(dtype=float)
    low_mask = np.isfinite(freq) & (freq > 0) & (freq <= max(_safe_float(flc_h5), _safe_float(flc_recomputed), 1.0))
    f50 = _frequency_for_empirical_gain(freq, h_emp, 0.50)
    f90 = _frequency_for_empirical_gain(freq, h_emp, 0.90)
    equivalent = f50
    return {
        "status": "OK",
        "low_frequency_transfer_rmse_vs_butterworth_h5_flc": _rmse(h_emp[low_mask], gain_h5[low_mask]),
        "low_frequency_transfer_rmse_vs_butterworth_recomputed_flc": _rmse(h_emp[low_mask], gain_rec[low_mask]),
        "frequency_of_50_percent_empirical_gain": f50,
        "frequency_of_90_percent_empirical_gain": f90,
        "equivalent_empirical_flc": equivalent,
        "does_empirical_transfer_match_h5_flc_boolean": bool(
            np.isfinite(equivalent) and np.isfinite(flc_h5) and abs(math.log(equivalent / flc_h5)) <= 0.25
        )
        if equivalent > 0 and flc_h5 > 0
        else False,
    }


def audit_filter_implementation(
    time: np.ndarray,
    acc: np.ndarray,
    h5_processed_acc: dict[str, np.ndarray],
    *,
    flc: float,
    fhc: float,
    order: int = 4,
) -> pd.DataFrame:
    """Compare diagnostic filter implementations against H5 processed acceleration."""
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    if time_arr.size < 2 or acc_arr.size != time_arr.size:
        return pd.DataFrame([{"implementation": "frequency_domain", "status": "FAILED_INVALID_SIGNAL"}])
    dt = float(np.nanmedian(np.diff(time_arr)))
    variants = {"frequency_domain": butterworth_bandpass_frequency_domain(acc_arr, dt, flc, fhc, order=order)}
    try:
        from scipy import signal  # type: ignore

        sos = signal.butter(order, [flc, fhc], btype="bandpass", fs=1.0 / dt, output="sos")
        variants["scipy_sosfiltfilt"] = signal.sosfiltfilt(sos, acc_arr)
    except Exception as exc:  # noqa: BLE001 - scipy variant is diagnostic only.
        variants["scipy_sosfiltfilt"] = np.array([])
        scipy_error = str(exc)
    else:
        scipy_error = ""
    rows: list[dict[str, Any]] = []
    ref_time = np.asarray(h5_processed_acc.get("time", []), dtype=float)
    ref_values = np.asarray(h5_processed_acc.get("values", []), dtype=float)
    for name, values in variants.items():
        if values.size < 2:
            metrics = {"status": "FAILED", "rmse": math.nan, "correlation": math.nan, "relative_peak_error": math.nan}
            notes = scipy_error if name == "scipy_sosfiltfilt" else "No filtered values."
        else:
            comparison = compare_time_series(time_arr, values, ref_time, ref_values)
            metrics = {
                "status": comparison["status"],
                "rmse": comparison["rmse"],
                "correlation": comparison["correlation"],
                "relative_peak_error": comparison["relative_peak_error"],
            }
            notes = ""
        rows.append(
            {
                "implementation": name,
                **metrics,
                "low_frequency_FAS_error": math.nan,
                "peak_error": metrics["relative_peak_error"],
                "residual_low_frequency_energy": math.nan,
                "notes": notes,
            }
        )
    return pd.DataFrame(rows)


def _frequency_for_empirical_gain(freq: np.ndarray, gain: np.ndarray, target: float) -> float:
    mask = np.isfinite(freq) & np.isfinite(gain) & (freq > 0)
    if mask.sum() == 0:
        return math.nan
    f = freq[mask]
    g = gain[mask]
    above = np.where(g >= float(target))[0]
    return float(f[above[0]]) if above.size else math.nan


def _rmse(a: np.ndarray, b: np.ndarray) -> float:
    mask = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[mask] - b[mask]) ** 2))) if mask.sum() else math.nan


def _empty_transfer_summary(status: str) -> dict[str, Any]:
    return {
        "status": status,
        "low_frequency_transfer_rmse_vs_butterworth_h5_flc": math.nan,
        "low_frequency_transfer_rmse_vs_butterworth_recomputed_flc": math.nan,
        "frequency_of_50_percent_empirical_gain": math.nan,
        "frequency_of_90_percent_empirical_gain": math.nan,
        "equivalent_empirical_flc": math.nan,
        "does_empirical_transfer_match_h5_flc_boolean": False,
    }


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan
