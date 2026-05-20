"""SNR construction and Konno-Ohmachi smoothing audit utilities."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.fas import resample_or_interpolate_fas
from efecto_filtrado.processing.snr import compute_snr, konno_ohmachi_smooth
from efecto_filtrado.processing.windows import get_windows_from_h5_metadata
from efecto_filtrado.replication.flc_causal_diagnostics import compute_snr_at_reference_flc
from efecto_filtrado.replication.flc_diagnostics import select_flc_with_rule


def run_snr_smoothing_audit(record: dict[str, Any], component: str, config: dict[str, Any]) -> pd.DataFrame:
    """Audit SNR smoothing variants for one record/component."""
    processing = config.get("processing", config)
    audit_cfg = processing.get("integrated_processing_audit", {})
    snr_cfg = audit_cfg.get("snr", processing.get("snr", {}))
    threshold = float(snr_cfg.get("threshold", processing.get("snr", {}).get("threshold", 3.0)))
    persistent = snr_cfg.get("persistent_crossing", {})
    b_values = snr_cfg.get("konno_b_values", [20])
    smoothing_methods = snr_cfg.get("smoothing_methods", ["smooth_ratio", "ratio_of_smoothed_fas"])
    crossing_rules = snr_cfg.get("crossing_rules", ["first_crossing", "first_persistent_crossing"])

    try:
        curves = compute_snr_construction_curves(record["time"], record["acc"], record["metadata"], b_values=b_values)
    except Exception as exc:  # noqa: BLE001 - one failed component should produce a row.
        return pd.DataFrame(
            [
                {
                    "RecordID": record.get("RecordID"),
                    "component": component,
                    "status": "FAILED",
                    "notes": str(exc),
                }
            ]
        )

    flc_h5 = _safe_float(record.get(f"f_lc_{component}_h5", record.get("flc_h5")))
    current_flc = _safe_float(record.get(f"f_lc_{component}_recomputed", record.get("flc_recomputed")))
    baseline_error = _log_error(current_flc, flc_h5)
    rows: list[dict[str, Any]] = []
    for method in smoothing_methods:
        for b_value in b_values:
            curve_key = f"{method}_b{_label_number(b_value)}"
            curve = curves[curve_key]
            freq = curve["freq"]
            snr_values = curve["snr"]
            snr_at_h5 = compute_snr_at_reference_flc(
                freq,
                snr_values,
                flc_h5,
                snr_threshold=threshold,
                min_consecutive_points=int(persistent.get("min_consecutive_points", 3)),
                min_bandwidth_hz=float(persistent.get("min_bandwidth_hz", 0.02)),
            )
            selections = {
                rule: _select_rule(freq, snr_values, threshold, rule, persistent, processing, flc_h5)
                for rule in crossing_rules
            }
            for rule, selected in selections.items():
                selected_flc = _safe_float(selected.get("selected_flc"))
                error = _log_error(selected_flc, flc_h5)
                rows.append(
                    {
                        "RecordID": record.get("RecordID"),
                        "component": component,
                        "status": selected.get("status", "OK"),
                        "smoothing_method": method,
                        "konno_b": float(b_value),
                        "crossing_rule": rule,
                        "f_lc_selected": selected_flc,
                        "f_lc_H5": flc_h5,
                        "SNR_at_f_lc_H5": snr_at_h5["snr_interpolated_at_h5"],
                        "first_crossing": selections.get("first_crossing", {}).get("selected_flc", math.nan),
                        "first_persistent_crossing": selections.get("first_persistent_crossing", {}).get(
                            "selected_flc", math.nan
                        ),
                        "first_stable_band": selections.get("first_stable_band", {}).get("selected_flc", math.nan),
                        "closest_crossing_to_h5": selections.get("closest_crossing_to_h5", {}).get(
                            "selected_flc", math.nan
                        ),
                        "error_log_abs": error,
                        "improvement_vs_current": (baseline_error - error) / baseline_error
                        if np.isfinite(baseline_error) and baseline_error > 0 and np.isfinite(error)
                        else math.nan,
                        "does_h5_satisfy_snr_threshold": snr_at_h5["h5_flc_satisfies_snr_threshold"],
                        "does_variant_explain_h5_boolean": bool(np.isfinite(error) and error <= 0.05),
                        "notes": selected.get("notes", ""),
                    }
                )
    return pd.DataFrame(rows)


def compute_snr_construction_curves(
    time: np.ndarray,
    acc: np.ndarray,
    metadata: dict[str, Any],
    *,
    b_values: list[float] | tuple[float, ...],
) -> dict[str, dict[str, np.ndarray]]:
    """Compute raw SNR and smoothing construction variants for configured b values."""
    windows = get_windows_from_h5_metadata(metadata)
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    noise_t, noise = _slice(time_arr, acc_arr, windows["noise"].start, windows["noise"].end)
    s_t, s_values = _slice(time_arr, acc_arr, windows["s_wave"].start, windows["s_wave"].end)
    if noise_t.size < 2 or s_t.size < 2:
        raise ValueError("Noise or S window has fewer than two samples.")
    freq_noise, fas_noise = _compute_fas(noise_t, noise)
    freq_s, fas_s = _compute_fas(s_t, s_values)
    freq, snr_raw = compute_snr(freq_s, fas_s, freq_noise, fas_noise)
    noise_interp = resample_or_interpolate_fas(freq_noise, fas_noise, freq)
    curves: dict[str, dict[str, np.ndarray]] = {
        "raw": {
            "freq": freq,
            "snr": snr_raw,
            "fas_noise": noise_interp,
            "fas_s": fas_s[: freq.size],
        }
    }
    for b_value in b_values:
        label = _label_number(b_value)
        curves[f"smooth_ratio_b{label}"] = {
            "freq": freq,
            "snr": konno_ohmachi_smooth(freq, snr_raw, b=float(b_value)),
            "fas_noise": noise_interp,
            "fas_s": fas_s[: freq.size],
        }
        fas_s_smooth = konno_ohmachi_smooth(freq, fas_s[: freq.size], b=float(b_value))
        fas_noise_smooth = konno_ohmachi_smooth(freq, noise_interp, b=float(b_value))
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = fas_s_smooth / fas_noise_smooth
        ratio[~np.isfinite(ratio)] = np.nan
        curves[f"ratio_of_smoothed_fas_b{label}"] = {
            "freq": freq,
            "snr": ratio,
            "fas_noise": noise_interp,
            "fas_s": fas_s[: freq.size],
        }
    return curves


def local_snr_table_around_h5(
    freq: np.ndarray,
    fas_noise: np.ndarray,
    fas_s: np.ndarray,
    snr_raw: np.ndarray,
    curves: dict[str, dict[str, np.ndarray]],
    flc_h5: float,
    *,
    half_bins: int = 15,
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Return a local SNR/FAS table around the closest FFT bin to H5 f_lc."""
    freq_arr = np.asarray(freq, dtype=float)
    if freq_arr.size == 0 or not np.isfinite(flc_h5):
        return pd.DataFrame()
    center = int(np.nanargmin(np.abs(freq_arr - float(flc_h5))))
    start = max(0, center - int(half_bins))
    end = min(freq_arr.size, center + int(half_bins) + 1)
    rows: list[dict[str, Any]] = []
    for index in range(start, end):
        row = {
            "index": index,
            "frequency_hz": float(freq_arr[index]),
            "delta_to_h5": float(freq_arr[index] - float(flc_h5)),
            "FAS_noise": _safe_index(fas_noise, index),
            "FAS_S": _safe_index(fas_s, index),
            "SNR_raw": _safe_index(snr_raw, index),
            "SNR_smooth_ratio_b20": _curve_value(curves, "smooth_ratio_b20", index),
            "SNR_ratio_of_smoothed_fas_b20": _curve_value(curves, "ratio_of_smoothed_fas_b20", index),
            "SNR_smooth_ratio_b10": _curve_value(curves, "smooth_ratio_b10", index),
            "SNR_smooth_ratio_b40": _curve_value(curves, "smooth_ratio_b40", index),
        }
        row["above_threshold_b20"] = bool(_safe_float(row["SNR_smooth_ratio_b20"]) >= threshold)
        row["above_threshold_ratio_smoothed"] = bool(_safe_float(row["SNR_ratio_of_smoothed_fas_b20"]) >= threshold)
        rows.append(row)
    return pd.DataFrame(rows)


def _select_rule(
    freq: np.ndarray,
    snr: np.ndarray,
    threshold: float,
    rule: str,
    persistent: dict[str, Any],
    processing: dict[str, Any],
    flc_h5: float,
) -> dict[str, Any]:
    rule_map = {
        "first_crossing": "first_crossing_from_low_frequency",
        "first_persistent_crossing": "first_persistent_crossing",
        "first_stable_band": "first_persistent_crossing",
        "closest_crossing_to_h5": "closest_crossing_to_h5_value",
    }
    return select_flc_with_rule(
        freq,
        snr,
        threshold,
        rule_map.get(rule, rule),
        {
            "min_consecutive_points": int(persistent.get("min_consecutive_points", 3)),
            "min_bandwidth_hz": float(persistent.get("min_bandwidth_hz", 0.02)),
            "flc_min_hz": float(processing.get("snr", {}).get("flc_min_hz", 0.02)),
            "target_flc_h5": flc_h5,
        },
    )


def _compute_fas(time: np.ndarray, signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dt = float(np.nanmedian(np.diff(time)))
    freq = np.fft.rfftfreq(signal.size, d=dt)
    fas = np.abs(np.fft.rfft(signal))
    return freq, fas


def _slice(time: np.ndarray, signal: np.ndarray, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    if end <= start:
        raise ValueError("Window has non-positive duration.")
    mask = (time >= float(start)) & (time <= float(end))
    return time[mask], signal[mask]


def _curve_value(curves: dict[str, dict[str, np.ndarray]], key: str, index: int) -> float:
    if key not in curves:
        return math.nan
    return _safe_index(curves[key]["snr"], index)


def _safe_index(values: np.ndarray, index: int) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr[index]) if 0 <= index < arr.size and np.isfinite(arr[index]) else math.nan


def _log_error(value: float, reference: float) -> float:
    return abs(math.log(value / reference)) if value > 0 and reference > 0 else math.nan


def _label_number(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else str(value).replace(".", "p")


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan
