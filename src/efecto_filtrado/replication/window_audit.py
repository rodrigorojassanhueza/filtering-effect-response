"""Window reconstruction and quality audits for Bastias/BM16 processing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


WINDOW_NAMES = ["noise", "p_wave", "s_wave", "coda"]


def reconstruct_bm16_windows(metadata: dict[str, Any], t_end: float) -> dict[str, float]:
    """Reconstruct BM16-style window markers from H5 arrival metadata."""
    tp = _safe_float(metadata.get("tP_rec"))
    ts = _safe_float(metadata.get("tS_rec"))
    s_end = _safe_float(metadata.get("S_end"))
    if not all(np.isfinite(value) for value in [tp, ts, s_end, t_end]):
        return {
            "NoiseStart_BM16": math.nan,
            "CodaStart_BM16": math.nan,
            "CodaEnd_BM16": math.nan,
            "DS_BM16": math.nan,
        }
    ds = s_end - ts
    if ds <= 0:
        return {
            "NoiseStart_BM16": math.nan,
            "CodaStart_BM16": math.nan,
            "CodaEnd_BM16": math.nan,
            "DS_BM16": ds,
        }
    coda_end = min(float(t_end), ts + 3.0 * ds)
    coda_start = max(s_end, coda_end - ds)
    return {
        "NoiseStart_BM16": max(0.0, tp - ds),
        "CodaStart_BM16": coda_start,
        "CodaEnd_BM16": coda_end,
        "DS_BM16": ds,
    }


def compute_s_end_cav80(
    time: np.ndarray,
    acc: np.ndarray,
    t_s: float,
    fraction: float = 0.80,
) -> float:
    """Return the time where post-S cumulative absolute acceleration reaches a fraction."""
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    if time_arr.size < 2 or acc_arr.size != time_arr.size or not np.isfinite(t_s):
        return math.nan
    mask = time_arr >= float(t_s)
    if mask.sum() < 2:
        return math.nan
    t = time_arr[mask]
    a = np.abs(acc_arr[mask])
    dt = np.diff(t)
    increments = 0.5 * (a[1:] + a[:-1]) * dt
    cumulative = np.concatenate([[0.0], np.cumsum(increments)])
    total = float(cumulative[-1])
    if not np.isfinite(total) or total <= 0:
        return math.nan
    target = float(fraction) * total
    return float(np.interp(target, cumulative, t))


def audit_h5_windows(
    record: Any,
    h5_metadata: dict[str, Any],
    raw_signals: dict[str, dict[str, Any]],
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compare H5 window markers against BM16 reconstruction and CAV80 S-end."""
    cfg = (config or {}).get("processing", config or {})
    fraction = float(cfg.get("windows", {}).get("s_end_cav_fraction", 0.80))
    record_id = str(h5_metadata.get("RecordID") or getattr(record, "record_id", "") or "")
    rows: list[dict[str, Any]] = []
    for component in ["N", "E", "Z"]:
        signal = raw_signals.get(f"raw_{component}_acc", {})
        time = np.asarray(signal.get("time", []), dtype=float)
        acc = np.asarray(signal.get("values", []), dtype=float)
        t_end = float(np.nanmax(time)) if time.size else math.nan
        bm16 = reconstruct_bm16_windows(h5_metadata, t_end)
        s_end_cav80 = compute_s_end_cav80(time, acc, _safe_float(h5_metadata.get("tS_rec")), fraction=fraction)
        row = {
            "RecordID": record_id,
            "component": component,
            "tP_rec": _safe_float(h5_metadata.get("tP_rec")),
            "tS_rec": _safe_float(h5_metadata.get("tS_rec")),
            "S_end_H5": _safe_float(h5_metadata.get("S_end")),
            "S_end_CAV80": s_end_cav80,
            "NoiseStart_H5": _safe_float(h5_metadata.get("NoiseStart")),
            "NoiseStart_BM16": bm16["NoiseStart_BM16"],
            "CodaStart_H5": _safe_float(h5_metadata.get("CodaStart")),
            "CodaStart_BM16": bm16["CodaStart_BM16"],
            "CodaEnd_H5": _safe_float(h5_metadata.get("CodaEnd")),
            "CodaEnd_BM16": bm16["CodaEnd_BM16"],
        }
        row["delta_S_end"] = row["S_end_H5"] - row["S_end_CAV80"]
        row["delta_NoiseStart"] = row["NoiseStart_H5"] - row["NoiseStart_BM16"]
        row["delta_CodaStart"] = row["CodaStart_H5"] - row["CodaStart_BM16"]
        row["delta_CodaEnd"] = row["CodaEnd_H5"] - row["CodaEnd_BM16"]
        row["window_status"], row["notes"] = _window_status(row, time)
        rows.append(row)
    return pd.DataFrame(rows)


def compute_window_quality_metrics(
    time: np.ndarray,
    acc: np.ndarray,
    windows: dict[str, Any],
) -> pd.DataFrame:
    """Compute compact noise/S/coda quality indicators for one component."""
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    if time_arr.size < 2 or acc_arr.size != time_arr.size:
        return pd.DataFrame([_empty_quality_row("INVALID_WINDOWS", "Invalid signal.")])
    try:
        segments = {name: _segment(time_arr, acc_arr, _start(windows[name]), _end(windows[name])) for name in WINDOW_NAMES}
    except Exception as exc:  # noqa: BLE001 - diagnostic should return a row.
        return pd.DataFrame([_empty_quality_row("INVALID_WINDOWS", str(exc))])

    noise_t, noise = segments["noise"]
    s_t, s_values = segments["s_wave"]
    row = {
        "noise_duration": _duration(noise_t),
        "s_window_duration": _duration(s_t),
        "noise_peak_abs": _abs_peak(noise),
        "s_peak_abs": _abs_peak(s_values),
        "noise_rms": _rms(noise),
        "s_rms": _rms(s_values),
        "noise_trend_slope": _trend_slope(noise_t, noise),
        "noise_nonstationarity_index": _nonstationarity_index(noise),
        "contains_large_transient_boolean": False,
    }
    row["noise_to_s_peak_ratio"] = _safe_ratio(row["noise_peak_abs"], row["s_peak_abs"])
    row["noise_to_s_rms_ratio"] = _safe_ratio(row["noise_rms"], row["s_rms"])
    row["contains_large_transient_boolean"] = bool(
        np.isfinite(row["noise_peak_abs"])
        and np.isfinite(row["noise_rms"])
        and row["noise_rms"] > 0
        and row["noise_peak_abs"] / row["noise_rms"] > 8.0
    )
    energies = {name: _energy(values) for name, (_, values) in segments.items()}
    total_energy = sum(value for value in energies.values() if np.isfinite(value))
    for name, value in energies.items():
        row[f"{name}_energy_fraction"] = value / total_energy if total_energy > 0 else math.nan
    row["s_window_energy_fraction"] = row.pop("s_wave_energy_fraction")
    row["p_window_energy_fraction"] = row.pop("p_wave_energy_fraction")
    row["quality_class"], row["quality_notes"] = classify_window_quality(row)
    return pd.DataFrame([row])


def classify_window_quality(row: dict[str, Any] | pd.Series) -> tuple[str, str]:
    """Classify noise/S window quality from metric values."""
    data = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    noise_duration = _safe_float(data.get("noise_duration"))
    s_duration = _safe_float(data.get("s_window_duration"))
    nonstationarity = _safe_float(data.get("noise_nonstationarity_index"))
    noise_to_s = _safe_float(data.get("noise_to_s_rms_ratio"))
    if not np.isfinite(noise_duration) or not np.isfinite(s_duration) or noise_duration <= 0 or s_duration <= 0:
        return "INVALID_WINDOWS", "Noise or S window is empty or non-positive."
    if noise_duration < 5.0:
        return "NOISE_WINDOW_SHORT", "Noise window duration is short."
    if np.isfinite(nonstationarity) and nonstationarity > 2.0:
        return "NOISE_WINDOW_NONSTATIONARY", "Noise RMS changes strongly across the window."
    if bool(data.get("contains_large_transient_boolean")):
        return "NOISE_WINDOW_HAS_TRANSIENT", "Noise window has a large transient."
    if s_duration < 2.0:
        return "S_WINDOW_TOO_SHORT", "S window duration is short."
    if np.isfinite(noise_to_s) and noise_to_s > 0.8:
        return "S_WINDOW_LOW_ENERGY", "Noise RMS is close to S-window RMS."
    return "GOOD_NOISE_WINDOW", "No obvious window-quality warning."


def _window_status(row: dict[str, Any], time: np.ndarray) -> tuple[str, str]:
    required = ["NoiseStart_H5", "tP_rec", "tS_rec", "S_end_H5", "CodaStart_H5", "CodaEnd_H5"]
    missing = [key for key in required if not np.isfinite(_safe_float(row.get(key)))]
    if missing:
        return "INVALID_WINDOWS", f"Missing markers: {', '.join(missing)}"
    values = [row[key] for key in required]
    if any(values[idx + 1] < values[idx] for idx in range(len(values) - 1)):
        return "INVALID_WINDOWS", "H5 markers are not monotonically increasing."
    if time.size and (values[0] < np.nanmin(time) or values[-1] > np.nanmax(time)):
        return "WINDOWS_OUTSIDE_RECORD", "At least one H5 marker is outside the signal time range."
    return "OK", "H5 markers are usable for diagnostics."


def _segment(time: np.ndarray, acc: np.ndarray, start: float, end: float) -> tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        raise ValueError("Window has non-positive duration.")
    mask = (time >= start) & (time <= end)
    return time[mask], acc[mask]


def _empty_quality_row(status: str, notes: str) -> dict[str, Any]:
    return {
        "noise_duration": math.nan,
        "s_window_duration": math.nan,
        "noise_peak_abs": math.nan,
        "s_peak_abs": math.nan,
        "noise_to_s_peak_ratio": math.nan,
        "noise_rms": math.nan,
        "s_rms": math.nan,
        "noise_to_s_rms_ratio": math.nan,
        "noise_trend_slope": math.nan,
        "noise_nonstationarity_index": math.nan,
        "contains_large_transient_boolean": False,
        "s_window_energy_fraction": math.nan,
        "p_window_energy_fraction": math.nan,
        "coda_energy_fraction": math.nan,
        "quality_class": status,
        "quality_notes": notes,
    }


def _start(window: Any) -> float:
    return _safe_float(getattr(window, "start", window.get("start") if isinstance(window, dict) else math.nan))


def _end(window: Any) -> float:
    return _safe_float(getattr(window, "end", window.get("end") if isinstance(window, dict) else math.nan))


def _duration(time: np.ndarray) -> float:
    return float(time[-1] - time[0]) if time.size >= 2 else math.nan


def _abs_peak(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(np.abs(finite))) if finite.size else math.nan


def _rms(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.sqrt(np.mean(finite**2))) if finite.size else math.nan


def _energy(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.sum(finite**2)) if finite.size else math.nan


def _trend_slope(time: np.ndarray, values: np.ndarray) -> float:
    if time.size < 2 or values.size < 2:
        return math.nan
    try:
        return float(np.polyfit(time - time[0], values, 1)[0])
    except np.linalg.LinAlgError:
        return math.nan


def _nonstationarity_index(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size < 10:
        return math.nan
    chunks = np.array_split(finite, 4)
    rms_values = np.array([_rms(chunk) for chunk in chunks], dtype=float)
    min_rms = float(np.nanmin(rms_values))
    max_rms = float(np.nanmax(rms_values))
    if min_rms <= 0:
        return math.inf if max_rms > 0 else math.nan
    return max_rms / min_rms


def _safe_ratio(numerator: float, denominator: float) -> float:
    return numerator / denominator if np.isfinite(numerator) and np.isfinite(denominator) and denominator != 0 else math.nan


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan
