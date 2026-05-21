"""Primera replica del procesamiento Bastias/BM16 para un H5 individual."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Any

import numpy as np

from efecto_filtrado.io.h5_reader import get_h5_record_summary, read_all_available_signals
from efecto_filtrado.processing.baseline import apply_polynomial_baseline_correction
from efecto_filtrado.processing.fas import compute_fas, resample_or_interpolate_fas
from efecto_filtrado.processing.filters import butterworth_bandpass_frequency_domain
from efecto_filtrado.processing.snr import compute_snr, konno_ohmachi_smooth, select_flc_from_snr
from efecto_filtrado.processing.windows import (
    ProcessingWindow,
    get_windows_from_h5_metadata,
    slice_signal_by_time,
    validate_windows_against_time,
)


@dataclass
class ComponentProcessingResult:
    """Processing outputs and diagnostics for one component."""

    component: str
    status: str
    warnings: list[str] = field(default_factory=list)
    time: np.ndarray = field(default_factory=lambda: np.array([]))
    acc_raw: np.ndarray = field(default_factory=lambda: np.array([]))
    acc_raw_demeaned: np.ndarray = field(default_factory=lambda: np.array([]))
    acc_filtered: np.ndarray = field(default_factory=lambda: np.array([]))
    acc_corrected: np.ndarray = field(default_factory=lambda: np.array([]))
    vel_corrected: np.ndarray = field(default_factory=lambda: np.array([]))
    disp_corrected: np.ndarray = field(default_factory=lambda: np.array([]))
    vel_raw: np.ndarray = field(default_factory=lambda: np.array([]))
    disp_raw: np.ndarray = field(default_factory=lambda: np.array([]))
    poly_disp: np.ndarray = field(default_factory=lambda: np.array([]))
    poly_acc_correction: np.ndarray = field(default_factory=lambda: np.array([]))
    poly_coeffs: np.ndarray = field(default_factory=lambda: np.array([]))
    windows: dict[str, ProcessingWindow] = field(default_factory=dict)
    freq_s: np.ndarray = field(default_factory=lambda: np.array([]))
    fas_s: np.ndarray = field(default_factory=lambda: np.array([]))
    freq_noise: np.ndarray = field(default_factory=lambda: np.array([]))
    fas_noise: np.ndarray = field(default_factory=lambda: np.array([]))
    freq_snr: np.ndarray = field(default_factory=lambda: np.array([]))
    snr_raw: np.ndarray = field(default_factory=lambda: np.array([]))
    snr_smoothed: np.ndarray = field(default_factory=lambda: np.array([]))
    flc_selected: float = math.nan
    fhc_used: float = math.nan
    fhc_source: str = ""
    dt: float = math.nan
    mean_removed: float = math.nan


@dataclass
class SingleRecordProcessingResult:
    """Processing result for one H5 record."""

    h5_path: Path
    metadata: dict[str, Any]
    raw_metadata: dict[str, Any]
    components: dict[str, ComponentProcessingResult]
    h5_processed_signals: dict[str, dict[str, Any]]
    warnings: list[str] = field(default_factory=list)


def process_component_bastias(
    time: np.ndarray,
    acc_raw: np.ndarray,
    component: str,
    metadata: dict[str, Any],
    config: dict[str, Any],
) -> ComponentProcessingResult:
    """Process one acceleration component using H5 windows and BM16-style steps."""
    processing = _processing_config(config)
    result = ComponentProcessingResult(
        component=component,
        status="FAILED_NOT_STARTED",
        time=np.asarray(time, dtype=float),
        acc_raw=np.asarray(acc_raw, dtype=float),
    )
    try:
        result.dt = _median_dt(result.time)
        windows = get_windows_from_h5_metadata(metadata)
        result.windows = windows
        window_warnings = validate_windows_against_time(windows, result.time)
        if window_warnings:
            result.status = "FAILED_INVALID_WINDOWS"
            result.warnings.extend(window_warnings)
            return result

        acc_work = result.acc_raw.copy()
        
        # New Feature: Optional Database Time Common Alignment
        if processing.get("use_database_time_common", False) and "database_processed_time" in metadata:
            ref_time = np.asarray(metadata["database_processed_time"], dtype=float)
            noise_start = float(windows["noise"].start)
            if np.isfinite(noise_start) and ref_time.size > 1:
                ref_relative = ref_time - ref_time[0]
                target_raw_time = noise_start + ref_relative
                
                order = np.argsort(result.time)
                raw_time_sorted = result.time[order]
                raw_acc_sorted = acc_work[order]
                finite = np.isfinite(raw_time_sorted) & np.isfinite(raw_acc_sorted)
                raw_time_sorted = raw_time_sorted[finite]
                raw_acc_sorted = raw_acc_sorted[finite]
                
                if raw_time_sorted.size >= 2:
                    acc_work = np.interp(target_raw_time, raw_time_sorted, raw_acc_sorted)
                    result.time = target_raw_time
                    result.dt = _median_dt(result.time)
                    
        if processing.get("demean", {}).get("remove_mean_before_filter", True):
            result.mean_removed = float(np.nanmean(acc_work))
            acc_work = acc_work - result.mean_removed
        else:
            result.mean_removed = 0.0
        result.acc_raw_demeaned = acc_work

        time_noise, acc_noise = slice_signal_by_time(result.time, acc_work, windows["noise"].start, windows["noise"].end)
        time_s, acc_s = slice_signal_by_time(result.time, acc_work, windows["s_wave"].start, windows["s_wave"].end)
        if time_noise.size < 2 or time_s.size < 2:
            result.status = "FAILED_EMPTY_WINDOWS"
            result.warnings.append("Noise or S-wave window has fewer than two samples.")
            return result

        result.freq_noise, result.fas_noise = compute_fas(time_noise, acc_noise, taper=None)
        result.freq_s, result.fas_s = compute_fas(time_s, acc_s, taper=None)
        result.freq_snr, result.snr_raw = compute_snr(
            result.freq_s,
            result.fas_s,
            result.freq_noise,
            result.fas_noise,
        )
        snr_cfg = processing.get("snr", {})
        result.snr_smoothed = konno_ohmachi_smooth(
            result.freq_snr,
            result.snr_raw,
            b=float(snr_cfg.get("konno_ohmachi_b", 20)),
        )
        snr_for_flc = result.snr_smoothed if snr_cfg.get("use_smoothed_snr_for_flc", True) else result.snr_raw
        try:
            result.flc_selected = select_flc_from_snr(
                result.freq_snr,
                snr_for_flc,
                threshold=float(snr_cfg.get("threshold", 3.0)),
                flc_min_hz=float(snr_cfg.get("flc_min_hz", 0.02)),
            )
        except ValueError:
            result.status = "FAILED_NO_SNR_CROSSING"
            result.warnings.append("SNR did not cross the configured threshold.")
            return result

        result.fhc_used, result.fhc_source = _select_fhc(component, metadata, result.dt, processing)
        filter_cfg = processing.get("filter", {})
        padded_signal, original_n = _pad_signal(acc_work, result.dt, processing)
        filtered_padded = butterworth_bandpass_frequency_domain(
            padded_signal,
            result.dt,
            result.flc_selected,
            result.fhc_used,
            order=int(filter_cfg.get("order", 4)),
        )
        result.acc_filtered = filtered_padded[:original_n]

        baseline_cfg = processing.get("baseline", {})
        integration_cfg = processing.get("integration", {})
        if baseline_cfg.get("enabled", True):
            corrected = apply_polynomial_baseline_correction(
                result.time,
                result.acc_filtered,
                result.dt,
                order=int(baseline_cfg.get("polynomial_order", 6)),
                constrain_0_1=bool(baseline_cfg.get("constrain_constant_and_linear_terms_to_zero", True)),
                initial_velocity=float(integration_cfg.get("initial_velocity", 0.0)),
                initial_displacement=float(integration_cfg.get("initial_displacement", 0.0)),
            )
            result.vel_raw = corrected["vel_raw"]
            result.disp_raw = corrected["disp_raw"]
            result.poly_coeffs = corrected["poly_coeffs"]
            result.poly_disp = corrected["poly_disp"]
            result.poly_acc_correction = corrected["poly_acc_correction"]
            result.acc_corrected = corrected["acc_corrected"]
            result.vel_corrected = corrected["vel_corrected"]
            result.disp_corrected = corrected["disp_corrected"]
        else:
            result.acc_corrected = result.acc_filtered
            corrected = apply_polynomial_baseline_correction(
                result.time,
                result.acc_filtered,
                result.dt,
                order=1,
                constrain_0_1=True,
            )
            result.vel_corrected = corrected["vel_raw"]
            result.disp_corrected = corrected["disp_raw"]
        result.status = "OK"
    except Exception as exc:  # noqa: BLE001 - preserve component status.
        result.status = "FAILED_EXCEPTION"
        result.warnings.append(str(exc))
    return result


def process_single_h5_bastias(
    h5_path: str | Path,
    config: dict[str, Any],
) -> SingleRecordProcessingResult:
    """Process raw N/E/Z acceleration from one H5 record."""
    defaults = _defaults_config(config)
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = defaults.get("flatfiles", {}).get("component_labels", ["N", "E", "Z"])
    h5_config["signal_units_assumed"] = defaults.get("diagnostics", {}).get(
        "signal_units_assumed",
        {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    )
    summary = get_h5_record_summary(h5_path, h5_config=h5_config)
    signals = read_all_available_signals(h5_path, h5_config=h5_config)
    components: dict[str, ComponentProcessingResult] = {}
    for component in h5_config["component_labels"]:
        raw_key = f"raw_{component}_acc"
        if raw_key not in signals:
            components[component] = ComponentProcessingResult(
                component=component,
                status="FAILED_MISSING_RAW_ACCELERATION",
                warnings=[f"Missing raw acceleration signal {raw_key}."],
            )
            continue
        raw_signal = signals[raw_key]
        comp_metadata = dict(summary["metadata"])
        proc_key = f"processed_{component}_acc"
        if proc_key in signals:
            comp_metadata["database_processed_time"] = signals[proc_key]["time"]
            
        components[component] = process_component_bastias(
            raw_signal["time"],
            raw_signal["values"],
            component,
            comp_metadata,
            config,
        )
    h5_processed = {key: value for key, value in signals.items() if key.startswith("processed_")}
    return SingleRecordProcessingResult(
        h5_path=Path(h5_path),
        metadata=summary["metadata"],
        raw_metadata=summary["raw_metadata"],
        components=components,
        h5_processed_signals=h5_processed,
        warnings=[*summary.get("warnings", [])],
    )


def component_summary_rows(record: SingleRecordProcessingResult) -> list[dict[str, Any]]:
    """Return compact per-component processing rows."""
    rows: list[dict[str, Any]] = []
    for component, result in record.components.items():
        rows.append(
            {
                "component": component,
                "status": result.status,
                "n_samples": int(result.time.size),
                "dt": result.dt,
                "mean_removed": result.mean_removed,
                "flc_selected": result.flc_selected,
                "fhc_used": result.fhc_used,
                "fhc_source": result.fhc_source,
                "n_warnings": len(result.warnings),
                "warnings": "; ".join(result.warnings),
            }
        )
    return rows


def selected_filter_rows(record: SingleRecordProcessingResult) -> list[dict[str, Any]]:
    """Return selected filter rows by component."""
    rows: list[dict[str, Any]] = []
    for component, result in record.components.items():
        rows.append(
            {
                "component": component,
                "status": result.status,
                "flc_recomputed": result.flc_selected,
                "fhc_used": result.fhc_used,
                "fhc_source": result.fhc_source,
                "h5_f_lc": record.metadata.get(f"f_lc_{component}"),
                "h5_f_hc": record.metadata.get(f"f_hc_{component}"),
            }
        )
    return rows


def signals_summary_rows(record: SingleRecordProcessingResult) -> list[dict[str, Any]]:
    """Return summaries for reprocessed arrays."""
    rows: list[dict[str, Any]] = []
    for component, result in record.components.items():
        arrays = {
            "acc_raw_demeaned": result.acc_raw_demeaned,
            "acc_filtered": result.acc_filtered,
            "acc_corrected": result.acc_corrected,
            "vel_corrected": result.vel_corrected,
            "disp_corrected": result.disp_corrected,
        }
        for name, values in arrays.items():
            rows.append(
                {
                    "component": component,
                    "signal": name,
                    "n_samples": int(values.size),
                    "min": _array_stat(values, "min"),
                    "max": _array_stat(values, "max"),
                    "mean": _array_stat(values, "mean"),
                    "abs_max": _abs_max(values),
                }
            )
    return rows


def snr_curve_rows(result: ComponentProcessingResult) -> list[dict[str, float]]:
    """Return SNR curve rows for CSV output."""
    rows: list[dict[str, float]] = []
    fas_noise_interp = resample_or_interpolate_fas(result.freq_noise, result.fas_noise, result.freq_snr)
    for index, freq in enumerate(result.freq_snr):
        rows.append(
            {
                "frequency_hz": float(freq),
                "snr_raw": _safe_index(result.snr_raw, index),
                "snr_smoothed": _safe_index(result.snr_smoothed, index),
                "fas_s": _safe_index(result.fas_s, index),
                "fas_noise_interp": _safe_index(fas_noise_interp, index),
            }
        )
    return rows


def _processing_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("processing", config)


def _defaults_config(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("defaults", {})


def _median_dt(time: np.ndarray) -> float:
    if time.size < 2:
        raise ValueError("At least two time samples are required.")
    dt = float(np.median(np.diff(time)))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid time step.")
    return dt


def _select_fhc(component: str, metadata: dict[str, Any], dt: float, processing: dict[str, Any]) -> tuple[float, str]:
    filter_cfg = processing.get("filter", {})
    nyquist = 0.5 / dt
    if filter_cfg.get("use_h5_reported_fhc_if_available", True):
        value = metadata.get(f"f_hc_{component}")
        try:
            fhc = float(value)
        except (TypeError, ValueError):
            fhc = math.nan
        if np.isfinite(fhc) and fhc > 0:
            return min(fhc, 0.999 * nyquist), "h5_metadata"
    fallback = filter_cfg.get("high_cut_fallback", "0.8_nyquist")
    if fallback == "0.8_nyquist":
        return 0.8 * nyquist, "fallback_0.8_nyquist"
    return 0.8 * nyquist, "fallback_default"


def _pad_signal(signal: np.ndarray, dt: float, processing: dict[str, Any]) -> tuple[np.ndarray, int]:
    padding = processing.get("padding", {})
    original_n = signal.size
    if not padding.get("enabled", True):
        return signal, original_n
    n_seconds = float(padding.get("n_seconds", 0.0))
    if n_seconds <= 0:
        return signal, original_n
    n_pad = int(round(n_seconds / dt))
    if n_pad <= 0:
        return signal, original_n
    return np.pad(signal, (0, n_pad), mode="constant"), original_n


def _array_stat(values: np.ndarray, method: str) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return math.nan
    return float(getattr(np, method)(arr))


def _abs_max(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return math.nan
    return float(np.max(np.abs(arr)))


def _safe_index(values: np.ndarray, index: int) -> float:
    if index >= values.size:
        return math.nan
    value = values[index]
    return float(value) if np.isfinite(value) else math.nan
