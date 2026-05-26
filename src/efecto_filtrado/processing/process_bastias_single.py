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
    time_alignment_mode: str = "raw_record_time"
    raw_window_start_time: float = math.nan
    raw_window_end_time: float = math.nan
    raw_start_offset_seconds: float = 0.0
    database_lag_correction_status: str = "NOT_APPLICABLE"
    original_acc_lag_samples: float = math.nan
    corrected_acc_lag_samples: float = math.nan
    original_acc_correlation: float = math.nan
    corrected_acc_correlation: float = math.nan
    original_acc_rmse: float = math.nan
    corrected_acc_rmse: float = math.nan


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
    *,
    _raw_start_offset_seconds: float = 0.0,
    _skip_lag_correction: bool = False,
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
        try:
            windows = get_windows_from_h5_metadata(metadata)
        except ValueError as exc:
            result.status = "FAILED_INVALID_WINDOWS"
            result.warnings.append(str(exc))
            return result
        result.windows = windows
        endpoint_tolerance = _endpoint_tolerance(result.dt)
        window_warnings = validate_windows_against_time(windows, result.time, tolerance=endpoint_tolerance)
        if window_warnings:
            result.status = "FAILED_INVALID_WINDOWS"
            result.warnings.extend(window_warnings)
            return result

        acc_work = result.acc_raw.copy()
        
        if _use_database_time_common(processing) and "database_processed_time" in metadata:
            ref_time = np.asarray(metadata["database_processed_time"], dtype=float)
            noise_start = float(windows["noise"].start)
            if np.isfinite(noise_start) and ref_time.size > 1:
                ref_relative = ref_time - ref_time[0]
                raw_start = noise_start + float(_raw_start_offset_seconds)
                target_raw_time = raw_start + ref_relative
                
                order = np.argsort(result.time)
                raw_time_sorted = result.time[order]
                raw_acc_sorted = acc_work[order]
                finite = np.isfinite(raw_time_sorted) & np.isfinite(raw_acc_sorted)
                raw_time_sorted = raw_time_sorted[finite]
                raw_acc_sorted = raw_acc_sorted[finite]
                
                if raw_time_sorted.size >= 2:
                    raw_min = float(np.nanmin(raw_time_sorted))
                    raw_max = float(np.nanmax(raw_time_sorted))
                    raw_tolerance = _endpoint_tolerance(result.dt)
                    target_raw_time, trim_warning = _trim_database_target_to_raw_range(
                        target_raw_time,
                        raw_min=raw_min,
                        raw_max=raw_max,
                        tolerance=raw_tolerance,
                    )
                    if trim_warning:
                        result.warnings.append(trim_warning)
                    if raw_start < raw_min - raw_tolerance or target_raw_time.size < 2 or float(target_raw_time[-1]) > raw_max + raw_tolerance:
                        result.status = "FAILED_DATABASE_TIME_WINDOW_OUTSIDE_RAW"
                        result.warnings.append(
                            f"Database-time raw window [{raw_start:g}, {float(target_raw_time[-1]) if target_raw_time.size else math.nan:g}] "
                            f"outside raw range [{raw_min:g}, {raw_max:g}]."
                        )
                        return result
                    acc_work = np.interp(target_raw_time, raw_time_sorted, raw_acc_sorted)
                    result.time = target_raw_time
                    result.dt = _median_dt(result.time)
                    result.time_alignment_mode = (
                        "database_processed_time_grid_from_lag_corrected_start"
                        if abs(float(_raw_start_offset_seconds)) > 0.5 * result.dt
                        else "database_processed_time_grid_from_noise_start"
                    )
                    result.raw_start_offset_seconds = float(_raw_start_offset_seconds)
                    result.raw_window_start_time = raw_start
                    result.raw_window_end_time = float(target_raw_time[-1])
                    
        if processing.get("demean", {}).get("remove_mean_before_filter", True):
            result.mean_removed = float(np.nanmean(acc_work))
            acc_work = acc_work - result.mean_removed
        else:
            result.mean_removed = 0.0
        result.acc_raw_demeaned = acc_work

        if _is_effectively_zero_signal(acc_work):
            result.status = "FAILED_ZERO_SIGNAL"
            result.warnings.append("Acceleration signal is all zero after time alignment and demeaning.")
            return result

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
        if _should_apply_database_lag_correction(processing, metadata, result, _skip_lag_correction):
            return _apply_database_time_lag_correction(
                time,
                acc_raw,
                component,
                metadata,
                config,
                initial_result=result,
            )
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
            comp_metadata["database_processed_acc"] = signals[proc_key]["values"]
            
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
                "time_alignment_mode": result.time_alignment_mode,
                "raw_window_start_time": result.raw_window_start_time,
                "raw_window_end_time": result.raw_window_end_time,
                "raw_start_offset_seconds": result.raw_start_offset_seconds,
                "database_lag_correction_status": result.database_lag_correction_status,
                "original_acc_lag_samples": result.original_acc_lag_samples,
                "corrected_acc_lag_samples": result.corrected_acc_lag_samples,
                "original_acc_correlation": result.original_acc_correlation,
                "corrected_acc_correlation": result.corrected_acc_correlation,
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


def _use_database_time_common(processing: dict[str, Any]) -> bool:
    common = processing.get("database_time_common", {})
    if isinstance(common, dict) and "enabled" in common:
        return bool(common.get("enabled"))
    return bool(processing.get("use_database_time_common", False))


def _database_lag_correction_config(processing: dict[str, Any]) -> dict[str, Any]:
    common = processing.get("database_time_common", {})
    if isinstance(common, dict) and isinstance(common.get("lag_correction"), dict):
        return dict(common.get("lag_correction", {}))
    legacy = processing.get("database_time_lag_correction", {})
    return dict(legacy) if isinstance(legacy, dict) else {}


def _should_apply_database_lag_correction(
    processing: dict[str, Any],
    metadata: dict[str, Any],
    result: ComponentProcessingResult,
    skip_lag_correction: bool,
) -> bool:
    if skip_lag_correction or result.status != "OK":
        return False
    if not _use_database_time_common(processing):
        return False
    if "database_processed_acc" not in metadata:
        result.database_lag_correction_status = "SKIPPED_MISSING_DATABASE_PROCESSED_ACC"
        return False
    lag_cfg = _database_lag_correction_config(processing)
    return bool(lag_cfg.get("enabled", True))


def _apply_database_time_lag_correction(
    time: np.ndarray,
    acc_raw: np.ndarray,
    component: str,
    metadata: dict[str, Any],
    config: dict[str, Any],
    *,
    initial_result: ComponentProcessingResult,
) -> ComponentProcessingResult:
    ref_acc = np.asarray(metadata.get("database_processed_acc", []), dtype=float)
    if ref_acc.size < 2:
        initial_result.database_lag_correction_status = "SKIPPED_MISSING_DATABASE_PROCESSED_ACC"
        return initial_result
    original_metrics = _compare_arrays_by_index(initial_result.acc_corrected, ref_acc)
    original_lag = _best_lag_samples_by_index(initial_result.acc_corrected, ref_acc)
    initial_result.original_acc_lag_samples = original_lag
    initial_result.corrected_acc_lag_samples = original_lag
    initial_result.original_acc_correlation = original_metrics["correlation"]
    initial_result.corrected_acc_correlation = original_metrics["correlation"]
    initial_result.original_acc_rmse = original_metrics["rmse"]
    initial_result.corrected_acc_rmse = original_metrics["rmse"]
    if not np.isfinite(original_lag):
        initial_result.database_lag_correction_status = "SKIPPED_NONFINITE_LAG"
        return initial_result
    dt = initial_result.dt
    if not np.isfinite(dt) or dt <= 0:
        initial_result.database_lag_correction_status = "SKIPPED_INVALID_DT"
        return initial_result
    raw_start_offset = float(original_lag) * dt
    if abs(raw_start_offset) <= 0.5 * dt:
        initial_result.database_lag_correction_status = "NOT_NEEDED_ZERO_LAG"
        return initial_result

    corrected = process_component_bastias(
        time,
        acc_raw,
        component,
        metadata,
        config,
        _raw_start_offset_seconds=raw_start_offset,
        _skip_lag_correction=True,
    )
    corrected_metrics = _compare_arrays_by_index(corrected.acc_corrected, ref_acc)
    corrected_lag = _best_lag_samples_by_index(corrected.acc_corrected, ref_acc)
    initial_result.corrected_acc_lag_samples = corrected_lag
    initial_result.corrected_acc_correlation = corrected_metrics["correlation"]
    initial_result.corrected_acc_rmse = corrected_metrics["rmse"]
    if corrected.status == "OK" and _lag_correction_improves(original_metrics, original_lag, corrected_metrics, corrected_lag):
        corrected.database_lag_correction_status = "APPLIED"
        corrected.original_acc_lag_samples = original_lag
        corrected.corrected_acc_lag_samples = corrected_lag
        corrected.original_acc_correlation = original_metrics["correlation"]
        corrected.corrected_acc_correlation = corrected_metrics["correlation"]
        corrected.original_acc_rmse = original_metrics["rmse"]
        corrected.corrected_acc_rmse = corrected_metrics["rmse"]
        corrected.warnings.append(
            f"Applied database-time lag correction: raw start offset {raw_start_offset:.6g} s; "
            f"acc lag {original_lag:.0f} -> {corrected_lag:.0f} samples."
        )
        return corrected

    initial_result.database_lag_correction_status = "REJECTED_NO_IMPROVEMENT" if corrected.status == "OK" else corrected.status
    initial_result.warnings.append("Database-time lag correction was tested but not applied.")
    return initial_result


def _lag_correction_improves(
    original_metrics: dict[str, float],
    original_lag: float,
    corrected_metrics: dict[str, float],
    corrected_lag: float,
) -> bool:
    original_corr = _finite_or(original_metrics.get("correlation"), -math.inf)
    corrected_corr = _finite_or(corrected_metrics.get("correlation"), -math.inf)
    original_rmse = _finite_or(original_metrics.get("rmse"), math.inf)
    corrected_rmse = _finite_or(corrected_metrics.get("rmse"), math.inf)
    original_abs_lag = abs(_finite_or(original_lag, math.inf))
    corrected_abs_lag = abs(_finite_or(corrected_lag, math.inf))
    lag_improved = corrected_abs_lag < original_abs_lag
    corr_improved = corrected_corr > original_corr + 0.01
    rmse_not_worse = corrected_rmse <= original_rmse * 1.05
    return bool((lag_improved or corr_improved) and rmse_not_worse)


def _compare_arrays_by_index(candidate: np.ndarray, reference: np.ndarray) -> dict[str, float]:
    cand, ref = _common_finite_index_arrays(candidate, reference)
    if cand.size < 2:
        return {"rmse": math.nan, "correlation": math.nan}
    diff = cand - ref
    return {
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "correlation": _correlation(cand, ref),
    }


def _best_lag_samples_by_index(candidate: np.ndarray, reference: np.ndarray) -> float:
    cand, ref = _common_finite_index_arrays(candidate, reference)
    if cand.size < 3:
        return math.nan
    cand_centered = cand - np.nanmean(cand)
    ref_centered = ref - np.nanmean(ref)
    if np.nanstd(cand_centered) == 0 or np.nanstd(ref_centered) == 0:
        return math.nan
    corr = np.correlate(cand_centered, ref_centered, mode="full")
    return float(int(np.nanargmax(corr)) - (ref_centered.size - 1))


def _common_finite_index_arrays(candidate: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    cand = np.asarray(candidate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    n = min(cand.size, ref.size)
    if n < 2:
        return np.array([]), np.array([])
    cand = cand[:n]
    ref = ref[:n]
    finite = np.isfinite(cand) & np.isfinite(ref)
    return cand[finite], ref[finite]


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _finite_or(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _median_dt(time: np.ndarray) -> float:
    if time.size < 2:
        raise ValueError("At least two time samples are required.")
    dt = float(np.median(np.diff(time)))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Invalid time step.")
    return dt


def _endpoint_tolerance(dt: float) -> float:
    if not np.isfinite(dt) or dt <= 0:
        return 1.0e-9
    return max(float(dt) * (1.0 + 1.0e-9), 1.0e-9)


def _trim_database_target_to_raw_range(
    target_time: np.ndarray,
    *,
    raw_min: float,
    raw_max: float,
    tolerance: float,
) -> tuple[np.ndarray, str]:
    target = np.asarray(target_time, dtype=float)
    if target.size == 0:
        return target, ""
    if target[0] < raw_min - tolerance or target[-1] > raw_max + tolerance:
        return target, ""
    if target[0] < raw_min:
        return target, ""
    inside = target <= raw_max
    trimmed = target[inside]
    if trimmed.size == target.size:
        return target, ""
    return (
        trimmed,
        "Trimmed database-time target grid to raw range within one-sample endpoint tolerance.",
    )


def _is_effectively_zero_signal(signal: np.ndarray) -> bool:
    values = np.asarray(signal, dtype=float)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return False
    return bool(np.nanmax(np.abs(finite)) <= 1.0e-15)


def compute_fhc_from_sampling_rate(fs: float) -> float:
    sample_rate = float(fs)
    if not np.isfinite(sample_rate) or sample_rate <= 0:
        raise ValueError("A positive sampling rate is required.")
    return 0.4 * sample_rate


def compute_fhc_from_dt(dt: float) -> float:
    time_step = float(dt)
    if not np.isfinite(time_step) or time_step <= 0:
        raise ValueError("A positive time step is required.")
    return compute_fhc_from_sampling_rate(1.0 / time_step)


def _select_fhc(component: str, metadata: dict[str, Any], dt: float, processing: dict[str, Any]) -> tuple[float, str]:
    return compute_fhc_from_dt(dt), "0.8_nyquist"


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
