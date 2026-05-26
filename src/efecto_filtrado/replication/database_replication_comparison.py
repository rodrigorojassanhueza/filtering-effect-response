"""Final comparison against database-provided processed time signals."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.replication.flc_impact_metrics import process_signal_with_flc
from efecto_filtrado.replication.compare_processed_signals import compare_time_series
from efecto_filtrado.replication.trace_scope_audit import best_lag_samples
from efecto_filtrado.replication.trace_scope_selection import classify_trace_scope


SIGNAL_TYPES = ["acc", "vel", "dis"]
DATABASE_TIME_COMMON = "database_time_common"
OUR_DATABASE_TIME_COMMON = "Our database-time reprocessing from NoiseStart"
TIME_ALIGNMENT_MODE = "database_processed_time_grid_from_noise_start"
TRACE_SCOPE_MODES = ["full_record", "noise_to_coda_trimmed", DATABASE_TIME_COMMON, "auto"]
PRIMARY_EVIDENCE = "database_processed_time_signals"
SPECTRAL_EVIDENCE = "derived_from_processed_time_signals"
DEFAULT_MIN_DATABASE_PGA_G = 0.1
ELIGIBILITY_REQUIREMENT = "database_processed_acc_vel_dis_and_pga_ge_0p1g_required"


def attach_database_time_common_reprocessing(
    contexts: list[dict[str, Any]],
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Attach a reprocessed candidate on the exact H5 Processed_data time grid.

    The raw segment starts at H5 `NoiseStart`, but its sample times and duration
    are inherited from database `Processed_data`. This keeps the comparison
    pointwise in the database time axis without modifying the database signals.
    """
    out: list[dict[str, Any]] = []
    for context in contexts:
        updated = dict(context)
        reprocessed = dict(context.get("reprocessed", {})) if isinstance(context.get("reprocessed"), dict) else {}
        candidate, alignment = build_database_time_common_candidate(context, config)
        if candidate:
            reprocessed[DATABASE_TIME_COMMON] = candidate
        updated["reprocessed"] = reprocessed
        updated["database_time_alignment"] = alignment
        out.append(updated)
    return out


def build_database_time_common_candidate(
    context: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Return our processing on the database processed time vector.

    The candidate uses the database processed acceleration time vector as the
    target grid. Raw acceleration is sampled at `NoiseStart + (t_db - t_db[0])`
    and then filtered/baseline-corrected with H5-reported filter values.
    """
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    refs = _processed_refs_from_context(context)
    reference = refs.get("acc", {})
    ref_time = _array(reference.get("time", []))
    raw_time = _array(context.get("raw_time", []))
    raw_acc = _array(context.get("raw_acc", []))
    summary = dict(context.get("summary", {}))
    metadata = dict(context.get("metadata", {}))
    noise_start = _first_finite(summary.get("NoiseStart"), metadata.get("NoiseStart"))
    coda_end = _first_finite(summary.get("CodaEnd"), metadata.get("CodaEnd"))
    flc = _first_finite(summary.get("f_lc_database_reported"), metadata.get(f"f_lc_{component}"))
    fhc = _first_finite(summary.get("f_hc_database_reported"), metadata.get(f"f_hc_{component}"))

    base = {
        "RecordID": record_id,
        "component": component,
        "time_alignment_mode": TIME_ALIGNMENT_MODE,
        "reference_signal": f"processed_{component}_acc",
        "raw_window_start_time": noise_start,
        "raw_window_end_time": math.nan,
        "raw_window_duration": math.nan,
        "reference_time_start": _first(ref_time),
        "reference_time_end": _last(ref_time),
        "reference_duration": _duration(ref_time),
        "reference_n_samples": int(ref_time.size),
        "noise_start": noise_start,
        "coda_end": coda_end,
        "extends_beyond_coda_end_seconds": math.nan,
        "ends_before_coda_end_seconds": math.nan,
        "time_vector_matches_database_boolean": False,
        "status": "FAILED",
        "notes": "",
    }
    failure = _database_time_candidate_failure(ref_time, raw_time, raw_acc, noise_start, flc, fhc)
    if failure:
        return {}, {**base, "status": failure, "notes": failure}

    ref_relative = ref_time - ref_time[0]
    target_raw_time = noise_start + ref_relative
    raw_start = float(np.nanmin(target_raw_time))
    raw_end = float(np.nanmax(target_raw_time))
    base["raw_window_start_time"] = raw_start
    base["raw_window_end_time"] = raw_end
    base["raw_window_duration"] = raw_end - raw_start
    if np.isfinite(coda_end):
        base["extends_beyond_coda_end_seconds"] = max(0.0, raw_end - coda_end)
        base["ends_before_coda_end_seconds"] = max(0.0, coda_end - raw_end)
    raw_min = float(np.nanmin(raw_time))
    raw_max = float(np.nanmax(raw_time))
    endpoint_tolerance = _endpoint_tolerance_from_time(raw_time)
    target_raw_time, ref_time, trim_note = _trim_paired_time_vectors_to_raw_range(
        target_raw_time,
        ref_time,
        raw_min=raw_min,
        raw_max=raw_max,
        tolerance=endpoint_tolerance,
    )
    raw_start = float(np.nanmin(target_raw_time)) if target_raw_time.size else math.nan
    raw_end = float(np.nanmax(target_raw_time)) if target_raw_time.size else math.nan
    base["raw_window_start_time"] = raw_start
    base["raw_window_end_time"] = raw_end
    base["raw_window_duration"] = raw_end - raw_start
    base["reference_time_start"] = _first(ref_time)
    base["reference_time_end"] = _last(ref_time)
    base["reference_duration"] = _duration(ref_time)
    base["reference_n_samples"] = int(ref_time.size)
    if np.isfinite(coda_end):
        base["extends_beyond_coda_end_seconds"] = max(0.0, raw_end - coda_end)
        base["ends_before_coda_end_seconds"] = max(0.0, coda_end - raw_end)
    if raw_start < raw_min - endpoint_tolerance or raw_end > raw_max + endpoint_tolerance or target_raw_time.size < 2:
        detail = f"target raw window [{raw_start:g}, {raw_end:g}] outside raw range [{raw_min:g}, {raw_max:g}]"
        return {}, {**base, "status": "SKIPPED_DATABASE_TIME_WINDOW_OUTSIDE_RAW", "notes": detail}

    order = np.argsort(raw_time)
    raw_time_sorted = raw_time[order]
    raw_acc_sorted = raw_acc[order]
    finite = np.isfinite(raw_time_sorted) & np.isfinite(raw_acc_sorted)
    raw_time_sorted = raw_time_sorted[finite]
    raw_acc_sorted = raw_acc_sorted[finite]
    if raw_time_sorted.size < 2:
        return {}, {**base, "status": "SKIPPED_RAW_SIGNAL_NONFINITE", "notes": "raw signal has fewer than two finite samples"}
    acc_on_database_time = np.interp(target_raw_time, raw_time_sorted, raw_acc_sorted)
    processing = config.get("processing", config)
    if processing.get("demean", {}).get("remove_mean_before_filter", True):
        acc_on_database_time = acc_on_database_time - float(np.nanmean(acc_on_database_time))
    try:
        candidate = process_signal_with_flc(ref_time, acc_on_database_time, flc=flc, fhc=fhc, config=config)
    except Exception as exc:  # noqa: BLE001 - report candidate construction failures.
        return {}, {**base, "status": "FAILED_DATABASE_TIME_REPROCESSING", "notes": str(exc)}
    candidate["time_alignment_mode"] = TIME_ALIGNMENT_MODE
    candidate["raw_window_start_time"] = raw_start
    candidate["raw_window_end_time"] = raw_end
    candidate["reference_time"] = ref_time
    matches = bool(_same_time_vector(candidate.get("time", np.array([])), ref_time))
    notes = "raw window starts at NoiseStart and follows the database processed time grid"
    if trim_note:
        notes += f"; {trim_note}"
    if np.isfinite(base["extends_beyond_coda_end_seconds"]) and base["extends_beyond_coda_end_seconds"] > 0:
        notes += f"; extends {base['extends_beyond_coda_end_seconds']:.3f} s beyond CodaEnd"
    return candidate, {**base, "status": "OK", "time_vector_matches_database_boolean": matches, "notes": notes}


def build_lag_corrected_candidate_from_arrays(
    raw_time: np.ndarray,
    raw_acc: np.ndarray,
    ref_time: np.ndarray,
    ref_acc: np.ndarray,
    *,
    noise_start: float,
    flc: float,
    fhc: float,
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], str]:
    """Canonical per-component processing: database_time_common with lag correction.

    Replicates the Hito 3A flow with flat array inputs instead of context dicts.
    Returns (candidate_dict, status_str). The candidate dict has keys
    time/acc/vel/dis in the same units as the input acceleration.

    Steps:
    1. Interpolate raw acc on H5 Processed_data time grid starting at NoiseStart.
    2. Filter with H5-reported flc/fhc and apply baseline correction.
    3. Cross-correlate candidate acc vs ref_acc to detect a time lag.
    4. If lag > 0.5 sample: reprocess with raw_window_start = NoiseStart + lag*dt.
    5. Keep the candidate with better correlation/RMSE against ref_acc.
    """
    raw_t = np.asarray(raw_time, dtype=float)
    raw_a = np.asarray(raw_acc, dtype=float)
    ref_t = np.asarray(ref_time, dtype=float)
    ref_a = np.asarray(ref_acc, dtype=float)

    initial = _build_flat_database_time_candidate(
        raw_t, raw_a, ref_t, noise_start=noise_start, flc=flc, fhc=fhc, config=config
    )
    if not initial:
        return {}, "FAILED_INITIAL_CANDIDATE"

    dt = _median_dt_array(ref_t)
    if not (np.isfinite(dt) and dt > 0):
        return initial, "OK_NO_DT"

    initial_time = _array(initial.get("time", ref_t))
    initial_ref_acc = ref_a[: initial_time.size]
    lag = best_lag_samples(initial_time, initial["acc"], initial_time, initial_ref_acc)
    if not np.isfinite(lag) or abs(lag) <= 0.5:
        return initial, "NOT_NEEDED_ZERO_LAG"

    raw_start_offset = float(lag) * dt
    corrected, failure = _reprocess_flat_with_raw_start_offset(
        raw_t, raw_a, ref_t,
        raw_start_offset=raw_start_offset,
        noise_start=noise_start, flc=flc, fhc=fhc, config=config,
    )
    if failure or not corrected:
        return initial, f"REJECTED_{failure or 'LAG_CORRECTION_FAILED'}"

    corrected_time = _array(corrected.get("time", ref_t))
    corrected_ref_acc = ref_a[: corrected_time.size]
    original_metrics = compare_time_series(initial_time, initial["acc"], initial_time, initial_ref_acc)
    corrected_metrics = compare_time_series(corrected_time, corrected["acc"], corrected_time, corrected_ref_acc)
    original_lag_post = best_lag_samples(initial_time, initial["acc"], initial_time, initial_ref_acc)
    corrected_lag_post = best_lag_samples(corrected_time, corrected["acc"], corrected_time, corrected_ref_acc)

    if _lag_correction_improves(original_metrics, original_lag_post, corrected_metrics, corrected_lag_post):
        return corrected, "APPLIED"
    return initial, "REJECTED_NO_IMPROVEMENT"


def _build_flat_database_time_candidate(
    raw_time: np.ndarray,
    raw_acc: np.ndarray,
    ref_time: np.ndarray,
    *,
    noise_start: float,
    flc: float,
    fhc: float,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Build database_time_common candidate from flat arrays (no context dict)."""
    failure = _database_time_candidate_failure(ref_time, raw_time, raw_acc, noise_start, flc, fhc)
    if failure:
        return {}
    ref_relative = ref_time - ref_time[0]
    target_raw_time = noise_start + ref_relative
    raw_start = float(np.nanmin(target_raw_time))
    raw_end = float(np.nanmax(target_raw_time))
    raw_min = float(np.nanmin(raw_time))
    raw_max = float(np.nanmax(raw_time))
    endpoint_tolerance = _endpoint_tolerance_from_time(raw_time)
    target_raw_time, ref_time, _ = _trim_paired_time_vectors_to_raw_range(
        target_raw_time,
        ref_time,
        raw_min=raw_min,
        raw_max=raw_max,
        tolerance=endpoint_tolerance,
    )
    raw_start = float(np.nanmin(target_raw_time)) if target_raw_time.size else math.nan
    raw_end = float(np.nanmax(target_raw_time)) if target_raw_time.size else math.nan
    if raw_start < raw_min - endpoint_tolerance or raw_end > raw_max + endpoint_tolerance or target_raw_time.size < 2:
        return {}
    order = np.argsort(raw_time)
    raw_time_sorted = raw_time[order]
    raw_acc_sorted = raw_acc[order]
    finite = np.isfinite(raw_time_sorted) & np.isfinite(raw_acc_sorted)
    raw_time_sorted = raw_time_sorted[finite]
    raw_acc_sorted = raw_acc_sorted[finite]
    if raw_time_sorted.size < 2:
        return {}
    acc_on_db_time = np.interp(target_raw_time, raw_time_sorted, raw_acc_sorted)
    processing = config.get("processing", config)
    if processing.get("demean", {}).get("remove_mean_before_filter", True):
        acc_on_db_time = acc_on_db_time - float(np.nanmean(acc_on_db_time))
    try:
        candidate = process_signal_with_flc(ref_time, acc_on_db_time, flc=flc, fhc=fhc, config=config)
        candidate["reference_time"] = ref_time
        return candidate
    except Exception:  # noqa: BLE001
        return {}


def _reprocess_flat_with_raw_start_offset(
    raw_time: np.ndarray,
    raw_acc: np.ndarray,
    ref_time: np.ndarray,
    *,
    raw_start_offset: float,
    noise_start: float,
    flc: float,
    fhc: float,
    config: dict[str, Any],
) -> tuple[dict[str, np.ndarray], str]:
    """Reprocess with raw window start shifted by raw_start_offset seconds."""
    raw_window_start = noise_start + raw_start_offset
    ref_relative = ref_time - ref_time[0]
    target_raw_time = raw_window_start + ref_relative
    raw_min = float(np.nanmin(raw_time))
    raw_max = float(np.nanmax(raw_time))
    endpoint_tolerance = _endpoint_tolerance_from_time(raw_time)
    target_raw_time, ref_time, _ = _trim_paired_time_vectors_to_raw_range(
        target_raw_time,
        ref_time,
        raw_min=raw_min,
        raw_max=raw_max,
        tolerance=endpoint_tolerance,
    )
    if target_raw_time.size < 2 or target_raw_time[0] < raw_min - endpoint_tolerance or target_raw_time[-1] > raw_max + endpoint_tolerance:
        return {}, "SKIPPED_LAG_CORRECTED_WINDOW_OUTSIDE_RAW"
    order = np.argsort(raw_time)
    raw_time_sorted = raw_time[order]
    raw_acc_sorted = raw_acc[order]
    finite = np.isfinite(raw_time_sorted) & np.isfinite(raw_acc_sorted)
    raw_time_sorted = raw_time_sorted[finite]
    raw_acc_sorted = raw_acc_sorted[finite]
    if raw_time_sorted.size < 2:
        return {}, "SKIPPED_RAW_SIGNAL_NONFINITE"
    acc_on_db_time = np.interp(target_raw_time, raw_time_sorted, raw_acc_sorted)
    processing = config.get("processing", config)
    if processing.get("demean", {}).get("remove_mean_before_filter", True):
        acc_on_db_time = acc_on_db_time - float(np.nanmean(acc_on_db_time))
    try:
        return process_signal_with_flc(ref_time, acc_on_db_time, flc=flc, fhc=fhc, config=config), ""
    except Exception as exc:  # noqa: BLE001
        return {}, f"FAILED_LAG_CORRECTED_REPROCESSING:{exc}"


def _lag_correction_improves(
    original_metrics: dict[str, Any],
    original_lag: float,
    corrected_metrics: dict[str, Any],
    corrected_lag: float,
) -> bool:
    original_corr = _safe_float(original_metrics.get("correlation"))
    corrected_corr = _safe_float(corrected_metrics.get("correlation"))
    original_rmse = _safe_float(original_metrics.get("rmse"))
    corrected_rmse = _safe_float(corrected_metrics.get("rmse"))
    original_abs_lag = abs(_safe_float(original_lag))
    corrected_abs_lag = abs(_safe_float(corrected_lag))
    if not (np.isfinite(corrected_corr) and np.isfinite(corrected_rmse) and np.isfinite(corrected_abs_lag)):
        return False
    if not np.isfinite(original_corr):
        original_corr = -math.inf
    if not np.isfinite(original_rmse):
        original_rmse = math.inf
    if not np.isfinite(original_abs_lag):
        original_abs_lag = math.inf
    lag_improved = corrected_abs_lag < original_abs_lag
    corr_improved = corrected_corr > original_corr + 0.01
    rmse_not_worse = corrected_rmse <= original_rmse * 1.05
    return bool((lag_improved or corr_improved) and rmse_not_worse)


def _median_dt_array(time: np.ndarray) -> float:
    arr = np.asarray(time, dtype=float)
    if arr.size < 2:
        return math.nan
    diffs = np.diff(arr)
    finite = diffs[np.isfinite(diffs)]
    return float(np.median(finite)) if finite.size > 0 else math.nan


def build_database_replication_comparison(
    contexts: list[dict[str, Any]],
    summary_df: pd.DataFrame | None = None,
    *,
    min_database_pga_g: float = DEFAULT_MIN_DATABASE_PGA_G,
) -> dict[str, pd.DataFrame]:
    """Build availability, metric and component-summary tables for final comparison.

    The database side is restricted to H5-provided time-domain signals from
    `Processed_data`. FAS is intentionally not used as primary evidence here,
    because it is derived by our code from time signals.
    """
    summary_lookup = _summary_lookup(summary_df)
    availability_rows: list[dict[str, Any]] = []
    alignment_rows: list[dict[str, Any]] = []
    exclusion_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    frequency_rows: list[dict[str, Any]] = []

    for context in contexts:
        record_id = str(context.get("RecordID", ""))
        component = str(context.get("component", ""))
        summary_row = _context_summary(context, summary_lookup)
        processed_refs = _processed_refs_from_context(context)
        alignment_rows.append(_database_time_alignment_row(context, processed_refs))

        component_availability: list[dict[str, Any]] = []
        for signal_type in SIGNAL_TYPES:
            row = _availability_row(record_id, component, signal_type, processed_refs.get(signal_type, {}))
            availability_rows.append(row)
            component_availability.append(row)

        eligibility = _component_eligibility(
            record_id,
            component,
            component_availability,
            summary_row,
            min_database_pga_g=min_database_pga_g,
        )
        if not eligibility["eligible_for_final_comparison_boolean"]:
            exclusion_rows.append(eligibility)
            continue

        decision = classify_trace_scope(summary_row, context.get("metrics", pd.DataFrame()))
        selected_scope = str(summary_row.get("selected_trace_scope") or decision.get("selected_trace_scope") or "uncertain")
        decision_label = str(summary_row.get("decision_label") or decision.get("decision_label") or "UNCERTAIN")
        confidence = str(summary_row.get("confidence") or decision.get("confidence") or "LOW")

        for trace_scope in TRACE_SCOPE_MODES:
            effective_scope = _effective_scope(trace_scope, selected_scope)
            candidate = _candidate_for_scope(context, effective_scope)
            for signal_type in SIGNAL_TYPES:
                metric_rows.append(
                    _metric_row(
                        record_id=record_id,
                        component=component,
                        trace_scope=trace_scope,
                        effective_trace_scope=effective_scope,
                        selected_trace_scope=selected_scope,
                        decision_label=decision_label,
                        confidence=confidence,
                        signal_type=signal_type,
                        candidate=candidate,
                        reference=processed_refs.get(signal_type, {}),
                    )
                )
        common_time_candidate = _candidate_for_scope(context, DATABASE_TIME_COMMON)
        for signal_type in SIGNAL_TYPES:
            frequency_rows.append(
                _frequency_metric_row(
                    record_id=record_id,
                    component=component,
                    selected_trace_scope=selected_scope,
                    decision_label=decision_label,
                    confidence=confidence,
                    signal_type=signal_type,
                    candidate=common_time_candidate,
                    reference=processed_refs.get(signal_type, {}),
                )
            )

    availability = pd.DataFrame(availability_rows).reindex(columns=_availability_columns())
    alignment = pd.DataFrame(alignment_rows).reindex(columns=_database_time_alignment_columns())
    excluded = pd.DataFrame(exclusion_rows).reindex(columns=_exclusion_columns())
    metrics = pd.DataFrame(metric_rows).reindex(columns=_metric_columns())
    frequency_metrics = pd.DataFrame(frequency_rows).reindex(columns=_frequency_metric_columns())
    component_summary = build_replication_component_summary(availability, metrics, summary_df, min_database_pga_g=min_database_pga_g)
    record_eligibility = build_record_eligibility_table(availability, excluded)
    return {
        "database_signal_availability": availability,
        "database_time_alignment": alignment,
        "excluded_database_signal_incomplete": excluded,
        "replication_record_eligibility": record_eligibility,
        "replication_signal_metrics": metrics,
        "processed_frequency_metrics": frequency_metrics,
        "replication_component_summary": component_summary,
    }


def build_replication_component_summary(
    availability_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    summary_df: pd.DataFrame | None = None,
    *,
    min_database_pga_g: float = DEFAULT_MIN_DATABASE_PGA_G,
) -> pd.DataFrame:
    """Return one final-comparison summary row per RecordID-component."""
    rows: list[dict[str, Any]] = []
    if metrics_df.empty:
        return pd.DataFrame(columns=_component_summary_columns())
    keys = _component_keys(pd.DataFrame(), metrics_df)
    summary_lookup = _summary_lookup(summary_df)
    for record_id, component in keys:
        avail = _subset(availability_df, record_id, component)
        metrics = _subset(metrics_df, record_id, component)
        auto_acc = _signal_metric(metrics, "auto", "acc")
        auto_vel = _signal_metric(metrics, "auto", "vel")
        auto_dis = _signal_metric(metrics, "auto", "dis")
        common_acc = _signal_metric(metrics, DATABASE_TIME_COMMON, "acc")
        common_vel = _signal_metric(metrics, DATABASE_TIME_COMMON, "vel")
        common_dis = _signal_metric(metrics, DATABASE_TIME_COMMON, "dis")
        selected = _first_nonempty(metrics.get("selected_trace_scope", pd.Series(dtype=object)), summary_lookup.get((record_id, component), {}).get("selected_trace_scope", "uncertain"))
        decision = _first_nonempty(metrics.get("decision_label", pd.Series(dtype=object)), summary_lookup.get((record_id, component), {}).get("decision_label", "UNCERTAIN"))
        confidence = _first_nonempty(metrics.get("confidence", pd.Series(dtype=object)), summary_lookup.get((record_id, component), {}).get("confidence", "LOW"))
        available_types = [
            str(row.get("signal_type"))
            for _, row in avail.iterrows()
            if _as_bool(row.get("database_available_boolean"))
        ]
        rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "selected_trace_scope": selected,
                "decision_label": decision,
                "confidence": confidence,
                "filter_source": "h5_reported",
                "primary_evidence": PRIMARY_EVIDENCE,
                "eligibility_requirement": ELIGIBILITY_REQUIREMENT,
                "min_database_pga_g": min_database_pga_g,
                "PGA_g_database_reported": summary_lookup.get((record_id, component), {}).get("PGA_g_database_reported", math.nan),
                "database_processed_acc_available": "acc" in available_types,
                "database_processed_vel_available": "vel" in available_types,
                "database_processed_dis_available": "dis" in available_types,
                "database_processed_signal_types_available": ";".join(available_types),
                "auto_acc_status": auto_acc.get("status", ""),
                "auto_acc_rmse": auto_acc.get("rmse", math.nan),
                "auto_acc_correlation": auto_acc.get("correlation", math.nan),
                "auto_acc_best_lag_samples": auto_acc.get("best_lag_samples", math.nan),
                "auto_vel_status": auto_vel.get("status", ""),
                "auto_vel_rmse": auto_vel.get("rmse", math.nan),
                "auto_vel_correlation": auto_vel.get("correlation", math.nan),
                "auto_dis_status": auto_dis.get("status", ""),
                "auto_dis_rmse": auto_dis.get("rmse", math.nan),
                "auto_dis_correlation": auto_dis.get("correlation", math.nan),
                "common_time_acc_status": common_acc.get("status", ""),
                "common_time_acc_rmse": common_acc.get("rmse", math.nan),
                "common_time_acc_correlation": common_acc.get("correlation", math.nan),
                "common_time_acc_best_lag_samples": common_acc.get("best_lag_samples", math.nan),
                "common_time_vel_status": common_vel.get("status", ""),
                "common_time_vel_rmse": common_vel.get("rmse", math.nan),
                "common_time_vel_correlation": common_vel.get("correlation", math.nan),
                "common_time_dis_status": common_dis.get("status", ""),
                "common_time_dis_rmse": common_dis.get("rmse", math.nan),
                "common_time_dis_correlation": common_dis.get("correlation", math.nan),
                "comparison_status": _comparison_status(selected, common_acc, available_types),
            }
        )
    return pd.DataFrame(rows).reindex(columns=_component_summary_columns())


def build_record_eligibility_table(availability_df: pd.DataFrame, excluded_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize final-comparison eligibility at RecordID level."""
    columns = [
        "RecordID",
        "n_components_seen",
        "n_complete_components",
        "eligible_component_list",
        "excluded_component_list",
        "record_has_any_eligible_component_boolean",
        "record_all_components_eligible_boolean",
    ]
    if availability_df.empty or "RecordID" not in availability_df:
        return pd.DataFrame(columns=columns)
    rows: list[dict[str, Any]] = []
    for record_id, record_rows in availability_df.groupby(availability_df["RecordID"].astype(str)):
        components = sorted(record_rows["component"].astype(str).dropna().unique())
        excluded_components = []
        if not excluded_df.empty:
            excluded_components = sorted(
                excluded_df[excluded_df["RecordID"].astype(str) == record_id]["component"].astype(str).dropna().unique()
            )
        eligible_components = [component for component in components if component not in set(excluded_components)]
        rows.append(
            {
                "RecordID": record_id,
                "n_components_seen": len(components),
                "n_complete_components": len(eligible_components),
                "eligible_component_list": ";".join(eligible_components),
                "excluded_component_list": ";".join(excluded_components),
                "record_has_any_eligible_component_boolean": bool(eligible_components),
                "record_all_components_eligible_boolean": bool(components and len(eligible_components) == len(components)),
            }
        )
    return pd.DataFrame(rows).reindex(columns=columns)


def write_database_replication_tables(output_dir: str | Path, tables: dict[str, pd.DataFrame]) -> dict[str, Path]:
    """Write final-comparison tables and return written paths."""
    root = Path(output_dir)
    table_dir = root / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name, df in tables.items():
        path = table_dir / f"{name}.csv"
        df.to_csv(path, index=False)
        paths[name] = path
    return paths


def write_database_replication_report(
    output_dir: str | Path,
    tables: dict[str, pd.DataFrame],
    *,
    input_files: list[str | Path] | None = None,
) -> Path:
    """Write a concise Markdown report for the final database comparison."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    availability = tables.get("database_signal_availability", pd.DataFrame())
    alignment = tables.get("database_time_alignment", pd.DataFrame())
    excluded = tables.get("excluded_database_signal_incomplete", pd.DataFrame())
    record_eligibility = tables.get("replication_record_eligibility", pd.DataFrame())
    metrics = tables.get("replication_signal_metrics", pd.DataFrame())
    frequency_metrics = tables.get("processed_frequency_metrics", pd.DataFrame())
    summary = tables.get("replication_component_summary", pd.DataFrame())
    expected = len(metrics)
    ok = int((metrics.get("status", pd.Series(dtype=object)).astype(str) == "OK").sum()) if not metrics.empty else 0
    skipped = expected - ok
    missing_our = _status_count(metrics, "SKIPPED_MISSING_OUR_REPROCESSED_SIGNAL")
    invalid_auto = _status_count(metrics, "SKIPPED_AUTO_TRACE_SCOPE_UNAVAILABLE")
    frequency_ok = int((frequency_metrics.get("status", pd.Series(dtype=object)).astype(str) == "OK").sum()) if not frequency_metrics.empty else 0
    alignment_ok = int((alignment.get("status", pd.Series(dtype=object)).astype(str) == "OK").sum()) if not alignment.empty else 0
    extends_beyond_coda = int((pd.to_numeric(alignment.get("extends_beyond_coda_end_seconds", pd.Series(dtype=float)), errors="coerce") > 0).sum()) if not alignment.empty else 0
    input_components = len(availability[["RecordID", "component"]].drop_duplicates()) if {"RecordID", "component"}.issubset(availability.columns) else 0
    min_pga_g = _min_pga_from_tables(summary, excluded)
    excluded_records = (
        int((~record_eligibility["record_has_any_eligible_component_boolean"].astype(bool)).sum())
        if not record_eligibility.empty and "record_has_any_eligible_component_boolean" in record_eligibility
        else 0
    )

    lines = [
        "# Final database replication comparison",
        "",
        f"This comparison uses quantities that exist on the database side: H5 `Processed_data` time-domain acceleration, velocity and displacement, plus H5-reported filter metadata. A RecordID-component is excluded from the final comparison unless all three database processed signals (`acc`, `vel`, `dis`) are available and the database-reported `PGA_g_<component>` is at least {min_pga_g:g} g. FAS is not used as primary evidence because the database files inspected here provide time signals, while FAS is derived by our processing code.",
        "",
        "## Inputs",
        "",
        f"- Database side: `Unprocessed_data`, complete `Processed_data` acceleration/velocity/displacement, database-reported `PGA_g_<component> >= {min_pga_g:g}`, and H5-reported filter/window metadata.",
        "- Our side: raw-signal reprocessing with `filter_source = h5_reported` and explicit `trace_scope` modes.",
        f"- Final database-time candidate: `{DATABASE_TIME_COMMON}` starts the raw segment at `NoiseStart` but uses the exact H5 `Processed_data` time vector. This is the plotted candidate in the final comparison figures.",
        "- Auto scope: the selected scope from the trace-scope audit for each RecordID-component.",
        "- Full-record and strict NoiseStart-CodaEnd results are retained in CSV tables for traceability, but final figures draw only the database-time candidate against `Database processed record`.",
        f"- Frequency-content metrics are derived only from `Database processed record` and `{OUR_DATABASE_TIME_COMMON}`; raw records are not used for those spectra.",
        "",
        "## Counts",
        "",
        f"- Input RecordID-component rows inspected: {input_components}",
        f"- Eligible RecordID-component rows analyzed: {len(summary)}",
        f"- Excluded RecordID-component rows: {len(excluded)}",
        f"- Records fully excluded because no component met the complete-signal and PGA requirement: {excluded_records}",
        f"- Expected signal comparisons after eligibility filter: {expected}",
        f"- Comparisons completed: {ok}",
        f"- Comparisons not run: {skipped}",
        f"- Database-time candidates built: {alignment_ok}",
        f"- Database-time windows extending beyond CodaEnd: {extends_beyond_coda}",
        f"- Processed frequency-content comparisons completed: {frequency_ok}",
        f"- Missing our reprocessed signals: {missing_our}",
        f"- Auto comparisons unavailable because selected trace scope is invalid/uncertain: {invalid_auto}",
        "",
        "## Database signal availability",
        "",
        _availability_markdown(availability),
        "",
        "## Exclusion rule",
        "",
        f"- Eligibility requirement: `{ELIGIBILITY_REQUIREMENT}`.",
        f"- A case is excluded before metric computation if database processed acceleration, velocity or displacement is missing, or if database-reported PGA is below {min_pga_g:g} g.",
        _exclusions_markdown(excluded),
        "",
        "## Auto trace-scope outcomes",
        "",
        _counts_markdown(summary, "selected_trace_scope"),
        "",
        "## Comparison status",
        "",
        _counts_markdown(summary, "comparison_status"),
        "",
        "## Database-time alignment",
        "",
        _alignment_markdown(alignment),
        "",
        "## Interpretation",
        "",
        "- A successful comparison means our processing, using database-reported filters, can be compared directly against a database-provided processed time signal.",
        "- The database-time candidate is a time-axis correction for comparison: it does not alter the database signal and does not assert that the database used NoiseStart-CodaEnd exactly.",
        "- A missing processed velocity/displacement signal or PGA below threshold is an exclusion criterion for the final comparison, not a processing failure.",
        "- Invalid NoiseStart-CodaEnd windows are retained as explicit non-comparable cases for trace trimming.",
        "- Spectral diagnostics can remain useful for debugging, but they should not be presented as database-provided processed quantities unless a database FAS product is explicitly found.",
        "- The frequency-content comparison here is derived from processed time-domain signals on both sides; it is not a raw-signal spectrum.",
        "",
        "## Main output tables",
        "",
        "- `tables/database_signal_availability.csv`",
        "- `tables/database_time_alignment.csv`",
        "- `tables/excluded_database_signal_incomplete.csv`",
        "- `tables/replication_record_eligibility.csv`",
        "- `tables/replication_signal_metrics.csv`",
        "- `tables/processed_frequency_metrics.csv`",
        "- `tables/replication_component_summary.csv`",
    ]
    if input_files:
        lines.extend(["", "## Input files", ""])
        lines.extend([f"- `{Path(path)}`" for path in input_files])
    path = root / "database_replication_comparison_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _availability_row(record_id: str, component: str, signal_type: str, reference: dict[str, Any]) -> dict[str, Any]:
    values = _array(reference.get("values", []))
    time = _array(reference.get("time", []))
    finite = values[np.isfinite(values)] if values.size else np.array([], dtype=float)
    available = bool(time.size >= 2 and values.size >= 2 and time.size == values.size)
    return {
        "RecordID": record_id,
        "component": component,
        "signal_type": signal_type,
        "database_signal_name": f"processed_{component}_{signal_type}",
        "database_available_boolean": available,
        "n_points": int(values.size),
        "n_finite": int(finite.size),
        "n_nan": int(np.isnan(values).sum()) if values.size else 0,
        "n_inf": int(np.isinf(values).sum()) if values.size else 0,
        "min_value": float(np.min(finite)) if finite.size else math.nan,
        "max_value": float(np.max(finite)) if finite.size else math.nan,
        "time_start": _finite_endpoint(time, 0),
        "time_end": _finite_endpoint(time, -1),
        "source_group": str(reference.get("group", "Processed_data") or "Processed_data"),
        "dataset": str(reference.get("dataset", f"{component}_{signal_type}") or f"{component}_{signal_type}"),
        "unit_assumed": str(reference.get("unit_assumed", "")),
        "not_available_reason": "" if available else _not_available_reason(time, values),
    }


def _component_eligibility(
    record_id: str,
    component: str,
    availability_rows: list[dict[str, Any]],
    summary_row: dict[str, Any],
    *,
    min_database_pga_g: float,
) -> dict[str, Any]:
    missing = [
        str(row["signal_type"])
        for row in availability_rows
        if not _as_bool(row.get("database_available_boolean"))
    ]
    reasons = [
        f"{row['signal_type']}:{row.get('not_available_reason') or 'not_available'}"
        for row in availability_rows
        if not _as_bool(row.get("database_available_boolean"))
    ]
    pga_g = _safe_float(summary_row.get("PGA_g_database_reported"))
    if not np.isfinite(pga_g):
        pga_g = _safe_float(summary_row.get(f"PGA_g_{component}"))
    pga_ok = bool(np.isfinite(pga_g) and pga_g >= float(min_database_pga_g))
    if not pga_ok:
        if np.isfinite(pga_g):
            reasons.append(f"PGA_g:{pga_g:.6g}_below_{float(min_database_pga_g):.6g}")
        else:
            reasons.append("PGA_g:missing")
    eligible = bool((not missing) and pga_ok)
    exclusion_reasons = []
    if missing:
        exclusion_reasons.append("missing_database_processed_acc_vel_dis")
    if not pga_ok:
        exclusion_reasons.append("database_pga_below_threshold")
    return {
        "RecordID": record_id,
        "component": component,
        "eligible_for_final_comparison_boolean": eligible,
        "eligibility_requirement": ELIGIBILITY_REQUIREMENT,
        "min_database_pga_g": float(min_database_pga_g),
        "PGA_g_database_reported": pga_g,
        "database_pga_ge_threshold_boolean": pga_ok,
        "missing_database_processed_signal_types": ";".join(missing),
        "exclusion_reason": "" if eligible else ";".join(exclusion_reasons),
        "exclusion_detail": ";".join(reasons),
    }


def _metric_row(
    *,
    record_id: str,
    component: str,
    trace_scope: str,
    effective_trace_scope: str,
    selected_trace_scope: str,
    decision_label: str,
    confidence: str,
    signal_type: str,
    candidate: dict[str, Any] | None,
    reference: dict[str, Any],
) -> dict[str, Any]:
    base = {
        "RecordID": record_id,
        "component": component,
        "trace_scope": trace_scope,
        "effective_trace_scope": effective_trace_scope,
        "selected_trace_scope": selected_trace_scope,
        "decision_label": decision_label,
        "confidence": confidence,
        "signal_type": signal_type,
        "database_signal_name": f"processed_{component}_{signal_type}",
        "our_curve_name": _our_curve_name(effective_trace_scope),
        "time_alignment_mode": _time_alignment_mode(effective_trace_scope),
        "filter_source": "h5_reported",
        "primary_evidence": PRIMARY_EVIDENCE,
        "eligibility_requirement": ELIGIBILITY_REQUIREMENT,
    }
    ref_time = _array(reference.get("time", []))
    ref_values = _array(reference.get("values", []))
    if effective_trace_scope not in {"full_record", "noise_to_coda_trimmed", DATABASE_TIME_COMMON}:
        return {**base, **_empty_metric_values("SKIPPED_AUTO_TRACE_SCOPE_UNAVAILABLE", "selected trace scope is not a comparable reprocessing mode")}
    if ref_time.size < 2 or ref_values.size < 2 or ref_time.size != ref_values.size:
        return {**base, **_empty_metric_values("SKIPPED_MISSING_DATABASE_PROCESSED_SIGNAL", _not_available_reason(ref_time, ref_values))}
    if not candidate:
        return {**base, **_empty_metric_values("SKIPPED_MISSING_OUR_REPROCESSED_SIGNAL", f"{effective_trace_scope} reprocessing not available")}
    cand_time = _array(candidate.get("time", []))
    cand_values = _array(candidate.get(signal_type, []))
    if cand_time.size < 2 or cand_values.size < 2 or cand_time.size != cand_values.size:
        return {**base, **_empty_metric_values("SKIPPED_MISSING_OUR_REPROCESSED_SIGNAL", f"{effective_trace_scope} {signal_type} signal not available")}

    metrics = compare_time_series(cand_time, cand_values, ref_time, ref_values)
    lag = best_lag_samples(cand_time, cand_values, ref_time, ref_values)
    peak_database = metrics.get("peak_ref", math.nan)
    peak_our = metrics.get("peak_rep", math.nan)
    peak_abs_error = _safe_float(peak_our) - _safe_float(peak_database) if np.isfinite(_safe_float(peak_our)) and np.isfinite(_safe_float(peak_database)) else math.nan
    status = str(metrics.get("status", ""))
    reason = "" if status == "OK" else status
    return {
        **base,
        "status": status,
        "n_common_samples": metrics.get("n_common_samples", 0),
        "rmse": metrics.get("rmse", math.nan),
        "mae": metrics.get("mae", math.nan),
        "max_abs_error": metrics.get("max_abs_error", math.nan),
        "correlation": metrics.get("correlation", math.nan),
        "relative_peak_error": metrics.get("relative_peak_error", math.nan),
        "peak_database": peak_database,
        "peak_our": peak_our,
        "peak_abs_error": peak_abs_error,
        "best_lag_samples": lag,
        "time_start_difference": metrics.get("time_start_difference", math.nan),
        "time_end_difference": metrics.get("time_end_difference", math.nan),
        "dt_difference": metrics.get("dt_difference", math.nan),
        "not_compared_reason": reason,
    }


def _frequency_metric_row(
    *,
    record_id: str,
    component: str,
    selected_trace_scope: str,
    decision_label: str,
    confidence: str,
    signal_type: str,
    candidate: dict[str, Any] | None,
    reference: dict[str, Any],
) -> dict[str, Any]:
    base = {
        "RecordID": record_id,
        "component": component,
        "trace_scope": DATABASE_TIME_COMMON,
        "selected_trace_scope": selected_trace_scope,
        "decision_label": decision_label,
        "confidence": confidence,
        "signal_type": signal_type,
        "database_signal_name": f"processed_{component}_{signal_type}",
        "database_curve_name": "Database processed record",
        "our_curve_name": OUR_DATABASE_TIME_COMMON,
        "filter_source": "h5_reported",
        "time_alignment_mode": TIME_ALIGNMENT_MODE,
        "frequency_content_source": SPECTRAL_EVIDENCE,
        "uses_raw_signal_boolean": False,
    }
    ref_time = _array(reference.get("time", []))
    ref_values = _array(reference.get("values", []))
    if ref_time.size < 2 or ref_values.size < 2 or ref_time.size != ref_values.size:
        return {**base, **_empty_frequency_values("SKIPPED_MISSING_DATABASE_PROCESSED_SIGNAL", _not_available_reason(ref_time, ref_values))}
    if not candidate:
        return {**base, **_empty_frequency_values("SKIPPED_MISSING_OUR_REPROCESSED_SIGNAL", "database-time reprocessing not available")}
    cand_time = _array(candidate.get("time", []))
    cand_values = _array(candidate.get(signal_type, []))
    if cand_time.size < 2 or cand_values.size < 2 or cand_time.size != cand_values.size:
        return {**base, **_empty_frequency_values("SKIPPED_MISSING_OUR_REPROCESSED_SIGNAL", f"database-time {signal_type} signal not available")}

    common_time, common_our, common_database = _common_time_arrays(cand_time, cand_values, ref_time, ref_values)
    if common_time.size < 4:
        return {**base, **_empty_frequency_values("SKIPPED_NO_COMMON_TIME", "processed signals do not share enough common time")}
    try:
        freq, fas_our = compute_fas(common_time, common_our)
        _, fas_database = compute_fas(common_time, common_database)
    except Exception as exc:  # noqa: BLE001 - metrics should report spectral failures.
        return {**base, **_empty_frequency_values("SKIPPED_FAS_FAILED", str(exc))}

    valid = (
        np.isfinite(freq)
        & np.isfinite(fas_database)
        & np.isfinite(fas_our)
        & (freq > 0)
        & (fas_database > 0)
        & (fas_our > 0)
    )
    if valid.sum() < 2:
        return {**base, **_empty_frequency_values("SKIPPED_NO_VALID_FREQUENCY_BINS", "no positive finite FAS bins")}
    f = freq[valid]
    database_fas = fas_database[valid]
    our_fas = fas_our[valid]
    log_database = np.log10(database_fas)
    log_our = np.log10(our_fas)
    log_diff = log_our - log_database
    ratio = our_fas / database_fas
    low_mask = f <= 1.0
    return {
        **base,
        "status": "OK",
        "n_frequency_bins": int(f.size),
        "min_frequency_hz": float(np.min(f)),
        "max_frequency_hz": float(np.max(f)),
        "log10_fas_rmse": float(np.sqrt(np.mean(log_diff**2))),
        "log10_fas_mae": float(np.mean(np.abs(log_diff))),
        "log10_fas_bias": float(np.mean(log_diff)),
        "log10_fas_correlation": _correlation(log_our, log_database),
        "median_fas_ratio_our_to_database": float(np.median(ratio)),
        "low_frequency_max_hz": 1.0,
        "low_frequency_log10_fas_rmse": float(np.sqrt(np.mean(log_diff[low_mask] ** 2))) if low_mask.any() else math.nan,
        "not_compared_reason": "",
    }


def _empty_frequency_values(status: str, reason: str) -> dict[str, Any]:
    return {
        "status": status,
        "n_frequency_bins": 0,
        "min_frequency_hz": math.nan,
        "max_frequency_hz": math.nan,
        "log10_fas_rmse": math.nan,
        "log10_fas_mae": math.nan,
        "log10_fas_bias": math.nan,
        "log10_fas_correlation": math.nan,
        "median_fas_ratio_our_to_database": math.nan,
        "low_frequency_max_hz": 1.0,
        "low_frequency_log10_fas_rmse": math.nan,
        "not_compared_reason": reason or status,
    }


def _common_time_arrays(
    candidate_time: np.ndarray,
    candidate_values: np.ndarray,
    reference_time: np.ndarray,
    reference_values: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cand_t = np.asarray(candidate_time, dtype=float)
    cand_y = np.asarray(candidate_values, dtype=float)
    ref_t = np.asarray(reference_time, dtype=float)
    ref_y = np.asarray(reference_values, dtype=float)
    if cand_t.size < 2 or ref_t.size < 2 or cand_y.size != cand_t.size or ref_y.size != ref_t.size:
        return np.array([]), np.array([]), np.array([])
    start = max(float(np.nanmin(cand_t)), float(np.nanmin(ref_t)))
    end = min(float(np.nanmax(cand_t)), float(np.nanmax(ref_t)))
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return np.array([]), np.array([]), np.array([])
    mask = (cand_t >= start) & (cand_t <= end) & np.isfinite(cand_t) & np.isfinite(cand_y)
    common_t = cand_t[mask]
    common_our = cand_y[mask]
    if common_t.size < 2:
        return np.array([]), np.array([]), np.array([])
    order = np.argsort(ref_t)
    ref_t_sorted = ref_t[order]
    ref_y_sorted = ref_y[order]
    ref_mask = np.isfinite(ref_t_sorted) & np.isfinite(ref_y_sorted)
    ref_t_sorted = ref_t_sorted[ref_mask]
    ref_y_sorted = ref_y_sorted[ref_mask]
    if ref_t_sorted.size < 2:
        return np.array([]), np.array([]), np.array([])
    common_database = np.interp(common_t, ref_t_sorted, ref_y_sorted)
    finite = np.isfinite(common_t) & np.isfinite(common_our) & np.isfinite(common_database)
    return common_t[finite], common_our[finite], common_database[finite]


def _processed_refs_from_context(context: dict[str, Any]) -> dict[str, dict[str, Any]]:
    refs = context.get("processed_refs")
    if isinstance(refs, dict) and refs:
        return {signal_type: refs.get(signal_type, {}) for signal_type in SIGNAL_TYPES}
    return {
        "acc": {
            "time": context.get("processed_time", []),
            "values": context.get("processed_acc", []),
            "group": "Processed_data",
            "dataset": f"{context.get('component', '')}_acc",
            "signal_type": "acc",
        },
        "vel": {},
        "dis": {},
    }


def _database_time_alignment_row(context: dict[str, Any], processed_refs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    alignment = dict(context.get("database_time_alignment", {})) if isinstance(context.get("database_time_alignment"), dict) else {}
    if not alignment:
        ref = processed_refs.get("acc", {})
        ref_time = _array(ref.get("time", []))
        alignment = {
            "RecordID": record_id,
            "component": component,
            "time_alignment_mode": TIME_ALIGNMENT_MODE,
            "reference_signal": f"processed_{component}_acc",
            "raw_window_start_time": math.nan,
            "raw_window_end_time": math.nan,
            "raw_window_duration": math.nan,
            "reference_time_start": _first(ref_time),
            "reference_time_end": _last(ref_time),
            "reference_duration": _duration(ref_time),
            "reference_n_samples": int(ref_time.size),
            "noise_start": math.nan,
            "coda_end": math.nan,
            "extends_beyond_coda_end_seconds": math.nan,
            "ends_before_coda_end_seconds": math.nan,
            "time_vector_matches_database_boolean": False,
            "status": "SKIPPED_DATABASE_TIME_REPROCESSING_NOT_ATTACHED",
            "notes": "run attach_database_time_common_reprocessing before building final comparison tables",
        }
    alignment.setdefault("RecordID", record_id)
    alignment.setdefault("component", component)
    return alignment


def _candidate_for_scope(context: dict[str, Any], scope: str) -> dict[str, Any] | None:
    reprocessed = context.get("reprocessed", {})
    if not isinstance(reprocessed, dict):
        return None
    candidate = reprocessed.get(scope)
    return candidate if isinstance(candidate, dict) else None


def _effective_scope(trace_scope: str, selected_scope: str) -> str:
    if trace_scope != "auto":
        return trace_scope
    return selected_scope if selected_scope in {"full_record", "noise_to_coda_trimmed"} else selected_scope or "uncertain"


def _our_curve_name(trace_scope: str) -> str:
    labels = {
        "full_record": "Our full-record reprocessing",
        "noise_to_coda_trimmed": "Our NoiseStart-CodaEnd reprocessing",
        DATABASE_TIME_COMMON: OUR_DATABASE_TIME_COMMON,
    }
    return labels.get(str(trace_scope), "")


def _time_alignment_mode(trace_scope: str) -> str:
    if trace_scope == DATABASE_TIME_COMMON:
        return TIME_ALIGNMENT_MODE
    if trace_scope == "noise_to_coda_trimmed":
        return "noise_start_to_coda_end_zero_based"
    if trace_scope == "full_record":
        return "full_raw_record_time"
    return ""


def _empty_metric_values(status: str, reason: str) -> dict[str, Any]:
    return {
        "status": status,
        "n_common_samples": 0,
        "rmse": math.nan,
        "mae": math.nan,
        "max_abs_error": math.nan,
        "correlation": math.nan,
        "relative_peak_error": math.nan,
        "peak_database": math.nan,
        "peak_our": math.nan,
        "peak_abs_error": math.nan,
        "best_lag_samples": math.nan,
        "time_start_difference": math.nan,
        "time_end_difference": math.nan,
        "dt_difference": math.nan,
        "not_compared_reason": reason or status,
    }


def _summary_lookup(summary_df: pd.DataFrame | None) -> dict[tuple[str, str], dict[str, Any]]:
    if summary_df is None or summary_df.empty or not {"RecordID", "component"}.issubset(summary_df.columns):
        return {}
    return {
        (str(row.get("RecordID", "")), str(row.get("component", ""))): row.to_dict()
        for _, row in summary_df.iterrows()
    }


def _context_summary(context: dict[str, Any], lookup: dict[tuple[str, str], dict[str, Any]]) -> dict[str, Any]:
    key = (str(context.get("RecordID", "")), str(context.get("component", "")))
    out = dict(context.get("summary", {}))
    out.update({k: v for k, v in lookup.get(key, {}).items() if k not in out or pd.isna(out.get(k))})
    return out


def _component_keys(availability_df: pd.DataFrame, metrics_df: pd.DataFrame) -> list[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for df in [availability_df, metrics_df]:
        if not df.empty and {"RecordID", "component"}.issubset(df.columns):
            keys.update((str(row.RecordID), str(row.component)) for row in df[["RecordID", "component"]].drop_duplicates().itertuples(index=False))
    return sorted(keys)


def _subset(df: pd.DataFrame, record_id: str, component: str) -> pd.DataFrame:
    if df.empty or not {"RecordID", "component"}.issubset(df.columns):
        return pd.DataFrame()
    return df[(df["RecordID"].astype(str) == record_id) & (df["component"].astype(str) == component)]


def _signal_metric(metrics: pd.DataFrame, trace_scope: str, signal_type: str) -> dict[str, Any]:
    if metrics.empty:
        return {}
    rows = metrics[
        (metrics["trace_scope"].astype(str) == trace_scope)
        & (metrics["signal_type"].astype(str) == signal_type)
    ]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def _comparison_status(selected_scope: str, auto_acc: dict[str, Any], available_types: list[str]) -> str:
    status = str(auto_acc.get("status", ""))
    if selected_scope == "invalid_windows":
        return "INVALID_WINDOWS_NOT_TRIMMED"
    if "acc" not in available_types:
        return "MISSING_DATABASE_PROCESSED_ACC"
    if status == "OK":
        return "OK_DATABASE_TIME_SIGNALS_COMPARED"
    if not status:
        return "NEEDS_MANUAL_REVIEW"
    return status


def _availability_markdown(availability: pd.DataFrame) -> str:
    if availability.empty:
        return "_No availability rows were generated._"
    rows = []
    for signal_type in SIGNAL_TYPES:
        subset = availability[availability["signal_type"].astype(str) == signal_type]
        available = int(subset["database_available_boolean"].astype(bool).sum()) if not subset.empty else 0
        rows.append(f"- `{signal_type}`: {available}/{len(subset)} available")
    return "\n".join(rows)


def _exclusions_markdown(excluded: pd.DataFrame) -> str:
    if excluded.empty:
        return "- No RecordID-components were excluded by the processed acc/vel/dis requirement."
    rows = []
    missing_values = excluded["missing_database_processed_signal_types"].astype(str)
    missing_values = missing_values[missing_values.str.len() > 0]
    if not missing_values.empty:
        rows.extend(["", "Excluded signal-type combinations:"])
        missing = missing_values.value_counts().sort_index()
        rows.extend(f"- `{key}`: {value}" for key, value in missing.items())
    if "exclusion_reason" in excluded:
        rows.append("")
        rows.append("Exclusion reasons:")
        reasons = excluded["exclusion_reason"].astype(str).value_counts().sort_index()
        rows.extend(f"- `{key}`: {value}" for key, value in reasons.items())
    return "\n".join(rows)


def _alignment_markdown(alignment: pd.DataFrame) -> str:
    if alignment.empty:
        return "_No database-time alignment rows were generated._"
    rows = []
    if "status" in alignment:
        rows.append("Alignment status:")
        rows.extend(f"- `{key}`: {value}" for key, value in alignment["status"].astype(str).value_counts().sort_index().items())
    if "extends_beyond_coda_end_seconds" in alignment:
        ext = pd.to_numeric(alignment["extends_beyond_coda_end_seconds"], errors="coerce")
        n_ext = int((ext > 0).sum())
        rows.append(f"- Windows extending beyond `CodaEnd`: {n_ext}")
        if n_ext:
            max_ext = float(ext.max())
            rows.append(f"- Maximum extension beyond `CodaEnd`: {max_ext:.3f} s")
    return "\n".join(rows)


def _min_pga_from_tables(summary: pd.DataFrame, excluded: pd.DataFrame) -> float:
    for df in [summary, excluded]:
        if not df.empty and "min_database_pga_g" in df:
            values = pd.to_numeric(df["min_database_pga_g"], errors="coerce").dropna()
            if not values.empty:
                return float(values.iloc[0])
    return DEFAULT_MIN_DATABASE_PGA_G


def _counts_markdown(df: pd.DataFrame, column: str) -> str:
    if df.empty or column not in df:
        return "_No rows available._"
    counts = df[column].astype(str).value_counts(dropna=False).sort_index()
    return "\n".join(f"- `{key}`: {value}" for key, value in counts.items())


def _status_count(metrics: pd.DataFrame, status: str) -> int:
    if metrics.empty or "status" not in metrics:
        return 0
    return int((metrics["status"].astype(str) == status).sum())


def _first_nonempty(values: pd.Series, default: Any) -> Any:
    if isinstance(values, pd.Series):
        for value in values.dropna():
            text = str(value)
            if text:
                return text
    return default


def _not_available_reason(time: np.ndarray, values: np.ndarray) -> str:
    if values.size == 0:
        return "missing_database_processed_signal"
    if time.size == 0:
        return "missing_database_processed_time"
    if time.size != values.size:
        return "database_time_value_length_mismatch"
    if values.size < 2:
        return "database_processed_signal_too_short"
    return "database_processed_signal_not_available"


def _endpoint_tolerance_from_time(time: np.ndarray) -> float:
    arr = _array(time)
    if arr.size < 2:
        return 1.0e-9
    dt = float(np.nanmedian(np.diff(np.sort(arr))))
    if not np.isfinite(dt) or dt <= 0:
        return 1.0e-9
    return max(dt * (1.0 + 1.0e-9), 1.0e-9)


def _trim_paired_time_vectors_to_raw_range(
    target_raw_time: np.ndarray,
    reference_time: np.ndarray,
    *,
    raw_min: float,
    raw_max: float,
    tolerance: float,
) -> tuple[np.ndarray, np.ndarray, str]:
    target = _array(target_raw_time)
    reference = _array(reference_time)
    if target.size == 0 or target.size != reference.size:
        return target, reference, ""
    if target[0] < raw_min - tolerance or target[-1] > raw_max + tolerance:
        return target, reference, ""
    if target[0] < raw_min:
        return target, reference, ""
    inside = target <= raw_max
    if bool(np.all(inside)):
        return target, reference, ""
    return (
        target[inside],
        reference[inside],
        "trimmed one-sample endpoint overshoot to stay inside raw range",
    )


def _database_time_candidate_failure(
    ref_time: np.ndarray,
    raw_time: np.ndarray,
    raw_acc: np.ndarray,
    noise_start: float,
    flc: float,
    fhc: float,
) -> str:
    if ref_time.size < 2:
        return "SKIPPED_MISSING_DATABASE_PROCESSED_TIME"
    if raw_time.size < 2 or raw_acc.size < 2 or raw_time.size != raw_acc.size:
        return "SKIPPED_MISSING_RAW_SIGNAL"
    if not _same_time_vector(ref_time, np.sort(ref_time)):
        return "SKIPPED_DATABASE_TIME_NOT_MONOTONIC"
    if not np.isfinite(noise_start):
        return "SKIPPED_MISSING_NOISESTART"
    if not np.isfinite(flc) or not np.isfinite(fhc) or flc <= 0 or fhc <= 0 or fhc <= flc:
        return "SKIPPED_INVALID_DATABASE_FILTER_METADATA"
    return ""


def _first(values: Any) -> float:
    arr = _array(values)
    if arr.size == 0:
        return math.nan
    return _safe_float(arr[0])


def _last(values: Any) -> float:
    arr = _array(values)
    if arr.size == 0:
        return math.nan
    return _safe_float(arr[-1])


def _duration(values: Any) -> float:
    arr = _array(values)
    if arr.size < 2:
        return math.nan
    start = _safe_float(arr[0])
    end = _safe_float(arr[-1])
    return end - start if np.isfinite(start) and np.isfinite(end) else math.nan


def _first_finite(*values: Any) -> float:
    for value in values:
        number = _safe_float(value)
        if np.isfinite(number):
            return number
    return math.nan


def _same_time_vector(a: Any, b: Any, *, rtol: float = 1.0e-9, atol: float = 1.0e-9) -> bool:
    arr_a = _array(a)
    arr_b = _array(b)
    return bool(arr_a.size == arr_b.size and arr_a.size > 0 and np.allclose(arr_a, arr_b, rtol=rtol, atol=atol))


def _finite_endpoint(values: np.ndarray, index: int) -> float:
    arr = _array(values)
    if arr.size == 0:
        return math.nan
    value = _safe_float(arr[index])
    return value if np.isfinite(value) else math.nan


def _array(values: Any) -> np.ndarray:
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2:
        return math.nan
    if np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", "", "nan"}:
        return False
    return bool(value)


def _availability_columns() -> list[str]:
    return [
        "RecordID",
        "component",
        "signal_type",
        "database_signal_name",
        "database_available_boolean",
        "n_points",
        "n_finite",
        "n_nan",
        "n_inf",
        "min_value",
        "max_value",
        "time_start",
        "time_end",
        "source_group",
        "dataset",
        "unit_assumed",
        "not_available_reason",
    ]


def _exclusion_columns() -> list[str]:
    return [
        "RecordID",
        "component",
        "eligible_for_final_comparison_boolean",
        "eligibility_requirement",
        "min_database_pga_g",
        "PGA_g_database_reported",
        "database_pga_ge_threshold_boolean",
        "missing_database_processed_signal_types",
        "exclusion_reason",
        "exclusion_detail",
    ]


def _metric_columns() -> list[str]:
    return [
        "RecordID",
        "component",
        "trace_scope",
        "effective_trace_scope",
        "selected_trace_scope",
        "decision_label",
        "confidence",
        "signal_type",
        "database_signal_name",
        "our_curve_name",
        "time_alignment_mode",
        "filter_source",
        "primary_evidence",
        "eligibility_requirement",
        "status",
        "n_common_samples",
        "rmse",
        "mae",
        "max_abs_error",
        "correlation",
        "relative_peak_error",
        "peak_database",
        "peak_our",
        "peak_abs_error",
        "best_lag_samples",
        "time_start_difference",
        "time_end_difference",
        "dt_difference",
        "not_compared_reason",
    ]


def _frequency_metric_columns() -> list[str]:
    return [
        "RecordID",
        "component",
        "trace_scope",
        "selected_trace_scope",
        "decision_label",
        "confidence",
        "signal_type",
        "database_signal_name",
        "database_curve_name",
        "our_curve_name",
        "filter_source",
        "time_alignment_mode",
        "frequency_content_source",
        "uses_raw_signal_boolean",
        "status",
        "n_frequency_bins",
        "min_frequency_hz",
        "max_frequency_hz",
        "log10_fas_rmse",
        "log10_fas_mae",
        "log10_fas_bias",
        "log10_fas_correlation",
        "median_fas_ratio_our_to_database",
        "low_frequency_max_hz",
        "low_frequency_log10_fas_rmse",
        "not_compared_reason",
    ]


def _database_time_alignment_columns() -> list[str]:
    return [
        "RecordID",
        "component",
        "time_alignment_mode",
        "reference_signal",
        "status",
        "raw_window_start_time",
        "raw_window_end_time",
        "raw_window_duration",
        "reference_time_start",
        "reference_time_end",
        "reference_duration",
        "reference_n_samples",
        "noise_start",
        "coda_end",
        "extends_beyond_coda_end_seconds",
        "ends_before_coda_end_seconds",
        "time_vector_matches_database_boolean",
        "notes",
    ]


def _component_summary_columns() -> list[str]:
    return [
        "RecordID",
        "component",
        "selected_trace_scope",
        "decision_label",
        "confidence",
        "filter_source",
        "primary_evidence",
        "eligibility_requirement",
        "min_database_pga_g",
        "PGA_g_database_reported",
        "database_processed_acc_available",
        "database_processed_vel_available",
        "database_processed_dis_available",
        "database_processed_signal_types_available",
        "auto_acc_status",
        "auto_acc_rmse",
        "auto_acc_correlation",
        "auto_acc_best_lag_samples",
        "auto_vel_status",
        "auto_vel_rmse",
        "auto_vel_correlation",
        "auto_dis_status",
        "auto_dis_rmse",
        "auto_dis_correlation",
        "common_time_acc_status",
        "common_time_acc_rmse",
        "common_time_acc_correlation",
        "common_time_acc_best_lag_samples",
        "common_time_vel_status",
        "common_time_vel_rmse",
        "common_time_vel_correlation",
        "common_time_dis_status",
        "common_time_dis_rmse",
        "common_time_dis_correlation",
        "comparison_status",
    ]
