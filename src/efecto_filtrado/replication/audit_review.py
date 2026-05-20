"""Review utilities for the integrated processing audit outputs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.replication.flc_impact_metrics import compute_usable_period_from_flc
from efecto_filtrado.replication.filter_transfer_audit import summarize_empirical_transfer


COMPONENTS = ["N", "E", "Z"]
CRITICAL_CLASSES = {"MAINLY_WINDOW_NOISE_QUALITY", "MAINLY_SNR_SMOOTHING", "INVALID_WINDOWS"}


def load_integrated_audit_components(
    audit_dir: str | Path,
    *,
    record_ids: list[str] | None = None,
    components: list[str] | None = None,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Build a one-row-per-record-component review table from Hito 2.4 outputs."""
    root = Path(audit_dir)
    selected = _read_csv(root / "selected_records_for_integrated_processing_audit.csv")
    wanted_ids = {str(value) for value in record_ids or []}
    wanted_components = {str(value).upper() for value in components or COMPONENTS}
    rows: list[dict[str, Any]] = []
    if selected.empty:
        return pd.DataFrame()
    for _, record_row in selected.iterrows():
        record_id = str(record_row.get("RecordID", ""))
        if wanted_ids and record_id not in wanted_ids:
            continue
        record_dir = root / record_id
        component_class = _read_csv(record_dir / "component_discrepancy_classification.csv")
        window_audit = _read_csv(record_dir / "window_audit.csv")
        window_quality = _read_csv(record_dir / "window_quality_metrics.csv")
        for component in COMPONENTS:
            if component not in wanted_components:
                continue
            row = _component_row(root, record_dir, record_row, component, component_class, window_audit, window_quality, config)
            rows.append(row)
    return pd.DataFrame(rows)


def build_window_noise_quality_review(component_table: pd.DataFrame, config: dict[str, Any] | None = None) -> pd.DataFrame:
    """Return explicit secondary review rows for MAINLY_WINDOW_NOISE_QUALITY components."""
    if component_table.empty:
        return pd.DataFrame()
    rows = []
    for _, row in component_table[component_table["original_classification"] == "MAINLY_WINDOW_NOISE_QUALITY"].iterrows():
        secondary = classify_noise_quality_issue(row, _review_thresholds(config))
        noise_end_to_tp = _safe_float(row.get("tP_rec")) - (
            _safe_float(row.get("NoiseStart_H5")) + _safe_float(row.get("noise_duration"))
        )
        rows.append(
            {
                "RecordID": row["RecordID"],
                "component": row["component"],
                "noise_duration_sec": row.get("noise_duration"),
                "is_noise_too_short": secondary["is_noise_too_short"],
                "noise_to_s_peak_ratio": row.get("noise_to_s_peak_ratio"),
                "noise_to_s_rms_ratio": row.get("noise_to_s_rms_ratio"),
                "is_noise_amplitude_high": secondary["is_noise_amplitude_high"],
                "noise_nonstationarity_index": row.get("noise_nonstationarity_index"),
                "is_noise_nonstationary": secondary["is_noise_nonstationary"],
                "contains_large_transient_boolean": row.get("contains_large_transient_boolean"),
                "transient_time_if_detected": math.nan,
                "noise_end_to_tP_margin": noise_end_to_tp,
                "is_noise_close_to_p_arrival": secondary["is_noise_close_to_p_arrival"],
                "possible_p_contamination": secondary["possible_p_contamination"],
                "SNR_at_f_lc_H5": row.get("SNR_at_f_lc_H5"),
                "SNR_at_f_lc_recomputed": row.get("SNR_at_f_lc_recomputed"),
                "does_noise_explain_shift_boolean": secondary["does_noise_explain_shift_boolean"],
                "secondary_noise_classification": secondary["secondary_noise_classification"],
                "review_notes": secondary["review_notes"],
            }
        )
    return pd.DataFrame(rows)


def classify_noise_quality_issue(row: pd.Series | dict[str, Any], thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    """Classify the specific noise-quality issue for one component."""
    data = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    th = thresholds or _review_thresholds(None)
    noise_duration = _safe_float(data.get("noise_duration", data.get("noise_duration_sec")))
    peak_ratio = _safe_float(data.get("noise_to_s_peak_ratio"))
    rms_ratio = _safe_float(data.get("noise_to_s_rms_ratio"))
    nonstationarity = _safe_float(data.get("noise_nonstationarity_index"))
    transient = _as_bool(data.get("contains_large_transient_boolean"))
    snr_h5 = _safe_float(data.get("SNR_at_f_lc_H5"))
    noise_end_to_tp = _safe_float(data.get("noise_end_to_tP_margin", 0.0))
    is_short = np.isfinite(noise_duration) and noise_duration < th["noise_short_duration_sec"]
    is_high = (
        np.isfinite(peak_ratio)
        and peak_ratio >= th["noise_high_peak_ratio"]
        or np.isfinite(rms_ratio)
        and rms_ratio >= th["noise_high_rms_ratio"]
    )
    is_nonstationary = np.isfinite(nonstationarity) and nonstationarity >= th["noise_nonstationarity_threshold"]
    close_p = np.isfinite(noise_end_to_tp) and noise_end_to_tp <= th["p_arrival_margin_sec"]
    p_contamination = close_p and (transient or is_nonstationary)
    explains = bool((is_short or is_high or is_nonstationary or transient or p_contamination) and (not np.isfinite(snr_h5) or snr_h5 < 3.0))
    if is_short:
        label = "NOISE_TOO_SHORT"
    elif is_nonstationary:
        label = "NOISE_NONSTATIONARY"
    elif transient:
        label = "NOISE_HAS_TRANSIENT"
    elif is_high:
        label = "NOISE_HIGH_RELATIVE_TO_SIGNAL"
    elif p_contamination:
        label = "POSSIBLE_P_CONTAMINATION"
    elif is_short or is_high or is_nonstationary or transient or p_contamination:
        label = "NOISE_QUALITY_ISSUE_CONFIRMED"
    else:
        label = "NOISE_QUALITY_ISSUE_WEAK"
    if label == "NOISE_QUALITY_ISSUE_WEAK":
        notes = "Automatic metrics do not strongly confirm the noise issue; visual review remains needed."
    else:
        notes = f"Automatic metrics support {label}."
    return {
        "is_noise_too_short": bool(is_short),
        "is_noise_amplitude_high": bool(is_high),
        "is_noise_nonstationary": bool(is_nonstationary),
        "is_noise_close_to_p_arrival": bool(close_p),
        "possible_p_contamination": bool(p_contamination),
        "does_noise_explain_shift_boolean": explains,
        "secondary_noise_classification": label,
        "review_notes": notes,
    }


def build_invalid_windows_review(component_table: pd.DataFrame) -> pd.DataFrame:
    """Review components classified with invalid windows."""
    rows = []
    for _, row in component_table[component_table["original_classification"] == "INVALID_WINDOWS"].iterrows():
        invalid = detect_invalid_window_issue(row)
        rows.append({"RecordID": row["RecordID"], "component": row["component"], **invalid})
    return pd.DataFrame(rows)


def detect_invalid_window_issue(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    """Detect invalid marker patterns and recommend an action."""
    data = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    markers = ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"]
    values = {
        "NoiseStart": _safe_float(data.get("NoiseStart_H5", data.get("NoiseStart"))),
        "tP_rec": _safe_float(data.get("tP_rec")),
        "tS_rec": _safe_float(data.get("tS_rec")),
        "S_end": _safe_float(data.get("S_end_H5", data.get("S_end"))),
        "CodaStart": _safe_float(data.get("CodaStart_H5", data.get("CodaStart"))),
        "CodaEnd": _safe_float(data.get("CodaEnd_H5", data.get("CodaEnd"))),
    }
    missing = [key for key, value in values.items() if not np.isfinite(value)]
    durations = {
        "noise": values["tP_rec"] - values["NoiseStart"],
        "p_wave": values["tS_rec"] - values["tP_rec"],
        "s_wave": values["S_end"] - values["tS_rec"],
        "coda": values["CodaEnd"] - values["CodaStart"],
    }
    non_positive = [key for key, value in durations.items() if not np.isfinite(value) or value <= 0]
    ordered_values = [values[key] for key in markers]
    out_of_order = [
        f"{markers[idx]}>{markers[idx + 1]}"
        for idx in range(len(markers) - 1)
        if np.isfinite(ordered_values[idx])
        and np.isfinite(ordered_values[idx + 1])
        and ordered_values[idx] > ordered_values[idx + 1]
    ]
    t_min = _safe_float(data.get("t_min", data.get("t_start_raw", 0.0)))
    t_max = _safe_float(data.get("t_max", data.get("t_end_raw", math.nan)))
    out_of_range = [
        key
        for key, value in values.items()
        if np.isfinite(value) and np.isfinite(t_max) and (value < t_min or value > t_max)
    ]
    all_zero = all(np.isfinite(value) and abs(value) < 1.0e-12 for value in values.values())
    possible_code_issue = bool(not all_zero and not missing and non_positive and not out_of_order)
    possible_h5_issue = bool(all_zero or missing or out_of_order or out_of_range)
    if all_zero or non_positive:
        action = "USE_H5_REPORTED_FILTER_ONLY"
    elif out_of_order or out_of_range:
        action = "NEEDS_WINDOW_RECONSTRUCTION"
    elif possible_code_issue:
        action = "POSSIBLE_BUG_IN_WINDOW_SLICING"
    else:
        action = "NEEDS_MANUAL_REVIEW"
    return {
        "missing_metadata_fields": ";".join(missing),
        "non_positive_window_durations": ";".join(non_positive),
        "out_of_order_markers": ";".join(out_of_order),
        "out_of_range_markers": ";".join(out_of_range),
        "t_min": t_min,
        "t_max": t_max,
        **values,
        "possible_code_interpretation_issue": possible_code_issue,
        "possible_h5_metadata_issue": possible_h5_issue,
        "recommended_action": action,
    }


def build_snr_smoothing_review(audit_dir: str | Path, component_table: pd.DataFrame) -> pd.DataFrame:
    """Review components classified as MAINLY_SNR_SMOOTHING."""
    root = Path(audit_dir)
    rows = []
    for _, row in component_table[component_table["original_classification"] == "MAINLY_SNR_SMOOTHING"].iterrows():
        record_id = str(row["RecordID"])
        component = str(row["component"])
        snr_df = _read_csv(root / record_id / component / f"snr_smoothing_audit_{component}.csv")
        rows.append(review_snr_smoothing_case(row, snr_df))
    return pd.DataFrame(rows)


def review_snr_smoothing_case(component_row: pd.Series | dict[str, Any], snr_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize whether SNR smoothing variants explain one component."""
    data = component_row.to_dict() if isinstance(component_row, pd.Series) else dict(component_row)
    best = _best_snr_row(snr_df)
    current = _current_snr_row(snr_df)
    error_current = _safe_float(data.get("delta_ln_recomputed_vs_H5"))
    error_current = abs(error_current) if np.isfinite(error_current) else _safe_float(current.get("error_log_abs"))
    error_best = _safe_float(best.get("error_log_abs"))
    improvement = (error_current - error_best) / error_current if error_current > 0 and np.isfinite(error_best) else math.nan
    explains = bool(np.isfinite(improvement) and improvement >= 0.5 and np.isfinite(error_best) and error_best <= 0.10)
    return {
        "RecordID": data.get("RecordID"),
        "component": data.get("component"),
        "f_lc_H5": data.get("f_lc_H5"),
        "f_lc_recomputed": data.get("f_lc_recomputed"),
        "SNR_at_f_lc_H5_current": data.get("SNR_at_f_lc_H5", current.get("SNR_at_f_lc_H5")),
        "best_method": best.get("smoothing_method", ""),
        "best_b": best.get("konno_b", math.nan),
        "best_crossing_rule": best.get("crossing_rule", ""),
        "f_lc_best_variant": best.get("f_lc_selected", math.nan),
        "error_current": error_current,
        "error_best": error_best,
        "improvement_fraction": improvement,
        "does_smoothing_explain_boolean": explains,
        "notes": "Smoothing/crossing variant materially improves the match." if explains else "Smoothing evidence is weak or partial.",
    }


def build_filter_baseline_time_units_check(audit_dir: str | Path, component_table: pd.DataFrame) -> pd.DataFrame:
    """Summarize non-dominant causes for every component."""
    root = Path(audit_dir)
    rows = []
    for _, row in component_table.iterrows():
        record_id = str(row["RecordID"])
        component = str(row["component"])
        transfer = _read_csv(root / record_id / component / f"empirical_transfer_{component}.csv")
        transfer_summary = summarize_empirical_transfer(
            transfer,
            flc_h5=_safe_float(row.get("f_lc_H5")),
            flc_recomputed=_safe_float(row.get("f_lc_recomputed")),
        )
        baseline = _read_csv(root / record_id / component / f"baseline_audit_{component}.csv")
        alignment = _read_csv(root / record_id / component / f"time_alignment_units_audit_{component}.csv")
        baseline_row = _best_baseline_row(baseline)
        alignment_row = alignment.iloc[0].to_dict() if not alignment.empty else {}
        scale = _safe_float(alignment_row.get("scale_factor_reprocessed_to_h5_processed"))
        units_flag = bool(np.isfinite(scale) and (scale < 0.5 or scale > 2.0))
        filter_flag = bool(
            not transfer_summary.get("does_empirical_transfer_match_h5_flc_boolean", False)
            and _safe_float(transfer_summary.get("low_frequency_transfer_rmse_vs_butterworth_h5_flc")) > 0.25
        )
        baseline_rmse = _safe_float(baseline_row.get("comparison_to_h5_displacement_rmse"))
        baseline_flag = bool(np.isfinite(baseline_rmse) and baseline_rmse > 0.1)
        lag = _safe_float(alignment_row.get("best_lag_samples_by_cross_correlation"))
        time_flag = bool(np.isfinite(lag) and abs(lag) > 1)
        original = str(row.get("original_classification", ""))
        if original in CRITICAL_CLASSES:
            # These metrics can be large because the component already has a window/SNR problem.
            # Do not promote them to dominant causes unless a previous audit classified them that way.
            filter_flag = False
            baseline_flag = False
            time_flag = False
            units_flag = False
        rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "original_classification": original,
                "empirical_transfer_matches_butterworth_h5": transfer_summary.get(
                    "does_empirical_transfer_match_h5_flc_boolean", False
                ),
                "filter_transfer_flag": filter_flag,
                "baseline_status": baseline_row.get("baseline_status", ""),
                "h5_displacement_available": bool(np.isfinite(baseline_rmse)),
                "baseline_rmse_vs_h5_displacement": baseline_rmse,
                "baseline_flag": baseline_flag,
                "time_alignment_best_lag_samples": lag,
                "possible_one_sample_shift": _as_bool(alignment_row.get("possible_one_sample_shift")),
                "time_alignment_flag": time_flag,
                "scale_factor_reprocessed_to_h5": scale,
                "units_scale_flag": units_flag,
                "conclusion": _non_dominant_conclusion(filter_flag, baseline_flag, time_flag, units_flag),
            }
        )
    return pd.DataFrame(rows)


def build_manual_checklist(component_table: pd.DataFrame) -> pd.DataFrame:
    """Create a manual visual review checklist initialized as PENDING."""
    rows = []
    for _, row in component_table.iterrows():
        rows.append(
            {
                "RecordID": row["RecordID"],
                "component": row["component"],
                "inspect_raw_windows_plot": True,
                "inspect_noise_zoom_plot": True,
                "inspect_s_window_zoom_plot": True,
                "inspect_fas_noise_signal_plot": True,
                "inspect_snr_smoothing_plot": True,
                "inspect_empirical_transfer_plot": True,
                "inspect_displacement_baseline_plot": True,
                "manual_noise_issue_visible": "PENDING",
                "manual_snr_issue_visible": "PENDING",
                "manual_window_invalid_visible": "PENDING",
                "manual_filter_issue_visible": "PENDING",
                "manual_baseline_issue_visible": "PENDING",
                "final_manual_reviewer_notes": "PENDING",
            }
        )
    return pd.DataFrame(rows)


def build_final_decision_table(
    component_table: pd.DataFrame,
    noise_review: pd.DataFrame,
    invalid_review: pd.DataFrame,
    smoothing_review: pd.DataFrame,
    non_dominant_check: pd.DataFrame,
) -> pd.DataFrame:
    """Build final reviewed classification and next-step recommendation table."""
    rows = []
    for _, row in component_table.iterrows():
        record_id = str(row["RecordID"])
        component = str(row["component"])
        original = str(row["original_classification"])
        evidence = []
        secondary = []
        reviewed = "UNCERTAIN_NEEDS_MANUAL_REVIEW"
        confidence = "LOW"
        next_step = "REVIEW_WINDOWS_MANUALLY"
        if original == "INVALID_WINDOWS":
            inv = _lookup(invalid_review, record_id, component)
            action = str(inv.get("recommended_action", "NEEDS_MANUAL_REVIEW"))
            reviewed = "CONFIRMED_INVALID_WINDOWS" if action != "POSSIBLE_BUG_IN_WINDOW_SLICING" else "UNCERTAIN_NEEDS_MANUAL_REVIEW"
            confidence = "HIGH" if reviewed == "CONFIRMED_INVALID_WINDOWS" else "MEDIUM"
            next_step = "EXCLUDE_FROM_SNR_RECOMPUTATION" if reviewed == "CONFIRMED_INVALID_WINDOWS" else "REVIEW_WINDOWS_MANUALLY"
            evidence.append(f"Invalid windows: {inv.get('non_positive_window_durations', '')}")
        elif original == "MAINLY_WINDOW_NOISE_QUALITY":
            noise = _lookup(noise_review, record_id, component)
            label = str(noise.get("secondary_noise_classification", ""))
            if label and label != "NOISE_QUALITY_ISSUE_WEAK":
                reviewed = "CONFIRMED_WINDOW_NOISE_QUALITY"
                confidence = "HIGH" if label in {"NOISE_NONSTATIONARY", "NOISE_HAS_TRANSIENT", "NOISE_TOO_SHORT"} else "MEDIUM"
                next_step = "PROCEED_TO_HITO_3_WITH_H5_REPORTED_FILTER"
                evidence.append(label)
            else:
                reviewed = "UNCERTAIN_NEEDS_MANUAL_REVIEW"
                confidence = "LOW"
                next_step = "REVIEW_WINDOWS_MANUALLY"
                evidence.append("Noise metrics weak; visual review required.")
        elif original == "MAINLY_SNR_SMOOTHING":
            smooth = _lookup(smoothing_review, record_id, component)
            if _as_bool(smooth.get("does_smoothing_explain_boolean")):
                reviewed = "CONFIRMED_SNR_SMOOTHING"
                confidence = "HIGH"
                next_step = "PROCEED_TO_HITO_3_WITH_H5_REPORTED_FILTER"
                evidence.append(f"Best smoothing {smooth.get('best_method')} b={smooth.get('best_b')}")
            else:
                reviewed = "UNCERTAIN_NEEDS_MANUAL_REVIEW"
                confidence = "MEDIUM"
                next_step = "REVIEW_WINDOWS_MANUALLY"
                evidence.append("Smoothing improvement is partial.")
        check = _lookup(non_dominant_check, record_id, component)
        for flag, reclass, step in [
            ("filter_transfer_flag", "RECLASSIFIED_FILTER_TRANSFER", "INVESTIGATE_FILTER_IMPLEMENTATION"),
            ("baseline_flag", "RECLASSIFIED_BASELINE", "INVESTIGATE_BASELINE_IMPLEMENTATION"),
            ("time_alignment_flag", "RECLASSIFIED_TIME_ALIGNMENT", "KEEP_FOR_DIAGNOSTIC_ONLY"),
            ("units_scale_flag", "RECLASSIFIED_UNITS", "KEEP_FOR_DIAGNOSTIC_ONLY"),
        ]:
            if _as_bool(check.get(flag)) and reviewed.startswith("UNCERTAIN"):
                reviewed = reclass
                confidence = "MEDIUM"
                next_step = step
                secondary.append(flag)
        rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "original_classification": original,
                "reviewed_classification": reviewed,
                "confidence_level": confidence,
                "main_evidence": "; ".join(evidence),
                "secondary_evidence": "; ".join(secondary),
                "recommended_next_step": next_step,
            }
        )
    return pd.DataFrame(rows)


def _component_row(
    root: Path,
    record_dir: Path,
    record_row: pd.Series,
    component: str,
    component_class: pd.DataFrame,
    window_audit: pd.DataFrame,
    window_quality: pd.DataFrame,
    config: dict[str, Any] | None,
) -> dict[str, Any]:
    record_id = str(record_row.get("RecordID", ""))
    class_row = _component_lookup(component_class, record_id, component)
    win = _component_lookup(window_audit, window_audit.get("RecordID", pd.Series(dtype=str)).iloc[0] if not window_audit.empty else record_id, component)
    if not win:
        win = _component_lookup(window_audit, record_id, component)
    quality = _component_lookup(window_quality, record_id, component)
    comp_dir = record_dir / component
    snr = _read_csv(comp_dir / f"snr_smoothing_audit_{component}.csv")
    snr_current = _current_snr_row(snr)
    snr_best = _best_snr_row(snr)
    impact = _read_csv(comp_dir / f"processing_impact_metrics_{component}.csv")
    h5_acc = _impact_row(impact, "reprocess_with_h5_flc", "acc")
    rec_acc = _impact_row(impact, "reprocess_with_recomputed_flc", "acc")
    alignment = _read_csv(comp_dir / f"time_alignment_units_audit_{component}.csv")
    align_row = alignment.iloc[0].to_dict() if not alignment.empty else {}
    flc_h5 = _safe_float(record_row.get(f"f_lc_{component}_h5"))
    flc_flat = _safe_float(record_row.get(f"f_lc_{component}_flatfile"))
    flc_rec = _safe_float(record_row.get(f"f_lc_{component}_recomputed"))
    row = {
        "RecordID": record_id,
        "component": component,
        "original_classification": class_row.get("classification", ""),
        "f_lc_H5": flc_h5,
        "f_lc_flatfile": flc_flat,
        "f_lc_recomputed": flc_rec,
        "delta_ln_recomputed_vs_H5": _safe_float(record_row.get(f"delta_ln_recomputed_vs_h5_{component}")),
        "SNR_at_f_lc_H5": _safe_float(snr_current.get("SNR_at_f_lc_H5", snr_best.get("SNR_at_f_lc_H5"))),
        "H5_flc_satisfies_SNR3": _as_bool(snr_current.get("does_h5_satisfy_snr_threshold", False)),
        "Tusable_H5": compute_usable_period_from_flc(flc_h5, _usable_factor(config)),
        "Tusable_recomputed": compute_usable_period_from_flc(flc_rec, _usable_factor(config)),
        "window_status": win.get("window_status", ""),
        "noise_quality_class": quality.get("quality_class", ""),
        "noise_duration": _safe_float(quality.get("noise_duration")),
        "s_window_duration": _safe_float(quality.get("s_window_duration")),
        "noise_peak_abs": _safe_float(quality.get("noise_peak_abs")),
        "s_peak_abs": _safe_float(quality.get("s_peak_abs")),
        "noise_to_s_peak_ratio": _safe_float(quality.get("noise_to_s_peak_ratio")),
        "noise_rms": _safe_float(quality.get("noise_rms")),
        "s_rms": _safe_float(quality.get("s_rms")),
        "noise_to_s_rms_ratio": _safe_float(quality.get("noise_to_s_rms_ratio")),
        "noise_nonstationarity_index": _safe_float(quality.get("noise_nonstationarity_index")),
        "contains_large_transient_boolean": _as_bool(quality.get("contains_large_transient_boolean")),
        "S_end_H5": _safe_float(win.get("S_end_H5")),
        "S_end_CAV80": _safe_float(win.get("S_end_CAV80")),
        "delta_S_end": _safe_float(win.get("delta_S_end")),
        "NoiseStart_H5": _safe_float(win.get("NoiseStart_H5")),
        "NoiseStart_BM16": _safe_float(win.get("NoiseStart_BM16")),
        "delta_NoiseStart": _safe_float(win.get("delta_NoiseStart")),
        "tP_rec": _safe_float(win.get("tP_rec")),
        "tS_rec": _safe_float(win.get("tS_rec")),
        "CodaStart_H5": _safe_float(win.get("CodaStart_H5")),
        "CodaEnd_H5": _safe_float(win.get("CodaEnd_H5")),
        "best_snr_smoothing_method": snr_best.get("smoothing_method", ""),
        "best_konno_b": _safe_float(snr_best.get("konno_b")),
        "best_crossing_rule": snr_best.get("crossing_rule", ""),
        "best_variant_f_lc": _safe_float(snr_best.get("f_lc_selected")),
        "best_variant_error_log_abs": _safe_float(snr_best.get("error_log_abs")),
        "h5_vs_reprocessed_h5_flc_acc_corr": _safe_float(h5_acc.get("correlation")),
        "h5_vs_reprocessed_h5_flc_acc_rmse": _safe_float(h5_acc.get("rmse")),
        "h5_vs_reprocessed_recomputed_flc_acc_corr": _safe_float(rec_acc.get("correlation")),
        "h5_vs_reprocessed_recomputed_flc_acc_rmse": _safe_float(rec_acc.get("rmse")),
        "t_min": _safe_float(align_row.get("t_start_raw", 0.0)),
        "t_max": _safe_float(align_row.get("t_end_raw", math.nan)),
        "filter_transfer_flag": False,
        "baseline_flag": False,
        "time_alignment_flag": False,
        "units_scale_flag": False,
        "review_status": "PENDING",
        "review_notes": "",
    }
    return row


def _review_thresholds(config: dict[str, Any] | None) -> dict[str, float]:
    cfg = (config or {}).get("processing", config or {}).get("integrated_processing_audit_review", {})
    return {
        "noise_short_duration_sec": float(cfg.get("noise_short_duration_sec", 5.0)),
        "noise_high_peak_ratio": float(cfg.get("noise_high_peak_ratio", 0.20)),
        "noise_high_rms_ratio": float(cfg.get("noise_high_rms_ratio", 0.50)),
        "noise_nonstationarity_threshold": float(cfg.get("noise_nonstationarity_threshold", 2.0)),
        "p_arrival_margin_sec": float(cfg.get("p_arrival_margin_sec", 1.0)),
    }


def _best_snr_row(snr_df: pd.DataFrame) -> dict[str, Any]:
    if snr_df.empty or "error_log_abs" not in snr_df:
        return {}
    df = snr_df.copy()
    df["error_log_abs"] = pd.to_numeric(df["error_log_abs"], errors="coerce")
    df = df.dropna(subset=["error_log_abs"])
    return df.sort_values("error_log_abs").iloc[0].to_dict() if not df.empty else {}


def _current_snr_row(snr_df: pd.DataFrame) -> dict[str, Any]:
    if snr_df.empty:
        return {}
    mask = (
        (_column(snr_df, "smoothing_method", "").astype(str) == "smooth_ratio")
        & (pd.to_numeric(_column(snr_df, "konno_b", math.nan), errors="coerce") == 20.0)
        & (_column(snr_df, "crossing_rule", "").astype(str) == "first_crossing")
    )
    rows = snr_df[mask]
    return rows.iloc[0].to_dict() if not rows.empty else snr_df.iloc[0].to_dict()


def _best_baseline_row(df: pd.DataFrame) -> dict[str, Any]:
    if df.empty:
        return {}
    out = df.copy()
    out["comparison_to_h5_displacement_rmse"] = pd.to_numeric(out.get("comparison_to_h5_displacement_rmse"), errors="coerce")
    finite = out.dropna(subset=["comparison_to_h5_displacement_rmse"])
    return finite.sort_values("comparison_to_h5_displacement_rmse").iloc[0].to_dict() if not finite.empty else out.iloc[0].to_dict()


def _impact_row(impact: pd.DataFrame, mode: str, signal_type: str) -> dict[str, Any]:
    if impact.empty:
        return {}
    rows = impact[(impact["processing_mode"].astype(str) == mode) & (impact["signal_type"].astype(str) == signal_type)]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def _component_lookup(df: pd.DataFrame, record_id: Any, component: str) -> dict[str, Any]:
    if df.empty or "component" not in df:
        return {}
    if "RecordID" in df:
        rows = df[(df["component"].astype(str) == component) & (df["RecordID"].astype(str) == str(record_id))]
        if rows.empty:
            rows = df[df["component"].astype(str) == component]
    else:
        rows = df[df["component"].astype(str) == component]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def _column(df: pd.DataFrame, name: str, default: Any) -> pd.Series:
    if name in df:
        return df[name]
    return pd.Series([default] * len(df), index=df.index)


def _lookup(df: pd.DataFrame, record_id: str, component: str) -> dict[str, Any]:
    if df.empty:
        return {}
    rows = df[(df["RecordID"].astype(str) == record_id) & (df["component"].astype(str) == component)]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def _non_dominant_conclusion(filter_flag: bool, baseline_flag: bool, time_flag: bool, units_flag: bool) -> str:
    flags = []
    if filter_flag:
        flags.append("filter_transfer")
    if baseline_flag:
        flags.append("baseline")
    if time_flag:
        flags.append("time_alignment")
    if units_flag:
        flags.append("units_scale")
    return "No non-dominant cause flag raised." if not flags else "Flags raised: " + ", ".join(flags)


def _read_csv(path: Path) -> pd.DataFrame:
    try:
        return pd.read_csv(path) if path.exists() else pd.DataFrame()
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _usable_factor(config: dict[str, Any] | None) -> float:
    return float((config or {}).get("processing", config or {}).get("filter", {}).get("usable_period_factor", 1.25))


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y", "si"}
