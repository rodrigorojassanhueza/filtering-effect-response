"""Run a one-record Damiani-style low-cut sensitivity pilot."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from efecto_filtrado.io.h5_reader import read_h5_signal
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.processing.filters import butterworth_highpass_gain
from efecto_filtrado.processing.intensities import compute_significant_durations
from efecto_filtrado.processing.response_spectra import compute_response_history_single_period


MASTER_INDEX_DEFAULT = PROJECT_ROOT / "data" / "index" / "master_record_index.csv"
H5_INDEX_DEFAULT = PROJECT_ROOT / "data" / "index" / "h5_file_index.csv"
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "28_damiani_pilot_1_record"
H5_BLOCKING_DEFAULT = PROJECT_ROOT / "outputs" / "25_hito_3e1_h5_inconsistency_inventory" / "h5_cutoff_blocking_cases.csv"
REVIEW_EXCLUSIONS_DEFAULT = (
    PROJECT_ROOT / "outputs" / "19_hito_3e_validation_closure" / "hito3e_records_excluded_or_requires_review.csv"
)

COMPONENTS = ("E", "N")
GRAVITY_CM_S2 = 980.665
DEFAULT_DEGRADED_FLC = (0.05, 0.067, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70)
DEFAULT_PERIODS = (0.5, 1.0, 2.0, 3.0, 4.0)
FIGURE_DPI = 180


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-index", type=Path, default=MASTER_INDEX_DEFAULT)
    parser.add_argument("--h5-index", type=Path, default=H5_INDEX_DEFAULT)
    parser.add_argument("--h5-blocking-cases", type=Path, default=H5_BLOCKING_DEFAULT)
    parser.add_argument("--review-exclusions", type=Path, default=REVIEW_EXCLUSIONS_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--min-mw", type=float, default=7.0)
    parser.add_argument("--max-flc-h", type=float, default=0.05)
    parser.add_argument("--min-sampling-rate-hz", type=float, default=50.0)
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--degraded-flc", type=float, nargs="+", default=list(DEFAULT_DEGRADED_FLC))
    parser.add_argument("--periods", type=float, nargs="+", default=list(DEFAULT_PERIODS))
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    master_index_path = _project_path(args.master_index)
    h5_index_path = _project_path(args.h5_index)
    h5_blocking_path = _project_path(args.h5_blocking_cases)
    review_exclusions_path = _project_path(args.review_exclusions)
    output_dir = _project_path(args.output_dir)
    dirs = _make_output_dirs(output_dir)

    master_index = pd.read_csv(master_index_path, low_memory=False)
    h5_index = _read_optional_csv(h5_index_path)
    restricted_ids = _load_restricted_record_ids([h5_blocking_path, review_exclusions_path])

    candidates = _select_candidates(
        master_index,
        h5_index,
        restricted_ids,
        min_mw=args.min_mw,
        max_flc_h=args.max_flc_h,
        min_sampling_rate_hz=args.min_sampling_rate_hz,
    )
    if candidates.empty:
        raise SystemExit("No candidate record satisfies the configured hard criteria.")

    top20_candidates = candidates.head(20).copy()
    top20_candidates.to_csv(dirs["selection"] / "top20_candidates.csv", index=False)
    selected_record = top20_candidates.iloc[0].to_dict()

    signals = _load_selected_record_signals(selected_record)
    quality_metrics, integrated_signals = _compute_quality_metrics(selected_record, signals)
    quality_metrics.to_csv(dirs["quality"] / "quality_metrics.csv", index=False)

    filter_cases = _build_filter_cases(selected_record, args.degraded_flc, args.filter_order)
    filter_cases.to_csv(dirs["response"] / "degradation_filter_cases.csv", index=False)

    degraded_signals = _build_degraded_signals(signals, filter_cases, args.filter_order)
    elastic_response = _compute_elastic_response(
        selected_record,
        degraded_signals,
        filter_cases,
        periods=np.asarray(args.periods, dtype=float),
        damping=float(args.damping),
    )
    elastic_response.to_csv(dirs["response"] / "elastic_sdof_response.csv", index=False)
    theta_summary = _summarize_theta_thresholds(elastic_response)
    theta_summary.to_csv(dirs["response"] / "elastic_theta_summary.csv", index=False)

    selected_json = _selected_record_payload(
        selected_record,
        quality_metrics,
        filter_cases,
        args,
        restricted_ids,
    )
    _write_json(dirs["selection"] / "selected_record.json", selected_json)
    _write_selected_record_summary(dirs["selection"] / "selected_record_summary.md", selected_record, quality_metrics)
    _write_quality_report(dirs["quality"] / "quality_report.md", selected_record, quality_metrics)
    _plot_quality_timeseries(dirs["figures"] / "quality_timeseries.png", selected_record, integrated_signals)
    _plot_quality_timeseries(dirs["figures"] / "selected_record_acc_vel_disp.png", selected_record, integrated_signals)
    _plot_fas_degradation(dirs["figures"] / "selected_record_fas_degradation.png", selected_record, degraded_signals, filter_cases)
    _plot_theta_vs_tc(dirs["figures"] / "elastic_theta_vs_TC.png", elastic_response)
    _plot_theta_vs_flc(dirs["figures"] / "elastic_theta_vs_flc.png", elastic_response)
    _write_nonlinear_pending_note(dirs["response"] / "nonlinear_eh_sdof_response_status.md")
    _write_report(output_dir / "report.md", selected_record, quality_metrics, filter_cases, elastic_response, theta_summary)
    _write_readme(output_dir / "README.md", output_dir)
    _write_manifest(output_dir, selected_record, len(candidates), len(top20_candidates))

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=1,
        input_paths=[master_index_path, h5_index_path, h5_blocking_path, review_exclusions_path],
    )
    print(f"Done. Damiani pilot outputs written to: {output_dir}")


def _project_path(path: str | Path) -> Path:
    candidate_path = Path(path)
    return candidate_path if candidate_path.is_absolute() else PROJECT_ROOT / candidate_path


def _make_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "selection": output_dir / "selection",
        "quality": output_dir / "quality",
        "response": output_dir / "response",
        "figures": output_dir / "figures",
    }
    for directory_path in dirs.values():
        directory_path.mkdir(parents=True, exist_ok=True)
    return dirs


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _load_restricted_record_ids(paths: list[Path]) -> set[str]:
    restricted_ids: set[str] = set()
    for csv_path in paths:
        if not csv_path.exists():
            continue
        table = pd.read_csv(csv_path, usecols=lambda column_name: column_name == "RecordID")
        if "RecordID" in table:
            restricted_ids.update(table["RecordID"].dropna().astype(str))
    return restricted_ids


def _select_candidates(
    master_index: pd.DataFrame,
    h5_index: pd.DataFrame,
    restricted_ids: set[str],
    *,
    min_mw: float,
    max_flc_h: float,
    min_sampling_rate_hz: float,
) -> pd.DataFrame:
    records = master_index.copy()
    records = _attach_h5_availability(records, h5_index)
    numeric_columns = [
        "Mw",
        "StationVs30_m_s",
        "Repi_km_",
        "Rhyp_km_",
        "Rrup_km_",
        "Samp_Rate_Hz_",
        "PGA_g_E",
        "PGA_g_N",
        "PGV_cms_E",
        "PGV_cms_N",
        "f_lc_E_h5",
        "f_lc_N_h5",
        "f_hc_E_h5",
        "f_hc_N_h5",
        "dt_h5",
        "CodaEnd_h5",
    ]
    for column_name in numeric_columns:
        if column_name in records:
            records[column_name] = pd.to_numeric(records[column_name], errors="coerce")

    records["f_lc_H"] = records[["f_lc_E_h5", "f_lc_N_h5"]].max(axis=1)
    records["f_hc_H"] = records[["f_hc_E_h5", "f_hc_N_h5"]].min(axis=1)
    records["PGA_Hmax"] = records[["PGA_g_E", "PGA_g_N"]].max(axis=1)
    records["PGV_Hmax"] = records[["PGV_cms_E", "PGV_cms_N"]].max(axis=1)
    records["sampling_rate_hz"] = records["Samp_Rate_Hz_"]
    dt_positive = records["dt_h5"].where(records["dt_h5"] > 0.0)
    records["sampling_rate_hz"] = records["sampling_rate_hz"].fillna(1.0 / dt_positive)
    records["T_C_H"] = 1.0 / records["f_lc_H"]
    records["T_usable_classic_H"] = 0.8 / records["f_lc_H"]

    required_metadata_columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "StationVs30_m_s",
        "Repi_km_",
        "Rhyp_km_",
        "Rrup_km_",
    ]
    metadata_ok = pd.Series(True, index=records.index)
    for column_name in required_metadata_columns:
        if column_name in records:
            metadata_ok &= records[column_name].notna()

    processed_components_ok = records["available_processed_components"].map(_has_horizontal_acc_components)
    unprocessed_components_ok = records["available_unprocessed_components"].map(_has_horizontal_acc_components)
    h5_flags_ok = records["h5_error"].map(_is_blank) & records["h5_warnings"].map(_is_blank)
    has_h5 = records["has_h5"].map(_truthy)
    tectonic_ok = records["TectonicType"].isin(["Interface", "Inslab"])
    hard_mask = (
        (records["Mw"] >= float(min_mw))
        & tectonic_ok
        & has_h5
        & metadata_ok
        & records["h5_path"].notna()
        & records["f_lc_E_h5"].notna()
        & records["f_lc_N_h5"].notna()
        & (records["f_lc_H"] <= float(max_flc_h))
        & records["PGA_g_E"].notna()
        & records["PGA_g_N"].notna()
        & (records["sampling_rate_hz"] >= float(min_sampling_rate_hz))
        & processed_components_ok
        & unprocessed_components_ok
        & h5_flags_ok
        & ~records["RecordID"].astype(str).isin(restricted_ids)
    )
    selected_columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "StationVs30_m_s",
        "Repi_km_",
        "Rhyp_km_",
        "Rrup_km_",
        "Samp_Rate_Hz_",
        "sampling_rate_hz",
        "PGA_g_E",
        "PGA_g_N",
        "PGA_Hmax",
        "PGV_cms_E",
        "PGV_cms_N",
        "PGV_Hmax",
        "f_lc_E_h5",
        "f_lc_N_h5",
        "f_lc_H",
        "f_hc_E_h5",
        "f_hc_N_h5",
        "f_hc_H",
        "T_C_H",
        "T_usable_classic_H",
        "dt_h5",
        "CodaEnd_h5",
        "h5_path",
        "h5_filename",
        "available_processed_components",
        "available_unprocessed_components",
    ]
    candidates = records.loc[hard_mask, selected_columns].copy()
    candidates = candidates.sort_values(
        by=["PGA_Hmax", "Mw", "f_lc_H", "PGV_Hmax"],
        ascending=[False, False, True, False],
    ).reset_index(drop=True)
    candidates.insert(0, "rank", np.arange(1, len(candidates) + 1))
    candidates["selection_notes"] = (
        "Mw>=7; Interface/Inslab; E/N processed and raw available; "
        "f_lc_H<=0.05 Hz; restricted RecordID excluded; no H5 warning/error flags."
    )
    return candidates


def _attach_h5_availability(records: pd.DataFrame, h5_index: pd.DataFrame) -> pd.DataFrame:
    if h5_index.empty or "h5_path" not in h5_index:
        records = records.copy()
        records["available_processed_components"] = ""
        records["available_unprocessed_components"] = ""
        records["h5_warnings"] = ""
        records["h5_error"] = ""
        return records
    availability_columns = [
        "h5_path",
        "available_processed_components",
        "available_unprocessed_components",
        "warnings",
        "error",
    ]
    available_subset = h5_index[[column_name for column_name in availability_columns if column_name in h5_index]].copy()
    available_subset = available_subset.rename(columns={"warnings": "h5_warnings", "error": "h5_error"})
    merged = records.merge(available_subset, on="h5_path", how="left", suffixes=("", "_from_h5_index"))
    for column_name in ["available_processed_components", "available_unprocessed_components", "h5_warnings", "h5_error"]:
        if column_name not in merged:
            merged[column_name] = ""
        merged[column_name] = merged[column_name].fillna("")
    return merged


def _has_horizontal_acc_components(value: Any) -> bool:
    text = "" if pd.isna(value) else str(value)
    parts = {part.strip() for part in text.split(";")}
    return "E_acc" in parts and "N_acc" in parts


def _is_blank(value: Any) -> bool:
    if pd.isna(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() == "nan"


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def _load_selected_record_signals(selected_record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    h5_path = Path(str(selected_record["h5_path"]))
    dt_seconds = _finite_float(selected_record.get("dt_h5"))
    if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
        sampling_rate = _finite_float(selected_record.get("sampling_rate_hz"))
        if not np.isfinite(sampling_rate) or sampling_rate <= 0.0:
            raise ValueError("Selected record has no finite dt or sampling rate.")
        dt_seconds = 1.0 / sampling_rate

    signals: dict[str, dict[str, Any]] = {}
    for component in COMPONENTS:
        raw_time_values, raw_acc_values = read_h5_signal(h5_path, "Unprocessed_data", f"{component}_acc")
        processed_time_values, processed_acc_values = read_h5_signal(h5_path, "Processed_data", f"{component}_acc")
        processed_acc_array = np.asarray(processed_acc_values, dtype=float)
        time_seconds = np.arange(processed_acc_array.size, dtype=float) * dt_seconds
        raw_time_array = np.asarray(raw_time_values, dtype=float)
        raw_gap_count, raw_max_step_error = _time_gap_metrics(raw_time_array)
        signals[component] = {
            "component": component,
            "time": time_seconds,
            "acc": processed_acc_array,
            "dt": dt_seconds,
            "raw_acc_n_samples": int(np.asarray(raw_acc_values).size),
            "processed_acc_n_samples": int(processed_acc_array.size),
            "raw_time_gap_count": raw_gap_count,
            "raw_time_max_step_error": raw_max_step_error,
        }
    return signals


def _time_gap_metrics(time_values: np.ndarray) -> tuple[int, float]:
    if time_values.size < 3 or not np.all(np.isfinite(time_values)):
        return 0, math.nan
    diffs = np.diff(time_values.astype(float))
    positive_diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if positive_diffs.size == 0:
        return 0, math.nan
    median_step = float(np.median(positive_diffs))
    max_step_error = float(np.max(np.abs(positive_diffs - median_step)))
    tolerance = max(1.0e-9, 1.0e-6 * abs(median_step))
    return int(np.sum(np.abs(positive_diffs - median_step) > tolerance)), max_step_error


def _compute_quality_metrics(
    selected_record: dict[str, Any],
    signals: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    integrated_signals: dict[str, dict[str, np.ndarray]] = {}
    for component, signal in signals.items():
        time_values = np.asarray(signal["time"], dtype=float)
        acc_values = np.asarray(signal["acc"], dtype=float)
        dt_seconds = float(signal["dt"])
        velocity_values = _cumulative_trapezoid(acc_values, dt_seconds)
        displacement_values = _cumulative_trapezoid(velocity_values, dt_seconds)
        pga_cm_s2 = _safe_absmax(acc_values)
        pgv_cm_s = _safe_absmax(velocity_values)
        pgd_cm = _safe_absmax(displacement_values)
        displacement_final = float(displacement_values[-1]) if displacement_values.size else math.nan
        velocity_final = float(velocity_values[-1]) if velocity_values.size else math.nan
        drift_ratio = abs(displacement_final) / pgd_cm if pgd_cm > 0.0 else math.nan
        significant_duration = _safe_significant_duration(time_values, acc_values)
        repeated_peak_count = _count_repeated_peak_values(acc_values, pga_cm_s2)
        plateau_count = _count_peak_plateau_samples(acc_values, pga_cm_s2)
        max_step = _safe_absmax(np.diff(acc_values)) if acc_values.size > 1 else math.nan
        median_abs_step = _safe_median_abs(np.diff(acc_values)) if acc_values.size > 1 else math.nan
        spike_score = max_step / median_abs_step if median_abs_step > 0.0 else math.nan
        spike_flag = bool(np.isfinite(spike_score) and spike_score > 50.0 and max_step > 0.5 * pga_cm_s2)
        clipping_flag = bool(repeated_peak_count >= 5 or plateau_count >= 3)
        nonfinite_count = int(np.sum(~np.isfinite(acc_values)))
        row = {
            "RecordID": selected_record["RecordID"],
            "Component": component,
            "n_samples": int(acc_values.size),
            "dt_s": dt_seconds,
            "duration_s": float(time_values[-1] - time_values[0]) if time_values.size > 1 else math.nan,
            "pga_cm_s2": pga_cm_s2,
            "pga_g": pga_cm_s2 / GRAVITY_CM_S2 if np.isfinite(pga_cm_s2) else math.nan,
            "pgv_cm_s": pgv_cm_s,
            "pgd_cm": pgd_cm,
            "velocity_residual_final_cm_s": velocity_final,
            "displacement_residual_final_cm": displacement_final,
            "r_d": drift_ratio,
            "drift_status": _drift_status(drift_ratio),
            "d5_95_s": significant_duration,
            "nan_count": int(np.sum(np.isnan(acc_values))),
            "inf_count": int(np.sum(np.isinf(acc_values))),
            "nonfinite_count": nonfinite_count,
            "raw_time_gap_count": int(signal.get("raw_time_gap_count", 0)),
            "raw_time_max_step_error": signal.get("raw_time_max_step_error", math.nan),
            "max_abs_step_cm_s2": max_step,
            "spike_score": spike_score,
            "spike_flag": spike_flag,
            "repeated_peak_count": repeated_peak_count,
            "peak_plateau_count": plateau_count,
            "possible_clipping_flag": clipping_flag,
            "processed_acc_n_samples": int(signal.get("processed_acc_n_samples", acc_values.size)),
            "raw_acc_n_samples": int(signal.get("raw_acc_n_samples", 0)),
        }
        rows.append(row)
        integrated_signals[component] = {
            "time": time_values,
            "acc": acc_values,
            "vel": velocity_values,
            "dis": displacement_values,
        }

    metrics = pd.DataFrame(rows)
    pga_values = metrics.set_index("Component")["pga_g"].to_dict()
    flc_values = {component: _finite_float(selected_record.get(f"f_lc_{component}_h5")) for component in COMPONENTS}
    pga_consistency_ratio = _max_min_ratio(list(pga_values.values()))
    flc_consistency_ratio = _max_min_ratio(list(flc_values.values()))
    metrics["pga_E_N_consistency_ratio"] = pga_consistency_ratio
    metrics["flc_E_N_consistency_ratio"] = flc_consistency_ratio
    metrics["overall_quality_status"] = _overall_quality_status(metrics)
    return metrics, integrated_signals


def _cumulative_trapezoid(values: np.ndarray, dt_seconds: float) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    if values_array.size == 0:
        return np.array([], dtype=float)
    increments = 0.5 * (values_array[:-1] + values_array[1:]) * float(dt_seconds)
    return np.r_[0.0, np.cumsum(increments)]


def _safe_absmax(values: np.ndarray) -> float:
    values_array = np.asarray(values, dtype=float)
    finite_values = values_array[np.isfinite(values_array)]
    if finite_values.size == 0:
        return math.nan
    return float(np.max(np.abs(finite_values)))


def _safe_median_abs(values: np.ndarray) -> float:
    values_array = np.asarray(values, dtype=float)
    finite_values = values_array[np.isfinite(values_array)]
    if finite_values.size == 0:
        return math.nan
    return float(np.median(np.abs(finite_values)))


def _safe_significant_duration(time_values: np.ndarray, acc_values: np.ndarray) -> float:
    try:
        durations = compute_significant_durations(time_values, acc_values)
    except Exception:
        return math.nan
    return float(durations.ds_5_95)


def _count_repeated_peak_values(values: np.ndarray, peak_value: float) -> int:
    if not np.isfinite(peak_value) or peak_value <= 0.0:
        return 0
    tolerance = max(1.0e-9, 1.0e-6 * peak_value)
    return int(np.sum(np.abs(np.abs(values) - peak_value) <= tolerance))


def _count_peak_plateau_samples(values: np.ndarray, peak_value: float) -> int:
    if values.size < 3 or not np.isfinite(peak_value) or peak_value <= 0.0:
        return 0
    near_peak = np.abs(values) >= 0.98 * peak_value
    derivative = np.diff(values)
    quiet_step = np.r_[False, np.abs(derivative) <= max(1.0e-9, 1.0e-5 * peak_value)]
    return int(np.sum(near_peak & quiet_step))


def _drift_status(drift_ratio: float) -> str:
    if not np.isfinite(drift_ratio):
        return "UNKNOWN"
    if drift_ratio <= 0.10:
        return "ACCEPT"
    if drift_ratio <= 0.20:
        return "WARNING"
    return "POTENTIALLY_INADEQUATE"


def _max_min_ratio(values: list[float]) -> float:
    finite_values = [float(value) for value in values if np.isfinite(value) and float(value) > 0.0]
    if len(finite_values) < 2:
        return math.nan
    return max(finite_values) / min(finite_values)


def _overall_quality_status(metrics: pd.DataFrame) -> str:
    if metrics.empty:
        return "POTENTIALLY_INADEQUATE"
    if (metrics["nonfinite_count"] > 0).any():
        return "POTENTIALLY_INADEQUATE"
    if (metrics["drift_status"] == "POTENTIALLY_INADEQUATE").any():
        return "POTENTIALLY_INADEQUATE"
    if metrics["spike_flag"].any() or metrics["possible_clipping_flag"].any():
        return "WARNING"
    if (metrics["drift_status"] == "WARNING").any():
        return "WARNING"
    pga_ratio = float(metrics["pga_E_N_consistency_ratio"].iloc[0])
    flc_ratio = float(metrics["flc_E_N_consistency_ratio"].iloc[0])
    if (np.isfinite(pga_ratio) and pga_ratio > 3.0) or (np.isfinite(flc_ratio) and flc_ratio > 2.0):
        return "WARNING"
    return "ACCEPT"


def _build_filter_cases(selected_record: dict[str, Any], degraded_flc: list[float], filter_order: int) -> pd.DataFrame:
    base_flc_h = _finite_float(selected_record["f_lc_H"])
    base_fhc_h = _finite_float(selected_record.get("f_hc_H"))
    rows = [
        {
            "case": "benchmark",
            "f_lc": base_flc_h,
            "T_C": 1.0 / base_flc_h,
            "filter_order": int(filter_order),
            "filter_type": "none_added",
            "implementation": "H5 Processed_data acceleration used as available benchmark",
            "additional_lowpass_applied": False,
            "f_hc_base_H": base_fhc_h,
            "notes": "Benchmark is relative to the processed H5 record; removed long-period content is not reconstructed.",
        }
    ]
    for flc_value in sorted({float(value) for value in degraded_flc if np.isfinite(value)}):
        if flc_value <= base_flc_h:
            continue
        rows.append(
            {
                "case": f"degraded_f_lc_{flc_value:g}_Hz",
                "f_lc": flc_value,
                "T_C": 1.0 / flc_value,
                "filter_order": int(filter_order),
                "filter_type": "additional_acausal_butterworth_highpass_frequency_domain",
                "implementation": "rFFT gain with real Butterworth high-pass amplitude response",
                "additional_lowpass_applied": False,
                "f_hc_base_H": base_fhc_h,
                "notes": "No additional low-pass is applied because the benchmark is already database-processed.",
            }
        )
    return pd.DataFrame(rows)


def _build_degraded_signals(
    signals: dict[str, dict[str, Any]],
    filter_cases: pd.DataFrame,
    filter_order: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    degraded: dict[str, dict[str, dict[str, Any]]] = {}
    for component, signal in signals.items():
        component_cases: dict[str, dict[str, Any]] = {}
        acc_values = np.asarray(signal["acc"], dtype=float)
        dt_seconds = float(signal["dt"])
        time_values = np.asarray(signal["time"], dtype=float)
        for _, filter_case in filter_cases.iterrows():
            case_name = str(filter_case["case"])
            if case_name == "benchmark":
                filtered_acc = acc_values.copy()
            else:
                filtered_acc = _apply_acausal_highpass(acc_values, dt_seconds, float(filter_case["f_lc"]), filter_order)
            component_cases[case_name] = {
                "time": time_values,
                "acc": filtered_acc,
                "dt": dt_seconds,
                "f_lc": float(filter_case["f_lc"]),
                "T_C": float(filter_case["T_C"]),
            }
        degraded[component] = component_cases
    return degraded


def _apply_acausal_highpass(signal_values: np.ndarray, dt_seconds: float, flc_hz: float, filter_order: int) -> np.ndarray:
    signal_array = np.asarray(signal_values, dtype=float)
    freq = np.fft.rfftfreq(signal_array.size, d=float(dt_seconds))
    spectrum = np.fft.rfft(signal_array)
    gain = butterworth_highpass_gain(freq, float(flc_hz), int(filter_order))
    return np.fft.irfft(spectrum * gain, n=signal_array.size).real


def _compute_elastic_response(
    selected_record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    filter_cases: pd.DataFrame,
    *,
    periods: np.ndarray,
    damping: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    benchmark_umax: dict[tuple[str, float], float] = {}
    for component in COMPONENTS:
        benchmark_signal = degraded_signals[component]["benchmark"]
        for period in periods:
            history = compute_response_history_single_period(
                benchmark_signal["time"],
                benchmark_signal["acc"],
                float(period),
                damping=float(damping),
            )
            benchmark_umax[(component, float(period))] = float(history.max_relative_displacement)

    filter_lookup = filter_cases.set_index("case").to_dict(orient="index")
    for component in COMPONENTS:
        for case_name, signal in degraded_signals[component].items():
            filter_case = filter_lookup[case_name]
            for period in periods:
                history = compute_response_history_single_period(
                    signal["time"],
                    signal["acc"],
                    float(period),
                    damping=float(damping),
                )
                umax = float(history.max_relative_displacement)
                benchmark = benchmark_umax[(component, float(period))]
                theta = umax / benchmark if benchmark > 0.0 else math.nan
                rows.append(
                    {
                        "RecordID": selected_record["RecordID"],
                        "Component": component,
                        "T": float(period),
                        "damping": float(damping),
                        "case": case_name,
                        "f_lc": float(filter_case["f_lc"]),
                        "T_C": float(filter_case["T_C"]),
                        "u_max": umax,
                        "u_max_benchmark": benchmark,
                        "theta_R": theta,
                        "filter_order": int(filter_case["filter_order"]),
                        "filter_type": filter_case["filter_type"],
                        "response_units": "cm_if_H5_acceleration_is_cm_s2",
                    }
                )
    return pd.DataFrame(rows).sort_values(["Component", "T", "f_lc"]).reset_index(drop=True)


def _summarize_theta_thresholds(elastic_response: pd.DataFrame) -> pd.DataFrame:
    degraded = elastic_response[elastic_response["case"] != "benchmark"].copy()
    rows: list[dict[str, Any]] = []
    for (component, period), group in degraded.groupby(["Component", "T"], sort=True):
        ordered = group.sort_values("f_lc")
        below = ordered[ordered["theta_R"] < 0.90]
        first_below = below.iloc[0] if not below.empty else None
        rows.append(
            {
                "Component": component,
                "T": float(period),
                "min_theta_R": float(ordered["theta_R"].min()) if not ordered.empty else math.nan,
                "first_f_lc_below_0_9": float(first_below["f_lc"]) if first_below is not None else math.nan,
                "first_T_C_below_0_9": float(first_below["T_C"]) if first_below is not None else math.nan,
                "theta_never_below_0_9": bool(first_below is None),
            }
        )
    return pd.DataFrame(rows)


def _selected_record_payload(
    selected_record: dict[str, Any],
    quality_metrics: pd.DataFrame,
    filter_cases: pd.DataFrame,
    args: argparse.Namespace,
    restricted_ids: set[str],
) -> dict[str, Any]:
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "selection_method": "Hard criteria followed by PGA_Hmax, Mw, f_lc_H, PGV_Hmax ranking.",
        "selection_constraints": {
            "min_mw": args.min_mw,
            "max_flc_h": args.max_flc_h,
            "min_sampling_rate_hz": args.min_sampling_rate_hz,
            "restricted_record_ids_excluded": len(restricted_ids),
        },
        "selected_record": _json_safe(selected_record),
        "quality_status": quality_metrics["overall_quality_status"].iloc[0] if not quality_metrics.empty else "UNKNOWN",
        "quality_metrics": _json_safe(quality_metrics.to_dict(orient="records")),
        "filter_cases": _json_safe(filter_cases.to_dict(orient="records")),
    }


def _write_selected_record_summary(path: Path, selected_record: dict[str, Any], quality_metrics: pd.DataFrame) -> None:
    quality_status = quality_metrics["overall_quality_status"].iloc[0]
    lines = [
        "# Registro seleccionado",
        "",
        "## Justificación",
        (
            f"Se seleccionó `{selected_record['RecordID']}` porque es el primer registro del ranking después de aplicar "
            "criterios duros, exclusiones activas por `RecordID` y ordenamiento por mayor `PGA_Hmax`."
        ),
        "",
        "## Metadata",
        f"- RecordID: `{selected_record['RecordID']}`",
        f"- EventID: `{selected_record['EventID']}`",
        f"- StationID: `{selected_record['StationID']}`",
        f"- Mw: `{_fmt(selected_record['Mw'])}`",
        f"- TectonicType: `{selected_record['TectonicType']}`",
        f"- Repi/Rhyp/Rrup km: `{_fmt(selected_record['Repi_km_'])}` / `{_fmt(selected_record['Rhyp_km_'])}` / `{_fmt(selected_record['Rrup_km_'])}`",
        f"- Vs30 m/s: `{_fmt(selected_record['StationVs30_m_s'])}`",
        f"- PGA_E/PGA_N/PGA_Hmax g: `{_fmt(selected_record['PGA_g_E'])}` / `{_fmt(selected_record['PGA_g_N'])}` / `{_fmt(selected_record['PGA_Hmax'])}`",
        f"- PGV_E/PGV_N/PGV_Hmax cm/s: `{_fmt(selected_record['PGV_cms_E'])}` / `{_fmt(selected_record['PGV_cms_N'])}` / `{_fmt(selected_record['PGV_Hmax'])}`",
        f"- f_lc_E/f_lc_N/f_lc_H Hz: `{_fmt(selected_record['f_lc_E_h5'])}` / `{_fmt(selected_record['f_lc_N_h5'])}` / `{_fmt(selected_record['f_lc_H'])}`",
        f"- f_hc_E/f_hc_N/f_hc_H Hz: `{_fmt(selected_record['f_hc_E_h5'])}` / `{_fmt(selected_record['f_hc_N_h5'])}` / `{_fmt(selected_record['f_hc_H'])}`",
        f"- T_C_H s: `{_fmt(selected_record['T_C_H'])}`",
        f"- T_usable_classic_H s: `{_fmt(selected_record['T_usable_classic_H'])}`",
        f"- Sampling rate Hz: `{_fmt(selected_record['sampling_rate_hz'])}`",
        f"- Duración disponible s: `{_fmt(_selected_duration(quality_metrics))}`",
        f"- Estado de calidad automático: `{quality_status}`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_quality_report(path: Path, selected_record: dict[str, Any], quality_metrics: pd.DataFrame) -> None:
    summary_table = quality_metrics[
        [
            "Component",
            "n_samples",
            "dt_s",
            "duration_s",
            "pga_g",
            "pgv_cm_s",
            "pgd_cm",
            "velocity_residual_final_cm_s",
            "displacement_residual_final_cm",
            "r_d",
            "drift_status",
            "spike_flag",
            "possible_clipping_flag",
        ]
    ]
    lines = [
        "# Auditoría de calidad",
        "",
        f"Registro auditado: `{selected_record['RecordID']}`.",
        "",
        "## Criterios automáticos",
        "- `r_d <= 0.10`: aceptar.",
        "- `0.10 < r_d <= 0.20`: warning.",
        "- `r_d > 0.20`: potencialmente inadecuado.",
        "",
        "## Métricas",
        summary_table.to_markdown(index=False),
        "",
        "## Resultado",
        f"- Estado global: `{quality_metrics['overall_quality_status'].iloc[0]}`.",
        f"- Razón PGA E/N: `{_fmt(quality_metrics['pga_E_N_consistency_ratio'].iloc[0])}`.",
        f"- Razón f_lc E/N: `{_fmt(quality_metrics['flc_E_N_consistency_ratio'].iloc[0])}`.",
        "- Velocidad y desplazamiento se obtuvieron por integración trapezoidal de la aceleración H5 procesada.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_quality_timeseries(
    path: Path,
    selected_record: dict[str, Any],
    integrated_signals: dict[str, dict[str, np.ndarray]],
) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(12.5, 8.5), sharex="col")
    for column_index, component in enumerate(COMPONENTS):
        signal = integrated_signals[component]
        time_values = signal["time"]
        acc_values = signal["acc"]
        velocity_values = signal["vel"]
        displacement_values = signal["dis"]
        pga_g = _safe_absmax(acc_values) / GRAVITY_CM_S2
        pgv_cm_s = _safe_absmax(velocity_values)
        pgd_cm = _safe_absmax(displacement_values)
        drift_ratio = abs(float(displacement_values[-1])) / pgd_cm if pgd_cm > 0.0 else math.nan
        axes[0, column_index].plot(time_values, acc_values, linewidth=0.55, color="#222222")
        axes[1, column_index].plot(time_values, velocity_values, linewidth=0.65, color="#1f77b4")
        axes[2, column_index].plot(time_values, displacement_values, linewidth=0.65, color="#d62728")
        axes[0, column_index].set_title(f"Componente {component}")
        axes[0, column_index].text(
            0.01,
            0.97,
            f"PGA={pga_g:.3f} g\nPGV={pgv_cm_s:.2f} cm/s\nr_d={drift_ratio:.4f}",
            transform=axes[0, column_index].transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.85},
        )
    axes[0, 0].set_ylabel("Acc. cm/s²")
    axes[1, 0].set_ylabel("Vel. cm/s")
    axes[2, 0].set_ylabel("Disp. cm")
    for axis in axes[-1, :]:
        axis.set_xlabel("Tiempo s")
    for axis in axes.ravel():
        axis.grid(True, linewidth=0.35, alpha=0.35)
    figure.suptitle(f"{selected_record['RecordID']} — aceleración, velocidad y desplazamiento integrados")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _plot_fas_degradation(
    path: Path,
    selected_record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    filter_cases: pd.DataFrame,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True)
    color_map = plt.get_cmap("viridis")
    filter_case_names = list(filter_cases["case"])
    for axis_index, component in enumerate(COMPONENTS):
        axis = axes[axis_index]
        for case_index, case_name in enumerate(filter_case_names):
            signal = degraded_signals[component][case_name]
            freq, fas = compute_fas(signal["time"], signal["acc"])
            positive = (freq > 0.0) & np.isfinite(fas) & (fas > 0.0)
            label = "benchmark" if case_name == "benchmark" else f"f_lc={signal['f_lc']:g} Hz"
            if case_name == "benchmark":
                axis.loglog(freq[positive], fas[positive], color="black", linewidth=1.25, label=label)
            else:
                axis.loglog(
                    freq[positive],
                    fas[positive],
                    color=color_map(case_index / max(len(filter_case_names) - 1, 1)),
                    linewidth=0.75,
                    alpha=0.85,
                    label=label,
                )
        for reference_flc in [selected_record["f_lc_H"], 0.05, 0.10, 0.20, 0.50]:
            if np.isfinite(_finite_float(reference_flc)) and _finite_float(reference_flc) > 0.0:
                axis.axvline(_finite_float(reference_flc), color="0.35", linestyle="--", linewidth=0.65, alpha=0.75)
        axis.set_title(f"Componente {component}")
        axis.set_xlabel("Frecuencia Hz")
        axis.set_xlim(0.01, 2.0)
        axis.grid(True, which="both", linewidth=0.3, alpha=0.35)
    axes[0].set_ylabel("FAS abs(FFT)")
    axes[1].legend(fontsize=7.2, ncol=1, loc="best")
    figure.suptitle(f"{selected_record['RecordID']} — FAS benchmark y degradación low-cut")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _plot_theta_vs_tc(path: Path, elastic_response: pd.DataFrame) -> None:
    _plot_theta(path, elastic_response, x_column="T_C", x_label="T_C = 1 / f_lc (s)", invert_x=True, log_x=False)


def _plot_theta_vs_flc(path: Path, elastic_response: pd.DataFrame) -> None:
    _plot_theta(path, elastic_response, x_column="f_lc", x_label="f_lc (Hz)", invert_x=False, log_x=True)


def _plot_theta(
    path: Path,
    elastic_response: pd.DataFrame,
    *,
    x_column: str,
    x_label: str,
    invert_x: bool,
    log_x: bool,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 4.8), sharey=True)
    periods = sorted(elastic_response["T"].unique())
    color_map = plt.get_cmap("plasma")
    for axis_index, component in enumerate(COMPONENTS):
        axis = axes[axis_index]
        component_data = elastic_response[elastic_response["Component"] == component]
        for period_index, period in enumerate(periods):
            period_data = component_data[component_data["T"] == period].sort_values("f_lc")
            axis.plot(
                period_data[x_column],
                period_data["theta_R"],
                marker="o",
                linewidth=1.0,
                markersize=3.5,
                color=color_map(period_index / max(len(periods) - 1, 1)),
                label=f"T={period:g}s",
            )
        axis.axhline(0.90, color="#7f0000", linestyle="--", linewidth=0.9, label="theta_R=0.9")
        if invert_x:
            axis.invert_xaxis()
        if log_x:
            axis.set_xscale("log")
        axis.set_xlabel(x_label)
        axis.set_title(f"Componente {component}")
        axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
    axes[0].set_ylabel("theta_R")
    axes[1].legend(fontsize=7.5, loc="best")
    figure.suptitle("Respuesta elástica SDOF — degradación relativa")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _write_nonlinear_pending_note(path: Path) -> None:
    lines = [
        "# Respuesta no lineal EH",
        "",
        "Pendiente en este piloto.",
        "",
        "No se implementa el caso bilinear elastic-hardening porque el repositorio no contiene un solver no lineal SDOF validado. "
        "Para evitar improvisar un integrador no verificado, esta corrida completa solo la parte elástica.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(
    path: Path,
    selected_record: dict[str, Any],
    quality_metrics: pd.DataFrame,
    filter_cases: pd.DataFrame,
    elastic_response: pd.DataFrame,
    theta_summary: pd.DataFrame,
) -> None:
    theta_brief = _theta_brief(theta_summary)
    theta_table = theta_summary.copy()
    if not theta_table.empty:
        theta_table["min_theta_R"] = theta_table["min_theta_R"].map(lambda value: round(float(value), 4))
    filter_table = filter_cases[
        ["case", "f_lc", "T_C", "f_hc_base_H", "filter_order", "filter_type", "additional_lowpass_applied"]
    ]
    quality_table = quality_metrics[["Component", "pga_g", "pgv_cm_s", "pgd_cm", "r_d", "drift_status", "overall_quality_status"]]
    lines = [
        "# Piloto Damiani 1 registro",
        "",
        "## Objetivo",
        "Implementar una capa mínima, aislada y reproducible para evaluar la sensibilidad de respuesta SDOF a degradación progresiva del low-cut filter en un registro horizontal de alta calidad.",
        "",
        "## Registro seleccionado",
        f"- RecordID: `{selected_record['RecordID']}`",
        f"- EventID: `{selected_record['EventID']}`",
        f"- StationID: `{selected_record['StationID']}`",
        f"- Mw / tipo tectónico: `{_fmt(selected_record['Mw'])}` / `{selected_record['TectonicType']}`",
        f"- PGA_E/PGA_N/PGA_Hmax g: `{_fmt(selected_record['PGA_g_E'])}` / `{_fmt(selected_record['PGA_g_N'])}` / `{_fmt(selected_record['PGA_Hmax'])}`",
        f"- f_lc_E/f_lc_N/f_lc_H Hz: `{_fmt(selected_record['f_lc_E_h5'])}` / `{_fmt(selected_record['f_lc_N_h5'])}` / `{_fmt(selected_record['f_lc_H'])}`",
        f"- T_C_H / T_usable_classic_H s: `{_fmt(selected_record['T_C_H'])}` / `{_fmt(selected_record['T_usable_classic_H'])}`",
        "",
        "## Criterios de selección aplicados",
        "- `Mw >= 7.0`, tipo `Interface` o `Inslab`, H5 disponible y componentes horizontales `E/N` presentes en datos crudos y procesados.",
        "- `f_lc_H = max(f_lc_E, f_lc_N) <= 0.05 Hz` y `PGA_E/PGA_N` finitos.",
        "- Metadata crítica finita: `EventID`, `RecordID`, `StationID`, `Mw`, `TectonicType`, distancias disponibles y `Vs30`.",
        "- Exclusión previa de `RecordID` listados en restricciones activas `outputs/25` y `outputs/19` antes de rankear por `PGA_Hmax`.",
        "- Ranking: mayor `PGA_Hmax`, mayor `Mw`, menor `f_lc_H`, mayor `PGV_Hmax`.",
        "",
        "## Advertencia sobre benchmark",
        "El benchmark es relativo al registro H5 procesado disponible. Este piloto no reconstruye contenido ya eliminado por el procesamiento original ni afirma que la señal base sea absolutamente no sesgada.",
        "",
        "## Auditoría de calidad",
        quality_table.to_markdown(index=False),
        "",
        "## Parámetros de filtrado",
        filter_table.to_markdown(index=False),
        "",
        "## Parámetros SDOF",
        "- Respuesta elástica lineal con algoritmo Nigam-Jennings existente del proyecto.",
        "- Amortiguamiento: `5%`.",
        "- Períodos: `0.5, 1.0, 2.0, 3.0, 4.0 s`.",
        "- Componentes: `E` y `N` por separado.",
        "",
        "## Resumen theta_R",
        theta_table.to_markdown(index=False),
        "",
        "## Interpretación breve",
        *theta_brief,
        "",
        "## Limitaciones",
        "- Un solo registro: no permite inferencias globales ni ajuste de coeficientes tipo Damiani.",
        "- La señal base ya viene procesada por la base H5; la comparación es relativa.",
        "- La degradación aplica high-pass adicional sin reestimar baseline ni reconstruir señal cruda.",
        "- No se implementa respuesta no lineal por ausencia de solver EH validado en el repositorio.",
        "- Las métricas de velocidad/desplazamiento se integran desde aceleración procesada porque `Processed_data/*_vel` y `*_dis` pueden ser placeholders.",
        "",
        "## Próximos pasos",
        "- Revisar visualmente figuras de calidad y FAS.",
        "- Definir o incorporar un solver SDOF no lineal validado antes del caso EH.",
        "- Si el piloto se acepta, ampliar a una muestra controlada manteniendo exclusiones activas por `RecordID`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _theta_brief(theta_summary: pd.DataFrame) -> list[str]:
    if theta_summary.empty:
        return ["- No hay filas de `theta_R` para interpretar."]
    rows: list[str] = []
    for component, group in theta_summary.groupby("Component", sort=True):
        below = group[~group["theta_never_below_0_9"]].copy()
        if below.empty:
            rows.append(f"- Componente `{component}`: `theta_R` no cae bajo `0.9` en los `f_lc` degradados evaluados.")
        else:
            first_flc = float(below["first_f_lc_below_0_9"].min())
            sensitive_period = float(group.sort_values("min_theta_R").iloc[0]["T"])
            min_theta = float(group["min_theta_R"].min())
            rows.append(
                f"- Componente `{component}`: la primera caída bajo `0.9` aparece desde `f_lc={first_flc:g} Hz`; "
                f"el período más sensible es `T={sensitive_period:g} s` con mínimo `theta_R={min_theta:.3f}`."
            )
    component_min = theta_summary.groupby("Component")["min_theta_R"].min().to_dict()
    if len(component_min) == 2:
        dominant_component = min(component_min, key=component_min.get)
        rows.append(f"- La componente `{dominant_component}` muestra la menor `theta_R` mínima entre E y N.")
    rows.append("- El registro parece apto para escalar a un piloto mayor solo si se conserva la advertencia de benchmark relativo.")
    return rows


def _write_readme(path: Path, output_dir: Path) -> None:
    lines = [
        "# Output 28 — Damiani pilot 1 record",
        "",
        "Corrida reproducible aislada para sensibilidad low-cut con un registro horizontal.",
        "",
        "## Reproducir",
        "",
        "```powershell",
        "python scripts\\45_run_damiani_pilot_1_record.py",
        "```",
        "",
        "## Salidas principales",
        "- `selection/top20_candidates.csv`",
        "- `selection/selected_record.json`",
        "- `selection/selected_record_summary.md`",
        "- `quality/quality_metrics.csv`",
        "- `quality/quality_report.md`",
        "- `response/elastic_sdof_response.csv`",
        "- `figures/quality_timeseries.png`",
        "- `figures/selected_record_fas_degradation.png`",
        "- `figures/elastic_theta_vs_TC.png`",
        "- `figures/elastic_theta_vs_flc.png`",
        "- `report.md`",
        "",
        f"Output raíz: `{_relative_to_project(output_dir)}`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifest(output_dir: Path, selected_record: dict[str, Any], n_candidates: int, n_top20: int) -> None:
    rows = [
        {"key": "output_dir", "value": _relative_to_project(output_dir)},
        {"key": "selected_RecordID", "value": selected_record["RecordID"]},
        {"key": "selected_EventID", "value": selected_record["EventID"]},
        {"key": "selected_StationID", "value": selected_record["StationID"]},
        {"key": "eligible_candidates", "value": n_candidates},
        {"key": "top20_rows", "value": n_top20},
        {"key": "nonlinear_eh_status", "value": "pending_no_validated_solver"},
    ]
    pd.DataFrame(rows).to_csv(output_dir / "damiani_pilot_manifest.csv", index=False)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


def _finite_float(value: Any) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return numeric_value if math.isfinite(numeric_value) else math.nan


def _fmt(value: Any) -> str:
    numeric_value = _finite_float(value)
    if not np.isfinite(numeric_value):
        return "NA"
    if abs(numeric_value) >= 1000.0:
        return f"{numeric_value:.1f}"
    if abs(numeric_value) >= 10.0:
        return f"{numeric_value:.3f}"
    return f"{numeric_value:.6g}"


def _selected_duration(quality_metrics: pd.DataFrame) -> float:
    if quality_metrics.empty:
        return math.nan
    return float(quality_metrics["duration_s"].max())


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
