"""Hito 32: piloto Damiani EH 10-20 registros con visualizaciones normalizadas."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
import json
import math
import os
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from efecto_filtrado.damiani_sensitivity.nonlinear_sdof import (
    solve_bilinear_sdof_newmark,
    strength_from_elastic_benchmark,
)
from efecto_filtrado.io.h5_reader import read_h5_signal
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.processing.filters import butterworth_highpass_gain
from efecto_filtrado.processing.intensities import compute_significant_durations
from efecto_filtrado.processing.response_spectra import compute_response_history_single_period


MASTER_INDEX_DEFAULT = PROJECT_ROOT / "data" / "index" / "master_record_index.csv"
H5_INDEX_DEFAULT = PROJECT_ROOT / "data" / "index" / "h5_file_index.csv"
H5_BLOCKING_DEFAULT = PROJECT_ROOT / "outputs" / "25_hito_3e1_h5_inconsistency_inventory" / "h5_cutoff_blocking_cases.csv"
REVIEW_EXCLUSIONS_DEFAULT = (
    PROJECT_ROOT / "outputs" / "19_hito_3e_validation_closure" / "hito3e_records_excluded_or_requires_review.csv"
)
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "32_damiani_pilot_10_20_records_normalized_visuals"

COMPONENTS = ("E", "N")
PERIODS_DEFAULT = (0.5, 1.0, 2.0, 3.0, 4.0)
R_FACTORS_DEFAULT = (1.0, 2.0, 4.0)
PILOT_FLC_DEFAULT = (0.05, 0.067, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70)
GRAVITY_CM_S2 = 980.665
THETA_THRESHOLD = 0.90
DELTA_THRESHOLD = 0.10
CLASSIC_ETA = 0.80
FIGURE_DPI = 180


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-index", type=Path, default=MASTER_INDEX_DEFAULT)
    parser.add_argument("--h5-index", type=Path, default=H5_INDEX_DEFAULT)
    parser.add_argument("--h5-blocking-cases", type=Path, default=H5_BLOCKING_DEFAULT)
    parser.add_argument("--review-exclusions", type=Path, default=REVIEW_EXCLUSIONS_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--min-records", type=int, default=10)
    parser.add_argument("--max-records", type=int, default=20)
    parser.add_argument("--min-mw", type=float, default=7.0)
    parser.add_argument("--fallback-min-mw", type=float, default=6.5)
    parser.add_argument("--max-flc-h", type=float, default=0.05)
    parser.add_argument("--min-sampling-rate-hz", type=float, default=50.0)
    parser.add_argument("--dense-grid-size", type=int, default=50)
    parser.add_argument("--tc-base", type=float, default=50.0)
    parser.add_argument("--tc-min", type=float, default=1.43)
    parser.add_argument("--pilot-flc", type=float, nargs="+", default=list(PILOT_FLC_DEFAULT))
    parser.add_argument("--periods", type=float, nargs="+", default=list(PERIODS_DEFAULT))
    parser.add_argument("--r-factors", type=float, nargs="+", default=list(R_FACTORS_DEFAULT))
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--newton-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--newton-max-iterations", type=int, default=30)
    parser.add_argument("--workers", type=int, default=max(1, min(4, (os.cpu_count() or 2) - 1)))
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    start = time.perf_counter()
    args = parse_args()
    config = load_config_from_args(args)

    output_dir = _project_path(args.output_dir)
    dirs = _make_output_dirs(output_dir)
    master_index_path = _project_path(args.master_index)
    h5_index_path = _project_path(args.h5_index)
    h5_blocking_path = _project_path(args.h5_blocking_cases)
    review_exclusions_path = _project_path(args.review_exclusions)

    periods = np.asarray(args.periods, dtype=float)
    r_factors = np.asarray(args.r_factors, dtype=float)
    _validate_analysis_args(args, periods, r_factors)

    master_index = pd.read_csv(master_index_path, low_memory=False)
    h5_index = _read_optional_csv(h5_index_path)
    restricted_ids = _load_restricted_record_ids([h5_blocking_path, review_exclusions_path])

    selection_min_mw = float(args.min_mw)
    candidates = _select_candidates(
        master_index,
        h5_index,
        restricted_ids,
        min_mw=selection_min_mw,
        max_flc_h=float(args.max_flc_h),
        min_sampling_rate_hz=float(args.min_sampling_rate_hz),
    )
    fallback_used = False
    if len(candidates) < int(args.min_records):
        selection_min_mw = float(args.fallback_min_mw)
        fallback_used = True
        candidates = _select_candidates(
            master_index,
            h5_index,
            restricted_ids,
            min_mw=selection_min_mw,
            max_flc_h=float(args.max_flc_h),
            min_sampling_rate_hz=float(args.min_sampling_rate_hz),
        )
    if candidates.empty:
        raise SystemExit("No hay candidatos Damiani con los criterios configurados.")

    print(f"Auditing quality for {len(candidates)} candidates...")
    candidates, quality_metrics, signal_cache, integrated_cache = _audit_candidates(candidates)
    selected_records = _choose_selected_records(candidates, min_records=int(args.min_records), max_records=int(args.max_records))
    if len(selected_records) < int(args.min_records):
        raise SystemExit(f"Solo {len(selected_records)} registros pasaron calidad; mínimo requerido: {args.min_records}.")

    selected_ids = set(selected_records["RecordID"].astype(str))
    quality_metrics["selected_for_hito32"] = quality_metrics["RecordID"].astype(str).isin(selected_ids)
    candidates["selected_for_hito32"] = candidates["RecordID"].astype(str).isin(selected_ids)

    selected_records.to_csv(dirs["selection"] / "selected_records.csv", index=False)
    candidates.to_csv(dirs["selection"] / "top_candidates.csv", index=False)
    quality_metrics.to_csv(dirs["quality"] / "quality_metrics_by_record.csv", index=False)
    _write_selection_summary(
        dirs["selection"] / "selection_summary.md",
        candidates,
        selected_records,
        fallback_used=fallback_used,
        selection_min_mw=selection_min_mw,
        restricted_count=len(restricted_ids),
    )
    _write_quality_summary(dirs["quality"] / "quality_summary.md", quality_metrics, selected_records)

    filter_grid = _build_filter_grid(
        dense_grid_size=int(args.dense_grid_size),
        tc_base=float(args.tc_base),
        tc_min=float(args.tc_min),
        pilot_flc=np.asarray(args.pilot_flc, dtype=float),
    )
    filter_grid.to_csv(dirs["filter_grid"] / "filter_grid.csv", index=False)
    filtering_parameters = _build_filtering_parameters(selected_records, filter_grid, int(args.filter_order))
    filtering_parameters.to_csv(dirs["filter_grid"] / "filtering_parameters.csv", index=False)

    all_component_rows: list[pd.DataFrame] = []
    all_gm_rows: list[pd.DataFrame] = []
    health_rows: list[dict[str, Any]] = []
    selected_lookup = selected_records.set_index("RecordID").to_dict(orient="index")

    worker_config = {
        "filter_order": int(args.filter_order),
        "periods": periods.tolist(),
        "r_factors": r_factors.tolist(),
        "damping": float(args.damping),
        "alpha": float(args.alpha),
        "newton_tolerance": float(args.newton_tolerance),
        "newton_max_iterations": int(args.newton_max_iterations),
        "figures_by_record_dir": str(dirs["figures_by_record"]),
    }
    record_payloads = selected_records.to_dict(orient="records")
    if int(args.workers) > 1 and len(record_payloads) > 1:
        print(f"Computing response with {int(args.workers)} workers...")
        with ProcessPoolExecutor(max_workers=int(args.workers)) as executor:
            futures = {
                executor.submit(_process_record_worker, record, filter_grid, worker_config): str(record["RecordID"])
                for record in record_payloads
            }
            completed = 0
            for future in as_completed(futures):
                completed += 1
                record_id = futures[future]
                component_response, gm_response, health = future.result()
                print(f"[{completed}/{len(record_payloads)}] Completed {record_id}")
                health_rows.append(health)
                all_component_rows.append(component_response)
                all_gm_rows.append(gm_response)
    else:
        for index, record in selected_records.reset_index(drop=True).iterrows():
            record_id = str(record["RecordID"])
            print(f"[{index + 1}/{len(selected_records)}] Computing response for {record_id}...")
            component_response, gm_response, health = _process_record_serial(
                record.to_dict(),
                filter_grid,
                worker_config,
                cached_signals=signal_cache.get(record_id),
                cached_integrated=integrated_cache.get(record_id),
            )
            health_rows.append(health)
            all_component_rows.append(component_response)
            all_gm_rows.append(gm_response)

    component_response_all = pd.concat(all_component_rows, ignore_index=True)
    gm_response_all = pd.concat(all_gm_rows, ignore_index=True)
    response_long = pd.concat([component_response_all, gm_response_all], ignore_index=True)
    response_long = _attach_record_metadata(response_long, selected_lookup)
    response_long.to_csv(dirs["response"] / "response_long_format.csv", index=False)

    crossings = _compute_crossings(response_long, threshold=THETA_THRESHOLD)
    classic_bias = _compute_classic_limit_bias(response_long)
    tcmin_excess = _compute_tcmin_excess_ratio(crossings)
    crossings.to_csv(dirs["response"] / "crossings_by_record.csv", index=False)
    classic_bias.to_csv(dirs["response"] / "classic_limit_bias_by_record.csv", index=False)
    tcmin_excess.to_csv(dirs["response"] / "tcmin_excess_ratio_by_record.csv", index=False)

    computational_health = pd.DataFrame(health_rows)
    computational_health.to_csv(dirs["quality"] / "computational_health_by_record.csv", index=False)

    figure_paths = _generate_main_figures(
        dirs["figures_main"],
        selected_records,
        response_long,
        classic_bias,
        tcmin_excess,
        computational_health,
    )

    elapsed_total = time.perf_counter() - start
    summary = _build_run_summary(
        output_dir,
        selected_records,
        response_long,
        classic_bias,
        tcmin_excess,
        computational_health,
        elapsed_total,
        figure_paths,
    )
    _write_json(output_dir / "run_summary.json", summary)
    _write_report(
        output_dir / "report.md",
        selected_records,
        candidates,
        response_long,
        classic_bias,
        tcmin_excess,
        computational_health,
        summary,
    )
    _write_readme(output_dir / "README.md", output_dir, summary)
    _write_manifest(output_dir / "manifest.csv", figure_paths, selected_records, response_long)

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(selected_records),
        input_paths=[master_index_path, h5_index_path, h5_blocking_path, review_exclusions_path],
    )
    print(f"Done. Hito 32 outputs written to: {output_dir}")


def _project_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _make_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "selection": output_dir / "selection",
        "quality": output_dir / "quality",
        "filter_grid": output_dir / "filter_grid",
        "response": output_dir / "response",
        "figures_main": output_dir / "figures_main",
        "figures_by_record": output_dir / "figures_by_record",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _validate_analysis_args(args: argparse.Namespace, periods: np.ndarray, r_factors: np.ndarray) -> None:
    if int(args.min_records) < 1 or int(args.max_records) < int(args.min_records):
        raise ValueError("Expected 1 <= min_records <= max_records.")
    if int(args.max_records) > 20:
        raise ValueError("Hito 32 is limited to 20 records.")
    if not np.all(np.isfinite(periods)) or np.any(periods <= 0.0):
        raise ValueError("All periods must be positive and finite.")
    if not set(np.round(r_factors, 8)).issubset({1.0, 2.0, 4.0}):
        raise ValueError("This runner only supports R=1, R=2 and R=4.")
    if float(args.damping) < 0.0 or float(args.damping) >= 1.0:
        raise ValueError("Damping must be a fraction in [0, 1).")
    if float(args.alpha) < 0.0 or float(args.alpha) >= 1.0:
        raise ValueError("Alpha must be a fraction in [0, 1).")


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, low_memory=False)


def _load_restricted_record_ids(paths: list[Path]) -> set[str]:
    record_ids: set[str] = set()
    for path in paths:
        frame = _read_optional_csv(path)
        if frame.empty or "RecordID" not in frame:
            continue
        record_ids.update(frame["RecordID"].dropna().astype(str).str.strip())
    return {record_id for record_id in record_ids if record_id}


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
        "Rjb_km_",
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
    for column in numeric_columns:
        if column in records:
            records[column] = pd.to_numeric(records[column], errors="coerce")

    records["f_lc_H"] = records[["f_lc_E_h5", "f_lc_N_h5"]].max(axis=1)
    records["f_hc_H"] = records[["f_hc_E_h5", "f_hc_N_h5"]].min(axis=1)
    records["PGA_Hmax"] = records[["PGA_g_E", "PGA_g_N"]].max(axis=1)
    records["PGV_Hmax"] = records[["PGV_cms_E", "PGV_cms_N"]].max(axis=1)
    records["sampling_rate_hz"] = records["Samp_Rate_Hz_"]
    dt_positive = records["dt_h5"].where(records["dt_h5"] > 0.0)
    records["sampling_rate_hz"] = records["sampling_rate_hz"].fillna(1.0 / dt_positive)
    records["T_C_H"] = 1.0 / records["f_lc_H"]
    records["T_usable_classic_H"] = 0.8 / records["f_lc_H"]
    records["metadata_completeness_count"] = _metadata_completeness(records)

    required_metadata = ["RecordID", "EventID", "StationID", "Mw", "TectonicType"]
    metadata_ok = pd.Series(True, index=records.index)
    for column in required_metadata:
        metadata_ok &= records[column].notna()

    optional_distance_ok = records[["Repi_km_", "Rhyp_km_", "Rrup_km_"]].notna().any(axis=1)
    processed_ok = records["available_processed_components"].map(_has_horizontal_acc_components)
    raw_ok = records["available_unprocessed_components"].map(_has_horizontal_acc_components)
    h5_flags_ok = records["h5_error"].map(_is_blank) & records["h5_warnings"].map(_is_blank)
    tectonic_ok = records["TectonicType"].isin(["Interface", "Inslab"])

    hard_mask = (
        (records["Mw"] >= float(min_mw))
        & tectonic_ok
        & records["has_h5"].map(_truthy)
        & metadata_ok
        & optional_distance_ok
        & records["h5_path"].notna()
        & records["f_lc_E_h5"].notna()
        & records["f_lc_N_h5"].notna()
        & (records["f_lc_H"] <= float(max_flc_h))
        & records["PGA_g_E"].notna()
        & records["PGA_g_N"].notna()
        & (records["sampling_rate_hz"] >= float(min_sampling_rate_hz))
        & processed_ok
        & raw_ok
        & h5_flags_ok
        & ~records["RecordID"].astype(str).isin(restricted_ids)
    )
    columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "StationVs30_m_s",
        "Repi_km_",
        "Rhyp_km_",
        "Rjb_km_",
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
        "metadata_completeness_count",
    ]
    candidates = records.loc[hard_mask, columns].copy()
    candidates = candidates.sort_values(
        by=["PGA_Hmax", "Mw", "f_lc_H", "PGV_Hmax", "metadata_completeness_count"],
        ascending=[False, False, True, False, False],
    ).reset_index(drop=True)
    candidates.insert(0, "rank_initial", np.arange(1, len(candidates) + 1))
    candidates["selection_notes"] = (
        f"Mw>={min_mw:g}; Interface/Inslab; E/N processed/raw; "
        f"f_lc_H<={max_flc_h:g} Hz; restricted RecordID excluded; H5 flags blank."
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
    availability_columns = ["h5_path", "available_processed_components", "available_unprocessed_components", "warnings", "error"]
    subset = h5_index[[column for column in availability_columns if column in h5_index]].copy()
    subset = subset.rename(columns={"warnings": "h5_warnings", "error": "h5_error"})
    merged = records.merge(subset, on="h5_path", how="left", suffixes=("", "_from_h5_index"))
    for column in ["available_processed_components", "available_unprocessed_components", "h5_warnings", "h5_error"]:
        if column not in merged:
            merged[column] = ""
        merged[column] = merged[column].fillna("")
    return merged


def _metadata_completeness(records: pd.DataFrame) -> pd.Series:
    columns = ["RecordID", "EventID", "StationID", "Mw", "TectonicType", "Repi_km_", "Rhyp_km_", "Rrup_km_", "StationVs30_m_s"]
    available_columns = [column for column in columns if column in records]
    if not available_columns:
        return pd.Series(0, index=records.index)
    return records[available_columns].notna().sum(axis=1)


def _audit_candidates(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], dict[str, Any]]:
    quality_frames: list[pd.DataFrame] = []
    signal_cache: dict[str, dict[str, dict[str, Any]]] = {}
    integrated_cache: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    enriched = candidates.copy()
    status_by_record: dict[str, str] = {}
    d5_by_record: dict[str, float] = {}
    reject_reason_by_record: dict[str, str] = {}

    for _, record in candidates.iterrows():
        record_id = str(record["RecordID"])
        try:
            signals = _load_record_signals(record.to_dict())
            quality, integrated = _compute_quality_metrics(record.to_dict(), signals)
            status = str(quality["overall_quality_status"].iloc[0])
            reason = str(quality["quality_reject_reason"].iloc[0])
            d5 = float(quality["d5_95_s"].max())
            signal_cache[record_id] = signals
            integrated_cache[record_id] = integrated
            quality_frames.append(quality)
        except Exception as exc:  # noqa: BLE001 - quality audit should continue to replacement candidates.
            status = "REJECT"
            reason = f"load_or_quality_error={exc}"
            d5 = math.nan
            quality_frames.append(_quality_error_frame(record.to_dict(), reason))
        status_by_record[record_id] = status
        reject_reason_by_record[record_id] = reason
        d5_by_record[record_id] = d5

    enriched["quality_status"] = enriched["RecordID"].astype(str).map(status_by_record)
    enriched["quality_reject_reason"] = enriched["RecordID"].astype(str).map(reject_reason_by_record)
    enriched["d5_95_s"] = enriched["RecordID"].astype(str).map(d5_by_record)
    enriched = enriched.sort_values(
        by=["PGA_Hmax", "Mw", "f_lc_H", "PGV_Hmax", "d5_95_s", "metadata_completeness_count"],
        ascending=[False, False, True, False, False, False],
    ).reset_index(drop=True)
    enriched.insert(1, "rank_final", np.arange(1, len(enriched) + 1))
    return enriched, pd.concat(quality_frames, ignore_index=True), signal_cache, integrated_cache


def _choose_selected_records(candidates: pd.DataFrame, *, min_records: int, max_records: int) -> pd.DataFrame:
    accepted = candidates[candidates["quality_status"] == "ACCEPT"].copy()
    selected = _prefer_unique_stations(accepted, max_records=max_records)
    if len(selected) < min_records:
        warnings = candidates[candidates["quality_status"] == "WARNING"].copy()
        selected = pd.concat([selected, _prefer_unique_stations(warnings, max_records=max_records - len(selected))], ignore_index=True)
    selected = selected.head(max_records).copy().reset_index(drop=True)
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    return selected


def _prefer_unique_stations(frame: pd.DataFrame, *, max_records: int) -> pd.DataFrame:
    if frame.empty or max_records <= 0:
        return frame.head(0).copy()
    selected_rows: list[pd.Series] = []
    used_stations: set[str] = set()
    deferred: list[pd.Series] = []
    for _, row in frame.iterrows():
        station = str(row.get("StationID", ""))
        if station not in used_stations:
            selected_rows.append(row)
            used_stations.add(station)
        else:
            deferred.append(row)
        if len(selected_rows) >= max_records:
            break
    if len(selected_rows) < max_records:
        selected_rows.extend(deferred[: max_records - len(selected_rows)])
    return pd.DataFrame(selected_rows).reset_index(drop=True)


def _load_record_signals(record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    h5_path = Path(str(record["h5_path"]))
    dt_seconds = _finite_float(record.get("dt_h5"))
    if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
        sampling_rate = _finite_float(record.get("sampling_rate_hz"))
        if not np.isfinite(sampling_rate) or sampling_rate <= 0.0:
            raise ValueError("record has no finite dt_h5 or sampling_rate_hz")
        dt_seconds = 1.0 / sampling_rate

    signals: dict[str, dict[str, Any]] = {}
    for component in COMPONENTS:
        raw_time, raw_acc = read_h5_signal(h5_path, "Unprocessed_data", f"{component}_acc")
        _, processed_acc = read_h5_signal(h5_path, "Processed_data", f"{component}_acc")
        processed = np.asarray(processed_acc, dtype=float)
        time_values = np.arange(processed.size, dtype=float) * dt_seconds
        raw_time_values = np.asarray(raw_time, dtype=float)
        raw_gap_count, raw_max_step_error = _time_gap_metrics(raw_time_values)
        signals[component] = {
            "component": component,
            "time": time_values,
            "acc": processed,
            "dt": dt_seconds,
            "raw_acc_n_samples": int(np.asarray(raw_acc).size),
            "processed_acc_n_samples": int(processed.size),
            "raw_time_gap_count": raw_gap_count,
            "raw_time_max_step_error": raw_max_step_error,
        }
    return signals


def _time_gap_metrics(time_values: np.ndarray) -> tuple[int, float]:
    if time_values.size < 3 or not np.all(np.isfinite(time_values)):
        return 0, math.nan
    diffs = np.diff(time_values.astype(float))
    positive = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if positive.size == 0:
        return 0, math.nan
    median_step = float(np.median(positive))
    max_step_error = float(np.max(np.abs(positive - median_step)))
    tolerance = max(1.0e-9, 1.0e-6 * abs(median_step))
    return int(np.sum(np.abs(positive - median_step) > tolerance)), max_step_error


def _compute_quality_metrics(
    record: dict[str, Any],
    signals: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    integrated = _integrate_signals(signals)
    for component, signal in signals.items():
        time_values = np.asarray(signal["time"], dtype=float)
        acc_values = np.asarray(signal["acc"], dtype=float)
        velocity_values = integrated[component]["vel"]
        displacement_values = integrated[component]["dis"]
        pga_cm_s2 = _safe_absmax(acc_values)
        pgv_cm_s = _safe_absmax(velocity_values)
        pgd_cm = _safe_absmax(displacement_values)
        displacement_final = float(displacement_values[-1]) if displacement_values.size else math.nan
        velocity_final = float(velocity_values[-1]) if velocity_values.size else math.nan
        drift_ratio = abs(displacement_final) / pgd_cm if pgd_cm > 0.0 else math.nan
        significant_duration = _safe_significant_duration(time_values, acc_values)
        repeated_peak_count = _count_repeated_peak_values(acc_values, pga_cm_s2)
        plateau_count = _count_peak_plateau_samples(acc_values, pga_cm_s2)
        diff_acc = np.diff(acc_values) if acc_values.size > 1 else np.array([], dtype=float)
        max_step = _safe_absmax(diff_acc)
        median_abs_step = _safe_median_abs(diff_acc)
        spike_score = max_step / median_abs_step if median_abs_step > 0.0 else math.nan
        spike_flag = bool(np.isfinite(spike_score) and spike_score > 50.0 and max_step > 0.5 * pga_cm_s2)
        clipping_flag = bool(repeated_peak_count >= 5 or plateau_count >= 3)
        rows.append(
            {
                "RecordID": record["RecordID"],
                "EventID": record.get("EventID"),
                "StationID": record.get("StationID"),
                "Component": component,
                "n_samples": int(acc_values.size),
                "dt_s": float(signal["dt"]),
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
                "nonfinite_count": int(np.sum(~np.isfinite(acc_values))),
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
        )
    metrics = pd.DataFrame(rows)
    pga_values = metrics.set_index("Component")["pga_g"].to_dict()
    flc_values = {component: _finite_float(record.get(f"f_lc_{component}_h5")) for component in COMPONENTS}
    metrics["pga_E_N_consistency_ratio"] = _max_min_ratio(list(pga_values.values()))
    metrics["flc_E_N_consistency_ratio"] = _max_min_ratio(list(flc_values.values()))
    overall_status, reject_reason = _overall_quality_status(metrics)
    metrics["overall_quality_status"] = overall_status
    metrics["quality_reject_reason"] = reject_reason
    return metrics, integrated


def _integrate_signals(signals: dict[str, dict[str, Any]]) -> dict[str, dict[str, np.ndarray]]:
    integrated: dict[str, dict[str, np.ndarray]] = {}
    for component, signal in signals.items():
        acc_values = np.asarray(signal["acc"], dtype=float)
        dt_seconds = float(signal["dt"])
        velocity_values = _cumulative_trapezoid(acc_values, dt_seconds)
        displacement_values = _cumulative_trapezoid(velocity_values, dt_seconds)
        integrated[component] = {
            "time": np.asarray(signal["time"], dtype=float),
            "acc": acc_values,
            "vel": velocity_values,
            "dis": displacement_values,
        }
    return integrated


def _quality_error_frame(record: dict[str, Any], reason: str) -> pd.DataFrame:
    rows = []
    for component in COMPONENTS:
        rows.append(
            {
                "RecordID": record.get("RecordID"),
                "EventID": record.get("EventID"),
                "StationID": record.get("StationID"),
                "Component": component,
                "overall_quality_status": "REJECT",
                "quality_reject_reason": reason,
            }
        )
    return pd.DataFrame(rows)


def _overall_quality_status(metrics: pd.DataFrame) -> tuple[str, str]:
    reasons: list[str] = []
    if metrics.empty:
        return "REJECT", "empty_quality_metrics"
    if (metrics["nonfinite_count"] > 0).any():
        reasons.append("nonfinite_acceleration")
    if (metrics["raw_time_gap_count"] > 0).any():
        reasons.append("raw_time_gaps")
    if (metrics["drift_status"] == "REJECT").any():
        reasons.append("residual_displacement_drift_gt_0p20")
    if metrics["spike_flag"].any():
        reasons.append("spike_flag")
    if metrics["possible_clipping_flag"].any():
        reasons.append("possible_clipping")
    if reasons:
        return "REJECT", ";".join(reasons)
    warnings = []
    if (metrics["drift_status"] == "WARNING").any():
        warnings.append("residual_displacement_drift_0p10_0p20")
    pga_ratio = float(metrics["pga_E_N_consistency_ratio"].iloc[0])
    flc_ratio = float(metrics["flc_E_N_consistency_ratio"].iloc[0])
    if np.isfinite(pga_ratio) and pga_ratio > 3.0:
        warnings.append("horizontal_pga_ratio_gt_3")
    if np.isfinite(flc_ratio) and flc_ratio > 2.0:
        warnings.append("horizontal_flc_ratio_gt_2")
    if warnings:
        return "WARNING", ";".join(warnings)
    return "ACCEPT", ""


def _build_filter_grid(*, dense_grid_size: int, tc_base: float, tc_min: float, pilot_flc: np.ndarray) -> pd.DataFrame:
    if dense_grid_size < 2:
        raise ValueError("dense_grid_size must be at least 2.")
    if tc_base <= tc_min or tc_min <= 0.0:
        raise ValueError("Expected tc_base > tc_min > 0.")
    rows_by_key: dict[float, dict[str, Any]] = {}
    for tc_value in np.linspace(float(tc_base), float(tc_min), int(dense_grid_size)):
        _merge_grid_row(rows_by_key, 1.0 / float(tc_value), is_dense=True, is_pilot=False)
    for flc_value in pilot_flc:
        if np.isfinite(flc_value) and float(flc_value) > 0.0:
            _merge_grid_row(rows_by_key, float(flc_value), is_dense=False, is_pilot=True)
    grid = pd.DataFrame(rows_by_key.values()).sort_values("T_C", ascending=False).reset_index(drop=True)
    grid.insert(0, "case_id", [f"case_{index + 1:03d}_flc_{_slug_float(float(row.f_lc))}_Hz" for index, row in grid.iterrows()])
    return grid[["case_id", "f_lc", "T_C", "is_pilot_point", "is_dense_grid_point"]]


def _merge_grid_row(rows_by_key: dict[float, dict[str, Any]], flc: float, *, is_dense: bool, is_pilot: bool) -> None:
    key = round(float(flc), 12)
    if key not in rows_by_key:
        rows_by_key[key] = {
            "f_lc": float(flc),
            "T_C": 1.0 / float(flc),
            "is_pilot_point": bool(is_pilot),
            "is_dense_grid_point": bool(is_dense),
        }
        return
    rows_by_key[key]["is_pilot_point"] = bool(rows_by_key[key]["is_pilot_point"] or is_pilot)
    rows_by_key[key]["is_dense_grid_point"] = bool(rows_by_key[key]["is_dense_grid_point"] or is_dense)


def _build_filtering_parameters(selected_records: pd.DataFrame, filter_grid: pd.DataFrame, filter_order: int) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, record in selected_records.iterrows():
        base_flc = _finite_float(record.get("f_lc_H"))
        base_fhc = _finite_float(record.get("f_hc_H"))
        for _, grid_row in filter_grid.iterrows():
            requested_flc = float(grid_row["f_lc"])
            additional_applied = requested_flc > base_flc + 1.0e-12
            rows.append(
                {
                    "RecordID": record["RecordID"],
                    "case_id": grid_row["case_id"],
                    "requested_f_lc": requested_flc,
                    "requested_T_C": float(grid_row["T_C"]),
                    "base_f_lc_H": base_flc,
                    "effective_f_lc": max(base_flc, requested_flc),
                    "effective_T_C": 1.0 / max(base_flc, requested_flc),
                    "f_hc_base_H": base_fhc,
                    "filter_order": int(filter_order),
                    "filter_family": "Butterworth high-pass acausal",
                    "implementation": (
                        "no_additional_filter_benchmark_or_requested_f_lc_not_above_base"
                        if not additional_applied
                        else "frequency_domain_rfft_gain_zero_phase_practical_pilot"
                    ),
                    "additional_highpass_applied": bool(additional_applied),
                    "additional_lowpass_applied": False,
                    "notes": (
                        "Benchmark is relative to processed H5; no removed long-period content is reconstructed."
                        if not additional_applied
                        else "Additional order-4 high-pass applied equally to E and N; no baseline re-estimation."
                    ),
                }
            )
    return pd.DataFrame(rows)


def _build_degraded_signals(
    signals: dict[str, dict[str, Any]],
    filter_grid: pd.DataFrame,
    record: dict[str, Any],
    filter_order: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    degraded: dict[str, dict[str, dict[str, Any]]] = {}
    base_flc = _finite_float(record.get("f_lc_H"))
    for component, signal in signals.items():
        component_cases: dict[str, dict[str, Any]] = {}
        acc = np.asarray(signal["acc"], dtype=float)
        time_values = np.asarray(signal["time"], dtype=float)
        dt_seconds = float(signal["dt"])
        for _, grid_row in filter_grid.iterrows():
            requested_flc = float(grid_row["f_lc"])
            if requested_flc <= base_flc + 1.0e-12:
                filtered = acc.copy()
                additional_applied = False
            else:
                filtered = _apply_acausal_highpass(acc, dt_seconds, requested_flc, filter_order)
                additional_applied = True
            component_cases[str(grid_row["case_id"])] = {
                "time": time_values,
                "acc": filtered,
                "dt": dt_seconds,
                "f_lc": requested_flc,
                "T_C": float(grid_row["T_C"]),
                "effective_f_lc": max(base_flc, requested_flc),
                "additional_highpass_applied": additional_applied,
                "is_pilot_point": bool(grid_row["is_pilot_point"]),
                "is_dense_grid_point": bool(grid_row["is_dense_grid_point"]),
            }
        degraded[component] = component_cases
    return degraded


def _process_record_worker(
    record: dict[str, Any],
    filter_grid: pd.DataFrame,
    worker_config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    return _process_record_serial(record, filter_grid, worker_config, cached_signals=None, cached_integrated=None)


def _process_record_serial(
    record: dict[str, Any],
    filter_grid: pd.DataFrame,
    worker_config: dict[str, Any],
    *,
    cached_signals: dict[str, dict[str, Any]] | None,
    cached_integrated: dict[str, dict[str, np.ndarray]] | None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    record_start = time.perf_counter()
    signals = cached_signals or _load_record_signals(record)
    integrated = cached_integrated or _integrate_signals(signals)
    degraded_signals = _build_degraded_signals(signals, filter_grid, record, int(worker_config["filter_order"]))
    component_response = _compute_record_component_response(
        record,
        degraded_signals,
        filter_grid,
        periods=np.asarray(worker_config["periods"], dtype=float),
        r_factors=np.asarray(worker_config["r_factors"], dtype=float),
        damping=float(worker_config["damping"]),
        alpha=float(worker_config["alpha"]),
        newton_tolerance=float(worker_config["newton_tolerance"]),
        newton_max_iterations=int(worker_config["newton_max_iterations"]),
    )
    gm_response = _compute_horizontal_gm(component_response)
    elapsed = time.perf_counter() - record_start
    health = _record_health_row(record, component_response, gm_response, elapsed)
    figure_path = Path(worker_config["figures_by_record_dir"]) / f"{_safe_filename(record['RecordID'])}_summary_panel.png"
    _plot_record_summary_panel(figure_path, record, integrated, degraded_signals, gm_response, health)
    return component_response, gm_response, health


def _apply_acausal_highpass(signal_values: np.ndarray, dt_seconds: float, flc_hz: float, filter_order: int) -> np.ndarray:
    values = np.asarray(signal_values, dtype=float)
    freq = np.fft.rfftfreq(values.size, d=float(dt_seconds))
    spectrum = np.fft.rfft(values)
    gain = butterworth_highpass_gain(freq, float(flc_hz), int(filter_order))
    return np.fft.irfft(spectrum * gain, n=values.size).real


def _compute_record_component_response(
    record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    filter_grid: pd.DataFrame,
    *,
    periods: np.ndarray,
    r_factors: np.ndarray,
    damping: float,
    alpha: float,
    newton_tolerance: float,
    newton_max_iterations: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    benchmark_case_id = str(filter_grid.iloc[0]["case_id"])
    elastic_benchmark: dict[tuple[str, float], tuple[float, Any]] = {}
    nonlinear_benchmark: dict[tuple[str, float, float], Any] = {}
    strength_lookup: dict[tuple[str, float, float], Any] = {}

    for component in COMPONENTS:
        benchmark_signal = degraded_signals[component][benchmark_case_id]
        for period in periods:
            elastic_history = compute_response_history_single_period(
                benchmark_signal["time"],
                benchmark_signal["acc"],
                float(period),
                damping=damping,
            )
            elastic_umax = float(elastic_history.max_relative_displacement)
            elastic_benchmark[(component, float(period))] = (elastic_umax, elastic_history)
            for r_value in r_factors:
                if float(r_value) <= 1.0:
                    continue
                strength_lookup[(component, float(period), float(r_value))] = strength_from_elastic_benchmark(
                    elastic_u_max=elastic_umax,
                    period=float(period),
                    reduction_factor=float(r_value),
                    mass=1.0,
                )

    for component in COMPONENTS:
        for period in periods:
            period_value = float(period)
            elastic_umax_benchmark = elastic_benchmark[(component, period_value)][0]
            for _, grid_row in filter_grid.iterrows():
                case_id = str(grid_row["case_id"])
                signal = degraded_signals[component][case_id]
                elastic_history = compute_response_history_single_period(
                    signal["time"],
                    signal["acc"],
                    period_value,
                    damping=damping,
                )
                rows.append(
                    _component_response_row(
                        record,
                        component=component,
                        period=period_value,
                        r_value=1.0,
                        model="Elastic",
                        damping=damping,
                        alpha=math.nan,
                        signal=signal,
                        grid_row=grid_row,
                        u_max=float(elastic_history.max_relative_displacement),
                        u_max_benchmark=elastic_umax_benchmark,
                        k0=(2.0 * math.pi / period_value) ** 2,
                        fy=math.nan,
                        dy=math.nan,
                        mu_max=math.nan,
                        mu_max_benchmark=math.nan,
                        converged=True,
                        iterations_max=0,
                        solver_warning="",
                    )
                )
            for r_value in r_factors:
                if float(r_value) <= 1.0:
                    continue
                strength = strength_lookup[(component, period_value, float(r_value))]
                benchmark_signal = degraded_signals[component][benchmark_case_id]
                benchmark_result = solve_bilinear_sdof_newmark(
                    benchmark_signal["acc"],
                    float(benchmark_signal["dt"]),
                    period=period_value,
                    xi=damping,
                    alpha=alpha,
                    fy=strength.fy,
                    dy=strength.dy,
                    mass=1.0,
                    newton_tolerance=newton_tolerance,
                    newton_max_iterations=newton_max_iterations,
                )
                nonlinear_benchmark[(component, period_value, float(r_value))] = benchmark_result
                for _, grid_row in filter_grid.iterrows():
                    case_id = str(grid_row["case_id"])
                    signal = degraded_signals[component][case_id]
                    if case_id == benchmark_case_id:
                        result = benchmark_result
                    else:
                        result = solve_bilinear_sdof_newmark(
                            signal["acc"],
                            float(signal["dt"]),
                            period=period_value,
                            xi=damping,
                            alpha=alpha,
                            fy=strength.fy,
                            dy=strength.dy,
                            mass=1.0,
                            newton_tolerance=newton_tolerance,
                            newton_max_iterations=newton_max_iterations,
                        )
                    rows.append(
                        _component_response_row(
                            record,
                            component=component,
                            period=period_value,
                            r_value=float(r_value),
                            model="EH_bilinear",
                            damping=damping,
                            alpha=alpha,
                            signal=signal,
                            grid_row=grid_row,
                            u_max=float(result.max_relative_displacement),
                            u_max_benchmark=float(benchmark_result.max_relative_displacement),
                            k0=float(strength.k0),
                            fy=float(strength.fy),
                            dy=float(strength.dy),
                            mu_max=float(result.mu_max),
                            mu_max_benchmark=float(benchmark_result.mu_max),
                            converged=bool(result.converged),
                            iterations_max=int(result.max_iterations),
                            solver_warning=str(result.warning or ""),
                        )
                    )
    return pd.DataFrame(rows).sort_values(["RecordID", "Metric", "Component", "R", "T", "f_lc"]).reset_index(drop=True)


def _component_response_row(
    record: dict[str, Any],
    *,
    component: str,
    period: float,
    r_value: float,
    model: str,
    damping: float,
    alpha: float,
    signal: dict[str, Any],
    grid_row: pd.Series,
    u_max: float,
    u_max_benchmark: float,
    k0: float,
    fy: float,
    dy: float,
    mu_max: float,
    mu_max_benchmark: float,
    converged: bool,
    iterations_max: int,
    solver_warning: str,
) -> dict[str, Any]:
    theta = u_max / u_max_benchmark if u_max_benchmark > 0.0 else math.nan
    delta = 1.0 - theta if np.isfinite(theta) else math.nan
    return {
        "RecordID": record["RecordID"],
        "Metric": "Component",
        "Component": component,
        "T": period,
        "R": _clean_r_value(r_value),
        "model": model,
        "damping": damping,
        "alpha": alpha,
        "case_id": grid_row["case_id"],
        "f_lc": float(grid_row["f_lc"]),
        "T_C": float(grid_row["T_C"]),
        "effective_f_lc": float(signal["effective_f_lc"]),
        "eta": float(grid_row["f_lc"]) * period,
        "eta_effective": float(signal["effective_f_lc"]) * period,
        "u_max": u_max,
        "u_max_benchmark": u_max_benchmark,
        "theta_R": theta,
        "Delta_R": delta,
        "k0": k0,
        "Fy": fy,
        "dy": dy,
        "mu_max": mu_max,
        "mu_max_benchmark": mu_max_benchmark,
        "mu_ge_8_flag": bool(np.isfinite(mu_max) and mu_max >= 8.0),
        "converged": converged,
        "iterations_max": iterations_max,
        "solver_warning": solver_warning,
        "additional_highpass_applied": bool(signal["additional_highpass_applied"]),
        "is_pilot_point": bool(grid_row["is_pilot_point"]),
        "is_dense_grid_point": bool(grid_row["is_dense_grid_point"]),
    }


def _compute_horizontal_gm(component_response: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["RecordID", "T", "R", "model", "damping", "alpha", "case_id", "f_lc", "T_C", "effective_f_lc"]
    for keys, group in component_response.groupby(group_columns, dropna=False, sort=True):
        values = group.set_index("Component")
        if not {"E", "N"}.issubset(values.index):
            continue
        key = dict(zip(group_columns, keys, strict=True))
        u_e = float(values.loc["E", "u_max"])
        u_n = float(values.loc["N", "u_max"])
        bench_e = float(values.loc["E", "u_max_benchmark"])
        bench_n = float(values.loc["N", "u_max_benchmark"])
        u_gm = math.sqrt(u_e * u_n) if u_e >= 0.0 and u_n >= 0.0 else math.nan
        bench_gm = math.sqrt(bench_e * bench_n) if bench_e > 0.0 and bench_n > 0.0 else math.nan
        theta = u_gm / bench_gm if bench_gm > 0.0 else math.nan
        mu_max = max(_finite_float(values.loc["E", "mu_max"]), _finite_float(values.loc["N", "mu_max"]))
        mu_benchmark = max(_finite_float(values.loc["E", "mu_max_benchmark"]), _finite_float(values.loc["N", "mu_max_benchmark"]))
        warning_count = int(values["solver_warning"].fillna("").astype(str).str.len().gt(0).sum())
        converged = bool(values["converged"].fillna(True).all())
        rows.append(
            {
                "RecordID": key["RecordID"],
                "Metric": "GM",
                "Component": "GM",
                "T": float(key["T"]),
                "R": _clean_r_value(key["R"]),
                "model": key["model"],
                "damping": float(key["damping"]),
                "alpha": float(key["alpha"]) if pd.notna(key["alpha"]) else math.nan,
                "case_id": key["case_id"],
                "f_lc": float(key["f_lc"]),
                "T_C": float(key["T_C"]),
                "effective_f_lc": float(key["effective_f_lc"]),
                "eta": float(key["f_lc"]) * float(key["T"]),
                "eta_effective": float(key["effective_f_lc"]) * float(key["T"]),
                "u_max": u_gm,
                "u_max_benchmark": bench_gm,
                "theta_R": theta,
                "Delta_R": 1.0 - theta if np.isfinite(theta) else math.nan,
                "k0": math.nan,
                "Fy": math.nan,
                "dy": math.nan,
                "mu_max": mu_max,
                "mu_max_benchmark": mu_benchmark,
                "mu_ge_8_flag": bool(np.isfinite(mu_max) and mu_max >= 8.0),
                "converged": converged,
                "iterations_max": int(values["iterations_max"].max()),
                "solver_warning": f"{warning_count} component warnings" if warning_count else "",
                "additional_highpass_applied": bool(values["additional_highpass_applied"].any()),
                "is_pilot_point": bool(values["is_pilot_point"].any()),
                "is_dense_grid_point": bool(values["is_dense_grid_point"].any()),
                "u_max_E": u_e,
                "u_max_N": u_n,
                "theta_R_E": float(values.loc["E", "theta_R"]),
                "theta_R_N": float(values.loc["N", "theta_R"]),
                "mu_max_E": _finite_float(values.loc["E", "mu_max"]),
                "mu_max_N": _finite_float(values.loc["N", "mu_max"]),
            }
        )
    return pd.DataFrame(rows).sort_values(["RecordID", "Metric", "R", "T", "f_lc"]).reset_index(drop=True)


def _attach_record_metadata(response: pd.DataFrame, selected_lookup: dict[str, dict[str, Any]]) -> pd.DataFrame:
    metadata_columns = ["EventID", "StationID", "Mw", "TectonicType", "PGA_Hmax", "PGV_Hmax", "f_lc_H", "T_C_H", "Rrup_km_", "Rhyp_km_", "Repi_km_", "StationVs30_m_s"]
    response = response.copy()
    for column in metadata_columns:
        response[column] = response["RecordID"].astype(str).map(lambda record_id, col=column: selected_lookup.get(record_id, {}).get(col, math.nan))
    return response


def _compute_crossings(response_long: pd.DataFrame, *, threshold: float) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["RecordID", "Metric", "Component", "T", "R", "model"]
    for keys, group in response_long.groupby(group_columns, dropna=False, sort=True):
        row = _crossing_row(dict(zip(group_columns, keys, strict=True)), group, threshold=threshold)
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["Metric", "Component", "R", "T", "RecordID"]).reset_index(drop=True)


def _crossing_row(keys: dict[str, Any], group: pd.DataFrame, *, threshold: float) -> dict[str, Any]:
    ordered = group.sort_values("f_lc").reset_index(drop=True)
    theta = pd.to_numeric(ordered["theta_R"], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(theta)
    below = finite & (theta < float(threshold))
    min_theta = float(np.nanmin(theta)) if np.any(finite) else math.nan
    base = {
        **keys,
        "status": "NEVER_BELOW_0.9",
        "min_theta_R": min_theta,
        "max_Delta_R": 1.0 - min_theta if np.isfinite(min_theta) else math.nan,
        "first_f_lc_below_0_9": math.nan,
        "first_T_C_below_0_9": math.nan,
        "f_lc_lower_bracket": math.nan,
        "f_lc_upper_bracket": math.nan,
        "T_C_lower_bracket": math.nan,
        "T_C_upper_bracket": math.nan,
        "f_lc_cross_interp": math.nan,
        "T_C_cross_interp": math.nan,
        "T_C_MIN_rel": math.nan,
        "interpolation_domain": "log(T_C)",
        "max_mu_benchmark": _safe_nanmax(ordered["mu_max_benchmark"]),
        "max_mu_over_grid": _safe_nanmax(ordered["mu_max"]),
        "mu_ge_8_count": int(ordered["mu_ge_8_flag"].fillna(False).sum()),
        "solver_warning_count": _solver_warning_count(ordered),
        "nonconvergence_count": int((~ordered["converged"].fillna(True)).sum()),
    }
    if not np.any(finite):
        base["status"] = "NO_FINITE_THETA"
        return base
    if np.all(below[finite]):
        first_index = int(np.flatnonzero(below)[0])
        base["status"] = "ALWAYS_BELOW_0.9"
        base["first_f_lc_below_0_9"] = float(ordered.loc[first_index, "f_lc"])
        base["first_T_C_below_0_9"] = float(ordered.loc[first_index, "T_C"])
        return base
    if not np.any(below):
        return base
    first_index = int(np.flatnonzero(below)[0])
    base["status"] = "CROSSES_0.9"
    base["first_f_lc_below_0_9"] = float(ordered.loc[first_index, "f_lc"])
    base["first_T_C_below_0_9"] = float(ordered.loc[first_index, "T_C"])
    if first_index == 0:
        return base
    previous = ordered.loc[first_index - 1]
    current = ordered.loc[first_index]
    prev_theta = float(previous["theta_R"])
    curr_theta = float(current["theta_R"])
    prev_tc = float(previous["T_C"])
    curr_tc = float(current["T_C"])
    prev_flc = float(previous["f_lc"])
    curr_flc = float(current["f_lc"])
    base["f_lc_lower_bracket"] = min(prev_flc, curr_flc)
    base["f_lc_upper_bracket"] = max(prev_flc, curr_flc)
    base["T_C_lower_bracket"] = min(prev_tc, curr_tc)
    base["T_C_upper_bracket"] = max(prev_tc, curr_tc)
    if np.isfinite(prev_theta) and np.isfinite(curr_theta) and not np.isclose(curr_theta, prev_theta):
        log_prev_tc = math.log(prev_tc)
        log_curr_tc = math.log(curr_tc)
        log_cross_tc = log_prev_tc + (threshold - prev_theta) * (log_curr_tc - log_prev_tc) / (curr_theta - prev_theta)
        tc_cross = math.exp(log_cross_tc)
        base["T_C_cross_interp"] = tc_cross
        base["f_lc_cross_interp"] = 1.0 / tc_cross
        base["T_C_MIN_rel"] = tc_cross
    return base


def _compute_classic_limit_bias(response_long: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["RecordID", "Metric", "Component", "T", "R", "model"]
    for keys, group in response_long.groupby(group_columns, dropna=False, sort=True):
        key = dict(zip(group_columns, keys, strict=True))
        period = float(key["T"])
        tc_classic = period / CLASSIC_ETA
        flc_classic = CLASSIC_ETA / period
        theta_classic, status = _interpolate_theta_at_tc(group, tc_classic)
        rows.append(
            {
                **key,
                "T_C_classic": tc_classic,
                "f_lc_classic": flc_classic,
                "theta_R_classic": theta_classic,
                "Delta_R_classic": 1.0 - theta_classic if np.isfinite(theta_classic) else math.nan,
                "interpolation_status": status,
            }
        )
    return pd.DataFrame(rows).sort_values(["Metric", "Component", "R", "T", "RecordID"]).reset_index(drop=True)


def _interpolate_theta_at_tc(group: pd.DataFrame, tc_target: float) -> tuple[float, str]:
    data = group[["T_C", "theta_R"]].dropna().copy()
    data = data[np.isfinite(data["T_C"]) & np.isfinite(data["theta_R"]) & (data["T_C"] > 0.0)]
    if data.empty:
        return math.nan, "NO_FINITE_THETA"
    data = data.groupby("T_C", as_index=False)["theta_R"].mean().sort_values("T_C")
    tc_values = data["T_C"].to_numpy(dtype=float)
    theta_values = data["theta_R"].to_numpy(dtype=float)
    if tc_target < float(np.min(tc_values)) or tc_target > float(np.max(tc_values)):
        return math.nan, "OUTSIDE_GRID"
    log_tc = np.log(tc_values)
    theta = float(np.interp(math.log(tc_target), log_tc, theta_values))
    return theta, "INTERPOLATED"


def _compute_tcmin_excess_ratio(crossings: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in crossings.iterrows():
        period = float(row["T"])
        classic_tc = period / CLASSIC_ETA
        tc_min = _finite_float(row.get("T_C_MIN_rel"))
        lambda_c = tc_min / classic_tc if np.isfinite(tc_min) and classic_tc > 0.0 else math.nan
        rows.append(
            {
                "RecordID": row["RecordID"],
                "Metric": row["Metric"],
                "Component": row["Component"],
                "T": period,
                "R": row["R"],
                "model": row["model"],
                "status": row["status"],
                "T_C_MIN_rel": tc_min,
                "T_C_classic": classic_tc,
                "lambda_C": lambda_c,
                "classic_permissive_flag": bool(np.isfinite(lambda_c) and lambda_c > 1.0),
                "classic_conservative_flag": bool(np.isfinite(lambda_c) and lambda_c < 1.0),
                "max_mu_over_grid": row.get("max_mu_over_grid", math.nan),
                "mu_ge_8_count": row.get("mu_ge_8_count", 0),
                "solver_warning_count": row.get("solver_warning_count", 0),
                "nonconvergence_count": row.get("nonconvergence_count", 0),
            }
        )
    return pd.DataFrame(rows).sort_values(["Metric", "Component", "R", "T", "RecordID"]).reset_index(drop=True)


def _generate_main_figures(
    figures_dir: Path,
    selected_records: pd.DataFrame,
    response_long: pd.DataFrame,
    classic_bias: pd.DataFrame,
    tcmin_excess: pd.DataFrame,
    computational_health: pd.DataFrame,
) -> list[Path]:
    paths = [
        _plot_selected_records_overview(figures_dir / "01_selected_records_overview.png", selected_records),
        _plot_response_loss_vs_eta_by_t(figures_dir / "02_response_loss_vs_eta_GM_elastic_R2_R4.png", response_long),
        _plot_response_loss_vs_eta_by_pga(figures_dir / "03_response_loss_vs_eta_colored_by_Mw_or_PGA.png", response_long),
        _plot_classic_bias(figures_dir / "04_bias_at_classic_limit_GM.png", classic_bias, response_long),
        _plot_tcmin_excess(figures_dir / "05_TCmin_excess_ratio_GM.png", tcmin_excess, response_long),
        _plot_theta_vs_eta(figures_dir / "06_theta_vs_eta_by_period.png", response_long),
        _plot_ductility_vs_loss(figures_dir / "07_ductility_vs_response_loss.png", response_long),
        _plot_ductility_summary(figures_dir / "08_ductility_summary.png", response_long),
        _plot_computational_health(figures_dir / "09_computational_health.png", computational_health),
    ]
    return paths


def _plot_selected_records_overview(path: Path, selected_records: pd.DataFrame) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    distance_column = _best_distance_column(selected_records)
    scatter = axes[0, 0].scatter(
        selected_records[distance_column],
        selected_records["Mw"],
        c=selected_records["PGA_Hmax"],
        s=70,
        cmap="viridis",
        edgecolor="black",
        linewidth=0.35,
    )
    axes[0, 0].set_xlabel(distance_column)
    axes[0, 0].set_ylabel(r"$M_w$")
    axes[0, 0].set_title("Mw vs distancia")
    figure.colorbar(scatter, ax=axes[0, 0], label=r"$\mathrm{PGA}_{H,\max}$ [g]")
    axes[0, 1].hist(selected_records["PGA_Hmax"], bins=min(8, len(selected_records)), color="#4c78a8", edgecolor="white")
    axes[0, 1].set_xlabel(r"$\mathrm{PGA}_{H,\max}$ [g]")
    axes[0, 1].set_ylabel("Registros")
    axes[0, 1].set_title("Distribución de PGA")
    axes[1, 0].hist(selected_records["f_lc_H"], bins=min(8, len(selected_records)), color="#f58518", edgecolor="white")
    axes[1, 0].set_xlabel(r"$f_{\mathrm{lc},H}$ [Hz]")
    axes[1, 0].set_ylabel("Registros")
    axes[1, 0].set_title("Distribución de f_lc_H")
    event_counts = selected_records["EventID"].astype(str).value_counts().sort_values(ascending=True)
    axes[1, 1].barh(event_counts.index, event_counts.values, color="#54a24b")
    axes[1, 1].set_xlabel("Registros")
    axes[1, 1].set_title("Registros por EventID")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_response_loss_vs_eta_by_t(path: Path, response_long: pd.DataFrame) -> Path:
    data = _gm_data(response_long)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    periods = sorted(data["T"].dropna().unique())
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(periods), 1)))
    color_map = dict(zip(periods, colors, strict=False))
    for axis, r_value in zip(axes, [1, 2, 4], strict=True):
        subset = data[data["R"] == r_value]
        for period in periods:
            part = subset[subset["T"] == period]
            axis.scatter(part["eta"], part["Delta_R"], s=22, alpha=0.34, color=color_map[period], label=f"T={period:g}s")
        _add_eta_delta_guides(axis)
        axis.set_title(_r_title(r_value))
        axis.set_xlabel(r"$\eta = f_{\mathrm{lc}} \cdot T$")
    axes[0].set_ylabel(r"$\Delta_R = 1 - \theta_R$")
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(handles[: len(periods)], labels[: len(periods)], loc="lower center", ncol=len(periods))
    figure.tight_layout(rect=(0, 0.10, 1, 1))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_response_loss_vs_eta_by_pga(path: Path, response_long: pd.DataFrame) -> Path:
    data = _gm_data(response_long)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    vmin = float(data["PGA_Hmax"].min())
    vmax = float(data["PGA_Hmax"].max())
    last_scatter = None
    for axis, r_value in zip(axes, [1, 2, 4], strict=True):
        subset = data[data["R"] == r_value]
        last_scatter = axis.scatter(
            subset["eta"],
            subset["Delta_R"],
            c=subset["PGA_Hmax"],
            s=24,
            alpha=0.38,
            cmap="plasma",
            vmin=vmin,
            vmax=vmax,
            edgecolor="none",
        )
        _add_eta_delta_guides(axis)
        axis.set_title(_r_title(r_value))
        axis.set_xlabel(r"$\eta = f_{\mathrm{lc}} \cdot T$")
    axes[0].set_ylabel(r"$\Delta_R = 1 - \theta_R$")
    figure.subplots_adjust(left=0.07, right=0.88, bottom=0.14, top=0.90, wspace=0.22)
    if last_scatter is not None:
        _add_right_colorbar(figure, last_scatter, r"$\mathrm{PGA}_{H,\max}$ [g]")
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_classic_bias(path: Path, classic_bias: pd.DataFrame, response_long: pd.DataFrame) -> Path:
    data = classic_bias[(classic_bias["Metric"] == "GM") & (classic_bias["Component"] == "GM")].copy()
    metadata = response_long[["RecordID", "PGA_Hmax"]].drop_duplicates("RecordID")
    data = data.merge(metadata, on="RecordID", how="left")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for axis, r_value in zip(axes, [1, 2, 4], strict=True):
        subset = data[data["R"] == r_value]
        scatter = axis.scatter(subset["T"], subset["Delta_R_classic"], c=subset["PGA_Hmax"], cmap="viridis", s=45, alpha=0.8)
        axis.axhline(DELTA_THRESHOLD, color="crimson", linestyle="--", linewidth=1.1)
        axis.set_title(_r_title(r_value))
        axis.set_xlabel("T [s]")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\Delta_{R,\mathrm{classic}}$")
    figure.subplots_adjust(left=0.07, right=0.88, bottom=0.14, top=0.90, wspace=0.22)
    _add_right_colorbar(figure, scatter, r"$\mathrm{PGA}_{H,\max}$ [g]")
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_tcmin_excess(path: Path, tcmin_excess: pd.DataFrame, response_long: pd.DataFrame) -> Path:
    data = tcmin_excess[(tcmin_excess["Metric"] == "GM") & (tcmin_excess["Component"] == "GM")].copy()
    metadata = response_long[["RecordID", "PGA_Hmax"]].drop_duplicates("RecordID")
    data = data.merge(metadata, on="RecordID", how="left")
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for axis, r_value in zip(axes, [1, 2, 4], strict=True):
        subset = data[data["R"] == r_value]
        scatter = axis.scatter(subset["T"], subset["lambda_C"], c=subset["PGA_Hmax"], cmap="viridis", s=45, alpha=0.82)
        axis.axhline(1.0, color="black", linestyle="--", linewidth=1.1)
        axis.set_title(_r_title(r_value))
        axis.set_xlabel("T [s]")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\lambda_C$")
    figure.subplots_adjust(left=0.07, right=0.88, bottom=0.14, top=0.90, wspace=0.22)
    _add_right_colorbar(figure, scatter, r"$\mathrm{PGA}_{H,\max}$ [g]")
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_theta_vs_eta(path: Path, response_long: pd.DataFrame) -> Path:
    data = _gm_data(response_long)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    periods = sorted(data["T"].dropna().unique())
    colors = plt.cm.tab10(np.linspace(0, 1, max(len(periods), 1)))
    for axis, r_value in zip(axes, [1, 2, 4], strict=True):
        subset = data[data["R"] == r_value]
        for period, color in zip(periods, colors, strict=False):
            part = subset[subset["T"] == period]
            axis.scatter(part["eta"], part["theta_R"], s=18, alpha=0.30, color=color, label=f"T={period:g}s")
            median = part.groupby("eta", as_index=False)["theta_R"].median().sort_values("eta")
            axis.plot(median["eta"], median["theta_R"], color=color, linewidth=1.1)
        axis.axvline(CLASSIC_ETA, color="black", linestyle="--", linewidth=1.0)
        axis.axhline(THETA_THRESHOLD, color="crimson", linestyle="--", linewidth=1.0)
        axis.set_title(_r_title(r_value))
        axis.set_xlabel(r"$\eta = f_{\mathrm{lc}} \cdot T$")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\theta_R$")
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(handles[: len(periods)], labels[: len(periods)], loc="lower center", ncol=len(periods))
    figure.tight_layout(rect=(0, 0.10, 1, 1))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_ductility_vs_loss(path: Path, response_long: pd.DataFrame) -> Path:
    data = _gm_data(response_long)
    data = data[data["R"].isin([2, 4])].copy()
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    class_styles = [
        ("low_mu_low_loss", "μ<8 y ΔR<10%", "#b8b8b8", "o", 16, 0.22),
        ("low_mu_high_loss", "pérdida ≥10%", "#D55E00", "o", 24, 0.62),
        ("high_mu_low_loss", "μ≥8", "#0072B2", "D", 36, 0.82),
        ("high_mu_high_loss", "μ≥8 + pérdida ≥10%", "#CC79A7", "X", 58, 0.95),
    ]
    for axis, r_value in zip(axes, [2, 4], strict=True):
        subset = data[data["R"] == r_value].copy()
        subset["loss_high"] = subset["Delta_R"] >= DELTA_THRESHOLD
        subset["mu_high"] = subset["mu_max"] >= 8.0
        x_max = max(8.5, float(np.nanmax(subset["mu_max"])) * 1.05)
        y_min = min(-0.05, float(np.nanmin(subset["Delta_R"])) * 1.05)
        y_max = max(0.25, float(np.nanmax(subset["Delta_R"])) * 1.05)
        axis.axhspan(DELTA_THRESHOLD, y_max, color="#D55E00", alpha=0.055, zorder=0)
        axis.axvspan(8.0, x_max, color="#0072B2", alpha=0.070, zorder=0)
        for class_name, label, color, marker, size, alpha_value in class_styles:
            if class_name == "low_mu_low_loss":
                mask = (~subset["mu_high"]) & (~subset["loss_high"])
            elif class_name == "low_mu_high_loss":
                mask = (~subset["mu_high"]) & subset["loss_high"]
            elif class_name == "high_mu_low_loss":
                mask = subset["mu_high"] & (~subset["loss_high"])
            else:
                mask = subset["mu_high"] & subset["loss_high"]
            part = subset[mask]
            axis.scatter(
                part["mu_max"],
                part["Delta_R"],
                s=size,
                alpha=alpha_value,
                color=color,
                marker=marker,
                edgecolor="black" if class_name.startswith("high_mu") else "none",
                linewidth=0.35,
                label=label,
                zorder=2 if class_name == "low_mu_low_loss" else 3,
            )
        axis.axhline(DELTA_THRESHOLD, color="#D55E00", linestyle="--", linewidth=1.4)
        axis.axvline(1.0, color="#555555", linestyle=":", linewidth=1.0)
        axis.axvline(8.0, color="#0072B2", linestyle="--", linewidth=1.4)
        axis.text(0.02, 0.94, "pérdida relevante", color="#D55E00", transform=axis.transAxes, fontsize=8)
        axis.text(0.70, 0.05, "alta ductilidad", color="#0072B2", transform=axis.transAxes, fontsize=8)
        axis.set_title(_r_title(r_value))
        axis.set_xlabel(r"$\mu_{\max}$")
        axis.set_xlim(left=0.0, right=x_max)
        axis.set_ylim(bottom=y_min, top=y_max)
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\Delta_R$")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.19, top=0.90, wspace=0.16)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_ductility_summary(path: Path, response_long: pd.DataFrame) -> Path:
    data = _gm_data(response_long)
    data = data[data["R"].isin([2, 4])].copy()
    pivot = data.groupby(["RecordID", "T", "R"], as_index=False)["mu_max"].max()
    pivot["column"] = pivot.apply(lambda row: f"T={row['T']:g}, R={_clean_r_value(row['R'])}", axis=1)
    matrix = pivot.pivot(index="RecordID", columns="column", values="mu_max").sort_index()
    figure, axis = plt.subplots(figsize=(13, max(5, 0.32 * len(matrix))))
    image = axis.imshow(matrix.to_numpy(dtype=float), aspect="auto", cmap="magma", vmin=0)
    axis.set_xticks(np.arange(matrix.shape[1]))
    axis.set_xticklabels(matrix.columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(matrix.shape[0]))
    axis.set_yticklabels(matrix.index)
    axis.set_title("Ductilidad máxima GM por registro y T/R")
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix.iloc[row_index, col_index]
            if np.isfinite(value) and value >= 8.0:
                axis.text(col_index, row_index, "×", ha="center", va="center", color="cyan", fontsize=10, fontweight="bold")
    figure.subplots_adjust(left=0.16, right=0.88, bottom=0.24, top=0.90)
    _add_right_colorbar(figure, image, r"$\mu_{\max}$", y0=0.18, height=0.68)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_computational_health(path: Path, computational_health: pd.DataFrame) -> Path:
    data = computational_health.sort_values("record_compute_seconds", ascending=False)
    figure, axes = plt.subplots(2, 2, figsize=(13, 8))
    axes[0, 0].barh(data["RecordID"], data["record_compute_seconds"], color="#4c78a8")
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_xlabel("s")
    axes[0, 0].set_title("Tiempo por registro")
    axes[0, 1].barh(data["RecordID"], data["iterations_max"], color="#f58518")
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_xlabel("iteraciones")
    axes[0, 1].set_title("Máximo Newton")
    axes[1, 0].barh(data["RecordID"], data["solver_warning_rows"], label="warnings", color="#e45756")
    axes[1, 0].barh(data["RecordID"], data["nonconverged_rows"], label="no conv.", color="#72b7b2", left=data["solver_warning_rows"])
    axes[1, 0].invert_yaxis()
    axes[1, 0].legend()
    axes[1, 0].set_title("Warnings y no convergencias")
    axes[1, 1].barh(data["RecordID"], data["mu_ge_8_rows"], color="#54a24b")
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title(r"Casos con $\mu_{\max} \geq 8$")
    axes[1, 1].set_xlabel("filas")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return path


def _plot_record_summary_panel(
    path: Path,
    record: dict[str, Any],
    integrated: dict[str, dict[str, np.ndarray]],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    gm_response: pd.DataFrame,
    health: dict[str, Any],
) -> None:
    figure, axes = plt.subplots(3, 3, figsize=(15, 11))
    axes = axes.ravel()
    axes[0].axis("off")
    axes[0].text(0.0, 0.98, _record_metadata_text(record, health), va="top", fontsize=9, family="monospace")

    for component, color in zip(COMPONENTS, ["#4c78a8", "#f58518"], strict=True):
        signal = integrated[component]
        x, y = _downsample(signal["time"], signal["acc"], max_points=5000)
        axes[1].plot(x, y, linewidth=0.45, alpha=0.78, color=color, label=component)
    axes[1].set_title("Aceleración procesada H5")
    axes[1].set_xlabel("t [s]")
    axes[1].set_ylabel("cm/s²")
    axes[1].legend()

    for axis, component in zip([axes[2], axes[3]], COMPONENTS, strict=True):
        _plot_record_fas_axis(axis, component, degraded_signals[component])

    for axis, r_value in zip([axes[4], axes[5], axes[6]], [1, 2, 4], strict=True):
        subset = gm_response[gm_response["R"] == r_value]
        for period, group in subset.groupby("T", sort=True):
            axis.plot(group["eta"], group["Delta_R"], marker=".", linewidth=0.8, markersize=3, alpha=0.75, label=f"T={period:g}")
        _add_eta_delta_guides(axis)
        axis.set_title(f"GM $\\Delta_R$ vs $\\eta$ — {_r_title(r_value)}")
        axis.set_xlabel(r"$\eta$")
        axis.set_ylabel(r"$\Delta_R$")
    axes[6].legend(ncol=3, fontsize=7)

    ductility = gm_response[gm_response["R"].isin([2, 4])].copy()
    for r_value, color in zip([2, 4], ["#4c78a8", "#e45756"], strict=True):
        subset = ductility[ductility["R"] == r_value]
        axes[7].scatter(subset["eta"], subset["mu_max"], s=14, alpha=0.45, color=color, label=f"R={r_value}")
    axes[7].axhline(1.0, color="black", linestyle=":", linewidth=1.0)
    axes[7].axhline(8.0, color="crimson", linestyle="--", linewidth=1.0)
    axes[7].set_title(r"Ductilidad vs $\eta$")
    axes[7].set_xlabel(r"$\eta$")
    axes[7].set_ylabel(r"$\mu_{\max}$")
    axes[7].legend()
    axes[7].grid(True, alpha=0.25)

    axes[8].axis("off")
    axes[8].text(0.0, 0.98, _record_crossing_text(gm_response), va="top", fontsize=9, family="monospace")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _plot_record_fas_axis(axis: plt.Axes, component: str, component_cases: dict[str, dict[str, Any]]) -> None:
    representative = _representative_case_ids(component_cases)
    for case_id in representative:
        signal = component_cases[case_id]
        freq, fas = compute_fas(signal["time"], signal["acc"])
        positive = (freq > 0.005) & np.isfinite(fas) & (fas > 0.0)
        label = "benchmark" if not signal["additional_highpass_applied"] else f"f_lc={signal['f_lc']:.3g}"
        axis.loglog(freq[positive], fas[positive], linewidth=0.8, alpha=0.80, label=label)
    axis.set_title(f"FAS componente {component}")
    axis.set_xlabel("f [Hz]")
    axis.set_ylabel("|A(f)|")
    axis.grid(True, which="both", alpha=0.20)
    axis.legend(fontsize=7)


def _representative_case_ids(component_cases: dict[str, dict[str, Any]]) -> list[str]:
    targets = [0.02, 0.05, 0.10, 0.30, 0.70]
    rows = pd.DataFrame(
        [{"case_id": case_id, "f_lc": case["f_lc"], "additional": case["additional_highpass_applied"]} for case_id, case in component_cases.items()]
    )
    selected: list[str] = []
    for target in targets:
        idx = (rows["f_lc"] - target).abs().idxmin()
        case_id = str(rows.loc[idx, "case_id"])
        if case_id not in selected:
            selected.append(case_id)
    return selected


def _record_health_row(record: dict[str, Any], component_response: pd.DataFrame, gm_response: pd.DataFrame, elapsed: float) -> dict[str, Any]:
    response = pd.concat([component_response, gm_response], ignore_index=True)
    return {
        "RecordID": record["RecordID"],
        "EventID": record.get("EventID"),
        "StationID": record.get("StationID"),
        "record_compute_seconds": elapsed,
        "response_rows": int(len(response)),
        "iterations_max": int(response["iterations_max"].fillna(0).max()),
        "solver_warning_rows": _solver_warning_count(response),
        "nonconverged_rows": int((~response["converged"].fillna(True)).sum()),
        "mu_ge_8_rows": int(response["mu_ge_8_flag"].fillna(False).sum()),
        "mu_max": _safe_nanmax(response["mu_max"]),
    }


def _build_run_summary(
    output_dir: Path,
    selected_records: pd.DataFrame,
    response_long: pd.DataFrame,
    classic_bias: pd.DataFrame,
    tcmin_excess: pd.DataFrame,
    computational_health: pd.DataFrame,
    elapsed_total: float,
    figure_paths: list[Path],
) -> dict[str, Any]:
    gm = _gm_data(response_long)
    early = gm[gm["eta"] < CLASSIC_ETA]
    early_loss = (
        early.groupby("R")["Delta_R"]
        .apply(lambda values: float((values > DELTA_THRESHOLD).mean() * 100.0) if len(values) else math.nan)
        .to_dict()
    )
    lambda_counts = (
        tcmin_excess[(tcmin_excess["Metric"] == "GM") & (tcmin_excess["Component"] == "GM")]
        .groupby("R")["classic_permissive_flag"]
        .sum()
        .astype(int)
        .to_dict()
    )
    classic_bias_counts = (
        classic_bias[(classic_bias["Metric"] == "GM") & (classic_bias["Component"] == "GM")]
        .groupby("R")["Delta_R_classic"]
        .apply(lambda values: int((values > DELTA_THRESHOLD).sum()))
        .to_dict()
    )
    event_counts = selected_records["EventID"].astype(str).value_counts().to_dict()
    station_ids = selected_records["StationID"].astype(str).tolist()
    warnings_total = int(computational_health["solver_warning_rows"].sum())
    nonconvergence_total = int(computational_health["nonconverged_rows"].sum())
    mu_max = _safe_nanmax(response_long["mu_max"])
    recommendation = _scale_recommendation(early_loss, lambda_counts, warnings_total, nonconvergence_total, mu_max)
    return {
        "created_utc": datetime.now(UTC).isoformat(),
        "output_dir": _relative_to_project(output_dir),
        "selected_records": int(len(selected_records)),
        "event_counts": event_counts,
        "station_ids": station_ids,
        "main_figures": [_relative_to_project(path) for path in figure_paths],
        "response_rows": int(len(response_long)),
        "gm_response_rows": int(len(gm)),
        "percent_points_Delta_gt_0p1_before_eta_0p8_by_R": {str(_clean_r_value(key)): value for key, value in early_loss.items()},
        "lambda_C_gt_1_count_by_R": {str(_clean_r_value(key)): int(value) for key, value in lambda_counts.items()},
        "Delta_R_classic_gt_0p1_count_by_R": {str(_clean_r_value(key)): int(value) for key, value in classic_bias_counts.items()},
        "ductility_max_observed": mu_max,
        "mu_ge_8_rows": int(response_long["mu_ge_8_flag"].fillna(False).sum()),
        "solver_warning_rows": warnings_total,
        "nonconverged_rows": nonconvergence_total,
        "elapsed_seconds": elapsed_total,
        "recommendation": recommendation,
    }


def _scale_recommendation(
    early_loss: dict[Any, float],
    lambda_counts: dict[Any, int],
    warnings_total: int,
    nonconvergence_total: int,
    mu_max: float,
) -> str:
    if nonconvergence_total > 0 or warnings_total > 0:
        return "No escalar todavía: resolver warnings/no convergencias del solver antes de 100 registros."
    if np.isfinite(mu_max) and mu_max >= 8.0:
        return "Escalar condicionado: revisar casos mu>=8 y mantener diagnóstico de ductilidad."
    any_early_loss = any(np.isfinite(value) and value > 5.0 for value in early_loss.values())
    any_lambda = any(int(value) > 0 for value in lambda_counts.values())
    if any_early_loss or any_lambda:
        return "Escalar a 100 registros es razonable como piloto ampliado, conservando selección restringida y foco gráfico."
    return "Escalar a 100 es razonable; la muestra piloto no muestra inestabilidad computacional relevante."


def _write_selection_summary(
    path: Path,
    candidates: pd.DataFrame,
    selected_records: pd.DataFrame,
    *,
    fallback_used: bool,
    selection_min_mw: float,
    restricted_count: int,
) -> None:
    lines = [
        "# Selección de registros — Hito 32",
        "",
        f"- Candidatos que pasan criterios duros: `{len(candidates)}`.",
        f"- Registros seleccionados: `{len(selected_records)}`.",
        f"- Mw mínimo aplicado: `{selection_min_mw:g}`.",
        f"- Fallback Mw>=6.5 usado: `{fallback_used}`.",
        f"- RecordID restringidos excluidos antes de rankear: `{restricted_count}`.",
        f"- Eventos seleccionados: `{selected_records['EventID'].astype(str).nunique()}`.",
        f"- Estaciones seleccionadas: `{selected_records['StationID'].astype(str).nunique()}`.",
        "",
        "## Conteo por EventID",
        "",
        selected_records["EventID"].astype(str).value_counts().rename_axis("EventID").reset_index(name="n").to_markdown(index=False),
        "",
        "## Registros seleccionados",
        "",
        selected_records[
            ["selection_rank", "RecordID", "EventID", "StationID", "Mw", "TectonicType", "PGA_Hmax", "f_lc_H", "T_C_H", "quality_status"]
        ].to_markdown(index=False),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_quality_summary(path: Path, quality_metrics: pd.DataFrame, selected_records: pd.DataFrame) -> None:
    selected_quality = quality_metrics[quality_metrics["selected_for_hito32"]].copy()
    status_counts = (
        quality_metrics.drop_duplicates("RecordID")["overall_quality_status"].value_counts().rename_axis("status").reset_index(name="n")
    )
    lines = [
        "# Auditoría de calidad — Hito 32",
        "",
        f"- Registros auditados: `{quality_metrics['RecordID'].nunique()}`.",
        f"- Componentes auditadas: `{len(quality_metrics)}`.",
        f"- Registros seleccionados: `{len(selected_records)}`.",
        "",
        "## Estados globales auditados",
        "",
        status_counts.to_markdown(index=False),
        "",
        "## Métricas seleccionadas por componente",
        "",
        selected_quality[
            [
                "RecordID",
                "Component",
                "duration_s",
                "dt_s",
                "pga_g",
                "pgv_cm_s",
                "pgd_cm",
                "r_d",
                "drift_status",
                "d5_95_s",
                "overall_quality_status",
            ]
        ].to_markdown(index=False),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(
    path: Path,
    selected_records: pd.DataFrame,
    candidates: pd.DataFrame,
    response_long: pd.DataFrame,
    classic_bias: pd.DataFrame,
    tcmin_excess: pd.DataFrame,
    computational_health: pd.DataFrame,
    summary: dict[str, Any],
) -> None:
    out = Path(summary["output_dir"])
    early_loss = summary["percent_points_Delta_gt_0p1_before_eta_0p8_by_R"]
    lambda_counts = summary["lambda_C_gt_1_count_by_R"]
    atypical = _atypical_cases(response_long, classic_bias, tcmin_excess, computational_health)
    lines = [
        "# Hito 32 — Piloto Damiani 10–20 registros con visualización normalizada",
        "",
        "## 1. Objetivo del piloto",
        "Escalar el análisis Damiani relativo desde un registro a una muestra controlada de alta calidad, priorizando figuras interpretables sobre ajuste de coeficientes finales.",
        "",
        "## 2. Advertencia de benchmark relativo",
        "El benchmark es relativo al registro H5/base procesado disponible. Este análisis no reconstruye contenido de largo período ya eliminado por el procesamiento original.",
        "",
        "## 3. Selección de registros",
        f"Se seleccionaron `{len(selected_records)}` registros desde `{len(candidates)}` candidatos duros. Eventos principales: `{json.dumps(selected_records['EventID'].astype(str).value_counts().to_dict(), ensure_ascii=False)}`.",
        "",
        "![Figura 01](figures_main/01_selected_records_overview.png)",
        "",
        "## 4. Métrica principal normalizada",
        "`theta_R = u_max(f_lc) / u_max(benchmark)`, `Delta_R = 1 - theta_R` y `eta = f_lc · T = T / T_C`. Las líneas de referencia son `eta=0.8` y `Delta_R=0.1`.",
        "",
        "## 5. Efecto de f_lc en respuesta",
        "![Figura 02](figures_main/02_response_loss_vs_eta_GM_elastic_R2_R4.png)",
        "",
        "![Figura 03](figures_main/03_response_loss_vs_eta_colored_by_Mw_or_PGA.png)",
        "",
        f"Porcentaje de puntos GM con `Delta_R>0.1` antes de `eta=0.8`: `{json.dumps(early_loss, ensure_ascii=False)}`.",
        "",
        "## 6. Sesgo en el límite clásico",
        "![Figura 04](figures_main/04_bias_at_classic_limit_GM.png)",
        "",
        "## 7. Exceso de T_C requerido respecto al criterio clásico",
        "![Figura 05](figures_main/05_TCmin_excess_ratio_GM.png)",
        "",
        f"Conteo GM con `lambda_C>1`: `{json.dumps(lambda_counts, ensure_ascii=False)}`.",
        "",
        "## 8. Curvas normalizadas theta_R",
        "![Figura 06](figures_main/06_theta_vs_eta_by_period.png)",
        "",
        "## 9. Ductilidad y respuesta no lineal",
        "![Figura 07](figures_main/07_ductility_vs_response_loss.png)",
        "",
        "![Figura 08](figures_main/08_ductility_summary.png)",
        "",
        f"Ductilidad máxima observada: `{_fmt(summary['ductility_max_observed'])}`. Filas con `mu>=8`: `{summary['mu_ge_8_rows']}`.",
        "",
        "## 10. Salud computacional",
        "![Figura 09](figures_main/09_computational_health.png)",
        "",
        f"Warnings de solver: `{summary['solver_warning_rows']}`. No convergencias: `{summary['nonconverged_rows']}`.",
        "",
        "## 11. Casos atípicos",
        "",
        atypical,
        "",
        "## 12. Limitaciones",
        "- Muestra 10–20, no inferencia estadística formal.",
        "- Benchmark relativo al procesado H5/base.",
        "- Modelo bilineal EH simple; no IMK.",
        "- No se ajustan coeficientes ni polinomios tipo Damiani.",
        "- La mezcla de características de registros se controla visualmente, no por modelo estadístico.",
        "",
        "## 13. Decisión metodológica",
        f"- Recomendación: {summary['recommendation']}",
        "- Si se escala a 100, mantener exclusiones restringidas y reportar salud computacional.",
        "- Revisar f_lc/SNR y casos de alta ductilidad antes de incorporar IMK más adelante.",
        "",
        "## Apéndice visual por registro",
        f"Las fichas están en `{out / 'figures_by_record'}`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_readme(path: Path, output_dir: Path, summary: dict[str, Any]) -> None:
    lines = [
        "# Output Hito 32",
        "",
        "Piloto Damiani relativo de 10–20 registros con métricas normalizadas por `eta=f_lc*T`.",
        "",
        "## Contenido",
        "- `selection/`: candidatos, selección y resumen.",
        "- `quality/`: auditoría de señales y salud computacional.",
        "- `filter_grid/`: grilla densa y parámetros de filtrado.",
        "- `response/`: respuesta larga, cruces, sesgo clásico y `lambda_C`.",
        "- `figures_main/`: figuras 01–09.",
        "- `figures_by_record/`: ficha visual por registro.",
        "",
        f"Registros seleccionados: `{summary['selected_records']}`.",
        f"Output: `{_relative_to_project(output_dir)}`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifest(path: Path, figure_paths: list[Path], selected_records: pd.DataFrame, response_long: pd.DataFrame) -> None:
    rows: list[dict[str, Any]] = []
    for figure_path in figure_paths:
        rows.append({"type": "main_figure", "path": _relative_to_project(figure_path), "exists": figure_path.exists()})
    for record_id in selected_records["RecordID"].astype(str):
        figure_path = path.parent / "figures_by_record" / f"{_safe_filename(record_id)}_summary_panel.png"
        rows.append({"type": "record_figure", "path": _relative_to_project(figure_path), "exists": figure_path.exists()})
    rows.append({"type": "table", "path": _relative_to_project(path.parent / "response" / "response_long_format.csv"), "rows": len(response_long)})
    pd.DataFrame(rows).to_csv(path, index=False)


def _atypical_cases(
    response_long: pd.DataFrame,
    classic_bias: pd.DataFrame,
    tcmin_excess: pd.DataFrame,
    computational_health: pd.DataFrame,
) -> str:
    lines: list[str] = []
    gm = _gm_data(response_long)
    early = gm[(gm["eta"] < CLASSIC_ETA) & (gm["Delta_R"] > DELTA_THRESHOLD)]
    for record_id, group in early.groupby("RecordID"):
        lines.append(f"- `{record_id}`: pérdida `Delta_R>0.1` antes de `eta=0.8` en `{len(group)}` puntos GM.")
    high_mu = gm[gm["mu_ge_8_flag"]]
    for record_id, group in high_mu.groupby("RecordID"):
        lines.append(f"- `{record_id}`: casos `mu>=8` en `{len(group)}` puntos GM.")
    health_bad = computational_health[(computational_health["solver_warning_rows"] > 0) | (computational_health["nonconverged_rows"] > 0)]
    for _, row in health_bad.iterrows():
        lines.append(f"- `{row['RecordID']}`: `{row['solver_warning_rows']}` warnings y `{row['nonconverged_rows']}` no convergencias.")
    lambda_bad = tcmin_excess[(tcmin_excess["Metric"] == "GM") & (tcmin_excess["classic_permissive_flag"])]
    for record_id, group in lambda_bad.groupby("RecordID"):
        lines.append(f"- `{record_id}`: `lambda_C>1` en `{len(group)}` combinaciones GM T/R.")
    return "\n".join(lines[:40]) if lines else "- No se detectaron casos atípicos bajo los criterios del piloto."


def _gm_data(response_long: pd.DataFrame) -> pd.DataFrame:
    return response_long[(response_long["Metric"] == "GM") & (response_long["Component"] == "GM")].copy()


def _add_eta_delta_guides(axis: plt.Axes) -> None:
    axis.axvline(CLASSIC_ETA, color="black", linestyle="--", linewidth=1.0)
    axis.axhline(DELTA_THRESHOLD, color="crimson", linestyle="--", linewidth=1.0)
    axis.grid(True, alpha=0.25)


def _add_right_colorbar(
    figure: plt.Figure,
    mappable: Any,
    label: str,
    *,
    x0: float = 0.905,
    y0: float = 0.16,
    width: float = 0.018,
    height: float = 0.70,
) -> None:
    colorbar_axis = figure.add_axes([x0, y0, width, height])
    figure.colorbar(mappable, cax=colorbar_axis, label=label)


def _best_distance_column(records: pd.DataFrame) -> str:
    for column in ["Rrup_km_", "Rhyp_km_", "Repi_km_"]:
        if column in records and records[column].notna().any():
            return column
    return "PGA_Hmax"


def _record_metadata_text(record: dict[str, Any], health: dict[str, Any]) -> str:
    distance = _first_finite([record.get("Rrup_km_"), record.get("Rhyp_km_"), record.get("Repi_km_")])
    distance_label = "Rrup/Rhyp/Repi"
    return "\n".join(
        [
            f"RecordID: {record.get('RecordID')}",
            f"EventID:  {record.get('EventID')}",
            f"Station:  {record.get('StationID')}",
            f"Mw/Tipo:  {_fmt(record.get('Mw'))} / {record.get('TectonicType')}",
            f"PGA_Hmax: {_fmt(record.get('PGA_Hmax'))} g",
            f"f_lc_H:   {_fmt(record.get('f_lc_H'))} Hz",
            f"T_C_H:    {_fmt(record.get('T_C_H'))} s",
            f"{distance_label}: {_fmt(distance)} km",
            f"mu_max:   {_fmt(health.get('mu_max'))}",
            f"warnings: {health.get('solver_warning_rows')} | no conv.: {health.get('nonconverged_rows')}",
        ]
    )


def _record_crossing_text(gm_response: pd.DataFrame) -> str:
    lines = ["Cruces GM Delta_R=0.1 antes de eta=0.8:"]
    for r_value in [1, 2, 4]:
        subset = gm_response[(gm_response["R"] == r_value) & (gm_response["eta"] < CLASSIC_ETA) & (gm_response["Delta_R"] > DELTA_THRESHOLD)]
        lines.append(f"R={r_value}: {len(subset)} puntos")
    lambda_lines = ["", "Máximo Delta_R por R:"]
    for r_value in [1, 2, 4]:
        subset = gm_response[gm_response["R"] == r_value]
        lambda_lines.append(f"R={r_value}: {_fmt(subset['Delta_R'].max())}")
    return "\n".join(lines + lambda_lines)


def _safe_significant_duration(time_values: np.ndarray, acc_values: np.ndarray) -> float:
    try:
        return float(compute_significant_durations(time_values, acc_values).ds_5_95)
    except Exception:
        return math.nan


def _cumulative_trapezoid(values: np.ndarray, dt_seconds: float) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return np.array([], dtype=float)
    increments = 0.5 * (array[:-1] + array[1:]) * float(dt_seconds)
    return np.r_[0.0, np.cumsum(increments)]


def _safe_absmax(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return math.nan
    return float(np.max(np.abs(finite)))


def _safe_median_abs(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    finite = array[np.isfinite(array)]
    if finite.size == 0:
        return math.nan
    return float(np.median(np.abs(finite)))


def _safe_nanmax(values: Any) -> float:
    array = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    if not np.any(np.isfinite(array)):
        return math.nan
    return float(np.nanmax(array))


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
    return "REJECT"


def _max_min_ratio(values: list[float]) -> float:
    finite_values = [float(value) for value in values if np.isfinite(value) and float(value) > 0.0]
    if len(finite_values) < 2:
        return math.nan
    return max(finite_values) / min(finite_values)


def _solver_warning_count(frame: pd.DataFrame) -> int:
    if "solver_warning" not in frame:
        return 0
    return int(frame["solver_warning"].fillna("").astype(str).str.strip().ne("").sum())


def _downsample(x: np.ndarray, y: np.ndarray, *, max_points: int) -> tuple[np.ndarray, np.ndarray]:
    if x.size <= max_points:
        return x, y
    step = int(math.ceil(x.size / max_points))
    return x[::step], y[::step]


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


def _finite_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if np.isfinite(result) else math.nan


def _first_finite(values: list[Any]) -> float:
    for value in values:
        number = _finite_float(value)
        if np.isfinite(number):
            return number
    return math.nan


def _fmt(value: Any, digits: int = 4) -> str:
    number = _finite_float(value)
    if not np.isfinite(number):
        return "NA"
    return f"{number:.{digits}g}"


def _slug_float(value: float) -> str:
    return f"{float(value):.12g}".replace("-", "m").replace(".", "p")


def _safe_filename(value: Any) -> str:
    text = str(value)
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in text)


def _clean_r_value(value: Any) -> int | float:
    number = _finite_float(value)
    if np.isfinite(number) and float(number).is_integer():
        return int(number)
    return number


def _r_title(r_value: Any) -> str:
    r_clean = _clean_r_value(r_value)
    return "Elástico R=1" if r_clean == 1 else f"EH R={r_clean}"


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


if __name__ == "__main__":
    main()
