"""Run Milestone 3A strict small-batch validation against flatfile intensities.

The time-series processing is intentionally tied to the flow documented in
outputs/08_database_replication_comparison: database-time-common reprocessing
from NoiseStart on the exact H5 Processed_data time grid, using H5-reported
filters and the existing baseline/integration kernels.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io import database_replication_plots
from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.processing.intensities import compute_intensity_set
from filtering_effect.processing.response_spectra import compute_pseudo_spectral_acceleration
from filtering_effect.replication import database_replication_comparison as database_replication
from filtering_effect.replication.compare_processed_signals import compare_time_series
from filtering_effect.replication.database_replication_comparison import (
    DATABASE_TIME_COMMON,
    attach_database_time_common_reprocessing,
    build_database_replication_comparison,
    write_database_replication_tables,
)
from filtering_effect.replication.flatfile_intensity_mapping import extract_flatfile_intensities_for_record
from filtering_effect.replication.flc_impact_metrics import process_signal_with_flc
from filtering_effect.replication.trace_scope_audit import best_lag_samples, build_trace_scope_figure_contexts


COMPONENTS = ["N", "E", "Z"]
LAG_CORRECTED_TIME_ALIGNMENT_MODE = "database_processed_time_grid_from_lag_corrected_start"
LAG_CORRECTED_CURVE_NAME = "Our database-time reprocessing from lag-corrected start"
SIGNAL_KEYS_REQUIRED = [f"raw_{component}_acc" for component in COMPONENTS] + [
    f"processed_{component}_{signal_type}"
    for component in COMPONENTS
    for signal_type in ["acc", "vel", "dis"]
]
LEGACY_MILESTONE3A_RECORDS = [
    "chRID000081",
    "chRID000039",
    "chRID000112",
    "chRID000010",
    "chRID000418",
    "chRID000222",
    "chRID000449",
    "chRID000485",
    "chRID000244",
    "chRID000363",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Milestone 3A strict 5-10 record validation.")
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--availability-summary", default="data/index/h5_signal_availability_summary.csv")
    parser.add_argument("--output-dir", default="outputs/12_hito_3a_small_batch_validation")
    parser.add_argument(
        "--processing-reference-config",
        default="outputs/08_database_replication_comparison/effective_config.yaml",
        help="Effective config from the normative 08 processing run.",
    )
    parser.add_argument("--record-ids", nargs="*", default=None)
    parser.add_argument("--min-records", type=int, default=5)
    parser.add_argument("--max-records", type=int, default=10)
    parser.add_argument(
        "--unit-consistency-tolerance",
        type=float,
        default=0.25,
        help="Maximum relative difference between H5 processed PGA in m/s2 and flatfile PGA.",
    )
    add_config_arguments(parser)
    return parser.parse_args()


def run_validation() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    processing_reference_path = _project_path(args.processing_reference_config)
    config = _apply_08_processing_reference(config, processing_reference_path)
    out_dir = _project_path(args.output_dir)
    fig_dir = out_dir / "figures"
    log_dir = out_dir / "logs"
    csv_fig_dir = fig_dir / "csv"
    for directory in [out_dir, fig_dir, log_dir, csv_fig_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    master_path = _project_path(args.master_index)
    availability_path = _project_path(args.availability_summary)
    master_df = pd.read_csv(master_path, low_memory=False)
    availability_df = pd.read_csv(availability_path, low_memory=False)
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_records = flatfiles["records"]
    flat_lookup = {str(row.RecordID): row for row in flat_records.itertuples(index=False)}

    signal_counts, processed_acc_absmax = _availability_pivots(availability_df)
    accepted_rows, excluded_rows, selection_log = _select_records(
        master_df,
        flat_lookup,
        signal_counts,
        processed_acc_absmax,
        requested_record_ids=args.record_ids,
        max_records=args.max_records,
        unit_consistency_tolerance=args.unit_consistency_tolerance,
    )
    excluded_rows.extend(
        _legacy_invalid_exclusions(
            master_df,
            flat_lookup,
            signal_counts,
            processed_acc_absmax,
            accepted_record_ids={str(row["RecordID"]) for row in accepted_rows},
            unit_consistency_tolerance=args.unit_consistency_tolerance,
        )
    )
    if len(accepted_rows) < args.min_records:
        _write_exclusions(out_dir, excluded_rows)
        raise RuntimeError(f"Only {len(accepted_rows)} strict records found; required at least {args.min_records}.")

    selected_record_ids = [str(row["RecordID"]) for row in accepted_rows[: args.max_records]]
    selected_master = master_df[master_df["RecordID"].astype(str).isin(selected_record_ids)].copy()

    trace_summary, trace_metrics, contexts = build_trace_scope_figure_contexts(
        selected_record_ids,
        master_df,
        config,
        review_component_table=pd.DataFrame(),
    )
    contexts = attach_database_time_common_reprocessing(contexts, config)
    contexts, lag_corrections = _attach_database_time_lag_corrected_reprocessing(contexts, config)
    _set_lag_corrected_database_time_labels()
    context_by_key = {(str(ctx.get("RecordID")), str(ctx.get("component"))): ctx for ctx in contexts}
    database_replication_tables = build_database_replication_comparison(
        contexts,
        trace_summary,
        min_database_pga_g=0.0,
    )
    write_database_replication_tables(out_dir, database_replication_tables)

    processed_record_ids, processing_exclusions = _validate_database_time_candidates(
        selected_record_ids,
        context_by_key,
        selected_master,
    )
    excluded_rows.extend(processing_exclusions)
    final_master = selected_master[selected_master["RecordID"].astype(str).isin(processed_record_ids)].copy()
    if len(processed_record_ids) < args.min_records:
        _write_exclusions(out_dir, excluded_rows)
        raise RuntimeError(
            f"Only {len(processed_record_ids)} records produced complete 08-style candidates; "
            f"required at least {args.min_records}."
        )

    intensity_df, spectral_df, manifest_df = _build_comparisons(
        final_master,
        flat_lookup,
        context_by_key,
        trace_summary,
        args.unit_consistency_tolerance,
    )
    figure_manifest = database_replication_plots.write_database_replication_figures(out_dir, contexts, database_replication_tables)
    figure_manifest = _replace_rc04_with_highest_flatfile_pga_case(
        out_dir,
        contexts,
        database_replication_tables,
        final_master,
        flat_lookup,
    )
    _patch_lag_corrected_08_captions(out_dir)

    by_record = _summary_by_record_component(intensity_df, spectral_df)
    by_intensity = _summary_by_intensity(intensity_df)
    by_period = _summary_by_period(spectral_df)

    manifest_df.to_csv(out_dir / "hito3a_record_manifest.csv", index=False)
    _write_exclusions(out_dir, excluded_rows)
    intensity_df.to_csv(out_dir / "hito3a_intensity_comparison_all.csv", index=False)
    spectral_df.to_csv(out_dir / "hito3a_spectral_comparison_all.csv", index=False)
    by_record.to_csv(out_dir / "hito3a_error_summary_by_record.csv", index=False)
    by_intensity.to_csv(out_dir / "hito3a_error_summary_by_intensity.csv", index=False)
    by_period.to_csv(out_dir / "hito3a_error_summary_by_period.csv", index=False)
    trace_summary.to_csv(log_dir / "trace_scope_summary_08_flow.csv", index=False)
    trace_metrics.to_csv(log_dir / "trace_scope_metrics_08_flow.csv", index=False)
    lag_corrections.to_csv(log_dir / "database_time_lag_corrections.csv", index=False)
    figure_manifest.to_csv(log_dir / "database_replication_figure_manifest_08_style.csv", index=False)
    pd.DataFrame(selection_log).to_csv(log_dir / "selection_checks.csv", index=False)
    _write_yaml(config["processing"], log_dir / "processing_reference_08_exact.yaml")

    _write_08_audit(out_dir, config["processing"], processing_reference_path)
    _write_figures(fig_dir, csv_fig_dir, intensity_df, spectral_df, by_period, by_record)
    _write_readme(out_dir, len(processed_record_ids), len(excluded_rows), len(figure_manifest), lag_corrections)
    _write_report(
        out_dir,
        manifest_df,
        excluded_rows,
        intensity_df,
        spectral_df,
        by_record,
        by_intensity,
        by_period,
        figure_manifest,
        lag_corrections,
    )

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(processed_record_ids),
        input_paths=[
            master_path,
            availability_path,
            Path(config["paths"]["records_flatfile"]),
            processing_reference_path,
            PROJECT_ROOT / "outputs/08_database_replication_comparison/database_replication_comparison_report.md",
        ],
    )

    print(f"Accepted records: {len(processed_record_ids)}")
    print(f"Excluded cases documented: {len(excluded_rows)}")
    print(f"Output: {out_dir}")


def _select_records(
    master_df: pd.DataFrame,
    flat_lookup: dict[str, Any],
    signal_counts: pd.DataFrame,
    processed_acc_absmax: pd.DataFrame,
    *,
    requested_record_ids: list[str] | None,
    max_records: int,
    unit_consistency_tolerance: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    candidates = master_df.copy()
    if requested_record_ids:
        requested = [str(value) for value in requested_record_ids]
        candidates = candidates[candidates["RecordID"].astype(str).isin(requested)].copy()
    else:
        complete_h5 = signal_counts[(signal_counts.reindex(columns=SIGNAL_KEYS_REQUIRED, fill_value=0) > 0).all(axis=1)]
        candidates = candidates[candidates["h5_filename"].astype(str).isin(set(complete_h5.index.astype(str)))].copy()
        for component in COMPONENTS:
            candidates[f"PGA_g_{component}"] = pd.to_numeric(candidates[f"PGA_g_{component}"], errors="coerce")
        candidates["max_pga_g"] = candidates[[f"PGA_g_{component}" for component in COMPONENTS]].max(axis=1)
        candidates["Mw"] = pd.to_numeric(candidates["Mw"], errors="coerce")
        candidates = candidates.sort_values(["max_pga_g", "Mw"], ascending=[False, False], na_position="last")

    accepted: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    selection_log: list[dict[str, Any]] = []
    for _, row in candidates.iterrows():
        is_valid, fields, checks = _evaluate_candidate(
            row,
            flat_lookup.get(str(row.get("RecordID"))),
            signal_counts,
            processed_acc_absmax,
            unit_consistency_tolerance=unit_consistency_tolerance,
        )
        selection_log.append(checks)
        if is_valid:
            accepted.append(row.to_dict())
        else:
            excluded.append(
                _exclusion_row(
                    row,
                    reason=";".join(sorted(set(fields["reasons"]))),
                    missing_or_invalid_field=";".join(sorted(set(fields["missing"]))),
                    action_taken="not_generated_current_run",
                    path_removed="",
                )
            )
        if not requested_record_ids and len(accepted) >= max_records:
            break
    return accepted, excluded, selection_log


def _evaluate_candidate(
    row: pd.Series,
    flat_row: Any | None,
    signal_counts: pd.DataFrame,
    processed_acc_absmax: pd.DataFrame,
    *,
    unit_consistency_tolerance: float,
) -> tuple[bool, dict[str, list[str]], dict[str, Any]]:
    record_id = str(row.get("RecordID", ""))
    event_id = row.get("EventID", "")
    station_id = row.get("StationID", "")
    h5_filename = str(row.get("h5_filename", ""))
    reasons: list[str] = []
    missing: list[str] = []
    checks: dict[str, Any] = {
        "RecordID": record_id,
        "EventID": event_id,
        "StationID": station_id,
        "h5_filename": h5_filename,
        "selection_status": "accepted",
    }

    for field in ["RecordID", "EventID", "StationID", "h5_path", "h5_filename", "h5_match_method", "Tn"]:
        if _is_missing(row.get(field)):
            reasons.append("missing_critical_metadata")
            missing.append(field)
    if not _as_bool(row.get("has_h5")):
        reasons.append("missing_h5")
        missing.append("has_h5")
    h5_path = Path(str(row.get("h5_path", "")))
    if not h5_path.exists():
        reasons.append("missing_h5")
        missing.append("h5_path")

    for field in _numeric_metadata_fields():
        value = _safe_float(row.get(field))
        if not np.isfinite(value) or value == -999:
            reasons.append("missing_or_invalid_numeric_metadata")
            missing.append(field)

    if _safe_float(row.get("CodaEnd_h5")) <= _safe_float(row.get("NoiseStart_h5")):
        reasons.append("invalid_window_order")
        missing.append("NoiseStart_h5/CodaEnd_h5")
    if _safe_float(row.get("tS_rec_h5")) < _safe_float(row.get("tP_rec_h5")):
        reasons.append("invalid_window_order")
        missing.append("tP_rec_h5/tS_rec_h5")
    if _safe_float(row.get("S_end_h5")) < _safe_float(row.get("tS_rec_h5")):
        reasons.append("invalid_window_order")
        missing.append("tS_rec_h5/S_end_h5")

    for component in COMPONENTS:
        flc = _safe_float(row.get(f"f_lc_{component}_h5"))
        fhc = _safe_float(row.get(f"f_hc_{component}_h5"))
        if not (np.isfinite(flc) and np.isfinite(fhc) and flc > 0 and fhc > flc):
            reasons.append("invalid_filter_metadata")
            missing.append(f"f_lc/f_hc_{component}")

    if h5_filename not in signal_counts.index:
        reasons.append("missing_availability_summary")
        missing.append("h5_filename")
    else:
        for key in SIGNAL_KEYS_REQUIRED:
            if key not in signal_counts.columns or int(signal_counts.loc[h5_filename, key]) <= 0:
                reasons.append("missing_required_signal")
                missing.append(key)

    if flat_row is None:
        reasons.append("missing_flatfile_row")
        missing.append("flatfile RecordID")
    else:
        flat_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))
        _validate_flatfile_values(flat_data, reasons, missing)

    for component in COMPONENTS:
        flat_pga = _safe_float(row.get(f"PGA_g_{component}"))
        absmax = _lookup_pivot(processed_acc_absmax, h5_filename, component)
        rel = abs(absmax / 9.80665 - flat_pga) / abs(flat_pga) if flat_pga else math.nan
        checks[f"unit_consistency_rel_{component}"] = rel
        if not np.isfinite(rel) or rel > unit_consistency_tolerance:
            reasons.append("unit_consistency_check_failed")
            missing.append(f"processed_acc_units_{component}")

    checks["selection_status"] = "accepted" if not reasons else "excluded"
    checks["reason_excluded"] = ";".join(sorted(set(reasons)))
    checks["missing_or_invalid_field"] = ";".join(sorted(set(missing)))
    return not reasons, {"reasons": reasons, "missing": missing}, checks


def _legacy_invalid_exclusions(
    master_df: pd.DataFrame,
    flat_lookup: dict[str, Any],
    signal_counts: pd.DataFrame,
    processed_acc_absmax: pd.DataFrame,
    *,
    accepted_record_ids: set[str],
    unit_consistency_tolerance: float,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record_id in LEGACY_MILESTONE3A_RECORDS:
        if record_id in accepted_record_ids:
            continue
        subset = master_df[master_df["RecordID"].astype(str) == record_id]
        if subset.empty:
            rows.append(
                {
                    "RecordID": record_id,
                    "EventID": "",
                    "StationID": "",
                    "reason_excluded": "legacy_hito3a_case_missing_master_row",
                    "missing_or_invalid_field": "RecordID",
                    "action_taken": "legacy_aggregate_outputs_overwritten",
                    "path_removed_if_applicable": "",
                }
            )
            continue
        row = subset.iloc[0]
        is_valid, fields, _checks = _evaluate_candidate(
            row,
            flat_lookup.get(record_id),
            signal_counts,
            processed_acc_absmax,
            unit_consistency_tolerance=unit_consistency_tolerance,
        )
        if not is_valid:
            rows.append(
                _exclusion_row(
                    row,
                    reason="legacy_hito3a_case_failed_current_strict_criteria;"
                    + ";".join(sorted(set(fields["reasons"]))),
                    missing_or_invalid_field=";".join(sorted(set(fields["missing"]))),
                    action_taken="legacy_aggregate_outputs_overwritten",
                    path_removed="",
                )
            )
    return rows


def _validate_database_time_candidates(
    selected_record_ids: list[str],
    context_by_key: dict[tuple[str, str], dict[str, Any]],
    selected_master: pd.DataFrame,
) -> tuple[list[str], list[dict[str, Any]]]:
    processed: list[str] = []
    excluded: list[dict[str, Any]] = []
    master_lookup = {str(row.RecordID): row for row in selected_master.itertuples(index=False)}
    for record_id in selected_record_ids:
        missing: list[str] = []
        for component in COMPONENTS:
            context = context_by_key.get((record_id, component), {})
            candidate = context.get("reprocessed", {}).get(DATABASE_TIME_COMMON, {})
            for signal_type in ["time", "acc", "vel", "dis"]:
                values = np.asarray(candidate.get(signal_type, []), dtype=float)
                if values.size < 2 or not np.all(np.isfinite(values)):
                    missing.append(f"{DATABASE_TIME_COMMON}_{component}_{signal_type}")
        if missing:
            row = master_lookup.get(record_id)
            excluded.append(
                _exclusion_row(
                    row,
                    reason="failed_08_database_time_common_processing",
                    missing_or_invalid_field=";".join(missing),
                    action_taken="not_included_in_final_manifest",
                    path_removed="",
                )
            )
        else:
            processed.append(record_id)
    return processed, excluded


def _apply_08_processing_reference(config: dict[str, Any], reference_path: Path) -> dict[str, Any]:
    """Replace runtime processing parameters with the exact 08 effective config."""
    if not reference_path.exists():
        raise FileNotFoundError(f"Missing 08 processing reference config: {reference_path}")
    reference = yaml.safe_load(reference_path.read_text(encoding="utf-8")) or {}
    processing = reference.get("processing")
    if not isinstance(processing, dict) or not processing:
        raise ValueError(f"08 reference config does not contain to non-empty processing section: {reference_path}")
    updated = dict(config)
    updated["processing"] = processing
    updated["hito3a_processing_reference"] = {
        "source": str(reference_path),
        "contract": "processing section copied verbatim from 08 effective_config.yaml",
    }
    return updated


def _attach_database_time_lag_corrected_reprocessing(
    contexts: list[dict[str, Any]],
    config: dict[str, Any],
) -> tuple[list[dict[str, Any]], pd.DataFrame]:
    """Replace the database-time candidate with to lag-corrected raw window when needed.

    The filter, baseline and integration parameters remain the exact 08
    parameters. Only the raw-window start is shifted so the candidate content is
    aligned to the H5 Processed_data time-domain signal.
    """
    corrected_contexts: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    for context in contexts:
        updated = dict(context)
        reprocessed = dict(context.get("reprocessed", {})) if isinstance(context.get("reprocessed"), dict) else {}
        candidate, alignment, row = _build_lag_corrected_database_time_candidate(context, config)
        if candidate:
            reprocessed[DATABASE_TIME_COMMON] = candidate
        updated["reprocessed"] = reprocessed
        if alignment:
            updated["database_time_alignment"] = alignment
        corrected_contexts.append(updated)
        rows.append(row)
    return corrected_contexts, pd.DataFrame(rows).reindex(columns=_lag_correction_columns())


def _build_lag_corrected_database_time_candidate(
    context: dict[str, Any],
    config: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    original = dict(context.get("reprocessed", {}).get(DATABASE_TIME_COMMON, {}))
    original_alignment = dict(context.get("database_time_alignment", {})) if isinstance(context.get("database_time_alignment"), dict) else {}
    row_base = {
        "RecordID": record_id,
        "component": component,
        "time_alignment_mode": LAG_CORRECTED_TIME_ALIGNMENT_MODE,
        "correction_source": "acc_cross_correlation_against_H5_Processed_data",
        "correction_status": "SKIPPED",
        "noise_start": math.nan,
        "raw_start_offset_seconds": math.nan,
        "raw_window_start_time": math.nan,
        "raw_window_end_time": math.nan,
        "original_acc_lag_samples": math.nan,
        "original_acc_correlation": math.nan,
        "original_acc_rmse": math.nan,
        "corrected_acc_lag_samples": math.nan,
        "corrected_acc_correlation": math.nan,
        "corrected_acc_rmse": math.nan,
        "applied_correction_boolean": False,
        "notes": "",
    }

    reference = dict(context.get("processed_refs", {}).get("acc", {}))
    ref_time = _array(reference.get("time", []))
    ref_acc = _array(reference.get("values", []))
    raw_time = _array(context.get("raw_time", []))
    raw_acc = _array(context.get("raw_acc", []))
    if not original:
        return {}, original_alignment, {**row_base, "correction_status": "SKIPPED_MISSING_ORIGINAL_DATABASE_TIME_CANDIDATE"}
    if ref_time.size < 2 or ref_acc.size < 2 or ref_time.size != ref_acc.size:
        return original, _lag_alignment_from_original(original_alignment, original, 0.0, "missing database processed acceleration"), {
            **row_base,
            "correction_status": "SKIPPED_MISSING_DATABASE_PROCESSED_ACC",
            "notes": "database processed acceleration is unavailable or malformed",
        }
    if raw_time.size < 2 or raw_acc.size < 2 or raw_time.size != raw_acc.size:
        return original, _lag_alignment_from_original(original_alignment, original, 0.0, "missing raw acceleration"), {
            **row_base,
            "correction_status": "SKIPPED_MISSING_RAW_ACC",
            "notes": "raw acceleration is unavailable or malformed",
        }

    summary = dict(context.get("summary", {}))
    metadata = dict(context.get("metadata", {}))
    noise_start = _first_finite(summary.get("NoiseStart"), metadata.get("NoiseStart"))
    coda_end = _first_finite(summary.get("CodaEnd"), metadata.get("CodaEnd"))
    flc = _first_finite(summary.get("f_lc_database_reported"), metadata.get(f"f_lc_{component}"))
    fhc = _first_finite(summary.get("f_hc_database_reported"), metadata.get(f"f_hc_{component}"))
    original_time = _array(original.get("time", []))
    original_acc = _array(original.get("acc", []))
    original_metrics = compare_time_series(original_time, original_acc, ref_time, ref_acc)
    original_lag = best_lag_samples(original_time, original_acc, ref_time, ref_acc)
    dt = _median_dt(ref_time)
    row_base.update(
        {
            "noise_start": noise_start,
            "original_acc_lag_samples": original_lag,
            "original_acc_correlation": original_metrics.get("correlation", math.nan),
            "original_acc_rmse": original_metrics.get("rmse", math.nan),
        }
    )
    if not (np.isfinite(noise_start) and np.isfinite(flc) and np.isfinite(fhc) and np.isfinite(dt) and dt > 0):
        notes = "missing finite NoiseStart, database filters or database dt"
        return original, _lag_alignment_from_original(original_alignment, original, 0.0, notes), {
            **row_base,
            "correction_status": "SKIPPED_MISSING_LAG_CORRECTION_INPUTS",
            "notes": notes,
        }
    if not np.isfinite(original_lag):
        notes = "cross-correlation lag is non-finite"
        return original, _lag_alignment_from_original(original_alignment, original, 0.0, notes), {
            **row_base,
            "correction_status": "SKIPPED_NONFINITE_LAG",
            "notes": notes,
        }

    raw_start_offset = float(original_lag) * dt
    if abs(raw_start_offset) <= 0.5 * dt:
        selected = _annotate_lag_candidate(original, raw_start_offset, "NOT_NEEDED_ZERO_LAG")
        alignment = _lag_alignment_from_original(
            original_alignment,
            selected,
            raw_start_offset,
            "no raw-window shift needed; acceleration lag is zero on the database grid",
        )
        return selected, alignment, {
            **row_base,
            "correction_status": "NOT_NEEDED_ZERO_LAG",
            "raw_start_offset_seconds": raw_start_offset,
            "raw_window_start_time": _safe_float(selected.get("raw_window_start_time")),
            "raw_window_end_time": _safe_float(selected.get("raw_window_end_time")),
            "corrected_acc_lag_samples": original_lag,
            "corrected_acc_correlation": original_metrics.get("correlation", math.nan),
            "corrected_acc_rmse": original_metrics.get("rmse", math.nan),
            "notes": "kept NoiseStart because acceleration lag is zero",
        }

    corrected, corrected_alignment, failure = _reprocess_database_time_with_raw_start_offset(
        context,
        config,
        raw_start_offset=raw_start_offset,
        noise_start=noise_start,
        coda_end=coda_end,
        flc=flc,
        fhc=fhc,
        ref_time=ref_time,
        raw_time=raw_time,
        raw_acc=raw_acc,
    )
    if failure:
        notes = f"lag correction skipped: {failure}"
        return original, _lag_alignment_from_original(original_alignment, original, 0.0, notes), {
            **row_base,
            "correction_status": failure,
            "raw_start_offset_seconds": raw_start_offset,
            "notes": notes,
        }

    corrected_metrics = compare_time_series(_array(corrected.get("time", [])), _array(corrected.get("acc", [])), ref_time, ref_acc)
    corrected_lag = best_lag_samples(_array(corrected.get("time", [])), _array(corrected.get("acc", [])), ref_time, ref_acc)
    apply_correction = _lag_correction_improves(original_metrics, original_lag, corrected_metrics, corrected_lag)
    if not apply_correction:
        notes = "lag-corrected candidate did not improve acceleration agreement; kept original NoiseStart candidate"
        selected = _annotate_lag_candidate(original, 0.0, "REJECTED_NO_IMPROVEMENT")
        alignment = _lag_alignment_from_original(original_alignment, selected, 0.0, notes)
        return selected, alignment, {
            **row_base,
            "correction_status": "REJECTED_NO_IMPROVEMENT",
            "raw_start_offset_seconds": raw_start_offset,
            "raw_window_start_time": _safe_float(corrected.get("raw_window_start_time")),
            "raw_window_end_time": _safe_float(corrected.get("raw_window_end_time")),
            "corrected_acc_lag_samples": corrected_lag,
            "corrected_acc_correlation": corrected_metrics.get("correlation", math.nan),
            "corrected_acc_rmse": corrected_metrics.get("rmse", math.nan),
            "notes": notes,
        }

    notes = (
        f"applied raw-window start correction of {raw_start_offset:.6g} s "
        f"({_offset_phrase(raw_start_offset)}); acceleration lag {original_lag:.0f} -> {corrected_lag:.0f} samples"
    )
    corrected["lag_correction_status"] = "APPLIED"
    corrected["original_acc_lag_samples"] = float(original_lag)
    corrected["corrected_acc_lag_samples"] = float(corrected_lag)
    corrected_alignment["notes"] = notes
    return corrected, corrected_alignment, {
        **row_base,
        "correction_status": "APPLIED",
        "raw_start_offset_seconds": raw_start_offset,
        "raw_window_start_time": _safe_float(corrected.get("raw_window_start_time")),
        "raw_window_end_time": _safe_float(corrected.get("raw_window_end_time")),
        "corrected_acc_lag_samples": corrected_lag,
        "corrected_acc_correlation": corrected_metrics.get("correlation", math.nan),
        "corrected_acc_rmse": corrected_metrics.get("rmse", math.nan),
        "applied_correction_boolean": True,
        "notes": notes,
    }


def _reprocess_database_time_with_raw_start_offset(
    context: dict[str, Any],
    config: dict[str, Any],
    *,
    raw_start_offset: float,
    noise_start: float,
    coda_end: float,
    flc: float,
    fhc: float,
    ref_time: np.ndarray,
    raw_time: np.ndarray,
    raw_acc: np.ndarray,
) -> tuple[dict[str, Any], dict[str, Any], str]:
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    raw_window_start = float(noise_start) + float(raw_start_offset)
    ref_relative = ref_time - ref_time[0]
    target_raw_time = raw_window_start + ref_relative
    raw_window_end = float(target_raw_time[-1]) if target_raw_time.size else math.nan
    alignment = {
        "RecordID": record_id,
        "component": component,
        "time_alignment_mode": LAG_CORRECTED_TIME_ALIGNMENT_MODE,
        "reference_signal": f"processed_{component}_acc",
        "raw_window_start_time": raw_window_start,
        "raw_window_end_time": raw_window_end,
        "raw_window_duration": raw_window_end - raw_window_start if np.isfinite(raw_window_end) else math.nan,
        "reference_time_start": _first(ref_time),
        "reference_time_end": _last(ref_time),
        "reference_duration": _duration(ref_time),
        "reference_n_samples": int(ref_time.size),
        "noise_start": noise_start,
        "coda_end": coda_end,
        "extends_beyond_coda_end_seconds": max(0.0, raw_window_end - coda_end) if np.isfinite(raw_window_end) and np.isfinite(coda_end) else math.nan,
        "ends_before_coda_end_seconds": max(0.0, coda_end - raw_window_end) if np.isfinite(raw_window_end) and np.isfinite(coda_end) else math.nan,
        "time_vector_matches_database_boolean": False,
        "status": "FAILED",
        "notes": "",
    }
    raw_min = float(np.nanmin(raw_time))
    raw_max = float(np.nanmax(raw_time))
    if raw_window_start < raw_min or raw_window_end > raw_max:
        detail = f"target raw window [{raw_window_start:g}, {raw_window_end:g}] outside raw range [{raw_min:g}, {raw_max:g}]"
        return {}, {**alignment, "status": "SKIPPED_LAG_CORRECTED_WINDOW_OUTSIDE_RAW", "notes": detail}, "SKIPPED_LAG_CORRECTED_WINDOW_OUTSIDE_RAW"

    order = np.argsort(raw_time)
    raw_time_sorted = raw_time[order]
    raw_acc_sorted = raw_acc[order]
    finite = np.isfinite(raw_time_sorted) & np.isfinite(raw_acc_sorted)
    raw_time_sorted = raw_time_sorted[finite]
    raw_acc_sorted = raw_acc_sorted[finite]
    if raw_time_sorted.size < 2:
        return {}, {**alignment, "status": "SKIPPED_RAW_SIGNAL_NONFINITE", "notes": "raw signal has fewer than two finite samples"}, "SKIPPED_RAW_SIGNAL_NONFINITE"

    acc_on_database_time = np.interp(target_raw_time, raw_time_sorted, raw_acc_sorted)
    processing = config.get("processing", config)
    if processing.get("demean", {}).get("remove_mean_before_filter", True):
        acc_on_database_time = acc_on_database_time - float(np.nanmean(acc_on_database_time))
    try:
        candidate = process_signal_with_flc(ref_time, acc_on_database_time, flc=flc, fhc=fhc, config=config)
    except Exception as exc:  # noqa: BLE001 - report candidate construction failures.
        return {}, {**alignment, "status": "FAILED_LAG_CORRECTED_DATABASE_TIME_REPROCESSING", "notes": str(exc)}, "FAILED_LAG_CORRECTED_DATABASE_TIME_REPROCESSING"

    candidate["time_alignment_mode"] = LAG_CORRECTED_TIME_ALIGNMENT_MODE
    candidate["raw_start_offset_seconds"] = float(raw_start_offset)
    candidate["raw_window_start_time"] = raw_window_start
    candidate["raw_window_end_time"] = raw_window_end
    candidate["reference_time"] = ref_time
    candidate["lag_correction_source"] = "acc_cross_correlation_against_H5_Processed_data"
    matches = bool(_same_time_vector(_array(candidate.get("time", [])), ref_time))
    return candidate, {**alignment, "status": "OK", "time_vector_matches_database_boolean": matches}, ""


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


def _lag_alignment_from_original(
    original_alignment: dict[str, Any],
    candidate: dict[str, Any],
    raw_start_offset: float,
    note: str,
) -> dict[str, Any]:
    alignment = dict(original_alignment)
    alignment["time_alignment_mode"] = LAG_CORRECTED_TIME_ALIGNMENT_MODE
    alignment["raw_window_start_time"] = _safe_float(candidate.get("raw_window_start_time"))
    alignment["raw_window_end_time"] = _safe_float(candidate.get("raw_window_end_time"))
    alignment["raw_window_duration"] = (
        alignment["raw_window_end_time"] - alignment["raw_window_start_time"]
        if np.isfinite(alignment["raw_window_end_time"]) and np.isfinite(alignment["raw_window_start_time"])
        else math.nan
    )
    alignment["time_vector_matches_database_boolean"] = bool(_same_time_vector(_array(candidate.get("time", [])), _array(candidate.get("reference_time", []))))
    alignment["status"] = alignment.get("status", "OK") or "OK"
    alignment["notes"] = f"{note}; raw start offset {raw_start_offset:.6g} s ({_offset_phrase(raw_start_offset)})"
    return alignment


def _annotate_lag_candidate(candidate: dict[str, Any], raw_start_offset: float, status: str) -> dict[str, Any]:
    updated = dict(candidate)
    updated["time_alignment_mode"] = LAG_CORRECTED_TIME_ALIGNMENT_MODE
    updated["raw_start_offset_seconds"] = float(raw_start_offset)
    updated["lag_correction_status"] = status
    updated["lag_correction_source"] = "acc_cross_correlation_against_H5_Processed_data"
    return updated


def _set_lag_corrected_database_time_labels() -> None:
    database_replication.OUR_DATABASE_TIME_COMMON = LAG_CORRECTED_CURVE_NAME
    database_replication.TIME_ALIGNMENT_MODE = LAG_CORRECTED_TIME_ALIGNMENT_MODE
    database_replication_plots.OUR_DATABASE_TIME_COMMON = LAG_CORRECTED_CURVE_NAME


def _patch_lag_corrected_08_captions(out_dir: Path) -> None:
    captions_dir = out_dir / "captions"
    if not captions_dir.exists():
        return
    old = (
        "Our database-time reprocessing from NoiseStart is the plotted candidate: the raw segment starts at NoiseStart "
        "and is sampled on the exact H5 Processed_data time vector before filtering with database-reported filters."
    )
    old_after_label_patch = (
        f"{LAG_CORRECTED_CURVE_NAME} is the plotted candidate: the raw segment starts at NoiseStart "
        "and is sampled on the exact H5 Processed_data time vector before filtering with database-reported filters."
    )
    new = (
        f"{LAG_CORRECTED_CURVE_NAME} is the plotted candidate: the raw segment starts at NoiseStart plus the "
        "component-wise lag correction recorded in `logs/database_time_lag_corrections.csv` and is sampled on the "
        "exact H5 Processed_data time vector before filtering with database-reported filters."
    )
    for path in captions_dir.glob("*.md"):
        text = path.read_text(encoding="utf-8")
        text = text.replace(old, new)
        text = text.replace(old_after_label_patch, new)
        text = text.replace("Our database-time reprocessing from NoiseStart", LAG_CORRECTED_CURVE_NAME)
        path.write_text(text, encoding="utf-8")


def _replace_rc04_with_highest_flatfile_pga_case(
    out_dir: Path,
    contexts: list[dict[str, Any]],
    tables: dict[str, pd.DataFrame],
    final_master: pd.DataFrame,
    flat_lookup: dict[str, Any],
) -> pd.DataFrame:
    """Overwrite RC04 with the highest flatfile PGA component in the accepted lot."""
    target = _highest_flatfile_pga_component(final_master, flat_lookup)
    manifest_path = out_dir / "database_replication_figure_manifest.csv"
    manifest = pd.read_csv(manifest_path) if manifest_path.exists() else pd.DataFrame()
    if not target:
        return manifest

    record_id, component, pga_g = target
    summary = tables.get("replication_component_summary", pd.DataFrame())
    metrics = tables.get("replication_signal_metrics", pd.DataFrame())
    figure_id = "fig_rc04_representstive_database_full_or_equivalent_case"
    fig = database_replication_plots.plot_representstive_database_case(
        contexts,
        summary,
        metrics,
        target_decisions=[
            "STRONG_NOISE_TO_CODA_TRIMMED",
            "MIXED_EVIDENCE_NOISE_TO_CODA_TRIMMED",
            "STRONG_FULL_RECORD",
            "MIXED_EVIDENCE_FULL_RECORD",
        ],
        priority=[(record_id, component)],
        title=f"Representative database comparison: highest flatfile PGA ({record_id} {component})",
    )
    png = out_dir / "figures" / "png" / f"{figure_id}.png"
    pdf = out_dir / "figures" / "pdf" / f"{figure_id}.pdf"
    svg = out_dir / "figures" / "svg" / f"{figure_id}.svg"
    fig.savefig(png, dpi=220)
    fig.savefig(pdf)
    fig.savefig(svg)
    plt.close(fig)

    _write_rc04_highest_pga_note(out_dir, record_id, component, pga_g)
    _write_rc04_highest_pga_target(out_dir, record_id, component, pga_g)
    if not manifest.empty and "figure_id" in manifest:
        mask = manifest["figure_id"].astype(str) == figure_id
        manifest.loc[mask, "title"] = "Representative highest flatfile PGA case"
        manifest.loc[mask, "main_message"] = (
            f"RC04 uses the highest flatfile PGA component in the accepted Milestone 3A lot: "
            f"{record_id} {component}, PGA {pga_g:.6g} g."
        )
        manifest.to_csv(manifest_path, index=False)
    return manifest


def _highest_flatfile_pga_component(
    final_master: pd.DataFrame,
    flat_lookup: dict[str, Any],
) -> tuple[str, str, float] | None:
    best: tuple[str, str, float] | None = None
    for _, master_row in final_master.iterrows():
        record_id = str(master_row.get("RecordID", ""))
        flat_row = flat_lookup.get(record_id)
        if flat_row is not None:
            flat_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))
            values = {component: _safe_float(flat_data.get(f"PGA_{component}")) for component in COMPONENTS}
        else:
            values = {component: _safe_float(master_row.get(f"PGA_g_{component}")) for component in COMPONENTS}
        for component, pga_g in values.items():
            if not np.isfinite(pga_g):
                continue
            if best is None or pga_g > best[2]:
                best = (record_id, component, pga_g)
    return best


def _write_rc04_highest_pga_note(out_dir: Path, record_id: str, component: str, pga_g: float) -> None:
    caption = out_dir / "captions" / "fig_rc04_representstive_database_full_or_equivalent_case_caption.md"
    if not caption.exists():
        return
    text = caption.read_text(encoding="utf-8").rstrip()
    note = (
        "\n\nSelection note: RC04 was explicitly set to the highest flatfile PGA component "
        f"in the accepted Milestone 3A lot: `{record_id} {component}`, PGA `{pga_g:.6g} g`."
    )
    caption.write_text(text + note + "\n", encoding="utf-8")


def _write_rc04_highest_pga_target(out_dir: Path, record_id: str, component: str, pga_g: float) -> None:
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "figure_id": "fig_rc04_representstive_database_full_or_equivalent_case",
                "RecordID": record_id,
                "component": component,
                "flatfile_pga_g": pga_g,
                "selection_rule": "max flatfile PGA_g over accepted Milestone 3A record-components",
            }
        ]
    ).to_csv(log_dir / "rc04_highest_flatfile_pga_target.csv", index=False)


def _lag_correction_columns() -> list[str]:
    return [
        "RecordID",
        "component",
        "time_alignment_mode",
        "correction_source",
        "correction_status",
        "applied_correction_boolean",
        "noise_start",
        "raw_start_offset_seconds",
        "raw_window_start_time",
        "raw_window_end_time",
        "original_acc_lag_samples",
        "original_acc_correlation",
        "original_acc_rmse",
        "corrected_acc_lag_samples",
        "corrected_acc_correlation",
        "corrected_acc_rmse",
        "notes",
    ]


def _offset_phrase(offset_seconds: float) -> str:
    offset = _safe_float(offset_seconds)
    if not np.isfinite(offset) or abs(offset) < 1.0e-12:
        return "at NoiseStart"
    if offset > 0:
        return f"{offset:.6g} s after NoiseStart"
    return f"{abs(offset):.6g} s before NoiseStart"


def _build_comparisons(
    final_master: pd.DataFrame,
    flat_lookup: dict[str, Any],
    context_by_key: dict[tuple[str, str], dict[str, Any]],
    trace_summary: pd.DataFrame,
    unit_consistency_tolerance: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    intensity_rows: list[dict[str, Any]] = []
    spectral_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    summary_lookup = {
        (str(row.RecordID), str(row.component)): row
        for row in trace_summary.itertuples(index=False)
        if hasattr(row, "RecordID") and hasattr(row, "component")
    }

    for _, master_row in final_master.iterrows():
        record_id = str(master_row["RecordID"])
        flat_row = flat_lookup[record_id]
        flat_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))
        tn = np.asarray(flat_data["Tn"], dtype=float)
        record_ok_components = []
        component_statuses = {}
        for component in COMPONENTS:
            context = context_by_key[(record_id, component)]
            candidate = context["reprocessed"][DATABASE_TIME_COMMON]
            intensities = compute_intensity_set(
                np.asarray(candidate["time"], dtype=float),
                np.asarray(candidate["acc"], dtype=float),
                np.asarray(candidate["vel"], dtype=float),
                np.asarray(candidate["dis"], dtype=float),
                gravity=9.80665,
            )
            values = {
                "PGA": (intensities.pga / 9.80665, flat_data[f"PGA_{component}"], "g"),
                "PGV": (intensities.pgv * 100.0 if intensities.pgv is not None else math.nan, flat_data[f"PGV_{component}"], "cm/s"),
                "CAV": (intensities.cav, flat_data[f"CAV_{component}"], "m/s"),
                "Tm": (
                    intensities.mean_period if intensities.mean_period is not None else math.nan,
                    flat_data[f"Tm_{component}"],
                    "s",
                ),
            }
            for intensity, (recomputed, reported, unit) in values.items():
                intensity_rows.append(
                    _comparison_row(
                        master_row,
                        component=component,
                        intensity=intensity,
                        reported=reported,
                        recomputed=recomputed,
                        unit=unit,
                    )
                )
            psa = compute_pseudo_spectral_acceleration(
                time=np.asarray(candidate["time"], dtype=float),
                acc=np.asarray(candidate["acc"], dtype=float),
                periods=tn,
                damping=0.05,
            )
            recomputed_psa_g = np.asarray(psa, dtype=float) / 9.80665
            reported_psa = np.asarray(flat_data[f"PSa_{component}"], dtype=float)
            for period, reported, recomputed in zip(tn, reported_psa, recomputed_psa_g, strict=True):
                spectral_rows.append(
                    _spectral_row(
                        master_row,
                        component=component,
                        period=float(period),
                        reported=float(reported),
                        recomputed=float(recomputed),
                    )
                )
            record_ok_components.append(component)
            alignment = context.get("database_time_alignment", {})
            summary = summary_lookup.get((record_id, component))
            component_statuses[f"{component}_database_time_status"] = alignment.get("status", "")
            component_statuses[f"{component}_selected_trace_scope_08"] = (
                getattr(summary, "selected_trace_scope", "") if summary is not None else ""
            )
            component_statuses[f"{component}_f_lc_h5"] = _safe_float(master_row.get(f"f_lc_{component}_h5"))
            component_statuses[f"{component}_f_hc_h5"] = _safe_float(master_row.get(f"f_hc_{component}_h5"))

        manifest_rows.append(
            {
                "RecordID": record_id,
                "EventID": master_row.get("EventID", ""),
                "StationID": master_row.get("StationID", ""),
                "h5_filename": master_row.get("h5_filename", ""),
                "h5_path": master_row.get("h5_path", ""),
                "flatfile_source": "records_flatfile",
                "processing_reference": "outputs/08_database_replication_comparison",
                "processing_reference_config": "outputs/08_database_replication_comparison/effective_config.yaml",
                "time_series_flow": "database_time_common_from_lag_corrected_raw_start_on_H5_Processed_data_time_grid",
                "filter_source": "h5_reported",
                "demean": "remove_mean_before_filter_from_08_effective_config",
                "snr_smoothing": "konno_ohmachi_from_08_effective_config",
                "baseline": "from_08_effective_config",
                "integration": "from_08_effective_config",
                "units_policy": "config_units_m_s2_m_s_m_no_dynamic_per_record_unit_scaling",
                "unit_consistency_tolerance": unit_consistency_tolerance,
                "components": ";".join(record_ok_components),
                **component_statuses,
            }
        )

    return pd.DataFrame(intensity_rows), pd.DataFrame(spectral_rows), pd.DataFrame(manifest_rows)


def _comparison_row(
    master_row: pd.Series,
    *,
    component: str,
    intensity: str,
    reported: float,
    recomputed: float,
    unit: str,
) -> dict[str, Any]:
    ratio = recomputed / reported if _finite_nonzero(reported) else math.nan
    error_pct = abs(recomputed - reported) / abs(reported) * 100.0 if _finite_nonzero(reported) else math.nan
    return {
        "RecordID": master_row.get("RecordID", ""),
        "EventID": master_row.get("EventID", ""),
        "StationID": master_row.get("StationID", ""),
        "component": component,
        "intensity": intensity,
        "reported_source": "flatfile",
        "reported_column": _flatfile_column(intensity, component),
        "reported_value": reported,
        "recomputed_source": "08_database_time_lag_corrected_reprocessing",
        "recomputed_value": recomputed,
        "unit": unit,
        "ratio_recomputed_to_reported": ratio,
        "error_pct": error_pct,
        "discrepancy_class": _classify_error(error_pct),
    }


def _spectral_row(
    master_row: pd.Series,
    *,
    component: str,
    period: float,
    reported: float,
    recomputed: float,
) -> dict[str, Any]:
    ratio = recomputed / reported if _finite_nonzero(reported) else math.nan
    error_pct = abs(recomputed - reported) / abs(reported) * 100.0 if _finite_nonzero(reported) else math.nan
    return {
        "RecordID": master_row.get("RecordID", ""),
        "EventID": master_row.get("EventID", ""),
        "StationID": master_row.get("StationID", ""),
        "component": component,
        "period": period,
        "reported_source": "flatfile",
        "reported_column": f"PSa_g_{component}",
        "reported_psa_g": reported,
        "recomputed_source": "08_database_time_lag_corrected_reprocessing",
        "recomputed_psa_g": recomputed,
        "ratio_recomputed_to_reported": ratio,
        "error_pct": error_pct,
        "discrepancy_class": _classify_error(error_pct),
    }


def _summary_by_record_component(intensity_df: pd.DataFrame, spectral_df: pd.DataFrame) -> pd.DataFrame:
    scalar = intensity_df.rename(columns={"intensity": "metric_label"})[
        ["RecordID", "EventID", "StationID", "component", "metric_label", "error_pct"]
    ].copy()
    spectral = spectral_df.assign(metric_label="PSa")[
        ["RecordID", "EventID", "StationID", "component", "metric_label", "error_pct"]
    ].copy()
    combined = pd.concat([scalar, spectral], ignore_index=True)
    return (
        combined.groupby(["RecordID", "EventID", "StationID", "component"], dropna=False)["error_pct"]
        .agg(mean_error_pct="mean", median_error_pct="median", max_error_pct="max", n_comparisons="count")
        .reset_index()
    )


def _summary_by_intensity(intensity_df: pd.DataFrame) -> pd.DataFrame:
    return (
        intensity_df.groupby(["intensity", "component"], dropna=False)["error_pct"]
        .agg(mean_error_pct="mean", median_error_pct="median", max_error_pct="max", n="count")
        .reset_index()
    )


def _summary_by_period(spectral_df: pd.DataFrame) -> pd.DataFrame:
    return (
        spectral_df.groupby("period", dropna=False)["error_pct"]
        .agg(mean_error_pct="mean", median_error_pct="median", max_error_pct="max", n="count")
        .reset_index()
        .sort_values("period")
    )


def _write_figures(
    fig_dir: Path,
    csv_fig_dir: Path,
    intensity_df: pd.DataFrame,
    spectral_df: pd.DataFrame,
    by_period: pd.DataFrame,
    by_record: pd.DataFrame,
) -> None:
    for intensity in ["PGA", "PGV", "CAV", "Tm"]:
        subset = intensity_df[intensity_df["intensity"] == intensity].copy()
        if subset.empty:
            continue
        subset.to_csv(csv_fig_dir / f"scatter_{intensity}_source.csv", index=False)
        _scatter_reported_vs_recomputed(
            subset["reported_value"],
            subset["recomputed_value"],
            fig_dir / f"scatter_{intensity}.png",
            title=f"{intensity} flatfile vs recomputed",
            xlabel=f"Flatfile {intensity}",
            ylabel=f"Recomputed {intensity}",
        )
    spectral_df.to_csv(csv_fig_dir / "scatter_PSa_source.csv", index=False)
    if not spectral_df.empty:
        _scatter_reported_vs_recomputed(
            spectral_df["reported_psa_g"],
            spectral_df["recomputed_psa_g"],
            fig_dir / "scatter_PSa.png",
            title="PSa flatfile vs recomputed",
            xlabel="Flatfile PSa (g)",
            ylabel="Recomputed PSa (g)",
            log_scale=True,
            point_size=4,
            alpha=0.25,
        )
    by_period.to_csv(csv_fig_dir / "error_vs_Tn_source.csv", index=False)
    if not by_period.empty:
        plt.figure(figsize=(8, 4.5))
        plt.plot(by_period["period"], by_period["mean_error_pct"], "o-", linewidth=1.0, markersize=3)
        plt.xscale("log")
        plt.xlabel("Period Tn (s)")
        plt.ylabel("Mean absolute error (%)")
        plt.title("Mean spectral error by period")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "error_vs_Tn.png", dpi=180)
        plt.close()
    by_record.to_csv(csv_fig_dir / "error_by_record_component_source.csv", index=False)
    if not by_record.empty:
        labels = by_record["RecordID"].astype(str) + " " + by_record["component"].astype(str)
        plt.figure(figsize=(10, 4.8))
        plt.bar(labels, by_record["mean_error_pct"])
        plt.xticks(rotation=75, ha="right", fontsize=7)
        plt.ylabel("Mean absolute error (%)")
        plt.title("Mean error by record-component")
        plt.tight_layout()
        plt.savefig(fig_dir / "error_by_record_component.png", dpi=180)
        plt.close()


def _scatter_reported_vs_recomputed(
    x: pd.Series,
    y: pd.Series,
    path: Path,
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    log_scale: bool = False,
    point_size: int = 22,
    alpha: float = 0.75,
) -> None:
    x_arr = pd.to_numeric(x, errors="coerce")
    y_arr = pd.to_numeric(y, errors="coerce")
    finite = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0) & (y_arr > 0)
    plt.figure(figsize=(6, 6))
    plt.scatter(x_arr[finite], y_arr[finite], s=point_size, alpha=alpha)
    if finite.any():
        limit = float(max(x_arr[finite].max(), y_arr[finite].max()))
        floor = float(min(x_arr[finite].min(), y_arr[finite].min())) if log_scale else 0.0
        if limit > floor:
            plt.plot([floor, limit], [floor, limit], "k--", linewidth=0.8)
    if log_scale:
        plt.xscale("log")
        plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def _write_08_audit(out_dir: Path, processing: dict[str, Any], reference_path: Path) -> None:
    snr = processing.get("snr", {})
    flc_diag = processing.get("flc_diagnostics", {})
    filter_cfg = processing.get("filter", {})
    baseline = processing.get("baseline", {})
    demean = processing.get("demean", {})
    padding = processing.get("padding", {})
    integration = processing.get("integration", {})
    intensity = processing.get("intensity_measures", {})
    lines = [
        "# Milestone 3A audit of processing reference 08",
        "",
        "Reference audited:",
        "- `outputs/08_database_replication_comparison/`",
        f"- `{_relative_or_str(reference_path)}`",
        "- `outputs/08_database_replication_comparison/database_replication_comparison_report.md`",
        "- `scripts/validation/18_make_database_replication_comparison.py`",
        "- `src/filtering_effect/replication/database_replication_comparison.py`",
        "- `src/filtering_effect/replication/trace_scope_audit.py`",
        "- `src/filtering_effect/replication/flc_impact_metrics.py`",
        "",
        "Exact 08 signal-processing parameters used in this Milestone 3A run:",
        f"- Demean/detrend step: `remove_mean_before_filter = {demean.get('remove_mean_before_filter')}`.",
        f"- SNR threshold: `{snr.get('threshold')}`.",
        f"- SNR smoothing: `{snr.get('smoothing_method', snr.get('smoothing'))}`.",
        f"- Konno-Ohmachi `b`: `{snr.get('konno_ohmachi_b')}`.",
        f"- Use smoothed SNR for f_lc diagnostics: `{snr.get('use_smoothed_snr_for_flc')}`.",
        f"- Minimum f_lc: `{snr.get('flc_min_hz')}` Hz.",
        f"- FLC diagnostic taper options: `{flc_diag.get('taper_options')}`.",
        f"- FLC diagnostic zero-padding options: `{flc_diag.get('zero_padding_options')}`.",
        f"- Filter: `{filter_cfg.get('type')}`, order `{filter_cfg.get('order')}`, implementstion `{filter_cfg.get('implementstion')}`, acausal `{filter_cfg.get('acausal')}`.",
        f"- Filter cutoffs in final 08 candidate: H5-reported `f_lc` and `f_hc` per component.",
        f"- Baseline: enabled `{baseline.get('enabled')}`, polynomial order `{baseline.get('polynomial_order')}`, constrained constant/linear `{baseline.get('constrain_constant_and_linear_terms_to_zero')}`.",
        f"- Padding: enabled `{padding.get('enabled')}`, mode `{padding.get('mode')}`, seconds `{padding.get('n_seconds')}`.",
        f"- Integration: `{integration.get('method')}`, initial velocity `{integration.get('initial_velocity')}`, initial displacement `{integration.get('initial_displacement')}`.",
        f"- Intensity gravity: `{intensity.get('gravity_m_s2')}` m/s2.",
        "- Full parameter copy written to `logs/processing_reference_08_exact.yaml`.",
        "",
        "Extracted processing contract:",
        "- Time-series reading: H5 `Unprocessed_data` N/E/Z acceleration is the raw input; H5 `Processed_data` acceleration, velocity and displacement are reference signals.",
        "- Units: config declares acceleration in `m/s^2`, velocity in `m/s`, displacement in `m`; this run applies no dynamic per-record unit scaling.",
        "- Windows: the initial 08 candidate starts the raw segment at H5 `NoiseStart` and follows the exact H5 `Processed_data` time vector; Milestone 3A then applies to component-wise lag correction to the raw-window start when the candidate content is shifted relative to H5 `Processed_data`.",
        "- Baseline correction: constrained polynomial baseline correction, order 6, with constant and linear terms constrained to zero.",
        "- Taper: no taper is applied in the final database-time-common time-series processing path.",
        "- Padding: no effective padding is applied for the final 08 candidate.",
        "- Filters: frequency-domain Butterworth bandpass, order 4, using H5-reported `f_lc` and `f_hc` for each component.",
        "- Integration: cumulative trapezoid inside `apply_polynomial_baseline_correction`, with zero initial velocity and displacement.",
        "- Intensities: computed from the 08-style acceleration, velocity and displacement arrays using `compute_intensity_set`.",
        "- Spectra: 5 percent damped pseudo-spectral acceleration is computed on the flatfile `Tn` periods from the same 08-style acceleration array.",
        "- Column naming: reported scalar columns are `PGA_g_*`, `PGV_cms_*`, `CAV_ms_*`, `Tm_sec_*`; reported spectral columns are `PSa_g_*`.",
        "- Output structure: aggregate CSVs, Markdown reports, figures, figure CSV sources, logs and run metadata stay under `outputs/12_hito_3a_small_batch_validation/`.",
        "",
        "Differences from the older Milestone 3A script:",
        "- The fixed record list was replaced by strict eligibility checks.",
        "- The SNR-recomputed low-cut path was not used for final time-series processing.",
        "- The final comparison uses the 08 `database_time_common` candidate with the raw-window start corrected by acceleration cross-correlation against H5 `Processed_data` when needed; signal-processing parameters are unchanged.",
        "- The runtime `processing` section is copied verbatim from the 08 `effective_config.yaml`; current project processing defaults are not used for signal processing.",
        "- Per-component lag corrections are written to `logs/database_time_lag_corrections.csv`.",
    ]
    (out_dir / "hito3a_processing_08_audit.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_readme(
    out_dir: Path,
    n_records: int,
    n_excluded: int,
    n_08_figures: int,
    lag_corrections: pd.DataFrame,
) -> None:
    n_corrected = int(lag_corrections["applied_correction_boolean"].astype(bool).sum()) if not lag_corrections.empty else 0
    lines = [
        "# Milestone 3A Small Batch Validation",
        "",
        f"Accepted records: {n_records}.",
        f"Excluded or legacy-invalid cases documented: {n_excluded}.",
        f"08-style database replication figures: {n_08_figures}.",
        f"Lag-corrected record-components: {n_corrected}.",
        "",
        "The time-series processing uses the exact `08` signal-processing parameters via the `database_time_common` candidate, with raw-window start corrections logged in `logs/database_time_lag_corrections.csv` when the candidate is shifted relative to H5 `Processed_data`.",
        "Figures matching `08` are written to `figures/png`, `figures/pdf`, `figures/svg`, with captions in `captions/`.",
        "No source HDF5, flatfiles, raw data or historical outputs are modified.",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_report(
    out_dir: Path,
    manifest: pd.DataFrame,
    excluded_rows: list[dict[str, Any]],
    intensity_df: pd.DataFrame,
    spectral_df: pd.DataFrame,
    by_record: pd.DataFrame,
    by_intensity: pd.DataFrame,
    by_period: pd.DataFrame,
    figure_manifest: pd.DataFrame,
    lag_corrections: pd.DataFrame,
) -> None:
    scalar_counts = intensity_df["discrepancy_class"].value_counts().sort_index() if not intensity_df.empty else pd.Series(dtype=int)
    spectral_counts = spectral_df["discrepancy_class"].value_counts().sort_index() if not spectral_df.empty else pd.Series(dtype=int)
    n_lag_corrected = int(lag_corrections["applied_correction_boolean"].astype(bool).sum()) if not lag_corrections.empty else 0
    max_abs_offset = (
        float(pd.to_numeric(lag_corrections["raw_start_offset_seconds"], errors="coerce").abs().max())
        if not lag_corrections.empty
        else math.nan
    )
    lines = [
        "# Milestone 3A validation report",
        "",
        "## Scope",
        "Small-batch validation with strict record selection and 08-style signal-processing parameters.",
        "",
        "## Accepted Records",
        f"- Records accepted: {len(manifest)}",
        f"- Components per record: {','.join(COMPONENTS)}",
        f"- Scalar comparisons: {len(intensity_df)}",
        f"- Spectral ordinates: {len(spectral_df)}",
        f"- Exclusions documented: {len(excluded_rows)}",
        f"- 08-style figures generated: {len(figure_manifest)}",
        "",
        "## Processing",
        "The recomputed signals use the exact `processing` section from `outputs/08_database_replication_comparison/effective_config.yaml`. The final signal candidate is `database_time_common`: raw acceleration is sampled on the exact H5 `Processed_data` time grid, filtered with H5-reported `f_lc`/`f_hc`, baseline-corrected with the constrained order-6 polynomial flow, and integrated to velocity/displacement by the existing baseline kernel.",
        f"The raw-window start is corrected per component when acceleration cross-correlation detects to content lag against H5 `Processed_data`; corrected components: `{n_lag_corrected}`, maximum absolute start offset: `{_fmt_optional(max_abs_offset)} s`. Full audit: `logs/database_time_lag_corrections.csv`.",
        "",
        "## Discrepancy Classes",
        "- `close`: error <= 5 percent",
        "- `moderate`: 5 < error <= 20 percent",
        "- `large`: error > 20 percent",
        "- `not_comparable`: non-finite reported or recomputed value",
        "",
        "Scalar discrepancy counts:",
        _counts_markdown(scalar_counts),
        "",
        "Spectral discrepancy counts:",
        _counts_markdown(spectral_counts),
        "",
        "## Worst Record-Components",
        by_record.sort_values("mean_error_pct", ascending=False).head(10).to_markdown(index=False),
        "",
        "## Scalar Error Summary",
        by_intensity.to_markdown(index=False),
        "",
        "## Worst Spectral Periods",
        by_period.sort_values("mean_error_pct", ascending=False).head(10).to_markdown(index=False),
        "",
        "## Outputs",
        "- `hito3a_record_manifest.csv`",
        "- `hito3a_excluded_cases.csv`",
        "- `hito3a_processing_08_audit.md`",
        "- `hito3a_intensity_comparison_all.csv`",
        "- `hito3a_spectral_comparison_all.csv`",
        "- `hito3a_error_summary_by_record.csv`",
        "- `hito3a_error_summary_by_intensity.csv`",
        "- `hito3a_error_summary_by_period.csv`",
        "- `figures/` with `figures/csv/` source tables",
        "- `figures/png/`, `figures/pdf/`, `figures/svg/` with 08-style database replication figures",
        "- `captions/`",
        "- `database_replication_figure_manifest.csv`",
        "- `tables/` with 08-style database replication comparison inputs",
        "- `logs/database_time_lag_corrections.csv`",
        "- `logs/`",
    ]
    (out_dir / "hito3a_validation_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _availability_pivots(availability_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = availability_df[
        (_bool_series(availability_df["exists"]))
        & (_bool_series(availability_df["is_valid_timeseries"]))
        & (~_bool_series(availability_df["is_placeholder"]))
    ].copy()
    valid["key"] = (
        valid["processing_state"].astype(str)
        + "_"
        + valid["component"].astype(str)
        + "_"
        + valid["signal_type"].astype(str)
    )
    signal_counts = valid.pivot_table(index="h5_filename", columns="key", values="n_samples", aggfunc="size", fill_value=0)
    processed_acc = availability_df[
        (availability_df["processing_state"].astype(str) == "processed")
        & (availability_df["signal_type"].astype(str) == "acc")
    ].copy()
    processed_acc["abs_max"] = pd.to_numeric(processed_acc["abs_max"], errors="coerce")
    processed_acc_absmax = processed_acc.pivot_table(
        index="h5_filename",
        columns="component",
        values="abs_max",
        aggfunc="first",
    )
    return signal_counts, processed_acc_absmax


def _validate_flatfile_values(flat_data: dict[str, Any], reasons: list[str], missing: list[str]) -> None:
    required_scalars = [f"{name}_{component}" for component in COMPONENTS for name in ["PGA", "PGV", "CAV", "Tm"]]
    for key in required_scalars:
        value = _safe_float(flat_data.get(key))
        if not np.isfinite(value) or value == -999:
            reasons.append("missing_or_invalid_flatfile_scalar")
            missing.append(key)
    tn = _valid_vector(flat_data.get("Tn"), positive=True)
    if tn is None:
        reasons.append("missing_or_invalid_flatfile_spectral_vector")
        missing.append("Tn")
        return
    for component in COMPONENTS:
        values = _valid_vector(flat_data.get(f"PSa_{component}"), positive=True)
        if values is None or len(values) != len(tn):
            reasons.append("missing_or_invalid_flatfile_spectral_vector")
            missing.append(f"PSa_{component}")


def _write_exclusions(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "RecordID",
        "EventID",
        "StationID",
        "reason_excluded",
        "missing_or_invalid_field",
        "action_taken",
        "path_removed_if_applicable",
    ]
    df = pd.DataFrame(rows)
    if df.empty:
        df = pd.DataFrame(columns=columns)
    df.reindex(columns=columns).drop_duplicates().to_csv(out_dir / "hito3a_excluded_cases.csv", index=False)


def _exclusion_row(
    row: Any,
    *,
    reason: str,
    missing_or_invalid_field: str,
    action_taken: str,
    path_removed: str,
) -> dict[str, Any]:
    if row is None:
        return {
            "RecordID": "",
            "EventID": "",
            "StationID": "",
            "reason_excluded": reason,
            "missing_or_invalid_field": missing_or_invalid_field,
            "action_taken": action_taken,
            "path_removed_if_applicable": path_removed,
        }
    getter = row.get if hasattr(row, "get") else lambda key, default="": getattr(row, key, default)
    return {
        "RecordID": getter("RecordID", ""),
        "EventID": getter("EventID", ""),
        "StationID": getter("StationID", ""),
        "reason_excluded": reason,
        "missing_or_invalid_field": missing_or_invalid_field,
        "action_taken": action_taken,
        "path_removed_if_applicable": path_removed,
    }


def _numeric_metadata_fields() -> list[str]:
    fields = ["Mw", "dt_h5", "df_h5", "tP_rec_h5", "tS_rec_h5", "S_end_h5", "NoiseStart_h5", "CodaStart_h5", "CodaEnd_h5"]
    for component in COMPONENTS:
        fields.extend(
            [
                f"f_lc_{component}_h5",
                f"f_hc_{component}_h5",
                f"PGA_g_{component}",
                f"PGV_cms_{component}",
                f"CAV_ms_{component}",
                f"Tm_sec_{component}",
            ]
        )
    return fields


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _write_yaml(value: Any, path: Path) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _relative_or_str(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _valid_vector(value: Any, *, positive: bool) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    out: list[float] = []
    for item in value:
        number = _safe_float(item)
        if not np.isfinite(number) or number == -999:
            return None
        if positive and number <= 0:
            return None
        out.append(number)
    return out


def _lookup_pivot(pivot: pd.DataFrame, row_key: str, column_key: str) -> float:
    if row_key not in pivot.index or column_key not in pivot.columns:
        return math.nan
    return _safe_float(pivot.loc[row_key, column_key])


def _array(value: Any) -> np.ndarray:
    return np.asarray(value if value is not None else [], dtype=float)


def _first(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr[0]) if arr.size else math.nan


def _last(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr[-1]) if arr.size else math.nan


def _duration(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr[-1] - arr[0]) if arr.size >= 2 else math.nan


def _median_dt(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(np.median(np.diff(arr))) if arr.size >= 2 else math.nan


def _same_time_vector(a: np.ndarray, b: np.ndarray) -> bool:
    left = np.asarray(a, dtype=float)
    right = np.asarray(b, dtype=float)
    return bool(left.size == right.size and left.size > 0 and np.allclose(left, right, rtol=0.0, atol=1.0e-9))


def _first_finite(*values: Any) -> float:
    for value in values:
        number = _safe_float(value)
        if np.isfinite(number):
            return number
    return math.nan


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text == "" or text == "-999" or text.lower() == "nan"


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes"}


def _bool_series(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


def _finite_nonzero(value: Any) -> bool:
    number = _safe_float(value)
    return bool(np.isfinite(number) and number != 0)


def _classify_error(error_pct: float) -> str:
    if not np.isfinite(_safe_float(error_pct)):
        return "not_comparable"
    if error_pct <= 5.0:
        return "close"
    if error_pct <= 20.0:
        return "moderate"
    return "large"


def _flatfile_column(intensity: str, component: str) -> str:
    return {
        "PGA": f"PGA_g_{component}",
        "PGV": f"PGV_cms_{component}",
        "CAV": f"CAV_ms_{component}",
        "Tm": f"Tm_sec_{component}",
    }[intensity]


def _counts_markdown(counts: pd.Series) -> str:
    if counts.empty:
        return "- No rows."
    return "\n".join(f"- `{index}`: {int(value)}" for index, value in counts.items())


def _fmt_optional(value: Any) -> str:
    number = _safe_float(value)
    return f"{number:.6g}" if np.isfinite(number) else "nan"


if __name__ == "__main__":
    run_validation()
