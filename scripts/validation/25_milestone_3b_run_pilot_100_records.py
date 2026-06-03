"""Milestone 3B — Pilot estratificado (~100 records reales).

Replica exactly the processing of the flujo 08 (database_time_common)
sobre the records pre-selected in selected_pilot_100.csv, comforndo
intensities and spectra reported vs recomputeds.

Output: outputs/14_hito_3b_pilot_100_records/
"""

from __future__ import annotations

import argparse
import math
import time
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
from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.io.h5_reader import get_h5_record_summary, read_all_available_signals
from filtering_effect.processing.intensities import compute_intensity_set
from filtering_effect.processing.response_spectra import compute_pseudo_spectral_acceleration
from filtering_effect.replication.database_replication_comparison import build_lag_corrected_candidate_from_arrays
from filtering_effect.replication.flatfile_intensity_mapping import (
    extract_flatfile_intensities_for_record,
    compare_record_intensities,
)

COMPONENTS = ["N", "E", "Z"]
SIGNAL_KEYS_REQUIRED = (
    [f"raw_{c}_acc" for c in COMPONENTS]
    + [f"processed_{c}_acc" for c in COMPONENTS]
)
UNIT_CONSISTENCY_TOLERANCE = 0.25
GRAVITY_SI = 9.80665  # m/s² — canonical flow always operates in SI units


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 3B: pilot estratificado ~100 records.")
    parser.add_argument("--pilot-csv", default="data/index/selected_pilot_100.csv")
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--availability-summary", default="data/index/h5_signal_availability_summary.csv")
    parser.add_argument("--output-dir", default="outputs/14_hito_3b_pilot_100_records")
    parser.add_argument(
        "--processing-reference-config",
        default="outputs/08_database_replication_comparison/effective_config.yaml",
    )
    parser.add_argument("--unit-consistency-tolerance", type=float, default=UNIT_CONSISTENCY_TOLERANCE)
    add_config_arguments(parser)
    return parser.parse_args()


def run_pilot() -> None:
    t0_total = time.monotonic()
    args = parse_args()
    config = load_config_from_args(args)

    ref_path = _project_path(args.processing_reference_config)
    config = _apply_08_processing_reference(config, ref_path)
    config["processing"]["use_database_time_common"] = True

    out_dir = _project_path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_csv_dir = fig_dir / "csv"
    log_dir = out_dir / "logs"
    for d in [out_dir, fig_dir, fig_csv_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)

    pilot_path = _project_path(args.pilot_csv)
    master_path = _project_path(args.master_index)
    avail_path = _project_path(args.availability_summary)

    print("Loading data index files...")
    pilot_df = pd.read_csv(pilot_path, low_memory=False)
    master_df = pd.read_csv(master_path, low_memory=False)
    availability_df = pd.read_csv(avail_path, low_memory=False)

    print("Loading flatfiles...")
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_records = flatfiles["records"]
    flat_lookup = {str(row.RecordID): row for row in flat_records.itertuples(index=False)}

    signal_counts, processed_acc_absmax = _build_availability_pivots(availability_df)

    # Merge pilot with master to get complete metadata
    pilot_ids = set(pilot_df["RecordID"].astype(str))
    candidates = master_df[master_df["RecordID"].astype(str).isin(pilot_ids)].copy()

    print(f"Pilot candidates: {len(candidates)} records")

    # Apply strict exclusion criteria
    accepted_rows: list[dict[str, Any]] = []
    excluded_rows: list[dict[str, Any]] = []
    selection_log: list[dict[str, Any]] = []

    for _, row in candidates.iterrows():
        is_valid, fields, checks = _evaluate_candidate(
            row,
            flat_lookup.get(str(row.get("RecordID"))),
            signal_counts,
            processed_acc_absmax,
            unit_consistency_tolerance=args.unit_consistency_tolerance,
        )
        selection_log.append(checks)
        if is_valid:
            accepted_rows.append(row.to_dict())
        else:
            excluded_rows.append(
                _exclusion_row(
                    row,
                    reason=";".join(sorted(set(fields["reasons"]))),
                    missing_or_invalid_field=";".join(sorted(set(fields["missing"]))),
                    action_taken="not_processed_this_run",
                    path_removed="",
                )
            )

    print(f"Accepted: {len(accepted_rows)} | Excluded: {len(excluded_rows)}")

    # Process each accepted record
    all_scalar: list[dict[str, Any]] = []
    all_spectral: list[dict[str, Any]] = []
    run_status: list[dict[str, Any]] = []
    failure_log: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    h5_config = {
        "component_labels": COMPONENTS,
        "signal_units_assumed": {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    }

    for rec_dict in accepted_rows:
        record_id = str(rec_dict["RecordID"])
        h5_path = Path(str(rec_dict.get("h5_path", "")))
        if not h5_path.exists():
            h5_path = PROJECT_ROOT / "data" / "h5" / h5_path.name

        flat_row = flat_lookup.get(record_id)
        flatfile_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))

        t_rec_start = time.monotonic()
        try:
            summary = get_h5_record_summary(h5_path, h5_config=h5_config)
            signals = read_all_available_signals(h5_path, h5_config=h5_config)
        except Exception as exc:
            failure_log.append({"RecordID": record_id, "stage": "h5_read", "error": str(exc)})
            run_status.append({"RecordID": record_id, "status": "FAILED_H5_READ", "components_ok": 0, "error": str(exc)})
            runtime_rows.append({"RecordID": record_id, "elapsed_s": time.monotonic() - t_rec_start, "status": "FAILED"})
            print(f"  FAILED {record_id} (H5 read): {exc!s:.80}")
            continue

        # Filter/window metadata comes from master_record_index (suffix _h5),
        # not from the H5 file itself (those fields are often NaN in raw H5).
        noise_start = _safe_float(rec_dict.get("NoiseStart_h5"))
        # Without timing_metadata_keys in h5_config, the reader creates synthetic
        # time as sample indices [0, 1, ..., N-1]. Multiply by dt_h5 to get seconds.
        dt_h5 = _safe_float(rec_dict.get("dt_h5"))

        components_ok = 0
        components_requiring_review: list[str] = []
        flatfile_tn = flatfile_data.get("Tn")
        recomputed_data: dict[str, Any] = {}
        if flatfile_tn is not None:
            recomputed_data["Tn"] = np.array(flatfile_tn)

        for comp in COMPONENTS:
            raw_key = f"raw_{comp}_acc"
            ref_key = f"processed_{comp}_acc"
            if raw_key not in signals or ref_key not in signals:
                components_requiring_review.append(comp)
                continue

            raw_vals = signals[raw_key]["values"]
            ref_vals = signals[ref_key]["values"]

            raw_absmax = np.abs(raw_vals).max()
            ref_absmax = np.abs(ref_vals).max()
            ratio_raw_ref = raw_absmax / ref_absmax if ref_absmax > 0 else 1.0
            flat_pga_comp = float(flatfile_data.get(f"PGA_{comp}") or 0.0)
            if ratio_raw_ref < 0.05:
                raw_acc = raw_vals * GRAVITY_SI   # g → m/s²
            elif ref_absmax > 0 and flat_pga_comp > 0:
                rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
                rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
                raw_acc = raw_vals if rel_mps2 < rel_cmps2 else raw_vals / 100.0
            else:
                raw_acc = raw_vals / 100.0        # cm/s² → m/s²

            raw_time = signals[raw_key]["time"] * dt_h5    # sample index → seconds
            ref_time = signals[ref_key]["time"] * dt_h5    # sample index → seconds
            if ref_absmax > 0 and flat_pga_comp > 0:
                rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
                rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
                ref_acc = ref_vals if rel_mps2 < rel_cmps2 else ref_vals / 100.0
            else:
                ref_acc = ref_vals / 100.0
            flc = _safe_float(rec_dict.get(f"f_lc_{comp}_h5"))
            fhc = _safe_float(rec_dict.get(f"f_hc_{comp}_h5"))

            try:
                candidate, cand_status = build_lag_corrected_candidate_from_arrays(
                    raw_time, raw_acc, ref_time, ref_acc,
                    noise_start=noise_start, flc=flc, fhc=fhc, config=config,
                )
            except Exception as exc:
                failure_log.append({"RecordID": record_id, "stage": f"canonical_{comp}", "error": str(exc)})
                components_requiring_review.append(comp)
                continue

            if not candidate:
                failure_log.append({"RecordID": record_id, "stage": f"canonical_{comp}", "error": cand_status})
                components_requiring_review.append(comp)
                continue

            try:
                intensities = compute_intensity_set(
                    time=candidate["time"],
                    acc=candidate["acc"],
                    vel=candidate["vel"],
                    dis=candidate["dis"],
                    gravity=GRAVITY_SI,
                )
            except Exception as exc:
                failure_log.append({"RecordID": record_id, "stage": f"compute_intensity_set_{comp}", "error": str(exc)})
                components_requiring_review.append(comp)
                continue

            # Canonical units: acc in m/s², vel in m/s, dis in m
            # Flatfile: PGA in g, PGV in cm/s, CAV in m/s, Tm in s
            recomputed_data[f"PGA_{comp}"] = intensities.pga / GRAVITY_SI
            recomputed_data[f"PGV_{comp}"] = (intensities.pgv * 100.0) if intensities.pgv is not None else -999.0
            recomputed_data[f"PGD_{comp}"] = intensities.pgd if intensities.pgd is not None else -999.0
            recomputed_data[f"CAV_{comp}"] = intensities.cav
            recomputed_data[f"Arias_{comp}"] = intensities.arias_intensity
            recomputed_data[f"Tm_{comp}"] = intensities.mean_period if intensities.mean_period is not None else -999.0

            if flatfile_tn is not None and len(flatfile_tn) > 0:
                try:
                    psa = compute_pseudo_spectral_acceleration(
                        time=candidate["time"],
                        acc=candidate["acc"],
                        periods=np.array(flatfile_tn),
                        damping=0.05,
                    )
                    recomputed_data[f"PSa_{comp}"] = np.asarray(psa) / GRAVITY_SI
                except Exception as exc:
                    failure_log.append({"RecordID": record_id, "stage": f"compute_psa_{comp}", "error": str(exc)})

            components_ok += 1

        # All values already in flatfile units — conversion factors are all 1.0
        conversion = {f"PGA_{c}": 1.0 for c in COMPONENTS}
        conversion.update({f"PSa_{c}": 1.0 for c in COMPONENTS})
        conversion.update({f"PGV_{c}": 1.0 for c in COMPONENTS})
        conversion.update({f"CAV_{c}": 1.0 for c in COMPONENTS})

        try:
            comparison = compare_record_intensities(recomputed_data, flatfile_data, conversion)
        except Exception as exc:
            failure_log.append({
                "RecordID": record_id,
                "stage": "compare_record_intensities",
                "error": str(exc),
            })
            run_status.append({
                "RecordID": record_id,
                "status": "FAILED_COMPARISON",
                "components_ok": components_ok,
                "error": str(exc),
            })
            runtime_rows.append({
                "RecordID": record_id,
                "elapsed_s": time.monotonic() - t_rec_start,
                "status": "FAILED",
            })
            print(f"  FAILED comparison {record_id}: {exc}")
            continue

        for key, metrics in comparison.items():
            if isinstance(metrics, dict) and "ratio" in metrics:
                component = key.split("_")[-1] if "_" in key else ""
                all_scalar.append({
                    "RecordID": record_id,
                    "intensity_key": key,
                    "component": component,
                    "flatfile_value": metrics.get("flatfile"),
                    "recomputed_converted": metrics.get("recomputed_converted"),
                    "ratio": metrics.get("ratio"),
                    "error_pct": metrics.get("error_pct"),
                    "TectonicType": rec_dict.get("TectonicType", ""),
                    "Mw": _safe_float(rec_dict.get("Mw")),
                    "Rrup_km": _safe_float(rec_dict.get("Rrup_km_")),
                    "Repi_km": _safe_float(rec_dict.get("Repi_km_")),
                    "f_lc": _safe_float(rec_dict.get(f"f_lc_{component}_h5")),
                    "f_hc": _safe_float(rec_dict.get(f"f_hc_{component}_h5")),
                    "Samp_Rate_Hz": _safe_float(rec_dict.get("Samp_Rate_Hz_")),
                    "StationID": rec_dict.get("StationID", ""),
                })
            elif isinstance(metrics, pd.DataFrame):
                df_spec = metrics.copy()
                df_spec["RecordID"] = record_id
                df_spec["intensity_key"] = key
                component = key.split("_")[-1] if "_" in key else ""
                df_spec["component"] = component
                df_spec["TectonicType"] = rec_dict.get("TectonicType", "")
                df_spec["Mw"] = _safe_float(rec_dict.get("Mw"))
                df_spec["Rrup_km"] = _safe_float(rec_dict.get("Rrup_km_"))
                df_spec["f_lc"] = _safe_float(rec_dict.get(f"f_lc_{component}_h5"))
                df_spec["f_hc"] = _safe_float(rec_dict.get(f"f_hc_{component}_h5"))
                df_spec["Samp_Rate_Hz"] = _safe_float(rec_dict.get("Samp_Rate_Hz_"))
                all_spectral.append(df_spec)

        record_status = "OK" if components_ok > 0 and not components_requiring_review else (
            "PARTIAL" if components_ok > 0 else "FAILED_ALL_COMPONENTS"
        )
        run_status.append({
            "RecordID": record_id,
            "status": record_status,
            "components_ok": components_ok,
            "components_requiring_review": ";".join(components_requiring_review),
            "error": "",
        })

        elapsed = time.monotonic() - t_rec_start
        runtime_rows.append({
            "RecordID": record_id,
            "elapsed_s": round(elapsed, 3),
            "status": record_status,
        })

        manifest_rows.append({
            "RecordID": record_id,
            "EventID": rec_dict.get("EventID", ""),
            "StationID": rec_dict.get("StationID", ""),
            "TectonicType": rec_dict.get("TectonicType", ""),
            "Mw": _safe_float(rec_dict.get("Mw")),
            "Rrup_km": _safe_float(rec_dict.get("Rrup_km_")),
            "Repi_km": _safe_float(rec_dict.get("Repi_km_")),
            "Samp_Rate_Hz": _safe_float(rec_dict.get("Samp_Rate_Hz_")),
            "f_lc_N": _safe_float(rec_dict.get("f_lc_N_h5")),
            "f_lc_E": _safe_float(rec_dict.get("f_lc_E_h5")),
            "f_lc_Z": _safe_float(rec_dict.get("f_lc_Z_h5")),
            "f_hc_N": _safe_float(rec_dict.get("f_hc_N_h5")),
            "f_hc_E": _safe_float(rec_dict.get("f_hc_E_h5")),
            "f_hc_Z": _safe_float(rec_dict.get("f_hc_Z_h5")),
            "dt_h5": _safe_float(rec_dict.get("dt_h5")),
            "processing_status": record_status,
            "components_ok": components_ok,
            "unit_scale_applied": 1.0,
        })

        print(f"  OK {record_id} ({components_ok}/3 components, {elapsed:.1f}s)")

    # ------------------------------------------------------------------
    # Assemble DataFrames
    # ------------------------------------------------------------------
    df_scalars = pd.DataFrame(all_scalar) if all_scalar else pd.DataFrame()
    df_spectral = pd.concat(all_spectral, ignore_index=True) if all_spectral else pd.DataFrame()
    df_manifest = pd.DataFrame(manifest_rows)
    df_run_status = pd.DataFrame(run_status)
    df_failure = pd.DataFrame(failure_log) if failure_log else pd.DataFrame(columns=["RecordID", "stage", "error"])
    df_runtime = pd.DataFrame(runtime_rows)

    # ------------------------------------------------------------------
    # Error summaries
    # ------------------------------------------------------------------
    by_record = _summary_by_record(df_scalars, df_spectral)
    by_component = _summary_by_component(df_scalars)
    by_intensity = _summary_by_intensity(df_scalars)
    by_period = _summary_by_period(df_spectral)

    # ------------------------------------------------------------------
    # Write CSVs
    # ------------------------------------------------------------------
    df_manifest.to_csv(out_dir / "hito3b_record_manifest.csv", index=False)
    _write_excluded(out_dir, excluded_rows)
    df_run_status.to_csv(out_dir / "hito3b_run_status_by_record.csv", index=False)
    df_scalars.to_csv(out_dir / "hito3b_intensity_comparison_all.csv", index=False)
    df_spectral.to_csv(out_dir / "hito3b_spectral_comparison_all.csv", index=False)
    df_failure.to_csv(out_dir / "hito3b_failure_log.csv", index=False)
    df_runtime.to_csv(out_dir / "hito3b_runtime_summary.csv", index=False)
    by_record.to_csv(out_dir / "hito3b_error_summary_by_record.csv", index=False)
    by_component.to_csv(out_dir / "hito3b_error_summary_by_component.csv", index=False)
    by_intensity.to_csv(out_dir / "hito3b_error_summary_by_intensity.csv", index=False)
    by_period.to_csv(out_dir / "hito3b_error_summary_by_period.csv", index=False)
    pd.DataFrame(selection_log).to_csv(log_dir / "selection_checks.csv", index=False)

    # Save processing reference for reproducibility
    _write_yaml(config["processing"], log_dir / "processing_reference_08_exact.yaml")

    # ------------------------------------------------------------------
    # Figures
    # ------------------------------------------------------------------
    _write_figures(fig_dir, fig_csv_dir, df_scalars, df_spectral, by_period)

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------
    t_total = time.monotonic() - t0_total
    _write_report(
        out_dir,
        df_manifest,
        excluded_rows,
        df_scalars,
        df_spectral,
        by_record,
        by_intensity,
        by_period,
        by_component,
        df_run_status,
        runtime_elapsed_total=t_total,
    )

    _write_readme(out_dir, len(manifest_rows), len(excluded_rows))

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(manifest_rows),
        input_paths=[pilot_path, master_path, avail_path, ref_path],
    )

    print(f"\nDone. {len(manifest_rows)} processed | {len(excluded_rows)} excluded | total {t_total:.1f}s")
    print(f"Output: {out_dir}")


# ---------------------------------------------------------------------------
# Pre-filtering (strict criteria, mirrors script 21)
# ---------------------------------------------------------------------------

def _build_availability_pivots(
    availability_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    valid = availability_df[
        _bool_col(availability_df["exists"])
        & _bool_col(availability_df["is_valid_timeseries"])
    ].copy()
    valid["key"] = (
        valid["processing_state"].astype(str)
        + "_"
        + valid["component"].astype(str)
        + "_"
        + valid["signal_type"].astype(str)
    )
    signal_counts = valid.pivot_table(
        index="h5_filename", columns="key", values="n_samples", aggfunc="size", fill_value=0
    )
    processed_acc = availability_df[
        (availability_df["processing_state"].astype(str) == "processed")
        & (availability_df["signal_type"].astype(str) == "acc")
    ].copy()
    processed_acc["abs_max"] = pd.to_numeric(processed_acc["abs_max"], errors="coerce")
    processed_acc_absmax = processed_acc.pivot_table(
        index="h5_filename", columns="component", values="abs_max", aggfunc="first"
    )
    return signal_counts, processed_acc_absmax


def _evaluate_candidate(
    row: pd.Series,
    flat_row: Any | None,
    signal_counts: pd.DataFrame,
    processed_acc_absmax: pd.DataFrame,
    *,
    unit_consistency_tolerance: float,
) -> tuple[bool, dict[str, list[str]], dict[str, Any]]:
    record_id = str(row.get("RecordID", ""))
    h5_filename = str(row.get("h5_filename", ""))
    reasons: list[str] = []
    missing: list[str] = []
    checks: dict[str, Any] = {
        "RecordID": record_id,
        "EventID": row.get("EventID", ""),
        "StationID": row.get("StationID", ""),
        "h5_filename": h5_filename,
        "selection_status": "accepted",
    }

    # Critical metadata fields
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

    # Numeric metadata
    for field in _numeric_metadata_fields():
        value = _safe_float(row.get(field))
        if not np.isfinite(value) or value == -999:
            reasons.append("missing_or_invalid_numeric_metadata")
            missing.append(field)

    # Window ordering
    if _safe_float(row.get("CodaEnd_h5")) <= _safe_float(row.get("NoiseStart_h5")):
        reasons.append("invalid_window_order")
        missing.append("NoiseStart_h5/CodaEnd_h5")
    if _safe_float(row.get("tS_rec_h5")) < _safe_float(row.get("tP_rec_h5")):
        reasons.append("invalid_window_order")
        missing.append("tP_rec_h5/tS_rec_h5")
    if _safe_float(row.get("S_end_h5")) < _safe_float(row.get("tS_rec_h5")):
        reasons.append("invalid_window_order")
        missing.append("tS_rec_h5/S_end_h5")

    # Filter metadata
    for comp in COMPONENTS:
        flc = _safe_float(row.get(f"f_lc_{comp}_h5"))
        fhc = _safe_float(row.get(f"f_hc_{comp}_h5"))
        if not (np.isfinite(flc) and np.isfinite(fhc) and flc > 0 and fhc > flc):
            reasons.append("invalid_filter_metadata")
            missing.append(f"f_lc/f_hc_{comp}")

    # Signal availability
    if h5_filename not in signal_counts.index:
        reasons.append("missing_availability_summary")
        missing.append("h5_filename")
    else:
        for key in SIGNAL_KEYS_REQUIRED:
            if key not in signal_counts.columns or int(signal_counts.loc[h5_filename, key]) <= 0:
                reasons.append("missing_required_signal")
                missing.append(key)

    # Flatfile validation
    if flat_row is None:
        reasons.append("missing_flatfile_row")
        missing.append("flatfile RecordID")
    else:
        flat_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))
        _validate_flatfile_values(flat_data, reasons, missing)

    # Unit consistency — try both m/s² and cm/s² to handle mixed-unit H5 files.
    # Pass if the H5 processed acc peak matches the flatfile PGA in either unit system.
    for comp in COMPONENTS:
        flat_pga = _safe_float(row.get(f"PGA_g_{comp}"))
        absmax = _lookup_pivot(processed_acc_absmax, h5_filename, comp)
        if flat_pga and np.isfinite(flat_pga) and flat_pga != 0 and np.isfinite(absmax):
            rel_mps2 = abs(absmax / 9.80665 - flat_pga) / abs(flat_pga)
            rel_cmps2 = abs(absmax / 980.665 - flat_pga) / abs(flat_pga)
            rel = min(rel_mps2, rel_cmps2)
        else:
            rel = math.nan
        checks[f"unit_consistency_rel_{comp}"] = rel
        if not np.isfinite(rel) or rel > unit_consistency_tolerance:
            reasons.append("unit_consistency_check_failed")
            missing.append(f"processed_acc_units_{comp}")

    checks["selection_status"] = "accepted" if not reasons else "excluded"
    checks["reason_excluded"] = ";".join(sorted(set(reasons)))
    checks["missing_or_invalid_field"] = ";".join(sorted(set(missing)))
    return not reasons, {"reasons": reasons, "missing": missing}, checks


def _validate_flatfile_values(
    flat_data: dict[str, Any],
    reasons: list[str],
    missing: list[str],
) -> None:
    required_scalars = [
        f"{name}_{comp}" for comp in COMPONENTS for name in ["PGA", "PGV", "CAV", "Tm"]
    ]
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
    for comp in COMPONENTS:
        psa = _valid_vector(flat_data.get(f"PSa_{comp}"), positive=True)
        if psa is None or len(psa) != len(tn):
            reasons.append("missing_or_invalid_flatfile_spectral_vector")
            missing.append(f"PSa_{comp}")


# ---------------------------------------------------------------------------
# Error summary tables
# ---------------------------------------------------------------------------

def _summary_by_record(df_scalar: pd.DataFrame, df_spectral: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not df_scalar.empty and "error_pct" in df_scalar.columns:
        scalar_agg = (
            df_scalar.groupby("RecordID")["error_pct"]
            .agg(["mean", "median", "max", "count"])
            .rename(columns={"mean": "scalar_err_mean", "median": "scalar_err_median",
                             "max": "scalar_err_max", "count": "scalar_n"})
            .reset_index()
        )
    else:
        scalar_agg = pd.DataFrame(columns=["RecordID"])

    if not df_spectral.empty and "error_pct" in df_spectral.columns:
        spectral_agg = (
            df_spectral.groupby("RecordID")["error_pct"]
            .agg(["mean", "median", "max", "count"])
            .rename(columns={"mean": "spectral_err_mean", "median": "spectral_err_median",
                             "max": "spectral_err_max", "count": "spectral_n"})
            .reset_index()
        )
    else:
        spectral_agg = pd.DataFrame(columns=["RecordID"])

    if scalar_agg.empty and spectral_agg.empty:
        return pd.DataFrame()
    if scalar_agg.empty:
        return spectral_agg
    if spectral_agg.empty:
        return scalar_agg
    return scalar_agg.merge(spectral_agg, on="RecordID", how="outer")


def _summary_by_component(df_scalar: pd.DataFrame) -> pd.DataFrame:
    if df_scalar.empty or "error_pct" not in df_scalar.columns:
        return pd.DataFrame()
    return (
        df_scalar.groupby("component")["error_pct"]
        .agg(["mean", "median", "max", "count"])
        .rename(columns={"mean": "error_pct_mean", "median": "error_pct_median",
                         "max": "error_pct_max", "count": "n"})
        .reset_index()
    )


def _summary_by_intensity(df_scalar: pd.DataFrame) -> pd.DataFrame:
    if df_scalar.empty or "error_pct" not in df_scalar.columns:
        return pd.DataFrame()
    return (
        df_scalar.groupby("intensity_key")["error_pct"]
        .agg(["mean", "median", "max", "count"])
        .rename(columns={"mean": "error_pct_mean", "median": "error_pct_median",
                         "max": "error_pct_max", "count": "n"})
        .reset_index()
    )


def _summary_by_period(df_spectral: pd.DataFrame) -> pd.DataFrame:
    period_col = "period" if "period" in df_spectral.columns else None
    err_col = "error_pct" if "error_pct" in df_spectral.columns else None
    if df_spectral.empty or period_col is None or err_col is None:
        return pd.DataFrame()
    return (
        df_spectral.groupby(period_col)[err_col]
        .agg(["mean", "median", "max", "count"])
        .rename(columns={"mean": "error_pct_mean", "median": "error_pct_median",
                         "max": "error_pct_max", "count": "n"})
        .reset_index()
    )


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _write_figures(
    fig_dir: Path,
    fig_csv_dir: Path,
    df_scalars: pd.DataFrame,
    df_spectral: pd.DataFrame,
    by_period: pd.DataFrame,
) -> None:
    if not df_scalars.empty and "error_pct" in df_scalars.columns:
        for intensity_prefix in ["PGA", "PGV", "CAV", "Tm"]:
            sub = df_scalars[df_scalars["intensity_key"].str.startswith(intensity_prefix)]
            if sub.empty:
                continue
            sub_clean = sub.dropna(subset=["flatfile_value", "recomputed_converted"])
            sub_clean = sub_clean[
                (sub_clean["flatfile_value"] > 0) & (sub_clean["recomputed_converted"] > 0)
            ]
            if sub_clean.empty:
                continue

            csv_path = fig_csv_dir / f"scatter_{intensity_prefix}.csv"
            sub_clean[["RecordID", "component", "flatfile_value", "recomputed_converted",
                        "error_pct", "TectonicType", "Mw"]].to_csv(csv_path, index=False)

            fig, ax = plt.subplots(figsize=(6, 6))
            for ttype, grp in sub_clean.groupby("TectonicType"):
                ax.scatter(
                    grp["flatfile_value"], grp["recomputed_converted"],
                    alpha=0.6, s=20, label=str(ttype)
                )
            m = max(sub_clean["flatfile_value"].max(), sub_clean["recomputed_converted"].max())
            if np.isfinite(m) and m > 0:
                ax.plot([0, m], [0, m], "k--", lw=0.8, label="1:1")
            ax.set_xlabel("Flatfile")
            ax.set_ylabel("Recomputed")
            ax.set_title(f"{intensity_prefix} — Reported vs Recomputed")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(fig_dir / f"scatter_{intensity_prefix}.png", dpi=150)
            plt.close(fig)

        # Error distribution histogram
        err_clean = df_scalars["error_pct"].dropna()
        if not err_clean.empty:
            csv_path = fig_csv_dir / "error_distribution.csv"
            df_scalars[["RecordID", "intensity_key", "component", "error_pct"]].to_csv(
                csv_path, index=False
            )
            fig, ax = plt.subplots(figsize=(8, 4))
            ax.hist(err_clean.clip(upper=200), bins=50, edgecolor="none", alpha=0.75)
            ax.set_xlabel("Error relative (%)")
            ax.set_ylabel("Conteo")
            ax.set_title("Distribution of errors scaleres — todas the intensities")
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            fig.savefig(fig_dir / "error_distribution.png", dpi=150)
            plt.close(fig)

        # Box plot by tectonic type (for PGA)
        pga_sub = df_scalars[df_scalars["intensity_key"].str.startswith("PGA")].dropna(subset=["error_pct"])
        if not pga_sub.empty and "TectonicType" in pga_sub.columns:
            ttype_groups = {k: v["error_pct"].values for k, v in pga_sub.groupby("TectonicType")}
            if ttype_groups:
                csv_path = fig_csv_dir / "pga_error_by_tectonictype.csv"
                pga_sub[["RecordID", "component", "error_pct", "TectonicType"]].to_csv(
                    csv_path, index=False
                )
                fig, ax = plt.subplots(figsize=(7, 5))
                labels = list(ttype_groups.keys())
                data = [ttype_groups[k] for k in labels]
                ax.boxplot(data, tick_labels=labels, patch_artist=True)
                ax.set_ylabel("Error relative PGA (%)")
                ax.set_title("Error PGA by tipo tectonic")
                ax.grid(True, alpha=0.3, axis="y")
                fig.tight_layout()
                fig.savefig(fig_dir / "pga_error_by_tectonictype.png", dpi=150)
                plt.close(fig)

    if not df_spectral.empty:
        err_col = "error_pct" if "error_pct" in df_spectral.columns else None
        flatfile_col = next((c for c in ["flatfile_psa", "flatfile"] if c in df_spectral.columns), None)
        recomp_col = next((c for c in ["recomputed_psa", "recomputed", "recomputed_converted"]
                           if c in df_spectral.columns), None)

        if flatfile_col and recomp_col:
            sub = df_spectral.dropna(subset=[flatfile_col, recomp_col])
            sub = sub[(sub[flatfile_col] > 0) & (sub[recomp_col] > 0)]
            if not sub.empty:
                csv_path = fig_csv_dir / "scatter_PSa.csv"
                sub[["RecordID", "component", flatfile_col, recomp_col, "TectonicType"]].to_csv(
                    csv_path, index=False
                )
                fig, ax = plt.subplots(figsize=(6, 6))
                ax.scatter(sub[flatfile_col], sub[recomp_col], alpha=0.15, s=3)
                m = max(sub[flatfile_col].max(), sub[recomp_col].max())
                if np.isfinite(m) and m > 0:
                    ax.plot([0, m], [0, m], "k--", lw=0.8)
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel("PSa Flatfile (g)")
                ax.set_ylabel("PSa Recomputed (g)")
                ax.set_title("PSa — Reported vs Recomputed (all periods)")
                ax.grid(True, alpha=0.3, which="both")
                fig.tight_layout()
                fig.savefig(fig_dir / "scatter_PSa.png", dpi=150)
                plt.close(fig)

        if err_col and not by_period.empty:
            period_col = "period" if "period" in by_period.columns else by_period.columns[0]
            csv_path = fig_csv_dir / "error_vs_Tn.csv"
            by_period.to_csv(csv_path, index=False)
            fig, ax = plt.subplots(figsize=(9, 4))
            ax.plot(by_period[period_col], by_period["error_pct_mean"], "o-", ms=4, label="Media")
            ax.plot(by_period[period_col], by_period["error_pct_median"], "s--", ms=3, label="Median")
            ax.set_xscale("log")
            ax.set_xlabel("Period Tn (s)")
            ax.set_ylabel("Error relative (%)")
            ax.set_title("Error espectral vs period — pilot 3B")
            ax.legend()
            ax.grid(True, alpha=0.3, which="both")
            fig.tight_layout()
            fig.savefig(fig_dir / "error_vs_Tn.png", dpi=150)
            plt.close(fig)


# ---------------------------------------------------------------------------
# Report and README
# ---------------------------------------------------------------------------

def _write_report(
    out_dir: Path,
    manifest: pd.DataFrame,
    excluded_rows: list[dict[str, Any]],
    df_scalars: pd.DataFrame,
    df_spectral: pd.DataFrame,
    by_record: pd.DataFrame,
    by_intensity: pd.DataFrame,
    by_period: pd.DataFrame,
    by_component: pd.DataFrame,
    df_run_status: pd.DataFrame,
    *,
    runtime_elapsed_total: float,
) -> None:
    n_accepted = len(manifest)
    n_excluded = len(excluded_rows)
    n_ok = int((df_run_status["status"] == "OK").sum()) if not df_run_status.empty else 0
    n_partial = int((df_run_status["status"] == "PARTIAL").sum()) if not df_run_status.empty else 0
    n_failed = int(df_run_status["status"].str.startswith("FAILED").sum()) if not df_run_status.empty else 0

    lines = [
        "# Milestone 3B — Report Pilot Estratificado (~100 records)",
        "",
        f"**Fecha of execution**: 2026-05-20",
        f"**Script**: `scripts/validation/25_milestone_3b_run_pilot_100_records.py`",
        f"**Tiempo total**: {runtime_elapsed_total:.1f} s",
        "",
        "## Summary of selection",
        f"- Candidata of the pilot-100: {n_accepted + n_excluded}",
        f"- Aceptados tras criteria stricts: {n_accepted}",
        f"- Excluidos: {n_excluded}",
        "",
        "## Results of execution",
        f"- Records OK: {n_ok}",
        f"- Records PARTIAL: {n_partial}",
        f"- Records FAILED: {n_failed}",
        f"- Metrics scaleres analizadas: {len(df_scalars)}",
        f"- Ordenadas espectrales analizadas: {len(df_spectral)}",
        "",
    ]

    # Stratification table
    if not manifest.empty and "TectonicType" in manifest.columns:
        strat = manifest["TectonicType"].value_counts().reset_index()
        strat.columns = ["TectonicType", "n_records"]
        lines.extend([
            "## Stratification by tipo tectonic",
            strat.to_markdown(index=False),
            "",
        ])

    if not by_intensity.empty:
        lines.extend([
            "## Error by intensity type",
            by_intensity.to_markdown(index=False),
            "",
        ])

    if not by_component.empty:
        lines.extend([
            "## Error by component",
            by_component.to_markdown(index=False),
            "",
        ])

    if not by_period.empty:
        worst_periods = by_period.sort_values("error_pct_mean", ascending=False).head(5)
        lines.extend([
            "## Cinco periods with higher error medio",
            worst_periods.to_markdown(index=False),
            "",
        ])

    if not by_record.empty:
        worst_records = by_record.sort_values(
            "scalar_err_mean" if "scalar_err_mean" in by_record.columns else by_record.columns[1],
            ascending=False,
        ).head(10)
        lines.extend([
            "## Diez records with higher error scaler medio",
            worst_records.to_markdown(index=False),
            "",
        ])

    lines.extend([
        "## Figures diagnostics",
        "- `figures/scatter_PGA.png` — scatter PGA (con source CSV)",
        "- `figures/scatter_PGV.png` — scatter PGV",
        "- `figures/scatter_CAV.png` — scatter CAV",
        "- `figures/scatter_PSa.png` — scatter PSa (all periods)",
        "- `figures/error_vs_Tn.png` — error espectral vs period",
        "- `figures/error_distribution.png` — distribution of errors scaleres",
        "- `figures/pga_error_by_tectonictype.png` — error PGA by tipo tectonic",
        "",
        "## Outputs generated",
        "| File | Description |",
        "|---------|------------|",
        "| `hito3b_record_manifest.csv` | Manifest of accepted records |",
        "| `hito3b_excluded_cases.csv` | Cases excluded with ratio |",
        "| `hito3b_run_status_by_record.csv` | Execution status by record |",
        "| `hito3b_intensity_comparison_all.csv` | Comparison of scalar intensities |",
        "| `hito3b_spectral_comparison_all.csv` | Comparison of spectra |",
        "| `hito3b_error_summary_by_record.csv` | Summary of error by record |",
        "| `hito3b_error_summary_by_component.csv` | Summary of error by component |",
        "| `hito3b_error_summary_by_intensity.csv` | Summary of error by intensity type |",
        "| `hito3b_error_summary_by_period.csv` | Summary of error by spectral period |",
        "| `hito3b_failure_log.csv` | Log of failures by record/stage |",
        "| `hito3b_runtime_summary.csv` | Times of execution by record |",
        "| `logs/processing_reference_08_exact.yaml` | Config of processing used (08) |",
        "| `logs/selection_checks.csv` | Detalle of checks of selection by record |",
    ])

    (out_dir / "hito3b_pilot_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_readme(out_dir: Path, n_accepted: int, n_excluded: int) -> None:
    text = (
        "# Outputs Milestone 3B — Pilot Estratificado\n\n"
        f"Validation of ~100 records of the pilot pre-selected using the "
        f"processing of the flujo 08 (database_time_common).\n\n"
        f"- Records aceptados and processeds: {n_accepted}\n"
        f"- Records excluded: {n_excluded}\n\n"
        "Generated by `scripts/validation/25_milestone_3b_run_pilot_100_records.py`.\n"
    )
    (out_dir / "README.md").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Helpers shared with criteria evaluation
# ---------------------------------------------------------------------------

def _apply_08_processing_reference(config: dict[str, Any], reference_path: Path) -> dict[str, Any]:
    if not reference_path.exists():
        raise FileNotFoundError(f"Missing 08 reference config: {reference_path}")
    reference = yaml.safe_load(reference_path.read_text(encoding="utf-8")) or {}
    processing = reference.get("processing")
    if not isinstance(processing, dict) or not processing:
        raise ValueError(f"08 reference config has no processing section: {reference_path}")
    updated = dict(config)
    updated["processing"] = processing
    return updated


def _write_excluded(out_dir: Path, rows: list[dict[str, Any]]) -> None:
    columns = [
        "RecordID", "EventID", "StationID",
        "reason_excluded", "missing_or_invalid_field",
        "action_taken", "path_removed_if_applicable",
    ]
    df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=columns)
    df.reindex(columns=columns).drop_duplicates().to_csv(
        out_dir / "hito3b_excluded_cases.csv", index=False
    )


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
            "RecordID": "", "EventID": "", "StationID": "",
            "reason_excluded": reason,
            "missing_or_invalid_field": missing_or_invalid_field,
            "action_taken": action_taken,
            "path_removed_if_applicable": path_removed,
        }
    getter = row.get if hasattr(row, "get") else lambda k, d="": getattr(row, k, d)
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
    fields = [
        "Mw", "dt_h5", "df_h5", "tP_rec_h5", "tS_rec_h5",
        "S_end_h5", "NoiseStart_h5", "CodaStart_h5", "CodaEnd_h5",
    ]
    for comp in COMPONENTS:
        fields.extend([
            f"f_lc_{comp}_h5", f"f_hc_{comp}_h5",
            f"PGA_g_{comp}", f"PGV_cms_{comp}", f"CAV_ms_{comp}", f"Tm_sec_{comp}",
        ])
    return fields


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _write_yaml(value: Any, path: Path) -> None:
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _valid_vector(value: Any, *, positive: bool) -> list[float] | None:
    if not isinstance(value, list) or not value:
        return None
    out: list[float] = []
    for item in value:
        n = _safe_float(item)
        if not np.isfinite(n) or n == -999:
            return None
        if positive and n <= 0:
            return None
        out.append(n)
    return out


def _lookup_pivot(pivot: pd.DataFrame, row_key: str, col_key: str) -> float:
    if row_key not in pivot.index or col_key not in pivot.columns:
        return math.nan
    return _safe_float(pivot.loc[row_key, col_key])


def _safe_float(value: Any) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError):
        return math.nan
    return n if np.isfinite(n) else math.nan


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        if pd.isna(value):
            return True
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text in {"", "-999", "nan"}


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes"}


def _bool_col(series: pd.Series) -> pd.Series:
    return series.astype(str).str.lower().isin({"true", "1", "yes"})


if __name__ == "__main__":
    run_pilot()
