"""Milestone 3E: current-processing tables and figures.

Reprocesses the Milestone 3E records with the active `database_validation_h5`
contract and writes figure families comparable to Milestones 3B/3C/3D.

Outputs: outputs/18_hito_3e_h5_arrival_compliance/
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import date
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.io.h5_reader import read_all_available_signals
from filtering_effect.processing.fas import compute_fas
from filtering_effect.processing.intensities import compute_intensity_set
from filtering_effect.processing.response_spectra import compute_pseudo_spectral_acceleration
from filtering_effect.replication.database_replication_comparison import build_lag_corrected_candidate_from_arrays
from filtering_effect.replication.discrepancy_classifier import (
    classify_discrepancy,
    summarize_discrepancy_categories,
    triage_outliers,
)
from filtering_effect.replication.flatfile_intensity_mapping import (
    compare_record_intensities,
    extract_flatfile_intensities_for_record,
)


COMPONENTS = ("N", "E", "Z")
GRAVITY_SI = 9.80665

SELECTED_VISUAL_RECORDS = [
    ("chRID000042", "bien_reproducido"),
    ("chRID000031", "discrepancia_moderada"),
    ("chRID000206", "outlier_extremo"),
    ("chRID000250", "case_diverso"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 3E: figures with processing current.")
    parser.add_argument("--arrival-summary", default="outputs/18_hito_3e_h5_arrival_compliance/hito3e_arrival_window_summary.csv")
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--output-dir", default="outputs/18_hito_3e_h5_arrival_compliance")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--skip-visual-check", action="store_true")
    parser.add_argument("--only-visual-check", action="store_true")
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    start_total = time.monotonic()
    args = parse_args()
    config = load_config_from_args(args)
    out_dir = _project_path(args.output_dir)
    dirs = _make_output_dirs(out_dir)

    records = _load_milestone3e_records(
        _project_path(args.arrival_summary),
        _project_path(args.master_index),
        max_records=args.max_records,
    )
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_records = flatfiles["records"]
    flat_lookup = {str(row.RecordID): row for row in flat_records.itertuples(index=False)}

    if args.only_visual_check:
        _write_visual_checks(dirs, records, flat_lookup, config)
        _write_readme(out_dir)
        save_direct_run_artifacts(
            script_file=__file__,
            config=config,
            output_dir=out_dir,
            records_processed=len(SELECTED_VISUAL_RECORDS),
            input_paths=[_project_path(args.arrival_summary), _project_path(args.master_index)],
        )
        print(f"Done. Visual checks regenerated in: {out_dir / 'figures' / 'visual_check'}")
        return

    results = _process_records(records, flat_lookup, config)
    _write_tables(out_dir, results)
    _write_all_figures(dirs, results)
    if not args.skip_visual_check:
        _write_visual_checks(dirs, records, flat_lookup, config)
    _write_report(out_dir, results, elapsed_s=time.monotonic() - start_total)
    _write_readme(out_dir)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(results["manifest"]),
        input_paths=[_project_path(args.arrival_summary), _project_path(args.master_index)],
    )
    print(f"Done. Output: {out_dir}")


def _process_records(records: pd.DataFrame, flat_lookup: dict[str, Any], config: dict[str, Any]) -> dict[str, pd.DataFrame]:
    h5_config = _h5_config(config)
    order8_config = _config_with_filter_order(config, order=8)
    scalar_rows: list[dict[str, Any]] = []
    spectral_rows: list[pd.DataFrame] = []
    manifest_rows: list[dict[str, Any]] = []
    status_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    runtime_rows: list[dict[str, Any]] = []

    for row in records.to_dict(orient="records"):
        record_start = time.monotonic()
        record_id = str(row.get("RecordID", ""))
        h5_path = Path(str(row.get("h5_path", "")))
        if not h5_path.exists():
            failure_rows.append({"RecordID": record_id, "component": "", "stage": "h5_path", "error": str(h5_path)})
            status_rows.append({"RecordID": record_id, "status": "FAILED_H5_PATH", "components_ok": 0, "components_requiring_review": "N;E;Z"})
            continue

        flat_row = flat_lookup.get(record_id)
        if flat_row is None:
            failure_rows.append({"RecordID": record_id, "component": "", "stage": "flatfile_lookup", "error": "missing flatfile record"})
            status_rows.append({"RecordID": record_id, "status": "FAILED_FLATFILE_LOOKUP", "components_ok": 0, "components_requiring_review": "N;E;Z"})
            continue

        try:
            signals = read_all_available_signals(h5_path, h5_config=h5_config)
        except Exception as exc:
            failure_rows.append({"RecordID": record_id, "component": "", "stage": "h5_read", "error": str(exc)})
            status_rows.append({"RecordID": record_id, "status": "FAILED_H5_READ", "components_ok": 0, "components_requiring_review": "N;E;Z"})
            continue

        flatfile_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))
        recomputed_order4: dict[str, Any] = {}
        recomputed_order8: dict[str, Any] = {}
        if flatfile_data.get("Tn") is not None:
            recomputed_order4["Tn"] = np.asarray(flatfile_data["Tn"], dtype=float)
            recomputed_order8["Tn"] = np.asarray(flatfile_data["Tn"], dtype=float)

        components_ok = 0
        review_components: list[str] = []
        component_status: dict[str, str] = {}
        component_units: dict[str, str] = {}
        for component in COMPONENTS:
            raw_key = f"raw_{component}_acc"
            ref_key = f"processed_{component}_acc"
            if raw_key not in signals or ref_key not in signals:
                review_components.append(component)
                component_status[component] = "MISSING_H5_SIGNAL"
                continue

            try:
                candidate, status, raw_unit = _build_candidate_for_component(row, component, signals, config, flatfile_data)
            except Exception as exc:
                failure_rows.append({"RecordID": record_id, "component": component, "stage": "build_candidate", "error": str(exc)})
                review_components.append(component)
                component_status[component] = "FAILED_CANDIDATE_EXCEPTION"
                continue

            component_status[component] = status
            component_units[component] = raw_unit
            if not candidate:
                failure_rows.append({"RecordID": record_id, "component": component, "stage": "build_candidate", "error": status})
                review_components.append(component)
                continue

            if not _fill_recomputed_from_candidate(
                recomputed_order4,
                component,
                candidate,
                flatfile_data,
                failure_rows,
                record_id,
                stage_suffix="order4",
            ):
                review_components.append(component)
                continue

            components_ok += 1

            try:
                candidate_order8, status_order8, _ = _build_candidate_for_component(
                    row,
                    component,
                    signals,
                    order8_config,
                    flatfile_data,
                )
            except Exception as exc:
                failure_rows.append({"RecordID": record_id, "component": component, "stage": "build_candidate_order8", "error": str(exc)})
                continue
            if not candidate_order8:
                failure_rows.append({"RecordID": record_id, "component": component, "stage": "build_candidate_order8", "error": status_order8})
                continue
            _fill_recomputed_from_candidate(
                recomputed_order8,
                component,
                candidate_order8,
                flatfile_data,
                failure_rows,
                record_id,
                stage_suffix="order8",
            )

        conversion = {f"PGA_{component}": 1.0 for component in COMPONENTS}
        conversion.update({f"PSa_{component}": 1.0 for component in COMPONENTS})
        conversion.update({f"PGV_{component}": 1.0 for component in COMPONENTS})
        conversion.update({f"CAV_{component}": 1.0 for component in COMPONENTS})

        comparisons_written = 0
        for filter_order, variant_label, recomputed in [
            (4, "recomputed_orden_4", recomputed_order4),
            (8, "recomputed_orden_8", recomputed_order8),
        ]:
            try:
                comparison = compare_record_intensities(recomputed, flatfile_data, conversion)
            except Exception as exc:
                failure_rows.append(
                    {
                        "RecordID": record_id,
                        "component": "",
                        "stage": f"compare_record_intensities_{variant_label}",
                        "error": str(exc),
                    }
                )
                continue
            _append_comparison_rows(
                row,
                comparison,
                scalar_rows,
                spectral_rows,
                filter_order=filter_order,
                processing_variant=variant_label,
            )
            comparisons_written += 1
        if comparisons_written == 0:
            status_rows.append({"RecordID": record_id, "status": "FAILED_COMPARISON", "components_ok": components_ok, "components_requiring_review": ";".join(review_components)})
            continue
        run_status = "OK" if components_ok == len(COMPONENTS) and not review_components else ("PARTIAL" if components_ok else "FAILED_ALL_COMPONENTS")
        status_rows.append(
            {
                "RecordID": record_id,
                "status": run_status,
                "components_ok": components_ok,
                "components_requiring_review": ";".join(review_components),
            }
        )
        runtime_rows.append({"RecordID": record_id, "elapsed_s": round(time.monotonic() - record_start, 3), "status": run_status})
        manifest_rows.append(_manifest_row(row, run_status, components_ok, component_status, component_units))
        print(f"{record_id}: {run_status} ({components_ok}/3)")

    scalars = pd.DataFrame(scalar_rows)
    spectral = pd.concat(spectral_rows, ignore_index=True) if spectral_rows else pd.DataFrame()
    manifest = pd.DataFrame(manifest_rows)
    status = pd.DataFrame(status_rows)
    failures = pd.DataFrame(failure_rows, columns=["RecordID", "component", "stage", "error"])
    runtime = pd.DataFrame(runtime_rows)
    by_record = _summary_by_record(scalars, spectral)
    by_component = _summary_by_component(scalars)
    by_intensity = _summary_by_intensity(scalars)
    by_period = _summary_by_period(spectral)
    scalars_order4 = _variant_subset(scalars, "recomputed_orden_4")
    spectral_order4 = _variant_subset(spectral, "recomputed_orden_4")
    triage = triage_outliers(scalars_order4, spectral_order4) if not scalars_order4.empty and not spectral_order4.empty else pd.DataFrame()
    classified = _classify_current_discrepancies(scalars_order4, spectral_order4, triage, manifest)
    category_summary = summarize_discrepancy_categories(classified) if not classified.empty else pd.DataFrame()
    return {
        "manifest": manifest,
        "run_status": status,
        "intensity": scalars,
        "spectral": spectral,
        "failure_log": failures,
        "runtime": runtime,
        "summary_by_record": by_record,
        "summary_by_component": by_component,
        "summary_by_intensity": by_intensity,
        "summary_by_period": by_period,
        "triage": triage,
        "classifications": classified,
        "category_summary": category_summary,
    }


def _build_candidate_for_component(
    record: dict[str, Any],
    component: str,
    signals: dict[str, dict[str, Any]],
    config: dict[str, Any],
    flatfile_data: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], str, str]:
    raw_key = f"raw_{component}_acc"
    ref_key = f"processed_{component}_acc"
    raw_vals = np.asarray(signals[raw_key]["values"], dtype=float)
    ref_vals = np.asarray(signals[ref_key]["values"], dtype=float)
    raw_absmax = float(np.nanmax(np.abs(raw_vals))) if raw_vals.size else math.nan
    ref_absmax = float(np.nanmax(np.abs(ref_vals))) if ref_vals.size else math.nan
    ratio_raw_ref = raw_absmax / ref_absmax if np.isfinite(ref_absmax) and ref_absmax > 0 else 1.0
    flat_pga_comp = float((flatfile_data or {}).get(f"PGA_{component}") or 0.0)
    if ratio_raw_ref < 0.05:
        raw_acc = raw_vals * GRAVITY_SI
        raw_unit = "g"
    elif np.isfinite(ref_absmax) and ref_absmax > 0 and flat_pga_comp > 0:
        rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
        rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
        if rel_mps2 < rel_cmps2:
            raw_acc = raw_vals
            raw_unit = "m/s2"
        else:
            raw_acc = raw_vals / 100.0
            raw_unit = "cm/s2"
    else:
        raw_acc = raw_vals / 100.0
        raw_unit = "cm/s2"
    dt_h5 = _safe_float(record.get("dt_h5"))
    raw_time = _time_seconds(np.asarray(signals[raw_key]["time"], dtype=float), dt_h5)
    ref_time = _time_seconds(np.asarray(signals[ref_key]["time"], dtype=float), dt_h5)
    if np.isfinite(ref_absmax) and ref_absmax > 0 and flat_pga_comp > 0:
        rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
        rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
        ref_acc = ref_vals if rel_mps2 < rel_cmps2 else ref_vals / 100.0
    else:
        ref_acc = ref_vals / 100.0
    candidate, status = build_lag_corrected_candidate_from_arrays(
        raw_time,
        raw_acc,
        ref_time,
        ref_acc,
        noise_start=_safe_float(record.get("NoiseStart_h5")),
        flc=_safe_float(record.get(f"f_lc_{component}_h5")),
        fhc=_safe_float(record.get(f"f_hc_{component}_h5")),
        config=config,
    )
    return candidate, status, raw_unit


def _fill_recomputed_from_candidate(
    recomputed: dict[str, Any],
    component: str,
    candidate: dict[str, np.ndarray],
    flatfile_data: dict[str, Any],
    failure_rows: list[dict[str, Any]],
    record_id: str,
    *,
    stage_suffix: str,
) -> bool:
    try:
        intensities = compute_intensity_set(
            time=candidate["time"],
            acc=candidate["acc"],
            vel=candidate["vel"],
            dis=candidate["dis"],
            gravity=GRAVITY_SI,
        )
    except Exception as exc:
        failure_rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "stage": f"compute_intensity_set_{stage_suffix}",
                "error": str(exc),
            }
        )
        return False
    recomputed[f"PGA_{component}"] = intensities.pga / GRAVITY_SI
    recomputed[f"PGV_{component}"] = intensities.pgv * 100.0 if intensities.pgv is not None else -999.0
    recomputed[f"PGD_{component}"] = intensities.pgd if intensities.pgd is not None else -999.0
    recomputed[f"CAV_{component}"] = intensities.cav
    recomputed[f"Arias_{component}"] = intensities.arias_intensity
    recomputed[f"Tm_{component}"] = intensities.mean_period if intensities.mean_period is not None else -999.0
    flatfile_tn = flatfile_data.get("Tn")
    if flatfile_tn is not None and len(flatfile_tn) > 0:
        try:
            psa = compute_pseudo_spectral_acceleration(
                time=candidate["time"],
                acc=candidate["acc"],
                periods=np.asarray(flatfile_tn, dtype=float),
                damping=0.05,
            )
            recomputed[f"PSa_{component}"] = np.asarray(psa, dtype=float) / GRAVITY_SI
        except Exception as exc:
            failure_rows.append(
                {
                    "RecordID": record_id,
                    "component": component,
                    "stage": f"compute_psa_{stage_suffix}",
                    "error": str(exc),
                }
            )
    return True


def _append_comparison_rows(
    record: dict[str, Any],
    comparison: dict[str, Any],
    scalar_rows: list[dict[str, Any]],
    spectral_rows: list[pd.DataFrame],
    *,
    filter_order: int,
    processing_variant: str,
) -> None:
    record_id = str(record.get("RecordID", ""))
    for key, metrics in comparison.items():
        component = key.split("_")[-1] if "_" in key else ""
        if isinstance(metrics, dict) and "ratio" in metrics:
            scalar_rows.append(
                {
                    "RecordID": record_id,
                    "intensity_key": key,
                    "component": component,
                    "flatfile_value": metrics.get("flatfile"),
                    "recomputed_converted": metrics.get("recomputed_converted"),
                    "ratio": metrics.get("ratio"),
                    "error_pct": metrics.get("error_pct"),
                    "TectonicType": record.get("TectonicType", ""),
                    "Mw": _safe_float(record.get("Mw")),
                    "Rrup_km": _safe_float(record.get("Rrup_km_")),
                    "Repi_km": _safe_float(record.get("Repi_km_")),
                    "f_lc": _safe_float(record.get(f"f_lc_{component}_h5")),
                    "f_hc": _safe_float(record.get(f"f_hc_{component}_h5")),
                    "Samp_Rate_Hz": _safe_float(record.get("Samp_Rate_Hz_")),
                    "StationID": record.get("StationID", ""),
                    "processing_mode": "database_validation_h5_current",
                    "processing_variant": processing_variant,
                    "filter_order": filter_order,
                }
            )
        elif isinstance(metrics, pd.DataFrame):
            frame = metrics.copy()
            frame["RecordID"] = record_id
            frame["intensity_key"] = key
            frame["component"] = component
            frame["TectonicType"] = record.get("TectonicType", "")
            frame["Mw"] = _safe_float(record.get("Mw"))
            frame["Rrup_km"] = _safe_float(record.get("Rrup_km_"))
            frame["f_lc"] = _safe_float(record.get(f"f_lc_{component}_h5"))
            frame["f_hc"] = _safe_float(record.get(f"f_hc_{component}_h5"))
            frame["Samp_Rate_Hz"] = _safe_float(record.get("Samp_Rate_Hz_"))
            frame["processing_mode"] = "database_validation_h5_current"
            frame["processing_variant"] = processing_variant
            frame["filter_order"] = filter_order
            spectral_rows.append(frame)


def _manifest_row(
    record: dict[str, Any],
    status: str,
    components_ok: int,
    component_status: dict[str, str],
    component_units: dict[str, str],
) -> dict[str, Any]:
    row = {
        "RecordID": record.get("RecordID", ""),
        "EventID": record.get("EventID", ""),
        "StationID": record.get("StationID", ""),
        "TectonicType": record.get("TectonicType", ""),
        "Mw": _safe_float(record.get("Mw")),
        "Rrup_km": _safe_float(record.get("Rrup_km_")),
        "Repi_km": _safe_float(record.get("Repi_km_")),
        "Samp_Rate_Hz": _safe_float(record.get("Samp_Rate_Hz_")),
        "dt_h5": _safe_float(record.get("dt_h5")),
        "NoiseStart_h5": _safe_float(record.get("NoiseStart_h5")),
        "tP_rec_h5": _safe_float(record.get("tP_rec_h5")),
        "tS_rec_h5": _safe_float(record.get("tS_rec_h5")),
        "S_end_h5": _safe_float(record.get("S_end_h5")),
        "CodaStart_h5": _safe_float(record.get("CodaStart_h5")),
        "CodaEnd_h5": _safe_float(record.get("CodaEnd_h5")),
        "processing_status": status,
        "components_ok": components_ok,
    }
    for component in COMPONENTS:
        row[f"f_lc_{component}"] = _safe_float(record.get(f"f_lc_{component}_h5"))
        row[f"f_hc_{component}"] = _safe_float(record.get(f"f_hc_{component}_h5"))
        row[f"component_status_{component}"] = component_status.get(component, "")
        row[f"raw_unit_detected_{component}"] = component_units.get(component, "")
    return row


def _classify_current_discrepancies(
    intensity: pd.DataFrame,
    spectral: pd.DataFrame,
    triage: pd.DataFrame,
    manifest: pd.DataFrame,
) -> pd.DataFrame:
    if intensity.empty or triage.empty:
        return pd.DataFrame()
    manifest_lookup = {str(row.RecordID): row._asdict() for row in manifest.itertuples(index=False)}
    rows = []
    for triage_row in triage.itertuples(index=False):
        record_id = str(triage_row.RecordID)
        component = str(triage_row.component)
        int_rows = intensity[(intensity["RecordID"].astype(str) == record_id) & (intensity["component"].astype(str) == component)]
        spec_rows = spectral[(spectral["RecordID"].astype(str) == record_id) & (spectral["component"].astype(str) == component)]
        metadata = manifest_lookup.get(record_id, {})
        triage_series = pd.Series(triage_row._asdict())
        classified = classify_discrepancy(record_id, component, int_rows, spec_rows, metadata, triage_series)
        rows.append({**triage_row._asdict(), **classified})
    return pd.DataFrame(rows)


def _write_tables(out_dir: Path, results: dict[str, pd.DataFrame]) -> None:
    names = {
        "manifest": "hito3e_current_record_manifest.csv",
        "run_status": "hito3e_current_run_status_by_record.csv",
        "intensity": "hito3e_intensity_comparison_current.csv",
        "spectral": "hito3e_spectral_comparison_current.csv",
        "failure_log": "hito3e_current_failure_log.csv",
        "runtime": "hito3e_current_runtime_summary.csv",
        "summary_by_record": "hito3e_current_error_summary_by_record.csv",
        "summary_by_component": "hito3e_current_error_summary_by_component.csv",
        "summary_by_intensity": "hito3e_current_error_summary_by_intensity.csv",
        "summary_by_period": "hito3e_current_error_summary_by_period.csv",
        "triage": "hito3e_current_outlier_triage.csv",
        "classifications": "hito3e_current_classifications.csv",
        "category_summary": "hito3e_current_category_summary.csv",
    }
    for key, filename in names.items():
        results[key].to_csv(out_dir / filename, index=False)


def _write_all_figures(dirs: dict[str, Path], results: dict[str, pd.DataFrame]) -> None:
    figure_rows: list[dict[str, str]] = []
    intensity = results["intensity"]
    spectral = results["spectral"]
    by_period = results["summary_by_period"]
    triage = results["triage"]
    category_summary = results["category_summary"]
    for prefix in ["PGA", "PGV", "CAV", "Tm"]:
        _plot_aggregate_scatter(dirs, intensity, prefix, figure_rows)
    for key in sorted(intensity["intensity_key"].dropna().unique()) if not intensity.empty else []:
        if any(str(key).startswith(prefix) for prefix in ["PGA", "PGV", "CAV", "Tm"]):
            _plot_component_scatter(dirs, intensity, str(key), figure_rows)
    _plot_error_distribution(dirs, intensity, figure_rows)
    _plot_pga_by_tectonic_type(dirs, intensity, figure_rows)
    _plot_psa_scatter(dirs, spectral, figure_rows)
    _plot_error_vs_period(dirs, by_period, figure_rows)
    _plot_tier_distribution(dirs, triage, figure_rows)
    _plot_category_distribution(dirs, category_summary, figure_rows)
    pd.DataFrame(figure_rows).to_csv(dirs["root"] / "hito3e_current_figure_manifest.csv", index=False)


def _plot_aggregate_scatter(
    dirs: dict[str, Path],
    intensity: pd.DataFrame,
    prefix: str,
    manifest: list[dict[str, str]],
) -> None:
    if intensity.empty:
        return
    subset = intensity[intensity["intensity_key"].astype(str).str.startswith(prefix)].copy()
    subset = _positive_pair_subset(subset, "flatfile_value", "recomputed_converted")
    if subset.empty:
        return
    stem = f"scatter_{prefix}"
    subset[[
        "RecordID",
        "intensity_key",
        "component",
        "flatfile_value",
        "recomputed_converted",
        "error_pct",
        "TectonicType",
        "processing_variant",
        "filter_order",
    ]].to_csv(
        dirs["csv"] / f"{stem}.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    for variant, group in subset.groupby("processing_variant"):
        style = _variant_style(str(variant))
        ax.scatter(
            group["flatfile_value"],
            group["recomputed_converted"],
            s=18,
            alpha=0.55,
            color=style["color"],
            marker=style["marker"],
            label=style["label"],
        )
    _add_one_to_one(ax, subset["flatfile_value"], subset["recomputed_converted"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reported flatfile")
    ax.set_ylabel("Mis filtered recomputeds")
    ax.set_title(f"{prefix} - base of data vs filtered (Milestone 3E)")
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=7)
    _save_fig(fig, dirs, stem, "aggregate", manifest)


def _plot_component_scatter(
    dirs: dict[str, Path],
    intensity: pd.DataFrame,
    key: str,
    manifest: list[dict[str, str]],
) -> None:
    subset = intensity[intensity["intensity_key"].astype(str) == key].copy()
    subset = _positive_pair_subset(subset, "flatfile_value", "recomputed_converted")
    if subset.empty:
        return
    stem = f"scatter_{key}"
    subset[[
        "RecordID",
        "component",
        "flatfile_value",
        "recomputed_converted",
        "error_pct",
        "TectonicType",
        "processing_variant",
        "filter_order",
    ]].to_csv(
        dirs["csv"] / f"{stem}.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for variant, group in subset.groupby("processing_variant"):
        style = _variant_style(str(variant))
        ax.scatter(
            group["flatfile_value"],
            group["recomputed_converted"],
            s=22,
            alpha=0.65,
            color=style["color"],
            marker=style["marker"],
            label=style["label"],
        )
    _add_one_to_one(ax, subset["flatfile_value"], subset["recomputed_converted"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Reported flatfile")
    ax.set_ylabel("Mis filtered recomputeds")
    ax.set_title(f"{key} - base of data vs filtered")
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=7)
    _save_fig(fig, dirs, stem, "component_scatter", manifest)


def _plot_error_distribution(dirs: dict[str, Path], intensity: pd.DataFrame, manifest: list[dict[str, str]]) -> None:
    if intensity.empty or "error_pct" not in intensity:
        return
    if pd.to_numeric(intensity["error_pct"], errors="coerce").dropna().empty:
        return
    stem = "error_distribution"
    intensity[["RecordID", "intensity_key", "component", "error_pct", "processing_variant", "filter_order"]].to_csv(dirs["csv"] / f"{stem}.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    for variant, group in intensity.groupby("processing_variant"):
        style = _variant_style(str(variant))
        clean = pd.to_numeric(group["error_pct"], errors="coerce").dropna()
        if clean.empty:
            continue
        ax.hist(clean.clip(upper=200), bins=50, alpha=0.45, color=style["color"], label=style["label"])
    ax.set_xlabel("Error relative (%)")
    ax.set_ylabel("Conteo")
    ax.set_title("Distribucion of errors scaleres - Milestone 3E")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    _save_fig(fig, dirs, stem, "diagnostic", manifest)


def _plot_pga_by_tectonic_type(dirs: dict[str, Path], intensity: pd.DataFrame, manifest: list[dict[str, str]]) -> None:
    if intensity.empty:
        return
    subset = intensity[intensity["intensity_key"].astype(str).str.startswith("PGA")].dropna(subset=["error_pct"])
    if subset.empty:
        return
    subset["group_label"] = subset["TectonicType"].astype(str) + " - " + subset["processing_variant"].map(lambda value: _variant_style(str(value))["label"])
    groups = {key: group["error_pct"].to_numpy(dtype=float) for key, group in subset.groupby("group_label")}
    if not groups:
        return
    stem = "pga_error_by_tectonictype"
    subset[["RecordID", "component", "error_pct", "TectonicType", "processing_variant", "filter_order"]].to_csv(dirs["csv"] / f"{stem}.csv", index=False)
    fig, ax = plt.subplots(figsize=(9, 5))
    labels = list(groups)
    ax.boxplot([groups[label] for label in labels], tick_labels=labels, patch_artist=True)
    ax.set_ylabel("Error relative PGA (%)")
    ax.set_title("Error PGA by tectonic type and filtering - Milestone 3E")
    ax.tick_forms(axis="x", labelrotation=25)
    ax.grid(True, axis="y", alpha=0.25)
    _save_fig(fig, dirs, stem, "diagnostic", manifest)


def _plot_psa_scatter(dirs: dict[str, Path], spectral: pd.DataFrame, manifest: list[dict[str, str]]) -> None:
    if spectral.empty:
        return
    subset = _positive_pair_subset(spectral, "flatfile_psa", "recomputed_psa")
    if subset.empty:
        return
    stem = "scatter_PSa"
    subset[[
        "RecordID",
        "component",
        "period",
        "flatfile_psa",
        "recomputed_psa",
        "error_pct",
        "TectonicType",
        "processing_variant",
        "filter_order",
    ]].to_csv(
        dirs["csv"] / f"{stem}.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(6, 6))
    for variant, group in subset.groupby("processing_variant"):
        style = _variant_style(str(variant))
        ax.scatter(group["flatfile_psa"], group["recomputed_psa"], s=4, alpha=0.18, color=style["color"], label=style["label"])
    _add_one_to_one(ax, subset["flatfile_psa"], subset["recomputed_psa"])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("PSa reported (g)")
    ax.set_ylabel("PSa mis filtered (g)")
    ax.set_title("PSa - base of data vs filtered")
    ax.grid(True, alpha=0.25, which="both")
    ax.legend(fontsize=8)
    _save_fig(fig, dirs, stem, "spectral", manifest)


def _plot_error_vs_period(dirs: dict[str, Path], by_period: pd.DataFrame, manifest: list[dict[str, str]]) -> None:
    if by_period.empty or "period" not in by_period:
        return
    stem = "error_vs_Tn"
    by_period.to_csv(dirs["csv"] / f"{stem}.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.axhline(0.0, color="#ff7f0e", lw=1.0, label="Base of data")
    group_cols = ["processing_variant"] if "processing_variant" in by_period.columns else [None]
    iterator = by_period.groupby(group_cols[0]) if group_cols[0] else [("recomputed", by_period)]
    for variant, group in iterator:
        style = _variant_style(str(variant))
        group = group.sort_values("period")
        ax.plot(group["period"], group["error_pct_median"], "o-", ms=4, color=style["color"], label=f"{style['label']} median")
        ax.plot(group["period"], group["error_pct_mean"], "--", lw=1.0, color=style["color"], alpha=0.75, label=f"{style['label']} media")
    ax.set_xscale("log")
    ax.set_xlabel("Period Tn (s)")
    ax.set_ylabel("Error relative (%)")
    ax.set_title("Error espectral vs period - orden 4 and orden 8")
    ax.grid(True, alpha=0.25, which="both")
    ax.legend()
    _save_fig(fig, dirs, stem, "spectral", manifest)


def _plot_tier_distribution(dirs: dict[str, Path], triage: pd.DataFrame, manifest: list[dict[str, str]]) -> None:
    if triage.empty or "scalar_tier" not in triage:
        return
    counts = triage["scalar_tier"].value_counts().reindex(["acceptable", "moderate", "high", "critical"]).fillna(0)
    stem = "tier_distribution"
    counts.rename_axis("scalar_tier").reset_index(name="n").to_csv(dirs["csv"] / f"{stem}.csv", index=False)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values, color=["#4daf4a", "#ffcc33", "#ff7f00", "#d73027"])
    ax.set_ylabel("Components")
    ax.set_title("Distribucion of tiers scaleres - Milestone 3E")
    ax.grid(True, axis="y", alpha=0.25)
    _save_fig(fig, dirs, stem, "triage", manifest)


def _plot_category_distribution(dirs: dict[str, Path], category_summary: pd.DataFrame, manifest: list[dict[str, str]]) -> None:
    if category_summary.empty or "primary_category" not in category_summary:
        return
    stem = "category_distribution"
    category_summary.to_csv(dirs["csv"] / f"{stem}.csv", index=False)
    plot_df = category_summary.sort_values("n_record_components", ascending=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.barh(plot_df["primary_category"], plot_df["n_record_components"], color="#4c78a8")
    ax.set_xlabel("Components")
    ax.set_title("Categorias of discrepancia - Milestone 3E")
    ax.grid(True, axis="x", alpha=0.25)
    _save_fig(fig, dirs, stem, "triage", manifest)


def _write_visual_checks(
    dirs: dict[str, Path],
    records: pd.DataFrame,
    flat_lookup: dict[str, Any],
    config: dict[str, Any],
) -> None:
    master_lookup = {str(row.RecordID): row._asdict() for row in records.itertuples(index=False)}
    h5_config = _h5_config(config)
    order8_config = _config_with_filter_order(config, order=8)
    for record_id, label in SELECTED_VISUAL_RECORDS:
        record = master_lookup.get(record_id)
        if record is None:
            continue
        h5_path = Path(str(record.get("h5_path", "")))
        if not h5_path.exists():
            continue
        signals = read_all_available_signals(h5_path, h5_config=h5_config)
        flat_row_vis = flat_lookup.get(record_id)
        flatfile_data_vis = extract_flatfile_intensities_for_record(pd.Series(flat_row_vis._asdict())) if flat_row_vis else {}
        candidates: dict[str, dict[str, np.ndarray]] = {}
        candidates_order8: dict[str, dict[str, np.ndarray]] = {}
        for component in COMPONENTS:
            try:
                candidate, _, _ = _build_candidate_for_component(record, component, signals, config, flatfile_data_vis)
            except Exception:
                continue
            if candidate:
                candidates[component] = candidate
            try:
                candidate_order8, _, _ = _build_candidate_for_component(record, component, signals, order8_config, flatfile_data_vis)
            except Exception:
                continue
            if candidate_order8:
                candidates_order8[component] = candidate_order8
        _plot_visual_waveforms(dirs, record_id, label, record, candidates)
        _plot_visual_fas(dirs, record_id, label, record, candidates, signals, candidates_order8, flatfile_data_vis)
        _plot_visual_spectrum(dirs, record_id, label, flat_lookup, candidates, candidates_order8)


def _plot_visual_waveforms(
    dirs: dict[str, Path],
    record_id: str,
    label: str,
    record: dict[str, Any],
    candidates: dict[str, dict[str, np.ndarray]],
) -> None:
    components = [component for component in COMPONENTS if component in candidates]
    if not components:
        return
    fig, axes = plt.subplots(3, len(components), figsize=(5 * len(components), 9), sharex=False)
    if len(components) == 1:
        axes = axes.reshape(3, 1)
    csv_rows: list[dict[str, Any]] = []
    for col, component in enumerate(components):
        candidate = candidates[component]
        signals = [
            ("acc_g", candidate["acc"] / GRAVITY_SI, "Acc (g)", "#1f77b4"),
            ("vel_cms", candidate["vel"] * 100.0, "Vel (cm/s)", "#2ca02c"),
            ("dis_cm", candidate["dis"] * 100.0, "Dis (cm)", "#d62728"),
        ]
        for row_index, (signal_name, values, y_label, color) in enumerate(signals):
            ax = axes[row_index, col]
            ax.plot(candidate["time"], values, lw=0.65, color=color)
            _add_rebased_h5_markers(ax, record)
            ax.axhline(0.0, color="gray", lw=0.4)
            ax.set_title(f"{component}" if row_index == 0 else "", fontsize=9)
            ax.set_ylabel(y_label if col == 0 else "")
            ax.set_xlabel("Tiempo H5 processed (s)" if row_index == 2 else "")
            for time_value, value in zip(candidate["time"][::10], values[::10]):
                csv_rows.append(
                    {
                        "RecordID": record_id,
                        "component": component,
                        "signal": signal_name,
                        "time_s": float(time_value),
                        "value": float(value),
                    }
                )
    stem = f"{record_id}_{label}_waveforms"
    fig.suptitle(f"{record_id} ({label}) - Acc/Vel/Dis with processing current", fontsize=10)
    fig.tight_layout()
    _save_visual_fig(fig, dirs, stem)
    pd.DataFrame(csv_rows).to_csv(dirs["visual_csv"] / f"{stem}.csv", index=False)


def _plot_visual_fas(
    dirs: dict[str, Path],
    record_id: str,
    label: str,
    record: dict[str, Any],
    candidates: dict[str, dict[str, np.ndarray]],
    signals: dict[str, dict[str, Any]],
    candidates_order8: dict[str, dict[str, np.ndarray]],
    flatfile_data: dict[str, Any] | None = None,
) -> None:
    components = [component for component in COMPONENTS if component in candidates]
    if not components:
        return
    fig, axes = plt.subplots(1, len(components), figsize=(5 * len(components), 4))
    if len(components) == 1:
        axes = [axes]
    csv_rows: list[dict[str, Any]] = []
    dt_h5 = _safe_float(record.get("dt_h5"))
    for index, component in enumerate(components):
        ax = axes[index]
        candidate = candidates[component]
        freq, fas = compute_fas(candidate["time"], candidate["acc"], taper="hann")
        mask = (freq > 0.01) & (freq <= 100.0)
        ax.loglog(freq[mask], fas[mask], lw=0.8, color="#1f77b4", label="Recomputed order 4")
        for freq_value, fas_value in zip(freq[mask][::5], fas[mask][::5]):
            csv_rows.append(
                {
                    "RecordID": record_id,
                    "component": component,
                    "curve": "recomputed_orden_4",
                    "freq_hz": float(freq_value),
                    "fas": float(fas_value),
                }
            )
        order8_candidate = candidates_order8.get(component)
        if order8_candidate:
            freq8, fas8 = compute_fas(order8_candidate["time"], order8_candidate["acc"], taper="hann")
            mask8 = (freq8 > 0.01) & (freq8 <= 100.0)
            ax.loglog(freq8[mask8], fas8[mask8], lw=0.9, color="#2ca02c", ls="-.", label="Recomputed order 8")
            for freq_value, fas_value in zip(freq8[mask8][::5], fas8[mask8][::5]):
                csv_rows.append(
                    {
                        "RecordID": record_id,
                        "component": component,
                        "curve": "recomputed_orden_8",
                        "freq_hz": float(freq_value),
                        "fas": float(fas_value),
                    }
                )
        ref_key = f"processed_{component}_acc"
        if ref_key in signals:
            ref_time = _time_seconds(np.asarray(signals[ref_key]["time"], dtype=float), dt_h5)
            _ref_vals = np.asarray(signals[ref_key]["values"], dtype=float)
            _ref_absmax = float(np.nanmax(np.abs(_ref_vals))) if _ref_vals.size else 0.0
            _flat_pga = float((flatfile_data or {}).get(f"PGA_{component}") or 0.0)
            if _ref_absmax > 0 and _flat_pga > 0:
                _rel_mps2 = abs(_ref_absmax / GRAVITY_SI - _flat_pga) / _flat_pga
                _rel_cmps2 = abs(_ref_absmax / (GRAVITY_SI * 100.0) - _flat_pga) / _flat_pga
                ref_acc = _ref_vals if _rel_mps2 < _rel_cmps2 else _ref_vals / 100.0
            else:
                ref_acc = _ref_vals / 100.0
            try:
                ref_freq, ref_fas = compute_fas(ref_time, ref_acc, taper="hann")
                ref_mask = (ref_freq > 0.01) & (ref_freq <= 100.0)
                ax.loglog(ref_freq[ref_mask], ref_fas[ref_mask], lw=0.8, color="#ff7f0e", alpha=0.75, label="H5 processed")
                for freq_value, fas_value in zip(ref_freq[ref_mask][::5], ref_fas[ref_mask][::5]):
                    csv_rows.append(
                        {
                            "RecordID": record_id,
                            "component": component,
                            "curve": "h5_processed",
                            "freq_hz": float(freq_value),
                            "fas": float(fas_value),
                        }
                    )
            except Exception:
                pass
        ax.set_title(f"Comp {component}", fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
        if index == 0:
            ax.set_ylabel("FAS")
        ax.legend(fontsize=7)
    stem = f"{record_id}_{label}_fas"
    fig.suptitle(f"{record_id} ({label}) - FAS: orden 4, orden 8 and H5", fontsize=10)
    fig.tight_layout()
    _save_visual_fig(fig, dirs, stem)
    pd.DataFrame(csv_rows).to_csv(dirs["visual_csv"] / f"{stem}.csv", index=False)


def _plot_visual_spectrum(
    dirs: dict[str, Path],
    record_id: str,
    label: str,
    flat_lookup: dict[str, Any],
    candidates: dict[str, dict[str, np.ndarray]],
    candidates_order8: dict[str, dict[str, np.ndarray]],
) -> None:
    flat_row = flat_lookup.get(record_id)
    if flat_row is None:
        return
    flat_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))
    periods = flat_data.get("Tn")
    if periods is None or len(periods) == 0:
        return
    period_arr = np.asarray(periods, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    csv_rows: list[dict[str, Any]] = []
    for index, component in enumerate(COMPONENTS):
        ax = axes[index]
        candidate = candidates.get(component)
        if candidate is None:
            ax.set_title(f"Comp {component} - without data")
            continue
        psa = compute_pseudo_spectral_acceleration(candidate["time"], candidate["acc"], period_arr, damping=0.05) / GRAVITY_SI
        order8_candidate = candidates_order8.get(component)
        psa_order8 = (
            compute_pseudo_spectral_acceleration(order8_candidate["time"], order8_candidate["acc"], period_arr, damping=0.05)
            / GRAVITY_SI
            if order8_candidate
            else None
        )
        flat_psa = flat_data.get(f"PSa_{component}")
        if flat_psa is not None and len(flat_psa) == len(period_arr):
            ax.loglog(period_arr, flat_psa, lw=1.3, color="#ff7f0e", label="Base of data")
            for index_period, (period, reported, recomputed) in enumerate(zip(period_arr, flat_psa, psa)):
                csv_rows.append(
                    {
                        "RecordID": record_id,
                        "component": component,
                        "period_s": float(period),
                        "curve": "base_data",
                        "psa_reported_g": float(reported),
                        "psa_g": float(reported),
                    }
                )
                csv_rows.append(
                    {
                        "RecordID": record_id,
                        "component": component,
                        "period_s": float(period),
                        "curve": "recomputed_orden_4",
                        "psa_reported_g": float(reported),
                        "psa_g": float(recomputed),
                    }
                )
                if psa_order8 is not None:
                    csv_rows.append(
                        {
                            "RecordID": record_id,
                            "component": component,
                            "period_s": float(period),
                            "curve": "recomputed_orden_8",
                            "psa_reported_g": float(reported),
                            "psa_g": float(psa_order8[index_period]),
                        }
                    )
        ax.loglog(period_arr, psa, lw=1.2, color="#1f77b4", ls="--", label="Filtering orden 4")
        if psa_order8 is not None:
            ax.loglog(period_arr, psa_order8, lw=1.2, color="#2ca02c", ls="-.", label="Filtering orden 8")
        ax.set_title(f"Comp {component}", fontsize=9)
        ax.set_xlabel("Period (s)")
        if index == 0:
            ax.set_ylabel("PSa (g)")
        ax.legend(fontsize=7)
    stem = f"{record_id}_{label}_spectrum"
    fig.suptitle(f"{record_id} ({label}) - PSa: base of data, orden 4 and orden 8", fontsize=10)
    fig.tight_layout()
    _save_visual_fig(fig, dirs, stem)
    pd.DataFrame(csv_rows).to_csv(dirs["visual_csv"] / f"{stem}.csv", index=False)


def _write_report(out_dir: Path, results: dict[str, pd.DataFrame], *, elapsed_s: float) -> None:
    manifest = results["manifest"]
    run_status = results["run_status"]
    intensity = results["intensity"]
    spectral = results["spectral"]
    by_intensity = results["summary_by_intensity"]
    by_period = results["summary_by_period"]
    triage = results["triage"]
    status_counts = run_status["status"].value_counts().to_dict() if not run_status.empty else {}
    lines = [
        "# Milestone 3E - Figures with processing current",
        "",
        f"**Fecha**: {date.today().isoformat()}",
        "**Processing**: `database_validation_h5_current` with arrivals/windows H5; compare base of data against mis filtered orden 4 and orden 8.",
        f"**Tiempo total**: {elapsed_s:.1f} s",
        "",
        "## Summary",
        f"- Records processeds: {len(manifest)}",
        f"- Comparisones scaleres: {len(intensity)}",
        f"- Ordenadas espectrales: {len(spectral)}",
    ]
    for status, count in sorted(status_counts.items()):
        lines.append(f"- `{status}`: {count}")
    if not triage.empty:
        lines.append(f"- Components in triaje: {len(triage)}")
    lines += [
        "",
        "## Error by intensity",
        _markdown_table(by_intensity),
        "",
        "## Periods with higher error medio",
        _markdown_table(by_period.sort_values("error_pct_mean", ascending=False).head(8) if not by_period.empty else by_period),
        "",
        "## Familias of figures",
        "- `figures/png/scatter_*.png`: base of data in eje X against filtered orden 4 and orden 8 in eje Y.",
        "- `figures/png/error_vs_Tn.png`: error espectral by period for orden 4 and orden 8.",
        "- `figures/png/tier_distribution.png`: distribution of tiers.",
        "- `figures/png/category_distribution.png`: categorys heuristic of discrepancia.",
        "- `figures/visual_check/png/*`: waveforms, FAS and spectra of records representstivos; the spectra include base of data, orden 4 and orden 8.",
        "",
    ]
    (out_dir / "hito3e_current_processing_figures_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_readme(out_dir: Path) -> None:
    path = out_dir / "README.md"
    previous = path.read_text(encoding="utf-8") if path.exists() else "# Milestone 3E\n"
    addition = [
        "",
        "## Figures with processing current",
        "",
        "Generadas by `scripts/validation/36_milestone_3e_current_processing_figures.py`.",
        "",
        "- `hito3e_intensity_comparison_current.csv`",
        "- `hito3e_spectral_comparison_current.csv`",
        "- `hito3e_current_processing_figures_report.md`",
        "- `figures/png/`, `figures/pdf/`, `figures/csv/`",
        "- `figures/visual_check/png/`, `figures/visual_check/pdf/`, `figures/visual_check/csv/`",
        "- En FAS visual check: azul = recomputed orden 4, verde = recomputed orden 8, orange = H5 processed.",
        "- En spectra visual check: orange = base of data, azul = order 4, verde = order 8.",
    ]
    if "## Figures with processing current" not in previous:
        path.write_text(previous.rstrip() + "\n" + "\n".join(addition) + "\n", encoding="utf-8")


def _summary_by_record(intensity: pd.DataFrame, spectral: pd.DataFrame) -> pd.DataFrame:
    scalar = _group_error_summary(intensity, _variant_group_cols(intensity, ["RecordID"]), "scalar")
    spec = _group_error_summary(spectral, _variant_group_cols(spectral, ["RecordID"]), "spectral")
    if scalar.empty:
        return spec
    if spec.empty:
        return scalar
    return scalar.merge(spec, on=_variant_group_cols(scalar, ["RecordID"]), how="outer")


def _summary_by_component(intensity: pd.DataFrame) -> pd.DataFrame:
    return _group_error_summary(intensity, _variant_group_cols(intensity, ["component"]), "error_pct")


def _summary_by_intensity(intensity: pd.DataFrame) -> pd.DataFrame:
    return _group_error_summary(intensity, _variant_group_cols(intensity, ["intensity_key"]), "error_pct")


def _summary_by_period(spectral: pd.DataFrame) -> pd.DataFrame:
    return _group_error_summary(spectral, _variant_group_cols(spectral, ["period"]), "error_pct")


def _group_error_summary(df: pd.DataFrame, group_cols: list[str], prefix: str) -> pd.DataFrame:
    if df.empty or "error_pct" not in df:
        return pd.DataFrame()
    result = (
        df.groupby(group_cols)["error_pct"]
        .agg(["mean", "median", "max", "count"])
        .rename(
            columns={
                "mean": f"{prefix}_mean" if prefix in {"scalar", "spectral"} else "error_pct_mean",
                "median": f"{prefix}_median" if prefix in {"scalar", "spectral"} else "error_pct_median",
                "max": f"{prefix}_max" if prefix in {"scalar", "spectral"} else "error_pct_max",
                "count": f"{prefix}_n" if prefix in {"scalar", "spectral"} else "n",
            }
        )
        .reset_index()
    )
    return result


def _variant_group_cols(df: pd.DataFrame, base_cols: list[str]) -> list[str]:
    cols = []
    for column in ["processing_variant", "filter_order", *base_cols]:
        if column in df.columns and column not in cols:
            cols.append(column)
    return cols


def _variant_subset(df: pd.DataFrame, variant: str) -> pd.DataFrame:
    if df.empty or "processing_variant" not in df.columns:
        return df.copy()
    return df[df["processing_variant"] == variant].copy()


def _load_milestone3e_records(arrival_summary_path: Path, master_index_path: Path, max_records: int | None) -> pd.DataFrame:
    arrival = pd.read_csv(arrival_summary_path, low_memory=False)
    master = pd.read_csv(master_index_path, low_memory=False)
    record_ids = set(arrival.loc[arrival["arrival_status"] == "OK", "RecordID"].astype(str))
    records = master[master["RecordID"].astype(str).isin(record_ids)].copy()
    records = records.sort_values("RecordID").reset_index(drop=True)
    if max_records is not None:
        records = records.head(max_records)
    return records


def _make_output_dirs(out_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": out_dir,
        "figures": out_dir / "figures",
        "png": out_dir / "figures" / "png",
        "pdf": out_dir / "figures" / "pdf",
        "csv": out_dir / "figures" / "csv",
        "visual": out_dir / "figures" / "visual_check",
        "visual_png": out_dir / "figures" / "visual_check" / "png",
        "visual_pdf": out_dir / "figures" / "visual_check" / "pdf",
        "visual_csv": out_dir / "figures" / "visual_check" / "csv",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = config.get("defaults", {})
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = list(COMPONENTS)
    h5_config["signal_units_assumed"] = {"acc": "mixed", "vel": "m/s", "dis": "m"}
    return h5_config


def _config_with_filter_order(config: dict[str, Any], *, order: int) -> dict[str, Any]:
    updated = deepcopy(config)
    processing = updated.setdefault("processing", {})
    filter_cfg = processing.setdefault("filter", {})
    filter_cfg["order"] = int(order)
    return updated


def _save_fig(fig: plt.Figure, dirs: dict[str, Path], stem: str, family: str, manifest: list[dict[str, str]]) -> None:
    png = dirs["png"] / f"{stem}.png"
    pdf = dirs["pdf"] / f"{stem}.pdf"
    fig.savefig(png, dpi=160, bbox_inches="tight")
    fig.savefig(pdf, dpi=160, bbox_inches="tight")
    plt.close(fig)
    manifest.append({"figure_id": stem, "family": family, "png": str(png), "pdf": str(pdf), "csv": str(dirs["csv"] / f"{stem}.csv")})


def _save_visual_fig(fig: plt.Figure, dirs: dict[str, Path], stem: str) -> None:
    fig.savefig(dirs["visual_png"] / f"{stem}.png", dpi=160, bbox_inches="tight")
    fig.savefig(dirs["visual_pdf"] / f"{stem}.pdf", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _positive_pair_subset(df: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    if df.empty or left not in df or right not in df:
        return pd.DataFrame()
    subset = df.dropna(subset=[left, right]).copy()
    return subset[(subset[left] > 0) & (subset[right] > 0)]


def _add_one_to_one(ax: plt.Axes, x: pd.Series, y: pd.Series) -> None:
    values = pd.concat([pd.Series(x), pd.Series(y)]).dropna()
    values = values[values > 0]
    if values.empty:
        return
    low = float(values.min() * 0.9)
    high = float(values.max() * 1.1)
    ax.plot([low, high], [low, high], "k--", lw=0.8, label="1:1")
    ax.set_xlim(low, high)
    ax.set_ylim(low, high)


def _variant_style(variant: str) -> dict[str, str]:
    styles = {
        "recomputed_orden_4": {"color": "#1f77b4", "marker": "o", "label": "Filtering orden 4"},
        "recomputed_orden_8": {"color": "#2ca02c", "marker": "^", "label": "Filtering orden 8"},
    }
    return styles.get(variant, {"color": "#4c78a8", "marker": "o", "label": variant})


def _add_rebased_h5_markers(ax: plt.Axes, record: dict[str, Any]) -> None:
    noise_start = _safe_float(record.get("NoiseStart_h5"))
    if not np.isfinite(noise_start):
        return
    markers = [
        ("P", "tP_rec_h5", "#555555"),
        ("S", "tS_rec_h5", "#984ea3"),
        ("S_end", "S_end_h5", "#ff7f00"),
        ("CodaEnd", "CodaEnd_h5", "#a65628"),
    ]
    xmin, xmax = ax.get_xlim()
    for label, field, color in markers:
        value = _safe_float(record.get(field)) - noise_start
        if np.isfinite(value) and xmin <= value <= xmax:
            ax.axvline(value, color=color, lw=0.5, alpha=0.45)
            ax.text(value, 0.97, label, transform=ax.get_xaxis_transform(), rotation=90, fontsize=6, va="top")


def _time_seconds(time_values: np.ndarray, dt_h5: float) -> np.ndarray:
    if time_values.size < 2:
        return time_values
    median_dt = float(np.nanmedian(np.diff(time_values)))
    if np.isfinite(dt_h5) and dt_h5 > 0 and np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time_values * dt_h5
    return time_values


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin data._"
    return df.to_markdown(index=False)


if __name__ == "__main__":
    main()
