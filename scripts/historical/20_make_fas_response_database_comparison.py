"""Build FAS and response-spectrum comparisons against database results.

WARNING:
This script is retained as a historical/exploratory diagnostic from pre-Hito 3 work. It is not the formal Hito 3 validation workflow. Hito 3 must use `processing.intensities`, `processing.response_spectra`, `filter_source = h5_reported`, and `trace_scope = auto`.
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
from scipy.signal import cont2discrete

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from efecto_filtrado.io.flatfiles import read_records_flatfile
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.validation.compare_processed_signals import compare_time_series
from efecto_filtrado.validation.database_replication_comparison import (
    DATABASE_TIME_COMMON,
    build_database_replication_comparison,
    write_database_replication_tables,
)
from efecto_filtrado.validation.flc_impact_metrics import process_signal_with_flc
from efecto_filtrado.validation.h5_signal_availability import build_per_h5_availability
from efecto_filtrado.validation.trace_scope_audit import build_trace_scope_figure_contexts


GRAVITY_MPS2 = 9.80665
SIGNAL_TYPES = ["acc", "vel", "dis"]
OUR_CORRECTED_DATABASE_TIME = "Our corrected database-time reprocessing"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare our H5 reprocessing against database Processed_data, derived FAS, "
            "and flatfile PGA+PSa response spectra."
        )
    )
    parser.add_argument("--record-ids", nargs="*", default=None)
    parser.add_argument("--components", nargs="*", choices=["N", "E", "Z"], default=None)
    parser.add_argument("--ranks", nargs="*", type=int, default=None)
    parser.add_argument("--master-index", default="data_index/master_record_index.csv")
    parser.add_argument("--availability-summary", default="data_index/h5_signal_availability_summary.csv")
    parser.add_argument(
        "--pre-noise-summary",
        default="outputs/08_database_replication_comparison/pre_noise_alignment_test_ranked_pga/ranked_pga_pre_noise_alignment_aggregate_summary.csv",
        help="CSV with best_acc_rmse_pre_noise_seconds offsets used to align processing start time.",
    )
    parser.add_argument("--output-dir", default="outputs/08_database_replication_comparison/fas_response_comparison")
    parser.add_argument("--min-database-pga-g", type=float, default=0.1)
    parser.add_argument("--max-components", type=int, default=None)
    parser.add_argument("--figure-max-components", type=int, default=20)
    parser.add_argument("--damping-ratio", type=float, default=0.05)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _resolve_project_path(args.output_dir)
    table_dir = output_dir / "tables"
    data_dir = output_dir / "data"
    figure_dirs = {
        "png": output_dir / "figures" / "png",
        "pdf": output_dir / "figures" / "pdf",
        "svg": output_dir / "figures" / "svg",
    }
    for path in [table_dir, data_dir, *figure_dirs.values()]:
        path.mkdir(parents=True, exist_ok=True)

    master_path = _resolve_project_path(args.master_index)
    availability_path = _resolve_project_path(args.availability_summary)
    master = pd.read_csv(master_path, low_memory=False)
    availability = pd.read_csv(availability_path, low_memory=False)
    ranking = _eligible_component_ranking(master, availability, min_database_pga_g=float(args.min_database_pga_g))
    targets = _select_targets(
        ranking,
        record_ids=args.record_ids,
        components=args.components,
        ranks=args.ranks,
        max_components=args.max_components,
    )
    if targets.empty:
        raise SystemExit("No eligible RecordID-components matched the requested filters.")

    flat_cfg = config["defaults"].get("flatfiles", {})
    records = read_records_flatfile(
        config["paths"]["records_flatfile"],
        missing_value=flat_cfg.get("missing_value_code", -999),
        vector_columns=flat_cfg.get("vector_columns"),
    )
    records_by_id = {str(row.RecordID): row._asdict() for row in records.itertuples(index=False)}

    summary_df, trace_scope_metrics_df, contexts = build_trace_scope_figure_contexts(
        sorted(targets["RecordID"].astype(str).unique()),
        master,
        config,
    )
    pre_noise_path = _resolve_project_path(args.pre_noise_summary)
    pre_noise_offsets = _pre_noise_offsets(pre_noise_path)
    contexts = _attach_corrected_database_time_reprocessing(contexts, config, pre_noise_offsets)
    context_lookup = {(str(ctx.get("RecordID")), str(ctx.get("component"))): ctx for ctx in contexts}

    tables = build_database_replication_comparison(
        [context_lookup[(str(row.RecordID), str(row.component))] for row in targets.itertuples(index=False)],
        summary_df,
        min_database_pga_g=float(args.min_database_pga_g),
    )
    _rename_database_time_tables_for_corrected_start(tables)
    base_table_paths = write_database_replication_tables(output_dir, tables)

    target_path = table_dir / "target_components.csv"
    targets.to_csv(target_path, index=False)
    summary_df.to_csv(data_dir / "trace_scope_summary_used.csv", index=False)
    trace_scope_metrics_df.to_csv(data_dir / "trace_scope_component_metrics_used.csv", index=False)

    fas_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []
    response_metric_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []

    for target in targets.itertuples(index=False):
        record_id = str(target.RecordID)
        component = str(target.component)
        context = context_lookup.get((record_id, component))
        if context is None:
            continue
        pga_rank = int(target.PGA_rank)
        pga_g = float(target.PGA_g)
        flat_record = records_by_id.get(record_id)
        if flat_record is None:
            continue

        comparison = _build_component_comparison(
            context=context,
            flat_record=flat_record,
            record_id=record_id,
            component=component,
            pga_rank=pga_rank,
            pga_g=pga_g,
            damping_ratio=float(args.damping_ratio),
        )
        fas_rows.extend(comparison["fas_values"])
        response_rows.extend(comparison["response_values"])
        response_metric_rows.extend(comparison["response_metrics"])
        summary_rows.append(comparison["summary"])

        if len(manifest_rows) < int(args.figure_max_components):
            paths = _plot_component_comparison(
                comparison=comparison,
                figure_dirs=figure_dirs,
            )
            manifest_rows.append(
                {
                    "figure_id": comparison["figure_id"],
                    "RecordID": record_id,
                    "component": component,
                    "PGA_rank": pga_rank,
                    "PGA_g_database_reported": pga_g,
                    "png_path": str(paths["png"]),
                    "pdf_path": str(paths["pdf"]),
                    "svg_path": str(paths["svg"]),
                    "notes": "FAS is derived from processed time signals; response reference is flatfile PGA+PSa.",
                }
            )

    fas_values = pd.DataFrame(fas_rows)
    response_values = pd.DataFrame(response_rows)
    response_metrics = pd.DataFrame(response_metric_rows)
    summary = pd.DataFrame(summary_rows)
    manifest = pd.DataFrame(manifest_rows)

    fas_values_path = table_dir / "fas_values.csv"
    response_values_path = table_dir / "response_spectrum_values.csv"
    response_metrics_path = table_dir / "response_spectrum_metrics.csv"
    summary_path = table_dir / "comparison_summary.csv"
    manifest_path = output_dir / "fas_response_figure_manifest.csv"
    report_path = _write_report(
        output_dir=output_dir,
        targets=targets,
        summary=summary,
        fas_metrics=tables.get("processed_frequency_metrics", pd.DataFrame()),
        response_metrics=response_metrics,
        table_paths=[target_path, fas_values_path, response_values_path, response_metrics_path, summary_path, *base_table_paths.values()],
        manifest_path=manifest_path,
    )
    fas_values.to_csv(fas_values_path, index=False)
    response_values.to_csv(response_values_path, index=False)
    response_metrics.to_csv(response_metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    manifest.to_csv(manifest_path, index=False)

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=int(targets["RecordID"].nunique()),
        input_paths=[master_path, availability_path, pre_noise_path, config["paths"]["records_flatfile"]],
    )
    print(f"Output: {output_dir}")
    print(f"Targets: {target_path}")
    print(f"FAS values: {fas_values_path}")
    print(f"Response values: {response_values_path}")
    print(f"Response metrics: {response_metrics_path}")
    print(f"Summary: {summary_path}")
    print(f"Figures: {len(manifest)}")
    print(f"Report: {report_path}")


def _build_component_comparison(
    *,
    context: dict[str, Any],
    flat_record: dict[str, Any],
    record_id: str,
    component: str,
    pga_rank: int,
    pga_g: float,
    damping_ratio: float,
) -> dict[str, Any]:
    processed_refs = context.get("processed_refs", {})
    candidate = context.get("reprocessed", {}).get(DATABASE_TIME_COMMON, {})
    db_acc_ref = processed_refs.get("acc", {})
    db_time = _array(db_acc_ref.get("time", []))
    db_acc = _array(db_acc_ref.get("values", []))
    our_time = _array(candidate.get("time", []))
    our_acc = _array(candidate.get("acc", []))
    common_time, common_our_acc, common_db_acc = _common_time_arrays(our_time, our_acc, db_time, db_acc)

    fas_values = _fas_value_rows(record_id, component, pga_rank, pga_g, processed_refs, candidate)

    periods = np.asarray(flat_record["Tn_parsed"], dtype=float)
    flat_psa = np.asarray(flat_record[f"PSa_g_{component}_parsed"], dtype=float)
    periods_with_pga = np.r_[0.0, periods]
    flat_psa_with_pga = np.r_[pga_g, flat_psa]
    response_curves = {
        f"Database flatfile PGA plus PSa_g_{component}": flat_psa_with_pga,
        "Response from Database processed record": pseudo_acceleration_response_spectrum(
            db_time,
            db_acc,
            periods_with_pga,
            damping=damping_ratio,
        ),
        OUR_CORRECTED_DATABASE_TIME: pseudo_acceleration_response_spectrum(
            our_time,
            our_acc,
            periods_with_pga,
            damping=damping_ratio,
        ),
        f"{OUR_CORRECTED_DATABASE_TIME} (Newmark)": pseudo_acceleration_response_spectrum(
            our_time,
            our_acc,
            periods_with_pga,
            damping=damping_ratio,
            method="newmark",
        ),
        f"{OUR_CORRECTED_DATABASE_TIME} (Nigam-Jennings 5%)": compute_response_spectrum_nigam_jennings(
            our_acc,
            float(np.nanmedian(np.diff(our_time))) if our_time.size > 1 else 0.005,
            periods_with_pga,
            damping=damping_ratio,
            output="psa_g",
        ),
    }
    response_values = _response_value_rows(
        record_id=record_id,
        component=component,
        pga_rank=pga_rank,
        pga_g=pga_g,
        damping_ratio=damping_ratio,
        periods_with_pga=periods_with_pga,
        response_curves=response_curves,
    )
    response_metrics = _response_metric_rows(
        record_id=record_id,
        component=component,
        pga_rank=pga_rank,
        pga_g=pga_g,
        damping_ratio=damping_ratio,
        response_curves=response_curves,
    )
    time_metrics = compare_time_series(our_time, our_acc, db_time, db_acc)
    db_vs_flat = next(
        row
        for row in response_metrics
        if row["curve_name"] == "Response from Database processed record"
        and row["reference_curve"].startswith("Database flatfile")
    )
    our_vs_flat = next(
        row
        for row in response_metrics
        if row["curve_name"] == OUR_CORRECTED_DATABASE_TIME and row["reference_curve"].startswith("Database flatfile")
    )
    our_vs_db = next(
        row
        for row in response_metrics
        if row["curve_name"] == OUR_CORRECTED_DATABASE_TIME and row["reference_curve"] == "Response from Database processed record"
    )
    figure_id = f"rank{pga_rank:02d}_{record_id}_{component}_fas_response_comparison"
    summary = {
        "PGA_rank": pga_rank,
        "RecordID": record_id,
        "component": component,
        "PGA_g_database_reported": pga_g,
        "n_common_acc_samples": int(time_metrics.get("n_common_samples", 0)),
        "acc_rmse_our_vs_database_processed": time_metrics.get("rmse", math.nan),
        "acc_correlation_our_vs_database_processed": time_metrics.get("correlation", math.nan),
        "response_log10_rmse_database_processed_vs_flatfile": db_vs_flat.get("log10_psa_rmse", math.nan),
        "response_median_ratio_database_processed_to_flatfile": db_vs_flat.get("median_ratio", math.nan),
        "response_log10_rmse_our_vs_flatfile": our_vs_flat.get("log10_psa_rmse", math.nan),
        "response_median_ratio_our_to_flatfile": our_vs_flat.get("median_ratio", math.nan),
        "response_log10_rmse_our_vs_database_processed": our_vs_db.get("log10_psa_rmse", math.nan),
        "response_median_ratio_our_to_database_processed": our_vs_db.get("median_ratio", math.nan),
        "pre_noise_seconds": float(candidate.get("pre_noise_seconds", 0.0)) if candidate else math.nan,
        "raw_window_start_time": float(candidate.get("raw_window_start_time", math.nan)) if candidate else math.nan,
        "figure_id": figure_id,
    }
    return {
        "figure_id": figure_id,
        "RecordID": record_id,
        "component": component,
        "PGA_rank": pga_rank,
        "PGA_g_database_reported": pga_g,
        "damping_ratio": damping_ratio,
        "common_time": common_time,
        "common_our_acc": common_our_acc,
        "common_db_acc": common_db_acc,
        "periods_with_pga": periods_with_pga,
        "response_curves": response_curves,
        "fas_values": fas_values,
        "response_values": response_values,
        "response_metrics": response_metrics,
        "summary": summary,
    }


def _fas_value_rows(
    record_id: str,
    component: str,
    pga_rank: int,
    pga_g: float,
    processed_refs: dict[str, dict[str, Any]],
    candidate: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for signal_type in SIGNAL_TYPES:
        reference = processed_refs.get(signal_type, {})
        ref_time = _array(reference.get("time", []))
        ref_values = _array(reference.get("values", []))
        cand_time = _array(candidate.get("time", []))
        cand_values = _array(candidate.get(signal_type, []))
        common_time, common_our, common_database = _common_time_arrays(cand_time, cand_values, ref_time, ref_values)
        if common_time.size < 4:
            rows.append(
                {
                    "PGA_rank": pga_rank,
                    "RecordID": record_id,
                    "component": component,
                    "PGA_g_database_reported": pga_g,
                    "signal_type": signal_type,
                    "curve_name": "SKIPPED_NO_COMMON_TIME",
                    "frequency_hz": math.nan,
                    "FAS": math.nan,
                    "notes": "processed signals do not share enough common time",
                }
            )
            continue
        try:
            freq, fas_our = compute_fas(common_time, common_our)
            _, fas_database = compute_fas(common_time, common_database)
        except Exception as exc:  # noqa: BLE001 - write skipped row with detail.
            rows.append(
                {
                    "PGA_rank": pga_rank,
                    "RecordID": record_id,
                    "component": component,
                    "PGA_g_database_reported": pga_g,
                    "signal_type": signal_type,
                    "curve_name": "SKIPPED_FAS_FAILED",
                    "frequency_hz": math.nan,
                    "FAS": math.nan,
                    "notes": str(exc),
                }
            )
            continue
        for curve_name, fas in [
            ("Database processed record", fas_database),
            (OUR_CORRECTED_DATABASE_TIME, fas_our),
        ]:
            for frequency, value in zip(freq, fas, strict=False):
                rows.append(
                    {
                        "PGA_rank": pga_rank,
                        "RecordID": record_id,
                        "component": component,
                        "PGA_g_database_reported": pga_g,
                        "signal_type": signal_type,
                        "curve_name": curve_name,
                        "frequency_hz": float(frequency),
                        "FAS": float(value) if np.isfinite(value) else math.nan,
                        "notes": "FAS derived from processed time signals on common database time grid.",
                    }
                )
    return rows


def _response_value_rows(
    *,
    record_id: str,
    component: str,
    pga_rank: int,
    pga_g: float,
    damping_ratio: float,
    periods_with_pga: np.ndarray,
    response_curves: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    reference_curve = f"Database flatfile PGA plus PSa_g_{component}"
    for curve_name, values in response_curves.items():
        for period, value in zip(periods_with_pga, values, strict=False):
            rows.append(
                {
                    "PGA_rank": pga_rank,
                    "RecordID": record_id,
                    "component": component,
                    "PGA_g_database_reported": pga_g,
                    "damping_ratio": damping_ratio,
                    "period_sec": float(period),
                    "period_label": "PGA_T0" if float(period) == 0.0 else f"T_{float(period):g}s",
                    "curve_name": curve_name,
                    "PSa_g": float(value) if np.isfinite(value) else math.nan,
                    "database_reference_curve": reference_curve,
                    "notes": (
                        "T=0 row is explicit PGA; periods at or below the sampling-resolution limit "
                        "use the PGA high-frequency limit."
                    ),
                }
            )
    return rows


def _response_metric_rows(
    *,
    record_id: str,
    component: str,
    pga_rank: int,
    pga_g: float,
    damping_ratio: float,
    response_curves: dict[str, np.ndarray],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    flat_name = f"Database flatfile PGA plus PSa_g_{component}"
    db_name = "Response from Database processed record"
    references = {
        flat_name: response_curves[flat_name],
        db_name: response_curves[db_name],
    }
    for reference_name, reference in references.items():
        for curve_name, values in response_curves.items():
            if curve_name == reference_name:
                continue
            if reference_name == db_name and curve_name.startswith("Database flatfile"):
                continue
            rows.append(
                {
                    "PGA_rank": pga_rank,
                    "RecordID": record_id,
                    "component": component,
                    "PGA_g_database_reported": pga_g,
                    "damping_ratio": damping_ratio,
                    "reference_curve": reference_name,
                    "curve_name": curve_name,
                    **_log_metrics(reference, values),
                }
            )
    return rows


def compute_response_spectrum_nigam_jennings(
    acc: np.ndarray,
    dt: float,
    periods: np.ndarray,
    damping: float = 0.05,
    output: str = "psa_g",
) -> np.ndarray:
    """Exact SDOF response spectrum using Nigam-Jennings (1969) method."""
    acc = np.asarray(acc, dtype=float)
    periods = np.asarray(periods, dtype=float)
    
    if acc.size < 3 or dt <= 0:
        return np.full(periods.shape, math.nan)
        
    pga_mps2 = float(np.nanmax(np.abs(acc)))
    shortest_resolved_period = 2.0 * dt
    out = []
    
    for period in periods:
        if not np.isfinite(period) or period < 0:
            out.append(math.nan)
            continue
        if period == 0.0 or period <= shortest_resolved_period:
            out.append(pga_mps2)
            continue
            
        omega = 2.0 * np.pi / float(period)
        omega_d = omega * np.sqrt(1.0 - damping**2)
        
        E = math.exp(-damping * omega * dt)
        S = math.sin(omega_d * dt)
        C = math.cos(omega_d * dt)
        
        # Matrix A (Transition)
        A11 = E * (damping / math.sqrt(1.0 - damping**2) * S + C)
        A12 = E / omega_d * S
        A21 = -omega * E / math.sqrt(1.0 - damping**2) * S
        A22 = E * (C - damping / math.sqrt(1.0 - damping**2) * S)
        
        # Matrix B (Load)
        B11 = E * (((2.0 * damping**2 - 1.0) / (omega**2 * dt) + damping / omega) * S / omega_d + (2.0 * damping / (omega**3 * dt) + 1.0 / omega**2) * C) - 2.0 * damping / (omega**3 * dt)
        B12 = -E * ((2.0 * damping**2 - 1.0) / (omega**2 * dt) * S / omega_d + 2.0 * damping / (omega**3 * dt) * C) - 1.0 / omega**2 + 2.0 * damping / (omega**3 * dt)
        
        B21 = E * (((2.0 * damping**2 - 1.0) / (omega**2 * dt) + damping / omega) * (C - damping / math.sqrt(1.0 - damping**2) * S) - (2.0 * damping / (omega**3 * dt) + 1.0 / omega**2) * (omega_d * S + damping * omega * C)) + 1.0 / (omega**2 * dt)
        B22 = -E * ((2.0 * damping**2 - 1.0) / (omega**2 * dt) * (C - damping / math.sqrt(1.0 - damping**2) * S) - 2.0 * damping / (omega**3 * dt) * (omega_d * S + damping * omega * C)) - 1.0 / (omega**2 * dt)
        
        u, v = 0.0, 0.0
        max_u = 0.0
        
        for i in range(len(acc) - 1):
            a_i = acc[i]
            a_i1 = acc[i+1]
            u_next = A11 * u + A12 * v + B11 * a_i + B12 * a_i1
            v_next = A21 * u + A22 * v + B21 * a_i + B22 * a_i1
            u, v = u_next, v_next
            if abs(u) > max_u:
                max_u = abs(u)
                
        psa_mps2 = omega**2 * max_u
        out.append(psa_mps2)
        
    out = np.asarray(out, dtype=float)
    if output == "psa_g":
        return out / GRAVITY_MPS2
    return out

def pseudo_acceleration_response_spectrum(
    time: np.ndarray,
    acc_mps2: np.ndarray,
    periods: np.ndarray,
    *,
    damping: float,
    method: str = "zoh",
) -> np.ndarray:
    time = np.asarray(time, dtype=float)
    acc = np.asarray(acc_mps2, dtype=float)
    periods = np.asarray(periods, dtype=float)
    finite = np.isfinite(time) & np.isfinite(acc)
    time = time[finite]
    acc = acc[finite]
    if time.size < 3:
        return np.full(periods.shape, math.nan)
    dt = float(np.nanmedian(np.diff(time)))
    if not np.isfinite(dt) or dt <= 0:
        return np.full(periods.shape, math.nan)
    out = []
    pga = float(np.nanmax(np.abs(acc))) / GRAVITY_MPS2
    shortest_resolved_period = 2.0 * dt
    for period in periods:
        if not np.isfinite(period) or period < 0:
            out.append(math.nan)
            continue
        if period == 0.0 or period <= shortest_resolved_period:
            out.append(pga)
            continue
        omega = 2.0 * np.pi / float(period)
        
        if method == "newmark":
            gamma = 0.5
            beta = 0.25
            c = 2.0 * damping * omega
            k = omega ** 2
            m = 1.0
            
            k_hat = k + (gamma / (beta * dt)) * c + (1.0 / (beta * dt ** 2)) * m
            a = (1.0 / (beta * dt)) * m + (gamma / beta) * c
            b = (1.0 / (2.0 * beta)) * m + dt * (gamma / (2.0 * beta) - 1.0) * c
            
            u = 0.0
            v = 0.0
            a_acc = -acc[0]
            max_u = 0.0
            
            for i in range(len(acc) - 1):
                dp = -(acc[i+1] - acc[i])
                dp_hat = dp + a * v + b * a_acc
                du = dp_hat / k_hat
                dv = (gamma / (beta * dt)) * du - (gamma / beta) * v + dt * (1.0 - gamma / (2.0 * beta)) * a_acc
                da = (1.0 / (beta * dt ** 2)) * du - (1.0 / (beta * dt)) * v - (1.0 / (2.0 * beta)) * a_acc
                u += du
                v += dv
                a_acc += da
                if abs(u) > max_u:
                    max_u = abs(u)
        else:
            a_mat = np.array([[0.0, 1.0], [-omega * omega, -2.0 * damping * omega]], dtype=float)
            b_mat = np.array([[0.0], [-1.0]], dtype=float)
            ad, bd, _, _, _ = cont2discrete((a_mat, b_mat, np.eye(2), np.zeros((2, 1))), dt, method=method)
            x = np.zeros(2, dtype=float)
            max_u = 0.0
            for ag in acc:
                x = ad @ x + bd[:, 0] * float(ag)
                max_u = max(max_u, abs(float(x[0])))
        out.append((omega * omega * max_u) / GRAVITY_MPS2)
    return np.asarray(out, dtype=float)


def _plot_component_comparison(comparison: dict[str, Any], figure_dirs: dict[str, Path]) -> dict[str, Path]:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.4))
    axes = axes.ravel()
    record_id = str(comparison["RecordID"])
    component = str(comparison["component"])
    pga_rank = int(comparison["PGA_rank"])
    pga_g = float(comparison["PGA_g_database_reported"])
    periods = np.asarray(comparison["periods_with_pga"], dtype=float)
    plot_periods = _periods_for_log_plot(periods)
    response_curves = comparison["response_curves"]
    database_color = "#111111"
    own_color = "#d62728"

    ax = axes[0]
    common_time = _array(comparison.get("common_time", []))
    common_db_acc = _array(comparison.get("common_db_acc", []))
    common_our_acc = _array(comparison.get("common_our_acc", []))
    if common_time.size and common_db_acc.size and common_our_acc.size:
        ax.plot(common_time, common_db_acc, color=database_color, linewidth=0.9, label="Base de datos")
        ax.plot(common_time, common_our_acc, color=own_color, linestyle="--", linewidth=0.9, label="Procesamiento propio")
        metrics = compare_time_series(common_time, common_our_acc, common_time, common_db_acc)
        ax.text(
            0.02,
            0.98,
            f"RMSE={_fmt(metrics.get('rmse'))}\ncorr={_fmt(metrics.get('correlation'))}",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#cccccc", "linewidth": 0.5},
        )
    else:
        ax.text(0.5, 0.5, "No common acceleration time series", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("(a) Processed acceleration")
    ax.set_xlabel("Database processed time (s)")
    ax.set_ylabel("Acceleration (m/s^2)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[1]
    try:
        freq, fas_db = compute_fas(common_time, common_db_acc)
        _, fas_our = compute_fas(common_time, common_our_acc)
        mask = np.isfinite(freq) & (freq > 0) & np.isfinite(fas_db) & np.isfinite(fas_our) & (fas_db > 0) & (fas_our > 0)
        ax.loglog(freq[mask], fas_db[mask], color=database_color, linewidth=1.0, label="Base de datos")
        ax.loglog(freq[mask], fas_our[mask], color=own_color, linestyle="--", linewidth=1.0, label="Procesamiento propio")
    except Exception as exc:  # noqa: BLE001 - plotting diagnostic.
        ax.text(0.5, 0.5, f"FAS failed: {exc}", ha="center", va="center", transform=ax.transAxes)
    ax.set_title("(b) Acceleration FAS")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("FAS")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[2]
    flat_name = next(name for name in response_curves if name.startswith("Database flatfile"))
    for curve_name, label, color, linestyle in [
        (flat_name, "Base de datos", database_color, "-"),
        (OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio (ZOH)", own_color, "--"),
        (f"{OUR_CORRECTED_DATABASE_TIME} (Newmark)", "Procesamiento propio (Newmark)", "#1f77b4", ":"),
        (f"{OUR_CORRECTED_DATABASE_TIME} (Nigam-Jennings 5%)", "Procesamiento propio (Nigam-Jennings 5%)", "#e377c2", "-."), 
    ]:
        values = np.asarray(response_curves[curve_name], dtype=float)
        mask = np.isfinite(plot_periods) & np.isfinite(values) & (values > 0)
        ax.loglog(
            plot_periods[mask],
            values[mask],
            color=color,
            linestyle=linestyle,
            marker="o",
            markersize=2.4,
            linewidth=1.25,
            label=label,
        )
    ax.set_title("(c) 5% damped response spectrum")
    ax.set_xlabel("Period T (s); leftmost point is PGA")
    ax.set_ylabel("PSa (g)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[3]
    flat_values = np.asarray(response_curves[flat_name], dtype=float)
    for curve_name, label, color, linestyle in [
        (OUR_CORRECTED_DATABASE_TIME, "Procesamiento propio (ZOH) - Base de datos", own_color, "--"),
        (f"{OUR_CORRECTED_DATABASE_TIME} (Newmark)", "Procesamiento propio (Newmark) - Base de datos", "#1f77b4", ":"),
        (f"{OUR_CORRECTED_DATABASE_TIME} (Nigam-Jennings 5%)", "Procesamiento propio (Nigam-Jennings 5%) - Base de datos", "#e377c2", "-."), 
    ]:
        own_values = np.asarray(response_curves[curve_name], dtype=float)
        mask = np.isfinite(plot_periods) & np.isfinite(flat_values) & np.isfinite(own_values) & (flat_values > 0) & (own_values > 0)
        ax.semilogx(
            plot_periods[mask],
            own_values[mask] - flat_values[mask],
            color=color,
            linestyle=linestyle,
            marker="o",
            markersize=2.4,
            linewidth=1.25,
            label=label,
        )
    ax.axhline(0.0, color=database_color, linewidth=0.9, label="Base de datos")
    ax.set_title("(d) Response difference from flatfile PGA+PSa")
    ax.set_xlabel("Period T (s); leftmost point is PGA")
    ax.set_ylabel("PSa difference (g)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)

    fig.suptitle(
        f"FAS and response comparison: rank {pga_rank} {record_id} {component} "
        f"(PGA={pga_g:.3f} g)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    stem = comparison["figure_id"]
    paths = {
        "png": figure_dirs["png"] / f"{stem}.png",
        "pdf": figure_dirs["pdf"] / f"{stem}.pdf",
        "svg": figure_dirs["svg"] / f"{stem}.svg",
    }
    fig.savefig(paths["png"], dpi=220)
    fig.savefig(paths["pdf"])
    fig.savefig(paths["svg"])
    plt.close(fig)
    return paths


def _eligible_component_ranking(master: pd.DataFrame, availability: pd.DataFrame, *, min_database_pga_g: float) -> pd.DataFrame:
    per_h5 = build_per_h5_availability(availability)
    master = master.copy()
    master["_h5_filename_key"] = master["h5_filename"].astype(str)
    per_h5["_h5_filename_key"] = per_h5["h5_filename"].astype(str)
    merged = master.merge(per_h5, how="inner", on="_h5_filename_key", suffixes=("", "_availability"))
    for column in ["PGA_g_N", "PGA_g_E", "PGA_g_Z"]:
        merged[column] = pd.to_numeric(merged.get(column), errors="coerce")
    rows: list[dict[str, Any]] = []
    for _, row in merged.iterrows():
        complete = (
            bool(row.get("processed_acc_complete"))
            and bool(row.get("processed_vel_complete"))
            and bool(row.get("processed_dis_complete"))
        )
        if not complete:
            continue
        for component in ["N", "E", "Z"]:
            pga = row.get(f"PGA_g_{component}")
            if pd.notna(pga) and float(pga) >= float(min_database_pga_g):
                rows.append(
                    {
                        "RecordID": str(row.get("RecordID")),
                        "component": component,
                        "PGA_g": float(pga),
                        "Mw": row.get("Mw"),
                        "EventID": row.get("EventID"),
                        "StationID": row.get("StationID"),
                        "TectonicType": row.get("TectonicType"),
                        "h5_filename": row.get("h5_filename"),
                    }
                )
    ranking = pd.DataFrame(rows)
    if ranking.empty:
        return pd.DataFrame(columns=["PGA_rank", "RecordID", "component", "PGA_g"])
    ranking = ranking.sort_values(["PGA_g", "Mw"], ascending=[False, False], na_position="last").reset_index(drop=True)
    ranking.insert(0, "PGA_rank", np.arange(1, len(ranking) + 1))
    return ranking


def _select_targets(
    ranking: pd.DataFrame,
    *,
    record_ids: list[str] | None,
    components: list[str] | None,
    ranks: list[int] | None,
    max_components: int | None,
) -> pd.DataFrame:
    targets = ranking.copy()
    if record_ids:
        wanted = {str(value) for value in record_ids}
        targets = targets[targets["RecordID"].astype(str).isin(wanted)]
    if components:
        wanted_components = {str(value) for value in components}
        targets = targets[targets["component"].astype(str).isin(wanted_components)]
    if ranks:
        wanted_ranks = {int(value) for value in ranks}
        targets = targets[targets["PGA_rank"].astype(int).isin(wanted_ranks)]
    if max_components is not None and int(max_components) > 0:
        targets = targets.head(int(max_components))
    return targets.reset_index(drop=True)


def _attach_corrected_database_time_reprocessing(
    contexts: list[dict[str, Any]],
    config: dict[str, Any],
    pre_noise_offsets: dict[tuple[str, str], float],
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for context in contexts:
        updated = dict(context)
        record_id = str(context.get("RecordID", ""))
        component = str(context.get("component", ""))
        pre_noise_seconds = float(pre_noise_offsets.get((record_id, component), 0.0))
        candidate, alignment = _build_corrected_database_time_candidate(
            context,
            config,
            pre_noise_seconds=pre_noise_seconds,
        )
        reprocessed = dict(context.get("reprocessed", {})) if isinstance(context.get("reprocessed"), dict) else {}
        if candidate:
            reprocessed[DATABASE_TIME_COMMON] = candidate
        updated["reprocessed"] = reprocessed
        updated["database_time_alignment"] = alignment
        out.append(updated)
    return out


def _rename_database_time_tables_for_corrected_start(tables: dict[str, pd.DataFrame]) -> None:
    corrected_mode = "database_processed_time_grid_from_corrected_start"
    for name in ["replication_signal_metrics", "processed_frequency_metrics"]:
        table = tables.get(name)
        if table is None or table.empty:
            continue
        mask = pd.Series(True, index=table.index)
        if "trace_scope" in table:
            mask &= table["trace_scope"].astype(str) == DATABASE_TIME_COMMON
        if "effective_trace_scope" in table:
            mask &= table["effective_trace_scope"].astype(str) == DATABASE_TIME_COMMON
        if "our_curve_name" in table:
            table.loc[mask, "our_curve_name"] = OUR_CORRECTED_DATABASE_TIME
        if "time_alignment_mode" in table:
            table.loc[mask, "time_alignment_mode"] = corrected_mode
    summary = tables.get("replication_component_summary")
    if summary is not None and not summary.empty and "comparison_status" in summary:
        summary["comparison_status"] = summary["comparison_status"].astype(str)


def _build_corrected_database_time_candidate(
    context: dict[str, Any],
    config: dict[str, Any],
    *,
    pre_noise_seconds: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    reference = dict(context.get("processed_refs", {}).get("acc", {}))
    ref_time = _array(reference.get("time", []))
    raw_time = _array(context.get("raw_time", []))
    raw_acc = _array(context.get("raw_acc", []))
    summary = dict(context.get("summary", {}))
    metadata = dict(context.get("metadata", {}))
    noise_start = _first_finite(summary.get("NoiseStart"), metadata.get("NoiseStart"))
    coda_end = _first_finite(summary.get("CodaEnd"), metadata.get("CodaEnd"))
    flc = _first_finite(summary.get("f_lc_database_reported"), metadata.get(f"f_lc_{component}"))
    fhc = _first_finite(summary.get("f_hc_database_reported"), metadata.get(f"f_hc_{component}"))
    raw_window_start = noise_start - float(pre_noise_seconds) if np.isfinite(noise_start) else math.nan
    raw_window_end = math.nan
    if ref_time.size:
        raw_window_end = raw_window_start + float(ref_time[-1] - ref_time[0])
    base = {
        "RecordID": record_id,
        "component": component,
        "time_alignment_mode": "database_processed_time_grid_from_corrected_start",
        "reference_signal": f"processed_{component}_acc",
        "raw_window_start_time": raw_window_start,
        "raw_window_end_time": raw_window_end,
        "raw_window_duration": raw_window_end - raw_window_start if np.isfinite(raw_window_end) and np.isfinite(raw_window_start) else math.nan,
        "reference_time_start": float(ref_time[0]) if ref_time.size else math.nan,
        "reference_time_end": float(ref_time[-1]) if ref_time.size else math.nan,
        "reference_duration": float(ref_time[-1] - ref_time[0]) if ref_time.size >= 2 else math.nan,
        "reference_n_samples": int(ref_time.size),
        "noise_start": noise_start,
        "coda_end": coda_end,
        "extends_beyond_coda_end_seconds": max(0.0, raw_window_end - coda_end) if np.isfinite(raw_window_end) and np.isfinite(coda_end) else math.nan,
        "ends_before_coda_end_seconds": max(0.0, coda_end - raw_window_end) if np.isfinite(raw_window_end) and np.isfinite(coda_end) else math.nan,
        "time_vector_matches_database_boolean": False,
        "status": "FAILED",
        "notes": "",
        "pre_noise_seconds": float(pre_noise_seconds),
    }
    failure = _corrected_candidate_failure(ref_time, raw_time, raw_acc, noise_start, flc, fhc)
    if failure:
        return {}, {**base, "status": failure, "notes": failure}
    if not np.isfinite(raw_window_start) or not np.isfinite(raw_window_end):
        return {}, {**base, "status": "SKIPPED_INVALID_CORRECTED_WINDOW", "notes": "corrected raw window has non-finite bounds"}
    raw_min = float(np.nanmin(raw_time))
    raw_max = float(np.nanmax(raw_time))
    if raw_window_start < raw_min or raw_window_end > raw_max:
        detail = f"target raw window [{raw_window_start:g}, {raw_window_end:g}] outside raw range [{raw_min:g}, {raw_max:g}]"
        return {}, {**base, "status": "SKIPPED_CORRECTED_WINDOW_OUTSIDE_RAW", "notes": detail}

    ref_relative = ref_time - ref_time[0]
    target_raw_time = raw_window_start + ref_relative
    order = np.argsort(raw_time)
    raw_time_sorted = raw_time[order]
    raw_acc_sorted = raw_acc[order]
    finite = np.isfinite(raw_time_sorted) & np.isfinite(raw_acc_sorted)
    raw_time_sorted = raw_time_sorted[finite]
    raw_acc_sorted = raw_acc_sorted[finite]
    acc_on_database_time = np.interp(target_raw_time, raw_time_sorted, raw_acc_sorted)
    processing = config.get("processing", config)
    if processing.get("demean", {}).get("remove_mean_before_filter", True):
        acc_on_database_time = acc_on_database_time - float(np.nanmean(acc_on_database_time))
    try:
        candidate = process_signal_with_flc(ref_time, acc_on_database_time, flc=flc, fhc=fhc, config=config)
    except Exception as exc:  # noqa: BLE001 - report candidate construction failures.
        return {}, {**base, "status": "FAILED_CORRECTED_DATABASE_TIME_REPROCESSING", "notes": str(exc)}
    candidate["time_alignment_mode"] = "database_processed_time_grid_from_corrected_start"
    candidate["pre_noise_seconds"] = float(pre_noise_seconds)
    candidate["raw_window_start_time"] = raw_window_start
    candidate["raw_window_end_time"] = raw_window_end
    candidate["reference_time"] = ref_time
    matches = bool(candidate.get("time", np.array([])).size == ref_time.size and np.allclose(candidate.get("time"), ref_time, rtol=0.0, atol=1.0e-9))
    notes = (
        f"raw window starts {float(pre_noise_seconds):.3f} s before NoiseStart "
        "and follows the database processed time grid"
    )
    return candidate, {**base, "status": "OK", "time_vector_matches_database_boolean": matches, "notes": notes}


def _corrected_candidate_failure(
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
    if not np.isfinite(noise_start):
        return "SKIPPED_MISSING_NOISE_START"
    if not np.isfinite(flc) or not np.isfinite(fhc):
        return "SKIPPED_MISSING_DATABASE_FILTERS"
    return ""


def _pre_noise_offsets(path: Path) -> dict[tuple[str, str], float]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    offsets: dict[tuple[str, str], float] = {}
    for _, row in df.iterrows():
        key = (str(row.get("RecordID")), str(row.get("component")))
        offsets[key] = _safe_float(row.get("best_acc_rmse_pre_noise_seconds"), default=0.0)
    return offsets


def _log_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    mask = np.isfinite(ref) & np.isfinite(cand) & (ref > 0) & (cand > 0)
    if mask.sum() < 2:
        return {
            "status": "SKIPPED_INSUFFICIENT_VALID_PERIODS",
            "n_periods": int(mask.sum()),
            "log10_psa_rmse": math.nan,
            "log10_psa_mae": math.nan,
            "log10_psa_bias": math.nan,
            "log10_correlation": math.nan,
            "median_ratio": math.nan,
            "max_abs_log10_difference": math.nan,
            "pga_t0_reference": math.nan,
            "pga_t0_candidate": math.nan,
            "pga_t0_ratio": math.nan,
        }
    log_ref = np.log10(ref[mask])
    log_cand = np.log10(cand[mask])
    diff = log_cand - log_ref
    ratio = cand[mask] / ref[mask]
    ref_pga = float(ref[0]) if ref.size else math.nan
    cand_pga = float(cand[0]) if cand.size else math.nan
    return {
        "status": "OK",
        "n_periods": int(mask.sum()),
        "log10_psa_rmse": float(np.sqrt(np.mean(diff**2))),
        "log10_psa_mae": float(np.mean(np.abs(diff))),
        "log10_psa_bias": float(np.mean(diff)),
        "log10_correlation": _correlation(log_ref, log_cand),
        "median_ratio": float(np.median(ratio)),
        "max_abs_log10_difference": float(np.max(np.abs(diff))),
        "pga_t0_reference": ref_pga,
        "pga_t0_candidate": cand_pga,
        "pga_t0_ratio": float(cand_pga / ref_pga) if np.isfinite(ref_pga) and ref_pga > 0 else math.nan,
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
    if cand_t.size < 2 or ref_t.size < 2 or cand_t.size != cand_y.size or ref_t.size != ref_y.size:
        return np.array([]), np.array([]), np.array([])
    start = max(float(np.nanmin(cand_t)), float(np.nanmin(ref_t)))
    end = min(float(np.nanmax(cand_t)), float(np.nanmax(ref_t)))
    if not np.isfinite(start) or not np.isfinite(end) or end <= start:
        return np.array([]), np.array([]), np.array([])
    mask = (cand_t >= start) & (cand_t <= end)
    common_t = cand_t[mask]
    common_y = cand_y[mask]
    if common_t.size < 2:
        return np.array([]), np.array([]), np.array([])
    ref_interp = np.interp(common_t, ref_t, ref_y)
    finite = np.isfinite(common_t) & np.isfinite(common_y) & np.isfinite(ref_interp)
    return common_t[finite], common_y[finite], ref_interp[finite]


def _periods_for_log_plot(periods: np.ndarray) -> np.ndarray:
    plot_periods = np.asarray(periods, dtype=float).copy()
    positive = plot_periods[np.isfinite(plot_periods) & (plot_periods > 0)]
    if positive.size == 0:
        return plot_periods
    plot_periods[plot_periods == 0.0] = float(np.nanmin(positive)) * 0.5
    return plot_periods


def _write_report(
    *,
    output_dir: Path,
    targets: pd.DataFrame,
    summary: pd.DataFrame,
    fas_metrics: pd.DataFrame,
    response_metrics: pd.DataFrame,
    table_paths: list[Path],
    manifest_path: Path,
) -> Path:
    lines = [
        "# FAS and response comparison against database results",
        "",
        "This output compares our corrected database-time reprocessing against H5 `Processed_data` time signals, FAS derived from those processed time signals, and flatfile `PGA_g_<component>` plus `PSa_g_<component>` response spectra.",
        "",
        "FAS is not a database-provided product in the inspected H5 files; it is derived here from processed time-domain signals on the common database time grid.",
        "",
        "The reprocessed raw window starts at `NoiseStart - best_acc_rmse_pre_noise_seconds` when a pre-noise alignment diagnostic is available; otherwise the offset is `0 s`. The output time vector remains exactly the H5 `Processed_data` time vector for pointwise comparison.",
        "",
        "For response spectra computed from sampled time signals, periods at or below `2 * dt` are assigned the PGA high-frequency limit.",
        "",
        "## Targets",
        "",
    ]
    for row in targets.itertuples(index=False):
        lines.append(
            f"- rank `{int(row.PGA_rank)}`: `{row.RecordID} {row.component}`, "
            f"PGA `{float(row.PGA_g):.4g} g`, H5 `{row.h5_filename}`."
        )
    lines.extend(["", "## Summary", ""])
    if summary.empty:
        lines.append("- No summary rows were produced.")
    else:
        for row in summary.itertuples(index=False):
            lines.append(
                f"- `{row.RecordID} {row.component}`: time corr `{_fmt(row.acc_correlation_our_vs_database_processed)}`, "
                f"pre-noise offset `{_fmt(row.pre_noise_seconds)} s`, "
                f"response median ratio our/flatfile `{_fmt(row.response_median_ratio_our_to_flatfile)}`, "
                f"our/database-processed response RMSE `{_fmt(row.response_log10_rmse_our_vs_database_processed)}`."
            )
    ok_fas = fas_metrics[fas_metrics["status"].astype(str) == "OK"] if not fas_metrics.empty and "status" in fas_metrics else pd.DataFrame()
    ok_response = response_metrics[response_metrics["status"].astype(str) == "OK"] if not response_metrics.empty and "status" in response_metrics else pd.DataFrame()
    lines.extend(
        [
            "",
            "## Counts",
            "",
            f"- Target components: `{len(targets)}`.",
            f"- Completed FAS metric rows: `{len(ok_fas)}`.",
            f"- Completed response metric rows: `{len(ok_response)}`.",
            "",
            "## Outputs",
            "",
        ]
    )
    for path in table_paths:
        lines.append(f"- `{path}`")
    lines.append(f"- `{manifest_path}`")
    path = output_dir / "fas_response_comparison_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _array(value: Any) -> np.ndarray:
    return np.asarray(value if value is not None else [], dtype=float)


def _first_finite(*values: Any) -> float:
    for value in values:
        number = _safe_float(value, default=math.nan)
        if np.isfinite(number):
            return number
    return math.nan


def _safe_float(value: Any, *, default: float = math.nan) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _fmt(value: Any) -> str:
    number = _safe_float(value, default=math.nan)
    if not np.isfinite(number):
        return "n/a"
    if abs(number) >= 1000 or (abs(number) < 0.001 and number != 0):
        return f"{number:.2e}"
    return f"{number:.3g}"


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
