"""Compare database response spectra against spectra from processed time signals.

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
from efecto_filtrado.validation.compare_processed_signals import compare_time_series
from efecto_filtrado.validation.flc_impact_metrics import process_signal_with_flc
from efecto_filtrado.validation.h5_signal_availability import build_per_h5_availability
from efecto_filtrado.validation.trace_scope_audit import build_trace_scope_figure_contexts


GRAVITY_MPS2 = 9.80665
DEFAULT_RANKS = [2, 3]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate response-spectrum comparison for ranked PGA records with explicit T=0 PGA."
    )
    parser.add_argument("--ranks", nargs="*", type=int, default=DEFAULT_RANKS)
    parser.add_argument("--master-index", default="data_index/master_record_index.csv")
    parser.add_argument("--availability-summary", default="data_index/h5_signal_availability_summary.csv")
    parser.add_argument("--pre-noise-summary", default="outputs/08_database_replication_comparison/pre_noise_alignment_test_ranked_pga/ranked_pga_pre_noise_alignment_aggregate_summary.csv")
    parser.add_argument("--output-dir", default="outputs/08_database_replication_comparison/response_comparison_ranked_pga")
    parser.add_argument("--damping-ratio", type=float, default=0.05)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _resolve_project_path(args.output_dir)
    table_dir = output_dir / "tables"
    figure_dirs = {
        "png": output_dir / "figures" / "png",
        "pdf": output_dir / "figures" / "pdf",
        "svg": output_dir / "figures" / "svg",
    }
    for path in [table_dir, *figure_dirs.values()]:
        path.mkdir(parents=True, exist_ok=True)

    master_path = _resolve_project_path(args.master_index)
    availability_path = _resolve_project_path(args.availability_summary)
    master = pd.read_csv(master_path, low_memory=False)
    availability = pd.read_csv(availability_path, low_memory=False)
    ranking = _eligible_component_ranking(master, availability)
    ranking.to_csv(table_dir / "eligible_processed_signal_pga_ranking.csv", index=False)

    targets = ranking[ranking["PGA_rank"].isin(args.ranks)].copy()
    if targets.empty:
        raise SystemExit(f"No eligible components found for ranks: {args.ranks}")
    pre_noise_offsets = _pre_noise_offsets(_resolve_project_path(args.pre_noise_summary))

    flat_cfg = config["defaults"].get("flatfiles", {})
    records = read_records_flatfile(
        config["paths"]["records_flatfile"],
        missing_value=flat_cfg.get("missing_value_code", -999),
        vector_columns=flat_cfg.get("vector_columns"),
    )
    records_by_id = {str(row.RecordID): row._asdict() for row in records.itertuples(index=False)}
    summary_df, _metrics_df, contexts = build_trace_scope_figure_contexts(
        sorted(targets["RecordID"].astype(str).unique()),
        master,
        config,
    )
    _ = summary_df  # retained for debugging in local sessions.
    contexts_by_key = {(str(ctx.get("RecordID")), str(ctx.get("component"))): ctx for ctx in contexts}

    values_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    manifest_rows: list[dict[str, Any]] = []
    for target in targets.itertuples(index=False):
        record_id = str(target.RecordID)
        component = str(target.component)
        rank = int(target.PGA_rank)
        best_pre_noise = float(pre_noise_offsets.get((record_id, component), 0.0))
        result = _build_case(
            record_id=record_id,
            component=component,
            pga_rank=rank,
            pga_g=float(target.PGA_g),
            best_pre_noise_seconds=best_pre_noise,
            context=contexts_by_key[(record_id, component)],
            flat_record=records_by_id[record_id],
            config=config,
            damping_ratio=float(args.damping_ratio),
            figure_dirs=figure_dirs,
        )
        values_rows.extend(result["values"])
        metric_rows.extend(result["metrics"])
        manifest_rows.append(result["manifest"])

    values = pd.DataFrame(values_rows)
    metrics = pd.DataFrame(metric_rows)
    manifest = pd.DataFrame(manifest_rows)
    values_path = table_dir / "response_spectrum_values.csv"
    metrics_path = table_dir / "response_spectrum_metrics.csv"
    manifest_path = output_dir / "response_comparison_manifest.csv"
    values.to_csv(values_path, index=False)
    metrics.to_csv(metrics_path, index=False)
    manifest.to_csv(manifest_path, index=False)
    report_path = _write_report(output_dir, targets, metrics, values_path, metrics_path, manifest_path)

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(targets),
        input_paths=[master_path, availability_path, args.pre_noise_summary, config["paths"]["records_flatfile"]],
    )
    print(f"Output: {output_dir}")
    print(f"Values: {values_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Manifest: {manifest_path}")
    print(f"Report: {report_path}")


def _build_case(
    *,
    record_id: str,
    component: str,
    pga_rank: int,
    pga_g: float,
    best_pre_noise_seconds: float,
    context: dict[str, Any],
    flat_record: dict[str, Any],
    config: dict[str, Any],
    damping_ratio: float,
    figure_dirs: dict[str, Path],
) -> dict[str, list[dict[str, Any]] | dict[str, Any]]:
    periods = np.asarray(flat_record["Tn_parsed"], dtype=float)
    flat_psa = np.asarray(flat_record[f"PSa_g_{component}_parsed"], dtype=float)
    periods_with_pga = np.r_[0.0, periods]
    flat_psa_with_pga = np.r_[pga_g, flat_psa]
    reference = context["processed_refs"]["acc"]
    db_time = np.asarray(reference["time"], dtype=float)
    db_acc = np.asarray(reference["values"], dtype=float)
    our_current = _build_our_candidate(context, config, pre_noise_seconds=0.0)
    our_best = _build_our_candidate(context, config, pre_noise_seconds=best_pre_noise_seconds)

    curves = {
        f"Database flatfile PGA plus PSa_g_{component}": flat_psa_with_pga,
        "Response from Database processed record": pseudo_acceleration_response_spectrum(
            db_time,
            db_acc,
            periods_with_pga,
            damping=damping_ratio,
        ),
        "Response from our processing: start at NoiseStart (ZOH)": pseudo_acceleration_response_spectrum(
            our_current["time"],
            our_current["acc"],
            periods_with_pga,
            damping=damping_ratio,
        ),
        f"Response from our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (ZOH)": pseudo_acceleration_response_spectrum(
            our_best["time"],
            our_best["acc"],
            periods_with_pga,
            damping=damping_ratio,
        ),
        f"Response from our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (Newmark)": pseudo_acceleration_response_spectrum(
            our_best["time"],
            our_best["acc"],
            periods_with_pga,
            damping=damping_ratio,
            method="newmark",
        ),
        f"Response from our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (Nigam-Jennings 5%)": compute_response_spectrum_nigam_jennings(
            our_best["acc"],
            float(np.nanmedian(np.diff(our_best["time"]))) if our_best["time"].size > 1 else 0.005,
            periods_with_pga,
            damping=damping_ratio,
            output="psa_g",
        ),
    }

    values = []
    for curve_name, curve_values in curves.items():
        for period, value in zip(periods_with_pga, curve_values, strict=False):
            values.append(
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
                    "database_reference_curve": f"Database flatfile PGA plus PSa_g_{component}",
                    "best_pre_noise_seconds": best_pre_noise_seconds,
                    "notes": (
                        "T=0 row is explicit PGA; periods at or below the sampling-resolution limit "
                        "use the PGA high-frequency limit."
                    ),
                }
            )

    metrics = []
    for curve_name, curve_values in curves.items():
        if curve_name.startswith("Database flatfile"):
            continue
        metrics.append(
            {
                "PGA_rank": pga_rank,
                "RecordID": record_id,
                "component": component,
                "PGA_g_database_reported": pga_g,
                "damping_ratio": damping_ratio,
                "curve_name": curve_name,
                "reference_curve": f"Database flatfile PGA plus PSa_g_{component}",
                "includes_pga_t0_boolean": True,
                "best_pre_noise_seconds": best_pre_noise_seconds,
                **_log_metrics(flat_psa_with_pga, curve_values),
            }
        )

    stem = f"rank{pga_rank:02d}_{record_id}_{component}_response_comparison"
    paths = _plot_case(
        record_id=record_id,
        component=component,
        pga_rank=pga_rank,
        pga_g=pga_g,
        damping_ratio=damping_ratio,
        periods_with_pga=periods_with_pga,
        curves=curves,
        db_time=db_time,
        db_acc=db_acc,
        our_current=our_current,
        our_best=our_best,
        best_pre_noise_seconds=best_pre_noise_seconds,
        metrics=metrics,
        stem=stem,
        figure_dirs=figure_dirs,
    )
    manifest = {
        "figure_id": stem,
        "RecordID": record_id,
        "component": component,
        "PGA_rank": pga_rank,
        "PGA_g_database_reported": pga_g,
        "png_path": str(paths["png"]),
        "pdf_path": str(paths["pdf"]),
        "svg_path": str(paths["svg"]),
        "input_database_response": f"records flatfile PGA_g_{component};PSa_g_{component};Tn",
        "our_processing_variants": "database-time from NoiseStart;best pre-NoiseStart offset",
        "main_message": "Response spectra include explicit T=0 PGA plus Tn response ordinates.",
    }
    return {"values": values, "metrics": metrics, "manifest": manifest}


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


def _build_our_candidate(context: dict[str, Any], config: dict[str, Any], *, pre_noise_seconds: float) -> dict[str, Any]:
    summary = dict(context.get("summary", {}))
    component = str(context.get("component"))
    ref_time = np.asarray(context["processed_refs"]["acc"]["time"], dtype=float)
    raw_time = np.asarray(context["raw_time"], dtype=float)
    raw_acc = np.asarray(context["raw_acc"], dtype=float)
    noise_start = float(summary["NoiseStart"])
    target_raw_time = noise_start - float(pre_noise_seconds) + (ref_time - ref_time[0])
    order = np.argsort(raw_time)
    raw_time = raw_time[order]
    raw_acc = raw_acc[order]
    finite = np.isfinite(raw_time) & np.isfinite(raw_acc)
    acc = np.interp(target_raw_time, raw_time[finite], raw_acc[finite])
    processing = config.get("processing", config)
    if processing.get("demean", {}).get("remove_mean_before_filter", True):
        acc = acc - float(np.nanmean(acc))
    candidate = process_signal_with_flc(
        ref_time,
        acc,
        flc=float(summary.get("f_lc_database_reported")),
        fhc=float(summary.get("f_hc_database_reported")),
        config=config,
    )
    candidate["pre_noise_seconds"] = float(pre_noise_seconds)
    candidate["component"] = component
    return candidate


def _plot_case(
    *,
    record_id: str,
    component: str,
    pga_rank: int,
    pga_g: float,
    damping_ratio: float,
    periods_with_pga: np.ndarray,
    curves: dict[str, np.ndarray],
    db_time: np.ndarray,
    db_acc: np.ndarray,
    our_current: dict[str, Any],
    our_best: dict[str, Any],
    best_pre_noise_seconds: float,
    metrics: list[dict[str, Any]],
    stem: str,
    figure_dirs: dict[str, Path],
) -> dict[str, Path]:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    axes = axes.ravel()
    palette = _curve_palette(curves)
    styles = _curve_styles(curves)
    plot_periods = _periods_for_log_plot(periods_with_pga)
    pga_plot_period = float(plot_periods[periods_with_pga == 0][0]) if np.any(periods_with_pga == 0) else math.nan

    ax = axes[0]
    for curve_name, values in curves.items():
        mask = np.isfinite(plot_periods) & np.isfinite(values) & (values > 0)
        ax.loglog(
            plot_periods[mask],
            values[mask],
            color=palette[curve_name],
            linestyle=styles[curve_name],
            linewidth=1.4,
            marker="o",
            markersize=2.4,
            label=curve_name,
        )
    ax.set_title("(a) 5% damped response spectrum")
    ax.set_xlabel("Period T (s); leftmost point is PGA")
    ax.set_ylabel("PSa (g)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    if np.isfinite(pga_plot_period):
        ax.set_xlim(left=pga_plot_period * 0.85)

    reference = next(values for name, values in curves.items() if name.startswith("Database flatfile"))
    ax = axes[1]
    for curve_name, values in curves.items():
        if curve_name.startswith("Database flatfile"):
            continue
        mask = np.isfinite(plot_periods) & np.isfinite(reference) & np.isfinite(values) & (reference > 0)
        ax.semilogx(
            plot_periods[mask],
            values[mask] - reference[mask],
            color=palette[curve_name],
            linestyle=styles[curve_name],
            linewidth=1.3,
            marker="o",
            markersize=2.4,
            label=curve_name,
        )
    ax.axhline(0.0, color="#333333", linewidth=0.8)
    ax.set_title("(b) Difference from database flatfile PGA+PSa")
    ax.set_xlabel("Period T (s); leftmost point is PGA")
    ax.set_ylabel("PSa difference (g)")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(frameon=False, fontsize=7)
    if np.isfinite(pga_plot_period):
        ax.set_xlim(left=pga_plot_period * 0.85)

    ax = axes[2]
    ax.plot(db_time, db_acc, color="#7f0000", linewidth=0.85, label="Database processed record")
    ax.plot(
        our_current["time"],
        our_current["acc"],
        color="#1f77b4",
        linestyle="--",
        linewidth=0.75,
        label="Our processing: start at NoiseStart (ZOH)",
    )
    ax.plot(
        our_best["time"],
        our_best["acc"],
        color="#009e73",
        linestyle="--",
        linewidth=0.85,
        label=f"Our processing: {best_pre_noise_seconds:.2f} s before NoiseStart (ZOH)",
    )
    current_metrics = compare_time_series(our_current["time"], our_current["acc"], db_time, db_acc)
    best_metrics = compare_time_series(our_best["time"], our_best["acc"], db_time, db_acc)
    ax.text(
        0.02,
        0.98,
        "\n".join(
            [
                f"current: RMSE={current_metrics['rmse']:.3g}, corr={current_metrics['correlation']:.3f}",
                f"best offset {best_pre_noise_seconds:.2f}s: RMSE={best_metrics['rmse']:.3g}, corr={best_metrics['correlation']:.3f}",
            ]
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#cccccc", "linewidth": 0.5},
    )
    ax.set_title("(c) Processed acceleration used for response")
    ax.set_xlabel("Database processed time (s)")
    ax.set_ylabel("Acceleration (m/s^2)")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False, fontsize=7)

    ax = axes[3]
    ax.axis("off")
    rows = [["curve", "log RMSE", "median ratio", "T=0 ratio", "log corr"]]
    for row in metrics:
        label = str(row["curve_name"]).replace("Response from ", "")
        rows.append(
            [
                label,
                _fmt(row.get("log10_psa_rmse")),
                _fmt(row.get("median_ratio_to_database_flatfile")),
                _fmt(row.get("pga_t0_ratio_to_database_flatfile")),
                _fmt(row.get("log10_correlation")),
            ]
        )
    table = ax.table(cellText=rows, loc="center", cellLoc="left", colWidths=[0.48, 0.12, 0.15, 0.12, 0.11])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (r, _c), cell in table.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
        cell.set_edgecolor("#cccccc")
        cell.set_linewidth(0.5)
    ax.set_title("(d) Metrics vs database flatfile PGA+PSa")

    fig.suptitle(
        f"Response comparison with explicit T=0 PGA: rank {pga_rank} {record_id} {component} "
        f"(PGA={pga_g:.3f} g, damping={damping_ratio:.2f})",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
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


def _periods_for_log_plot(periods: np.ndarray) -> np.ndarray:
    plot_periods = np.asarray(periods, dtype=float).copy()
    positive = plot_periods[np.isfinite(plot_periods) & (plot_periods > 0)]
    if positive.size == 0:
        return plot_periods
    pga_plot_period = float(np.nanmin(positive)) * 0.5
    plot_periods[plot_periods == 0.0] = pga_plot_period
    return plot_periods


def _curve_palette(curves: dict[str, np.ndarray]) -> dict[str, str]:
    colors = ["#111111", "#7f0000", "#1f77b4", "#009e73", "#d95f02", "#9467bd", "#e377c2"]
    return {name: colors[idx % len(colors)] for idx, name in enumerate(curves)}


def _curve_styles(curves: dict[str, np.ndarray]) -> dict[str, str]:
    styles = ["-", "--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (3, 1, 1, 1))]
    return {name: styles[idx % len(styles)] for idx, name in enumerate(curves)}


def _log_metrics(reference: np.ndarray, candidate: np.ndarray) -> dict[str, Any]:
    ref = np.asarray(reference, dtype=float)
    cand = np.asarray(candidate, dtype=float)
    mask = np.isfinite(ref) & np.isfinite(cand) & (ref > 0) & (cand > 0)
    if mask.sum() < 2:
        return {"status": "SKIPPED_INSUFFICIENT_VALID_PERIODS"}
    log_ref = np.log10(ref[mask])
    log_cand = np.log10(cand[mask])
    diff = log_cand - log_ref
    ratio = cand[mask] / ref[mask]
    return {
        "status": "OK",
        "n_periods_including_pga_t0": int(mask.sum()),
        "log10_psa_rmse": float(np.sqrt(np.mean(diff**2))),
        "log10_psa_mae": float(np.mean(np.abs(diff))),
        "median_ratio_to_database_flatfile": float(np.median(ratio)),
        "max_abs_log10_difference": float(np.max(np.abs(diff))),
        "log10_correlation": _correlation(log_ref, log_cand),
        "pga_t0_database_flatfile": float(ref[0]),
        "pga_t0_candidate": float(cand[0]),
        "pga_t0_ratio_to_database_flatfile": float(cand[0] / ref[0]) if ref[0] > 0 else math.nan,
    }


def _eligible_component_ranking(master: pd.DataFrame, availability: pd.DataFrame) -> pd.DataFrame:
    per_h5 = build_per_h5_availability(availability)
    master = master.copy()
    master["_h5_filename_key"] = master["h5_filename"].astype(str)
    per_h5["_h5_filename_key"] = per_h5["h5_filename"].astype(str)
    merged = master.merge(per_h5, how="inner", on="_h5_filename_key", suffixes=("", "_availability"))
    for column in ["PGA_g_N", "PGA_g_E", "PGA_g_Z"]:
        merged[column] = pd.to_numeric(merged[column], errors="coerce")
    rows = []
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
            if pd.notna(pga):
                rows.append(
                    {
                        "RecordID": str(row.get("RecordID")),
                        "component": component,
                        "PGA_g": float(pga),
                        "Mw": row.get("Mw"),
                        "h5_filename": row.get("h5_filename"),
                    }
                )
    ranking = pd.DataFrame(rows).sort_values("PGA_g", ascending=False).reset_index(drop=True)
    ranking.insert(0, "PGA_rank", np.arange(1, len(ranking) + 1))
    return ranking


def _pre_noise_offsets(path: Path) -> dict[tuple[str, str], float]:
    if not path.exists():
        return {}
    df = pd.read_csv(path)
    offsets = {}
    for _, row in df.iterrows():
        key = (str(row.get("RecordID")), str(row.get("component")))
        offsets[key] = _safe_float(row.get("best_acc_rmse_pre_noise_seconds"), default=0.0)
    return offsets


def _write_report(
    output_dir: Path,
    targets: pd.DataFrame,
    metrics: pd.DataFrame,
    values_path: Path,
    metrics_path: Path,
    manifest_path: Path,
) -> Path:
    lines = [
        "# Response comparison with explicit T=0 PGA",
        "",
        "This output adds an explicit `T = 0` row to the response spectra. On the database side this is `PGA_g_<component>` from the records flatfile; on the computed sides it is the absolute peak acceleration of the processed time signal divided by `g`.",
        "",
        "The original database `PSa_g_<component>` vector starts at `Tn = 0.01 s`, and that first ordinate is practically equal to PGA. Keeping a separate `T = 0` row avoids treating a log-axis point at `0.01 s` as the actual zero-period ordinate.",
        "",
        "For response spectra computed from time-domain signals, periods at or below `2 * dt` are assigned the PGA high-frequency limit because those oscillators are not resolved by the sampled signal.",
        "",
        "## Targets",
        "",
    ]
    for row in targets.itertuples(index=False):
        lines.append(f"- rank `{int(row.PGA_rank)}`: `{row.RecordID} {row.component}`, PGA `{float(row.PGA_g):.4g} g`.")
    lines.extend(["", "## Metrics", ""])
    for row in metrics.itertuples(index=False):
        lines.append(
            f"- `{row.RecordID} {row.component}` / {row.curve_name}: log RMSE `{row.log10_psa_rmse:.3g}`, "
            f"median ratio `{row.median_ratio_to_database_flatfile:.3g}`, T=0 ratio `{row.pga_t0_ratio_to_database_flatfile:.3g}`."
        )
    lines.extend(["", "## Outputs", "", f"- `{values_path}`", f"- `{metrics_path}`", f"- `{manifest_path}`"])
    path = output_dir / "response_comparison_report.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _correlation(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2 or b.size < 2 or np.nanstd(a) == 0 or np.nanstd(b) == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def _fmt(value: Any) -> str:
    number = _safe_float(value, default=math.nan)
    if not np.isfinite(number):
        return "n/a"
    if abs(number) >= 1000 or (abs(number) < 0.001 and number != 0):
        return f"{number:.2e}"
    return f"{number:.3g}"


def _safe_float(value: Any, *, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
