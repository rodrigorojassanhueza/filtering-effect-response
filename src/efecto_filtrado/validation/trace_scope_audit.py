"""Audit whether H5 processed traces resemble full-record or noise-to-coda processing."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efecto_filtrado.io.h5_reader import get_h5_record_summary, read_all_available_signals
from efecto_filtrado.plotting.trace_scope_plots import (
    write_debugged_trace_scope_component_figure,
    write_plot_debug_outputs,
)
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.validation.compare_processed_signals import compare_time_series
from efecto_filtrado.validation.flc_impact_metrics import process_signal_with_flc
from efecto_filtrado.validation.trace_scope_selection import attach_trace_scope_decisions


COMPONENTS = ["N", "E", "Z"]
WINDOW_KEYS = ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"]
TRACE_SCOPES = ["full_record", "noise_to_coda_trimmed"]


def trim_signal_noise_to_coda(
    time: np.ndarray,
    signal: np.ndarray,
    noise_start: float,
    coda_end: float,
    *,
    rebase_time: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Trim a signal between NoiseStart and CodaEnd, optionally rebasing time to zero."""
    time_arr = np.asarray(time, dtype=float)
    signal_arr = np.asarray(signal, dtype=float)
    if time_arr.size != signal_arr.size:
        raise ValueError("time and signal must have the same length.")
    start = _safe_float(noise_start)
    end = _safe_float(coda_end)
    if not (np.isfinite(start) and np.isfinite(end)) or end <= start:
        raise ValueError("NoiseStart and CodaEnd must define a positive duration.")
    mask = (time_arr >= start) & (time_arr <= end)
    if mask.sum() < 2:
        raise ValueError("Noise-to-coda trim has fewer than two samples.")
    trimmed_time = time_arr[mask].copy()
    if rebase_time:
        trimmed_time = trimmed_time - trimmed_time[0]
    return trimmed_time, signal_arr[mask].copy()


def rebase_window_metadata(metadata: dict[str, Any], origin: float) -> dict[str, Any]:
    """Return window metadata with timing markers shifted by an origin."""
    rebased = dict(metadata)
    shift = _safe_float(origin)
    if not np.isfinite(shift):
        return rebased
    for key in WINDOW_KEYS:
        value = _safe_float(rebased.get(key))
        if np.isfinite(value):
            rebased[key] = value - shift
    return rebased


def compare_trace_lengths(
    raw_time: np.ndarray,
    processed_time: np.ndarray,
    noise_start: float,
    coda_end: float,
    *,
    tolerance_samples: int = 2,
) -> dict[str, Any]:
    """Compare processed trace length against full raw and NoiseStart-CodaEnd expectations."""
    raw = np.asarray(raw_time, dtype=float)
    processed = np.asarray(processed_time, dtype=float)
    dt_raw = _median_dt(raw)
    dt_processed = _median_dt(processed)
    noise_to_coda_duration = _safe_float(coda_end) - _safe_float(noise_start)
    expected_n = (
        int(round(noise_to_coda_duration / dt_raw)) + 1
        if np.isfinite(noise_to_coda_duration) and noise_to_coda_duration > 0 and np.isfinite(dt_raw) and dt_raw > 0
        else math.nan
    )
    n_raw = int(raw.size)
    n_processed = int(processed.size)
    processed_start = _first(processed)
    processed_matches_full = abs(n_processed - n_raw) <= int(tolerance_samples)
    processed_matches_trim = bool(
        np.isfinite(expected_n) and abs(n_processed - int(expected_n)) <= int(tolerance_samples)
    )
    return {
        "n_raw": n_raw,
        "n_processed_h5": n_processed,
        "dt_raw": dt_raw,
        "dt_processed_h5": dt_processed,
        "raw_duration": _duration(raw),
        "processed_duration": _duration(processed),
        "noise_to_coda_duration": noise_to_coda_duration if np.isfinite(noise_to_coda_duration) else math.nan,
        "expected_n_noise_to_coda": expected_n,
        "processed_matches_full_raw_length": bool(processed_matches_full),
        "processed_matches_noise_to_coda_length": bool(processed_matches_trim),
        "processed_time_origin_appears_zero_based": bool(np.isfinite(processed_start) and abs(processed_start) <= 0.5 * abs(dt_processed)),
        "processed_time_origin_appears_absolute": bool(
            np.isfinite(processed_start)
            and np.isfinite(noise_start)
            and abs(processed_start - float(noise_start)) <= max(abs(dt_processed), 1.0e-6)
        ),
    }


def select_best_trace_scope(metrics_df: pd.DataFrame) -> str:
    """Select the best trace scope using RMSE first and correlation as a tie-breaker."""
    if metrics_df.empty:
        return "UNAVAILABLE"
    ok = metrics_df[metrics_df["status"].astype(str) == "OK"].copy()
    if ok.empty:
        return "UNAVAILABLE"
    ok["rmse_acc"] = pd.to_numeric(ok["rmse_acc"], errors="coerce")
    ok["correlation_acc"] = pd.to_numeric(ok["correlation_acc"], errors="coerce")
    ok = ok[np.isfinite(ok["rmse_acc"])]
    if ok.empty:
        return "UNAVAILABLE"
    ok = ok.sort_values(["rmse_acc", "correlation_acc"], ascending=[True, False])
    return str(ok.iloc[0]["trace_scope"])


def audit_trace_scope_records(
    record_ids: list[str],
    master_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    output_dir: str | Path | None = None,
    review_component_table: pd.DataFrame | None = None,
    debug_plots: bool = False,
    debug_output_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run trace-scope audit for record IDs and return summary and metrics tables."""
    summary_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    figure_dir = Path(output_dir) / "figures" if output_dir is not None else None
    if figure_dir is not None:
        figure_dir.mkdir(parents=True, exist_ok=True)
    debug_root = Path(debug_output_dir or output_dir or "outputs/trace_scope_audit") if debug_plots else None
    debug_figure_dir = debug_root / "figures_debugged_v2" if debug_root is not None else None
    debug_curve_dir = debug_root / "curve_diagnostics" if debug_root is not None else None
    debug_rows: list[pd.DataFrame] = []
    debug_overlap_rows: list[pd.DataFrame] = []
    h5_config = _h5_config(config)
    for record_id in record_ids:
        master_row = _master_row(master_df, record_id)
        if master_row is None:
            summary_rows.append({"RecordID": record_id, "component": "", "status": "MISSING_MASTER_ROW"})
            continue
        h5_path = Path(str(master_row.get("h5_path", "")))
        if not h5_path.exists():
            summary_rows.append({"RecordID": record_id, "component": "", "status": "MISSING_H5"})
            continue
        summary = get_h5_record_summary(h5_path, h5_config=h5_config)
        metadata = summary["metadata"]
        signals = read_all_available_signals(h5_path, h5_config=h5_config)
        for component in COMPONENTS:
            comp_summary, comp_metrics, figure_context = audit_trace_scope_component(
                record_id=record_id,
                component=component,
                h5_path=h5_path,
                metadata=metadata,
                signals=signals,
                master_row=master_row,
                config=config,
                previous_classification=_previous_classification(review_component_table, record_id, component),
            )
            summary_rows.append(comp_summary)
            metric_rows.extend(comp_metrics)
            if figure_dir is not None:
                write_trace_scope_component_figure(figure_context, figure_dir)
            if debug_figure_dir is not None and debug_curve_dir is not None:
                _, debug_df = write_debugged_trace_scope_component_figure(
                    figure_context,
                    debug_figure_dir,
                    curve_diagnostics_dir=debug_curve_dir,
                )
                if not debug_df.empty:
                    overlap_df = debug_df.attrs.get("overlap_summary")
                    if isinstance(overlap_df, pd.DataFrame) and not overlap_df.empty:
                        debug_overlap_rows.append(overlap_df)
                    debug_df = debug_df.copy()
                    debug_df.attrs = {}
                    debug_rows.append(debug_df)
    summary_df = pd.DataFrame(summary_rows)
    metrics_df = pd.DataFrame(metric_rows)
    summary_df = _attach_best_scope(summary_df, metrics_df)
    if debug_root is not None:
        debug_summary = pd.concat(debug_rows, ignore_index=True) if debug_rows else pd.DataFrame()
        debug_overlap = pd.concat(debug_overlap_rows, ignore_index=True) if debug_overlap_rows else pd.DataFrame()
        write_plot_debug_outputs(
            debug_root,
            debug_summary,
            overlap_df=debug_overlap,
            trace_scope_summary_df=summary_df,
            metrics_df=metrics_df,
        )
    return summary_df, metrics_df


def build_trace_scope_figure_contexts(
    record_ids: list[str],
    master_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    review_component_table: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]]]:
    """Build trace-scope component contexts without writing figures."""
    summary_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []
    contexts: list[dict[str, Any]] = []
    h5_config = _h5_config(config)
    for record_id in record_ids:
        master_row = _master_row(master_df, record_id)
        if master_row is None:
            summary_rows.append({"RecordID": record_id, "component": "", "status": "MISSING_MASTER_ROW"})
            continue
        h5_path = Path(str(master_row.get("h5_path", "")))
        if not h5_path.exists():
            summary_rows.append({"RecordID": record_id, "component": "", "status": "MISSING_H5"})
            continue
        summary = get_h5_record_summary(h5_path, h5_config=h5_config)
        metadata = summary["metadata"]
        signals = read_all_available_signals(h5_path, h5_config=h5_config)
        for component in COMPONENTS:
            comp_summary, comp_metrics, figure_context = audit_trace_scope_component(
                record_id=record_id,
                component=component,
                h5_path=h5_path,
                metadata=metadata,
                signals=signals,
                master_row=master_row,
                config=config,
                previous_classification=_previous_classification(review_component_table, record_id, component),
            )
            summary_rows.append(comp_summary)
            metric_rows.extend(comp_metrics)
            if figure_context and "raw_time" in figure_context:
                contexts.append(figure_context)
    summary_df = _attach_best_scope(pd.DataFrame(summary_rows), pd.DataFrame(metric_rows))
    metrics_df = pd.DataFrame(metric_rows)
    return summary_df, metrics_df, contexts


def audit_trace_scope_component(
    *,
    record_id: str,
    component: str,
    h5_path: Path,
    metadata: dict[str, Any],
    signals: dict[str, dict[str, Any]],
    master_row: pd.Series,
    config: dict[str, Any],
    previous_classification: str = "",
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """Audit one record/component for full-record vs noise-to-coda trace scope."""
    raw_key = f"raw_{component}_acc"
    processed_acc_key = f"processed_{component}_acc"
    summary_row: dict[str, Any] = {
        "RecordID": record_id,
        "component": component,
        "h5_path": str(h5_path),
        "previous_reviewed_classification": previous_classification,
    }
    if raw_key not in signals or processed_acc_key not in signals:
        summary_row["status"] = "MISSING_REQUIRED_SIGNAL"
        return summary_row, [], {"summary": summary_row}
    raw = signals[raw_key]
    processed_acc = signals[processed_acc_key]
    raw_time = np.asarray(raw["time"], dtype=float)
    raw_acc = np.asarray(raw["values"], dtype=float)
    processed_time = np.asarray(processed_acc["time"], dtype=float)
    processed_values = np.asarray(processed_acc["values"], dtype=float)
    noise_start = _metadata_float(metadata, "NoiseStart", master_row.get("NoiseStart_h5", math.nan))
    coda_end = _metadata_float(metadata, "CodaEnd", master_row.get("CodaEnd_h5", math.nan))
    length_info = compare_trace_lengths(raw_time, processed_time, noise_start, coda_end)
    summary_row.update(length_info)
    summary_row.update(
        {
            "NoiseStart": noise_start,
            "CodaEnd": coda_end,
            "trace_window_valid": bool(np.isfinite(noise_start) and np.isfinite(coda_end) and coda_end > noise_start),
            "status": "OK",
        }
    )
    flc = _metadata_float(metadata, f"f_lc_{component}", master_row.get(f"f_lc_{component}_h5", math.nan))
    fhc = _metadata_float(metadata, f"f_hc_{component}", master_row.get(f"f_hc_{component}_h5", math.nan))
    summary_row["f_lc_database_reported"] = flc
    summary_row["f_hc_database_reported"] = fhc
    summary_row["PGA_g_database_reported"] = _safe_float(master_row.get(f"PGA_g_{component}", math.nan))
    processed_refs = {
        "acc": processed_acc,
        "vel": signals.get(f"processed_{component}_vel", {}),
        "dis": signals.get(f"processed_{component}_dis", {}),
    }
    metric_rows: list[dict[str, Any]] = []
    reprocessed: dict[str, dict[str, np.ndarray]] = {}
    for trace_scope in TRACE_SCOPES:
        try:
            candidate = reprocess_with_trace_scope(
                raw_time,
                raw_acc,
                trace_scope=trace_scope,
                noise_start=noise_start,
                coda_end=coda_end,
                flc=flc,
                fhc=fhc,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001 - one scope may be invalid.
            metric_rows.append(
                {
                    "RecordID": record_id,
                    "component": component,
                    "trace_scope": trace_scope,
                    "status": "FAILED",
                    "notes": str(exc),
                }
            )
            continue
        reprocessed[trace_scope] = candidate
        metrics = compare_reprocessed_to_database_processed(
            candidate,
            processed_refs,
            record_id=record_id,
            component=component,
            trace_scope=trace_scope,
        )
        metric_rows.append(metrics)
    figure_context = {
        "RecordID": record_id,
        "component": component,
        "raw_time": raw_time,
        "raw_acc": raw_acc,
        "processed_time": processed_time,
        "processed_acc": processed_values,
        "processed_refs": processed_refs,
        "metadata": metadata,
        "summary": summary_row,
        "metrics": pd.DataFrame(metric_rows),
        "reprocessed": reprocessed,
    }
    return summary_row, metric_rows, figure_context


def reprocess_with_trace_scope(
    raw_time: np.ndarray,
    raw_acc: np.ndarray,
    *,
    trace_scope: str,
    noise_start: float,
    coda_end: float,
    flc: float,
    fhc: float,
    config: dict[str, Any],
) -> dict[str, np.ndarray]:
    """Reprocess one acceleration signal with a chosen trace scope and database-reported filter."""
    time = np.asarray(raw_time, dtype=float)
    acc = np.asarray(raw_acc, dtype=float)
    if trace_scope == "noise_to_coda_trimmed":
        time, acc = trim_signal_noise_to_coda(time, acc, noise_start, coda_end, rebase_time=True)
    elif trace_scope != "full_record":
        raise ValueError(f"Unsupported trace_scope: {trace_scope}")
    processing = config.get("processing", config)
    if processing.get("demean", {}).get("remove_mean_before_filter", True):
        acc = acc - float(np.nanmean(acc))
    return process_signal_with_flc(time, acc, flc=flc, fhc=fhc, config=config)


def compare_reprocessed_to_database_processed(
    candidate: dict[str, np.ndarray],
    processed_refs: dict[str, dict[str, Any]],
    *,
    record_id: str,
    component: str,
    trace_scope: str,
) -> dict[str, Any]:
    """Compare candidate acc/vel/dis against Database processed record signals."""
    acc_ref = processed_refs.get("acc", {})
    acc_metrics = compare_time_series(
        candidate["time"],
        candidate["acc"],
        np.asarray(acc_ref.get("time", []), dtype=float),
        np.asarray(acc_ref.get("values", []), dtype=float),
    )
    vel_ref = processed_refs.get("vel", {})
    dis_ref = processed_refs.get("dis", {})
    pgv_diff = _peak_difference(candidate.get("vel", np.array([])), vel_ref.get("values", np.array([])))
    pgd_diff = _peak_difference(candidate.get("dis", np.array([])), dis_ref.get("values", np.array([])))
    final_disp_diff = _final_difference(candidate.get("dis", np.array([])), dis_ref.get("values", np.array([])))
    return {
        "RecordID": record_id,
        "component": component,
        "trace_scope": trace_scope,
        "status": acc_metrics["status"],
        "n_common_samples_acc": acc_metrics["n_common_samples"],
        "rmse_acc": acc_metrics["rmse"],
        "correlation_acc": acc_metrics["correlation"],
        "relative_peak_error_acc": acc_metrics["relative_peak_error"],
        "fas_residual_low_frequency_energy": compute_fas_residual_low_frequency_energy(
            candidate["time"],
            candidate["acc"],
            np.asarray(acc_ref.get("time", []), dtype=float),
            np.asarray(acc_ref.get("values", []), dtype=float),
        ),
        "pgv_difference": pgv_diff,
        "pgd_difference": pgd_diff,
        "final_displacement_difference": final_disp_diff,
        "best_lag_samples": best_lag_samples(
            candidate["time"],
            candidate["acc"],
            np.asarray(acc_ref.get("time", []), dtype=float),
            np.asarray(acc_ref.get("values", []), dtype=float),
        ),
        "time_start_difference": acc_metrics["time_start_difference"],
        "time_end_difference": acc_metrics["time_end_difference"],
        "dt_difference": acc_metrics["dt_difference"],
        "notes": "",
    }


def compute_fas_residual_low_frequency_energy(
    time_candidate: np.ndarray,
    candidate: np.ndarray,
    time_reference: np.ndarray,
    reference: np.ndarray,
    *,
    max_frequency_hz: float = 1.0,
) -> float:
    """Return mean squared low-frequency FAS residual on a common interval."""
    cand_t, cand_y, ref_y = _common_arrays(time_candidate, candidate, time_reference, reference)
    if cand_t.size < 2:
        return math.nan
    try:
        freq, fas_cand = compute_fas(cand_t, cand_y)
        _, fas_ref = compute_fas(cand_t, ref_y)
    except Exception:
        return math.nan
    mask = np.isfinite(freq) & (freq > 0) & (freq <= float(max_frequency_hz))
    if mask.sum() == 0:
        return math.nan
    return float(np.mean((fas_ref[mask] - fas_cand[mask]) ** 2))


def best_lag_samples(
    time_candidate: np.ndarray,
    candidate: np.ndarray,
    time_reference: np.ndarray,
    reference: np.ndarray,
) -> float:
    """Estimate best lag in samples by cross-correlation on the common interval."""
    cand_t, cand_y, ref_y = _common_arrays(time_candidate, candidate, time_reference, reference)
    if cand_y.size < 3:
        return math.nan
    cand = cand_y - np.nanmean(cand_y)
    ref = ref_y - np.nanmean(ref_y)
    if np.nanstd(cand) == 0 or np.nanstd(ref) == 0:
        return math.nan
    corr = np.correlate(cand, ref, mode="full")
    return float(int(np.nanargmax(corr)) - (ref.size - 1))


def write_trace_scope_component_figure(context: dict[str, Any], figure_dir: str | Path) -> list[Path]:
    """Write one compact six-panel trace-scope figure for a record/component."""
    if not context or "raw_time" not in context:
        return []
    out = Path(figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    record_id = context["RecordID"]
    component = context["component"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 10))
    axes = axes.ravel()
    _plot_raw_full(axes[0], context)
    _plot_raw_trimmed(axes[1], context)
    _plot_time_comparison(axes[2], context, "full_record")
    _plot_time_comparison(axes[3], context, "noise_to_coda_trimmed")
    _plot_fas_comparison(axes[4], context)
    _plot_fas_residual(axes[5], context)
    fig.suptitle(f"Trace-scope audit: {record_id} {component}", y=0.995)
    fig.tight_layout()
    png = out / f"{record_id}_{component}_trace_scope_audit.png"
    pdf = out / f"{record_id}_{component}_trace_scope_audit.pdf"
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
    return [png, pdf]


def write_trace_scope_report(output_dir: str | Path, summary_df: pd.DataFrame, metrics_df: pd.DataFrame) -> Path:
    """Write Markdown report for the trace-scope audit."""
    output = Path(output_dir)
    counts = _scope_counts(summary_df)
    improvement = _trimmed_improvement_summary(summary_df)
    lines = [
        "# Trace-scope audit: full record vs NoiseStart-CodaEnd",
        "",
        "## Objective",
        "",
        "Evaluate whether the Database processed record in H5 is more consistent with processing the full Database raw record or with processing a trace trimmed between `NoiseStart` and `CodaEnd`.",
        "",
        "No source database files were modified, and the main processing pipeline was not changed.",
        "",
        "## Length and time-origin evidence",
        "",
        _df_to_markdown(counts),
        "",
        "## Trace-scope metric summary",
        "",
        _df_to_markdown(improvement),
        "",
        "## Best trace scope by component",
        "",
        _df_to_markdown(summary_df[["RecordID", "component", "status", "previous_reviewed_classification", "processed_matches_full_raw_length", "processed_matches_noise_to_coda_length", "best_trace_scope_by_rmse", "noise_to_coda_trimmed_reduces_rmse", "trace_scope_recommendation"]] if not summary_df.empty else summary_df),
        "",
        "## Interpretation",
        "",
        _interpretation(summary_df),
        "",
        "## Should trace_scope = noise_to_coda_trimmed be incorporated for Hito 3?",
        "",
        _hito3_recommendation(summary_df),
        "",
        "## Direct answers",
        "",
        _direct_answers(summary_df),
        "",
        "## Output files",
        "",
        "- `trace_scope_summary.csv`",
        "- `trace_scope_component_metrics.csv`",
        "- `figures/<RecordID>_<component>_trace_scope_audit.png/pdf`",
        "- Optional debug outputs with `--debug-plots`: `figures_debugged_v2/`, `plot_debug/`, `curve_diagnostics/`",
    ]
    path = output / "trace_scope_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def _attach_best_scope(summary_df: pd.DataFrame, metrics_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return summary_df
    out = summary_df.copy()
    out["best_trace_scope_by_rmse"] = "UNAVAILABLE"
    out["noise_to_coda_trimmed_reduces_rmse"] = False
    out["trace_scope_recommendation"] = "INSUFFICIENT_EVIDENCE"
    for idx, row in out.iterrows():
        mask = (metrics_df.get("RecordID", pd.Series(dtype=str)).astype(str) == str(row.get("RecordID"))) & (
            metrics_df.get("component", pd.Series(dtype=str)).astype(str) == str(row.get("component"))
        )
        subset = metrics_df[mask] if not metrics_df.empty else pd.DataFrame()
        best = select_best_trace_scope(subset)
        out.loc[idx, "best_trace_scope_by_rmse"] = best
        full_rmse = _scope_metric(subset, "full_record", "rmse_acc")
        trimmed_rmse = _scope_metric(subset, "noise_to_coda_trimmed", "rmse_acc")
        reduces = bool(np.isfinite(full_rmse) and np.isfinite(trimmed_rmse) and trimmed_rmse < full_rmse)
        out.loc[idx, "noise_to_coda_trimmed_reduces_rmse"] = reduces
        out.loc[idx, "trace_scope_recommendation"] = _recommend_scope(row, best, reduces)
    return attach_trace_scope_decisions(out, metrics_df)


def _recommend_scope(row: pd.Series, best: str, trimmed_reduces: bool) -> str:
    if not bool(row.get("trace_window_valid", False)):
        return "INVALID_WINDOWS_USE_DATABASE_REPORTED_FILTER_ONLY"
    if bool(row.get("processed_matches_noise_to_coda_length", False)) and best == "noise_to_coda_trimmed":
        return "EVIDENCE_SUPPORTS_NOISE_TO_CODA_SCOPE_OPTION"
    if trimmed_reduces and best == "noise_to_coda_trimmed":
        return "TRIMMED_SCOPE_IMPROVES_METRICS_BUT_LENGTH_EVIDENCE_MIXED"
    if bool(row.get("processed_matches_full_raw_length", False)) and best == "full_record":
        return "EVIDENCE_SUPPORTS_FULL_RECORD_SCOPE"
    return "INCONCLUSIVE_KEEP_DIAGNOSTIC_ONLY"


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = config.get("defaults", {})
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = defaults.get("flatfiles", {}).get("component_labels", COMPONENTS)
    h5_config["signal_units_assumed"] = defaults.get("diagnostics", {}).get(
        "signal_units_assumed",
        {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    )
    return h5_config


def _master_row(master_df: pd.DataFrame, record_id: str) -> pd.Series | None:
    if master_df.empty or "RecordID" not in master_df:
        return None
    match = master_df[master_df["RecordID"].astype(str) == str(record_id)]
    return match.iloc[0] if not match.empty else None


def _previous_classification(review_df: pd.DataFrame | None, record_id: str, component: str) -> str:
    if review_df is None or review_df.empty:
        return ""
    match = review_df[
        (review_df["RecordID"].astype(str) == str(record_id))
        & (review_df["component"].astype(str) == str(component))
    ]
    if match.empty:
        return ""
    return str(match.iloc[0].get("reviewed_classification", match.iloc[0].get("original_classification", "")))


def _metadata_float(metadata: dict[str, Any], key: str, fallback: Any = math.nan) -> float:
    value = _safe_float(metadata.get(key))
    return value if np.isfinite(value) else _safe_float(fallback)


def _common_arrays(
    time_candidate: np.ndarray,
    candidate: np.ndarray,
    time_reference: np.ndarray,
    reference: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cand_t = np.asarray(time_candidate, dtype=float)
    cand_y = np.asarray(candidate, dtype=float)
    ref_t = np.asarray(time_reference, dtype=float)
    ref_y = np.asarray(reference, dtype=float)
    if cand_t.size < 2 or ref_t.size < 2 or cand_y.size < 2 or ref_y.size < 2:
        return np.array([]), np.array([]), np.array([])
    start = max(float(np.nanmin(cand_t)), float(np.nanmin(ref_t)))
    end = min(float(np.nanmax(cand_t)), float(np.nanmax(ref_t)))
    if end <= start:
        return np.array([]), np.array([]), np.array([])
    mask = (cand_t >= start) & (cand_t <= end)
    if mask.sum() < 2:
        return np.array([]), np.array([]), np.array([])
    common_t = cand_t[mask]
    common_cand = cand_y[mask]
    common_ref = np.interp(common_t, ref_t, ref_y)
    finite = np.isfinite(common_t) & np.isfinite(common_cand) & np.isfinite(common_ref)
    return common_t[finite], common_cand[finite], common_ref[finite]


def _peak_difference(candidate: np.ndarray, reference: Any) -> float:
    cand_peak = _abs_peak(np.asarray(candidate, dtype=float))
    ref_peak = _abs_peak(np.asarray(reference, dtype=float))
    return cand_peak - ref_peak if np.isfinite(cand_peak) and np.isfinite(ref_peak) else math.nan


def _final_difference(candidate: np.ndarray, reference: Any) -> float:
    cand = np.asarray(candidate, dtype=float)
    ref = np.asarray(reference, dtype=float)
    if cand.size == 0 or ref.size == 0 or not (np.isfinite(cand[-1]) and np.isfinite(ref[-1])):
        return math.nan
    return float(cand[-1] - ref[-1])


def _scope_metric(metrics_df: pd.DataFrame, scope: str, column: str) -> float:
    if metrics_df.empty or column not in metrics_df:
        return math.nan
    match = metrics_df[metrics_df["trace_scope"].astype(str) == scope]
    return _safe_float(match.iloc[0].get(column)) if not match.empty else math.nan


def _plot_raw_full(ax: plt.Axes, context: dict[str, Any]) -> None:
    ax.plot(context["raw_time"], context["raw_acc"], color="#222222", linewidth=0.6)
    _marker(ax, context["summary"].get("NoiseStart"), "NoiseStart", "#666666")
    _marker(ax, context["summary"].get("CodaEnd"), "CodaEnd", "#8c564b")
    ax.set_title("Database raw record: full trace")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("acc")
    ax.grid(True, alpha=0.2)
    _legend(ax)


def _plot_raw_trimmed(ax: plt.Axes, context: dict[str, Any]) -> None:
    try:
        t, y = trim_signal_noise_to_coda(
            context["raw_time"],
            context["raw_acc"],
            context["summary"].get("NoiseStart"),
            context["summary"].get("CodaEnd"),
            rebase_time=True,
        )
    except Exception as exc:  # noqa: BLE001
        ax.text(0.5, 0.5, f"Trim unavailable\n{exc}", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.plot(t, y, color="#444444", linewidth=0.6)
    ax.set_title("Database raw record trimmed NoiseStart-CodaEnd")
    ax.set_xlabel("Relative time (s)")
    ax.set_ylabel("acc")
    ax.grid(True, alpha=0.2)


def _plot_time_comparison(ax: plt.Axes, context: dict[str, Any], scope: str) -> None:
    ax.plot(context["processed_time"], context["processed_acc"], color="#7f0000", linewidth=0.7, label="Database processed record")
    candidate = context["reprocessed"].get(scope)
    if candidate:
        label = "Our full-record reprocessing" if scope == "full_record" else "Our NoiseStart-CodaEnd reprocessing"
        ax.plot(candidate["time"], candidate["acc"], color="#2166ac", linewidth=0.7, alpha=0.8, label=label)
    ax.set_title(f"Acceleration comparison: {scope}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("acc")
    ax.grid(True, alpha=0.2)
    _legend(ax)


def _plot_fas_comparison(ax: plt.Axes, context: dict[str, Any]) -> None:
    try:
        freq_ref, fas_ref = compute_fas(context["processed_time"], context["processed_acc"])
    except Exception:
        ax.text(0.5, 0.5, "FAS unavailable", ha="center", va="center", transform=ax.transAxes)
        return
    _loglog(ax, freq_ref, fas_ref, "Database processed record", "#7f0000")
    colors = {"full_record": "#ef8a62", "noise_to_coda_trimmed": "#2166ac"}
    labels = {
        "full_record": "Our full-record reprocessing",
        "noise_to_coda_trimmed": "Our NoiseStart-CodaEnd reprocessing",
    }
    for scope, candidate in context["reprocessed"].items():
        try:
            freq, fas = compute_fas(candidate["time"], candidate["acc"])
        except Exception:
            continue
        _loglog(ax, freq, fas, labels.get(scope, scope), colors.get(scope, "#2166ac"))
    ax.set_title("FAS comparison")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("FAS")
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _plot_fas_residual(ax: plt.Axes, context: dict[str, Any]) -> None:
    ref_t = context["processed_time"]
    ref_y = context["processed_acc"]
    for scope, candidate in context["reprocessed"].items():
        t, cand, ref = _common_arrays(candidate["time"], candidate["acc"], ref_t, ref_y)
        if t.size < 2:
            continue
        try:
            freq, fas_cand = compute_fas(t, cand)
            _, fas_ref = compute_fas(t, ref)
        except Exception:
            continue
        color = "#ef8a62" if scope == "full_record" else "#2166ac"
        label = "|Database processed - full|" if scope == "full_record" else "|Database processed - trimmed|"
        _loglog(ax, freq, np.abs(fas_ref - fas_cand), label, color)
    ax.set_title("FAS residual")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Residual FAS")
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _marker(ax: plt.Axes, value: Any, label: str, color: str) -> None:
    number = _safe_float(value)
    if np.isfinite(number):
        ax.axvline(number, color=color, linestyle="--", linewidth=1.0, label=label)


def _loglog(ax: plt.Axes, freq: np.ndarray, values: np.ndarray, label: str, color: str) -> None:
    f = np.asarray(freq, dtype=float)
    y = np.asarray(values, dtype=float)
    mask = np.isfinite(f) & np.isfinite(y) & (f > 0) & (y > 0)
    if mask.any():
        ax.loglog(f[mask], y[mask], color=color, linewidth=0.9, label=label)


def _legend(ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best", fontsize=7, frameon=False)


def _scope_counts(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()
    rows = [
        {"criterion": "processed_matches_full_raw_length", "count": int(summary_df.get("processed_matches_full_raw_length", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]).sum())},
        {"criterion": "processed_matches_noise_to_coda_length", "count": int(summary_df.get("processed_matches_noise_to_coda_length", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]).sum())},
        {"criterion": "processed_time_origin_appears_zero_based", "count": int(summary_df.get("processed_time_origin_appears_zero_based", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]).sum())},
        {"criterion": "processed_time_origin_appears_absolute", "count": int(summary_df.get("processed_time_origin_appears_absolute", pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]).sum())},
    ]
    return pd.DataFrame(rows)


def _trimmed_improvement_summary(summary_df: pd.DataFrame) -> pd.DataFrame:
    if summary_df.empty:
        return pd.DataFrame()
    return (
        summary_df.groupby("trace_scope_recommendation", dropna=False)
        .size()
        .reset_index(name="component_count")
        .sort_values("component_count", ascending=False)
    )


def _interpretation(summary_df: pd.DataFrame) -> str:
    if summary_df.empty:
        return "No components were audited."
    full_count = int(summary_df["processed_matches_full_raw_length"].astype(str).str.lower().isin(["true", "1"]).sum())
    trim_count = int(summary_df["processed_matches_noise_to_coda_length"].astype(str).str.lower().isin(["true", "1"]).sum())
    best_trim = int((summary_df["best_trace_scope_by_rmse"] == "noise_to_coda_trimmed").sum())
    best_full = int((summary_df["best_trace_scope_by_rmse"] == "full_record").sum())
    invalid = int((summary_df["trace_scope_recommendation"] == "INVALID_WINDOWS_USE_DATABASE_REPORTED_FILTER_ONLY").sum())
    return (
        f"- Components matching full raw length: `{full_count}`.\n"
        f"- Components matching NoiseStart-CodaEnd length: `{trim_count}`.\n"
        f"- Components where the full-record mode has lower acceleration RMSE: `{best_full}`.\n"
        f"- Components where the NoiseStart-CodaEnd mode has lower acceleration RMSE: `{best_trim}`.\n"
        f"- Invalid-window components remain excluded from SNR recomputation: `{invalid}`.\n\n"
        "This audit does not change the previous noise-window-quality classification; it only tests whether trace scope is an additional operational detail that may reduce discrepancies."
    )


def _hito3_recommendation(summary_df: pd.DataFrame) -> str:
    if summary_df.empty:
        return "Do not add a trace-scope option based on this empty audit."
    support_trim = summary_df["trace_scope_recommendation"].astype(str).str.contains("NOISE_TO_CODA|TRIMMED_SCOPE", regex=True).sum()
    if support_trim:
        return (
            "Add `trace_scope = noise_to_coda_trimmed` as a diagnostic/configurable option for Hito 3, "
            "but do not make it the default until broader validation confirms it systematically improves agreement."
        )
    return (
        "Do not make `trace_scope = noise_to_coda_trimmed` the default for Hito 3 based on this audit. "
        "Keep it as a diagnostic option if future records show stronger length and metric evidence."
    )


def _direct_answers(summary_df: pd.DataFrame) -> str:
    if summary_df.empty:
        return "- No audited components are available."
    strong_trim = int((summary_df["trace_scope_recommendation"] == "EVIDENCE_SUPPORTS_NOISE_TO_CODA_SCOPE_OPTION").sum())
    mixed_trim = int((summary_df["trace_scope_recommendation"] == "TRIMMED_SCOPE_IMPROVES_METRICS_BUT_LENGTH_EVIDENCE_MIXED").sum())
    strong_full = int((summary_df["trace_scope_recommendation"] == "EVIDENCE_SUPPORTS_FULL_RECORD_SCOPE").sum())
    invalid = int((summary_df["trace_scope_recommendation"] == "INVALID_WINDOWS_USE_DATABASE_REPORTED_FILTER_ONLY").sum())
    return "\n".join(
        [
            f"- Does the H5 processed trace appear to come from the full raw record or a NoiseStart-CodaEnd trim? Mixed evidence: `{strong_full}` components support full-record scope, `{strong_trim}` support NoiseStart-CodaEnd scope, and `{mixed_trim}` improve with trimming but do not match the expected trimmed length.",
            f"- Does `noise_to_coda_trimmed` reduce the discrepancy? Yes for `{strong_trim + mixed_trim}` components by acceleration RMSE, but not universally.",
            "- Does the previous noise-window-quality classification change? No. This audit does not reclassify f_lc causes; it only identifies trace scope as an additional operational detail for some records.",
            f"- What about invalid windows? `{invalid}` components remain invalid-window cases and should use database-reported filters only for validation.",
            "- Should `trace_scope = noise_to_coda_trimmed` be incorporated for Hito 3? It should be available as a diagnostic/configurable option, not as the default, until more records confirm the behavior.",
        ]
    )


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No data._"
    display = df.head(max_rows).copy()
    for col in display.columns:
        display[col] = display[col].map(_format_cell)
    lines = ["| " + " | ".join(map(str, display.columns)) + " |"]
    lines.append("| " + " | ".join(["---"] * len(display.columns)) + " |")
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in display.columns) + " |")
    return "\n".join(lines)


def _format_cell(value: Any) -> str:
    number = _safe_float(value)
    if np.isfinite(number):
        return f"{number:.4g}"
    text = "" if value is None else str(value)
    return "" if text.lower() == "nan" else text


def _median_dt(time: np.ndarray) -> float:
    arr = np.asarray(time, dtype=float)
    if arr.size < 2:
        return math.nan
    diffs = np.diff(arr)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    return float(np.median(diffs)) if diffs.size else math.nan


def _duration(time: np.ndarray) -> float:
    arr = np.asarray(time, dtype=float)
    return float(np.nanmax(arr) - np.nanmin(arr)) if arr.size and np.isfinite(arr).any() else math.nan


def _first(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    return float(arr[0]) if arr.size and np.isfinite(arr[0]) else math.nan


def _abs_peak(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.max(np.abs(arr))) if arr.size else math.nan


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan
