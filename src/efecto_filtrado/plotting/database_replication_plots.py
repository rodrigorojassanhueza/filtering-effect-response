"""Clean figures for final comparison against database-provided signals."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.plotting.trace_scope_plots import COLORS, DATABASE_PROCESSED, OUR_TRIMMED
from efecto_filtrado.validation.database_replication_comparison import (
    DATABASE_TIME_COMMON,
    OUR_DATABASE_TIME_COMMON,
)


FIGURES = [
    {
        "figure_id": "fig_rc01_database_signal_availability",
        "title": "Database signal availability and auto trace scope",
        "main_message": "The final comparison is constrained by database-provided processed time signals.",
        "recommended_use": "report",
    },
    {
        "figure_id": "fig_rc02_trace_scope_metric_comparison",
        "title": "Database-time replication metrics",
        "main_message": "Final comparison figures show only our database-time reprocessing against database processed time signals.",
        "recommended_use": "report",
    },
    {
        "figure_id": "fig_rc03_representative_database_trimmed_case",
        "title": "Representative NoiseStart-CodaEnd replication case",
        "main_message": "For some records, NoiseStart-CodaEnd reprocessing better reproduces the database processed signal.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig_rc04_representative_database_full_or_equivalent_case",
        "title": "Representative additional eligible replication case",
        "main_message": "The plotted reprocessing uses the same time vector as the database processed signal; strict NoiseStart-CodaEnd and full-record metrics remain in CSV diagnostics.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig_rc05_invalid_window_database_case",
        "title": "Excluded cases in final comparison",
        "main_message": "Cases without complete database processed acceleration, velocity and displacement are excluded from final comparison metrics.",
        "recommended_use": "appendix",
    },
    {
        "figure_id": "fig_rc06_processed_frequency_content_comparison",
        "title": "Processed frequency-content comparison",
        "main_message": "Frequency content is compared between Database processed record and our database-time reprocessing, not against raw records.",
        "recommended_use": "report",
    },
]


def write_database_replication_figures(
    output_dir: str | Path,
    contexts: list[dict[str, Any]],
    tables: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Write final database-replication comparison figures and manifest."""
    root = Path(output_dir)
    paths = _make_dirs(root)
    availability = tables.get("database_signal_availability", pd.DataFrame())
    excluded = tables.get("excluded_database_signal_incomplete", pd.DataFrame())
    metrics = tables.get("replication_signal_metrics", pd.DataFrame())
    frequency_metrics = tables.get("processed_frequency_metrics", pd.DataFrame())
    summary = tables.get("replication_component_summary", pd.DataFrame())

    figures = {
        "fig_rc01_database_signal_availability": plot_rc01_availability(summary, availability, excluded),
        "fig_rc02_trace_scope_metric_comparison": plot_rc02_metric_comparison(metrics),
        "fig_rc03_representative_database_trimmed_case": plot_representative_database_case(
            contexts,
            summary,
            metrics,
            target_decisions=["STRONG_NOISE_TO_CODA_TRIMMED", "MIXED_EVIDENCE_NOISE_TO_CODA_TRIMMED"],
            priority=[("chRID000253", "Z"), ("chRID000253", "E"), ("chRID000253", "N")],
            title="Representative database comparison: NoiseStart-CodaEnd case",
        ),
        "fig_rc04_representative_database_full_or_equivalent_case": plot_representative_database_case(
            contexts,
            summary,
            metrics,
            target_decisions=["STRONG_FULL_RECORD", "MIXED_EVIDENCE_FULL_RECORD"],
            priority=[("chRID000098", "Z"), ("chRID000098", "E"), ("chRID000098", "N")],
            title="Representative database comparison: additional eligible case",
        ),
        "fig_rc05_invalid_window_database_case": plot_invalid_window_case(contexts, summary, excluded),
        "fig_rc06_processed_frequency_content_comparison": plot_rc06_processed_frequency_content(contexts, summary, frequency_metrics),
    }

    caption_paths = _write_captions(paths["captions"])
    manifest_rows: list[dict[str, Any]] = []
    for spec in FIGURES:
        figure_id = spec["figure_id"]
        fig = figures[figure_id]
        png = paths["png"] / f"{figure_id}.png"
        pdf = paths["pdf"] / f"{figure_id}.pdf"
        svg = paths["svg"] / f"{figure_id}.svg"
        fig.savefig(png, dpi=220)
        fig.savefig(pdf)
        fig.savefig(svg)
        plt.close(fig)
        manifest_rows.append(
            {
                "figure_id": figure_id,
                "title": spec["title"],
                "png_path": str(png),
                "pdf_path": str(pdf),
                "svg_path": str(svg),
                "caption_path": str(caption_paths[figure_id]),
                "input_files": "trace_scope_summary.csv;trace_scope_component_metrics.csv;H5 Processed_data signals",
                "main_message": spec["main_message"],
                "recommended_use": spec["recommended_use"],
            }
        )
    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(root / "database_replication_figure_manifest.csv", index=False)
    return manifest


def plot_rc01_availability(summary: pd.DataFrame, availability: pd.DataFrame, excluded: pd.DataFrame | None = None) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    ax = axes[0]
    signal_types = ["acc", "vel", "dis"]
    counts = []
    totals = []
    for signal_type in signal_types:
        subset = availability[availability["signal_type"].astype(str) == signal_type] if not availability.empty else pd.DataFrame()
        totals.append(len(subset))
        counts.append(int(subset["database_available_boolean"].astype(bool).sum()) if not subset.empty else 0)
    ax.bar(signal_types, counts, color=["#4d4d4d", "#8c6d31", "#6b6ecf"])
    for idx, (count, total) in enumerate(zip(counts, totals, strict=False)):
        ax.text(idx, count, f"{count}/{total}", ha="center", va="bottom", fontsize=8)
    ax.set_title("Database processed signals available")
    ax.set_ylabel("RecordID-components")
    ax.grid(True, axis="y", alpha=0.2)

    _plot_eligibility_counts(axes[1], summary, excluded if excluded is not None else pd.DataFrame())
    _bar_counts(axes[2], summary, "selected_trace_scope", "Eligible auto selected trace scope")
    fig.suptitle("Final database comparison inputs", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_rc02_metric_comparison(metrics: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.0))
    _plot_common_time_metric_by_signal(axes[0], metrics, "rmse", "Database-time RMSE", log=True, absolute=False)
    _plot_common_time_metric_by_signal(axes[1], metrics, "correlation", "Database-time correlation", log=False, absolute=False)
    _plot_common_time_metric_by_signal(axes[2], metrics, "best_lag_samples", "Database-time |lag|", log=False, absolute=True)
    fig.suptitle("Database-time replication metrics", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_representative_database_case(
    contexts: list[dict[str, Any]],
    summary: pd.DataFrame,
    metrics: pd.DataFrame,
    *,
    target_decisions: list[str],
    priority: list[tuple[str, str]],
    title: str,
) -> plt.Figure:
    context = _select_context(contexts, summary, target_decisions, priority)
    fig, axes = plt.subplots(3, 1, figsize=(12, 8.2), sharex=False)
    if not context:
        for ax in axes:
            ax.axis("off")
        axes[1].text(0.5, 0.5, "No representative case available.", ha="center", va="center", transform=axes[1].transAxes)
        fig.suptitle(title, fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return fig
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    for ax, signal_type in zip(axes, ["acc", "vel", "dis"], strict=False):
        _plot_signal_comparison(ax, context, metrics, signal_type)
    fig.suptitle(f"{title}: {record_id} {component}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_invalid_window_case(contexts: list[dict[str, Any]], summary: pd.DataFrame, excluded: pd.DataFrame | None = None) -> plt.Figure:
    selected = [ctx for ctx in contexts if str(ctx.get("RecordID")) == "chRID000196"]
    if not selected:
        invalid_keys = set()
        if not summary.empty and "selected_trace_scope" in summary:
            invalid = summary[summary["selected_trace_scope"].astype(str) == "invalid_windows"]
            invalid_keys = {(str(row.RecordID), str(row.component)) for row in invalid[["RecordID", "component"]].itertuples(index=False)}
        selected = [ctx for ctx in contexts if (str(ctx.get("RecordID")), str(ctx.get("component"))) in invalid_keys][:3]
    if not selected and excluded is not None and not excluded.empty:
        excluded_keys = {(str(row.RecordID), str(row.component)) for row in excluded[["RecordID", "component"]].itertuples(index=False)}
        selected = [ctx for ctx in contexts if (str(ctx.get("RecordID")), str(ctx.get("component"))) in excluded_keys][:3]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), gridspec_kw={"width_ratios": [1.6, 1.0]})
    ax = axes[0]
    plotted = False
    for idx, context in enumerate(selected[:3]):
        t = _array(context.get("raw_time", []))
        y = _normalize(_array(context.get("raw_acc", []))) + idx * 2.5
        if t.size and y.size:
            ax.plot(t, y, linewidth=0.8, label=f"{context.get('RecordID', '')} {context.get('component', '')}")
            plotted = True
        summary_row = context.get("summary", {})
        for key, color in [("NoiseStart", COLORS.get("NoiseStart", "#808080")), ("CodaEnd", COLORS.get("CodaEnd", "#8c510a"))]:
            value = _safe_float(summary_row.get(key))
            if np.isfinite(value):
                ax.axvline(value, color=color, linestyle="--", linewidth=0.8, alpha=0.8)
    ax.set_title("Database raw records and window markers")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized acceleration + offset")
    ax.grid(True, alpha=0.2)
    if plotted:
        ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    ax.axis("off")
    rows = [["RecordID", "component", "status", "action"]]
    for context in selected[:3]:
        record_id = str(context.get("RecordID", ""))
        component = str(context.get("component", ""))
        reason = _exclusion_reason(excluded, record_id, component) if excluded is not None else ""
        status = reason or "invalid duration"
        rows.append([record_id, component, status, "excluded"])
    if len(rows) == 1:
        rows.append(["-", "-", "no excluded case available", "-"])
    table = ax.table(cellText=rows, loc="center", cellLoc="left", colWidths=[0.26, 0.16, 0.38, 0.20])
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    fig.suptitle("Cases excluded from final database comparison", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_rc06_processed_frequency_content(
    contexts: list[dict[str, Any]],
    summary: pd.DataFrame,
    frequency_metrics: pd.DataFrame,
) -> plt.Figure:
    context = _select_context(
        contexts,
        summary,
        ["STRONG_NOISE_TO_CODA_TRIMMED", "MIXED_EVIDENCE_NOISE_TO_CODA_TRIMMED", "STRONG_FULL_RECORD", "MIXED_EVIDENCE_FULL_RECORD"],
        [("chRID000479", "E"), ("chRID000479", "N"), ("chRID000441", "N")],
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
    axes_flat = axes.ravel()
    if not context:
        for ax in axes_flat:
            ax.axis("off")
        axes_flat[0].text(0.5, 0.5, "No eligible processed frequency comparison.", ha="center", va="center", transform=axes_flat[0].transAxes)
        fig.suptitle("Processed frequency-content comparison", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        return fig

    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    for ax, signal_type in zip(axes_flat[:3], ["acc", "vel", "dis"], strict=False):
        _plot_processed_fas_comparison(ax, context, frequency_metrics, signal_type)
    _plot_frequency_metric_summary(axes_flat[3], frequency_metrics)
    fig.suptitle(f"Processed frequency-content comparison: {record_id} {component}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _plot_signal_comparison(ax: plt.Axes, context: dict[str, Any], metrics: pd.DataFrame, signal_type: str) -> None:
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    refs = context.get("processed_refs") or {
        "acc": {"time": context.get("processed_time", []), "values": context.get("processed_acc", [])}
    }
    ref = refs.get(signal_type, {}) if isinstance(refs, dict) else {}
    ref_time = _array(ref.get("time", []))
    ref_values = _array(ref.get("values", []))
    if ref_time.size >= 2 and ref_values.size >= 2:
        ax.plot(ref_time, ref_values, color=COLORS[DATABASE_PROCESSED], linewidth=0.95, label=DATABASE_PROCESSED, zorder=3)
    else:
        ax.text(0.5, 0.5, f"Database processed {signal_type} unavailable", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(f"{signal_type.upper()} comparison")
        ax.axis("off")
        return

    reprocessed = context.get("reprocessed", {})
    common = reprocessed.get(DATABASE_TIME_COMMON, {}) if isinstance(reprocessed, dict) else {}
    _plot_candidate(ax, common, signal_type, COLORS[OUR_TRIMMED], "--", OUR_DATABASE_TIME_COMMON, zorder=4)
    ax.set_title(f"{signal_type.upper()} database processed vs database-time reprocessing")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(signal_type)
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    row = _metric_for(metrics, record_id, component, DATABASE_TIME_COMMON, signal_type)
    alignment = context.get("database_time_alignment", {}) if isinstance(context.get("database_time_alignment"), dict) else {}
    extension = _safe_float(alignment.get("extends_beyond_coda_end_seconds"))
    extension_note = f"extends {extension:.2f} s beyond CodaEnd" if np.isfinite(extension) and extension > 0 else "does not extend beyond CodaEnd"
    ax.text(
        0.02,
        0.98,
        "\n".join(
            [
                "our time: H5 Processed_data grid",
                "raw start: NoiseStart",
                extension_note,
                f"RMSE = {_fmt(row.get('rmse'))}",
                f"corr = {_fmt(row.get('correlation'))}",
                f"lag = {_fmt(row.get('best_lag_samples'))} samples",
            ]
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#bbbbbb", "linewidth": 0.5},
    )


def _plot_processed_fas_comparison(ax: plt.Axes, context: dict[str, Any], frequency_metrics: pd.DataFrame, signal_type: str) -> None:
    record_id = str(context.get("RecordID", ""))
    component = str(context.get("component", ""))
    refs = context.get("processed_refs") or {
        "acc": {"time": context.get("processed_time", []), "values": context.get("processed_acc", [])}
    }
    ref = refs.get(signal_type, {}) if isinstance(refs, dict) else {}
    reprocessed = context.get("reprocessed", {})
    common = reprocessed.get(DATABASE_TIME_COMMON, {}) if isinstance(reprocessed, dict) else {}
    ref_time = _array(ref.get("time", []))
    ref_values = _array(ref.get("values", []))
    cand_time = _array(common.get("time", []))
    cand_values = _array(common.get(signal_type, []))
    common_time, common_our, common_database = _common_time_arrays(cand_time, cand_values, ref_time, ref_values)
    if common_time.size < 4:
        ax.axis("off")
        ax.text(0.5, 0.5, f"No common processed {signal_type} interval", ha="center", va="center", transform=ax.transAxes)
        return
    try:
        freq, fas_database = compute_fas(common_time, common_database)
        _, fas_our = compute_fas(common_time, common_our)
    except Exception as exc:  # noqa: BLE001
        ax.axis("off")
        ax.text(0.5, 0.5, f"FAS failed: {exc}", ha="center", va="center", transform=ax.transAxes)
        return
    mask = np.isfinite(freq) & np.isfinite(fas_database) & np.isfinite(fas_our) & (freq > 0) & (fas_database > 0) & (fas_our > 0)
    if mask.sum() < 2:
        ax.axis("off")
        ax.text(0.5, 0.5, f"No valid processed {signal_type} FAS bins", ha="center", va="center", transform=ax.transAxes)
        return
    ax.loglog(freq[mask], fas_database[mask], color=COLORS[DATABASE_PROCESSED], linewidth=1.0, label=DATABASE_PROCESSED)
    ax.loglog(freq[mask], fas_our[mask], color=COLORS[OUR_TRIMMED], linestyle="--", linewidth=1.0, label=OUR_DATABASE_TIME_COMMON)
    row = _frequency_metric_for(frequency_metrics, record_id, component, signal_type)
    ax.text(
        0.02,
        0.98,
        "\n".join(
            [
                "processed signals only",
                "common database time grid",
                f"log RMSE = {_fmt(row.get('log10_fas_rmse'))}",
                f"log corr = {_fmt(row.get('log10_fas_correlation'))}",
                f"median ratio = {_fmt(row.get('median_fas_ratio_our_to_database'))}",
            ]
        ),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8,
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#bbbbbb", "linewidth": 0.5},
    )
    ax.set_title(f"{signal_type.upper()} processed FAS")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("FAS amplitude")
    ax.grid(True, which="both", alpha=0.2)
    ax.legend(frameon=False, fontsize=8, loc="lower left")


def _plot_frequency_metric_summary(ax: plt.Axes, frequency_metrics: pd.DataFrame) -> None:
    if frequency_metrics.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "No frequency metrics available", ha="center", va="center", transform=ax.transAxes)
        return
    rows = frequency_metrics[frequency_metrics["status"].astype(str) == "OK"]
    if rows.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "No completed frequency comparisons", ha="center", va="center", transform=ax.transAxes)
        return
    signal_types = ["acc", "vel", "dis"]
    plotted = False
    for idx, signal_type in enumerate(signal_types):
        subset = rows[rows["signal_type"].astype(str) == signal_type]
        values = pd.to_numeric(subset.get("log10_fas_rmse", pd.Series(dtype=float)), errors="coerce").dropna().to_numpy(dtype=float)
        if values.size == 0:
            continue
        x = np.full(values.size, idx, dtype=float)
        if values.size > 1:
            x = x + np.linspace(-0.10, 0.10, values.size)
        ax.scatter(x, values, s=32, color=COLORS[OUR_TRIMMED], alpha=0.80)
        ax.hlines(np.nanmedian(values), idx - 0.22, idx + 0.22, color="#1b4f72", linewidth=1.3)
        plotted = True
    if not plotted:
        ax.axis("off")
        ax.text(0.5, 0.5, "No finite spectral RMSE values", ha="center", va="center", transform=ax.transAxes)
        return
    ax.set_xticks(range(len(signal_types)), [item.upper() for item in signal_types])
    ax.set_title("Processed FAS log-RMSE")
    ax.set_ylabel("log10(FAS) RMSE")
    ax.grid(True, axis="y", alpha=0.2)


def _plot_candidate(ax: plt.Axes, candidate: dict[str, Any], signal_type: str, color: str, linestyle: str, label: str, *, zorder: int) -> None:
    t = _array(candidate.get("time", []))
    y = _array(candidate.get(signal_type, []))
    if t.size >= 2 and y.size >= 2 and t.size == y.size:
        ax.plot(t, y, color=color, linestyle=linestyle, linewidth=0.8, alpha=0.95, label=label, zorder=zorder)


def _plot_common_time_metric_by_signal(
    ax: plt.Axes,
    metrics: pd.DataFrame,
    metric: str,
    title: str,
    *,
    log: bool,
    absolute: bool,
) -> None:
    if metrics.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "No metrics available", ha="center", va="center", transform=ax.transAxes)
        return
    rows = metrics[(metrics["trace_scope"].astype(str) == DATABASE_TIME_COMMON) & (metrics["status"].astype(str) == "OK")]
    if rows.empty:
        ax.axis("off")
        ax.text(0.5, 0.5, "No database-time comparisons", ha="center", va="center", transform=ax.transAxes)
        return
    signal_types = ["acc", "vel", "dis"]
    plotted = False
    for idx, signal_type in enumerate(signal_types):
        subset = rows[rows["signal_type"].astype(str) == signal_type]
        values = pd.to_numeric(subset.get(metric, pd.Series(dtype=float)), errors="coerce").to_numpy(dtype=float)
        if absolute:
            values = np.abs(values)
        if log:
            values = values[values > 0]
        values = values[np.isfinite(values)]
        if values.size == 0:
            continue
        x = np.full(values.size, idx, dtype=float)
        if values.size > 1:
            x = x + np.linspace(-0.10, 0.10, values.size)
        ax.scatter(x, values, s=32, color=COLORS[OUR_TRIMMED], alpha=0.80)
        ax.hlines(np.nanmedian(values), idx - 0.22, idx + 0.22, color="#1b4f72", linewidth=1.3)
        plotted = True
    if not plotted:
        ax.axis("off")
        ax.text(0.5, 0.5, f"No finite {metric} values", ha="center", va="center", transform=ax.transAxes)
        return
    ax.set_xticks(range(len(signal_types)), [item.upper() for item in signal_types])
    if log:
        ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel(metric if not absolute else f"|{metric}|")
    ax.grid(True, which="both", alpha=0.2)


def _select_context(
    contexts: list[dict[str, Any]],
    summary: pd.DataFrame,
    target_decisions: list[str],
    priority: list[tuple[str, str]],
) -> dict[str, Any]:
    by_key = {(str(ctx.get("RecordID")), str(ctx.get("component"))): ctx for ctx in contexts}
    eligible_keys = set(by_key)
    if not summary.empty and {"RecordID", "component"}.issubset(summary.columns):
        eligible_keys = {(str(row.RecordID), str(row.component)) for row in summary[["RecordID", "component"]].itertuples(index=False)}
    for key in priority:
        if key in by_key and key in eligible_keys:
            return by_key[key]
    if not summary.empty and "decision_label" in summary:
        rows = summary[summary["decision_label"].astype(str).isin(target_decisions)]
        for _, row in rows.iterrows():
            key = (str(row.get("RecordID")), str(row.get("component")))
            if key in by_key:
                return by_key[key]
    for key in eligible_keys:
        if key in by_key:
            return by_key[key]
    return {}


def _metric_for(metrics: pd.DataFrame, record_id: str, component: str, trace_scope: str, signal_type: str) -> dict[str, Any]:
    if metrics.empty:
        return {}
    rows = metrics[
        (metrics["RecordID"].astype(str) == record_id)
        & (metrics["component"].astype(str) == component)
        & (metrics["trace_scope"].astype(str) == trace_scope)
        & (metrics["signal_type"].astype(str) == signal_type)
    ]
    return rows.iloc[0].to_dict() if not rows.empty else {}


def _frequency_metric_for(frequency_metrics: pd.DataFrame, record_id: str, component: str, signal_type: str) -> dict[str, Any]:
    if frequency_metrics.empty:
        return {}
    rows = frequency_metrics[
        (frequency_metrics["RecordID"].astype(str) == record_id)
        & (frequency_metrics["component"].astype(str) == component)
        & (frequency_metrics["signal_type"].astype(str) == signal_type)
    ]
    return rows.iloc[0].to_dict() if not rows.empty else {}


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


def _bar_counts(ax: plt.Axes, df: pd.DataFrame, column: str, title: str, *, horizontal: bool = False) -> None:
    if df.empty or column not in df:
        ax.axis("off")
        ax.text(0.5, 0.5, "No rows available", ha="center", va="center", transform=ax.transAxes)
        return
    display = df[column].astype(str).map(_display_label)
    counts = display.value_counts().sort_index()
    if horizontal:
        ax.barh(range(len(counts)), counts.to_numpy(), color="#6a6a6a")
        ax.set_yticks(range(len(counts)), counts.index)
        ax.set_xlabel("RecordID-components")
        ax.grid(True, axis="x", alpha=0.2)
    else:
        ax.bar(range(len(counts)), counts.to_numpy(), color="#6a6a6a")
        ax.set_xticks(range(len(counts)), counts.index, rotation=35, ha="right")
        ax.set_ylabel("RecordID-components")
        ax.grid(True, axis="y", alpha=0.2)
    ax.set_title(title)


def _plot_eligibility_counts(ax: plt.Axes, summary: pd.DataFrame, excluded: pd.DataFrame) -> None:
    eligible = len(summary) if summary is not None else 0
    n_excluded = len(excluded) if excluded is not None else 0
    labels = ["Eligible", "Excluded"]
    counts = [eligible, n_excluded]
    ax.bar(labels, counts, color=["#4c78a8", "#b0b0b0"])
    for idx, count in enumerate(counts):
        ax.text(idx, count, str(count), ha="center", va="bottom", fontsize=8)
    ax.set_title("Final comparison eligibility")
    ax.set_ylabel("RecordID-components")
    ax.grid(True, axis="y", alpha=0.2)


def _exclusion_reason(excluded: pd.DataFrame | None, record_id: str, component: str) -> str:
    if excluded is None or excluded.empty or not {"RecordID", "component", "missing_database_processed_signal_types"}.issubset(excluded.columns):
        return ""
    rows = excluded[
        (excluded["RecordID"].astype(str) == str(record_id))
        & (excluded["component"].astype(str) == str(component))
    ]
    if rows.empty:
        return ""
    missing = str(rows.iloc[0].get("missing_database_processed_signal_types", ""))
    if missing:
        return f"missing {missing.replace(';', '/')}"
    reason = str(rows.iloc[0].get("exclusion_reason", ""))
    if "database_pga_below_threshold" in reason:
        pga = _fmt(rows.iloc[0].get("PGA_g_database_reported"))
        threshold = _fmt(rows.iloc[0].get("min_database_pga_g"))
        return f"PGA {pga} g < {threshold} g"
    return reason


def _write_captions(caption_dir: Path) -> dict[str, Path]:
    caption_dir.mkdir(parents=True, exist_ok=True)
    definitions = (
        "Definitions used in these figures: Database raw record is the acceleration signal read from H5 `Unprocessed_data`. "
        "Database processed record is the time-domain signal read from H5 `Processed_data`. "
        "Our full-record reprocessing is retained in CSV diagnostics but is not drawn in these final comparison figures. "
        "Our NoiseStart-CodaEnd reprocessing is retained in CSV diagnostics as the strict NoiseStart-to-CodaEnd candidate. "
        f"{OUR_DATABASE_TIME_COMMON} is the plotted candidate: the raw segment starts at NoiseStart and is sampled on the exact H5 Processed_data time vector before filtering with database-reported filters. "
        "`trace_scope = auto` means the trace-scope audit selected the comparable mode for that RecordID-component. "
        "Final comparison metrics require database processed acceleration, velocity and displacement for the same RecordID-component. "
        "Frequency-content panels show FAS derived from the two processed time-domain signals; they do not use raw records. "
        "FAS is not treated as a database-provided processed product in these figures."
    )
    paths: dict[str, Path] = {}
    all_lines = ["# Database replication comparison captions", ""]
    for spec in FIGURES:
        figure_id = spec["figure_id"]
        text = f"# {spec['title']}\n\n{definitions}\n\nMain message: {spec['main_message']}\n"
        path = caption_dir / f"{figure_id}_caption.md"
        path.write_text(text, encoding="utf-8")
        paths[figure_id] = path
        all_lines.extend([f"## {spec['title']}", "", definitions, "", f"Main message: {spec['main_message']}", ""])
    (caption_dir / "all_database_replication_captions.md").write_text("\n".join(all_lines), encoding="utf-8")
    return paths


def _display_label(value: str) -> str:
    labels = {
        "full_record": "Full record",
        "noise_to_coda_trimmed": "NoiseStart-CodaEnd",
        DATABASE_TIME_COMMON: "Database time",
        "invalid_windows": "Invalid windows",
        "uncertain": "Uncertain",
        "OK_DATABASE_TIME_SIGNALS_COMPARED": "Time signals compared",
        "INVALID_WINDOWS_NOT_TRIMMED": "Invalid windows not trimmed",
        "MISSING_DATABASE_PROCESSED_ACC": "Missing processed acceleration",
    }
    return labels.get(str(value), str(value).replace("_", " "))


def _make_dirs(root: Path) -> dict[str, Path]:
    paths = {
        "png": root / "figures" / "png",
        "pdf": root / "figures" / "pdf",
        "svg": root / "figures" / "svg",
        "captions": root / "captions",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _array(values: Any) -> np.ndarray:
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _normalize(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return values
    scale = np.nanmax(np.abs(finite))
    if not np.isfinite(scale) or scale == 0:
        return values
    return values / scale


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _fmt(value: Any) -> str:
    number = _safe_float(value)
    if not np.isfinite(number):
        return "n/a"
    if abs(number) >= 1000 or (abs(number) < 0.001 and number != 0):
        return f"{number:.2e}"
    return f"{number:.3g}"
