"""Conclusion figures for the trace-scope audit."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efecto_filtrado.plotting.trace_scope_plots import COLORS, DATABASE_PROCESSED, DATABASE_RAW, OUR_FULL, OUR_TRIMMED
from efecto_filtrado.validation.trace_scope_selection import (
    CONFIDENCE_LEVELS,
    DECISION_LABELS,
    SELECTED_TRACE_SCOPES,
    build_trace_scope_decision_table,
)


FIGURES = [
    {
        "figure_id": "fig_ts01_trace_scope_decision_summary",
        "title": "Trace-scope decision summary",
        "main_message": "Trace scope is not universal; it should be decided by component or record.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig_ts02_representative_trimmed_case",
        "title": "Representative strong NoiseStart-CodaEnd case",
        "main_message": "For this case, the NoiseStart-CodaEnd trace reproduces the Database processed record better than full-record processing.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig_ts03_representative_full_or_equivalent_case",
        "title": "Representative full-record or equivalent case",
        "main_message": "When NoiseStart-CodaEnd spans almost the whole record, both trace scopes can be equivalent.",
        "recommended_use": "report",
    },
    {
        "figure_id": "fig_ts04_invalid_trace_scope_windows",
        "title": "Invalid trace-scope windows",
        "main_message": "Invalid NoiseStart-CodaEnd windows must not be used for trace trimming or SNR recomputation.",
        "recommended_use": "report",
    },
    {
        "figure_id": "fig_ts05_trace_scope_decision_diagram",
        "title": "Trace-scope decision diagram for Hito 3",
        "main_message": "Hito 3 should retain explicit trace-scope modes and support trace_scope = auto.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig_ts06_trace_scope_final_dashboard",
        "title": "Final trace-scope dashboard",
        "main_message": "Trace scope affects reproducibility and should be handled as an explicit auditable decision.",
        "recommended_use": "presentation",
    },
]


def write_trace_scope_conclusion_figures(
    output_dir: str | Path,
    contexts: list[dict[str, Any]],
    summary_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    *,
    plot_debug_df: pd.DataFrame | None = None,
    overlap_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Write TS1-TS6 conclusion figures, captions and manifest."""
    root = Path(output_dir)
    paths = _make_dirs(root)
    decisions = build_trace_scope_decision_table(summary_df, metrics_df, overlap_df, plot_debug_df)
    paths["data"].mkdir(parents=True, exist_ok=True)
    decisions.to_csv(paths["data"] / "trace_scope_decision_table.csv", index=False)

    figures = {
        "fig_ts01_trace_scope_decision_summary": plot_ts01_decision_summary(decisions),
        "fig_ts02_representative_trimmed_case": plot_ts02_representative_trimmed_case(contexts, decisions, metrics_df),
        "fig_ts03_representative_full_or_equivalent_case": plot_ts03_representative_full_or_equivalent_case(contexts, decisions, metrics_df),
        "fig_ts04_invalid_trace_scope_windows": plot_ts04_invalid_trace_scope_windows(contexts, decisions),
        "fig_ts05_trace_scope_decision_diagram": plot_ts05_trace_scope_decision_diagram(),
        "fig_ts06_trace_scope_final_dashboard": plot_ts06_trace_scope_final_dashboard(contexts, decisions, metrics_df),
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
                "input_files": "trace_scope_summary.csv;trace_scope_component_metrics.csv;plot_debug/trace_scope_plot_debug_summary.csv;plot_debug/trace_scope_curve_overlap_summary.csv",
                "main_message": spec["main_message"],
                "recommended_use": spec["recommended_use"],
            }
        )

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(root / "trace_scope_figure_manifest.csv", index=False)
    return manifest


def plot_ts01_decision_summary(decisions: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    _bar_counts(axes[0], decisions, "selected_trace_scope", SELECTED_TRACE_SCOPES, "Selected trace scope")
    _bar_counts(axes[1], decisions, "decision_label", DECISION_LABELS, "Decision label")
    _bar_counts(axes[2], decisions, "confidence", CONFIDENCE_LEVELS, "Confidence")
    fig.suptitle("Trace-scope decision summary", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_ts02_representative_trimmed_case(contexts: list[dict[str, Any]], decisions: pd.DataFrame, metrics_df: pd.DataFrame) -> plt.Figure:
    context = _select_context(contexts, decisions, "STRONG_NOISE_TO_CODA_TRIMMED", [("chRID000253", "Z"), ("chRID000253", "E"), ("chRID000253", "N")])
    return _representative_comparison_figure(context, metrics_df, "Representative NoiseStart-CodaEnd trace-scope case", "NoiseStart-CodaEnd trace reproduces the Database processed record better.")


def plot_ts03_representative_full_or_equivalent_case(contexts: list[dict[str, Any]], decisions: pd.DataFrame, metrics_df: pd.DataFrame) -> plt.Figure:
    context = _select_context(contexts, decisions, "STRONG_FULL_RECORD", [("chRID000098", "Z"), ("chRID000098", "E"), ("chRID000098", "N")])
    return _representative_comparison_figure(context, metrics_df, "Representative full-record or equivalent trace-scope case", "Full-record and NoiseStart-CodaEnd modes are equivalent or full-record is preferable.")


def plot_ts04_invalid_trace_scope_windows(contexts: list[dict[str, Any]], decisions: pd.DataFrame) -> plt.Figure:
    invalid_contexts = [ctx for ctx in contexts if str(ctx.get("RecordID")) == "chRID000196"]
    if not invalid_contexts:
        invalid_contexts = [ctx for ctx in contexts if _decision_for(ctx, decisions) == "INVALID_WINDOWS"][:3]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1.5, 1.0, 1.2]})
    ax = axes[0]
    for idx, ctx in enumerate(invalid_contexts[:3]):
        t = np.asarray(ctx["raw_time"], dtype=float)
        y = _normalize(np.asarray(ctx["raw_acc"], dtype=float)) + idx * 2.5
        ax.plot(t, y, linewidth=0.8, label=str(ctx["component"]))
    ax.set_title("Raw records by component")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Normalized acc + offset")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for idx, ctx in enumerate(invalid_contexts[:3]):
        summary = ctx.get("summary", {})
        ns = _safe_float(summary.get("NoiseStart"))
        ce = _safe_float(summary.get("CodaEnd"))
        ax.scatter([ns, ce], [idx, idx], color=[COLORS["NoiseStart"], COLORS["CodaEnd"]], s=45)
        ax.plot([ns, ce], [idx, idx], color="#999999", linewidth=0.8)
    ax.set_title("Window markers")
    ax.set_xlabel("Time (s)")
    ax.set_yticks(range(len(invalid_contexts[:3])), [str(ctx["component"]) for ctx in invalid_contexts[:3]])
    ax.grid(True, alpha=0.2)

    ax = axes[2]
    ax.axis("off")
    rows = [["component", "window status", "recommended action"]]
    for ctx in invalid_contexts[:3]:
        rows.append([str(ctx["component"]), "invalid duration", "exclude from trace trimming"])
    table = ax.table(cellText=rows, loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.4)
    fig.suptitle("Invalid NoiseStart-CodaEnd trace-scope windows", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def plot_ts05_trace_scope_decision_diagram() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    boxes = [
        (0.5, 0.88, "Input\nDatabase raw record + H5 metadata + Database processed record"),
        (0.5, 0.68, "Are NoiseStart and CodaEnd valid?"),
        (0.24, 0.47, "No\ntrace_scope = invalid_windows\nUse database-reported filters only\nExclude from SNR recomputation"),
        (0.76, 0.47, "Yes\nCompare both explicit modes"),
        (0.76, 0.27, "Our full-record reprocessing\nOur NoiseStart-CodaEnd reprocessing"),
        (0.5, 0.10, "Hito 3\nfilter_source = h5_reported\ntrace_scope = auto\nretain explicit diagnostic modes"),
    ]
    for x, y, text in boxes:
        ax.text(x, y, text, ha="center", va="center", fontsize=10, bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#666666"})
    for start, end in [((0.5, 0.82), (0.5, 0.73)), ((0.43, 0.64), (0.28, 0.53)), ((0.57, 0.64), (0.73, 0.53)), ((0.76, 0.41), (0.76, 0.33)), ((0.76, 0.21), (0.55, 0.14)), ((0.24, 0.39), (0.45, 0.14))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#555555", "linewidth": 1.1})
    ax.set_title("Trace-scope decision diagram for Hito 3", fontsize=13)
    return fig


def plot_ts06_trace_scope_final_dashboard(contexts: list[dict[str, Any]], decisions: pd.DataFrame, metrics_df: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.2))
    axes = axes.ravel()
    _bar_counts(axes[0], decisions, "selected_trace_scope", SELECTED_TRACE_SCOPES, "Selected trace scope")
    _metric_scatter(axes[1], metrics_df, "rmse_acc", "RMSE full vs NoiseStart-CodaEnd", log=True)
    _metric_scatter(axes[2], metrics_df, "correlation_acc", "Correlation full vs NoiseStart-CodaEnd", log=False)
    _metric_scatter(axes[3], metrics_df, "best_lag_samples", "Best lag full vs NoiseStart-CodaEnd", log=False, absolute=True)
    rep = _select_context(contexts, decisions, "STRONG_NOISE_TO_CODA_TRIMMED", [("chRID000253", "Z"), ("chRID000253", "E"), ("chRID000253", "N")])
    _plot_acc_comparison(axes[4], rep, "noise_to_coda_trimmed", metrics_df)
    axes[4].set_title("Representative time comparison")
    axes[5].axis("off")
    axes[5].text(
        0.02,
        0.98,
        "\n".join(
            [
                "Trace scope affects reproducibility of Database processed records.",
                "NoiseStart-CodaEnd trim is required for some records.",
                "Full record is appropriate or equivalent for others.",
                "Invalid windows are excluded.",
                "Hito 3 should use filter_source = h5_reported and trace_scope = auto.",
            ]
        ),
        ha="left",
        va="top",
        fontsize=10,
    )
    fig.suptitle("Final trace-scope dashboard", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _representative_comparison_figure(context: dict[str, Any], metrics_df: pd.DataFrame, title: str, message: str) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    axes = axes.ravel()
    _plot_raw_with_markers(axes[0], context)
    _plot_acc_comparison(axes[1], context, "full_record", metrics_df)
    _plot_acc_comparison(axes[2], context, "noise_to_coda_trimmed", metrics_df)
    _plot_metric_bars(axes[3], context, metrics_df, message)
    fig.suptitle(f"{title}: {context['RecordID']} {context['component']}", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return fig


def _plot_raw_with_markers(ax: plt.Axes, context: dict[str, Any]) -> None:
    ax.plot(context["raw_time"], context["raw_acc"], color=COLORS[DATABASE_RAW], linewidth=0.7, label=DATABASE_RAW)
    summary = context.get("summary", {})
    _marker(ax, summary.get("NoiseStart"), "NoiseStart", COLORS["NoiseStart"])
    _marker(ax, summary.get("CodaEnd"), "CodaEnd", COLORS["CodaEnd"])
    ax.set_title("Database raw record: full trace")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("acc")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=8)


def _plot_acc_comparison(ax: plt.Axes, context: dict[str, Any], scope: str, metrics_df: pd.DataFrame) -> None:
    ax.plot(context["processed_time"], context["processed_acc"], color=COLORS[DATABASE_PROCESSED], linewidth=0.85, label=DATABASE_PROCESSED)
    candidate = context.get("reprocessed", {}).get(scope)
    label = OUR_FULL if scope == "full_record" else OUR_TRIMMED
    if candidate is not None:
        ax.plot(candidate["time"], candidate["acc"], color=COLORS[label], linestyle="-" if scope == "full_record" else "--", linewidth=0.85, alpha=0.9, label=label)
    else:
        ax.text(0.5, 0.5, "NoiseStart-CodaEnd reprocessing unavailable", ha="center", va="center", transform=ax.transAxes)
    ax.text(0.98, 0.98, _metrics_text(context, metrics_df, scope), ha="right", va="top", fontsize=8, transform=ax.transAxes, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"})
    ax.set_title("Database processed record vs " + ("Our full-record reprocessing" if scope == "full_record" else "Our NoiseStart-CodaEnd reprocessing"))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("acc")
    ax.grid(True, alpha=0.2)
    ax.legend(frameon=False, fontsize=8)


def _plot_metric_bars(ax: plt.Axes, context: dict[str, Any], metrics_df: pd.DataFrame, message: str) -> None:
    rows = _metrics_for(context, metrics_df)
    full = rows.get("full_record", {})
    trimmed = rows.get("noise_to_coda_trimmed", {})
    labels = ["RMSE", "corr", "abs(lag)"]
    full_vals = [_safe_float(full.get("rmse_acc")), _safe_float(full.get("correlation_acc")), abs(_safe_float(full.get("best_lag_samples")))]
    trim_vals = [_safe_float(trimmed.get("rmse_acc")), _safe_float(trimmed.get("correlation_acc")), abs(_safe_float(trimmed.get("best_lag_samples")))]
    x = np.arange(len(labels))
    width = 0.36
    ax.bar(x - width / 2, full_vals, width, color=COLORS[OUR_FULL], label="Full-record mode")
    ax.bar(x + width / 2, trim_vals, width, color=COLORS[OUR_TRIMMED], label="NoiseStart-CodaEnd mode")
    ax.set_xticks(x, labels)
    ax.set_title("Metric comparison")
    ax.grid(True, axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=8)
    ax.text(0.02, 0.98, message, ha="left", va="top", transform=ax.transAxes, fontsize=8, bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "#cccccc"})


def _bar_counts(ax: plt.Axes, df: pd.DataFrame, column: str, order: list[str], title: str) -> None:
    counts = df[column].value_counts().reindex(order, fill_value=0) if not df.empty and column in df else pd.Series(0, index=order)
    colors = ["#4d4d4d", COLORS[OUR_TRIMMED], "#8c564b", "#999999", COLORS[OUR_FULL], "#bbbbbb"][: len(order)]
    ax.bar(np.arange(len(order)), counts.to_numpy(), color=colors)
    ax.set_xticks(np.arange(len(order)), order, rotation=35, ha="right")
    ax.set_ylabel("count")
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.2)


def _metric_scatter(ax: plt.Axes, metrics_df: pd.DataFrame, column: str, title: str, *, log: bool, absolute: bool = False) -> None:
    wide = _metric_wide(metrics_df, column)
    if wide.empty:
        ax.text(0.5, 0.5, "No metric data", ha="center", va="center", transform=ax.transAxes)
    else:
        x = wide["full_record"].abs() if absolute else wide["full_record"]
        y = wide["noise_to_coda_trimmed"].abs() if absolute else wide["noise_to_coda_trimmed"]
        ax.scatter(x, y, color="#333333", s=30)
        finite = pd.concat([x, y]).replace([np.inf, -np.inf], np.nan).dropna()
        if not finite.empty:
            lo = float(finite.min())
            hi = float(finite.max())
            if log:
                lo = max(lo, 1.0e-12)
            ax.plot([lo, hi], [lo, hi], color="#888888", linestyle="--", linewidth=0.9)
        if log:
            ax.set_xscale("log")
            ax.set_yscale("log")
    ax.set_xlabel("full-record")
    ax.set_ylabel("NoiseStart-CodaEnd")
    ax.set_title(title)
    ax.grid(True, alpha=0.2)


def _select_context(contexts: list[dict[str, Any]], decisions: pd.DataFrame, decision_label: str, priority: list[tuple[str, str]]) -> dict[str, Any]:
    by_key = {(str(ctx["RecordID"]), str(ctx["component"])): ctx for ctx in contexts}
    for key in priority:
        if key in by_key:
            row = decisions[(decisions["RecordID"].astype(str) == key[0]) & (decisions["component"].astype(str) == key[1])]
            if row.empty or str(row.iloc[0].get("decision_label")) == decision_label:
                return by_key[key]
    rows = decisions[decisions["decision_label"].astype(str) == decision_label] if not decisions.empty else pd.DataFrame()
    for _, row in rows.iterrows():
        key = (str(row["RecordID"]), str(row["component"]))
        if key in by_key:
            return by_key[key]
    return contexts[0]


def _decision_for(context: dict[str, Any], decisions: pd.DataFrame) -> str:
    if decisions.empty:
        return ""
    row = decisions[(decisions["RecordID"].astype(str) == str(context["RecordID"])) & (decisions["component"].astype(str) == str(context["component"]))]
    return str(row.iloc[0].get("decision_label", "")) if not row.empty else ""


def _metrics_for(context: dict[str, Any], metrics_df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    rows = metrics_df[(metrics_df["RecordID"].astype(str) == str(context["RecordID"])) & (metrics_df["component"].astype(str) == str(context["component"]))] if not metrics_df.empty else pd.DataFrame()
    return {str(row["trace_scope"]): row.to_dict() for _, row in rows.iterrows()}


def _metrics_text(context: dict[str, Any], metrics_df: pd.DataFrame, scope: str) -> str:
    row = _metrics_for(context, metrics_df).get(scope, {})
    return "\n".join(
        [
            f"RMSE = {_fmt(_safe_float(row.get('rmse_acc')))}",
            f"corr = {_fmt(_safe_float(row.get('correlation_acc')))}",
            f"lag = {_fmt(_safe_float(row.get('best_lag_samples')))} samples",
        ]
    )


def _metric_wide(metrics_df: pd.DataFrame, column: str) -> pd.DataFrame:
    if metrics_df.empty or column not in metrics_df:
        return pd.DataFrame()
    tmp = metrics_df[["RecordID", "component", "trace_scope", column]].copy()
    tmp[column] = pd.to_numeric(tmp[column], errors="coerce")
    return tmp.pivot_table(index=["RecordID", "component"], columns="trace_scope", values=column, aggfunc="first").dropna().reset_index()


def _write_captions(caption_dir: Path) -> dict[str, Path]:
    caption_dir.mkdir(parents=True, exist_ok=True)
    definition = (
        "**Definitions.** Database raw record is the unprocessed acceleration record read from the source database. "
        "Database processed record is the processed acceleration record read from the source database. "
        "Our full-record reprocessing is this project's processing of the complete Database raw record using database-reported filters. "
        "Our NoiseStart-CodaEnd reprocessing is this project's processing after trimming the Database raw record between NoiseStart and CodaEnd. "
        "`trace_scope = auto` means the audit selects the explicit trace scope by comparing RMSE, correlation, lag and FAS residual diagnostics."
    )
    paths: dict[str, Path] = {}
    all_lines: list[str] = ["# Trace-scope captions", ""]
    for spec in FIGURES:
        path = _caption_path(caption_dir, spec["figure_id"])
        text = f"# {spec['title']}\n\n{definition}\n\n{spec['main_message']}\n"
        path.write_text(text, encoding="utf-8")
        paths[spec["figure_id"]] = path
        all_lines.extend([f"## {spec['figure_id']}", "", text, ""])
    (caption_dir / "all_trace_scope_captions.md").write_text("\n".join(all_lines), encoding="utf-8")
    return paths


def _caption_path(caption_dir: Path, figure_id: str) -> Path:
    number = figure_id.split("_")[1]
    return caption_dir / f"fig_{number}_caption.md"


def _make_dirs(root: Path) -> dict[str, Path]:
    paths = {name: root / name for name in ["png", "pdf", "svg", "captions", "data"]}
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def _marker(ax: plt.Axes, value: Any, label: str, color: str) -> None:
    number = _safe_float(value)
    if np.isfinite(number):
        ax.axvline(number, color=color, linestyle="--", linewidth=1.0, label=label)


def _normalize(values: np.ndarray) -> np.ndarray:
    finite = values[np.isfinite(values)]
    scale = float(np.max(np.abs(finite))) if finite.size else 1.0
    return values / scale if scale > 0 else values


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _fmt(value: float) -> str:
    return f"{value:.4g}" if np.isfinite(value) else "n/a"
