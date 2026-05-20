"""Debug plotting utilities for trace-scope audit figures."""

from __future__ import annotations

import math
from itertools import combinations
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.replication.curve_diagnostics import diagnose_curve_availability, diagnose_curve_overlap
from efecto_filtrado.replication.trace_scope_selection import build_trace_scope_decision_table, decision_from_context


DATABASE_RAW = "Database raw record"
DATABASE_PROCESSED = "Database processed record"
OUR_FULL = "Our full-record reprocessing"
OUR_TRIMMED = "Our NoiseStart-CodaEnd reprocessing"
RESIDUAL_FULL = "Residual: |Database processed record - our full-record reprocessing|"
RESIDUAL_TRIMMED = "Residual: |Database processed record - our NoiseStart-CodaEnd reprocessing|"

COLORS = {
    DATABASE_RAW: "#222222",
    DATABASE_PROCESSED: "#7f0000",
    OUR_FULL: "#f28e2b",
    OUR_TRIMMED: "#2166ac",
    RESIDUAL_FULL: "#f28e2b",
    RESIDUAL_TRIMMED: "#2166ac",
    "NoiseStart": "#666666",
    "CodaEnd": "#8c564b",
}

LINESTYLES = {
    DATABASE_RAW: "-",
    DATABASE_PROCESSED: "-",
    OUR_FULL: "-",
    OUR_TRIMMED: "--",
    RESIDUAL_FULL: "-",
    RESIDUAL_TRIMMED: "--",
}

DEBUG_COLUMNS = [
    "RecordID",
    "component",
    "panel_name",
    "curve_name",
    "expected_boolean",
    "available_boolean",
    "plotted_boolean",
    "n_points",
    "n_finite",
    "n_nan",
    "n_inf",
    "n_nonpositive_if_log",
    "min_value",
    "max_value",
    "not_plotted_reason",
    "overlaps_with",
    "overlap_boolean",
    "overlap_metric_relative_rms",
    "valid_for_log_axis",
    "masked_points_count",
    "notes",
]

OVERLAP_COLUMNS = [
    "RecordID",
    "component",
    "panel_name",
    "curve_a",
    "curve_b",
    "relative_rms_difference",
    "max_abs_difference",
    "correlation",
    "curves_nearly_identical_boolean",
    "interpretation",
]


def write_debugged_trace_scope_component_figure(
    context: dict[str, Any],
    figure_dir: str | Path,
    curve_diagnostics_dir: str | Path | None = None,
) -> tuple[list[Path], pd.DataFrame]:
    """Write one trace-scope debug v2 figure and return its curve summary."""
    if not context or "raw_time" not in context:
        return [], pd.DataFrame(columns=DEBUG_COLUMNS)

    out = Path(figure_dir)
    out.mkdir(parents=True, exist_ok=True)
    diagnostics_out = Path(curve_diagnostics_dir) if curve_diagnostics_dir is not None else None
    if diagnostics_out is not None:
        diagnostics_out.mkdir(parents=True, exist_ok=True)

    record_id = str(context["RecordID"])
    component = str(context["component"])
    fig, axes = plt.subplots(3, 2, figsize=(14, 10.6))
    axes = axes.ravel()

    debug_frames: list[pd.DataFrame] = []
    availability_frames: list[pd.DataFrame] = []
    overlap_frames: list[pd.DataFrame] = []
    for ax, spec in zip(axes, _panel_specs(context), strict=True):
        debug_df, availability_df, overlap_df = _plot_debug_panel(ax, context, spec)
        debug_frames.append(debug_df)
        availability_frames.append(availability_df)
        overlap_frames.append(overlap_df)

    decision = decision_from_context(context)
    subtitle = (
        f"Selected trace scope: {decision['selected_trace_scope']} | "
        f"decision: {decision['decision_label']} | confidence: {decision['confidence']}"
    )
    fig.suptitle(f"Trace-scope audit debug: {record_id} {component}\n{subtitle}", y=0.997, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.965))

    png = out / f"{record_id}_{component}_trace_scope_debug_v2.png"
    pdf = out / f"{record_id}_{component}_trace_scope_debug_v2.pdf"
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)

    debug_summary = _concat_or_empty(debug_frames, DEBUG_COLUMNS)
    overlap = pd.concat([frame for frame in overlap_frames if not frame.empty], ignore_index=True) if overlap_frames else _empty_overlap_frame()
    debug_summary.attrs["overlap_summary"] = _finalize_overlap_summary(overlap)

    if diagnostics_out is not None:
        availability = pd.concat(availability_frames, ignore_index=True) if availability_frames else pd.DataFrame()
        availability.to_csv(diagnostics_out / f"{record_id}_{component}_curve_diagnostics.csv", index=False)
        _finalize_overlap_summary(overlap).to_csv(diagnostics_out / f"{record_id}_{component}_curve_overlap.csv", index=False)
    return [png, pdf], debug_summary


def write_plot_debug_outputs(
    output_dir: str | Path,
    summary_df: pd.DataFrame,
    *,
    overlap_df: pd.DataFrame | None = None,
    trace_scope_summary_df: pd.DataFrame | None = None,
    metrics_df: pd.DataFrame | None = None,
) -> tuple[Path, Path]:
    """Write aggregate debug CSVs and Markdown report."""
    output = Path(output_dir)
    plot_debug_dir = output / "plot_debug"
    plot_debug_dir.mkdir(parents=True, exist_ok=True)

    summary = _finalize_debug_summary(summary_df.copy() if not summary_df.empty else pd.DataFrame(columns=DEBUG_COLUMNS))
    summary_path = plot_debug_dir / "trace_scope_plot_debug_summary.csv"
    summary.to_csv(summary_path, index=False)

    overlap_summary = _finalize_overlap_summary(overlap_df if overlap_df is not None else pd.DataFrame())
    overlap_path = plot_debug_dir / "trace_scope_curve_overlap_summary.csv"
    overlap_summary.to_csv(overlap_path, index=False)

    report_path = plot_debug_dir / "trace_scope_plot_debug_report.md"
    report_path.write_text(
        _build_plot_debug_report(
            summary,
            overlap_summary,
            trace_scope_summary_df=trace_scope_summary_df,
            metrics_df=metrics_df,
        ),
        encoding="utf-8",
    )
    return summary_path, report_path


def _panel_specs(context: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        _raw_full_panel(context),
        _raw_trimmed_panel(context),
        _acceleration_panel(context, "full_record"),
        _acceleration_panel(context, "noise_to_coda_trimmed"),
        _fas_comparison_panel(context),
        _fas_residual_panel(context),
    ]


def _raw_full_panel(context: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": "raw_full",
        "title": "Database raw record: full trace",
        "xlabel": "Time (s)",
        "ylabel": "acc",
        "log_y": False,
        "curves": {DATABASE_RAW: np.asarray(context["raw_acc"], dtype=float)},
        "x_arrays": {DATABASE_RAW: np.asarray(context["raw_time"], dtype=float)},
        "expected": [DATABASE_RAW],
        "markers": True,
        "notes": {},
    }


def _raw_trimmed_panel(context: dict[str, Any]) -> dict[str, Any]:
    try:
        time, acc = _trim_noise_to_coda(context)
        curves: dict[str, Any] = {DATABASE_RAW: acc}
        x_arrays: dict[str, Any] = {DATABASE_RAW: time}
        notes: dict[str, str] = {}
    except Exception:  # noqa: BLE001 - invalid windows are expected in this audit.
        curves = {DATABASE_RAW: None}
        x_arrays = {DATABASE_RAW: None}
        notes = {DATABASE_RAW: "NoiseStart-CodaEnd trim unavailable: invalid or non-positive window duration."}
    return {
        "name": "raw_noise_to_coda_trim",
        "title": "Database raw record: NoiseStart-CodaEnd trim",
        "xlabel": "Relative time (s)",
        "ylabel": "acc",
        "log_y": False,
        "curves": curves,
        "x_arrays": x_arrays,
        "expected": [DATABASE_RAW],
        "markers": False,
        "notes": notes,
    }


def _acceleration_panel(context: dict[str, Any], scope: str) -> dict[str, Any]:
    candidate = context.get("reprocessed", {}).get(scope)
    label = OUR_FULL if scope == "full_record" else OUR_TRIMMED
    curves: dict[str, Any] = {DATABASE_PROCESSED: context["processed_acc"], label: None}
    x_arrays: dict[str, Any] = {DATABASE_PROCESSED: context["processed_time"], label: None}
    notes: dict[str, str] = {}
    if candidate is not None:
        curves[label] = candidate.get("acc", [])
        x_arrays[label] = candidate.get("time", [])
    else:
        notes[label] = _scope_unavailable_note(context, scope)
    scope_title = "full-record reprocessing" if scope == "full_record" else "NoiseStart-CodaEnd reprocessing"
    return {
        "name": f"acceleration_comparison_{scope}",
        "title": f"Acceleration comparison: {scope_title}",
        "xlabel": "Time (s)",
        "ylabel": "acc",
        "log_y": False,
        "curves": curves,
        "x_arrays": x_arrays,
        "expected": [DATABASE_PROCESSED, label],
        "markers": False,
        "notes": notes,
        "metrics_scope": scope,
    }


def _fas_comparison_panel(context: dict[str, Any]) -> dict[str, Any]:
    curves: dict[str, Any] = {DATABASE_PROCESSED: None, OUR_FULL: None, OUR_TRIMMED: None}
    x_arrays: dict[str, Any] = {DATABASE_PROCESSED: None, OUR_FULL: None, OUR_TRIMMED: None}
    notes: dict[str, str] = {}
    _set_fas_curve(curves, x_arrays, notes, DATABASE_PROCESSED, context["processed_time"], context["processed_acc"])
    for scope, label in [("full_record", OUR_FULL), ("noise_to_coda_trimmed", OUR_TRIMMED)]:
        candidate = context.get("reprocessed", {}).get(scope)
        if candidate is None:
            notes[label] = _scope_unavailable_note(context, scope)
            continue
        _set_fas_curve(curves, x_arrays, notes, label, candidate.get("time", []), candidate.get("acc", []))
    return {
        "name": "fas_comparison",
        "title": "FAS comparison",
        "xlabel": "Frequency (Hz)",
        "ylabel": "FAS",
        "log_y": True,
        "curves": curves,
        "x_arrays": x_arrays,
        "expected": [DATABASE_PROCESSED, OUR_FULL, OUR_TRIMMED],
        "markers": False,
        "notes": notes,
        "preferred_overlap_pairs": [(OUR_FULL, OUR_TRIMMED)],
    }


def _fas_residual_panel(context: dict[str, Any]) -> dict[str, Any]:
    curves: dict[str, Any] = {RESIDUAL_FULL: None, RESIDUAL_TRIMMED: None}
    x_arrays: dict[str, Any] = {RESIDUAL_FULL: None, RESIDUAL_TRIMMED: None}
    notes: dict[str, str] = {}
    for scope, label in [("full_record", RESIDUAL_FULL), ("noise_to_coda_trimmed", RESIDUAL_TRIMMED)]:
        candidate = context.get("reprocessed", {}).get(scope)
        if candidate is None:
            notes[label] = _scope_unavailable_note(context, scope)
            continue
        try:
            freq, residual = _fas_residual(candidate.get("time", []), candidate.get("acc", []), context["processed_time"], context["processed_acc"])
        except Exception as exc:  # noqa: BLE001
            notes[label] = f"FAS residual unavailable: {_friendly_failure_reason(exc)}."
            continue
        curves[label] = residual
        x_arrays[label] = freq
    return {
        "name": "fas_residual",
        "title": "FAS residual",
        "xlabel": "Frequency (Hz)",
        "ylabel": "Residual FAS",
        "log_y": True,
        "curves": curves,
        "x_arrays": x_arrays,
        "expected": [RESIDUAL_FULL, RESIDUAL_TRIMMED],
        "markers": False,
        "notes": notes,
        "preferred_overlap_pairs": [(RESIDUAL_FULL, RESIDUAL_TRIMMED)],
        "show_residual_status": True,
    }


def _plot_debug_panel(ax: plt.Axes, context: dict[str, Any], spec: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    record_id = str(context["RecordID"])
    component = str(context["component"])
    panel_name = str(spec["name"])
    log_y = bool(spec["log_y"])
    curves = dict(spec["curves"])
    x_arrays = dict(spec["x_arrays"])
    notes_by_curve = dict(spec.get("notes", {}))

    availability = diagnose_curve_availability(curves, x_arrays=x_arrays, log_y=log_y)
    availability.insert(0, "panel_name", panel_name)
    availability.insert(0, "component", component)
    availability.insert(0, "RecordID", record_id)
    availability = _override_not_plotted_reasons(availability, notes_by_curve)

    overlap = _with_record_component(_diagnose_panel_overlaps(panel_name, curves, x_arrays), record_id, component)
    overlaps_by_curve = _overlaps_by_curve(overlap)
    overlap_metric_by_curve = _overlap_metric_by_curve(overlap)
    panel_notes = _overlap_notes(overlap, spec.get("preferred_overlap_pairs", []))

    debug_rows: list[dict[str, Any]] = []
    for _, row in availability.iterrows():
        curve_name = str(row["curve_name"])
        x = _as_array_or_empty(x_arrays.get(curve_name))
        y = _as_array_or_empty(curves.get(curve_name))
        mask = _plot_mask(x, y, log_y)
        plotted = bool(mask.any() and bool(row["plotted_boolean"]))
        if plotted:
            _plot_curve(ax, x[mask], y[mask], curve_name, log_y=log_y, overlap=bool(overlaps_by_curve.get(curve_name)))
        curve_notes = _curve_notes(row, log_y, notes_by_curve.get(curve_name, ""))
        panel_notes.extend(curve_notes)
        not_plotted_reason = "" if plotted else _nonempty_reason(row["not_plotted_reason"], notes_by_curve.get(curve_name, ""))
        debug_rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "panel_name": panel_name,
                "curve_name": curve_name,
                "expected_boolean": curve_name in spec["expected"],
                "available_boolean": bool(row["exists"]),
                "plotted_boolean": plotted,
                "n_points": int(row["n_points"]),
                "n_finite": int(row["n_finite"]),
                "n_nan": int(row["n_nan"]),
                "n_inf": int(row["n_inf"]),
                "n_nonpositive_if_log": int(row["n_zero"] + row["n_negative"]) if log_y else 0,
                "min_value": row["min_value"],
                "max_value": row["max_value"],
                "not_plotted_reason": not_plotted_reason,
                "overlaps_with": "; ".join(overlaps_by_curve.get(curve_name, [])),
                "overlap_boolean": bool(overlaps_by_curve.get(curve_name)),
                "overlap_metric_relative_rms": overlap_metric_by_curve.get(curve_name, math.nan),
                "valid_for_log_axis": bool(row["valid_for_log_plot"]),
                "masked_points_count": _masked_points_count(y, log_y),
                "notes": " ".join(curve_notes),
            }
        )

    debug_df = pd.DataFrame(debug_rows, columns=DEBUG_COLUMNS)
    _decorate_panel(ax, context, spec, _unique_notes(panel_notes), debug_df)
    return debug_df, availability, overlap


def _plot_curve(ax: plt.Axes, x: np.ndarray, y: np.ndarray, label: str, *, log_y: bool, overlap: bool) -> None:
    color = COLORS.get(label, "#333333")
    linestyle = LINESTYLES.get(label, "-")
    alpha = 0.95 if overlap else 0.82
    linewidth = 1.15 if overlap else 0.9
    zorder = _zorder(label) + (2 if overlap else 0)
    plot_label = _display_label(label)
    if log_y:
        ax.loglog(x, y, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, label=plot_label, zorder=zorder)
    else:
        ax.plot(x, y, color=color, linestyle=linestyle, linewidth=linewidth, alpha=alpha, label=plot_label, zorder=zorder)


def _decorate_panel(ax: plt.Axes, context: dict[str, Any], spec: dict[str, Any], panel_notes: list[str], debug_rows: pd.DataFrame) -> None:
    if spec.get("markers"):
        _marker(ax, context.get("summary", {}).get("NoiseStart"), "NoiseStart", COLORS["NoiseStart"])
        _marker(ax, context.get("summary", {}).get("CodaEnd"), "CodaEnd", COLORS["CodaEnd"])
    ax.set_title(str(spec["title"]))
    ax.set_xlabel(str(spec["xlabel"]))
    ax.set_ylabel(str(spec["ylabel"]))
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)

    notes = list(panel_notes)
    if spec.get("show_residual_status"):
        residual_note = _fas_residual_status_note(debug_rows)
        if residual_note:
            notes.insert(0, residual_note)
    if notes:
        ax.text(
            0.02,
            0.98,
            "\n".join(_unique_notes(notes)[:3]),
            ha="left",
            va="top",
            fontsize=7,
            transform=ax.transAxes,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#bbbbbb", "linewidth": 0.5},
        )
    metrics_note = _metrics_note(context, spec.get("metrics_scope"))
    if metrics_note:
        ax.text(
            0.98,
            0.98,
            metrics_note,
            ha="right",
            va="top",
            fontsize=7,
            transform=ax.transAxes,
            bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#bbbbbb", "linewidth": 0.5},
        )


def _set_fas_curve(curves: dict[str, Any], x_arrays: dict[str, Any], notes: dict[str, str], label: str, time: Any, acc: Any) -> None:
    try:
        freq, fas = compute_fas(np.asarray(time, dtype=float), np.asarray(acc, dtype=float))
    except Exception as exc:  # noqa: BLE001
        notes[label] = f"FAS unavailable: {_friendly_failure_reason(exc)}."
        return
    curves[label] = fas
    x_arrays[label] = freq


def _fas_residual(time_candidate: Any, candidate: Any, time_reference: Any, reference: Any) -> tuple[np.ndarray, np.ndarray]:
    common_t, common_candidate, common_reference = _common_arrays(time_candidate, candidate, time_reference, reference)
    if common_t.size < 2:
        raise ValueError("no common finite time samples")
    freq, fas_candidate = compute_fas(common_t, common_candidate)
    _, fas_reference = compute_fas(common_t, common_reference)
    return freq, np.abs(fas_reference - fas_candidate)


def _diagnose_panel_overlaps(panel_name: str, curves: dict[str, Any], x_arrays: dict[str, Any]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for curve_a, curve_b in combinations(curves, 2):
        ya, yb = _common_values_for_overlap(x_arrays.get(curve_a), curves.get(curve_a), x_arrays.get(curve_b), curves.get(curve_b))
        result = diagnose_curve_overlap(ya, yb)
        rows.append({"panel_name": panel_name, "curve_a": curve_a, "curve_b": curve_b, **result})
    return pd.DataFrame(rows)


def _common_values_for_overlap(xa: Any, ya: Any, xb: Any, yb: Any) -> tuple[np.ndarray, np.ndarray]:
    x1 = _as_array_or_empty(xa)
    y1 = _as_array_or_empty(ya)
    x2 = _as_array_or_empty(xb)
    y2 = _as_array_or_empty(yb)
    if x1.size < 2 or x2.size < 2 or y1.size < 2 or y2.size < 2 or x1.size != y1.size or x2.size != y2.size:
        return np.array([]), np.array([])
    finite1 = np.isfinite(x1) & np.isfinite(y1)
    finite2 = np.isfinite(x2) & np.isfinite(y2)
    if finite1.sum() < 2 or finite2.sum() < 2:
        return np.array([]), np.array([])
    x1, y1 = x1[finite1], y1[finite1]
    x2, y2 = x2[finite2], y2[finite2]
    order1 = np.argsort(x1)
    order2 = np.argsort(x2)
    x1, y1 = x1[order1], y1[order1]
    x2, y2 = x2[order2], y2[order2]
    start = max(float(np.min(x1)), float(np.min(x2)))
    end = min(float(np.max(x1)), float(np.max(x2)))
    if end <= start:
        return np.array([]), np.array([])
    target = x1[(x1 >= start) & (x1 <= end)]
    if target.size < 2:
        target = x2[(x2 >= start) & (x2 <= end)]
    if target.size < 2:
        return np.array([]), np.array([])
    return np.interp(target, x1, y1), np.interp(target, x2, y2)


def _overlaps_by_curve(overlap: pd.DataFrame) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    if overlap.empty:
        return out
    flagged = overlap[overlap["curves_nearly_identical_boolean"].astype(bool)]
    for _, row in flagged.iterrows():
        a = str(row["curve_a"])
        b = str(row["curve_b"])
        out.setdefault(a, []).append(b)
        out.setdefault(b, []).append(a)
    return out


def _overlap_metric_by_curve(overlap: pd.DataFrame) -> dict[str, float]:
    out: dict[str, float] = {}
    if overlap.empty or "relative_rms_difference" not in overlap:
        return out
    flagged = overlap[overlap["curves_nearly_identical_boolean"].astype(bool)]
    for _, row in flagged.iterrows():
        value = _safe_float(row.get("relative_rms_difference"))
        for curve in [str(row["curve_a"]), str(row["curve_b"])]:
            current = out.get(curve, math.nan)
            if not np.isfinite(current) or (np.isfinite(value) and value < current):
                out[curve] = value
    return out


def _overlap_notes(overlap: pd.DataFrame, preferred_pairs: list[tuple[str, str]]) -> list[str]:
    if overlap.empty:
        return []
    flagged = overlap[overlap["curves_nearly_identical_boolean"].astype(bool)]
    notes: list[str] = []
    for curve_a, curve_b in preferred_pairs:
        pair = flagged[
            ((flagged["curve_a"] == curve_a) & (flagged["curve_b"] == curve_b))
            | ((flagged["curve_a"] == curve_b) & (flagged["curve_b"] == curve_a))
        ]
        if not pair.empty and {curve_a, curve_b} == {OUR_FULL, OUR_TRIMMED}:
            notes.append("Full and trimmed FAS nearly overlap.")
        elif not pair.empty and {curve_a, curve_b} == {RESIDUAL_FULL, RESIDUAL_TRIMMED}:
            notes.append("Curves nearly overlap.")
    if notes:
        return notes
    for _, row in flagged.head(2).iterrows():
        notes.append(f"{_display_label(str(row['curve_a']))} and {_display_label(str(row['curve_b']))} nearly overlap.")
    return notes


def _curve_notes(row: pd.Series, log_y: bool, base_note: str) -> list[str]:
    notes: list[str] = []
    if base_note:
        notes.append(base_note)
    if log_y and bool(row["plotted_boolean"]) and int(row["n_zero"] + row["n_negative"]) > 0:
        notes.append("Non-positive values masked for log-scale plot.")
    if int(row["n_nan"]) > 0 or int(row["n_inf"]) > 0:
        notes.append("NaN/inf values masked before plotting.")
    return notes


def _override_not_plotted_reasons(availability: pd.DataFrame, notes_by_curve: dict[str, str]) -> pd.DataFrame:
    out = availability.copy()
    for idx, row in out.iterrows():
        curve_name = str(row["curve_name"])
        note = notes_by_curve.get(curve_name, "")
        if not bool(row["plotted_boolean"]) and note:
            out.loc[idx, "not_plotted_reason"] = _reason_from_note(note)
    return out


def _nonempty_reason(reason: Any, note: str) -> str:
    text = "" if reason is None else str(reason)
    if text:
        return text
    if note:
        return _reason_from_note(note)
    return "not_plotted"


def _reason_from_note(note: str) -> str:
    lower = note.lower()
    if "invalid" in lower or "positive duration" in lower or "fewer than two samples" in lower:
        return "invalid_windows"
    if "fas residual" in lower:
        return "fas_residual_unavailable"
    if "fas unavailable" in lower:
        return "fas_unavailable"
    if "no common" in lower:
        return "no_common_time_samples"
    return "unavailable"


def _scope_unavailable_note(context: dict[str, Any], scope: str) -> str:
    reason = _scope_failure_reason(context, scope)
    if scope == "noise_to_coda_trimmed":
        if reason == "invalid_windows":
            return "NoiseStart-CodaEnd reprocessing unavailable: invalid windows."
        return f"NoiseStart-CodaEnd reprocessing unavailable: {reason}."
    return f"Full-record reprocessing unavailable: {reason}."


def _scope_failure_reason(context: dict[str, Any], scope: str) -> str:
    metrics = context.get("metrics")
    if isinstance(metrics, pd.DataFrame) and not metrics.empty and "trace_scope" in metrics:
        match = metrics[metrics["trace_scope"].astype(str) == scope]
        if not match.empty:
            note = str(match.iloc[0].get("notes", "")).strip()
            status = str(match.iloc[0].get("status", "")).strip()
            lower = note.lower()
            if "positive duration" in lower or "fewer than two samples" in lower or "noisestart" in lower:
                return "invalid_windows"
            if note:
                return note
            if status and status.upper() != "OK":
                return status
    if scope == "noise_to_coda_trimmed" and not bool(context.get("summary", {}).get("trace_window_valid", True)):
        return "invalid_windows"
    return "missing_curve"


def _trim_noise_to_coda(context: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    time = np.asarray(context["raw_time"], dtype=float)
    acc = np.asarray(context["raw_acc"], dtype=float)
    start = _safe_float(context.get("summary", {}).get("NoiseStart"))
    end = _safe_float(context.get("summary", {}).get("CodaEnd"))
    if not (np.isfinite(start) and np.isfinite(end)) or end <= start:
        raise ValueError("invalid windows")
    mask = (time >= start) & (time <= end)
    if mask.sum() < 2:
        raise ValueError("invalid windows")
    trimmed_time = time[mask].copy()
    return trimmed_time - trimmed_time[0], acc[mask].copy()


def _common_arrays(time_candidate: Any, candidate: Any, time_reference: Any, reference: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    common_candidate = cand_y[mask]
    common_reference = np.interp(common_t, ref_t, ref_y)
    finite = np.isfinite(common_t) & np.isfinite(common_candidate) & np.isfinite(common_reference)
    return common_t[finite], common_candidate[finite], common_reference[finite]


def _plot_mask(x: np.ndarray, y: np.ndarray, log_y: bool) -> np.ndarray:
    if x.size == 0 or y.size == 0 or x.size != y.size:
        return np.array([], dtype=bool)
    mask = np.isfinite(x) & np.isfinite(y)
    if log_y:
        mask &= (x > 0.0) & (y > 0.0)
    return mask


def _masked_points_count(y: np.ndarray, log_y: bool) -> int:
    if y.size == 0:
        return 0
    if log_y:
        return int((~np.isfinite(y) | (y <= 0.0)).sum())
    return int((~np.isfinite(y)).sum())


def _marker(ax: plt.Axes, value: Any, label: str, color: str) -> None:
    number = _safe_float(value)
    if np.isfinite(number):
        ax.axvline(number, color=color, linestyle="--", linewidth=1.0, label=label)


def _legend(ax: plt.Axes) -> None:
    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="best", fontsize=6.5, frameon=False)


def _fas_residual_status_note(debug_rows: pd.DataFrame) -> str:
    full = _row_for(debug_rows, RESIDUAL_FULL)
    trimmed = _row_for(debug_rows, RESIDUAL_TRIMMED)
    full_plotted = bool(full is not None and full.get("plotted_boolean", False))
    trimmed_plotted = bool(trimmed is not None and trimmed.get("plotted_boolean", False))
    if full_plotted and trimmed_plotted and (
        bool(full is not None and full.get("overlap_boolean", False))
        or bool(trimmed is not None and trimmed.get("overlap_boolean", False))
    ):
        return "Curves nearly overlap"
    if full_plotted and trimmed_plotted:
        return "Both residual curves plotted"
    if not trimmed_plotted:
        reason = str(trimmed.get("not_plotted_reason", "")) if trimmed is not None else "missing_curve"
        if reason == "invalid_windows":
            return "Trimmed residual unavailable: invalid windows"
        return f"Trimmed residual unavailable: {reason}"
    if not full_plotted:
        reason = str(full.get("not_plotted_reason", "")) if full is not None else "missing_curve"
        return f"Full-record residual unavailable: {reason}"
    return ""


def _row_for(df: pd.DataFrame, curve_name: str) -> pd.Series | None:
    match = df[df["curve_name"].astype(str) == curve_name]
    return match.iloc[0] if not match.empty else None


def _metrics_note(context: dict[str, Any], scope: Any) -> str:
    if not scope:
        return ""
    metrics = context.get("metrics")
    if not isinstance(metrics, pd.DataFrame) or metrics.empty or "trace_scope" not in metrics:
        return ""
    match = metrics[metrics["trace_scope"].astype(str) == str(scope)]
    if match.empty:
        return ""
    row = match.iloc[0]
    return "\n".join(
        [
            f"RMSE = {_format_metric(_safe_float(row.get('rmse_acc')))}",
            f"corr = {_format_metric(_safe_float(row.get('correlation_acc')))}",
            f"lag = {_format_metric(_safe_float(row.get('best_lag_samples')))} samples",
        ]
    )


def _build_plot_debug_report(
    summary: pd.DataFrame,
    overlap_summary: pd.DataFrame,
    *,
    trace_scope_summary_df: pd.DataFrame | None = None,
    metrics_df: pd.DataFrame | None = None,
) -> str:
    total = int(summary["expected_boolean"].astype(bool).sum()) if "expected_boolean" in summary else 0
    plotted = int(summary["plotted_boolean"].astype(bool).sum()) if "plotted_boolean" in summary else 0
    missing = total - plotted
    reasons = _value_counts_markdown(summary, "not_plotted_reason", nonempty_only=True)
    overlaps = summary[summary.get("overlap_boolean", pd.Series(dtype=bool)).astype(bool)] if not summary.empty else pd.DataFrame()
    full_trim_overlap = (
        overlap_summary[
            overlap_summary.get("interpretation", pd.Series(dtype=str)).astype(str).str.contains("full_record_and_noise_to_coda", regex=False)
            & overlap_summary.get("curves_nearly_identical_boolean", pd.Series(dtype=bool)).astype(bool)
        ]
        if not overlap_summary.empty
        else pd.DataFrame()
    )
    trimmed_unavailable = (
        summary[summary.get("notes", pd.Series(dtype=str)).astype(str).str.contains("NoiseStart-CodaEnd reprocessing unavailable", regex=False)]
        if not summary.empty
        else pd.DataFrame()
    )
    log_masked = (
        summary[pd.to_numeric(summary.get("masked_points_count", pd.Series(dtype=float)), errors="coerce").fillna(0) > 0]
        if not summary.empty
        else pd.DataFrame()
    )
    decision_summary = build_trace_scope_decision_table(
        trace_scope_summary_df if trace_scope_summary_df is not None else pd.DataFrame(),
        metrics_df,
        overlap_summary,
        summary,
    )
    manual_review = _decision_subset(decision_summary, "diagnostic_status", "NEEDS_MANUAL_REVIEW")
    strong_full = _decision_subset(decision_summary, "decision_label", "STRONG_FULL_RECORD")
    strong_trim = _decision_subset(decision_summary, "decision_label", "STRONG_NOISE_TO_CODA_TRIMMED")
    mixed = decision_summary[
        decision_summary.get("decision_label", pd.Series(dtype=str)).astype(str).str.startswith("MIXED_EVIDENCE", na=False)
    ] if not decision_summary.empty else pd.DataFrame()

    lines = [
        "# Trace-scope plot debug report",
        "",
        "## 1. Expected curves plotted",
        "",
        f"- Expected curve rows: `{total}`.",
        f"- Plotted curve rows: `{plotted}`.",
        "",
        "## 2. Expected curves not plotted",
        "",
        f"- Not plotted curve rows: `{missing}`.",
        "",
        "## 3. Not-plotted reasons",
        "",
        reasons,
        "",
        "## 4. Full-record vs NoiseStart-CodaEnd overlap",
        "",
        _case_list(full_trim_overlap, ["RecordID", "component", "panel_name", "curve_a", "curve_b", "relative_rms_difference", "interpretation"], "No full-record vs NoiseStart-CodaEnd overlap was flagged."),
        "",
        "## Other nearly overlapping curves",
        "",
        _case_list(overlaps, ["RecordID", "component", "panel_name", "curve_name", "overlaps_with"], "No nearly overlapping plotted curves were flagged."),
        "",
        "## 5. NoiseStart-CodaEnd unavailable cases",
        "",
        _case_list(trimmed_unavailable, ["RecordID", "component", "panel_name", "curve_name", "notes"], "No NoiseStart-CodaEnd unavailable cases were flagged."),
        "",
        "## 6. Log-scale masking",
        "",
        _case_list(log_masked, ["RecordID", "component", "panel_name", "curve_name", "masked_points_count", "notes"], "No log-scale masking was flagged."),
        "",
        "## 7. Cases requiring manual review",
        "",
        _case_list(manual_review, ["RecordID", "component", "selected_trace_scope", "decision_label", "confidence", "diagnostic_status"], "No plot-debug case requires manual review."),
        "",
        "## 8. Strong full-record decisions",
        "",
        _case_list(strong_full, ["RecordID", "component", "selected_trace_scope", "decision_label", "confidence"], "No strong full-record decisions were flagged."),
        "",
        "## 9. Strong NoiseStart-CodaEnd decisions",
        "",
        _case_list(strong_trim, ["RecordID", "component", "selected_trace_scope", "decision_label", "confidence"], "No strong NoiseStart-CodaEnd decisions were flagged."),
        "",
        "## 10. Mixed-evidence decisions",
        "",
        _case_list(mixed, ["RecordID", "component", "selected_trace_scope", "decision_label", "confidence"], "No mixed-evidence decisions were flagged."),
        "",
        "## Record-component diagnostic summary",
        "",
        _case_list(
            decision_summary,
            ["RecordID", "component", "selected_trace_scope", "decision_label", "confidence", "full_vs_trimmed_overlap", "curves_missing", "diagnostic_status"],
            "No record-component decision summary is available.",
        ),
    ]
    return "\n".join(lines)


def _decision_subset(df: pd.DataFrame, column: str, value: str) -> pd.DataFrame:
    if df.empty or column not in df:
        return pd.DataFrame()
    return df[df[column].astype(str) == value]


def _value_counts_markdown(df: pd.DataFrame, column: str, *, nonempty_only: bool = False) -> str:
    if df.empty or column not in df:
        return "_No data._"
    values = df[column].fillna("").astype(str)
    if nonempty_only:
        values = values[values != ""]
    if values.empty:
        return "_No not-plotted reasons._"
    counts = values.value_counts().rename_axis(column).reset_index(name="count")
    return _df_to_markdown(counts)


def _finalize_debug_summary(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    for column in DEBUG_COLUMNS:
        if column not in out:
            out[column] = pd.Series(dtype=object)
    missing_reason = ~out["plotted_boolean"].astype(bool) & out["not_plotted_reason"].fillna("").astype(str).eq("")
    out.loc[missing_reason, "not_plotted_reason"] = "not_plotted"
    return out[DEBUG_COLUMNS]


def _finalize_overlap_summary(overlap_df: pd.DataFrame) -> pd.DataFrame:
    if overlap_df.empty:
        return pd.DataFrame(columns=OVERLAP_COLUMNS)
    out = overlap_df.copy()
    for column in ["relative_rms_difference", "max_abs_difference", "correlation"]:
        if column not in out:
            out[column] = np.nan
    if "curves_nearly_identical_boolean" not in out:
        out["curves_nearly_identical_boolean"] = False
    out["interpretation"] = out.apply(_overlap_interpretation, axis=1)
    return out.reindex(columns=OVERLAP_COLUMNS)


def _overlap_interpretation(row: pd.Series) -> str:
    if not bool(row.get("curves_nearly_identical_boolean", False)):
        return "curves_distinct_or_insufficient_overlap"
    names = {str(row.get("curve_a", "")), str(row.get("curve_b", ""))}
    if names == {OUR_FULL, OUR_TRIMMED}:
        return "full_record_and_noise_to_coda_fas_nearly_identical"
    if names == {RESIDUAL_FULL, RESIDUAL_TRIMMED}:
        return "full_record_and_noise_to_coda_residuals_nearly_identical"
    return "curves_nearly_identical"


def _case_list(df: pd.DataFrame, columns: list[str], empty_message: str) -> str:
    if df.empty:
        return empty_message
    existing = [col for col in columns if col in df]
    return _df_to_markdown(df[existing].drop_duplicates().head(30))


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No data._"
    display = df.copy()
    for column in display.columns:
        display[column] = display[column].map(_format_cell)
    lines = ["| " + " | ".join(map(str, display.columns)) + " |"]
    lines.append("| " + " | ".join(["---"] * len(display.columns)) + " |")
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in display.columns) + " |")
    return "\n".join(lines)


def _with_record_component(overlap: pd.DataFrame, record_id: str, component: str) -> pd.DataFrame:
    if overlap.empty:
        return _empty_overlap_frame()
    out = overlap.copy()
    out.insert(0, "component", component)
    out.insert(0, "RecordID", record_id)
    return out


def _empty_overlap_frame() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "RecordID",
            "component",
            "panel_name",
            "curve_a",
            "curve_b",
            "max_abs_difference",
            "rms_difference",
            "relative_rms_difference",
            "correlation",
            "curves_nearly_identical_boolean",
            "overlap_reason",
        ]
    )


def _concat_or_empty(frames: list[pd.DataFrame], columns: list[str]) -> pd.DataFrame:
    valid = [frame for frame in frames if not frame.empty]
    if not valid:
        return pd.DataFrame(columns=columns)
    return pd.concat(valid, ignore_index=True).reindex(columns=columns)


def _as_array_or_empty(values: Any) -> np.ndarray:
    if values is None:
        return np.array([], dtype=float)
    try:
        return np.ravel(np.asarray(values, dtype=float))
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _format_metric(value: float) -> str:
    return f"{value:.4g}" if np.isfinite(value) else "n/a"


def _format_cell(value: Any) -> str:
    number = _safe_float(value)
    if np.isfinite(number):
        return f"{number:.4g}"
    text = "" if value is None else str(value)
    return "" if text.lower() == "nan" else text.replace("|", "\\|")


def _display_label(label: str) -> str:
    if label == RESIDUAL_FULL:
        return "Full-record residual"
    if label == RESIDUAL_TRIMMED:
        return "NoiseStart-CodaEnd residual"
    return label


def _zorder(label: str) -> int:
    if label == DATABASE_RAW:
        return 1
    if label == DATABASE_PROCESSED:
        return 3
    if label in {OUR_TRIMMED, RESIDUAL_TRIMMED}:
        return 5
    return 4


def _unique_notes(notes: list[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for note in notes:
        text = str(note).strip()
        if text and text not in seen:
            out.append(text)
            seen.add(text)
    return out


def _friendly_failure_reason(exc: Exception) -> str:
    text = str(exc).strip()
    if not text:
        return "unavailable"
    if "positive duration" in text or "fewer than two samples" in text or "invalid windows" in text:
        return "invalid windows"
    return text
