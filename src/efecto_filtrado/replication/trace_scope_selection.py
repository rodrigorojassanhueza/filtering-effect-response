"""Trace-scope decision helpers for audit summaries and figures."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


DECISION_LABELS = [
    "STRONG_FULL_RECORD",
    "STRONG_NOISE_TO_CODA_TRIMMED",
    "MIXED_EVIDENCE_FULL_RECORD",
    "MIXED_EVIDENCE_NOISE_TO_CODA_TRIMMED",
    "INVALID_WINDOWS",
    "UNCERTAIN",
]

SELECTED_TRACE_SCOPES = ["full_record", "noise_to_coda_trimmed", "invalid_windows", "uncertain"]
CONFIDENCE_LEVELS = ["HIGH", "MEDIUM", "LOW"]


def attach_trace_scope_decisions(summary_df: pd.DataFrame, metrics_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Attach selected trace scope, decision label and confidence to an audit summary."""
    if summary_df.empty:
        return summary_df
    decisions = build_trace_scope_decision_table(summary_df, metrics_df)
    key = ["RecordID", "component"]
    out = summary_df.drop(columns=["selected_trace_scope", "decision_label", "confidence"], errors="ignore").copy()
    return out.merge(decisions[key + ["selected_trace_scope", "decision_label", "confidence"]], on=key, how="left")


def build_trace_scope_decision_table(
    summary_df: pd.DataFrame,
    metrics_df: pd.DataFrame | None = None,
    overlap_df: pd.DataFrame | None = None,
    plot_debug_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build one decision row per RecordID-component."""
    if summary_df.empty:
        return pd.DataFrame(
            columns=[
                "RecordID",
                "component",
                "selected_trace_scope",
                "decision_label",
                "confidence",
                "full_vs_trimmed_overlap",
                "curves_missing",
                "diagnostic_status",
            ]
        )
    metrics = metrics_df if metrics_df is not None else pd.DataFrame()
    overlaps = overlap_df if overlap_df is not None else pd.DataFrame()
    plot_debug = plot_debug_df if plot_debug_df is not None else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for _, summary_row in summary_df.iterrows():
        record_id = str(summary_row.get("RecordID", ""))
        component = str(summary_row.get("component", ""))
        subset = _component_metrics(metrics, record_id, component)
        decision = classify_trace_scope(summary_row, subset)
        full_trim_overlap = _full_trimmed_overlap(overlaps, record_id, component)
        curves_missing = _curves_missing(plot_debug, record_id, component)
        diagnostic_status = _diagnostic_status(decision, plot_debug, full_trim_overlap, curves_missing, record_id, component)
        rows.append(
            {
                "RecordID": record_id,
                "component": component,
                **decision,
                "full_vs_trimmed_overlap": bool(full_trim_overlap),
                "curves_missing": int(curves_missing),
                "diagnostic_status": diagnostic_status,
            }
        )
    return pd.DataFrame(rows)


def classify_trace_scope(summary_row: pd.Series | dict[str, Any], metrics_df: pd.DataFrame | None = None) -> dict[str, str]:
    """Classify the recommended trace scope for one RecordID-component."""
    metrics = metrics_df if metrics_df is not None else pd.DataFrame()
    recommendation = str(_get(summary_row, "trace_scope_recommendation", ""))
    best = str(_get(summary_row, "best_trace_scope_by_rmse", "UNAVAILABLE"))
    trace_window_valid = _as_bool(_get(summary_row, "trace_window_valid", False))
    matches_full = _as_bool(_get(summary_row, "processed_matches_full_raw_length", False))
    matches_trim = _as_bool(_get(summary_row, "processed_matches_noise_to_coda_length", False))

    if not trace_window_valid or "INVALID_WINDOWS" in recommendation:
        return {"selected_trace_scope": "invalid_windows", "decision_label": "INVALID_WINDOWS", "confidence": "HIGH"}

    if best not in {"full_record", "noise_to_coda_trimmed"}:
        return {"selected_trace_scope": "uncertain", "decision_label": "UNCERTAIN", "confidence": "LOW"}

    full = _metric_row(metrics, "full_record")
    trimmed = _metric_row(metrics, "noise_to_coda_trimmed")
    full_ok = str(full.get("status", "")).upper() == "OK" if full else False
    trim_ok = str(trimmed.get("status", "")).upper() == "OK" if trimmed else False
    equivalent = _modes_equivalent(full, trimmed)

    if best == "noise_to_coda_trimmed":
        if matches_trim and trim_ok:
            return {
                "selected_trace_scope": "noise_to_coda_trimmed",
                "decision_label": "STRONG_NOISE_TO_CODA_TRIMMED",
                "confidence": "HIGH",
            }
        return {
            "selected_trace_scope": "noise_to_coda_trimmed",
            "decision_label": "MIXED_EVIDENCE_NOISE_TO_CODA_TRIMMED",
            "confidence": "MEDIUM" if trim_ok else "LOW",
        }

    if best == "full_record":
        if matches_full and full_ok:
            return {"selected_trace_scope": "full_record", "decision_label": "STRONG_FULL_RECORD", "confidence": "HIGH"}
        return {
            "selected_trace_scope": "full_record",
            "decision_label": "MIXED_EVIDENCE_FULL_RECORD",
            "confidence": "MEDIUM" if equivalent or full_ok else "LOW",
        }

    return {"selected_trace_scope": "uncertain", "decision_label": "UNCERTAIN", "confidence": "LOW"}


def decision_from_context(context: dict[str, Any]) -> dict[str, str]:
    """Classify one plotting context."""
    return classify_trace_scope(context.get("summary", {}), context.get("metrics", pd.DataFrame()))


def _component_metrics(metrics_df: pd.DataFrame, record_id: str, component: str) -> pd.DataFrame:
    if metrics_df.empty or "RecordID" not in metrics_df or "component" not in metrics_df:
        return pd.DataFrame()
    return metrics_df[
        (metrics_df["RecordID"].astype(str) == str(record_id))
        & (metrics_df["component"].astype(str) == str(component))
    ]


def _metric_row(metrics_df: pd.DataFrame, trace_scope: str) -> dict[str, Any]:
    if metrics_df.empty or "trace_scope" not in metrics_df:
        return {}
    match = metrics_df[metrics_df["trace_scope"].astype(str) == trace_scope]
    return match.iloc[0].to_dict() if not match.empty else {}


def _modes_equivalent(full: dict[str, Any], trimmed: dict[str, Any]) -> bool:
    if not full or not trimmed:
        return False
    full_rmse = _safe_float(full.get("rmse_acc"))
    trim_rmse = _safe_float(trimmed.get("rmse_acc"))
    full_corr = _safe_float(full.get("correlation_acc"))
    trim_corr = _safe_float(trimmed.get("correlation_acc"))
    full_lag = abs(_safe_float(full.get("best_lag_samples")))
    trim_lag = abs(_safe_float(trimmed.get("best_lag_samples")))
    rmse_scale = max(abs(full_rmse), abs(trim_rmse), 1.0e-12)
    return bool(
        np.isfinite(full_rmse)
        and np.isfinite(trim_rmse)
        and abs(full_rmse - trim_rmse) / rmse_scale <= 0.02
        and (not (np.isfinite(full_corr) and np.isfinite(trim_corr)) or abs(full_corr - trim_corr) <= 0.02)
        and (not (np.isfinite(full_lag) and np.isfinite(trim_lag)) or abs(full_lag - trim_lag) <= 1.0)
    )


def _full_trimmed_overlap(overlap_df: pd.DataFrame, record_id: str, component: str) -> bool:
    if overlap_df.empty:
        return False
    required = {"RecordID", "component", "curve_a", "curve_b", "curves_nearly_identical_boolean"}
    if not required.issubset(overlap_df.columns):
        return False
    rows = overlap_df[
        (overlap_df["RecordID"].astype(str) == str(record_id))
        & (overlap_df["component"].astype(str) == str(component))
        & overlap_df["curves_nearly_identical_boolean"].astype(bool)
    ]
    for _, row in rows.iterrows():
        names = {str(row["curve_a"]), str(row["curve_b"])}
        joined = " ".join(names)
        if "full-record" in joined and "NoiseStart-CodaEnd" in joined:
            return True
    return False


def _curves_missing(plot_debug_df: pd.DataFrame, record_id: str, component: str) -> int:
    if plot_debug_df.empty or "plotted_boolean" not in plot_debug_df:
        return 0
    rows = plot_debug_df[
        (plot_debug_df["RecordID"].astype(str) == str(record_id))
        & (plot_debug_df["component"].astype(str) == str(component))
        & plot_debug_df.get("expected_boolean", pd.Series(True, index=plot_debug_df.index)).astype(bool)
        & ~plot_debug_df["plotted_boolean"].astype(bool)
    ]
    return int(len(rows))


def _diagnostic_status(
    decision: dict[str, str],
    plot_debug_df: pd.DataFrame,
    full_trim_overlap: bool,
    curves_missing: int,
    record_id: str,
    component: str,
) -> str:
    if decision["decision_label"] == "INVALID_WINDOWS":
        return "TRIMMED_UNAVAILABLE_INVALID_WINDOWS"
    rows = plot_debug_df
    if not rows.empty and {"RecordID", "component"}.issubset(rows.columns):
        rows = rows[(rows["RecordID"].astype(str) == str(record_id)) & (rows["component"].astype(str) == str(component))]
        masked = pd.to_numeric(rows.get("masked_points_count", pd.Series(dtype=float)), errors="coerce").fillna(0)
        if (masked > 0).any():
            return "LOG_MASKING_APPLIED"
    if curves_missing:
        return "NEEDS_MANUAL_REVIEW"
    if full_trim_overlap:
        return "OK_CURVES_OVERLAP_EXPLAINED"
    return "OK_ALL_EXPECTED_CURVES_PLOTTED"


def _get(row: pd.Series | dict[str, Any], key: str, default: Any = None) -> Any:
    if isinstance(row, pd.Series):
        return row.get(key, default)
    return row.get(key, default)


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "1", "yes"}:
        return True
    if text in {"false", "0", "no", "", "nan"}:
        return False
    return bool(value)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan
