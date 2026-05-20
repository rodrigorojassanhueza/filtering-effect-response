"""Plotting utilities for integrated audit review outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def write_review_figures(
    *,
    component_table: pd.DataFrame,
    final_decision: pd.DataFrame,
    noise_review: pd.DataFrame,
    invalid_review: pd.DataFrame,
    smoothing_review: pd.DataFrame,
    non_dominant_check: pd.DataFrame,
    audit_dir: str | Path,
    output_dir: str | Path,
) -> list[Path]:
    """Write aggregate review figures and compact panels for critical components."""
    figure_dir = Path(output_dir)
    figure_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    written += _save(plot_classification_review_counts(component_table, final_decision), figure_dir / "fig_classification_review_counts")
    written += _save(plot_noise_quality_metrics_by_class(component_table), figure_dir / "fig_noise_quality_metrics_by_class")
    written += _save(plot_snr_at_h5_by_class(component_table), figure_dir / "fig_snr_at_h5_by_class")
    written += _save(plot_tusable_difference_by_class(component_table), figure_dir / "fig_tusable_difference_by_class")
    written += _save(plot_smoothing_improvement_cases(smoothing_review), figure_dir / "fig_smoothing_improvement_cases")
    written += _save(plot_invalid_windows_timeline(invalid_review), figure_dir / "fig_invalid_windows_timeline")
    written += _save(plot_review_dashboard(component_table, final_decision, non_dominant_check), figure_dir / "fig_review_dashboard")
    critical = component_table[component_table["original_classification"].isin(["MAINLY_WINDOW_NOISE_QUALITY", "MAINLY_SNR_SMOOTHING", "INVALID_WINDOWS"])]
    for _, row in critical.iterrows():
        stem = figure_dir / f"{row['RecordID']}_{row['component']}_review_panel"
        written += _save(plot_component_review_panel(audit_dir, row["RecordID"], row["component"]), stem)
    return written


def plot_classification_review_counts(component_table: pd.DataFrame, final_decision: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    _bar_counts(axes[0], component_table.get("original_classification", pd.Series(dtype=str)), "Original")
    _bar_counts(axes[1], final_decision.get("reviewed_classification", pd.Series(dtype=str)), "Reviewed")
    fig.tight_layout()
    return fig


def plot_noise_quality_metrics_by_class(component_table: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    metrics = ["noise_to_s_peak_ratio", "noise_to_s_rms_ratio", "noise_nonstationarity_index"]
    for ax, metric in zip(axes, metrics, strict=False):
        _scatter_by_class(ax, component_table, metric)
    fig.tight_layout()
    return fig


def plot_snr_at_h5_by_class(component_table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    _scatter_by_class(ax, component_table, "SNR_at_f_lc_H5")
    ax.axhline(3.0, color="black", linestyle=":", linewidth=1.0)
    fig.tight_layout()
    return fig


def plot_tusable_difference_by_class(component_table: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    df = component_table.copy()
    df["delta_Tusable"] = pd.to_numeric(df["Tusable_recomputed"], errors="coerce") - pd.to_numeric(df["Tusable_H5"], errors="coerce")
    _scatter_by_class(ax, df, "delta_Tusable")
    ax.axhline(0.0, color="black", linestyle=":", linewidth=1.0)
    fig.tight_layout()
    return fig


def plot_smoothing_improvement_cases(smoothing_review: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    if not smoothing_review.empty:
        labels = smoothing_review["RecordID"].astype(str) + "_" + smoothing_review["component"].astype(str)
        ax.bar(labels, pd.to_numeric(smoothing_review["improvement_fraction"], errors="coerce").fillna(0.0))
        ax.tick_params(axis="x", rotation=35)
    ax.set_title("SNR smoothing improvement")
    ax.set_ylabel("Improvement fraction")
    fig.tight_layout()
    return fig


def plot_invalid_windows_timeline(invalid_review: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    if not invalid_review.empty:
        marker_cols = ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"]
        for idx, (_, row) in enumerate(invalid_review.iterrows()):
            label = f"{row['RecordID']}_{row['component']}"
            t_min = _flt(row.get("t_min", 0.0))
            t_max = _flt(row.get("t_max", np.nan))
            ax.hlines(idx, t_min, t_max, color="#cccccc", linewidth=4)
            for marker in marker_cols:
                value = _flt(row.get(marker))
                if np.isfinite(value):
                    ax.plot(value, idx, marker="o", label=marker if idx == 0 else None)
            ax.text(t_max if np.isfinite(t_max) else 0, idx, " " + label, va="center", fontsize=8)
        ax.set_yticks([])
        ax.legend(fontsize=7)
    ax.set_title("Invalid window marker timelines")
    ax.set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def plot_review_dashboard(component_table: pd.DataFrame, final_decision: pd.DataFrame, non_dominant_check: pd.DataFrame) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    _bar_counts(axes[0, 0], final_decision.get("reviewed_classification", pd.Series(dtype=str)), "Reviewed classes")
    _scatter_by_class(axes[0, 1], component_table, "SNR_at_f_lc_H5")
    _scatter_by_class(axes[1, 0], component_table, "noise_to_s_rms_ratio")
    if not non_dominant_check.empty:
        flag_cols = ["filter_transfer_flag", "baseline_flag", "time_alignment_flag", "units_scale_flag"]
        counts = [int(non_dominant_check.get(col, pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]).sum()) for col in flag_cols]
        axes[1, 1].bar(flag_cols, counts)
        axes[1, 1].tick_params(axis="x", rotation=30)
    axes[1, 1].set_title("Non-dominant cause flags")
    fig.tight_layout()
    return fig


def plot_component_review_panel(audit_dir: str | Path, record_id: str, component: str) -> plt.Figure:
    """Tile existing Hito 2.4 component figures into a compact review panel."""
    root = Path(audit_dir) / str(record_id) / str(component) / "figures"
    image_names = [
        f"raw_acc_windows_{component}.png",
        f"window_zoom_{component}.png",
        f"snr_smoothing_comparison_{component}.png",
        f"fas_noise_s_signal_{component}.png",
        f"empirical_transfer_{component}.png",
        f"displacement_baseline_{component}.png",
    ]
    fig, axes = plt.subplots(3, 2, figsize=(13, 12))
    for ax, name in zip(axes.ravel(), image_names, strict=False):
        path = root / name
        if path.exists():
            image = plt.imread(path)
            ax.imshow(image)
            ax.set_title(name.replace(f"_{component}.png", ""), fontsize=9)
        else:
            ax.text(0.5, 0.5, f"Missing\n{name}", ha="center", va="center")
        ax.axis("off")
    fig.suptitle(f"{record_id} {component} review panel")
    fig.tight_layout()
    return fig


def _bar_counts(ax: plt.Axes, values: pd.Series, title: str) -> None:
    counts = values.astype(str).value_counts()
    if not counts.empty:
        ax.bar(counts.index, counts.values)
        ax.tick_params(axis="x", rotation=35)
    ax.set_title(title)
    ax.set_ylabel("count")


def _scatter_by_class(ax: plt.Axes, df: pd.DataFrame, metric: str) -> None:
    if df.empty or metric not in df:
        ax.set_title(metric)
        return
    classes = list(df["original_classification"].astype(str).unique())
    for idx, class_name in enumerate(classes):
        values = pd.to_numeric(df.loc[df["original_classification"].astype(str) == class_name, metric], errors="coerce")
        x = np.full(values.size, idx, dtype=float)
        ax.scatter(x, values, label=class_name, alpha=0.8)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=35, ha="right")
    ax.set_title(metric)
    ax.grid(True, alpha=0.25)


def _save(fig: plt.Figure, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=150)
    plt.close(fig)
    return paths


def _flt(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan
