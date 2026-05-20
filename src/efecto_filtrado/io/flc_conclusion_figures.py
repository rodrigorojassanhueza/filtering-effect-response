"""Final conclusion figures for the f_lc diagnostic block."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from efecto_filtrado.processing.baseline import apply_polynomial_baseline_correction
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.processing.filters import butterworth_bandpass_gain
from efecto_filtrado.processing.process_bastias_single import process_single_h5_bastias
from efecto_filtrado.processing.snr import konno_ohmachi_smooth
from efecto_filtrado.replication.flc_conclusion_summary import (
    ConclusionInputs,
    FIGURE_SPECS,
    get_h5_path,
    merge_reviewed_classification,
)
from efecto_filtrado.replication.flc_impact_metrics import compute_usable_period_from_flc, process_signal_with_flc
from efecto_filtrado.replication.snr_smoothing_audit import compute_snr_construction_curves


CONCLUSION_COLORS = {
    "database_raw": "#222222",
    "database_processed": "#7f0000",
    "database_reported": "#b2182b",
    "our_database_filter": "#ef8a62",
    "recomputed": "#2166ac",
    "empirical": "#000000",
    "noise": "#7f7f7f",
    "signal": "#f4a582",
    "invalid": "#4d4d4d",
    "smoothing": "#1b9e77",
    "uncertain": "#984ea3",
    "h5": "#b2182b",
}

CLASS_COLORS = {
    "CONFIRMED_WINDOW_NOISE_QUALITY": "#7f7f7f",
    "CONFIRMED_INVALID_WINDOWS": "#4d4d4d",
    "CONFIRMED_SNR_SMOOTHING": "#1b9e77",
    "UNCERTAIN_NEEDS_MANUAL_REVIEW": "#984ea3",
}

DISPLAY_LABELS = {
    "CONFIRMED_WINDOW_NOISE_QUALITY": "Window/noise",
    "CONFIRMED_INVALID_WINDOWS": "Invalid windows",
    "CONFIRMED_SNR_SMOOTHING": "SNR smoothing",
    "UNCERTAIN_NEEDS_MANUAL_REVIEW": "Manual review",
    "PROCEED_TO_HITO_3_WITH_H5_REPORTED_FILTER": "Proceed\ndatabase-reported",
    "EXCLUDE_FROM_SNR_RECOMPUTATION": "Exclude\nSNR recompute",
    "REVIEW_WINDOWS_MANUALLY": "Manual\nwindow review",
}

WINDOW_MARKERS = [
    ("NoiseStart", "Noise start", CONCLUSION_COLORS["noise"]),
    ("tP_rec", "P", "#4daf4a"),
    ("tS_rec", "S", CONCLUSION_COLORS["signal"]),
    ("S_end", "S end", "#e6ab02"),
    ("CodaStart", "Coda start", "#984ea3"),
    ("CodaEnd", "Coda end", "#a65628"),
]


def set_conclusion_figure_style() -> None:
    """Apply a consistent matplotlib style for final conclusion figures."""
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8,
            "font.size": 9,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "lines.linewidth": 1.2,
            "axes.grid": False,
        }
    )


def compute_robust_empirical_transfer(
    freq: np.ndarray,
    fas_raw: np.ndarray,
    fas_h5_processed: np.ndarray,
    *,
    b: float = 20.0,
    floor_percentile: float = 5.0,
    epsilon_relative: float = 1.0e-6,
) -> dict[str, np.ndarray | float]:
    """Compute a denominator-masked empirical transfer estimate.

    The transfer is KO(FAS_H5) / max(KO(FAS_raw), floor). Frequencies whose
    smoothed raw FAS is at or below the floor are masked with NaN.
    """
    freq_arr = np.asarray(freq, dtype=float)
    raw = np.asarray(fas_raw, dtype=float)
    h5 = np.asarray(fas_h5_processed, dtype=float)
    n = min(freq_arr.size, raw.size, h5.size)
    freq_arr = freq_arr[:n]
    raw = raw[:n]
    h5 = h5[:n]
    raw_smooth = konno_ohmachi_smooth(freq_arr, raw, b=b)
    h5_smooth = konno_ohmachi_smooth(freq_arr, h5, b=b)
    finite_raw = raw_smooth[np.isfinite(raw_smooth) & (raw_smooth >= 0)]
    if finite_raw.size == 0:
        floor = math.nan
        mask = np.zeros_like(freq_arr, dtype=bool)
        transfer = np.full_like(freq_arr, np.nan, dtype=float)
    else:
        floor = max(
            float(np.nanpercentile(finite_raw, floor_percentile)),
            float(epsilon_relative) * float(np.nanmax(finite_raw)),
        )
        mask = np.isfinite(raw_smooth) & np.isfinite(h5_smooth) & (raw_smooth > floor)
        denominator = np.maximum(raw_smooth, floor)
        with np.errstate(divide="ignore", invalid="ignore"):
            transfer = h5_smooth / denominator
        transfer[~mask | ~np.isfinite(transfer)] = np.nan
    return {
        "freq": freq_arr,
        "h_emp_smooth": transfer,
        "raw_smooth": raw_smooth,
        "h5_smooth": h5_smooth,
        "mask": mask,
        "floor": floor,
    }


def write_conclusion_figures(
    *,
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    output_dir: str | Path,
) -> dict[str, dict[str, Path]]:
    """Generate all final f_lc conclusion figures."""
    set_conclusion_figure_style()
    output = Path(output_dir)
    for folder in ["png", "pdf", "svg"]:
        (output / folder).mkdir(parents=True, exist_ok=True)

    record_cache: dict[str, Any] = {}
    paths: dict[str, dict[str, Path]] = {}
    figure_builders = [
        ("fig01_flc_audit_classification_summary", plot_fig01_classification_summary),
        ("fig02_flc_and_tusable_impact", plot_fig02_flc_and_tusable_impact),
        ("fig03_representative_noise_window_issue", plot_fig03_representative_noise_window_issue),
        ("fig04_snr_smoothing_and_crossing_example", plot_fig04_snr_smoothing_and_crossing_example),
        ("fig05_invalid_windows_case", plot_fig05_invalid_windows_case),
        ("fig06_corrected_transfer_and_fas_comparison", plot_fig06_corrected_transfer_and_fas_comparison),
        ("fig07_processing_mode_decision_diagram", plot_fig07_processing_mode_decision_diagram),
        ("fig08_flc_block_final_dashboard", plot_fig08_flc_block_final_dashboard),
    ]
    for figure_id, builder in figure_builders:
        fig = builder(inputs, cases, config, record_cache)
        paths[figure_id] = save_figure_triplet(fig, output, figure_id)
        plt.close(fig)
    return paths


def save_figure_triplet(fig: plt.Figure, output_dir: str | Path, figure_id: str) -> dict[str, Path]:
    """Save one figure to PNG, PDF and SVG subfolders."""
    root = Path(output_dir)
    paths = {
        "png": root / "png" / f"{figure_id}.png",
        "pdf": root / "pdf" / f"{figure_id}.pdf",
        "svg": root / "svg" / f"{figure_id}.svg",
    }
    fig.savefig(paths["png"], dpi=300)
    fig.savefig(paths["pdf"])
    fig.savefig(paths["svg"])
    return paths


def plot_fig01_classification_summary(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 1: reviewed classifications, next steps and non-dominant flags."""
    del cases, config, record_cache
    final = inputs.final_decision
    non_dom = inputs.non_dominant_check
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    _bar_counts(axes[0], final, "reviewed_classification", "Reviewed class", rotate=True)
    _panel_label(axes[0], "(a)")
    _bar_counts(axes[1], final, "recommended_next_step", "Recommended next step", rotate=True)
    _panel_label(axes[1], "(b)")
    flag_cols = ["filter_transfer_flag", "baseline_flag", "time_alignment_flag", "units_scale_flag"]
    counts = [_count_true(non_dom, col) for col in flag_cols]
    axes[2].bar([_short_flag(col) for col in flag_cols], counts, color="#bdbdbd", edgecolor="#333333")
    axes[2].set_title("Non-dominant cause flags")
    axes[2].set_ylabel("count")
    axes[2].set_ylim(0, max(1, max(counts, default=0)) + 0.5)
    axes[2].grid(axis="y", alpha=0.25)
    _panel_label(axes[2], "(c)")
    fig.suptitle("f_lc audit review summary", y=1.02)
    fig.tight_layout()
    return fig


def plot_fig02_flc_and_tusable_impact(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 2: database-reported/SNR-recomputed f_lc and Tusable impacts."""
    del cases, config, record_cache
    df = _finite_component_rows(merge_reviewed_classification(inputs.component_table, inputs.final_decision))
    df["delta_Tusable"] = pd.to_numeric(df["Tusable_recomputed"], errors="coerce") - pd.to_numeric(df["Tusable_H5"], errors="coerce")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    ax = axes[0, 0]
    _scatter_flc(ax, df, "f_lc_H5", "f_lc_recomputed")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Database-reported f_lc (Hz)")
    ax.set_ylabel("SNR-recomputed f_lc (Hz)")
    ax.set_title("Database-reported vs SNR-recomputed f_lc")
    _panel_label(ax, "(a)")
    ax = axes[0, 1]
    _strip_by_class(ax, df, "delta_ln_recomputed_vs_H5", "ln(SNR-recomputed f_lc / database-reported f_lc)")
    ax.axhline(0, color="#333333", linestyle=":", linewidth=1.0)
    _panel_label(ax, "(b)")
    ax = axes[1, 0]
    _scatter_flc(ax, df, "Tusable_H5", "Tusable_recomputed")
    ax.set_xlabel("Tusable using database-reported f_lc (s)")
    ax.set_ylabel("Tusable using SNR-recomputed f_lc (s)")
    ax.set_title("Usable period impact")
    _panel_label(ax, "(c)")
    ax = axes[1, 1]
    _strip_by_class(ax, df, "delta_Tusable", "Tusable_recomputed - Tusable_H5 (s)")
    ax.axhline(0, color="#333333", linestyle=":", linewidth=1.0)
    ax.text(
        0.02,
        0.95,
        "Tusable is computed from the selected low-cut frequency.\nTusable = 1 / (1.25 f_lc)",
        transform=ax.transAxes,
        va="top",
        fontsize=8,
    )
    _panel_label(ax, "(d)")
    fig.tight_layout()
    return fig


def plot_fig03_representative_noise_window_issue(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 3: representative nonstationary noise-window issue."""
    context = _component_context(inputs, cases.get("noise", {}), config, record_cache)
    fig, axes = plt.subplots(3, 2, figsize=(12, 9))
    axes = axes.ravel()
    _plot_raw_with_windows(axes[0], context)
    _panel_label(axes[0], "(a)")
    _plot_window_zoom(axes[1], context, "NoiseStart", "tP_rec", "Noise window", CONCLUSION_COLORS["noise"])
    _annotate_noise_metrics(axes[1], context)
    _panel_label(axes[1], "(b)")
    _plot_window_zoom(axes[2], context, "tS_rec", "S_end", "S window", CONCLUSION_COLORS["signal"])
    _annotate_s_metrics(axes[2], context)
    _panel_label(axes[2], "(c)")
    _plot_fas_noise_s(axes[3], context)
    _panel_label(axes[3], "(d)")
    _plot_snr_main(axes[4], context)
    _panel_label(axes[4], "(e)")
    axes[5].axis("off")
    row = context.get("row", {})
    axes[5].text(
        0.02,
        0.95,
        "\n".join(
                [
                    f"Record: {context.get('RecordID', '')} {context.get('component', '')}",
                    "Class: confirmed noise-window quality issue",
                    "Source of windows: H5 metadata",
                    "Interpretation: SNR recomputation is affected",
                    "by nonstationary noise window.",
                    f"Noise class: {row.get('noise_quality_class', '')}",
                    f"SNR(Database-reported f_lc): {_fmt(row.get('SNR_at_f_lc_H5'))}",
                    f"Noise nonstationarity: {_fmt(row.get('noise_nonstationarity_index'))}",
                ]
            ),
        transform=axes[5].transAxes,
        va="top",
        fontsize=10,
    )
    fig.suptitle("Representative noise-window issue", y=0.995)
    fig.tight_layout()
    return fig


def plot_fig04_snr_smoothing_and_crossing_example(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 4: SNR smoothing and crossing example."""
    context = _component_context(inputs, cases.get("smoothing", {"RecordID": "chRID000250", "component": "N"}), config, record_cache)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    _plot_snr_variants(axes[0], context)
    _panel_label(axes[0], "(a)")
    _plot_local_snr(axes[1], context)
    _panel_label(axes[1], "(b)")
    _plot_smoothing_bar(axes[2], context)
    _panel_label(axes[2], "(c)")
    fig.suptitle(f"SNR smoothing/crossing example: {context.get('RecordID', '')} {context.get('component', '')}", y=1.02)
    fig.tight_layout()
    return fig


def plot_fig05_invalid_windows_case(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 5: invalid-window case."""
    case = cases.get("invalid", {"RecordID": "chRID000196", "component": "N"})
    context = _component_context(inputs, case, config, record_cache)
    invalid = inputs.invalid_review[inputs.invalid_review["RecordID"].astype(str) == str(case.get("RecordID", ""))]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    _plot_invalid_raw_components(axes[0], context)
    _panel_label(axes[0], "(a)")
    _plot_invalid_timeline(axes[1], invalid)
    _panel_label(axes[1], "(b)")
    axes[2].axis("off")
    table = invalid[["component", "non_positive_window_durations", "recommended_action"]] if not invalid.empty else pd.DataFrame()
    _table_on_axis(axes[2], table, title="Invalid-window actions")
    _panel_label(axes[2], "(c)")
    fig.text(
        0.5,
        0.01,
        "The raw record exists, but H5 window metadata gives non-positive durations. "
        "Action: use database-reported filters only; exclude from SNR recomputation.",
        ha="center",
        fontsize=9,
    )
    fig.suptitle(f"Invalid H5 window metadata: {case.get('RecordID', '')}", y=1.02)
    fig.tight_layout()
    return fig


def plot_fig06_corrected_transfer_and_fas_comparison(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 6: corrected empirical transfer and FAS comparison."""
    context = _component_context(inputs, cases.get("transfer", {}), config, record_cache)
    comparison = _fas_transfer_comparison(context, config)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    _plot_fas_comparison(axes[0, 0], comparison, context)
    _panel_label(axes[0, 0], "(a)")
    _plot_robust_transfer(axes[0, 1], comparison, context)
    _panel_label(axes[0, 1], "(b)")
    _plot_low_frequency_residual(axes[1, 0], comparison)
    _panel_label(axes[1, 0], "(c)")
    axes[1, 1].axis("off")
    _metrics_table(axes[1, 1], context)
    _panel_label(axes[1, 1], "(d)")
    fig.suptitle(f"Corrected transfer and FAS comparison: {context.get('RecordID', '')} {context.get('component', '')}", y=1.02)
    fig.tight_layout()
    return fig


def plot_fig07_processing_mode_decision_diagram(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 7: decision diagram."""
    del inputs, cases, config, record_cache
    fig, ax = plt.subplots(figsize=(12, 5.5))
    ax.axis("off")
    blocks = [
        (
            0.05,
            0.67,
            0.25,
            0.18,
            "Database-reported filters\nare internally consistent\nacross H5 and flatfile",
            CONCLUSION_COLORS["database_reported"],
        ),
        (
            0.38,
            0.67,
            0.25,
            0.18,
            "Our SNR recomputation\ndoes not universally reproduce\ndatabase-reported f_lc",
            CONCLUSION_COLORS["recomputed"],
        ),
        (
            0.70,
            0.67,
            0.25,
            0.18,
            "Dominant evidence:\nnoise-window quality\nand SNR details",
            CONCLUSION_COLORS["noise"],
        ),
        (
            0.08,
            0.18,
            0.24,
            0.18,
            "Database validation\nUse filter_source = h5_reported",
            CONCLUSION_COLORS["database_reported"],
        ),
        (
            0.38,
            0.18,
            0.24,
            0.18,
            "Methodological replication\nUse filter_source = snr_recomputed",
            CONCLUSION_COLORS["recomputed"],
        ),
        (0.68, 0.18, 0.24, 0.18, "Diagnostics only\nSNR/window/nfft variants", "#6a3d9a"),
    ]
    for x, y, w, h, text, color in blocks:
        _diagram_box(ax, x, y, w, h, text, color)
    for start, end in [((0.30, 0.76), (0.38, 0.76)), ((0.63, 0.76), (0.70, 0.76)), ((0.50, 0.67), (0.20, 0.36)), ((0.50, 0.67), (0.50, 0.36)), ((0.50, 0.67), (0.80, 0.36))]:
        ax.annotate("", xy=end, xytext=start, arrowprops={"arrowstyle": "->", "color": "#333333", "lw": 1.4})
    ax.text(0.5, 0.96, "Decision for subsequent stages", ha="center", va="top", fontsize=13, weight="bold")
    return fig


def plot_fig08_flc_block_final_dashboard(
    inputs: ConclusionInputs,
    cases: dict[str, dict[str, str]],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> plt.Figure:
    """Figure 8: compact final dashboard."""
    df = _finite_component_rows(merge_reviewed_classification(inputs.component_table, inputs.final_decision))
    noise_context = _component_context(inputs, cases.get("noise", {}), config, record_cache)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    _bar_counts(axes[0, 0], inputs.final_decision, "reviewed_classification", "Reviewed classes", rotate=True)
    _panel_label(axes[0, 0], "(a)")
    _scatter_flc(axes[0, 1], df, "f_lc_H5", "f_lc_recomputed")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xlabel("Database-reported f_lc (Hz)")
    axes[0, 1].set_ylabel("SNR-recomputed f_lc (Hz)")
    axes[0, 1].set_title("Database-reported f_lc vs SNR-recomputed f_lc")
    _panel_label(axes[0, 1], "(b)")
    _scatter_flc(axes[0, 2], df, "Tusable_H5", "Tusable_recomputed")
    axes[0, 2].set_xlabel("Tusable from database-reported f_lc (s)")
    axes[0, 2].set_ylabel("Tusable from SNR-recomputed f_lc (s)")
    axes[0, 2].set_title("Usable period")
    _panel_label(axes[0, 2], "(c)")
    _plot_window_zoom(axes[1, 0], noise_context, "NoiseStart", "tP_rec", "Representative noise", CONCLUSION_COLORS["noise"])
    _panel_label(axes[1, 0], "(d)")
    axes[1, 1].axis("off")
    _mode_summary(axes[1, 1])
    _panel_label(axes[1, 1], "(e)")
    axes[1, 2].axis("off")
    _key_takeaways(axes[1, 2])
    _panel_label(axes[1, 2], "(f)")
    fig.suptitle("Final f_lc diagnostic block dashboard", y=1.01)
    fig.tight_layout()
    return fig


def _component_context(
    inputs: ConclusionInputs,
    case: dict[str, str],
    config: dict[str, Any],
    record_cache: dict[str, Any],
) -> dict[str, Any]:
    record_id = str(case.get("RecordID", ""))
    component = str(case.get("component", "N"))
    row = _component_row(inputs, record_id, component)
    h5_path = get_h5_path(inputs, record_id)
    context: dict[str, Any] = {
        "RecordID": record_id,
        "component": component,
        "row": row.to_dict() if isinstance(row, pd.Series) else {},
        "h5_path": h5_path,
        "audit_component_dir": inputs.integrated_audit_dir / record_id / component,
    }
    if h5_path is None or not h5_path.exists():
        context["status"] = "MISSING_H5"
        return context
    record = _load_record(record_id, h5_path, config, record_cache)
    context["record"] = record
    context["metadata"] = record.metadata
    result = record.components.get(component)
    if result is None:
        context["status"] = "MISSING_COMPONENT"
        return context
    context.update(
        {
            "status": result.status,
            "time": result.time,
            "acc_raw": result.acc_raw,
            "acc_raw_demeaned": result.acc_raw_demeaned if result.acc_raw_demeaned.size else result.acc_raw,
            "freq_noise": result.freq_noise,
            "fas_noise": result.fas_noise,
            "freq_s": result.freq_s,
            "fas_s": result.fas_s,
            "freq_snr": result.freq_snr,
            "snr_raw": result.snr_raw,
            "snr_smoothed": result.snr_smoothed,
            "flc_recomputed": _row_float(row, "f_lc_recomputed", result.flc_selected),
            "h5_flc": _row_float(row, "f_lc_H5", record.metadata.get(f"f_lc_{component}", math.nan)),
            "flatfile_flc": _row_float(row, "f_lc_flatfile", math.nan),
            "fhc": _safe_float(record.metadata.get(f"f_hc_{component}", result.fhc_used)),
            "dt": result.dt,
            "acc_filtered": result.acc_filtered,
            "disp_raw": result.disp_raw,
            "poly_disp": result.poly_disp,
            "disp_corrected": result.disp_corrected,
        }
    )
    context["h5_processed_acc"] = record.h5_processed_signals.get(f"processed_{component}_acc", {})
    context["h5_processed_dis"] = record.h5_processed_signals.get(f"processed_{component}_dis", {})
    context["snr_audit"] = _read_optional_csv(context["audit_component_dir"] / f"snr_smoothing_audit_{component}.csv")
    context["local_snr"] = _read_optional_csv(context["audit_component_dir"] / f"local_snr_table_{component}.csv")
    context["impact_metrics"] = _read_optional_csv(context["audit_component_dir"] / f"processing_impact_metrics_{component}.csv")
    try:
        curves = compute_snr_construction_curves(
            context["time"],
            context["acc_raw_demeaned"],
            record.metadata,
            b_values=[10, 20, 40],
        )
    except Exception:
        curves = {}
    context["snr_curves"] = curves
    return context


def _load_record(record_id: str, h5_path: Path, config: dict[str, Any], record_cache: dict[str, Any]) -> Any:
    if record_id not in record_cache:
        record_cache[record_id] = process_single_h5_bastias(h5_path, config)
    return record_cache[record_id]


def _component_row(inputs: ConclusionInputs, record_id: str, component: str) -> pd.Series:
    merged = merge_reviewed_classification(inputs.component_table, inputs.final_decision)
    match = merged[
        (merged["RecordID"].astype(str) == str(record_id))
        & (merged["component"].astype(str) == str(component))
    ]
    return match.iloc[0] if not match.empty else pd.Series(dtype=object)


def _fas_transfer_comparison(context: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    time = _arr(context.get("time"))
    acc = _arr(context.get("acc_raw_demeaned", context.get("acc_raw")))
    h5_acc = context.get("h5_processed_acc", {})
    h5_t = _arr(h5_acc.get("time"))
    h5_y = _arr(h5_acc.get("values"))
    if time.size < 2 or acc.size < 2 or h5_t.size < 2 or h5_y.size < 2:
        return {"status": "MISSING_SIGNAL"}
    n = min(time.size, acc.size)
    time = time[:n]
    acc = acc[:n]
    h5_interp = np.interp(time, h5_t, h5_y, left=np.nan, right=np.nan)
    mask = np.isfinite(h5_interp) & np.isfinite(acc)
    if mask.sum() < 2:
        return {"status": "NO_OVERLAP"}
    time = time[mask]
    acc = acc[mask]
    h5_interp = h5_interp[mask]
    flc_h5 = _safe_float(context.get("h5_flc"))
    flc_rec = _safe_float(context.get("flc_recomputed"))
    fhc = _safe_float(context.get("fhc"))
    rep_h5 = process_signal_with_flc(time, acc, flc=flc_h5, fhc=fhc, config=config)
    rep_rec = process_signal_with_flc(time, acc, flc=flc_rec, fhc=fhc, config=config)
    freq, fas_raw = compute_fas(time, acc)
    _, fas_h5 = compute_fas(time, h5_interp)
    _, fas_rep_h5 = compute_fas(time, rep_h5["acc"])
    _, fas_rep_rec = compute_fas(time, rep_rec["acc"])
    robust = compute_robust_empirical_transfer(freq, fas_raw, fas_h5)
    order = int(config.get("processing", config).get("filter", {}).get("order", 4))
    gain_h5 = butterworth_bandpass_gain(freq, flc_h5, fhc, order=order) if _finite(flc_h5) and _finite(fhc) else np.full_like(freq, np.nan)
    gain_rec = butterworth_bandpass_gain(freq, flc_rec, fhc, order=order) if _finite(flc_rec) and _finite(fhc) else np.full_like(freq, np.nan)
    return {
        "status": "OK",
        "freq": freq,
        "fas_raw": fas_raw,
        "fas_h5": fas_h5,
        "fas_rep_h5": fas_rep_h5,
        "fas_rep_rec": fas_rep_rec,
        "robust": robust,
        "gain_h5": gain_h5,
        "gain_rec": gain_rec,
        "residual_h5_flc": np.abs(fas_h5 - fas_rep_h5),
        "residual_recomputed": np.abs(fas_h5 - fas_rep_rec),
    }


def _plot_raw_with_windows(ax: plt.Axes, context: dict[str, Any]) -> None:
    time = _arr(context.get("time"))
    acc = _arr(context.get("acc_raw"))
    if time.size and acc.size:
        ax.plot(time, acc, color="#222222", linewidth=0.6)
        _draw_windows(ax, context.get("metadata", {}))
    else:
        _missing(ax, "Missing raw acceleration")
    ax.set_title("Raw acceleration with H5 windows")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("acc (m/s^2)")
    ax.grid(True, alpha=0.2)
    _legend(ax)


def _plot_window_zoom(ax: plt.Axes, context: dict[str, Any], start_key: str, end_key: str, title: str, color: str) -> None:
    time = _arr(context.get("time"))
    acc = _arr(context.get("acc_raw"))
    metadata = context.get("metadata", {})
    start = _safe_float(metadata.get(start_key))
    end = _safe_float(metadata.get(end_key))
    if time.size and acc.size and np.isfinite(start) and np.isfinite(end) and end > start:
        mask = (time >= start) & (time <= end)
        ax.plot(time[mask], acc[mask], color=color, linewidth=0.8)
    else:
        _missing(ax, "Window unavailable or invalid")
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("acc (m/s^2)")
    ax.grid(True, alpha=0.2)


def _plot_fas_noise_s(ax: plt.Axes, context: dict[str, Any]) -> None:
    _loglog(ax, context.get("freq_noise"), context.get("fas_noise"), "Noise-window FAS", CONCLUSION_COLORS["noise"])
    _loglog(ax, context.get("freq_s"), context.get("fas_s"), "S-window FAS", CONCLUSION_COLORS["signal"])
    _vline(ax, context.get("h5_flc"), "Database-reported f_lc", CONCLUSION_COLORS["database_reported"])
    _vline(ax, context.get("flc_recomputed"), "SNR-recomputed f_lc", CONCLUSION_COLORS["recomputed"])
    ax.set_title("Noise and S-window FAS")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _plot_snr_main(ax: plt.Axes, context: dict[str, Any]) -> None:
    _semilogx(ax, context.get("freq_snr"), context.get("snr_smoothed"), "SNR smoothed b=20", CONCLUSION_COLORS["recomputed"])
    _semilogx(ax, context.get("freq_snr"), context.get("snr_raw"), "SNR raw", "#a6a6a6", alpha=0.7)
    ax.axhline(3.0, color="#333333", linestyle=":", linewidth=1.0, label="SNR=3")
    _vline(ax, context.get("h5_flc"), "Database-reported f_lc", CONCLUSION_COLORS["database_reported"])
    _vline(ax, context.get("flc_recomputed"), "SNR-recomputed f_lc", CONCLUSION_COLORS["recomputed"])
    ax.set_title("SNR reconstruction")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SNR")
    ax.set_ylim(bottom=0)
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _plot_snr_variants(ax: plt.Axes, context: dict[str, Any]) -> None:
    _semilogx(ax, context.get("freq_snr"), context.get("snr_raw"), "raw", "#bdbdbd")
    curves = context.get("snr_curves", {})
    specs = [
        ("smooth_ratio_b20", "Konno-Ohmachi b=20", CONCLUSION_COLORS["recomputed"]),
        ("ratio_of_smoothed_fas_b20", "Ratio of smoothed FAS", CONCLUSION_COLORS["signal"]),
        ("smooth_ratio_b10", "Konno-Ohmachi b=10", "#1b9e77"),
        ("smooth_ratio_b40", "Konno-Ohmachi b=40", "#984ea3"),
    ]
    for key, label, color in specs:
        if key in curves:
            _semilogx(ax, curves[key]["freq"], curves[key]["snr"], label, color)
    ax.axhline(3.0, color="#333333", linestyle=":", linewidth=1.0, label="SNR=3")
    _vline(ax, context.get("h5_flc"), "Database-reported f_lc", CONCLUSION_COLORS["database_reported"])
    _vline(ax, context.get("flc_recomputed"), "SNR-recomputed f_lc", CONCLUSION_COLORS["recomputed"])
    best = _best_variant_flc(context)
    _vline(ax, best, "Best diagnostic variant", "#1b9e77", linestyle=":")
    ax.text(
        0.02,
        0.06,
        "All SNR curves are generated by our diagnostic pipeline;\n"
        "the database reference is only the vertical red dashed line.",
        transform=ax.transAxes,
        fontsize=7.5,
    )
    ax.set_title("SNR variants")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SNR")
    ax.set_ylim(bottom=0)
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _plot_local_snr(ax: plt.Axes, context: dict[str, Any]) -> None:
    local = context.get("local_snr", pd.DataFrame())
    if isinstance(local, pd.DataFrame) and not local.empty:
        ax.plot(
            local["frequency_hz"],
            local["SNR_smooth_ratio_b20"],
            color=CONCLUSION_COLORS["recomputed"],
            marker=".",
            label="Konno-Ohmachi b=20",
        )
        if "SNR_ratio_of_smoothed_fas_b20" in local:
            ax.plot(
                local["frequency_hz"],
                local["SNR_ratio_of_smoothed_fas_b20"],
                color=CONCLUSION_COLORS["signal"],
                marker=".",
                label="Ratio of smoothed FAS",
            )
        ax.axhline(3.0, color="#333333", linestyle=":", linewidth=1.0)
        _vline(ax, context.get("h5_flc"), "Database-reported f_lc", CONCLUSION_COLORS["database_reported"])
        _vline(ax, context.get("flc_recomputed"), "SNR-recomputed f_lc", CONCLUSION_COLORS["recomputed"])
    else:
        _missing(ax, "Missing local SNR table")
    ax.set_title("Local SNR around f_lc")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SNR")
    ax.grid(True, alpha=0.2)
    _legend(ax)


def _plot_smoothing_bar(ax: plt.Axes, context: dict[str, Any]) -> None:
    audit = context.get("snr_audit", pd.DataFrame())
    rows = []
    if isinstance(audit, pd.DataFrame) and not audit.empty:
        preferred = [
            ("Current SNR-recomputed rule", context.get("flc_recomputed")),
            ("Konno-Ohmachi b=10", _select_audit_flc(audit, "smooth_ratio", 10, "first_crossing")),
            ("Konno-Ohmachi b=20", _select_audit_flc(audit, "smooth_ratio", 20, "first_crossing")),
            ("Konno-Ohmachi b=40", _select_audit_flc(audit, "smooth_ratio", 40, "first_crossing")),
            ("Ratio of smoothed FAS", _select_audit_flc(audit, "ratio_of_smoothed_fas", 20, "first_crossing")),
            ("Stable crossing rule", _select_audit_flc(audit, "smooth_ratio", 20, "first_stable_band")),
            ("Database-reported f_lc", context.get("h5_flc")),
        ]
        rows = [(label, _safe_float(value)) for label, value in preferred]
    if rows:
        labels = [item[0] for item in rows]
        values = [item[1] for item in rows]
        colors = [
            CONCLUSION_COLORS["recomputed"],
            "#1b9e77",
            "#66a61e",
            "#984ea3",
            CONCLUSION_COLORS["signal"],
            "#7570b3",
            CONCLUSION_COLORS["h5"],
        ]
        ax.bar(labels, values, color=colors, edgecolor="#333333")
        ax.tick_params(axis="x", rotation=35)
    else:
        _missing(ax, "Missing smoothing audit")
    ax.set_ylabel("Selected f_lc (Hz)")
    ax.set_title("f_lc by method")
    ax.grid(axis="y", alpha=0.2)


def _plot_invalid_raw_components(ax: plt.Axes, context: dict[str, Any]) -> None:
    record = context.get("record")
    if record is None:
        _missing(ax, "Missing H5")
        return
    offsets = {"N": 0.0, "E": 1.0, "Z": 2.0}
    scale = None
    for comp in ["N", "E", "Z"]:
        result = record.components.get(comp)
        if result is None or result.time.size == 0:
            continue
        acc = result.acc_raw
        if scale is None:
            finite = np.nanmax(np.abs(acc[np.isfinite(acc)])) if np.isfinite(acc).any() else 1.0
            scale = finite if finite > 0 else 1.0
        ax.plot(result.time, acc / scale + offsets[comp], linewidth=0.6, label=comp)
    _draw_windows(ax, record.metadata)
    ax.set_title("Raw acceleration, normalized offsets")
    ax.set_xlabel("Time (s)")
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(["N", "E", "Z"])
    ax.grid(True, alpha=0.2)
    _legend(ax)


def _plot_invalid_timeline(ax: plt.Axes, invalid: pd.DataFrame) -> None:
    markers = ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"]
    if invalid.empty:
        _missing(ax, "No invalid rows")
        return
    for idx, (_, row) in enumerate(invalid.iterrows()):
        t_min = _safe_float(row.get("t_min", 0.0))
        t_max = _safe_float(row.get("t_max", math.nan))
        ax.hlines(idx, t_min, t_max, color="#d9d9d9", linewidth=4)
        for marker in markers:
            value = _safe_float(row.get(marker))
            if np.isfinite(value):
                ax.plot(value, idx, marker="o", markersize=4, label=marker if idx == 0 else None)
        ax.text(t_max if np.isfinite(t_max) else 0.0, idx, f" {row.get('component', '')}", va="center")
    ax.set_title("Window marker timeline")
    ax.set_xlabel("Time (s)")
    ax.set_yticks([])
    ax.grid(True, axis="x", alpha=0.2)
    _legend(ax)


def _plot_fas_comparison(ax: plt.Axes, comparison: dict[str, Any], context: dict[str, Any]) -> None:
    if comparison.get("status") != "OK":
        _missing(ax, "Missing FAS comparison")
        return
    freq = comparison["freq"]
    _loglog(ax, freq, comparison["fas_raw"], "Database raw record", CONCLUSION_COLORS["database_raw"])
    _loglog(ax, freq, comparison["fas_h5"], "Database processed record", CONCLUSION_COLORS["database_processed"])
    _loglog(
        ax,
        freq,
        comparison["fas_rep_h5"],
        "Our reprocessing using database-reported filter",
        CONCLUSION_COLORS["our_database_filter"],
    )
    _loglog(
        ax,
        freq,
        comparison["fas_rep_rec"],
        "Our reprocessing using SNR-recomputed filter",
        CONCLUSION_COLORS["recomputed"],
    )
    _vline(ax, context.get("h5_flc"), "Database-reported f_lc", CONCLUSION_COLORS["database_reported"])
    _vline(ax, context.get("flc_recomputed"), "SNR-recomputed f_lc", CONCLUSION_COLORS["recomputed"])
    ax.set_title("FAS comparison")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _plot_robust_transfer(ax: plt.Axes, comparison: dict[str, Any], context: dict[str, Any]) -> None:
    if comparison.get("status") != "OK":
        _missing(ax, "Missing transfer")
        return
    robust = comparison["robust"]
    freq = robust["freq"]
    ax.semilogx(
        freq,
        robust["h_emp_smooth"],
        color=CONCLUSION_COLORS["empirical"],
        label="Empirical transfer: database raw to database processed",
    )
    ax.semilogx(
        comparison["freq"],
        comparison["gain_h5"],
        color=CONCLUSION_COLORS["database_reported"],
        label="Butterworth gain using database-reported f_lc",
    )
    ax.semilogx(
        comparison["freq"],
        comparison["gain_rec"],
        color=CONCLUSION_COLORS["recomputed"],
        label="Butterworth gain using SNR-recomputed f_lc",
    )
    _vline(ax, context.get("h5_flc"), "Database-reported f_lc", CONCLUSION_COLORS["database_reported"])
    _vline(ax, context.get("flc_recomputed"), "SNR-recomputed f_lc", CONCLUSION_COLORS["recomputed"])
    ax.text(
        0.02,
        0.05,
        "Empirical transfer is computed by this project from database signals;\n"
        "it is not stored in the H5 file. Masked where raw FAS is near zero.",
        transform=ax.transAxes,
        fontsize=8,
    )
    ax.set_title("Robust empirical transfer")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain")
    ax.set_ylim(bottom=0)
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _plot_low_frequency_residual(ax: plt.Axes, comparison: dict[str, Any]) -> None:
    if comparison.get("status") != "OK":
        _missing(ax, "Missing residuals")
        return
    freq = comparison["freq"]
    mask = (freq > 0) & (freq <= 2.0)
    ax.loglog(
        freq[mask],
        comparison["residual_h5_flc"][mask],
        color=CONCLUSION_COLORS["database_reported"],
        label="|Database processed - our reprocessing using database-reported filter|",
    )
    ax.loglog(
        freq[mask],
        comparison["residual_recomputed"][mask],
        color=CONCLUSION_COLORS["recomputed"],
        label="|Database processed - our reprocessing using SNR-recomputed filter|",
    )
    ax.set_title("Low-frequency FAS residual")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude residual")
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _metrics_table(ax: plt.Axes, context: dict[str, Any]) -> None:
    impact = context.get("impact_metrics", pd.DataFrame())
    if not isinstance(impact, pd.DataFrame) or impact.empty:
        _table_on_axis(ax, pd.DataFrame(), "Signal metrics")
        return
    keep = impact[
        (impact["signal_type"].astype(str) == "acc")
        & impact["processing_mode"].astype(str).isin(["reprocess_with_h5_flc", "reprocess_with_recomputed_flc"])
    ].copy()
    if not keep.empty:
        label_map = {
            "reprocess_with_h5_flc": "Our reprocessing using database-reported filter",
            "reprocess_with_recomputed_flc": "Our reprocessing using SNR-recomputed filter",
        }
        keep["Processing mode"] = keep["processing_mode"].map(label_map).fillna(keep["processing_mode"])
        renamed = pd.DataFrame(
            {
                "Processing mode": keep["Processing mode"],
                "RMSE against database processed record": keep["rmse"],
                "Correlation against database processed record": keep["correlation"].map(
                    lambda value: value if np.isfinite(_safe_float(value)) else "Not shown"
                ),
                "Relative peak error": keep["relative_peak_error"],
                "Low-frequency residual energy": keep["residual_low_frequency_energy"],
            }
        )
    else:
        renamed = pd.DataFrame()
    _table_on_axis(ax, renamed, "Acceleration metrics", max_rows=4)


def _mode_summary(ax: plt.Axes) -> None:
    lines = [
        "Processing modes",
        "",
        "Database validation:",
        "  filter_source = h5_reported",
        "",
        "Methodological replication:",
        "  filter_source = snr_recomputed",
        "",
        "Diagnostics:",
        "  SNR, windows, nfft variants",
    ]
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10)


def _key_takeaways(ax: plt.Axes) -> None:
    lines = [
        "Key takeaways",
        "",
        "- Database-reported filters are internally consistent.",
        "- SNR recomputation does not universally reproduce database-reported f_lc.",
        "- Noise-window quality dominates the discrepancy.",
        "- Invalid H5 window metadata is excluded from SNR recomputation.",
        "- Hito 3 uses filter_source = h5_reported.",
    ]
    ax.text(0.02, 0.98, "\n".join(lines), va="top", ha="left", fontsize=10)


def _draw_windows(ax: plt.Axes, metadata: dict[str, Any]) -> None:
    for key, label, color in WINDOW_MARKERS:
        value = _safe_float(metadata.get(key))
        if np.isfinite(value):
            ax.axvline(value, color=color, linestyle="--", linewidth=0.9, label=label)


def _vline(ax: plt.Axes, value: Any, label: str, color: str, linestyle: str = "--") -> None:
    number = _safe_float(value)
    if np.isfinite(number) and number > 0:
        ax.axvline(number, color=color, linestyle=linestyle, linewidth=1.2, label=label)


def _bar_counts(ax: plt.Axes, df: pd.DataFrame, column: str, title: str, *, rotate: bool = False) -> None:
    if df.empty or column not in df:
        _missing(ax, f"Missing {column}")
        return
    counts = df[column].astype(str).value_counts()
    colors = [CLASS_COLORS.get(str(label), "#bdbdbd") for label in counts.index]
    x = np.arange(len(counts))
    ax.bar(x, counts.values, color=colors, edgecolor="#333333")
    ax.set_xticks(x)
    ax.set_xticklabels([_display_label(label) for label in counts.index])
    ax.set_title(title)
    ax.set_ylabel("count")
    ax.grid(axis="y", alpha=0.2)
    if rotate:
        ax.tick_params(axis="x", rotation=35)
        for tick in ax.get_xticklabels():
            tick.set_ha("right")


def _scatter_flc(ax: plt.Axes, df: pd.DataFrame, x_col: str, y_col: str) -> None:
    if df.empty or x_col not in df or y_col not in df:
        _missing(ax, "Missing values")
        return
    x_all = pd.to_numeric(df[x_col], errors="coerce")
    y_all = pd.to_numeric(df[y_col], errors="coerce")
    for cls, group in df.groupby("reviewed_classification", dropna=False):
        x = pd.to_numeric(group[x_col], errors="coerce")
        y = pd.to_numeric(group[y_col], errors="coerce")
        mask = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
        if mask.any():
            ax.scatter(
                x[mask],
                y[mask],
                label=_display_label(cls),
                color=CLASS_COLORS.get(str(cls), "#bdbdbd"),
                edgecolor="#333333",
                alpha=0.9,
            )
    minv = float(np.nanmin([x_all[x_all > 0].min() if (x_all > 0).any() else np.nan, y_all[y_all > 0].min() if (y_all > 0).any() else np.nan]))
    maxv = float(np.nanmax([x_all.max(), y_all.max()]))
    if np.isfinite(minv) and np.isfinite(maxv):
        ax.plot([minv, maxv], [minv, maxv], color="#333333", linestyle=":", linewidth=1.0)
    ax.grid(True, which="both", alpha=0.2)
    _legend(ax)


def _strip_by_class(ax: plt.Axes, df: pd.DataFrame, value_col: str, ylabel: str) -> None:
    if df.empty or value_col not in df:
        _missing(ax, "Missing values")
        return
    classes = list(df["reviewed_classification"].astype(str).dropna().unique())
    for idx, cls in enumerate(classes):
        values = pd.to_numeric(df.loc[df["reviewed_classification"].astype(str) == cls, value_col], errors="coerce").dropna()
        if values.empty:
            continue
        jitter = np.linspace(-0.08, 0.08, len(values)) if len(values) > 1 else np.array([0.0])
        ax.scatter(np.full(len(values), idx) + jitter, values, color=CLASS_COLORS.get(cls, "#bdbdbd"), edgecolor="#333333", alpha=0.9)
        ax.plot([idx - 0.18, idx + 0.18], [values.median(), values.median()], color="#333333", linewidth=1.4)
    ax.set_xticks(range(len(classes)))
    ax.set_xticklabels([_display_label(cls) for cls in classes], rotation=35, ha="right")
    ax.set_ylabel(ylabel)
    ax.set_title(ylabel)
    ax.grid(axis="y", alpha=0.2)


def _finite_component_rows(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["f_lc_H5", "f_lc_recomputed", "Tusable_H5", "Tusable_recomputed", "delta_ln_recomputed_vs_H5"]:
        if col in out:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    return out


def _annotate_noise_metrics(ax: plt.Axes, context: dict[str, Any]) -> None:
    row = context.get("row", {})
    text = f"RMS={_fmt(row.get('noise_rms'))}\nPeak={_fmt(row.get('noise_peak_abs'))}\nNonstat={_fmt(row.get('noise_nonstationarity_index'))}"
    ax.text(0.02, 0.95, text, transform=ax.transAxes, va="top", fontsize=8)


def _annotate_s_metrics(ax: plt.Axes, context: dict[str, Any]) -> None:
    row = context.get("row", {})
    text = f"RMS={_fmt(row.get('s_rms'))}\nPeak={_fmt(row.get('s_peak_abs'))}"
    ax.text(0.02, 0.95, text, transform=ax.transAxes, va="top", fontsize=8)


def _select_audit_flc(audit: pd.DataFrame, method: str, b_value: float, rule: str) -> float:
    match = audit[
        (audit["smoothing_method"].astype(str) == method)
        & (pd.to_numeric(audit["konno_b"], errors="coerce") == float(b_value))
        & (audit["crossing_rule"].astype(str) == rule)
    ]
    if match.empty:
        return math.nan
    return _safe_float(match.iloc[0].get("f_lc_selected"))


def _best_variant_flc(context: dict[str, Any]) -> float:
    audit = context.get("snr_audit", pd.DataFrame())
    if isinstance(audit, pd.DataFrame) and not audit.empty and "error_log_abs" in audit:
        finite = audit[pd.to_numeric(audit["error_log_abs"], errors="coerce").notna()]
        if not finite.empty:
            idx = pd.to_numeric(finite["error_log_abs"], errors="coerce").idxmin()
            return _safe_float(finite.loc[idx, "f_lc_selected"])
    return math.nan


def _table_on_axis(ax: plt.Axes, df: pd.DataFrame, title: str = "", max_rows: int = 5) -> None:
    ax.axis("off")
    ax.set_title(title)
    if df.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return
    display = df.head(max_rows).copy()
    for col in display.columns:
        display[col] = display[col].map(_fmt)
    table = ax.table(cellText=display.values, colLabels=display.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.35)


def _diagram_box(ax: plt.Axes, x: float, y: float, w: float, h: float, text: str, color: str) -> None:
    patch = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.02,rounding_size=0.015",
        linewidth=1.2,
        edgecolor=color,
        facecolor="white",
    )
    ax.add_patch(patch)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=10, weight="bold")


def _loglog(ax: plt.Axes, x: Any, y: Any, label: str, color: str, alpha: float = 1.0) -> None:
    x_arr = _arr(x)
    y_arr = _arr(y)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0) & (y_arr > 0)
    if mask.any():
        ax.loglog(x_arr[mask], y_arr[mask], label=label, color=color, alpha=alpha)


def _semilogx(ax: plt.Axes, x: Any, y: Any, label: str, color: str, alpha: float = 1.0) -> None:
    x_arr = _arr(x)
    y_arr = _arr(y)
    mask = np.isfinite(x_arr) & np.isfinite(y_arr) & (x_arr > 0)
    if mask.any():
        ax.semilogx(x_arr[mask], y_arr[mask], label=label, color=color, alpha=alpha)


def _panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(0.01, 0.98, label, transform=ax.transAxes, va="top", ha="left", fontsize=11, weight="bold")


def _missing(ax: plt.Axes, message: str) -> None:
    ax.text(0.5, 0.5, message, ha="center", va="center", transform=ax.transAxes)
    ax.set_xticks([])
    ax.set_yticks([])


def _legend(ax: plt.Axes) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        unique: dict[str, Any] = {}
        for handle, label in zip(handles, labels, strict=False):
            unique.setdefault(label, handle)
        ax.legend(unique.values(), unique.keys(), loc="best", frameon=False)


def _count_true(df: pd.DataFrame, column: str) -> int:
    if df.empty or column not in df:
        return 0
    return int(df[column].astype(str).str.lower().isin(["true", "1"]).sum())


def _short_flag(column: str) -> str:
    return column.replace("_flag", "").replace("_", "\n")


def _display_label(value: Any) -> str:
    text = str(value)
    return DISPLAY_LABELS.get(text, text.replace("_", "\n").title())


def _read_optional_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def _arr(value: Any) -> np.ndarray:
    if value is None:
        return np.array([], dtype=float)
    return np.asarray(value, dtype=float)


def _row_float(row: pd.Series, key: str, fallback: Any) -> float:
    if isinstance(row, pd.Series) and key in row:
        number = _safe_float(row.get(key))
        if np.isfinite(number):
            return number
    return _safe_float(fallback)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _finite(value: Any) -> bool:
    return bool(np.isfinite(_safe_float(value)))


def _fmt(value: Any) -> str:
    number = _safe_float(value)
    if np.isfinite(number):
        return f"{number:.3g}"
    text = "" if value is None else str(value)
    return "" if text.lower() == "nan" else text
