"""Plotting helpers for integrated processing audit outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from efecto_filtrado.processing.filters import butterworth_bandpass_gain


WINDOW_MARKERS = [
    ("NoiseStart", "#666666"),
    ("tP_rec", "#1f77b4"),
    ("tS_rec", "#ff7f0e"),
    ("S_end", "#2ca02c"),
    ("CodaStart", "#9467bd"),
    ("CodaEnd", "#8c564b"),
]


def make_component_audit_figures(context: dict[str, Any], output_dir: str | Path) -> list[Path]:
    """Create the standard integrated-audit figure set for one component."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    component = context.get("component", "")
    specs = [
        (f"raw_acc_windows_{component}", plot_raw_acc_windows),
        (f"window_zoom_{component}", plot_window_zoom),
        (f"fas_noise_s_signal_{component}", plot_fas_noise_s_signal),
        (f"snr_smoothing_comparison_{component}", plot_snr_smoothing_comparison),
        (f"local_snr_near_h5_{component}", plot_local_snr_near_h5),
        (f"empirical_transfer_{component}", plot_empirical_transfer),
        (f"processed_signal_comparison_{component}", plot_processed_signal_comparison),
        (f"displacement_baseline_{component}", plot_displacement_baseline),
        (f"filter_gain_{component}", plot_filter_gain),
        (f"summary_dashboard_{component}", plot_summary_dashboard),
    ]
    written: list[Path] = []
    for stem, func in specs:
        fig = func(context)
        written.extend(_save_figure(fig, directory / stem))
        plt.close(fig)
    return written


def plot_raw_acc_windows(context: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(11, 3.2))
    time = _arr(context.get("time"))
    acc = _arr(context.get("acc_raw"))
    if time.size and acc.size:
        ax.plot(time, acc, color="black", linewidth=0.7)
        _draw_markers(ax, context.get("metadata", {}))
    else:
        _failed_axis(ax, context)
    ax.set_title(f"{context.get('RecordID')} {context.get('component')} raw acceleration and H5 windows")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("acc")
    _legend_if_any(ax, loc="upper right")
    fig.tight_layout()
    return fig


def plot_window_zoom(context: dict[str, Any]) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=False)
    time = _arr(context.get("time"))
    acc = _arr(context.get("acc_raw"))
    metadata = context.get("metadata", {})
    for ax, title, start_key, end_key in [
        (axes[0], "Noise window", "NoiseStart", "tP_rec"),
        (axes[1], "S window", "tS_rec", "S_end"),
    ]:
        start = _flt(metadata.get(start_key))
        end = _flt(metadata.get(end_key))
        if time.size and np.isfinite(start) and np.isfinite(end):
            mask = (time >= start) & (time <= end)
            ax.plot(time[mask], acc[mask], color="black", linewidth=0.8)
            rms = _rms(acc[mask])
            peak = _peak(acc[mask])
            ax.text(0.01, 0.90, f"RMS={rms:.3g}  peak={peak:.3g}", transform=ax.transAxes, fontsize=8)
        else:
            _failed_axis(ax, context)
        ax.set_title(title)
        ax.set_ylabel("acc")
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def plot_fas_noise_s_signal(context: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    _loglog(ax, context.get("freq_noise"), context.get("fas_noise"), "FAS noise")
    _loglog(ax, context.get("freq_s"), context.get("fas_s"), "FAS S")
    _loglog(ax, context.get("fas_raw_freq"), context.get("fas_raw"), "FAS raw", alpha=0.6)
    ax.set_title(f"{context.get('RecordID')} {context.get('component')} FAS")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Amplitude")
    _legend_if_any(ax)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_snr_smoothing_comparison(context: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    _semilogx(ax, context.get("freq_snr"), context.get("snr_raw"), "SNR raw", color="#999999")
    curves = context.get("snr_curves", {})
    for key, label, color in [
        ("smooth_ratio_b20", "smooth_ratio b=20", "#1f77b4"),
        ("ratio_of_smoothed_fas_b20", "ratio smoothed FAS b=20", "#ff7f0e"),
        ("smooth_ratio_b10", "smooth_ratio b=10", "#2ca02c"),
        ("smooth_ratio_b40", "smooth_ratio b=40", "#d62728"),
    ]:
        if key in curves:
            _semilogx(ax, curves[key]["freq"], curves[key]["snr"], label, color=color)
    ax.axhline(3.0, color="black", linestyle=":", linewidth=1.0, label="SNR=3")
    _vline(ax, context.get("h5_flc"), "f_lc H5", "#d62728")
    _vline(ax, context.get("flc_recomputed"), "f_lc recomputed", "#1f77b4")
    ax.set_title(f"{context.get('RecordID')} {context.get('component')} SNR smoothing")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SNR")
    ax.set_ylim(bottom=0)
    _legend_if_any(ax)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_local_snr_near_h5(context: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    table = context.get("local_snr_table", pd.DataFrame())
    if isinstance(table, pd.DataFrame) and not table.empty:
        ax.plot(table["frequency_hz"], table["SNR_raw"], marker=".", label="raw")
        ax.plot(table["frequency_hz"], table["SNR_smooth_ratio_b20"], marker=".", label="smooth ratio b=20")
        ax.plot(
            table["frequency_hz"],
            table["SNR_ratio_of_smoothed_fas_b20"],
            marker=".",
            label="ratio smoothed FAS b=20",
        )
        ax.axhline(3.0, color="black", linestyle=":", linewidth=1.0)
        _vline(ax, context.get("h5_flc"), "f_lc H5", "#d62728")
        _vline(ax, context.get("flc_recomputed"), "f_lc recomputed", "#1f77b4")
    else:
        _failed_axis(ax, context)
    ax.set_title("Local SNR around H5 f_lc")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("SNR")
    _legend_if_any(ax)
    fig.tight_layout()
    return fig


def plot_empirical_transfer(context: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    transfer = context.get("empirical_transfer", pd.DataFrame())
    if isinstance(transfer, pd.DataFrame) and not transfer.empty:
        ax.semilogx(transfer["frequency_hz"], transfer["H_empirical"], label="H empirical", color="black")
        ax.semilogx(transfer["frequency_hz"], transfer["butterworth_gain_h5_flc"], label="BW H5 f_lc")
        ax.semilogx(transfer["frequency_hz"], transfer["butterworth_gain_recomputed_flc"], label="BW recomputed f_lc")
        _vline(ax, context.get("h5_flc"), "f_lc H5", "#d62728")
        _vline(ax, context.get("flc_recomputed"), "f_lc recomputed", "#1f77b4")
    else:
        _failed_axis(ax, context)
    ax.set_title("Empirical raw -> H5 processed transfer")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain")
    ax.set_ylim(bottom=0)
    _legend_if_any(ax)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_processed_signal_comparison(context: dict[str, Any]) -> plt.Figure:
    fig, axes = plt.subplots(2, 1, figsize=(11, 5), sharex=True)
    time = _arr(context.get("time"))
    h5 = context.get("h5_processed_acc", {})
    h5_t = _arr(h5.get("time"))
    h5_y = _arr(h5.get("values"))
    rep_h5 = context.get("reprocessed_h5_flc", {})
    rep_rec = context.get("reprocessed_recomputed_flc", {})
    if h5_t.size:
        axes[0].plot(h5_t, h5_y, color="black", linewidth=0.8, label="H5 processed acc")
    if time.size and rep_h5:
        axes[0].plot(time, rep_h5.get("acc", []), linewidth=0.8, label="reprocessed H5 f_lc")
    if time.size and rep_rec:
        axes[0].plot(time, rep_rec.get("acc", []), linewidth=0.8, label="reprocessed recomputed f_lc")
    if time.size and h5_t.size and rep_rec:
        interp = np.interp(time, h5_t, h5_y, left=np.nan, right=np.nan)
        axes[1].plot(time, interp - _arr(rep_rec.get("acc")), color="#d62728", linewidth=0.7, label="H5 - recomputed")
    axes[0].set_title("Processed acceleration comparison")
    _legend_if_any(axes[0])
    axes[1].set_title("Residual")
    axes[1].set_xlabel("Time (s)")
    for ax in axes:
        ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_displacement_baseline(context: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4))
    time = _arr(context.get("time"))
    for key, label in [
        ("disp_raw", "integrated before baseline"),
        ("poly_disp", "polynomial fit"),
        ("disp_corrected", "corrected displacement"),
    ]:
        values = _arr(context.get(key))
        if time.size and values.size:
            ax.plot(time, values, linewidth=0.8, label=label)
    h5 = context.get("h5_processed_dis", {})
    if h5:
        ax.plot(_arr(h5.get("time")), _arr(h5.get("values")), color="black", linewidth=0.8, label="H5 displacement")
    ax.set_title("Baseline/displacement audit")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("dis")
    _legend_if_any(ax)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig


def plot_filter_gain(context: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(8, 4))
    fhc = _flt(context.get("fhc"))
    dt = _flt(context.get("dt"))
    if np.isfinite(fhc) and np.isfinite(dt) and dt > 0:
        freq = np.linspace(0.001, min(fhc * 1.5, 0.5 / dt), 1000)
        for key, label, color in [
            ("h5_flc", "H5 f_lc", "#d62728"),
            ("flc_recomputed", "recomputed f_lc", "#1f77b4"),
            ("best_variant_flc", "best variant f_lc", "#2ca02c"),
        ]:
            flc = _flt(context.get(key))
            if np.isfinite(flc):
                ax.semilogx(freq, butterworth_bandpass_gain(freq, flc, fhc, order=int(context.get("filter_order", 4))), label=label, color=color)
    else:
        _failed_axis(ax, context)
    ax.set_title("Filter gain")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Gain")
    _legend_if_any(ax)
    ax.grid(True, which="both", alpha=0.25)
    fig.tight_layout()
    return fig


def plot_summary_dashboard(context: dict[str, Any]) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    time = _arr(context.get("time"))
    acc = _arr(context.get("acc_raw"))
    if time.size and acc.size:
        axes[0, 0].plot(time, acc, color="black", linewidth=0.5)
        _draw_markers(axes[0, 0], context.get("metadata", {}))
    _semilogx(axes[0, 1], context.get("freq_snr"), context.get("snr_smoothed"), "SNR b=20")
    axes[0, 1].axhline(3.0, color="black", linestyle=":")
    transfer = context.get("empirical_transfer", pd.DataFrame())
    if isinstance(transfer, pd.DataFrame) and not transfer.empty:
        axes[1, 0].semilogx(transfer["frequency_hz"], transfer["H_empirical"], color="black", label="H empirical")
        axes[1, 0].semilogx(transfer["frequency_hz"], transfer["butterworth_gain_h5_flc"], label="BW H5")
    time_values = _arr(context.get("time"))
    disp = _arr(context.get("disp_corrected"))
    if time_values.size and disp.size:
        axes[1, 1].plot(time_values, disp, linewidth=0.7, label="corrected dis")
    titles = ["Raw/windows", "SNR", "Transfer", "Displacement"]
    for ax, title in zip(axes.ravel(), titles, strict=False):
        ax.set_title(title)
        ax.grid(True, alpha=0.25)
        _legend_if_any(ax)
    fig.suptitle(f"{context.get('RecordID')} {context.get('component')} audit dashboard")
    fig.tight_layout()
    return fig


def _save_figure(fig: plt.Figure, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    for path in paths:
        fig.savefig(path, dpi=160)
    return paths


def _legend_if_any(ax: plt.Axes, loc: str | None = None) -> None:
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        kwargs = {"fontsize": 7}
        if loc is not None:
            kwargs["loc"] = loc
        ax.legend(**kwargs)


def _draw_markers(ax: plt.Axes, metadata: dict[str, Any]) -> None:
    for label, color in WINDOW_MARKERS:
        value = _flt(metadata.get(label))
        if np.isfinite(value):
            ax.axvline(value, color=color, linestyle="--", linewidth=0.8, label=label)


def _loglog(ax: plt.Axes, x: Any, y: Any, label: str, **kwargs: Any) -> None:
    x_arr = _arr(x)
    y_arr = _arr(y)
    mask = (x_arr > 0) & (y_arr > 0) & np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.any():
        ax.loglog(x_arr[mask], y_arr[mask], label=label, linewidth=0.8, **kwargs)


def _semilogx(ax: plt.Axes, x: Any, y: Any, label: str, **kwargs: Any) -> None:
    x_arr = _arr(x)
    y_arr = _arr(y)
    mask = (x_arr > 0) & np.isfinite(x_arr) & np.isfinite(y_arr)
    if mask.any():
        ax.semilogx(x_arr[mask], y_arr[mask], label=label, linewidth=0.8, **kwargs)


def _vline(ax: plt.Axes, value: Any, label: str, color: str) -> None:
    number = _flt(value)
    if np.isfinite(number):
        ax.axvline(number, color=color, linestyle="--", linewidth=0.9, label=label)


def _failed_axis(ax: plt.Axes, context: dict[str, Any]) -> None:
    ax.text(0.5, 0.5, str(context.get("status", "No data")), ha="center", va="center", transform=ax.transAxes)


def _arr(value: Any) -> np.ndarray:
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _flt(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def _rms(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if values.size else np.nan


def _peak(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(np.max(np.abs(values))) if values.size else np.nan
