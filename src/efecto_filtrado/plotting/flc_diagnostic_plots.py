"""Figuras para diagnostico de seleccion de frecuencia low-cut."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_snr_variants_by_component(
    base_curves: dict[str, dict[str, Any]],
    reference_values: pd.DataFrame,
    selection_variants: pd.DataFrame,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot raw/smoothed SNR and selected low-cut references."""
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True, constrained_layout=True)
    fig.suptitle("SNR y variantes principales de f_lc")
    for ax, component in zip(axes, ["N", "E", "Z"], strict=True):
        curve = base_curves.get(component, {})
        freq = curve.get("freq", np.array([]))
        if len(freq):
            ax.semilogx(freq[1:], curve.get("snr_raw", np.array([]))[1:], label="SNR sin suavizar", alpha=0.45)
            ax.semilogx(freq[1:], curve.get("snr_smoothed", np.array([]))[1:], label="SNR suavizado b=20")
        ax.axhline(3.0, color="black", linestyle=":", linewidth=0.9, label="SNR=3")
        _axvline_if_finite(ax, _reference(reference_values, component, "h5_metadata"), "f_lc H5", "tab:red")
        _axvline_if_finite(ax, _reference(reference_values, component, "hito2_recomputed"), "f_lc Hito 2", "tab:purple")
        primary = selection_variants[
            (selection_variants["component"] == component)
            & (selection_variants["snr_threshold"] == 3.0)
            & (selection_variants["konno_b"] == 20.0)
            & (selection_variants["taper"] == "none")
            & (selection_variants["zero_padding"] == "none")
            & (selection_variants["fas_normalization"] == "raw_fft_amplitude")
            & (selection_variants["status"] == "OK")
        ]
        for _, row in primary.drop_duplicates("crossing_rule").iterrows():
            _axvline_if_finite(ax, row["selected_flc"], row["crossing_rule"], "tab:green", alpha=0.35)
        ax.set_title(f"Componente {component}")
        ax.set_ylabel("SNR")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best", fontsize="small")
    axes[-1].set_xlabel("Frecuencia (Hz)")
    _save(fig, output_png, output_pdf)


def plot_flc_sensitivity_heatmap(
    selection_variants: pd.DataFrame,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot selected f_lc sensitivity across b, component, rule and smoothing option."""
    subset = selection_variants[
        (selection_variants["snr_threshold"] == 3.0)
        & (selection_variants["taper"] == "none")
        & (selection_variants["zero_padding"] == "none")
        & (selection_variants["fas_normalization"] == "raw_fft_amplitude")
    ].copy()
    if subset.empty:
        subset = selection_variants.copy()
    subset["column"] = (
        subset["component"].astype(str)
        + "|"
        + subset["crossing_rule"].astype(str).str.replace("_", "\n")
        + "|smooth="
        + subset["use_smoothed_snr"].astype(str)
    )
    pivot = subset.pivot_table(index="konno_b", columns="column", values="selected_flc", aggfunc="first")
    fig, ax = plt.subplots(figsize=(max(10, 0.45 * len(pivot.columns)), 5), constrained_layout=True)
    data = pivot.to_numpy(dtype=float)
    image = ax.imshow(data, aspect="auto", interpolation="nearest")
    ax.set_yticks(np.arange(len(pivot.index)), labels=[str(item) for item in pivot.index])
    ax.set_xticks(np.arange(len(pivot.columns)), labels=list(pivot.columns), rotation=90, fontsize=7)
    ax.set_ylabel("Konno-Ohmachi b")
    ax.set_title("Sensibilidad de f_lc")
    fig.colorbar(image, ax=ax, label="f_lc seleccionado (Hz)")
    _save(fig, output_png, output_pdf)


def plot_frequency_grid_near_h5_flc(
    grid_check: pd.DataFrame,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot closest frequency-grid values around the H5 low-cut."""
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    for component in ["N", "E", "Z"]:
        rows = grid_check[grid_check["component"] == component]
        if rows.empty:
            continue
        ax.scatter(rows["closest_frequency_in_grid"], [component] * len(rows), label=component)
    for target in sorted(grid_check["target_flc_h5"].dropna().unique()):
        ax.axvline(target, color="tab:red", linestyle="--", alpha=0.8, label=f"H5 {target:.6g} Hz")
    ax.set_xlabel("Frecuencia cercana en grilla (Hz)")
    ax.set_title("Grillas FFT cerca de f_lc H5")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best", fontsize="small")
    _save(fig, output_png, output_pdf)


def plot_common_flc_hypotheses(
    common_hypotheses: pd.DataFrame,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot f_lc hypotheses against common H5 value."""
    summary = common_hypotheses.groupby("hypothesis", as_index=False)["hypothesis_flc"].first()
    fig, ax = plt.subplots(figsize=(10, 5), constrained_layout=True)
    ax.bar(summary["hypothesis"], summary["hypothesis_flc"], color="tab:blue", alpha=0.75)
    h5_values = common_hypotheses["h5_flc"].dropna().unique()
    for value in h5_values:
        ax.axhline(value, color="tab:red", linestyle="--", label=f"H5 {value:.6g} Hz")
    ax.set_ylabel("f_lc (Hz)")
    ax.set_title("Hipotesis de f_lc comun")
    ax.tick_params(axis="x", rotation=45)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="best")
    _save(fig, output_png, output_pdf)


def plot_h5_vs_recomputed_flc_scatter(
    summary: pd.DataFrame,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Scatter H5 f_lc against recomputed f_lc by component."""
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    values = []
    for component, color in zip(["N", "E", "Z"], ["tab:blue", "tab:orange", "tab:green"], strict=True):
        x = pd.to_numeric(summary.get(f"f_lc_{component}_h5"), errors="coerce")
        y = pd.to_numeric(summary.get(f"f_lc_{component}_recomputed"), errors="coerce")
        mask = x.notna() & y.notna() & (x > 0) & (y > 0)
        if mask.any():
            ax.scatter(x[mask], y[mask], label=component, color=color, alpha=0.75)
            values.extend(x[mask].tolist())
            values.extend(y[mask].tolist())
    if values:
        lower = min(values) * 0.8
        upper = max(values) * 1.2
        ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", linewidth=0.9, label="1:1")
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("f_lc H5 (Hz)")
    ax.set_ylabel("f_lc recalculado (Hz)")
    ax.set_title("f_lc H5 vs recalculado")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    _save(fig, output_png, output_pdf)


def plot_delta_ln_flc_by_component(
    summary: pd.DataFrame,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Boxplot of ln(f_lc_recomputed / f_lc_h5) by component."""
    data = []
    labels = []
    for component in ["N", "E", "Z"]:
        values = pd.to_numeric(summary.get(f"delta_ln_recomputed_vs_h5_{component}"), errors="coerce").dropna()
        if not values.empty:
            data.append(values.to_numpy(dtype=float))
            labels.append(component)
    fig, ax = plt.subplots(figsize=(7, 5), constrained_layout=True)
    if data:
        ax.boxplot(data, labels=labels, showmeans=True)
        for index, values in enumerate(data, start=1):
            ax.scatter(np.full_like(values, index, dtype=float), values, color="tab:blue", alpha=0.45, s=18)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    ax.set_ylabel("ln(f_lc recalculado / f_lc H5)")
    ax.set_title("Diferencias logaritmicas por componente")
    ax.grid(True, axis="y", alpha=0.25)
    _save(fig, output_png, output_pdf)


def plot_common_flc_frequency(
    aggregate_summary: dict[str, Any],
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Bar plot for common f_lc and next-power grid frequencies."""
    labels = ["H5 comun", "Flatfile comun", "H5 en grilla next pow2"]
    values = [
        float(aggregate_summary.get("h5_common_flc_percent", 0.0)),
        float(aggregate_summary.get("flatfile_common_flc_percent", 0.0)),
        float(aggregate_summary.get("h5_flc_on_grid_next_power_of_two_all_components_percent", 0.0)),
    ]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.bar(labels, values, color=["tab:blue", "tab:orange", "tab:green"], alpha=0.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Porcentaje de registros (%)")
    ax.set_title("Frecuencia de f_lc comun y grilla FFT")
    ax.grid(True, axis="y", alpha=0.25)
    _save(fig, output_png, output_pdf)


def plot_grid_match_by_padding_mode(
    aggregate_summary: dict[str, Any],
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Bar plot for exact grid matches by padding mode."""
    modes = ["none", "next_power_of_two", "double_length"]
    values = [
        float(aggregate_summary.get(f"h5_flc_on_grid_{mode}_all_components_percent", 0.0))
        for mode in modes
    ]
    fig, ax = plt.subplots(figsize=(8, 5), constrained_layout=True)
    ax.bar(modes, values, color="tab:purple", alpha=0.8)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Porcentaje de registros (%)")
    ax.set_title("Match exacto de f_lc H5 con grilla FFT")
    ax.grid(True, axis="y", alpha=0.25)
    _save(fig, output_png, output_pdf)


def plot_flc_h5_flatfile_consistency(
    summary: pd.DataFrame,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Scatter flatfile low-cut values against H5 low-cut values."""
    fig, ax = plt.subplots(figsize=(7, 6), constrained_layout=True)
    values = []
    for component, color in zip(["N", "E", "Z"], ["tab:blue", "tab:orange", "tab:green"], strict=True):
        x = pd.to_numeric(summary.get(f"f_lc_{component}_h5"), errors="coerce")
        y = pd.to_numeric(summary.get(f"f_lc_{component}_flatfile"), errors="coerce")
        mask = x.notna() & y.notna() & (x > 0) & (y > 0)
        if mask.any():
            ax.scatter(x[mask], y[mask], label=component, color=color, alpha=0.75)
            values.extend(x[mask].tolist())
            values.extend(y[mask].tolist())
    if values:
        lower = min(values) * 0.8
        upper = max(values) * 1.2
        ax.plot([lower, upper], [lower, upper], color="black", linestyle="--", linewidth=0.9, label="1:1")
        ax.set_xscale("log")
        ax.set_yscale("log")
    ax.set_xlabel("f_lc H5 (Hz)")
    ax.set_ylabel("f_lc flatfile (Hz)")
    ax.set_title("Consistencia H5 vs flatfile")
    ax.grid(True, which="both", alpha=0.25)
    ax.legend(loc="best")
    _save(fig, output_png, output_pdf)


def _reference(reference_values: pd.DataFrame, component: str, source: str) -> float:
    rows = reference_values[(reference_values["component"] == component) & (reference_values["source"] == source)]
    if rows.empty:
        return np.nan
    return float(rows.iloc[0]["flc_hz"])


def _axvline_if_finite(ax, value: Any, label: str, color: str, alpha: float = 0.8) -> None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return
    if np.isfinite(number):
        ax.axvline(number, color=color, linestyle="--", alpha=alpha, linewidth=0.9, label=label)


def _save(fig, output_png: str | Path, output_pdf: str | Path) -> None:
    png = Path(output_png)
    pdf = Path(output_pdf)
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
