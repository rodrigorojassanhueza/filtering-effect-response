"""Generate PPT-ready figures for the full project progress report."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from textwrap import fill
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io.h5_reader import get_h5_record_summary, read_h5_signal
from filtering_effect.processing.fas import compute_fas
from filtering_effect.processing.snr import compute_snr
from filtering_effect.processing.windows import get_windows_from_h5_metadata, slice_signal_by_time


OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "33_project_advance_ppt_figures"
FIGURE_DPI = 220
DELTA_THRESHOLD = 0.10
CLASSIC_ETA = 0.80
SNR_THRESHOLD = 3.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _project_path(args.output_dir)
    figures_dir = output_dir / "figures"
    data_dir = output_dir / "data"
    figures_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    _set_style()
    generated: list[dict[str, Any]] = []
    generated.append(_plot_pga_reproduction(figures_dir / "01_validation_pga_reproduction.png"))
    generated.append(_plot_tm_fix(figures_dir / "02_tm_fix_effect.png"))
    generated.append(_plot_category_distribution(figures_dir / "03_discrepancy_categories.png"))
    generated.append(_plot_waveform_example(figures_dir / "04_waveform_reproduction_example.png"))
    generated.append(_plot_psa_reproduction(figures_dir / "05_psa_reproduction.png"))
    generated.append(_plot_spectral_error_vs_period(figures_dir / "06_spectral_error_vs_period.png"))
    generated.append(_plot_database_flc(figures_dir / "07_database_flc_vs_mw.png"))
    generated.append(_plot_restricted_flc(figures_dir / "08_restricted_flc_vs_mw.png"))
    generated.append(_plot_flc_ours_vs_h5(figures_dir / "09_flc_ours_vs_h5.png"))
    generated.append(_plot_fhc_ours_vs_h5(figures_dir / "10_fhc_ours_vs_h5.png"))
    generated.append(_plot_solver_backbone(figures_dir / "11_solver_backbone_eh.png"))
    generated.append(_plot_damiani_selection(figures_dir / "12_damiani_selection_overview.png"))
    generated.append(_plot_response_loss_eta(figures_dir / "13_response_loss_vs_eta.png"))
    generated.append(_plot_classic_bias(figures_dir / "14_classic_limit_bias.png"))
    generated.append(_plot_lambda_c(figures_dir / "15_lambda_c_excess.png"))
    generated.append(_plot_ductility_loss(figures_dir / "16_ductility_vs_response_loss.png"))
    generated.append(_plot_computational_health(figures_dir / "17_computational_health.png"))
    generated.append(_plot_record_appendix(figures_dir / "18_record_chRID000231_summary.png"))
    generated.append(_plot_record_fas_psa_comparison(figures_dir / "19_record_chRID000231_fas_psa_h5_vs_own.png"))
    generated.append(_plot_selected_records_snr_percentiles(figures_dir / "20_selected_records_snr_percentiles.png", data_dir, config))
    generated.append(_plot_snr_percentiles_by_mw_bin(figures_dir / "21_snr_percentiles_by_mw_bin.png", data_dir, config))

    manifest = pd.DataFrame(generated)
    manifest.to_csv(output_dir / "manifest.csv", index=False)
    _write_captions(output_dir / "captions.md", generated)
    _write_summary(output_dir / "README.md", generated)
    _write_json(output_dir / "run_summary.json", {"created_utc": datetime.now(UTC).isoformat(), "figures": generated})
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=None,
        input_paths=_input_paths(),
    )
    print(f"Done. PPT-ready figures written to: {output_dir}")


def _plot_pga_reproduction(path: Path) -> dict[str, Any]:
    frames = []
    for component in ["E", "N", "Z"]:
        frame = pd.read_csv(_project_path(f"outputs/17_hito_3d_validation_report/figures/csv/scatter_PGA_{component}.csv"))
        frame["component"] = component
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    figure, axis = plt.subplots(figsize=(7.2, 6.0))
    colors = {"E": "#0072B2", "N": "#009E73", "Z": "#CC79A7"}
    for component, component_data in data.groupby("component"):
        axis.scatter(
            component_data["flatfile_value"],
            component_data["recomputed_converted"],
            s=30,
            alpha=0.70,
            color=colors[component],
            label=f"Component {component}",
            edgecolor="white",
            linewidth=0.25,
        )
    _identity_line(axis, data["flatfile_value"], data["recomputed_converted"])
    median_error = float(pd.to_numeric(data["error_pct"], errors="coerce").abs().median())
    axis.text(0.05, 0.92, f"median |error| = {median_error:.2f}%", transform=axis.transAxes, fontsize=11)
    axis.set_xlabel(r"$\mathrm{PGA}_{\mathrm{base}}$ [g]")
    axis.set_ylabel(r"$\mathrm{PGA}_{\mathrm{recalc}}$ [g]")
    axis.set_title("Validation of intensities: PGA")
    axis.legend(frameon=False, loc="lower right")
    _finish_figure(figure, path)
    return _figure_row(path, "Validation PGA", "Reproduction of PGA base vs recomputed for horizontal components and vertical.")


def _plot_tm_fix(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/17_hito_3d_validation_report/figures/csv/fix_tm_before_after.csv"))
    before = pd.to_numeric(data["before_error_pct"], errors="coerce").abs()
    after = pd.to_numeric(data["after_error_pct"], errors="coerce").abs()
    figure, axis = plt.subplots(figsize=(7.2, 5.4))
    box = axis.boxplot([before.dropna(), after.dropna()], tick_labels=["antes", "after"], patch_artist=True, widths=0.50)
    for patch, color in zip(box["boxes"], ["#D55E00", "#009E73"], strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.35)
    jitter = np.random.default_rng(12345)
    axis.scatter(1 + jitter.normal(0, 0.025, len(before)), before, s=18, alpha=0.30, color="#D55E00")
    axis.scatter(2 + jitter.normal(0, 0.025, len(after)), after, s=18, alpha=0.30, color="#009E73")
    axis.set_yscale("log")
    axis.set_ylabel(r"$|e(T_m)|$ [%]")
    axis.set_title(r"Correction of the calculation of $T_m$")
    axis.text(
        0.05,
        0.92,
        f"median before = {before.median():.2f}%\nmedian after = {after.median():.2f}%",
        transform=axis.transAxes,
        fontsize=11,
    )
    _finish_figure(figure, path)
    return _figure_row(path, r"Correction $T_m$", r"Impacto of restringir the calculation of $T_m$ to the range of frequency standard.")


def _plot_category_distribution(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/17_hito_3d_validation_report/figures/csv/category_distribution.csv"))
    data = data.sort_values("n", ascending=True)
    labels = [_pretty_category(value) for value in data["primary_category"]]
    figure, axis = plt.subplots(figsize=(8.0, 5.4))
    axis.barh(labels, data["n"], color="#4C78A8")
    axis.set_xlabel("n components")
    axis.set_title("Diagnostic of discrepancias")
    for row_index, count in enumerate(data["n"]):
        axis.text(float(count) + 0.4, row_index, str(int(count)), va="center")
    _finish_figure(figure, path)
    return _figure_row(path, "Categorys of discrepancia", "Distribution of causas diagnosticadas tras the validation of the processing.")


def _plot_waveform_example(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/17_hito_3d_validation_report/figures/visual_check/csv/chRID000042_bien_reproducido_waveforms.csv"))
    figure, axes = plt.subplots(3, 1, figsize=(9.2, 6.8), sharex=True)
    signal_order = [("acc_g", r"$a(t)$ [g]"), ("vel_cms", r"$v(t)$ [cm/s]"), ("dis_cm", r"$d(t)$ [cm]")]
    colors = {"E": "#0072B2", "N": "#009E73", "Z": "#CC79A7"}
    for axis, (signal_name, ylabel) in zip(axes, signal_order, strict=True):
        signal_data = data[data["signal"] == signal_name]
        for component, component_data in signal_data.groupby("component"):
            axis.plot(component_data["time_s"], component_data["value"], linewidth=0.9, color=colors[component], label=component)
        axis.set_ylabel(ylabel)
        axis.grid(True, alpha=0.25)
    axes[0].set_title("Case visual bien reproducido: chRID000042")
    axes[-1].set_xlabel(r"$t$ [s]")
    axes[0].legend(frameon=False, ncol=3, loc="upper right")
    _finish_figure(figure, path)
    return _figure_row(path, "Case reproducido", "Ejemplo of trazas processeds coherentes in acceleration, velocity and displacement.")


def _plot_psa_reproduction(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/18_hito_3e_h5_arrival_compliance/figures/csv/scatter_PSa.csv"))
    data = data[data["filter_order"] == 4].copy()
    data = data[(data["flatfile_psa"] > 0) & (data["recomputed_psa"] > 0)]
    figure, axis = plt.subplots(figsize=(7.2, 6.0))
    scatter = axis.scatter(
        data["flatfile_psa"],
        data["recomputed_psa"],
        c=data["period"],
        cmap="viridis",
        s=13,
        alpha=0.42,
        edgecolor="none",
    )
    _identity_line(axis, data["flatfile_psa"], data["recomputed_psa"])
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(r"$\mathrm{PSa}_{\mathrm{base}}(T_n)$ [g]")
    axis.set_ylabel(r"$\mathrm{PSa}_{\mathrm{recalc}}(T_n)$ [g]")
    axis.set_title(r"Validation espectral $\mathrm{PSa}(T_n)$")
    _add_right_colorbar(figure, scatter, r"$T_n$ [s]")
    figure.subplots_adjust(left=0.12, right=0.86, bottom=0.13, top=0.90)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, r"Validation $\mathrm{PSa}$", r"Comparison base vs recalculation for $\mathrm{PSa}(T_n)$ using order 4.")


def _plot_spectral_error_vs_period(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/18_hito_3e_h5_arrival_compliance/figures/csv/error_vs_Tn.csv"))
    figure, axis = plt.subplots(figsize=(7.6, 5.4))
    colors = {4: "#0072B2", 8: "#D55E00"}
    for filter_order, order_data in data.groupby("filter_order"):
        order_data = order_data.sort_values("period")
        axis.plot(
            order_data["period"],
            order_data["error_pct_median"],
            marker="o",
            linewidth=2.0,
            color=colors.get(int(filter_order), "#333333"),
            label=f"orden {int(filter_order)}",
        )
    axis.axhline(10.0, color="#D55E00", linestyle="--", linewidth=1.1)
    axis.set_xscale("log")
    axis.set_xlabel(r"$T_n$ [s]")
    axis.set_ylabel(r"median $|e_{\mathrm{PSa}}|$ [%]")
    axis.set_title("Error espectral by period")
    axis.legend(frameon=False)
    _finish_figure(figure, path)
    return _figure_row(path, r"Error vs $T_n$", r"Error median of $\mathrm{PSa}$ by period structurel and orden of filter.")


def _plot_database_flc(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/27_flc_database_all_records/figures/csv/fig_flc_database_vs_mw_all_records.csv"))
    data = data[(data["f_lc_database_hz"] > 0) & data["Mw_plot"].notna()].copy()
    figure, axis = plt.subplots(figsize=(8.0, 5.5))
    source_colors = _tectonic_type_colors()
    source_order = ["Interface", "Inslab", "ShallowCrust", "OuterRise"]
    plot_style = {
        "Interface": {"size": 7, "alpha": 0.18, "zorder": 2},
        "Inslab": {"size": 7, "alpha": 0.18, "zorder": 2},
        "ShallowCrust": {"size": 9, "alpha": 0.28, "zorder": 3},
        "OuterRise": {"size": 11, "alpha": 0.40, "zorder": 4},
    }
    for tectonic_type in source_order:
        subset = data[data["TectonicType"] == tectonic_type]
        if subset.empty:
            continue
        style = plot_style[tectonic_type]
        axis.scatter(
            subset["Mw_plot"],
            subset["f_lc_database_hz"],
            s=style["size"],
            alpha=style["alpha"],
            color=source_colors.get(tectonic_type, "#777777"),
            edgecolor="none",
            rasterized=True,
            zorder=style["zorder"],
            label=f"{_tectonic_label(tectonic_type)} (n={len(subset):,})",
        )
    axis.set_yscale("log")
    axis.set_xlabel(r"$M_w$")
    axis.set_ylabel(r"$f_{\mathrm{lc},\mathrm{DB}}$ [Hz]")
    axis.set_title(r"$f_{\mathrm{lc}}$ reported by seismic-source type")
    legend = axis.legend(title="Tipo of source", frameon=False, markerscale=2.4, loc="upper right")
    for handle in legend.legend_handles:
        handle.set_alpha(1.0)
    _finish_figure(figure, path)
    return _figure_row(path, r"$f_{\mathrm{lc}}$ global by source", r"Distribution global of the low-cut reported by the base against magnitude and seismic-source type.")


def _plot_restricted_flc(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/22_hito_3e1_flc_selected_record_figures/figures/csv/fig_flc_h5_vs_mw_selected_records.csv"))
    figure, axis = plt.subplots(figsize=(7.4, 5.4))
    axis.scatter(data["Mw_plot"], data["f_lc_h5_median_hz"], s=46, color="#0072B2", alpha=0.78, edgecolor="white", linewidth=0.35)
    axis.set_yscale("log")
    axis.set_xlabel(r"$M_w$")
    axis.set_ylabel(r"$f_{\mathrm{lc},\mathrm{H5}}$ [Hz]")
    axis.set_title(r"Selection restricted: $f_{\mathrm{lc}}$ H5")
    axis.text(0.04, 0.90, f"{len(data)} records selected", transform=axis.transAxes, fontsize=11)
    _finish_figure(figure, path)
    return _figure_row(path, r"$f_{\mathrm{lc}}$ selection", r"Low-cut H5 of records selected, resumido by median N/E/Z.")


def _plot_flc_ours_vs_h5(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/22_hito_3e1_flc_selected_record_figures/figures/csv/fig_flc_ours_vs_h5_selected_records.csv"))
    data = data[(data["f_lc_h5_hz"] > 0) & (data["f_lc_ours_hz"] > 0)]
    figure, axis = plt.subplots(figsize=(6.5, 6.0))
    _component_scatter(axis, data, "f_lc_h5_hz", "f_lc_ours_hz")
    _identity_line(axis, data["f_lc_h5_hz"], data["f_lc_ours_hz"])
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel(r"$f_{\mathrm{lc},\mathrm{H5}}$ [Hz]")
    axis.set_ylabel(r"$f_{\mathrm{lc},\mathrm{own}}$ [Hz]")
    axis.set_title(r"Compatibilidad of $f_{\mathrm{lc}}$")
    axis.legend(frameon=False, loc="upper left")
    _finish_figure(figure, path)
    return _figure_row(path, r"$f_{\mathrm{lc}}$ own vs H5", r"Comparison component to component between low-cut reported and recomputed.")


def _plot_fhc_ours_vs_h5(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/23_hito_3e1_fhc_selected_record_figures/figures/csv/fig_fhc_ours_vs_h5_selected_records.csv"))
    data = data[(data["f_hc_h5_hz"] > 0) & (data["f_hc_ours_hz"] > 0)]
    figure, axis = plt.subplots(figsize=(6.5, 6.0))
    _component_scatter(axis, data, "f_hc_h5_hz", "f_hc_ours_hz")
    _identity_line(axis, data["f_hc_h5_hz"], data["f_hc_ours_hz"])
    axis.set_xlabel(r"$f_{\mathrm{hc},\mathrm{H5}}$ [Hz]")
    axis.set_ylabel(r"$f_{\mathrm{hc},\mathrm{own}}$ [Hz]")
    axis.set_title(r"Compatibilidad of $f_{\mathrm{hc}}$")
    axis.legend(frameon=False, loc="upper left")
    _finish_figure(figure, path)
    return _figure_row(path, r"$f_{\mathrm{hc}}$ own vs H5", r"Comparison component to component between high-cut reported and recomputed.")


def _plot_solver_backbone(path: Path) -> dict[str, Any]:
    normalized_displacement = np.linspace(-4.0, 4.0, 401)
    alpha = 0.03
    normalized_force = np.sign(normalized_displacement) * (
        np.minimum(np.abs(normalized_displacement), 1.0)
        + alpha * np.maximum(np.abs(normalized_displacement) - 1.0, 0.0)
    )
    figure, axis = plt.subplots(figsize=(6.8, 5.4))
    axis.plot(normalized_displacement, normalized_force, color="#0072B2", linewidth=2.4)
    axis.axvline(-1.0, color="#555555", linestyle=":", linewidth=1.0)
    axis.axvline(1.0, color="#555555", linestyle=":", linewidth=1.0)
    axis.axhline(-1.0, color="#555555", linestyle=":", linewidth=1.0)
    axis.axhline(1.0, color="#555555", linestyle=":", linewidth=1.0)
    axis.text(0.58, 0.18, rf"$\alpha={alpha:.2f}$", transform=axis.transAxes, fontsize=13)
    axis.set_xlabel(r"$u/d_y$")
    axis.set_ylabel(r"$F/F_y$")
    axis.set_title("Backbone bilinear EH")
    axis.set_aspect("equal", adjustable="box")
    _finish_figure(figure, path)
    return _figure_row(path, "Backbone EH", r"Relationship forces-displacement normalized used by the solver EH.")


def _plot_damiani_selection(path: Path) -> dict[str, Any]:
    selected = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/selection/selected_records.csv"))
    figure, axes = plt.subplots(2, 2, figsize=(10.5, 7.8))
    scatter = axes[0, 0].scatter(
        selected["Rrup_km_"],
        selected["Mw"],
        c=selected["PGA_Hmax"],
        cmap="viridis",
        s=70,
        edgecolor="black",
        linewidth=0.35,
    )
    axes[0, 0].set_xlabel(r"$R_{\mathrm{rup}}$ [km]")
    axes[0, 0].set_ylabel(r"$M_w$")
    axes[0, 0].set_title("Magnitud-distancia")
    axes[0, 1].hist(selected["PGA_Hmax"], bins=8, color="#4C78A8", edgecolor="white")
    axes[0, 1].set_xlabel(r"$\mathrm{PGA}_{H,\max}$ [g]")
    axes[0, 1].set_ylabel("n records")
    axes[0, 1].set_title("Intensity horizontal")
    axes[1, 0].hist(selected["f_lc_H"], bins=8, color="#D55E00", edgecolor="white")
    axes[1, 0].set_xlabel(r"$f_{\mathrm{lc},H}$ [Hz]")
    axes[1, 0].set_ylabel("n records")
    axes[1, 0].set_title("Low-cut horizontal")
    event_counts = selected["EventID"].astype(str).value_counts().sort_values(ascending=True)
    axes[1, 1].barh(event_counts.index, event_counts.values, color="#009E73")
    axes[1, 1].set_xlabel("n records")
    axes[1, 1].set_title("Records by evento")
    figure.subplots_adjust(left=0.08, right=0.87, bottom=0.08, top=0.92, wspace=0.28, hspace=0.35)
    _add_right_colorbar(figure, scatter, r"$\mathrm{PGA}_{H,\max}$ [g]", y0=0.56, height=0.30)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, "Selection Damiani", "Sample pilot of 20 records: magnitude, distancia, intensity, filters and eventos.")


def _plot_response_loss_eta(path: Path) -> dict[str, Any]:
    response = _gm_response()
    figure, axes = plt.subplots(1, 3, figsize=(14.8, 4.9), sharey=True)
    for axis, reduction_factor in zip(axes, [1, 2, 4], strict=True):
        subset = response[response["R"] == reduction_factor].copy()
        critical = (subset["eta"] < CLASSIC_ETA) & (subset["Delta_R"] >= DELTA_THRESHOLD)
        axis.axvspan(0.0, CLASSIC_ETA, ymin=DELTA_THRESHOLD, ymax=1.0, color="#D55E00", alpha=0.07, zorder=0)
        axis.scatter(subset.loc[~critical, "eta"], subset.loc[~critical, "Delta_R"], color="#BDBDBD", s=14, alpha=0.24, edgecolor="none")
        axis.scatter(subset.loc[critical, "eta"], subset.loc[critical, "Delta_R"], color="#D55E00", s=22, alpha=0.78, edgecolor="black", linewidth=0.20)
        _eta_delta_guides(axis)
        axis.set_title(_r_title(reduction_factor))
        axis.set_xlabel(r"$\eta=f_{\mathrm{lc}}\,T=T/T_C$")
        percentage = 100.0 * float(critical.mean())
        axis.text(0.04, 0.90, f"zona critical: {percentage:.1f}%", transform=axis.transAxes, fontsize=10, color="#D55E00")
    axes[0].set_ylabel(r"$\Delta_R=1-\theta_R$")
    figure.suptitle(r"Loss of response vs severidad relative of the filter", y=0.98)
    figure.subplots_adjust(left=0.07, right=0.99, bottom=0.15, top=0.83, wspace=0.16)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, r"$\Delta_R$ vs $\eta$", r"Figure central: cases critical before the limit classic $\eta=0.8$ resaltados in orange.")


def _plot_classic_bias(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/response/classic_limit_bias_by_record.csv"))
    data = data[(data["Metric"] == "GM") & (data["Component"] == "GM")]
    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), sharey=True)
    for axis, reduction_factor in zip(axes, [1, 2, 4], strict=True):
        subset = data[data["R"] == reduction_factor].copy()
        high_loss = subset["Delta_R_classic"] >= DELTA_THRESHOLD
        axis.scatter(subset.loc[~high_loss, "T"], subset.loc[~high_loss, "Delta_R_classic"], color="#BDBDBD", s=35, alpha=0.55)
        axis.scatter(subset.loc[high_loss, "T"], subset.loc[high_loss, "Delta_R_classic"], color="#D55E00", s=46, alpha=0.85, edgecolor="black", linewidth=0.30)
        axis.axhline(DELTA_THRESHOLD, color="#D55E00", linestyle="--", linewidth=1.3)
        axis.set_title(_r_title(reduction_factor))
        axis.set_xlabel(r"$T$ [s]")
        axis.grid(True, alpha=0.25)
        axis.text(0.04, 0.90, f">{int(high_loss.sum())} cases", transform=axis.transAxes, fontsize=10, color="#D55E00")
    axes[0].set_ylabel(r"$\Delta_{R,\mathrm{classic}}=1-\theta_R(T/0.8)$")
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.16, top=0.88, wspace=0.17)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, r"Sesgo in limit classic", r"Loss interpolada exactly in $T_C=T/0.8$.")


def _plot_lambda_c(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/response/tcmin_excess_ratio_by_record.csv"))
    data = data[(data["Metric"] == "GM") & (data["Component"] == "GM")]
    figure, axes = plt.subplots(1, 3, figsize=(14.2, 4.8), sharey=True)
    for axis, reduction_factor in zip(axes, [1, 2, 4], strict=True):
        subset = data[data["R"] == reduction_factor].copy()
        permissive = subset["lambda_C"] > 1.0
        axis.scatter(subset.loc[~permissive, "T"], subset.loc[~permissive, "lambda_C"], color="#BDBDBD", s=35, alpha=0.55)
        axis.scatter(subset.loc[permissive, "T"], subset.loc[permissive, "lambda_C"], color="#D55E00", s=46, alpha=0.85, edgecolor="black", linewidth=0.30)
        axis.axhline(1.0, color="#D55E00", linestyle="--", linewidth=1.3)
        axis.set_title(_r_title(reduction_factor))
        axis.set_xlabel(r"$T$ [s]")
        axis.grid(True, alpha=0.25)
        axis.text(0.04, 0.90, f"$\\lambda_C>1$: {int(permissive.sum())}", transform=axis.transAxes, fontsize=10, color="#D55E00")
    axes[0].set_ylabel(r"$\lambda_C=T_{C,\min}^{\mathrm{rel}}/(T/0.8)$")
    figure.subplots_adjust(left=0.08, right=0.99, bottom=0.16, top=0.88, wspace=0.17)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, r"$\lambda_C$", r"Excess of period of cutoff required relative to the classic criterion.")


def _plot_ductility_loss(path: Path) -> dict[str, Any]:
    response = _gm_response()
    data = response[response["R"].isin([2, 4])].copy()
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), sharey=True)
    styles = [
        ("base", r"$\mu_{\max}<8$ and $\Delta_R<10\%$", "#BDBDBD", "o", 16, 0.22),
        ("loss", r"$\Delta_R\geq10\%$", "#D55E00", "o", 24, 0.62),
        ("ductility", r"$\mu_{\max}\geq8$", "#0072B2", "D", 36, 0.82),
        ("both", r"$\mu_{\max}\geq8$ + $\Delta_R\geq10\%$", "#CC79A7", "X", 58, 0.95),
    ]
    for axis, reduction_factor in zip(axes, [2, 4], strict=True):
        subset = data[data["R"] == reduction_factor].copy()
        subset["loss_high"] = subset["Delta_R"] >= DELTA_THRESHOLD
        subset["mu_high"] = subset["mu_max"] >= 8.0
        x_maximum = max(8.5, float(np.nanmax(subset["mu_max"])) * 1.05)
        y_minimum = min(-0.05, float(np.nanmin(subset["Delta_R"])) * 1.05)
        y_maximum = max(0.25, float(np.nanmax(subset["Delta_R"])) * 1.05)
        axis.axhspan(DELTA_THRESHOLD, y_maximum, color="#D55E00", alpha=0.055, zorder=0)
        axis.axvspan(8.0, x_maximum, color="#0072B2", alpha=0.070, zorder=0)
        for style_name, label, color, marker, size, alpha_value in styles:
            if style_name == "base":
                mask = (~subset["mu_high"]) & (~subset["loss_high"])
            elif style_name == "loss":
                mask = (~subset["mu_high"]) & subset["loss_high"]
            elif style_name == "ductility":
                mask = subset["mu_high"] & (~subset["loss_high"])
            else:
                mask = subset["mu_high"] & subset["loss_high"]
            part = subset[mask]
            axis.scatter(
                part["mu_max"],
                part["Delta_R"],
                s=size,
                color=color,
                marker=marker,
                alpha=alpha_value,
                edgecolor="#222222",
                linewidth=0.35 if style_name == "base" else 0.55,
                label=label,
            )
        axis.axhline(DELTA_THRESHOLD, color="#D55E00", linestyle="--", linewidth=1.4)
        axis.axvline(1.0, color="#555555", linestyle=":", linewidth=1.0)
        axis.axvline(8.0, color="#0072B2", linestyle="--", linewidth=1.4)
        axis.set_title(_r_title(reduction_factor))
        axis.set_xlabel(r"$\mu_{\max}$")
        axis.set_xlim(left=0.0, right=x_maximum)
        axis.set_ylim(bottom=y_minimum, top=y_maximum)
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\Delta_R=1-\theta_R$")
    handles, labels = axes[1].get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=4, frameon=False)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.20, top=0.90, wspace=0.16)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, r"$\mu_{\max}$ vs $\Delta_R$", "Sefortion visual between loss relevant and alta ductility.")


def _plot_computational_health(path: Path) -> dict[str, Any]:
    data = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/quality/computational_health_by_record.csv"))
    data = data.sort_values("record_compute_seconds", ascending=True)
    figure, axes = plt.subplots(1, 2, figsize=(12.2, 6.2))
    axes[0].barh(data["RecordID"], data["record_compute_seconds"], color="#4C78A8")
    axes[0].set_xlabel("time [s]")
    axes[0].set_title("Costo by record")
    axes[1].barh(data["RecordID"], data["mu_ge_8_rows"], color="#0072B2")
    axes[1].set_xlabel(r"rows with $\mu_{\max}\geq8$")
    axes[1].set_title("Cases of alta ductility")
    for axis in axes:
        axis.grid(True, axis="x", alpha=0.25)
    figure.suptitle("Salud computacional of the pilot Damiani", y=0.98)
    figure.subplots_adjust(left=0.12, right=0.98, bottom=0.10, top=0.87, wspace=0.30)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, "Salud computacional", r"Tiempo of compute and cases $\mu_{\max}\geq8$ by record.")


def _plot_record_appendix(path: Path) -> dict[str, Any]:
    response = _gm_response()
    record_data = response[response["RecordID"] == "chRID000231"].copy()
    figure, axes = plt.subplots(2, 2, figsize=(10.8, 7.6))
    axes[0, 0].axis("off")
    selected = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/selection/selected_records.csv"))
    record = selected[selected["RecordID"] == "chRID000231"].iloc[0]
    axes[0, 0].text(
        0.02,
        0.95,
        "\n".join(
            [
                "Record ejemplo: chRID000231",
                rf"$M_w$ = {record['Mw']:.2f}",
                f"Evento = {record['EventID']}",
                f"Station = {record['StationID']}",
                rf"$\mathrm{{PGA}}_{{H,\max}}$ = {record['PGA_Hmax']:.3f} g",
                rf"$f_{{\mathrm{{lc}},H}}$ = {record['f_lc_H']:.3f} Hz",
                rf"$T_{{C,H}}$ = {record['T_C_H']:.1f} s",
            ]
        ),
        va="top",
        fontsize=12,
    )
    for axis, reduction_factor in zip([axes[0, 1], axes[1, 0], axes[1, 1]], [1, 2, 4], strict=True):
        subset = record_data[record_data["R"] == reduction_factor]
        critical = (subset["eta"] < CLASSIC_ETA) & (subset["Delta_R"] >= DELTA_THRESHOLD)
        axis.scatter(subset.loc[~critical, "eta"], subset.loc[~critical, "Delta_R"], color="#BDBDBD", s=20, alpha=0.35)
        axis.scatter(subset.loc[critical, "eta"], subset.loc[critical, "Delta_R"], color="#D55E00", s=34, alpha=0.85, edgecolor="black", linewidth=0.25)
        _eta_delta_guides(axis)
        axis.set_title(_r_title(reduction_factor))
        axis.set_xlabel(r"$\eta=f_{\mathrm{lc}}\,T$")
        axis.set_ylabel(r"$\Delta_R$")
    figure.suptitle("Ficha resumida by record: sensitivity to the low-cut", y=0.98)
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.10, top=0.90, wspace=0.25, hspace=0.38)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(path, "Ficha chRID000231", r"Ejemplo by record with $\Delta_R$ vs $\eta$ for R=1, R=2 and R=4.")


def _plot_record_fas_psa_comparison(path: Path) -> dict[str, Any]:
    fas = pd.read_csv(
        _project_path(
            "outputs/19_hito_3e_validation_closure/figures/visual_check/csv/"
            "chRID000231_mw8p80_date2010-02-27_estANGO01R_dirNEZ_fas.csv"
        )
    )
    spectrum = pd.read_csv(
        _project_path(
            "outputs/19_hito_3e_validation_closure/figures/visual_check/csv/"
            "chRID000231_mw8p80_date2010-02-27_estANGO01R_dirNEZ_spectrum.csv"
        )
    )
    components = ["N", "E"]
    curve_style = {
        "h5_processed": {"label": "H5 processed", "color": "#111111", "linestyle": "-", "linewidth": 2.2},
        "recomputed_orden_4": {"label": "Reprocessed own (orden 4)", "color": "#0072B2", "linestyle": "--", "linewidth": 2.0},
        "base_data": {"label": "Base/H5", "color": "#111111", "linestyle": "-", "linewidth": 2.2},
    }
    figure, axes = plt.subplots(2, 2, figsize=(11.8, 7.4), sharex="row")
    for column, component in enumerate(components):
        axis = axes[0, column]
        component_fas = fas[(fas["component"] == component) & (fas["row_type"] == "fas_curve")]
        for curve in ["h5_processed", "recomputed_orden_4"]:
            subset = component_fas[component_fas["curve"] == curve].sort_values("freq_hz")
            style = curve_style[curve]
            axis.plot(
                subset["freq_hz"],
                subset["fas"],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                label=style["label"],
            )
        _draw_flc_markers(axis, fas, component)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(0.015, 45.0)
        axis.set_title(f"FAS component {component}")
        axis.set_xlabel(r"$f$ [Hz]")
        axis.set_ylabel(r"$|\mathcal{F}\{a(t)\}|$")
        axis.grid(True, which="both", alpha=0.22)
        if column == 0:
            axis.legend(frameon=False, loc="lower left", fontsize=9)

        axis = axes[1, column]
        component_spectrum = spectrum[(spectrum["component"] == component) & (spectrum["row_type"] == "spectrum_curve")]
        for curve in ["base_data", "recomputed_orden_4"]:
            subset = component_spectrum[component_spectrum["curve"] == curve].sort_values("period_s").copy()
            if subset.empty:
                continue
            maximum = float(pd.to_numeric(subset["psa_g"], errors="coerce").max())
            subset["psa_shape"] = subset["psa_g"] / maximum if maximum > 0 else np.nan
            style = curve_style[curve]
            label = style["label"] if curve == "base_data" else "Reprocessed own (orden 4)"
            axis.plot(
                subset["period_s"],
                subset["psa_shape"],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=style["linewidth"],
                marker="o",
                markersize=3.8,
                label=label,
            )
        axis.axvspan(0.5, 4.0, color="#D55E00", alpha=0.10, label=r"range Damiani $T=0.5$--$4$ s" if column == 0 else None)
        shape_error = _psa_shape_error(component_spectrum)
        axis.text(0.04, 0.08, rf"MAE forma log$_{{10}}$ = {shape_error:.3f}", transform=axis.transAxes, fontsize=9)
        axis.set_xscale("log")
        axis.set_xlim(0.01, 10.0)
        axis.set_ylim(0.0, 1.08)
        axis.set_title(rf"Forma $\mathrm{{PSa}}(T_n)$ component {component}")
        axis.set_xlabel(r"$T_n$ [s]")
        axis.set_ylabel(r"$\mathrm{PSa}/\max(\mathrm{PSa})$")
        axis.grid(True, which="both", alpha=0.22)
        if column == 0:
            axis.legend(frameon=False, loc="upper right", fontsize=9)
    figure.suptitle(
        r"Record key chRID000231: FAS and spectral shape H5 vs reprocessed own",
        y=0.99,
    )
    figure.subplots_adjust(left=0.08, right=0.98, bottom=0.09, top=0.91, wspace=0.18, hspace=0.32)
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(
        path,
        r"chRID000231: FAS and $\mathrm{PSa}$",
        r"Comparison horizontal of the FAS and of the forma normalized of $\mathrm{PSa}$ between H5/base and reprocessed own for the record key.",
    )


def _plot_selected_records_snr_percentiles(path: Path, data_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    curves, percentiles = _compute_selected_records_snr_percentiles(config)
    curves.to_csv(data_dir / "20_selected_records_snr_curves_long.csv", index=False)
    percentiles.to_csv(data_dir / "20_selected_records_snr_percentiles.csv", index=False)

    figure, axis = plt.subplots(figsize=(8.2, 5.5))
    valid_band = percentiles[["frequency_hz", "snr_p16", "snr_median", "snr_p84"]].dropna()
    axis.fill_between(
        valid_band["frequency_hz"].to_numpy(dtype=float),
        valid_band["snr_p16"].to_numpy(dtype=float),
        valid_band["snr_p84"].to_numpy(dtype=float),
        color="#0072B2",
        alpha=0.22,
        label=r"range $P_{16}$--$P_{84}$",
    )
    axis.plot(
        valid_band["frequency_hz"],
        valid_band["snr_median"],
        color="#0072B2",
        linewidth=2.5,
        label="median",
    )
    axis.axhline(SNR_THRESHOLD, color="#111111", linestyle="--", linewidth=1.5, label="SNR = 3")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlim(0.02, 40.0)
    finite_values = valid_band[["snr_p16", "snr_p84"]].to_numpy(dtype=float)
    finite_values = finite_values[np.isfinite(finite_values) & (finite_values > 0)]
    if finite_values.size:
        lower = max(0.25, min(1.0, float(np.nanpercentile(finite_values, 1)) * 0.75))
        upper = max(SNR_THRESHOLD * 2.5, float(np.nanpercentile(finite_values, 99)) * 1.35)
        axis.set_ylim(lower, upper)
    axis.set_xlabel(r"$f$ [Hz]")
    axis.set_ylabel(r"smoothed SNR $b=20$")
    axis.set_title("SNR aggregated of records considered")
    n_records = curves["RecordID"].nunique()
    n_components = len(curves[["RecordID", "component"]].drop_duplicates())
    axis.text(
        0.03,
        0.05,
        f"{n_records} records, {n_components} horizontal components",
        transform=axis.transAxes,
        fontsize=10,
        bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.72},
    )
    axis.grid(True, which="both", alpha=0.22)
    axis.legend(frameon=False, loc="upper right")
    _finish_figure(figure, path)
    return _figure_row(
        path,
        r"SNR $P_{16}$--median--$P_{84}$",
        r"Percentiles of the smoothed SNR $b=20$ for the records Damiani considered, with reference segmentada in SNR = 3.",
    )


def _compute_selected_records_snr_percentiles(config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    selected = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/selection/selected_records.csv"))
    frequency_grid = np.geomspace(0.02, 40.0, 240)
    selected = selected.copy()
    selected["bin_label"] = r"$M_w$ alto (Milestone 32)"
    selected["bin_title"] = r"$M_w$ alto"
    curves = _compute_snr_curves_for_records(selected, config, frequency_grid)
    percentiles = _snr_percentiles_by_bin(curves, frequency_grid)
    return curves, percentiles.drop(columns=["bin_label", "bin_title"], errors="ignore")


def _plot_snr_percentiles_by_mw_bin(path: Path, data_dir: Path, config: dict[str, Any]) -> dict[str, Any]:
    records = _select_snr_comparison_records(config)
    frequency_grid = np.geomspace(0.02, 40.0, 240)
    curves = _compute_snr_curves_for_records(records, config, frequency_grid)
    percentiles = _snr_percentiles_by_bin(curves, frequency_grid)

    records.to_csv(data_dir / "21_snr_mw_bin_selected_records.csv", index=False)
    curves.to_csv(data_dir / "21_snr_mw_bin_curves_long.csv", index=False)
    percentiles.to_csv(data_dir / "21_snr_mw_bin_percentiles.csv", index=False)

    bin_order = ["Mw_5p0_5p3", "Mw_6p8_7p1", "Mw_high_hito32"]
    colors = {"Mw_5p0_5p3": "#009E73", "Mw_6p8_7p1": "#D55E00", "Mw_high_hito32": "#0072B2"}
    figure, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), sharex=True, sharey=True)
    finite_values = percentiles[["snr_p16", "snr_p84"]].to_numpy(dtype=float)
    finite_values = finite_values[np.isfinite(finite_values) & (finite_values > 0)]
    y_limits = (1.0, 10.0)
    if finite_values.size:
        y_limits = (
            max(0.25, min(1.0, float(np.nanpercentile(finite_values, 1)) * 0.75)),
            max(SNR_THRESHOLD * 2.5, float(np.nanpercentile(finite_values, 99)) * 1.35),
        )
    for axis, bin_label in zip(axes, bin_order, strict=True):
        subset = percentiles[percentiles["bin_label"] == bin_label].dropna(subset=["snr_p16", "snr_median", "snr_p84"])
        color = colors[bin_label]
        axis.fill_between(
            subset["frequency_hz"].to_numpy(dtype=float),
            subset["snr_p16"].to_numpy(dtype=float),
            subset["snr_p84"].to_numpy(dtype=float),
            color=color,
            alpha=0.22,
            label=r"$P_{16}$--$P_{84}$",
        )
        axis.plot(subset["frequency_hz"], subset["snr_median"], color=color, linewidth=2.3, label="median")
        axis.axhline(SNR_THRESHOLD, color="#111111", linestyle="--", linewidth=1.3, label="SNR = 3")
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(0.02, 40.0)
        axis.set_ylim(*y_limits)
        axis.set_xlabel(r"$f$ [Hz]")
        axis.grid(True, which="both", alpha=0.22)
        bin_records = records[records["bin_label"] == bin_label]
        n_records = bin_records["RecordID"].nunique()
        n_components = int(subset["n_valid_components"].max()) if not subset.empty else 0
        title = str(bin_records["bin_title"].iloc[0]) if not bin_records.empty else bin_label
        axis.set_title(title)
        axis.text(
            0.04,
            0.06,
            f"{n_records} records\n{n_components} components",
            transform=axis.transAxes,
            fontsize=9,
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.74},
        )
    axes[0].set_ylabel(r"smoothed SNR $b=20$")
    axes[-1].legend(frameon=False, loc="upper right")
    figure.suptitle(r"SNR by bin of magnitude: $P_{16}$, median and $P_{84}$", y=1.02)
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    return _figure_row(
        path,
        r"SNR by bin of $M_w$",
        r"Comparison of the smoothed SNR $b=20$ between tres bins of magnitude: $M_w=5.0$--$5.3$, $M_w=6.8$--$7.1$ and the grupo alto of the pilot Milestone 32.",
    )


def _compute_snr_curves_for_records(records: pd.DataFrame, config: dict[str, Any], frequency_grid: np.ndarray) -> pd.DataFrame:
    curve_rows: list[dict[str, Any]] = []
    h5_config = dict(config.get("defaults", {}).get("h5", {}))
    h5_config["component_labels"] = config.get("defaults", {}).get("flatfiles", {}).get("component_labels", ["N", "E", "Z"])
    for record in records.to_dict("records"):
        h5_path = Path(str(record["h5_path"]))
        summary = get_h5_record_summary(h5_path, h5_config=h5_config)
        metadata = dict(summary["metadata"])
        windows = get_windows_from_h5_metadata(metadata)
        dt_h5 = _safe_float(metadata.get("dt", record.get("dt_h5")))
        for component in ["N", "E"]:
            try:
                raw_time, raw_acc = read_h5_signal(h5_path, "Unprocessed_data", f"{component}_acc", h5_config=h5_config)
                time_seconds = _time_seconds(np.asarray(raw_time, dtype=float), dt_h5)
                acceleration = np.asarray(raw_acc, dtype=float)
                acceleration = acceleration - float(np.nanmean(acceleration))
                noise_time, noise_acc = slice_signal_by_time(time_seconds, acceleration, windows["noise"].start, windows["noise"].end)
                signal_time, signal_acc = slice_signal_by_time(time_seconds, acceleration, windows["s_wave"].start, windows["s_wave"].end)
                if noise_time.size < 2 or signal_time.size < 2:
                    continue
                freq_noise, fas_noise = compute_fas(noise_time, noise_acc, taper=None)
                freq_signal, fas_signal = compute_fas(signal_time, signal_acc, taper=None)
                freq_snr, snr_raw = compute_snr(freq_signal, fas_signal, freq_noise, fas_noise)
                interpolated = _konno_smooth_to_targets(freq_snr, snr_raw, frequency_grid, b=20.0)
            except Exception:  # noqa: BLE001 - diagnostic plot should skip failed components.
                continue
            for frequency, snr_value in zip(frequency_grid, interpolated, strict=True):
                curve_rows.append(
                    {
                        "RecordID": record["RecordID"],
                        "EventID": record["EventID"],
                        "StationID": record["StationID"],
                        "Mw": record.get("Mw", math.nan),
                        "TectonicType": record.get("TectonicType", ""),
                        "bin_label": record.get("bin_label", ""),
                        "bin_title": record.get("bin_title", ""),
                        "component": component,
                        "frequency_hz": frequency,
                        "snr_smoothed_b20": snr_value,
                    }
                )
    curves = pd.DataFrame(curve_rows)
    if curves.empty:
        raise RuntimeError("No SNR curves could be computed for selected records.")
    return curves


def _snr_percentiles_by_bin(curves: pd.DataFrame, frequency_grid: np.ndarray) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["bin_label", "bin_title"] if "bin_label" in curves else []
    grouped = curves.groupby(group_columns, dropna=False) if group_columns else [(("", ""), curves)]
    for key, group in grouped:
        if group_columns:
            bin_label, bin_title = key
        else:
            bin_label, bin_title = "", ""
        matrix = (
            group.pivot_table(index=["RecordID", "component"], columns="frequency_hz", values="snr_smoothed_b20", aggfunc="first")
            .reindex(columns=frequency_grid)
            .to_numpy(dtype=float)
        )
        with np.errstate(all="ignore"):
            p16 = np.nanpercentile(matrix, 16, axis=0)
            median = np.nanpercentile(matrix, 50, axis=0)
            p84 = np.nanpercentile(matrix, 84, axis=0)
            n_valid = np.sum(np.isfinite(matrix), axis=0)
        for frequency, low, center, high, count in zip(frequency_grid, p16, median, p84, n_valid, strict=True):
            rows.append(
                {
                    "bin_label": bin_label,
                    "bin_title": bin_title,
                    "frequency_hz": frequency,
                    "snr_p16": low,
                    "snr_median": center,
                    "snr_p84": high,
                    "n_valid_components": count,
                    "snr_threshold": SNR_THRESHOLD,
                }
            )
    return pd.DataFrame(rows)


def _select_snr_comparison_records(config: dict[str, Any]) -> pd.DataFrame:
    high = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/selection/selected_records.csv")).copy()
    high["bin_label"] = "Mw_high_hito32"
    high["bin_title"] = r"$M_w$ alto (Milestone 32)"
    high["quality_status_snr_bin"] = high.get("quality_status", "ACCEPT")
    high["quality_reject_reason_snr_bin"] = ""

    low = _select_quality_records_for_mw_bin(
        config,
        bin_label="Mw_5p0_5p3",
        bin_title=r"$M_w=5.0$--$5.3$",
        mw_min=5.0,
        mw_max=5.3,
        target_records=20,
    )
    mid = _select_quality_records_for_mw_bin(
        config,
        bin_label="Mw_6p8_7p1",
        bin_title=r"$M_w=6.8$--$7.1$",
        mw_min=6.8,
        mw_max=7.1,
        target_records=20,
    )
    common_columns = [
        "bin_label",
        "bin_title",
        "selection_rank",
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "PGA_Hmax",
        "f_lc_H",
        "sampling_rate_hz",
        "h5_path",
        "quality_status_snr_bin",
        "quality_reject_reason_snr_bin",
    ]
    for frame in [low, mid, high]:
        for column in common_columns:
            if column not in frame:
                frame[column] = math.nan
    return pd.concat([low[common_columns], mid[common_columns], high[common_columns]], ignore_index=True)


def _select_quality_records_for_mw_bin(
    config: dict[str, Any],
    *,
    bin_label: str,
    bin_title: str,
    mw_min: float,
    mw_max: float,
    target_records: int,
) -> pd.DataFrame:
    records = _candidate_records_for_mw_bin(config, mw_min=mw_min, mw_max=mw_max)
    selected_rows: list[dict[str, Any]] = []
    deferred_warning_rows: list[dict[str, Any]] = []
    used_stations: set[str] = set()
    for _, row in records.head(120).iterrows():
        record = row.to_dict()
        status, reason = _quality_status_for_processed_horizontals(record)
        record["quality_status_snr_bin"] = status
        record["quality_reject_reason_snr_bin"] = reason
        if status == "REJECT":
            continue
        station = str(record.get("StationID", ""))
        if status == "ACCEPT" and station not in used_stations:
            selected_rows.append(record)
            used_stations.add(station)
        else:
            deferred_warning_rows.append(record)
        if len(selected_rows) >= target_records:
            break
    if len(selected_rows) < target_records:
        for record in deferred_warning_rows:
            selected_rows.append(record)
            if len(selected_rows) >= target_records:
                break
    selected = pd.DataFrame(selected_rows).head(target_records).copy()
    if selected.empty:
        raise RuntimeError(f"No quality records found for {bin_label}.")
    selected.insert(0, "selection_rank", np.arange(1, len(selected) + 1))
    selected["bin_label"] = bin_label
    selected["bin_title"] = bin_title
    return selected.reset_index(drop=True)


def _candidate_records_for_mw_bin(config: dict[str, Any], *, mw_min: float, mw_max: float) -> pd.DataFrame:
    master = pd.read_csv(_project_path("data/index/master_record_index.csv"), low_memory=False)
    h5_index = pd.read_csv(_project_path("data/index/h5_file_index.csv"), low_memory=False)
    records = _attach_h5_availability_for_selection(master, h5_index)
    restricted_ids = _load_restricted_record_ids_for_selection()
    numeric_columns = [
        "Mw",
        "Samp_Rate_Hz_",
        "PGA_g_E",
        "PGA_g_N",
        "PGV_cms_E",
        "PGV_cms_N",
        "f_lc_E_h5",
        "f_lc_N_h5",
        "dt_h5",
    ]
    for column in numeric_columns:
        if column in records:
            records[column] = pd.to_numeric(records[column], errors="coerce")
    records["PGA_Hmax"] = records[["PGA_g_E", "PGA_g_N"]].max(axis=1)
    records["PGV_Hmax"] = records[["PGV_cms_E", "PGV_cms_N"]].max(axis=1)
    records["f_lc_H"] = records[["f_lc_E_h5", "f_lc_N_h5"]].max(axis=1)
    records["sampling_rate_hz"] = records["Samp_Rate_Hz_"].copy()
    dt_positive = records["dt_h5"].where(records["dt_h5"] > 0.0)
    records["sampling_rate_hz"] = records["sampling_rate_hz"].fillna(1.0 / dt_positive)
    metadata_ok = records[["RecordID", "EventID", "StationID", "Mw", "TectonicType"]].notna().all(axis=1)
    hard_mask = (
        records["Mw"].between(float(mw_min), float(mw_max), inclusive="both")
        & records["h5_path"].notna()
        & records["PGA_g_E"].notna()
        & records["PGA_g_N"].notna()
        & records["f_lc_E_h5"].notna()
        & records["f_lc_N_h5"].notna()
        & (records["sampling_rate_hz"] >= 50.0)
        & records["available_processed_components"].map(lambda value: _has_components(value, ["E_acc", "N_acc"]))
        & records["available_unprocessed_components"].map(lambda value: _has_components(value, ["E_acc", "N_acc"]))
        & records["h5_error"].map(_is_blank)
        & records["h5_warnings"].map(_is_blank)
        & metadata_ok
        & ~records["RecordID"].astype(str).isin(restricted_ids)
    )
    columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "Samp_Rate_Hz_",
        "sampling_rate_hz",
        "PGA_g_E",
        "PGA_g_N",
        "PGA_Hmax",
        "PGV_cms_E",
        "PGV_cms_N",
        "PGV_Hmax",
        "f_lc_E_h5",
        "f_lc_N_h5",
        "f_lc_H",
        "dt_h5",
        "h5_path",
        "h5_filename",
        "available_processed_components",
        "available_unprocessed_components",
    ]
    return (
        records.loc[hard_mask, columns]
        .sort_values(["PGA_Hmax", "Mw", "f_lc_H", "PGV_Hmax"], ascending=[False, False, True, False])
        .reset_index(drop=True)
    )


def _quality_status_for_processed_horizontals(record: dict[str, Any]) -> tuple[str, str]:
    reasons: list[str] = []
    warnings: list[str] = []
    pga_values: list[float] = []
    flc_values: list[float] = []
    for component in ["E", "N"]:
        try:
            raw_time, _ = read_h5_signal(Path(str(record["h5_path"])), "Unprocessed_data", f"{component}_acc")
            _, processed_acc = read_h5_signal(Path(str(record["h5_path"])), "Processed_data", f"{component}_acc")
        except Exception as exc:  # noqa: BLE001
            reasons.append(f"{component}:h5_read_error={exc}")
            continue
        dt = _safe_float(record.get("dt_h5"))
        if not np.isfinite(dt) or dt <= 0.0:
            sampling_rate = _safe_float(record.get("sampling_rate_hz"))
            dt = 1.0 / sampling_rate if sampling_rate > 0 else math.nan
        acc = np.asarray(processed_acc, dtype=float)
        if acc.size < 3 or not np.isfinite(dt) or dt <= 0.0:
            reasons.append(f"{component}:invalid_length_or_dt")
            continue
        if np.sum(~np.isfinite(acc)) > 0:
            reasons.append(f"{component}:nonfinite_acceleration")
        raw_gap_count, _ = _time_gap_metrics_for_selection(np.asarray(raw_time, dtype=float))
        if raw_gap_count > 0:
            reasons.append(f"{component}:raw_time_gaps")
        velocity = _cumulative_trapezoid(acc, dt)
        displacement = _cumulative_trapezoid(velocity, dt)
        pgd = _safe_absmax(displacement)
        drift_ratio = abs(float(displacement[-1])) / pgd if pgd > 0 else math.nan
        if np.isfinite(drift_ratio) and drift_ratio > 0.20:
            reasons.append(f"{component}:residual_displacement_drift_gt_0p20")
        elif np.isfinite(drift_ratio) and drift_ratio > 0.10:
            warnings.append(f"{component}:residual_displacement_drift_0p10_0p20")
        pga = _safe_absmax(acc)
        pga_values.append(pga)
        flc_values.append(_safe_float(record.get(f"f_lc_{component}_h5")))
        diff_acc = np.diff(acc)
        max_step = _safe_absmax(diff_acc)
        median_step = _safe_median_abs(diff_acc)
        spike_score = max_step / median_step if median_step > 0 else math.nan
        if np.isfinite(spike_score) and spike_score > 50.0 and max_step > 0.5 * pga:
            reasons.append(f"{component}:spike_flag")
        if _count_repeated_peak_values(acc, pga) >= 5 or _count_peak_plateau_samples(acc, pga) >= 3:
            reasons.append(f"{component}:possible_clipping")
    pga_ratio = _max_min_ratio(pga_values)
    flc_ratio = _max_min_ratio(flc_values)
    if np.isfinite(pga_ratio) and pga_ratio > 3.0:
        warnings.append("horizontal_pga_ratio_gt_3")
    if np.isfinite(flc_ratio) and flc_ratio > 2.0:
        warnings.append("horizontal_flc_ratio_gt_2")
    if reasons:
        return "REJECT", ";".join(reasons)
    if warnings:
        return "WARNING", ";".join(warnings)
    return "ACCEPT", ""


def _attach_h5_availability_for_selection(records: pd.DataFrame, h5_index: pd.DataFrame) -> pd.DataFrame:
    availability_columns = ["h5_path", "available_processed_components", "available_unprocessed_components", "warnings", "error"]
    subset = h5_index[[column for column in availability_columns if column in h5_index]].copy()
    subset = subset.rename(columns={"warnings": "h5_warnings", "error": "h5_error"})
    merged = records.merge(subset, on="h5_path", how="left", suffixes=("", "_from_h5_index"))
    for column in ["available_processed_components", "available_unprocessed_components", "h5_warnings", "h5_error"]:
        if column not in merged:
            merged[column] = ""
        merged[column] = merged[column].fillna("")
    return merged


def _load_restricted_record_ids_for_selection() -> set[str]:
    paths = [
        _project_path("outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv"),
        _project_path("outputs/19_hito_3e_validation_closure/hito3e_records_excluded_or_requires_review.csv"),
    ]
    record_ids: set[str] = set()
    for path in paths:
        if not path.exists():
            continue
        frame = pd.read_csv(path, low_memory=False)
        if "RecordID" in frame:
            record_ids.update(frame["RecordID"].dropna().astype(str).str.strip())
    return record_ids


def _has_components(value: Any, components: list[str]) -> bool:
    tokens = {token.strip() for token in str(value).split(";") if token.strip()}
    return all(component in tokens for component in components)


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return str(value).strip() == ""


def _time_gap_metrics_for_selection(time_values: np.ndarray) -> tuple[int, float]:
    if time_values.size < 3 or not np.all(np.isfinite(time_values)):
        return 0, math.nan
    diffs = np.diff(time_values.astype(float))
    positive = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if positive.size == 0:
        return 0, math.nan
    median_step = float(np.median(positive))
    max_step_error = float(np.max(np.abs(positive - median_step)))
    tolerance = max(1.0e-9, 1.0e-6 * abs(median_step))
    return int(np.sum(np.abs(positive - median_step) > tolerance)), max_step_error


def _cumulative_trapezoid(values: np.ndarray, dt: float) -> np.ndarray:
    values_arr = np.asarray(values, dtype=float)
    if values_arr.size == 0:
        return values_arr.copy()
    increments = 0.5 * (values_arr[1:] + values_arr[:-1]) * float(dt)
    return np.concatenate([[0.0], np.cumsum(increments)])


def _safe_absmax(values: np.ndarray) -> float:
    values_arr = np.asarray(values, dtype=float)
    finite = values_arr[np.isfinite(values_arr)]
    return float(np.max(np.abs(finite))) if finite.size else math.nan


def _safe_median_abs(values: np.ndarray) -> float:
    values_arr = np.asarray(values, dtype=float)
    finite = values_arr[np.isfinite(values_arr)]
    return float(np.median(np.abs(finite))) if finite.size else math.nan


def _count_repeated_peak_values(values: np.ndarray, peak_abs: float) -> int:
    if not np.isfinite(peak_abs) or peak_abs <= 0.0:
        return 0
    values_arr = np.asarray(values, dtype=float)
    tolerance = max(1.0e-9, 1.0e-5 * peak_abs)
    return int(np.sum(np.abs(np.abs(values_arr) - peak_abs) <= tolerance))


def _count_peak_plateau_samples(values: np.ndarray, peak_abs: float) -> int:
    if not np.isfinite(peak_abs) or peak_abs <= 0.0:
        return 0
    values_arr = np.asarray(values, dtype=float)
    near_peak = np.abs(np.abs(values_arr) - peak_abs) <= max(1.0e-9, 1.0e-4 * peak_abs)
    if near_peak.size == 0:
        return 0
    longest = current = 0
    for flag in near_peak:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return int(longest)


def _max_min_ratio(values: list[float]) -> float:
    finite = np.asarray([value for value in values if np.isfinite(value) and value > 0.0], dtype=float)
    if finite.size < 2:
        return math.nan
    return float(np.max(finite) / np.min(finite))


def _component_scatter(axis: plt.Axes, data: pd.DataFrame, x_column: str, y_column: str) -> None:
    colors = {"E": "#0072B2", "N": "#009E73", "Z": "#CC79A7"}
    for component, component_data in data.groupby("component"):
        axis.scatter(
            component_data[x_column],
            component_data[y_column],
            s=32,
            alpha=0.70,
            color=colors.get(component, "#333333"),
            label=f"Component {component}",
            edgecolor="white",
            linewidth=0.25,
        )


def _identity_line(axis: plt.Axes, x_values: pd.Series, y_values: pd.Series) -> None:
    finite_values = pd.concat([pd.to_numeric(x_values, errors="coerce"), pd.to_numeric(y_values, errors="coerce")]).dropna()
    finite_values = finite_values[finite_values > 0]
    if finite_values.empty:
        return
    minimum = float(finite_values.min())
    maximum = float(finite_values.max())
    axis.plot([minimum, maximum], [minimum, maximum], color="#333333", linestyle="--", linewidth=1.1, label="1:1")
    axis.set_xlim(minimum * 0.85, maximum * 1.15)
    axis.set_ylim(minimum * 0.85, maximum * 1.15)


def _eta_delta_guides(axis: plt.Axes) -> None:
    axis.axvline(CLASSIC_ETA, color="#333333", linestyle="--", linewidth=1.2)
    axis.axhline(DELTA_THRESHOLD, color="#D55E00", linestyle="--", linewidth=1.2)
    axis.grid(True, alpha=0.25)


def _draw_flc_markers(axis: plt.Axes, fas: pd.DataFrame, component: str) -> None:
    markers = fas[(fas["component"] == component) & (fas["row_type"] == "cutoff_marker")]
    for curve, color, linestyle, label in [
        ("f_lc H5", "#111111", ":", r"$f_{\mathrm{lc},\mathrm{H5}}$"),
        ("f_lc mio (SNR)", "#0072B2", "-.", r"$f_{\mathrm{lc},\mathrm{own}}$"),
    ]:
        value = pd.to_numeric(markers.loc[markers["curve"] == curve, "freq_hz"], errors="coerce").dropna()
        if value.empty:
            continue
        axis.axvline(float(value.iloc[0]), color=color, linestyle=linestyle, linewidth=1.3, alpha=0.85, label=label)


def _psa_shape_error(component_spectrum: pd.DataFrame) -> float:
    curves = {}
    for curve in ["base_data", "recomputed_orden_4"]:
        subset = component_spectrum[component_spectrum["curve"] == curve][["period_s", "psa_g"]].copy()
        subset["psa_g"] = pd.to_numeric(subset["psa_g"], errors="coerce")
        subset = subset.dropna()
        maximum = float(subset["psa_g"].max()) if not subset.empty else math.nan
        if not np.isfinite(maximum) or maximum <= 0:
            return math.nan
        subset[curve] = subset["psa_g"] / maximum
        curves[curve] = subset[["period_s", curve]]
    merged = curves["base_data"].merge(curves["recomputed_orden_4"], on="period_s", how="inner")
    merged = merged[(merged["base_data"] > 0) & (merged["recomputed_orden_4"] > 0)]
    if merged.empty:
        return math.nan
    return float(np.mean(np.abs(np.log10(merged["recomputed_orden_4"]) - np.log10(merged["base_data"]))))


def _time_seconds(time_values: np.ndarray, dt_h5: float) -> np.ndarray:
    time_arr = np.asarray(time_values, dtype=float)
    if time_arr.size < 2:
        return time_arr
    median_dt = float(np.nanmedian(np.diff(time_arr)))
    if np.isfinite(dt_h5) and dt_h5 > 0 and np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time_arr * dt_h5
    return time_arr


def _konno_smooth_to_targets(freq: np.ndarray, values: np.ndarray, target_freq: np.ndarray, *, b: float) -> np.ndarray:
    freq_arr = np.asarray(freq, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    target_arr = np.asarray(target_freq, dtype=float)
    valid = np.isfinite(freq_arr) & np.isfinite(values_arr) & (freq_arr > 0) & (values_arr > 0)
    smoothed = np.full_like(target_arr, np.nan, dtype=float)
    if valid.sum() < 2:
        return np.full_like(target_arr, np.nan, dtype=float)
    freq_valid = freq_arr[valid]
    values_valid = values_arr[valid]
    for index, target in enumerate(target_arr):
        if target <= 0 or not np.isfinite(target):
            continue
        x = float(b) * np.log10(freq_valid / target)
        weights = np.ones_like(x)
        nonzero = np.abs(x) > 1.0e-12
        weights[nonzero] = (np.sin(x[nonzero]) / x[nonzero]) ** 4
        weights[~np.isfinite(weights)] = 0.0
        total = float(np.sum(weights))
        if total > 0:
            smoothed[index] = float(np.sum(weights * values_valid) / total)
    return smoothed


def _safe_float(value: Any, default: float = math.nan) -> float:
    try:
        if isinstance(value, (list, tuple, np.ndarray)):
            if len(value) == 0:
                return default
            value = value[0]
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if np.isfinite(number) else default


def _finish_figure(figure: plt.Figure, path: Path) -> None:
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _add_right_colorbar(
    figure: plt.Figure,
    mappable: Any,
    label: str,
    *,
    x0: float = 0.89,
    y0: float = 0.18,
    width: float = 0.020,
    height: float = 0.64,
) -> None:
    colorbar_axis = figure.add_axes([x0, y0, width, height])
    figure.colorbar(mappable, cax=colorbar_axis, label=label)


def _gm_response() -> pd.DataFrame:
    response = pd.read_csv(_project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/response/response_long_format.csv"), low_memory=False)
    return response[(response["Metric"] == "GM") & (response["Component"] == "GM")].copy()


def _input_paths() -> list[Path]:
    return [
        _project_path("outputs/17_hito_3d_validation_report/figures/csv/scatter_PGA_E.csv"),
        _project_path("outputs/17_hito_3d_validation_report/figures/csv/scatter_PGA_N.csv"),
        _project_path("outputs/17_hito_3d_validation_report/figures/csv/scatter_PGA_Z.csv"),
        _project_path("outputs/17_hito_3d_validation_report/figures/csv/fix_tm_before_after.csv"),
        _project_path("outputs/18_hito_3e_h5_arrival_compliance/figures/csv/scatter_PSa.csv"),
        _project_path("outputs/18_hito_3e_h5_arrival_compliance/figures/csv/error_vs_Tn.csv"),
        _project_path("outputs/22_hito_3e1_flc_selected_record_figures/figures/csv/fig_flc_ours_vs_h5_selected_records.csv"),
        _project_path("outputs/23_hito_3e1_fhc_selected_record_figures/figures/csv/fig_fhc_ours_vs_h5_selected_records.csv"),
        _project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/response/response_long_format.csv"),
        _project_path("outputs/32_damiani_pilot_10_20_records_normalized_visuals/selection/selected_records.csv"),
        _project_path("data/index/master_record_index.csv"),
        _project_path("data/index/h5_file_index.csv"),
        _project_path("outputs/19_hito_3e_validation_closure/figures/visual_check/csv/chRID000231_mw8p80_date2010-02-27_estANGO01R_dirNEZ_fas.csv"),
        _project_path("outputs/19_hito_3e_validation_closure/figures/visual_check/csv/chRID000231_mw8p80_date2010-02-27_estANGO01R_dirNEZ_spectrum.csv"),
    ]


def _write_captions(path: Path, figures: list[dict[str, Any]]) -> None:
    lines = [
        "# Captions PPT-ready",
        "",
        "## Common visual criterion",
        "",
        "- The figures use notation mathematical consistent: `M_w`, `T_n`, `T_C`, `f_{lc}`, `f_{hc}`, `η`, `θ_R`, `Δ_R`, `λ_C` and `μ_max`.",
        "- The zones critical is highlighted only when there is a threshold methodological defendible: `Δ_R = 0.10` represents 10% of loss relative of response; `η = 0.8` represents the classic criterion `T_usable = 0.8 T_C`; `λ_C = 1` separates classic criterion conservative/permissive; `μ_max = 8` marks high nonlinear demand that must be reviewed before scaling.",
        "- En the Figure 07 the color es categorical by seismic-source type and not represents severidad; in the figures of sensitivity, the zones critical is codifican with lines of threshold and shading graand/orrange for separate reference, review and excess.",
        "",
    ]
    for figure in figures:
        lines.extend([f"## {figure['figure_id']} — {figure['title']}", "", f"- Path: `{figure['path']}`", f"- Caption: {figure['caption']}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_summary(path: Path, figures: list[dict[str, Any]]) -> None:
    lines = [
        "# Figures PPT-ready of the avance",
        "",
        "Reproducible folder with figures re-rendered for presentation. The labels use notation mathematical with letters Greek and subscripts when needed.",
        "",
        "## Figures",
        "",
    ]
    for figure in figures:
        lines.append(f"- `{figure['path']}` — {figure['title']}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _figure_row(path: Path, title: str, caption: str) -> dict[str, Any]:
    figure_id = path.stem
    return {
        "figure_id": figure_id,
        "title": title,
        "path": _relative_to_project(path),
        "caption": _enhanced_caption(figure_id, caption),
        "exists": path.exists(),
    }


def _enhanced_caption(figure_id: str, fallback: str) -> str:
    captions = {
        "01_validation_pga_reproduction": (
            r"Validation of $\mathrm{PGA}$ recomputed frente to $\mathrm{PGA}$ of the base for components E, N and Z. "
            r"The line 1:1 represents reproduction perfecta; the concentration of puntos around of esa line evidence that the flow of processing reproduces the main the scalar intensities main before moving to analysis espectral and Damiani."
        ),
        "02_tm_fix_effect": (
            r"Effect of correct the calculation of $T_m$ using the range of frequency standard. "
            r"The eje vertical sample $|e(T_m)|$ in scale logarithmic for exponer improvements tanto smalls como large; the comparison antes/after justifies the closure methodological of the discrepancia associated to period medio."
        ),
        "03_discrepancy_categories": (
            "Distribution of categorys of discrepancia diagnosticadas in the stage of validation. "
            "The figure comunica that the errors remaining does not tratan como ruido indifferencedo: is clasifican by causa technical, which allows separate problemst of filters, integration, metadata and cases not identificados."
        ),
        "04_waveform_reproduction_example": (
            r"Ejemplo of record bien reproducido in acceleration $a(t)$, velocity $v(t)$ and displacement $d(t)$. "
            "The intention es mostrar que, when the metadata and windows son consistents, the flow keeps coherencia temporal and of amplitude in the tres magnitudees integradas."
        ),
        "05_psa_reproduction": (
            r"Validation espectral of $\mathrm{PSa}(T_n)$ recomputed against the base. "
            r"Ambos ejes isn in scale logarithmic because $\mathrm{PSa}$ cubre severel orders of magnitude; the color by $T_n$ sample if the concordancia depends of the period structurel."
        ),
        "06_spectral_error_vs_period": (
            r"Error median $|e_{\mathrm{PSa}}|$ como function of the period structurel $T_n$ and orden of filter. "
            "The line horizontal in 10% is usa como reference practical of discrepancia relevant, not como ajuste statistical; allows ubicar ranges of period where the processing still es more sensitive."
        ),
        "07_database_flc_vs_mw": (
            r"Distribution global of $f_{\mathrm{lc},\mathrm{DB}}$ reported by the base in function of $M_w$, coloreada by seismic-source type. "
            "The median curve is removed to avoid implying a single trend that mixes different sources; the target is to show database structure and heterogeneity across Interface, Inslab, ShallowCrust, and OuterRise."
        ),
        "08_restricted_flc_vs_mw": (
            r"$f_{\mathrm{lc},\mathrm{H5}}$ of the selection restricted used for analysis top-PGA, resumido by median N/E/Z by record. "
            "The figure justifies that the sample of alto interest keeps filters low-cut bajos and traceable before be used as the universe for analysis of sensitivity."
        ),
        "09_flc_ours_vs_h5": (
            r"Comparison component to component between $f_{\mathrm{lc},\mathrm{H5}}$ and $f_{\mathrm{lc},\mathrm{own}}$. "
            "The line 1:1 es the reference of compatibility; desviaciones systematic would indicate differences between filter reported and filter inferred by the flow methodological."
        ),
        "10_fhc_ours_vs_h5": (
            r"Comparison component to component between $f_{\mathrm{hc},\mathrm{H5}}$ and $f_{\mathrm{hc},\mathrm{own}}$. "
            "Complementa the diagnostic of low-cut verifiesdo that the high-cut not introduce una source adicional of discrepancia before the analysis structurel."
        ),
        "11_solver_backbone_eh": (
            r"Backbone bilinear elastic-hardening normalizesdo used by the solver not linear: $u/d_y$ in the eje horizontal and $F/F_y$ in the vertical. "
            r"The lines in $\pm d_y$ and $\pm F_y$ identifican the yield; the pending post-yield $\alpha$ define the hardening."
        ),
        "12_damiani_selection_overview": (
            r"Summary of the sample pilot Damiani: $M_w$ vs $R_{\mathrm{rup}}$, distribution of $\mathrm{PGA}_{H,\max}$, distribution of $f_{\mathrm{lc},H}$ and conteo by evento. "
            "Esta figure justifies that the pilot usa records large, intensos and with low-cut base sufficiently bajo for estudiar degradations adicionales."
        ),
        "13_response_loss_vs_eta": (
            r"Figure central of the pilot: loss relative $\Delta_R=1-\theta_R$ against severidad normalized $\eta=f_{\mathrm{lc}}T=T/T_C$. "
            r"The zona critical is defined by $\eta<0.8$ and $\Delta_R\geq0.10$: there the loss supera 10% before the limit classic $T_{\mathrm{usable}}=0.8T_C$, which indicates that the classic criterion can ser permissive for esos cases."
        ),
        "14_classic_limit_bias": (
            r"Loss interpolada exactly in the limit classic $T_C=T/0.8$, expresada como $\Delta_{R,\mathrm{classic}}$. "
            r"The line $\Delta_R=0.10$ separates cases where the classic criterion keeps losses lower to 10% of aquellos where ya hay underestimation relevant of response."
        ),
        "15_lambda_c_excess": (
            r"Ratio $\lambda_C=T_{C,\min}^{\mathrm{rel}}/(T/0.8)$ for cada combination record-period-model. "
            r"The zona critical es $\lambda_C>1$: the period of cutoff required to keep $\Delta_R<10\%$ es higher that the allowed by the classic criterion, by which the classic criterion would be permissive."
        ),
        "16_ductility_vs_response_loss": (
            r"Relationship between demanda not linear $\mu_{\max}$ and loss $\Delta_R$ for EH $R=2$ and $R=4$. "
            r"The threshold $\Delta_R=0.10$ marca loss relevant and $\mu_{\max}=8$ marca alta ductility; esta separation allows distinguir sensitivity to the filtering of cases dominados by demanda not linear extreme."
        ),
        "17_computational_health": (
            r"Salud computacional of the pilot Damiani: time of compute by record and number of rows with $\mu_{\max}\geq8$. "
            "The figure evaluates if the pipeline can scale and if the cases demanding son problemst numeric or physical demands to revisar."
        ),
        "18_record_chRID000231_summary": (
            r"Ficha resumida of the record chRID000231 with $\Delta_R$ vs $\eta$ for $R=1$, EH $R=2$ and EH $R=4$. "
            "Sirve como readout of case: sample if a record specific cruza the zona critical before the limit classic and how changes the sensitivity with the not linearidad."
        ),
        "19_record_chRID000231_fas_psa_h5_vs_own": (
            r"Comparison of the record key chRID000231 between H5/base and reprocessed own for horizontal components N and E. "
            r"The upper row compare the FAS of acceleration with markers $f_{\mathrm{lc},\mathrm{H5}}$ and $f_{\mathrm{lc},\mathrm{own}}$; the lower row compare the forma of $\mathrm{PSa}(T_n)$ normalized by its maximum for isolate differences of forma respecto of differences of scale. "
            r"The shading orange marca the range $T=0.5$--$4$ s used in the pilot Damiani."
        ),
        "20_selected_records_snr_percentiles": (
            r"smoothed SNR with Konno-Ohmachi $b=20$ for the records considered in the pilot Damiani, agregando horizontal components N and E. "
            r"The banda sample $P_{16}$--$P_{84}$ and the line azul the median; the line segmentada in SNR = 3 marca the threshold operativo used for select $f_{\mathrm{lc},\mathrm{own}}$."
        ),
        "21_snr_percentiles_by_mw_bin": (
            r"Comparison of smoothed SNR $b=20$ by bin of magnitude: approximatemente 20 records of good-quality with $M_w=5.0$--$5.3$, records available with $M_w=6.8$--$7.1$ and the 20 high-PGA records of the pilot Milestone 32. "
            r"Cada panel sample $P_{16}$--$P_{84}$, the median and the line segmentada SNR = 3; the comparison verifies if the sample of alta magnitude is apoya in una calidad espectral comparable to bins of lower magnitude."
        ),
    }
    return captions.get(figure_id, fallback)


def _tectonic_type_colors() -> dict[str, str]:
    return {
        "Interface": "#0072B2",
        "Inslab": "#D55E00",
        "ShallowCrust": "#009E73",
        "OuterRise": "#CC79A7",
    }


def _tectonic_label(value: Any) -> str:
    labels = {
        "Interface": "Interface",
        "Inslab": "Inslab",
        "ShallowCrust": "Shallow crust",
        "OuterRise": "Outer-rise",
    }
    return labels.get(str(value), str(value))


def _set_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 15,
            "axes.labelsize": 12,
            "legend.fontsize": 10,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )


def _pretty_category(value: Any) -> str:
    text = str(value).replace("_", " ")
    return fill(text, width=22)


def _r_title(reduction_factor: Any) -> str:
    value = int(float(reduction_factor))
    return "Elastic $R=1$" if value == 1 else rf"EH $R={value}$"


def _project_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
