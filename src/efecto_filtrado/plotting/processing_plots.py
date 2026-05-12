"""Figuras del primer reprocesamiento Bastias/BM16 para un registro."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from efecto_filtrado.processing.filters import butterworth_bandpass_gain
from efecto_filtrado.processing.process_bastias_single import SingleRecordProcessingResult


def plot_snr_by_component(record: SingleRecordProcessingResult, output_png: str | Path, output_pdf: str | Path) -> None:
    """Plot FAS noise/S and raw/smoothed SNR by component."""
    fig, axes = _component_axes("FAS y SNR por componente")
    for ax, component in zip(axes, _components(record), strict=True):
        result = record.components[component]
        ax.set_title(f"Componente {component}")
        if result.freq_s.size:
            ax.loglog(result.freq_s[1:], result.fas_s[1:], label="FAS S", color="tab:blue", linewidth=0.8)
        if result.freq_noise.size:
            ax.loglog(result.freq_noise[1:], result.fas_noise[1:], label="FAS ruido", color="tab:orange", linewidth=0.8)
        ax.set_ylabel("FAS")
        ax.grid(True, which="both", alpha=0.25)
        twin = ax.twinx()
        if result.freq_snr.size:
            twin.semilogx(result.freq_snr[1:], result.snr_raw[1:], label="SNR", color="tab:green", alpha=0.5)
            twin.semilogx(result.freq_snr[1:], result.snr_smoothed[1:], label="SNR suavizado", color="tab:red")
        twin.axhline(3.0, color="black", linestyle=":", linewidth=0.8, label="SNR=3")
        if np.isfinite(result.flc_selected):
            twin.axvline(result.flc_selected, color="tab:purple", linestyle="--", linewidth=0.9, label="f_lc")
        twin.set_ylabel("SNR")
        _combined_legend(ax, twin)
    axes[-1].set_xlabel("Frecuencia (Hz)")
    _save(fig, output_png, output_pdf)


def plot_filter_windows_by_component(
    record: SingleRecordProcessingResult,
    output_png: str | Path,
    output_pdf: str | Path,
    order: int = 4,
) -> None:
    """Plot frequency-domain Butterworth gains by component."""
    fig, axes = _component_axes("Ganancia Butterworth band-pass")
    for ax, component in zip(axes, _components(record), strict=True):
        result = record.components[component]
        ax.set_title(f"Componente {component}")
        if np.isfinite(result.dt) and np.isfinite(result.flc_selected) and np.isfinite(result.fhc_used):
            freq = np.fft.rfftfreq(max(result.time.size, 2), d=result.dt)
            gain = butterworth_bandpass_gain(freq, result.flc_selected, result.fhc_used, order=order)
            ax.semilogx(freq[1:], gain[1:], label="ganancia", color="tab:blue")
            ax.axvline(result.flc_selected, color="tab:purple", linestyle="--", label="f_lc")
            ax.axvline(result.fhc_used, color="tab:red", linestyle="--", label="f_hc")
        ax.set_ylabel("Ganancia")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(loc="best", fontsize="small")
    axes[-1].set_xlabel("Frecuencia (Hz)")
    _save(fig, output_png, output_pdf)


def plot_acc_rep_vs_h5_processed(
    record: SingleRecordProcessingResult,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot reprocessed acceleration against H5 processed acceleration."""
    fig, axes = _component_axes("Aceleracion reprocesada vs H5 procesada")
    for ax, component in zip(axes, _components(record), strict=True):
        result = record.components[component]
        ref = record.h5_processed_signals.get(f"processed_{component}_acc")
        if result.acc_corrected.size:
            ax.plot(result.time, result.acc_corrected, label="reprocesada", linewidth=0.8)
        if ref is not None and np.asarray(ref["values"]).size > 1:
            ax.plot(ref["time"], ref["values"], label="H5 procesada", linewidth=0.8, alpha=0.8)
        ax.set_title(f"Componente {component}")
        ax.set_ylabel("Aceleracion")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize="small")
    axes[-1].set_xlabel("Tiempo (s)")
    _save(fig, output_png, output_pdf)


def plot_vel_dis_rep_vs_h5_processed(
    record: SingleRecordProcessingResult,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot reprocessed velocity/displacement against H5 processed signals."""
    fig, axes = _component_axes("Velocidad y desplazamiento reprocesados vs H5")
    for ax, component in zip(axes, _components(record), strict=True):
        result = record.components[component]
        ax.set_title(f"Componente {component}")
        lines = []
        labels = []
        if result.vel_corrected.size:
            line = ax.plot(result.time, result.vel_corrected, label="vel reprocesada", color="tab:blue", linewidth=0.8)[0]
            lines.append(line)
            labels.append(line.get_label())
        ref_vel = record.h5_processed_signals.get(f"processed_{component}_vel")
        if ref_vel is not None and np.asarray(ref_vel["values"]).size > 1:
            line = ax.plot(ref_vel["time"], ref_vel["values"], label="vel H5", color="tab:cyan", linewidth=0.8)[0]
            lines.append(line)
            labels.append(line.get_label())
        ax.set_ylabel("Velocidad")
        twin = ax.twinx()
        if result.disp_corrected.size:
            line = twin.plot(result.time, result.disp_corrected, label="disp reprocesado", color="tab:orange", linewidth=0.8)[0]
            lines.append(line)
            labels.append(line.get_label())
        ref_dis = record.h5_processed_signals.get(f"processed_{component}_dis")
        if ref_dis is not None and np.asarray(ref_dis["values"]).size > 1:
            line = twin.plot(ref_dis["time"], ref_dis["values"], label="disp H5", color="tab:red", linewidth=0.8)[0]
            lines.append(line)
            labels.append(line.get_label())
        twin.set_ylabel("Desplazamiento")
        if lines:
            ax.legend(lines, labels, loc="best", fontsize="small")
        ax.grid(True, alpha=0.25)
    axes[-1].set_xlabel("Tiempo (s)")
    _save(fig, output_png, output_pdf)


def plot_baseline_polynomial_correction(
    record: SingleRecordProcessingResult,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot displacement before correction, fitted polynomial and corrected displacement."""
    fig, axes = _component_axes("Correccion polinomial de linea base")
    for ax, component in zip(axes, _components(record), strict=True):
        result = record.components[component]
        if result.disp_raw.size:
            ax.plot(result.time, result.disp_raw, label="disp antes correccion", linewidth=0.8)
        if result.poly_disp.size:
            ax.plot(result.time, result.poly_disp, label="polinomio", linewidth=0.9)
        if result.disp_corrected.size:
            ax.plot(result.time, result.disp_corrected, label="disp corregido", linewidth=0.8)
        ax.set_title(f"Componente {component}")
        ax.set_ylabel("Desplazamiento")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize="small")
    axes[-1].set_xlabel("Tiempo (s)")
    _save(fig, output_png, output_pdf)


def plot_processing_windows(
    record: SingleRecordProcessingResult,
    output_png: str | Path,
    output_pdf: str | Path,
) -> None:
    """Plot raw acceleration and H5 processing windows."""
    fig, axes = _component_axes("Ventanas de procesamiento sobre aceleracion cruda")
    colors = {"noise": "tab:gray", "p_wave": "tab:green", "s_wave": "tab:red", "coda": "tab:purple"}
    for ax, component in zip(axes, _components(record), strict=True):
        result = record.components[component]
        if result.acc_raw.size:
            ax.plot(result.time, result.acc_raw, label="acc cruda", linewidth=0.7)
        for name, window in result.windows.items():
            ax.axvspan(window.start, window.end, alpha=0.15, color=colors.get(name, "black"), label=name)
        ax.set_title(f"Componente {component}")
        ax.set_ylabel("Aceleracion")
        ax.grid(True, alpha=0.25)
        ax.legend(loc="best", fontsize="small")
    axes[-1].set_xlabel("Tiempo (s)")
    _save(fig, output_png, output_pdf)


def _component_axes(title: str):
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=False, constrained_layout=True)
    fig.suptitle(title)
    return fig, axes


def _components(record: SingleRecordProcessingResult) -> list[str]:
    return list(record.components.keys())


def _combined_legend(ax, twin) -> None:
    lines = ax.get_lines() + twin.get_lines()
    labels = [line.get_label() for line in lines]
    if lines:
        ax.legend(lines, labels, loc="best", fontsize="small")


def _save(fig, output_png: str | Path, output_pdf: str | Path) -> None:
    png = Path(output_png)
    pdf = Path(output_pdf)
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
