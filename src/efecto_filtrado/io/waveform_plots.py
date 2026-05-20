"""Graficos de diagnostico para senales H5 existentes."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


def plot_raw_vs_processed_acceleration(
    signals: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    output_path_png: str | Path,
    output_path_pdf: str | Path,
) -> None:
    """Plot raw and processed acceleration for N/E/Z components."""
    fig, axes = _component_figure(metadata, "Aceleracion cruda vs procesada")
    plot_cfg = _plot_config(metadata)
    for ax, component in zip(axes, _components(metadata), strict=True):
        raw = _get_signal(signals, "raw", component, "acc")
        processed = _get_signal(signals, "processed", component, "acc")
        if raw:
            ax.plot(raw["time"], raw["values"], label=f"{component} raw acc", linewidth=plot_cfg["raw_line_width"])
        if processed:
            ax.plot(
                processed["time"],
                processed["values"],
                label=f"{component} processed acc",
                linewidth=plot_cfg["processed_line_width"],
            )
        _finish_component_axis(ax, component, "Aceleracion (m/s^2)", metadata, show_windows=True)
    _save_figure(fig, output_path_png, output_path_pdf, plot_cfg)


def plot_processed_velocity_displacement(
    signals: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    output_path_png: str | Path,
    output_path_pdf: str | Path,
) -> None:
    """Plot processed velocity and displacement for N/E/Z components."""
    fig, axes = _component_figure(metadata, "Velocidad y desplazamiento procesados")
    plot_cfg = _plot_config(metadata)
    for ax, component in zip(axes, _components(metadata), strict=True):
        velocity = _get_signal(signals, "processed", component, "vel")
        displacement = _get_signal(signals, "processed", component, "dis")
        lines = []
        labels = []
        if velocity:
            line = ax.plot(
                velocity["time"],
                velocity["values"],
                color="tab:blue",
                label=f"{component} processed vel",
                linewidth=plot_cfg["processed_line_width"],
            )[0]
            lines.append(line)
            labels.append(line.get_label())
        ax.set_ylabel("Velocidad (m/s)")
        twin = ax.twinx()
        if displacement:
            line = twin.plot(
                displacement["time"],
                displacement["values"],
                color="tab:orange",
                label=f"{component} processed dis",
                linewidth=plot_cfg["processed_line_width"],
            )[0]
            lines.append(line)
            labels.append(line.get_label())
        twin.set_ylabel("Desplazamiento (m)")
        _add_window_lines(ax, metadata)
        _set_axis_title_or_empty(ax, component, bool(velocity or displacement))
        if lines:
            ax.legend(lines, labels, loc="upper right", fontsize="small")
        ax.grid(True, alpha=0.25)
        ax.set_xlabel("Tiempo (s)")
    _save_figure(fig, output_path_png, output_path_pdf, plot_cfg)


def plot_windows_over_acceleration(
    signals: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    output_path_png: str | Path,
    output_path_pdf: str | Path,
) -> None:
    """Plot processed acceleration and diagnostic time windows."""
    fig, axes = _component_figure(metadata, "Ventanas sobre aceleracion procesada")
    plot_cfg = _plot_config(metadata)
    for ax, component in zip(axes, _components(metadata), strict=True):
        processed = _get_signal(signals, "processed", component, "acc")
        if processed:
            ax.plot(
                processed["time"],
                processed["values"],
                label=f"{component} processed acc",
                linewidth=plot_cfg["processed_line_width"],
            )
        _finish_component_axis(ax, component, "Aceleracion (m/s^2)", metadata, show_windows=True)
    _save_figure(fig, output_path_png, output_path_pdf, plot_cfg)


def _component_figure(metadata: dict[str, Any], title: str):
    plot_cfg = _plot_config(metadata)
    components = _components(metadata)
    fig_height = plot_cfg["panel_height_in"] * len(components)
    fig, axes = plt.subplots(
        len(components),
        1,
        figsize=(plot_cfg["figure_width_in"], fig_height),
        sharex=True,
        constrained_layout=True,
    )
    if len(components) == 1:
        axes = [axes]
    fig.suptitle(title)
    return fig, axes


def _finish_component_axis(
    ax,
    component: str,
    ylabel: str,
    metadata: dict[str, Any],
    *,
    show_windows: bool,
) -> None:
    has_line = bool(ax.lines)
    if show_windows:
        _add_window_lines(ax, metadata)
    _set_axis_title_or_empty(ax, component, has_line)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Tiempo (s)")
    if ax.lines:
        ax.legend(loc="upper right", fontsize="small")
    ax.grid(True, alpha=0.25)


def _add_window_lines(ax, metadata: dict[str, Any]) -> None:
    plot_cfg = _plot_config(metadata)
    colors = {
        "NoiseStart": "tab:gray",
        "tP_rec": "tab:green",
        "tS_rec": "tab:red",
        "S_end": "tab:purple",
        "CodaStart": "tab:brown",
        "CodaEnd": "tab:pink",
    }
    existing_labels = {line.get_label() for line in ax.lines}
    for marker in _window_markers(metadata):
        time = _as_float(metadata.get(marker))
        if np.isnan(time):
            continue
        label = marker if marker not in existing_labels else "_nolegend_"
        ax.axvline(
            time,
            color=colors.get(marker, "black"),
            linestyle="--",
            linewidth=plot_cfg["window_line_width"],
            alpha=0.8,
            label=label,
        )
        existing_labels.add(marker)


def _get_signal(
    signals: dict[str, dict[str, Any]],
    processing_state: str,
    component: str,
    signal_type: str,
) -> dict[str, Any] | None:
    return signals.get(f"{processing_state}_{component}_{signal_type}")


def _set_axis_title_or_empty(ax, component: str, has_line: bool) -> None:
    ax.set_title(f"Componente {component}" if has_line else f"Componente {component} - sin datos")


def _save_figure(fig, output_path_png: str | Path, output_path_pdf: str | Path, plot_cfg: dict[str, Any]) -> None:
    png = Path(output_path_png)
    pdf = Path(output_path_pdf)
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=plot_cfg["dpi"])
    fig.savefig(pdf)
    plt.close(fig)


def _plot_config(metadata: dict[str, Any]) -> dict[str, Any]:
    config = metadata.get("_diagnostics_config", {}).get("plotting", {})
    return {
        "figure_width_in": float(config.get("figure_width_in", 11)),
        "panel_height_in": float(config.get("panel_height_in", 2.6)),
        "dpi": int(config.get("dpi", 180)),
        "raw_line_width": float(config.get("raw_line_width", 0.8)),
        "processed_line_width": float(config.get("processed_line_width", 0.9)),
        "window_line_width": float(config.get("window_line_width", 0.8)),
    }


def _window_markers(metadata: dict[str, Any]) -> list[str]:
    return list(
        metadata.get("_diagnostics_config", {}).get(
            "window_markers",
            ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"],
        )
    )


def _components(metadata: dict[str, Any]) -> list[str]:
    return list(metadata.get("_component_labels", ["N", "E", "Z"]))


def _as_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number
