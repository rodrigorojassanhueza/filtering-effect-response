"""Small plotting helpers shared by figure modules."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from filtering_effect.core.numeric import safe_float


def add_vertical_marker(
    ax: plt.Axes,
    value: Any,
    label: str,
    color: str,
    *,
    alpha: float = 1.0,
    linewidth: float = 1.0,
) -> None:
    """Draw one vertical marker when ``value`` is finite."""

    number = safe_float(value)
    if np.isfinite(number):
        ax.axvline(number, color=color, linestyle="--", alpha=alpha, linewidth=linewidth, label=label)


def save_png_pdf(fig: plt.Figure, output_png: str | Path, output_pdf: str | Path, *, dpi: int = 180) -> None:
    """Save a figure to PNG/PDF and close it."""

    png = Path(output_png)
    pdf = Path(output_pdf)
    png.parent.mkdir(parents=True, exist_ok=True)
    pdf.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=dpi)
    fig.savefig(pdf)
    plt.close(fig)


def format_finite_metric(value: float) -> str:
    """Format a finite metric or return ``n/a``."""

    return f"{value:.4g}" if np.isfinite(value) else "n/a"
