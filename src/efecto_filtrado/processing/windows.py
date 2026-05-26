"""Construccion y validacion de ventanas de procesamiento desde metadata H5."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np


@dataclass(frozen=True)
class ProcessingWindow:
    """Window with start/end times in seconds."""

    name: str
    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


def get_windows_from_h5_metadata(metadata: dict[str, Any]) -> dict[str, ProcessingWindow]:
    """Build noise, P, S and coda windows from H5 metadata."""
    values = _metadata_values(metadata)
    required = ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"]
    missing = [key for key in required if _is_missing(values.get(key))]
    if missing:
        raise ValueError(f"Missing H5 window metadata: {', '.join(missing)}")

    windows = {
        "noise": ProcessingWindow("noise", float(values["NoiseStart"]), float(values["tP_rec"])),
        "p_wave": ProcessingWindow("p_wave", float(values["tP_rec"]), float(values["tS_rec"])),
        "s_wave": ProcessingWindow("s_wave", float(values["tS_rec"]), float(values["S_end"])),
        "coda": ProcessingWindow("coda", float(values["CodaStart"]), float(values["CodaEnd"])),
    }
    _validate_window_order(windows)
    return windows


def validate_windows_against_time(
    windows: dict[str, ProcessingWindow],
    time: np.ndarray,
    *,
    tolerance: float = 0.0,
) -> list[str]:
    """Return warnings for windows outside the record time range."""
    warnings: list[str] = []
    if time.size == 0:
        return ["Time vector is empty."]
    t_min = float(np.nanmin(time))
    t_max = float(np.nanmax(time))
    tol = max(float(tolerance), 0.0)
    for window in windows.values():
        if window.start < t_min - tol or window.end > t_max + tol:
            warnings.append(
                f"Window {window.name} [{window.start}, {window.end}] is outside record range [{t_min}, {t_max}]."
            )
        if window.duration <= 0:
            warnings.append(f"Window {window.name} has non-positive duration.")
    return warnings


def slice_signal_by_time(
    time: np.ndarray,
    signal: np.ndarray,
    t_start: float,
    t_end: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a signal by inclusive start and end times."""
    time_arr = np.asarray(time, dtype=float)
    signal_arr = np.asarray(signal, dtype=float)
    if time_arr.shape != signal_arr.shape:
        raise ValueError("time and signal must have the same shape.")
    if t_end <= t_start:
        raise ValueError("t_end must be greater than t_start.")
    mask = (time_arr >= float(t_start)) & (time_arr <= float(t_end))
    return time_arr[mask], signal_arr[mask]


def windows_to_rows(windows: dict[str, ProcessingWindow]) -> list[dict[str, float | str]]:
    """Convert windows to serializable rows."""
    return [
        {"window": window.name, "start": window.start, "end": window.end, "duration": window.duration}
        for window in windows.values()
    ]


def _metadata_values(metadata: dict[str, Any]) -> dict[str, Any]:
    if "metadata" in metadata and isinstance(metadata["metadata"], dict):
        return metadata["metadata"]
    return metadata


def _validate_window_order(windows: dict[str, ProcessingWindow]) -> None:
    for window in windows.values():
        if window.duration <= 0:
            raise ValueError(f"Window {window.name} has non-positive duration.")
    if not (windows["noise"].start <= windows["noise"].end <= windows["p_wave"].end <= windows["s_wave"].end):
        raise ValueError("Noise/P/S windows are not monotonically increasing.")
    if windows["coda"].end <= windows["coda"].start:
        raise ValueError("Coda window has non-positive duration.")


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    return math.isnan(number)
