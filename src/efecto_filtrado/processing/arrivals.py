"""Resolution and traceability helpers for Bastias H5 arrival metadata."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from collections.abc import Mapping
from typing import Any

import numpy as np


H5_ARRIVAL_SOURCE = "h5_metadata"
H5_WINDOW_FIELDS = ("NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd")

_FIELD_ALIASES = {
    "NoiseStart": ("NoiseStart", "NoiseStart_h5", "noise_start"),
    "tP_rec": ("tP_rec", "tP_rec_h5", "tP", "P_arrival", "P_arrival_h5"),
    "tS_rec": ("tS_rec", "tS_rec_h5", "tS", "S_arrival", "S_arrival_h5"),
    "S_end": ("S_end", "S_end_h5", "tS_end"),
    "CodaStart": ("CodaStart", "CodaStart_h5", "coda_start"),
    "CodaEnd": ("CodaEnd", "CodaEnd_h5", "coda_end"),
}


@dataclass(frozen=True)
class H5ArrivalWindows:
    """Arrival and processing-window markers resolved from H5 metadata."""

    source: str
    noise_start: float
    p_arrival: float
    s_arrival: float
    s_end: float
    coda_start: float
    coda_end: float
    p_duration: float
    s_duration: float
    noise_duration: float
    coda_duration: float
    status: str = "OK"

    def as_dict(self) -> dict[str, float | str]:
        """Return a serializable representation."""
        return asdict(self)


@dataclass(frozen=True)
class AriasTriggerClassification:
    """Late-trigger classification based on Arias-duration ratios."""

    source: str
    status: str
    is_late_trigger: bool
    threshold: float
    start_time: float
    t_5: float
    t_95: float
    d00_05: float
    d05_95: float
    ratio_d00_05_over_d05_95: float

    def as_dict(self) -> dict[str, bool | float | str]:
        """Return a serializable representation."""
        return asdict(self)


def resolve_h5_arrival_windows(metadata: Mapping[str, Any]) -> H5ArrivalWindows:
    """Resolve P/S arrivals and derived window durations from H5 metadata."""
    values = _metadata_values(metadata)
    resolved = {field: _first_finite(values, _FIELD_ALIASES[field]) for field in H5_WINDOW_FIELDS}
    missing = [field for field, value in resolved.items() if _is_missing(value)]
    if missing:
        raise ValueError(f"Missing H5 arrival/window metadata: {', '.join(missing)}")

    noise_start = float(resolved["NoiseStart"])
    p_arrival = float(resolved["tP_rec"])
    s_arrival = float(resolved["tS_rec"])
    s_end = float(resolved["S_end"])
    coda_start = float(resolved["CodaStart"])
    coda_end = float(resolved["CodaEnd"])
    _validate_h5_window_order(noise_start, p_arrival, s_arrival, s_end, coda_start, coda_end)

    return H5ArrivalWindows(
        source=H5_ARRIVAL_SOURCE,
        noise_start=noise_start,
        p_arrival=p_arrival,
        s_arrival=s_arrival,
        s_end=s_end,
        coda_start=coda_start,
        coda_end=coda_end,
        p_duration=s_arrival - p_arrival,
        s_duration=s_end - s_arrival,
        noise_duration=p_arrival - noise_start,
        coda_duration=coda_end - coda_start,
    )


def classify_late_trigger_from_arias(
    time: np.ndarray,
    acc: np.ndarray,
    *,
    threshold: float = 0.05,
    gravity: float = 9.80665,
) -> AriasTriggerClassification:
    """Classify late trigger using the D00-05/D05-95 Arias-duration rule."""
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be a positive finite number.")
    from efecto_filtrado.processing.intensities import compute_significant_durations

    time_arr = np.asarray(time, dtype=float)
    if time_arr.ndim != 1 or time_arr.size < 2:
        raise ValueError("time must be a one-dimensional array with at least two samples.")
    durations = compute_significant_durations(time_arr, np.asarray(acc, dtype=float), gravity=gravity)
    start_time = float(time_arr[0])
    d00_05 = durations.t_5 - start_time
    d05_95 = durations.ds_5_95
    if not all(np.isfinite(value) for value in (durations.t_5, durations.t_95, d00_05, d05_95)) or d05_95 <= 0:
        return AriasTriggerClassification(
            source="arias_D00-05_over_D05-95",
            status="INVALID_ARIAS_DURATION",
            is_late_trigger=False,
            threshold=float(threshold),
            start_time=start_time,
            t_5=float(durations.t_5),
            t_95=float(durations.t_95),
            d00_05=float(d00_05),
            d05_95=float(d05_95),
            ratio_d00_05_over_d05_95=math.nan,
        )
    ratio = float(d00_05 / d05_95)
    is_late = ratio < float(threshold)
    return AriasTriggerClassification(
        source="arias_D00-05_over_D05-95",
        status="LATE_TRIGGER" if is_late else "ON_TIME_TRIGGER",
        is_late_trigger=is_late,
        threshold=float(threshold),
        start_time=start_time,
        t_5=float(durations.t_5),
        t_95=float(durations.t_95),
        d00_05=float(d00_05),
        d05_95=float(d05_95),
        ratio_d00_05_over_d05_95=ratio,
    )


def select_taper_from_trigger(
    trigger: AriasTriggerClassification,
    *,
    default_taper: str = "none",
    late_trigger_taper: str = "cosine_5_percent",
) -> str:
    """Return the taper policy implied by a trigger classification."""
    return late_trigger_taper if trigger.is_late_trigger else default_taper


def _metadata_values(metadata: Mapping[str, Any]) -> Mapping[str, Any]:
    nested = metadata.get("metadata") if isinstance(metadata, Mapping) else None
    if isinstance(nested, Mapping):
        return nested
    return metadata


def _first_finite(metadata: Mapping[str, Any], aliases: tuple[str, ...]) -> float:
    for alias in aliases:
        if alias not in metadata:
            continue
        value = _safe_float(metadata[alias])
        if np.isfinite(value):
            return value
    return math.nan


def _safe_float(value: Any) -> float:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return math.nan
        return _safe_float(value.flat[0])
    if isinstance(value, (list, tuple)):
        if not value:
            return math.nan
        return _safe_float(value[0])
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _validate_h5_window_order(
    noise_start: float,
    p_arrival: float,
    s_arrival: float,
    s_end: float,
    coda_start: float,
    coda_end: float,
) -> None:
    if not (noise_start <= p_arrival < s_arrival < s_end):
        raise ValueError("H5 Noise/P/S windows are not monotonically increasing.")
    if coda_end <= coda_start:
        raise ValueError("H5 Coda window has non-positive duration.")


def _is_missing(value: Any) -> bool:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return True
    return not np.isfinite(number)
