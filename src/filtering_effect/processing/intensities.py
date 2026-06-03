"""Pure intensity-measure kernels for processed time-series arrays."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from filtering_effect.processing.fas import compute_fas


@dataclass(frozen=True)
class TimeSeriesValidation:
    """Basic metadata for to validated one-dimensional time series."""

    dt: float
    n_samples: int
    start_time: float
    end_time: float
    duration: float
    max_dt_error: float


@dataclass(frozen=True)
class SignificantDurationResults:
    """Arias-intensity percentile times and significant durations."""

    t_5: float
    t_75: float
    t_95: float
    ds_5_75: float
    ds_5_95: float


@dataclass(frozen=True)
class IntensityResults:
    """Scalar intensity measures computed from available processed arrays."""

    pga: float
    pgv: float | None
    pgd: float | None
    arias_intensity: float
    cav: float
    ds_5_75: float
    ds_5_95: float
    significant_duration_start_5: float
    significant_duration_75: float
    significant_duration_95: float
    mean_period: float | None
    units_acceleration: str
    units_velocity: str | None
    units_displacement: str | None
    notes: str = ""


def validate_time_series(time: np.ndarray, values: np.ndarray, name: str = "signal") -> TimeSeriesValidation:
    """Validate one 1D time series and return its sampling metadata."""
    time_arr = np.asarray(time, dtype=float)
    value_arr = np.asarray(values, dtype=float)
    if time_arr.ndim != 1:
        raise ValueError("time must be one-dimensional.")
    if value_arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional.")
    if time_arr.size != value_arr.size:
        raise ValueError(f"time and {name} must have the same length.")
    if time_arr.size < 2:
        raise ValueError(f"{name} must have at least two samples.")
    if not np.all(np.isfinite(time_arr)):
        raise ValueError("time contains NaN or infinite values.")
    if not np.all(np.isfinite(value_arr)):
        raise ValueError(f"{name} contains NaN or infinite values.")
    diffs = np.diff(time_arr)
    if np.any(diffs <= 0):
        raise ValueError("time must be strictly increasing.")
    dt = float(np.median(diffs))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("time step must be positive and finite.")
    max_dt_error = float(np.max(np.abs(diffs - dt))) if diffs.size else 0.0
    tolerance = max(1.0e-9, 1.0e-6 * abs(dt))
    if max_dt_error > tolerance:
        raise ValueError("time step must be approximately constant.")
    return TimeSeriesValidation(
        dt=dt,
        n_samples=int(time_arr.size),
        start_time=float(time_arr[0]),
        end_time=float(time_arr[-1]),
        duration=float(time_arr[-1] - time_arr[0]),
        max_dt_error=max_dt_error,
    )


def compute_peak_abs(values: np.ndarray) -> float:
    """Return the peak absolute value of a finite time series."""
    arr = np.asarray(values, dtype=float)
    if arr.ndim != 1:
        raise ValueError("values must be one-dimensional.")
    if arr.size == 0:
        raise ValueError("values must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("values contains NaN or infinite values.")
    return float(np.max(np.abs(arr)))


def compute_pga(acc: np.ndarray) -> float:
    """Compute peak ground acceleration, PGA = max(|a(t)|)."""
    return compute_peak_abs(acc)


def compute_pgv(vel: np.ndarray) -> float:
    """Compute peak ground velocity, PGV = max(|v(t)|)."""
    return compute_peak_abs(vel)


def compute_pgd(dis: np.ndarray) -> float:
    """Compute peak ground displacement, PGD = max(|d(t)|)."""
    return compute_peak_abs(dis)


def compute_arias_intensity(time: np.ndarray, acc: np.ndarray, gravity: float = 9.80665) -> float:
    """Compute Arias intensity using trapezoidal integration.

    Ia = pi / (2 g) * integral a(t)^2 dt. If acceleration and gravity are in
    m/s^2, Arias intensity is returned in m/s.
    """
    _validate_gravity(gravity)
    validate_time_series(time, acc, name="acceleration")
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    integral = float(np.trapezoid(acc_arr**2, time_arr))
    return math.pi / (2.0 * float(gravity)) * integral


def compute_cav(time: np.ndarray, acc: np.ndarray) -> float:
    """Compute cumulative absolute velocity, CAV = integral |a(t)| dt."""
    validate_time_series(time, acc, name="acceleration")
    return float(np.trapezoid(np.abs(np.asarray(acc, dtype=float)), np.asarray(time, dtype=float)))


def compute_arias_cumulative(
    time: np.ndarray,
    acc: np.ndarray,
    gravity: float = 9.80665,
) -> dict[str, np.ndarray | float]:
    """Return cumulative Arias intensity and its normalized curve."""
    _validate_gravity(gravity)
    validate_time_series(time, acc, name="acceleration")
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    increments = 0.5 * (acc_arr[:-1] ** 2 + acc_arr[1:] ** 2) * np.diff(time_arr)
    cumulative_integral = np.r_[0.0, np.cumsum(increments)]
    cumulative_arias = math.pi / (2.0 * float(gravity)) * cumulative_integral
    final = float(cumulative_arias[-1])
    if final > 0.0 and np.isfinite(final):
        normalized = cumulative_arias / final
    else:
        normalized = np.zeros_like(cumulative_arias)
    return {
        "time": time_arr.copy(),
        "cumulative_arias_intensity": cumulative_arias,
        "normalized_arias_intensity": normalized,
        "arias_intensity": final,
    }


def compute_significant_durations(
    time: np.ndarray,
    acc: np.ndarray,
    gravity: float = 9.80665,
) -> SignificantDurationResults:
    """Compute Arias significant durations Ds_5_75 and Ds_5_95."""
    cumulative = compute_arias_cumulative(time, acc, gravity=gravity)
    time_arr = np.asarray(cumulative["time"], dtype=float)
    normalized = np.asarray(cumulative["normalized_arias_intensity"], dtype=float)
    if normalized.size == 0 or float(normalized[-1]) <= 0.0:
        return SignificantDurationResults(math.nan, math.nan, math.nan, math.nan, math.nan)
    t_5 = _time_at_fraction(time_arr, normalized, 0.05)
    t_75 = _time_at_fraction(time_arr, normalized, 0.75)
    t_95 = _time_at_fraction(time_arr, normalized, 0.95)
    return SignificantDurationResults(
        t_5=t_5,
        t_75=t_75,
        t_95=t_95,
        ds_5_75=t_75 - t_5,
        ds_5_95=t_95 - t_5,
    )


def compute_fourier_amplitude_spectrum_for_tm(
    time: np.ndarray,
    acc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute FAS used by the mean-period definition."""
    validate_time_series(time, acc, name="acceleration")
    return compute_fas(np.asarray(time, dtype=float), np.asarray(acc, dtype=float))


def compute_mean_period(
    time: np.ndarray,
    acc: np.ndarray,
    freq_min: float | None = None,
    freq_max: float | None = None,
) -> float | None:
    """Compute mean period Tm = sum(C_i^2 / f_i) / sum(C_i^2).

    C_i is Fourier amplitude at positive frequency f_i. The zero-frequency
    ordinate is always excluded.
    """
    freq, fas = compute_fourier_amplitude_spectrum_for_tm(time, acc)
    mask = np.isfinite(freq) & np.isfinite(fas) & (freq > 0.0)
    if freq_min is not None:
        mask &= freq >= float(freq_min)
    if freq_max is not None:
        mask &= freq <= float(freq_max)
    if not np.any(mask):
        return None
    freq_sel = freq[mask]
    power = fas[mask] ** 2
    denominator = float(np.sum(power))
    if denominator <= 0.0 or not np.isfinite(denominator):
        return None
    return float(np.sum(power / freq_sel) / denominator)


def compute_intensity_set(
    time: np.ndarray,
    acc: np.ndarray,
    vel: np.ndarray | None = None,
    dis: np.ndarray | None = None,
    gravity: float = 9.80665,
    units_acceleration: str = "m/s^2",
    units_velocity: str | None = "m/s",
    units_displacement: str | None = "m",
) -> IntensityResults:
    """Compute available scalar intensity measures from processed arrays."""
    validate_time_series(time, acc, name="acceleration")
    notes: list[str] = []
    pgv: float | None
    pgd: float | None
    if vel is None:
        pgv = None
        units_velocity_out = None
        notes.append("PGV not computed because velocity was not provided.")
    else:
        validate_time_series(time, vel, name="velocity")
        pgv = compute_pgv(vel)
        units_velocity_out = units_velocity
    if dis is None:
        pgd = None
        units_displacement_out = None
        notes.append("PGD not computed because displacement was not provided.")
    else:
        validate_time_series(time, dis, name="displacement")
        pgd = compute_pgd(dis)
        units_displacement_out = units_displacement
    durations = compute_significant_durations(time, acc, gravity=gravity)
    return IntensityResults(
        pga=compute_pga(acc),
        pgv=pgv,
        pgd=pgd,
        arias_intensity=compute_arias_intensity(time, acc, gravity=gravity),
        cav=compute_cav(time, acc),
        ds_5_75=durations.ds_5_75,
        ds_5_95=durations.ds_5_95,
        significant_duration_start_5=durations.t_5,
        significant_duration_75=durations.t_75,
        significant_duration_95=durations.t_95,
        mean_period=compute_mean_period(time, acc, freq_min=0.25, freq_max=25.0),
        units_acceleration=units_acceleration,
        units_velocity=units_velocity_out,
        units_displacement=units_displacement_out,
        notes=" ".join(notes),
    )


def _validate_gravity(gravity: float) -> None:
    try:
        value = float(gravity)
    except (TypeError, ValueError):
        raise ValueError("gravity must be a positive finite number.") from None
    if not np.isfinite(value) or value <= 0:
        raise ValueError("gravity must be a positive finite number.")


def _time_at_fraction(time: np.ndarray, normalized: np.ndarray, fraction: float) -> float:
    if fraction <= 0:
        return float(time[0])
    if fraction >= 1:
        return float(time[-1])
    monotonic = np.maximum.accumulate(normalized)
    return float(np.interp(float(fraction), monotonic, time))
