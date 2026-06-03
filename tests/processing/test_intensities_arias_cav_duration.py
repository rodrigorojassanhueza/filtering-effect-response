from __future__ import annotations

import math

import numpy as np
import pytest

from filtering_effect.processing.intensities import (
    compute_arias_cumulative,
    compute_arias_intensity,
    compute_cav,
    compute_intensity_set,
    compute_mean_period,
    compute_significant_durations,
)


def _constant_acceleration(duration: float = 10.0, amplitude: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    time = np.linspace(0.0, duration, 1001)
    acc = np.full_like(time, amplitude)
    return time, acc


def test_cav_constant_acceleration() -> None:
    duration = 10.0
    amplitude = 2.0
    time, acc = _constant_acceleration(duration=duration, amplitude=amplitude)

    assert compute_cav(time, acc) == pytest.approx(abs(amplitude) * duration)


def test_arias_constant_acceleration() -> None:
    duration = 10.0
    amplitude = 2.0
    gravity = 9.80665
    time, acc = _constant_acceleration(duration=duration, amplitude=amplitude)

    expected = math.pi / (2.0 * gravity) * amplitude**2 * duration

    assert compute_arias_intensity(time, acc, gravity=gravity) == pytest.approx(expected)


def test_arias_cumulative_returns_normalized_curve() -> None:
    time, acc = _constant_acceleration(duration=10.0, amplitude=2.0)

    cumulative = compute_arias_cumulative(time, acc)

    assert cumulative["normalized_arias_intensity"][0] == pytest.approx(0.0)
    assert cumulative["normalized_arias_intensity"][-1] == pytest.approx(1.0)
    assert cumulative["arias_intensity"] == pytest.approx(compute_arias_intensity(time, acc))


def test_significant_duration_constant_acceleration_is_linear() -> None:
    duration = 10.0
    time, acc = _constant_acceleration(duration=duration, amplitude=2.0)

    result = compute_significant_durations(time, acc)

    assert result.t_5 == pytest.approx(0.05 * duration)
    assert result.t_75 == pytest.approx(0.75 * duration)
    assert result.t_95 == pytest.approx(0.95 * duration)
    assert result.ds_5_75 == pytest.approx(0.70 * duration)
    assert result.ds_5_95 == pytest.approx(0.90 * duration)


def test_compute_intensity_set_allows_missing_velocity_and_displacement() -> None:
    time, acc = _constant_acceleration(duration=5.0, amplitude=1.5)

    result = compute_intensity_set(time, acc, vel=None, dis=None)

    assert result.pga == pytest.approx(1.5)
    assert result.pgv is None
    assert result.pgd is None
    assert "PGV not computed" in result.notes
    assert "PGD not computed" in result.notes


def test_compute_mean_period_for_sinuseid_is_close_to_period() -> None:
    period = 2.0
    time = np.arange(0.0, 40.0, 0.01)
    acc = np.sin(2.0 * np.pi * time / period)

    tm = compute_mean_period(time, acc)

    assert tm is not None
    assert tm == pytest.approx(period, rel=0.05)


def test_compute_mean_period_frequency_limits_exclude_out_of_band_energy() -> None:
    """Low-frequency content below freq_min must not bias Tm upward."""
    dt = 0.005
    time = np.arange(0.0, 120.0, dt)
    # Dominant energy at 1 Hz (T=1 s) plus large low-frequency component at 0.05 Hz (T=20 s)
    acc = np.sin(2.0 * np.pi * 1.0 * time) + 5.0 * np.sin(2.0 * np.pi * 0.05 * time)

    tm_unrestricted = compute_mean_period(time, acc)
    tm_restricted = compute_mean_period(time, acc, freq_min=0.25, freq_max=25.0)

    # Without limits, the 0.05 Hz (T=20 s) component dominates and biases Tm high
    assert tm_unrestricted is not None and tm_restricted is not None
    # Restricted Tm should be much closer to 1 s than unrestricted
    assert abs(tm_restricted - 1.0) < abs(tm_unrestricted - 1.0)
    assert tm_restricted == pytest.approx(1.0, abs=0.3)


def test_compute_intensity_set_tm_uses_025_to_25_hz_range() -> None:
    """compute_intensity_set must not include sub-0.25 Hz energy in Tm."""
    dt = 0.005
    time = np.arange(0.0, 120.0, dt)
    # Same signal as above: 1 Hz signal + strong 0.05 Hz bias
    acc = np.sin(2.0 * np.pi * 1.0 * time) + 5.0 * np.sin(2.0 * np.pi * 0.05 * time)

    result = compute_intensity_set(time, acc)
    tm_free = compute_mean_period(time, acc)
    tm_restricted = compute_mean_period(time, acc, freq_min=0.25, freq_max=25.0)

    assert result.mean_period is not None
    # compute_intensity_set must match the restricted Tm, not the unrestricted one
    assert result.mean_period == pytest.approx(tm_restricted, rel=1e-6)
    # And it must differ from the unrestricted version when low-frequency energy is present
    assert abs(result.mean_period - tm_free) > 0.1
