from __future__ import annotations

import math

import numpy as np
import pytest

from efecto_filtrado.processing.intensities import (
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


def test_compute_mean_period_for_sinusoid_is_close_to_period() -> None:
    period = 2.0
    time = np.arange(0.0, 40.0, 0.01)
    acc = np.sin(2.0 * np.pi * time / period)

    tm = compute_mean_period(time, acc)

    assert tm is not None
    assert tm == pytest.approx(period, rel=0.05)
