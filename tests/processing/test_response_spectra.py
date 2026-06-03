from __future__ import annotations

import numpy as np
import pytest

from filtering_effect.processing.response_spectra import (
    compute_elastic_response_spectrum,
    compute_pseudo_spectral_acceleration,
    compute_response_history_single_period,
    include_pga_at_zero_period,
    validate_periods,
)


def test_validate_periods_positive_sorted_pass() -> None:
    periods = validate_periods(np.array([0.05, 0.1, 1.0]))

    assert periods.tolist() == [0.05, 0.1, 1.0]


def test_validate_periods_negative_fails() -> None:
    with pytest.raises(ValueError, match="positive"):
        validate_periods(np.array([0.1, -1.0]))


def test_zero_acceleration_produces_zero_response() -> None:
    time = np.arange(0.0, 5.0, 0.01)
    acc = np.zeros_like(time)

    result = compute_elastic_response_spectrum(time, acc, np.array([0.1, 0.5, 1.0]))

    assert np.allclose(result.sd, 0.0)
    assert np.allclose(result.psa, 0.0)
    assert np.allclose(result.psv, 0.0)
    assert result.algorithm == "nigam_jennings"


def test_sinuseidal_input_produces_finite_response() -> None:
    time = np.arange(0.0, 20.0, 0.01)
    acc = 0.05 * np.sin(2.0 * np.pi * time)

    result = compute_elastic_response_spectrum(time, acc, np.array([0.2, 0.5, 1.0, 2.0]))

    assert np.all(np.isfinite(result.sd))
    assert np.all(np.isfinite(result.psa))
    assert np.all(result.psa >= 0.0)


def test_short_period_psa_approaches_pga_limit() -> None:
    time = np.arange(0.0, 5.0, 0.01)
    acc = np.array([(-1.0) ** i for i in range(time.size)], dtype=float) * 0.3

    result = compute_elastic_response_spectrum(time, acc, np.array([0.01]))

    assert result.psa[0] == pytest.approx(0.3)
    assert "PGA high-frequency limit" in result.notes


def test_response_history_single_period_lengths_match_time() -> None:
    time = np.arange(0.0, 10.0, 0.01)
    acc = 0.1 * np.sin(2.0 * np.pi * time / 1.5)

    history = compute_response_history_single_period(time, acc, period=1.0, damping=0.05)

    assert history.relative_displacement.shape == time.shape
    assert history.relative_velocity.shape == time.shape
    assert history.relative_acceleration.shape == time.shape
    assert history.oscillator_absolute_acceleration.shape == time.shape
    assert history.damping == pytest.approx(0.05)


def test_damping_is_fraction_not_percent() -> None:
    time = np.arange(0.0, 5.0, 0.01)
    acc = np.zeros_like(time)

    result = compute_elastic_response_spectrum(time, acc, np.array([0.5]), damping=0.05)

    assert result.damping == pytest.approx(0.05)
    with pytest.raises(ValueError, match="use 0.05 for 5%"):
        compute_elastic_response_spectrum(time, acc, np.array([0.5]), damping=5.0)


def test_compute_pseudo_spectral_acceleration_wrapper() -> None:
    time = np.arange(0.0, 5.0, 0.01)
    acc = np.zeros_like(time)

    psa = compute_pseudo_spectral_acceleration(time, acc, np.array([0.25, 1.0]))

    assert psa.shape == (2,)
    assert np.allclose(psa, 0.0)


def test_include_pga_at_zero_period_is_explicit_helper() -> None:
    periods = np.array([0.1, 1.0])
    psa = np.array([2.0, 1.0])

    out_periods, out_psa = include_pga_at_zero_period(periods, psa, pga=3.0)

    assert out_periods.tolist() == [0.0, 0.1, 1.0]
    assert out_psa.tolist() == [3.0, 2.0, 1.0]
