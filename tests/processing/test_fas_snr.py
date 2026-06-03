from __future__ import annotations

import numpy as np
import pytest

from filtering_effect.processing.fas import compute_fas
from filtering_effect.processing.snr import compute_snr, konno_ohmachi_smooth, select_flc_from_snr


def test_fas_detects_sine_frequency() -> None:
    dt = 0.01
    time = np.arange(0.0, 10.0, dt)
    signal = np.sin(2 * np.pi * 2.0 * time)
    freq, fas = compute_fas(time, signal)
    dominant = freq[np.argmax(fas)]
    assert dominant == pytest.approx(2.0)


def test_snr_crossing_selects_expected_frequency() -> None:
    freq = np.array([0.0, 0.01, 0.02, 0.05, 0.1])
    snr = np.array([np.nan, 1.0, 2.0, 3.5, 4.0])
    assert select_flc_from_snr(freq, snr, threshold=3.0, flc_min_hz=0.02) == 0.05


def test_snr_crossing_below_min_returns_minimum_frequency() -> None:
    freq = np.array([0.0, 0.01, 0.02, 0.05])
    snr = np.array([np.nan, 3.1, 2.0, 4.0])
    assert select_flc_from_snr(freq, snr, threshold=3.0, flc_min_hz=0.02) == 0.02


def test_snr_crossing_above_min_returns_crossing_frequency() -> None:
    freq = np.array([0.0, 0.01, 0.02, 0.05])
    snr = np.array([np.nan, 2.0, 3.0, 3.5])
    assert select_flc_from_snr(freq, snr, threshold=3.0, flc_min_hz=0.02) == 0.05


def test_snr_equal_to_threshold_is_not_crossing() -> None:
    freq = np.array([0.0, 0.01, 0.02, 0.05])
    snr = np.array([np.nan, 3.0, 3.0, 2.9])
    with pytest.raises(ValueError, match="FAILED_NO_SNR_CROSSING"):
        select_flc_from_snr(freq, snr, threshold=3.0, flc_min_hz=0.02)


def test_konno_smoothing_keeps_size_and_finite_values() -> None:
    freq = np.linspace(0.01, 10.0, 200)
    values = 1.0 + np.sin(freq)
    smoothed = konno_ohmachi_smooth(freq, values, b=20)
    assert smoothed.shape == values.shape
    assert np.isfinite(smoothed).mean() > 0.95


def test_compute_snr_interpolates_noise() -> None:
    freq_signal = np.array([0.0, 1.0, 2.0])
    fas_signal = np.array([1.0, 4.0, 6.0])
    freq_noise = np.array([0.0, 2.0])
    fas_noise = np.array([1.0, 2.0])
    freq, snr = compute_snr(freq_signal, fas_signal, freq_noise, fas_noise)
    assert freq.tolist() == [0.0, 1.0, 2.0]
    assert snr[-1] == 3.0
