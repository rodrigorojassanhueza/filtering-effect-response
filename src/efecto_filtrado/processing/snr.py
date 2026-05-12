"""SNR utilities including Konno-Ohmachi smoothing."""

from __future__ import annotations

import math

import numpy as np

from efecto_filtrado.processing.fas import resample_or_interpolate_fas


def konno_ohmachi_smooth(freq: np.ndarray, values: np.ndarray, b: float = 20) -> np.ndarray:
    """Smooth values on a logarithmic frequency axis with Konno-Ohmachi weights."""
    freq_arr = np.asarray(freq, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    smoothed = np.full_like(values_arr, np.nan, dtype=float)
    positive = (freq_arr > 0) & np.isfinite(freq_arr) & np.isfinite(values_arr)
    if positive.sum() == 0:
        return smoothed
    freq_pos = freq_arr[positive]
    values_pos = values_arr[positive]
    for idx, f0 in enumerate(freq_arr):
        if f0 <= 0 or not np.isfinite(f0):
            continue
        weights = _konno_weights(freq_pos, f0, b)
        total = np.sum(weights)
        if total > 0:
            smoothed[idx] = float(np.sum(weights * values_pos) / total)
    return smoothed


def compute_snr(
    freq_signal: np.ndarray,
    fas_signal: np.ndarray,
    freq_noise: np.ndarray,
    fas_noise: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute SNR by interpolating noise FAS to signal frequencies."""
    freq = np.asarray(freq_signal, dtype=float)
    signal = np.asarray(fas_signal, dtype=float)
    noise = resample_or_interpolate_fas(freq_noise, fas_noise, freq)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = signal / noise
    snr[~np.isfinite(snr)] = np.nan
    return freq, snr


def select_flc_from_snr(
    freq: np.ndarray,
    snr: np.ndarray,
    threshold: float = 3.0,
    flc_min_hz: float = 0.02,
) -> float:
    """Select first frequency where SNR crosses a threshold."""
    freq_arr = np.asarray(freq, dtype=float)
    snr_arr = np.asarray(snr, dtype=float)
    mask = (freq_arr >= float(flc_min_hz)) & np.isfinite(freq_arr) & np.isfinite(snr_arr)
    crossing = np.where(mask & (snr_arr >= float(threshold)))[0]
    if crossing.size == 0:
        raise ValueError("FAILED_NO_SNR_CROSSING")
    return float(max(freq_arr[crossing[0]], flc_min_hz))


def _konno_weights(freq: np.ndarray, f0: float, b: float) -> np.ndarray:
    ratio = np.asarray(freq, dtype=float) / float(f0)
    x = float(b) * np.log10(ratio)
    weights = np.ones_like(x)
    nonzero = np.abs(x) > 1.0e-12
    weights[nonzero] = (np.sin(x[nonzero]) / x[nonzero]) ** 4
    weights[~np.isfinite(weights)] = 0.0
    return weights
