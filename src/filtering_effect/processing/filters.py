"""Butterworth filters applied in the frequency domain."""

from __future__ import annotations

import numpy as np


def butterworth_highpass_gain(freq: np.ndarray, fc: float, order: int) -> np.ndarray:
    """Return real high-pass Butterworth amplitude gain."""
    freq_arr = np.asarray(freq, dtype=float)
    fc = float(fc)
    if fc <= 0:
        return np.ones_like(freq_arr)
    gain = np.zeros_like(freq_arr, dtype=float)
    positive = freq_arr > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        gain[positive] = 1.0 / np.sqrt(1.0 + (fc / freq_arr[positive]) ** (2 * int(order)))
    return gain


def butterworth_lowpass_gain(freq: np.ndarray, fc: float, order: int) -> np.ndarray:
    """Return real low-pass Butterworth amplitude gain."""
    freq_arr = np.asarray(freq, dtype=float)
    fc = float(fc)
    if fc <= 0:
        return np.ones_like(freq_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        gain = 1.0 / np.sqrt(1.0 + (freq_arr / fc) ** (2 * int(order)))
    gain[~np.isfinite(gain)] = 0.0
    return gain


def butterworth_bandpass_gain(freq: np.ndarray, flc: float, fhc: float, order: int = 4) -> np.ndarray:
    """Return band-pass gain as high-pass times low-pass gains."""
    return butterworth_highpass_gain(freq, flc, order) * butterworth_lowpass_gain(freq, fhc, order)


def butterworth_bandpass_frequency_domain(
    signal: np.ndarray,
    dt: float,
    flc: float,
    fhc: float,
    order: int = 4,
) -> np.ndarray:
    """Apply an acausal Butterworth band-pass in the frequency domain."""
    signal_arr = np.asarray(signal, dtype=float)
    freq = np.fft.rfftfreq(signal_arr.size, d=float(dt))
    spectrum = np.fft.rfft(signal_arr)
    gain = butterworth_bandpass_gain(freq, flc, fhc, order=order)
    filtered = np.fft.irfft(spectrum * gain, n=signal_arr.size)
    return filtered.real
