"""Fourier amplitude spectra utilities."""

from __future__ import annotations

import numpy as np


def compute_fas(
    time: np.ndarray,
    signal: np.ndarray,
    taper: str | None = None,
    nfft: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute one-sided Fourier amplitude spectrum using a real FFT."""
    time_arr = np.asarray(time, dtype=float)
    signal_arr = np.asarray(signal, dtype=float)
    if time_arr.size != signal_arr.size:
        raise ValueError("time and signal must have the same length.")
    if time_arr.size < 2:
        raise ValueError("At least two samples are required to compute FAS.")
    dt = float(np.median(np.diff(time_arr)))
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("A positive median dt is required to compute FAS.")
    values = signal_arr.copy()
    if taper is not None:
        values = _apply_taper(values, taper)
    fft_size = int(nfft) if nfft is not None else values.size
    if fft_size < values.size:
        raise ValueError("nfft cannot be smaller than signal length.")
    freq = np.fft.rfftfreq(fft_size, d=dt)
    fas = np.abs(np.fft.rfft(values, n=fft_size))
    return freq, fas


def resample_or_interpolate_fas(
    freq_source: np.ndarray,
    fas_source: np.ndarray,
    freq_target: np.ndarray,
) -> np.ndarray:
    """Interpolate FAS values to a target frequency vector."""
    freq_src = np.asarray(freq_source, dtype=float)
    fas_src = np.asarray(fas_source, dtype=float)
    freq_tgt = np.asarray(freq_target, dtype=float)
    if freq_src.size == 0:
        return np.full_like(freq_tgt, np.nan, dtype=float)
    return np.interp(freq_tgt, freq_src, fas_src, left=np.nan, right=np.nan)


def _apply_taper(values: np.ndarray, taper: str) -> np.ndarray:
    if taper.lower() in {"hann", "hanning"}:
        return values * np.hanning(values.size)
    raise ValueError(f"Unsupported taper: {taper}")
