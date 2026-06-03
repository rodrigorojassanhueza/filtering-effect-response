import numpy as np

from filtering_effect.processing.filters import butterworth_bandpass_frequency_domain
from filtering_effect.replication.filter_transfer_audit import (
    compute_empirical_transfer,
    summarize_empirical_transfer,
)


def test_compute_empirical_transfer_has_expected_columns():
    dt = 0.01
    time = np.arange(0.0, 20.0, dt)
    raw = np.sin(2 * np.pi * 0.2 * time) + np.sin(2 * np.pi * 2.0 * time)
    processed = butterworth_bandpass_frequency_domain(raw, dt, 0.5, 20.0, order=4)
    df = compute_empirical_transfer(raw, processed, dt, flc_h5=0.5, flc_recomputed=0.2, fhc=20.0, order=4)
    assert {"frequency_hz", "H_empirical", "butterworth_gain_h5_flc"}.issubset(df.columns)
    assert len(df) > 10


def test_summarize_empirical_transfer_detects_gain_frequencies():
    freq = np.linspace(0.01, 10.0, 1000)
    h_emp = 1.0 / np.sqrt(1.0 + (0.5 / freq) ** 8)
    df = compute_empirical_transfer(np.ones(2048), np.ones(2048), 0.01, flc_h5=0.5, flc_recomputed=0.2, fhc=20.0)
    df = df.iloc[: freq.size].copy()
    df["frequency_hz"] = freq
    df["H_empirical"] = h_emp
    df["butterworth_gain_h5_flc"] = h_emp
    df["butterworth_gain_recomputed_flc"] = h_emp
    summary = summarize_empirical_transfer(df, flc_h5=0.5, flc_recomputed=0.2)
    assert summary["frequency_of_50_percent_empirical_gain"] > 0
    assert summary["frequency_of_90_percent_empirical_gain"] > summary["frequency_of_50_percent_empirical_gain"]
