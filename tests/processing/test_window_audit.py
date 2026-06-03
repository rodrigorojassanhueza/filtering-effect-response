import numpy as np

from filtering_effect.replication.window_audit import (
    compute_s_end_cav80,
    compute_window_quality_metrics,
    reconstruct_bm16_windows,
)


def test_reconstruct_bm16_windows_valid():
    metadata = {"tP_rec": 10.0, "tS_rec": 20.0, "S_end": 30.0}
    windows = reconstruct_bm16_windows(metadata, t_end=60.0)
    assert windows["DS_BM16"] == 10.0
    assert windows["NoiseStart_BM16"] == 0.0
    assert windows["CodaEnd_BM16"] == 50.0
    assert windows["CodaStart_BM16"] == 40.0


def test_compute_s_end_cav80_returns_expected_time_for_constant_signal():
    time = np.linspace(0.0, 10.0, 101)
    acc = np.ones_like(time)
    s_end = compute_s_end_cav80(time, acc, t_s=2.0, fraction=0.8)
    assert np.isclose(s_end, 8.4, atol=0.11)


def test_compute_window_quality_metrics_flags_invalid_windows():
    time = np.linspace(0.0, 10.0, 101)
    acc = np.sin(time)
    windows = {
        "noise": {"start": 2.0, "end": 1.0},
        "p_wave": {"start": 1.0, "end": 2.0},
        "s_wave": {"start": 2.0, "end": 4.0},
        "coda": {"start": 4.0, "end": 8.0},
    }
    metrics = compute_window_quality_metrics(time, acc, windows)
    assert metrics.iloc[0]["quality_class"] == "INVALID_WINDOWS"


def test_compute_window_quality_metrics_good_noise():
    time = np.linspace(0.0, 40.0, 4001)
    acc = np.zeros_like(time)
    acc[(time >= 12.0) & (time <= 20.0)] = 5.0 * np.sin(2 * np.pi * time[(time >= 12.0) & (time <= 20.0)])
    windows = {
        "noise": {"start": 0.0, "end": 10.0},
        "p_wave": {"start": 10.0, "end": 12.0},
        "s_wave": {"start": 12.0, "end": 20.0},
        "coda": {"start": 20.0, "end": 30.0},
    }
    metrics = compute_window_quality_metrics(time, acc, windows)
    assert metrics.iloc[0]["quality_class"] in {"GOOD_NOISE_WINDOW", "S_WINDOW_LOW_ENERGY"}
