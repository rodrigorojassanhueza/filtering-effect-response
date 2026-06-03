from __future__ import annotations

import numpy as np

from filtering_effect.processing.process_bastias_single import compute_fhc_from_sampling_rate, process_component_bastias


def test_process_component_bastias_synthetic_signal_runs() -> None:
    dt = 0.01
    time = np.arange(0.0, 10.0, dt)
    acc = np.zeros_like(time)
    acc += 0.01 * np.sin(2 * np.pi * 1.0 * time)
    s_mask = (time >= 4.0) & (time <= 8.0)
    acc[s_mask] += 2.0 * np.sin(2 * np.pi * 2.0 * time[s_mask])
    metadata = _metadata()
    config = _config(threshold=1.2)
    result = process_component_bastias(time, acc, "N", metadata, config)
    assert result.status == "OK"
    assert np.isfinite(result.flc_selected)
    assert result.acc_corrected.shape == acc.shape


def test_process_component_missing_window_fails_without_exception() -> None:
    dt = 0.01
    time = np.arange(0.0, 10.0, dt)
    acc = np.sin(2 * np.pi * 2.0 * time)
    metadata = {"NoiseStart": 0.0}
    result = process_component_bastias(time, acc, "N", metadata, _config(threshold=1.2))
    assert result.status == "FAILED_INVALID_WINDOWS"


def test_process_component_zero_window_metadata_is_invalid_windows() -> None:
    dt = 0.01
    time = np.arange(0.0, 10.0, dt)
    acc = np.sin(2 * np.pi * 2.0 * time)
    metadata = {
        "NoiseStart": 0.0,
        "tP_rec": 0.0,
        "tS_rec": 0.0,
        "S_end": 0.0,
        "CodaStart": 0.0,
        "CodaEnd": 0.0,
    }
    result = process_component_bastias(time, acc, "N", metadata, _config(threshold=1.2))
    assert result.status == "FAILED_INVALID_WINDOWS"
    assert any("non-positive duration" in warning for warning in result.warnings)


def test_process_component_zero_signal_fails_explicitly() -> None:
    dt = 0.01
    time = np.arange(0.0, 10.0, dt)
    acc = np.zeros_like(time)
    result = process_component_bastias(time, acc, "N", _metadata(), _config(threshold=1.2))
    assert result.status == "FAILED_ZERO_SIGNAL"
    assert any("all zero" in warning for warning in result.warnings)


def test_database_time_common_trims_one_dt_endpoint_overshoot() -> None:
    dt = 0.01
    time = np.arange(0.0, 10.0, dt)
    acc = np.zeros_like(time)
    acc += 0.01 * np.sin(2 * np.pi * 1.0 * time)
    s_mask = (time >= 4.0) & (time <= 8.0)
    acc[s_mask] += 2.0 * np.sin(2 * np.pi * 2.0 * time[s_mask])
    metadata = _metadata()
    metadata["database_processed_time"] = np.arange(0.0, 10.01, dt)
    config = _config(threshold=1.2)
    config["database_time_common"] = {"enabled": True, "lag_correction": {"enabled": False}}

    result = process_component_bastias(time, acc, "N", metadata, config)

    assert result.status == "OK"
    assert np.isclose(result.raw_window_end_time, time[-1])
    assert any("endpoint tolerance" in warning for warning in result.warnings)


def test_database_time_common_applies_lag_corrected_raw_start() -> None:
    dt = 0.01
    time = np.arange(0.0, 20.0, dt)
    acc = 0.005 * np.sin(2 * np.pi * 1.0 * time)
    acc += 2.0 * np.exp(-0.5 * ((time - 7.0) / 0.12) ** 2)
    metadata = _metadata()
    metadata.update(
        {
            "NoiseStart": 2.0,
            "tP_rec": 3.0,
            "tS_rec": 5.0,
            "S_end": 9.0,
            "CodaStart": 9.0,
            "CodaEnd": 11.99,
        }
    )
    reference_time = np.arange(0.0, 10.0, dt)
    expected_offset = 0.5
    metadata["database_processed_time"] = reference_time
    metadata["database_processed_acc"] = np.interp(
        metadata["NoiseStart"] + expected_offset + (reference_time - reference_time[0]),
        time,
        acc,
    )
    config = _config(threshold=1.2)
    config["database_time_common"] = {"enabled": True, "lag_correction": {"enabled": True}}

    result = process_component_bastias(time, acc, "N", metadata, config)

    assert result.status == "OK"
    assert result.database_lag_correction_status == "APPLIED"
    assert result.time_alignment_mode == "database_processed_time_grid_from_lag_corrected_start"
    assert np.isclose(result.raw_start_offset_seconds, expected_offset)
    assert result.original_acc_lag_samples == 50
    assert result.corrected_acc_lag_samples == 0
    assert result.corrected_acc_correlation > result.original_acc_correlation


def test_fhc_from_fs_100_hz_is_40_hz() -> None:
    assert compute_fhc_from_sampling_rate(100.0) == 40.0


def test_fhc_from_fs_200_hz_is_80_hz() -> None:
    assert compute_fhc_from_sampling_rate(200.0) == 80.0


def _metadata() -> dict:
    return {
        "NoiseStart": 0.0,
        "tP_rec": 2.0,
        "tS_rec": 4.0,
        "S_end": 8.0,
        "CodaStart": 8.0,
        "CodaEnd": 9.99,
        "f_hc_N": 20.0,
    }


def _config(threshold: float) -> dict:
    return {
        "snr": {
            "threshold": threshold,
            "konno_ohmachi_b": 20,
            "use_smoothed_snr_for_flc": True,
            "flc_min_hz": 0.02,
        },
        "filter": {
            "order": 4,
            "use_h5_reported_fhc_if_available": True,
            "high_cut_fallback": "0.8_nyquist",
        },
        "baseline": {
            "enabled": True,
            "polynomial_order": 6,
            "constrain_constant_and_linear_terms_to_zero": True,
        },
        "demean": {"remove_mean_before_filter": True},
        "padding": {"enabled": True, "n_seconds": 0.0},
        "integration": {"initial_velocity": 0.0, "initial_displacement": 0.0},
    }
