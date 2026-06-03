from __future__ import annotations

import math

import pandas as pd

from filtering_effect.replication.flc_multi_record_diagnostics import (
    check_h5_flc_grid_match,
    diagnose_flc_for_record,
    flc_values_are_common,
    h5_flatfile_values_match,
    select_records_for_flc_diagnostics,
    summarize_flc_multi_record_results,
)


def test_selection_prioritizes_h5_and_complete_windows() -> None:
    pilot = pd.DataFrame(
        [
            {
                "RecordID": "bad",
                "EventID": "e1",
                "StationID": "s1",
                "Mw": 8.0,
                "h5_path": "bad.h5",
                "h5_filename": "bad.h5",
                "has_h5": True,
                "LowFrec_Filter_Hz_": "['0.1'; '0.1'; '0.1']",
            },
            {
                "RecordID": "good",
                "EventID": "e2",
                "StationID": "s2",
                "Mw": 7.0,
                "h5_path": "good.h5",
                "h5_filename": "good.h5",
                "has_h5": True,
                "LowFrec_Filter_Hz_": "['0.2'; '0.2'; '0.2']",
            },
        ]
    )
    availability = pd.DataFrame(
        [
            {
                "h5_filename": "bad.h5",
                "raw_acc_complete": True,
                "processed_acc_complete": True,
                "processed_vel_complete": True,
                "processed_dis_complete": True,
                "windows_complete": False,
            },
            {
                "h5_filename": "good.h5",
                "raw_acc_complete": True,
                "processed_acc_complete": True,
                "processed_vel_complete": True,
                "processed_dis_complete": True,
                "windows_complete": True,
            },
        ]
    )

    selected = select_records_for_flc_diagnostics(
        master_df=pd.DataFrame(),
        pilot_df=pilot,
        availability_df=availability,
        config={"processing": {"flc_multi_record_diagnostics": {"require_h5": True}}},
        n_records=1,
    )

    assert selected.iloc[0]["RecordID"] == "good"
    assert bool(selected.iloc[0]["has_complete_windows"]) is True


def test_common_flc_detection_uses_tolerance() -> None:
    is_common, value = flc_values_are_common([0.3173828125, 0.3173828126, 0.3173828124], tolerance_hz=1e-6)

    assert is_common is True
    assert value == 0.3173828125


def test_h5_flatfile_values_match_allows_rounding() -> None:
    assert h5_flatfile_values_match(0.3173828125, 0.317, tolerance_hz=5e-4) is True
    assert h5_flatfile_values_match(0.3173828125, 0.30, tolerance_hz=5e-4) is False


def test_grid_match_detects_exact_target() -> None:
    result = check_h5_flc_grid_match(
        target_flc=26 * 0.01220703125,
        dt=0.01,
        n_samples=5534,
        padding_mode="next_power_of_two",
        tolerance_hz=1e-10,
    )

    assert result["h5_flc_on_grid_boolean"] is True
    assert result["nfft"] == 8192
    assert result["grid_index"] == 26


def test_aggregate_summary_calculates_percentages() -> None:
    summary = pd.DataFrame(
        [
            {
                "h5_flatfile_all_components_match": True,
                "h5_uses_common_flc_boolean": True,
                "flatfile_uses_common_flc_boolean": True,
                "grid_match_none_all_components": False,
                "grid_match_next_power_of_two_all_components": True,
                "grid_match_double_length_all_components": False,
                "delta_ln_recomputed_vs_h5_N": -1.0,
                "delta_ln_recomputed_vs_h5_E": 0.5,
                "delta_ln_recomputed_vs_h5_Z": -0.2,
                "does_h5_equal_max_recomputed": False,
                "does_h5_equal_median_recomputed": False,
                "does_h5_equal_min_recomputed": False,
                "record_status": "OK",
                "failed_components_count": 0,
            },
            {
                "h5_flatfile_all_components_match": False,
                "h5_uses_common_flc_boolean": False,
                "flatfile_uses_common_flc_boolean": True,
                "grid_match_none_all_components": True,
                "grid_match_next_power_of_two_all_components": True,
                "grid_match_double_length_all_components": False,
                "delta_ln_recomputed_vs_h5_N": -0.1,
                "delta_ln_recomputed_vs_h5_E": math.nan,
                "delta_ln_recomputed_vs_h5_Z": 0.1,
                "does_h5_equal_max_recomputed": True,
                "does_h5_equal_median_recomputed": False,
                "does_h5_equal_min_recomputed": False,
                "record_status": "PARTIAL_FAILURE",
                "failed_components_count": 1,
            },
        ]
    )

    aggregate = summarize_flc_multi_record_results(summary)

    assert aggregate["n_records_analyzed"] == 2
    assert aggregate["h5_flatfile_all_components_match_percent"] == 50.0
    assert aggregate["h5_flc_on_grid_next_power_of_two_all_components_percent"] == 100.0
    assert aggregate["failed_components_count"] == 1


def test_diagnose_flc_for_record_handles_missing_h5() -> None:
    row = {
        "RecordID": "missing",
        "h5_path": "X:/definitely/not/present.h5",
        "LowFrec_Filter_Hz_": "['0.1'; '0.1'; '0.1']",
        "HighFrec_Filter_Hz_": "['10'; '10'; '10']",
    }

    result = diagnose_flc_for_record(
        row,
        {"processing": {"flc_multi_record_diagnostics": {}}},
    )

    assert result["record_status"] == "FAILED_MISSING_H5"
