import numpy as np
import pandas as pd

from filtering_effect.replication.processing_audit import (
    audit_time_alignment_and_units,
    classify_processing_discrepancy,
    select_records_for_integrated_audit,
)


def test_time_alignment_detects_lag_and_scale():
    time = np.arange(0.0, 5.0, 0.01)
    signal = np.sin(2 * np.pi * 1.0 * time)
    shifted = np.roll(signal, 1)
    df = audit_time_alignment_and_units(
        "r1",
        "N",
        {"time": time, "values": signal},
        {"time": time, "values": signal},
        {"time": time, "values": shifted},
    )
    assert abs(df.iloc[0]["best_lag_samples_by_cross_correlation"]) <= 1
    assert np.isfinite(df.iloc[0]["scale_factor_reprocessed_to_h5_processed"])


def test_select_records_for_integrated_audit_prioritizes_representstive_cases():
    classification = pd.DataFrame(
        [
            {"RecordID": "a", "component": "N", "classification": "X", "flc_h5": 1.0, "flc_recomputed": 0.1},
            {"RecordID": "b", "component": "N", "classification": "X", "flc_h5": 1.0, "flc_recomputed": 5.0},
            {
                "RecordID": "c",
                "component": "N",
                "classification": "NEAR_MATCH_SMALL_DIFFERENCE",
                "best_error_log_abs": 0.01,
                "flc_h5": 1.0,
                "flc_recomputed": 1.01,
            },
        ]
    )
    multi = pd.DataFrame(
        [
            {"RecordID": "a", "h5_path": "a.h5"},
            {"RecordID": "b", "h5_path": "b.h5"},
            {"RecordID": "c", "h5_path": "c.h5", "h5_uses_common_flc_boolean": True},
        ]
    )
    selected = select_records_for_integrated_audit(classification, multi, pd.DataFrame(), {"processing": {}}, n_records=3)
    assert {"a", "b", "c"}.issubset(set(selected["RecordID"]))


def test_classify_processing_discrepancy_synthetic_cases():
    assert classify_processing_discrepancy({"status": "FAILED_INVALID_WINDOWS"})["classification"] == "INVALID_WINDOWS"
    assert (
        classify_processing_discrepancy({"status": "OK", "window_quality_class": "NOISE_WINDOW_NONSTATIONARY"})[
            "classification"
        ]
        == "MAINLY_WINDOW_NOISE_QUALITY"
    )
    assert (
        classify_processing_discrepancy({"status": "OK", "flc_error_log_abs": 0.01})["classification"]
        == "MATCHES_OFFICIAL_PROCESSING"
    )
