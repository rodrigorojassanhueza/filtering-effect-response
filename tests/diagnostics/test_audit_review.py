import numpy as np
import pandas as pd

from filtering_effect.replication.audit_review import (
    build_final_decision_table,
    build_manual_checklist,
    classify_noise_quality_issue,
    detect_invalid_window_issue,
    load_integrated_audit_components,
    review_snr_smoothing_case,
)


def test_classify_noise_quality_issue_nonstationary():
    row = {
        "noise_duration": 20.0,
        "noise_to_s_peak_ratio": 0.05,
        "noise_to_s_rms_ratio": 0.1,
        "noise_nonstationarity_index": 3.0,
        "contains_large_transient_boolean": False,
        "SNR_at_f_lc_H5": 2.0,
    }
    out = classify_noise_quality_issue(row)
    assert out["secondary_noise_classification"] == "NOISE_NONSTATIONARY"
    assert out["does_noise_explain_shift_boolean"] is True


def test_detect_invalid_window_issue_all_zero_metadata():
    row = {
        "NoiseStart_H5": 0.0,
        "tP_rec": 0.0,
        "tS_rec": 0.0,
        "S_end_H5": 0.0,
        "CodaStart_H5": 0.0,
        "CodaEnd_H5": 0.0,
        "t_min": 0.0,
        "t_max": 100.0,
    }
    out = detect_invalid_window_issue(row)
    assert "noise" in out["non_positive_window_durations"]
    assert out["possible_h5_metadata_issue"] is True
    assert out["recommended_action"] == "USE_H5_REPORTED_FILTER_ONLY"


def test_review_snr_smoothing_case_confirms_improvement():
    component_row = {
        "RecordID": "r1",
        "component": "N",
        "f_lc_H5": 1.0,
        "f_lc_recomputed": 0.2,
        "delta_ln_recomputed_vs_H5": np.log(0.2),
        "SNR_at_f_lc_H5": 4.0,
    }
    snr = pd.DataFrame(
        [
            {
                "smoothing_method": "smooth_ratio",
                "konno_b": 20,
                "crossing_rule": "first_crossing",
                "f_lc_selected": 0.2,
                "error_log_abs": abs(np.log(0.2)),
            },
            {
                "smoothing_method": "smooth_ratio",
                "konno_b": 20,
                "crossing_rule": "first_persistent_crossing",
                "f_lc_selected": 1.02,
                "error_log_abs": abs(np.log(1.02)),
            },
        ]
    )
    out = review_snr_smoothing_case(component_row, snr)
    assert out["does_smoothing_explain_boolean"] is True
    assert out["best_crossing_rule"] == "first_persistent_crossing"


def test_build_manual_checklist_pending_columns():
    table = pd.DataFrame([{"RecordID": "r1", "component": "N"}])
    checklist = build_manual_checklist(table)
    assert checklist.iloc[0]["manual_noise_issue_visible"] == "PENDING"
    assert bool(checklist.iloc[0]["inspect_snr_smoothing_plot"]) is True


def test_build_final_decision_table_reclassifies_uncertain_filter_flag():
    component_table = pd.DataFrame(
        [
            {
                "RecordID": "r1",
                "component": "N",
                "original_classification": "MAINLY_WINDOW_NOISE_QUALITY",
            }
        ]
    )
    noise_review = pd.DataFrame(
        [
            {
                "RecordID": "r1",
                "component": "N",
                "secondary_noise_classification": "NOISE_QUALITY_ISSUE_WEAK",
            }
        ]
    )
    check = pd.DataFrame([{"RecordID": "r1", "component": "N", "filter_transfer_flag": True}])
    final = build_final_decision_table(component_table, noise_review, pd.DataFrame(), pd.DataFrame(), check)
    assert final.iloc[0]["reviewed_classification"] == "RECLASSIFIED_FILTER_TRANSFER"


def test_load_integrated_audit_components_handles_missing_files(tmp_path):
    audit_dir = tmp_path / "missing_audit"
    audit_dir.mkdir()
    out = load_integrated_audit_components(audit_dir)
    assert out.empty
