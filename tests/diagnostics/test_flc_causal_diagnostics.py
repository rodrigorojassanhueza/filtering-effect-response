from __future__ import annotations

import numpy as np
import pandas as pd

from filtering_effect.replication.flc_causal_diagnostics import (
    best_variant_by_record_component,
    classify_flc_discrepancy,
    compute_implied_threshold_at_h5,
    compute_snr_at_reference_flc,
    summarize_ablation_factor_importance,
)


def test_snr_at_h5_flc_interpolates_and_checks_threshold() -> None:
    freq = np.array([0.1, 0.2, 0.3, 0.4])
    snr = np.array([1.0, 2.0, 4.0, 5.0])

    result = compute_snr_at_reference_flc(freq, snr, 0.25, snr_threshold=3.0)

    assert result["snr_interpolated_at_h5"] == 3.0
    assert result["h5_flc_satisfies_snr_threshold"] is True
    assert result["nearest_crossing_after_h5"] == 0.3


def test_implied_threshold_interpretation() -> None:
    freq = np.array([0.1, 0.2, 0.3])
    snr = np.array([1.0, 3.0, 5.0])

    result = compute_implied_threshold_at_h5(freq, snr, 0.2)

    assert result["implied_threshold"] == 3.0
    assert result["interpretation"] == "near_nominal"


def test_ablation_factor_importance_and_best_variant() -> None:
    ablation = pd.DataFrame(
        [
            {
                "RecordID": "r1",
                "component": "N",
                "variant_label": "current_pipeline",
                "factor_changed": "baseline",
                "error_log_abs": 1.0,
                "improvement_fraction": 0.0,
                "is_exact_or_near_match": False,
            },
            {
                "RecordID": "r1",
                "component": "N",
                "variant_label": "nfft_next_power_of_two",
                "factor_changed": "nfft_mode",
                "error_log_abs": 0.1,
                "improvement_fraction": 0.9,
                "is_exact_or_near_match": False,
            },
            {
                "RecordID": "r1",
                "component": "N",
                "variant_label": "matlab_compatibility",
                "factor_changed": "matlab_compatibility",
                "error_log_abs": 0.02,
                "improvement_fraction": 0.98,
                "is_exact_or_near_match": True,
            },
        ]
    )

    importance = summarize_ablation_factor_importance(ablation)
    best = best_variant_by_record_component(ablation)

    assert importance.iloc[0]["factor_changed"] == "matlab_compatibility"
    assert best.iloc[0]["variant_label"] == "matlab_compatibility"


def test_classify_flc_discrepancy() -> None:
    classification = classify_flc_discrepancy(
        {
            "status": "OK",
            "best_error_log_abs": 0.2,
            "baseline_error_log_abs": 1.0,
            "best_factor_changed": "nfft_mode",
            "h5_flc_satisfies_snr_threshold": True,
        }
    )

    assert classification == "EXPLAINED_BY_NFFT_OR_GRID"


def test_invalid_status_classification() -> None:
    assert classify_flc_discrepancy({"status": "FAILED_EXCEPTION"}) == "INVALID_WINDOWS_OR_PARTIAL"
