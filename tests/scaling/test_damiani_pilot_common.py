from __future__ import annotations

import math

import numpy as np
import pandas as pd

from filtering_effect.damiani_sensitivity.pilot_common import (
    attach_h5_availability,
    build_degraded_signals,
    select_high_quality_horizontal_candidates,
)


def test_attach_h5_availability_merges_and_fills_blank_fields() -> None:
    records = pd.DataFrame({"RecordID": ["a", "b"], "h5_path": ["a.h5", "b.h5"]})
    h5_index = pd.DataFrame(
        {
            "h5_path": ["a.h5"],
            "available_processed_components": ["E_acc;N_acc"],
            "available_unprocessed_components": ["E_acc;N_acc"],
            "warnings": [""],
            "error": [""],
        }
    )

    result = attach_h5_availability(records, h5_index)

    assert result.loc[result["RecordID"] == "a", "available_processed_components"].item() == "E_acc;N_acc"
    assert result.loc[result["RecordID"] == "b", "available_processed_components"].item() == ""
    assert result.loc[result["RecordID"] == "b", "h5_error"].item() == ""


def test_select_high_quality_horizontal_candidates_excludes_restricted_before_ranking() -> None:
    master = pd.DataFrame(
        [
            _candidate_row("blocked", pga_e=2.0, pga_n=1.5),
            _candidate_row("allowed", pga_e=0.8, pga_n=0.7),
        ]
    )
    h5_index = pd.DataFrame(
        {
            "h5_path": ["blocked.h5", "allowed.h5"],
            "available_processed_components": ["E_acc;N_acc", "E_acc;N_acc"],
            "available_unprocessed_components": ["E_acc;N_acc", "E_acc;N_acc"],
            "warnings": ["", ""],
            "error": ["", ""],
        }
    )

    result = select_high_quality_horizontal_candidates(
        master,
        h5_index,
        {"blocked"},
        min_mw=7.0,
        max_flc_h=0.05,
        min_sampling_rate_hz=50.0,
        required_metadata_columns=["RecordID", "EventID", "StationID", "Mw", "TectonicType"],
        include_rjb=True,
        require_any_distance=True,
        include_metadata_completeness=True,
        rank_column="rank_initial",
    )

    assert result["RecordID"].tolist() == ["allowed"]
    assert result["rank_initial"].tolist() == [1]
    assert result["metadata_completeness_count"].iloc[0] > 0


def test_build_degraded_signals_supports_benchmark_and_relative_grid_modes() -> None:
    time = np.linspace(0.0, 1.0, 128, endpoint=False)
    acc = np.ones_like(time)
    signals = {"E": {"time": time, "acc": acc, "dt": time[1] - time[0]}}

    benchmark_cases = pd.DataFrame(
        [
            {"case": "benchmark", "f_lc": 0.02, "T_C": 50.0},
            {"case": "degraded", "f_lc": 0.20, "T_C": 5.0},
        ]
    )
    benchmark_result = build_degraded_signals(
        signals,
        benchmark_cases,
        filter_order=4,
        case_column="case",
        benchmark_case="benchmark",
    )

    np.testing.assert_allclose(benchmark_result["E"]["benchmark"]["acc"], acc)
    assert not np.allclose(benchmark_result["E"]["degraded"]["acc"], acc)

    grid_cases = pd.DataFrame(
        [
            {"case_id": "base", "f_lc": 0.01, "T_C": 100.0, "is_pilot_point": True, "is_dense_grid_point": False},
            {"case_id": "extra", "f_lc": 0.20, "T_C": 5.0, "is_pilot_point": False, "is_dense_grid_point": True},
        ]
    )
    relative_result = build_degraded_signals(
        signals,
        grid_cases,
        filter_order=4,
        case_column="case_id",
        base_flc=0.02,
        relative_to_base=True,
        extra_bool_columns=("is_pilot_point", "is_dense_grid_point"),
        include_effective_fields=True,
    )

    np.testing.assert_allclose(relative_result["E"]["base"]["acc"], acc)
    assert relative_result["E"]["base"]["additional_highpass_applied"] is False
    assert math.isclose(relative_result["E"]["base"]["effective_f_lc"], 0.02)
    assert relative_result["E"]["extra"]["additional_highpass_applied"] is True
    assert relative_result["E"]["extra"]["is_dense_grid_point"] is True


def _candidate_row(record_id: str, *, pga_e: float, pga_n: float) -> dict[str, object]:
    return {
        "RecordID": record_id,
        "EventID": "event",
        "StationID": f"STA_{record_id}",
        "Mw": 8.0,
        "TectonicType": "Interface",
        "StationVs30_m_s": 500.0,
        "Repi_km_": 10.0,
        "Rhyp_km_": 20.0,
        "Rjb_km_": 9.0,
        "Rrup_km_": 15.0,
        "Samp_Rate_Hz_": 100.0,
        "PGA_g_E": pga_e,
        "PGA_g_N": pga_n,
        "PGV_cms_E": 20.0,
        "PGV_cms_N": 18.0,
        "f_lc_E_h5": 0.02,
        "f_lc_N_h5": 0.03,
        "f_hc_E_h5": 40.0,
        "f_hc_N_h5": 40.0,
        "dt_h5": 0.01,
        "CodaEnd_h5": 100.0,
        "h5_path": f"{record_id}.h5",
        "h5_filename": f"{record_id}.h5",
        "has_h5": True,
    }
