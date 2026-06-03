from __future__ import annotations

import math

import numpy as np

from filtering_effect.replication.flc_diagnostics import (
    check_frequency_grid_for_target,
    find_all_snr_crossings,
    select_flc_with_rule,
    test_common_flc_hypotheses as common_flc_hypotheses,
)


def test_check_frequency_grid_for_target_exact_match() -> None:
    freq = np.array([0.0, 0.1, 0.2, 0.3])

    result = check_frequency_grid_for_target(freq, 0.2)

    assert result["exact_match_boolean"] is True
    assert result["closest_frequency_in_grid"] == 0.2
    assert result["index_of_closest_frequency"] == 2


def test_check_frequency_grid_for_target_nearest_frequency() -> None:
    freq = np.array([0.0, 0.1, 0.2, 0.3])

    result = check_frequency_grid_for_target(freq, 0.16)

    assert result["exact_match_boolean"] is False
    assert result["closest_frequency_in_grid"] == 0.2
    assert result["frequency_difference"] != 0.0


def test_find_all_snr_crossings_detects_multiple_crossings() -> None:
    freq = np.arange(6.0)
    snr = np.array([0.0, 4.0, 2.0, 5.0, 1.0, 6.0])

    crossings = find_all_snr_crossings(freq, snr, threshold=3.0)

    assert list(crossings["crossing_frequency"]) == [1.0, 3.0, 5.0]


def test_first_persistent_crossing_uses_min_consecutive_points() -> None:
    freq = np.arange(7.0)
    snr = np.array([0.0, 4.0, 2.0, 4.0, 4.0, 4.0, 1.0])

    result = select_flc_with_rule(
        freq,
        snr,
        threshold=3.0,
        rule="first_persistent_crossing",
        options={"min_consecutive_points": 3, "min_bandwidth_hz": 100.0},
    )

    assert result["status"] == "OK"
    assert result["selected_flc"] == 3.0


def test_common_flc_hypotheses_min_median_max() -> None:
    table = common_flc_hypotheses(
        {"N": 0.1, "E": 0.3, "Z": 0.5},
        {"N": 0.3, "E": 0.3, "Z": 0.3},
    )

    by_hypothesis = table.drop_duplicates("hypothesis").set_index("hypothesis")

    assert by_hypothesis.loc["minimum_across_components", "hypothesis_flc"] == 0.1
    assert by_hypothesis.loc["median_across_components", "hypothesis_flc"] == 0.3
    assert by_hypothesis.loc["maximum_across_components", "hypothesis_flc"] == 0.5
    assert by_hypothesis.loc["same_h5_flc_all_components", "hypothesis_flc"] == 0.3


def test_flc_diagnostic_functions_handle_empty_or_nan_arrays() -> None:
    grid = check_frequency_grid_for_target(np.array([]), math.nan)
    crossings = find_all_snr_crossings(np.array([]), np.array([]), threshold=3.0)
    selected = select_flc_with_rule(
        np.array([0.0, 1.0, 2.0]),
        np.array([math.nan, math.nan, math.nan]),
        threshold=3.0,
        rule="first_crossing_from_low_frequency",
    )

    assert grid["exact_match_boolean"] is False
    assert crossings.empty
    assert selected["status"] == "FAILED_NO_SNR_CROSSING"
