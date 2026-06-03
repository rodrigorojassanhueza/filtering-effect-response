import math

import numpy as np

from filtering_effect.damiani_sensitivity.inverse_metrics import (
    classify_monotonicity,
    compute_collapse_flag,
    solve_R_c_from_grid,
    solve_R_mu_from_grid,
)


def test_R_mu_exact_grid_crossing():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0, 4.0]),
        np.asarray([1.0, 2.0, 3.0, 4.0]),
        3.0,
    )

    assert result["range_flag"] == "ok"
    assert result["interpolation_method"] == "exact_grid"
    assert math.isclose(result["R_mu"], 3.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_R_mu_linear_interpolation_between_points():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([1.0, 2.0, 4.0]),
        3.0,
    )

    assert result["range_flag"] == "ok"
    assert result["interpolation_method"] == "linear"
    assert math.isclose(result["R_mu"], 2.5, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(result["R_lower"], 2.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(result["R_upper"], 3.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_R_mu_below_range_when_minimum_mu_exceeds_target():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([2.0, 3.0, 4.0]),
        1.5,
    )

    assert result["range_flag"] == "below_range"
    assert math.isnan(result["R_mu"])


def test_R_mu_above_range_when_maximum_mu_below_target():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([1.0, 1.5, 2.0]),
        3.0,
    )

    assert result["range_flag"] == "above_range"
    assert math.isnan(result["R_mu"])


def test_R_mu_invalid_response_with_less_than_two_finite_points():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([np.nan, 2.0, np.nan]),
        2.0,
    )

    assert result["range_flag"] == "invalid_response"
    assert result["monotonicity_flag"] == "invalid_response"
    assert result["finite_points"] == 1


def test_R_mu_invalid_response_when_crossing_would_span_nan_gap():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([1.0, np.nan, 3.0]),
        2.0,
    )

    assert result["range_flag"] == "invalid_response"
    assert math.isnan(result["R_mu"])
    assert result["invalid_points"] == 1


def test_R_mu_invalid_response_when_tail_is_truncated_before_target():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0]),
        np.asarray([1.0, 1.5, np.nan]),
        3.0,
    )

    assert result["range_flag"] == "invalid_response"
    assert math.isnan(result["R_mu"])
    assert result["invalid_points"] == 1


def test_minor_oscillation_classification_for_small_relative_drop():
    flag = classify_monotonicity(
        np.asarray([1.0, 2.0, 3.0, 4.0]),
        np.asarray([1.0, 4.0, 3.94, 5.0]),
    )

    assert flag == "minor_oscillation"


def test_strong_non_monotonic_classification_for_large_drop():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0, 4.0]),
        np.asarray([1.0, 4.0, 2.0, 5.0]),
        3.0,
    )

    assert result["monotonicity_flag"] == "strong_non_monotonic"
    assert result["range_flag"] == "ok"
    assert math.isclose(result["R_mu"], 1.6666666666666665, rel_tol=0.0, abs_tol=1.0e-12)


def test_strong_non_monotonic_preserves_first_crossing_when_last_point_drops():
    result = solve_R_mu_from_grid(
        np.asarray([1.0, 2.0, 3.0, 4.0]),
        np.asarray([1.0, 4.0, 2.0, 2.5]),
        3.0,
    )

    assert result["monotonicity_flag"] == "strong_non_monotonic"
    assert result["range_flag"] == "ok"
    assert math.isclose(result["R_mu"], 1.6666666666666665, rel_tol=0.0, abs_tol=1.0e-12)


def test_R_c_interpolates_at_mu_c_threshold():
    result = solve_R_c_from_grid(
        np.asarray([1.0, 2.0, 4.0, 6.0]),
        np.asarray([1.0, 3.0, 7.0, 9.0]),
        mu_c=8.0,
    )

    assert result["range_flag"] == "ok"
    assert result["collapse_flag"]
    assert math.isclose(result["R_c"], 5.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_collapse_flag_activetes_at_mu_c():
    result = compute_collapse_flag(np.asarray([7.99, 8.0, np.nan]), mu_c=8.0)

    assert result.tolist() == [False, True, False]
