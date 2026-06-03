import math

from filtering_effect.damiani_sensitivity.inverse_metrics import (
    compute_acceptability,
    compute_theta_R_c,
    compute_theta_R_mu,
)


def test_theta_R_mu_is_one_at_benchmark():
    theta = compute_theta_R_mu(3.0, 3.0)

    assert math.isclose(theta, 1.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_theta_R_c_is_one_at_benchmark():
    theta = compute_theta_R_c(5.0, 5.0)

    assert math.isclose(theta, 1.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_acceptability_accepts_theta_1_05():
    result = compute_acceptability(1.05)

    assert result["acceptable_symmetric"]
    assert not result["underestimation_fail"]
    assert not result["overestimation_fail"]
    assert result["acceptability_flag"] == "acceptable"


def test_acceptability_marks_underestimation_fail_above_upper_bound():
    result = compute_acceptability(1.15)

    assert not result["acceptable_symmetric"]
    assert result["underestimation_fail"]
    assert not result["overestimation_fail"]
    assert result["acceptability_flag"] == "underestimation_fail"


def test_acceptability_marks_overestimation_fail_below_lower_bound():
    result = compute_acceptability(0.85)

    assert not result["acceptable_symmetric"]
    assert not result["underestimation_fail"]
    assert result["overestimation_fail"]
    assert result["acceptability_flag"] == "overestimation_fail"
