import math

import numpy as np

from filtering_effect.damiani_sensitivity.inverse_metrics import (
    compute_C_R,
    compute_C_R0,
    compute_mu,
    compute_mu_identity_error,
    yield_displacement_from_benchmark,
)


def test_elastic_r1_produces_unit_mu_with_benchmark_definition():
    u_e0 = 10.0
    R = 1.0
    u_y = yield_displacement_from_benchmark(u_e0, R)
    mu = compute_mu(u_max=u_e0, u_y=u_y)

    assert math.isclose(mu, 1.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_mu_identity_uses_C_R0_not_local_C_R():
    u_e0 = 10.0
    R = 2.0
    u_y = yield_displacement_from_benchmark(u_e0, R)
    u_max = 15.0

    mu = compute_mu(u_max, u_y)
    C_R0 = compute_C_R0(u_max, u_e0)
    error = compute_mu_identity_error(mu, R, C_R0)

    assert math.isclose(u_y, 5.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(mu, 3.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(C_R0, 1.5, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(R * C_R0, 3.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(error, 0.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_local_C_R_does_not_satisfy_mu_identity_in_general():
    R = 2.0
    u_max = 15.0
    u_e_filtered = 12.0

    C_R = compute_C_R(u_max, u_e_filtered)

    assert math.isclose(C_R, 1.25, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose(R * C_R, 2.5, rel_tol=0.0, abs_tol=1.0e-12)
    assert not math.isclose(R * C_R, 3.0, rel_tol=0.0, abs_tol=1.0e-12)


def test_ductility_division_by_zero_returns_nan():
    result = compute_mu(np.asarray([1.0, 2.0]), np.asarray([1.0, 0.0]))

    assert math.isclose(result[0], 1.0, rel_tol=0.0, abs_tol=1.0e-12)
    assert np.isnan(result[1])
