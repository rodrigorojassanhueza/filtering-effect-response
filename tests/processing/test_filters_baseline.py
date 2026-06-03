from __future__ import annotations

import numpy as np

from filtering_effect.processing.baseline import (
    apply_polynomial_baseline_correction,
    fit_displacement_polynomial,
    integrate_acceleration,
)
from filtering_effect.processing.filters import butterworth_bandpass_frequency_domain


def test_highpass_reduces_low_frequency_signal() -> None:
    dt = 0.01
    time = np.arange(0.0, 20.0, dt)
    low = np.sin(2 * np.pi * 0.2 * time)
    filtered = butterworth_bandpass_frequency_domain(low, dt, flc=1.0, fhc=20.0, order=4)
    assert np.std(filtered) < 0.1 * np.std(low)


def test_lowpass_reduces_high_frequency_signal() -> None:
    dt = 0.001
    time = np.arange(0.0, 2.0, dt)
    high = np.sin(2 * np.pi * 40.0 * time)
    filtered = butterworth_bandpass_frequency_domain(high, dt, flc=0.01, fhc=5.0, order=4)
    assert np.std(filtered) < 0.1 * np.std(high)


def test_integration_preserves_length() -> None:
    acc = np.ones(100)
    vel, disp = integrate_acceleration(acc, dt=0.1)
    assert len(vel) == len(acc)
    assert len(disp) == len(acc)


def test_constrained_polynomial_has_zero_constant_and_linear_terms() -> None:
    time = np.linspace(0.0, 5.0, 100)
    disp = 2.0 * time**2 + 0.5 * time**3
    coeffs = fit_displacement_polynomial(time, disp, order=6, constrain_0_1=True)
    assert coeffs[0] == 0.0
    assert coeffs[1] == 0.0
    assert np.isclose(coeffs[2], 2.0, atol=1e-8)


def test_apply_polynomial_baseline_with_offset_time_gives_zero_initial_velocity() -> None:
    """With non-zero-based time, the velocity correction must still start at zero.

    Before the zero-basing fix, P(0)=0 was enforced at the global origin (t=0),
    not at the start of the signal window, causing incorrect velocity.
    """
    dt = 0.01
    n = 500
    time_zero = np.arange(0.0, n * dt, dt)
    time_offset = time_zero + 40.0  # signal starts at t=40 s

    # Filtered acc with a realistic linear drift that baseline should remove
    np.random.seed(0)
    acc = 0.001 * np.sin(2 * np.pi * 1.0 * time_zero) + 1e-5 * time_zero

    result_zero = apply_polynomial_baseline_correction(time_zero, acc, dt)
    result_offset = apply_polynomial_baseline_correction(time_offset, acc, dt)

    # With zero-basing fix, both must give the same polynomial correction
    np.testing.assert_allclose(
        result_zero["poly_acc_correction"],
        result_offset["poly_acc_correction"],
        rtol=1e-6,
        err_msg="poly_acc_correction differs between zero-based and offset time",
    )
    np.testing.assert_allclose(
        result_zero["vel_corrected"],
        result_offset["vel_corrected"],
        rtol=1e-6,
        err_msg="vel_corrected differs between zero-based and offset time",
    )


def test_apply_polynomial_baseline_zero_acc_gives_zero_correction() -> None:
    """Zero acceleration produces zero polynomial correction."""
    dt = 0.01
    time = np.arange(0.0, 10.0, dt)
    acc = np.zeros_like(time)

    result = apply_polynomial_baseline_correction(time, acc, dt, order=6)

    np.testing.assert_allclose(result["poly_acc_correction"], 0.0, atol=1e-12)
    np.testing.assert_allclose(result["vel_corrected"], 0.0, atol=1e-12)
