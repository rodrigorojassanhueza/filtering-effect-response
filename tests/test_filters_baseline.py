from __future__ import annotations

import numpy as np

from efecto_filtrado.processing.baseline import (
    fit_displacement_polynomial,
    integrate_acceleration,
)
from efecto_filtrado.processing.filters import butterworth_bandpass_frequency_domain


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
