"""Integracion and correccion polinomial of linea base."""

from __future__ import annotations

import numpy as np


def integrate_acceleration(
    acc: np.ndarray,
    dt: float,
    initial_velocity: float = 0.0,
    initial_displacement: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Integrate acceleration to velocity and displacement with cumulative trapezoids."""
    acc_arr = np.asarray(acc, dtype=float)
    vel = _cumulative_trapezoid_uniform(acc_arr, dt, initial=float(initial_velocity))
    disp = _cumulative_trapezoid_uniform(vel, dt, initial=float(initial_displacement))
    return vel, disp


def fit_displacement_polynomial(
    time: np.ndarray,
    disp: np.ndarray,
    order: int = 6,
    constrain_0_1: bool = True,
) -> np.ndarray:
    """Fit displacement polynomial and return coefficients in ascending powers."""
    time_arr = np.asarray(time, dtype=float)
    disp_arr = np.asarray(disp, dtype=float)
    if time_arr.size != disp_arr.size:
        raise ValueError("time and disp must have the same length.")
    if constrain_0_1:
        powers = np.arange(2, int(order) + 1)
        design = np.vstack([time_arr**power for power in powers]).T
        fitted, *_ = np.linalg.lstsq(design, disp_arr, rcond=None)
        coeffs = np.zeros(int(order) + 1, dtype=float)
        coeffs[powers] = fitted
        return coeffs
    poly_desc = np.polyfit(time_arr, disp_arr, int(order))
    return poly_desc[::-1]


def second_derivative_polynomial(time: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Evaluate the second derivative of to polynomial with ascending coefficients."""
    time_arr = np.asarray(time, dtype=float)
    coeff_arr = np.asarray(coeffs, dtype=float)
    correction = np.zeros_like(time_arr, dtype=float)
    for power in range(2, coeff_arr.size):
        correction += power * (power - 1) * coeff_arr[power] * time_arr ** (power - 2)
    return correction


def evaluate_polynomial(time: np.ndarray, coeffs: np.ndarray) -> np.ndarray:
    """Evaluate polynomial with ascending coefficients."""
    time_arr = np.asarray(time, dtype=float)
    coeff_arr = np.asarray(coeffs, dtype=float)
    values = np.zeros_like(time_arr, dtype=float)
    for power, coeff in enumerate(coeff_arr):
        values += coeff * time_arr**power
    return values


def apply_polynomial_baseline_correction(
    time: np.ndarray,
    acc_filtered: np.ndarray,
    dt: float,
    order: int = 6,
    constrain_0_1: bool = True,
    initial_velocity: float = 0.0,
    initial_displacement: float = 0.0,
) -> dict[str, np.ndarray]:
    """Apply BM16-style polynomial displacement baseline correction."""
    time_arr = np.asarray(time, dtype=float)
    time_zero = time_arr - time_arr[0]  # zero-based: P(0)=0 at the signal start
    acc_arr = np.asarray(acc_filtered, dtype=float)
    vel_raw, disp_raw = integrate_acceleration(
        acc_arr,
        dt,
        initial_velocity=initial_velocity,
        initial_displacement=initial_displacement,
    )
    coeffs = fit_displacement_polynomial(time_zero, disp_raw, order=order, constrain_0_1=constrain_0_1)
    poly_disp = evaluate_polynomial(time_zero, coeffs)
    poly_acc_correction = second_derivative_polynomial(time_zero, coeffs)
    acc_corrected = acc_arr - poly_acc_correction
    vel_corrected, disp_corrected = integrate_acceleration(
        acc_corrected,
        dt,
        initial_velocity=initial_velocity,
        initial_displacement=initial_displacement,
    )
    return {
        "acc_filtered": acc_arr,
        "vel_raw": vel_raw,
        "disp_raw": disp_raw,
        "poly_coeffs": coeffs,
        "poly_disp": poly_disp,
        "poly_acc_correction": poly_acc_correction,
        "acc_corrected": acc_corrected,
        "vel_corrected": vel_corrected,
        "disp_corrected": disp_corrected,
    }


def _cumulative_trapezoid_uniform(values: np.ndarray, dt: float, initial: float = 0.0) -> np.ndarray:
    if values.size == 0:
        return np.array([], dtype=float)
    out = np.empty_like(values, dtype=float)
    out[0] = float(initial)
    if values.size > 1:
        increments = 0.5 * (values[1:] + values[:-1]) * float(dt)
        out[1:] = float(initial) + np.cumsum(increments)
    return out
