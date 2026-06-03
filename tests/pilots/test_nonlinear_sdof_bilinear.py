import math

import numpy as np

from filtering_effect.damiani_sensitivity.nonlinear_sdof import (
    evaluate_bilinear_restoring_force,
    generate_bilinear_backbone,
    solve_bilinear_sdof_newmark,
)
from filtering_effect.processing.response_spectra import compute_response_history_single_period


def test_bilinear_backbone_monotonic_slopes_and_yield_force():
    k0 = 100.0
    dy = 0.2
    fy = k0 * dy
    alpha = 0.03
    displacements = np.asarray([0.0, 0.1, 0.2, 0.4, 0.6])

    backbone = generate_bilinear_backbone(displacements, k0=k0, dy=dy, alpha=alpha)

    assert math.isclose(backbone.force[2], fy, rel_tol=0.0, abs_tol=1.0e-12)
    assert math.isclose((backbone.force[1] - backbone.force[0]) / 0.1, k0, rel_tol=1.0e-12)
    assert math.isclose((backbone.force[4] - backbone.force[3]) / 0.2, alpha * k0, rel_tol=1.0e-12)


def test_elastic_limit_matches_existing_nigam_jennings_solver():
    dt = 0.005
    time = np.arange(0.0, 12.0, dt)
    acc_cm_s2 = 35.0 * np.sin(2.0 * np.pi * 0.7 * time)
    period = 1.1
    damping = 0.05

    nonlinear = solve_bilinear_sdof_newmark(
        acc_cm_s2,
        dt,
        period=period,
        xi=damping,
        fy=1.0e12,
        alpha=0.03,
    )
    elastic = compute_response_history_single_period(time, acc_cm_s2, period, damping=damping)

    relative_error = abs(nonlinear.max_relative_displacement - elastic.max_relative_displacement) / elastic.max_relative_displacement
    assert relative_error < 0.01
    assert nonlinear.converged
    assert nonlinear.warning == ""


def test_small_excitation_has_no_yielding_or_plastic_deformation():
    dt = 0.01
    time = np.arange(0.0, 8.0, dt)
    acc_cm_s2 = 0.05 * np.sin(2.0 * np.pi * 1.2 * time)
    period = 1.0
    k0 = (2.0 * np.pi / period) ** 2
    dy = 10.0

    result = solve_bilinear_sdof_newmark(
        acc_cm_s2,
        dt,
        period=period,
        xi=0.05,
        fy=k0 * dy,
        dy=dy,
        alpha=0.03,
    )

    assert result.mu_max < 1.0
    assert np.max(np.abs(result.plastic_displacement)) <= 1.0e-12
    assert not np.any(result.yielded)
    assert result.converged


def test_unloading_reloading_is_kinematic_bilinear_and_non_degrading():
    k0 = 100.0
    fy = 10.0
    alpha = 0.03
    displacement_history = [0.0, 0.10, 0.20, 0.30, 0.29, 0.28, 0.15, -0.20, -0.30, -0.29, -0.28]
    plastic = 0.0
    trials = []

    for displacement in displacement_history:
        trial = evaluate_bilinear_restoring_force(displacement, plastic, k0=k0, fy=fy, alpha=alpha)
        trials.append(trial)
        plastic = trial.plastic_displacement

    assert math.isclose(trials[1].force / displacement_history[1], k0, rel_tol=1.0e-12)
    assert trials[2].yielded
    assert math.isclose(trials[2].tangent, alpha * k0, rel_tol=1.0e-12)
    assert math.isclose(trials[3].tangent, alpha * k0, rel_tol=1.0e-12)

    unload_slope_1 = (trials[4].force - trials[3].force) / (displacement_history[4] - displacement_history[3])
    unload_slope_2 = (trials[5].force - trials[4].force) / (displacement_history[5] - displacement_history[4])
    assert math.isclose(unload_slope_1, k0, rel_tol=1.0e-12)
    assert math.isclose(unload_slope_2, k0, rel_tol=1.0e-12)
    assert trials[8].yielded

    backbone_peak = generate_bilinear_backbone(np.asarray([-0.30, 0.30]), k0=k0, fy=fy, alpha=alpha)
    assert np.max(np.abs([trial.force for trial in trials])) <= 1.02 * np.max(np.abs(backbone_peak.force))


def test_units_are_cm_s2_input_cm_output_and_seconds_for_time():
    dt = 0.01
    time = np.arange(0.0, 6.0, dt)
    acc_cm_s2 = 20.0 * np.sin(2.0 * np.pi * 0.8 * time)
    period = 1.4
    fy = 1.0e10

    result = solve_bilinear_sdof_newmark(acc_cm_s2, dt, period=period, xi=0.05, fy=fy)
    half_result = solve_bilinear_sdof_newmark(0.5 * acc_cm_s2, dt, period=period, xi=0.05, fy=fy)

    assert result.units == "acceleration_cm_s2_displacement_cm_time_s"
    assert math.isclose(result.dt, dt, rel_tol=0.0, abs_tol=1.0e-15)
    assert math.isclose(result.period, period, rel_tol=0.0, abs_tol=1.0e-15)
    assert math.isclose(result.max_relative_displacement / half_result.max_relative_displacement, 2.0, rel_tol=1.0e-6)


def test_convergence_is_reported_without_nan_or_inf():
    dt = 0.01
    time = np.arange(0.0, 4.0, dt)
    stable_acc = 15.0 * np.sin(2.0 * np.pi * 0.5 * time)
    difficult_acc = 800.0 * np.sin(2.0 * np.pi * 2.0 * time)

    stable = solve_bilinear_sdof_newmark(stable_acc, dt, period=1.0, xi=0.05, fy=1.0e8, alpha=0.03)
    difficult = solve_bilinear_sdof_newmark(
        difficult_acc,
        dt,
        period=1.0,
        xi=0.05,
        fy=0.5,
        alpha=0.03,
        newton_tolerance=1.0e-14,
        newton_max_iterations=1,
    )

    assert stable.converged
    assert stable.warning == ""
    assert not difficult.converged
    assert "nonconvergence" in difficult.warning
    for array in [
        difficult.relative_displacement,
        difficult.relative_velocity,
        difficult.relative_acceleration,
        difficult.restoring_force,
        difficult.plastic_displacement,
    ]:
        assert np.all(np.isfinite(array))
