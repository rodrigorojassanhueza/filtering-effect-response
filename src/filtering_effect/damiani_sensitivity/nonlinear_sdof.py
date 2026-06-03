"""Nonlinear SDOF solvers for Damiani-style filtering sensitivity analyses."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Any

import numpy as np


DEFAULT_NEWMARK_BETA = 0.25
DEFAULT_NEWMARK_GAMMA = 0.50
DEFAULT_NEWTON_TOLERANCE = 1.0e-8
DEFAULT_NEWTON_MAX_ITERATIONS = 30


@dataclass(frozen=True)
class BilinearMaterialTrial:
    """Restoring-force trial state for non-degrading kinematic bilinear EH."""

    force: float
    tangent: float
    plastic_displacement: float
    yielded: bool


@dataclass(frozen=True)
class BilinearStrength:
    """Yield strength definition tied to an elastic benchmark displacement."""

    period: float
    mass: float
    k0: float
    fy: float
    dy: float
    elastic_u_max: float
    reduction_factor: float


@dataclass(frozen=True)
class BilinearBackbone:
    """Monotonic bilinear backbone."""

    displacement: np.ndarray
    force: np.ndarray
    k0: float
    fy: float
    dy: float
    alpha: float
    k_post: float


@dataclass(frozen=True)
class BilinearSDOFResult:
    """Relative SDOF response for acceleration input in cm/s² and time in seconds."""

    period: float
    damping: float
    alpha: float
    mass: float
    k0: float
    c: float
    fy: float
    dy: float
    dt: float
    time: np.ndarray
    relative_displacement: np.ndarray
    relative_velocity: np.ndarray
    relative_acceleration: np.ndarray
    oscillator_absolute_acceleration: np.ndarray
    restoring_force: np.ndarray
    plastic_displacement: np.ndarray
    yielded: np.ndarray
    iteration_counts: np.ndarray
    converged: bool
    warning: str
    units: str = "acceleration_cm_s2_displacement_cm_time_s"

    @property
    def max_relative_displacement(self) -> float:
        return _safe_absmax(self.relative_displacement)

    @property
    def max_restoring_force(self) -> float:
        return _safe_absmax(self.restoring_force)

    @property
    def max_plastic_displacement(self) -> float:
        return _safe_absmax(self.plastic_displacement)

    @property
    def max_iterations(self) -> int:
        return int(np.max(self.iteration_counts)) if self.iteration_counts.size else 0

    @property
    def mu_max(self) -> float:
        return self.max_relative_displacement / self.dy if self.dy > 0.0 else math.nan

    @property
    def hysteretic_energy(self) -> float:
        return float(self.fy * np.sum(np.abs(np.diff(self.plastic_displacement))))

    @property
    def solver_metrics(self) -> dict[str, Any]:
        return {
            "converged": bool(self.converged),
            "warning": self.warning,
            "iterations_max": self.max_iterations,
            "iterations_mean": float(np.mean(self.iteration_counts)) if self.iteration_counts.size else 0.0,
            "mu_max": self.mu_max,
            "max_abs_u_cm": self.max_relative_displacement,
            "max_abs_plastic_displacement_cm": self.max_plastic_displacement,
            "hysteretic_energy_force_cm": self.hysteretic_energy,
        }


BilinearSolverResult = BilinearSDOFResult


def initial_stiffness(period: float, *, mass: float = 1.0) -> float:
    """Return initial elastic stiffness k0 = m(2π/T)^2."""

    period_value = _validate_positive_finite(period, "period")
    mass_value = _validate_positive_finite(mass, "mass")
    omega = 2.0 * math.pi / period_value
    return mass_value * omega**2


def strength_from_elastic_benchmark(
    *,
    elastic_u_max: float,
    period: float,
    reduction_factor: float,
    mass: float = 1.0,
) -> BilinearStrength:
    """Compute Fy and dy from an externaly defined elastic benchmark and R."""

    elastic_value = _validate_positive_finite(elastic_u_max, "elastic_u_max")
    r_value = _validate_positive_finite(reduction_factor, "reduction_factor")
    k0 = initial_stiffness(period, mass=mass)
    dy = elastic_value / r_value
    fy = k0 * dy
    return BilinearStrength(
        period=float(period),
        mass=float(mass),
        k0=k0,
        fy=fy,
        dy=dy,
        elastic_u_max=elastic_value,
        reduction_factor=r_value,
    )


def evaluate_bilinear_restoring_force(
    displacement: float,
    plastic_displacement_old: float,
    *,
    k0: float,
    fy: float,
    alpha: float = 0.03,
) -> BilinearMaterialTrial:
    """Evaluate non-degrading bilinear EH force with kinematic hardening."""

    k0_value = _validate_positive_finite(k0, "k0")
    fy_value = _validate_positive_finite(fy, "fy")
    alpha_value = _validate_alpha(alpha)
    hardening_modulus = alpha_value / (1.0 - alpha_value) * k0_value
    trial_force = k0_value * (float(displacement) - float(plastic_displacement_old))
    backstress_old = hardening_modulus * float(plastic_displacement_old)
    shifted_trial_force = trial_force - backstress_old
    yield_excess = abs(shifted_trial_force) - fy_value
    yield_tolerance = 1.0e-12 * max(1.0, abs(fy_value))
    if yield_excess <= yield_tolerance:
        return BilinearMaterialTrial(
            force=trial_force,
            tangent=k0_value,
            plastic_displacement=float(plastic_displacement_old),
            yielded=False,
        )
    flow_direction = 1.0 if shifted_trial_force >= 0.0 else -1.0
    plastic_increment = yield_excess / (k0_value + hardening_modulus)
    plastic_displacement = float(plastic_displacement_old) + plastic_increment * flow_direction
    force = trial_force - k0_value * plastic_increment * flow_direction
    tangent = k0_value * hardening_modulus / (k0_value + hardening_modulus)
    return BilinearMaterialTrial(
        force=force,
        tangent=tangent,
        plastic_displacement=plastic_displacement,
        yielded=True,
    )


def generate_bilinear_backbone(
    displacements: np.ndarray,
    *,
    k0: float | None = None,
    period: float | None = None,
    mass: float = 1.0,
    fy: float | None = None,
    dy: float | None = None,
    alpha: float = 0.03,
) -> BilinearBackbone:
    """Generate the monotonic bilinear EH backbone for supplied displacements."""

    k0_value = initial_stiffness(period, mass=mass) if k0 is None else _validate_positive_finite(k0, "k0")
    fy_value, dy_value = _resolve_strength(k0_value, fy=fy, dy=dy)
    alpha_value = _validate_alpha(alpha)
    displacement_values = np.asarray(displacements, dtype=float)
    if displacement_values.ndim != 1:
        raise ValueError("displacements must be one-dimensional.")
    if not np.all(np.isfinite(displacement_values)):
        raise ValueError("displacements must be finite.")
    abs_u = np.abs(displacement_values)
    sign_u = np.sign(displacement_values)
    elastic_force = k0_value * displacement_values
    post_yield_force = sign_u * (fy_value + alpha_value * k0_value * np.maximum(abs_u - dy_value, 0.0))
    force = np.where(abs_u <= dy_value, elastic_force, post_yield_force)
    return BilinearBackbone(
        displacement=displacement_values.copy(),
        force=force,
        k0=k0_value,
        fy=fy_value,
        dy=dy_value,
        alpha=alpha_value,
        k_post=alpha_value * k0_value,
    )


def bilinear_backbone_force(
    displacement: np.ndarray,
    *,
    k0: float,
    fy: float,
    alpha: float = 0.03,
) -> np.ndarray:
    """Return only monotonic backbone force values."""

    return generate_bilinear_backbone(displacement, k0=k0, fy=fy, alpha=alpha).force


def solve_bilinear_sdof_newmark(
    ground_acceleration_cm_s2: np.ndarray,
    dt: float,
    *,
    period: float | None = None,
    T: float | None = None,
    xi: float = 0.05,
    damping: float | None = None,
    alpha: float = 0.03,
    fy: float | None = None,
    dy: float | None = None,
    mass: float = 1.0,
    beta: float = DEFAULT_NEWMARK_BETA,
    gamma: float = DEFAULT_NEWMARK_GAMMA,
    newton_tolerance: float = DEFAULT_NEWTON_TOLERANCE,
    newton_max_iterations: int = DEFAULT_NEWTON_MAX_ITERATIONS,
) -> BilinearSDOFResult:
    """Solve m u¨ + c u˙ + fs(u,z) = -m ag with Newmark average acceleration."""

    period_value = _resolve_period(period, T)
    xi_value = _validate_damping(xi if damping is None else damping)
    alpha_value = _validate_alpha(alpha)
    mass_value = _validate_positive_finite(mass, "mass")
    dt_value = _validate_positive_finite(dt, "dt")
    beta_value = _validate_positive_finite(beta, "beta")
    gamma_value = _validate_positive_finite(gamma, "gamma")
    tolerance_value = _validate_positive_finite(newton_tolerance, "newton_tolerance")
    max_iterations_value = int(newton_max_iterations)
    if max_iterations_value < 1:
        raise ValueError("newton_max_iterations must be at least 1.")

    acc_values = np.asarray(ground_acceleration_cm_s2, dtype=float)
    if acc_values.ndim != 1:
        raise ValueError("ground_acceleration_cm_s2 must be one-dimensional.")
    if acc_values.size < 2:
        raise ValueError("At least two samples are required.")
    if not np.all(np.isfinite(acc_values)):
        raise ValueError("ground_acceleration_cm_s2 must be finite.")

    omega = 2.0 * math.pi / period_value
    k0 = mass_value * omega**2
    c = 2.0 * xi_value * mass_value * omega
    fy_value, dy_value = _resolve_strength(k0, fy=fy, dy=dy)

    n_samples = acc_values.size
    time_values = np.arange(n_samples, dtype=float) * dt_value
    u = np.zeros(n_samples, dtype=float)
    v = np.zeros(n_samples, dtype=float)
    rel_acc = np.zeros(n_samples, dtype=float)
    abs_acc = np.zeros(n_samples, dtype=float)
    restoring_force = np.zeros(n_samples, dtype=float)
    plastic_displacement = np.zeros(n_samples, dtype=float)
    yielded = np.zeros(n_samples, dtype=bool)
    iteration_counts = np.zeros(n_samples, dtype=int)

    initial_trial = evaluate_bilinear_restoring_force(0.0, 0.0, k0=k0, fy=fy_value, alpha=alpha_value)
    restoring_force[0] = initial_trial.force
    rel_acc[0] = (-mass_value * acc_values[0] - c * v[0] - restoring_force[0]) / mass_value
    abs_acc[0] = rel_acc[0] + acc_values[0]

    converged = True
    warnings: list[str] = []
    for index in range(n_samples - 1):
        u_predictor = u[index] + dt_value * v[index] + dt_value * dt_value * (0.5 - beta_value) * rel_acc[index]
        v_predictor = v[index] + dt_value * (1.0 - gamma_value) * rel_acc[index]
        trial_u = u_predictor
        step_converged = False
        iteration = 0

        for iteration in range(1, max_iterations_value + 1):
            material = evaluate_bilinear_restoring_force(
                trial_u,
                plastic_displacement[index],
                k0=k0,
                fy=fy_value,
                alpha=alpha_value,
            )
            trial_acc = (trial_u - u_predictor) / (beta_value * dt_value * dt_value)
            trial_velocity = v_predictor + gamma_value * dt_value * trial_acc
            residual = mass_value * trial_acc + c * trial_velocity + material.force + mass_value * acc_values[index + 1]
            residual_scale = max(
                1.0,
                abs(mass_value * trial_acc),
                abs(c * trial_velocity),
                abs(material.force),
                abs(mass_value * acc_values[index + 1]),
            )
            if abs(residual) <= tolerance_value * residual_scale:
                step_converged = True
                break
            effective_stiffness = mass_value / (beta_value * dt_value * dt_value) + c * gamma_value / (beta_value * dt_value) + material.tangent
            trial_u -= residual / effective_stiffness
            if not np.isfinite(trial_u):
                break

        material = evaluate_bilinear_restoring_force(
            trial_u,
            plastic_displacement[index],
            k0=k0,
            fy=fy_value,
            alpha=alpha_value,
        )
        trial_acc = (trial_u - u_predictor) / (beta_value * dt_value * dt_value)
        trial_velocity = v_predictor + gamma_value * dt_value * trial_acc

        u[index + 1] = trial_u
        v[index + 1] = trial_velocity
        rel_acc[index + 1] = trial_acc
        abs_acc[index + 1] = trial_acc + acc_values[index + 1]
        restoring_force[index + 1] = material.force
        plastic_displacement[index + 1] = material.plastic_displacement
        yielded[index + 1] = material.yielded
        iteration_counts[index + 1] = int(iteration)

        if not step_converged:
            converged = False
            if len(warnings) < 5:
                warnings.append(f"nonconvergence at step {index + 1} after {max_iterations_value} iterations")

    finite_arrays = [u, v, rel_acc, abs_acc, restoring_force, plastic_displacement]
    if not all(np.all(np.isfinite(array)) for array in finite_arrays):
        converged = False
        warnings.append("nonfinite solver state detected")

    return BilinearSDOFResult(
        period=period_value,
        damping=xi_value,
        alpha=alpha_value,
        mass=mass_value,
        k0=k0,
        c=c,
        fy=fy_value,
        dy=dy_value,
        dt=dt_value,
        time=time_values,
        relative_displacement=u,
        relative_velocity=v,
        relative_acceleration=rel_acc,
        oscillator_absolute_acceleration=abs_acc,
        restoring_force=restoring_force,
        plastic_displacement=plastic_displacement,
        yielded=yielded,
        iteration_counts=iteration_counts,
        converged=bool(converged),
        warning="; ".join(warnings),
    )


def solve_bilinear_sdof_newmark_from_time(
    time: np.ndarray,
    ground_acceleration_cm_s2: np.ndarray,
    *,
    period: float | None = None,
    T: float | None = None,
    xi: float = 0.05,
    damping: float | None = None,
    alpha: float = 0.03,
    fy: float | None = None,
    dy: float | None = None,
    mass: float = 1.0,
    beta: float = DEFAULT_NEWMARK_BETA,
    gamma: float = DEFAULT_NEWMARK_GAMMA,
    newton_tolerance: float = DEFAULT_NEWTON_TOLERANCE,
    newton_max_iterations: int = DEFAULT_NEWTON_MAX_ITERATIONS,
) -> BilinearSDOFResult:
    """Solve using an explicit constant time vector."""

    time_values = np.asarray(time, dtype=float)
    acc_values = np.asarray(ground_acceleration_cm_s2, dtype=float)
    if time_values.ndim != 1 or acc_values.ndim != 1 or time_values.size != acc_values.size:
        raise ValueError("time and ground_acceleration_cm_s2 must be one-dimensional arrays with the same length.")
    if time_values.size < 2:
        raise ValueError("At least two samples are required.")
    if not np.all(np.isfinite(time_values)):
        raise ValueError("time must be finite.")
    dt_values = np.diff(time_values)
    dt = float(np.median(dt_values))
    if not np.allclose(dt_values, dt, rtol=1.0e-6, atol=1.0e-10):
        raise ValueError("Newmark solver requires to constant time step.")
    result = solve_bilinear_sdof_newmark(
        acc_values,
        dt,
        period=period,
        T=T,
        xi=xi,
        damping=damping,
        alpha=alpha,
        fy=fy,
        dy=dy,
        mass=mass,
        beta=beta,
        gamma=gamma,
        newton_tolerance=newton_tolerance,
        newton_max_iterations=newton_max_iterations,
    )
    return replace(result, time=time_values.copy())


def _resolve_period(period: float | None, T: float | None) -> float:
    if period is None and T is None:
        raise ValueError("period or T must be provided.")
    if period is not None and T is not None and not np.isclose(float(period), float(T), rtol=1.0e-12, atol=1.0e-12):
        raise ValueError("period and T must match when both are provided.")
    return _validate_positive_finite(float(period if period is not None else T), "period")


def _resolve_strength(k0: float, *, fy: float | None, dy: float | None) -> tuple[float, float]:
    if fy is None and dy is None:
        raise ValueError("fy or dy must be provided.")
    k0_value = _validate_positive_finite(k0, "k0")
    if fy is None:
        dy_value = _validate_positive_finite(dy, "dy")
        return k0_value * dy_value, dy_value
    if dy is None:
        fy_value = _validate_positive_finite(fy, "fy")
        return fy_value, fy_value / k0_value
    fy_value = _validate_positive_finite(fy, "fy")
    dy_value = _validate_positive_finite(dy, "dy")
    expected_fy = k0_value * dy_value
    if not np.isclose(fy_value, expected_fy, rtol=1.0e-8, atol=1.0e-10 * max(1.0, abs(expected_fy))):
        raise ValueError("fy and dy are inconsistent with k0.")
    return fy_value, dy_value


def _validate_damping(value: float) -> float:
    damping_value = float(value)
    if not (0.0 <= damping_value < 1.0) or not np.isfinite(damping_value):
        raise ValueError("damping/xi must be a finite fraction in [0, 1).")
    return damping_value


def _validate_alpha(value: float) -> float:
    alpha_value = float(value)
    if not (0.0 <= alpha_value < 1.0) or not np.isfinite(alpha_value):
        raise ValueError("alpha must be a finite value in [0, 1).")
    return alpha_value


def _validate_positive_finite(value: float | None, name: str) -> float:
    if value is None:
        raise ValueError(f"{name} must be provided.")
    float_value = float(value)
    if float_value <= 0.0 or not np.isfinite(float_value):
        raise ValueError(f"{name} must be positive and finite.")
    return float_value


def _safe_absmax(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    return float(np.nanmax(np.abs(array))) if array.size else math.nan
