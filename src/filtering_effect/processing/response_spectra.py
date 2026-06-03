"""Elastic linear response-spectrum kernels for one acceleration component."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from filtering_effect.processing.intensities import compute_pga, validate_time_series


@dataclass(frozen=True)
class ResponseHistoryResults:
    """Relative SDOF response history for one oscillator period."""

    period: float
    damping: float
    time: np.ndarray
    relative_displacement: np.ndarray
    relative_velocity: np.ndarray
    relative_acceleration: np.ndarray
    oscillator_absolute_acceleration: np.ndarray
    max_relative_displacement: float
    max_relative_velocity: float
    max_relative_acceleration: float
    max_absolute_acceleration: float
    algorithm: str
    units: str
    notes: str = ""


@dataclass(frozen=True)
class ResponseSpectrumResults:
    """Elastic linear response spectrum for one acceleration component."""

    periods: np.ndarray
    damping: float
    psa: np.ndarray
    psv: np.ndarray | None
    sd: np.ndarray
    sv: np.ndarray | None
    sa: np.ndarray | None
    algorithm: str
    units: str
    notes: str = ""


def validate_periods(periods: np.ndarray, *, allow_zero_period: bool = False) -> np.ndarray:
    """Validate sorted finite oscillator periods."""
    arr = np.asarray(periods, dtype=float)
    if arr.ndim != 1:
        raise ValueError("periods must be one-dimensional.")
    if arr.size == 0:
        raise ValueError("periods must not be empty.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("periods contains NaN or infinite values.")
    if allow_zero_period:
        if np.any(arr < 0.0):
            raise ValueError("periods must be non-negative when zero period is allowed.")
    elif np.any(arr <= 0.0):
        raise ValueError("periods must be positive.")
    if np.any(np.diff(arr) < 0.0):
        raise ValueError("periods must be sorted in ascending order.")
    return arr


def compute_elastic_response_spectrum(
    time: np.ndarray,
    acc: np.ndarray,
    periods: np.ndarray,
    damping: float = 0.05,
    algorithm: str = "nigam_jennings",
    output: str = "pseudo",
) -> ResponseSpectrumResults:
    """Compute an elastic linear SDOF response spectrum.

    The equation of motion is u_ddot + 2 xi omega u_dot + omega^2 u = -a_g.
    For acceleration in m/s^2, Sd is in m, PSv in m/s and PSa in m/s^2.
    """
    validation = validate_time_series(time, acc, name="acceleration")
    damping_value = _validate_damping(damping)
    period_arr = validate_periods(periods)
    algorithm_name = _normalize_algorithm(algorithm)
    if str(output).lower() != "pseudo":
        raise ValueError("Only output='pseudo' is implemented for Milestone 2.6B.")

    acc_arr = np.asarray(acc, dtype=float)
    pga = compute_pga(acc_arr)
    shortest_resolved_period = 2.0 * validation.dt
    sd_values: list[float] = []
    psv_values: list[float] = []
    psa_values: list[float] = []
    sv_values: list[float] = []
    sa_values: list[float] = []
    notes: list[str] = []
    for period in period_arr:
        omega = _omega(float(period))
        if period <= shortest_resolved_period:
            sd = pga / (omega**2)
            psv = omega * sd
            psa = pga
            sd_values.append(sd)
            psv_values.append(psv)
            psa_values.append(psa)
            sv_values.append(math.nan)
            sa_values.append(math.nan)
            notes.append(f"T={period:g}s assigned PGA high-frequency limit because T <= 2*dt.")
            continue
        history = compute_response_history_single_period(
            time,
            acc,
            float(period),
            damping=damping_value,
            algorithm=algorithm_name,
        )
        sd = history.max_relative_displacement
        sd_values.append(sd)
        psv_values.append(omega * sd)
        psa_values.append((omega**2) * sd)
        sv_values.append(history.max_relative_velocity)
        sa_values.append(history.max_relative_acceleration)
    return ResponseSpectrumResults(
        periods=period_arr.copy(),
        damping=damping_value,
        psa=np.asarray(psa_values, dtype=float),
        psv=np.asarray(psv_values, dtype=float),
        sd=np.asarray(sd_values, dtype=float),
        sv=np.asarray(sv_values, dtype=float),
        sa=np.asarray(sa_values, dtype=float),
        algorithm=algorithm_name,
        units="same_as_input_acceleration",
        notes=" ".join(notes),
    )


def compute_response_history_single_period(
    time: np.ndarray,
    acc: np.ndarray,
    period: float,
    damping: float = 0.05,
    algorithm: str = "nigam_jennings",
) -> ResponseHistoryResults:
    """Return relative SDOF response history for one oscillator period."""
    validate_time_series(time, acc, name="acceleration")
    period_value = _validate_single_period(period)
    damping_value = _validate_damping(damping)
    algorithm_name = _normalize_algorithm(algorithm)
    if algorithm_name != "nigam_jennings":
        raise ValueError("Only algorithm='nigam_jennings' is implemented for Milestone 2.6B.")
    return _compute_history_nigam_jennings(
        np.asarray(time, dtype=float),
        np.asarray(acc, dtype=float),
        period_value,
        damping_value,
    )


def compute_pseudo_spectral_acceleration(
    time: np.ndarray,
    acc: np.ndarray,
    periods: np.ndarray,
    damping: float = 0.05,
    algorithm: str = "nigam_jennings",
) -> np.ndarray:
    """Return only pseudo spectral acceleration ordinates."""
    return compute_elastic_response_spectrum(
        time,
        acc,
        periods,
        damping=damping,
        algorithm=algorithm,
    ).psa


def include_pga_at_zero_period(periods: np.ndarray, psa: np.ndarray, pga: float) -> tuple[np.ndarray, np.ndarray]:
    """Return period/PSa arrays with an explicit T=0 PGA ordinate."""
    period_arr = validate_periods(periods)
    psa_arr = np.asarray(psa, dtype=float)
    if psa_arr.shape != period_arr.shape:
        raise ValueError("psa and periods must have the same shape.")
    if not np.isfinite(float(pga)):
        raise ValueError("pga must be finite.")
    if period_arr[0] == 0.0:
        raise ValueError("periods already includes T=0.")
    return np.r_[0.0, period_arr], np.r_[float(pga), psa_arr]


def _compute_history_nigam_jennings(
    time: np.ndarray,
    acc: np.ndarray,
    period: float,
    damping: float,
) -> ResponseHistoryResults:
    dt = float(np.median(np.diff(time)))
    omega = _omega(period)
    if not (0.0 <= damping < 1.0):
        raise ValueError("Nigam-Jennings implementstion requires 0 <= damping < 1.")
    omega_d = omega * math.sqrt(max(1.0 - damping**2, 0.0))
    if omega_d <= 0.0:
        raise ValueError("Damped circular frequency must be positive.")

    e_term = math.exp(-damping * omega * dt)
    s_term = math.sin(omega_d * dt)
    c_term = math.cos(omega_d * dt)
    root = math.sqrt(1.0 - damping**2)

    a11 = e_term * (damping / root * s_term + c_term)
    a12 = e_term / omega_d * s_term
    a21 = -omega * e_term / root * s_term
    a22 = e_term * (c_term - damping / root * s_term)

    b11 = (
        e_term
        * (
            ((2.0 * damping**2 - 1.0) / (omega**2 * dt) + damping / omega) * s_term / omega_d
            + (2.0 * damping / (omega**3 * dt) + 1.0 / omega**2) * c_term
        )
        - 2.0 * damping / (omega**3 * dt)
    )
    b12 = (
        -e_term
        * ((2.0 * damping**2 - 1.0) / (omega**2 * dt) * s_term / omega_d + 2.0 * damping / (omega**3 * dt) * c_term)
        - 1.0 / omega**2
        + 2.0 * damping / (omega**3 * dt)
    )
    b21 = (
        e_term
        * (
            ((2.0 * damping**2 - 1.0) / (omega**2 * dt) + damping / omega)
            * (c_term - damping / root * s_term)
            - (2.0 * damping / (omega**3 * dt) + 1.0 / omega**2)
            * (omega_d * s_term + damping * omega * c_term)
        )
        + 1.0 / (omega**2 * dt)
    )
    b22 = (
        -e_term
        * (
            (2.0 * damping**2 - 1.0) / (omega**2 * dt) * (c_term - damping / root * s_term)
            - 2.0 * damping / (omega**3 * dt) * (omega_d * s_term + damping * omega * c_term)
        )
        - 1.0 / (omega**2 * dt)
    )

    u = np.zeros_like(acc, dtype=float)
    v = np.zeros_like(acc, dtype=float)
    rel_acc = np.zeros_like(acc, dtype=float)
    abs_acc = np.zeros_like(acc, dtype=float)
    rel_acc[0] = -float(acc[0])
    abs_acc[0] = rel_acc[0] + float(acc[0])
    for i in range(acc.size - 1):
        ag_i = float(acc[i])
        ag_next = float(acc[i + 1])
        u[i + 1] = a11 * u[i] + a12 * v[i] + b11 * ag_i + b12 * ag_next
        v[i + 1] = a21 * u[i] + a22 * v[i] + b21 * ag_i + b22 * ag_next
        rel_acc[i + 1] = -ag_next - 2.0 * damping * omega * v[i + 1] - omega**2 * u[i + 1]
        abs_acc[i + 1] = rel_acc[i + 1] + ag_next

    return ResponseHistoryResults(
        period=period,
        damping=damping,
        time=time.copy(),
        relative_displacement=u,
        relative_velocity=v,
        relative_acceleration=rel_acc,
        oscillator_absolute_acceleration=abs_acc,
        max_relative_displacement=float(np.max(np.abs(u))),
        max_relative_velocity=float(np.max(np.abs(v))),
        max_relative_acceleration=float(np.max(np.abs(rel_acc))),
        max_absolute_acceleration=float(np.max(np.abs(abs_acc))),
        algorithm="nigam_jennings",
        units="same_as_input_acceleration",
        notes="Nigam-Jennings recurrence with linearly interpolated ground acceleration.",
    )


def _normalize_algorithm(algorithm: str) -> str:
    name = str(algorithm).strip().lower().replace("-", "_")
    aliases = {"nigam_jennings", "nigamjennings", "nj"}
    if name in aliases:
        return "nigam_jennings"
    if name == "newmark_average_acceleration":
        raise ValueError("newmark_average_acceleration is not implemented in Milestone 2.6B.")
    raise ValueError(f"Unsupported response-spectrum algorithm: {algorithm!r}.")


def _validate_damping(damping: float) -> float:
    try:
        value = float(damping)
    except (TypeError, ValueError):
        raise ValueError("damping must be a finite fraction.") from None
    if not np.isfinite(value) or value < 0.0 or value >= 1.0:
        raise ValueError("damping must be a fraction in [0, 1); use 0.05 for 5%.")
    return value


def _validate_single_period(period: float) -> float:
    try:
        value = float(period)
    except (TypeError, ValueError):
        raise ValueError("period must be a positive finite value.") from None
    if not np.isfinite(value) or value <= 0.0:
        raise ValueError("period must be a positive finite value.")
    return value


def _omega(period: float) -> float:
    return 2.0 * math.pi / float(period)
