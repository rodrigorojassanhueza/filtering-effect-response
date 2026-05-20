"""Reusable trace-scope contracts for processing Database raw records.

This module only applies explicit trace-scope modes. The `auto` decision stays
in validation code, because it depends on diagnostic evidence against the
Database processed record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any

import numpy as np


TRACE_SCOPE_FULL_RECORD = "full_record"
TRACE_SCOPE_NOISE_TO_CODA = "noise_to_coda_trimmed"
TRACE_SCOPE_AUTO = "auto"
TRACE_SCOPE_INVALID_WINDOWS = "invalid_windows"
ALLOWED_TRACE_SCOPE_MODES = {
    TRACE_SCOPE_FULL_RECORD,
    TRACE_SCOPE_NOISE_TO_CODA,
    TRACE_SCOPE_AUTO,
    TRACE_SCOPE_INVALID_WINDOWS,
}


@dataclass(frozen=True)
class TraceScopeWindowValidation:
    """Validation result for a NoiseStart-CodaEnd window on a Database raw record."""

    is_valid: bool
    mode: str
    reason: str
    noise_start: float | None = None
    coda_end: float | None = None
    duration: float | None = None
    start_index: int | None = None
    end_index: int | None = None
    expected_n_samples: int | None = None


@dataclass(frozen=True)
class TraceScopeApplication:
    """Result of applying an explicit trace-scope mode to acceleration data."""

    status: str
    trace_scope_mode_requested: str
    trace_scope_mode_used: str
    time: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    acceleration: np.ndarray = field(default_factory=lambda: np.array([], dtype=float))
    start_index: int | None = None
    end_index: int | None = None
    original_noise_start: float | None = None
    original_coda_end: float | None = None
    relative_time_origin: float = 0.0
    notes: str = ""
    can_process: bool = True


@dataclass(frozen=True)
class TraceScopeDecision:
    """Decision contract for an explicit or validation-selected trace scope."""

    requested_mode: str
    selected_mode: str
    decision_label: str
    confidence: str
    reason: str
    can_process: bool
    can_use_for_snr_recomputation: bool
    can_use_for_database_validation: bool
    notes: str = ""


def validate_noise_to_coda_window(time: np.ndarray, metadata: dict[str, Any]) -> TraceScopeWindowValidation:
    """Validate `NoiseStart` and `CodaEnd` on a Database raw record.

    Metadata keys are intentionally flexible and accept `NoiseStart`,
    `noise_start`, `CodaEnd` and `coda_end`. Returned indices follow Python
    slicing semantics: `start_index` is inclusive and `end_index` is exclusive.
    """
    time_arr = np.asarray(time, dtype=float)
    if time_arr.size < 2:
        return _invalid_window("time vector has fewer than two samples")
    if not np.all(np.isfinite(time_arr)):
        return _invalid_window("time vector contains non-finite values")
    if np.any(np.diff(time_arr) <= 0):
        return _invalid_window("time vector must be strictly increasing")

    values = _metadata_values(metadata)
    noise_start = _first_finite(values, ["NoiseStart", "noise_start"])
    coda_end = _first_finite(values, ["CodaEnd", "coda_end"])
    if noise_start is None:
        return _invalid_window("NoiseStart metadata is missing")
    if coda_end is None:
        return _invalid_window("CodaEnd metadata is missing", noise_start=noise_start)
    if noise_start >= coda_end:
        return _invalid_window("NoiseStart must be smaller than CodaEnd", noise_start=noise_start, coda_end=coda_end)

    t_min = float(time_arr[0])
    t_max = float(time_arr[-1])
    if noise_start < t_min or noise_start > t_max:
        return _invalid_window(
            f"NoiseStart is outside Database raw record range [{t_min:g}, {t_max:g}]",
            noise_start=noise_start,
            coda_end=coda_end,
        )
    if coda_end < t_min or coda_end > t_max:
        return _invalid_window(
            f"CodaEnd is outside Database raw record range [{t_min:g}, {t_max:g}]",
            noise_start=noise_start,
            coda_end=coda_end,
        )

    start_index = int(np.searchsorted(time_arr, noise_start, side="left"))
    end_index = int(np.searchsorted(time_arr, coda_end, side="left"))
    expected_n = end_index - start_index
    duration = coda_end - noise_start
    if duration <= 0:
        return _invalid_window("NoiseStart-CodaEnd duration is non-positive", noise_start=noise_start, coda_end=coda_end)
    if start_index < 0 or end_index > time_arr.size or end_index <= start_index:
        return _invalid_window(
            "NoiseStart-CodaEnd indices are invalid",
            noise_start=noise_start,
            coda_end=coda_end,
            start_index=start_index,
            end_index=end_index,
        )
    if expected_n < 2:
        return _invalid_window(
            "NoiseStart-CodaEnd window has fewer than two samples",
            noise_start=noise_start,
            coda_end=coda_end,
            duration=duration,
            start_index=start_index,
            end_index=end_index,
            expected_n_samples=expected_n,
        )
    return TraceScopeWindowValidation(
        is_valid=True,
        mode=TRACE_SCOPE_NOISE_TO_CODA,
        reason="NoiseStart-CodaEnd window is valid for Database raw record trimming",
        noise_start=noise_start,
        coda_end=coda_end,
        duration=duration,
        start_index=start_index,
        end_index=end_index,
        expected_n_samples=expected_n,
    )


def trim_raw_to_noise_coda(
    time: np.ndarray,
    acc: np.ndarray,
    metadata: dict[str, Any],
    endpoint_policy: str = "python_exclusive",
) -> TraceScopeApplication:
    """Trim a Database raw record to NoiseStart-CodaEnd and rebase time to zero."""
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    if time_arr.shape != acc_arr.shape:
        return _application_invalid(
            TRACE_SCOPE_NOISE_TO_CODA,
            "time and acceleration must have the same shape",
        )

    validation = validate_noise_to_coda_window(time_arr, metadata)
    if not validation.is_valid:
        return _application_invalid(
            TRACE_SCOPE_NOISE_TO_CODA,
            validation.reason,
            validation=validation,
        )

    start_index = int(validation.start_index or 0)
    end_index = _end_index_for_policy(time_arr, float(validation.coda_end), endpoint_policy)
    if end_index <= start_index or end_index > time_arr.size:
        return _application_invalid(
            TRACE_SCOPE_NOISE_TO_CODA,
            f"endpoint_policy {endpoint_policy!r} produced invalid indices",
            validation=validation,
        )

    trimmed_time = time_arr[start_index:end_index].copy()
    trimmed_acc = acc_arr[start_index:end_index].copy()
    if trimmed_time.size < 2:
        return _application_invalid(
            TRACE_SCOPE_NOISE_TO_CODA,
            "trimmed NoiseStart-CodaEnd trace has fewer than two samples",
            validation=validation,
        )
    origin = float(trimmed_time[0])
    return TraceScopeApplication(
        status="OK_NOISE_TO_CODA_TRIMMED",
        trace_scope_mode_requested=TRACE_SCOPE_NOISE_TO_CODA,
        trace_scope_mode_used=TRACE_SCOPE_NOISE_TO_CODA,
        time=trimmed_time - origin,
        acceleration=trimmed_acc,
        start_index=start_index,
        end_index=end_index,
        original_noise_start=validation.noise_start,
        original_coda_end=validation.coda_end,
        relative_time_origin=origin,
        notes=(
            "Database raw record trimmed from NoiseStart to CodaEnd; "
            f"endpoint_policy={endpoint_policy}; time rebased to zero."
        ),
        can_process=True,
    )


def apply_trace_scope(
    time: np.ndarray,
    acc: np.ndarray,
    metadata: dict[str, Any],
    mode: str,
) -> TraceScopeApplication:
    """Apply an explicit trace-scope mode to a Database raw record.

    `auto` is intentionally not resolved here. Use validation-level trace-scope
    selection first, then call this function with the selected explicit mode.
    """
    normalized = str(mode).strip().lower()
    if normalized == TRACE_SCOPE_AUTO:
        return TraceScopeApplication(
            status="AUTO_REQUIRES_SELECTION",
            trace_scope_mode_requested=TRACE_SCOPE_AUTO,
            trace_scope_mode_used="",
            notes="trace_scope = auto must be selected in validation.trace_scope_selection before processing.",
            can_process=False,
        )
    if normalized == TRACE_SCOPE_INVALID_WINDOWS:
        return TraceScopeApplication(
            status="INVALID_WINDOWS",
            trace_scope_mode_requested=TRACE_SCOPE_INVALID_WINDOWS,
            trace_scope_mode_used=TRACE_SCOPE_INVALID_WINDOWS,
            notes="Invalid windows are not processable; use Database-reported filter for database validation bookkeeping only.",
            can_process=False,
        )
    if normalized == TRACE_SCOPE_NOISE_TO_CODA:
        return trim_raw_to_noise_coda(time, acc, metadata)
    if normalized == TRACE_SCOPE_FULL_RECORD:
        time_arr = np.asarray(time, dtype=float)
        acc_arr = np.asarray(acc, dtype=float)
        if time_arr.shape != acc_arr.shape:
            return _application_invalid(TRACE_SCOPE_FULL_RECORD, "time and acceleration must have the same shape")
        if time_arr.size < 2:
            return _application_invalid(TRACE_SCOPE_FULL_RECORD, "time vector has fewer than two samples")
        origin = _first_time(time_arr)
        return TraceScopeApplication(
            status="OK_FULL_RECORD",
            trace_scope_mode_requested=TRACE_SCOPE_FULL_RECORD,
            trace_scope_mode_used=TRACE_SCOPE_FULL_RECORD,
            time=time_arr.copy(),
            acceleration=acc_arr.copy(),
            start_index=0,
            end_index=int(time_arr.size),
            original_noise_start=_first_finite(_metadata_values(metadata), ["NoiseStart", "noise_start"]),
            original_coda_end=_first_finite(_metadata_values(metadata), ["CodaEnd", "coda_end"]),
            relative_time_origin=origin,
            notes="Complete Database raw record retained without temporal trimming.",
            can_process=True,
        )
    return TraceScopeApplication(
        status="UNSUPPORTED_TRACE_SCOPE",
        trace_scope_mode_requested=str(mode),
        trace_scope_mode_used="",
        notes=f"Unsupported trace_scope mode: {mode!r}.",
        can_process=False,
    )


def summarize_trace_scope_application(application: TraceScopeApplication) -> dict[str, Any]:
    """Return a flat summary suitable for CSV rows or run metadata."""
    return {
        "trace_scope_mode_requested": application.trace_scope_mode_requested,
        "trace_scope_mode_used": application.trace_scope_mode_used,
        "trace_scope_status": application.status,
        "trace_scope_start_index": application.start_index,
        "trace_scope_end_index": application.end_index,
        "trace_scope_original_NoiseStart": application.original_noise_start,
        "trace_scope_original_CodaEnd": application.original_coda_end,
        "trace_scope_relative_time_origin": application.relative_time_origin,
        "trace_scope_notes": application.notes,
    }


def _metadata_values(metadata: dict[str, Any]) -> dict[str, Any]:
    if isinstance(metadata, dict) and isinstance(metadata.get("metadata"), dict):
        return metadata["metadata"]
    return metadata if isinstance(metadata, dict) else {}


def _first_finite(values: dict[str, Any], keys: list[str]) -> float | None:
    for key in keys:
        value = values.get(key)
        number = _safe_float(value)
        if number is not None:
            return number
    return None


def _safe_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _invalid_window(
    reason: str,
    *,
    noise_start: float | None = None,
    coda_end: float | None = None,
    duration: float | None = None,
    start_index: int | None = None,
    end_index: int | None = None,
    expected_n_samples: int | None = None,
) -> TraceScopeWindowValidation:
    return TraceScopeWindowValidation(
        is_valid=False,
        mode=TRACE_SCOPE_INVALID_WINDOWS,
        reason=reason,
        noise_start=noise_start,
        coda_end=coda_end,
        duration=duration,
        start_index=start_index,
        end_index=end_index,
        expected_n_samples=expected_n_samples,
    )


def _application_invalid(
    requested_mode: str,
    reason: str,
    *,
    validation: TraceScopeWindowValidation | None = None,
) -> TraceScopeApplication:
    validation = validation or TraceScopeWindowValidation(False, TRACE_SCOPE_INVALID_WINDOWS, reason)
    return TraceScopeApplication(
        status="INVALID_WINDOWS",
        trace_scope_mode_requested=requested_mode,
        trace_scope_mode_used=TRACE_SCOPE_INVALID_WINDOWS,
        start_index=validation.start_index,
        end_index=validation.end_index,
        original_noise_start=validation.noise_start,
        original_coda_end=validation.coda_end,
        notes=reason,
        can_process=False,
    )


def _end_index_for_policy(time: np.ndarray, coda_end: float, endpoint_policy: str) -> int:
    policy = str(endpoint_policy).strip().lower()
    if policy in {"python_exclusive", "exclusive", "left"}:
        return int(np.searchsorted(time, coda_end, side="left"))
    if policy in {"inclusive", "matlab_inclusive", "right"}:
        return int(np.searchsorted(time, coda_end, side="right"))
    raise ValueError(f"Unsupported endpoint_policy: {endpoint_policy!r}")


def _first_time(time: np.ndarray) -> float:
    if time.size == 0:
        return 0.0
    value = float(time[0])
    return value if math.isfinite(value) else 0.0
