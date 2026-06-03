from __future__ import annotations

import numpy as np
import pytest

from filtering_effect.processing.trace_scope import (
    apply_trace_scope,
    summarize_trace_scope_application,
    trim_raw_to_noise_coda,
    validate_noise_to_coda_window,
)


def _signal() -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    time = np.arange(0.0, 10.0, 0.5)
    acc = 2.0 * time
    metadata = {"NoiseStart": 2.0, "CodaEnd": 6.0}
    return time, acc, metadata


def test_validate_noise_to_coda_window_valid() -> None:
    time, _acc, metadata = _signal()

    validation = validate_noise_to_coda_window(time, metadata)

    assert validation.is_valid is True
    assert validation.mode == "noise_to_coda_trimmed"
    assert validation.noise_start == pytest.approx(2.0)
    assert validation.coda_end == pytest.approx(6.0)
    assert validation.duration == pytest.approx(4.0)
    assert validation.start_index == 4
    assert validation.end_index == 12
    assert validation.expected_n_samples == 8


def test_validate_noise_to_coda_window_invalid_order() -> None:
    time = np.arange(0.0, 10.0, 0.5)

    validation = validate_noise_to_coda_window(time, {"NoiseStart": 6.0, "CodaEnd": 2.0})

    assert validation.is_valid is False
    assert validation.mode == "invalid_windows"
    assert "smaller than CodaEnd" in validation.reason


def test_trim_raw_to_noise_coda_rebases_time_to_zero() -> None:
    time, acc, metadata = _signal()

    application = trim_raw_to_noise_coda(time, acc, metadata)

    assert application.status == "OK_NOISE_TO_CODA_TRIMMED"
    assert application.time[0] == pytest.approx(0.0)
    assert application.relative_time_origin == pytest.approx(2.0)
    assert application.acceleration[0] == pytest.approx(4.0)


def test_trim_raw_to_noise_coda_preserves_dt() -> None:
    time, acc, metadata = _signal()

    application = trim_raw_to_noise_coda(time, acc, metadata)

    assert np.median(np.diff(application.time)) == pytest.approx(np.median(np.diff(time)))


def test_apply_trace_scope_full_record_returns_original_length() -> None:
    time, acc, metadata = _signal()

    application = apply_trace_scope(time, acc, metadata, "full_record")

    assert application.status == "OK_FULL_RECORD"
    assert application.trace_scope_mode_used == "full_record"
    assert application.can_process is True
    assert application.time.size == time.size
    assert application.acceleration.size == acc.size


def test_apply_trace_scope_noise_to_coda_trimmed_returns_shorter_trace() -> None:
    time, acc, metadata = _signal()

    application = apply_trace_scope(time, acc, metadata, "noise_to_coda_trimmed")

    assert application.status == "OK_NOISE_TO_CODA_TRIMMED"
    assert 0 < application.time.size <= time.size
    assert application.time.size < time.size


def test_apply_trace_scope_auto_requires_validation_selection() -> None:
    time, acc, metadata = _signal()

    application = apply_trace_scope(time, acc, metadata, "auto")

    assert application.status == "AUTO_REQUIRES_SELECTION"
    assert application.can_process is False
    assert application.trace_scope_mode_used == ""
    assert "validation.trace_scope_selection" in application.notes


def test_apply_trace_scope_invalid_windows_is_not_processable() -> None:
    time, acc, metadata = _signal()

    application = apply_trace_scope(time, acc, metadata, "invalid_windows")

    assert application.status == "INVALID_WINDOWS"
    assert application.can_process is False
    assert application.time.size == 0


def test_summarize_trace_scope_application_has_expected_keys() -> None:
    time, acc, metadata = _signal()
    application = apply_trace_scope(time, acc, metadata, "noise_to_coda_trimmed")

    summary = summarize_trace_scope_application(application)

    assert set(summary) == {
        "trace_scope_mode_requested",
        "trace_scope_mode_used",
        "trace_scope_status",
        "trace_scope_start_index",
        "trace_scope_end_index",
        "trace_scope_original_NoiseStart",
        "trace_scope_original_CodaEnd",
        "trace_scope_relative_time_origin",
        "trace_scope_notes",
    }
    assert summary["trace_scope_mode_used"] == "noise_to_coda_trimmed"
