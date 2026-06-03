from __future__ import annotations

import numpy as np
import pytest

from filtering_effect.replication.h5_signal_availability import classify_signal_dataset_array


def test_classifies_two_row_dataset_as_valid_timeseries() -> None:
    time = np.linspace(0.0, 0.9, 10)
    values = np.sin(time)
    data = np.vstack([time, values])
    result = classify_signal_dataset_array(data, min_samples=10)
    assert result["is_valid_timeseries"] is True
    assert result["is_placeholder"] is False
    assert result["n_samples"] == 10
    assert result["duration"] == 0.9


def test_classifies_one_by_one_dataset_as_placeholder() -> None:
    result = classify_signal_dataset_array(np.array([[0.0]]), dt=0.01, min_samples=10)
    assert result["is_valid_timeseries"] is False
    assert result["is_placeholder"] is True
    assert result["shape"] == "(1, 1)"


def test_classifies_one_row_with_dt_as_valid_when_long_enough() -> None:
    data = np.arange(20.0).reshape(1, 20)
    result = classify_signal_dataset_array(data, dt=0.05, min_samples=10)
    assert result["is_valid_timeseries"] is True
    assert result["is_placeholder"] is False
    assert result["n_samples"] == 20
    assert result["duration"] == pytest.approx(0.95)


def test_classifies_short_vector_as_placeholder() -> None:
    result = classify_signal_dataset_array(np.arange(9.0), dt=0.1, min_samples=10)
    assert result["is_valid_timeseries"] is False
    assert result["is_placeholder"] is True
