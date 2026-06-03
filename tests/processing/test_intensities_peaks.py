from __future__ import annotations

import numpy as np
import pytest

from filtering_effect.processing.intensities import (
    compute_pga,
    compute_pgd,
    compute_pgv,
    compute_peak_abs,
    validate_time_series,
)


def test_compute_pga_simple_array() -> None:
    acc = np.array([-0.2, 0.5, -1.25, 1.0])

    assert compute_pga(acc) == pytest.approx(1.25)


def test_compute_pgv_simple_array() -> None:
    vel = np.array([0.0, -3.0, 2.5])

    assert compute_pgv(vel) == pytest.approx(3.0)


def test_compute_pgd_simple_array() -> None:
    dis = np.array([0.1, -0.4, 0.3])

    assert compute_pgd(dis) == pytest.approx(0.4)


def test_compute_peak_abs_rejects_nonfinite_values() -> None:
    with pytest.raises(ValueError, match="NaN or infinite"):
        compute_peak_abs(np.array([0.0, np.nan]))


def test_validate_time_series_detects_constant_dt() -> None:
    time = np.arange(0.0, 1.1, 0.1)
    values = np.sin(time)

    result = validate_time_series(time, values, name="acceleration")

    assert result.dt == pytest.approx(0.1)
    assert result.n_samples == time.size
    assert result.duration == pytest.approx(1.0)


def test_validate_time_series_fails_with_nan() -> None:
    time = np.array([0.0, 0.1, 0.2])
    values = np.array([1.0, np.nan, 2.0])

    with pytest.raises(ValueError, match="NaN or infinite"):
        validate_time_series(time, values)
