from __future__ import annotations

import numpy as np
import pytest

from filtering_effect.processing.windows import (
    get_windows_from_h5_metadata,
    slice_signal_by_time,
    validate_windows_against_time,
)


def test_windows_from_valid_metadata() -> None:
    metadata = {
        "NoiseStart": 0.0,
        "tP_rec": 2.0,
        "tS_rec": 5.0,
        "S_end": 10.0,
        "CodaStart": 10.0,
        "CodaEnd": 15.0,
    }
    windows = get_windows_from_h5_metadata(metadata)
    assert windows["noise"].duration == 2.0
    assert windows["s_wave"].start == 5.0


def test_windows_missing_metadata_raises() -> None:
    with pytest.raises(ValueError, match="Missing H5 window metadata"):
        get_windows_from_h5_metadata({"NoiseStart": 0.0})


def test_windows_outside_time_range_reports_warning() -> None:
    metadata = {
        "NoiseStart": 0.0,
        "tP_rec": 2.0,
        "tS_rec": 5.0,
        "S_end": 10.0,
        "CodaStart": 10.0,
        "CodaEnd": 15.0,
    }
    warnings = validate_windows_against_time(get_windows_from_h5_metadata(metadata), np.arange(0.0, 12.0, 0.1))
    assert any("outside record range" in warning for warning in warnings)


def test_windows_one_dt_past_time_range_allowed_with_tolerance() -> None:
    metadata = {
        "NoiseStart": 0.0,
        "tP_rec": 2.0,
        "tS_rec": 5.0,
        "S_end": 10.0,
        "CodaStart": 10.0,
        "CodaEnd": 12.0,
    }
    time = np.arange(0.0, 12.0, 0.1)
    warnings = validate_windows_against_time(
        get_windows_from_h5_metadata(metadata),
        time,
        tolerance=0.1,
    )
    assert not warnings


def test_slice_signal_by_time() -> None:
    time = np.arange(0.0, 10.0, 1.0)
    signal = time**2
    sliced_time, sliced_signal = slice_signal_by_time(time, signal, 2.0, 4.0)
    assert sliced_time.tolist() == [2.0, 3.0, 4.0]
    assert sliced_signal.tolist() == [4.0, 9.0, 16.0]
