from __future__ import annotations

import numpy as np
import pytest

from filtering_effect.processing.arrivals import (
    classify_late_trigger_from_arias,
    resolve_h5_arrival_windows,
    select_taper_from_trigger,
)


def test_resolve_h5_arrival_windows_uses_h5_source() -> None:
    metadata = {
        "NoiseStart_h5": 1.0,
        "tP_rec_h5": 3.0,
        "tS_rec_h5": 8.0,
        "S_end_h5": 18.0,
        "CodaStart_h5": 21.0,
        "CodaEnd_h5": 31.0,
    }

    arrivals = resolve_h5_arrival_windows(metadata)

    assert arrivals.source == "h5_metadata"
    assert arrivals.p_arrival == 3.0
    assert arrivals.s_arrival == 8.0
    assert arrivals.p_duration == 5.0
    assert arrivals.s_duration == 10.0
    assert arrivals.noise_duration == 2.0
    assert arrivals.coda_duration == 10.0


def test_resolve_h5_arrival_windows_accepts_nested_metadata() -> None:
    arrivals = resolve_h5_arrival_windows(
        {
            "metadata": {
                "NoiseStart": 0.0,
                "tP_rec": 2.0,
                "tS_rec": 4.0,
                "S_end": 9.0,
                "CodaStart": 10.0,
                "CodaEnd": 16.0,
            }
        }
    )

    assert arrivals.noise_start == 0.0
    assert arrivals.status == "OK"


def test_resolve_h5_arrival_windows_rejects_missing_values() -> None:
    with pytest.raises(ValueError, match="Missing H5 arrival/window metadata"):
        resolve_h5_arrival_windows({"NoiseStart": 0.0, "tP_rec": 2.0})


def test_resolve_h5_arrival_windows_rejects_invalid_order() -> None:
    with pytest.raises(ValueError, match="not monotonically increasing"):
        resolve_h5_arrival_windows(
            {
                "NoiseStart": 0.0,
                "tP_rec": 5.0,
                "tS_rec": 4.0,
                "S_end": 9.0,
                "CodaStart": 10.0,
                "CodaEnd": 16.0,
            }
        )


def test_resolve_h5_arrival_windows_allows_coda_overlap_with_s_window() -> None:
    arrivals = resolve_h5_arrival_windows(
        {
            "NoiseStart": 0.0,
            "tP_rec": 1.0,
            "tS_rec": 4.6,
            "S_end": 18.0,
            "CodaStart": 17.5,
            "CodaEnd": 30.91,
        }
    )

    assert arrivals.status == "OK"
    assert arrivals.coda_duration == pytest.approx(13.41)


def test_late_trigger_classification_uses_arias_ratio() -> None:
    time = np.linspace(0.0, 100.0, 1001)
    acc = np.ones_like(time)
    acc[time <= 10.0] = 2.0

    trigger = classify_late_trigger_from_arias(time, acc)

    assert trigger.status == "LATE_TRIGGER"
    assert trigger.is_late_trigger is True
    assert trigger.ratio_d00_05_over_d05_95 < 0.05
    assert select_taper_from_trigger(trigger) == "cosine_5_percent"


def test_on_time_trigger_keeps_default_taper() -> None:
    time = np.linspace(0.0, 100.0, 1001)
    acc = np.zeros_like(time)
    acc[time >= 20.0] = 1.0

    trigger = classify_late_trigger_from_arias(time, acc)

    assert trigger.status == "ON_TIME_TRIGGER"
    assert trigger.is_late_trigger is False
    assert select_taper_from_trigger(trigger) == "none"
