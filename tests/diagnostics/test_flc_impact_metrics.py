from __future__ import annotations

import numpy as np

from filtering_effect.replication.flc_impact_metrics import (
    compare_filter_gain,
    compute_usable_period_from_flc,
)


def test_compute_usable_period_from_flc() -> None:
    assert compute_usable_period_from_flc(0.2, factor=1.25) == 4.0


def test_compare_filter_gain_reports_differences() -> None:
    freq = np.logspace(-2, 2, 200)

    result = compare_filter_gain(
        freq,
        flc_a=0.1,
        flc_b=0.2,
        fhc=40.0,
        order=4,
        periods_for_gain_check_sec=[1, 2, 5],
    )

    row = result.iloc[0]
    assert row["max_abs_gain_difference"] > 0
    assert "gain_difference_at_period_5s" in result.columns


def test_compare_filter_gain_handles_invalid_values() -> None:
    result = compare_filter_gain(np.array([]), flc_a=np.nan, flc_b=0.2, fhc=40.0, order=4)

    assert np.isnan(result.iloc[0]["max_abs_gain_difference"])
