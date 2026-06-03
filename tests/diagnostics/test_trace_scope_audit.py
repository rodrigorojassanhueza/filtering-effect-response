from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from filtering_effect.replication.trace_scope_audit import (
    compare_trace_lengths,
    rebase_window_metadata,
    select_best_trace_scope,
    trim_signal_noise_to_coda,
)


def test_trim_signal_noise_to_coda_rebases_time() -> None:
    time = np.arange(0.0, 10.1, 1.0)
    signal = 2.0 * time

    trimmed_time, trimmed_signal = trim_signal_noise_to_coda(time, signal, 2.0, 6.0, rebase_time=True)

    assert trimmed_time.tolist() == [0, 1, 2, 3, 4]
    assert trimmed_signal.tolist() == [4, 6, 8, 10, 12]


def test_rebase_window_metadata_shifts_absolute_times() -> None:
    metadata = {
        "NoiseStart": 10.0,
        "tP_rec": 12.0,
        "tS_rec": 20.0,
        "S_end": 30.0,
        "CodaStart": 35.0,
        "CodaEnd": 50.0,
        "Mw": 7.0,
    }

    rebased = rebase_window_metadata(metadata, 10.0)

    assert rebased["NoiseStart"] == pytest.approx(0.0)
    assert rebased["CodaEnd"] == pytest.approx(40.0)
    assert rebased["Mw"] == 7.0


def test_compare_trace_lengths_identifies_trimmed_length() -> None:
    raw_time = np.arange(0.0, 100.0, 0.5)
    processed_time = np.arange(0.0, 40.5, 0.5)

    result = compare_trace_lengths(raw_time, processed_time, 10.0, 50.0)

    assert result["processed_matches_full_raw_length"] is False
    assert result["processed_matches_noise_to_coda_length"] is True
    assert result["expected_n_noise_to_coda"] == 81
    assert result["processed_time_origin_appears_zero_based"] is True


def test_invalid_noise_to_coda_window_raises() -> None:
    time = np.arange(10.0)
    signal = np.ones_like(time)

    with pytest.raises(ValueError, match="positive duration"):
        trim_signal_noise_to_coda(time, signal, 5.0, 5.0)


def test_select_best_trace_scope_prefers_lower_rmse_then_higher_correlation() -> None:
    df = pd.DataFrame(
        [
            {"trace_scope": "full_record", "status": "OK", "rmse_acc": 0.10, "correlation_acc": 0.90},
            {"trace_scope": "noise_to_coda_trimmed", "status": "OK", "rmse_acc": 0.05, "correlation_acc": 0.70},
        ]
    )

    assert select_best_trace_scope(df) == "noise_to_coda_trimmed"

    tie = pd.DataFrame(
        [
            {"trace_scope": "full_record", "status": "OK", "rmse_acc": 0.05, "correlation_acc": 0.80},
            {"trace_scope": "noise_to_coda_trimmed", "status": "OK", "rmse_acc": 0.05, "correlation_acc": 0.95},
        ]
    )

    assert select_best_trace_scope(tie) == "noise_to_coda_trimmed"
