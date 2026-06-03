from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from filtering_effect.replication.h5_diagnostics import (
    build_signal_summary,
    compare_h5_metadata_with_master,
    resolve_single_h5_target,
)


def test_signal_summary_from_mock_arrays() -> None:
    time = np.array([0.0, 0.1, 0.2, 0.3])
    values = np.array([0.0, -1.0, 2.0, 0.5])
    signals = {
        "processed_N_acc": {
            "time": time,
            "values": values,
            "component": "N",
            "signal_type": "acc",
            "processing_state": "processed",
            "group": "Processed_data",
            "dataset": "N_acc",
            "unit_assumed": "m/s^2",
        }
    }
    summary = build_signal_summary(signals)
    row = summary.iloc[0]
    assert row["component"] == "N"
    assert row["n_samples"] == 4
    assert row["duration"] == pytest.approx(0.3)
    assert row["dt_median"] == pytest.approx(0.1)
    assert row["abs_max"] == pytest.approx(2.0)


def test_metadata_comparison_handles_missing_values() -> None:
    h5_metadata = {"metadata": {"EventID": "ev1", "StationID": "STA", "df": 100.0}}
    master_row = pd.Series({"EventID": "ev1", "StationID": np.nan, "Samp_Rate_Hz_": 100.0})
    comparison = compare_h5_metadata_with_master(h5_metadata, master_row)
    status_by_field = dict(zip(comparison["field"], comparison["status"], strict=False))
    assert status_by_field["EventID"] == "OK"
    assert status_by_field["StationID"] == "MISSING_MASTER"
    assert status_by_field["sampling_rate_hz"] == "OK"


def test_script_resolves_large_case_if_files_exist() -> None:
    master_path = Path("data") / "index" / "master_record_index.csv"
    large_path = Path("data") / "index" / "selected_large_case.csv"
    if not master_path.exists() or not large_path.exists():
        pytest.skip("Canonical data/index files are not available.")
    master = pd.read_csv(master_path, low_memory=False)
    large = pd.read_csv(large_path, low_memory=False)
    if large.empty or "h5_path" not in large or pd.isna(large.iloc[0]["h5_path"]):
        pytest.skip("Selected large case has no H5 path.")

    target = resolve_single_h5_target(
        master_df=master,
        selected_large_case_df=large,
        use_large_case=True,
    )
    assert target["record_id"]
    assert Path(target["h5_path"]).name.endswith(".h5")
