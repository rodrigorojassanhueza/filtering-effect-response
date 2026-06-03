from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest

from filtering_effect.config import load_yaml_config
from filtering_effect.io.h5_reader import inspect_h5_file, list_h5_files


def test_inspect_one_h5_if_available() -> None:
    paths = load_yaml_config(Path("config") / "paths.yaml")
    defaults = load_yaml_config(Path("config") / "defaults.yaml")
    files = list_h5_files(paths["source_records_dir"], max_files=1)
    if files.empty:
        pytest.skip("No H5 files found in configured Records directory.")

    h5_config = dict(defaults["h5"])
    h5_config["component_labels"] = defaults["flatfiles"]["component_labels"]
    row = inspect_h5_file(files.iloc[0]["h5_path"], h5_config=h5_config)
    assert row["h5_path"]
    assert "has_metadata" in row
    assert "error" in row


def test_inspect_h5_infers_dt_from_n_by_2_dataset(tmp_path: Path) -> None:
    path = tmp_path / "synthetic.h5"
    time = np.array([0.0, 0.05, 0.10, 0.15])
    values = np.array([0.0, 1.0, -1.0, 0.5])
    with h5py.File(path, "w") as h5:
        h5.create_group("metadata")
        group = h5.create_group("Processed_data")
        group.create_dataset("N_acc", data=np.column_stack([time, values]))

    defaults = load_yaml_config(Path("config") / "defaults.yaml")
    h5_config = dict(defaults["h5"])
    h5_config["component_labels"] = defaults["flatfiles"]["component_labels"]
    row = inspect_h5_file(path, h5_config=h5_config)

    assert row["dt"] == pytest.approx(0.05)
    assert row["df"] == pytest.approx(20.0)
