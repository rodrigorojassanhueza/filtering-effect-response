from __future__ import annotations

from pathlib import Path

import pytest

from efecto_filtrado.config import load_yaml_config
from efecto_filtrado.io.h5_reader import inspect_h5_file, list_h5_files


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
