from __future__ import annotations

import os
from pathlib import Path

from filtering_effect.config import load_yaml_config


def test_paths_yaml_can_be_read() -> None:
    config = load_yaml_config(Path("config") / "paths.yaml")
    assert "project_root" in config
    assert "source_dataset_root" in config


def test_project_and_source_are_different() -> None:
    config = load_yaml_config(Path("config") / "paths.yaml")
    assert Path(config["project_root"]) != Path(config["source_dataset_root"])


def test_outputs_dir_inside_project() -> None:
    config = load_yaml_config(Path("config") / "paths.yaml")
    project_root = os.path.normcase(os.path.abspath(config["project_root"]))
    outputs_dir = os.path.normcase(os.path.abspath(config["outputs_dir"]))
    assert os.path.commonpath([project_root, outputs_dir]) == project_root


def test_data_index_dir_uses_canonical_data_index_path() -> None:
    config = load_yaml_config(Path("config") / "paths.yaml")
    project_root = os.path.normcase(os.path.abspath(config["project_root"]))
    data_index_dir = os.path.normcase(os.path.abspath(config["data_index_dir"]))
    expected = os.path.normcase(os.path.abspath(Path(config["project_root"]) / "data" / "index"))
    assert data_index_dir == expected
    assert os.path.commonpath([project_root, data_index_dir]) == project_root
