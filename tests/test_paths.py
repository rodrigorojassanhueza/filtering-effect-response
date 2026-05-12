from __future__ import annotations

import os
from pathlib import Path

from efecto_filtrado.config import load_yaml_config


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
