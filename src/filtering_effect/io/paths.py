"""Utilities for converting and validating project paths."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from filtering_effect.config import load_yaml_config


def load_paths_config(path: str | Path) -> dict[str, Any]:
    """Load the paths YAML file."""
    return load_yaml_config(path)


def as_path(value: str | Path) -> Path:
    """Convert to YAML path value into to pathlib Path."""
    return Path(value)


def ensure_directory(path: str | Path) -> Path:
    """Create to directory if needed and return it as Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def assert_not_inside_source(output_path: str | Path, source_dataset_root: str | Path) -> None:
    """Raise if an output path would be written inside the read-only dataset root."""
    output_abs = _norm_abs(output_path)
    source_abs = _norm_abs(source_dataset_root)
    try:
        common = os.path.commonpath([output_abs, source_abs])
    except ValueError:
        return
    if common == source_abs:
        raise ValueError(
            f"Refusing to write inside source_dataset_root: {output_path}"
        )


def assert_project_separate_from_source(paths_config: dict[str, Any]) -> None:
    """Validate that the project root is not the source dataset root."""
    project_root = _norm_abs(paths_config["project_root"])
    source_root = _norm_abs(paths_config["source_dataset_root"])
    if project_root == source_root:
        raise ValueError("project_root and source_dataset_root must be different.")


def ensure_project_output_dirs(
    paths_config: dict[str, Any],
    defaults_config: dict[str, Any] | None = None,
) -> None:
    """Create project output directories after read-only source checks."""
    assert_project_separate_from_source(paths_config)
    source_root = paths_config["source_dataset_root"]
    outputs_dir = Path(paths_config["outputs_dir"])
    data_index_dir = Path(paths_config["data_index_dir"])
    assert_not_inside_source(outputs_dir, source_root)
    assert_not_inside_source(data_index_dir, source_root)

    ensure_directory(outputs_dir)
    ensure_directory(data_index_dir)
    for name in ["inventory", "h5_inspection", "selection", "logs", "reports", "run_configs"]:
        ensure_directory(outputs_dir / name)


def require_existing_paths(paths: dict[str, str | Path]) -> list[str]:
    """Return missing paths from a mapping of label to path."""
    missing: list[str] = []
    for label, raw_path in paths.items():
        if not Path(raw_path).exists():
            missing.append(f"{label}: {raw_path}")
    return missing


def _norm_abs(path: str | Path) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))
