"""Carga, validacion y registro de configuraciones del proyecto."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
import getpass
import json
from pathlib import Path
import platform
import sys
from typing import Any

import yaml


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return an empty dict for empty documents."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data or {}


def load_project_config(
    paths_yaml: str | Path = "config/paths.yaml",
    processing_yaml: str | Path = "config/processing_bastias.yaml",
    selection_yaml: str | Path = "config/selection.yaml",
    defaults_yaml: str | Path = "config/defaults.yaml",
    structural_yaml: str | Path = "config/structural_response.yaml",
    logging_yaml: str | Path = "config/logging.yaml",
) -> dict[str, Any]:
    """Load the project YAML files into a single namespaced dictionary."""
    files = {
        "paths": Path(paths_yaml),
        "processing": Path(processing_yaml),
        "selection": Path(selection_yaml),
        "defaults": Path(defaults_yaml),
        "structural": Path(structural_yaml),
        "logging": Path(logging_yaml),
    }
    config = {name: load_yaml_config(path) for name, path in files.items()}
    config["config_files"] = {name: str(path) for name, path in files.items()}
    return config


def validate_required_keys(config: Mapping[str, Any], required_keys: list[str]) -> None:
    """Validate that required dotted keys exist in a config mapping."""
    missing: list[str] = []
    for key in required_keys:
        current: Any = config
        for part in key.split("."):
            if not isinstance(current, Mapping) or part not in current:
                missing.append(key)
                break
            current = current[part]
    if missing:
        joined = ", ".join(missing)
        raise KeyError(f"Missing required configuration keys: {joined}")


def save_effective_config(config: Mapping[str, Any], output_path: str | Path) -> Path:
    """Write the effective configuration used by a script."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        yaml.safe_dump(_to_serializable(config), file, sort_keys=False, allow_unicode=True)
    return path


def write_run_artifacts(
    *,
    script_name: str,
    config: Mapping[str, Any],
    output_root: str | Path,
    project_root: str | Path,
    records_processed: int | None = None,
    input_paths: list[str | Path] | None = None,
) -> Path:
    """Save `effective_config.yaml` and `run_metadata.json` for one script run."""
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(output_root) / "run_configs" / f"{Path(script_name).stem}_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)

    save_effective_config(config, run_dir / "effective_config.yaml")

    metadata = {
        "run_datetime_utc": datetime.now(UTC).isoformat(),
        "script": script_name,
        "user": _safe_user(),
        "system": platform.platform(),
        "hostname": platform.node(),
        "python_version": sys.version,
        "project_root": str(project_root),
        "outputs_dir": str(output_root),
        "records_processed_or_inspected": records_processed,
        "input_files": _input_file_metadata(input_paths or []),
    }
    with (run_dir / "run_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, ensure_ascii=False, indent=2)
    return run_dir


def _input_file_metadata(input_paths: list[str | Path]) -> list[dict[str, Any]]:
    metadata: list[dict[str, Any]] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        item: dict[str, Any] = {"path": str(path)}
        try:
            stat = path.stat()
        except OSError as exc:
            item["error"] = str(exc)
        else:
            item["size_bytes"] = stat.st_size
            item["modified_time_utc"] = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat()
        metadata.append(item)
    return metadata


def _safe_user() -> str | None:
    try:
        return getpass.getuser()
    except OSError:
        return None


def _to_serializable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _to_serializable(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_serializable(item) for item in value]
    if isinstance(value, tuple):
        return [_to_serializable(item) for item in value]
    return value
