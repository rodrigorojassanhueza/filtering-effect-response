"""Shared CLI utilities shared by the scripts executable."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
from pathlib import Path
import platform
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from filtering_effect.config import load_project_config, save_effective_config, write_run_artifacts  # noqa: E402
from filtering_effect.core.runtime import input_file_metadata, safe_user  # noqa: E402
from filtering_effect.io.paths import ensure_project_output_dirs  # noqa: E402


def add_config_arguments(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Add standard configuration arguments to a script parser."""
    parser.add_argument("--paths-config", default="config/paths.yaml")
    parser.add_argument("--processing-config", default="config/processing_bastias.yaml")
    parser.add_argument("--selection-config", default="config/selection.yaml")
    parser.add_argument("--defaults-config", default="config/defaults.yaml")
    parser.add_argument("--structural-config", default="config/structural_response.yaml")
    parser.add_argument("--logging-config", default="config/logging.yaml")
    return parser


def load_config_from_args(args: argparse.Namespace) -> dict[str, Any]:
    """Load all project config files from argparse arguments."""
    config = load_project_config(
        paths_yaml=_resolve_arg_path(args.paths_config),
        processing_yaml=_resolve_arg_path(args.processing_config),
        selection_yaml=_resolve_arg_path(args.selection_config),
        defaults_yaml=_resolve_arg_path(args.defaults_config),
        structural_yaml=_resolve_arg_path(args.structural_config),
        logging_yaml=_resolve_arg_path(args.logging_config),
    )
    ensure_project_output_dirs(config["paths"], config["defaults"])
    return config


def data_index_path(config: dict[str, Any], key: str) -> Path:
    """Return the configured data_index output path."""
    filename = config["defaults"]["data_index"][key]
    return Path(config["paths"]["data_index_dir"]) / filename


def output_report_path(config: dict[str, Any], key: str) -> Path:
    """Return the configured Markdown report path below outputs."""
    relative = config["defaults"]["outputs"][key]
    return Path(config["paths"]["outputs_dir"]) / relative


def save_run_metadata(
    *,
    script_file: str,
    config: dict[str, Any],
    records_processed: int | None,
    input_paths: list[str | Path],
) -> Path:
    """Write run metadata and effective config for a script."""
    config_inputs = [Path(path) for path in config.get("config_files", {}).values()]
    return write_run_artifacts(
        script_name=Path(script_file).name,
        config=config,
        output_root=config["paths"]["outputs_dir"],
        project_root=config["paths"]["project_root"],
        records_processed=records_processed,
        input_paths=[*config_inputs, *input_paths],
    )


def save_direct_run_artifacts(
    *,
    script_file: str,
    config: dict[str, Any],
    output_dir: str | Path,
    records_processed: int | None,
    input_paths: list[str | Path],
) -> None:
    """Write effective config and run metadata directly in an output directory."""
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    save_effective_config(config, directory / "effective_config.yaml")
    config_inputs = [Path(path) for path in config.get("config_files", {}).values()]
    metadata = {
        "run_datetime_utc": datetime.now(UTC).isoformat(),
        "script": Path(script_file).name,
        "user": safe_user(),
        "system": platform.platform(),
        "hostname": platform.node(),
        "python_version": sys.version,
        "project_root": config["paths"]["project_root"],
        "outputs_dir": config["paths"]["outputs_dir"],
        "records_processed_or_inspected": records_processed,
        "input_files": input_file_metadata([*config_inputs, *input_paths]),
    }
    (directory / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def _resolve_arg_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
