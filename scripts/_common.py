"""Utilidades compartidas por los scripts ejecutables."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from efecto_filtrado.config import load_project_config, write_run_artifacts  # noqa: E402
from efecto_filtrado.io.paths import ensure_project_output_dirs  # noqa: E402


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
    """Return a configured data_index output path."""
    filename = config["defaults"]["data_index"][key]
    return Path(config["paths"]["data_index_dir"]) / filename


def output_report_path(config: dict[str, Any], key: str) -> Path:
    """Return a configured Markdown report path below outputs."""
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


def _resolve_arg_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path
