from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys
from typing import Any

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, load_config_from_args, save_run_metadata

from filtering_effect.config import validate_required_keys
from filtering_effect.io.paths import assert_not_inside_source, require_existing_paths


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Verifica entorno and paths."))
    args = parser.parse_args()
    config = load_config_from_args(args)
    paths = config["paths"]

    validate_required_keys(
        paths,
        [
            "project_root",
            "source_dataset_root",
            "source_data_dir",
            "source_records_dir",
            "events_flatfile",
            "records_flatfile",
            "stations_flatfile",
            "outputs_dir",
            "data_index_dir",
        ],
    )

    missing = require_existing_paths(
        {
            "paths.yaml": config["config_files"]["paths"],
            "events_flatfile": paths["events_flatfile"],
            "records_flatfile": paths["records_flatfile"],
            "stations_flatfile": paths["stations_flatfile"],
            "source_records_dir": paths["source_records_dir"],
        }
    )
    if missing:
        raise FileNotFoundError("Missing required paths:\n" + "\n".join(missing))

    assert_not_inside_source(paths["outputs_dir"], paths["source_dataset_root"])
    assert_not_inside_source(paths["data_index_dir"], paths["source_dataset_root"])

    dependencies = ["numpy", "pandas", "scipy", "h5py", "yaml", "matplotlib", "pytest", "tqdm"]
    imported = _import_dependencies(dependencies)
    package_import = importlib.import_module("filtering_effect")
    python_ok = sys.version_info >= (3, 13) and sys.version_info < (3, 14)

    run_dir = save_run_metadata(
        script_file=__file__,
        config=config,
        records_processed=0,
        input_paths=[
            paths["events_flatfile"],
            paths["records_flatfile"],
            paths["stations_flatfile"],
            paths["source_records_dir"],
        ],
    )

    print(f"Python executable: {sys.executable}")
    print(f"Python version: {sys.version}")
    if python_ok:
        print("Python version check: OK (expected Python 3.13.x; validated checkpoint: Python 3.13.9)")
    else:
        print(
            "Python version check: WARNING "
            f"(expected Python 3.13.x; active version is {sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro})"
        )
    print(f"Project root: {Path(paths['project_root'])}")
    print(f"Source dataset root (read-only): {Path(paths['source_dataset_root'])}")
    print(f"Imported dependencies: {', '.join(imported)}")
    print(f"Imported package: {package_import.__name__}")
    print(f"Run metadata: {run_dir}")
    print("Environment check passed.")


def _import_dependencies(dependencies: list[str]) -> dict[str, Any]:
    imported: dict[str, Any] = {}
    for name in dependencies:
        imported[name] = importlib.import_module(name).__name__
    return imported


if __name__ == "__main__":
    main()
