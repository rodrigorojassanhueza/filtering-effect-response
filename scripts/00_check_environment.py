from __future__ import annotations

import argparse
import importlib
from pathlib import Path
import sys

from _common import add_config_arguments, load_config_from_args, save_run_metadata

from efecto_filtrado.config import validate_required_keys
from efecto_filtrado.io.paths import assert_not_inside_source, require_existing_paths


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Verifica entorno y rutas."))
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

    dependencies = ["numpy", "pandas", "scipy", "h5py", "yaml", "tqdm"]
    imported = {name: importlib.import_module(name).__name__ for name in dependencies}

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

    print(f"Python: {sys.version}")
    print(f"Project root: {Path(paths['project_root'])}")
    print(f"Source dataset root (read-only): {Path(paths['source_dataset_root'])}")
    print(f"Imported dependencies: {', '.join(imported)}")
    print(f"Run metadata: {run_dir}")
    print("Environment check passed.")


if __name__ == "__main__":
    main()
