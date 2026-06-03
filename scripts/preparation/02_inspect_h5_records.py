from __future__ import annotations

import argparse

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import (
    add_config_arguments,
    data_index_path,
    load_config_from_args,
    output_report_path,
    save_run_metadata,
)

from filtering_effect.io.h5_reader import build_h5_file_index, list_h5_files
from filtering_effect.core.database.summaries import create_markdown_report


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Inspecciona files H5."))
    parser.add_argument("--max-files", type=int, default=None)
    args = parser.parse_args()
    config = load_config_from_args(args)
    paths = config["paths"]
    h5_config = dict(config["defaults"]["h5"])
    h5_config["component_labels"] = config["defaults"]["flatfiles"]["component_labels"]

    listed = list_h5_files(paths["source_records_dir"], max_files=args.max_files)
    h5_index = build_h5_file_index(
        paths["source_records_dir"],
        max_files=args.max_files,
        h5_config=h5_config,
    )
    output_csv = data_index_path(config, "h5_file_index")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    h5_index.to_csv(output_csv, index=False)

    summary = {
        "h5_files_listed": int(len(listed)),
        "h5_files_inspected": int(len(h5_index)),
        "max_files_argument": args.max_files,
        "with_processed_data": int(h5_index["has_processed_data"].fillna(False).sum()) if not h5_index.empty else 0,
        "with_unprocessed_data": int(h5_index["has_unprocessed_data"].fillna(False).sum()) if not h5_index.empty else 0,
        "with_metadata": int(h5_index["has_metadata"].fillna(False).sum()) if not h5_index.empty else 0,
        "with_errors": int(h5_index["error"].fillna("").astype(str).ne("").sum()) if not h5_index.empty else 0,
        "output_csv": str(output_csv),
    }
    report_path = output_report_path(config, "h5_inspection_report")
    create_markdown_report("Inspeccion H5", {"Summary": summary}, report_path)

    save_run_metadata(
        script_file=__file__,
        config=config,
        records_processed=len(h5_index),
        input_paths=[paths["source_records_dir"]],
    )

    print(f"H5 listados: {summary['h5_files_listed']}")
    print(f"H5 inspeccionados: {summary['h5_files_inspected']}")
    print(f"Errores: {summary['with_errors']}")
    print(f"Index: {output_csv}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
