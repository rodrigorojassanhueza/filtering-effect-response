from __future__ import annotations

import argparse
import pandas as pd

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

from filtering_effect.io.flatfiles import read_records_flatfile
from filtering_effect.core.database.inventory import build_master_record_index, summarize_master_index
from filtering_effect.core.database.summaries import create_markdown_report


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Construye master_record_index.csv."))
    args = parser.parse_args()
    config = load_config_from_args(args)
    paths = config["paths"]
    flat_cfg = config["defaults"]["flatfiles"]

    records = read_records_flatfile(
        paths["records_flatfile"],
        missing_value=flat_cfg["missing_value_code"],
        vector_columns=flat_cfg["vector_columns"],
    )
    h5_csv = data_index_path(config, "h5_file_index")
    h5_index = pd.read_csv(h5_csv) if h5_csv.exists() else pd.DataFrame()
    master = build_master_record_index(records, h5_index)

    output_csv = data_index_path(config, "master_record_index")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    master.to_csv(output_csv, index=False)

    summary = summarize_master_index(master)
    summary["h5_index_input"] = str(h5_csv)
    summary["output_csv"] = str(output_csv)
    report_path = output_report_path(config, "master_index_report")
    create_markdown_report("Master Record Index", {"Summary": summary}, report_path)

    save_run_metadata(
        script_file=__file__,
        config=config,
        records_processed=len(master),
        input_paths=[paths["records_flatfile"], h5_csv],
    )

    print(f"Records master: {summary['n_records']}")
    print(f"Records with H5: {summary['n_records_with_h5']}")
    print(f"Records without H5: {summary['n_records_without_h5']}")
    print(f"Index: {output_csv}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
