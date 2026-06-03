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

from filtering_effect.core.database.selection import select_large_case, select_pilot_records
from filtering_effect.core.database.summaries import create_markdown_report


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Selectiona case grande and pilot 100."))
    args = parser.parse_args()
    config = load_config_from_args(args)
    master_csv = data_index_path(config, "master_record_index")
    if not master_csv.exists():
        raise FileNotFoundError(f"Missing master record index: {master_csv}")

    master = pd.read_csv(master_csv, low_memory=False)
    pilot_cfg = config["selection"]["pilot_100"]
    large = select_large_case(master, config)
    pilot = select_pilot_records(master, config, n=pilot_cfg["pilot_n_records"])

    large_csv = data_index_path(config, "selected_large_case")
    pilot_csv = data_index_path(config, "selected_pilot_100")
    large.to_csv(large_csv, index=False)
    pilot.to_csv(pilot_csv, index=False)

    summary = {
        "master_records": len(master),
        "selected_large_case": len(large),
        "selected_pilot_records": len(pilot),
        "large_case_warnings": large.attrs.get("warnings", []),
        "pilot_warnings": pilot.attrs.get("warnings", []),
        "selected_large_case_csv": str(large_csv),
        "selected_pilot_100_csv": str(pilot_csv),
    }
    report_path = output_report_path(config, "selection_report")
    create_markdown_report("Selection of records", {"Summary": summary}, report_path)

    save_run_metadata(
        script_file=__file__,
        config=config,
        records_processed=len(pilot),
        input_paths=[master_csv],
    )

    print(f"Case grande selected: {len(large)}")
    print(f"Records pilot selected: {len(pilot)}")
    print(f"Case grande: {large_csv}")
    print(f"Pilot 100: {pilot_csv}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
