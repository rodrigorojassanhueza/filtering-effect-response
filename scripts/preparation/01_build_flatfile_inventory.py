from __future__ import annotations

import argparse

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, load_config_from_args, output_report_path, save_run_metadata

from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.core.database.inventory import build_flatfile_inventory
from filtering_effect.core.database.summaries import write_inventory_report


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Construye inventario of flatfiles."))
    args = parser.parse_args()
    config = load_config_from_args(args)
    paths = config["paths"]

    flatfiles = load_all_flatfiles(paths, config["defaults"])
    summary = build_flatfile_inventory(
        flatfiles["events"],
        flatfiles["stations"],
        flatfiles["records"],
    )
    report_path = output_report_path(config, "flatfile_inventory_report")
    write_inventory_report(summary, report_path)

    save_run_metadata(
        script_file=__file__,
        config=config,
        records_processed=summary["n_records"],
        input_paths=[paths["events_flatfile"], paths["records_flatfile"], paths["stations_flatfile"]],
    )

    print(f"Eventos: {summary['n_events']}")
    print(f"Estaciones: {summary['n_stations']}")
    print(f"Records: {summary['n_records']}")
    print(f"Records Mw >= 7: {summary['records_mw_ge_7']}")
    print(f"Records by TectonicType: {summary['records_by_tectonic_type']}")
    print(f"Records with LowFrec_Filter_Hz_: {summary['records_with_low_frequency_filter']}")
    print(f"Records with PSa N parseado: {summary['records_with_psa_n_parsed']}")
    print(f"Records with PSa E parseado: {summary['records_with_psa_e_parsed']}")
    print(f"Records with PSa Z parseado: {summary['records_with_psa_z_parsed']}")
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
