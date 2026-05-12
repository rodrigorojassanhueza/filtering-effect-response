from __future__ import annotations

import argparse

from _common import add_config_arguments, load_config_from_args, output_report_path, save_run_metadata

from efecto_filtrado.io.flatfiles import load_all_flatfiles
from efecto_filtrado.metadata.inventory import build_flatfile_inventory
from efecto_filtrado.metadata.summaries import write_inventory_report


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Construye inventario de flatfiles."))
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
    print(f"Registros: {summary['n_records']}")
    print(f"Registros Mw >= 7: {summary['records_mw_ge_7']}")
    print(f"Registros por TectonicType: {summary['records_by_tectonic_type']}")
    print(f"Registros con LowFrec_Filter_Hz_: {summary['records_with_low_frequency_filter']}")
    print(f"Registros con PSa N parseado: {summary['records_with_psa_n_parsed']}")
    print(f"Registros con PSa E parseado: {summary['records_with_psa_e_parsed']}")
    print(f"Registros con PSa Z parseado: {summary['records_with_psa_z_parsed']}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
