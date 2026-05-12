from __future__ import annotations

import argparse
import pandas as pd

from _common import (
    add_config_arguments,
    data_index_path,
    load_config_from_args,
    output_report_path,
    save_run_metadata,
)

from efecto_filtrado.metadata.selection import select_large_case, select_pilot_records
from efecto_filtrado.metadata.summaries import create_markdown_report


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Selecciona caso grande y piloto 100."))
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
    create_markdown_report("Seleccion de registros", {"Resumen": summary}, report_path)

    save_run_metadata(
        script_file=__file__,
        config=config,
        records_processed=len(pilot),
        input_paths=[master_csv],
    )

    print(f"Caso grande seleccionado: {len(large)}")
    print(f"Registros piloto seleccionados: {len(pilot)}")
    print(f"Caso grande: {large_csv}")
    print(f"Piloto 100: {pilot_csv}")
    print(f"Reporte: {report_path}")


if __name__ == "__main__":
    main()
