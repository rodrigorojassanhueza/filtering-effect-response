from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, data_index_path, load_config_from_args, save_run_metadata

from filtering_effect.io.paths import assert_not_inside_source
from filtering_effect.replication.h5_signal_availability import (
    build_h5_signal_availability_summary,
    build_large_case_alternatives,
    build_per_h5_availability,
    build_reference_record_status,
    maybe_update_selected_large_case,
    summarize_signal_availability,
    write_signal_availability_report,
)


def main() -> None:
    parser = add_config_arguments(
        argparse.ArgumentParser(description="Audita completitud of datasets of signals H5 ya indexados.")
    )
    parser.add_argument("--no-update-large-case", action="store_true")
    args = parser.parse_args()

    config = load_config_from_args(args)
    paths = config["paths"]
    defaults = config["defaults"]
    audit_config = defaults["h5_signal_availability"]
    h5_config = dict(defaults["h5"])
    h5_config["component_labels"] = defaults["flatfiles"]["component_labels"]

    h5_index_path = data_index_path(config, "h5_file_index")
    master_path = data_index_path(config, "master_record_index")
    selected_large_path = data_index_path(config, "selected_large_case")
    if not h5_index_path.exists():
        raise FileNotFoundError(f"Missing H5 index: {h5_index_path}")

    h5_index = pd.read_csv(h5_index_path, low_memory=False)
    master = pd.read_csv(master_path, low_memory=False) if master_path.exists() else pd.DataFrame()
    selected_large = (
        pd.read_csv(selected_large_path, low_memory=False) if selected_large_path.exists() else pd.DataFrame()
    )

    availability = build_h5_signal_availability_summary(h5_index, h5_config, audit_config)
    summary_path = Path(paths["data_index_dir"]) / audit_config["output_summary_csv"]
    assert_not_inside_source(summary_path, paths["source_dataset_root"])
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    availability.to_csv(summary_path, index=False)

    per_h5 = build_per_h5_availability(availability)
    alternatives = build_large_case_alternatives(per_h5, master)
    reference_status = build_reference_record_status(
        per_h5,
        master,
        audit_config.get("reference_record_ids", []),
    )
    alternatives_path = Path(paths["outputs_dir"]) / audit_config["large_case_alternatives_csv"]
    assert_not_inside_source(alternatives_path, paths["source_dataset_root"])
    alternatives_path.parent.mkdir(parents=True, exist_ok=True)
    alternatives.to_csv(alternatives_path, index=False)

    update_enabled = bool(audit_config.get("auto_update_selected_large_case", True)) and not args.no_update_large_case
    selected_was_updated = maybe_update_selected_large_case(
        selected_large_case_path=selected_large_path,
        selected_large_case=selected_large,
        per_h5=per_h5,
        alternatives=alternatives,
        enabled=update_enabled,
    )
    if selected_was_updated:
        selected_large = pd.read_csv(selected_large_path, low_memory=False)

    summary = summarize_signal_availability(availability)
    report_path = Path(paths["outputs_dir"]) / audit_config["report_path"]
    assert_not_inside_source(report_path, paths["source_dataset_root"])
    write_signal_availability_report(
        output_path=report_path,
        summary=summary,
        per_h5=per_h5,
        alternatives=alternatives,
        selected_large_case=selected_large,
        reference_status=reference_status,
        selected_was_updated=selected_was_updated,
    )

    save_run_metadata(
        script_file=__file__,
        config=config,
        records_processed=summary["n_h5_inspected"],
        input_paths=[h5_index_path, master_path, selected_large_path],
    )

    print(f"H5 inspeccionados: {summary['n_h5_inspected']}")
    print(f"CSV availability: {summary_path}")
    print(f"Report: {report_path}")
    print(f"Alternativas case grande: {alternatives_path}")
    print(f"selected_large_case updatesdo: {selected_was_updated}")
    print(f"Vel/dis complete: {summary['processed_vel_complete_percent']:.1f}% / {summary['processed_dis_complete_percent']:.1f}%")
    print(f"Vel/dis with algun placeholder: {summary['vel_dis_any_placeholder_percent']:.1f}%")


if __name__ == "__main__":
    main()
