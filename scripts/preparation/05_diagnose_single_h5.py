from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, data_index_path, load_config_from_args, save_direct_run_artifacts

from filtering_effect.io.h5_reader import get_h5_record_summary, read_all_available_signals
from filtering_effect.io.paths import assert_not_inside_source
from filtering_effect.io.waveform_plots import (
    plot_processed_velocity_displacement,
    plot_raw_vs_processed_acceleration,
    plot_windows_over_acceleration,
)
from filtering_effect.replication.h5_diagnostics import (
    build_signal_summary,
    collect_missing_signal_warnings,
    collect_signal_summary_warnings,
    compare_h5_metadata_with_master,
    resolve_single_h5_target,
    sanitize_label,
    write_diagnostic_report,
    write_metadata_json,
)


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Diagnostica un H5 individual."))
    parser.add_argument("--record-id", default=None)
    parser.add_argument("--h5-path", default=None)
    parser.add_argument("--use-large-case", action="store_true")
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config_from_args(args)
    paths = config["paths"]
    defaults = config["defaults"]
    diagnostics_cfg = defaults["diagnostics"]
    h5_config = _build_h5_config(defaults)

    master_csv = data_index_path(config, "master_record_index")
    selected_large_csv = data_index_path(config, "selected_large_case")
    master_df = pd.read_csv(master_csv, low_memory=False) if master_csv.exists() else pd.DataFrame()
    selected_large_df = (
        pd.read_csv(selected_large_csv, low_memory=False) if selected_large_csv.exists() else pd.DataFrame()
    )

    use_large_case = args.use_large_case or (args.record_id is None and args.h5_path is None)
    target = resolve_single_h5_target(
        master_df=master_df,
        selected_large_case_df=selected_large_df,
        record_id=args.record_id,
        h5_path=args.h5_path,
        use_large_case=use_large_case,
    )
    h5_path = Path(target["h5_path"])
    if not h5_path.exists():
        raise FileNotFoundError(f"H5 file not found: {h5_path}")

    base_output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else Path(paths["outputs_dir"]) / diagnostics_cfg["single_record_output_dir_name"]
    )
    assert_not_inside_source(base_output_dir, paths["source_dataset_root"])
    case_dir = base_output_dir / sanitize_label(target["target_label"])
    case_dir.mkdir(parents=True, exist_ok=True)

    run_datetime = datetime.now().astimezone()
    h5_summary = get_h5_record_summary(h5_path, h5_config=h5_config)
    metadata = dict(h5_summary["metadata"])
    metadata["_diagnostics_config"] = diagnostics_cfg
    metadata["_component_labels"] = defaults["flatfiles"]["component_labels"]
    signals = read_all_available_signals(h5_path, h5_config=h5_config)
    signal_summary = build_signal_summary(signals)
    warnings = [
        *target.get("warnings", []),
        *h5_summary.get("warnings", []),
        *collect_missing_signal_warnings(signals, h5_config),
        *collect_signal_summary_warnings(signal_summary, diagnostics_cfg),
    ]
    if h5_summary.get("error"):
        warnings.append(str(h5_summary["error"]))

    comparison = compare_h5_metadata_with_master(
        h5_summary,
        target.get("master_row"),
        comparison_config=diagnostics_cfg["metadata_comparison"],
    )

    metadata_json = dict(h5_summary)
    metadata_json["metadata"] = metadata
    write_metadata_json(metadata_json, case_dir / "metadata_h5.json")
    signal_summary.to_csv(case_dir / "signal_summary.csv", index=False)
    comparison.to_csv(case_dir / "metadata_comparison.csv", index=False)

    figure_paths = _make_figures(case_dir, signals, metadata)
    write_diagnostic_report(
        output_path=case_dir / "diagnostic_report.md",
        record_id=str(target["record_id"]),
        h5_path=h5_path,
        run_datetime=run_datetime,
        metadata=metadata,
        signal_summary=signal_summary,
        comparison=comparison,
        warnings=warnings,
        figures=[path.name for path in figure_paths],
    )

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=case_dir,
        records_processed=1,
        input_paths=[master_csv, selected_large_csv, h5_path],
    )

    print(f"RecordID/H5: {target['record_id']}")
    print(f"H5: {h5_path}")
    print(f"Output: {case_dir}")
    print(f"Signals summarized: {len(signal_summary)}")
    print(f"Warnings: {len(warnings)}")


def _build_h5_config(defaults: dict) -> dict:
    h5_config = dict(defaults["h5"])
    h5_config["component_labels"] = defaults["flatfiles"]["component_labels"]
    h5_config["signal_units_assumed"] = defaults["diagnostics"]["signal_units_assumed"]
    return h5_config


def _make_figures(case_dir: Path, signals: dict, metadata: dict) -> list[Path]:
    figure_specs = [
        (
            plot_raw_vs_processed_acceleration,
            "fig_acc_raw_vs_processed.png",
            "fig_acc_raw_vs_processed.pdf",
        ),
        (
            plot_processed_velocity_displacement,
            "fig_processed_vel_dis.png",
            "fig_processed_vel_dis.pdf",
        ),
        (
            plot_windows_over_acceleration,
            "fig_windows_over_acceleration.png",
            "fig_windows_over_acceleration.pdf",
        ),
    ]
    generated: list[Path] = []
    for plotter, png_name, pdf_name in figure_specs:
        png = case_dir / png_name
        pdf = case_dir / pdf_name
        plotter(signals, metadata, png, pdf)
        generated.extend([png, pdf])
    return generated


if __name__ == "__main__":
    main()
