"""Create final conclusion figures for the f_lc diagnostic block."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts

from filtering_effect.io.flc_conclusion_figures import write_conclusion_figures
from filtering_effect.replication.flc_conclusion_summary import (
    build_figure_manifest,
    copy_input_data_tables,
    load_conclusion_inputs,
    select_representstive_cases,
    write_captions,
    write_conclusion_report,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final f_lc conclusion figures.")
    parser.add_argument("--audit-review-dir", default="outputs/05_integrated_processing_audit_review")
    parser.add_argument("--integrated-audit-dir", default="outputs/04_integrated_processing_audit")
    parser.add_argument("--output-dir", default="outputs/06_flc_conclusion_figures")
    parser.add_argument(
        "--include-record-ids",
        nargs="*",
        default=["chRID000098", "chRID000250", "chRID000253", "chRID000196"],
        help="Record IDs to prefer when selecting representstive examples.",
    )
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    audit_review_dir = _resolve_project_path(args.audit_review_dir)
    integrated_audit_dir = _resolve_project_path(args.integrated_audit_dir)
    output_dir = _resolve_project_path(args.output_dir)
    for folder in ["png", "pdf", "svg", "data", "captions"]:
        (output_dir / folder).mkdir(parents=True, exist_ok=True)

    inputs = load_conclusion_inputs(audit_review_dir, integrated_audit_dir)
    cases = select_representstive_cases(inputs, include_record_ids=args.include_record_ids)
    copy_input_data_tables(inputs, output_dir / "data")

    figure_paths = write_conclusion_figures(
        inputs=inputs,
        cases=cases,
        config=config,
        output_dir=output_dir,
    )
    manifest = build_figure_manifest(figure_paths, output_dir)
    manifest_path = output_dir / "figure_manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    write_captions(output_dir, manifest)
    write_conclusion_report(output_dir, inputs, manifest, cases)

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=inputs.component_table["RecordID"].nunique() if not inputs.component_table.empty else 0,
        input_paths=[
            audit_review_dir / "review_component_table.csv",
            audit_review_dir / "review_final_decision_table.csv",
            integrated_audit_dir / "selected_records_for_integrated_processing_audit.csv",
        ],
    )
    print(f"Output: {output_dir}")
    print(f"Figures: {len(figure_paths)}")
    print(f"Representative cases: {cases}")


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
