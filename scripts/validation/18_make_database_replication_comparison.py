"""Create final comparison against database-provided processed time signals."""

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

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io.database_replication_plots import write_database_replication_figures
from filtering_effect.replication.h5_signal_availability import build_per_h5_availability
from filtering_effect.replication.database_replication_comparison import (
    attach_database_time_common_reprocessing,
    build_database_replication_comparison,
    write_database_replication_report,
    write_database_replication_tables,
)
from filtering_effect.replication.trace_scope_audit import build_trace_scope_figure_contexts


DEFAULT_RECORD_IDS = ["chRID000250", "chRID000253", "chRID000098", "chRID000196"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate final database replication comparison using H5 Processed_data time signals."
    )
    parser.add_argument("--record-ids", nargs="*", default=None)
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--availability-summary", default="data/index/h5_signal_availability_summary.csv")
    parser.add_argument("--audit-review-dir", default="outputs/05_integrated_processing_audit_review")
    parser.add_argument("--trace-scope-output-dir", default="outputs/07_trace_scope_audit")
    parser.add_argument("--output-dir", default="outputs/08_database_replication_comparison")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument(
        "--min-database-pga-g",
        type=float,
        default=0.1,
        help="Minimum database-reported PGA_g_<component> required for final comparison eligibility.",
    )
    parser.add_argument(
        "--use-trace-scope-records",
        action="store_true",
        help="Use the RecordIDs already present in trace_scope_summary.csv instead of selecting by availability and PGA.",
    )
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    master_path = _resolve_project_path(args.master_index)
    availability_path = _resolve_project_path(args.availability_summary)
    trace_scope_dir = _resolve_project_path(args.trace_scope_output_dir)
    audit_review_dir = _resolve_project_path(args.audit_review_dir)

    master_df = pd.read_csv(master_path, low_memory=False)
    record_ids = _record_ids_from_args_or_selection(
        args.record_ids,
        trace_scope_dir,
        master_df,
        availability_path,
        min_database_pga_g=args.min_database_pga_g,
        max_records=args.max_records,
        use_trace_scope_records=args.use_trace_scope_records,
    )
    review_table = _optional_csv(audit_review_dir / "review_final_decision_table.csv")
    summary_df, trace_scope_metrics_df, contexts = build_trace_scope_figure_contexts(
        [str(value) for value in record_ids],
        master_df,
        config,
        review_component_table=review_table,
    )
    contexts = attach_database_time_common_reprocessing(contexts, config)

    data_dir = output_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(data_dir / "trace_scope_summary_used.csv", index=False)
    trace_scope_metrics_df.to_csv(data_dir / "trace_scope_component_metrics_used.csv", index=False)

    tables = build_database_replication_comparison(contexts, summary_df, min_database_pga_g=args.min_database_pga_g)
    table_paths = write_database_replication_tables(output_dir, tables)
    report_path = write_database_replication_report(
        output_dir,
        tables,
        input_files=[
            master_path,
            availability_path,
            trace_scope_dir / "trace_scope_summary.csv",
            trace_scope_dir / "trace_scope_component_metrics.csv",
        ],
    )
    manifest = write_database_replication_figures(output_dir, contexts, tables)

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(record_ids),
        input_paths=[master_path, trace_scope_dir / "trace_scope_summary.csv"],
    )

    print(f"Output: {output_dir}")
    print(f"Tables: {len(table_paths)}")
    print(f"Figures: {len(manifest)}")
    print(f"Report: {report_path}")
    print(f"Manifest: {output_dir / 'database_replication_figure_manifest.csv'}")


def _record_ids_from_args_or_selection(
    values: list[str] | None,
    trace_scope_dir: Path,
    master_df: pd.DataFrame,
    availability_path: Path,
    *,
    min_database_pga_g: float,
    max_records: int | None,
    use_trace_scope_records: bool,
) -> list[str]:
    if values:
        return [str(value) for value in values]
    if not use_trace_scope_records:
        selected = _select_records_by_availability_and_pga(
            master_df,
            availability_path,
            min_database_pga_g=min_database_pga_g,
            max_records=max_records,
        )
        if selected:
            return selected
    summary_path = trace_scope_dir / "trace_scope_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path, usecols=["RecordID"])
        record_ids = [str(value) for value in summary["RecordID"].dropna().unique()]
        if record_ids:
            return record_ids
    return DEFAULT_RECORD_IDS


def _select_records_by_availability_and_pga(
    master_df: pd.DataFrame,
    availability_path: Path,
    *,
    min_database_pga_g: float,
    max_records: int | None,
) -> list[str]:
    if master_df.empty or not availability_path.exists():
        return []
    availability = pd.read_csv(availability_path, low_memory=False)
    per_h5 = build_per_h5_availability(availability)
    if per_h5.empty:
        return []
    master = master_df.copy()
    per = per_h5.copy()
    master["_h5_filename_key"] = master.get("h5_filename", pd.Series(index=master.index)).astype(str)
    per["_h5_filename_key"] = per["h5_filename"].astype(str)
    merged = master.merge(per, how="inner", on="_h5_filename_key", suffixes=("", "_availability"))
    required = ["processed_acc_complete", "processed_vel_complete", "processed_dis_complete"]
    if not set(required).issubset(merged.columns):
        return []
    for column in ["PGA_g_N", "PGA_g_E", "PGA_g_Z"]:
        merged[column] = pd.to_numeric(merged.get(column), errors="coerce")
    merged["max_database_pga_g"] = merged[["PGA_g_N", "PGA_g_E", "PGA_g_Z"]].max(axis=1)
    eligible = merged[
        merged["processed_acc_complete"].astype(bool)
        & merged["processed_vel_complete"].astype(bool)
        & merged["processed_dis_complete"].astype(bool)
        & (merged["max_database_pga_g"] >= float(min_database_pga_g))
    ].copy()
    if eligible.empty:
        return []
    eligible = eligible.sort_values(["max_database_pga_g", "Mw"], ascending=[False, False], na_position="last")
    if max_records is not None and max_records > 0:
        eligible = eligible.head(int(max_records))
    return [str(value) for value in eligible["RecordID"].dropna().unique()]


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


if __name__ == "__main__":
    main()
