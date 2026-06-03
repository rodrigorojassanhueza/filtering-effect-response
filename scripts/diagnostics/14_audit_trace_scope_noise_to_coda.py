"""Audit whether H5 processed traces use full record or NoiseStart-CodaEnd scope."""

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

from filtering_effect.replication.trace_scope_audit import audit_trace_scope_records, write_trace_scope_report


DEFAULT_RECORD_IDS = ["chRID000250", "chRID000253", "chRID000098", "chRID000196"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit full-record vs NoiseStart-CodaEnd trace scope.")
    parser.add_argument("--record-ids", nargs="*", default=DEFAULT_RECORD_IDS)
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--audit-review-dir", default="outputs/05_integrated_processing_audit_review")
    parser.add_argument("--output-dir", default="outputs/07_trace_scope_audit")
    parser.add_argument("--debug-plots", action="store_true", help="Generate curve diagnostics and debugged trace-scope figures.")
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    master_path = _resolve_project_path(args.master_index)
    audit_review_dir = _resolve_project_path(args.audit_review_dir)
    output_dir = _resolve_project_path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)

    master_df = pd.read_csv(master_path, low_memory=False)
    review_table = _optional_csv(audit_review_dir / "review_final_decision_table.csv")
    summary_df, metrics_df = audit_trace_scope_records(
        [str(value) for value in args.record_ids],
        master_df,
        config,
        output_dir=output_dir,
        review_component_table=review_table,
        debug_plots=bool(args.debug_plots),
        debug_output_dir=output_dir,
    )
    summary_path = output_dir / "trace_scope_summary.csv"
    metrics_path = output_dir / "trace_scope_component_metrics.csv"
    summary_df.to_csv(summary_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    report_path = write_trace_scope_report(output_dir, summary_df, metrics_df)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=summary_df["RecordID"].nunique() if not summary_df.empty else 0,
        input_paths=[master_path, audit_review_dir / "review_final_decision_table.csv"],
    )

    print(f"Output: {output_dir}")
    print(f"Summary: {summary_path}")
    print(f"Metrics: {metrics_path}")
    print(f"Report: {report_path}")
    if args.debug_plots:
        print(f"Plot debug: {output_dir / 'plot_debug'}")
        print(f"Debugged figures v2: {output_dir / 'figures_debugged_v2'}")


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


if __name__ == "__main__":
    main()
