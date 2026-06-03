"""Regenerate debugged trace-scope figures and curve diagnostics."""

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

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args
from filtering_effect.replication.trace_scope_audit import audit_trace_scope_records


DEFAULT_RECORD_IDS = ["chRID000250", "chRID000253", "chRID000098", "chRID000196"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Debug trace-scope figures without overwriting the original figures.")
    parser.add_argument("--record-ids", nargs="*", default=None)
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--audit-review-dir", default="outputs/05_integrated_processing_audit_review")
    parser.add_argument("--trace-scope-output-dir", default="outputs/07_trace_scope_audit")
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    master_path = _resolve_project_path(args.master_index)
    audit_review_dir = _resolve_project_path(args.audit_review_dir)
    output_dir = _resolve_project_path(args.trace_scope_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    record_ids = _record_ids_from_args_or_existing(args.record_ids, output_dir)
    master_df = pd.read_csv(master_path, low_memory=False)
    review_table = _optional_csv(audit_review_dir / "review_final_decision_table.csv")
    audit_trace_scope_records(
        [str(value) for value in record_ids],
        master_df,
        config,
        output_dir=None,
        review_component_table=review_table,
        debug_plots=True,
        debug_output_dir=output_dir,
    )

    print(f"Output: {output_dir}")
    print(f"Plot debug: {output_dir / 'plot_debug'}")
    print(f"Curve diagnostics: {output_dir / 'curve_diagnostics'}")
    print(f"Debugged figures v2: {output_dir / 'figures_debugged_v2'}")


def _record_ids_from_args_or_existing(values: list[str] | None, output_dir: Path) -> list[str]:
    if values:
        return [str(value) for value in values]
    summary_path = output_dir / "trace_scope_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path, usecols=["RecordID"])
        record_ids = [str(value) for value in summary["RecordID"].dropna().unique()]
        if record_ids:
            return record_ids
    return DEFAULT_RECORD_IDS


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


if __name__ == "__main__":
    main()
