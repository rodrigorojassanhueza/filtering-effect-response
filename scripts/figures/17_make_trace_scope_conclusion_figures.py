"""Create trace-scope conclusion figures, captions and manifest."""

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
from filtering_effect.io.trace_scope_conclusion_plots import write_trace_scope_conclusion_figures
from filtering_effect.replication.trace_scope_audit import build_trace_scope_figure_contexts


DEFAULT_RECORD_IDS = ["chRID000250", "chRID000253", "chRID000098", "chRID000196"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate clean trace-scope conclusion figures.")
    parser.add_argument("--record-ids", nargs="*", default=None)
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--audit-review-dir", default="outputs/05_integrated_processing_audit_review")
    parser.add_argument("--trace-scope-output-dir", default="outputs/07_trace_scope_audit")
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _resolve_project_path(args.trace_scope_output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    master_path = _resolve_project_path(args.master_index)
    audit_review_dir = _resolve_project_path(args.audit_review_dir)

    record_ids = _record_ids_from_args_or_existing(args.record_ids, output_dir)
    master_df = pd.read_csv(master_path, low_memory=False)
    review_table = _optional_csv(audit_review_dir / "review_final_decision_table.csv")
    summary_df, metrics_df, contexts = build_trace_scope_figure_contexts(
        [str(value) for value in record_ids],
        master_df,
        config,
        review_component_table=review_table,
    )

    plot_debug = _optional_csv(output_dir / "plot_debug" / "trace_scope_plot_debug_summary.csv")
    overlap = _optional_csv(output_dir / "plot_debug" / "trace_scope_curve_overlap_summary.csv")
    figure_root = output_dir / "conclusion_figures"
    manifest = write_trace_scope_conclusion_figures(
        figure_root,
        contexts,
        summary_df,
        metrics_df,
        plot_debug_df=plot_debug,
        overlap_df=overlap,
    )

    print(f"Output: {figure_root}")
    print(f"Figures: {len(manifest)}")
    print(f"Manifest: {figure_root / 'trace_scope_figure_manifest.csv'}")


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
