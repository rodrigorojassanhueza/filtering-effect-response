"""Run the restricted top-PGA Milestone 3E.1 workflow end to end."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "26_hito_3e1_restricted_top_pga_workflow"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--skip-compatibility-search", action="store_true")
    parser.add_argument("--skip-error-diagnostics", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    logs_dir = output_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)

    steps = [
        ("01_inventory_restrictions", [sys.executable, "scripts/diagnostics/42_audit_h5_inconsistency_inventory.py"]),
        ("02_visual_checks_and_cutoffs", [sys.executable, "scripts/validation/37_regenerate_milestone_3e1_visual_checks.py"]),
    ]
    if not args.skip_compatibility_search:
        steps.append(("03_cutoff_compatibility_search", [sys.executable, "scripts/diagnostics/38_h5_compatibility_cutoff_search.py"]))
    steps.extend(
        [
            ("04_flc_selected_record_figures", [sys.executable, "scripts/figures/39_plot_flc_selected_records.py"]),
            ("05_fhc_selected_record_figures", [sys.executable, "scripts/figures/40_plot_fhc_selected_records.py"]),
        ]
    )
    if not args.skip_error_diagnostics:
        steps.append(("06_error_component_diagnostics", [sys.executable, "scripts/figures/41_plot_error_component_diagnostics.py"]))

    rows: list[dict[str, Any]] = []
    for index, (step_name, command) in enumerate(steps, start=1):
        started = datetime.now(UTC)
        start = time.monotonic()
        print(f"[{index}/{len(steps)}] {step_name}", flush=True)
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            text=True,
            encoding="utf-8",
            errors="replace",
            capture_output=True,
            check=False,
        )
        elapsed = round(time.monotonic() - start, 3)
        log_path = logs_dir / f"{step_name}.log"
        log_path.write_text(
            "\n".join(
                [
                    f"$ {' '.join(command)}",
                    f"started_utc={started.isoformat()}",
                    f"returncode={completed.returncode}",
                    f"elapsed_s={elapsed}",
                    "",
                    "## stdout",
                    completed.stdout,
                    "",
                    "## stderr",
                    completed.stderr,
                ]
            ),
            encoding="utf-8",
        )
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        rows.append(
            {
                "step": index,
                "step_name": step_name,
                "command": " ".join(command),
                "returncode": int(completed.returncode),
                "elapsed_s": elapsed,
                "log_path": str(log_path),
            }
        )
        pd.DataFrame(rows).to_csv(output_dir / "workflow_step_manifest.csv", index=False)
        if completed.returncode != 0:
            _write_summary(output_dir, failed_step=step_name)
            raise SystemExit(completed.returncode)

    _write_summary(output_dir, failed_step="")
    _write_readme(output_dir)
    print(f"Done. Workflow manifest written to: {output_dir}")


def _write_summary(output_dir: Path, *, failed_step: str) -> None:
    paths = {
        "selection": PROJECT_ROOT / "outputs/19_hito_3e_validation_closure/hito3e_visual_check_selection.csv",
        "restricted_exclusions": PROJECT_ROOT / "outputs/19_hito_3e_validation_closure/hito3e_visual_check_restricted_exclusions.csv",
        "cutoffs": PROJECT_ROOT / "outputs/19_hito_3e_validation_closure/hito3e_visual_check_cutoffs.csv",
        "flc_pairs": PROJECT_ROOT
        / "outputs/22_hito_3e1_flc_selected_record_figures/figures/csv/fig_flc_ours_vs_h5_selected_records.csv",
        "fhc_pairs": PROJECT_ROOT
        / "outputs/23_hito_3e1_fhc_selected_record_figures/figures/csv/fig_fhc_ours_vs_h5_selected_records.csv",
        "error_manifest": PROJECT_ROOT
        / "outputs/24_hito_3e1_error_component_diagnostics/error_component_diagnostics_manifest.csv",
    }
    rows = [{"metric": "workflow_status", "value": "FAILED" if failed_step else "OK"}]
    if failed_step:
        rows.append({"metric": "failed_step", "value": failed_step})
    if paths["selection"].exists():
        selection = pd.read_csv(paths["selection"])
        rows.extend(
            [
                {"metric": "selected_records", "value": int(len(selection))},
                {"metric": "selected_min_pga_g", "value": _safe_min(selection, "PGA_g_max")},
                {"metric": "selected_max_pga_g", "value": _safe_max(selection, "PGA_g_max")},
                {
                    "metric": "restricted_records_excluded_from_universe",
                    "value": int(selection["restricted_records_excluded_from_universe"].iloc[0])
                    if "restricted_records_excluded_from_universe" in selection and not selection.empty
                    else 0,
                },
            ]
        )
    if paths["restricted_exclusions"].exists():
        excluded = pd.read_csv(paths["restricted_exclusions"])
        rows.append({"metric": "restricted_excluded_records_in_selection_universe", "value": int(excluded["RecordID"].nunique())})
    if paths["cutoffs"].exists():
        cutoffs = pd.read_csv(paths["cutoffs"])
        rows.extend(
            [
                {"metric": "cutoff_components_total", "value": int(len(cutoffs))},
                {"metric": "cutoff_components_ok", "value": int(cutoffs["own_cutoff_status"].eq("OK").sum())},
                {"metric": "cutoff_components_failed", "value": int(cutoffs["own_cutoff_status"].ne("OK").sum())},
            ]
        )
    for key in ["flc_pairs", "fhc_pairs", "error_manifest"]:
        if paths[key].exists():
            rows.append({"metric": f"{key}_rows", "value": int(len(pd.read_csv(paths[key])))})
    pd.DataFrame(rows).to_csv(output_dir / "workflow_summary.csv", index=False)


def _write_readme(output_dir: Path) -> None:
    lines = [
        "# Output 26 — Flujo restringido top-PGA Milestone 3E.1",
        "",
        "Execution end-to-end of the flujo current using records of higher PGA and excluding listed records with restrictions critical.",
        "",
        "## Rule operational",
        "",
        "- Primero is updates `outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv`.",
        "- The selection top-PGA is reconstruye from `data/index/master_record_index.csv` with H5 existing, Mw>7 and `TectonicType` `Interface`/`Inslab`.",
        "- It excluye cualquier `RecordID` presente in `h5_cutoff_blocking_cases.csv` or `hito3e_records_excluded_or_requires_review.csv` before take the highest `PGA_g_max`.",
        "",
        "## Files",
        "",
        "- `workflow_step_manifest.csv`: commands ejecutados and times.",
        "- `workflow_summary.csv`: counts main of the flujo regenerated.",
        "- `logs/*.log`: stdout/stderr by step.",
    ]
    (output_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _safe_min(table: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(table[column], errors="coerce").dropna()
    return float(values.min()) if not values.empty else float("nan")


def _safe_max(table: pd.DataFrame, column: str) -> float:
    values = pd.to_numeric(table[column], errors="coerce").dropna()
    return float(values.max()) if not values.empty else float("nan")


if __name__ == "__main__":
    main()
