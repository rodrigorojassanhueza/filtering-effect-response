"""Document project outputs for traceability and isolation."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT


KNOWN_OUTPUT_DIRS = {
    "run_configs": {
        "milestone": "Milestone 0/Any",
        "category": "run_config_metadata",
        "status": "keep_do_not_move",
        "goal": "Preserve effective configurations for all runs.",
        "recommended_use": "Reference for reproducibility.",
        "do_not_use_for": "Primary processing input."
    },
    "00_run_configs": {
        "milestone": "Milestone 0/Any historical",
        "category": "run_config_metadata",
        "status": "keep_do_not_move_if_present",
        "goal": "Historical compatibility location for run configurations.",
        "recommended_use": "Historical reference.",
        "do_not_use_for": "New helper-based run metadata."
    },
    "01_h5_single_record_diagnostics": {
        "milestone": "Milestone 1",
        "category": "h5_diagnostics",
        "status": "diagnostic_only",
        "goal": "Verify correct reading of H5 structure for a single record.",
        "recommended_use": "Local visual inspection of H5 contents.",
        "do_not_use_for": "Milestone 3 intensity validation."
    },
    "01_h5_inspection": {
        "milestone": "Milestone 1",
        "category": "signal_availability",
        "status": "keep_historical_evidence",
        "goal": "Audit signal availability across all records.",
        "recommended_use": "Historical proof of signal inclusion/exclusion.",
        "do_not_use_for": "Milestone 3 processing."
    },
    "00_selection": {
        "milestone": "Milestone 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Store derived selection subsets (e.g., pilot 100).",
        "recommended_use": "Input configuration for batch processing.",
        "do_not_use_for": "N/A"
    },
    "02_bastias_single_record_processing": {
        "milestone": "Milestone 2",
        "category": "bastias_single_record_processing",
        "status": "diagnostic_only",
        "goal": "Diagnose baseline and filter effects on a single record.",
        "recommended_use": "Visual exploration of processing steps.",
        "do_not_use_for": "Formal Milestone 3 input."
    },
    "02_flc_multi_record_diagnostics": {
        "milestone": "Milestone 2.2",
        "category": "flc_diagnostic",
        "status": "keep_historical_evidence",
        "goal": "Audit f_lc differences between our SNR logic and H5 reported values.",
        "recommended_use": "Historical evidence of f_lc extraction consistency.",
        "do_not_use_for": "Milestone 3."
    },
    "03_flc_causal_diagnostics": {
        "milestone": "Milestone 2.3",
        "category": "flc_causal_diagnostic",
        "status": "keep_historical_evidence",
        "goal": "Ablation study to find the causal factors of f_lc differences.",
        "recommended_use": "Evidence for methodology decisions.",
        "do_not_use_for": "Milestone 3."
    },
    "04_integrated_processing_audit": {
        "milestone": "Milestone 2.4",
        "category": "integrated_processing_audit",
        "status": "keep_historical_evidence",
        "goal": "Audit integrated processing impact across 5 pilot records.",
        "recommended_use": "Historical evidence of processing differences.",
        "do_not_use_for": "Milestone 3."
    },
    "05_integrated_processing_audit_review": {
        "milestone": "Milestone 2.4R",
        "category": "audit_review",
        "status": "keep_historical_evidence",
        "goal": "Manual/tabular review of Milestone 2.4 audit.",
        "recommended_use": "Historical checklist of findings.",
        "do_not_use_for": "Milestone 3."
    },
    "02_flc_visual_casebook": {
        "milestone": "Milestone 2",
        "category": "flc_diagnostic",
        "status": "diagnostic_only",
        "goal": "Visual casebook for f_lc discrepancies.",
        "recommended_use": "Visual reference.",
        "do_not_use_for": "Milestone 3."
    },
    "06_flc_conclusion_figures": {
        "milestone": "Milestone 2.4F",
        "category": "conclusion_figures",
        "status": "keep_do_not_move",
        "goal": "Final presentation figures for the f_lc study block.",
        "recommended_use": "Publication and final presentation.",
        "do_not_use_for": "Milestone 3 input."
    },
    "07_trace_scope_audit": {
        "milestone": "Milestone 2.5",
        "category": "trace_scope_audit",
        "status": "keep_historical_evidence",
        "goal": "Audit the effect of processing the full record vs to noise-to-coda trimmed scope.",
        "recommended_use": "Evidence for using trace_scope=auto in Milestone 3.",
        "do_not_use_for": "Milestone 3 primary input."
    },
    "07_trace_scope_hito3_preparation": {
        "milestone": "Milestone 2.6A",
        "category": "hito3_preparation",
        "status": "keep_reference_only",
        "goal": "Test trace-scope logic before Milestone 3.",
        "recommended_use": "Reference for logic implementstion.",
        "do_not_use_for": "Milestone 3 results."
    },
    "09_hito_2_6b_kernel_check": {
        "milestone": "Milestone 2.6B",
        "category": "kernel_check",
        "status": "keep_reference_only",
        "goal": "Verify pure python kernels for intensity and spectra.",
        "recommended_use": "Reference of kernel behavior.",
        "do_not_use_for": "Milestone 3 formal results."
    },
    "10_project_structure_review": {
        "milestone": "Pre-Milestone 3",
        "category": "project_structure_review",
        "status": "cleanup_audit",
        "goal": "Review project structure before Milestone 3.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Milestone 3."
    },
    "10_project_cleanup_audit": {
        "milestone": "Pre-Milestone 3",
        "category": "cleanup_audit",
        "status": "keep_do_not_move",
        "goal": "Audit cleanup and documentation isolation.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Milestone 3."
    },
    "08_database_replication_comparison": {
        "milestone": "Milestone 2.5/2.6",
        "category": "database_replication_reference",
        "status": "keep_reference_only",
        "goal": "Final comparison between our reprocessing and the DB's Processed_data and flatfile PGA/PSa.",
        "recommended_use": "Historical evidence of capability to replicate the database processing.",
        "do_not_use_for": "Milestone 3 (this is NOT the formal intensity validation)."
    },
    "10_environment_audit": {
        "milestone": "Pre-Milestone 3",
        "category": "cleanup_audit",
        "status": "historical_reference",
        "goal": "Audit python environment dependencies.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Milestone 3."
    },
    "10_environment_python_version_update": {
        "milestone": "Pre-Milestone 3",
        "category": "cleanup_audit",
        "status": "historical_reference",
        "goal": "Update to Python 3.13.9.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Milestone 3."
    },
    "logs": {
        "milestone": "Any",
        "category": "unknown_needs_review",
        "status": "diagnostic_only",
        "goal": "Store execution logs.",
        "recommended_use": "Debugging.",
        "do_not_use_for": "Milestone 3."
    },
    "reports": {
        "milestone": "Any",
        "category": "unknown_needs_review",
        "status": "historical_reference",
        "goal": "Ad-hoc reports.",
        "recommended_use": "Reading.",
        "do_not_use_for": "Milestone 3."
    },
    "11_output_documentation": {
        "milestone": "Pre-Milestone 3",
        "category": "cleanup_audit",
        "status": "keep_do_not_move",
        "goal": "Store output manifests generated by this script.",
        "recommended_use": "Documentation.",
        "do_not_use_for": "Milestone 3."
    }
}

KNOWN_INDEX_FILES = {
    "h5_file_index.csv": {
        "milestone": "Milestone 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Index available H5 files.",
        "recommended_use": "Input for scripts."
    },
    "master_record_index.csv": {
        "milestone": "Milestone 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Master relation between flatfile and H5 availability.",
        "recommended_use": "Core input for processing scripts."
    },
    "selected_large_case.csv": {
        "milestone": "Milestone 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Pilot single record definition.",
        "recommended_use": "Input for diagnostic scripts."
    },
    "selected_pilot_100.csv": {
        "milestone": "Milestone 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Subset of 100 records for future batch processing.",
        "recommended_use": "Input for future milestones."
    },
    "h5_signal_availability_summary.csv": {
        "milestone": "Milestone 1",
        "category": "signal_availability",
        "status": "keep_do_not_move",
        "goal": "Summary of signal availability across all datasets.",
        "recommended_use": "Filtering records based on available signals."
    }
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--data-index-dir", default="data/index")
    parser.add_argument("--docs-output-dir", default="docs/outputs")
    parser.add_argument("--manifest-output-dir", default="outputs/11_output_documentation")
    parser.add_argument("--max-files-per-dir", type=int, default=25)
    return parser.parse_args()


def write_outputs_overview(path: Path):
    path.write_text("""# Outputs Overview

## Purpose of `outputs/`
Store generated results, diagnostics, figures, reports, and run-configuration files in an organized location. The original database is read-only; generated artifacts are written here.

## Rule principal
**No modificar outputs historical.** The results previos son evidence of the evolution methodological (Milestones 1, 2, 2.1-2.5) and no mustn ser modified, borrados or movidos.

## Tipos of Outputs
- **Historical evidence**: files that document why to decision was made, such as `f_lc` audits.
- **Diagnostics**: outputs used to calibrate parameters, explore data, or review code.
- **Final figures**: graphics intended for reports or conclusions, such as `flc_conclusion_figures`.
- **Current Milestone 3+ outputs**: current outputs are documented in `README.md`.

## Naming Conventions
Folders clearly state their purpose or milestone. Avoid ambiguous names such as "comparison" without an ordinal prefix or scope suffix.

## Relationship with Milestones
The Milestones of the 0 to the 2.6A ya produjeron una serie of diagnostics.
**Warning critical**: `outputs/08_database_replication_comparison/` es reference historical and methodological of the Milestones 2.5/2.6. NO ES EL OUTPUT FORMAL DEL HITO 3 and must not be used como base for the validation of intensities.
""", encoding="utf-8")


def write_usage_policy(path: Path):
    path.write_text("""# Output Usage Policy

- **Historical outputs are not moved**: everything generated before Milestone 3 remains frozen as evidence.
- **Diagnostic outputs are not operational inputs by default**: only `data/index/` and the original flatfile act as standard inputs unless an active workflow states otherwise.
- **`outputs/08_database_replication_comparison/` is historical reference evidence**: it demonstrated database-metric replication and trace-scope evaluation; it is not to current input.
- **Current catalog**: for Milestone 3A-3F use `README.md`; `outputs/12_intensity_validation/` remains to historical plan.
- **Figures are not primary data**: `.png` and `.pdf` files are final visualization derivatives.
- **Preserve `effective_config.yaml` and `run_metadata.json`**: they are essential for reproducibility of past runs.
- **Do not mix outputs from different milestones**: each stage must document its conditions, especially `filter_source` and `trace_scope`.
""", encoding="utf-8")


def write_milestone3_plan(path: Path):
    path.write_text("""# Milestone 3 Output Plan

> Status: deprecated/historical. The early plan targeted `outputs/12_intensity_validation/`, but the current operational state is documented in `README.md`.

For new work, use `data/index/`, preserve historical outputs, and do not reintroduce this route without an explicit migration decision.
""", encoding="utf-8")


def write_naming_conventions(path: Path):
    path.write_text("""# Output Naming Conventions

- **Folders by milestone or purpose**: use explicit names such as `trace_scope_audit` or `h5_single_record_diagnostics`.
- **Avoid ambiguous names**: never use names such as `outputs/comparison/` or `outputs/data/`; use names like `outputs/08_database_replication_comparison/`.
- **Include methodological mode**: use labels such as `database_reported`, `snr_recomputed`, or `trace_scope` to distinguish variants.
- **Summary files**: end CSV report names with `_summary.csv` or `_metrics.csv`.
""", encoding="utf-8")


def write_readme(path: Path):
    path.write_text("""# Outputs Documentation

This directory contains public documentation for results generated by project scripts.

> Status: partially historical. For the current operational catalog, use `README.md` first.

- [Outputs Overview](outputs_overview.md)
- [Output Usage Policy](output_usage_policy.md)
- [Output Directory Catalog](output_directory_catalog.md)
- [Output Milestone Map](output_milestone_map.md)
- [Milestone 3 Output Plan](milestone3_output_plan.md) — deprecated/historical
- [Naming Conventions](output_naming_conventions.md)
""", encoding="utf-8")


def main():
    args = parse_args()
    outputs_dir = Path(args.outputs_dir)
    data_index_dir = Path(args.data_index_dir)
    docs_out = Path(args.docs_output_dir)
    manifest_out = Path(args.manifest_output_dir)

    docs_out.mkdir(parents=True, exist_ok=True)
    manifest_out.mkdir(parents=True, exist_ok=True)

    dir_manifest_rows = []
    
    # Scan outputs
    if outputs_dir.exists():
        for item in outputs_dir.iterdir():
            if item.is_dir():
                dname = item.name
                info = KNOWN_OUTPUT_DIRS.get(dname, {
                    "milestone": "Unknown",
                    "category": "unknown_needs_review",
                    "status": "uncertain_needs_manual_review",
                    "goal": "Unidentified directory.",
                    "recommended_use": "Review and classify.",
                    "do_not_use_for": "Milestone 3."
                })
                dir_manifest_rows.append({
                    "path": f"outputs/{dname}",
                    "top_level_group": "outputs",
                    "associated_milestone": info["milestone"],
                    "generated_by_scripts": "Multiple/Unknown",
                    "output_category": info["category"],
                    "status": info["status"],
                    "description": info["goal"],
                    "recommended_use": info["recommended_use"],
                    "do_not_use_for": info["do_not_use_for"],
                    "can_be_regenerated": "Yes" if "historical" not in info["status"] else "No",
                    "preserve": "Yes" if "keep" in info["status"] else "Review",
                    "notes": ""
                })

    # Scan canonical data/index
    if data_index_dir.exists():
        for item in data_index_dir.iterdir():
            if item.is_file() and item.suffix == ".csv":
                fname = item.name
                info = KNOWN_INDEX_FILES.get(fname, {
                    "milestone": "Unknown",
                    "category": "unknown_needs_review",
                    "status": "uncertain_needs_manual_review",
                    "goal": "Unidentified index file.",
                    "recommended_use": "Review.",
                })
                dir_manifest_rows.append({
                    "path": f"data/index/{fname}",
                    "top_level_group": "data/index",
                    "associated_milestone": info["milestone"],
                    "generated_by_scripts": "Multiple",
                    "output_category": info["category"],
                    "status": info["status"],
                    "description": info["goal"],
                    "recommended_use": info.get("recommended_use", ""),
                    "do_not_use_for": "N/A",
                    "can_be_regenerated": "Yes",
                    "preserve": "Yes",
                    "notes": ""
                })

    # Write manifests
    dir_csv = manifest_out / "output_directory_manifest.csv"
    if dir_manifest_rows:
        keys = dir_manifest_rows[0].keys()
        with open(dir_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(dir_manifest_rows)

    milestone_manifest_rows = []
    for r in dir_manifest_rows:
        milestone_manifest_rows.append({
            "milestone": r["associated_milestone"],
            "output_path": r["path"],
            "purpose": r["description"],
            "script": r["generated_by_scripts"],
            "status": r["status"],
            "notes": r["notes"]
        })
        
    milestone_csv = manifest_out / "output_milestone_manifest.csv"
    if milestone_manifest_rows:
        with open(milestone_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=milestone_manifest_rows[0].keys())
            w.writeheader()
            w.writerows(milestone_manifest_rows)

    # Markdown catalog
    catalog_md = docs_out / "output_directory_catalog.md"
    catalog_lines = ["# Output Directory Catalog\n"]
    for r in dir_manifest_rows:
        if r["top_level_group"] == "outputs":
            catalog_lines.extend([
                f"## {r['path']}/",
                f"**Associated milestone**: {r['associated_milestone']}",
                f"**Purpose**: {r['description']}",
                f"**Status**: {r['status']}",
                f"**Recommended use**: {r['recommended_use']}",
                f"**Do not use for**: {r['do_not_use_for']}",
                ""
            ])
    catalog_md.write_text("\n".join(catalog_lines), encoding="utf-8")

    # Milestone Map
    map_md = docs_out / "output_milestone_map.md"
    map_lines = ["# Output Milestone Map\n"]
    milestones = sorted(list(set(r["associated_milestone"] for r in dir_manifest_rows)))
    for h in milestones:
        map_lines.append(f"## {h}")
        for r in dir_manifest_rows:
            if r["associated_milestone"] == h:
                map_lines.append(f"- `{r['path']}`: {r['description']}")
        map_lines.append("")
    map_lines.extend([
        "## Milestone 3+",
        "See `README.md` for current outputs."
    ])
    map_md.write_text("\n".join(map_lines), encoding="utf-8")

    write_outputs_overview(docs_out / "outputs_overview.md")
    write_usage_policy(docs_out / "output_usage_policy.md")
    write_milestone3_plan(docs_out / "milestone3_output_plan.md")
    write_naming_conventions(docs_out / "output_naming_conventions.md")
    write_readme(docs_out / "README.md")

    # Final report
    report_md = manifest_out / "output_documentation_report.md"
    report_md.write_text(f"""# Output Documentation Generation Report

- Documented entity count: {len(dir_manifest_rows)}
- Current Milestone 3+ catalog: `README.md`
- Catalogs and manifests generated successfully.
""", encoding="utf-8")

if __name__ == "__main__":
    main()
