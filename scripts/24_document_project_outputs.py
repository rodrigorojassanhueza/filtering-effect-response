"""Document project outputs for traceability and isolation."""

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from _common import PROJECT_ROOT


KNOWN_OUTPUT_DIRS = {
    "00_run_configs": {
        "hito": "Hito 0/Any",
        "category": "run_config_metadata",
        "status": "keep_do_not_move",
        "goal": "Preserve effective configurations for all runs.",
        "recommended_use": "Reference for reproducibility.",
        "do_not_use_for": "Primary processing input."
    },
    "01_h5_single_record_diagnostics": {
        "hito": "Hito 1",
        "category": "h5_diagnostics",
        "status": "diagnostic_only",
        "goal": "Verify correct reading of H5 structure for a single record.",
        "recommended_use": "Local visual inspection of H5 contents.",
        "do_not_use_for": "Hito 3 intensity validation."
    },
    "01_h5_inspection": {
        "hito": "Hito 1",
        "category": "signal_availability",
        "status": "keep_historical_evidence",
        "goal": "Audit signal availability across all records.",
        "recommended_use": "Historical proof of signal inclusion/exclusion.",
        "do_not_use_for": "Hito 3 processing."
    },
    "00_selection": {
        "hito": "Hito 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Store derived selection subsets (e.g., pilot 100).",
        "recommended_use": "Input configuration for batch processing.",
        "do_not_use_for": "N/A"
    },
    "02_bastias_single_record_processing": {
        "hito": "Hito 2",
        "category": "bastias_single_record_processing",
        "status": "diagnostic_only",
        "goal": "Diagnose baseline and filter effects on a single record.",
        "recommended_use": "Visual exploration of processing steps.",
        "do_not_use_for": "Formal Hito 3 input."
    },
    "02_flc_multi_record_diagnostics": {
        "hito": "Hito 2.2",
        "category": "flc_diagnostic",
        "status": "keep_historical_evidence",
        "goal": "Audit f_lc differences between our SNR logic and H5 reported values.",
        "recommended_use": "Historical evidence of f_lc extraction consistency.",
        "do_not_use_for": "Hito 3."
    },
    "03_flc_causal_diagnostics": {
        "hito": "Hito 2.3",
        "category": "flc_causal_diagnostic",
        "status": "keep_historical_evidence",
        "goal": "Ablation study to find the causal factors of f_lc differences.",
        "recommended_use": "Evidence for methodology decisions.",
        "do_not_use_for": "Hito 3."
    },
    "04_integrated_processing_audit": {
        "hito": "Hito 2.4",
        "category": "integrated_processing_audit",
        "status": "keep_historical_evidence",
        "goal": "Audit integrated processing impact across 5 pilot records.",
        "recommended_use": "Historical evidence of processing differences.",
        "do_not_use_for": "Hito 3."
    },
    "05_integrated_processing_audit_review": {
        "hito": "Hito 2.4R",
        "category": "audit_review",
        "status": "keep_historical_evidence",
        "goal": "Manual/tabular review of Hito 2.4 audit.",
        "recommended_use": "Historical checklist of findings.",
        "do_not_use_for": "Hito 3."
    },
    "02_flc_visual_casebook": {
        "hito": "Hito 2",
        "category": "flc_diagnostic",
        "status": "diagnostic_only",
        "goal": "Visual casebook for f_lc discrepancies.",
        "recommended_use": "Visual reference.",
        "do_not_use_for": "Hito 3."
    },
    "06_flc_conclusion_figures": {
        "hito": "Hito 2.4F",
        "category": "conclusion_figures",
        "status": "keep_do_not_move",
        "goal": "Final presentation figures for the f_lc study block.",
        "recommended_use": "Publication and final presentation.",
        "do_not_use_for": "Hito 3 input."
    },
    "07_trace_scope_audit": {
        "hito": "Hito 2.5",
        "category": "trace_scope_audit",
        "status": "keep_historical_evidence",
        "goal": "Audit the effect of processing the full record vs a noise-to-coda trimmed scope.",
        "recommended_use": "Evidence for using trace_scope=auto in Hito 3.",
        "do_not_use_for": "Hito 3 primary input."
    },
    "07_trace_scope_hito3_preparation": {
        "hito": "Hito 2.6A",
        "category": "hito3_preparation",
        "status": "keep_reference_only",
        "goal": "Test trace scope logic prior to Hito 3.",
        "recommended_use": "Reference for logic implementation.",
        "do_not_use_for": "Hito 3 results."
    },
    "09_hito_2_6b_kernel_check": {
        "hito": "Hito 2.6B",
        "category": "kernel_check",
        "status": "keep_reference_only",
        "goal": "Verify pure python kernels for intensity and spectra.",
        "recommended_use": "Reference of kernel behavior.",
        "do_not_use_for": "Hito 3 formal results."
    },
    "10_project_structure_review": {
        "hito": "Pre-Hito 3",
        "category": "project_structure_review",
        "status": "cleanup_audit",
        "goal": "Review project structure before Hito 3.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Hito 3."
    },
    "10_project_cleanup_audit": {
        "hito": "Pre-Hito 3",
        "category": "cleanup_audit",
        "status": "keep_do_not_move",
        "goal": "Audit cleanup and documentation isolation.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Hito 3."
    },
    "08_database_replication_comparison": {
        "hito": "Hito 2.5/2.6",
        "category": "database_replication_reference",
        "status": "keep_reference_only",
        "goal": "Final comparison between our reprocessing and the DB's Processed_data and flatfile PGA/PSa.",
        "recommended_use": "Historical evidence of capability to replicate the database processing.",
        "do_not_use_for": "Hito 3 (this is NOT the formal intensity validation)."
    },
    "10_environment_audit": {
        "hito": "Pre-Hito 3",
        "category": "cleanup_audit",
        "status": "historical_reference",
        "goal": "Audit python environment dependencies.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Hito 3."
    },
    "10_environment_python_version_update": {
        "hito": "Pre-Hito 3",
        "category": "cleanup_audit",
        "status": "historical_reference",
        "goal": "Update to Python 3.13.9.",
        "recommended_use": "Historical context.",
        "do_not_use_for": "Hito 3."
    },
    "logs": {
        "hito": "Any",
        "category": "unknown_needs_review",
        "status": "diagnostic_only",
        "goal": "Store execution logs.",
        "recommended_use": "Debugging.",
        "do_not_use_for": "Hito 3."
    },
    "reports": {
        "hito": "Any",
        "category": "unknown_needs_review",
        "status": "historical_reference",
        "goal": "Ad-hoc reports.",
        "recommended_use": "Reading.",
        "do_not_use_for": "Hito 3."
    },
    "11_output_documentation": {
        "hito": "Pre-Hito 3",
        "category": "cleanup_audit",
        "status": "keep_do_not_move",
        "goal": "Store output manifests generated by this script.",
        "recommended_use": "Documentation.",
        "do_not_use_for": "Hito 3."
    }
}

KNOWN_INDEX_FILES = {
    "h5_file_index.csv": {
        "hito": "Hito 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Index available H5 files.",
        "recommended_use": "Input for scripts."
    },
    "master_record_index.csv": {
        "hito": "Hito 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Master relation between flatfile and H5 availability.",
        "recommended_use": "Core input for processing scripts."
    },
    "selected_large_case.csv": {
        "hito": "Hito 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Pilot single record definition.",
        "recommended_use": "Input for diagnostic scripts."
    },
    "selected_pilot_100.csv": {
        "hito": "Hito 0",
        "category": "inventory",
        "status": "keep_do_not_move",
        "goal": "Subset of 100 records for future batch processing.",
        "recommended_use": "Input for future hitos."
    },
    "h5_signal_availability_summary.csv": {
        "hito": "Hito 1",
        "category": "signal_availability",
        "status": "keep_do_not_move",
        "goal": "Summary of signal availability across all datasets.",
        "recommended_use": "Filtering records based on available signals."
    }
}

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs-dir", default="outputs")
    parser.add_argument("--data-index-dir", default="data_index")
    parser.add_argument("--docs-output-dir", default="docs/outputs")
    parser.add_argument("--manifest-output-dir", default="outputs/11_output_documentation")
    parser.add_argument("--max-files-per-dir", type=int, default=25)
    return parser.parse_args()


def write_outputs_overview(path: Path):
    path.write_text("""# Outputs Overview

## Objetivo de `outputs/`
Almacenar de forma organizada los resultados, diagnósticos, figuras y archivos de configuración derivados de la ejecución de los scripts.
La base original es de SOLO LECTURA. Todo archivo generado se escribe aquí.

## Regla principal
**No modificar outputs históricos.** Los resultados previos son evidencia de la evolución metodológica (Hitos 1, 2, 2.1-2.5) y no deben ser modificados, borrados o movidos.

## Tipos de Outputs
- **Históricos / Evidencia**: Archivos que documentan por qué se tomó una decisión (ej. auditorías `f_lc`).
- **Diagnósticos**: Salidas usadas para calibrar parámetros, explorar data o revisar código.
- **Figuras finales**: Gráficos destinados a reportes o conclusiones (ej. `flc_conclusion_figures`).
- **Futuros de Hito 3**: La validación formal de intensidades se almacenará de manera aislada en `outputs/12_intensity_validation/`.

## Naming Conventions
Las carpetas indican claramente su propósito o el hito al que pertenecen. No se usan nombres ambiguos como "comparison" sin prefijo/sufijo que indique su alcance.

## Relación con Hitos
Los Hitos del 0 al 2.6A ya produjeron una serie de diagnósticos.
**Advertencia crítica**: `outputs/08_database_replication_comparison/` es referencia histórica y metodológica de los Hitos 2.5/2.6. NO ES EL OUTPUT FORMAL DEL HITO 3 y no debe usarse como base para la validación de intensidades.
""", encoding="utf-8")


def write_usage_policy(path: Path):
    path.write_text("""# Output Usage Policy

- **Outputs históricos no se mueven**: Todo lo generado antes de Hito 3 queda congelado como evidencia.
- **Outputs diagnósticos no son inputs operacionales**: Solo los índices en `data_index/` y el flatfile original actúan como inputs.
- **`outputs/08_database_replication_comparison/` es referencia histórica**: Se usó para demostrar la capacidad de replicar las métricas de la base y evaluar trace scopes, no es un input.
- **Hito 3 debe escribir en `outputs/12_intensity_validation/`**: Todas las nuevas métricas formales deben ir a este directorio.
- **Figuras no son datos primarios**: Las imágenes `.png`/`.pdf` son derivados finales para visualización.
- **`effective_config.yaml` y `run_metadata.json` se preservan**: Son esenciales para reproducibilidad de las ejecuciones pasadas.
- **No mezclar outputs de diferentes hitos**: Cada etapa debe documentar explícitamente sus condiciones (`filter_source`, `trace_scope`).
""", encoding="utf-8")


def write_hito3_plan(path: Path):
    path.write_text("""# Hito 3 Output Plan

Carpeta objetivo:
`outputs/12_intensity_validation/`

Estructura esperada:
```
outputs/12_intensity_validation/
  effective_config.yaml           # Snapsthot de la config usada
  run_metadata.json               # Metadata de ejecución y CLI
  intensity_validation_summary.csv# Métricas resumen comparadas con el flatfile
  intensity_component_metrics.csv # Detalles a nivel de componente
  flatfile_comparison.csv         # Delta absoluto y relativo contra base original
  excluded_components.csv         # Componentes filtrados o excluidos por criterios SNR/disponibilidad
  validation_report.md            # Reporte Markdown con conclusiones
  figures/
    png/
    pdf/
    svg/
```
Esta carpeta contendrá el resultado de usar `filter_source = h5_reported` y `trace_scope = auto` con los kernels puros `processing.intensities` y `processing.response_spectra`.
""", encoding="utf-8")


def write_naming_conventions(path: Path):
    path.write_text("""# Output Naming Conventions

- **Carpetas por hito o propósito**: Nombres explícitos como `trace_scope_audit` o `h5_single_record_diagnostics`.
- **Evitar nombres ambiguos**: Nunca usar `outputs/comparison/` o `outputs/data/`. En su lugar, usar `outputs/08_database_replication_comparison/`.
- **Incluir el modo metodológico**: Usar referencias como `database_reported`, `snr_recomputed`, `trace_scope` para diferenciar variantes.
- **Archivos resumen**: Terminar los reportes csv con `_summary.csv` o `_metrics.csv`.
""", encoding="utf-8")


def write_readme(path: Path):
    path.write_text("""# Outputs Documentation

Este directorio contiene la documentación formal sobre los resultados generados por los scripts del proyecto.

- [Outputs Overview](outputs_overview.md)
- [Output Usage Policy](output_usage_policy.md)
- [Output Directory Catalog](output_directory_catalog.md)
- [Output Hito Map](output_hito_map.md)
- [Hito 3 Output Plan](hito3_output_plan.md)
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
                    "hito": "Unknown",
                    "category": "unknown_needs_review",
                    "status": "uncertain_needs_manual_review",
                    "goal": "Unidentified directory.",
                    "recommended_use": "Review and classify.",
                    "do_not_use_for": "Hito 3."
                })
                dir_manifest_rows.append({
                    "path": f"outputs/{dname}",
                    "top_level_group": "outputs",
                    "associated_hito": info["hito"],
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

    # Scan data_index
    if data_index_dir.exists():
        for item in data_index_dir.iterdir():
            if item.is_file() and item.suffix == ".csv":
                fname = item.name
                info = KNOWN_INDEX_FILES.get(fname, {
                    "hito": "Unknown",
                    "category": "unknown_needs_review",
                    "status": "uncertain_needs_manual_review",
                    "goal": "Unidentified index file.",
                    "recommended_use": "Review.",
                })
                dir_manifest_rows.append({
                    "path": f"data_index/{fname}",
                    "top_level_group": "data_index",
                    "associated_hito": info["hito"],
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

    hito_manifest_rows = []
    for r in dir_manifest_rows:
        hito_manifest_rows.append({
            "hito": r["associated_hito"],
            "output_path": r["path"],
            "purpose": r["description"],
            "script": r["generated_by_scripts"],
            "status": r["status"],
            "notes": r["notes"]
        })
        
    hito_csv = manifest_out / "output_hito_manifest.csv"
    if hito_manifest_rows:
        with open(hito_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=hito_manifest_rows[0].keys())
            w.writeheader()
            w.writerows(hito_manifest_rows)

    # Markdown catalog
    catalog_md = docs_out / "output_directory_catalog.md"
    catalog_lines = ["# Output Directory Catalog\n"]
    for r in dir_manifest_rows:
        if r["top_level_group"] == "outputs":
            catalog_lines.extend([
                f"## {r['path']}/",
                f"**Hito asociado**: {r['associated_hito']}",
                f"**Objetivo**: {r['description']}",
                f"**Estado**: {r['status']}",
                f"**Uso recomendado**: {r['recommended_use']}",
                f"**No usar para**: {r['do_not_use_for']}",
                ""
            ])
    catalog_md.write_text("\n".join(catalog_lines), encoding="utf-8")

    # Hito Map
    map_md = docs_out / "output_hito_map.md"
    map_lines = ["# Output Hito Map\n"]
    hitos = sorted(list(set(r["associated_hito"] for r in dir_manifest_rows)))
    for h in hitos:
        map_lines.append(f"## {h}")
        for r in dir_manifest_rows:
            if r["associated_hito"] == h:
                map_lines.append(f"- `{r['path']}`: {r['description']}")
        map_lines.append("")
    map_lines.extend([
        "## Hito 3 futuro",
        "Output esperado:",
        "- `outputs/12_intensity_validation/`"
    ])
    map_md.write_text("\n".join(map_lines), encoding="utf-8")

    write_outputs_overview(docs_out / "outputs_overview.md")
    write_usage_policy(docs_out / "output_usage_policy.md")
    write_hito3_plan(docs_out / "hito3_output_plan.md")
    write_naming_conventions(docs_out / "output_naming_conventions.md")
    write_readme(docs_out / "README.md")

    # Final report
    report_md = manifest_out / "output_documentation_report.md"
    report_md.write_text(f"""# Output Documentation Generation Report

- Cantidad de entidades documentadas: {len(dir_manifest_rows)}
- Outputs esperados futuros documentados para Hito 3: `outputs/12_intensity_validation/`
- Catálogos y manifests generados correctamente.
""", encoding="utf-8")

if __name__ == "__main__":
    main()
