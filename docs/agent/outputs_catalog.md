# Catálogo de outputs

## Outputs Activos (Hito 2.x)

| Carpeta | Estado | Script generador | Propósito |
|---|---|---|---|
| `outputs/00_run_configs/` | ACTIVO | Múltiples | Archivos de configuración general para corridas de procesamiento. |
| `outputs/00_selection/` | ACTIVO | `04_select_pilot_records.py` | Listados y reportes de los registros seleccionados (ej. piloto 100). |
| `outputs/01_h5_inspection/` | ACTIVO | `05_diagnose_single_h5.py` | Gráficos y json de inspección individual de disponibilidad de señales en H5. |
| `outputs/04_integrated_processing_audit/` | ACTIVO | `11_run_integrated_processing_audit.py` | Auditoría de procesamiento general comparando señales crudas con las de la base Bastías. |
| `outputs/05_integrated_processing_audit_review/` | ACTIVO | `12_review_integrated_processing_audit.py` | Tablas de revisión final y decisiones de filtrado para los registros auditados. |
| `outputs/inventory/` | ACTIVO | `01_build_flatfile_inventory.py` | Reportes de inventario general de metadata extraída de flatfiles. |
| `outputs/12_hito_3a_small_batch_validation/` | ACTIVO | `scripts/21_hito_3a_run_small_batch_validation.py` | Validación estricta de 10 registros reales replicando los parámetros de señal de `08` (`database_time_common`) y copiando literalmente la sección `processing` de `outputs/08_database_replication_comparison/effective_config.yaml`; ajusta el inicio de ventana cruda contra H5 `Processed_data` cuando hay desfase, con auditoría en `logs/database_time_lag_corrections.csv`; incluye manifest, exclusiones, comparaciones de intensidades/espectros, figuras de intensidades con CSV fuente y figuras tipo `08` (`fig_rc01`-`fig_rc06`) en PNG/PDF/SVG con captions. |
| `outputs/13_hito_3b_small_batch_validation/` | ACTIVO | `scripts/22_hito_3b_run_small_batch_validation.py` / `scripts/23_hito_3b_plot_time_series.py` | Comparaciones aplicando recorte de base de tiempo idéntica al dataset original y figuras multipanel de series de tiempo. |

## Outputs históricos (evidencia, no inputs)

Marcados como "do-not-touch" generados en validaciones previas (Hito 2.5/2.6):
- `outputs/02_flc_multi_record_diagnostics/` (Generado por `09_diagnose_flc_multi_record.py`)
- `outputs/03_flc_causal_diagnostics/` (Generado por `10_diagnose_flc_causal_factors.py`)
- `outputs/06_flc_conclusion_figures/` (Generado por `13_make_flc_conclusion_figures.py`)
- `outputs/07_trace_scope_audit/` (Generado por `14_audit_trace_scope_noise_to_coda.py`)
- `outputs/08_database_replication_comparison/` (Generado por `18_make_database_replication_comparison.py`)
- `outputs/09_hito_2_6b_kernel_check/`
- `outputs/10_project_cleanup_audit/`
- `outputs/11_output_documentation/`
