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
| `outputs/14_hito_3b_pilot_100_records/` | ACTIVO | `scripts/25_hito_3b_run_pilot_100_records.py` | Piloto estratificado de ~100 registros: aplica el procesamiento del flujo 08 (database_time_common) a los registros del piloto pre-seleccionado (`selected_pilot_100.csv`), con criterios de exclusión estrictos, comparaciones de intensidades (PGA/PGV/CAV/Tm) y espectros (PSa) reportados vs recalculados, resúmenes de error por registro/componente/intensidad/periodo, figuras diagnósticas con CSV fuente y reporte completo. Excluye registros con metadatos críticos inválidos, ventanas desordenadas o datos H5 insuficientes. Detecta automáticamente si el H5 usa cm/s² o m/s² para aplicar conversiones correctas. |

| `outputs/15_hito_3c_discrepancy_diagnostics/` | ACTIVO | `scripts/26_hito_3c_outlier_triage.py` + `scripts/27_hito_3c_classify_discrepancies.py` + `scripts/28_hito_3c_diagnostic_report.py` | Diagnóstico de discrepancias y outliers del piloto 3B: triaje por nivel (critical/high/moderate/acceptable), clasificación en 11 categorías (filter_source, integracion_vel_dis, algoritmo_espectral, componente_orientacion, causa_no_identificada, etc.), figuras diagnósticas con CSV fuente, paneles per-record para top-15 outliers, checklist de revisión manual y reporte consolidado en Markdown. |

| `outputs/16_hito_3c1_targeted_fixes/` | ACTIVO | `scripts/29_hito_3c1_verify_tm_formula.py` + `scripts/30_hito_3c1_rerun_affected_cases.py` + `scripts/31_hito_3c1_generate_fix_report.py` | Correcciones dirigidas Hito 3C.1: diagnóstico de Bug1 (Tm sin restricción de frecuencia) y Bug2 (tiempo no zero-based en corrección polinomial de baseline), re-ejecución de 26 casos afectados (7 algoritmo_espectral + 19 integracion_vel_dis), comparación antes/después por intensidad, fix log y reporte consolidado. FIX-01 exitoso (41.9% → 2.9%); FIX-02 sin efecto (-5.3 pp). |

| `outputs/17_hito_3d_validation_report/` | ACTIVO | `scripts/32_hito_3d_aggregate_summaries.py` + `scripts/33_hito_3d_visual_check_records.py` + `scripts/34_hito_3d_generate_report.py` | Reporte técnico de validación Hito 3D: resumen final de intensidades (PGA mediana <2%, CAV mediana <3%, Tm mediana <7% post-FIX-01), resumen espectral por periodo, inventario de 224 componentes con tiers/categorías, tabla de modos de falla (6 categorías), chequeo visual detallado para 4 registros (chRID000042 bien reproducido, chRID000031 discrepancia moderada, chRID000206 outlier extremo, chRID000250 caso diverso ShallowCrust), figuras acc/vel/dis/FAS/espectro por componente con CSV fuente, y veredicto de avance hacia Hito 3E. |

| `outputs/18_hito_3e_h5_arrival_compliance/` | ACTIVO | `scripts/35_hito_3e_h5_arrival_compliance.py` + `scripts/36_hito_3e_current_processing_figures.py` | Matriz de cumplimiento y figuras Hito 3E usando arribos P/S y ventanas desde H5: declara contratos separados `database_validation_h5` y `methodological_replication_2026`, registra DEC-008, traza por registro-componente `flc`, `fhc`, `T_usable`, fuente de ventanas, clasificación late-trigger Arias, taper y padding. La extensión con script 36 reprocesa con `database_validation_h5_current`, genera tablas `hito3e_*_current.csv` para filtrados orden 4 y orden 8, 22 figuras agregadas en `figures/png|pdf|csv/` y 12 visual checks (waveforms/FAS/espectro) en `figures/visual_check/`; los espectros visuales incluyen base de datos, filtrado orden 4 y filtrado orden 8, y los FAS visuales incluyen H5 procesado, orden 4 y orden 8. |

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
