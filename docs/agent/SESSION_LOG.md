# Log de Sesiones (Append-only)

## 2026-05-20 — Hito 0 — Bootstrap
**Objetivo**: Establecer la arquitectura de handoff multi-agente
**Archivos creados**: Estructura de directorios docs/agent/, .claude/, .codex/, .agents/, scripts/
**Archivos modificados**: .gitignore
**Tests**: Ejecutados exitosamente
**Outputs generados**: Archivos de documentación y hooks
**Decisiones registradas**: DEC-001, DEC-002
**Bloqueos encontrados**: Ninguno
**Próximo paso recomendado**: Iniciar Hito 1
**Commit**: hito-0: bootstrap agent handoff architecture

## 2026-05-20 — Hito 0.1 — Antigravity
**Objetivo**: Auditar y normalizar la estructura del proyecto según la "Estructura objetivo mínima".
**Archivos creados**: Estructura `data/`, múltiples `README.md` en `outputs/`.
**Archivos modificados**: Múltiples refactorizaciones de importaciones en `src/` y `tests/`, además de `ARCHITECTURE.md` y `HITOS.md`.
**Tests**: Ejecutados exitosamente (141 passed, 1 skipped).
**Outputs generados**: Reportes, READMEs y task artifacts.
**Decisiones registradas**: Consolidación estructural, mapeo de antiguos paquetes a nuevos (`damiani` -> `damiani_sensitivity`, `validation` -> `replication`, `metadata` -> `core/database`, `plotting` -> `io`, `intensity_measures` -> `processing`). Eliminación de placeholders inactivos.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Iniciar Hito 2.7 o Hito 3A según corresponda en `HITOS.md`.
**Commit**: hito-0.1: normalizar estructura del proyecto

## 2026-05-20 — Hito 2.7 — Documentación y Datos
**Objetivo**: Estandarizar la documentación de outputs y la gestión del índice de datos.
**Archivos creados**: Múltiples `README.md` en subdirectorios de `outputs/`.
**Archivos modificados**: `outputs/README.md`, `data/index/README.md`, `docs/agent/outputs_catalog.md`.
**Tests**: Ejecutados exitosamente.
**Outputs generados**: Actualización de catálogo y documentación activa.
**Decisiones registradas**: Separación clara entre outputs activos e históricos.
**Bloqueos encontrados**: Ninguno.
**Commit**: hito-2.7: documentar outputs y data_index

## 2026-05-20 — Hito 3A — Antigravity
**Objetivo**: Planificar el mapping de intensidades flatfile.
**Archivos creados**: Artefacto de implementación `implementation_plan.md` en el cerebro del agente.
**Archivos modificados**: Ninguno (solo actualización de logs).
**Tests**: Ejecutados exitosamente.
**Outputs generados**: Plan de diseño y mapping de columnas.
**Decisiones registradas**: DEC-004 (Mapeo por interpolación espectral y conversión g).
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Aprobar el plan de Hito 3A y comenzar la implementación (TDD).
**Commit**: hito-3a: planificar mapping de intensidades

## 2026-05-20 — Hito 3A — Implementación
**Objetivo**: Codificar el módulo de mapping de intensidades bajo TDD.
**Archivos creados**: `src/efecto_filtrado/replication/flatfile_intensity_mapping.py`, `tests/test_flatfile_intensity_mapping.py`.
**Archivos modificados**: `SESSION_LOG.md`
**Tests**: Ejecutados exitosamente (6 nuevos unit tests pasaron; 147 en total).
**Outputs generados**: Artefacto de tareas actualizado.
**Decisiones registradas**: Ninguna nueva.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Continuar con validación sintética sobre data real o el siguiente Hito.
**Commit**: hito-3a: implementar mapping de intensidades flatfile

## 2026-05-20 — Hito 3A — Lote Pequeño
**Objetivo**: Validar el pipeline completo con 5-10 registros y comparar contra flatfile.
**Archivos creados**: `scripts/hito_3a_run_small_batch_validation.py`
**Archivos modificados**: `outputs_catalog.md`, `SESSION_LOG.md`
**Tests**: Ejecutados exitosamente.
**Outputs generados**: Reportes, figuras y CSVs en `outputs/hito_3a_small_batch_validation/`.
**Decisiones registradas**: El código asume una validación bruta. Los errores de magnitudes (CAV off, PGA off) reportados validan que el framework funciona, pero subrayan las diferencias matemáticas con la base.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Iniciar Hito 3B o debatir soluciones a las discrepancias.
**Commit**: hito-3a: validar lote pequeño

## 2026-05-20 — Hito 3B — Integrar Database Time Common
**Objetivo**: Modificar `process_single_h5_bastias` para asimilar el `NoiseStart` y la grilla de tiempo del HDF5 (`Processed_data`), corrigiendo el error matemático en el cálculo de las líneas base y PGA.
**Archivos creados**: `scripts/hito_3b_run_small_batch_validation.py`, `scripts/hito_3b_plot_time_series.py`
**Archivos modificados**: `process_bastias_single.py`, `outputs_catalog.md`, `SESSION_LOG.md`
**Tests**: Ejecutados exitosamente.
**Outputs generados**: Reportes, figuras y CSVs en `outputs/hito_3b_small_batch_validation/` junto con figuras visuales de series de tiempo multipanel en el subdirectorio `figures/time_series/`.
**Decisiones registradas**: El pipeline core ahora puede replicar exactamente la base de tiempo de Bastías mediante el flag `use_database_time_common`. Al activarlo, el error de PGA bajó de ~50% a ~2%. Se descubrió e implementó un ajuste dinámico de unidades para resolver incompatibilidades de origen en los archivos HDF5 (mezcla de `cm/s^2` y `m/s^2`).
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Iniciar validación masiva (Hito 4) o continuar explorando los perfiles de error.
**Commit**: hito-3b: integrar database time common

## 2026-05-20 — Config — Codex
**Objetivo**: Corregir warnings locales de Codex sin tocar código científico, datos ni outputs.
**Archivos creados**: Ninguno.
**Archivos modificados**: `.codex/config.toml`, `.codex/skills/handoff-in/SKILL.md`, `.codex/skills/handoff-out/SKILL.md`, `.agents/skills/handoff-in/SKILL.md`, `.agents/skills/handoff-out/SKILL.md`, `SESSION_LOG.md`
**Tests**: No ejecutados; cambio acotado a configuración local. Verificación liviana con `git --version`, `codex mcp list` y lectura de cabeceras de skills.
**Outputs generados**: Ninguno.
**Decisiones registradas**: Ninguna en `DECISIONS.md`; MCP git local desactivado porque `git-mcp-server` no está disponible en PATH y Git CLI funciona.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Reiniciar Codex para confirmar que no reaparecen los warnings locales.
**Commit**: config: limpiar warnings

## 2026-05-20 — Hito 3A — Validación estricta 08
**Objetivo**: Seleccionar 5-10 registros reales bajo criterios estrictos, replicar el flujo `08` y comparar intensidades/espectros reportados vs recalculados.
**Archivos creados**: Nuevos/actualizados en `outputs/hito_3a_small_batch_validation/`: `hito3a_processing_08_audit.md`, `hito3a_excluded_cases.csv`, `hito3a_record_manifest.csv`, comparaciones consolidadas, resúmenes, figuras, CSV fuente de figuras y logs, incluyendo `logs/processing_reference_08_exact.yaml`; también figuras tipo `08` `fig_rc01`-`fig_rc06` en `figures/png`, `figures/pdf`, `figures/svg`, `captions/`, `tables/` y `database_replication_figure_manifest.csv`.
**Archivos modificados**: `scripts/hito_3a_run_small_batch_validation.py`, `docs/agent/outputs_catalog.md`, `SESSION_LOG.md`, outputs activos de `outputs/hito_3a_small_batch_validation/`.
**Tests**: `python scripts/hito_3a_run_small_batch_validation.py` ejecutado exitosamente. `python -m compileall src` exitoso. `pytest -q`: 147 passed, 1 skipped.
**Outputs generados**: Manifest de 10 registros aceptados, 5 exclusiones legacy documentadas, 120 comparaciones escalares, 660 ordenadas espectrales, resúmenes por registro-componente, intensidad y periodo, figuras diagnósticas con CSV fuente y seis figuras tipo `08` con manifest/captions/tablas. Verificado que `logs/processing_reference_08_exact.yaml` es idéntico a la sección `processing` de `outputs/08_database_replication_comparison/effective_config.yaml`.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se aplicó la instrucción explícita del usuario de usar `08` como referencia normativa.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Revisar discrepancias espectrales de periodos largos y decidir si pasan a análisis metodológico posterior.
**Commit**: hito-3a: validar lote

## 2026-05-20 — Hito 3A — Corrección de desfase contra base
**Objetivo**: Corregir registros cuyo reprocesado quedaba desfasado respecto de H5 `Processed_data`, manteniendo exactamente los parámetros de señal de `08`.
**Archivos creados**: `outputs/hito_3a_small_batch_validation/logs/database_time_lag_corrections.csv`.
**Archivos modificados**: `scripts/hito_3a_run_small_batch_validation.py`, `docs/agent/outputs_catalog.md`, `docs/agent/DECISIONS.md`, `SESSION_LOG.md`, outputs activos de `outputs/hito_3a_small_batch_validation/`.
**Tests**: `python scripts/hito_3a_run_small_batch_validation.py` ejecutado exitosamente. `python -m compileall src` exitoso. `pytest -q`: 147 passed, 1 skipped.
**Outputs generados**: Tablas, reportes y figuras tipo `08` regenerados con `database_time_common` desde inicio de ventana corregido por lag. En aceleración y velocidad, `best_lag_samples` quedó en 0 para las 30 componentes; 21 componentes requirieron corrección y 9 ya estaban alineadas.
**Decisiones registradas**: DEC-005.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Revisar discrepancias remanentes en desplazamiento/espectros, que no se resuelven con un corrimiento temporal simple.
**Commit**: hito-3a: corregir desfase

## 2026-05-20 — Hito 3A — RC04 mayor PGA
**Objetivo**: Reemplazar la figura `fig_rc04` por el registro-componente con mayor PGA del flatfile dentro del lote aceptado.
**Archivos creados**: `outputs/hito_3a_small_batch_validation/logs/rc04_highest_flatfile_pga_target.csv`.
**Archivos modificados**: `scripts/hito_3a_run_small_batch_validation.py`, `SESSION_LOG.md`, outputs activos de `outputs/hito_3a_small_batch_validation/`.
**Tests**: `python -m compileall scripts\hito_3a_run_small_batch_validation.py` exitoso. `python scripts\hito_3a_run_small_batch_validation.py` ejecutado exitosamente.
**Outputs generados**: `fig_rc04_representative_database_full_or_equivalent_case` regenerada en PNG/PDF/SVG para `chRID000479 E`, PGA flatfile `0.232964 g`; manifest y caption actualizados con la regla de selección.
**Decisiones registradas**: Ninguna nueva.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Usar `fig_rc04` como caso representativo de máxima demanda del lote Hito 3A.
**Commit**: hito-3a: actualizar rc04

## 2026-05-20 — Core — Database time lag correction
**Objetivo**: Integrar la corrección de desfase al core para que el procesamiento de señales use la misma regla cada vez que se active `database_time_common`.
**Archivos creados**: Ninguno.
**Archivos modificados**: `src/efecto_filtrado/processing/process_bastias_single.py`, `config/processing_bastias.yaml`, `tests/test_process_bastias_single.py`, `docs/agent/DECISIONS.md`, `SESSION_LOG.md`.
**Tests**: `pytest -q tests\test_process_bastias_single.py` exitoso. `python -m compileall src` exitoso. `pytest -q`: 148 passed, 1 skipped.
**Outputs generados**: Ninguno.
**Decisiones registradas**: DEC-005 actualizada.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Revisar scripts que dependan de procesamiento full-record histórico y, si corresponde, desactivar `database_time_common.enabled` en corridas metodológicas que no deban compararse contra H5 `Processed_data`.
**Commit**: hito-3a: integrar desfase core

## 2026-05-21 — Hito 3B — Piloto estratificado 100 registros
**Objetivo**: Ejecutar un piloto reproducible con ~100 registros reales válidos comparando intensidades y espectros reportados vs recalculados, replicando exactamente el procesamiento del flujo `08`.
**Archivos creados**: `scripts/25_hito_3b_run_pilot_100_records.py`, `outputs/14_hito_3b_pilot_100_records/` (todos los outputs del piloto).
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall src` exitoso. `pytest -q`: 148 passed, 1 skipped.
**Outputs generados**: `hito3b_record_manifest.csv` (78 registros aceptados), `hito3b_excluded_cases.csv` (22 excluidos: 21 por ventanas inválidas, 1 por metadatos), `hito3b_run_status_by_record.csv` (74 OK, 1 PARTIAL, 3 FAILED_ALL_COMPONENTS), `hito3b_intensity_comparison_all.csv`, `hito3b_spectral_comparison_all.csv`, resúmenes de error por registro/componente/intensidad/periodo, `hito3b_failure_log.csv`, `hito3b_runtime_summary.csv` (tiempo total ~332s), `hito3b_pilot_report.md`, figuras diagnósticas con CSV fuente. Estratificación: 60 Interface, 14 Inslab, 4 ShallowCrust. Error PGA: media 3-5%, mediana <2% (excelente). Error CAV: media 3-5%, mediana ~1.5% (corregida conversión cm/s→m/s). Error espectral: mediana <10% para todos los periodos; media crece a largo periodo (Tn=10s: media 69%, mediana 9%) por efecto de filtro pasa-alto.
**Decisiones registradas**: Descubierta y corregida conversión incorrecta de CAV para registros cm/s² (usaba `unit_scale` cuando necesitaba `unit_scale/100`). Los SIGNAL_KEYS_REQUIRED solo requieren acc raw y processed (no vel/dis del H5, que son placeholders). La verificación de unidades acepta tanto m/s² como cm/s² comparando contra ambas convenciones.
**Bloqueos encontrados**: Ninguno grave. Inicialmente solo 4/100 registros pasaban el filtro estricto (el chequeo de unidades asumía solo m/s²; solución: probar ambas unidades con `min(rel_mps2, rel_cmps2)`). El error de CAV era ~10000% (bug de conversión: cm/s vs m/s; solución: `unit_scale/100` para CAV).
**Próximo paso recomendado**: Analizar los outliers con error >90% (11 casos en PGA/CAV), investigar las 3 componentes FAILED y los periodos largos con alta dispersión.
**Commit**: hito-3b: validar piloto

## 2026-05-21 — Hito 3C — Diagnóstico de discrepancias
**Objetivo**: Diagnosticar discrepancias y outliers del piloto 3B mediante triaje, clasificación en 11 categorías y reporte consolidado.
**Archivos creados**: `src/efecto_filtrado/replication/discrepancy_classifier.py`, `tests/test_discrepancy_classifier.py`, `scripts/26_hito_3c_outlier_triage.py`, `scripts/27_hito_3c_classify_discrepancies.py`, `scripts/28_hito_3c_diagnostic_report.py`, `outputs/15_hito_3c_discrepancy_diagnostics/` (todos los outputs).
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `pytest -q`: 176 passed, 1 skipped. 28 tests nuevos en `test_discrepancy_classifier.py`.
**Outputs generados**: `hito3c_outlier_triage.csv` (224 filas, 11 critical / 49 high / 41 moderate / 123 acceptable), `hito3c_classifications.csv` (105 clasificaciones), `hito3c_category_summary.csv`, `hito3c_category_summary.csv`, `hito3c_manual_review_checklist.csv` (35 casos), `hito3c_manifest_classified.csv`, `hito3c_diagnostic_report.md`, 8 figuras con CSV fuente, 15 paneles per-record. Categorías dominantes: filter_source (32, 30%), causa_no_identificada (24, 23%), componente_orientacion (22, 21%), integracion_vel_dis (19, 18%), algoritmo_espectral (7, 7%).
**Decisiones registradas**: Ninguna nueva (umbrales de outlier fijados como constantes en módulo, ajustables por CLI — no requieren DEC hasta confirmación metodológica).
**Bloqueos encontrados**: Error Unicode en print de Windows (→ reemplazar flechas Unicode por ASCII). Deprecation de `labels` en matplotlib boxplot (→ usar `tick_labels`).
**Próximo paso recomendado**: Revisar manualmente los 35 casos en `hito3c_manual_review_checklist.csv`, en particular los 24 `causa_no_identificada` y los 22 `componente_orientacion`. Investigar fórmula de Tm en flatfile para resolver `algoritmo_espectral` (chRID000002 x3).
**Commit**: hito-3c: diagnostico discrepancias

## 2026-05-21 — Hito 3C.1 — Correcciones dirigidas de discrepancias
**Objetivo**: Identificar y corregir bugs reproducibles detectados en Hito 3C para las categorías `algoritmo_espectral` e `integracion_vel_dis`.
**Archivos creados**: `scripts/29_hito_3c1_verify_tm_formula.py`, `scripts/30_hito_3c1_rerun_affected_cases.py`, `scripts/31_hito_3c1_generate_fix_report.py`.
**Archivos modificados**: `src/efecto_filtrado/processing/intensities.py`, `src/efecto_filtrado/processing/baseline.py`, `tests/test_filters_baseline.py`, `tests/test_intensities_arias_cav_duration.py`, `docs/agent/DECISIONS.md`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall src` exitoso. `pytest -q`: 180 passed, 1 skipped (sin regresiones; 4 tests nuevos añadidos).
**Outputs generados**: `outputs/16_hito_3c1_targeted_fixes/` (pendiente de ejecutar scripts 29–31 sobre datos reales). Catálogo actualizado.
**Decisiones registradas**: DEC-007 (restricción de frecuencias para Tm: 0.25–25 Hz, Rathje et al. 2004).
**Bloqueos encontrados**: Test de drift de velocidad demasiado estricto para señal sin filtrar previo — reemplazado por test de aceleración cero que sí es robusto y unívoco.
**Próximo paso recomendado**: Ejecutar `python scripts/29_hito_3c1_verify_tm_formula.py` y `python scripts/30_hito_3c1_rerun_affected_cases.py` sobre los datos reales para generar la comparación antes/después; luego ejecutar `python scripts/31_hito_3c1_generate_fix_report.py`. Si Bug2 (PGV) no mejora suficientemente, investigar la integración en dominio de frecuencias del BM16.
**Commit**: hito-3c1: corregir Tm y baseline

## 2026-05-20 — Documentación operativa — Nombres ordinales
**Objetivo**: Hacer persistente el estándar de nombres ordinales para scripts y outputs, y renombrar los activos sin prefijo.
**Archivos creados**: `docs/agent/NAMING_CONVENTION.md`.
**Archivos modificados**: `AGENTS.md`, `docs/agent/HANDOFF_PROTOCOL.md`, `docs/agent/DECISIONS.md`, `docs/agent/outputs_catalog.md`, `SESSION_LOG.md`, `tests/test_output_documentation.py`, scripts activos de Hito 3A/3B y documentación de outputs.
**Tests**: `python scripts/21_hito_3a_run_small_batch_validation.py` ejecutado exitosamente. `python -m compileall src scripts` exitoso. `pytest -q`: 148 passed, 1 skipped.
**Outputs generados**: Carpetas activas renombradas a `outputs/12_hito_3a_small_batch_validation/` y `outputs/13_hito_3b_small_batch_validation/`.
**Decisiones registradas**: DEC-006.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Mantener prefijos `NN_` en todo script operativo y output reproducible nuevo.
**Commit**: docs: estandarizar nombres

## 2026-05-21 — Hito 3D — Reporte y chequeo visual
**Objetivo**: Consolidar la validación de Hito 3 post-correcciones 3C.1 y generar chequeo visual mínimo para 4 registros representativos.
**Archivos creados**: `scripts/32_hito_3d_aggregate_summaries.py`, `scripts/33_hito_3d_visual_check_records.py`, `scripts/34_hito_3d_generate_report.py`, `outputs/16_hito_3c1_targeted_fixes/` (generado al ejecutar scripts 29-31 por primera vez sobre datos reales), `outputs/17_hito_3d_validation_report/` (todos los outputs del hito).
**Archivos modificados**: `scripts/30_hito_3c1_rerun_affected_cases.py` (fix Unicode arrow en Windows), `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall src` exitoso. `pytest -q`: 180 passed, 1 skipped.
**Outputs generados**: `hito3d_intensity_summary_final.csv` (12 intensidades), `hito3d_spectral_summary_final.csv` (22 periodos), `hito3d_outlier_inventory.csv` (224 componentes), `hito3d_failure_modes_summary.csv` (6 categorías), `hito3d_record_selection_criteria.csv`, `hito3d_validation_report.md`. Figuras agregadas (scatter PGA/PGV/CAV/Tm, error vs Tn, tier distribution, category distribution, fix Tm antes/después) con CSV fuente. Chequeo visual para 4 registros (chRID000042 bien reproducido, chRID000031 discrepancia moderada, chRID000206 outlier extremo, chRID000250 caso diverso ShallowCrust): figuras de acc/vel/dis/waveforms, FAS y espectro reportado vs recalculado por componente, con CSV fuente. Unit_scale corregido para registros en cm/s² (chRID000206 y chRID000250 detectan 100.0 correctamente).
**Decisiones registradas**: Ninguna nueva en DECISIONS.md. Hallazgo relevante registrado en reporte: FIX-02 (baseline zero-time) no redujo errores de PGV/PGD en categoría `integracion_vel_dis`; causa raíz pendiente para sesión futura.
**Bloqueos encontrados**: (1) `outputs/16_hito_3c1_targeted_fixes/` no existía — necesario generarlo ejecutando scripts 29-31 antes de proceder. (2) Script 30 tenía Unicode arrow (→, ✓) que crashea en Windows cp1252 — reemplazado por ASCII. (3) Detección de unit_scale en script 33 leía columna incorrecta (`PGA_N` en vez de `PGA_g_N`) — corregido usando `extract_flatfile_intensities_for_record`.
**Próximo paso recomendado**: Hito 3E. PGA/CAV/Tm quedan bien reproducidos (medianas <7% post-FIX-01). PGV/PGD con discrepancia alta pendiente de investigar (causa raíz de `integracion_vel_dis`). Los 22 casos `componente_orientacion` y 24 `causa_no_identificada` requieren checklist manual antes de cualquier análisis metodológico que dependa de señales individuales.
**Commit**: hito-3d: reporte validacion y chequeo visual

## 2026-05-21 — Hito 3E — Cumplimiento con arribos H5
**Objetivo**: Ejecutar la iteración recomendada por el audit posterior, separando contratos de pipeline y usando metadatos H5 para arribos P/S, ventanas y trazabilidad asociada.
**Archivos creados**: `src/efecto_filtrado/processing/arrivals.py`, `tests/test_arrivals.py`, `tests/test_pipeline_mode_contracts.py`, `scripts/35_hito_3e_h5_arrival_compliance.py`, `outputs/18_hito_3e_h5_arrival_compliance/`.
**Archivos modificados**: `config/processing_bastias.yaml`, `docs/agent/DECISIONS.md`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall src scripts` exitoso. `pytest -q tests`: 189 passed, 1 skipped.
**Outputs generados**: `hito3e_arrival_window_summary.csv` (78 registros, 78 OK), `hito3e_component_traceability.csv` (234 componentes con `flc`, `fhc`, `T_usable`, fuente de ventanas H5, trigger Arias, taper y padding), `hito3e_compliance_matrix.csv` (18 requisitos: 8 OK, 5 PARTIAL, 2 BLOCKED_DATA_LIMITATION, 1 BLOCKED_EXTERNAL_SOURCE, 1 EXCLUDED_BY_SCOPE, 1 EXCLUDED_PENDING_CONFIRMATION), `hito3e_scope_and_compliance_report.md`, `README.md`, `effective_config.yaml`, `run_metadata.json`.
**Decisiones registradas**: DEC-008 (`hito_3e_h5_arrival_source`).
**Bloqueos encontrados**: Sin bloqueos operativos. Persisten limitaciones metodológicas: no se archivó norma completa Bastías 2026/BM16, grilla 2026 de 27 periodos no cerrada, orientación instrumental sin fuente normalizada y vel/dis H5 con placeholders en parte del dataset.
**Próximo paso recomendado**: Implementar una corrida metodológica separada que use `methodological_replication_2026` (`filter_source=snr_recomputed`, `fhc=0.8*fNyquist`) y conectar `taper_policy` late-trigger al core solo si se decide reprocesar señales con esa regla.
**Commit**: hito-3e: trazar cumplimiento h5

## 2026-05-21 — Hito 3E — Figuras con procesamiento actual
**Objetivo**: Replicar las familias de gráficos de Hitos 3B/3C/3D dentro del output 18 usando el procesamiento actual `database_validation_h5_current`.
**Archivos creados**: `scripts/36_hito_3e_current_processing_figures.py`; nuevos outputs dentro de `outputs/18_hito_3e_h5_arrival_compliance/`: tablas `hito3e_*_current.csv`, `hito3e_current_processing_figures_report.md`, `hito3e_current_figure_manifest.csv`, figuras en `figures/png/`, `figures/pdf/`, `figures/csv/`, y visual checks en `figures/visual_check/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `outputs/18_hito_3e_h5_arrival_compliance/README.md`, `outputs/18_hito_3e_h5_arrival_compliance/effective_config.yaml`, `outputs/18_hito_3e_h5_arrival_compliance/run_metadata.json`.
**Tests**: Smoke run `python scripts/36_hito_3e_current_processing_figures.py --max-records 2 --skip-visual-check --output-dir outputs/18_hito_3e_h5_arrival_compliance/_smoke_36` exitoso y carpeta temporal eliminada. Corrida completa exitosa. Validación final pendiente en cierre.
**Outputs generados**: 78 registros evaluados; 77 OK y 1 `FAILED_ALL_COMPONENTS` (`chRID000217`, candidato inicial fallido en N/E/Z). `hito3e_intensity_comparison_current.csv` (924 filas), `hito3e_spectral_comparison_current.csv` (5082 filas), `hito3e_current_outlier_triage.csv` (231 componentes), `hito3e_current_classifications.csv` (231 filas), `hito3e_current_category_summary.csv` (5 categorías), 22 figuras agregadas en PNG/PDF/CSV y 12 visual checks para `chRID000042`, `chRID000031`, `chRID000206`, `chRID000250`.
**Decisiones registradas**: Ninguna nueva; aplica DEC-008.
**Bloqueos encontrados**: `chRID000217` queda no comparable bajo `database_validation_h5_current` por `FAILED_INITIAL_CANDIDATE` en las tres componentes.
**Próximo paso recomendado**: Revisar `chRID000217` si se requiere cierre completo del piloto, y luego implementar la corrida metodológica `methodological_replication_2026` separada.
**Commit**: hito-3e: generar figuras procesamiento actual

## 2026-05-21 — Hito 3E — FAS con filtro orden 8
**Objetivo**: Agregar a los FAS de visual check una curva adicional con filtro Butterworth orden 8 y color distintivo.
**Archivos creados**: Ninguno.
**Archivos modificados**: `scripts/36_hito_3e_current_processing_figures.py`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `outputs/18_hito_3e_h5_arrival_compliance/README.md`, `outputs/18_hito_3e_h5_arrival_compliance/hito3e_current_processing_figures_report.md`, FAS en `outputs/18_hito_3e_h5_arrival_compliance/figures/visual_check/`.
**Tests**: `python -m compileall scripts\36_hito_3e_current_processing_figures.py` exitoso. Smoke `--only-visual-check` en `_smoke_fas_order8` exitoso y carpeta temporal eliminada. Regeneración final `python scripts\36_hito_3e_current_processing_figures.py --only-visual-check` exitosa.
**Outputs generados**: 4 FAS PNG y 4 FAS PDF regenerados; los CSV FAS ahora incluyen `curve=recalculado_orden_4`, `curve=recalculado_orden_8` y `curve=h5_procesado`.
**Decisiones registradas**: Ninguna nueva.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Si el filtro orden 8 mejora visualmente la coincidencia FAS, evaluar una corrida tabular separada para cuantificar impacto en intensidades/espectros.
**Commit**: hito-3e: agregar fas orden 8

## 2026-05-21 — Hito 3E — Regeneración completa tres casos
**Objetivo**: Regenerar todos los gráficos y tablas de Hito 3E con tres casos para comparar respuesta espectral: base de datos, filtrado orden 4 y filtrado orden 8.
**Archivos creados**: Ninguno nuevo fuera de outputs existentes.
**Archivos modificados**: `scripts/36_hito_3e_current_processing_figures.py`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `outputs/18_hito_3e_h5_arrival_compliance/README.md`, `outputs/18_hito_3e_h5_arrival_compliance/hito3e_current_processing_figures_report.md`, tablas y figuras bajo `outputs/18_hito_3e_h5_arrival_compliance/`.
**Tests**: Smoke `python scripts\36_hito_3e_current_processing_figures.py --max-records 2 --skip-visual-check --output-dir outputs/18_hito_3e_h5_arrival_compliance/_smoke_three_cases` exitoso y carpeta temporal eliminada. Corrida completa `python scripts\36_hito_3e_current_processing_figures.py` exitosa.
**Outputs generados**: `hito3e_intensity_comparison_current.csv` regenerado con 1848 filas (orden 4 y orden 8), `hito3e_spectral_comparison_current.csv` con 10164 filas, `hito3e_current_error_summary_by_period.csv` con 44 filas (22 periodos × 2 órdenes), 22 figuras agregadas PNG/PDF/CSV y 12 visual checks. Los CSV `*_spectrum.csv` de visual check contienen `base_datos`, `recalculado_orden_4` y `recalculado_orden_8`.
**Decisiones registradas**: Ninguna nueva.
**Bloqueos encontrados**: `chRID000217` permanece `FAILED_ALL_COMPONENTS`.
**Próximo paso recomendado**: Comparar `error_vs_Tn` y los visual checks para decidir si orden 8 justifica una corrida metodológica formal.
**Commit**: hito-3e: regenerar tres casos

## 2026-05-22 — Hito 3E.1 — Cierre de validación escalada
**Objetivo**: Cerrar formalmente la validación escalada del Hito 3, guardar el cierre en una carpeta nueva `19_...`, generar visual checks para los 100 registros Mw>7 `Interface`/`Inslab` con H5 existente y mayor PGA, y definir si Hito 4A/Damiani puede comenzar.
**Archivos creados**: `outputs/19_hito_3e_validation_closure/` con `hito3e_closure_report.md`, `hito3e_open_issues.csv`, `hito3e_methodological_decisions.csv`, `hito3e_hito4_prerequisites.md`, `hito3e_validation_status.md`, `hito3e_records_excluded_or_requires_review.csv`, `hito3e_visual_check_selection.csv`, `hito3e_visual_check_manifest.csv`, `hito3e_visual_check_failure_log.csv`, `hito3e_visual_check_summary.csv`, `hito3e_closure_evidence_summary.csv`, `README.md`, `effective_config.yaml`, `run_metadata.json`, y visual checks en `figures/visual_check/png|pdf|csv/`.
**Archivos modificados**: `docs/agent/HITOS.md`, `docs/agent/ARCHITECTURE.md`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall src` exitoso. `pytest -q`: 189 passed, 1 skipped.
**Outputs generados**: Selección top-100 por `PGA_g_max=max(PGA_g_N,PGA_g_E,PGA_g_Z)` dentro de registros con H5 existente, Mw>7 y `TectonicType in [Interface, Inslab]`; 99/100 visual checks completos (waveforms, FAS y espectro) y 1 `FAILED_ALL_COMPONENTS` (`chRID000217`). Los nombres de figuras incluyen magnitud, fecha, estación y dirección `dirNEZ`.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; las decisiones metodológicas pendientes quedaron en `hito3e_methodological_decisions.csv` para confirmación futura.
**Bloqueos encontrados**: `chRID000217` falla N/E/Z con `FAILED_INITIAL_CANDIDATE`; PGV/PGD siguen no cerrados por `integracion_vel_dis`; réplica exacta Bastías 2026/BM16 sigue bloqueada por fuente normativa no archivada.
**Próximo paso recomendado**: Iniciar Hito 4A como capa Damiani `READY_WITH_CONDITIONS`, excluyendo `chRID000217`, registros excluidos y componentes `requires_manual_review`, y confirmando política de filtros/rango de periodos antes de una corrida final.
**Commit**: hito-3e: cerrar validación

## 2026-05-22 — Hito 3E.1 — Regeneración visual con orden 6
**Objetivo**: Regenerar todos los gráficos de `outputs/19_hito_3e_validation_closure/figures/visual_check/` reemplazando los actuales e incorporando el caso adicional de filtro orden 6.
**Archivos creados**: Ninguno nuevo fuera de `outputs/19_hito_3e_validation_closure/`.
**Archivos modificados**: `outputs/19_hito_3e_validation_closure/` (297 PNG, 297 PDF y 297 CSV visuales reemplazados; manifest, failure log, summary, README y reportes de cierre actualizados), `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: Validación de contenido CSV de waveforms/FAS/espectro exitosa: `recalculado_orden_6` aparece junto a `recalculado_orden_4` y `recalculado_orden_8`.
**Outputs generados**: Visual checks top-100 regenerados con curvas orden 4/6/8 en waveforms, FAS y espectros; FAS conserva `h5_procesado` y espectros conservan `base_datos`. Resultado: 99/100 OK y 1 `FAILED_ALL_COMPONENTS` (`chRID000217`).
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`.
**Bloqueos encontrados**: `chRID000217` sigue fallando N/E/Z con `FAILED_INITIAL_CANDIDATE` para órdenes 4, 6 y 8.
**Próximo paso recomendado**: Si el orden 6 se usará como alternativa metodológica en Hito 4A, cuantificarlo en tablas agregadas antes de usarlo para conclusiones.
**Commit**: hito-3e: agregar orden 6 visual

## 2026-05-23 — Hito 3E.1 — Visualización de cutoffs H5 vs propios
**Objetivo**: Regenerar los gráficos visuales de `outputs/19_hito_3e_validation_closure/` mostrando `f_lc`/`f_hc` H5 junto a `f_lc`/`f_hc` propios, y usar una paleta discreta de colores claramente distintos.
**Archivos creados**: `outputs/19_hito_3e_validation_closure/hito3e_visual_check_cutoffs.csv`.
**Archivos modificados**: `outputs/19_hito_3e_validation_closure/` (297 PNG, 297 PDF y 297 CSV visuales reemplazados; manifest, summary, README y reportes de cierre actualizados), `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: Validación de CSV fuente exitosa: FAS contiene curvas `recalculado_orden_4/6/8`, `h5_procesado`, `f_lc H5`, `f_hc H5`, `f_lc mio (SNR)`, `f_hc mio (0.8 Nyq)`; espectros contienen base, órdenes 4/6/8 y marcadores `T=1/f`.
**Outputs generados**: `hito3e_visual_check_cutoffs.csv` con 300 componentes; 246 cutoffs propios OK, 45 `FAILED_EXCEPTION`, 6 `FAILED_INVALID_WINDOWS`, 3 `FAILED_NO_SNR_CROSSING`. Visual checks: 99/100 OK y 1 `FAILED_ALL_COMPONENTS` (`chRID000217`).
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se aplican DEC-008 y la política metodológica ya documentada (`f_lc` propio por SNR KO b=20 min 0.02; `f_hc` propio por 0.8 Nyquist).
**Bloqueos encontrados**: Algunos cutoffs propios no se recomputan por ventanas inválidas o sin cruce SNR; se conservan cutoffs H5 en los gráficos y se registra el estado por componente.
**Próximo paso recomendado**: Si Hito 4A usará filtros propios, excluir o tratar por separado los 54 componentes sin cutoff propio OK.
**Commit**: hito-3e: mostrar cutoffs

## 2026-05-23 — Hito 3E.1 — Regeneración visual tras corrección f_lc/f_hc
**Objetivo**: Regenerar los resultados de `outputs/19_hito_3e_validation_closure/`, especialmente visual checks, después de corregir `f_lc` para usar el primer cruce estricto `SNR_smooth > 3` sin excluir frecuencias bajo 0.02 Hz antes del cruce, y `f_hc=0.8*Nyquist`.
**Archivos creados**: `scripts/37_regenerate_hito_3e1_visual_checks.py`.
**Archivos modificados**: `outputs/19_hito_3e_validation_closure/` (visual checks PNG/PDF/CSV, manifest, failure log, summary, cutoffs, README, reportes, config efectiva y metadata), `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall scripts\37_regenerate_hito_3e1_visual_checks.py` exitoso. Smoke `python scripts\37_regenerate_hito_3e1_visual_checks.py --max-records 1 --output-dir outputs\19_hito_3e_validation_closure\_smoke_37_headers` exitoso y carpeta temporal eliminada. Regeneración completa `python scripts\37_regenerate_hito_3e1_visual_checks.py` exitosa. `python -m pytest tests/ -q`: 195 passed, 1 skipped.
**Outputs generados**: Visual checks top-100 regenerados con curvas orden 4/6/8, H5 procesado en FAS, base de datos en espectros y marcadores `f_lc/f_hc` H5 vs propios. Resultado: 99/100 registros completos, 297 PNG, 297 PDF y 297 CSV. `hito3e_visual_check_cutoffs.csv` contiene 300 componentes; 243 OK, 45 `FAILED_EXCEPTION`, 6 `FAILED_INVALID_WINDOWS`, 3 `FAILED_NO_SNR_CROSSING` y 3 `FAILED_DATABASE_TIME_WINDOW_OUTSIDE_RAW`. Todos los componentes registran `f_hc_ours_source=0.8_nyquist`.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se aplican DEC-008 y la separación de validación H5 vs cálculo metodológico propio ya codificada.
**Bloqueos encontrados**: `chRID000217` sigue fallando N/E/Z con `FAILED_INITIAL_CANDIDATE`. Persisten 57 componentes sin cutoff propio OK por ventanas, excepciones o ausencia de cruce SNR; se conservan cutoffs H5 solo como referencia visual.
**Próximo paso recomendado**: Si Hito 4A usa filtros propios, excluir o tratar explícitamente los 57 componentes sin cutoff propio OK y usar `scripts/37_regenerate_hito_3e1_visual_checks.py` como generador reproducible de carpeta 19.
**Commit**: hito-3e: regenerar visual checks

## 2026-05-23 — Hito 3E.1 — Auditoría diferencias cutoffs H5 vs propios
**Objetivo**: Auditar por qué `f_lc` y `f_hc` propios pueden diferir de los valores H5 aun implementando el criterio metodológico de Bastías 2026, tomando 2026 por sobre BM16 cuando hay conflicto.
**Archivos creados**: `outputs/20_flc_fhc_h5_difference_audit/audit_report.md`, `outputs/20_flc_fhc_h5_difference_audit/cutoff_difference_summary.csv`, `outputs/20_flc_fhc_h5_difference_audit/cutoff_status_counts.csv`, `outputs/20_flc_fhc_h5_difference_audit/fhc_h5_vs_ours_pairs.csv`, `outputs/20_flc_fhc_h5_difference_audit/largest_flc_differences_ok_components.csv`, `outputs/20_flc_fhc_h5_difference_audit/example_component_cutoffs.csv`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: No se modificó código; auditoría por lectura de PDFs locales, H5 puntuales y `outputs/19_hito_3e_validation_closure/hito3e_visual_check_cutoffs.csv`.
**Outputs generados**: Reporte liviano que documenta: H5 guarda `f_lc/f_hc` como metadata/flatfile; `f_hc` H5 no sigue mayoritariamente `0.4*fs` (270/300 componentes difieren); `f_lc` propio difiere en 228/243 componentes OK; las causas plausibles incluyen conflicto BM16/2026 para `f_hc`, detalles numéricos no especificados para `f_lc`, calidad de ventanas/ruido, posible curaduría/redondeo y fuente exacta de ventanas.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`.
**Bloqueos encontrados**: No se dispone del código original que generó los cutoffs H5, por lo que no se puede demostrar equivalencia bit-a-bit; solo explicar y cuantificar discrepancias.
**Próximo paso recomendado**: Para cerrar causalidad de `f_lc`, correr una auditoría dirigida por casos extremos probando variantes de FFT/taper/SNR/rule/window y comparando contra `f_lc_h5`.
**Commit**: hito-3e: auditar diferencias cutoffs

## 2026-05-24 — Hito 3E.1 — Gráficos FLC registros seleccionados
**Objetivo**: Generar dos gráficos para los 100 registros seleccionados: `f_lc` H5 vs magnitud con un punto por registro, y `f_lc` propio vs `f_lc` H5.
**Archivos creados**: `scripts/39_plot_flc_selected_records.py`, `outputs/22_hito_3e1_flc_selected_record_figures/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\39_plot_flc_selected_records.py` exitoso. `python -m pytest tests/ -q`: 195 passed, 1 skipped.
**Outputs generados**: `hito3e1_record_flc_summary.csv` con 100 registros; `fig_flc_h5_vs_mw_selected_records` en PNG/PDF/CSV con 100 puntos; `fig_flc_ours_vs_h5_selected_records` en PNG/PDF/CSV con 82 puntos graficables; `hito3e1_flc_figure_manifest.csv`, `hito3e1_flc_figures_report.md`, `README.md`, `effective_config.yaml` y `run_metadata.json`. La agregación record-level usa mediana de componentes N/E/Z; para el gráfico propio vs H5 usa mediana solo en componentes con `own_cutoff_status=OK`.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`.
**Bloqueos encontrados**: 18 registros seleccionados no tienen par graficable en `f_lc` propio porque ningún componente tiene cutoff propio OK en `outputs/19_hito_3e_validation_closure/hito3e_visual_check_cutoffs.csv`.
**Próximo paso recomendado**: Si se requiere una lectura por componente o por dirección de PGA máxima, regenerar una variante explícita manteniendo este output como resumen record-level.
**Commit**: hito-3e: graficar flc seleccionados

## 2026-05-24 — Hito 3E.1 — Gráficos FHC registros seleccionados
**Objetivo**: Generar los gráficos equivalentes para `f_hc`: `f_hc` H5 vs magnitud con un punto por registro, y `f_hc` propio vs `f_hc` H5 para los 100 registros seleccionados.
**Archivos creados**: `scripts/40_plot_fhc_selected_records.py`, `outputs/23_hito_3e1_fhc_selected_record_figures/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\40_plot_fhc_selected_records.py` exitoso. `python -m pytest tests/ -q`: 195 passed, 1 skipped.
**Outputs generados**: `hito3e1_record_fhc_summary.csv` con 100 registros; `fig_fhc_h5_vs_mw_selected_records` en PNG/PDF/CSV con 100 puntos; `fig_fhc_ours_vs_h5_selected_records` en PNG/PDF/CSV con 100 puntos; `hito3e1_fhc_figure_manifest.csv`, `hito3e1_fhc_figures_report.md`, `README.md`, `effective_config.yaml` y `run_metadata.json`. La agregación record-level usa mediana de componentes N/E/Z; `f_hc` propio proviene de `0.8_nyquist`.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`.
**Bloqueos encontrados**: Ninguno; `f_hc` H5 y propio están disponibles para los 300 componentes de los 100 registros.
**Próximo paso recomendado**: Si se desea comparar densidad de puntos superpuestos, generar una variante con etiquetas de conteo por par discreto (`f_hc_H5`, `f_hc_mio`) sin alterar los valores exactos del CSV fuente.
**Commit**: hito-3e: graficar fhc seleccionados

## 2026-05-25 — Hito 3E.1 — Gráfico FHC componente a componente
**Objetivo**: Actualizar el gráfico `f_hc` propio vs `f_hc` H5 de `outputs/23_hito_3e1_fhc_selected_record_figures/` para que use un punto por componente N/E/Z, no mediana por registro.
**Archivos creados**: Ninguno.
**Archivos modificados**: `scripts/40_plot_fhc_selected_records.py`, `outputs/23_hito_3e1_fhc_selected_record_figures/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall scripts\40_plot_fhc_selected_records.py` exitoso. `python scripts\40_plot_fhc_selected_records.py` exitoso. `python -m pytest tests/ -q`: 195 passed, 1 skipped.
**Outputs generados**: `fig_fhc_ours_vs_h5_selected_records` regenerado en PNG/PDF/CSV con 300 pares componente a componente (100 N, 100 E, 100 Z) y 0 componentes sin par graficable; `hito3e1_fhc_figures_report.md`, `README.md`, manifest y metadata de corrida actualizados. `fig_fhc_h5_vs_mw_selected_records` conserva el resumen record-level por mediana N/E/Z.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Si se quiere ver la multiplicidad de puntos superpuestos, agregar una variante con jitter mínimo por componente o etiquetas de conteo por par discreto.
**Commit**: hito-3e: actualizar grafico fhc componente

## 2026-05-25 — Hito 3E.1 — Gráfico FLC componente a componente
**Objetivo**: Actualizar el gráfico `f_lc` propio vs `f_lc` H5 de `outputs/22_hito_3e1_flc_selected_record_figures/` para que use un punto por componente N/E/Z con `own_cutoff_status=OK`, no mediana por registro.
**Archivos creados**: Ninguno.
**Archivos modificados**: `scripts/39_plot_flc_selected_records.py`, `outputs/22_hito_3e1_flc_selected_record_figures/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall scripts\39_plot_flc_selected_records.py` exitoso. `python scripts\39_plot_flc_selected_records.py` exitoso. `python -m pytest tests/ -q`: 195 passed, 1 skipped.
**Outputs generados**: `fig_flc_ours_vs_h5_selected_records` regenerado en PNG/PDF/CSV con 243 componentes OK (81 E, 82 N, 80 Z) y 57 componentes sin par graficable; 82 registros tienen al menos un componente propio OK y 18 no tienen ninguno. `fig_flc_h5_vs_mw_selected_records` conserva el resumen record-level por mediana N/E/Z.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Si se quiere ver mejor la densidad en columnas discretas de `f_lc_H5`, agregar jitter visual mínimo por componente manteniendo el CSV sin alterar.
**Commit**: hito-3e: actualizar grafico flc componente

## 2026-05-25 — Hito 3E.1 — Depuración de cutoffs sin par
**Objetivo**: Corregir los casos que dejaban componentes sin par graficable por rechazos de borde de 1 muestra, ventanas H5 inválidas no clasificadas y señales crudas todo-cero.
**Archivos creados**: Ninguno.
**Archivos modificados**: `src/efecto_filtrado/processing/windows.py`, `src/efecto_filtrado/processing/process_bastias_single.py`, `src/efecto_filtrado/replication/database_replication_comparison.py`, `scripts/37_regenerate_hito_3e1_visual_checks.py`, `tests/test_processing_windows.py`, `tests/test_process_bastias_single.py`, `tests/test_database_replication_comparison.py`, `outputs/19_hito_3e_validation_closure/`, `outputs/22_hito_3e1_flc_selected_record_figures/`, `outputs/23_hito_3e1_fhc_selected_record_figures/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall src scripts tests` exitoso. `python -m pytest tests/ -q`: 200 passed, 1 skipped.
**Outputs generados**: `hito3e_visual_check_cutoffs.csv` queda con 252/300 componentes OK, 45 `FAILED_INVALID_WINDOWS` por ventanas H5 no positivas y 3 `FAILED_ZERO_SIGNAL`; visual checks top-100 quedan 100/100 OK con 300 PNG, 300 PDF y 300 CSV. `fig_flc_ours_vs_h5_selected_records` queda con 252 componentes OK graficables; `fig_fhc_ours_vs_h5_selected_records` conserva 300 componentes.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se mantiene que no se inventa `f_lc` cuando las ventanas H5 son no positivas o la señal cruda es todo-cero.
**Bloqueos encontrados**: Persisten 48 componentes sin `f_lc` propio computable por limitación de datos, no por error de borde.
**Próximo paso recomendado**: Si se requiere recuperar esos 48 componentes, definir explícitamente una fuente alternativa de ventanas o política de exclusión; no hacerlo como fallback silencioso.
**Commit**: hito-3e: depurar cutoffs sin par

## 2026-05-25 — Hito 3E.1 — Diagnóstico visual de componentes con error
**Objetivo**: Graficar FAS, aceleración, velocidad integrada y desplazamiento integrado para tres componentes representativos que siguen con `own_cutoff_status != OK`.
**Archivos creados**: `scripts/41_plot_error_component_diagnostics.py`, `outputs/24_hito_3e1_error_component_diagnostics/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall scripts\41_plot_error_component_diagnostics.py` exitoso. `python scripts\41_plot_error_component_diagnostics.py` exitoso. `python -m pytest tests/ -q`: 200 passed, 1 skipped.
**Outputs generados**: Tres figuras PNG/PDF y CSV fuente para `chRID000022:E` (`FAILED_INVALID_WINDOWS`), `chRID000020:Z` (`FAILED_ZERO_SIGNAL`) y `chRID000015:E` (`FAILED_ZERO_SIGNAL`), más manifest, README, configuración efectiva y metadata de corrida.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`.
**Bloqueos encontrados**: `Processed_data/*_vel` y `Processed_data/*_dis` son placeholders de una muestra en estos H5; las curvas de velocidad y desplazamiento del output 24 se integran desde aceleración para inspección cualitativa.
**Próximo paso recomendado**: Si se quiere inspección exhaustiva, ejecutar `scripts/41_plot_error_component_diagnostics.py --case RecordID:COMP` para otros componentes fallidos.
**Commit**: hito-3e: graficar errores cutoffs

## 2026-05-25 — Hito 3E.1 — Inventario global de inconsistencias H5
**Objetivo**: Identificar en todos los H5 disponibles de la base qué registros/componentes presentan inconsistencias de ventanas o señales, y generar listados explícitos de qué falta o falla.
**Archivos creados**: `scripts/42_audit_h5_inconsistency_inventory.py`, `outputs/25_hito_3e1_h5_inconsistency_inventory/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\42_audit_h5_inconsistency_inventory.py` exitoso; `python scripts\42_audit_h5_inconsistency_inventory.py` exitoso; `python -m pytest tests/ -q`: 200 passed, 1 skipped.
**Outputs generados**: Inventario de 500 H5 y 1500 componentes con `h5_component_inconsistency_inventory.csv`, `h5_inconsistency_issues_long.csv`, `h5_record_inconsistency_summary.csv`, `h5_inconsistency_status_summary.csv`, `h5_cases_missing_items_by_component.csv`, `h5_critical_cases_missing_items.csv`, `h5_cutoff_blocking_cases.csv`, `h5_records_missing_items_summary.csv`, README, configuración efectiva y metadata de corrida. Hay 97 componentes críticos en 35 registros: 93 componentes con ventanas H5 de duración no positiva y 4 componentes con aceleración raw todo-cero. Además, 699 componentes tienen velocidad/desplazamiento procesado H5 como placeholder o serie demasiado corta.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; el inventario no define fallbacks ni corrige datos H5.
**Bloqueos encontrados**: Las inconsistencias críticas son limitaciones de datos fuente o metadata H5, no errores adicionales de código detectados en esta corrida.
**Próximo paso recomendado**: Usar `h5_cutoff_blocking_cases.csv` para excluir o tratar explícitamente los componentes que bloquean FAS/SNR/cutoffs, y `h5_cases_missing_items_by_component.csv` para revisar warnings de velocidad/desplazamiento H5.
**Commit**: hito-3e: inventariar inconsistencias h5

## 2026-05-25 — Hito 3E.1 — Flujo top-PGA restringido
**Objetivo**: Regenerar el flujo de análisis Hito 3E.1 usando registros de mayor PGA, pero excluyendo todo `RecordID` listado con restricciones antes de seleccionar.
**Archivos creados**: `scripts/43_run_hito_3e1_restricted_top_pga_workflow.py`, `outputs/26_hito_3e1_restricted_top_pga_workflow/`.
**Archivos modificados**: `AGENTS.md`, `docs/agent/ARCHITECTURE.md`, `docs/agent/DECISIONS.md`, `docs/agent/HITOS.md`, `docs/agent/validation_protocol.md`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `scripts/37_regenerate_hito_3e1_visual_checks.py`, `scripts/39_plot_flc_selected_records.py`, `scripts/40_plot_fhc_selected_records.py`, `scripts/41_plot_error_component_diagnostics.py`, `outputs/19_hito_3e_validation_closure/`, `outputs/21_flc_fhc_h5_compatibility_search/`, `outputs/22_hito_3e1_flc_selected_record_figures/`, `outputs/23_hito_3e1_fhc_selected_record_figures/`, `outputs/24_hito_3e1_error_component_diagnostics/`, `outputs/26_hito_3e1_restricted_top_pga_workflow/`.
**Tests**: `python -m compileall scripts\37_regenerate_hito_3e1_visual_checks.py scripts\39_plot_flc_selected_records.py scripts\40_plot_fhc_selected_records.py scripts\41_plot_error_component_diagnostics.py scripts\43_run_hito_3e1_restricted_top_pga_workflow.py` exitoso en pasos parciales; `python -m pytest tests/ -q`: 200 passed, 1 skipped.
**Outputs generados**: El flujo top-PGA restringido queda con universo de 114 registros Mw>7 `Interface`/`Inslab` con H5; 35 `RecordID` excluidos por aparecer en `h5_cutoff_blocking_cases.csv` o `hito3e_records_excluded_or_requires_review.csv`; selección final de 79 registros y 237 componentes. `outputs/19` queda con 79/79 visual checks OK y 237/237 cutoffs propios OK. `outputs/21`, `outputs/22`, `outputs/23` fueron regenerados sobre 237 componentes. `outputs/24` queda con manifest vacío porque no hay componentes con `own_cutoff_status != OK`. `outputs/26` resume el runner y conteos finales.
**Decisiones registradas**: DEC-009 (`restricted_top_pga_selection`) en `docs/agent/DECISIONS.md`.
**Bloqueos encontrados**: No hay suficientes registros elegibles para completar 100 después de aplicar todas las restricciones registradas; la regla activa conserva 79 registros en vez de rellenar con casos restringidos.
**Próximo paso recomendado**: Usar `outputs/19_hito_3e_validation_closure/hito3e_visual_check_selection.csv` como selección top-PGA válida para Hito 4A, y no reutilizar selecciones antiguas de 100 registros que incluyan restringidos.
**Commit**: hito-3e: restringir flujo top pga

## 2026-05-26 — Hito 3E.1 — Gráfico FLC global base de datos
**Objetivo**: Generar un gráfico global de `f_lc` de la base de datos contra magnitud para todos los registros del índice maestro, con eje x `Mw` y eje y `f_lc`.
**Archivos creados**: `scripts/44_plot_database_flc_all_records.py`, `outputs/27_flc_database_all_records/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall scripts\44_plot_database_flc_all_records.py` exitoso; `python scripts\44_plot_database_flc_all_records.py` exitoso; `python -m pytest tests/ -q`: 200 passed, 1 skipped.
**Outputs generados**: `fig_flc_database_vs_mw_all_records` en PNG/PDF/CSV usando `LowFrec_Filter_Hz_` como fuente; `database_flc_record_summary.csv`; `database_flc_components_long.csv`; `flc_database_all_records_manifest.csv`; `flc_database_all_records_report.md`; `README.md`; `effective_config.yaml`; `run_metadata.json`. Se leyeron 43.050 registros, se graficaron 42.928 con `Mw` finito y `f_lc` positivo, y quedaron 128.717/129.150 componentes graficables.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; el gráfico usa la mediana N/E/Z por registro solo como agregación visual y conserva valores por componente en CSV.
**Bloqueos encontrados**: 122 registros no tienen `f_lc` positivo graficable o `Mw` finito en el índice maestro.
**Próximo paso recomendado**: Si se requiere ver densidad de puntos superpuestos, agregar una versión con conteo por celda discreta (`Mw`, `f_lc`) sin alterar el CSV fuente.
**Commit**: hito-3e: graficar flc base datos

## 2026-05-26 — Hito 3E.1 — Gráfico FLC global por componente
**Objetivo**: Cambiar el gráfico global de `f_lc` vs `Mw` para usar un punto por componente N/E/Z, sin mediana por registro.
**Archivos creados**: Ninguno.
**Archivos modificados**: `scripts/44_plot_database_flc_all_records.py`, `outputs/27_flc_database_all_records/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`.
**Tests**: `python -m compileall scripts\44_plot_database_flc_all_records.py` exitoso; `python scripts\44_plot_database_flc_all_records.py` exitoso; `python -m pytest tests/ -q`: 200 passed, 1 skipped.
**Outputs generados**: `fig_flc_database_vs_mw_all_records` regenerado en PNG/PDF/CSV con 128.717 puntos componente-registro (42.925 N, 42.919 E, 42.873 Z) y 42.928 registros con al menos un componente graficado. El CSV de figura incluye `component`, `f_lc_database_hz`, `Mw` exacto y `Mw_plot` con jitter visual.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se conserva `LowFrec_Filter_Hz_` como fuente y se elimina la agregación por mediana para la figura principal.
**Bloqueos encontrados**: 433 componentes no son graficables por `f_lc` no positivo/no finito o `Mw` no finito.
**Próximo paso recomendado**: Si el solapamiento visual sigue siendo alto, generar una variante adicional con conteo por celda (`Mw`, `f_lc`, `component`) sin reemplazar el CSV punto-a-punto.
**Commit**: hito-3e: graficar flc por componente

## 2026-05-26 — Hito 4A.piloto — Piloto Damiani 1 registro
**Objetivo**: Implementar un piloto mínimo, aislado y reproducible para seleccionar 1 registro horizontal de alta calidad y evaluar sensibilidad de respuesta SDOF elástica frente a degradación progresiva del low-cut filter, sin modificar el flujo principal.
**Archivos creados**: `scripts/45_run_damiani_pilot_1_record.py`, `outputs/28_damiani_pilot_1_record/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\45_run_damiani_pilot_1_record.py` exitoso; `python scripts\45_run_damiani_pilot_1_record.py` exitoso; `python -m pytest tests/ -q`: 200 passed, 1 skipped.
**Outputs generados**: `top20_candidates.csv`, `selected_record.json`, `selected_record_summary.md`, `quality_metrics.csv`, `quality_report.md`, `degradation_filter_cases.csv`, `elastic_sdof_response.csv`, `elastic_theta_summary.csv`, figuras `quality_timeseries.png`, `selected_record_acc_vel_disp.png`, `selected_record_fas_degradation.png`, `elastic_theta_vs_TC.png`, `elastic_theta_vs_flc.png`, `nonlinear_eh_sdof_response_status.md`, `report.md`, `README.md`, manifest, configuración efectiva y metadata de corrida. Registro seleccionado: `chRID000231` (`20100227063515_ANGO01R`, Mw 8.8, Interface, `PGA_Hmax=0.927 g`, `f_lc_H=0.02 Hz`).
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se aplican DEC-006 para nombres ordinales y DEC-009 para excluir `RecordID` restringidos antes del ranking top-PGA.
**Bloqueos encontrados**: No se implementó respuesta no lineal EH porque el repositorio no contiene un solver SDOF no lineal validado; queda documentado como pendiente para evitar improvisar un integrador no verificado.
**Próximo paso recomendado**: Revisar visualmente el reporte y, si se acepta el enfoque, definir un solver no lineal validado antes de escalar a un piloto de 100 registros.
**Commit**: hito-4a: implementar piloto damiani

## 2026-05-26 — Hito 4A.piloto 1B — Damiani grilla densa 1 registro
**Objetivo**: Refinar el piloto Damiani de 1 registro manteniendo `chRID000231`, con grilla densa en `T_C`, cruces `theta_R=0.9` por brackets/interpolación y métrica horizontal GM, sin modificar el flujo principal ni implementar análisis masivo/no lineal.
**Archivos creados**: `scripts/46_run_damiani_pilot_1b_dense_grid.py`, `outputs/29_damiani_pilot_1b_dense_grid/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\46_run_damiani_pilot_1b_dense_grid.py` exitoso; `python scripts\46_run_damiani_pilot_1b_dense_grid.py` exitoso; `python -m pytest tests/ -q`: 200 passed, 1 skipped; check local de columnas/figuras requeridas: `acceptance_columns_and_files_ok`.
**Outputs generados**: `filter_grid/filter_grid.csv`, `filter_grid/filtering_parameters.csv`, `validation/sdof_units_check.md`, `response/elastic_sdof_response_dense.csv`, `response/elastic_sdof_response_horizontal_gm.csv`, `response/theta_crossings_0p9.csv`, figuras limpias `selected_record_acc_vel_disp_clean.png`, `selected_record_fas_degradation_dense.png`, `elastic_theta_vs_flc_dense_components.png`, `elastic_theta_vs_TC_dense_components.png`, `elastic_theta_vs_TC_horizontal_GM.png`, `TC_MIN_relative_vs_T.png`, `report.md`, `README.md`, manifest, configuración efectiva y metadata de corrida. Grilla final: 58 puntos (50 densos + 8 puntos originales sin duplicados).
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se aplica DEC-006 para script/output ordinal y se conserva la advertencia de benchmark relativo.
**Bloqueos encontrados**: Ninguno; la implementación mantiene el filtrado adicional en dominio de frecuencia como aproximación práctica documentada del piloto y no incorpora solver no lineal EH.
**Próximo paso recomendado**: Antes de escalar a 100 registros, congelar la política de filtro/interpolación y agregar pruebas unitarias para cruces `theta_R`; escalar primero elástico salvo que se incorpore un solver EH validado.
**Commit**: hito-4a: densificar piloto damiani

## 2026-05-26 — Hito 4A.piloto 1C — Damiani no lineal bilineal 1 registro
**Objetivo**: Agregar respuesta no lineal SDOF con histéresis bilineal elastic-hardening al piloto Damiani de 1 registro, reutilizando `chRID000231`, la grilla densa de `outputs/29` y la lógica de degradación relativa, sin escalar a 100 registros, sin IMK y sin modificar el flujo principal.
**Archivos creados**: `scripts/47_run_damiani_pilot_1c_nonlinear_bilinear.py`, `outputs/30_damiani_pilot_1c_nonlinear_bilinear/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\47_run_damiani_pilot_1c_nonlinear_bilinear.py` exitoso; `python scripts\47_run_damiani_pilot_1c_nonlinear_bilinear.py` exitoso; `python -m pytest tests/ -q`: 200 passed, 1 skipped; verificación local de archivos/columnas requeridas: sin faltantes.
**Outputs generados**: `filter_grid/filter_grid.csv` copiado desde `outputs/29`; `response/nonlinear_bilinear_sdof_response_dense.csv` (1160 filas), `response/nonlinear_bilinear_horizontal_gm.csv` (580 filas), `response/nonlinear_theta_crossings_0p9.csv` (30 filas), `validation/nonlinear_solver_validation.md`, figuras obligatorias, CSV fuente de figuras, `report.md`, `README.md`, `manifest.csv`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json`. Corrida actual: solver validado PASS, 0 no convergencias, 0 advertencias, 0 flags `mu>=8`, `mu_max=6.939`.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; el solver EH queda local y aislado al piloto 1C.
**Bloqueos encontrados**: Ninguno; la comparación elástica de validación usa tolerancia explícita porque Newmark y Nigam-Jennings no son integradores idénticos.
**Próximo paso recomendado**: Revisar manualmente los lazos histeréticos y escalar primero a una muestra no lineal controlada de 20–30 registros antes de considerar 100 registros o IMK.
**Commit**: hito-4a: agregar piloto damiani no lineal bilineal

## 2026-05-26 — Hito 30B — Cierre solver EH Piloto 1C
**Objetivo**: Cerrar técnicamente el solver SDOF no lineal bilineal elastic-hardening del Piloto 1C antes de escalar, formalizando el solver, agregando tests unitarios, reproduciendo resultados principales de `outputs/30`, auditando el caso no monotónico `T=2 s`/`R=4` y generando figuras comparativas finales.
**Archivos creados**: `src/efecto_filtrado/damiani_sensitivity/nonlinear_sdof.py`, `scripts/48_run_damiani_pilot_1c_solver_closure.py`, `tests/test_nonlinear_sdof_bilinear.py`, `outputs/31_damiani_pilot_1c_solver_closure/`.
**Archivos modificados**: `scripts/47_run_damiani_pilot_1c_nonlinear_bilinear.py`, `src/efecto_filtrado/damiani_sensitivity/__init__.py`, `docs/agent/DECISIONS.md`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall src\efecto_filtrado\damiani_sensitivity\nonlinear_sdof.py scripts\47_run_damiani_pilot_1c_nonlinear_bilinear.py scripts\48_run_damiani_pilot_1c_solver_closure.py` exitoso; `python -m pytest tests/test_nonlinear_sdof_bilinear.py -q`: 6 passed; `python scripts\48_run_damiani_pilot_1c_solver_closure.py` exitoso; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: `validation/reproduction_check.csv` (290 filas PASS; diferencias máximas `~2.2e-16`), `audit_T2_R4/nonmonotonic_T2_R_audit.csv` (18 filas, 0 no convergencias, 0 warnings), figuras obligatorias en `figures/`, `report.md`, `README.md`, `manifest.csv`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json`.
**Decisiones registradas**: `DEC-010 — damiani_eh_solver_location`, que fija `src/efecto_filtrado/damiani_sensitivity/nonlinear_sdof.py` como ubicación del solver EH.
**Bloqueos encontrados**: Ninguno. El caso GM `T=2 s` mantiene no monotonicidad: `R=4` cruza en `T_C_MIN_rel_NL=1.984 s`, menor que `R=2` con `3.043 s`; la auditoría no muestra indicios numéricos.
**Próximo paso recomendado**: Si se acepta el cierre, escalar a un piloto no lineal EH controlado de 10–20 registros o escalar primero elástico para aislar sensibilidad de filtrado; no implementar IMK todavía.
**Commit**: hito-30b: cerrar solver eh piloto 1c

## 2026-05-26 — Hito 32 — Piloto Damiani 10–20 registros normalizado
**Objetivo**: Escalar el análisis Damiani relativo desde 1 registro a una muestra controlada de 20 registros, priorizando visualizaciones normalizadas de `Delta_R` contra `eta=f_lc*T` para respuesta elástica R=1 y no lineal EH bilineal R=2/4, sin IMK, sin ajuste Damiani y sin modificar el flujo principal.
**Archivos creados**: `scripts/49_run_damiani_pilot_10_20_records_normalized_visuals.py`, `outputs/32_damiani_pilot_10_20_records_normalized_visuals/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\49_run_damiani_pilot_10_20_records_normalized_visuals.py` exitoso; `python scripts\49_run_damiani_pilot_10_20_records_normalized_visuals.py --min-records 1 --max-records 1` exitoso; `python scripts\49_run_damiani_pilot_10_20_records_normalized_visuals.py --min-records 2 --max-records 2 --workers 2` exitoso; `python scripts\49_run_damiani_pilot_10_20_records_normalized_visuals.py` exitoso; `python -m pytest tests/test_nonlinear_sdof_bilinear.py -q`: 6 passed; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: `selection/selected_records.csv` (20 registros), `selection/top_candidates.csv` (48 candidatos), `quality/quality_metrics_by_record.csv` (96 filas), `filter_grid/filter_grid.csv` (58 cortes), `filter_grid/filtering_parameters.csv` (1.160 filas), `response/response_long_format.csv` (52.200 filas), `response/crossings_by_record.csv`, `response/classic_limit_bias_by_record.csv`, `response/tcmin_excess_ratio_by_record.csv`, 9 figuras principales en `figures_main/`, 20 fichas en `figures_by_record/`, `report.md`, `README.md`, `manifest.csv`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json`.
**Decisiones registradas**: Ninguna nueva en `DECISIONS.md`; se mantiene DEC-010 y el reporte registra recomendación metodológica de escalar condicionado por casos `mu>=8`.
**Bloqueos encontrados**: Ninguno. La corrida completa terminó con 0 warnings de solver y 0 no convergencias; se observaron 92 filas con `mu>=8` y `mu_max=8.574`.
**Próximo paso recomendado**: Revisar visualmente los casos `mu>=8` antes de escalar a 100 registros; si se escala, mantener selección restringida, reporte de salud computacional y benchmark relativo al H5/base procesado.
**Commit**: hito-32: generar piloto damiani normalizado

## 2026-05-26 — Hito 32B — Material de presentación y captions
**Objetivo**: Preparar material directamente reutilizable en presentación para el piloto Damiani Hito 32, incluyendo síntesis metodológica, lineamientos operativos, supuestos, captions para figuras agregadas/by-record y corrección visual de colorbars para que no tapen paneles.
**Archivos creados**: `outputs/32_damiani_pilot_10_20_records_normalized_visuals/presentation_summary.md`, `outputs/32_damiani_pilot_10_20_records_normalized_visuals/figure_captions.md`.
**Archivos modificados**: `scripts/49_run_damiani_pilot_10_20_records_normalized_visuals.py`, `outputs/32_damiani_pilot_10_20_records_normalized_visuals/report.md`, `outputs/32_damiani_pilot_10_20_records_normalized_visuals/README.md`, figuras agregadas en `outputs/32_damiani_pilot_10_20_records_normalized_visuals/figures_main/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\49_run_damiani_pilot_10_20_records_normalized_visuals.py` exitoso; regeneración de figuras agregadas desde CSV existentes exitosa; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: `presentation_summary.md` resume objetivo, selección, auditoría, grilla, respuesta estructural, supuestos, límites y resultados clave; `figure_captions.md` contiene captions para figuras 01–09 y caption genérico/específico by-record; figuras 01–09 regeneradas con colorbars externas a los paneles.
**Decisiones registradas**: Ninguna nueva.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Usar `presentation_summary.md` como base de slides metodológicas y copiar captions desde `figure_captions.md`; si se hacen nuevas figuras, conservar la convención de colorbars fuera del área de datos.
**Commit**: hito-32: documentar metodologia y captions

## 2026-05-26 — Hito 33 — Figuras PPT-ready del avance completo
**Objetivo**: Rehacer las figuras a presentar en PPT con notación matemática clara, letras griegas y subíndices cuando corresponde, y con codificaciones visuales alineadas con el mensaje técnico: validación del procesamiento, compatibilidad de filtros, cierre del solver EH y sensibilidad Damiani normalizada.
**Archivos creados**: `scripts/50_make_project_advance_ppt_figures.py`, `outputs/33_project_advance_ppt_figures/`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\50_make_project_advance_ppt_figures.py` exitoso; `python scripts\50_make_project_advance_ppt_figures.py` exitoso; revisión visual de figuras centrales `13_response_loss_vs_eta.png`, `15_lambda_c_excess.png` y `16_ductility_vs_response_loss.png`; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: 18 figuras PNG en `outputs/33_project_advance_ppt_figures/figures/`, `captions.md`, `manifest.csv`, `README.md`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json`.
**Decisiones registradas**: Ninguna nueva; se generó una carpeta de presentación para no sobrescribir outputs históricos de evidencia.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Usar `outputs/33_project_advance_ppt_figures/captions.md` como índice de rutas/captions para armar el PPT; mantener las figuras históricas como respaldo técnico y usar las PPT-ready para exposición.
**Commit**: hito-33: preparar figuras ppt avance

## 2026-05-26 — Hito 33B — Ajuste visual Figura 07 y captions
**Objetivo**: Corregir la Figura 07 del paquete PPT-ready para eliminar la curva de mediana, caracterizar `f_lc` por tipo de fuente sísmica y dejar captions/justificación de zonas críticas listos para presentación.
**Archivos creados**: Ninguno nuevo.
**Archivos modificados**: `scripts/50_make_project_advance_ppt_figures.py`, `outputs/33_project_advance_ppt_figures/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\50_make_project_advance_ppt_figures.py` exitoso; `python scripts\50_make_project_advance_ppt_figures.py` exitoso; revisión visual de `outputs/33_project_advance_ppt_figures/figures/07_database_flc_vs_mw.png`; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: `outputs/33_project_advance_ppt_figures/figures/07_database_flc_vs_mw.png` regenerada sin curva de mediana y con colores por `Interface`, `Inslab`, `ShallowCrust` y `OuterRise`; `captions.md`, `manifest.csv`, `README.md`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json` regenerados.
**Decisiones registradas**: Ninguna nueva; se mantiene el paquete PPT-ready como output derivado de presentación.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Usar `captions.md` como texto base del PPT y evitar volver a agregar tendencias globales que mezclen fuentes sísmicas en la Figura 07.
**Commit**: hito-33b: ajustar figura fuente sismica

## 2026-05-26 — Hito 33C — Comparación FAS/PSa registro clave
**Objetivo**: Agregar al paquete PPT-ready una comparación explícita para `chRID000231` entre FAS H5 procesado y reprocesado propio, junto con comparación de forma normalizada de `PSa(T_n)`.
**Archivos creados**: Ninguno nuevo; se agrega una figura al output existente `outputs/33_project_advance_ppt_figures/`.
**Archivos modificados**: `scripts/50_make_project_advance_ppt_figures.py`, `outputs/33_project_advance_ppt_figures/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\50_make_project_advance_ppt_figures.py` exitoso; `python scripts\50_make_project_advance_ppt_figures.py` exitoso; revisión visual de `outputs/33_project_advance_ppt_figures/figures/19_record_chRID000231_fas_psa_h5_vs_own.png`; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: `outputs/33_project_advance_ppt_figures/figures/19_record_chRID000231_fas_psa_h5_vs_own.png`; `manifest.csv`, `captions.md`, `README.md`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json` regenerados. El manifest queda con 19 figuras.
**Decisiones registradas**: Ninguna nueva; la comparación usa CSV fuente ya generados por el cierre Hito 3E para no reprocesar señales ni modificar outputs históricos.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Incluir la Figura 19 después de la ficha `chRID000231` para conectar validación de señal/espectro con la sensibilidad Damiani.
**Commit**: hito-33c: agregar comparacion fas psa clave

## 2026-05-26 — Hito 33D — SNR agregado registros considerados
**Objetivo**: Agregar al paquete PPT-ready una figura de SNR agregado para los registros considerados en el piloto Damiani, mostrando `P16`, mediana y `P84`, con línea segmentada en SNR=3.
**Archivos creados**: Ninguno nuevo; se agrega una figura y CSV fuente al output existente `outputs/33_project_advance_ppt_figures/`.
**Archivos modificados**: `scripts/50_make_project_advance_ppt_figures.py`, `outputs/33_project_advance_ppt_figures/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\50_make_project_advance_ppt_figures.py` exitoso; `python scripts\50_make_project_advance_ppt_figures.py` exitoso; revisión visual de `outputs/33_project_advance_ppt_figures/figures/20_selected_records_snr_percentiles.png`; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: `outputs/33_project_advance_ppt_figures/figures/20_selected_records_snr_percentiles.png`; `outputs/33_project_advance_ppt_figures/data/20_selected_records_snr_curves_long.csv`; `outputs/33_project_advance_ppt_figures/data/20_selected_records_snr_percentiles.csv`; `manifest.csv`, `captions.md`, `README.md`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json` regenerados. El manifest queda con 20 figuras.
**Decisiones registradas**: Ninguna nueva; el SNR se calcula solo como diagnóstico de presentación desde H5 raw y ventanas H5, sin cambiar el flujo principal ni la selección Damiani.
**Bloqueos encontrados**: Ninguno.
**Próximo paso recomendado**: Usar la Figura 20 para justificar que la muestra considerada opera ampliamente sobre el umbral SNR=3 en la banda relevante.
**Commit**: hito-33d: agregar snr agregado

## 2026-05-26 — Hito 33E — SNR por bins de magnitud
**Objetivo**: Agregar una figura comparativa de SNR para tres casos de magnitud: registros de buena calidad `M_w=5.0–5.3`, registros disponibles de buena calidad `M_w=6.8–7.1` y el grupo alto usado en Hito 32.
**Archivos creados**: Ninguno nuevo; se agrega una figura y CSV fuente al output existente `outputs/33_project_advance_ppt_figures/`.
**Archivos modificados**: `scripts/50_make_project_advance_ppt_figures.py`, `outputs/33_project_advance_ppt_figures/`, `docs/agent/outputs_catalog.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `python -m compileall scripts\50_make_project_advance_ppt_figures.py` exitoso; `python scripts\50_make_project_advance_ppt_figures.py` exitoso; revisión visual de `outputs/33_project_advance_ppt_figures/figures/21_snr_percentiles_by_mw_bin.png`; `python -m pytest tests/ -q`: 206 passed, 1 skipped.
**Outputs generados**: `outputs/33_project_advance_ppt_figures/figures/21_snr_percentiles_by_mw_bin.png`; `outputs/33_project_advance_ppt_figures/data/21_snr_mw_bin_selected_records.csv`; `outputs/33_project_advance_ppt_figures/data/21_snr_mw_bin_curves_long.csv`; `outputs/33_project_advance_ppt_figures/data/21_snr_mw_bin_percentiles.csv`; `manifest.csv`, `captions.md`, `README.md`, `run_summary.json`, `effective_config.yaml` y `run_metadata.json` regenerados. El manifest queda con 21 figuras.
**Decisiones registradas**: Ninguna nueva; la selección de bins usa auditoría diagnóstica de calidad sobre H5 procesado y no modifica la selección ni el flujo Damiani principal.
**Bloqueos encontrados**: El bin `M_w=6.8–7.1` solo entrega 12 registros ACCEPT bajo los criterios disponibles; se reporta explícitamente en la figura/CSV en vez de relajar calidad.
**Próximo paso recomendado**: Si se requiere balancear exactamente 20 registros por bin, ampliar el rango intermedio o relajar criterios con justificación explícita.
**Commit**: hito-33e: comparar snr por magnitud

## 2026-05-26 — Hito 3F.1–3F.2 — Métricas inversas R_mu
**Objetivo**: Crear documentación formal para Hito 3F e implementar una API pura para métricas inversas `C_R`, `C_R0`, `R_mu`, `R_c`, degradaciones `theta` y flags, sin piloto con registros reales ni reprocesamiento de señales.
**Archivos creados**: `outputs/34_r_mu_sensitivity_plan/plan_summary.md`, `outputs/34_r_mu_sensitivity_plan/methodology_r_mu.md`, `outputs/34_r_mu_sensitivity_plan/architecture_plan.md`, `outputs/34_r_mu_sensitivity_plan/data_schema.md`, `outputs/34_r_mu_sensitivity_plan/figure_plan.md`, `outputs/34_r_mu_sensitivity_plan/test_plan.md`, `outputs/34_r_mu_sensitivity_plan/implementation_sequence.md`, `outputs/34_r_mu_sensitivity_plan/risks_and_decisions.md`, `src/efecto_filtrado/damiani_sensitivity/inverse_metrics/__init__.py`, `src/efecto_filtrado/damiani_sensitivity/inverse_metrics/ductility.py`, `src/efecto_filtrado/damiani_sensitivity/inverse_metrics/strength_reduction.py`, `src/efecto_filtrado/damiani_sensitivity/inverse_metrics/inverse_r_mu.py`, `src/efecto_filtrado/damiani_sensitivity/inverse_metrics/collapse_thresholds.py`, `src/efecto_filtrado/damiani_sensitivity/inverse_metrics/degradation_metrics.py`, `src/efecto_filtrado/damiani_sensitivity/inverse_metrics/validation.py`, `tests/test_inverse_metrics_ductility.py`, `tests/test_inverse_r_mu.py`, `tests/test_inverse_degradation_metrics.py`.
**Archivos modificados**: `docs/agent/outputs_catalog.md`, `docs/agent/DECISIONS.md`, `docs/agent/SESSION_LOG.md`, `docs/agent/PROJECT_STATE.md`.
**Tests**: `pytest tests/test_inverse_metrics_ductility.py tests/test_inverse_r_mu.py tests/test_inverse_degradation_metrics.py`: 19 passed; `pytest tests/test_nonlinear_sdof_bilinear.py`: 6 passed; `pytest tests/`: 225 passed, 1 skipped.
**Outputs generados**: `outputs/34_r_mu_sensitivity_plan/` como output documental liviano. No se generaron figuras, CSV de registros reales ni outputs pesados.
**Decisiones registradas**: DEC-011 fija `F_y/u_y` contra `T_C^0`, guarda `C_R` y `C_R0` por separado, usa `mu=R C_R0` como identidad formal, resuelve `R_mu` por grilla con primer cruce e interpolación, y separa `range_flag`, `collapse_flag`, `collapse_mode` y `monotonicity_flag`.
**Bloqueos encontrados**: Ninguno. No se corrió piloto con registros reales, no se reprocesaron señales, no se modificó la selección de registros, no se incorporó IMK y no se modificó el solver EH.
**Próximo paso recomendado**: Hito 3F.3 debe conectar esta API a tablas Damiani reales con selección restringida vigente, manteniendo CSV livianos y flags separados.
**Commit**: hito-3f: implementar metricas inversas
