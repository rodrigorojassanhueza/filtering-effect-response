# Protocolo de Validación contra Base

Este protocolo define cómo se comparan los cálculos del proyecto contra los datos base.

## 1. Distinción Explícita
Es crucial mantener la distinción entre:
- **Reportado**: Valores que provienen directamente del flatfile o HDF5 original (la "verdad" base).
- **Recalculado**: Valores obtenidos mediante los procesos implementados en este proyecto (procesamiento tipo Bastías, espectros, etc.).

## 2. Métricas de Comparación
La validación se realiza calculando y reportando:
- Diferencias absolutas.
- Diferencias relativas (porcentuales).
- Tolerancias predefinidas (pass/fail).

## 3. Parámetros de Validación
- **Fuente de filtro (`filter_source`)**: Ver DEC-001 (por defecto: `h5_reported`).
- **Alcance de la traza (`trace_scope`)**: Ver DEC-002 (para Hito 3: `auto`).
- **Selecciones top-PGA restringidas**: antes de elegir registros por `PGA_g_max=max(PGA_g_N,PGA_g_E,PGA_g_Z)`, excluir todo `RecordID` presente en `outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv` o en `outputs/19_hito_3e_validation_closure/hito3e_records_excluded_or_requires_review.csv`. La selección se reconstruye con `scripts/37_regenerate_hito_3e1_visual_checks.py` o el runner completo `scripts/43_run_hito_3e1_restricted_top_pga_workflow.py`.

## 4. Estructura Mínima de Reporte
Un reporte de validación debe contener:
- Resumen de parámetros utilizados.
- Estadísticas globales de diferencias.
- Figuras de dispersión (scatter plots) comparando Reportado vs Recalculado.
- Listado de registros que exceden las tolerancias (outliers).
