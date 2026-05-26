# Router para Codex y Antigravity

Al iniciar, siempre debes:
1. Leer `docs/agent/HANDOFF_PROTOCOL.md`
2. Leer `docs/agent/PROJECT_STATE.md`
3. Leer la última entrada de `docs/agent/SESSION_LOG.md`
4. Leer `docs/agent/DECISIONS.md`
5. Leer `docs/agent/NAMING_CONVENTION.md`

## Contratos
- Python 3.13.9
- Tests en `pytest tests/`
- DEC-001, DEC-002

## Rutas Prohibidas
No debes modificar las definidas en `docs/agent/do_not_touch.txt`.

## Handoff-in / out
Aplica las reglas de `docs/agent/HANDOFF_PROTOCOL.md`.

## Commits
Formato: `hito-X.Y: <verbo> <objeto>`

## Documentación de cambios
- Outputs nuevos en `docs/agent/outputs_catalog.md`.
- Decisiones nuevas en `docs/agent/DECISIONS.md`.

## Nombres de scripts y outputs
- Scripts operativos y carpetas de output reproducibles deben usar prefijo ordinal de dos dígitos según orden de creación/incorporación.
- Estándar completo: `docs/agent/NAMING_CONVENTION.md`.

## Flujo top-PGA restringido
- Para análisis top-PGA de Hito 3E.1/Hito 4A, primero ejecutar o reutilizar `outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv` y `outputs/19_hito_3e_validation_closure/hito3e_records_excluded_or_requires_review.csv`.
- La selección debe tomar registros de mayor `PGA_g_max=max(PGA_g_N,PGA_g_E,PGA_g_Z)` solo después de excluir todo `RecordID` listado en cualquiera de esos archivos de restricciones.
- El runner operativo es `scripts/43_run_hito_3e1_restricted_top_pga_workflow.py`; no usar selecciones top-PGA antiguas que incluyan registros restringidos.
