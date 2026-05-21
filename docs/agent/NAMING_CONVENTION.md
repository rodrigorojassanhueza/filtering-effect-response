# Naming convention for scripts and outputs

## Regla persistente

Todo script operativo y toda carpeta de output reproducible debe llevar un prefijo ordinal de dos digitos que indique el orden de creacion o incorporacion al flujo del proyecto.

Formato:
- Scripts: `NN_descripcion_en_snake_case.py`
- Outputs: `outputs/NN_descripcion_en_snake_case/`

Ejemplos:
- `scripts/21_hito_3a_run_small_batch_validation.py`
- `outputs/12_hito_3a_small_batch_validation/`

## Alcance

Aplica a:
- Nuevos scripts ejecutables en `scripts/`.
- Nuevas carpetas reproducibles bajo `outputs/`.
- Scripts o outputs activos que se renombren durante mantenimiento.

No aplica automaticamente a:
- Datos crudos.
- HDF5 originales.
- Flatfiles originales.
- Outputs historicos marcados como do-not-touch.
- Archivos auxiliares compartidos como `_common.py` o `agent_state.py`.

## Reglas de mantenimiento

- Antes de crear un script o output nuevo, revisar los prefijos existentes y usar el siguiente numero disponible.
- Si un script genera una carpeta de output nueva, documentar ambos nombres en `docs/agent/outputs_catalog.md`.
- Si se renombra un script o output activo, actualizar referencias en scripts, tests, documentacion y logs de sesion nuevos.
- No renombrar outputs historicos o rutas prohibidas sin una tarea explicita de migracion.
- Las entradas antiguas de `SESSION_LOG.md` pueden conservar nombres historicos; las nuevas entradas deben usar los nombres vigentes.
