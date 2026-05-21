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
