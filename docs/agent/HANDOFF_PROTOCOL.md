# Protocolo de Handoff

## Handoff-in
Al iniciar una sesión (handoff-in), el agente debe:
1. Leer `docs/agent/PROJECT_STATE.md`
2. Leer la última entrada en `docs/agent/SESSION_LOG.md`
3. Leer `docs/agent/DECISIONS.md`
4. Leer `docs/agent/NAMING_CONVENTION.md`
5. Confirmar el hito actual basándose en la documentación leída.
6. Listar y acatar todas las restricciones activas en el repositorio.
7. Esperar instrucción explícita del usuario antes de proceder a modificar el código.

## Handoff-out
Al finalizar una sesión (handoff-out), el agente debe:
1. Correr los tests (`pytest tests/`).
2. Listar el estado de git (`git status`).
3. Verificar que no se hayan modificado las rutas prohibidas.
4. Registrar el trabajo en `docs/agent/SESSION_LOG.md` usando el template definido.
5. Actualizar `docs/agent/DECISIONS.md` si se han tomado decisiones arquitectónicas o de negocio.
6. Regenerar `PROJECT_STATE.md` ejecutando `python scripts/agent_state.py`.
7. Verificar que scripts operativos y outputs nuevos respeten `docs/agent/NAMING_CONVENTION.md`.
8. Proponer un commit siguiendo el formato exacto.

## Formato de Commit
`hito-X.Y: <verbo> <objeto>`

## Template de SESSION_LOG
## YYYY-MM-DD — Hito X — Agente
**Objetivo**:
**Archivos creados**:
**Archivos modificados**:
**Tests**:
**Outputs generados**:
**Decisiones registradas**:
**Bloqueos encontrados**:
**Próximo paso recomendado**:
**Commit**:
