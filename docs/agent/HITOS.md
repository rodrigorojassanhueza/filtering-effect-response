# Hitos del proyecto

## Completados

- Hito 0 — bootstrap y contratos iniciales.
- Hito 1 — base operativa de lectura, configuración y utilidades.
- Hito 2.x — validación del procesamiento tipo Bastías y auditorías FLC/trace-scope.
- Hito 2.6B — chequeos de kernel y limpieza documental.
- Hito 3A — validación small-batch contra flatfiles y señales H5.
- Hito 3B — piloto escalado de 100 candidatos, 78 aceptados y exclusiones documentadas.
- Hito 3C — diagnóstico de discrepancias y checklist manual.
- Hito 3C.1 — correcciones dirigidas: Tm resuelto; PGV/PGD aún pendiente.
- Hito 3D — reporte técnico de validación y chequeos visuales representativos.
- Hito 3E — cumplimiento con arribos/ventanas H5 y figuras de procesamiento actual.
- Hito 3E.1 — cierre formal de validación escalada en `outputs/19_hito_3e_validation_closure/`.

## Estado actual

- Hito 3 queda cerrado como `VALIDADO_CON_LIMITACIONES`.
- Hito 4A / capa Damiani queda habilitado como `READY_WITH_CONDITIONS`.

## Próximos

- Hito 4A — iniciar capa Damiani como consumidor de outputs validados, sin modificar datos fuente ni Hito 3.
- Hito 4A — congelar dataset inicial excluyendo registros en `h5_cutoff_blocking_cases.csv`, registros excluidos y componentes `requires_manual_review`; la selección top-PGA restringida actual contiene 79 registros elegibles.
- Hito 4A — resolver decisiones metodológicas pendientes listadas en `outputs/19_hito_3e_validation_closure/hito3e_methodological_decisions.csv`.

## Condiciones antes de conclusiones finales

- No declarar réplica exacta Bastías 2026/BM16 hasta archivar la fuente normativa completa.
- No usar PGV/PGD como variable primaria hasta cerrar `integracion_vel_dis`.
- Tratar periodos largos como sensibilidad de filtro, especialmente Tn > 5 s.
- No usar selecciones top-PGA antiguas que incluyan registros restringidos por `outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv`.
