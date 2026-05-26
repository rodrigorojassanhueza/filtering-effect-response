# Arquitectura del Proyecto

## Capas del proyecto

1. **`core/database`** — ACTIVE
   Propósito: Lectura de flatfiles, metadata, intensidades y espectros reportados.
   
2. **`processing`** — ACTIVE
   Propósito: Procesamiento de señales, filtros, intensidades y espectros.
   
3. **`replication`** — ACTIVE
   Propósito: Reproducción y validación del procesamiento tipo Bastías.
   
4. **`directionality`** — ACTIVE
   Propósito: Análisis de direccionalidad, RotD, ángulos, componentes horizontales y verticales.

5. **`damiani_sensitivity`** — **CLEARED_TO_START_HITO_4A**
   Propósito: Análisis de sensibilidad de filtrado y respuesta estructural. No existe código aún; queda habilitada como capa consumidora de outputs validados, no como modificadora de datos fuente ni de Hito 3.

6. **`io`** — ACTIVE
   Propósito: Utilidades de entrada/salida y generación de figuras.

## Capas exploratorias / históricas

Los scripts y archivos en `scripts/19_*`, `scripts/20_*`, `patch_*.py`, `test_nj.py` y los directorios de outputs históricos son **evidencia**, no fuente normativa para las nuevas capas. No deben ser modificados.

## Dependencias entre capas

- **`damiani_sensitivity`** consume productos de `core/database` y `replication`, pero **no los modifica**.
- La entrada inicial de Hito 4A debe usar las tablas de cierre en `outputs/19_hito_3e_validation_closure/`, especialmente `hito3e_records_excluded_or_requires_review.csv`, `hito3e_visual_check_selection.csv`, `hito3e_visual_check_restricted_exclusions.csv` y `hito3e_methodological_decisions.csv`.
- Cualquier selección top-PGA consumida por `damiani_sensitivity` debe excluir primero los `RecordID` de `outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv` y `outputs/19_hito_3e_validation_closure/hito3e_records_excluded_or_requires_review.csv` según DEC-009.
- La capa Damiani puede iniciar con estado `READY_WITH_CONDITIONS`: aceleración, PGA, CAV, Tm y PSa hasta ~3 s son entradas defendibles; PGV/PGD, periodos largos, `chRID000217` y componentes `requires_manual_review` quedan fuera salvo decisión metodológica explícita.
