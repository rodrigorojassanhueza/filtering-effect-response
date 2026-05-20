# Arquitectura del Proyecto

## Capas del proyecto

1. **`core/database`** — ACTIVE
   Propósito: Lectura de flatfiles, metadata, intensidades y espectros reportados.
   Módulos esperados: [módulos por documentar]
   
2. **`replication`** — ACTIVE
   Propósito: Reproducción y validación del procesamiento tipo Bastías.
   Módulos esperados: [módulos por documentar]
   
3. **`directionality`** — ACTIVE
   Propósito: Análisis de direccionalidad, RotD, ángulos, componentes horizontales y verticales.
   Módulos esperados: [módulos por documentar]

4. **`damiani_sensitivity`** — **PLANNED**
   Propósito: Análisis de sensibilidad de filtrado y respuesta estructural. (No existe código aún).
   Módulos esperados: N/A
   Referencia: DEC-003

5. **`figures/reports`** — ACTIVE
   Propósito: Generación de outputs documentados y publicables.
   Módulos esperados: [módulos por documentar]

## Capas exploratorias / históricas

Los scripts y archivos en `scripts/19_*`, `scripts/20_*`, `patch_*.py`, `test_nj.py` y los directorios de outputs históricos son **evidencia**, no fuente normativa para las nuevas capas. No deben ser modificados.

## Dependencias entre capas

- **`damiani_sensitivity`** consume productos de `core/database` y `replication`, pero **no los modifica** (ver DEC-003).
