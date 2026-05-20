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

5. **`damiani_sensitivity`** — **PLANNED**
   Propósito: Análisis de sensibilidad de filtrado y respuesta estructural. (No existe código aún).

6. **`io`** — ACTIVE
   Propósito: Utilidades de entrada/salida y generación de figuras.

## Capas exploratorias / históricas

Los scripts y archivos en `scripts/19_*`, `scripts/20_*`, `patch_*.py`, `test_nj.py` y los directorios de outputs históricos son **evidencia**, no fuente normativa para las nuevas capas. No deben ser modificados.

## Dependencias entre capas

- **`damiani_sensitivity`** consume productos de `core/database` y `replication`, pero **no los modifica** (ver DEC-003).
