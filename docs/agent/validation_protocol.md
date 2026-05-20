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

## 4. Estructura Mínima de Reporte
Un reporte de validación debe contener:
- Resumen de parámetros utilizados.
- Estadísticas globales de diferencias.
- Figuras de dispersión (scatter plots) comparando Reportado vs Recalculado.
- Listado de registros que exceden las tolerancias (outliers).
