# Registro de Decisiones (Append-only)

## DEC-001 — filter_source
- Fecha: 2026-05-20
- Hito: 0
- Decisión: filter_source = h5_reported para validación contra base.
- Motivo: Establecido durante el bootstrap.
- Consecuencia: Se utilizará esta fuente para filtrado.
- Estado: Activa
- No confundir con: Otras fuentes de filtrado no reportadas.

## DEC-002 — trace_scope
- Fecha: 2026-05-20
- Hito: 0
- Decisión: trace_scope = auto para Hito 3.
- Motivo: Preparación para el procesamiento en Hito 3.
- Consecuencia: El scope de las trazas se resolverá de forma automática.
- Estado: Activa
- No confundir con: Scopes manuales.

## DEC-004 — flatfile_intensity_mapping
- Fecha: 2026-05-20
- Hito: 3A
- Decisión: El mapeo de intensidades espectrales (PSa) debe interpolarse si los arrays de Tn discrepan. PGA/PGV/CAV deben escalarse bajo tolerancia de unidades estrictas antes de comparar.
- Motivo: El flatfile contiene un vector `Tn` predefinido; no siempre cuadrará con el $\Delta T$ denso generado por el software.
- Consecuencia: Mayor robustez al integrar bases de datos externas, riesgo de interpolación mínimo para espectros densos.
- Estado: Activa
- No confundir con: Re-cálculo de periodos; solo es un re-muestreo.
