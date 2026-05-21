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

## DEC-005 — hito_3a_lag_corrected_database_time
- Fecha: 2026-05-20
- Hito: 3A
- Decisión: El modo `database_time_common` mantiene los parámetros de procesamiento configurados, pero corrige el inicio de la ventana cruda por componente usando el lag de aceleración contra H5 `Processed_data`.
- Motivo: Algunos registros tienen la misma grilla temporal que la base, pero el contenido reprocesado queda desplazado respecto de la señal procesada de la base.
- Consecuencia: La comparación de aceleración y velocidad queda alineada contra la base sin modificar datos fuente, HDF5, flatfiles ni los parámetros de filtrado/baseline/integración. La regla queda integrada en el core (`process_component_bastias`) para todo procesamiento que active `database_time_common` y disponga de H5 `Processed_data`.
- Estado: Activa
- No confundir con: Cambios de unidades, filtros, ventanas manuales o edición de datos originales.

## DEC-006 — ordinal_naming_for_scripts_and_outputs
- Fecha: 2026-05-20
- Hito: Documentación operativa
- Decisión: Scripts operativos y carpetas de outputs reproducibles deben usar prefijo ordinal de dos dígitos según orden de creación o incorporación al flujo del proyecto.
- Motivo: Facilitar la lectura rápida de antigüedad, secuencia y dependencia entre códigos y outputs.
- Consecuencia: Nuevos scripts deben seguir `scripts/NN_descripcion.py` y nuevos outputs `outputs/NN_descripcion/`; los nombres vigentes se documentan en `docs/agent/NAMING_CONVENTION.md` y `docs/agent/outputs_catalog.md`.
- Estado: Activa
- No confundir con: Datos crudos, HDF5, flatfiles, outputs históricos do-not-touch o archivos auxiliares compartidos como `_common.py`.
