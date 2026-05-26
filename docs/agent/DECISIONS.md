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

## DEC-007 — tm_frequency_range
- Fecha: 2026-05-21
- Hito: 3C.1
- Decisión: `compute_mean_period` se llama con `freq_min=0.25 Hz, freq_max=25.0 Hz` (definición Rathje et al. 2004 / PEER NGA).
- Motivo: Sin restricción de frecuencia, energía de baja frecuencia (< 0.25 Hz) presente en registros procesados con f_lc=0.02 Hz domina la suma ponderada y sobreestima Tm en 112–244%. La restricción estándar corresponde a lo reportado en el flatfile de Bastías.
- Consecuencia: Tm calculado a partir de Hito 3C.1 es comparable con el flatfile; resultados anteriores al fix son no comparables para `algoritmo_espectral`.
- Estado: Activa
- No confundir con: Restricción de frecuencias para FAS/SNR (que usan rangos distintos).

## DEC-006 — ordinal_naming_for_scripts_and_outputs
- Fecha: 2026-05-20
- Hito: Documentación operativa
- Decisión: Scripts operativos y carpetas de outputs reproducibles deben usar prefijo ordinal de dos dígitos según orden de creación o incorporación al flujo del proyecto.
- Motivo: Facilitar la lectura rápida de antigüedad, secuencia y dependencia entre códigos y outputs.
- Consecuencia: Nuevos scripts deben seguir `scripts/NN_descripcion.py` y nuevos outputs `outputs/NN_descripcion/`; los nombres vigentes se documentan en `docs/agent/NAMING_CONVENTION.md` y `docs/agent/outputs_catalog.md`.
- Estado: Activa
- No confundir con: Datos crudos, HDF5, flatfiles, outputs históricos do-not-touch o archivos auxiliares compartidos como `_common.py`.

## DEC-008 — hito_3e_h5_arrival_source
- Fecha: 2026-05-21
- Hito: 3E
- Decisión: En Hito 3E los arribos P/S, ventanas y marcadores relacionados se toman desde metadatos H5 (`NoiseStart`, `tP_rec`, `tS_rec`, `S_end`, `CodaStart`, `CodaEnd`) en vez de estimarse con Kalkan, PhasePApy o una relación hipocentral.
- Motivo: Instrucción explícita del usuario para continuar las recomendaciones del audit usando los datos H5 de llegada de onda P/S.
- Consecuencia: La ruta `database_validation_h5` conserva fuentes H5 para validación contra base; la ruta `methodological_replication_2026` queda separada y no debe usar filtros H5 reportados, pero en esta iteración también usa arribos H5 como fuente operativa. Los resultados siguen etiquetados como validación parcial contra H5, no réplica exacta Bastías 2026/BM16.
- Estado: Activa
- No confundir con: Cálculo externo de arribos, cambio de filtros H5, RotD o cierre documental completo de la norma 2026.

## DEC-009 — restricted_top_pga_selection
- Fecha: 2026-05-25
- Hito: 3E.1
- Decisión: Todo flujo top-PGA de Hito 3E.1/Hito 4A debe excluir a nivel de `RecordID` los registros presentes en `outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv` o `outputs/19_hito_3e_validation_closure/hito3e_records_excluded_or_requires_review.csv` antes de rankear por `PGA_g_max=max(PGA_g_N,PGA_g_E,PGA_g_Z)`.
- Motivo: Esos registros tienen restricciones críticas, exclusiones previas o revisión requerida; incluirlos en una selección por mayor PGA mezcla intensidad alta con casos no procesables o no aprobados para consumo.
- Consecuencia: La selección top-PGA restringida puede contener menos de 100 registros si el universo elegible restante no alcanza 100. En la corrida actual quedan 79 registros tras excluir 35 restringidos del universo Mw>7 `Interface`/`Inslab` con H5.
- Estado: Activa
- No confundir con: Fallbacks para recuperar datos, edición de H5 originales o exclusión de warnings no críticos de velocidad/desplazamiento processed.

## DEC-010 — damiani_eh_solver_location
- Fecha: 2026-05-26
- Hito: 30B
- Decisión: El solver SDOF no lineal bilineal elastic-hardening se formaliza en `src/efecto_filtrado/damiani_sensitivity/nonlinear_sdof.py`.
- Motivo: La capa `damiani_sensitivity` está definida como consumidora aislada para Hito 4A; ubicar ahí el solver permite pruebas unitarias y reutilización sin contaminar `processing` ni modificar el flujo principal de señales.
- Consecuencia: Los runners Damiani deben importar el solver desde ese módulo; `scripts/47_run_damiani_pilot_1c_nonlinear_bilinear.py` queda como runner operativo y `scripts/48_run_damiani_pilot_1c_solver_closure.py` como cierre/auditoría del Piloto 1C.
- Estado: Activa
- No confundir con: Implementación IMK, escalamiento multi-registro o cambios al procesamiento base de señales.

## DEC-011 — inverse_r_mu_metrics
- Fecha: 2026-05-26
- Hito: 3F
- Decisión: La capa inversa Damiani fija `F_y` y `u_y` contra el benchmark `T_C^0`, guarda `C_R` y `C_R0` por separado, usa `mu = R C_R0` como identidad formal, resuelve `R_mu` por grilla con primer cruce e interpolación lineal, y separa `range_flag`, `collapse_flag`, `collapse_mode` y `monotonicity_flag`.
- Motivo: La pregunta inversa requiere estimar qué `R` produce una ductilidad objetivo bajo cada filtro sin cambiar la referencia resistente entre filtros ni confundir rango, colapso y monotonicidad.
- Consecuencia: `C_R` queda como métrica local respecto del elástico filtrado y `C_R0` como métrica benchmark para validación algebraica. Los pilotos futuros deben preservar los flags separados y no usar `collapsed` como `range_flag`.
- Estado: Activa
- No confundir con: Cambiar el solver EH, incorporar IMK, correr piloto con registros reales o reprocesar señales en Hito 3F.1–3F.2.
