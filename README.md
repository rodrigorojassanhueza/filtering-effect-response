# efecto_filtrado_respuesta

Proyecto Python para estudiar el efecto del filtrado de registros sismicos sobre respuesta estructural usando la base Bastias 2026 de registros chilenos de subduccion.

Los hitos actuales cubren arquitectura reproducible, indices de flatfiles/H5, diagnostico de H5 individual, auditoria de disponibilidad de senales, una primera replica Bastias/BM16 para un H5 y diagnosticos de seleccion de `f_lc`. El escalamiento a 100 registros, espectros, Damiani y respuesta estructural quedan para hitos posteriores.

## Estructura

- `config/`: rutas, parametros metodologicos y configuracion de seleccion.
- `src/efecto_filtrado/`: modulos Python reutilizables.
- `scripts/`: entradas ejecutables del flujo de trabajo.
- `data_index/`: indices CSV derivados.
- `outputs/`: reportes, logs y configuraciones efectivas de corrida.
- `docs/`: documentacion tecnica del proyecto.
- `tests/`: pruebas con `pytest`.
- `notebooks/`: exploracion interactiva, sin logica principal.

## Entorno

### Validated Python version

Current checkpoint:
- Python: 3.13.9
- Test suite: 141 passed

```powershell
conda env create -f environment.yml
conda activate efecto_filtrado
pip install -e .
python --version
python -m pytest
```

## Ejecucion

```powershell
python scripts/00_check_environment.py
python scripts/01_build_flatfile_inventory.py
python scripts/02_inspect_h5_records.py --max-files 20
python scripts/03_build_master_record_index.py
python scripts/04_select_pilot_records.py
python scripts/05_diagnose_single_h5.py
python scripts/06_audit_h5_signal_availability.py
python scripts/07_process_single_h5_bastias.py
python scripts/08_diagnose_flc_selection.py
python scripts/09_diagnose_flc_multi_record.py --n-records 10
python scripts/10_diagnose_flc_causal_factors.py --n-records 10
python scripts/11_build_flc_visual_casebook.py
python scripts/11_run_integrated_processing_audit.py --n-records 5
python scripts/12_review_integrated_processing_audit.py
python scripts/13_make_flc_conclusion_figures.py
python scripts/14_audit_trace_scope_noise_to_coda.py
python scripts/14_audit_trace_scope_noise_to_coda.py --debug-plots
python scripts/16_debug_trace_scope_figures.py
python scripts/17_make_trace_scope_conclusion_figures.py
python scripts/18_make_database_replication_comparison.py
```

Cada script acepta rutas alternativas de configuracion:

```powershell
python scripts/02_inspect_h5_records.py --paths-config config/paths.yaml --processing-config config/processing_bastias.yaml --selection-config config/selection.yaml
```

## Parametros de entrada y configuracion

Los valores modificables se editan en `config/`, no dentro del codigo fuente. Las rutas estan en `config/paths.yaml`; los parametros de lectura, H5 y nombres de salida estan en `config/defaults.yaml`; los parametros Bastias/BM16 y futuros calculos de intensidad estan en `config/processing_bastias.yaml`; la seleccion de registros esta en `config/selection.yaml`; y los parametros futuros de respuesta estructural estan en `config/structural_response.yaml`.

## Pre-Hito 3 isolation note

- Hito 3 todavía no está implementado.
- Hito 3 validará intensidades y PSa contra `Flatfile_chileanRecord_v8.csv`.
- Hito 3 debe usar:
  - `filter_source = h5_reported`
  - `trace_scope = auto`
  - `processing.intensities`
  - `processing.response_spectra`
- Hito 3 debe escribir en:
  - `outputs/12_intensity_validation/`

## Exploratory scripts not used as Hito 3 architecture

- `scripts/19_make_response_comparison_ranked_pga.py`
- `scripts/20_make_fas_response_database_comparison.py`

Estos scripts se conservan como referencia histórica/exploratoria de comparaciones previas de respuesta/FAS. No deben usarse como base arquitectónica para Hito 3. La lógica formal de intensidades y espectros está en `src/efecto_filtrado/processing/intensities.py` y `src/efecto_filtrado/processing/response_spectra.py`.

## Historical outputs

- `outputs/08_database_replication_comparison/` es referencia de Hitos 2.5/2.6.
- No es carpeta de validación formal de intensidades.
- Hito 3 usará `outputs/12_intensity_validation/`.

## Do not delete / do not move

No mover ni borrar:
- outputs históricos f_lc
- outputs trace_scope
- outputs/08_database_replication_comparison/
- outputs/00_run_configs/
- data_index/
- tests/
- módulos públicos pre-Hito 3:
  - `processing/filter_sources.py`
  - `processing/trace_scope.py`
  - `processing/intensities.py`
  - `processing/response_spectra.py`

## Output documentation

Para entender qué significa cada carpeta generada por este proyecto, en qué hito se creó y si debe preservarse o usarse para futuros hitos, consulta la documentación formal de salidas:

- [docs/outputs/README.md](docs/outputs/README.md)
- [docs/outputs/output_directory_catalog.md](docs/outputs/output_directory_catalog.md)
- [docs/outputs/output_hito_map.md](docs/outputs/output_hito_map.md)
- [docs/outputs/output_usage_policy.md](docs/outputs/output_usage_policy.md)
- [docs/outputs/hito3_output_plan.md](docs/outputs/hito3_output_plan.md)

## Pre-Hito 3 methodological contracts

Este cambio no ejecuta Hito 3 ni calcula intensidades. Solo deja contratos reutilizables para que la validacion posterior contra `Flatfile_chileanRecord_v8.csv` pueda implementarse sin mezclar modos metodologicos.

- `Database raw record`: senal cruda leida desde `Unprocessed_data` del H5.
- `Database processed record`: senal procesada oficial leida desde `Processed_data` del H5.
- `Database-reported filter`: `f_lc/f_hc` reportados por H5/flatfile.
- `SNR-recomputed f_lc`: `f_lc` recalculado por nuestro pipeline desde ventanas, FAS, SNR y suavizado.
- `Our reprocessing using database-reported filter`: reprocesamiento propio del `Database raw record` usando filtros oficiales.
- `Our reprocessing using SNR-recomputed filter`: reprocesamiento propio del `Database raw record` usando `f_lc` recalculado.

Para Hito 3, el modo formal sera `filter_source = h5_reported` y `trace_scope = auto`. La seleccion `trace_scope = auto` se decide en `validation.trace_scope_selection`; `processing.trace_scope` solo aplica modos explicitos (`full_record`, `noise_to_coda_trimmed`, `invalid_windows`). La fuente de filtro se resuelve en `processing.filter_sources` y siempre debe quedar registrada en outputs futuros.

## Hito 2.6B - Intensity and response-spectrum computational kernels

Este hito no valida contra flatfile, no ejecuta registros reales y no genera `outputs/12_intensity_validation/`. Solo agrega funciones puras para calcular medidas escalares de intensidad y espectros de respuesta elastica lineal desde arreglos NumPy ya disponibles en memoria.

- `processing.intensities` calcula PGA, PGV, PGD, intensidad de Arias, CAV, duraciones significativas y periodo medio `Tm`.
- `processing.response_spectra` calcula historias SDOF elasticas y espectros `Sd`, `PSv` y `PSa` para una componente.
- El algoritmo espectral disponible en este hito es `nigam_jennings`.
- RoTD, comparacion contra `Flatfile_chileanRecord_v8.csv` y validacion Hito 3 quedan pendientes.

Cada corrida guarda una copia de la configuracion efectiva y metadatos en `outputs/00_run_configs/<script>_<timestamp>/`.

El diagnostico de un H5 individual guarda su configuracion efectiva y metadatos directamente en `outputs/h5_single_record_diagnostics/<RecordID_or_H5Name>/`.

El procesamiento y diagnostico `f_lc` de un registro guardan su configuracion efectiva y metadatos en `outputs/bastias_single_record_processing/<RecordID>/` y `outputs/bastias_single_record_processing/<RecordID>/flc_diagnostics/`.

La auditoria multi-registro de `f_lc` guarda tablas, figuras y configuracion efectiva en `outputs/flc_multi_record_diagnostics/`.

El diagnostico causal de `f_lc` guarda ablation studies, metricas de impacto, figuras y configuracion efectiva en `outputs/03_flc_causal_diagnostics/`.

El casebook visual de discrepancias `f_lc` guarda figuras por registro/componente, tablas locales y un reporte integrador en `outputs/flc_visual_casebook/`.

La auditoria integrada de procesamiento guarda reportes por registro, auditorias por componente y resumen agregado en `outputs/04_integrated_processing_audit/`.

La revision final de la auditoria integrada guarda tablas de decision, checklist manual y figuras de revision en `outputs/04_integrated_processing_audit_review/`.

Las figuras finales de conclusion del bloque `f_lc` se generan en `outputs/flc_conclusion_figures/`, con exportacion PNG/PDF/SVG, captions y manifest.

La auditoria de alcance temporal de traza compara reprocesamiento de registro completo contra recorte `NoiseStart`-`CodaEnd` en `outputs/07_trace_scope_audit/`. Con `--debug-plots`, o con `scripts/16_debug_trace_scope_figures.py`, tambien genera `plot_debug/`, `curve_diagnostics/` y `figures_debugged_v2/` para verificar curva por curva que no haya omisiones silenciosas en las figuras. Las figuras limpias de conclusion trace_scope se generan con `scripts/17_make_trace_scope_conclusion_figures.py` en `outputs/07_trace_scope_audit/conclusion_figures/`.

La comparacion final contra datos provistos por la base se genera con `scripts/18_make_database_replication_comparison.py` en `outputs/08_database_replication_comparison/`. Usa `Processed_data` H5 de aceleracion, velocidad y desplazamiento, mas filtros reportados por H5. Para entrar al analisis final, un `RecordID`-componente debe tener las tres senales procesadas y `PGA_g_<componente> >= 0.1`; si falta velocidad/desplazamiento procesado o PGA queda bajo el umbral, el caso se excluye y queda reportado en `tables/excluded_database_signal_incomplete.csv`. Las figuras finales dibujan solo una curva propia en tiempo comun con la base: `Our database-time reprocessing from NoiseStart`, que toma la senal cruda desde `NoiseStart` y usa exactamente el vector temporal de `Processed_data` antes de aplicar los filtros H5. Las metricas full-record y el recorte estricto `NoiseStart`-`CodaEnd` quedan en CSV para trazabilidad. `tables/database_time_alignment.csv` reporta si la ventana temporal comun se extiende mas alla de `CodaEnd`. La comparacion de contenido de frecuencia se deriva de las dos senales procesadas en tiempo (`Database processed record` vs `Our database-time reprocessing from NoiseStart`), no de la senal cruda, y se reporta en `tables/processed_frequency_metrics.csv`.

El diccionario completo de parametros esta en `docs/parameter_dictionary.md`.

## Regla de solo lectura

La base original se trata como solo lectura. Los scripts leen desde `source_dataset_root` y escriben solamente dentro de `outputs/` y `data_index/` del proyecto.

## Proximos hitos

- Ajuste metodologico informado del procesamiento Bastias/BM16 para un registro, si el diagnostico `f_lc` lo justifica.
- Decision explicita entre mantener solo el modo actual o agregar un modo configurable alternativo de seleccion/reporte `f_lc`.
- Batch de 100 registros.
- Espectros de respuesta y RotD.
- Analisis tipo Damiani.
- Respuesta estructural.
- Direccionalidad.

## Tests

```powershell
pytest
```
