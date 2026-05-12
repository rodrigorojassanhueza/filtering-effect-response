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

```powershell
conda env create -f environment.yml
conda activate efecto_filtrado
pip install -e .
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
```

Cada script acepta rutas alternativas de configuracion:

```powershell
python scripts/02_inspect_h5_records.py --paths-config config/paths.yaml --processing-config config/processing_bastias.yaml --selection-config config/selection.yaml
```

## Parametros de entrada y configuracion

Los valores modificables se editan en `config/`, no dentro del codigo fuente. Las rutas estan en `config/paths.yaml`; los parametros de lectura, H5 y nombres de salida estan en `config/defaults.yaml`; los parametros Bastias/BM16 y futuros calculos de intensidad estan en `config/processing_bastias.yaml`; la seleccion de registros esta en `config/selection.yaml`; y los parametros futuros de respuesta estructural estan en `config/structural_response.yaml`.

Cada corrida guarda una copia de la configuracion efectiva y metadatos en `outputs/run_configs/<script>_<timestamp>/`.

El diagnostico de un H5 individual guarda su configuracion efectiva y metadatos directamente en `outputs/h5_single_record_diagnostics/<RecordID_or_H5Name>/`.

El procesamiento y diagnostico `f_lc` de un registro guardan su configuracion efectiva y metadatos en `outputs/bastias_single_record_processing/<RecordID>/` y `outputs/bastias_single_record_processing/<RecordID>/flc_diagnostics/`.

La auditoria multi-registro de `f_lc` guarda tablas, figuras y configuracion efectiva en `outputs/flc_multi_record_diagnostics/`.

El diagnostico causal de `f_lc` guarda ablation studies, metricas de impacto, figuras y configuracion efectiva en `outputs/flc_causal_diagnostics/`.

El casebook visual de discrepancias `f_lc` guarda figuras por registro/componente, tablas locales y un reporte integrador en `outputs/flc_visual_casebook/`.

La auditoria integrada de procesamiento guarda reportes por registro, auditorias por componente y resumen agregado en `outputs/integrated_processing_audit/`.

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
