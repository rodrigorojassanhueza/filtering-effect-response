# efecto_filtrado_respuesta

Proyecto Python para estudiar el efecto del filtrado de registros sismicos sobre respuesta estructural usando la base Bastias 2026 de registros chilenos de subduccion.

Este hito crea la arquitectura reproducible del proyecto, lee flatfiles, inspecciona archivos H5, construye inventarios y deja preparadas las capas futuras. No reprocesa senales.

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
```

Cada script acepta rutas alternativas de configuracion:

```powershell
python scripts/02_inspect_h5_records.py --paths-config config/paths.yaml --processing-config config/processing_bastias.yaml --selection-config config/selection.yaml
```

## Parametros de entrada y configuracion

Los valores modificables se editan en `config/`, no dentro del codigo fuente. Las rutas estan en `config/paths.yaml`; los parametros de lectura, H5 y nombres de salida estan en `config/defaults.yaml`; los parametros Bastias/BM16 y futuros calculos de intensidad estan en `config/processing_bastias.yaml`; la seleccion de registros esta en `config/selection.yaml`; y los parametros futuros de respuesta estructural estan en `config/structural_response.yaml`.

Cada corrida guarda una copia de la configuracion efectiva y metadatos en `outputs/run_configs/<script>_<timestamp>/`.

El diccionario completo de parametros esta en `docs/parameter_dictionary.md`.

## Regla de solo lectura

La base original se trata como solo lectura. Los scripts leen desde `source_dataset_root` y escriben solamente dentro de `outputs/` y `data_index/` del proyecto.

## Proximos hitos

- Procesamiento Bastias/BM16 para un registro.
- Validacion contra H5/flatfile.
- Batch de 100 registros.
- Analisis tipo Damiani.
- Respuesta estructural.
- Direccionalidad.

## Tests

```powershell
pytest
```
