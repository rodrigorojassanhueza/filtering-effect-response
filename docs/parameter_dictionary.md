# Diccionario de parametros

Los parametros modificables del proyecto se declaran en YAML dentro de `config/`. Esta tabla documenta los parametros disponibles desde el hito 0.

| Parametro | YAML | Descripcion | Unidades | Default | Referencia | Modulos |
|---|---|---|---|---|---|---|
| `project_root` | `paths.yaml` | Carpeta raiz del proyecto. | ruta | `G:/Mi unidad/Investigación_PH/efecto_filtrado_respuesta` | Criterio de proyecto | scripts, `io.paths`, `config` |
| `source_dataset_root` | `paths.yaml` | Carpeta raiz de la base Bastias 2026, solo lectura. | ruta | `F:/GM_DB_CL_2024/...--V2` | Bastias 2026 | scripts, `io.paths` |
| `source_data_dir` | `paths.yaml` | Carpeta `data` de la base original. | ruta | `F:/GM_DB_CL_2024/...--V2/data` | Bastias 2026 | scripts |
| `source_records_dir` | `paths.yaml` | Carpeta de archivos H5. | ruta | `.../data/Records` | Bastias 2026 | `io.h5_reader` |
| `events_flatfile` | `paths.yaml` | Flatfile de eventos. | ruta | `Flatfile_chileanEvents_v11.csv` | Bastias 2026 | `io.flatfiles` |
| `records_flatfile` | `paths.yaml` | Flatfile de registros. | ruta | `Flatfile_chileanRecord_v8.csv` | Bastias 2026 | `io.flatfiles` |
| `stations_flatfile` | `paths.yaml` | Flatfile de estaciones. | ruta | `Flatfile_chileanSiteStation_v7.csv` | Bastias 2026 | `io.flatfiles` |
| `rename_file` | `paths.yaml` | Archivo auxiliar de renombrado. | ruta | `RenameFiles.xlsx` | Bastias 2026 | reservado |
| `outputs_dir` | `paths.yaml` | Carpeta de salidas generadas. | ruta | `.../outputs` | Criterio de proyecto | scripts |
| `data_index_dir` | `paths.yaml` | Carpeta de indices CSV derivados. | ruta | `.../data_index` | Criterio de proyecto | scripts |
| `missing_value_code` | `defaults.yaml` | Codigo usado como dato faltante en flatfiles. | adimensional | `-999` | Bastias 2026 | `io.parsers`, `io.flatfiles` |
| `vector_columns` | `defaults.yaml` | Columnas de flatfile que deben parsearse como vectores. | nombres | lista YAML | Bastias 2026 | `io.flatfiles` |
| `component_labels` | `defaults.yaml` | Etiquetas de componentes horizontales/vertical. | texto | `N,E,Z` | Bastias 2026 | `io.parsers`, `metadata.selection` |
| `expected_groups` | `defaults.yaml` | Grupos H5 esperados. | nombres | `Processed_data, Unprocessed_data, metadata` | Bastias 2026 | `io.h5_reader` |
| `signal_dataset_shape` | `defaults.yaml` | Forma esperada de datasets de senal. | forma | `(2, n)` | Bastias 2026 | `io.h5_reader` |
| `time_row_index` | `defaults.yaml` | Fila del tiempo en datasets H5. | indice | `0` | Bastias 2026 | `io.h5_reader` |
| `signal_row_index` | `defaults.yaml` | Fila de senal en datasets H5. | indice | `1` | Bastias 2026 | `io.h5_reader` |
| `processed_datasets` | `defaults.yaml` | Datasets procesados esperados. | nombres | `N_acc,E_acc,Z_acc,N_vel,E_vel,Z_vel,N_dis,E_dis,Z_dis` | Bastias 2026 | `io.h5_reader` |
| `unprocessed_datasets` | `defaults.yaml` | Datasets no procesados esperados. | nombres | `N_acc,E_acc,Z_acc` | Bastias 2026 | `io.h5_reader` |
| `filename_event_station_separator` | `defaults.yaml` | Separador usado para derivar `EventID` y `StationID` desde stems H5 tipo `EventID_StationID`. | texto | `_` | Bastias 2026 | `io.h5_reader`, `metadata.inventory` |
| `process_component_by_component` | `processing_bastias.yaml` | Indica procesamiento por componente. | booleano | `true` | BM16/Bastias 2026 | reservado |
| `snr.threshold` | `processing_bastias.yaml` | Umbral SNR futuro. | razon | `3.0` | BM16/Bastias 2026 | `processing.snr` futuro |
| `snr.smoothing_method` | `processing_bastias.yaml` | Metodo de suavizado de espectros. | texto | `konno_ohmachi` | BM16/Bastias 2026 | `processing.snr` futuro |
| `snr.konno_ohmachi_b` | `processing_bastias.yaml` | Parametro b de Konno-Ohmachi. | adimensional | `20` | BM16/Bastias 2026 | `processing.snr` futuro |
| `filter.type` | `processing_bastias.yaml` | Tipo de filtro futuro. | texto | `butterworth` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.order` | `processing_bastias.yaml` | Orden del filtro futuro. | orden | `4` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.acausal` | `processing_bastias.yaml` | Aplicacion acausal del filtro. | booleano | `true` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.domain_reference` | `processing_bastias.yaml` | Referencia de implementacion del filtro. | texto | `frequency_domain` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.usable_period_reduction_factor` | `processing_bastias.yaml` | Factor para periodo usable desde frecuencia low-cut. | razon | `1.25` | BM16/Bastias 2026 | `metadata.selection`, futuro |
| `baseline.polynomial_order` | `processing_bastias.yaml` | Orden de correccion de linea base futura. | orden | `6` | BM16/Bastias 2026 | `processing.baseline` futuro |
| `baseline.constrain_polynomial_constant_term` | `processing_bastias.yaml` | Restriccion del termino constante. | booleano | `true` | BM16/Bastias 2026 | `processing.baseline` futuro |
| `baseline.constrain_polynomial_linear_term` | `processing_bastias.yaml` | Restriccion del termino lineal. | booleano | `true` | BM16/Bastias 2026 | `processing.baseline` futuro |
| `windows.noise_start_definition` | `processing_bastias.yaml` | Definicion del inicio de ruido. | expresion | `max(0, tP - DS)` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.s_end_definition` | `processing_bastias.yaml` | Definicion del fin de onda S. | texto | `time_at_80_percent_CAV` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.s_end_cav_fraction` | `processing_bastias.yaml` | Fraccion CAV para fin de S. | fraccion | `0.80` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.coda_end_definition` | `processing_bastias.yaml` | Definicion del fin de coda. | expresion | `min(t_end, tS + 3*DS)` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.coda_start_definition` | `processing_bastias.yaml` | Definicion del inicio de coda. | expresion | `max(tS_end, tC_end - DS)` | BM16/Bastias 2026 | `processing.windows` futuro |
| `intensity_measures.gravity_m_s2` | `processing_bastias.yaml` | Aceleracion de gravedad. | m/s2 | `9.80665` | Constante fisica | `intensity_measures` futuro |
| `intensity_measures.pga_output_unit` | `processing_bastias.yaml` | Unidad PGA futura. | unidad | `g` | Criterio de proyecto | `intensity_measures.peaks` futuro |
| `intensity_measures.pgv_output_unit` | `processing_bastias.yaml` | Unidad PGV futura. | unidad | `cm/s` | Criterio de proyecto | `intensity_measures.peaks` futuro |
| `intensity_measures.arias_output_unit` | `processing_bastias.yaml` | Unidad Arias futura. | unidad | `m/s` | Criterio de proyecto | `intensity_measures.arias_cav_duration` futuro |
| `intensity_measures.cav_output_unit` | `processing_bastias.yaml` | Unidad CAV futura. | unidad | `m/s` | Criterio de proyecto | `intensity_measures.arias_cav_duration` futuro |
| `intensity_measures.spectra_damping_default` | `processing_bastias.yaml` | Amortiguamiento espectral por defecto. | fraccion | `0.05` | Practica sismica comun | `intensity_measures.response_spectra` futuro |
| `rotd.rotation_angle_min_deg` | `processing_bastias.yaml` | Angulo inicial RotD futuro. | grados | `0` | RotD | `intensity_measures.rotd` futuro |
| `rotd.rotation_angle_max_deg` | `processing_bastias.yaml` | Angulo final RotD futuro. | grados | `180` | RotD | `intensity_measures.rotd` futuro |
| `rotd.rotation_angle_step_deg` | `processing_bastias.yaml` | Paso angular RotD futuro. | grados | `1.0` | RotD | `intensity_measures.rotd` futuro |
| `rotd.rotd_percentiles` | `processing_bastias.yaml` | Percentiles RotD futuros. | percentil | `0,50,100` | RotD | `intensity_measures.rotd` futuro |
| `large_case.large_case_min_mw` | `selection.yaml` | Mw minima para caso grande. | Mw | `7.5` | Criterio de proyecto | `metadata.selection` |
| `large_case.require_h5` | `selection.yaml` | Requerir H5 para caso grande. | booleano | `true` | Criterio de proyecto | `metadata.selection` |
| `large_case.preferred_tectonic_types` | `selection.yaml` | Tipos tectonicos preferidos. | texto | `Interface, Inslab` | Criterio de proyecto | `metadata.selection` |
| `pilot_100.pilot_min_mw` | `selection.yaml` | Mw minima para piloto. | Mw | `7.0` | Criterio de proyecto | `metadata.selection` |
| `pilot_100.pilot_n_records` | `selection.yaml` | Numero objetivo de registros piloto. | registros | `100` | Criterio de proyecto | `metadata.selection` |
| `pilot_100.require_h5` | `selection.yaml` | Requerir H5 para piloto si es posible. | booleano | `true` | Criterio de proyecto | `metadata.selection` |
| `pilot_100.stratification_variables` | `selection.yaml` | Variables usadas para estratificacion razonable. | nombres | `Mw,Rrup_km_,TectonicType` | Criterio de proyecto | `metadata.selection` |
| `pilot_100.stratification_bins` | `selection.yaml` | Numero de bins cuantiles para variables numericas de estratificacion. | conteo | `4` | Criterio de proyecto | `metadata.selection` |
| `pilot_100.random_state` | `selection.yaml` | Semilla para desempates reproducibles de seleccion. | entero | `42` | Criterio de reproducibilidad | `metadata.selection` |
| `damiani.tc_min_sec` | `processing_bastias.yaml` | Tc minimo futuro. | s | `1.43` | Damiani | `damiani` futuro |
| `damiani.n_tc_values` | `processing_bastias.yaml` | Numero de valores Tc futuros. | conteo | `50` | Damiani | `damiani` futuro |
| `damiani.theta_threshold` | `processing_bastias.yaml` | Umbral theta futuro. | razon | `0.90` | Damiani | `damiani` futuro |
| `damiani.theta_quantile` | `processing_bastias.yaml` | Cuantil theta futuro. | cuantil | `0.10` | Damiani | `damiani` futuro |
| `structural_response.periods_sec` | `structural_response.yaml` | Periodos estructurales futuros. | s | lista YAML | Criterio de proyecto | `structural` futuro |
| `structural_response.damping_ratios` | `structural_response.yaml` | Razones de amortiguamiento futuras. | fraccion | `0.05` | Criterio de proyecto | `structural` futuro |
| `structural_response.inelastic_R_values` | `structural_response.yaml` | Factores R futuros. | razon | `1,2,4,6` | Criterio de proyecto | `structural` futuro |
| `structural_response.ductility_targets` | `structural_response.yaml` | Ductilidades objetivo futuras. | razon | `1,2,4` | Criterio de proyecto | `structural` futuro |
| `structural_response.post_yield_stiffness_ratio` | `structural_response.yaml` | Relacion post-fluencia futura. | razon | `0.03` | Criterio de proyecto | `structural` futuro |
