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
| `diagnostics.single_record_output_dir_name` | `defaults.yaml` | Carpeta relativa dentro de `outputs/` para diagnosticos de un H5 individual. | nombre | `h5_single_record_diagnostics` | Criterio de proyecto | `scripts/05_diagnose_single_h5.py` |
| `diagnostics.minimum_samples_for_time_series` | `defaults.yaml` | Minimo de muestras para considerar que una senal permite diagnostico temporal basico. | muestras | `2` | Criterio de diagnostico | `validation.h5_diagnostics` |
| `diagnostics.signal_units_assumed` | `defaults.yaml` | Unidades asumidas para reportar senales H5 sin conversion. | unidades | `acc=m/s^2, vel=m/s, dis=m` | Bastias 2026, criterio de Hito 1 | `io.h5_reader`, `validation.h5_diagnostics` |
| `diagnostics.metadata_comparison.numeric_absolute_tolerance` | `defaults.yaml` | Tolerancia absoluta para comparar valores numericos H5 vs master. | unidades del campo | `1.0e-6` | Criterio de diagnostico | `validation.h5_diagnostics` |
| `diagnostics.metadata_comparison.numeric_relative_tolerance` | `defaults.yaml` | Tolerancia relativa para comparar valores numericos H5 vs master. | razon | `1.0e-3` | Criterio de diagnostico | `validation.h5_diagnostics` |
| `diagnostics.window_markers` | `defaults.yaml` | Campos de metadata marcados como lineas verticales en graficos de diagnostico. | nombres | `NoiseStart,tP_rec,tS_rec,S_end,CodaStart,CodaEnd` | Bastias 2026 | `plotting.waveform_plots` |
| `diagnostics.plotting.figure_width_in` | `defaults.yaml` | Ancho de figuras diagnosticas. | pulgadas | `11` | Criterio visual | `plotting.waveform_plots` |
| `diagnostics.plotting.panel_height_in` | `defaults.yaml` | Alto por panel/componente en figuras diagnosticas. | pulgadas | `2.6` | Criterio visual | `plotting.waveform_plots` |
| `diagnostics.plotting.dpi` | `defaults.yaml` | Resolucion de salida PNG para diagnosticos. | dpi | `180` | Criterio visual | `plotting.waveform_plots` |
| `diagnostics.plotting.raw_line_width` | `defaults.yaml` | Grosor de linea para aceleracion cruda. | puntos | `0.8` | Criterio visual | `plotting.waveform_plots` |
| `diagnostics.plotting.processed_line_width` | `defaults.yaml` | Grosor de linea para senales procesadas. | puntos | `0.9` | Criterio visual | `plotting.waveform_plots` |
| `diagnostics.plotting.window_line_width` | `defaults.yaml` | Grosor de lineas verticales de ventanas. | puntos | `0.8` | Criterio visual | `plotting.waveform_plots` |
| `h5_signal_availability.min_samples_valid_timeseries` | `defaults.yaml` | Minimo de muestras para clasificar un dataset H5 como serie temporal valida en la auditoria. | muestras | `10` | Criterio de auditoria Hito 1 | `validation.h5_signal_availability` |
| `h5_signal_availability.output_summary_csv` | `defaults.yaml` | Nombre del CSV largo de disponibilidad de senales H5. | nombre archivo | `h5_signal_availability_summary.csv` | Criterio de proyecto | `scripts/06_audit_h5_signal_availability.py` |
| `h5_signal_availability.report_path` | `defaults.yaml` | Ruta relativa del reporte Markdown de disponibilidad H5. | ruta | `h5_inspection/h5_signal_availability_report.md` | Criterio de proyecto | `scripts/06_audit_h5_signal_availability.py` |
| `h5_signal_availability.large_case_alternatives_csv` | `defaults.yaml` | Ruta relativa del CSV de candidatos alternativos completos para caso grande. | ruta | `selection/large_case_alternatives_with_complete_signals.csv` | Criterio de proyecto | `scripts/06_audit_h5_signal_availability.py` |
| `h5_signal_availability.auto_update_selected_large_case` | `defaults.yaml` | Permite actualizar `selected_large_case.csv` si el caso actual no tiene senales completas y existe un candidato mejor. | booleano | `true` | Criterio de Hito 1 | `scripts/06_audit_h5_signal_availability.py` |
| `h5_signal_availability.reference_record_ids` | `defaults.yaml` | RecordIDs destacados en el reporte para confirmar si un problema observado es aislado o sistematico. | IDs | `chRID000222` | Criterio de auditoria Hito 1 | `scripts/06_audit_h5_signal_availability.py` |
| `bastias_single_processing.output_dir_name` | `defaults.yaml` | Carpeta relativa dentro de `outputs/` para reprocesamiento Bastias/BM16 de un registro. | nombre | `bastias_single_record_processing` | Criterio Hito 2 | `scripts/07_process_single_h5_bastias.py` |
| `bastias_single_processing.min_samples_valid_h5_processed` | `defaults.yaml` | Minimo de muestras para comparar una senal procesada H5 contra la reprocesada. | muestras | `10` | Criterio Hito 2 | `validation.compare_processed_signals` |
| `process_component_by_component` | `processing_bastias.yaml` | Indica procesamiento por componente. | booleano | `true` | BM16/Bastias 2026 | reservado |
| `snr.threshold` | `processing_bastias.yaml` | Umbral SNR futuro. | razon | `3.0` | BM16/Bastias 2026 | `processing.snr` futuro |
| `snr.smoothing_method` | `processing_bastias.yaml` | Metodo de suavizado de espectros. | texto | `konno_ohmachi` | BM16/Bastias 2026 | `processing.snr` futuro |
| `snr.konno_ohmachi_b` | `processing_bastias.yaml` | Parametro b de Konno-Ohmachi. | adimensional | `20` | BM16/Bastias 2026 | `processing.snr` futuro |
| `snr.use_smoothed_snr_for_flc` | `processing_bastias.yaml` | Usa SNR suavizado para seleccionar frecuencia low-cut. | booleano | `true` | BM16/Bastias 2026 | `processing.process_bastias_single` |
| `snr.flc_min_hz` | `processing_bastias.yaml` | Frecuencia low-cut minima permitida. | Hz | `0.02` | BM16/Bastias 2026 | `processing.snr` |
| `filter.type` | `processing_bastias.yaml` | Tipo de filtro futuro. | texto | `butterworth` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.order` | `processing_bastias.yaml` | Orden del filtro futuro. | orden | `4` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.acausal` | `processing_bastias.yaml` | Aplicacion acausal del filtro. | booleano | `true` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.domain_reference` | `processing_bastias.yaml` | Referencia de implementacion del filtro. | texto | `frequency_domain` | BM16/Bastias 2026 | `processing.filters` futuro |
| `filter.implementation` | `processing_bastias.yaml` | Implementacion usada en Hito 2 para filtro acausal. | texto | `frequency_domain` | BM16/Bastias 2026 | `processing.filters` |
| `filter.use_h5_reported_fhc_if_available` | `processing_bastias.yaml` | Usa high-cut reportado en metadata H5 si existe. | booleano | `true` | Criterio Hito 2 | `processing.process_bastias_single` |
| `filter.high_cut_fallback` | `processing_bastias.yaml` | Regla para high-cut si falta en H5. | texto | `0.8_nyquist` | Criterio Hito 2 | `processing.process_bastias_single` |
| `filter.usable_period_reduction_factor` | `processing_bastias.yaml` | Factor para periodo usable desde frecuencia low-cut. | razon | `1.25` | BM16/Bastias 2026 | `metadata.selection`, futuro |
| `demean.remove_mean_before_filter` | `processing_bastias.yaml` | Remueve media de aceleracion cruda antes del filtrado. | booleano | `true` | Criterio Hito 2 | `processing.process_bastias_single` |
| `padding.enabled` | `processing_bastias.yaml` | Activa configuracion de padding. En Hito 2 se deja en cero. | booleano | `true` | Criterio Hito 2 | `processing.process_bastias_single` |
| `padding.mode` | `processing_bastias.yaml` | Modo de padding configurado. | texto | `zero_pad_end` | Criterio Hito 2 | `processing.process_bastias_single` |
| `padding.n_seconds` | `processing_bastias.yaml` | Duracion de padding a agregar. | s | `0.0` | Criterio Hito 2 | `processing.process_bastias_single` |
| `baseline.enabled` | `processing_bastias.yaml` | Activa correccion polinomial de linea base. | booleano | `true` | BM16/Bastias 2026 | `processing.baseline` |
| `baseline.polynomial_order` | `processing_bastias.yaml` | Orden de correccion de linea base futura. | orden | `6` | BM16/Bastias 2026 | `processing.baseline` futuro |
| `baseline.constrain_polynomial_constant_term` | `processing_bastias.yaml` | Restriccion del termino constante. | booleano | `true` | BM16/Bastias 2026 | `processing.baseline` futuro |
| `baseline.constrain_polynomial_linear_term` | `processing_bastias.yaml` | Restriccion del termino lineal. | booleano | `true` | BM16/Bastias 2026 | `processing.baseline` futuro |
| `baseline.correction_domain` | `processing_bastias.yaml` | Aplica correccion restando segunda derivada del polinomio en aceleracion. | texto | `acceleration_from_second_derivative` | BM16/Bastias 2026 | `processing.baseline` |
| `windows.use_h5_metadata_windows` | `processing_bastias.yaml` | Usa ventanas ya almacenadas en metadata H5. | booleano | `true` | Criterio Hito 2 | `processing.windows` |
| `windows.required_metadata` | `processing_bastias.yaml` | Campos requeridos para construir ventanas H5. | nombres | `NoiseStart,tP_rec,tS_rec,S_end,CodaStart,CodaEnd` | Bastias 2026 | `processing.windows` |
| `windows.noise_start_definition` | `processing_bastias.yaml` | Definicion del inicio de ruido. | expresion | `max(0, tP - DS)` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.s_end_definition` | `processing_bastias.yaml` | Definicion del fin de onda S. | texto | `time_at_80_percent_CAV` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.s_end_cav_fraction` | `processing_bastias.yaml` | Fraccion CAV para fin de S. | fraccion | `0.80` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.coda_end_definition` | `processing_bastias.yaml` | Definicion del fin de coda. | expresion | `min(t_end, tS + 3*DS)` | BM16/Bastias 2026 | `processing.windows` futuro |
| `windows.coda_start_definition` | `processing_bastias.yaml` | Definicion del inicio de coda. | expresion | `max(tS_end, tC_end - DS)` | BM16/Bastias 2026 | `processing.windows` futuro |
| `integration.method` | `processing_bastias.yaml` | Metodo de integracion numerica. | texto | `cumulative_trapezoid` | Criterio Hito 2 | `processing.baseline` |
| `integration.initial_velocity` | `processing_bastias.yaml` | Velocidad inicial para integracion. | m/s | `0.0` | Criterio Hito 2 | `processing.baseline` |
| `integration.initial_displacement` | `processing_bastias.yaml` | Desplazamiento inicial para integracion. | m | `0.0` | Criterio Hito 2 | `processing.baseline` |
| `units.acceleration_internal` | `processing_bastias.yaml` | Unidad interna asumida para aceleracion. | unidad | `m/s2` | Criterio Hito 2 | `processing.process_bastias_single` |
| `units.velocity_internal` | `processing_bastias.yaml` | Unidad interna asumida para velocidad. | unidad | `m/s` | Criterio Hito 2 | `processing.process_bastias_single` |
| `units.displacement_internal` | `processing_bastias.yaml` | Unidad interna asumida para desplazamiento. | unidad | `m` | Criterio Hito 2 | `processing.process_bastias_single` |
| `comparison.compare_against_h5_processed` | `processing_bastias.yaml` | Activa comparacion contra datasets procesados del H5. | booleano | `true` | Criterio Hito 2 | `validation.compare_processed_signals` |
| `comparison.metrics` | `processing_bastias.yaml` | Metricas reportadas en comparacion contra H5. | nombres | `rmse,max_abs_error,correlation,relative_peak_error` | Criterio Hito 2 | `validation.compare_processed_signals` |
| `flc_diagnostics.enabled` | `processing_bastias.yaml` | Activa diagnostico metodologico de seleccion low-cut. | booleano | `true` | Criterio Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.target_record_id` | `processing_bastias.yaml` | RecordID opcional para diagnostico FLC; `null` usa seleccion por defecto. | ID | `null` | Criterio Hito 2.1 | `scripts/08_diagnose_flc_selection.py` |
| `flc_diagnostics.use_selected_large_case_by_default` | `processing_bastias.yaml` | Usa `selected_large_case.csv` cuando no hay `--record-id` ni `--h5-path`. | booleano | `true` | Criterio Hito 2.1 | `scripts/08_diagnose_flc_selection.py` |
| `flc_diagnostics.snr_thresholds` | `processing_bastias.yaml` | Umbrales SNR evaluados en el diagnostico. | razon | `2,3,4` | BM16/Bastias 2026, diagnostico | `validation.flc_diagnostics` |
| `flc_diagnostics.konno_ohmachi_b_values` | `processing_bastias.yaml` | Valores b para sensibilidad Konno-Ohmachi. | adimensional | `10,20,30,40,60` | BM16/Bastias 2026, diagnostico | `validation.flc_diagnostics` |
| `flc_diagnostics.use_smoothed_snr_options` | `processing_bastias.yaml` | Evalua seleccion con SNR suavizado y sin suavizar. | booleano | `true,false` | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.crossing_rules` | `processing_bastias.yaml` | Reglas alternativas de cruce SNR. | nombres | lista YAML | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.persistent_crossing.min_consecutive_points` | `processing_bastias.yaml` | Puntos consecutivos sobre umbral para cruce persistente. | conteo | `3` | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.persistent_crossing.min_bandwidth_hz` | `processing_bastias.yaml` | Ancho minimo sobre umbral para cruce persistente. | Hz | `0.02` | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.taper_options` | `processing_bastias.yaml` | Tapers evaluados en FAS diagnostico. | nombres | `none,cosine_5_percent,hann` | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.zero_padding_options` | `processing_bastias.yaml` | Opciones de nfft/padding para sensibilidad. | nombres | `none,next_power_of_two,double_length` | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.fas_normalization_options` | `processing_bastias.yaml` | Normalizaciones FAS evaluadas. | nombres | lista YAML | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.window_variants` | `processing_bastias.yaml` | Variantes acotadas de ventanas de ruido y S usadas para FAS/SNR. | tiempos | lista YAML | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_diagnostics.common_flc_hypotheses` | `processing_bastias.yaml` | Hipotesis de frecuencia low-cut comun entre componentes. | booleanos | lista YAML | Diagnostico Hito 2.1 | `validation.flc_diagnostics` |
| `flc_multi_record_diagnostics.enabled` | `processing_bastias.yaml` | Activa auditoria multi-registro del reporting de `f_lc`. | booleano | `true` | Diagnostico Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.default_n_records` | `processing_bastias.yaml` | Numero por defecto de registros piloto a diagnosticar. | registros | `10` | Criterio Hito 2.2 | `scripts/09_diagnose_flc_multi_record.py` |
| `flc_multi_record_diagnostics.require_h5` | `processing_bastias.yaml` | Prioriza/requiere registros con H5 disponible en la seleccion diagnostica. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.require_raw_acc_complete` | `processing_bastias.yaml` | Prioriza/requiere aceleracion cruda completa N/E/Z. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.require_processed_acc_complete` | `processing_bastias.yaml` | Prioriza/requiere aceleracion procesada completa N/E/Z. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.prefer_processed_vel_dis_complete` | `processing_bastias.yaml` | Da preferencia a registros con velocidad/desplazamiento procesados completos. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.require_complete_windows` | `processing_bastias.yaml` | Prioriza/requiere metadata de ventanas completa. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.diagnostic_rules.run_current_pipeline_flc` | `processing_bastias.yaml` | Ejecuta la seleccion actual de `f_lc` del pipeline para comparar contra H5. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.diagnostic_rules.check_h5_flatfile_consistency` | `processing_bastias.yaml` | Compara `f_lc`/`f_hc` H5 contra flatfile. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.diagnostic_rules.check_common_h5_flc` | `processing_bastias.yaml` | Evalua si H5 reporta un `f_lc` comun para N/E/Z. | booleano | `true` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.diagnostic_rules.check_fft_grid_match.padding_modes` | `processing_bastias.yaml` | Modos de nfft/padding para evaluar si `f_lc` H5 cae en grilla FFT. | nombres | `none,next_power_of_two,double_length` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.common_flc_tolerance_hz` | `processing_bastias.yaml` | Tolerancia para clasificar `f_lc` N/E/Z como comun. | Hz | `1.0e-6` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.grid_match_tolerance_hz` | `processing_bastias.yaml` | Tolerancia para match exacto entre `f_lc` H5 y grilla FFT. | Hz | `1.0e-10` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_multi_record_diagnostics.flatfile_h5_tolerance_hz` | `processing_bastias.yaml` | Tolerancia H5-flatfile para valores redondeados de filtros. | Hz | `5.0e-4` | Criterio Hito 2.2 | `validation.flc_multi_record_diagnostics` |
| `flc_causal_diagnostics.enabled` | `processing_bastias.yaml` | Activa diagnostico causal de diferencias entre `f_lc` H5 y recalculado. | booleano | `true` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.default_n_records` | `processing_bastias.yaml` | Numero por defecto de registros usados en diagnostico causal. | registros | `10` | Criterio Hito 2.3 | `scripts/10_diagnose_flc_causal_factors.py` |
| `flc_causal_diagnostics.use_records_from` | `processing_bastias.yaml` | Archivos CSV fuente con registros seleccionados para diagnostico causal. | rutas | `outputs/flc_multi_record_diagnostics/selected_records_for_flc_diagnostics.csv` | Criterio Hito 2.3 | `scripts/10_diagnose_flc_causal_factors.py` |
| `flc_causal_diagnostics.snr_at_h5.interpolate_to_h5_flc` | `processing_bastias.yaml` | Interpola SNR reconstruido exactamente en `f_lc` H5. | booleano | `true` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.implied_threshold.enabled` | `processing_bastias.yaml` | Calcula umbral SNR implicito en `f_lc` H5. | booleano | `true` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.baseline_variant` | `processing_bastias.yaml` | Variante base contra la cual se mide mejora de ablation. | texto | `current_pipeline` | Criterio Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.design` | `processing_bastias.yaml` | Diseno de ablation usado para mantener la corrida acotada. | texto | `one_factor_at_a_time_plus_matlab` | Criterio Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.nfft_modes` | `processing_bastias.yaml` | Modos nfft evaluados causalmente. | nombres | `window_length,next_power_of_two,double_length` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.endpoint_policies` | `processing_bastias.yaml` | Politicas de inclusion/exclusion de extremos de ventanas. | nombres | `python_exclusive,matlab_inclusive` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.snr_construction` | `processing_bastias.yaml` | Formas de construir SNR: suavizar razon o razon de FAS suavizadas. | nombres | `smooth_ratio,ratio_of_smoothed_fas` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.konno_b_values` | `processing_bastias.yaml` | Valores b de Konno-Ohmachi evaluados causalmente. | adimensional | `10,20,30,40,60` | BM16/Bastias 2026, diagnostico | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.taper_options` | `processing_bastias.yaml` | Tapers evaluados causalmente. | nombres | `none,cosine_5_percent` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.fas_normalization` | `processing_bastias.yaml` | Normalizaciones FAS evaluadas causalmente. | nombres | `raw_fft_amplitude,amplitude_divided_by_n,one_sided_amplitude` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.crossing_rules` | `processing_bastias.yaml` | Reglas de cruce SNR evaluadas causalmente. | nombres | `first_crossing,first_persistent_crossing` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.persistent_crossing.min_consecutive_points` | `processing_bastias.yaml` | Puntos consecutivos para cruce persistente en diagnostico causal. | conteo | `3` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.ablation.persistent_crossing.min_bandwidth_hz` | `processing_bastias.yaml` | Ancho minimo para cruce persistente en diagnostico causal. | Hz | `0.02` | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.matlab_compatibility_variant` | `processing_bastias.yaml` | Variante diagnostica con nfft potencia de dos, endpoints inclusivos, razon de FAS suavizadas y cruce persistente. | parametros | bloque YAML | Diagnostico Hito 2.3 | `validation.flc_causal_diagnostics` |
| `flc_causal_diagnostics.impact_metrics.compare_filters` | `processing_bastias.yaml` | Variantes de filtro comparadas para impacto. | nombres | `h5_reported,snr_recomputed,best_ablation_variant,matlab_compatibility_variant` | Diagnostico Hito 2.3 | `validation.flc_impact_metrics` |
| `flc_causal_diagnostics.impact_metrics.periods_for_gain_check_sec` | `processing_bastias.yaml` | Periodos donde se reporta diferencia de ganancia del filtro. | s | `1,2,3,5,10` | Diagnostico Hito 2.3 | `validation.flc_impact_metrics` |
| `integrated_processing_audit.enabled` | `processing_bastias.yaml` | Activa la auditoria integrada de procesamiento Hito 2.4. | booleano | `true` | Diagnostico Hito 2.4 | `scripts/11_run_integrated_processing_audit.py` |
| `integrated_processing_audit.default_n_records` | `processing_bastias.yaml` | Numero base de registros representativos a auditar. | registros | `5` | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.record_selection.source_files` | `processing_bastias.yaml` | CSV fuente para seleccionar casos representativos. | rutas | lista YAML | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.record_selection.representative_cases` | `processing_bastias.yaml` | Criterios de inclusion de casos bajo/sobre H5, near-match, comun, parcial y referencias. | booleanos | bloque YAML | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.windows.compare_h5_windows_to_bm16_reconstructed` | `processing_bastias.yaml` | Compara ventanas H5 contra reconstruccion BM16 con DS. | booleano | `true` | BM16/Bastias, diagnostico | `validation.window_audit` |
| `integrated_processing_audit.windows.recompute_s_end_from_80_percent_cav` | `processing_bastias.yaml` | Recalcula S_end desde 80% de CAV acumulado por componente. | booleano | `true` | BM16/Bastias, diagnostico | `validation.window_audit` |
| `integrated_processing_audit.windows.check_window_endpoint_policies` | `processing_bastias.yaml` | Politicas de extremos evaluadas para ventanas. | nombres | `python_exclusive,matlab_inclusive` | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.fas.nfft_modes` | `processing_bastias.yaml` | Modos nfft evaluados en auditoria FAS. | nombres | `window_length,next_power_of_two,double_length` | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.fas.normalization_modes` | `processing_bastias.yaml` | Normalizaciones FAS evaluadas en auditoria. | nombres | lista YAML | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.fas.taper_options` | `processing_bastias.yaml` | Tapers evaluados en auditoria FAS/SNR. | nombres | `none,cosine_5_percent,hann` | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.snr.threshold` | `processing_bastias.yaml` | Umbral SNR nominal usado en auditoria integrada. | razon | `3.0` | BM16/Bastias | `validation.snr_smoothing_audit` |
| `integrated_processing_audit.snr.konno_b_values` | `processing_bastias.yaml` | Valores b Konno-Ohmachi auditados. | adimensional | `10,20,30,40,60` | BM16/Bastias, diagnostico | `validation.snr_smoothing_audit` |
| `integrated_processing_audit.snr.smoothing_methods` | `processing_bastias.yaml` | Construcciones SNR auditadas: suavizar razon o razon de FAS suavizadas. | nombres | `smooth_ratio,ratio_of_smoothed_fas` | Diagnostico Hito 2.4 | `validation.snr_smoothing_audit` |
| `integrated_processing_audit.snr.crossing_rules` | `processing_bastias.yaml` | Reglas de cruce SNR auditadas. | nombres | lista YAML | Diagnostico Hito 2.4 | `validation.snr_smoothing_audit` |
| `integrated_processing_audit.snr.persistent_crossing` | `processing_bastias.yaml` | Requisitos de cruce persistente para auditoria. | puntos/Hz | `3`, `0.02` | Diagnostico Hito 2.4 | `validation.snr_smoothing_audit` |
| `integrated_processing_audit.matlab_compatibility` | `processing_bastias.yaml` | Variante diagnostica de compatibilidad MATLAB. | parametros | bloque YAML | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.filter_transfer.compare_empirical_transfer_to_butterworth` | `processing_bastias.yaml` | Compara transferencia empirica raw-H5 contra Butterworth teorico. | booleano | `true` | Diagnostico Hito 2.4 | `validation.filter_transfer_audit` |
| `integrated_processing_audit.filter_transfer.min_frequency_hz` | `processing_bastias.yaml` | Frecuencia minima de interes para transferencia. | Hz | `0.005` | Diagnostico Hito 2.4 | `validation.filter_transfer_audit` |
| `integrated_processing_audit.filter_transfer.max_frequency_hz` | `processing_bastias.yaml` | Frecuencia maxima de interes para transferencia. | Hz | `100.0` | Diagnostico Hito 2.4 | `validation.filter_transfer_audit` |
| `integrated_processing_audit.baseline.polynomial_order` | `processing_bastias.yaml` | Orden polinomial auditado para baseline. | orden | `6` | BM16/Bastias | `validation.baseline_audit` |
| `integrated_processing_audit.baseline.compare_time_origin_options` | `processing_bastias.yaml` | Origenes temporales evaluados para ajuste polinomial. | nombres | lista YAML | Diagnostico Hito 2.4 | `validation.baseline_audit` |
| `integrated_processing_audit.baseline.constrain_constant_and_linear_terms_to_zero` | `processing_bastias.yaml` | Restringe terminos constante y lineal en baseline. | booleano | `true` | BM16/Bastias | `validation.baseline_audit` |
| `integrated_processing_audit.impact.compare_processing_modes` | `processing_bastias.yaml` | Modos comparados: H5, f_lc H5, f_lc recalculado y variantes diagnosticas. | nombres | lista YAML | Diagnostico Hito 2.4 | `validation.processing_audit` |
| `integrated_processing_audit.impact.metrics` | `processing_bastias.yaml` | Metricas de impacto reportadas para aceleracion, velocidad y desplazamiento. | nombres | lista YAML | Diagnostico Hito 2.4 | `validation.processing_audit` |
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
