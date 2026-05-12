# Auditoria multi-registro de f_lc

- `run_datetime`: `2026-05-12T12:59:30.055297-04:00`
- Registros solicitados: `10`
- Registros diagnosticados: `10`
- RecordIDs especificos: ``

## Objetivo

Evaluar si el patron observado en `chRID000250` se repite en otros registros piloto: `f_lc` comun N/E/Z en H5/flatfile y coincidencia exacta con grillas FFT, especialmente `next_power_of_two`.

No se modifica el pipeline principal ni se fuerza coincidencia con H5.

## Criterios de seleccion

- H5 disponible.
- Aceleracion cruda N/E/Z completa.
- Aceleracion procesada N/E/Z completa.
- Preferencia por velocidad/desplazamiento procesados completos.
- Preferencia por ventanas H5 completas.
- Diversidad razonable en Mw, distancia, tipo tectonico y `LowFrec_Filter_Hz_`.

## Registros analizados

| RecordID | EventID | StationID | Mw | TectonicType | Rrup_km_ | Rhyp_km_ | h5_path | h5_filename | has_complete_raw_acc | has_complete_processed_acc | has_complete_processed_vel | has_complete_processed_dis | has_complete_windows | LowFrec_Filter_Hz_ | selection_reason |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| chRID000253 | 20100311145529 | QF06 | 7 | ShallowCrust | 92.505 | 124.3 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100311145529_QF06.h5 | True | True | True | True | True | ['0.020'; '0.020'; '0.020'] | h5_available; raw_acc_complete; processed_acc_complete; processed_vel_complete; processed_dis_complete; windows_complete |
| chRID000250 | 20100311145529 | QF01 | 7 | ShallowCrust | 180.73 | 216.962 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100311145529_QF01.h5 | True | True | True | True | True | ['0.317'; '0.317'; '0.317'] | h5_available; raw_acc_complete; processed_acc_complete; processed_vel_complete; processed_dis_complete; windows_complete |
| chRID000251 | 20100311145529 | QF19 | 7 | ShallowCrust | 347.82 | 357.812 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100311145529_QF19.h5 | True | True | True | True | True | ['0.020'; '0.020'; '0.020'] | h5_available; raw_acc_complete; processed_acc_complete; processed_vel_complete; processed_dis_complete; windows_complete |
| chRID000252 | 20100311145529 | QF04 | 7 | ShallowCrust | 137.93 | 174.609 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100311145529_QF04.h5 | True | True | True | True | True | ['0.020'; '0.020'; '0.020'] | h5_available; raw_acc_complete; processed_acc_complete; processed_vel_complete; processed_dis_complete; windows_complete |
| chRID000196 | 20100227063515 | COPI01R | 8.8 | Interface | 727.704 | 1016.75 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100227063515_COPI01R.h5 | True | True | False | False | True | ['0.020'; '0.202'; '0.020'] | h5_available; raw_acc_complete; processed_acc_complete; missing_processed_vel_complete; missing_processed_dis_complete; windows_complete |
| chRID000098 | 20050613224440 | TARA08R | 7.78 | Inslab | 131.189 | 156.301 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20050613224440_TARA08R.h5 | True | True | False | False | True | ['0.226'; '0.359'; '0.100'] | h5_available; raw_acc_complete; processed_acc_complete; missing_processed_vel_complete; missing_processed_dis_complete; windows_complete |
| chRID000225 | 20100227063515 | MAUL01R | 8.8 | Interface | 79.969 | 209.114 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100227063515_MAUL01R.h5 | True | True | False | False | True | ['0.020'; '0.096'; '0.020'] | h5_available; raw_acc_complete; processed_acc_complete; missing_processed_vel_complete; missing_processed_dis_complete; windows_complete |
| chRID000223 | 20100227063515 | MAUL02R | 8.8 | Interface | 51.5484 | 176.632 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100227063515_MAUL02R.h5 | True | True | False | False | True | ['0.025'; '0.020'; '0.020'] | h5_available; raw_acc_complete; processed_acc_complete; missing_processed_vel_complete; missing_processed_dis_complete; windows_complete |
| chRID000208 | 20100227063515 | VALP02R | 8.8 | Interface | 99.9481 | 381.745 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100227063515_VALP02R.h5 | True | True | False | False | True | ['0.152'; '0.100'; '0.100'] | h5_available; raw_acc_complete; processed_acc_complete; missing_processed_vel_complete; missing_processed_dis_complete; windows_complete |
| chRID000198 | 20100227063515 | LAGO01R | 8.8 | Interface | 81.4007 | 396.858 | F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\2... | 20100227063515_LAGO01R.h5 | True | True | False | False | True | ['0.064'; '0.020'; '0.020'] | h5_available; raw_acc_complete; processed_acc_complete; missing_processed_vel_complete; missing_processed_dis_complete; windows_complete |

## Resultados principales

- H5 y flatfile consistentes en `f_lc`: `10/10` registros.
- H5 usa `f_lc` comun N/E/Z: `4/10` registros.
- Flatfile usa `f_lc` comun N/E/Z: `4/10` registros.
- `f_lc` H5 cae exactamente en grilla FFT sin padding: `0/10` registros.
- `f_lc` H5 cae exactamente en grilla FFT `next_power_of_two`: `1/10` registros.
- `f_lc` H5 cae exactamente en grilla FFT `double_length`: `0/10` registros.
- Comparaciones componente a componente con `f_lc` recalculado menor que H5: `33.3%`.
- Comparaciones componente a componente con `f_lc` recalculado mayor que H5: `66.7%`.

## Resumen agregado

| metric | value |
| --- | --- |
| n_records_analyzed | 10 |
| h5_flatfile_all_components_match_percent | 100 |
| h5_common_flc_percent | 40 |
| flatfile_common_flc_percent | 40 |
| h5_flc_on_grid_none_all_components_percent | 0 |
| h5_flc_on_grid_next_power_of_two_all_components_percent | 10 |
| h5_flc_on_grid_double_length_all_components_percent | 0 |
| component_comparisons_count | 24 |
| recomputed_flc_lower_than_h5_percent | 33.3333 |
| recomputed_flc_greater_than_h5_percent | 66.6667 |
| h5_equals_max_recomputed_percent | 0 |
| h5_equals_median_recomputed_percent | 0 |
| h5_equals_min_recomputed_percent | 0 |
| delta_ln_N_median | 0.458332 |
| delta_ln_N_mean | 0.0595884 |
| delta_ln_N_q25 | -0.801296 |
| delta_ln_N_q75 | 0.809951 |
| delta_ln_E_median | 0.414623 |
| delta_ln_E_mean | 0.000263351 |
| delta_ln_E_q25 | -0.625689 |
| delta_ln_E_q75 | 0.668381 |
| delta_ln_Z_median | 0.42955 |
| delta_ln_Z_mean | 0.190278 |
| delta_ln_Z_q25 | -0.0412868 |
| delta_ln_Z_q75 | 0.668381 |
| failed_records_count | 2 |
| failed_components_count | 6 |
| window_failures_count | 6 |
| snr_failures_count | 0 |
| exception_failures_count | 6 |
| read_failures_count | 0 |

## Interpretacion

- El uso de `f_lc` comun N/E/Z en H5 no aparece como claramente sistematico en esta muestra.
- La coincidencia con grilla `next_power_of_two` no domina claramente la muestra.
- El pipeline actual no muestra una tendencia dominante a subestimar `f_lc` respecto a H5.
- `chRID000250` comparte algunos patrones con la muestra, pero no todos; tratarlo como caso informativo, no necesariamente representativo.

## Recomendacion

- Mantener el pipeline principal sin cambios por ahora.
- Cerrar Hito 2 solo si el nivel de discrepancia observado es aceptable para una primera replica funcional.
- Si se requiere mayor trazabilidad, ampliar esta auditoria a mas registros antes del batch de 100.

## Figuras generadas

- `fig_h5_vs_recomputed_flc_scatter.png`
- `fig_h5_vs_recomputed_flc_scatter.pdf`
- `fig_delta_ln_flc_by_component.png`
- `fig_delta_ln_flc_by_component.pdf`
- `fig_common_flc_frequency.png`
- `fig_common_flc_frequency.pdf`
- `fig_grid_match_by_padding_mode.png`
- `fig_grid_match_by_padding_mode.pdf`
- `fig_flc_h5_flatfile_consistency.png`
- `fig_flc_h5_flatfile_consistency.pdf`
