# Diagnostico de seleccion de f_lc

- `RecordID`: `chRID000250`
- `H5`: `F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\20100311145529_QF01.h5`
- `run_datetime`: `2026-05-12T12:29:07.068471-04:00`
- `EventID`: `20100311145529`
- `StationID`: `QF01`
- `Mw`: `7.0`

> Este diagnostico no reprocesa la base original ni modifica el pipeline principal del Hito 2.

## Valores de referencia

| record_id | component | source | flc_hz |
| --- | --- | --- | --- |
| chRID000250 | N | h5_metadata | 0.317383 |
| chRID000250 | N | flatfile | 0.317 |
| chRID000250 | N | hito2_recomputed | 0.162631 |
| chRID000250 | E | h5_metadata | 0.317383 |
| chRID000250 | E | flatfile | 0.317 |
| chRID000250 | E | hito2_recomputed | 0.0361402 |
| chRID000250 | Z | h5_metadata | 0.317383 |
| chRID000250 | Z | flatfile | 0.317 |
| chRID000250 | Z | hito2_recomputed | 0.0542103 |

## H5 vs flatfile

- H5 y flatfile son consistentes para `LowFrec_Filter_Hz_` dentro de la precision reportada.

| record_id | component | filter_type | value_h5 | value_flatfile | difference | relative_difference | status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chRID000250 | N | low_cut | 0.317383 | 0.317 | 0.000382812 | 0.00120615 | OK_ROUNDED_3_DECIMALS |
| chRID000250 | N | high_cut | 47.5 | 47.5 | 0 | 0 | OK |
| chRID000250 | E | low_cut | 0.317383 | 0.317 | 0.000382812 | 0.00120615 | OK_ROUNDED_3_DECIMALS |
| chRID000250 | E | high_cut | 47.5 | 47.5 | 0 | 0 | OK |
| chRID000250 | Z | low_cut | 0.317383 | 0.317 | 0.000382812 | 0.00120615 | OK_ROUNDED_3_DECIMALS |
| chRID000250 | Z | high_cut | 47.5 | 47.5 | 0 | 0 | OK |

## Diagnostico de grilla FFT

- El f_lc H5 aparece exactamente en al menos una grilla evaluada: `[{'component': 'N', 'zero_padding': 'next_power_of_two', 'df': 0.012207031250010658, 'nfft': 8192}, {'component': 'E', 'zero_padding': 'next_power_of_two', 'df': 0.012207031250010658, 'nfft': 8192}, {'component': 'Z', 'zero_padding': 'next_power_of_two', 'df': 0.012207031250010658, 'nfft': 8192}]`.
- Frecuencia mas cercana global: 0.317382813 Hz (componente N, padding next_power_of_two, delta 2.89e-13 Hz).

| target_flc_h5 | closest_frequency_in_grid | frequency_difference | relative_difference | exact_match_boolean | index_of_closest_frequency | df | nfft | signal_window_duration | noise_window_duration | component | taper | zero_padding | fas_normalization |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.317383 | 0.325262 | 0.0078792 | 0.0248256 | False | 18 | 0.0180701 | 5534 | 55.33 | 55.33 | N | none | none | raw_fft_amplitude |
| 0.317383 | 0.317383 | 2.88658e-13 | 9.09495e-13 | True | 26 | 0.012207 | 8192 | 55.33 | 55.33 | N | none | next_power_of_two | raw_fft_amplitude |
| 0.317383 | 0.316227 | -0.00115585 | 0.00364182 | False | 35 | 0.00903506 | 11068 | 55.33 | 55.33 | N | none | double_length | raw_fft_amplitude |
| 0.317383 | 0.325262 | 0.0078792 | 0.0248256 | False | 18 | 0.0180701 | 5534 | 55.33 | 55.33 | E | none | none | raw_fft_amplitude |
| 0.317383 | 0.317383 | 2.88658e-13 | 9.09495e-13 | True | 26 | 0.012207 | 8192 | 55.33 | 55.33 | E | none | next_power_of_two | raw_fft_amplitude |
| 0.317383 | 0.316227 | -0.00115585 | 0.00364182 | False | 35 | 0.00903506 | 11068 | 55.33 | 55.33 | E | none | double_length | raw_fft_amplitude |
| 0.317383 | 0.325262 | 0.0078792 | 0.0248256 | False | 18 | 0.0180701 | 5534 | 55.33 | 55.33 | Z | none | none | raw_fft_amplitude |
| 0.317383 | 0.317383 | 2.88658e-13 | 9.09495e-13 | True | 26 | 0.012207 | 8192 | 55.33 | 55.33 | Z | none | next_power_of_two | raw_fft_amplitude |
| 0.317383 | 0.316227 | -0.00115585 | 0.00364182 | False | 35 | 0.00903506 | 11068 | 55.33 | 55.33 | Z | none | double_length | raw_fft_amplitude |

## Diagnostico de SNR

- Primeros cruces y cruces persistentes se guardan en `snr_crossing_candidates_N/E/Z.csv`.
- La tabla completa de reglas alternativas esta en `flc_selection_variants.csv`.

| component | use_smoothed_snr | first_crossing_hz | persistent |
| --- | --- | --- | --- |
| N | False | 0.108421 | False |
| N | True | 0.162631 | False |
| E | False | 0.0361402 | True |
| E | True | 0.0361402 | True |
| Z | False | 0.0542103 | True |
| Z | True | 0.0542103 | True |

## Variantes mas cercanas al H5

| component | selected_flc | h5_flc | delta_flc_vs_h5 | abs_delta_ln_flc_vs_h5 | snr_threshold | use_smoothed_snr | konno_b | crossing_rule | taper | zero_padding | fas_normalization | noise_end | s_end |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | 0.325262 | 0.317383 | 0.0078792 | 0.0245224 | 2 | True | 20 | last_crossing_before_stable_band | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| N | 0.325262 | 0.317383 | 0.0078792 | 0.0245224 | 2 | True | 20 | closest_crossing_to_h5_value | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| N | 0.325262 | 0.317383 | 0.0078792 | 0.0245224 | 3 | True | 20 | closest_crossing_to_h5_value | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| N | 0.325262 | 0.317383 | 0.0078792 | 0.0245224 | 3 | True | 20 | last_crossing_before_stable_band | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| N | 0.325262 | 0.317383 | 0.0078792 | 0.0245224 | 3 | True | 20 | first_persistent_crossing | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| Z | 0.307192 | 0.317383 | -0.0101909 | 0.032636 | 3 | True | 20 | first_crossing_from_low_frequency | cosine_5_percent | none | raw_fft_amplitude | 94.77 | 183.13 |
| Z | 0.307192 | 0.317383 | -0.0101909 | 0.032636 | 4 | False | 10 | closest_crossing_to_h5_value | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| Z | 0.307192 | 0.317383 | -0.0101909 | 0.032636 | 4 | True | 60 | closest_crossing_to_h5_value | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| Z | 0.343332 | 0.317383 | 0.0259493 | 0.0785896 | 4 | True | 60 | last_crossing_before_stable_band | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| Z | 0.361402 | 0.317383 | 0.0440194 | 0.129883 | 3 | False | 10 | closest_crossing_to_h5_value | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| E | 0.0366211 | 0.317383 | -0.280762 | 2.15948 | 3 | True | 20 | first_crossing_from_low_frequency | hann | next_power_of_two | raw_fft_amplitude | 94.77 | 183.13 |
| E | 0.0361402 | 0.317383 | -0.281243 | 2.1727 | 4 | True | 30 | first_crossing_from_low_frequency | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| E | 0.0361402 | 0.317383 | -0.281243 | 2.1727 | 4 | True | 10 | last_crossing_before_stable_band | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| E | 0.0361402 | 0.317383 | -0.281243 | 2.1727 | 4 | True | 10 | closest_crossing_to_h5_value | none | none | raw_fft_amplitude | 94.77 | 183.13 |
| E | 0.0361402 | 0.317383 | -0.281243 | 2.1727 | 4 | True | 10 | first_crossing_from_low_frequency | none | none | raw_fft_amplitude | 94.77 | 183.13 |

## Sensibilidades

- Filas de suavizado/KO: `216`.
- Filas taper/padding: `27`.
- Filas normalizacion FAS: `12`.
- Filas ventanas: `18`.

## Hipotesis de f_lc comun

- H5 usa un valor comun N/E/Z: `True`.

| hypothesis | hypothesis_flc |
| --- | --- |
| componentwise_E | 0.0361402 |
| componentwise_N | 0.162631 |
| componentwise_Z | 0.0542103 |
| maximum_across_components | 0.162631 |
| mean_across_components | 0.0843272 |
| median_across_components | 0.0542103 |
| minimum_across_components | 0.0361402 |
| same_h5_flc_all_components | 0.317383 |

## Conclusion automatica

- El valor H5 pertenece a al menos una grilla FFT evaluada; por tanto la discretizacion puede ser parte de la explicacion.
- La regla base del Hito 2 reproduce los f_lc recalculados actuales, pero no el valor H5 comun.
- Alguna variante de suavizado o regla de cruce se acerca al H5 en al menos una componente; revisar `smoothing_sensitivity.csv`.
- Hay una variante de taper/padding cercana al H5 en al menos una componente; conviene revisarla antes de modificar el pipeline.
- No hay evidencia fuerte de que normalizacion FAS explique por si solo la diferencia.
- No hay evidencia fuerte de que ventanas explique por si solo la diferencia.
- El H5 reporta un f_lc comun para N/E/Z; esto es evidencia de una regla comun o de un redondeo/reporting posterior.
- La hipotesis comun mas cercana al H5 entre las evaluadas es `same_h5_flc_all_components` con diferencia media 0 Hz.
- El maximo de los f_lc recalculados del Hito 2 tampoco coincide con el f_lc H5 comun.
- No se recomienda forzar coincidencia en el pipeline principal sin revisar la regla operativa exacta de cruce/reporting.

## Warnings

- Sin warnings.

## Figuras generadas

- `fig_snr_variants_by_component.png`
- `fig_snr_variants_by_component.pdf`
- `fig_flc_sensitivity_heatmap.png`
- `fig_flc_sensitivity_heatmap.pdf`
- `fig_frequency_grid_near_h5_flc.png`
- `fig_frequency_grid_near_h5_flc.pdf`
- `fig_common_flc_hypotheses.png`
- `fig_common_flc_hypotheses.pdf`
