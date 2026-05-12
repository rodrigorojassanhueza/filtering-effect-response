# Diagnostico de H5 individual

- `RecordID/H5`: `chRID000222`
- `h5_path`: `F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\20100227063515_CONC01R.h5`
- `run_datetime`: `2026-05-12T11:01:38.967202-04:00`

> En este hito no se reprocesan señales; solo se diagnostican datos existentes.

## Metadata resumida

| field | value |
| --- | --- |
| RecordID | 20100227063515_CONC01R |
| EventID | 20100227063515 |
| StationID | CONC01R |
| Mw |  |
| TectonicType |  |
| dt | 0.005 |
| df | 200.0 |
| h5_filename | 20100227063515_CONC01R.h5 |

## Senales disponibles

| component | signal_type | processing_state | group | dataset | n_samples | t_min | t_max | duration | dt_median | dt_std | min_value | max_value | mean_value | abs_max | unit_assumed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | acc | raw | Unprocessed_data | N_acc | 28336 | 0.0 | 141.675 | 141.675 | 0.004999999999999005 | 5.7706011402398746e-15 | -331.9704 | 394.7544 | 0.0024407291078489364 | 394.7544 | m/s^2 |
| E | acc | raw | Unprocessed_data | E_acc | 28336 | 0.0 | 141.675 | 141.675 | 0.004999999999999005 | 5.7706011402398746e-15 | -277.623 | 279.4869 | 0.0011632411067195151 | 279.4869 | m/s^2 |
| Z | acc | raw | Unprocessed_data | Z_acc | 28336 | 0.0 | 141.675 | 141.675 | 0.004999999999999005 | 5.7706011402398746e-15 | -389.457 | 351.198 | 0.0011113107001693551 | 389.457 | m/s^2 |
| N | acc | processed | Processed_data | N_acc | 28336 | 0.0 | 141.675 | 141.675 | 0.004999999999999005 | 5.7706011402398746e-15 | -345.068974407348 | 396.182412733403 | 1.623324879525914e-06 | 396.182412733403 | m/s^2 |
| E | acc | processed | Processed_data | E_acc | 28336 | 0.0 | 141.675 | 141.675 | 0.004999999999999005 | 5.7706011402398746e-15 | -280.056775641037 | 280.45453401677 | 3.7384909208845914e-05 | 280.45453401677 | m/s^2 |
| Z | acc | processed | Processed_data | Z_acc | 28336 | 0.0 | 141.675 | 141.675 | 0.004999999999999005 | 5.7706011402398746e-15 | -392.88256530658 | 377.043236676726 | 2.9780176882173333e-05 | 392.88256530658 | m/s^2 |
| N | vel | processed | Processed_data | N_vel | 1 | 0.0 | 0.0 | 0.0 |  |  | 0.0 | 0.0 | 0.0 | 0.0 | m/s |
| E | vel | processed | Processed_data | E_vel | 1 | 0.0 | 0.0 | 0.0 |  |  | 0.0 | 0.0 | 0.0 | 0.0 | m/s |
| Z | vel | processed | Processed_data | Z_vel | 1 | 0.0 | 0.0 | 0.0 |  |  | 0.0 | 0.0 | 0.0 | 0.0 | m/s |
| N | dis | processed | Processed_data | N_dis | 1 | 0.0 | 0.0 | 0.0 |  |  | 0.0 | 0.0 | 0.0 | 0.0 | m |
| E | dis | processed | Processed_data | E_dis | 1 | 0.0 | 0.0 | 0.0 |  |  | 0.0 | 0.0 | 0.0 | 0.0 | m |
| Z | dis | processed | Processed_data | Z_dis | 1 | 0.0 | 0.0 | 0.0 |  |  | 0.0 | 0.0 | 0.0 | 0.0 | m |

## Filtros por componente

| component | f_lc | f_hc |
| --- | --- | --- |
| N | 0.02 | 30.0 |
| E | 0.02 | 30.0 |
| Z | 0.02 | 30.0 |

## Ventanas

| window_field | time_s |
| --- | --- |
| NoiseStart | 0.0 |
| tP_rec | 2.0 |
| tS_rec | 6.53 |
| S_end | 78.62 |
| CodaStart | 78.62 |
| CodaEnd | 141.675 |

## Comparacion H5 vs master index

| status | count |
| --- | --- |
| OK | 9 |
| NOT_COMPARABLE | 6 |
| MISSING_H5 | 5 |
| DIFFERENT | 3 |

| field | value_h5 | value_master | difference | relative_difference | status |
| --- | --- | --- | --- | --- | --- |
| RecordID | 20100227063515_CONC01R | chRID000222 |  |  | DIFFERENT |
| EventID | 20100227063515 | 20100227063515 |  |  | OK |
| StationID | CONC01R | CONC01R |  |  | OK |
| Mw |  | 8.8 |  |  | MISSING_H5 |
| TectonicType |  | Interface |  |  | MISSING_H5 |
| sampling_rate_hz | 200.0 | 200.0 | 0.0 | 0.0 | OK |
| StationVs30_m_s |  | 223 |  |  | MISSING_H5 |
| Repi_km_ | 62.128926932579866 | 63.0025540336394 | -0.8736271010595331 | 0.0138665346898964 | DIFFERENT |
| Rhyp_km_ | 69.03632059860844 | 67.0353027498321 | 2.0010178487763426 | 0.02985020976550083 | DIFFERENT |
| Rjb_km_ |  | 8.76395146870217 |  |  | MISSING_H5 |
| Rrup_km_ |  | 34.2767078660219 |  |  | MISSING_H5 |
| f_lc_N | 0.02 | 0.02 | 0.0 | 0.0 | OK |
| f_hc_N | 30.0 | 30.0 | 0.0 | 0.0 | OK |
| PGA_g_N |  | 0.403855670472378 |  |  | NOT_COMPARABLE |
| PGV_cms_N |  | 67.4852115176338 |  |  | NOT_COMPARABLE |
| f_lc_E | 0.02 | 0.02 | 0.0 | 0.0 | OK |
| f_hc_E | 30.0 | 30.0 | 0.0 | 0.0 | OK |
| PGA_g_E |  | 0.285886375144516 |  |  | NOT_COMPARABLE |
| PGV_cms_E |  | 50.5096844009953 |  |  | NOT_COMPARABLE |
| f_lc_Z | 0.02 | 0.02 | 0.0 | 0.0 | OK |
| f_hc_Z | 30.0 | 30.0 | 0.0 | 0.0 | OK |
| PGA_g_Z |  | 0.400491911627503 |  |  | NOT_COMPARABLE |
| PGV_cms_Z |  | 48.2091456835801 |  |  | NOT_COMPARABLE |

## Warnings

- Signal has fewer than 2 samples: processed N_vel
- Signal has fewer than 2 samples: processed E_vel
- Signal has fewer than 2 samples: processed Z_vel
- Signal has fewer than 2 samples: processed N_dis
- Signal has fewer than 2 samples: processed E_dis
- Signal has fewer than 2 samples: processed Z_dis

## Figuras generadas

- `fig_acc_raw_vs_processed.png`
- `fig_acc_raw_vs_processed.pdf`
- `fig_processed_vel_dis.png`
- `fig_processed_vel_dis.pdf`
- `fig_windows_over_acceleration.png`
- `fig_windows_over_acceleration.pdf`
