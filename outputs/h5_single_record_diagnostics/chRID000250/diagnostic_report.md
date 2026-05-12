# Diagnostico de H5 individual

- `RecordID/H5`: `chRID000250`
- `h5_path`: `F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\20100311145529_QF01.h5`
- `run_datetime`: `2026-05-12T11:16:11.383355-04:00`

> En este hito no se reprocesan señales; solo se diagnostican datos existentes.

## Metadata resumida

| field | value |
| --- | --- |
| RecordID | 20100311145529_QF01 |
| EventID | 20100311145529 |
| StationID | QF01 |
| Mw |  |
| TectonicType |  |
| dt | 0.01 |
| df | 100.0 |
| h5_filename | 20100311145529_QF01.h5 |

## Senales disponibles

| component | signal_type | processing_state | group | dataset | n_samples | t_min | t_max | duration | dt_median | dt_std | min_value | max_value | mean_value | abs_max | unit_assumed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | acc | raw | Unprocessed_data | N_acc | 35984 | 0.0 | 359.83 | 359.83 | 0.009999999999990905 | 1.404096846035926e-14 | -0.04018399 | 0.06801642 | 0.0007003632975694755 | 0.06801642 | m/s^2 |
| E | acc | raw | Unprocessed_data | E_acc | 35984 | 0.0 | 359.83 | 359.83 | 0.009999999999990905 | 1.404096846035926e-14 | -0.1001751 | 0.1037111 | -6.133572652234326e-05 | 0.1037111 | m/s^2 |
| Z | acc | raw | Unprocessed_data | Z_acc | 35984 | 0.0 | 359.83 | 359.83 | 0.009999999999990905 | 1.404096846035926e-14 | -0.05193024 | 0.05477553 | 0.0018640636797818474 | 0.05477553 | m/s^2 |
| N | acc | processed | Processed_data | N_acc | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.040842714252 | 0.066034339552 | 1.223149890640889e-08 | 0.066034339552 | m/s^2 |
| E | acc | processed | Processed_data | E_acc | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.097641910276 | 0.10622574627 | 6.496289653667701e-12 | 0.10622574627 | m/s^2 |
| Z | acc | processed | Processed_data | Z_acc | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.05719790927 | 0.052076084648 | -1.7004514919884425e-10 | 0.05719790927 | m/s^2 |
| N | vel | processed | Processed_data | N_vel | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.007852265046 | 0.00539840163 | -2.8447256678746962e-09 | 0.007852265046 | m/s |
| E | vel | processed | Processed_data | E_vel | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.00622165329 | 0.006851140009 | 1.0576159976515714e-11 | 0.006851140009 | m/s |
| Z | vel | processed | Processed_data | Z_vel | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.004515597418 | 0.005231953263 | -4.003436962594438e-12 | 0.005231953263 | m/s |
| N | dis | processed | Processed_data | N_dis | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.02920803216 | 0.033120320362 | 0.0015911669215549135 | 0.033120320362 | m |
| E | dis | processed | Processed_data | E_dis | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.001375254324 | 0.000903530351 | -5.4462279057959746e-08 | 0.001375254324 | m |
| Z | dis | processed | Processed_data | Z_dis | 25604 | 0.0 | 256.03 | 256.03 | 0.00999999999999801 | 1.0049762684989046e-14 | -0.001182160216 | 0.0012830884 | 1.0998648947859712e-05 | 0.0012830884 | m |

## Filtros por componente

| component | f_lc | f_hc |
| --- | --- | --- |
| N | 0.3173828125 | 47.5 |
| E | 0.3173828125 | 47.5 |
| Z | 0.3173828125 | 47.5 |

## Ventanas

| window_field | time_s |
| --- | --- |
| NoiseStart | 39.43000091552736 |
| tP_rec | 94.77 |
| tS_rec | 127.79000091552734 |
| S_end | 183.13 |
| CodaStart | 238.46999908447265 |
| CodaEnd | 293.8099981689453 |

## Comparacion H5 vs master index

| status | count |
| --- | --- |
| DIFFERENT | 6 |
| OK | 6 |
| NOT_COMPARABLE | 6 |
| MISSING_H5 | 5 |

| field | value_h5 | value_master | difference | relative_difference | status |
| --- | --- | --- | --- | --- | --- |
| RecordID | 20100311145529_QF01 | chRID000250 |  |  | DIFFERENT |
| EventID | 20100311145529 | 20100311145529 |  |  | OK |
| StationID | QF01 | QF01 |  |  | OK |
| Mw |  | 7.0 |  |  | MISSING_H5 |
| TectonicType |  | ShallowCrust |  |  | MISSING_H5 |
| sampling_rate_hz | 100.0 | 100.0 | 0.0 | 0.0 | OK |
| StationVs30_m_s |  | 305 |  |  | MISSING_H5 |
| Repi_km_ | 208.9212057888278 | 215.749892477987 | -6.828686689159213 | 0.031650939014284535 | DIFFERENT |
| Rhyp_km_ | 210.3412233211972 | 216.961807939239 | -6.620584618041818 | 0.030514977179282806 | DIFFERENT |
| Rjb_km_ |  | 176.77 |  |  | MISSING_H5 |
| Rrup_km_ |  | 180.73 |  |  | MISSING_H5 |
| f_lc_N | 0.3173828125 | 0.317 | 0.000382812499999996 | 0.0012076104100946245 | DIFFERENT |
| f_hc_N | 47.5 | 47.5 | 0.0 | 0.0 | OK |
| PGA_g_N |  | 0.0067313292101936 |  |  | NOT_COMPARABLE |
| PGV_cms_N |  | 0.7852265046 |  |  | NOT_COMPARABLE |
| f_lc_E | 0.3173828125 | 0.317 | 0.000382812499999996 | 0.0012076104100946245 | DIFFERENT |
| f_hc_E | 47.5 | 47.5 | 0.0 | 0.0 | OK |
| PGA_g_E |  | 0.0108283125657492 |  |  | NOT_COMPARABLE |
| PGV_cms_E |  | 0.6851140009 |  |  | NOT_COMPARABLE |
| f_lc_Z | 0.3173828125 | 0.317 | 0.000382812499999996 | 0.0012076104100946245 | DIFFERENT |
| f_hc_Z | 47.5 | 47.5 | 0.0 | 0.0 | OK |
| PGA_g_Z |  | 0.0058305717910295 |  |  | NOT_COMPARABLE |
| PGV_cms_Z |  | 0.5231953263 |  |  | NOT_COMPARABLE |

## Warnings

- Sin warnings.

## Figuras generadas

- `fig_acc_raw_vs_processed.png`
- `fig_acc_raw_vs_processed.pdf`
- `fig_processed_vel_dis.png`
- `fig_processed_vel_dis.pdf`
- `fig_windows_over_acceleration.png`
- `fig_windows_over_acceleration.pdf`
