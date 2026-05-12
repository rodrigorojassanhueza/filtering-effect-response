# Procesamiento Bastias/BM16 de un H5 individual

- `RecordID`: `chRID000250`
- `H5`: `F:\GM_DB_CL_2024\Project--an-extended-and-updated-strong-ground-motion-database-for-the-chilean-subduction-earthquakes--V2\data\Records\20100311145529_QF01.h5`
- `run_datetime`: `2026-05-12T11:48:59.328070-04:00`
- `EventID`: `20100311145529`
- `StationID`: `QF01`
- `Mw`: `7.0`

> Este hito usa ventanas H5 ya existentes y no implementa pickers P/S.

## Ventanas usadas

| component | window | start | end | duration |
| --- | --- | --- | --- | --- |
| N | noise | 39.43000091552736 | 94.77 | 55.33999908447264 |
| N | p_wave | 94.77 | 127.79000091552734 | 33.02000091552735 |
| N | s_wave | 127.79000091552734 | 183.13 | 55.33999908447265 |
| N | coda | 238.46999908447265 | 293.8099981689453 | 55.33999908447265 |
| E | noise | 39.43000091552736 | 94.77 | 55.33999908447264 |
| E | p_wave | 94.77 | 127.79000091552734 | 33.02000091552735 |
| E | s_wave | 127.79000091552734 | 183.13 | 55.33999908447265 |
| E | coda | 238.46999908447265 | 293.8099981689453 | 55.33999908447265 |
| Z | noise | 39.43000091552736 | 94.77 | 55.33999908447264 |
| Z | p_wave | 94.77 | 127.79000091552734 | 33.02000091552735 |
| Z | s_wave | 127.79000091552734 | 183.13 | 55.33999908447265 |
| Z | coda | 238.46999908447265 | 293.8099981689453 | 55.33999908447265 |

## Resumen por componente

| component | status | n_samples | dt | mean_removed | flc_selected | fhc_used | fhc_source | n_warnings | warnings |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | OK | 35984 | 0.009999999999990905 | 0.0007003632975694755 | 0.16263100831239943 | 47.5 | h5_metadata | 0 |  |
| E | OK | 35984 | 0.009999999999990905 | -6.133572652234326e-05 | 0.0361402240694221 | 47.5 | h5_metadata | 0 |  |
| Z | OK | 35984 | 0.009999999999990905 | 0.0018640636797818474 | 0.054210336104133144 | 47.5 | h5_metadata | 0 |  |

## Filtros H5 vs recalculados

| component | status | flc_recomputed | fhc_used | fhc_source | h5_f_lc | h5_f_hc |
| --- | --- | --- | --- | --- | --- | --- |
| N | OK | 0.16263100831239943 | 47.5 | h5_metadata | 0.3173828125 | 47.5 |
| E | OK | 0.0361402240694221 | 47.5 | h5_metadata | 0.3173828125 | 47.5 |
| Z | OK | 0.054210336104133144 | 47.5 | h5_metadata | 0.3173828125 | 47.5 |

## Comparacion contra H5 procesado

| component | signal_type | status | n_common_samples | rmse | mae | max_abs_error | peak_rep | peak_ref | relative_peak_error | correlation | time_start_difference | time_end_difference | dt_difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| N | acc | OK | 25604 | 0.006836749366469593 | 0.0038261236785475054 | 0.06695603568179699 | 0.06722389566579699 | 0.066034339552 | 0.01801420475872641 | 0.010107450996271252 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| N | vel | OK | 25604 | 0.002544703596628201 | 0.002070718242408651 | 0.008020583714566548 | 0.0027754400942998567 | 0.007852265046 | -0.646542739191708 | -0.0038211147876571153 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| N | dis | OK | 25604 | 0.0176530795208313 | 0.014758857424124496 | 0.03267158809779433 | 0.00410885627153176 | 0.033120320362 | -0.8759415299543424 | 0.00019550349273336727 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| E | acc | OK | 25604 | 0.013892841315010304 | 0.007210289291181445 | 0.12053078340805295 | 0.10379859197705295 | 0.10622574627 | -0.022849020865222454 | 0.00029706003161975 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| E | vel | OK | 25604 | 0.0011453680362473733 | 0.0006373132358394397 | 0.008958750727149382 | 0.008635383304482538 | 0.006851140009 | 0.2604301317939302 | 0.0036897352581300525 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| E | dis | OK | 25604 | 0.002784767906012146 | 0.002296534028363494 | 0.008200708781798722 | 0.008210637517849471 | 0.001375254324 | 4.97026846203137 | 0.0011274605165281675 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| Z | acc | OK | 25604 | 0.007975374644127646 | 0.004314511403507111 | 0.05747567764589679 | 0.056020795012227856 | 0.05719790927 | -0.020579672802647945 | -0.00152589002666247 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| Z | vel | OK | 25604 | 0.0013149653959889788 | 0.0008520790453852949 | 0.008253318783512495 | 0.0076086381061874885 | 0.005231953263 | 0.45426339336691585 | -0.0009870089629723054 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |
| Z | dis | OK | 25604 | 0.0070468981556635665 | 0.0057979646556391385 | 0.014186946308925384 | 0.014117921748790027 | 0.0012830884 | 10.003078002100265 | 0.02636802893500359 | 0.0 | 103.80000000000001 | -7.105427357601002e-15 |

## Warnings

- Sin warnings.

## Figuras generadas

- `fig_snr_by_component.png`
- `fig_snr_by_component.pdf`
- `fig_filter_windows_by_component.png`
- `fig_filter_windows_by_component.pdf`
- `fig_acc_rep_vs_h5_processed.png`
- `fig_acc_rep_vs_h5_processed.pdf`
- `fig_vel_dis_rep_vs_h5_processed.png`
- `fig_vel_dis_rep_vs_h5_processed.pdf`
- `fig_baseline_polynomial_correction.png`
- `fig_baseline_polynomial_correction.pdf`
- `fig_processing_windows.png`
- `fig_processing_windows.pdf`

## Notas sobre diferencias esperables

- No se espera coincidencia perfecta en este hito.
- Posibles causas: taper no implementado, padding distinto, definicion exacta de FAS, normalizacion de Fourier, high-cut distinto, correccion de linea base distinta, ventanas no equivalentes o convencion de filtro en frecuencia diferente.
- No se ajustaron parametros manualmente para forzar coincidencia.
