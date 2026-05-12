# Diagnostico causal de diferencias en f_lc

- `run_datetime`: `2026-05-12T14:58:25.720018-04:00`
- Registros analizados: `10`
- Componentes validas: `24`

## Objetivo

Identificar que operaciones metodologicas explican mejor las diferencias entre `f_lc` reconstruido y `f_lc` H5/flatfile, y cuantificar si esas diferencias tienen impacto relevante en periodo usable, ganancia de filtro y senales procesadas.

## Registros analizados

| RecordID | EventID | StationID | Mw | TectonicType | LowFrec_Filter_Hz_ |
| --- | --- | --- | --- | --- | --- |
| chRID000253 | 20100311145529 | QF06 | 7 | ShallowCrust | ['0.020'; '0.020'; '0.020'] |
| chRID000250 | 20100311145529 | QF01 | 7 | ShallowCrust | ['0.317'; '0.317'; '0.317'] |
| chRID000251 | 20100311145529 | QF19 | 7 | ShallowCrust | ['0.020'; '0.020'; '0.020'] |
| chRID000252 | 20100311145529 | QF04 | 7 | ShallowCrust | ['0.020'; '0.020'; '0.020'] |
| chRID000196 | 20100227063515 | COPI01R | 8.8 | Interface | ['0.020'; '0.202'; '0.020'] |
| chRID000098 | 20050613224440 | TARA08R | 7.78 | Inslab | ['0.226'; '0.359'; '0.100'] |
| chRID000225 | 20100227063515 | MAUL01R | 8.8 | Interface | ['0.020'; '0.096'; '0.020'] |
| chRID000223 | 20100227063515 | MAUL02R | 8.8 | Interface | ['0.025'; '0.020'; '0.020'] |
| chRID000208 | 20100227063515 | VALP02R | 8.8 | Interface | ['0.152'; '0.100'; '0.100'] |
| chRID000198 | 20100227063515 | LAGO01R | 8.8 | Interface | ['0.064'; '0.020'; '0.020'] |

## SNR en f_lc H5

- Componentes donde `f_lc_H5` cumple SNR >= 3 reconstruido: `15/24`.
- Componentes donde H5 esta en o despues del primer cruce: `14/24`.

| RecordID | component | flc_h5 | snr_interpolated_at_h5 | h5_flc_satisfies_snr_threshold | first_crossing | first_persistent_crossing | is_h5_at_or_after_first_crossing |
| --- | --- | --- | --- | --- | --- | --- | --- |
| chRID000253 | N | 0.02 | 0.341764 | False | 0.0437063 | 0.0437063 | False |
| chRID000253 | E | 0.02 | 0.657157 | False | 0.0728438 | 0.0728438 | False |
| chRID000253 | Z | 0.02 | 6.81271 | True | 0.0145688 | 0.0145688 | True |
| chRID000250 | N | 0.317383 | 2.57636 | False | 0.0180701 | 0.325262 | True |
| chRID000250 | E | 0.317383 | 91.0313 | True | 0.0180701 | 0.0180701 | True |
| chRID000250 | Z | 0.317383 | 6.31478 | True | 0.0542103 | 0.0542103 | True |
| chRID000251 | N | 0.02 | 6.89625 | True | 0.0176866 | 0.0176866 | True |
| chRID000251 | E | 0.02 | 3.34955 | True | 0.0353732 | 0.0353732 | False |
| chRID000251 | Z | 0.02 | 4.04696 | True | 0.0353732 | 0.0353732 | False |
| chRID000252 | N | 0.02 | 18.615 | True | 0.0141403 | 0.0141403 | True |
| chRID000252 | E | 0.02 | 3.1144 | True | 0.0282805 | 0.0282805 | False |
| chRID000252 | Z | 0.02 | 10.7858 | True | 0.0141403 | 0.0141403 | True |
| chRID000196 | N | 0.02 |  |  |  |  |  |
| chRID000196 | E | 0.201755 |  |  |  |  |  |
| chRID000196 | Z | 0.02 |  |  |  |  |  |
| chRID000098 | N | 0.225818 | 2.3917 | False | 0.0680619 | 0.0680619 | True |
| chRID000098 | E | 0.358649 | 3.59709 | True | 0.136124 | 0.34031 | True |
| chRID000098 | Z | 0.1 | 0.844401 | False | 0.578526 | 0.578526 | False |
| chRID000225 | N | 0.02 |  |  |  |  |  |
| chRID000225 | E | 0.0960895 |  |  |  |  |  |
| chRID000225 | Z | 0.02 |  |  |  |  |  |
| chRID000223 | N | 0.0246625 | 1.4074 | False | 0.0972369 | 0.0972369 | False |
| chRID000223 | E | 0.02 | 6.40767 | True | 0.0162061 | 0.0162061 | True |
| chRID000223 | Z | 0.02 | 5.03338 | True | 0.0162061 | 0.0162061 | True |
| chRID000208 | N | 0.151543 | 6.30919 | True | 0.029985 | 0.029985 | True |
| chRID000208 | E | 0.1 | 6.9106 | True | 0.05997 | 0.05997 | True |
| chRID000208 | Z | 0.1 | 11.2878 | True | 0.029985 | 0.029985 | True |
| chRID000198 | N | 0.0642433 | 2.15052 | False | 0.15715 | 0.15715 | False |
| chRID000198 | E | 0.02 |  | False | 0.0523834 | 0.0523834 | False |
| chRID000198 | Z | 0.02 |  | False | 0.0523834 | 0.0523834 | False |

## Umbral implicito

| interpretation | size |
| --- | --- |
| conservative | 13 |
| incompatible_with_reconstructed_snr | 8 |
| near_nominal | 3 |

## Ablation study

| factor_changed | n_variants | mean_error_log_abs | mean_improvement_fraction | near_match_count | best_case_count |
| --- | --- | --- | --- | --- | --- |
| nfft_mode | 48 | 0.79853 | 0.160976 | 0 | 11 |
| matlab_compatibility | 24 | 0.78896 | 0.1423 | 1 | 0 |
| crossing_rule | 24 | 0.861079 | 0.0795477 | 1 | 2 |
| snr_construction | 24 | 0.909107 | 0.030892 | 0 | 0 |
| baseline | 24 | 0.926095 | 0 | 0 | 7 |
| endpoint_policy | 24 | 0.926199 | -0.000176416 | 0 | 1 |
| konno_b | 96 | 0.93421 | -0.0119679 | 0 | 1 |
| taper | 24 | 0.864404 | -0.0146274 | 1 | 2 |
| fas_normalization | 48 | 1.05649 | -0.264699 | 0 | 0 |

## Variante MATLAB compatibility

- Casos near-match con MATLAB compatibility: `1/24`.

| RecordID | component | selected_flc | flc_h5 | error_log_abs | is_exact_or_near_match | status |
| --- | --- | --- | --- | --- | --- | --- |
| chRID000253 | N | 0.0488281 | 0.02 | 0.892574 | False | OK |
| chRID000253 | E | 0.0488281 | 0.02 | 0.892574 | False | OK |
| chRID000253 | Z | 0.0366211 | 0.02 | 0.604892 | False | OK |
| chRID000250 | N | 0.341797 | 0.317383 | 0.074108 | False | OK |
| chRID000250 | E | 0.0244141 | 0.317383 | 2.56495 | False | OK |
| chRID000250 | Z | 0.32959 | 0.317383 | 0.0377403 | True | OK |
| chRID000251 | N | 0.0244141 | 0.02 | 0.199427 | False | OK |
| chRID000251 | E | 0.0244141 | 0.02 | 0.199427 | False | OK |
| chRID000251 | Z | 0.0244141 | 0.02 | 0.199427 | False | OK |
| chRID000252 | N | 0.0244141 | 0.02 | 0.199427 | False | OK |
| chRID000252 | E | 0.0366211 | 0.02 | 0.604892 | False | OK |
| chRID000252 | Z | 0.0244141 | 0.02 | 0.199427 | False | OK |
| chRID000098 | N | 0.12207 | 0.225818 | 0.615131 | False | OK |
| chRID000098 | E | 0.146484 | 0.358649 | 0.895425 | False | OK |
| chRID000098 | Z | 0.561523 | 0.1 | 1.72548 | False | OK |
| chRID000223 | N | 0.0976563 | 0.0246625 | 1.37617 | False | OK |
| chRID000223 | E | 0.0366211 | 0.02 | 0.604892 | False | OK |
| chRID000223 | Z | 0.0244141 | 0.02 | 0.199427 | False | OK |
| chRID000208 | N | 0.0244141 | 0.151543 | 1.82571 | False | OK |
| chRID000208 | E | 0.0488281 | 0.1 | 0.716864 | False | OK |
| chRID000208 | Z | 0.0244141 | 0.1 | 1.41001 | False | OK |
| chRID000198 | N | 0.195313 | 0.0642433 | 1.11192 | False | OK |
| chRID000198 | E | 0.0488281 | 0.02 | 0.892574 | False | OK |
| chRID000198 | Z | 0.0488281 | 0.02 | 0.892574 | False | OK |

## Impacto en Tusable

- Mediana de |delta relativo Tusable|: `0.6182`.

## Impacto en ganancia del filtro

- Mediana de max |delta ganancia|: `0.7193`.

## Impacto en senales procesadas

- Mediana RMSE entre senales generadas con f_lc H5 y variantes: `0.009656`.
- Mediana de |error relativo de peak|: `0.01074`.

## Clasificacion causal

| classification | size |
| --- | --- |
| EXPLAINED_BY_NFFT_OR_GRID | 6 |
| EXPLAINED_BY_PERSISTENT_CROSSING | 1 |
| H5_DOES_NOT_SATISFY_RECONSTRUCTED_SNR | 8 |
| H5_MORE_CONSERVATIVE_THAN_FIRST_CROSSING | 6 |
| INVALID_WINDOWS_OR_PARTIAL | 6 |
| NEAR_MATCH_SMALL_DIFFERENCE | 2 |
| NOT_EXPLAINED_BY_TESTED_FACTORS | 1 |

## Conclusion

- `f_lc_H5` no satisface SNR >= 3 de forma mayoritaria con la reconstruccion actual.
- El factor con mayor mejora media en el ablation fue `nfft_mode`.
- La variante MATLAB compatibility no explica la mayoria de discrepancias evaluadas.
- La diferencia mediana en `Tusable` es relevante y debe considerarse antes de escalar.
- La diferencia de ganancia del filtro puede ser relevante en banda baja.
- Las diferencias medianas en peaks de senal son pequenas para las variantes evaluadas.
- La clase causal mas frecuente fue `H5_DOES_NOT_SATISFY_RECONSTRUCTED_SNR`.
- No se recomienda modificar automaticamente el pipeline principal; el siguiente paso razonable es decidir si se agrega un modo configurable alternativo.

## Figuras generadas

- `figures\fig_snr_at_h5_flc_by_component.png`
- `figures\fig_snr_at_h5_flc_by_component.pdf`
- `figures\fig_implied_threshold_distribution.png`
- `figures\fig_implied_threshold_distribution.pdf`
- `figures\fig_ablation_improvement_by_factor.png`
- `figures\fig_ablation_improvement_by_factor.pdf`
- `figures\fig_best_variant_matches.png`
- `figures\fig_best_variant_matches.pdf`
- `figures\fig_usable_period_impact.png`
- `figures\fig_usable_period_impact.pdf`
- `figures\fig_filter_gain_impact_examples.png`
- `figures\fig_filter_gain_impact_examples.pdf`
- `figures\fig_signal_impact_examples.png`
- `figures\fig_signal_impact_examples.pdf`
