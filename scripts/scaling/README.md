# Scaling

Scripts that take the Damiani/R_mu line from small pilots to multiple records or components.

- `49_run_damiani_pilot_10_20_records_normalized_visuals.py`: 10-20 record Damiani scaling.
- `51_run_r_mu_sensitivity_pilot.py`: bounded real-selection `R_mu` pilot for component `E`.
- `53_run_r_mu_sensitivity_pilot_N.py`: controlled extension to component `N`.

Shared selection, H5-loading, and high-pass degradation dependencies live in `src/filtering_effect/damiani_sensitivity/pilot_common.py`.
