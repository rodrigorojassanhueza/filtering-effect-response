# Tests

The `pytest` suite uses the same operational taxonomy as `scripts/`:

- `preparation/`: inventories, H5, flatfiles, and parsers.
- `processing/`: signals, filters, intensities, spectra, and windows.
- `validation/`: comparisons, paths, DEC-009, and source-mutation guards.
- `diagnostics/`: FLC/FHC, trace scope, discrepancies, and audits.
- `figures/`: figure and caption generation.
- `pilots/`: small structural pilots.
- `scaling/`: Damiani/R_mu helpers and inverse metrics.
- `workflows/`: smoke/importability and structural consistency.
- `documentation/`: output documentation and project state.

The root `tests/` directory must not contain `.py` files.
