# Scripts

Operational implementstions are organized by use:

- `preparation/`: environment checks, inventories, indexes, initial selection, and basic H5 diagnostics.
- `processing/`: direct signal processing and integrated processing audits.
- `validation/`: milestone validations, controlled reruns, closures, and reproducible validation workflows.
- `diagnostics/`: diagnostics, audits, and issue classification on existing results.
- `figures/`: figure generation, casebooks, and presentation material.
- `pilots/`: small Damiani pilots for one or to few cases.
- `scaling/`: multi-record or multi-component Damiani/R_mu scaling.
- `workflows/`: orchestrators that chain multiple steps.
- `documentation/`: project documentation and state scripts.
- `historical/`: old exploratory or patch scripts outside the current operational flow.

The root `scripts/` directory must not contain `.py` files. Every new script must be placed directly under the subfolder that describes its use.
