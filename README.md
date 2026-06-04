# filtering_effect_response

Scientific Python project for studying how filtering Chilean seismic records affects intensity measures, response spectra, and nonlinear structural response. The external Bastias 2026 dataset is treated as read-only.

## Project Language Policy

All project-controlled code, comments, docstrings, generated messages, generated reports, generated README files, configuration labels, and future tracked text must be written in English. Historical external dataset names and frozen historical output paths may keep their original names when renaming would break reproducibility.

See `DEPENDENCIES.md` for the validated Python runtime, Python libraries, and MATLAB compatibility note.

## Current State

- Validated runtime: Python 3.13.9.
- Package: `src/filtering_effect/`, installable in editable mode with `pip install -e .`.
- Main test command: `python -m pytest tests/`.
- Current documented milestone: Milestone 3F.5, `R_mu` pilot for component `N`.
- Active restriction: DEC-009 requires excluding restricted `RecordID` values before any top-PGA selection or Damiani/R_mu flow that depends on that selection.

## Structure

- `config/`: paths and methodological parameters.
- `src/filtering_effect/`: reusable Python package.
- `workflow/`: optional Snakemake orchestration layer with safe default targets.
- `scripts/`: batch runners grouped by operational use.
  - `scripts/preparation/`: environment checks, inventories, indexes, initial selection, and basic H5 inspection.
  - `scripts/processing/`: direct signal processing and integrated processing audits.
  - `scripts/validation/`: milestone validations, controlled reruns, closure scripts, and validation workflows.
  - `scripts/diagnostics/`: diagnostics, audits, discrepancy classification, and restriction checks.
  - `scripts/figures/`: casebooks, closure figures, and presentation assets.
  - `scripts/pilots/`: small one-record or few-record technical pilots.
  - `scripts/scaling/`: multi-record or multi-component Damiani/R_mu runs.
  - `scripts/workflows/`: reproducible orchestrators that chain multiple steps.
  - `scripts/documentation/`: project state and output documentation scripts.
  - `scripts/historical/`: retained exploratory or patch scripts that are not part of the active workflow.
- `data/index/`: canonical location for derived CSV indexes.
- `outputs/`: reproducible results, reports, figures, and metadata. Historical output folders are not renamed.
- `docs/`: technical and agent documentation.
- `tests/`: pytest suite organized with the same taxonomy as `scripts/`.

## Environment

```powershell
conda env create -f environment.yml
conda activate filtering_effect
pip install -e .
python --version
python -m pytest tests/
```

Declared dependencies in `pyproject.toml` and `environment.yml`: `numpy`, `scipy`, `pandas`, `matplotlib`, `h5py`, `pyyaml`, `tqdm`, `openpyxl`, `pytest`.

Workflow orchestration is declared in `environment.yml` as `snakemake==9.22.0`. Snakemake is not required for package imports, but it is required to execute or dry-run `workflow/Snakefile`. For an existing environment, run `conda env update -f environment.yml` and then check `snakemake --version`.

## Snakemake Workflow

The Snakemake entrypoint is `workflow/Snakefile` with configuration in `workflow/config.yaml`.

Safe dry-run and validation commands:

```powershell
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml --dry-run all
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml smoke
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml tests
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml dryrun
```

Safe targets write only marker files under `outputs/_dryrun/snakemake/`. The default `all` target does not process real H5 records and does not regenerate scientific outputs.

Scientific targets are declared but not part of `all`: `inventory`, `selection`, `process_bastias`, `validation`, `diagnostics`, `hito3e1`, and `r_mu_pilot_N`. They require explicit opt-in:

```powershell
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml --dry-run hito3e1 --config allow_science=true
```

Do not run scientific Snakemake targets without reviewing `workflow/config.yaml`, the output directories, and the DEC-009 restriction inputs.

## Canonical Paths

- Derived indexes: `data/index/`.
- Reproducible outputs: `outputs/NN_description/` when ordinal naming applies.
- Current run metadata: `outputs/run_configs/`.
- Main local configuration: `config/paths.yaml`.
- External source dataset: `source_dataset_root` in `config/paths.yaml`; it must not be modified.

The old `data_index/` directory is retained only as a historical compatibility reference. New scripts, tests, and operational documentation must use `data/index/`.

## Active Scripts

Current or still-relevant runners for reproducibility:

- `scripts/preparation/00_*.py` to `06_*.py`: environment, inventory, indexes, and H5 availability.
- `scripts/processing/07_*.py` and `11_*.py`: direct processing and integrated processing audit.
- `scripts/validation/18_*.py`, `21_*.py` to `37_*.py`: Milestone 3A-3E validation, closure, and controlled reruns.
- `scripts/diagnostics/08_*.py` to `42_*.py`: FLC/FHC, trace scope, discrepancy, H5, and restriction diagnostics.
- `scripts/figures/11_*.py`, `13_*.py`, `17_*.py`, `23_*.py`, `39_*.py`, `40_*.py`, `41_*.py`, `44_*.py`, `50_*.py`: figures, casebooks, and presentation material.
- `scripts/workflows/43_run_milestone_3e1_restricted_top_pga_workflow.py`: operational DEC-009 restricted top-PGA workflow.
- `scripts/pilots/45_run_damiani_pilot_1_record.py` to `scripts/pilots/48_run_damiani_pilot_1c_solver_closure.py`: small Damiani pilots and EH solver closure.
- `scripts/scaling/49_run_damiani_pilot_10_20_records_normalized_visuals.py`, `scripts/scaling/51_run_r_mu_sensitivity_pilot.py`, and `scripts/scaling/53_run_r_mu_sensitivity_pilot_N.py`: Damiani/R_mu scaling.
- `scripts/diagnostics/52_diagnose_r_mu_sensitivity_pilot.py`: `R_mu` pilot diagnostics.
- `scripts/documentation/24_document_project_outputs.py`: output documentation generation.

## Historical Scripts

- The root `scripts/` directory must not contain unassigned Python files.
- `scripts/historical/19_*` and `scripts/historical/20_*` are exploratory historical scripts. They must not be used as the Milestone 3 architecture or modified without an explicit task.
- `scripts/historical/patch_imports.py` is a historical patch script; it is not an operational workflow.

## Main Flows

1. Inventory and selection: flatfiles/H5 -> `data/index/`.
2. Processing: H5 windows, FAS/SNR, filters, baseline correction, and integration.
3. Validation: comparison against H5 `Processed_data` and flatfiles.
4. Diagnostics: FLC/FHC, trace scope, discrepancies, and restricted top-PGA selection.
5. Damiani/R_mu: consumption of validated signals/outputs, EH solver, and inverse `R_mu` metrics.

## Outputs

- Current operational authority: tracked code, configuration, README files, and `DEPENDENCIES.md`.
- Public documentation under `docs/outputs/` includes historical material and may require controlled regeneration before it is used as the only source of truth.
- Historical outputs marked as do-not-touch must not be deleted, moved, or overwritten.

## Do Not Change Yet

Without a new methodological decision, do not change:

- IMK.
- `R_max` extension.
- `R` grid densification.
- New filtering cutoffs.
- Horizontal GM before closing the E/N comparison.
- External H5/CSV/XLSX source data.

## Validation

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
python -m pytest tests/ -p no:cacheprovider
```

Recommended smoke checks before changing runners:

```powershell
python --version
python -m pytest tests/workflows/test_script_import_smoke.py tests/validation/test_restrictions_dec009.py tests/validation/test_paths.py
```
