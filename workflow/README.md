# Snakemake Workflow

This directory contains an incremental Snakemake orchestration layer for the existing Python scripts. It is intentionally conservative: the default target runs only safe smoke checks and validation markers under `outputs/_dryrun/snakemake/`.

## Files

- `workflow/Snakefile`: declarative workflow rules.
- `workflow/config.yaml`: workflow configuration, canonical paths, DEC-009 restriction files, safe pytest targets, and real-script wrappers.

## Safe Targets

These targets do not process real H5 records or regenerate scientific outputs by default:

```powershell
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml --dry-run all
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml smoke
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml tests
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml dryrun
```

Safe target outputs are marker files under `outputs/_dryrun/snakemake/`.

## Scientific Targets

The following targets wrap existing scripts and require the real dataset or previously generated scientific outputs:

- `inventory`
- `selection`
- `process_bastias`
- `validation`
- `diagnostics`
- `hito3e1`
- `r_mu_pilot_N`

They are not included in `rule all`. To execute one intentionally, review `workflow/config.yaml` and pass `--config allow_science=true`:

```powershell
snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml --dry-run hito3e1 --config allow_science=true
```

Do not run scientific targets casually. They can write reproducible outputs and require the DEC-009 restriction files to remain available at the category-scoped paths recorded in `workflow/config.yaml`.

## Dependency

Snakemake is declared in `environment.yml` as `snakemake==9.22.0`. For a fresh environment, run `conda env create -f environment.yml`. For an existing environment, run `conda env update -f environment.yml`, activate `filtering_effect`, and confirm with `snakemake --version`.

If Snakemake is not installed in the active environment, pytest still validates the static workflow contract, but live Snakemake dry-runs are skipped until the declared dependency is available.
