# Runtime Dependencies

This file records the runtime and library requirements needed to run the full tracked Python project.

## Language Runtimes

- Python: 3.13.9 is the validated project runtime.
- Python version range: >=3.13,<3.14, as declared in `pyproject.toml`.
- MATLAB: not required to execute the tracked Python pipeline. MATLAB compatibility appears only as a methodological comparison mode in the Python configuration. If the original external MATLAB/BM16 workflow must be reproduced outside this repository, use a locally validated MATLAB installation and document the exact MATLAB release and toolboxes used for that external reproduction.

## Python Libraries

Runtime libraries:

- numpy
- scipy
- pandas
- matplotlib
- h5py
- pyyaml
- tqdm
- openpyxl

Development and validation libraries:

- pytest
- pytest-cov
- ipykernel
- jupyter

Optional workflow orchestration:

- snakemake==9.22.0

Snakemake is declared in `environment.yml` as an exact pip dependency inside the Conda environment. It is not required for package imports, but it is required to execute or dry-run the optional `workflow/Snakefile` orchestration layer.

## Environment Files

- `environment.yml` defines the Conda environment used by this project.
- `pyproject.toml` defines the installable Python package and runtime dependency set.

## Recommended Setup

```powershell
conda env create -f environment.yml
conda activate filtering_effect
pip install -e .
python --version
python -m pytest tests/
```

For an existing environment, update the declared workflow dependency with:

```powershell
conda env update -f environment.yml
conda activate filtering_effect
snakemake --version
```
