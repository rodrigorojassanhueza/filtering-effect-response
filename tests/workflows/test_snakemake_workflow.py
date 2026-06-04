from __future__ import annotations

from pathlib import Path
import shutil
import subprocess

import pytest
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SNAKEFILE = PROJECT_ROOT / "workflow" / "Snakefile"
CONFIG = PROJECT_ROOT / "workflow" / "config.yaml"
ENVIRONMENT = PROJECT_ROOT / "environment.yml"
DEPENDENCIES = PROJECT_ROOT / "DEPENDENCIES.md"
WORKFLOW_README = PROJECT_ROOT / "workflow" / "README.md"


def test_snakemake_workflow_files_exist() -> None:
    assert SNAKEFILE.is_file()
    assert CONFIG.is_file()
    assert WORKFLOW_README.is_file()


def test_snakemake_dependency_is_versioned_in_project_environment() -> None:
    environment = yaml.safe_load(ENVIRONMENT.read_text(encoding="utf-8"))
    dependencies_text = DEPENDENCIES.read_text(encoding="utf-8")

    pip_dependencies = []
    for item in environment["dependencies"]:
        if isinstance(item, dict) and "pip" in item:
            pip_dependencies.extend(item["pip"])

    assert "snakemake==9.22.0" in pip_dependencies
    assert "snakemake==9.22.0" in dependencies_text


def test_snakemake_config_is_safe_by_default() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))

    assert config["allow_science"] is False
    assert config["safe_output_dir"] == "outputs/_dryrun/snakemake"
    assert config["paths"]["canonical_data_index"] == "data/index"
    assert config["paths"]["legacy_data_index"] == "data_index"
    assert config["paths"]["current_run_configs"] == "outputs/preparation/run_configs"
    assert config["dec009"]["h5_blocking_cases"].startswith("outputs/diagnostics/25_")
    assert config["dec009"]["review_exclusions"].startswith("outputs/validation/19_")


def test_snakefile_declares_required_targets() -> None:
    text = SNAKEFILE.read_text(encoding="utf-8")
    required_rules = [
        "all",
        "smoke",
        "tests",
        "dryrun",
        "smoke_imports",
        "tests_unit",
        "validate_paths",
        "dec009_regression",
        "docs_check",
        "dryrun_pipeline",
        "docs_catalog",
        "inventory",
        "selection",
        "process_bastias",
        "validation",
        "diagnostics",
        "hito3e1",
        "r_mu_pilot_N",
    ]

    for rule_name in required_rules:
        assert f"rule {rule_name}:" in text


def test_real_targets_are_gated_by_science_opt_in() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    text = SNAKEFILE.read_text(encoding="utf-8")

    for target in config["real_commands"]:
        assert f'require_science_enabled("{target}")' in text
    assert "ALLOW_SCIENCE = _parse_allow_science(config.get(\"allow_science\", False))" in text
    assert "bool(config.get(\"allow_science\"" not in text


def test_real_commands_use_configured_python_placeholder() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    raw_config = CONFIG.read_text(encoding="utf-8")
    text = SNAKEFILE.read_text(encoding="utf-8")

    assert "python" in config
    assert "def configured_command" in text
    assert 'str(part) == "{python}"' in text
    assert "run_command(configured_command(command)" in text
    assert "- [python," not in raw_config
    assert '- ["python",' not in raw_config
    assert "- ['python'," not in raw_config

    for target_name, commands in config["real_commands"].items():
        assert commands, target_name
        for command in commands:
            assert command[0] == "{python}", (target_name, command)
            assert command[0] != "python", (target_name, command)


def test_safe_default_targets_do_not_depend_on_real_targets() -> None:
    text = SNAKEFILE.read_text(encoding="utf-8")

    assert 'rule all:\n    input:\n        marker("dryrun_pipeline")' in text
    all_block = text.split("rule all:", 1)[1].split("\n\n\nrule ", 1)[0]
    dryrun_pipeline_block = text.split("rule dryrun_pipeline:", 1)[1].split("\n\n\nrule ", 1)[0]

    assert "real_targets" not in all_block
    assert "real_targets" not in dryrun_pipeline_block


def test_allow_science_parser_rejects_truthy_string_cast_pattern() -> None:
    text = SNAKEFILE.read_text(encoding="utf-8")

    assert "def _parse_allow_science" in text
    assert 'normalized == "true"' in text
    assert '{"false", "0", "no", "off", ""}' in text


def test_rules_with_run_blocks_define_logs() -> None:
    text = SNAKEFILE.read_text(encoding="utf-8")
    run_block_rules = [
        "smoke_imports",
        "tests_unit",
        "validate_paths",
        "dec009_regression",
        "docs_check",
        "dryrun_pipeline",
        "docs_catalog",
        "inventory",
        "selection",
        "process_bastias",
        "validation",
        "diagnostics",
        "hito3e1",
        "r_mu_pilot_N",
    ]

    for rule_name in run_block_rules:
        block = text.split(f"rule {rule_name}:", 1)[1].split("\n\n\nrule ", 1)[0]
        assert "\n    log:\n" in block


def test_documented_workflow_targets_match_config_and_snakefile() -> None:
    config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    snakefile_text = SNAKEFILE.read_text(encoding="utf-8")
    docs_text = WORKFLOW_README.read_text(encoding="utf-8")

    for target in config["real_target_notes"]:
        assert target in config["real_commands"]
        assert f"rule {target}:" in snakefile_text
        assert f"- `{target}`" in docs_text

    for command in [
        "snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml --dry-run all",
        "snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml smoke",
        "snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml tests",
        "snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml dryrun",
        "snakemake --snakefile workflow/Snakefile --configfile workflow/config.yaml --dry-run hito3e1 --config allow_science=true",
    ]:
        assert command in docs_text


def test_snakemake_safe_dry_run_if_available() -> None:
    snakemake = shutil.which("snakemake")
    if snakemake is None:
        pytest.skip(
            "Snakemake is not installed in the active environment. "
            "Install the declared workflow dependency with `conda env update -f environment.yml` "
            "to make snakemake==9.22.0 available."
        )

    completed = subprocess.run(
        [
            snakemake,
            "--snakefile",
            "workflow/Snakefile",
            "--configfile",
            "workflow/config.yaml",
            "--dry-run",
            "--cores",
            "1",
            "all",
        ],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
