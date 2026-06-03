from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest


ORGANIZED_SCRIPT_DIRS = [
    Path("scripts/preparation"),
    Path("scripts/processing"),
    Path("scripts/validation"),
    Path("scripts/diagnostics"),
    Path("scripts/figures"),
    Path("scripts/pilots"),
    Path("scripts/scaling"),
    Path("scripts/workflows"),
    Path("scripts/documentation"),
]


def _script_import_smoke_paths() -> list[Path]:
    return sorted(
        path
        for directory in ORGANIZED_SCRIPT_DIRS
        for path in directory.glob("*.py")
    )


SCRIPT_IMPORT_SMOKE = _script_import_smoke_paths()


@pytest.mark.parametrize("script_path", SCRIPT_IMPORT_SMOKE, ids=lambda path: path.as_posix())
def test_script_import_smoke(script_path: Path) -> None:
    path = script_path.resolve()
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(f"smoke_{path.stem}", path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(path.parent))
        sys.modules.pop(f"smoke_{path.stem}", None)


def test_root_scripts_directory_has_no_unassigned_python_files() -> None:
    assert list(Path("scripts").glob("*.py")) == []


def test_root_tests_directory_has_no_unassigned_python_files() -> None:
    assert list(Path("tests").glob("*.py")) == []


def test_canonical_script_exports_private_dependencies() -> None:
    module = _import_script(Path("scripts/scaling/51_run_r_mu_sensitivity_pilot.py"))

    assert hasattr(module, "_compute_response_table")
    assert hasattr(module, "_compute_inverse_tables")
    assert hasattr(module, "validate_R_grid")


def _import_script(script_path: Path):
    path = script_path.resolve()
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(f"smoke_{path.stem}", path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(path.parent))
        sys.modules.pop(f"smoke_{path.stem}", None)
