from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest


def test_sync_flatfile_requires_explicit_source_mutation_flag() -> None:
    module = _load_sync_script()

    with pytest.raises(SystemExit, match="allow-source-mutation"):
        module.validate_apply_safety(apply=True, allow_source_mutation=False)


def test_sync_flatfile_dry_run_does_not_require_source_mutation_flag() -> None:
    module = _load_sync_script()

    module.validate_apply_safety(apply=False, allow_source_mutation=False)


def _load_sync_script():
    path = Path("scripts/preparation/54_sync_flatfile_records_from_renamefiles.py").resolve()
    spec = importlib.util.spec_from_file_location("sync_flatfile_records_from_renamefiles_test", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
