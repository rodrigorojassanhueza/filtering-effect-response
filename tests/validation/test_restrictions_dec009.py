from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from filtering_effect.core.database.restrictions import (
    assert_no_restricted_record_ids,
    load_restricted_record_ids,
)


def test_load_restricted_record_ids_requires_existing_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing.csv"

    with pytest.raises(FileNotFoundError):
        load_restricted_record_ids([missing])


def test_assert_no_restricted_record_ids_rejects_blocked_selection() -> None:
    selection = pd.DataFrame({"RecordID": ["ok", "blocked"]})

    with pytest.raises(ValueError, match="blocked"):
        assert_no_restricted_record_ids(selection, {"blocked"}, context="synthetic selection")


def test_reuse_selection_validates_dec009_restrictions(tmp_path: Path) -> None:
    module = _load_script37()
    selection_path = tmp_path / "selected.csv"
    restriction_path = tmp_path / "restricted.csv"
    selection_path.write_text("RecordID\nblocked\n", encoding="utf-8")
    restriction_path.write_text("RecordID,component,que_falta_o_failure\nblocked,N,synthetic\n", encoding="utf-8")
    args = SimpleNamespace(
        reuse_selection=True,
        restriction_list=restriction_path,
        additional_restriction_list=[],
        allow_missing_restrictions=False,
        selection_size=100,
    )

    with pytest.raises(ValueError, match="blocked"):
        module._load_or_build_selection(args, pd.DataFrame(), tmp_path, selection_path)


def test_top_pga_selection_excludes_restricted_before_ranking(tmp_path: Path) -> None:
    module = _load_script37()
    h5_a = tmp_path / "a.h5"
    h5_b = tmp_path / "b.h5"
    h5_a.touch()
    h5_b.touch()
    master = pd.DataFrame(
        [
            {
                "RecordID": "blocked",
                "EventID": "202001010000",
                "StationID": "STA1",
                "h5_path": str(h5_a),
                "Mw": 8.0,
                "TectonicType": "Interface",
                "PGA_g_N": 2.0,
                "PGA_g_E": 1.0,
                "PGA_g_Z": 0.5,
            },
            {
                "RecordID": "allowed",
                "EventID": "202001020000",
                "StationID": "STA2",
                "h5_path": str(h5_b),
                "Mw": 7.5,
                "TectonicType": "Inslab",
                "PGA_g_N": 0.8,
                "PGA_g_E": 0.7,
                "PGA_g_Z": 0.6,
            },
        ]
    )
    restrictions = pd.DataFrame(
        {
            "RecordID": ["blocked"],
            "component": ["N"],
            "que_falta_o_failure": ["synthetic restriction"],
            "restriction_file": ["synthetic.csv"],
        }
    )

    selected, excluded = module._build_top_pga_selection(
        master,
        restrictions,
        selection_size=1,
        restriction_paths=[Path("synthetic.csv")],
    )

    assert selected["RecordID"].tolist() == ["allowed"]
    assert excluded["RecordID"].tolist() == ["blocked"]


def test_project_advance_selection_requires_dec009_lists(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_script50()

    monkeypatch.setattr(module, "_dec009_restriction_paths", lambda: [tmp_path / "missing.csv"])

    with pytest.raises(FileNotFoundError):
        module._load_restricted_record_ids_for_selection()


def test_r_mu_n_runner_restriction_loader_requires_existing_lists(tmp_path: Path) -> None:
    module = _load_script53()

    with pytest.raises(FileNotFoundError):
        module._load_dec009_restricted_record_ids([tmp_path / "missing.csv"])


def test_r_mu_n_runner_revalidates_reused_selection() -> None:
    module = _load_script53()
    selection = pd.DataFrame({"RecordID": ["allowed", "blocked"]})

    with pytest.raises(ValueError, match="blocked"):
        module._validate_dec009_selection(selection, {"blocked"}, context="synthetic R_mu N source selection")


def _load_script50():
    return _load_script(Path("scripts/figures/50_make_project_advance_ppt_figures.py"), "script50_dec009_test")


def _load_script53():
    return _load_script(Path("scripts/scaling/53_run_r_mu_sensitivity_pilot_N.py"), "script53_dec009_test")


def _load_script37():
    return _load_script(Path("scripts/validation/37_regenerate_milestone_3e1_visual_checks.py"), "script37_dec009_test")


def _load_script(script_path: Path, module_name: str):
    path = script_path.resolve()
    sys.path.insert(0, str(path.parent))
    try:
        spec = importlib.util.spec_from_file_location(module_name, path)
        assert spec is not None
        assert spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.remove(str(path.parent))
