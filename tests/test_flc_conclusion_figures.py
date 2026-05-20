from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from efecto_filtrado.plotting.flc_conclusion_figures import (
    CONCLUSION_COLORS,
    compute_robust_empirical_transfer,
)
from efecto_filtrado.validation.flc_conclusion_summary import (
    FIGURE_SPECS,
    build_figure_manifest,
    compute_tusable,
    load_conclusion_inputs,
    write_captions,
)


def test_conclusion_colors_are_consistent() -> None:
    assert CONCLUSION_COLORS["database_reported"] == "#b2182b"
    assert CONCLUSION_COLORS["database_processed"] == "#7f0000"
    assert CONCLUSION_COLORS["recomputed"] == "#2166ac"
    assert CONCLUSION_COLORS["empirical"] == "#000000"


def test_robust_empirical_transfer_masks_near_zero_raw_fas() -> None:
    freq = np.linspace(0.0, 10.0, 101)
    fas_raw = np.ones_like(freq)
    fas_raw[20:25] = 0.0
    fas_h5 = 0.5 * np.ones_like(freq)

    result = compute_robust_empirical_transfer(freq, fas_raw, fas_h5, b=20)

    transfer = result["h_emp_smooth"]
    mask = result["mask"]
    assert len(transfer) == len(freq)
    assert len(mask) == len(freq)
    assert not np.isinf(transfer).any()
    assert np.isnan(transfer[~mask]).all()


def test_compute_tusable_uses_configured_formula() -> None:
    assert compute_tusable(0.2) == pytest.approx(4.0)
    assert np.isnan(compute_tusable(0.0))


def test_manifest_contains_all_expected_figures(tmp_path: Path) -> None:
    paths = {
        spec["figure_id"]: {
            "png": tmp_path / "png" / f"{spec['figure_id']}.png",
            "pdf": tmp_path / "pdf" / f"{spec['figure_id']}.pdf",
            "svg": tmp_path / "svg" / f"{spec['figure_id']}.svg",
        }
        for spec in FIGURE_SPECS
    }

    manifest = build_figure_manifest(paths, tmp_path)

    assert set(manifest["figure_id"]) == {spec["figure_id"] for spec in FIGURE_SPECS}
    assert "database_elements" in manifest.columns
    assert "project_generated_elements" in manifest.columns
    assert manifest["png_path"].astype(str).str.len().gt(0).all()
    assert manifest["pdf_path"].astype(str).str.len().gt(0).all()
    assert manifest["database_elements"].astype(str).str.len().gt(0).all()
    assert manifest["project_generated_elements"].astype(str).str.len().gt(0).all()


def test_captions_are_generated_for_all_figures(tmp_path: Path) -> None:
    paths = {
        spec["figure_id"]: {
            "png": tmp_path / "png" / f"{spec['figure_id']}.png",
            "pdf": tmp_path / "pdf" / f"{spec['figure_id']}.pdf",
            "svg": tmp_path / "svg" / f"{spec['figure_id']}.svg",
        }
        for spec in FIGURE_SPECS
    }
    manifest = build_figure_manifest(paths, tmp_path)

    written = write_captions(tmp_path, manifest)

    assert (tmp_path / "captions" / "all_captions.md").exists()
    for idx in range(1, 9):
        assert (tmp_path / "captions" / f"fig{idx:02d}_caption.md").exists()
    assert len(written) == 9
    all_text = (tmp_path / "captions" / "all_captions.md").read_text(encoding="utf-8")
    assert "Database-reported" in all_text
    assert "SNR-recomputed" in all_text
    assert "Our reprocessing" in all_text
    assert "Database processed record" in all_text


def test_ambiguous_legend_phrases_are_not_used() -> None:
    source = Path("src/efecto_filtrado/plotting/flc_conclusion_figures.py").read_text(encoding="utf-8")
    ambiguous = [
        "H5 flc",
        "reproc H5 flc",
        "BW H5 flc",
        "recomputed flc",
        "H empirical",
    ]
    lower_source = source.lower()
    for phrase in ambiguous:
        assert phrase.lower() not in lower_source


def test_missing_required_diagnostics_fail_with_clear_message(tmp_path: Path) -> None:
    review_dir = tmp_path / "missing_review"
    audit_dir = tmp_path / "missing_audit"
    review_dir.mkdir()
    audit_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="Required input file missing"):
        load_conclusion_inputs(review_dir, audit_dir)
