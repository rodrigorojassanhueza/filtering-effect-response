from __future__ import annotations

from pathlib import Path

from efecto_filtrado.config import load_yaml_config


def test_methodological_pipeline_does_not_use_h5_reported_filters() -> None:
    config = load_yaml_config(Path("config") / "processing_bastias.yaml")
    methodological = config["pipeline_modes"]["methodological_replication_2026"]

    assert methodological["filter_source"] == "snr_recomputed"
    assert methodological["use_h5_reported_filters"] is False
    assert methodological["high_cut_source"] == "0.8_nyquist"


def test_database_validation_pipeline_uses_h5_metadata_sources() -> None:
    config = load_yaml_config(Path("config") / "processing_bastias.yaml")
    database_validation = config["pipeline_modes"]["database_validation_h5"]

    assert database_validation["arrival_source"] == "h5_metadata"
    assert database_validation["filter_source"] == "h5_reported"
    assert database_validation["compare_against_h5_processed"] is True
