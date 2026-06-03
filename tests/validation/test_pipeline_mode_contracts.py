from __future__ import annotations

from pathlib import Path

from filtering_effect.config import load_yaml_config


def test_methodological_pipeline_does_not_use_h5_reported_filters() -> None:
    config = load_yaml_config(Path("config") / "processing_bastias.yaml")
    methodological = config["pipeline_modes"]["methodological"]

    assert methodological["filter_source"] == "snr_recomputed"
    assert methodological["use_h5_reported_filters"] is False
    assert methodological["high_cut_source"] == "0.8_nyquist"


def test_database_validation_pipeline_uses_h5_metadata_sources() -> None:
    config = load_yaml_config(Path("config") / "processing_bastias.yaml")
    database_validation = config["pipeline_modes"]["h5_validation"]

    assert database_validation["arrival_source"] == "h5_metadata"
    assert database_validation["filter_source"] == "h5_reported"
    assert database_validation["compare_against_h5_processed"] is True


def test_legacy_pipeline_mode_names_remain_available() -> None:
    config = load_yaml_config(Path("config") / "processing_bastias.yaml")

    assert "database_validation_h5" in config["pipeline_modes"]
    assert "methodological_replication_2026" in config["pipeline_modes"]
