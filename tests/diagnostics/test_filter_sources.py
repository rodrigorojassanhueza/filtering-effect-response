from __future__ import annotations

from dataclasses import dataclass

import pytest

from filtering_effect.processing.filter_sources import (
    resolve_filter_source,
    resolve_h5_reported_filter,
    resolve_snr_recomputed_filter,
    summarize_filter_source_decision,
)


@dataclass(frozen=True)
class SnrResult:
    flc_selected: float
    fhc_used: float


def test_resolve_h5_reported_filter_global_metadata() -> None:
    metadata = {"RecordID": "chRIDTEST", "f_lc": 0.02, "f_hc": 25.0}

    values = resolve_h5_reported_filter(metadata)

    assert values.source == "h5_reported"
    assert values.record_id == "chRIDTEST"
    assert values.f_lc == pytest.approx(0.02)
    assert values.f_hc == pytest.approx(25.0)


def test_resolve_h5_reported_filter_component_metadata() -> None:
    metadata = {
        "LowFrec_Filter_Hz_N": 0.02,
        "LowFrec_Filter_Hz_E": 0.04,
        "LowFrec_Filter_Hz_Z": 0.08,
        "HighFrec_Filter_Hz_N": 20.0,
        "HighFrec_Filter_Hz_E": 30.0,
        "HighFrec_Filter_Hz_Z": 40.0,
    }

    values = resolve_h5_reported_filter(metadata, component="E")

    assert values.component == "E"
    assert values.f_lc == pytest.approx(0.04)
    assert values.f_hc == pytest.approx(30.0)


def test_resolve_h5_reported_filter_vector_string_component() -> None:
    metadata = {
        "LowFrec_Filter_Hz_": "['0.020'; '0.040'; '0.080']",
        "HighFrec_Filter_Hz_": "['20.0'; '30.0'; '40.0']",
    }

    values = resolve_h5_reported_filter(metadata, component="Z")

    assert values.f_lc == pytest.approx(0.08)
    assert values.f_hc == pytest.approx(40.0)


def test_resolve_snr_recomputed_filter_valid_result_object() -> None:
    values = resolve_snr_recomputed_filter(SnrResult(flc_selected=0.12, fhc_used=45.0), component="N")

    assert values.source == "snr_recomputed"
    assert values.component == "N"
    assert values.f_lc == pytest.approx(0.12)
    assert values.f_hc == pytest.approx(45.0)


def test_resolve_filter_source_h5_reported() -> None:
    decision = resolve_filter_source("h5_reported", record_metadata={"f_lc": 0.03, "f_hc": 25.0})

    assert decision.can_process is True
    assert decision.used_filter_source == "h5_reported"
    assert decision.filter_values.f_lc == pytest.approx(0.03)


def test_resolve_filter_source_snr_recomputed() -> None:
    decision = resolve_filter_source(
        "snr_recomputed",
        snr_result={"flc_selected": 0.15, "fhc_used": 35.0},
        component="Z",
    )

    assert decision.can_process is True
    assert decision.used_filter_source == "snr_recomputed"
    assert decision.filter_values.component == "Z"


def test_missing_filter_values_cannot_process() -> None:
    decision = resolve_filter_source("h5_reported", record_metadata={"f_lc": 0.02})

    assert decision.can_process is False
    assert decision.used_filter_source == ""
    assert "Missing f_hc" in decision.reason


def test_summarize_filter_source_decision_has_expected_keys_and_explicit_source() -> None:
    decision = resolve_filter_source("h5_reported", record_metadata={"f_lc": 0.02, "f_hc": 25.0}, component="N")

    summary = summarize_filter_source_decision(decision)

    assert set(summary) == {
        "filter_source_requested",
        "filter_source_used",
        "f_lc_used_hz",
        "f_hc_used_hz",
        "filter_source_component",
        "filter_source_reason",
        "filter_source_confidence",
        "filter_source_notes",
    }
    assert summary["filter_source_requested"] == "h5_reported"
    assert summary["filter_source_used"] == "h5_reported"
    assert summary["filter_source_component"] == "N"
