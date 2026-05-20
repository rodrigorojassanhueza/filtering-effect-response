from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from efecto_filtrado.plotting.trace_scope_conclusion_plots import FIGURES, write_trace_scope_conclusion_figures
from efecto_filtrado.plotting.trace_scope_plots import COLORS, DATABASE_PROCESSED, OUR_FULL, OUR_TRIMMED


def test_trace_scope_conclusion_figures_manifest_and_captions(tmp_path: Path) -> None:
    summary, metrics, contexts = _sample_inputs()

    manifest = write_trace_scope_conclusion_figures(tmp_path, contexts, summary, metrics)

    assert set(manifest["figure_id"]) == {spec["figure_id"] for spec in FIGURES}
    for figure_id in manifest["figure_id"]:
        assert (tmp_path / "png" / f"{figure_id}.png").exists()
        assert (tmp_path / "pdf" / f"{figure_id}.pdf").exists()
    for name in [
        "fig_ts01_caption.md",
        "fig_ts02_caption.md",
        "fig_ts03_caption.md",
        "fig_ts04_caption.md",
        "fig_ts05_caption.md",
        "fig_ts06_caption.md",
        "all_trace_scope_captions.md",
    ]:
        assert (tmp_path / "captions" / name).exists()
    assert (tmp_path / "trace_scope_figure_manifest.csv").exists()


def test_trace_scope_caption_defines_non_ambiguous_terms(tmp_path: Path) -> None:
    summary, metrics, contexts = _sample_inputs()

    write_trace_scope_conclusion_figures(tmp_path, contexts, summary, metrics)
    text = (tmp_path / "captions" / "all_trace_scope_captions.md").read_text(encoding="utf-8")

    assert "Database raw record is" in text
    assert "Database processed record is" in text
    assert "Our full-record reprocessing is" in text
    assert "Our NoiseStart-CodaEnd reprocessing is" in text
    assert "`trace_scope = auto` means" in text
    assert "H5 processed" not in text


def test_trace_scope_conclusion_colors_are_fixed() -> None:
    assert COLORS[DATABASE_PROCESSED] == "#7f0000"
    assert COLORS[OUR_FULL] == "#f28e2b"
    assert COLORS[OUR_TRIMMED] == "#2166ac"


def _sample_inputs() -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    rows = [
        _summary_row("chRID000253", "Z", True, False, True, "noise_to_coda_trimmed", "EVIDENCE_SUPPORTS_NOISE_TO_CODA_SCOPE_OPTION"),
        _summary_row("chRID000098", "Z", True, True, True, "full_record", "EVIDENCE_SUPPORTS_FULL_RECORD_SCOPE"),
        _summary_row("chRID000196", "N", False, True, False, "full_record", "INVALID_WINDOWS_USE_DATABASE_REPORTED_FILTER_ONLY"),
        _summary_row("chRID000196", "E", False, True, False, "full_record", "INVALID_WINDOWS_USE_DATABASE_REPORTED_FILTER_ONLY"),
        _summary_row("chRID000196", "Z", False, True, False, "full_record", "INVALID_WINDOWS_USE_DATABASE_REPORTED_FILTER_ONLY"),
    ]
    summary = pd.DataFrame(rows)
    metrics = pd.DataFrame(
        [
            _metric_row("chRID000253", "Z", "full_record", 0.020, 0.05, 1104),
            _metric_row("chRID000253", "Z", "noise_to_coda_trimmed", 0.005, 0.94, -1),
            _metric_row("chRID000098", "Z", "full_record", 8.9, 0.91, 1),
            _metric_row("chRID000098", "Z", "noise_to_coda_trimmed", 8.9, 0.91, 1),
            _metric_row("chRID000196", "N", "full_record", 0.5, 0.99, 0),
            _metric_row("chRID000196", "E", "full_record", 0.7, 0.99, 0),
            _metric_row("chRID000196", "Z", "full_record", 0.4, 0.98, 0),
        ]
    )
    contexts = [
        _context("chRID000253", "Z", include_trimmed=True),
        _context("chRID000098", "Z", include_trimmed=True),
        _context("chRID000196", "N", include_trimmed=False),
        _context("chRID000196", "E", include_trimmed=False),
        _context("chRID000196", "Z", include_trimmed=False),
    ]
    for context in contexts:
        context["metrics"] = metrics[
            (metrics["RecordID"] == context["RecordID"]) & (metrics["component"] == context["component"])
        ]
        match = summary[(summary["RecordID"] == context["RecordID"]) & (summary["component"] == context["component"])]
        context["summary"].update(match.iloc[0].to_dict())
    return summary, metrics, contexts


def _summary_row(record_id: str, component: str, valid: bool, match_full: bool, match_trim: bool, best: str, recommendation: str) -> dict:
    return {
        "RecordID": record_id,
        "component": component,
        "trace_window_valid": valid,
        "processed_matches_full_raw_length": match_full,
        "processed_matches_noise_to_coda_length": match_trim,
        "best_trace_scope_by_rmse": best,
        "trace_scope_recommendation": recommendation,
    }


def _metric_row(record_id: str, component: str, scope: str, rmse: float, corr: float, lag: float) -> dict:
    return {
        "RecordID": record_id,
        "component": component,
        "trace_scope": scope,
        "status": "OK",
        "rmse_acc": rmse,
        "correlation_acc": corr,
        "best_lag_samples": lag,
    }


def _context(record_id: str, component: str, *, include_trimmed: bool) -> dict:
    time = np.linspace(0.0, 10.0, 201)
    raw = np.sin(2.0 * np.pi * time)
    processed = 0.8 * raw
    reprocessed = {"full_record": {"time": time, "acc": 0.78 * raw}}
    if include_trimmed:
        reprocessed["noise_to_coda_trimmed"] = {"time": time, "acc": processed}
    return {
        "RecordID": record_id,
        "component": component,
        "raw_time": time,
        "raw_acc": raw,
        "processed_time": time,
        "processed_acc": processed,
        "summary": {"NoiseStart": 1.0, "CodaEnd": 9.0 if include_trimmed else 0.0, "trace_window_valid": include_trimmed},
        "reprocessed": reprocessed,
    }
