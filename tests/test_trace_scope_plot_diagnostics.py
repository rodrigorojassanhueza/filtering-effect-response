from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from efecto_filtrado.plotting.trace_scope_plots import (
    OUR_FULL,
    OUR_TRIMMED,
    RESIDUAL_FULL,
    RESIDUAL_TRIMMED,
    write_debugged_trace_scope_component_figure,
    write_plot_debug_outputs,
)
from efecto_filtrado.validation.curve_diagnostics import diagnose_curve_availability, diagnose_curve_overlap


def test_diagnose_curve_availability_detects_nan_inf_zero_and_negative() -> None:
    df = diagnose_curve_availability({"curve": np.array([1.0, np.nan, np.inf, 0.0, -2.0])}, log_y=True)
    row = df.iloc[0]

    assert row["n_nan"] == 1
    assert row["n_inf"] == 1
    assert row["n_zero"] == 1
    assert row["n_negative"] == 1
    assert bool(row["plotted_boolean"]) is True


def test_diagnose_curve_availability_rejects_all_nonpositive_for_log_axis() -> None:
    df = diagnose_curve_availability({"curve": np.array([0.0, -1.0, np.nan])}, log_y=True)
    row = df.iloc[0]

    assert bool(row["valid_for_log_plot"]) is False
    assert bool(row["plotted_boolean"]) is False
    assert row["not_plotted_reason"] == "non_positive_or_nan_for_log_axis"

    all_nan = diagnose_curve_availability({"curve": np.array([np.nan, np.nan])}, log_y=True).iloc[0]
    assert all_nan["not_plotted_reason"] == "non_positive_or_nan_for_log_axis"


def test_diagnose_curve_overlap_detects_identical_curves() -> None:
    result = diagnose_curve_overlap(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))

    assert result["curves_nearly_identical_boolean"] is True
    assert result["overlap_reason"] == "identical"
    assert result["max_abs_difference"] == 0.0


def test_debugged_figure_flags_overlapping_curves_without_omitting_them(tmp_path: Path) -> None:
    context = _context_with_reprocessing_modes()

    paths, summary = write_debugged_trace_scope_component_figure(
        context,
        tmp_path / "figures_debugged",
        curve_diagnostics_dir=tmp_path / "curve_diagnostics",
    )

    assert all(path.exists() for path in paths)
    fas_rows = summary[(summary["panel_name"] == "fas_comparison") & (summary["curve_name"].isin([OUR_FULL, OUR_TRIMMED]))]
    assert fas_rows["plotted_boolean"].tolist() == [True, True]
    assert fas_rows["overlap_boolean"].all()


def test_debugged_figure_reports_trimmed_unavailable(tmp_path: Path) -> None:
    context = _context_with_reprocessing_modes(include_trimmed=False)

    _, summary = write_debugged_trace_scope_component_figure(
        context,
        tmp_path / "figures_debugged",
        curve_diagnostics_dir=tmp_path / "curve_diagnostics",
    )

    trimmed_rows = summary[summary["curve_name"] == OUR_TRIMMED]
    assert not trimmed_rows.empty
    assert not trimmed_rows["plotted_boolean"].any()
    assert trimmed_rows["not_plotted_reason"].eq("invalid_windows").all()
    assert trimmed_rows["notes"].str.contains("NoiseStart-CodaEnd reprocessing unavailable: invalid windows.").any()


def test_fas_residual_expects_both_curves_when_modes_exist(tmp_path: Path) -> None:
    context = _context_with_reprocessing_modes()

    _, summary = write_debugged_trace_scope_component_figure(context, tmp_path / "figures_debugged")

    residual_rows = summary[summary["panel_name"] == "fas_residual"]
    assert set(residual_rows["curve_name"]) >= {RESIDUAL_FULL, RESIDUAL_TRIMMED}
    expected = residual_rows[residual_rows["curve_name"].isin([RESIDUAL_FULL, RESIDUAL_TRIMMED])]
    assert expected["expected_boolean"].all()
    assert expected["available_boolean"].all()


def test_plot_debug_summary_contains_expected_curve_rows(tmp_path: Path) -> None:
    _, summary = write_debugged_trace_scope_component_figure(_context_with_reprocessing_modes(), tmp_path / "figures_debugged")

    summary_path, report_path = write_plot_debug_outputs(tmp_path, summary, overlap_df=summary.attrs["overlap_summary"])
    written = pd.read_csv(summary_path)
    overlap = pd.read_csv(tmp_path / "plot_debug" / "trace_scope_curve_overlap_summary.csv")

    assert report_path.exists()
    assert len(written) == int(summary["expected_boolean"].sum())
    assert set(["overlap_metric_relative_rms", "valid_for_log_axis", "masked_points_count"]).issubset(written.columns)
    assert overlap["curves_nearly_identical_boolean"].any()


def test_debugged_figure_summary_has_no_long_fas_residual_panel_annotation(tmp_path: Path) -> None:
    _, summary = write_debugged_trace_scope_component_figure(_context_with_reprocessing_modes(), tmp_path / "figures_debugged")
    residual = summary[summary["panel_name"] == "fas_residual"]

    assert not residual["notes"].fillna("").str.contains("Curves plotted", regex=False).any()


def test_not_plotted_curves_have_reason(tmp_path: Path) -> None:
    _, summary = write_debugged_trace_scope_component_figure(
        _context_with_reprocessing_modes(include_trimmed=False),
        tmp_path / "figures_debugged",
    )

    not_plotted = summary[~summary["plotted_boolean"]]
    assert not not_plotted.empty
    assert not_plotted["not_plotted_reason"].fillna("").ne("").all()


def _context_with_reprocessing_modes(*, include_trimmed: bool = True) -> dict:
    time = np.linspace(0.0, 10.0, 201)
    raw_acc = np.sin(2.0 * np.pi * 1.5 * time)
    processed_acc = raw_acc * 0.8
    reprocessed = {
        "full_record": {"time": time, "acc": processed_acc.copy()},
    }
    metric_rows = [
        {"trace_scope": "full_record", "status": "OK", "notes": ""},
    ]
    if include_trimmed:
        reprocessed["noise_to_coda_trimmed"] = {"time": time, "acc": processed_acc.copy()}
        metric_rows.append({"trace_scope": "noise_to_coda_trimmed", "status": "OK", "notes": ""})
        trace_window_valid = True
        coda_end = 8.0
    else:
        metric_rows.append(
            {
                "trace_scope": "noise_to_coda_trimmed",
                "status": "FAILED",
                "notes": "NoiseStart and CodaEnd must define a positive duration.",
            }
        )
        trace_window_valid = False
        coda_end = 1.0
    return {
        "RecordID": "chRIDTEST",
        "component": "N",
        "raw_time": time,
        "raw_acc": raw_acc,
        "processed_time": time,
        "processed_acc": processed_acc,
        "summary": {"NoiseStart": 1.0, "CodaEnd": coda_end, "trace_window_valid": trace_window_valid},
        "metrics": pd.DataFrame(metric_rows),
        "reprocessed": reprocessed,
    }
