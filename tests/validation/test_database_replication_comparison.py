from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from filtering_effect.io.database_replication_plots import (
    FIGURES,
    plot_representstive_database_case,
    write_database_replication_figures,
)
from filtering_effect.replication.database_replication_comparison import (
    DATABASE_TIME_COMMON,
    OUR_DATABASE_TIME_COMMON,
    PRIMARY_EVIDENCE,
    attach_database_time_common_reprocessing,
    build_database_replication_comparison,
    write_database_replication_report,
    write_database_replication_tables,
)


def test_database_replication_metrics_include_database_time_signals() -> None:
    contexts, summary = _sample_inputs(include_dis=True)

    tables = build_database_replication_comparison(contexts, summary)
    metrics = tables["replication_signal_metrics"]
    frequency = tables["processed_frequency_metrics"]
    availability = tables["database_signal_availability"]

    assert set(availability["signal_type"]) == {"acc", "vel", "dis"}
    assert int(availability["database_available_boolean"].sum()) == 3
    assert len(metrics) == 12
    assert set(metrics["signal_type"]) == {"acc", "vel", "dis"}
    assert set(metrics["primary_evidence"]) == {PRIMARY_EVIDENCE}
    assert DATABASE_TIME_COMMON in set(metrics["trace_scope"])
    assert set(metrics[metrics["trace_scope"] == DATABASE_TIME_COMMON]["time_alignment_mode"]) == {
        "database_processed_time_grid_from_noise_start"
    }
    assert "fas" not in " ".join(metrics.columns).lower()
    assert len(frequency) == 3
    assert set(frequency["signal_type"]) == {"acc", "vel", "dis"}
    assert set(frequency["trace_scope"]) == {DATABASE_TIME_COMMON}
    assert set(frequency["our_curve_name"]) == {OUR_DATABASE_TIME_COMMON}
    assert set(frequency["uses_raw_signal_boolean"]) == {False}
    assert set(frequency["frequency_content_source"]) == {"derived_from_processed_time_signals"}
    assert (frequency["status"] == "OK").all()
    alignment = tables["database_time_alignment"].iloc[0]
    assert alignment["status"] == "OK"
    assert bool(alignment["time_vector_matches_database_boolean"])


def test_missing_database_processed_signal_gets_reason() -> None:
    contexts, summary = _sample_inputs(include_dis=False)

    tables = build_database_replication_comparison(contexts, summary)
    metrics = tables["replication_signal_metrics"]
    availability = tables["database_signal_availability"]
    excluded = tables["excluded_database_signal_incomplete"]

    dis_availability = availability[availability["signal_type"] == "dis"].iloc[0]
    assert not bool(dis_availability["database_available_boolean"])
    assert dis_availability["not_available_reason"]
    assert metrics.empty
    assert len(excluded) == 1
    assert excluded.iloc[0]["missing_database_processed_signal_types"] == "dis"
    assert excluded.iloc[0]["exclusion_reason"] == "missing_database_processed_acc_vel_dis"
    assert tables["replication_component_summary"].empty


def test_auto_trace_scope_uses_selected_scope() -> None:
    contexts, summary = _sample_inputs(include_dis=True)

    tables = build_database_replication_comparison(contexts, summary)
    metrics = tables["replication_signal_metrics"]
    auto_acc = metrics[(metrics["trace_scope"] == "auto") & (metrics["signal_type"] == "acc")].iloc[0]

    assert auto_acc["effective_trace_scope"] == "noise_to_coda_trimmed"
    assert auto_acc["status"] == "OK"
    assert auto_acc["rmse"] < metrics[(metrics["trace_scope"] == "full_record") & (metrics["signal_type"] == "acc")].iloc[0]["rmse"]


def test_invalid_auto_scope_is_explicitly_not_compared() -> None:
    contexts, summary = _sample_inputs(include_dis=True, selected_scope="invalid_windows", decision_label="INVALID_WINDOWS")

    tables = build_database_replication_comparison(contexts, summary)
    metrics = tables["replication_signal_metrics"]
    auto_acc = metrics[(metrics["trace_scope"] == "auto") & (metrics["signal_type"] == "acc")].iloc[0]
    component_summary = tables["replication_component_summary"].iloc[0]

    assert auto_acc["status"] == "SKIPPED_AUTO_TRACE_SCOPE_UNAVAILABLE"
    assert auto_acc["not_compared_reason"]
    assert component_summary["comparison_status"] == "INVALID_WINDOWS_NOT_TRIMMED"


def test_database_pga_below_threshold_excludes_case() -> None:
    contexts, summary = _sample_inputs(include_dis=True, pga_g=0.05)

    tables = build_database_replication_comparison(contexts, summary, min_database_pga_g=0.1)
    excluded = tables["excluded_database_signal_incomplete"]

    assert tables["replication_signal_metrics"].empty
    assert len(excluded) == 1
    assert excluded.iloc[0]["exclusion_reason"] == "database_pga_below_threshold"
    assert not bool(excluded.iloc[0]["database_pga_ge_threshold_boolean"])


def test_database_replication_outputs_and_figures_are_written(tmp_path: Path) -> None:
    contexts, summary = _sample_inputs(include_dis=True)
    tables = build_database_replication_comparison(contexts, summary)

    table_paths = write_database_replication_tables(tmp_path, tables)
    report_path = write_database_replication_report(tmp_path, tables)
    manifest = write_database_replication_figures(tmp_path, contexts, tables)

    assert set(table_paths) == {
        "database_signal_availability",
        "database_time_alignment",
        "excluded_database_signal_incomplete",
        "replication_record_eligibility",
        "replication_signal_metrics",
        "processed_frequency_metrics",
        "replication_component_summary",
    }
    assert report_path.exists()
    assert "FAS is not used as primary evidence" in report_path.read_text(encoding="utf-8")
    assert set(manifest["figure_id"]) == {spec["figure_id"] for spec in FIGURES}
    for figure_id in manifest["figure_id"]:
        assert (tmp_path / "figures" / "png" / f"{figure_id}.png").exists()
        assert (tmp_path / "figures" / "pdf" / f"{figure_id}.pdf").exists()
        assert (tmp_path / "captions" / f"{figure_id}_caption.md").exists()


def test_final_figures_do_not_draw_our_full_record_curve() -> None:
    contexts, summary = _sample_inputs(include_dis=True)
    tables = build_database_replication_comparison(contexts, summary)

    fig = plot_representstive_database_case(
        contexts,
        tables["replication_component_summary"],
        tables["replication_signal_metrics"],
        target_decisions=["STRONG_NOISE_TO_CODA_TRIMMED"],
        priority=[("chRIDTEST", "Z")],
        title="Synthetic figure",
    )

    labels = [line.get_label() for ax in fig.axes for line in ax.get_lines()]
    assert "Our full-record reprocessing" not in labels
    assert "Our NoiseStart-CodaEnd reprocessing" not in labels
    assert OUR_DATABASE_TIME_COMMON in labels
    plt.close(fig)


def test_database_time_common_reprocessing_uses_database_time_vector() -> None:
    time_raw = np.linspace(0.0, 20.0, 1001)
    time_database = np.linspace(0.0, 12.0, 601)
    context = {
        "RecordID": "chRIDTEST",
        "component": "Z",
        "raw_time": time_raw,
        "raw_acc": np.sin(2.0 * np.pi * 0.5 * time_raw),
        "processed_refs": {
            "acc": {"time": time_database, "values": np.sin(2.0 * np.pi * 0.5 * time_database)},
            "vel": {"time": time_database, "values": np.zeros_like(time_database)},
            "dis": {"time": time_database, "values": np.zeros_like(time_database)},
        },
        "summary": {
            "NoiseStart": 5.0,
            "CodaEnd": 14.0,
            "f_lc_database_reported": 0.05,
            "f_hc_database_reported": 10.0,
        },
        "metadata": {},
        "reprocessed": {},
    }
    updated = attach_database_time_common_reprocessing([context], _minimal_processing_config())[0]
    candidate = updated["reprocessed"][DATABASE_TIME_COMMON]
    alignment = updated["database_time_alignment"]

    assert np.allclose(candidate["time"], time_database)
    assert alignment["status"] == "OK"
    assert alignment["raw_window_start_time"] == 5.0
    assert alignment["raw_window_end_time"] == 17.0
    assert alignment["extends_beyond_coda_end_seconds"] == 3.0


def test_database_time_common_trims_one_sample_endpoint_overshoot() -> None:
    dt = 0.01
    time_raw = np.arange(0.0, 10.0, dt)
    time_database = np.arange(0.0, 10.01, dt)
    context = {
        "RecordID": "chRIDTEST",
        "component": "Z",
        "raw_time": time_raw,
        "raw_acc": np.sin(2.0 * np.pi * 0.5 * time_raw),
        "processed_refs": {
            "acc": {"time": time_database, "values": np.sin(2.0 * np.pi * 0.5 * time_database)},
        },
        "summary": {
            "NoiseStart": 0.0,
            "CodaEnd": time_raw[-1],
            "f_lc_database_reported": 0.05,
            "f_hc_database_reported": 10.0,
        },
        "metadata": {},
        "reprocessed": {},
    }
    updated = attach_database_time_common_reprocessing([context], _minimal_processing_config())[0]
    candidate = updated["reprocessed"][DATABASE_TIME_COMMON]
    alignment = updated["database_time_alignment"]

    assert alignment["status"] == "OK"
    assert candidate["time"].size == time_database.size - 1
    assert np.isclose(alignment["raw_window_end_time"], time_raw[-1])
    assert "endpoint overshoot" in alignment["notes"]


def _sample_inputs(
    *,
    include_dis: bool,
    selected_scope: str = "noise_to_coda_trimmed",
    decision_label: str = "STRONG_NOISE_TO_CODA_TRIMMED",
    pga_g: float = 0.2,
) -> tuple[list[dict], pd.DataFrame]:
    time = np.linspace(0.0, 10.0, 501)
    raw = np.sin(2.0 * np.pi * 0.8 * time)
    db_acc = 0.8 * raw
    db_vel = np.cumsum(db_acc) * (time[1] - time[0])
    db_dis = np.cumsum(db_vel) * (time[1] - time[0])
    full_acc = db_acc + 0.05 * np.cos(time)
    full_vel = np.cumsum(full_acc) * (time[1] - time[0])
    full_dis = np.cumsum(full_vel) * (time[1] - time[0])
    trimmed_acc = db_acc.copy()
    trimmed_vel = db_vel.copy()
    trimmed_dis = db_dis.copy()
    processed_refs = {
        "acc": {"time": time, "values": db_acc, "group": "Processed_data", "dataset": "Z_acc"},
        "vel": {"time": time, "values": db_vel, "group": "Processed_data", "dataset": "Z_vel"},
        "dis": {"time": time, "values": db_dis, "group": "Processed_data", "dataset": "Z_dis"} if include_dis else {},
    }
    context = {
        "RecordID": "chRIDTEST",
        "component": "Z",
        "raw_time": time,
        "raw_acc": raw,
        "processed_time": time,
        "processed_acc": db_acc,
        "processed_refs": processed_refs,
        "summary": {
            "NoiseStart": 0.0,
            "CodaEnd": 10.0,
            "trace_window_valid": selected_scope != "invalid_windows",
            "best_trace_scope_by_rmse": "noise_to_coda_trimmed",
            "PGA_g_database_reported": pga_g,
            "f_lc_database_reported": 0.05,
            "f_hc_database_reported": 20.0,
        },
        "metrics": pd.DataFrame(
            [
                {"RecordID": "chRIDTEST", "component": "Z", "trace_scope": "full_record", "status": "OK", "rmse_acc": 0.05, "correlation_acc": 0.9},
                {"RecordID": "chRIDTEST", "component": "Z", "trace_scope": "noise_to_coda_trimmed", "status": "OK", "rmse_acc": 0.0, "correlation_acc": 1.0},
            ]
        ),
        "reprocessed": {
            "full_record": {"time": time, "acc": full_acc, "vel": full_vel, "dis": full_dis},
            "noise_to_coda_trimmed": {"time": time, "acc": trimmed_acc, "vel": trimmed_vel, "dis": trimmed_dis},
            DATABASE_TIME_COMMON: {"time": time, "acc": trimmed_acc, "vel": trimmed_vel, "dis": trimmed_dis},
        },
        "database_time_alignment": {
            "RecordID": "chRIDTEST",
            "component": "Z",
            "time_alignment_mode": "database_processed_time_grid_from_noise_start",
            "reference_signal": "processed_Z_acc",
            "status": "OK",
            "raw_window_start_time": 0.0,
            "raw_window_end_time": 10.0,
            "raw_window_duration": 10.0,
            "reference_time_start": 0.0,
            "reference_time_end": 10.0,
            "reference_duration": 10.0,
            "reference_n_samples": time.size,
            "noise_start": 0.0,
            "coda_end": 10.0,
            "extends_beyond_coda_end_seconds": 0.0,
            "ends_before_coda_end_seconds": 0.0,
            "time_vector_matches_database_boolean": True,
            "notes": "synthetic common-time candidate",
        },
    }
    summary = pd.DataFrame(
        [
            {
                "RecordID": "chRIDTEST",
                "component": "Z",
                "selected_trace_scope": selected_scope,
                "decision_label": decision_label,
                "confidence": "HIGH",
                "trace_window_valid": selected_scope != "invalid_windows",
                "best_trace_scope_by_rmse": "noise_to_coda_trimmed",
                "PGA_g_database_reported": pga_g,
            }
        ]
    )
    return [context], summary


def _minimal_processing_config() -> dict:
    return {
        "processing": {
            "demean": {"remove_mean_before_filter": True},
            "filter": {"order": 4},
            "baseline": {"polynomial_order": 2, "constrain_constant_and_linear_terms_to_zero": True},
            "integration": {"initial_velocity": 0.0, "initial_displacement": 0.0},
        }
    }
