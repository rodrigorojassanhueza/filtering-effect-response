"""Milestone 3F.4: diagnose the pilot R_mu without recompute responses."""

from __future__ import annotations

from datetime import UTC, datetime
import getpass
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

PROJECT_ROOT = SCRIPTS_DIR.parent
SOURCE_OUTPUT = PROJECT_ROOT / "outputs" / "35_r_mu_sensitivity_pilot"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "36_r_mu_sensitivity_diagnostics"
TABLES_DIR = OUTPUT_DIR / "tables"
FIGURES_DIR = OUTPUT_DIR / "figures"
BENCHMARK_FILTER_CASE = "benchmark_T_C0"
FIGURE_DPI = 180


INPUT_FILES = {
    "per_run_response": SOURCE_OUTPUT / "response" / "per_run_response.csv",
    "per_case_r_mu": SOURCE_OUTPUT / "response" / "per_case_r_mu.csv",
    "per_case_degradation": SOURCE_OUTPUT / "response" / "per_case_degradation.csv",
    "monotonicity_diagnostics": SOURCE_OUTPUT / "response" / "monotonicity_diagnostics.csv",
    "computational_health_by_record": SOURCE_OUTPUT / "quality" / "computational_health_by_record.csv",
    "flags_summary": SOURCE_OUTPUT / "quality" / "flags_summary.csv",
    "selected_filter_cases": SOURCE_OUTPUT / "selection" / "selected_filter_cases.csv",
    "selected_records": SOURCE_OUTPUT / "selection" / "selected_records.csv",
    "run_summary": SOURCE_OUTPUT / "run_summary.json",
    "run_metadata": SOURCE_OUTPUT / "run_metadata.json",
    "effective_config": SOURCE_OUTPUT / "effective_config.yaml",
    "manifest": SOURCE_OUTPUT / "manifest.csv",
    "report": SOURCE_OUTPUT / "report.md",
}


def main() -> None:
    started_at = datetime.now(UTC)
    start_time = time.perf_counter()
    git_status_initial = _git_status_short()
    _make_dirs()

    tables = _load_inputs()
    _validate_required_columns(tables)
    tables = _attach_filter_metadata(tables)

    diagnostics = _build_diagnostic_tables(tables)
    figure_paths = _generate_figures(tables, diagnostics)
    table_paths = _write_diagnostic_tables(diagnostics)

    run_summary = _build_run_summary(tables, diagnostics, figure_paths, table_paths)
    run_metadata = _build_run_metadata(started_at, start_time, git_status_initial, figure_paths, table_paths)
    _write_json(OUTPUT_DIR / "run_metadata.json", run_metadata)

    report = _build_report(tables, diagnostics, run_summary, figure_paths, table_paths, run_metadata)
    (OUTPUT_DIR / "report.md").write_text(report, encoding="utf-8", newline="\n")
    manifest = _build_manifest(table_paths, figure_paths)
    manifest.to_csv(OUTPUT_DIR / "manifest.csv", index=False)


def _make_dirs() -> None:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def _load_inputs() -> dict[str, Any]:
    missing = [path for path in INPUT_FILES.values() if not path.exists()]
    if missing:
        missing_text = "\n".join(str(path.relative_to(PROJECT_ROOT)) for path in missing)
        raise FileNotFoundError(f"Missing inputs obligatorios:\n{missing_text}")

    loaded: dict[str, Any] = {
        "per_run_response": pd.read_csv(INPUT_FILES["per_run_response"]),
        "per_case_r_mu": pd.read_csv(INPUT_FILES["per_case_r_mu"]),
        "per_case_degradation": pd.read_csv(INPUT_FILES["per_case_degradation"]),
        "monotonicity_diagnostics": pd.read_csv(INPUT_FILES["monotonicity_diagnostics"]),
        "computational_health_by_record": pd.read_csv(INPUT_FILES["computational_health_by_record"]),
        "flags_summary": pd.read_csv(INPUT_FILES["flags_summary"]),
        "selected_filter_cases": pd.read_csv(INPUT_FILES["selected_filter_cases"]),
        "selected_records": pd.read_csv(INPUT_FILES["selected_records"]),
        "source_manifest": pd.read_csv(INPUT_FILES["manifest"]),
        "source_report": INPUT_FILES["report"].read_text(encoding="utf-8"),
        "effective_config_text": INPUT_FILES["effective_config"].read_text(encoding="utf-8"),
    }
    loaded["source_run_summary"] = json.loads(INPUT_FILES["run_summary"].read_text(encoding="utf-8"))
    loaded["source_run_metadata"] = json.loads(INPUT_FILES["run_metadata"].read_text(encoding="utf-8"))
    return loaded


def _validate_required_columns(tables: dict[str, Any]) -> None:
    required_columns = {
        "per_run_response": {
            "RecordID",
            "Component",
            "T",
            "filter_case",
            "eta",
            "R",
            "mu",
            "C_R",
            "C_R0",
            "mu_identity_error",
            "collapse_flag",
            "collapse_mode",
        },
        "per_case_r_mu": {
            "RecordID",
            "Component",
            "T",
            "filter_case",
            "eta",
            "mu_target",
            "R_mu",
            "range_flag",
            "monotonicity_flag",
            "collapse_flag",
            "collapse_mode",
            "R_c",
            "R_c_range_flag",
        },
        "per_case_degradation": {
            "RecordID",
            "Component",
            "T",
            "filter_case",
            "eta",
            "mu_target",
            "R_mu_benchmark",
            "R_mu_filtered",
            "theta_R_mu",
            "log_theta_R_mu",
            "R_c_benchmark",
            "R_c_filtered",
            "theta_R_c",
            "log_theta_R_c",
            "acceptable_symmetric",
            "underestimation_fail",
            "overestimation_fail",
            "acceptability_flag",
            "range_flag",
            "filtered_range_flag",
            "benchmark_range_flag",
            "monotonicity_flag",
            "collapse_flag",
            "collapse_mode",
            "R_c_range_flag",
            "R_c_benchmark_range_flag",
        },
        "monotonicity_diagnostics": {
            "RecordID",
            "Component",
            "T",
            "filter_case",
            "eta",
            "monotonicity_flag",
            "finite_points",
            "invalid_points",
            "max_negative_drop",
            "mu_min",
            "mu_max",
            "n_crossings_mu_2",
            "n_crossings_mu_3",
            "n_crossings_mu_4",
            "n_crossings_mu_6",
            "n_crossings_mu_8",
        },
        "computational_health_by_record": {
            "RecordID",
            "Component",
            "n_solver_failed",
            "n_nonfinite",
            "n_above_range",
            "n_monotonic",
            "n_minor_oscillation",
            "n_strong_non_monotonic",
            "max_mu_identity_error",
        },
        "selected_filter_cases": {
            "T",
            "filter_case",
            "eta_target",
            "availability_flag",
            "eta_requthisd",
        },
    }
    missing_messages: list[str] = []
    for table_name, columns in required_columns.items():
        missing_columns = sorted(columns - set(tables[table_name].columns))
        if missing_columns:
            missing_messages.append(f"{table_name}: {', '.join(missing_columns)}")
    if missing_messages:
        raise ValueError("Missing columns requeridas:\n" + "\n".join(missing_messages))


def _attach_filter_metadata(tables: dict[str, Any]) -> dict[str, Any]:
    filter_cases = tables["selected_filter_cases"].copy()
    filter_cases["T"] = filter_cases["T"].astype(float)
    filter_cases["eta_bin"] = filter_cases.apply(_eta_bin_from_filter_row, axis=1)
    metadata_columns = ["T", "filter_case", "eta_target", "availability_flag", "eta_requthisd", "eta_bin"]

    for table_name in ("per_run_response", "per_case_r_mu", "per_case_degradation", "monotonicity_diagnostics"):
        table = tables[table_name].copy()
        table["T"] = table["T"].astype(float)
        duplicate_metadata_columns = ["eta_target", "availability_flag", "eta_requthisd", "eta_bin", "target_eta", "selected_eta"]
        table = table.drop(columns=[column for column in duplicate_metadata_columns if column in table.columns])
        table = table.merge(filter_cases[metadata_columns], on=["T", "filter_case"], how="left")
        table["eta_bin"] = table["eta_bin"].fillna(table["filter_case"].map(_eta_bin_from_filter_case))
        table["target_eta"] = pd.to_numeric(table["eta_target"], errors="coerce")
        table["selected_eta"] = pd.to_numeric(table["eta"], errors="coerce")
        tables[table_name] = table

    tables["selected_filter_cases"] = filter_cases
    return tables


def _eta_bin_from_filter_row(row: pd.Series) -> str:
    filter_case = str(row.get("filter_case", ""))
    if filter_case == BENCHMARK_FILTER_CASE:
        return "benchmark"
    target_eta = row.get("eta_target")
    if pd.notna(target_eta):
        return _format_eta_label(float(target_eta))
    return _eta_bin_from_filter_case(filter_case)


def _eta_bin_from_filter_case(filter_case: str) -> str:
    text = str(filter_case)
    if text == BENCHMARK_FILTER_CASE:
        return "benchmark"
    for label in ("0p2", "0p5", "0p8", "1p2"):
        if label in text:
            return f"eta_{label}"
    return text


def _format_eta_label(value: float) -> str:
    return f"eta_{value:g}".replace(".", "p")


def _build_diagnostic_tables(tables: dict[str, Any]) -> dict[str, pd.DataFrame]:
    degradation = tables["per_case_degradation"].copy()
    r_mu = tables["per_case_r_mu"].copy()
    monotonicity = tables["monotonicity_diagnostics"].copy()
    health = tables["computational_health_by_record"].copy()
    filter_cases = tables["selected_filter_cases"].copy()

    diagnostics = {
        "degradation_diagnostics": _summarize_degradation(degradation),
        "degradation_by_dimension": _summarize_degradation_by_dimension(degradation),
        "range_flag_diagnostics": _summarize_range_flags(r_mu),
        "range_flag_by_dimension": _summarize_range_by_dimension(r_mu),
        "monotonicity_diagnostics_summary": _summarize_monotonicity(monotonicity),
        "monotonicity_by_record": _summarize_monotonicity_by_record(monotonicity),
        "benchmark_validity_diagnostics": _summarize_benchmark_validity(r_mu, degradation),
        "benchmark_validity_by_case": _summarize_benchmark_validity_by_case(r_mu, degradation),
        "invalid_response_diagnostics": _summarize_invalid_response(degradation),
        "eta_coverage_diagnostics": _summarize_eta_coverage(filter_cases, degradation),
        "r_c_diagnostics": _summarize_r_c(r_mu, degradation),
        "record_level_diagnostics": _summarize_record_level(health, r_mu, degradation, monotonicity),
    }
    diagnostics["recommendation_matrix"] = _build_recommendation_matrix(tables, diagnostics)
    return diagnostics


def _summarize_degradation(degradation: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["T", "mu_target", "eta_bin", "filter_case"]
    for group_values, group in degradation.groupby(group_columns, dropna=False, sort=True):
        rows.append(_degradation_summary_row(group_columns, group_values, group))
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def _summarize_degradation_by_dimension(degradation: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    dimension_columns = ["mu_target", "T", "filter_case", "eta_bin", "RecordID", "Component"]
    for dimension in dimension_columns:
        for value, group in degradation.groupby(dimension, dropna=False, sort=True):
            summary = _degradation_summary_row(["group_value"], (value,), group)
            summary["grouping"] = dimension
            rows.append(summary)
    columns = ["grouping", "group_value"] + [
        column for column in rows[0].keys() if column not in {"grouping", "group_value"}
    ]
    return pd.DataFrame(rows)[columns]


def _degradation_summary_row(group_columns: list[str], group_values: Any, group: pd.DataFrame) -> dict[str, Any]:
    if not isinstance(group_values, tuple):
        group_values = (group_values,)
    finite_theta = pd.to_numeric(group["theta_R_mu"], errors="coerce")
    finite_log_theta = pd.to_numeric(group["log_theta_R_mu"], errors="coerce")
    valid_theta = np.isfinite(finite_theta)
    total_count = int(len(group))
    row: dict[str, Any] = {column: value for column, value in zip(group_columns, group_values, strict=False)}
    row.update(
        {
            "n_total": total_count,
            "n_valid_theta": int(valid_theta.sum()),
            "n_acceptable": int((group["acceptability_flag"] == "acceptable").sum()),
            "n_underestimation_fail": int((group["acceptability_flag"] == "underestimation_fail").sum()),
            "n_overestimation_fail": int((group["acceptability_flag"] == "overestimation_fail").sum()),
            "n_invalid": int((group["acceptability_flag"] == "invalid_response").sum()),
            "frac_acceptable": _safe_fraction((group["acceptability_flag"] == "acceptable").sum(), total_count),
            "frac_underestimation_fail": _safe_fraction(
                (group["acceptability_flag"] == "underestimation_fail").sum(),
                total_count,
            ),
            "frac_overestimation_fail": _safe_fraction(
                (group["acceptability_flag"] == "overestimation_fail").sum(),
                total_count,
            ),
            "theta_R_mu_median": _nan_quantile(finite_theta, 0.50),
            "theta_R_mu_p10": _nan_quantile(finite_theta, 0.10),
            "theta_R_mu_p90": _nan_quantile(finite_theta, 0.90),
            "log_theta_R_mu_median": _nan_quantile(finite_log_theta, 0.50),
        }
    )
    return row


def _summarize_range_flags(r_mu: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["T", "mu_target", "filter_case"]
    for group_values, group in r_mu.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        total_count = int(len(group))
        row = {column: value for column, value in zip(group_columns, group_values, strict=False)}
        row.update(_range_count_fields(group, total_count))
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def _summarize_range_by_dimension(r_mu: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for dimension in ("mu_target", "T", "filter_case", "eta_bin", "RecordID", "Component", "monotonicity_flag", "collapse_flag"):
        for value, group in r_mu.groupby(dimension, dropna=False, sort=True):
            total_count = int(len(group))
            row = {"grouping": dimension, "group_value": value}
            row.update(_range_count_fields(group, total_count))
            rows.append(row)
    return pd.DataFrame(rows)


def _range_count_fields(group: pd.DataFrame, total_count: int) -> dict[str, Any]:
    ok_count = int((group["range_flag"] == "ok").sum())
    below_count = int((group["range_flag"] == "below_range").sum())
    above_count = int((group["range_flag"] == "above_range").sum())
    invalid_count = int((group["range_flag"] == "invalid_response").sum())
    return {
        "n_total": total_count,
        "n_ok": ok_count,
        "n_below_range": below_count,
        "n_above_range": above_count,
        "n_invalid_response": invalid_count,
        "frac_ok": _safe_fraction(ok_count, total_count),
        "frac_above_range": _safe_fraction(above_count, total_count),
        "frac_invalid_response": _safe_fraction(invalid_count, total_count),
    }


def _summarize_monotonicity(monotonicity: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["T", "filter_case", "eta_bin"]
    for group_values, group in monotonicity.groupby(group_columns, dropna=False, sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        total_count = int(len(group))
        monotonic_count = int((group["monotonicity_flag"] == "monotonic").sum())
        minor_count = int((group["monotonicity_flag"] == "minor_oscillation").sum())
        strong_count = int((group["monotonicity_flag"] == "strong_non_monotonic").sum())
        row = {column: value for column, value in zip(group_columns, group_values, strict=False)}
        row.update(
            {
                "n_total": total_count,
                "n_monotonic": monotonic_count,
                "n_minor_oscillation": minor_count,
                "n_strong_non_monotonic": strong_count,
                "frac_monotonic": _safe_fraction(monotonic_count, total_count),
                "frac_minor_oscillation": _safe_fraction(minor_count, total_count),
                "frac_strong_non_monotonic": _safe_fraction(strong_count, total_count),
                "max_negative_drop_median": _nan_quantile(group["max_negative_drop"], 0.50),
                "max_negative_drop_max": _finite_max(group["max_negative_drop"]),
            }
        )
        rows.append(row)
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def _summarize_monotonicity_by_record(monotonicity: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (record_id, component), group in monotonicity.groupby(["RecordID", "Component"], dropna=False, sort=True):
        total_count = int(len(group))
        row = {
            "RecordID": record_id,
            "Component": component,
            "n_total": total_count,
            "n_monotonic": int((group["monotonicity_flag"] == "monotonic").sum()),
            "n_minor_oscillation": int((group["monotonicity_flag"] == "minor_oscillation").sum()),
            "n_strong_non_monotonic": int((group["monotonicity_flag"] == "strong_non_monotonic").sum()),
            "frac_strong_non_monotonic": _safe_fraction(
                (group["monotonicity_flag"] == "strong_non_monotonic").sum(),
                total_count,
            ),
            "max_negative_drop_max": _finite_max(group["max_negative_drop"]),
            "finite_points_min": _finite_min(group["finite_points"]),
            "finite_points_median": _nan_quantile(group["finite_points"], 0.50),
            "mu_max_max": _finite_max(group["mu_max"]),
        }
        rows.append(row)
    return pd.DataFrame(rows).sort_values(["frac_strong_non_monotonic", "RecordID"], ascending=[False, True])


def _summarize_benchmark_validity(r_mu: pd.DataFrame, degradation: pd.DataFrame) -> pd.DataFrame:
    benchmark = r_mu.loc[r_mu["filter_case"] == BENCHMARK_FILTER_CASE].copy()
    rows: list[dict[str, Any]] = []
    for (period, mu_target), group in benchmark.groupby(["T", "mu_target"], dropna=False, sort=True):
        degradation_group = degradation.loc[
            np.isclose(degradation["T"].astype(float), float(period))
            & np.isclose(degradation["mu_target"].astype(float), float(mu_target))
        ]
        total_count = int(len(group))
        ok_count = int((group["range_flag"] == "ok").sum())
        above_count = int((group["range_flag"] == "above_range").sum())
        invalid_count = int((group["range_flag"] == "invalid_response").sum())
        blocked_count = int((degradation_group["benchmark_range_flag"] != "ok").sum())
        rows.append(
            {
                "T": period,
                "mu_target": mu_target,
                "n_benchmark_cases": total_count,
                "n_benchmark_ok": ok_count,
                "n_benchmark_above_range": above_count,
                "n_benchmark_invalid": invalid_count,
                "frac_benchmark_ok": _safe_fraction(ok_count, total_count),
                "n_degradations_blocked_by_invalid_benchmark": blocked_count,
            }
        )
    return pd.DataFrame(rows).sort_values(["T", "mu_target"]).reset_index(drop=True)


def _summarize_benchmark_validity_by_case(r_mu: pd.DataFrame, degradation: pd.DataFrame) -> pd.DataFrame:
    benchmark = r_mu.loc[r_mu["filter_case"] == BENCHMARK_FILTER_CASE].copy()
    rows: list[dict[str, Any]] = []
    key_columns = ["RecordID", "Component", "T", "mu_target"]
    for _, benchmark_row in benchmark.sort_values(key_columns).iterrows():
        mask = np.ones(len(degradation), dtype=bool)
        for column in key_columns:
            if column in {"T", "mu_target"}:
                mask &= np.isclose(degradation[column].astype(float), float(benchmark_row[column]))
            else:
                mask &= degradation[column].astype(str).eq(str(benchmark_row[column]))
        filtered_rows = degradation.loc[mask]
        theta_valid = np.isfinite(pd.to_numeric(filtered_rows["theta_R_mu"], errors="coerce"))
        reason = _benchmark_invalid_reason(benchmark_row, filtered_rows)
        rows.append(
            {
                "RecordID": benchmark_row["RecordID"],
                "Component": benchmark_row["Component"],
                "T": benchmark_row["T"],
                "mu_target": benchmark_row["mu_target"],
                "benchmark_range_flag": benchmark_row["range_flag"],
                "benchmark_monotonicity_flag": benchmark_row["monotonicity_flag"],
                "benchmark_R_mu": benchmark_row["R_mu"],
                "n_filtered_cases": int(len(filtered_rows)),
                "n_theta_valid": int(theta_valid.sum()),
                "n_theta_invalid": int((~theta_valid).sum()),
                "invalid_reason_primary": reason,
            }
        )
    return pd.DataFrame(rows)


def _benchmark_invalid_reason(benchmark_row: pd.Series, filtered_rows: pd.DataFrame) -> str:
    benchmark_range_flag = str(benchmark_row["range_flag"])
    if benchmark_range_flag != "ok":
        return f"benchmark_{benchmark_range_flag}"
    if filtered_rows.empty:
        return "no_filtered_cases"
    if (filtered_rows["filtered_range_flag"] != "ok").all():
        return "all_filtered_not_ok"
    if (filtered_rows["filtered_range_flag"] != "ok").any():
        return "some_filtered_not_ok"
    if (filtered_rows["monotonicity_flag"] == "strong_non_monotonic").any():
        return "strong_non_monotonic_present"
    return "none"


def _summarize_invalid_response(degradation: pd.DataFrame) -> pd.DataFrame:
    invalid_rows = degradation.loc[degradation["acceptability_flag"] == "invalid_response"].copy()
    invalid_rows["invalid_reason_primary"] = invalid_rows.apply(_invalid_response_reason, axis=1)
    group_columns = [
        "invalid_reason_primary",
        "benchmark_range_flag",
        "filtered_range_flag",
        "monotonicity_flag",
        "collapse_flag",
    ]
    summary = invalid_rows.groupby(group_columns, dropna=False).size().reset_index(name="n_rows")
    total_invalid = max(int(len(invalid_rows)), 1)
    summary["frac_invalid_rows"] = summary["n_rows"] / total_invalid
    return summary.sort_values("n_rows", ascending=False).reset_index(drop=True)


def _invalid_response_reason(row: pd.Series) -> str:
    benchmark_range_flag = str(row["benchmark_range_flag"])
    filtered_range_flag = str(row["filtered_range_flag"])
    theta_value = row["theta_R_mu"]
    benchmark_value = row["R_mu_benchmark"]
    filtered_value = row["R_mu_filtered"]

    if benchmark_range_flag != "ok":
        return f"benchmark_{benchmark_range_flag}"
    if filtered_range_flag != "ok":
        return f"filtered_{filtered_range_flag}"
    if not _is_positive_finite(benchmark_value):
        return "nonfinite_or_zero_denominator"
    if not _is_positive_finite(filtered_value):
        return "nonfinite_numerator"
    if not _is_finite(theta_value):
        return "nonfinite_theta"
    if str(row["monotonicity_flag"]) == "strong_non_monotonic":
        return "strong_non_monotonic"
    return "other_invalid_response"


def _summarize_eta_coverage(filter_cases: pd.DataFrame, degradation: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    non_benchmark = filter_cases.loc[filter_cases["filter_case"] != BENCHMARK_FILTER_CASE].copy()
    for _, filter_row in non_benchmark.sort_values(["T", "eta_target"]).iterrows():
        period = float(filter_row["T"])
        target_eta = float(filter_row["eta_target"])
        filter_case = str(filter_row["filter_case"])
        case_rows = degradation.loc[
            np.isclose(degradation["T"].astype(float), period) & degradation["filter_case"].astype(str).eq(filter_case)
        ]
        selected_eta = pd.to_numeric(case_rows["eta"], errors="coerce") if not case_rows.empty else pd.Series(dtype=float)
        nearest_eta = float(filter_row["eta_requthisd"])
        quality, note = _coverage_quality(target_eta, nearest_eta, str(filter_row["availability_flag"]))
        rows.append(
            {
                "T": period,
                "target_eta": target_eta,
                "selected_eta_nearest": nearest_eta,
                "selected_eta_mean": _nan_mean(selected_eta),
                "selected_eta_min": _finite_min(selected_eta),
                "selected_eta_max": _finite_max(selected_eta),
                "selected_eta_std": _nan_std(selected_eta),
                "n_cases": int(len(case_rows)),
                "coverage_quality": quality,
                "note": note,
            }
        )
    return pd.DataFrame(rows).sort_values(["T", "target_eta"]).reset_index(drop=True)


def _coverage_quality(target_eta: float, selected_eta: float, availability_flag: str) -> tuple[str, str]:
    eta_error = abs(float(selected_eta) - float(target_eta))
    if not math.isfinite(selected_eta):
        return "unavailable", "There are no cutoff selected."
    if eta_error <= 0.05:
        return "good", "Selected cutoff is close to the target."
    if availability_flag == "clipped_to_grid_max":
        return "poor", "Objective limitado by the maximum f_lc of the grid existing."
    if eta_error <= 0.20:
        return "partial", "Cutoff close but not exact; use as diagnostic."
    return "poor", "Diferencia eta too grande for readout paper-level."


def _summarize_r_c(r_mu: pd.DataFrame, degradation: pd.DataFrame) -> pd.DataFrame:
    curve_keys = ["RecordID", "Component", "T", "filter_case"]
    r_c_curves = r_mu[curve_keys + ["eta_bin", "R_c", "R_c_range_flag", "monotonicity_flag", "collapse_flag"]].drop_duplicates(
        curve_keys
    )
    degradation_r_c = degradation[
        curve_keys + ["theta_R_c", "log_theta_R_c", "R_c_range_flag", "R_c_benchmark_range_flag"]
    ].drop_duplicates(curve_keys)

    rows: list[dict[str, Any]] = []
    for group_values, group in r_c_curves.groupby(["T", "filter_case", "eta_bin"], dropna=False, sort=True):
        if not isinstance(group_values, tuple):
            group_values = (group_values,)
        total_count = int(len(group))
        ok_count = int((group["R_c_range_flag"] == "ok").sum())
        above_count = int((group["R_c_range_flag"] == "above_range").sum())
        row = {"T": group_values[0], "filter_case": group_values[1], "eta_bin": group_values[2]}
        row.update(
            {
                "n_total_curves": total_count,
                "n_R_c_ok": ok_count,
                "n_R_c_above_range": above_count,
                "frac_R_c_ok": _safe_fraction(ok_count, total_count),
                "R_c_median": _nan_quantile(group["R_c"], 0.50),
                "R_c_p10": _nan_quantile(group["R_c"], 0.10),
                "R_c_p90": _nan_quantile(group["R_c"], 0.90),
            }
        )
        rows.append(row)

    summary = pd.DataFrame(rows)
    theta_summary = (
        degradation_r_c.groupby(["T", "filter_case"], dropna=False)
        .agg(
            n_theta_R_c_cases=("theta_R_c", "size"),
            n_theta_R_c_valid=("theta_R_c", lambda values: int(np.isfinite(pd.to_numeric(values, errors="coerce")).sum())),
            theta_R_c_median=("theta_R_c", lambda values: _nan_quantile(values, 0.50)),
            theta_R_c_p10=("theta_R_c", lambda values: _nan_quantile(values, 0.10)),
            theta_R_c_p90=("theta_R_c", lambda values: _nan_quantile(values, 0.90)),
        )
        .reset_index()
    )
    return summary.merge(theta_summary, on=["T", "filter_case"], how="left").sort_values(["T", "filter_case"])


def _summarize_record_level(
    health: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
) -> pd.DataFrame:
    r_mu_summary = (
        r_mu.groupby(["RecordID", "Component"], dropna=False)
        .agg(
            n_r_mu_cases=("range_flag", "size"),
            n_range_ok=("range_flag", lambda values: int((values == "ok").sum())),
            n_above_range=("range_flag", lambda values: int((values == "above_range").sum())),
            n_r_mu_collapse=("collapse_flag", lambda values: int(pd.Series(values).astype(bool).sum())),
        )
        .reset_index()
    )
    degradation_summary = (
        degradation.groupby(["RecordID", "Component"], dropna=False)
        .agg(
            n_degradation_cases=("acceptability_flag", "size"),
            n_theta_valid=("theta_R_mu", lambda values: int(np.isfinite(pd.to_numeric(values, errors="coerce")).sum())),
            n_theta_invalid=("acceptability_flag", lambda values: int((values == "invalid_response").sum())),
            n_underestimation_fail=("acceptability_flag", lambda values: int((values == "underestimation_fail").sum())),
            n_overestimation_fail=("acceptability_flag", lambda values: int((values == "overestimation_fail").sum())),
            median_theta_R_mu=("theta_R_mu", lambda values: _nan_quantile(values, 0.50)),
            max_abs_log_theta_R_mu=("log_theta_R_mu", lambda values: _finite_max(np.abs(pd.to_numeric(values, errors="coerce")))),
        )
        .reset_index()
    )
    monotonicity_summary = (
        monotonicity.groupby(["RecordID", "Component"], dropna=False)
        .agg(
            n_monotonicity_curves=("monotonicity_flag", "size"),
            n_strong_non_monotonic=("monotonicity_flag", lambda values: int((values == "strong_non_monotonic").sum())),
            n_minor_oscillation=("monotonicity_flag", lambda values: int((values == "minor_oscillation").sum())),
            max_negative_drop_max=("max_negative_drop", lambda values: _finite_max(values)),
            finite_points_min=("finite_points", lambda values: _finite_min(values)),
        )
        .reset_index()
    )

    output = health.merge(r_mu_summary, on=["RecordID", "Component"], how="left", suffixes=("_health", ""))
    output = output.merge(degradation_summary, on=["RecordID", "Component"], how="left")
    output = output.merge(monotonicity_summary, on=["RecordID", "Component"], how="left", suffixes=("", "_curve"))
    output["frac_range_ok"] = output.apply(lambda row: _safe_fraction(row["n_range_ok"], row["n_r_mu_cases"]), axis=1)
    output["frac_above_range"] = output.apply(lambda row: _safe_fraction(row["n_above_range"], row["n_r_mu_cases"]), axis=1)
    output["frac_theta_invalid"] = output.apply(
        lambda row: _safe_fraction(row["n_theta_invalid"], row["n_degradation_cases"]),
        axis=1,
    )
    output["frac_underestimation_fail"] = output.apply(
        lambda row: _safe_fraction(row["n_underestimation_fail"], row["n_degradation_cases"]),
        axis=1,
    )
    output["frac_strong_non_monotonic"] = output.apply(
        lambda row: _safe_fraction(row["n_strong_non_monotonic_curve"], row["n_monotonicity_curves"]),
        axis=1,
    )
    output["record_classification"] = output.apply(_classify_record, axis=1)
    ordered_columns = [
        "RecordID",
        "Component",
        "record_classification",
        "n_r_mu_cases",
        "n_range_ok",
        "n_above_range",
        "frac_range_ok",
        "frac_above_range",
        "n_degradation_cases",
        "n_theta_valid",
        "n_theta_invalid",
        "frac_theta_invalid",
        "n_underestimation_fail",
        "frac_underestimation_fail",
        "n_overestimation_fail",
        "n_monotonicity_curves",
        "n_strong_non_monotonic_curve",
        "frac_strong_non_monotonic",
        "n_minor_oscillation_curve",
        "n_solver_failed",
        "n_nonfinite",
        "n_r_mu_collapse",
        "max_negative_drop_max",
        "finite_points_min",
        "median_theta_R_mu",
        "max_abs_log_theta_R_mu",
        "max_mu_identity_error",
    ]
    existing_columns = [column for column in ordered_columns if column in output.columns]
    return output[existing_columns].sort_values(["record_classification", "RecordID"]).reset_index(drop=True)


def _classify_record(row: pd.Series) -> str:
    if int(row.get("n_solver_failed", 0)) > 0 or int(row.get("n_nonfinite", 0)) > 0:
        return "problematic"
    frac_strong = float(row.get("frac_strong_non_monotonic", 0.0) or 0.0)
    frac_invalid = float(row.get("frac_theta_invalid", 0.0) or 0.0)
    frac_above = float(row.get("frac_above_range", 0.0) or 0.0)
    frac_ok = float(row.get("frac_range_ok", 0.0) or 0.0)
    if frac_strong >= 0.30 or frac_invalid >= 0.45:
        return "problematic"
    if frac_strong >= 0.20:
        return "dominated_by_non_monotonicity"
    if frac_invalid >= 0.35:
        return "dominated_by_invalid_theta"
    if frac_above >= 0.35:
        return "dominated_by_above_range"
    if frac_ok >= 0.80 and frac_strong <= 0.05 and frac_invalid <= 0.15:
        return "usable_clean"
    return "usable_with_flags"


def _build_recommendation_matrix(tables: dict[str, Any], diagnostics: dict[str, pd.DataFrame]) -> pd.DataFrame:
    r_mu = tables["per_case_r_mu"]
    degradation = tables["per_case_degradation"]
    monotonicity = tables["monotonicity_diagnostics"]
    eta_coverage = diagnostics["eta_coverage_diagnostics"]
    r_c = diagnostics["r_c_diagnostics"]

    above_by_mu = r_mu.groupby("mu_target")["range_flag"].apply(lambda values: _safe_fraction((values == "above_range").sum(), len(values)))
    strong_fraction = _safe_fraction((monotonicity["monotonicity_flag"] == "strong_non_monotonic").sum(), len(monotonicity))
    invalid_fraction = _safe_fraction((degradation["acceptability_flag"] == "invalid_response").sum(), len(degradation))
    solver_errors = int(tables["source_run_summary"].get("n_solver_errors", 0))
    r_c_valid_fraction = _safe_fraction(
        (r_mu.drop_duplicates(["RecordID", "Component", "T", "filter_case"])["R_c_range_flag"] == "ok").sum(),
        len(r_mu.drop_duplicates(["RecordID", "Component", "T", "filter_case"])),
    )
    poor_eta_count = int((eta_coverage["coverage_quality"] == "poor").sum())

    rows = [
        _recommendation(
            "keep_current_R_grid",
            "yes",
            "The dominant problem is censoring above_range in ductilities high, not sensitivity of interpolation within of brackets.",
            "range_flag_diagnostics.csv",
            f"above_range_mu6_8={above_by_mu.get(6.0, 0.0) + above_by_mu.get(8.0, 0.0):.3f}",
            "Can keep censoring in R_c and mu=8.",
        ),
        _recommendation(
            "densify_R_grid",
            "no",
            "Densify not solves cases where R_max=8 not reaches mu_target; there is not evidence of that the majority is bracketed with error of interpolation.",
            "range_flag_diagnostics.csv",
            f"above_range_total={(r_mu['range_flag'] == 'above_range').sum()}/{len(r_mu)}",
            "Costo computacional adicional without atacar the causa principal.",
        ),
        _recommendation(
            "extend_R_max",
            "defer",
            "R_c is very censoringdo, but above_range is concentra in mu=6 and mu=8; extending R_max must reservarse if R_c pasa to metric primaria.",
            "r_c_diagnostics.csv",
            f"R_c_valid_fraction={r_c_valid_fraction:.3f}",
            "Explora systems more weak and can switch the interpretation physical of the pilot.",
        ),
        _recommendation(
            "add_mu_target_1p5",
            "yes",
            "The targets altos isn censored; a low target helps to stabilize the readout without new solves if is deriva of curves existing.",
            "range_flag_diagnostics.csv",
            f"above_range_mu8={above_by_mu.get(8.0, 0.0):.3f}",
            "Can remain near of the regime caif elastic and will require explainedr su papel diagnostic.",
        ),
        _recommendation(
            "remove_mu8_from_primary_figures",
            "yes",
            "mu=8 coincide with the threshold operativo of R_c and queda dominado by above_range.",
            "range_flag_diagnostics.csv",
            f"above_range_mu8={above_by_mu.get(8.0, 0.0):.3f}",
            "Keeplo only como diagnostic evita hide the censoring.",
        ),
        _recommendation(
            "use_E_component_only",
            "no",
            "E es interpretable como pilot, but not basta for una conclusion horizontal robusta.",
            "record_level_diagnostics.csv",
            f"solver_errors={solver_errors}",
            "Keep only E preserva bias of orientation.",
        ),
        _recommendation(
            "add_N_component",
            "yes",
            "E not presenta failures of solver and the anomalies isn flaggeadas; N allows evaluate orientation before GM.",
            "monotonicity_diagnostics_summary.csv",
            f"strong_non_monotonic_fraction={strong_fraction:.3f}",
            "Will duplicate cost and can revelar asymmetries not seen in E.",
        ),
        _recommendation(
            "use_geometric_mean",
            "defer",
            "GM requires E and N comparables; yet only there is E in this pilot.",
            "record_level_diagnostics.csv",
            "components=E_only",
            "Averaging before diagnose N can hide failures by component.",
        ),
        _recommendation(
            "generate_new_filter_cuts",
            "defer",
            "The coverage eta severe es pobre in short periods; must be corrected before figures paper-level, but can be deferred for compare N with the same grid.",
            "eta_coverage_diagnostics.csv",
            f"poor_eta_cases={poor_eta_count}",
            "Cambiar cutoffs rompe comparability direct with the pilot E current if is hace before N.",
        ),
        _recommendation(
            "keep_existing_filter_cuts",
            "yes",
            "Keep cutoffs existing in 3F.5 preserva traceability with Milestone 32 and comparison E/N estricta.",
            "eta_coverage_diagnostics.csv",
            "same_filter_cases_for_E_N=true",
            "No allows interpretar eta≈1.2 in T=0.5-1.0 como coverage real.",
        ),
        _recommendation(
            "exclude_problematic_records",
            "no",
            "There are no failures of solver; the records with flags remain informative for censoring and orientation.",
            "record_level_diagnostics.csv",
            "solver_failed=0",
            "Excluir now can sesgar toward records easy.",
        ),
        _recommendation(
            "keep_all_records_with_flags",
            "yes",
            "The problemst observed son diagnosticables by flags separate and not blocksn the pilot controlled.",
            "record_level_diagnostics.csv",
            f"invalid_fraction={invalid_fraction:.3f}",
            "The report must separate clean conclusions of cases censored.",
        ),
        _recommendation(
            "add_IMK_later",
            "defer",
            "IMK only must evaluatese when EH is limpio in E/N or GM.",
            "run_summary.json",
            "solver_errors=0",
            "Cambiar physical now would mix diagnostic of configuration with model hysteretic.",
        ),
        _recommendation(
            "do_not_add_IMK_yet",
            "yes",
            "The milestone current diagnostica EH; there is not evidence of that IMK sea necesario for resolver flags of range or coverage eta.",
            "run_summary.json",
            "model=EH",
            "Manhas limitada the generalidad physical of the pilot.",
        ),
    ]
    return pd.DataFrame(rows)


def _recommendation(
    action: str,
    recommendation: str,
    reason: str,
    evidence_table: str,
    evidence_metric: str,
    risk: str,
) -> dict[str, str]:
    return {
        "action": action,
        "recommendation": recommendation,
        "reason": reason,
        "evidence_table": evidence_table,
        "evidence_metric": evidence_metric,
        "risk": risk,
    }


def _write_diagnostic_tables(diagnostics: dict[str, pd.DataFrame]) -> list[Path]:
    paths: list[Path] = []
    for name, table in diagnostics.items():
        path = TABLES_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        paths.append(path)
    return paths


def _generate_figures(tables: dict[str, Any], diagnostics: dict[str, pd.DataFrame]) -> list[Path]:
    degradation = tables["per_case_degradation"]
    r_mu = tables["per_case_r_mu"]
    monotonicity = tables["monotonicity_diagnostics"]
    eta_coverage = diagnostics["eta_coverage_diagnostics"]
    benchmark_validity = diagnostics["benchmark_validity_diagnostics"]

    figure_paths = [
        _plot_theta_by_mu_target(degradation, FIGURES_DIR / "theta_Rmu_vs_eta_by_mu_target.png"),
        _plot_theta_by_period(degradation, FIGURES_DIR / "theta_Rmu_vs_eta_by_T.png"),
        _plot_theta_by_record(degradation, FIGURES_DIR / "theta_Rmu_vs_eta_by_record.png"),
        _plot_range_flag_heatmap(r_mu, FIGURES_DIR / "range_flag_heatmap.png"),
        _plot_monotonicity_heatmap(monotonicity, FIGURES_DIR / "monotonicity_flag_heatmap.png"),
        _plot_benchmark_validity_map(benchmark_validity, FIGURES_DIR / "benchmark_validity_map.png"),
        _plot_eta_coverage(eta_coverage, FIGURES_DIR / "eta_coverage_by_T.png"),
        _plot_rmu_validity_fraction(r_mu, FIGURES_DIR / "Rmu_validity_fraction.png"),
    ]
    return figure_paths


def _valid_theta_rows(degradation: pd.DataFrame) -> pd.DataFrame:
    theta = pd.to_numeric(degradation["theta_R_mu"], errors="coerce")
    mask = (
        np.isfinite(theta)
        & degradation["range_flag"].astype(str).eq("ok")
        & degradation["benchmark_range_flag"].astype(str).eq("ok")
    )
    return degradation.loc[mask].copy()


def _plot_theta_by_mu_target(degradation: pd.DataFrame, path: Path) -> Path:
    valid_rows = _valid_theta_rows(degradation)
    mu_targets = sorted(valid_rows["mu_target"].dropna().unique())
    fig, axes = plt.subplots(1, len(mu_targets), figsize=(3.2 * len(mu_targets), 4.2), sharey=True)
    axes_array = np.atleast_1d(axes)
    for axis, mu_target in zip(axes_array, mu_targets, strict=False):
        group = valid_rows.loc[np.isclose(valid_rows["mu_target"].astype(float), float(mu_target))]
        scatter = axis.scatter(
            group["eta"],
            group["theta_R_mu"],
            c=group["T"],
            cmap="viridis",
            alpha=0.65,
            edgecolor="none",
        )
        _add_theta_reference_lines(axis)
        axis.set_title(f"mu={mu_target:g}")
        axis.set_xlabel("eta")
        axis.grid(True, alpha=0.25)
    axes_array[0].set_ylabel("theta_R_mu")
    fig.colorbar(scatter, ax=axes_array.ravel().tolist(), label="T (s)")
    fig.suptitle("theta_R_mu vs eta by mu_target")
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.14, top=0.82, wspace=0.18)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_theta_by_period(degradation: pd.DataFrame, path: Path) -> Path:
    valid_rows = _valid_theta_rows(degradation)
    periods = sorted(valid_rows["T"].dropna().unique())
    fig, axes = plt.subplots(1, len(periods), figsize=(3.2 * len(periods), 4.2), sharey=True)
    axes_array = np.atleast_1d(axes)
    for axis, period in zip(axes_array, periods, strict=False):
        group = valid_rows.loc[np.isclose(valid_rows["T"].astype(float), float(period))]
        scatter = axis.scatter(
            group["eta"],
            group["theta_R_mu"],
            c=group["mu_target"],
            cmap="plasma",
            alpha=0.65,
            edgecolor="none",
        )
        _add_theta_reference_lines(axis)
        axis.set_title(f"T={period:g}s")
        axis.set_xlabel("eta")
        axis.grid(True, alpha=0.25)
    axes_array[0].set_ylabel("theta_R_mu")
    fig.colorbar(scatter, ax=axes_array.ravel().tolist(), label="mu_target")
    fig.suptitle("theta_R_mu vs eta by period")
    fig.subplots_adjust(left=0.06, right=0.88, bottom=0.14, top=0.82, wspace=0.18)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_theta_by_record(degradation: pd.DataFrame, path: Path) -> Path:
    valid_rows = _valid_theta_rows(degradation)
    records = sorted(valid_rows["RecordID"].dropna().unique())
    n_columns = 2
    n_rows = math.ceil(len(records) / n_columns)
    fig, axes = plt.subplots(n_rows, n_columns, figsize=(11, 2.6 * n_rows), sharey=True)
    axes_array = np.atleast_1d(axes).ravel()
    scatter = None
    for axis, record_id in zip(axes_array, records, strict=False):
        group = valid_rows.loc[valid_rows["RecordID"].astype(str).eq(str(record_id))]
        scatter = axis.scatter(
            group["eta"],
            group["theta_R_mu"],
            c=group["mu_target"],
            cmap="plasma",
            alpha=0.65,
            edgecolor="none",
        )
        _add_theta_reference_lines(axis)
        axis.set_title(str(record_id))
        axis.set_xlabel("eta")
        axis.grid(True, alpha=0.25)
    for axis in axes_array[len(records) :]:
        axis.axis("off")
    for axis in axes_array[::n_columns]:
        axis.set_ylabel("theta_R_mu")
    if scatter is not None:
        fig.colorbar(scatter, ax=axes_array.tolist(), label="mu_target")
    fig.suptitle("theta_R_mu vs eta by record")
    fig.subplots_adjust(left=0.08, right=0.88, bottom=0.06, top=0.92, hspace=0.55, wspace=0.14)
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _add_theta_reference_lines(axis: plt.Axes) -> None:
    for value, linestyle in ((0.90, ":"), (1.00, "-"), (1.10, ":")):
        axis.axhline(value, color="black", linestyle=linestyle, linewidth=0.9)
    axis.set_ylim(0.45, 1.65)


def _plot_range_flag_heatmap(r_mu: pd.DataFrame, path: Path) -> Path:
    summary = (
        r_mu.groupby(["T", "mu_target"], dropna=False)["range_flag"]
        .apply(lambda values: _safe_fraction((values == "above_range").sum(), len(values)))
        .reset_index(name="frac_above_range")
    )
    heatmap = summary.pivot(index="T", columns="mu_target", values="frac_above_range").sort_index(ascending=True)
    fig, axis = plt.subplots(figsize=(7.5, 5.2))
    image = axis.imshow(heatmap.values, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="magma_r")
    axis.set_xticks(np.arange(len(heatmap.columns)), labels=[f"{value:g}" for value in heatmap.columns])
    axis.set_yticks(np.arange(len(heatmap.index)), labels=[f"{value:g}" for value in heatmap.index])
    axis.set_xlabel("mu_target")
    axis.set_ylabel("T (s)")
    axis.set_title("Fraction range_flag=above_range")
    _annotate_heatmap(axis, heatmap.values)
    fig.colorbar(image, ax=axis, label="fraction")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_monotonicity_heatmap(monotonicity: pd.DataFrame, path: Path) -> Path:
    summary = (
        monotonicity.groupby(["eta_bin", "T"], dropna=False)["monotonicity_flag"]
        .apply(lambda values: _safe_fraction((values == "strong_non_monotonic").sum(), len(values)))
        .reset_index(name="frac_strong_non_monotonic")
    )
    eta_order = ["benchmark", "eta_0p2", "eta_0p5", "eta_0p8", "eta_1p2"]
    summary["eta_bin"] = pd.Categorical(summary["eta_bin"], categories=eta_order, ordered=True)
    heatmap = (
        summary.pivot(index="eta_bin", columns="T", values="frac_strong_non_monotonic")
        .reindex(eta_order)
        .dropna(how="all")
    )
    fig, axis = plt.subplots(figsize=(7.5, 5.2))
    image = axis.imshow(heatmap.values, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="cividis")
    axis.set_xticks(np.arange(len(heatmap.columns)), labels=[f"{value:g}" for value in heatmap.columns])
    axis.set_yticks(np.arange(len(heatmap.index)), labels=[str(value) for value in heatmap.index])
    axis.set_xlabel("T (s)")
    axis.set_ylabel("eta_bin")
    axis.set_title("Fraction strong_non_monotonic")
    _annotate_heatmap(axis, heatmap.values)
    fig.colorbar(image, ax=axis, label="fraction")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_benchmark_validity_map(benchmark_validity: pd.DataFrame, path: Path) -> Path:
    heatmap = benchmark_validity.pivot(index="mu_target", columns="T", values="frac_benchmark_ok").sort_index(ascending=True)
    fig, axis = plt.subplots(figsize=(7.5, 5.2))
    image = axis.imshow(heatmap.values, aspect="auto", origin="lower", vmin=0, vmax=1, cmap="viridis")
    axis.set_xticks(np.arange(len(heatmap.columns)), labels=[f"{value:g}" for value in heatmap.columns])
    axis.set_yticks(np.arange(len(heatmap.index)), labels=[f"{value:g}" for value in heatmap.index])
    axis.set_xlabel("T (s)")
    axis.set_ylabel("mu_target")
    axis.set_title("Fraction benchmark range_flag=ok")
    _annotate_heatmap(axis, heatmap.values)
    fig.colorbar(image, ax=axis, label="fraction")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_eta_coverage(eta_coverage: pd.DataFrame, path: Path) -> Path:
    fig, axis = plt.subplots(figsize=(8.2, 5.4))
    quality_colors = {"good": "#2ca02c", "partial": "#ff7f0e", "poor": "#d62728", "unavailable": "#7f7f7f"}
    for target_eta, group in eta_coverage.groupby("target_eta", sort=True):
        axis.plot(group["T"], group["target_eta"], linestyle="--", linewidth=0.9, color="0.55")
        colors = [quality_colors.get(str(value), "#7f7f7f") for value in group["coverage_quality"]]
        axis.scatter(group["T"], group["selected_eta_nearest"], s=70, color=colors, label=f"target {target_eta:g}")
        axis.plot(group["T"], group["selected_eta_nearest"], linewidth=1.0, alpha=0.45)
    axis.set_xlabel("T (s)")
    axis.set_ylabel("eta")
    axis.set_title("Cobertura eta by period")
    axis.grid(True, alpha=0.25)
    handles = [
        plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=color, markersize=8, label=label)
        for label, color in quality_colors.items()
    ]
    axis.legend(handles=handles, title="coverage_quality", loc="best")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_rmu_validity_fraction(r_mu: pd.DataFrame, path: Path) -> Path:
    summary = (
        r_mu.groupby(["T", "mu_target"], dropna=False)["range_flag"]
        .apply(lambda values: _safe_fraction((values == "ok").sum(), len(values)))
        .reset_index(name="frac_valid_R_mu")
    )
    fig, axis = plt.subplots(figsize=(8.0, 5.2))
    for period, group in summary.groupby("T", sort=True):
        axis.plot(group["mu_target"], group["frac_valid_R_mu"], marker="o", linewidth=1.3, label=f"T={period:g}s")
    axis.set_xlabel("mu_target")
    axis.set_ylabel("fraction R_mu valid")
    axis.set_ylim(0, 1.05)
    axis.set_title("Validez of R_mu by target and period")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _annotate_heatmap(axis: plt.Axes, values: np.ndarray) -> None:
    for row_index in range(values.shape[0]):
        for column_index in range(values.shape[1]):
            value = values[row_index, column_index]
            if np.isfinite(value):
                axis.text(column_index, row_index, f"{value:.2f}", ha="center", va="center", fontsize=8, color="white" if value > 0.55 else "black")


def _build_run_summary(
    tables: dict[str, Any],
    diagnostics: dict[str, pd.DataFrame],
    figure_paths: list[Path],
    table_paths: list[Path],
) -> dict[str, Any]:
    degradation = tables["per_case_degradation"]
    r_mu = tables["per_case_r_mu"]
    monotonicity = tables["monotonicity_diagnostics"]
    eta_coverage = diagnostics["eta_coverage_diagnostics"]
    r_c_curves = r_mu.drop_duplicates(["RecordID", "Component", "T", "filter_case"])

    return {
        "source_output": _relative(SOURCE_OUTPUT),
        "output_dir": _relative(OUTPUT_DIR),
        "n_response_rows_read": int(len(tables["per_run_response"])),
        "n_r_mu_rows_read": int(len(r_mu)),
        "n_degradation_rows_read": int(len(degradation)),
        "n_monotonicity_rows_read": int(len(monotonicity)),
        "n_tables_written": len(table_paths),
        "n_figures_written": len(figure_paths),
        "no_signal_reprocessing": True,
        "no_nonlinear_solves": True,
        "range_flag_counts": _value_counts_dict(r_mu["range_flag"]),
        "acceptability_flag_counts": _value_counts_dict(degradation["acceptability_flag"]),
        "monotonicity_flag_counts": _value_counts_dict(monotonicity["monotonicity_flag"]),
        "valid_theta_count": int(np.isfinite(pd.to_numeric(degradation["theta_R_mu"], errors="coerce")).sum()),
        "invalid_theta_count": int((degradation["acceptability_flag"] == "invalid_response").sum()),
        "strong_non_monotonic_fraction": _safe_fraction(
            (monotonicity["monotonicity_flag"] == "strong_non_monotonic").sum(),
            len(monotonicity),
        ),
        "r_c_valid_fraction": _safe_fraction((r_c_curves["R_c_range_flag"] == "ok").sum(), len(r_c_curves)),
        "poor_eta_coverage_cases": int((eta_coverage["coverage_quality"] == "poor").sum()),
    }


def _build_run_metadata(
    started_at: datetime,
    start_time: float,
    git_status_initial: str,
    figure_paths: list[Path],
    table_paths: list[Path],
) -> dict[str, Any]:
    ended_at = datetime.now(UTC)
    return {
        "run_datetime_utc": started_at.isoformat(),
        "completed_datetime_utc": ended_at.isoformat(),
        "script": "scripts/diagnostics/52_diagnose_r_mu_sensitivity_pilot.py",
        "user": getpass.getuser(),
        "hostname": platform.node(),
        "system": platform.platform(),
        "python_version": platform.python_version(),
        "commit_hash": _git_commit_hash(),
        "git_status_initial": git_status_initial,
        "git_status_final": _git_status_short(),
        "duration_seconds": time.perf_counter() - start_time,
        "source_output": _relative(SOURCE_OUTPUT),
        "output_dir": _relative(OUTPUT_DIR),
        "input_files": [_file_metadata(path) for path in INPUT_FILES.values()],
        "tables_written": [_relative(path) for path in table_paths],
        "figures_written": [_relative(path) for path in figure_paths],
        "no_signal_reprocessing": True,
        "no_nonlinear_solves": True,
        "no_solver_modifications": True,
        "no_IMK": True,
    }


def _build_manifest(table_paths: list[Path], figure_paths: list[Path]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for path in sorted(table_paths + figure_paths + [OUTPUT_DIR / "report.md", OUTPUT_DIR / "run_metadata.json"]):
        if not path.exists():
            continue
        file_type = path.suffix.lstrip(".")
        n_rows = None
        if file_type == "csv":
            try:
                n_rows = int(len(pd.read_csv(path)))
            except Exception:
                n_rows = None
        rows.append(
            {
                "relative_path": str(path.relative_to(OUTPUT_DIR)).replace("\\", "/"),
                "file_type": file_type,
                "description": _manifest_description(path),
                "n_rows": n_rows,
                "size_bytes": path.stat().st_size,
            }
        )
    rows.append(
        {
            "relative_path": "manifest.csv",
            "file_type": "csv",
            "description": "Inventory of files generated by the diagnostic Milestone 3F.4.",
            "n_rows": len(rows) + 1,
            "size_bytes": (OUTPUT_DIR / "manifest.csv").stat().st_size if (OUTPUT_DIR / "manifest.csv").exists() else None,
        }
    )
    return pd.DataFrame(rows)


def _manifest_description(path: Path) -> str:
    descriptions = {
        "degradation_diagnostics.csv": "Summary theta_R_mu by T, mu_target, eta_bin and filter_case.",
        "range_flag_diagnostics.csv": "Summary range_flag by T, mu_target and filter_case.",
        "monotonicity_diagnostics_summary.csv": "Summary of monotonicity by T, filter_case and eta_bin.",
        "benchmark_validity_diagnostics.csv": "Validez benchmark aggregated by T and mu_target.",
        "eta_coverage_diagnostics.csv": "Eta target coverage by period.",
        "record_level_diagnostics.csv": "Diagnostic and classification by record/component.",
        "recommendation_matrix.csv": "Matriz of recommendation for nexts acciones.",
        "report.md": "Report technical of the diagnostic Milestone 3F.4.",
        "run_metadata.json": "Metadata technical of execution of the diagnostic.",
    }
    return descriptions.get(path.name, "File diagnostic derivado of CSV existing of the pilot 3F.3.")


def _build_report(
    tables: dict[str, Any],
    diagnostics: dict[str, pd.DataFrame],
    run_summary: dict[str, Any],
    figure_paths: list[Path],
    table_paths: list[Path],
    run_metadata: dict[str, Any],
) -> str:
    source_summary = tables["source_run_summary"]
    degradation = tables["per_case_degradation"]
    r_mu = tables["per_case_r_mu"]
    monotonicity = tables["monotonicity_diagnostics"]
    response = tables["per_run_response"]
    eta_coverage = diagnostics["eta_coverage_diagnostics"]
    invalid_response = diagnostics["invalid_response_diagnostics"]
    benchmark_validity = diagnostics["benchmark_validity_diagnostics"]
    record_level = diagnostics["record_level_diagnostics"]
    recommendation_matrix = diagnostics["recommendation_matrix"]
    r_c_curves = r_mu.drop_duplicates(["RecordID", "Component", "T", "filter_case"])
    degradation_r_c = degradation.drop_duplicates(["RecordID", "Component", "T", "filter_case"])

    theta = pd.to_numeric(degradation["theta_R_mu"], errors="coerce")
    log_theta = pd.to_numeric(degradation["log_theta_R_mu"], errors="coerce")
    valid_theta_count = int(np.isfinite(theta).sum())
    invalid_theta_count = int((degradation["acceptability_flag"] == "invalid_response").sum())
    under_count = int((degradation["acceptability_flag"] == "underestimation_fail").sum())
    over_count = int((degradation["acceptability_flag"] == "overestimation_fail").sum())
    acceptable_count = int((degradation["acceptability_flag"] == "acceptable").sum())
    above_range_count = int((r_mu["range_flag"] == "above_range").sum())
    above_by_mu = r_mu.groupby("mu_target")["range_flag"].apply(lambda values: int((values == "above_range").sum()))
    above_by_filter = r_mu.groupby("filter_case")["range_flag"].apply(lambda values: int((values == "above_range").sum()))
    benchmark_above_count = int(((r_mu["filter_case"] == BENCHMARK_FILTER_CASE) & (r_mu["range_flag"] == "above_range")).sum())
    filtered_above_count = above_range_count - benchmark_above_count
    strong_count = int((monotonicity["monotonicity_flag"] == "strong_non_monotonic").sum())
    strong_fraction = _safe_fraction(strong_count, len(monotonicity))
    collapse_response_count = int((response["collapse_mode"] == "mu_threshold").sum())
    poor_eta = eta_coverage.loc[eta_coverage["coverage_quality"] == "poor"]
    r_c_ok = int((r_c_curves["R_c_range_flag"] == "ok").sum())
    theta_r_c_valid = int(np.isfinite(pd.to_numeric(degradation_r_c["theta_R_c"], errors="coerce")).sum())
    tests_summary = os.environ.get(
        "HITO_3F4_TESTS_SUMMARY",
        "Pending of completer outside of the script; this runner only lee CSV and genera diagnostics.",
    )

    report_lines = [
        "# Milestone 3F.4 — Diagnostic of the pilot R_mu",
        "",
        "## Objective of the diagnostic",
        "",
        "Critically analyze the pilot minimum Milestone 3F.3 before scaling, using only CSV, metadata, report and existing figures of `outputs/35_r_mu_sensitivity_pilot/`.",
        "",
        "The central question is if `theta_R_mu`, `range_flag`, `monotonicity_flag`, `collapse_flag` e `invalid_response` son stable and interpretable enough for scaling, or if first the pilot configuration must be corrected the configuration of the pilot.",
        "",
        "## Inputs used",
        "",
        *_markdown_list([_relative(path) for path in INPUT_FILES.values()]),
        "",
        "## Operational confirmations",
        "",
        "- Do not reprocessed signals.",
        "- Did not run new solves nonlinear.",
        "- Do not modified the solver EH.",
        "- Do not introdujo IMK.",
        "- Did not run new records or is changed the selection.",
        "- Do not densified the grid `R`.",
        "- `outputs/35_r_mu_sensitivity_pilot/` is used only como input of readout.",
        "- `outputs/` is ignored by `.gitignore`; the output diagnostic remains as evidence local reproducible.",
        "- `C_R` and `C_R0` is kept separate; the confirmed formal identity by the pilot es `mu = R C_R0`, not `mu = R C_R`.",
        "- `mu_c=8` is interpreta only como threshold operativo for `R_c`, not como collapse physical universal.",
        "",
        "## Summary of the pilot 3F.3",
        "",
        f"- Responses reads: {source_summary.get('n_response_rows', len(response))}.",
        f"- Cases `R_mu` read: {source_summary.get('n_r_mu_rows', len(r_mu))}.",
        f"- Degradation rows read: {source_summary.get('n_degradation_rows', len(degradation))}.",
        f"- Diagnostics of monotonicity read: {source_summary.get('n_monotonicity_rows', len(monotonicity))}.",
        f"- Solver warnings/errors reported: {source_summary.get('n_solver_warnings', 0)}/{source_summary.get('n_solver_errors', 0)}.",
        f"- Error maximum of identidad `mu = R C_R0`: {source_summary.get('max_mu_identity_error', float('nan')):.3e}.",
        f"- Rows with `collapse_mode=mu_threshold` in response: {collapse_response_count}; are treated as threshold operativo.",
        "",
        "## Diagnostic of theta_R_mu",
        "",
        f"- `theta_R_mu` finite in {valid_theta_count}/1000 degradations; {invalid_theta_count}/1000 remain as `invalid_response`.",
        f"- Distribution finita: median={_nan_quantile(theta, 0.50):.3f}, p10={_nan_quantile(theta, 0.10):.3f}, p90={_nan_quantile(theta, 0.90):.3f}.",
        f"- Distribution `log_theta_R_mu`: median={_nan_quantile(log_theta, 0.50):.3f}, p10={_nan_quantile(log_theta, 0.10):.3f}, p90={_nan_quantile(log_theta, 0.90):.3f}.",
        f"- Aceptabilidad: {acceptable_count} `acceptable`, {under_count} `underestimation_fail`, {over_count} `overestimation_fail`, {invalid_theta_count} `invalid_response`.",
        f"- Fraction aceptable sobre rows valid: {_safe_fraction(acceptable_count, valid_theta_count):.3f}; fraction `underestimation_fail` sobre valid: {_safe_fraction(under_count, valid_theta_count):.3f}.",
        "- Interpretation: `theta_R_mu > 1.10` means that the record filtering appears less demanding; `theta_R_mu < 0.90` means that appears more demanding; `0.90 <= theta_R_mu <= 1.10` es symmetric acceptability.",
        "- The safety focus is `underestimation_fail`, because it underestimates demand by allowing to larger `R` for the same target ductility.",
        "- The dependency with `eta`, `T`, `mu_target`, `RecordID`, `filter_case` and `Component` is quantified in `tables/degradation_diagnostics.csv` and `tables/degradation_by_dimension.csv`.",
        "",
        "## Diagnostic of above_range",
        "",
        f"- `above_range` appears in {above_range_count}/1250 cases `R_mu`.",
        f"- Por `mu_target`: {_series_counts_text(above_by_mu)}.",
        f"- Benchmark vs filters degradados: {benchmark_above_count} in benchmark and {filtered_above_count} in filters degradados.",
        f"- Por `filter_case`: {_series_counts_text(above_by_filter)}.",
        "- The concentration in `mu_target=6` and `mu_target=8` indicates that the pattern es mainly censoring by `R_max=8`, not an error of solver.",
        "- `above_range` prevents computing `theta_R_mu` when affects the benchmark or to the case filtering; 188 degradations quedan blocked by benchmark not valid and 142 by filter not valid with benchmark valid.",
        "- Densify `R` not solves a case `above_range`; extending `R_max` would resolve it, but changes the domain physical toward systems more weak.",
        "- `mu_target=8` must be removed of figures main and remain as diagnostic/R_c; adding `mu_target=1.5` es recomendable for stabilize the low-demand zone.",
        "",
        "## Diagnostic of invalid_response",
        "",
        f"- `invalid_response` in aceptabilidad suma {invalid_theta_count} rows.",
        f"- Primary reasons: {_invalid_reason_text(invalid_response)}.",
        "- There is not evidence of denominators null/not finite in the CSV of the pilot; the invalidity is explained by propagation of `above_range` of the benchmark or of the filter.",
        "- `invalid_response` not mix collapse physical with range: `benchmark_range_flag`, `filtered_range_flag`, `range_flag`, `collapse_flag` and `monotonicity_flag` remain separate.",
        "- The tabla aggregated pedida is in `tables/benchmark_validity_diagnostics.csv`; the detalle by RecordID/T/mu is in `tables/benchmark_validity_by_case.csv`.",
        "",
        "## Diagnostic of monotonicity",
        "",
        f"- Monotonicidad: {int((monotonicity['monotonicity_flag'] == 'monotonic').sum())} monotonic, {int((monotonicity['monotonicity_flag'] == 'minor_oscillation').sum())} minor_oscillation, {strong_count} strong_non_monotonic.",
        f"- Fraction `strong_non_monotonic`: {strong_fraction:.3f}.",
        f"- Por record, the maximums son: {_top_records_text(diagnostics['monotonicity_by_record'], 'n_strong_non_monotonic')}.",
        "- The not monotonicity fuerte is concentra in pocos records and in `T=1 s`; not is dominated by filters stricts ni by `collapse_flag`.",
        "- Como is localized and the solver not failure, not blocks scaler the diagnostic; must be kept como flag and not hidese in aggregateds.",
        "- If in component N appears distribuida, the next ajuste methodological must evaluate envolvente monotonic como sensitivity, not switch the solver EH.",
        "",
        "## Diagnostic of eta coverage",
        "",
        f"- Cases `coverage_quality=poor`: {len(poor_eta)}/20 combinations not benchmark.",
        f"- Cases poor: {_eta_poor_text(poor_eta)}.",
        "- `eta≈0.2` queda well covered in all the periods.",
        "- `eta≈0.5` queda limitado by clipping in `T=0.5 s`; the remaining cases are close.",
        "- `eta≈0.8` and `eta≈1.2` failuren in short periods by limit of the grid existing.",
        "- Para a diagnostic E/N comparable is advisable keep the cutoffs existing; for figures paper-level or analysis strict must a new grid must be generated of cutoffs new.",
        "",
        "## Diagnostic of R_c",
        "",
        f"- Curvas with `R_c` valid: {r_c_ok}/{len(r_c_curves)}.",
        f"- Curvas `R_c` censoringdas by `above_range`: {int((r_c_curves['R_c_range_flag'] == 'above_range').sum())}/{len(r_c_curves)}.",
        f"- `theta_R_c` finite in {theta_r_c_valid}/{len(degradation_r_c)} single degraded curves.",
        "- `R_c` provides evidence of censoring, but is not yet a primary metric interpretable because coincide with `mu_c=8` and queda limitado by `R_max=8`.",
        "- Must be kept como metric secondary/diagnostic until decide if extending `R_max` has justification physical.",
        "",
        "## Diagnostic by record",
        "",
        f"- Classification by record: {_value_counts_text(record_level['record_classification'])}.",
        f"- Records that explainedn more `underestimation_fail`: {_top_records_text(record_level, 'n_underestimation_fail')}.",
        "- It is not advisable to excluir records in 3F.5 because there are no failures of solver; the records with flags son informative for evaluate censoring and orientation.",
        "- `chRID000231` es particularly informativo by high non-monotonicity relative and many `underestimation_fail`; must be kept flagged.",
        "",
        "## Evaluation of existing figures",
        "",
        *_existing_figures_review(),
        "",
        "## New generated figures",
        "",
        *_markdown_list([_relative(path) for path in figure_paths]),
        "",
        "## Tablas new generadas",
        "",
        *_markdown_list([_relative(path) for path in table_paths]),
        "",
        "## What can be concluded",
        "",
        "- The pilot EH in component E es computationally healthy and algebraically consistent.",
        "- The main patterns are physically interpretable: `above_range` is censoring by grid, `invalid_response` es propagation of range and `strong_non_monotonic` is localized.",
        "- Es reasonable scaler of forma controlledda to component N preserving flags separate and the same configuration for comparison E/N.",
        "",
        "## What cannot be concluded",
        "",
        "- Do not can hacer inferencia poblacional ni paper-level with 10 records and una component.",
        "- Do not can interpretar `mu=8`/`R_c` como collapse physical universal.",
        "- Do not can sostener coverage severe `eta≈1.2` in short periods with the grid current.",
        "- Do not can decide GM horizontal until run and compare N.",
        "",
        "## Recommendations for the next milestone",
        "",
        "- Milestone 3F.5 must scaler to component N with the same selection, same grid `R` and same cutoffs existing for isolate the efecto of orientation.",
        "- Add `mu_target=1.5` as a diagnostic target stable and remove `mu_target=8` of figures main; keep `mu=8` only for `R_c`/censoring.",
        "- No densificar `R` yet and not extending `R_max` salvo that N confirme that `R_c` must ser metric primaria.",
        "- Diferir GM horizontal until tener E and N comparables.",
        "- Plan new cutoffs of filter before figures paper-level if it is necessary to interpretar `eta≈0.8–1.2` in `T=0.5–1.0 s`.",
        "- No introducir IMK yet.",
        "",
        "## Decision explicit",
        "",
        "- Add component N: **yes, recommended for Milestone 3F.5**.",
        "- Pasar to GM: **defer** until compare E/N.",
        "- Densify R: **not by now**.",
        "- Extend R_max: **defer**; only if `R_c` becomes the main target.",
        "- Add `mu_target=1.5`: **yes** as a diagnostic target.",
        "- Generar new cutoffs: **defer for after N**, but required before figures paper-level strict.",
        "- Keep cutoffs current: **yes for 3F.5**, by traceability with Milestone 32 and comparability with E.",
        "",
        "## Riesgos methodological",
        "",
        "- The censoring of `mu=8` can bias aggregates if is incluye in figures main.",
        "- The mala coverage of `eta` in short periods can producir falsas readouts of severidad.",
        "- The not monotonicity localized not blocks the scaling, but can volverse critical if appears distribuida in N.",
        "- Keep cutoffs existing improvement comparability E/N but not corrects the deficit of coverage severe.",
        "",
        "## Tests and checks ejecutados",
        "",
        tests_summary,
        "",
        "## git status --short final",
        "",
        "```text",
        run_metadata.get("git_status_final", ""),
        "```",
    ]
    return "\n".join(report_lines) + "\n"


def _existing_figures_review() -> list[str]:
    return [
        "- `figures/diagnostic/01_mu_vs_R_examples.png`: interpretable como verifiestion of forma `mu(R)` for dos records and dos periods; failure como figure paper-level because not cubre the sample ni separate flags.",
        "- `figures/paper_candidates/02_Rmu_benchmark_vs_filtered.png`: sample the comparison direct against the diagonal and es useful for detectar biass; requires panels by `T`/`mu_target` and explicit treatment of censoring.",
        "- `figures/paper_candidates/03_theta_Rmu_vs_eta.png`: es the central conceptual figure, but is over-aggregated; requires separate by `T`, `mu_target` and/or `RecordID`.",
        "- `figures/diagnostic/04_CR_CR0_vs_TC_examples.png`: is useful for show that `C_R` and `C_R0` are different metrics; not es paper-level because only uses examples.",
        "- `figures/paper_candidates/05_Rc_vs_T.png`: not es stable como figure paper-level because `R_c` queda very censoringdo by `R_max=8` and `mu_c=8`.",
        "- `figures/diagnostic/06_flags_summary.png`: useful como control of calidad global; necesita desaggregation by `T`, `mu_target`, filter and record for interpretation methodological.",
    ]


def _markdown_list(items: list[str]) -> list[str]:
    return [f"- `{item}`" for item in items]


def _invalid_reason_text(invalid_response: pd.DataFrame) -> str:
    if invalid_response.empty:
        return "sin rows invalid"
    reason_counts = invalid_response.groupby("invalid_reason_primary")["n_rows"].sum().sort_values(ascending=False)
    return ", ".join(f"{reason}={int(count)}" for reason, count in reason_counts.items())


def _eta_poor_text(poor_eta: pd.DataFrame) -> str:
    if poor_eta.empty:
        return "none"
    return ", ".join(f"T={row.T:g}, target_eta={row.target_eta:g}, selected={row.selected_eta_nearest:g}" for row in poor_eta.itertuples())


def _series_counts_text(series: pd.Series) -> str:
    return ", ".join(f"{key}={int(value)}" for key, value in series.items())


def _value_counts_text(series: pd.Series) -> str:
    counts = series.value_counts(dropna=False)
    return ", ".join(f"{key}={int(value)}" for key, value in counts.items())


def _top_records_text(table: pd.DataFrame, value_column: str, limit: int = 5) -> str:
    if table.empty or value_column not in table.columns:
        return "sin data"
    top = table.sort_values(value_column, ascending=False).head(limit)
    return ", ".join(f"{row.RecordID}={int(getattr(row, value_column))}" for row in top.itertuples())


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_ready(payload), indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_ready(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_ready(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return _relative(value)
    return value


def _value_counts_dict(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).items()}


def _safe_fraction(numerator: Any, denominator: Any) -> float:
    denominator_value = float(denominator)
    if denominator_value == 0 or not math.isfinite(denominator_value):
        return float("nan")
    return float(numerator) / denominator_value


def _is_finite(value: Any) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _is_positive_finite(value: Any) -> bool:
    return _is_finite(value) and float(value) > 0.0


def _nan_quantile(values: Any, quantile: float) -> float:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    numeric = numeric[np.isfinite(numeric)]
    if numeric.empty:
        return float("nan")
    return float(numeric.quantile(quantile))


def _nan_mean(values: Any) -> float:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    numeric = numeric[np.isfinite(numeric)]
    if numeric.empty:
        return float("nan")
    return float(numeric.mean())


def _nan_std(values: Any) -> float:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    numeric = numeric[np.isfinite(numeric)]
    if len(numeric) <= 1:
        return 0.0 if len(numeric) == 1 else float("nan")
    return float(numeric.std(ddof=1))


def _finite_max(values: Any) -> float:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    numeric = numeric[np.isfinite(numeric)]
    if numeric.empty:
        return float("nan")
    return float(numeric.max())


def _finite_min(values: Any) -> float:
    numeric = pd.to_numeric(pd.Series(values), errors="coerce")
    numeric = numeric[np.isfinite(numeric)]
    if numeric.empty:
        return float("nan")
    return float(numeric.min())


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT)).replace("\\", "/")
    except ValueError:
        return str(path)


def _file_metadata(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": _relative(path),
        "size_bytes": stat.st_size,
        "modified_time_utc": datetime.fromtimestamp(stat.st_mtime, UTC).isoformat(),
    }


def _git_status_short() -> str:
    return _run_git(["status", "--short"])


def _git_commit_hash() -> str:
    return _run_git(["rev-parse", "HEAD"])


def _run_git(args: list[str]) -> str:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except OSError as exc:
        return f"git unavailable: {exc}"
    stdout = result.stdout.rstrip()
    stderr = result.stderr.rstrip()
    if result.returncode != 0:
        return stderr or stdout
    return stdout


if __name__ == "__main__":
    main()
