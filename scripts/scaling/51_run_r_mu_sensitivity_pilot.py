"""Milestone 3F.3: pilot minimum of metrics inversas R_mu with records reales."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import getpass
import json
import math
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
import yaml

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args
from filtering_effect.core.database.restrictions import load_restricted_record_ids
from filtering_effect.damiani_sensitivity.pilot_common import (
    build_degraded_signals as _build_common_degraded_signals,
    load_record_signals as _load_common_record_signals,
)
from filtering_effect.damiani_sensitivity.inverse_metrics import (
    compute_C_R,
    compute_C_R0,
    compute_acceptability,
    compute_mu,
    compute_mu_identity_error,
    compute_theta_R_c,
    compute_theta_R_mu,
    log_ratio,
    solve_R_c_from_grid,
    solve_R_mu_from_grid,
    validate_R_grid,
    yield_displacement_from_benchmark,
    yield_force_from_benchmark,
)
from filtering_effect.damiani_sensitivity.nonlinear_sdof import solve_bilinear_sdof_newmark
from filtering_effect.processing.response_spectra import compute_response_history_single_period


SOURCE_OUTPUT_32 = PROJECT_ROOT / "outputs" / "32_damiani_pilot_10_20_records_normalized_visuals"
SOURCE_SELECTION_DEFAULT = SOURCE_OUTPUT_32 / "selection" / "selected_records.csv"
SOURCE_FILTER_GRID_DEFAULT = SOURCE_OUTPUT_32 / "filter_grid" / "filter_grid.csv"
H5_BLOCKING_DEFAULT = PROJECT_ROOT / "outputs" / "25_hito_3e1_h5_inconsistency_inventory" / "h5_cutoff_blocking_cases.csv"
REVIEW_EXCLUSIONS_DEFAULT = (
    PROJECT_ROOT / "outputs" / "19_hito_3e_validation_closure" / "hito3e_records_excluded_or_requires_review.csv"
)
RUNNER_49_PATH = PROJECT_ROOT / "scripts" / "scaling" / "49_run_damiani_pilot_10_20_records_normalized_visuals.py"
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "35_r_mu_sensitivity_pilot"

T_LIST_DEFAULT = (0.5, 1.0, 2.0, 3.0, 4.0)
R_GRID_DEFAULT = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
MU_TARGETS_DEFAULT = (2.0, 3.0, 4.0, 6.0, 8.0)
ETA_TARGETS_DEFAULT = (0.2, 0.5, 0.8, 1.2)
ETA_TARGET_LABELS = {
    0.2: "eta_0p2_smooth",
    0.5: "eta_0p5_intermediate",
    0.8: "eta_0p8_classic",
    1.2: "eta_1p2_severe",
}
BENCHMARK_FILTER_CASE = "benchmark_T_C0"
HYSTERESIS_MODEL = "EH"
GRAVITY_CM_S2 = 980.665
FIGURE_DPI = 180
RANGE_FLAGS = {"ok", "below_range", "above_range", "invalid_response"}
COLLAPSE_MODES = {"none", "mu_threshold", "solver_failure", "nonfinite_response"}
MONOTONICITY_FLAGS = {"monotonic", "minor_oscillation", "strong_non_monotonic", "invalid_response"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-selection", type=Path, default=SOURCE_SELECTION_DEFAULT)
    parser.add_argument("--source-filter-grid", type=Path, default=SOURCE_FILTER_GRID_DEFAULT)
    parser.add_argument("--h5-blocking-cases", type=Path, default=H5_BLOCKING_DEFAULT)
    parser.add_argument("--review-exclusions", type=Path, default=REVIEW_EXCLUSIONS_DEFAULT)
    parser.add_argument("--runner-49", type=Path, default=RUNNER_49_PATH)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--n-records", type=int, default=10)
    parser.add_argument("--components", nargs="+", default=["E"])
    parser.add_argument("--periods", type=float, nargs="+", default=list(T_LIST_DEFAULT))
    parser.add_argument("--r-grid", type=float, nargs="+", default=list(R_GRID_DEFAULT))
    parser.add_argument("--mu-targets", type=float, nargs="+", default=list(MU_TARGETS_DEFAULT))
    parser.add_argument("--mu-c", type=float, default=8.0)
    parser.add_argument("--eta-targets", type=float, nargs="+", default=list(ETA_TARGETS_DEFAULT))
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--newton-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--newton-max-iterations", type=int, default=30)
    parser.add_argument("--identity-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--monotonicity-tol-abs", type=float, default=0.05)
    parser.add_argument("--monotonicity-tol-rel", type=float, default=0.02)
    parser.add_argument("--acceptability-tolerance", type=float, default=0.10)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    start_time = time.perf_counter()
    started_at_utc = datetime.now(UTC)
    git_status_initial = _git_status_short()
    args = parse_args()
    config = load_config_from_args(args)

    output_dir = _project_path(args.output_dir)
    dirs = _make_output_dirs(output_dir)
    source_selection_path = _project_path(args.source_selection)
    source_filter_grid_path = _project_path(args.source_filter_grid)
    h5_blocking_path = _project_path(args.h5_blocking_cases)
    review_exclusions_path = _project_path(args.review_exclusions)
    runner_49_path = _project_path(args.runner_49)
    if not runner_49_path.exists():
        raise FileNotFoundError(f"Runner 49 provenance path not found: {runner_49_path}")

    periods = np.asarray(args.periods, dtype=float)
    r_grid = validate_R_grid(np.asarray(args.r_grid, dtype=float))
    mu_targets = np.asarray(args.mu_targets, dtype=float)
    eta_targets = np.asarray(args.eta_targets, dtype=float)
    components = tuple(str(component).upper() for component in args.components)

    _validate_args(args, periods, r_grid, mu_targets, eta_targets, components)

    warnings: list[str] = []
    errors: list[str] = []
    selected_source = pd.read_csv(source_selection_path)
    source_filter_grid = pd.read_csv(source_filter_grid_path)
    restricted_ids = _load_restricted_record_ids([h5_blocking_path, review_exclusions_path])
    selected_records = _prepare_selected_records(
        selected_source,
        restricted_ids,
        n_records=int(args.n_records),
        components=components,
        source_selection_path=source_selection_path,
    )
    selected_records.to_csv(dirs["selection"] / "selected_records.csv", index=False)

    filter_selection = _build_filter_selection(source_filter_grid, periods, eta_targets)
    filter_selection.to_csv(dirs["selection"] / "selected_filter_cases.csv", index=False)

    effective_config = _build_effective_config(
        args=args,
        config=config,
        output_dir=output_dir,
        source_selection_path=source_selection_path,
        source_filter_grid_path=source_filter_grid_path,
        h5_blocking_path=h5_blocking_path,
        review_exclusions_path=review_exclusions_path,
        runner_49_path=runner_49_path,
        periods=periods,
        r_grid=r_grid,
        mu_targets=mu_targets,
        eta_targets=eta_targets,
        components=components,
        filter_selection=filter_selection,
    )
    _write_yaml(output_dir / "effective_config.yaml", effective_config)

    run_counters = {"elastic_solves": 0, "nonlinear_solves": 0, "solver_warnings": 0, "solver_errors": 0}
    response = _compute_response_table(
        records=selected_records,
        filter_grid=source_filter_grid,
        filter_selection=filter_selection,
        runner49=None,
        periods=periods,
        r_grid=r_grid,
        components=components,
        damping=float(args.damping),
        alpha=float(args.alpha),
        filter_order=int(args.filter_order),
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
        mu_c=float(args.mu_c),
        counters=run_counters,
        warnings=warnings,
    )
    response_path = dirs["response"] / "per_run_response.csv"
    response.to_csv(response_path, index=False)

    r_mu, monotonicity = _compute_inverse_tables(
        response,
        r_grid=r_grid,
        mu_targets=mu_targets,
        mu_c=float(args.mu_c),
    )
    r_mu_path = dirs["response"] / "per_case_r_mu.csv"
    monotonicity_path = dirs["response"] / "monotonicity_diagnostics.csv"
    r_mu.to_csv(r_mu_path, index=False)
    monotonicity.to_csv(monotonicity_path, index=False)

    degradation = _compute_degradation_table(
        r_mu,
        acceptability_tolerance=float(args.acceptability_tolerance),
        warnings=warnings,
    )
    degradation_path = dirs["response"] / "per_case_degradation.csv"
    degradation.to_csv(degradation_path, index=False)

    computational_health = _compute_health_by_record(response, r_mu, monotonicity, degradation)
    flags_summary = _compute_flags_summary(r_mu, degradation)
    computational_health.to_csv(dirs["quality"] / "computational_health_by_record.csv", index=False)
    flags_summary.to_csv(dirs["quality"] / "flags_summary.csv", index=False)

    _run_internal_validations(
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        identity_tolerance=float(args.identity_tolerance),
        warnings=warnings,
    )
    warnings[:] = list(dict.fromkeys(warnings))

    figure_paths = _generate_figures(
        dirs=dirs,
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
    )

    elapsed_seconds = time.perf_counter() - start_time
    summary = _build_run_summary(
        selected_records=selected_records,
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        computational_health=computational_health,
        flags_summary=flags_summary,
        figure_paths=figure_paths,
        run_counters=run_counters,
        warnings=warnings,
        errors=errors,
        elapsed_seconds=elapsed_seconds,
    )
    _write_json(output_dir / "run_summary.json", summary)

    git_status_final = _git_status_short()
    metadata = _build_run_metadata(
        started_at_utc=started_at_utc,
        elapsed_seconds=elapsed_seconds,
        git_status_initial=git_status_initial,
        git_status_final=git_status_final,
        input_paths=[source_selection_path, source_filter_grid_path, h5_blocking_path, review_exclusions_path, runner_49_path],
        selected_records=selected_records,
        run_counters=run_counters,
        warnings=warnings,
        errors=errors,
    )
    _write_json(output_dir / "run_metadata.json", metadata)
    _write_report(
        output_dir / "report.md",
        selected_records=selected_records,
        filter_selection=filter_selection,
        summary=summary,
        warnings=warnings,
        source_selection_path=source_selection_path,
        source_filter_grid_path=source_filter_grid_path,
        runner_49_path=runner_49_path,
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        flags_summary=flags_summary,
        git_status_final=git_status_final,
    )
    _write_manifest(output_dir / "manifest.csv", output_dir)
    print(f"Done. Milestone 3F.3 outputs written to: {output_dir}")
    if warnings:
        print("Warnings:")
        for warning in warnings:
            print(f"- {warning}")


def _project_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _make_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "selection": output_dir / "selection",
        "response": output_dir / "response",
        "quality": output_dir / "quality",
        "figures_diagnostic": output_dir / "figures" / "diagnostic",
        "figures_paper": output_dir / "figures" / "paper_candidates",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _validate_args(
    args: argparse.Namespace,
    periods: np.ndarray,
    r_grid: np.ndarray,
    mu_targets: np.ndarray,
    eta_targets: np.ndarray,
    components: tuple[str, ...],
) -> None:
    if not (10 <= int(args.n_records) <= 20):
        raise ValueError("--n-records must be between 10 and 20 for this pilot.")
    if periods.ndim != 1 or periods.size == 0 or not np.all(np.isfinite(periods)) or np.any(periods <= 0.0):
        raise ValueError("--periods must contain positive finite values.")
    if mu_targets.ndim != 1 or mu_targets.size == 0 or not np.all(np.isfinite(mu_targets)):
        raise ValueError("--mu-targets must contain finite values.")
    if eta_targets.ndim != 1 or eta_targets.size == 0 or not np.all(np.isfinite(eta_targets)) or np.any(eta_targets <= 0.0):
        raise ValueError("--eta-targets must contain positive finite values.")
    if not np.any(np.isclose(r_grid, 1.0, rtol=0.0, atol=1.0e-12)):
        raise ValueError("R=1.0 must be included in --r-grid.")
    if not components or any(component not in {"E", "N"} for component in components):
        raise ValueError("This pilot only supports horizontal components E and/or N.")
    for name in ["mu_c", "damping", "alpha", "identity_tolerance", "acceptability_tolerance"]:
        value = float(getattr(args, name))
        if not math.isfinite(value):
            raise ValueError(f"--{name.replace('_', '-')} must be finite.")
    if float(args.mu_c) <= 0.0:
        raise ValueError("--mu-c must be positive.")
    if not (0.0 <= float(args.damping) < 1.0):
        raise ValueError("--damping must satisfy 0 <= damping < 1.")
    if not (0.0 <= float(args.acceptability_tolerance) < 1.0):
        raise ValueError("--acceptability-tolerance must satisfy 0 <= tolerance < 1.")


def _load_restricted_record_ids(paths: list[Path]) -> set[str]:
    return load_restricted_record_ids(paths, allow_missing=False)


def _prepare_selected_records(
    source: pd.DataFrame,
    restricted_ids: set[str],
    *,
    n_records: int,
    components: tuple[str, ...],
    source_selection_path: Path,
) -> pd.DataFrame:
    if "selection_rank" not in source or "RecordID" not in source:
        raise ValueError("Source selection must contain selection_rank and RecordID.")
    source = source.copy()
    source["selection_rank"] = pd.to_numeric(source["selection_rank"], errors="coerce")
    source = source.sort_values(["selection_rank", "RecordID"], kind="mergesort").head(int(n_records)).reset_index(drop=True)
    missing_columns = [column for column in ["h5_path", "f_lc_H", "T_C_H"] if column not in source]
    if missing_columns:
        raise ValueError(f"Source selection lacks required Damiani columns: {missing_columns}")

    rows: list[dict[str, Any]] = []
    for _, row in source.iterrows():
        restricted_flag = str(row["RecordID"]) in restricted_ids
        for component in components:
            rows.append(
                {
                    "RecordID": row.get("RecordID"),
                    "EventID": row.get("EventID"),
                    "StationID": row.get("StationID"),
                    "Component": component,
                    "TectonicType": row.get("TectonicType"),
                    "Mw": _finite_or_nan(row.get("Mw")),
                    "Rhyp_km": _finite_or_nan(row.get("Rhyp_km_")),
                    "Rrup_km": _finite_or_nan(row.get("Rrup_km_")),
                    "Vs30_m_s": _finite_or_nan(row.get("StationVs30_m_s")),
                    "source_selection": _relative_to_project(source_selection_path),
                    "selection_rank": int(row.get("selection_rank")),
                    "selection_reason": "Reused first N records from Milestone 32 restricted Damiani pilot selection.",
                    "restricted_flag": bool(restricted_flag),
                    "rank_initial": row.get("rank_initial"),
                    "rank_final": row.get("rank_final"),
                    "PGA_Hmax": _finite_or_nan(row.get("PGA_Hmax")),
                    "PGV_Hmax": _finite_or_nan(row.get("PGV_Hmax")),
                    "f_lc_H": _finite_or_nan(row.get("f_lc_H")),
                    "T_C_H": _finite_or_nan(row.get("T_C_H")),
                    "sampling_rate_hz": _finite_or_nan(row.get("sampling_rate_hz")),
                    "dt_h5": _finite_or_nan(row.get("dt_h5")),
                    "h5_path": row.get("h5_path"),
                    "h5_filename": row.get("h5_filename"),
                    "quality_status": row.get("quality_status"),
                    "quality_reject_reason": row.get("quality_reject_reason"),
                }
            )
    selected = pd.DataFrame(rows)
    if selected["restricted_flag"].any():
        blocked = selected.loc[selected["restricted_flag"], "RecordID"].astype(str).unique().tolist()
        raise ValueError(f"Selected records include restricted RecordID values: {blocked}")
    return selected


def _build_filter_selection(filter_grid: pd.DataFrame, periods: np.ndarray, eta_targets: np.ndarray) -> pd.DataFrame:
    required = {"case_id", "f_lc", "T_C"}
    missing = required - set(filter_grid.columns)
    if missing:
        raise ValueError(f"Source filter grid missing columns: {sorted(missing)}")
    grid = filter_grid.copy()
    grid["f_lc"] = pd.to_numeric(grid["f_lc"], errors="coerce")
    grid["T_C"] = pd.to_numeric(grid["T_C"], errors="coerce")
    grid = grid.dropna(subset=["case_id", "f_lc", "T_C"]).sort_values("f_lc").reset_index(drop=True)
    if grid.empty:
        raise ValueError("Source filter grid has not finite f_lc/T_C rows.")
    benchmark = grid.iloc[0]
    grid_min = float(grid["f_lc"].min())
    grid_max = float(grid["f_lc"].max())

    rows: list[dict[str, Any]] = []
    for period in periods:
        period_value = float(period)
        rows.append(
            {
                "T": period_value,
                "filter_case": BENCHMARK_FILTER_CASE,
                "eta_target": 0.0,
                "target_f_lc": math.nan,
                "case_id": benchmark["case_id"],
                "f_lc": float(benchmark["f_lc"]),
                "T_C_requthisd": float(benchmark["T_C"]),
                "selection_method": "benchmark_minimum_existing_f_lc",
                "availability_flag": "benchmark",
                "nearest_abs_f_lc_error": 0.0,
                "eta_requthisd": float(benchmark["f_lc"]) * period_value,
            }
        )
        for eta_target in eta_targets:
            target_f_lc = float(eta_target) / period_value
            nearest_index = (grid["f_lc"] - target_f_lc).abs().idxmin()
            nearest = grid.loc[nearest_index]
            availability = "nearest_existing_cut"
            if target_f_lc > grid_max + 1.0e-12:
                availability = "clipped_to_grid_max"
            elif target_f_lc < grid_min - 1.0e-12:
                availability = "clipped_to_grid_min"
            elif math.isclose(float(nearest["f_lc"]), target_f_lc, rel_tol=0.0, abs_tol=1.0e-12):
                availability = "exact_existing_cut"
            rows.append(
                {
                    "T": period_value,
                    "filter_case": _eta_filter_case(float(eta_target)),
                    "eta_target": float(eta_target),
                    "target_f_lc": target_f_lc,
                    "case_id": nearest["case_id"],
                    "f_lc": float(nearest["f_lc"]),
                    "T_C_requthisd": float(nearest["T_C"]),
                    "selection_method": "nearest_existing_output32_filter_grid_by_period",
                    "availability_flag": availability,
                    "nearest_abs_f_lc_error": abs(float(nearest["f_lc"]) - target_f_lc),
                    "eta_requthisd": float(nearest["f_lc"]) * period_value,
                }
            )
    return pd.DataFrame(rows)


def _eta_filter_case(eta_target: float) -> str:
    for key, label in ETA_TARGET_LABELS.items():
        if math.isclose(float(key), float(eta_target), rel_tol=0.0, abs_tol=1.0e-12):
            return label
    return f"eta_{_slug_float(float(eta_target))}"


def _compute_response_table(
    *,
    records: pd.DataFrame,
    filter_grid: pd.DataFrame,
    filter_selection: pd.DataFrame,
    runner49: Any,
    periods: np.ndarray,
    r_grid: np.ndarray,
    components: tuple[str, ...],
    damping: float,
    alpha: float,
    filter_order: int,
    newton_tolerance: float,
    newton_max_iterations: int,
    mu_c: float,
    counters: dict[str, int],
    warnings: list[str],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    unique_records = records.drop_duplicates("RecordID").sort_values("selection_rank")
    selected_case_ids = set(filter_selection["case_id"].astype(str))
    filter_grid_subset = filter_grid.loc[filter_grid["case_id"].astype(str).isin(selected_case_ids)].copy()
    if filter_grid_subset.empty:
        raise ValueError("No filter grid cases selected.")

    total_records = len(unique_records)
    for record_index, (_, record_row) in enumerate(unique_records.iterrows(), start=1):
        record = record_row.to_dict()
        record_id = str(record["RecordID"])
        print(f"[{record_index}/{total_records}] Computing inverse response for {record_id}...")
        try:
            signals = _load_common_record_signals(record)
            degraded = _build_common_degraded_signals(
                signals,
                filter_grid_subset,
                filter_order=int(filter_order),
                case_column="case_id",
                base_flc=_finite_or_nan(record.get("f_lc_H")),
                relative_to_base=True,
                extra_bool_columns=("is_pilot_point", "is_dense_grid_point"),
                include_effective_fields=True,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.append(f"{record_id}: signal loading/degradation failed: {exc}")
            rows.extend(
                _signal_failure_rows(
                    record,
                    filter_selection,
                    periods,
                    r_grid,
                    components,
                    damping,
                    alpha,
                    mu_c,
                    str(exc),
                )
            )
            continue

        for component in components:
            if component not in degraded:
                warnings.append(f"{record_id} {component}: degraded signal missing.")
                continue
            for period in periods:
                period_value = float(period)
                period_selection = filter_selection.loc[np.isclose(filter_selection["T"].astype(float), period_value)].copy()
                benchmark_spec = period_selection.loc[period_selection["filter_case"] == BENCHMARK_FILTER_CASE]
                if len(benchmark_spec) != 1:
                    raise ValueError(f"{record_id} {component} T={period_value:g}: missing or ambiguous benchmark T_C0.")
                benchmark_signal = degraded[component][str(benchmark_spec.iloc[0]["case_id"])]
                benchmark_elastic = compute_response_history_single_period(
                    benchmark_signal["time"],
                    benchmark_signal["acc"],
                    period_value,
                    damping=damping,
                )
                counters["elastic_solves"] += 1
                u_e_max_benchmark = float(benchmark_elastic.max_relative_displacement)
                if not (math.isfinite(u_e_max_benchmark) and u_e_max_benchmark > 0.0):
                    raise ValueError(f"{record_id} {component} T={period_value:g}: missing finite u_e_max_benchmark.")
                k0 = (2.0 * math.pi / period_value) ** 2
                f_e_max_benchmark = k0 * u_e_max_benchmark

                elastic_by_case: dict[str, Any] = {str(benchmark_spec.iloc[0]["case_id"]): benchmark_elastic}
                for _, filter_spec in period_selection.iterrows():
                    case_id = str(filter_spec["case_id"])
                    signal = degraded[component][case_id]
                    if case_id in elastic_by_case:
                        elastic_history = elastic_by_case[case_id]
                    else:
                        elastic_history = compute_response_history_single_period(
                            signal["time"],
                            signal["acc"],
                            period_value,
                            damping=damping,
                        )
                        elastic_by_case[case_id] = elastic_history
                        counters["elastic_solves"] += 1
                    u_e_max_filtered = float(elastic_history.max_relative_displacement)

                    for r_value in r_grid:
                        row = _response_row_for_r(
                            record=record,
                            component=component,
                            period=period_value,
                            filter_spec=filter_spec,
                            signal=signal,
                            elastic_history=elastic_history,
                            u_e_max_filtered=u_e_max_filtered,
                            u_e_max_benchmark=u_e_max_benchmark,
                            f_e_max_benchmark=f_e_max_benchmark,
                            k0=k0,
                            r_value=float(r_value),
                            damping=damping,
                            alpha=alpha,
                            newton_tolerance=newton_tolerance,
                            newton_max_iterations=newton_max_iterations,
                            mu_c=mu_c,
                            counters=counters,
                        )
                        rows.append(row)
    response = pd.DataFrame(rows)
    if response.empty:
        raise ValueError("Response table is empty; not pilot rows were computed.")
    return response.sort_values(["RecordID", "Component", "T", "filter_case", "R"]).reset_index(drop=True)


def _response_row_for_r(
    *,
    record: dict[str, Any],
    component: str,
    period: float,
    filter_spec: pd.Series,
    signal: dict[str, Any],
    elastic_history: Any,
    u_e_max_filtered: float,
    u_e_max_benchmark: float,
    f_e_max_benchmark: float,
    k0: float,
    r_value: float,
    damping: float,
    alpha: float,
    newton_tolerance: float,
    newton_max_iterations: int,
    mu_c: float,
    counters: dict[str, int],
) -> dict[str, Any]:
    u_y = float(yield_displacement_from_benchmark(u_e_max_benchmark, r_value))
    f_y = float(yield_force_from_benchmark(f_e_max_benchmark, r_value))
    solver_status = "ok"
    solver_warning = ""
    converged = True
    iterations_max = 0
    u_max = math.nan
    u_res = math.nan

    if math.isclose(r_value, 1.0, rel_tol=0.0, abs_tol=1.0e-12):
        u_max = float(elastic_history.max_relative_displacement)
        u_res = _last_finite(elastic_history.relative_displacement)
    else:
        try:
            result = solve_bilinear_sdof_newmark(
                signal["acc"],
                float(signal["dt"]),
                period=period,
                xi=damping,
                alpha=alpha,
                fy=f_y,
                dy=u_y,
                mass=1.0,
                newton_tolerance=newton_tolerance,
                newton_max_iterations=newton_max_iterations,
            )
            counters["nonlinear_solves"] += 1
            u_max = float(result.max_relative_displacement)
            u_res = _last_finite(result.relative_displacement)
            converged = bool(result.converged)
            iterations_max = int(result.max_iterations)
            solver_warning = str(result.warning or "")
            if not converged:
                solver_status = "failed"
                counters["solver_errors"] += 1
            elif solver_warning:
                solver_status = "warning"
                counters["solver_warnings"] += 1
        except Exception as exc:  # noqa: BLE001
            counters["nonlinear_solves"] += 1
            counters["solver_errors"] += 1
            solver_status = "failed"
            converged = False
            solver_warning = f"solver_exception: {exc}"

    mu = float(compute_mu(u_max, u_y))
    c_r = float(compute_C_R(u_max, u_e_max_filtered))
    c_r0 = float(compute_C_R0(u_max, u_e_max_benchmark))
    identity_error = float(compute_mu_identity_error(mu, r_value, c_r0))
    collapse_mode = _collapse_mode(
        mu=mu,
        solver_status=solver_status,
        values=[u_max, u_res, u_e_max_filtered, u_e_max_benchmark, u_y, c_r, c_r0],
        mu_c=mu_c,
    )
    collapse_flag = collapse_mode != "none"
    effective_f_lc = float(signal["effective_f_lc"])
    effective_t_c = 1.0 / effective_f_lc if effective_f_lc > 0.0 else math.nan
    warning_flags = _warning_flags(
        solver_status=solver_status,
        solver_warning=solver_warning,
        identity_error=identity_error,
        collapse_mode=collapse_mode,
    )
    source_signal = (
        "benchmark_H5_processed"
        if not bool(signal["additional_highpass_applied"])
        else "damiani_runner49_additional_highpass_from_H5_processed"
    )
    return {
        "RecordID": record["RecordID"],
        "EventID": record.get("EventID"),
        "StationID": record.get("StationID"),
        "Component": component,
        "TectonicType": record.get("TectonicType"),
        "Mw": _finite_or_nan(record.get("Mw")),
        "Rhyp_km": _finite_or_nan(record.get("Rhyp_km")),
        "Rrup_km": _finite_or_nan(record.get("Rrup_km")),
        "Vs30_m_s": _finite_or_nan(record.get("Vs30_m_s")),
        "T": period,
        "damping": damping,
        "hysteresis_model": HYSTERESIS_MODEL,
        "filter_case": filter_spec["filter_case"],
        "case_id": filter_spec["case_id"],
        "T_C": effective_t_c,
        "f_lc": float(filter_spec["f_lc"]),
        "effective_f_lc": effective_f_lc,
        "eta": effective_f_lc * period,
        "R": _clean_number(r_value),
        "F_y": f_y,
        "u_y": u_y,
        "u_max": u_max,
        "u_res": u_res,
        "u_e_max": u_e_max_filtered,
        "u_e_max_benchmark": u_e_max_benchmark,
        "mu": mu,
        "C_R": c_r,
        "C_R0": c_r0,
        "mu_identity_error": identity_error,
        "collapse_flag": bool(collapse_flag),
        "collapse_mode": collapse_mode,
        "collapse_threshold_mu": mu_c,
        "solver_status": solver_status,
        "solver_warning": solver_warning,
        "warning_flags": warning_flags,
        "converged": bool(converged),
        "iterations_max": int(iterations_max),
        "source_signal": source_signal,
        "strength_reference": "benchmark_T_C0",
        "u_y_definition": "u_e_max_benchmark_over_R",
        "alpha": alpha,
        "filter_selection_method": filter_spec["selection_method"],
        "eta_target": float(filter_spec["eta_target"]),
        "target_f_lc": _finite_or_nan(filter_spec["target_f_lc"]),
        "filter_availability_flag": filter_spec["availability_flag"],
    }


def _signal_failure_rows(
    record: dict[str, Any],
    filter_selection: pd.DataFrame,
    periods: np.ndarray,
    r_grid: np.ndarray,
    components: tuple[str, ...],
    damping: float,
    alpha: float,
    mu_c: float,
    warning: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for component in components:
        for period in periods:
            period_selection = filter_selection.loc[np.isclose(filter_selection["T"].astype(float), float(period))]
            for _, filter_spec in period_selection.iterrows():
                for r_value in r_grid:
                    rows.append(
                        {
                            "RecordID": record.get("RecordID"),
                            "EventID": record.get("EventID"),
                            "StationID": record.get("StationID"),
                            "Component": component,
                            "TectonicType": record.get("TectonicType"),
                            "Mw": _finite_or_nan(record.get("Mw")),
                            "Rhyp_km": _finite_or_nan(record.get("Rhyp_km")),
                            "Rrup_km": _finite_or_nan(record.get("Rrup_km")),
                            "Vs30_m_s": _finite_or_nan(record.get("Vs30_m_s")),
                            "T": float(period),
                            "damping": damping,
                            "hysteresis_model": HYSTERESIS_MODEL,
                            "filter_case": filter_spec["filter_case"],
                            "case_id": filter_spec["case_id"],
                            "T_C": math.nan,
                            "f_lc": float(filter_spec["f_lc"]),
                            "effective_f_lc": math.nan,
                            "eta": math.nan,
                            "R": _clean_number(float(r_value)),
                            "F_y": math.nan,
                            "u_y": math.nan,
                            "u_max": math.nan,
                            "u_res": math.nan,
                            "u_e_max": math.nan,
                            "u_e_max_benchmark": math.nan,
                            "mu": math.nan,
                            "C_R": math.nan,
                            "C_R0": math.nan,
                            "mu_identity_error": math.nan,
                            "collapse_flag": True,
                            "collapse_mode": "solver_failure",
                            "collapse_threshold_mu": mu_c,
                            "solver_status": "failed",
                            "solver_warning": warning,
                            "warning_flags": "signal_failure;solver_failure",
                            "converged": False,
                            "iterations_max": 0,
                            "source_signal": "unavailable",
                            "strength_reference": "benchmark_T_C0",
                            "u_y_definition": "u_e_max_benchmark_over_R",
                            "alpha": alpha,
                            "filter_selection_method": filter_spec["selection_method"],
                            "eta_target": float(filter_spec["eta_target"]),
                            "target_f_lc": _finite_or_nan(filter_spec["target_f_lc"]),
                            "filter_availability_flag": filter_spec["availability_flag"],
                        }
                    )
    return rows


def _compute_inverse_tables(
    response: pd.DataFrame,
    *,
    r_grid: np.ndarray,
    mu_targets: np.ndarray,
    mu_c: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    r_mu_rows: list[dict[str, Any]] = []
    monotonicity_rows: list[dict[str, Any]] = []
    group_columns = ["RecordID", "Component", "T", "hysteresis_model", "filter_case", "case_id", "T_C", "f_lc", "eta"]
    for keys, group in response.groupby(group_columns, dropna=False, sort=True):
        key = dict(zip(group_columns, keys, strict=True))
        group = group.sort_values("R")
        r_values = group["R"].astype(float).to_numpy()
        mu_values = group["mu"].astype(float).to_numpy()
        r_c_result = solve_R_c_from_grid(r_values, mu_values, mu_c=mu_c)
        group_collapse_flag = bool(group["collapse_flag"].astype(bool).any())
        group_collapse_mode = _aggregate_collapse_mode(group["collapse_mode"])
        solver_status = _aggregate_solver_status(group["solver_status"])
        warning_flags = _join_flags(group["warning_flags"])
        diagnostics_for_targets = {float(target): _count_crossings(r_values, mu_values, float(target)) for target in mu_targets}
        finite_mask = np.isfinite(mu_values)
        if finite_mask.any():
            finite_mu = mu_values[finite_mask]
            finite_r = r_values[finite_mask]
            mu_min = float(np.min(finite_mu))
            mu_max = float(np.max(finite_mu))
            r_at_mu_min = float(finite_r[int(np.argmin(finite_mu))])
            r_at_mu_max = float(finite_r[int(np.argmax(finite_mu))])
        else:
            mu_min = mu_max = r_at_mu_min = r_at_mu_max = math.nan
        first_result = solve_R_mu_from_grid(r_values, mu_values, float(mu_targets[0]))
        monotonicity_rows.append(
            {
                **key,
                "monotonicity_flag": first_result["monotonicity_flag"],
                "finite_points": int(first_result["finite_points"]),
                "invalid_points": int(first_result["invalid_points"]),
                "max_negative_drop": float(first_result["max_negative_drop"]),
                "mu_min": mu_min,
                "mu_max": mu_max,
                "R_at_mu_min": r_at_mu_min,
                "R_at_mu_max": r_at_mu_max,
                **{f"n_crossings_mu_{_target_column_suffix(target)}": diagnostics_for_targets[float(target)] for target in mu_targets},
            }
        )
        for target in mu_targets:
            result = solve_R_mu_from_grid(r_values, mu_values, float(target))
            r_mu_rows.append(
                {
                    **key,
                    "mu_target": float(target),
                    "R_mu": result["R_mu"],
                    "R_mu_first_crossing": result["R_mu_first_crossing"],
                    "R_lower": result["R_lower"],
                    "R_upper": result["R_upper"],
                    "mu_lower": result["mu_lower"],
                    "mu_upper": result["mu_upper"],
                    "interpolation_method": result["interpolation_method"],
                    "monotonicity_flag": result["monotonicity_flag"],
                    "range_flag": result["range_flag"],
                    "collapse_flag": group_collapse_flag,
                    "collapse_mode": group_collapse_mode,
                    "collapse_threshold_mu": float(mu_c),
                    "solver_status": solver_status,
                    "finite_points": int(result["finite_points"]),
                    "invalid_points": int(result["invalid_points"]),
                    "max_negative_drop": float(result["max_negative_drop"]),
                    "warning_flags": warning_flags,
                    "R_c": r_c_result["R_c"],
                    "R_c_first_crossing": r_c_result["R_c_first_crossing"],
                    "R_c_range_flag": r_c_result["range_flag"],
                }
            )
    r_mu = pd.DataFrame(r_mu_rows)
    monotonicity = pd.DataFrame(monotonicity_rows)
    return r_mu, monotonicity


def _compute_degradation_table(
    r_mu: pd.DataFrame,
    *,
    acceptability_tolerance: float,
    warnings: list[str],
) -> pd.DataFrame:
    benchmark = r_mu.loc[r_mu["filter_case"] == BENCHMARK_FILTER_CASE].copy()
    benchmark_key = ["RecordID", "Component", "T", "hysteresis_model", "mu_target"]
    duplicate_benchmark = benchmark.duplicated(benchmark_key, keep=False)
    if duplicate_benchmark.any():
        duplicates = benchmark.loc[duplicate_benchmark, benchmark_key].drop_duplicates().to_dict(orient="records")
        raise ValueError(f"Ambiguous benchmark R_mu rows: {duplicates[:5]}")
    benchmark_lookup = benchmark.set_index(benchmark_key)

    rows: list[dict[str, Any]] = []
    filtered = r_mu.loc[r_mu["filter_case"] != BENCHMARK_FILTER_CASE].copy()
    for _, row in filtered.iterrows():
        key_values = tuple(row[column] for column in benchmark_key)
        if key_values not in benchmark_lookup.index:
            raise ValueError(f"Missing benchmark R_mu for degradation key: {key_values}")
        bench = benchmark_lookup.loc[key_values]
        benchmark_range_ok = str(bench["range_flag"]) == "ok"
        filtered_range_ok = str(row["range_flag"]) == "ok"
        if benchmark_range_ok and filtered_range_ok:
            theta = float(compute_theta_R_mu(row["R_mu"], bench["R_mu"]))
            log_theta = float(log_ratio(row["R_mu"], bench["R_mu"]))
            acceptability = compute_acceptability(theta, tolerance=acceptability_tolerance)
        else:
            theta = math.nan
            log_theta = math.nan
            acceptability = {
                "acceptable_symmetric": False,
                "underestimation_fail": False,
                "overestimation_fail": False,
                "acceptability_flag": "invalid_response",
            }
            if not benchmark_range_ok:
                warnings.append(
                    "Degradation not computed because benchmark R_mu is not range_flag=ok "
                    f"for {row['RecordID']} {row['Component']} T={row['T']} mu={row['mu_target']}."
                )
        benchmark_rc_ok = str(bench.get("R_c_range_flag", "")) == "ok"
        filtered_rc_ok = str(row.get("R_c_range_flag", "")) == "ok"
        if benchmark_rc_ok and filtered_rc_ok:
            theta_rc = float(compute_theta_R_c(row["R_c"], bench["R_c"]))
            log_theta_rc = float(log_ratio(row["R_c"], bench["R_c"]))
        else:
            theta_rc = math.nan
            log_theta_rc = math.nan
        rows.append(
            {
                "RecordID": row["RecordID"],
                "Component": row["Component"],
                "T": float(row["T"]),
                "hysteresis_model": row["hysteresis_model"],
                "filter_case": row["filter_case"],
                "case_id": row["case_id"],
                "T_C": float(row["T_C"]),
                "f_lc": float(row["f_lc"]),
                "eta": float(row["eta"]),
                "mu_target": float(row["mu_target"]),
                "R_mu_benchmark": bench["R_mu"] if benchmark_range_ok else math.nan,
                "R_mu_filtered": row["R_mu"] if filtered_range_ok else math.nan,
                "theta_R_mu": theta,
                "log_theta_R_mu": log_theta,
                "R_c_benchmark": bench["R_c"] if benchmark_rc_ok else math.nan,
                "R_c_filtered": row["R_c"] if filtered_rc_ok else math.nan,
                "theta_R_c": theta_rc,
                "log_theta_R_c": log_theta_rc,
                "acceptable_symmetric": bool(acceptability["acceptable_symmetric"]),
                "underestimation_fail": bool(acceptability["underestimation_fail"]),
                "overestimation_fail": bool(acceptability["overestimation_fail"]),
                "acceptability_flag": acceptability["acceptability_flag"],
                "range_flag": row["range_flag"] if benchmark_range_ok else "invalid_response",
                "filtered_range_flag": row["range_flag"],
                "benchmark_range_flag": bench["range_flag"],
                "monotonicity_flag": row["monotonicity_flag"],
                "collapse_flag": bool(row["collapse_flag"]),
                "collapse_mode": row["collapse_mode"],
                "R_c_range_flag": row["R_c_range_flag"],
                "R_c_benchmark_range_flag": bench["R_c_range_flag"],
            }
        )
    return pd.DataFrame(rows)


def _compute_health_by_record(
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    monotonicity: pd.DataFrame,
    degradation: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    keys = ["RecordID", "Component"]
    for key_values, group in response.groupby(keys, sort=True):
        key = dict(zip(keys, key_values, strict=True))
        rmu_group = r_mu
        mono_group = monotonicity
        for column, value in key.items():
            rmu_group = rmu_group.loc[rmu_group[column] == value]
            mono_group = mono_group.loc[mono_group[column] == value]
        degradation_group = degradation
        if not degradation.empty:
            for column, value in key.items():
                degradation_group = degradation_group.loc[degradation_group[column] == value]
        rows.append(
            {
                **key,
                "n_cases": int(len(group)),
                "n_solver_ok": int(group["solver_status"].isin(["ok"]).sum()),
                "n_solver_warning": int((group["solver_status"] == "warning").sum()),
                "n_solver_failed": int((group["solver_status"] == "failed").sum()),
                "n_nonfinite": int(_critical_nonfinite_mask(group).sum()),
                "n_collapse": int(group["collapse_flag"].astype(bool).sum()),
                "n_range_ok": int((rmu_group["range_flag"] == "ok").sum()),
                "n_below_range": int((rmu_group["range_flag"] == "below_range").sum()),
                "n_above_range": int((rmu_group["range_flag"] == "above_range").sum()),
                "n_invalid_response": int((rmu_group["range_flag"] == "invalid_response").sum()),
                "n_monotonic": int((mono_group["monotonicity_flag"] == "monotonic").sum()),
                "n_minor_oscillation": int((mono_group["monotonicity_flag"] == "minor_oscillation").sum()),
                "n_strong_non_monotonic": int((mono_group["monotonicity_flag"] == "strong_non_monotonic").sum()),
                "max_mu_identity_error": _safe_max_abs(group["mu_identity_error"]),
                "max_abs_log_theta_R_mu": _safe_max_abs(degradation_group["log_theta_R_mu"]) if not degradation_group.empty else math.nan,
            }
        )
    health = pd.DataFrame(rows)
    return health


def _compute_flags_summary(r_mu: pd.DataFrame, degradation: pd.DataFrame) -> pd.DataFrame:
    base = r_mu.copy()
    degradation_flags = degradation[
        [
            "RecordID",
            "Component",
            "T",
            "filter_case",
            "case_id",
            "mu_target",
            "acceptable_symmetric",
            "underestimation_fail",
            "overestimation_fail",
        ]
    ].copy()
    base = base.merge(
        degradation_flags,
        on=["RecordID", "Component", "T", "filter_case", "case_id", "mu_target"],
        how="left",
    )
    for column in ["acceptable_symmetric", "underestimation_fail", "overestimation_fail"]:
        base[column] = base[column].where(base[column].notna(), False).astype(bool)
    base["eta_bin"] = base["eta"].map(_eta_bin)
    rows: list[dict[str, Any]] = []
    for keys, group in base.groupby(["T", "mu_target", "filter_case", "eta_bin"], dropna=False, sort=True):
        row = {
            "T": float(keys[0]),
            "mu_target": float(keys[1]),
            "filter_case": keys[2],
            "eta_bin": keys[3],
            "n": int(len(group)),
        }
        _add_value_counts(row, group["range_flag"], ["ok", "below_range", "above_range", "invalid_response"], "range")
        _add_bool_counts(row, group["collapse_flag"].astype(bool), "collapse_flag")
        _add_value_counts(row, group["collapse_mode"], ["none", "mu_threshold", "solver_failure", "nonfinite_response"], "collapse_mode")
        _add_value_counts(
            row,
            group["monotonicity_flag"],
            ["monotonic", "minor_oscillation", "strong_non_monotonic", "invalid_response"],
            "monotonicity",
        )
        _add_bool_counts(row, group["acceptable_symmetric"], "acceptable_symmetric")
        _add_bool_counts(row, group["underestimation_fail"], "underestimation_fail")
        _add_bool_counts(row, group["overestimation_fail"], "overestimation_fail")
        rows.append(row)
    return pd.DataFrame(rows)


def _run_internal_validations(
    *,
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
    identity_tolerance: float,
    warnings: list[str],
) -> None:
    _assert_no_duplicate_keys(response, ["RecordID", "Component", "T", "hysteresis_model", "filter_case", "case_id", "R"])
    _assert_no_duplicate_keys(r_mu, ["RecordID", "Component", "T", "hysteresis_model", "filter_case", "case_id", "mu_target"])
    _assert_no_duplicate_keys(monotonicity, ["RecordID", "Component", "T", "hysteresis_model", "filter_case", "case_id"])
    if not degradation.empty:
        _assert_no_duplicate_keys(
            degradation,
            ["RecordID", "Component", "T", "hysteresis_model", "filter_case", "case_id", "mu_target"],
        )
    for frame, keys in [
        (response, ["RecordID", "Component", "T", "filter_case"]),
        (r_mu, ["RecordID", "Component", "T", "filter_case"]),
        (degradation, ["RecordID", "Component", "T", "filter_case"]),
    ]:
        if not frame.empty:
            _assert_no_missing_keys(frame, keys)

    max_identity_error = _safe_max_abs(response["mu_identity_error"])
    if math.isfinite(max_identity_error) and max_identity_error > identity_tolerance:
        raise ValueError(f"mu identity error exceeds tolerance: {max_identity_error:g} > {identity_tolerance:g}")
    invalid_range_values = sorted(set(r_mu["range_flag"].dropna().astype(str)) - RANGE_FLAGS)
    if invalid_range_values:
        raise ValueError(f"Invalid range_flag values: {invalid_range_values}")
    if "collapsed" in set(r_mu["range_flag"].dropna().astype(str)):
        raise ValueError("Detected collapsed used as range_flag.")
    invalid_collapse_modes = sorted(set(response["collapse_mode"].dropna().astype(str)) - COLLAPSE_MODES)
    if invalid_collapse_modes:
        raise ValueError(f"Invalid collapse_mode values: {invalid_collapse_modes}")
    invalid_monotonicity = sorted(set(r_mu["monotonicity_flag"].dropna().astype(str)) - MONOTONICITY_FLAGS)
    if invalid_monotonicity:
        raise ValueError(f"Invalid monotonicity_flag values: {invalid_monotonicity}")
    nonfinite_critical = int(_critical_nonfinite_mask(response).sum())
    if nonfinite_critical:
        warnings.append(f"Detected {nonfinite_critical} response rows with non-finite critical response values.")
    invalid_fraction = float((r_mu["range_flag"] == "invalid_response").mean()) if len(r_mu) else 0.0
    if invalid_fraction >= 0.10:
        warnings.append(f"invalid_response fraction is relevant: {invalid_fraction:.1%}.")
    strong_fraction = float((monotonicity["monotonicity_flag"] == "strong_non_monotonic").mean()) if len(monotonicity) else 0.0
    if strong_fraction >= 0.10:
        warnings.append(f"strong_non_monotonic fraction is relevant: {strong_fraction:.1%}.")
    ok_count = int((r_mu["range_flag"] == "ok").sum())
    if ok_count < 10:
        warnings.append(f"Only {ok_count} range_flag=ok cases available for R_mu figures.")
    if not degradation.empty and degradation["R_mu_benchmark"].isna().any():
        affected = int(degradation["R_mu_benchmark"].isna().sum())
        warnings.append(f"{affected} degradation rows have not computed R_mu_benchmark because benchmark range was not ok.")


def _generate_figures(
    *,
    dirs: dict[str, Path],
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
) -> list[Path]:
    paths = [
        _plot_mu_vs_r_examples(dirs["figures_diagnostic"] / "01_mu_vs_R_examples.png", response),
        _plot_rmu_benchmark_vs_filtered(dirs["figures_paper"] / "02_Rmu_benchmark_vs_filtered.png", degradation),
        _plot_theta_rmu_vs_eta(dirs["figures_paper"] / "03_theta_Rmu_vs_eta.png", degradation),
        _plot_cr_cr0_examples(dirs["figures_diagnostic"] / "04_CR_CR0_vs_TC_examples.png", response),
        _plot_rc_vs_t(dirs["figures_paper"] / "05_Rc_vs_T.png", degradation),
        _plot_flags_summary(dirs["figures_diagnostic"] / "06_flags_summary.png", r_mu, monotonicity),
    ]
    return paths


def _plot_mu_vs_r_examples(path: Path, response: pd.DataFrame) -> Path:
    records = response["RecordID"].drop_duplicates().head(2).tolist()
    periods = [1.0, 3.0]
    fig, axes = plt.subplots(len(records), len(periods), figsize=(11, 4.5 * max(len(records), 1)), squeeze=False)
    for row_index, record_id in enumerate(records):
        for col_index, period in enumerate(periods):
            axis = axes[row_index][col_index]
            subset = response.loc[
                (response["RecordID"] == record_id)
                & np.isclose(response["T"].astype(float), period)
                & (response["Component"] == response["Component"].iloc[0])
            ]
            for filter_case, group in subset.groupby("filter_case", sort=False):
                axis.plot(group["R"].astype(float), group["mu"].astype(float), marker="o", linewidth=1.2, label=filter_case)
            axis.axhline(8.0, color="black", linestyle="--", linewidth=1.0, label="mu=8" if row_index == 0 and col_index == 0 else None)
            axis.set_title(f"{record_id}, T={period:g}s")
            axis.set_xlabel("R")
            axis.set_ylabel("mu(R)")
            axis.grid(True, alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_rmu_benchmark_vs_filtered(path: Path, degradation: pd.DataFrame) -> Path:
    fig, axis = plt.subplots(figsize=(7.5, 6.5))
    if degradation.empty or degradation[["R_mu_benchmark", "R_mu_filtered"]].dropna().empty:
        _placeholder_axis(axis, "There are no pares R_mu benchmark/filtering finite.")
    else:
        finite = degradation[np.isfinite(degradation["R_mu_benchmark"]) & np.isfinite(degradation["R_mu_filtered"])]
        ok = finite["range_flag"] == "ok"
        scatter = axis.scatter(
            finite.loc[ok, "R_mu_benchmark"],
            finite.loc[ok, "R_mu_filtered"],
            c=finite.loc[ok, "mu_target"],
            cmap="viridis",
            alpha=0.65,
            edgecolor="none",
            label="range ok",
        )
        if (~ok).any():
            axis.scatter(
                finite.loc[~ok, "R_mu_benchmark"],
                finite.loc[~ok, "R_mu_filtered"],
                marker="x",
                color="0.45",
                alpha=0.65,
                label="range != ok",
            )
        limit_min = float(np.nanmin([finite["R_mu_benchmark"].min(), finite["R_mu_filtered"].min(), 1.0]))
        limit_max = float(np.nanmax([finite["R_mu_benchmark"].max(), finite["R_mu_filtered"].max(), 8.0]))
        axis.plot([limit_min, limit_max], [limit_min, limit_max], color="black", linestyle="--", linewidth=1.0)
        fig.colorbar(scatter, ax=axis, label="mu_target")
        axis.legend(loc="best")
        axis.set_xlabel("R_mu(T_C0)")
        axis.set_ylabel("R_mu(T_C)")
        axis.set_title("R_mu benchmark vs filtering")
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_theta_rmu_vs_eta(path: Path, degradation: pd.DataFrame) -> Path:
    fig, axis = plt.subplots(figsize=(8.5, 5.8))
    finite = degradation[np.isfinite(degradation.get("theta_R_mu", pd.Series(dtype=float)))]
    if finite.empty:
        _placeholder_axis(axis, "There are no theta_R_mu finite.")
    else:
        scatter = axis.scatter(
            finite["eta"],
            finite["theta_R_mu"],
            c=finite["mu_target"],
            cmap="plasma",
            alpha=0.45,
            edgecolor="none",
        )
        for value, style in [(0.90, ":"), (1.00, "-"), (1.10, ":")]:
            axis.axhline(value, color="black", linestyle=style, linewidth=1.0)
        fig.colorbar(scatter, ax=axis, label="mu_target")
        axis.set_xlabel("eta = f_lc T")
        axis.set_ylabel("theta_R_mu")
        axis.set_title("Degradation inversa vs eta")
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_cr_cr0_examples(path: Path, response: pd.DataFrame) -> Path:
    records = response["RecordID"].drop_duplicates().head(2).tolist()
    fig, axes = plt.subplots(1, max(len(records), 1), figsize=(6 * max(len(records), 1), 4.8), squeeze=False)
    for axis, record_id in zip(axes[0], records, strict=False):
        subset = response.loc[
            (response["RecordID"] == record_id)
            & np.isclose(response["T"].astype(float), 2.0)
            & np.isclose(response["R"].astype(float), 4.0)
            & (response["Component"] == response["Component"].iloc[0])
        ].sort_values("eta")
        if subset.empty:
            _placeholder_axis(axis, f"{record_id}: without data T=2 R=4")
            continue
        axis.plot(subset["eta"], subset["C_R"], marker="o", label="C_R")
        axis.plot(subset["eta"], subset["C_R0"], marker="s", linestyle="--", label="C_R0")
        axis.set_title(f"{record_id}, T=2s, R=4")
        axis.set_xlabel("eta = f_lc T")
        axis.set_ylabel("ratio")
        axis.grid(True, alpha=0.25)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_rc_vs_t(path: Path, degradation: pd.DataFrame) -> Path:
    fig, axis = plt.subplots(figsize=(8, 5.5))
    finite = degradation[np.isfinite(degradation.get("R_c_filtered", pd.Series(dtype=float)))]
    if finite.empty:
        _placeholder_axis(axis, "There are no R_c filtered finite; figure diagnostic.")
    else:
        benchmark = finite.groupby("T", as_index=False)["R_c_benchmark"].median()
        axis.plot(benchmark["T"], benchmark["R_c_benchmark"], color="black", marker="o", linewidth=1.5, label="benchmark median")
        for filter_case, group in finite.groupby("filter_case", sort=False):
            summary = group.groupby("T", as_index=False)["R_c_filtered"].median()
            axis.plot(summary["T"], summary["R_c_filtered"], marker=".", linewidth=1.0, alpha=0.8, label=filter_case)
        axis.set_xlabel("T (s)")
        axis.set_ylabel("R_c operativo (mu_c=8)")
        axis.set_title("R_c vs T")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_flags_summary(path: Path, r_mu: pd.DataFrame, monotonicity: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
    range_counts = r_mu["range_flag"].value_counts().reindex(["ok", "below_range", "above_range", "invalid_response"], fill_value=0)
    mono_counts = monotonicity["monotonicity_flag"].value_counts().reindex(
        ["monotonic", "minor_oscillation", "strong_non_monotonic", "invalid_response"],
        fill_value=0,
    )
    collapse_counts = r_mu["collapse_mode"].value_counts().reindex(["none", "mu_threshold", "solver_failure", "nonfinite_response"], fill_value=0)
    for axis, counts, title in [
        (axes[0], range_counts, "range_flag"),
        (axes[1], mono_counts, "monotonicity_flag"),
        (axes[2], collapse_counts, "collapse_mode"),
    ]:
        counts.plot(kind="bar", ax=axis, color="#4C78A8")
        axis.set_title(title)
        axis.set_ylabel("count")
        axis.tick_forms(axis="x", rotation=35)
        axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _build_effective_config(
    *,
    args: argparse.Namespace,
    config: dict[str, Any],
    output_dir: Path,
    source_selection_path: Path,
    source_filter_grid_path: Path,
    h5_blocking_path: Path,
    review_exclusions_path: Path,
    runner_49_path: Path,
    periods: np.ndarray,
    r_grid: np.ndarray,
    mu_targets: np.ndarray,
    eta_targets: np.ndarray,
    components: tuple[str, ...],
    filter_selection: pd.DataFrame,
) -> dict[str, Any]:
    return {
        "T_LIST": periods.tolist(),
        "DAMPING": float(args.damping),
        "HYSTERESIS_MODEL": HYSTERESIS_MODEL,
        "R_GRID": r_grid.tolist(),
        "MU_TARGETS": mu_targets.tolist(),
        "MU_C": float(args.mu_c),
        "N_RECORDS": int(args.n_records),
        "COMPONENTS": list(components),
        "ALPHA_EH": float(args.alpha),
        "FILTER_ORDER": int(args.filter_order),
        "FILTER_SELECTION": {
            "option": "C_reuse_existing_cuts_nearest_by_period",
            "eta_convention": "eta = T/T_C = effective_f_lc * T",
            "eta_targets": eta_targets.tolist(),
            "source_grid": _relative_to_project(source_filter_grid_path),
            "selected_cases": filter_selection.to_dict(orient="records"),
        },
        "identity_tolerance": float(args.identity_tolerance),
        "monotonicity_tolerance": {
            "tol_abs": float(args.monotonicity_tol_abs),
            "tol_rel": float(args.monotonicity_tol_rel),
            "api_defaults_used_by_solve_R_mu_from_grid": True,
        },
        "acceptability_criterion": {
            "acceptable_symmetric": "0.90 <= theta_R_mu <= 1.10",
            "tolerance": float(args.acceptability_tolerance),
        },
        "paths": {
            "project_root": str(PROJECT_ROOT),
            "source_selection": _relative_to_project(source_selection_path),
            "source_filter_grid": _relative_to_project(source_filter_grid_path),
            "h5_blocking_cases": _relative_to_project(h5_blocking_path),
            "review_exclusions": _relative_to_project(review_exclusions_path),
            "runner_49": _relative_to_project(runner_49_path),
            "output_dir": _relative_to_project(output_dir),
            "script": _relative_to_project(Path(__file__)),
        },
        "signal_policy": {
            "base_signal": "H5 Processed_data acceleration used by Milestone 32 selection",
            "degraded_signal": "pilot_common acausal frequency-domain high-pass degradation on H5 processed acceleration",
            "no_raw_reprocessing": True,
            "no_baseline_reestimation": True,
            "no_IMK": True,
        },
        "project_config_files": {key: str(value) for key, value in config.get("config_files", {}).items()},
    }


def _build_run_summary(
    *,
    selected_records: pd.DataFrame,
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
    computational_health: pd.DataFrame,
    flags_summary: pd.DataFrame,
    figure_paths: list[Path],
    run_counters: dict[str, int],
    warnings: list[str],
    errors: list[str],
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "n_records": int(selected_records["RecordID"].nunique()),
        "components": sorted(selected_records["Component"].dropna().astype(str).unique().tolist()),
        "n_response_rows": int(len(response)),
        "n_r_mu_rows": int(len(r_mu)),
        "n_degradation_rows": int(len(degradation)),
        "n_monotonicity_rows": int(len(monotonicity)),
        "n_health_rows": int(len(computational_health)),
        "n_flags_summary_rows": int(len(flags_summary)),
        "n_elastic_solves": int(run_counters["elastic_solves"]),
        "n_nonlinear_solves": int(run_counters["nonlinear_solves"]),
        "n_total_solves_or_response_rows": int(len(response)),
        "n_solver_warnings": int(run_counters["solver_warnings"]),
        "n_solver_errors": int(run_counters["solver_errors"]),
        "max_mu_identity_error": _safe_max_abs(response["mu_identity_error"]),
        "range_flag_counts": _value_counts_dict(r_mu["range_flag"]),
        "monotonicity_flag_counts": _value_counts_dict(monotonicity["monotonicity_flag"]),
        "collapse_mode_counts_response": _value_counts_dict(response["collapse_mode"]),
        "acceptability_flag_counts": _value_counts_dict(degradation["acceptability_flag"]) if not degradation.empty else {},
        "underestimation_fail_count": int(degradation["underestimation_fail"].sum()) if not degradation.empty else 0,
        "overestimation_fail_count": int(degradation["overestimation_fail"].sum()) if not degradation.empty else 0,
        "figures": [_relative_to_project(path) for path in figure_paths],
        "warnings": warnings,
        "errors": errors,
        "elapsed_seconds": float(elapsed_seconds),
    }


def _build_run_metadata(
    *,
    started_at_utc: datetime,
    elapsed_seconds: float,
    git_status_initial: str,
    git_status_final: str,
    input_paths: list[Path],
    selected_records: pd.DataFrame,
    run_counters: dict[str, int],
    warnings: list[str],
    errors: list[str],
) -> dict[str, Any]:
    return {
        "run_datetime_utc": started_at_utc.isoformat(),
        "run_datetime_local": datetime.now().astimezone().isoformat(),
        "script": Path(__file__).name,
        "user": _safe_user(),
        "system": platform.platform(),
        "hostname": platform.node(),
        "python_version": sys.version,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "version": platform.version(),
            "machine": platform.machine(),
        },
        "commit_hash": _git_commit_hash(),
        "git_status_initial": git_status_initial,
        "git_status_final": git_status_final,
        "duration_seconds": float(elapsed_seconds),
        "records_processed": int(selected_records["RecordID"].nunique()),
        "components": sorted(selected_records["Component"].dropna().astype(str).unique().tolist()),
        "n_elastic_solves": int(run_counters["elastic_solves"]),
        "n_nonlinear_solves": int(run_counters["nonlinear_solves"]),
        "n_warnings": len(warnings) + int(run_counters["solver_warnings"]),
        "n_errors": len(errors) + int(run_counters["solver_errors"]),
        "warnings": warnings,
        "errors": errors,
        "input_files": [_file_metadata(path) for path in input_paths],
    }


def _write_report(
    path: Path,
    *,
    selected_records: pd.DataFrame,
    filter_selection: pd.DataFrame,
    summary: dict[str, Any],
    warnings: list[str],
    source_selection_path: Path,
    source_filter_grid_path: Path,
    runner_49_path: Path,
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
    flags_summary: pd.DataFrame,
    git_status_final: str,
) -> None:
    record_columns = ["selection_rank", "RecordID", "Component", "Mw", "TectonicType", "PGA_Hmax", "f_lc_H", "T_C_H"]
    records_md = _df_to_markdown(selected_records[record_columns])
    flags_md = _df_to_markdown(pd.Series(summary["range_flag_counts"], name="count").rename_axis("range_flag").reset_index())
    mono_md = _df_to_markdown(pd.Series(summary["monotonicity_flag_counts"], name="count").rename_axis("monotonicity_flag").reset_index())
    collapse_md = _df_to_markdown(pd.Series(summary["collapse_mode_counts_response"], name="count").rename_axis("collapse_mode").reset_index())
    filter_md = (
        filter_selection[["T", "filter_case", "eta_target", "target_f_lc", "case_id", "f_lc", "eta_requthisd", "availability_flag"]]
        .drop_duplicates()
    )
    filter_md = _df_to_markdown(filter_md)
    report = f"""# Milestone 3F.3 — Pilot minimum R_mu

## Objective

Evaluate whether high-pass filtering changes the inverse strength-ductility relationship, meaning the `R` required to reach target ductility `mu_target`.

## Configuretion ejecutada

- Records: {summary["n_records"]}.
- Components: {", ".join(summary["components"])}.
- Periods `T`: {T_LIST_DEFAULT}.
- Modelo hysteretic: `{HYSTERESIS_MODEL}` with solver EH existing.
- Grid `R`: {R_GRID_DEFAULT}.
- `mu_target`: {MU_TARGETS_DEFAULT}; `mu_c=8` como threshold operativo for `R_c`.
- Amortiguamiento: `0.05`.
- Acceptability criterion: `0.90 <= theta_R_mu <= 1.10`.
- IMK: not used.

## Sources used

- Selection of records: `{_relative_to_project(source_selection_path)}`.
- Grid of cutoffs Damiani existing: `{_relative_to_project(source_filter_grid_path)}`.
- Mechanics reusable of signals/degradation: `filtering_effect.damiani_sensitivity.pilot_common`.
- Runner that originated the grid Milestone 32: `{_relative_to_project(runner_49_path)}`.
- Signal base: H5 `Processed_data` ya used by Milestone 32.
- Signal degraded: high-pass adicional Damiani of the runner 49 sobre H5 processed; does not recomputed baseline or is reprocessed from raw.

## Selection of records

{records_md}

## Selection of filters

Option C was used: reuse existing cutoffs from the Milestone 32 grid and, for each period `T`, take the `f_lc` closest to each `eta` target. The effective convention is `eta = T/T_C = effective_f_lc * T`.

{filter_md}

## Tablas generadas

- `response/per_run_response.csv`: {len(response)} rows.
- `response/per_case_r_mu.csv`: {len(r_mu)} rows.
- `response/per_case_degradation.csv`: {len(degradation)} rows.
- `response/monotonicity_diagnostics.csv`: {len(monotonicity)} rows.
- `quality/computational_health_by_record.csv`: {summary["n_health_rows"]} rows.
- `quality/flags_summary.csv`: {len(flags_summary)} rows.

## Costo computacional

- Solves elastics: {summary["n_elastic_solves"]}.
- Solves nonlinear EH: {summary["n_nonlinear_solves"]}.
- Filas of response: {summary["n_total_solves_or_response_rows"]}.
- Warnings of solver: {summary["n_solver_warnings"]}.
- Errores of solver: {summary["n_solver_errors"]}.

## Flags of range

{flags_md}

## Monotonicidad

{mono_md}

## Colapso operativo / mu >= 8

{collapse_md}

`R_c` is interpreta only como cruce operational `mu_c=8`; not es a collapse physical universal ni a model degrading.

## Identidad mu = R C_R0

- Maximum error absolute: `{summary["max_mu_identity_error"]:.6e}`.
- The identidad verifiesda es `mu ≈ R C_R0`; does not used `mu ≈ R C_R`.

## Figures generadas

{chr(10).join(f"- `{figure}`" for figure in summary["figures"])}

## Interpretation preliminar

- Cases with `theta_R_mu > 1.10` indicate that the filtering hace that the record parezca menos demandante.
- Cases with `theta_R_mu < 0.90` indicate that the filtering hace that the record parezca more demandante.
- The foco of seguridad of the pilot queda in `underestimation_fail`.
- The cases `range_flag != ok`, `strong_non_monotonic` or with `collapse_mode != none` quedan visibles and does not descartan silenciosamente.

## What can be concluded

- The output allows diagnose the bias inverso `R_mu(T_C) / R_mu(T_C0)` in una sample real acotada.
- The API pura of metrics inversas is integrated with the solver EH existing without modificarlo.

## What cannot be concluded

- No es una inferencia poblacional ni a scaling to all the records.
- No evaluates IMK ni degradation structurel physical.
- No reemplaza the outputs Damiani previos ni changes the selection restricted DEC-009.
- The filters stricts `eta≈1.2` cann remain limitados by the maximum `f_lc` available of the grid Milestone 32 for short periods.

## Recommendation Milestone 3F.4

Revisar visually `theta_R_mu` vs `eta`, prioritize `underestimation_fail`, and definir if the next pilot must expand components E/N or usar GM horizontal before scale records or densificar `R`.

## Confirmaciones

- Do not used IMK.
- Do not modified the solver EH.
- Do not reprocessed records from cero or is recomputed baseline.
- Do not scaled to all the records.
- Do not modificaron outputs anteriores.

## Warnings

{chr(10).join(f"- {warning}" for warning in warnings) if warnings else "- None."}

## Tests

Pending of handoff-out in consola.

## git status --short to the closure of the script

```text
{git_status_final}
```
"""
    path.write_text(report, encoding="utf-8")


def _write_manifest(path: Path, output_dir: Path) -> None:
    rows = _scan_manifest(output_dir, exclude={path.resolve()})
    rows.append(
        {
            "relative_path": _relative_to(path, output_dir),
            "file_type": "csv",
            "description": "Manifest of files generated by the pilot Milestone 3F.3.",
            "n_rows": len(rows) + 1,
            "size_bytes": 0,
        }
    )
    manifest = pd.DataFrame(rows).sort_values("relative_path").reset_index(drop=True)
    manifest.to_csv(path, index=False)
    manifest = pd.DataFrame(_scan_manifest(output_dir, exclude=set())).sort_values("relative_path").reset_index(drop=True)
    manifest.to_csv(path, index=False)


def _scan_manifest(output_dir: Path, *, exclude: set[Path]) -> list[dict[str, Any]]:
    descriptions = {
        "selection/selected_records.csv": "Records and components selected from Milestone 32.",
        "selection/selected_filter_cases.csv": "Cutoffs representstivos selected from the grid Milestone 32.",
        "response/per_run_response.csv": "Response by record, period, filter and R.",
        "response/per_case_r_mu.csv": "R_mu by case and target ductility.",
        "response/per_case_degradation.csv": "Theta_R_mu and theta_R_c against benchmark.",
        "response/monotonicity_diagnostics.csv": "Diagnostics of monotonicity mu(R).",
        "quality/computational_health_by_record.csv": "Salud computacional by record and component.",
        "quality/flags_summary.csv": "Summary aggregated of flags.",
        "effective_config.yaml": "Configuretion effective of run.",
        "run_metadata.json": "Metadata technical of execution.",
        "run_summary.json": "Summary cuantitativo of run.",
        "report.md": "Report technical of the pilot.",
    }
    rows: list[dict[str, Any]] = []
    for file_path in sorted(output_dir.rglob("*")):
        if not file_path.is_file() or file_path.resolve() in exclude:
            continue
        relative = _relative_to(file_path, output_dir)
        suffix = file_path.suffix.lower().lstrip(".")
        file_type = suffix if suffix else "file"
        rows.append(
            {
                "relative_path": relative,
                "file_type": file_type,
                "description": descriptions.get(relative, _default_description(relative, file_type)),
                "n_rows": _csv_n_rows(file_path) if file_path.suffix.lower() == ".csv" else "",
                "size_bytes": file_path.stat().st_size,
            }
        )
    return rows


def _collapse_mode(*, mu: float, solver_status: str, values: list[float], mu_c: float) -> str:
    if solver_status == "failed":
        return "solver_failure"
    if any(not math.isfinite(float(value)) for value in values):
        return "nonfinite_response"
    if math.isfinite(mu) and mu >= float(mu_c):
        return "mu_threshold"
    return "none"


def _aggregate_collapse_mode(series: pd.Series) -> str:
    values = set(series.dropna().astype(str))
    for mode in ["solver_failure", "nonfinite_response", "mu_threshold"]:
        if mode in values:
            return mode
    return "none"


def _aggregate_solver_status(series: pd.Series) -> str:
    values = set(series.dropna().astype(str))
    if "failed" in values:
        return "failed"
    if "warning" in values:
        return "warning"
    return "ok"


def _warning_flags(*, solver_status: str, solver_warning: str, identity_error: float, collapse_mode: str) -> str:
    flags: list[str] = []
    if solver_status == "failed":
        flags.append("solver_failure")
    elif solver_status == "warning":
        flags.append("solver_warning")
    if solver_warning:
        flags.append(_safe_token(solver_warning))
    if math.isfinite(identity_error) and identity_error > 1.0e-8:
        flags.append("identity_error_gt_tolerance")
    if collapse_mode != "none":
        flags.append(f"collapse_{collapse_mode}")
    return ";".join(dict.fromkeys(flags))


def _join_flags(series: pd.Series) -> str:
    flags: list[str] = []
    for value in series.dropna().astype(str):
        flags.extend(flag for flag in value.split(";") if flag)
    return ";".join(dict.fromkeys(flags))


def _count_crossings(r_values: np.ndarray, mu_values: np.ndarray, target: float) -> int:
    del r_values
    finite = np.isfinite(mu_values)
    values = mu_values[finite]
    if values.size < 2:
        return 0
    crossings = 0
    for lower, upper in zip(values[:-1], values[1:], strict=False):
        if math.isclose(float(lower), target, rel_tol=0.0, abs_tol=1.0e-12):
            crossings += 1
        elif (lower - target) * (upper - target) < 0.0:
            crossings += 1
        elif math.isclose(float(upper), target, rel_tol=0.0, abs_tol=1.0e-12):
            crossings += 1
    return int(crossings)


def _target_column_suffix(target: float) -> str:
    value = float(target)
    return str(int(value)) if value.is_integer() else _slug_float(value)


def _critical_nonfinite_mask(frame: pd.DataFrame) -> pd.Series:
    columns = ["T", "R", "F_y", "u_y", "u_max", "u_e_max", "u_e_max_benchmark", "mu", "C_R", "C_R0"]
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        if column in frame:
            values = pd.to_numeric(frame[column], errors="coerce")
            mask |= ~np.isfinite(values)
    return mask


def _assert_no_duplicate_keys(frame: pd.DataFrame, keys: list[str]) -> None:
    duplicate = frame.duplicated(keys, keep=False)
    if duplicate.any():
        examples = frame.loc[duplicate, keys].head(10).to_dict(orient="records")
        raise ValueError(f"Duplicate primary keys for {keys}: {examples}")


def _assert_no_missing_keys(frame: pd.DataFrame, keys: list[str]) -> None:
    missing = [key for key in keys if frame[key].isna().any()]
    if missing:
        raise ValueError(f"Missing key values in columns: {missing}")


def _add_value_counts(row: dict[str, Any], series: pd.Series, values: list[str], prefix: str) -> None:
    n = max(int(len(series)), 1)
    counts = series.fillna("nan").astype(str).value_counts()
    for value in values:
        count = int(counts.get(value, 0))
        row[f"{prefix}_{value}_count"] = count
        row[f"{prefix}_{value}_pct"] = count / n


def _add_bool_counts(row: dict[str, Any], series: pd.Series, prefix: str) -> None:
    n = max(int(len(series)), 1)
    true_count = int(series.astype(bool).sum())
    false_count = int(len(series) - true_count)
    row[f"{prefix}_true_count"] = true_count
    row[f"{prefix}_true_pct"] = true_count / n
    row[f"{prefix}_false_count"] = false_count
    row[f"{prefix}_false_pct"] = false_count / n


def _eta_bin(value: Any) -> str:
    eta = _finite_or_nan(value)
    if not math.isfinite(eta):
        return "eta_nan"
    if eta < 0.1:
        return "eta_lt_0p1"
    if eta < 0.35:
        return "eta_0p1_0p35"
    if eta < 0.65:
        return "eta_0p35_0p65"
    if eta < 0.95:
        return "eta_0p65_0p95"
    return "eta_ge_0p95"


def _placeholder_axis(axis: plt.Axes, message: str) -> None:
    axis.text(0.5, 0.5, message, ha="center", va="center", wrap=True)
    axis.set_axis_off()


def _last_finite(values: Any) -> float:
    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return math.nan
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return math.nan
    return float(finite[-1])


def _safe_max_abs(values: Any) -> float:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return math.nan
    return float(np.max(np.abs(finite)))


def _value_counts_dict(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.fillna("nan").astype(str).value_counts().sort_index().items()}


def _finite_or_nan(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def _clean_number(value: float) -> int | float:
    return int(round(value)) if math.isfinite(value) and math.isclose(value, round(value), rel_tol=0.0, abs_tol=1.0e-12) else float(value)


def _safe_token(value: str) -> str:
    token = "".join(char if char.isalnum() else "_" for char in str(value).strip().lower())
    return token[:80].strip("_")


def _slug_float(value: float) -> str:
    return f"{value:.12g}".replace("-", "m").replace(".", "p")


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(_json_safe(payload), sort_keys=False, allow_unicode=True), encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_safe(payload), ensure_ascii=False, indent=2), encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _file_metadata(path: Path) -> dict[str, Any]:
    item: dict[str, Any] = {"path": _relative_to_project(path)}
    try:
        stat = path.stat()
    except OSError as exc:
        item["error"] = str(exc)
    else:
        item["size_bytes"] = stat.st_size
        item["modified_time_utc"] = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat()
    return item


def _csv_n_rows(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return max(sum(1 for _ in handle) - 1, 0)
    except UnicodeDecodeError:
        return ""


def _default_description(relative: str, file_type: str) -> str:
    if relative.startswith("figures/"):
        return "Figure generada by the pilot Milestone 3F.3."
    return f"File {file_type} generated by the pilot Milestone 3F.3."


def _df_to_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_Sin rows._"
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for _, row in frame.iterrows():
        values = [_markdown_cell(row[column]) for column in frame.columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _markdown_cell(value: Any) -> str:
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        return f"{value:.6g}"
    text = str(value)
    if text.lower() == "nan":
        return ""
    return text.replace("|", "\\|").replace("\n", " ")


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


def _relative_to(path: Path, root: Path) -> str:
    return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")


def _git_status_short() -> str:
    return _run_git(["status", "--short"])


def _git_commit_hash() -> str:
    return _run_git(["rev-parse", "HEAD"]).strip()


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
    return (result.stdout or result.stderr).rstrip()


def _safe_user() -> str | None:
    try:
        return getpass.getuser()
    except OSError:
        return None


if __name__ == "__main__":
    main()
