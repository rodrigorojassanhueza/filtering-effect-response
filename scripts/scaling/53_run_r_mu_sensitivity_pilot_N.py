"""Milestone 3F.5: pilot R_mu controlled for component N.

The runner reuses the logic operational of the Milestone 3F.3 (`scripts/scaling/51...`) and
only adds the orchestration needed to keep the same records,
cutoffs and grid `R`, switch to component `N`, add `mu_target=1.5` and compare
against the CSV existing of the pilot `E`.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import importlib.util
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
from filtering_effect.core.database.restrictions import assert_no_restricted_record_ids, load_restricted_record_ids
from filtering_effect.damiani_sensitivity.pilot_common import load_record_signals as _load_common_record_signals


SOURCE_E_OUTPUT_DEFAULT = PROJECT_ROOT / "outputs" / "35_r_mu_sensitivity_pilot"
SOURCE_FILTER_GRID_DEFAULT = PROJECT_ROOT / "outputs" / "32_damiani_pilot_10_20_records_normalized_visuals" / "filter_grid" / "filter_grid.csv"
RUNNER_49_DEFAULT = PROJECT_ROOT / "scripts" / "scaling" / "49_run_damiani_pilot_10_20_records_normalized_visuals.py"
RUNNER_51_DEFAULT = PROJECT_ROOT / "scripts" / "scaling" / "51_run_r_mu_sensitivity_pilot.py"
H5_BLOCKING_DEFAULT = PROJECT_ROOT / "outputs" / "diagnostics" / "25_hito_3e1_h5_inconsistency_inventory" / "h5_cutoff_blocking_cases.csv"
REVIEW_EXCLUSIONS_DEFAULT = (
    PROJECT_ROOT / "outputs" / "validation" / "19_hito_3e_validation_closure" / "hito3e_records_excluded_or_requires_review.csv"
)
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "37_r_mu_sensitivity_pilot_N"

T_LIST_DEFAULT = (0.5, 1.0, 2.0, 3.0, 4.0)
R_GRID_DEFAULT = (1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0)
MU_TARGETS_TABLES_DEFAULT = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
MU_TARGETS_PRIMARY_FIGURES_DEFAULT = (1.5, 2.0, 3.0, 4.0, 6.0)
MU_TARGETS_DIAGNOSTIC_FIGURES_DEFAULT = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0)
HYSTERESIS_MODEL = "EH"
COMPONENT = "N"
FIGURE_DPI = 180
RANGE_FLAGS = ("ok", "below_range", "above_range", "invalid_response")
MONOTONICITY_FLAGS = ("monotonic", "minor_oscillation", "strong_non_monotonic", "invalid_response")
COLLAPSE_MODES = ("none", "mu_threshold", "solver_failure", "nonfinite_response")
ACCEPTABILITY_FLAGS = ("acceptable", "underestimation_fail", "overestimation_fail", "invalid_response")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-e-output", type=Path, default=SOURCE_E_OUTPUT_DEFAULT)
    parser.add_argument("--source-filter-grid", type=Path, default=SOURCE_FILTER_GRID_DEFAULT)
    parser.add_argument("--runner-49", type=Path, default=RUNNER_49_DEFAULT)
    parser.add_argument("--runner-51", type=Path, default=RUNNER_51_DEFAULT)
    parser.add_argument("--h5-blocking-cases", type=Path, default=H5_BLOCKING_DEFAULT)
    parser.add_argument("--review-exclusions", type=Path, default=REVIEW_EXCLUSIONS_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--n-records", type=int, default=10)
    parser.add_argument("--periods", type=float, nargs="+", default=list(T_LIST_DEFAULT))
    parser.add_argument("--r-grid", type=float, nargs="+", default=list(R_GRID_DEFAULT))
    parser.add_argument("--mu-targets-tables", type=float, nargs="+", default=list(MU_TARGETS_TABLES_DEFAULT))
    parser.add_argument("--mu-targets-primary-figures", type=float, nargs="+", default=list(MU_TARGETS_PRIMARY_FIGURES_DEFAULT))
    parser.add_argument("--mu-targets-diagnostic-figures", type=float, nargs="+", default=list(MU_TARGETS_DIAGNOSTIC_FIGURES_DEFAULT))
    parser.add_argument("--mu-c", type=float, default=8.0)
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--alpha", type=float, default=0.03)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--newton-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--newton-max-iterations", type=int, default=30)
    parser.add_argument("--identity-tolerance", type=float, default=1.0e-8)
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
    source_e_output = _project_path(args.source_e_output)
    source_filter_grid_path = _project_path(args.source_filter_grid)
    runner_49_path = _project_path(args.runner_49)
    runner_51_path = _project_path(args.runner_51)
    h5_blocking_path = _project_path(args.h5_blocking_cases)
    review_exclusions_path = _project_path(args.review_exclusions)
    restriction_paths = [h5_blocking_path, review_exclusions_path]

    dirs = _make_output_dirs(output_dir)
    _validate_required_inputs(source_e_output, source_filter_grid_path, runner_49_path, runner_51_path)
    restricted_ids = _load_dec009_restricted_record_ids(restriction_paths)

    rmu51 = _load_script_module("r_mu_pilot_51_reused", runner_51_path)

    periods = np.asarray(args.periods, dtype=float)
    r_grid = rmu51.validate_R_grid(np.asarray(args.r_grid, dtype=float))
    mu_targets_tables = np.asarray(args.mu_targets_tables, dtype=float)
    mu_targets_primary = np.asarray(args.mu_targets_primary_figures, dtype=float)
    mu_targets_diagnostic = np.asarray(args.mu_targets_diagnostic_figures, dtype=float)
    _validate_configuration(args, periods, r_grid, mu_targets_tables, mu_targets_primary, mu_targets_diagnostic)

    warnings: list[str] = []
    errors: list[str] = []
    selected_e = _load_e_selection(source_e_output, int(args.n_records))
    _validate_dec009_selection(selected_e, restricted_ids, context="source E R_mu selection")
    matched = _build_matched_records(selected_e, warnings)
    matched.to_csv(dirs["selection"] / "matched_records_E_N.csv", index=False)

    selected_n = _build_selected_records_n(selected_e, matched, source_e_output)
    if selected_n.empty:
        raise ValueError("There are no records with component N available for run the pilot.")
    _validate_dec009_selection(selected_n, restricted_ids, context="derived N R_mu selection")
    selected_n.to_csv(dirs["selection"] / "selected_records.csv", index=False)

    filter_selection_e = pd.read_csv(source_e_output / "selection" / "selected_filter_cases.csv")
    filter_selection = _prepare_filter_selection(filter_selection_e, periods)
    filter_selection.to_csv(dirs["selection"] / "selected_filter_cases.csv", index=False)
    source_filter_grid = pd.read_csv(source_filter_grid_path)
    _validate_filter_reuse(filter_selection_e, filter_selection, source_filter_grid)

    effective_config = _build_effective_config(
        args=args,
        config=config,
        output_dir=output_dir,
        source_e_output=source_e_output,
        source_filter_grid_path=source_filter_grid_path,
        runner_49_path=runner_49_path,
        runner_51_path=runner_51_path,
        restriction_paths=restriction_paths,
        restricted_ids=restricted_ids,
        selected_n=selected_n,
        matched=matched,
        filter_selection=filter_selection,
        periods=periods,
        r_grid=r_grid,
        mu_targets_tables=mu_targets_tables,
        mu_targets_primary=mu_targets_primary,
        mu_targets_diagnostic=mu_targets_diagnostic,
    )
    _write_yaml(output_dir / "effective_config.yaml", effective_config)

    run_counters = {"elastic_solves": 0, "nonlinear_solves": 0, "solver_warnings": 0, "solver_errors": 0}
    response = rmu51._compute_response_table(
        records=selected_n,
        filter_grid=source_filter_grid,
        filter_selection=filter_selection,
        runner49=None,
        periods=periods,
        r_grid=r_grid,
        components=(COMPONENT,),
        damping=float(args.damping),
        alpha=float(args.alpha),
        filter_order=int(args.filter_order),
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
        mu_c=float(args.mu_c),
        counters=run_counters,
        warnings=warnings,
    )
    response = _tag_pilot_rows(response)
    response.to_csv(dirs["response"] / "per_run_response.csv", index=False)

    r_mu, monotonicity = rmu51._compute_inverse_tables(
        response,
        r_grid=r_grid,
        mu_targets=mu_targets_tables,
        mu_c=float(args.mu_c),
    )
    r_mu = _tag_pilot_rows(r_mu)
    monotonicity = _tag_pilot_rows(monotonicity)
    r_mu.to_csv(dirs["response"] / "per_case_r_mu.csv", index=False)
    monotonicity.to_csv(dirs["response"] / "monotonicity_diagnostics.csv", index=False)

    degradation = rmu51._compute_degradation_table(
        r_mu,
        acceptability_tolerance=float(args.acceptability_tolerance),
        warnings=warnings,
    )
    degradation = _tag_pilot_rows(degradation)
    degradation.to_csv(dirs["response"] / "per_case_degradation.csv", index=False)

    computational_health = _tag_pilot_rows(rmu51._compute_health_by_record(response, r_mu, monotonicity, degradation))
    flags_summary = rmu51._compute_flags_summary(r_mu, degradation)
    flags_summary.insert(0, "Component", COMPONENT)
    flags_summary.insert(0, "source_pilot", "pilot_N")
    component_comparison = _compute_component_comparison_summary(source_e_output, r_mu, degradation)
    computational_health.to_csv(dirs["quality"] / "computational_health_by_record.csv", index=False)
    flags_summary.to_csv(dirs["quality"] / "flags_summary.csv", index=False)
    component_comparison.to_csv(dirs["quality"] / "component_comparison_summary.csv", index=False)

    rmu51._run_internal_validations(
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        identity_tolerance=float(args.identity_tolerance),
        warnings=warnings,
    )
    _run_pilot_n_validations(
        source_e_output=source_e_output,
        selected_n=selected_n,
        matched=matched,
        filter_selection_e=filter_selection_e,
        filter_selection_n=filter_selection,
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        mu_targets_primary=mu_targets_primary,
        warnings=warnings,
    )
    warnings[:] = list(dict.fromkeys(warnings))

    e_tables = _read_e_tables_for_figures(source_e_output)
    figure_paths = _generate_figures(
        dirs=dirs,
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        e_tables=e_tables,
        mu_targets_primary=mu_targets_primary,
        mu_targets_diagnostic=mu_targets_diagnostic,
    )

    elapsed_seconds = time.perf_counter() - start_time
    summary = _build_run_summary(
        selected_n=selected_n,
        matched=matched,
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        computational_health=computational_health,
        flags_summary=flags_summary,
        component_comparison=component_comparison,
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
        input_paths=[
            source_e_output / "selection" / "selected_records.csv",
            source_e_output / "selection" / "selected_filter_cases.csv",
            source_filter_grid_path,
            runner_49_path,
            runner_51_path,
            h5_blocking_path,
            review_exclusions_path,
        ],
        selected_n=selected_n,
        run_counters=run_counters,
        warnings=warnings,
        errors=errors,
    )
    _write_json(output_dir / "run_metadata.json", metadata)
    _write_report(
        output_dir / "report.md",
        source_e_output=source_e_output,
        source_filter_grid_path=source_filter_grid_path,
        runner_49_path=runner_49_path,
        runner_51_path=runner_51_path,
        selected_n=selected_n,
        matched=matched,
        filter_selection=filter_selection,
        summary=summary,
        response=response,
        r_mu=r_mu,
        degradation=degradation,
        monotonicity=monotonicity,
        flags_summary=flags_summary,
        component_comparison=component_comparison,
        warnings=warnings,
        git_status_final=git_status_final,
    )
    _write_manifest(output_dir / "manifest.csv", output_dir)
    print(f"Done. Milestone 3F.5 outputs written to: {output_dir}")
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


def _validate_required_inputs(source_e_output: Path, source_filter_grid_path: Path, runner_49_path: Path, runner_51_path: Path) -> None:
    required = [
        source_e_output,
        source_e_output / "selection" / "selected_records.csv",
        source_e_output / "selection" / "selected_filter_cases.csv",
        source_e_output / "response" / "per_case_r_mu.csv",
        source_e_output / "response" / "per_case_degradation.csv",
        source_e_output / "response" / "monotonicity_diagnostics.csv",
        source_filter_grid_path,
        runner_49_path,
        runner_51_path,
    ]
    missing = [path for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("Missing inputs obligatorios for pilot N: " + ", ".join(str(path) for path in missing))


def _load_dec009_restricted_record_ids(paths: list[Path]) -> set[str]:
    return load_restricted_record_ids(paths, allow_missing=False)


def _validate_dec009_selection(records: pd.DataFrame, restricted_ids: set[str], *, context: str) -> None:
    assert_no_restricted_record_ids(records, restricted_ids, context=context)


def _load_script_module(name: str, path: Path) -> Any:
    if str(path.parent) not in sys.path:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load script module from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate_configuration(
    args: argparse.Namespace,
    periods: np.ndarray,
    r_grid: np.ndarray,
    mu_targets_tables: np.ndarray,
    mu_targets_primary: np.ndarray,
    mu_targets_diagnostic: np.ndarray,
) -> None:
    if int(args.n_records) <= 0:
        raise ValueError("--n-records must be positive.")
    if periods.ndim != 1 or periods.size == 0 or not np.all(np.isfinite(periods)) or np.any(periods <= 0.0):
        raise ValueError("--periods must contain positive finite values.")
    for name, values in [
        ("mu_targets_tables", mu_targets_tables),
        ("mu_targets_primary_figures", mu_targets_primary),
        ("mu_targets_diagnostic_figures", mu_targets_diagnostic),
    ]:
        if values.ndim != 1 or values.size == 0 or not np.all(np.isfinite(values)):
            raise ValueError(f"{name} must contain finite values.")
    if not np.any(np.isclose(r_grid, 1.0, rtol=0.0, atol=1.0e-12)):
        raise ValueError("R=1 must be present in R_GRID.")
    if not np.any(np.isclose(mu_targets_tables, 1.5, rtol=0.0, atol=1.0e-12)):
        raise ValueError("mu_target=1.5 must be present in table targets.")
    if not np.any(np.isclose(mu_targets_tables, float(args.mu_c), rtol=0.0, atol=1.0e-12)):
        raise ValueError("mu_c must remain present in table targets for R_c traceability.")
    if np.any(np.isclose(mu_targets_primary, 8.0, rtol=0.0, atol=1.0e-12)):
        raise ValueError("mu=8 cannot appear in primary figure targets.")
    if not set(np.round(mu_targets_primary, 12)).issubset(set(np.round(mu_targets_tables, 12))):
        raise ValueError("Primary figure targets must be to subset of table targets.")
    if not set(np.round(mu_targets_diagnostic, 12)).issubset(set(np.round(mu_targets_tables, 12))):
        raise ValueError("Diagnostic figure targets must be to subset of table targets.")
    if not math.isclose(float(args.mu_c), 8.0, rel_tol=0.0, abs_tol=1.0e-12):
        raise ValueError("For Milestone 3F.5, mu_c must remain 8.0.")
    if str(COMPONENT).upper() != "N":
        raise ValueError("This runner is fixed to component N.")


def _load_e_selection(source_e_output: Path, n_records: int) -> pd.DataFrame:
    selected = pd.read_csv(source_e_output / "selection" / "selected_records.csv")
    required = {"RecordID", "EventID", "StationID", "Component", "selection_rank", "h5_path", "f_lc_H", "T_C_H"}
    missing = sorted(required - set(selected.columns))
    if missing:
        raise ValueError(f"Selection E previous without required columns: {missing}")
    selected = selected.copy()
    selected["selection_rank"] = pd.to_numeric(selected["selection_rank"], errors="coerce")
    selected = selected.sort_values(["selection_rank", "RecordID"], kind="mergesort").head(n_records).reset_index(drop=True)
    if not (selected["Component"].astype(str).str.upper() == "E").all():
        raise ValueError("The selection source must correspond to component E.")
    return selected


def _build_matched_records(selected_e: pd.DataFrame, warnings: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, row in selected_e.iterrows():
        record = row.to_dict()
        component_e_available = False
        component_n_available = False
        reason = ""
        try:
            signals = _load_common_record_signals(record)
            component_e_available = _signal_available(signals, "E")
            component_n_available = _signal_available(signals, "N")
            if not component_n_available:
                reason = "N_processed_unavailable_or_nonfinite"
        except Exception as exc:  # noqa: BLE001
            reason = f"load_failed:{exc}"
        used = bool(component_n_available)
        if not used:
            warnings.append(f"{record.get('RecordID')}: component N no available; record excluded of the pilot N.")
        rows.append(
            {
                "RecordID_E_source": record.get("RecordID"),
                "RecordID_N": record.get("RecordID") if used else "",
                "EventID": record.get("EventID"),
                "StationID": record.get("StationID"),
                "Component_E_available": bool(component_e_available),
                "Component_N_available": bool(component_n_available),
                "used_in_N_pilot": used,
                "reason_if_not_used": reason,
            }
        )
    return pd.DataFrame(rows)


def _signal_available(signals: dict[str, dict[str, Any]], component: str) -> bool:
    if component not in signals:
        return False
    acc = np.asarray(signals[component].get("acc", []), dtype=float)
    return bool(acc.size > 1 and np.all(np.isfinite(acc)))


def _build_selected_records_n(selected_e: pd.DataFrame, matched: pd.DataFrame, source_e_output: Path) -> pd.DataFrame:
    used_ids = set(matched.loc[matched["used_in_N_pilot"].astype(bool), "RecordID_E_source"].astype(str))
    selected = selected_e.loc[selected_e["RecordID"].astype(str).isin(used_ids)].copy()
    selected["Component"] = COMPONENT
    selected["source_pilot"] = "pilot_N"
    selected["matched_E_record"] = True
    selected["E_pilot_available"] = True
    selected["RecordID_E_source"] = selected["RecordID"].astype(str)
    selected["RecordID_N"] = selected["RecordID"].astype(str)
    selected["source_e_pilot_selection"] = _relative_to_project(source_e_output / "selection" / "selected_records.csv")
    availability = matched.set_index("RecordID_E_source")
    selected["Component_E_available"] = selected["RecordID"].map(availability["Component_E_available"]).astype(bool)
    selected["Component_N_available"] = selected["RecordID"].map(availability["Component_N_available"]).astype(bool)
    return selected.reset_index(drop=True)


def _prepare_filter_selection(filter_selection_e: pd.DataFrame, periods: np.ndarray) -> pd.DataFrame:
    required = {"T", "filter_case", "case_id", "f_lc", "T_C_requested", "eta_requested"}
    missing = sorted(required - set(filter_selection_e.columns))
    if missing:
        raise ValueError(f"Tabla of cutoffs E without required columns: {missing}")
    filter_selection = filter_selection_e.copy()
    filter_selection["T"] = pd.to_numeric(filter_selection["T"], errors="coerce")
    filter_selection["f_lc"] = pd.to_numeric(filter_selection["f_lc"], errors="coerce")
    period_values = set(np.round(periods.astype(float), 12))
    available_periods = set(np.round(filter_selection["T"].dropna().astype(float), 12))
    if period_values != available_periods:
        raise ValueError(f"The periods requested do not match with cutoffs E: requested={period_values}, source={available_periods}")
    return filter_selection.sort_values(["T", "filter_case"], kind="mergesort").reset_index(drop=True)


def _validate_filter_reuse(filter_selection_e: pd.DataFrame, filter_selection_n: pd.DataFrame, source_filter_grid: pd.DataFrame) -> None:
    compare_columns = ["T", "filter_case", "eta_target", "target_f_lc", "case_id", "f_lc", "T_C_requested", "selection_method", "availability_flag", "nearest_abs_f_lc_error", "eta_requested"]
    missing_e = sorted(set(compare_columns) - set(filter_selection_e.columns))
    missing_n = sorted(set(compare_columns) - set(filter_selection_n.columns))
    if missing_e or missing_n:
        raise ValueError(f"Do not can validar reuse of cutoffs; missing columns E={missing_e}, N={missing_n}")
    left = filter_selection_e[compare_columns].fillna("").astype(str).reset_index(drop=True)
    right = filter_selection_n[compare_columns].fillna("").astype(str).reset_index(drop=True)
    if not left.equals(right):
        raise ValueError("The cutoffs of the pilot N do not match exactly with the cutoffs used in pilot E.")
    selected_case_ids = set(filter_selection_n["case_id"].astype(str))
    grid_case_ids = set(source_filter_grid["case_id"].astype(str))
    missing_cases = sorted(selected_case_ids - grid_case_ids)
    if missing_cases:
        raise ValueError(f"The cutoffs selected no there isn in the grid source: {missing_cases}")


def _tag_pilot_rows(frame: pd.DataFrame) -> pd.DataFrame:
    tagged = frame.copy()
    if "source_pilot" not in tagged:
        tagged.insert(0, "source_pilot", "pilot_N")
    else:
        tagged["source_pilot"] = "pilot_N"
    tagged["matched_E_record"] = True
    tagged["E_pilot_available"] = True
    return tagged


def _run_pilot_n_validations(
    *,
    source_e_output: Path,
    selected_n: pd.DataFrame,
    matched: pd.DataFrame,
    filter_selection_e: pd.DataFrame,
    filter_selection_n: pd.DataFrame,
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
    mu_targets_primary: np.ndarray,
    warnings: list[str],
) -> None:
    if not source_e_output.exists():
        raise FileNotFoundError("No there is output 35.")
    if selected_n["RecordID"].nunique() != int(matched["used_in_N_pilot"].sum()):
        raise ValueError("It lost a key of matching E/N to the build selected_records N.")
    if not (selected_n["Component"].astype(str).str.upper() == COMPONENT).all():
        raise ValueError("selected_records.csv of the pilot N contains components that no son N.")
    if set(response["Component"].astype(str).unique()) != {COMPONENT}:
        raise ValueError("The computed response no is restricted to component N.")
    if "GM" in set(response["Component"].astype(str).unique()):
        raise ValueError("Este milestone must not generate GM.")
    if "E" in set(response["Component"].astype(str).unique()):
        raise ValueError("It detected recalculation of component E instead of readout from output 35.")
    if any(math.isclose(float(value), 8.0, rel_tol=0.0, abs_tol=1.0e-12) for value in mu_targets_primary):
        raise ValueError("mu=8 appears in configuration of figures main.")
    _validate_filter_reuse(filter_selection_e, filter_selection_n, pd.DataFrame({"case_id": filter_selection_n["case_id"].astype(str).unique()}))
    invalid_range_values = sorted(set(r_mu["range_flag"].dropna().astype(str)) - set(RANGE_FLAGS))
    if invalid_range_values:
        raise ValueError(f"range_flag invalid: {invalid_range_values}")
    if {"True", "False", "collapsed"} & set(r_mu["range_flag"].dropna().astype(str)):
        raise ValueError("collapse_flag/collapsed appears used as range_flag.")
    theta_invalid = degradation["theta_R_mu"].notna() & (
        (degradation["benchmark_range_flag"].astype(str) != "ok") | (degradation["filtered_range_flag"].astype(str) != "ok")
    )
    if theta_invalid.any():
        raise ValueError("theta_R_mu is computed with benchmark or invalid filtered case.")
    nonfinite_critical = response[["F_y", "u_y", "u_max", "u_e_max", "u_e_max_benchmark", "mu", "C_R0"]].isna().any(axis=1)
    if nonfinite_critical.any():
        warnings.append(f"{int(nonfinite_critical.sum())} rows of response have non-finite in columns critical.")
    expected_rmu_rows = selected_n["RecordID"].nunique() * filter_selection_n.shape[0] * r_mu["mu_target"].nunique()
    if len(r_mu) != expected_rmu_rows:
        raise ValueError(f"Filas R_mu inesperadas: {len(r_mu)} != {expected_rmu_rows}")
    if degradation.empty:
        raise ValueError("Tabla of degradation empty.")


def _read_e_tables_for_figures(source_e_output: Path) -> dict[str, pd.DataFrame]:
    return {
        "r_mu": pd.read_csv(source_e_output / "response" / "per_case_r_mu.csv"),
        "degradation": pd.read_csv(source_e_output / "response" / "per_case_degradation.csv"),
        "monotonicity": pd.read_csv(source_e_output / "response" / "monotonicity_diagnostics.csv"),
    }


def _compute_component_comparison_summary(source_e_output: Path, r_mu_n: pd.DataFrame, degradation_n: pd.DataFrame) -> pd.DataFrame:
    r_mu_e = pd.read_csv(source_e_output / "response" / "per_case_r_mu.csv")
    degradation_e = pd.read_csv(source_e_output / "response" / "per_case_degradation.csv")
    base_e = _comparison_base(r_mu_e, degradation_e, "E")
    base_n = _comparison_base(r_mu_n, degradation_n, COMPONENT)
    keys = ["T", "mu_target", "filter_case", "eta_bin"]
    all_keys = pd.concat([base_e[keys], base_n[keys]], ignore_index=True).drop_duplicates().sort_values(keys)
    rows: list[dict[str, Any]] = []
    for _, key_row in all_keys.iterrows():
        row: dict[str, Any] = {column: key_row[column] for column in keys}
        groups = {
            "E": _select_key(base_e, key_row),
            COMPONENT: _select_key(base_n, key_row),
        }
        for component, group in groups.items():
            suffix = component
            row[f"n_{suffix}"] = int(len(group))
            row[f"frac_ok_{suffix}"] = _fraction(group["range_flag"].astype(str) == "ok") if len(group) else math.nan
            row[f"frac_underestimation_fail_{suffix}"] = _fraction(_bool_series(group["underestimation_fail"])) if len(group) else math.nan
            row[f"frac_overestimation_fail_{suffix}"] = _fraction(_bool_series(group["overestimation_fail"])) if len(group) else math.nan
            row[f"frac_above_range_{suffix}"] = _fraction(group["range_flag"].astype(str) == "above_range") if len(group) else math.nan
            row[f"frac_strong_non_monotonic_{suffix}"] = _fraction(group["monotonicity_flag"].astype(str) == "strong_non_monotonic") if len(group) else math.nan
            row[f"theta_R_mu_median_{suffix}"] = _nanmedian(group["theta_R_mu"]) if len(group) else math.nan
        row["delta_theta_R_mu_median_N_minus_E"] = _safe_subtract(row["theta_R_mu_median_N"], row["theta_R_mu_median_E"])
        rows.append(row)
    return pd.DataFrame(rows)


def _comparison_base(r_mu: pd.DataFrame, degradation: pd.DataFrame, component: str) -> pd.DataFrame:
    keys = ["RecordID", "Component", "T", "filter_case", "case_id", "mu_target"]
    degradation_columns = keys + ["theta_R_mu", "underestimation_fail", "overestimation_fail", "acceptability_flag"]
    merged = r_mu.merge(degradation[degradation_columns], on=keys, how="left")
    merged["Component"] = component
    merged["eta_bin"] = merged["eta"].map(_eta_bin)
    return merged


def _select_key(frame: pd.DataFrame, key_row: pd.Series) -> pd.DataFrame:
    mask = (
        np.isclose(frame["T"].astype(float), float(key_row["T"]))
        & np.isclose(frame["mu_target"].astype(float), float(key_row["mu_target"]))
        & (frame["filter_case"].astype(str) == str(key_row["filter_case"]))
        & (frame["eta_bin"].astype(str) == str(key_row["eta_bin"]))
    )
    return frame.loc[mask].copy()


def _generate_figures(
    *,
    dirs: dict[str, Path],
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
    e_tables: dict[str, pd.DataFrame],
    mu_targets_primary: np.ndarray,
    mu_targets_diagnostic: np.ndarray,
) -> list[Path]:
    del mu_targets_diagnostic
    primary_targets = [float(value) for value in mu_targets_primary]
    paths = [
        _plot_theta_rmu_vs_eta_n(dirs["figures_paper"] / "01_theta_Rmu_vs_eta_N.png", degradation, primary_targets),
        _plot_rmu_benchmark_vs_filtered_n(dirs["figures_paper"] / "02_Rmu_benchmark_vs_filtered_N.png", degradation, primary_targets),
        _plot_mu_vs_r_examples_n(dirs["figures_diagnostic"] / "03_mu_vs_R_examples_N.png", response),
        _plot_flags_summary_n(dirs["figures_diagnostic"] / "04_flags_summary_N.png", r_mu, monotonicity),
        _plot_theta_rmu_vs_eta_e_vs_n(
            dirs["figures_paper"] / "05_theta_Rmu_vs_eta_E_vs_N.png",
            e_tables["degradation"],
            degradation,
            primary_targets,
        ),
        _plot_underestimation_fraction_e_vs_n(
            dirs["figures_diagnostic"] / "06_underestimation_fraction_E_vs_N.png",
            e_tables["degradation"],
            degradation,
            primary_targets,
        ),
        _plot_range_flag_e_vs_n(dirs["figures_diagnostic"] / "07_range_flag_E_vs_N.png", e_tables["r_mu"], r_mu),
        _plot_monotonicity_e_vs_n(
            dirs["figures_diagnostic"] / "08_monotonicity_E_vs_N.png",
            e_tables["monotonicity"],
            monotonicity,
        ),
    ]
    return paths


def _plot_theta_rmu_vs_eta_n(path: Path, degradation: pd.DataFrame, primary_targets: list[float]) -> Path:
    fig, axis = plt.subplots(figsize=(8.5, 5.8))
    data = degradation[
        degradation["mu_target"].astype(float).isin(primary_targets)
        & (degradation["range_flag"].astype(str) == "ok")
        & np.isfinite(degradation["theta_R_mu"])
    ].copy()
    if data.empty:
        _placeholder_axis(axis, "There are no theta_R_mu finite with range_flag=ok.")
    else:
        scatter = axis.scatter(data["eta"], data["theta_R_mu"], c=data["mu_target"], cmap="plasma", alpha=0.5, edgecolor="none")
        for value, style in [(0.90, ":"), (1.00, "-"), (1.10, ":")]:
            axis.axhline(value, color="black", linestyle=style, linewidth=1.0)
        fig.colorbar(scatter, ax=axis, label="mu_target")
        axis.set_xlabel("eta = f_lc T")
        axis.set_ylabel("theta_R_mu")
        axis.set_title("Component N: theta_R_mu vs eta")
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_rmu_benchmark_vs_filtered_n(path: Path, degradation: pd.DataFrame, primary_targets: list[float]) -> Path:
    fig, axis = plt.subplots(figsize=(7.5, 6.5))
    data = degradation[
        degradation["mu_target"].astype(float).isin(primary_targets)
        & (degradation["range_flag"].astype(str) == "ok")
        & np.isfinite(degradation["R_mu_benchmark"])
        & np.isfinite(degradation["R_mu_filtered"])
    ].copy()
    if data.empty:
        _placeholder_axis(axis, "There are no pares R_mu finite with range_flag=ok.")
    else:
        scatter = axis.scatter(
            data["R_mu_benchmark"],
            data["R_mu_filtered"],
            c=data["mu_target"],
            cmap="viridis",
            alpha=0.65,
            edgecolor="none",
        )
        limit_min = float(np.nanmin([data["R_mu_benchmark"].min(), data["R_mu_filtered"].min(), 1.0]))
        limit_max = float(np.nanmax([data["R_mu_benchmark"].max(), data["R_mu_filtered"].max(), 8.0]))
        axis.plot([limit_min, limit_max], [limit_min, limit_max], color="black", linestyle="--", linewidth=1.0)
        fig.colorbar(scatter, ax=axis, label="mu_target")
        axis.set_xlabel("R_mu(T_C0)")
        axis.set_ylabel("R_mu(T_C)")
        axis.set_title("Component N: R_mu benchmark vs filtering")
        axis.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_mu_vs_r_examples_n(path: Path, response: pd.DataFrame) -> Path:
    records = response["RecordID"].drop_duplicates().head(2).tolist()
    periods = [1.0, 3.0]
    fig, axes = plt.subplots(len(records), len(periods), figsize=(11, 4.5 * max(len(records), 1)), squeeze=False)
    for row_index, record_id in enumerate(records):
        for col_index, period in enumerate(periods):
            axis = axes[row_index][col_index]
            subset = response.loc[
                (response["RecordID"] == record_id)
                & np.isclose(response["T"].astype(float), period)
                & (response["Component"] == COMPONENT)
            ].copy()
            for filter_case, group in subset.groupby("filter_case", sort=False):
                axis.plot(group["R"].astype(float), group["mu"].astype(float), marker="o", linewidth=1.2, label=filter_case)
            axis.axhline(8.0, color="black", linestyle="--", linewidth=1.0, label="mu=8" if row_index == 0 and col_index == 0 else None)
            axis.set_title(f"{record_id}, N, T={period:g}s")
            axis.set_xlabel("R")
            axis.set_ylabel("mu(R)")
            axis.grid(True, alpha=0.25)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_flags_summary_n(path: Path, r_mu: pd.DataFrame, monotonicity: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 4, figsize=(17.5, 4.5))
    panels = [
        (r_mu["range_flag"].value_counts().reindex(RANGE_FLAGS, fill_value=0), "range_flag"),
        (monotonicity["monotonicity_flag"].value_counts().reindex(MONOTONICITY_FLAGS, fill_value=0), "monotonicity_flag"),
        (r_mu["collapse_flag"].astype(bool).value_counts().reindex([False, True], fill_value=0), "collapse_flag"),
        (r_mu["collapse_mode"].value_counts().reindex(COLLAPSE_MODES, fill_value=0), "collapse_mode"),
    ]
    for axis, (counts, title) in zip(axes, panels, strict=True):
        counts.plot(kind="bar", ax=axis, color="#4C78A8")
        axis.set_title(title)
        axis.set_ylabel("count")
        axis.tick_forms(axis="x", rotation=35)
        axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_theta_rmu_vs_eta_e_vs_n(path: Path, degradation_e: pd.DataFrame, degradation_n: pd.DataFrame, primary_targets: list[float]) -> Path:
    e = degradation_e.copy()
    n = degradation_n.copy()
    e["Component"] = "E"
    n["Component"] = COMPONENT
    data = pd.concat([e, n], ignore_index=True)
    data = data[
        data["mu_target"].astype(float).isin(primary_targets)
        & (data["range_flag"].astype(str) == "ok")
        & np.isfinite(data["theta_R_mu"])
    ].copy()
    targets = sorted(data["mu_target"].dropna().astype(float).unique().tolist())
    ncols = 3
    nrows = max(1, math.ceil(max(len(targets), 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(14, 4.2 * nrows), squeeze=False, sharex=True, sharey=True)
    colors = {"E": "#4C78A8", COMPONENT: "#F58518"}
    for index, target in enumerate(targets):
        axis = axes[index // ncols][index % ncols]
        subset = data[np.isclose(data["mu_target"].astype(float), target)]
        for component, group in subset.groupby("Component"):
            axis.scatter(group["eta"], group["theta_R_mu"], s=18, alpha=0.5, color=colors.get(component, "0.4"), label=component)
        for value, style in [(0.90, ":"), (1.00, "-"), (1.10, ":")]:
            axis.axhline(value, color="black", linestyle=style, linewidth=0.9)
        axis.set_title(f"mu_target={target:g}")
        axis.grid(True, alpha=0.25)
    for index in range(len(targets), nrows * ncols):
        axes[index // ncols][index % ncols].axis("off")
    axes[0][0].legend(loc="best")
    fig.supxlabel("eta = f_lc T")
    fig.supylabel("theta_R_mu")
    fig.suptitle("theta_R_mu vs eta: E vs N", y=0.995)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_underestimation_fraction_e_vs_n(path: Path, degradation_e: pd.DataFrame, degradation_n: pd.DataFrame, primary_targets: list[float]) -> Path:
    e = degradation_e.copy()
    n = degradation_n.copy()
    e["Component"] = "E"
    n["Component"] = COMPONENT
    data = pd.concat([e, n], ignore_index=True)
    data = data[data["mu_target"].astype(float).isin(primary_targets)].copy()
    summary = data.groupby(["Component", "mu_target"], as_index=False)["underestimation_fail"].mean()
    pivot = summary.pivot(index="mu_target", columns="Component", values="underestimation_fail").reindex(primary_targets)
    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    pivot.plot(kind="bar", ax=axis, color=["#4C78A8", "#F58518"])
    axis.set_xlabel("mu_target")
    axis.set_ylabel("fraction underestimation_fail")
    axis.set_title("Underestimation fail: E vs N")
    axis.tick_forms(axis="x", rotation=0)
    axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_range_flag_e_vs_n(path: Path, r_mu_e: pd.DataFrame, r_mu_n: pd.DataFrame) -> Path:
    e = r_mu_e.copy()
    n = r_mu_n.copy()
    e["Component"] = "E"
    n["Component"] = COMPONENT
    data = pd.concat([e, n], ignore_index=True)
    counts = pd.crosstab(data["Component"], data["range_flag"], normalize="index").reindex(columns=RANGE_FLAGS, fill_value=0.0)
    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    counts.plot(kind="bar", ax=axis, color=["#54A24B", "#B279A2", "#E45756", "#9D755D"])
    axis.set_xlabel("Component")
    axis.set_ylabel("fraction")
    axis.set_title("range_flag: E vs N")
    axis.tick_forms(axis="x", rotation=0)
    axis.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_monotonicity_e_vs_n(path: Path, monotonicity_e: pd.DataFrame, monotonicity_n: pd.DataFrame) -> Path:
    e = monotonicity_e.copy()
    n = monotonicity_n.copy()
    e["Component"] = "E"
    n["Component"] = COMPONENT
    data = pd.concat([e, n], ignore_index=True)
    counts = pd.crosstab(data["Component"], data["monotonicity_flag"], normalize="index").reindex(columns=MONOTONICITY_FLAGS, fill_value=0.0)
    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    counts.plot(kind="bar", ax=axis, color=["#4C78A8", "#F2CF5B", "#E45756", "#9D755D"])
    axis.set_xlabel("Component")
    axis.set_ylabel("fraction")
    axis.set_title("monotonicity_flag: E vs N")
    axis.tick_forms(axis="x", rotation=0)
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
    source_e_output: Path,
    source_filter_grid_path: Path,
    runner_49_path: Path,
    runner_51_path: Path,
    restriction_paths: list[Path],
    restricted_ids: set[str],
    selected_n: pd.DataFrame,
    matched: pd.DataFrame,
    filter_selection: pd.DataFrame,
    periods: np.ndarray,
    r_grid: np.ndarray,
    mu_targets_tables: np.ndarray,
    mu_targets_primary: np.ndarray,
    mu_targets_diagnostic: np.ndarray,
) -> dict[str, Any]:
    return {
        "T_LIST": periods.tolist(),
        "DAMPING": float(args.damping),
        "HYSTERESIS_MODEL": HYSTERESIS_MODEL,
        "COMPONENT": COMPONENT,
        "R_GRID": r_grid.tolist(),
        "MU_TARGETS_TABLES": mu_targets_tables.tolist(),
        "MU_TARGETS_PRIMARY_FIGURES": mu_targets_primary.tolist(),
        "MU_TARGETS_DIAGNOSTIC_FIGURES": mu_targets_diagnostic.tolist(),
        "MU_C": float(args.mu_c),
        "N_RECORDS": int(selected_n["RecordID"].nunique()),
        "N_RECORDS_E_SOURCE": int(matched.shape[0]),
        "ALPHA_EH": float(args.alpha),
        "FILTER_ORDER": int(args.filter_order),
        "FILTER_SELECTION": {
            "option": "C_reuse_existing_cuts_nearest_by_period",
            "source": _relative_to_project(source_e_output / "selection" / "selected_filter_cases.csv"),
            "eta_convention": "eta = T/T_C = effective_f_lc * T",
            "selected_cases": filter_selection.to_dict(orient="records"),
        },
        "matching": {
            "source_E_selection": _relative_to_project(source_e_output / "selection" / "selected_records.csv"),
            "matched_records": int(matched["used_in_N_pilot"].sum()),
            "unmatched_records": int((~matched["used_in_N_pilot"].astype(bool)).sum()),
        },
        "DEC_009": {
            "restriction_paths": [_relative_to_project(path) for path in restriction_paths],
            "restricted_record_ids_loaded": len(restricted_ids),
            "source_E_selection_revalidated": True,
            "derived_N_selection_revalidated": True,
        },
        "identity_tolerance": float(args.identity_tolerance),
        "acceptability_criterion": {
            "acceptable_symmetric": "0.90 <= theta_R_mu <= 1.10",
            "tolerance": float(args.acceptability_tolerance),
        },
        "paths": {
            "project_root": str(PROJECT_ROOT),
            "source_e_output": _relative_to_project(source_e_output),
            "source_filter_grid": _relative_to_project(source_filter_grid_path),
            "runner_49": _relative_to_project(runner_49_path),
            "runner_51_reused": _relative_to_project(runner_51_path),
            "output_dir": _relative_to_project(output_dir),
            "script": _relative_to_project(Path(__file__)),
        },
        "signal_policy": {
            "component": COMPONENT,
            "base_signal": "H5 Processed_data acceleration used by Milestone 32/Milestone 3F.3 selection",
            "degraded_signal": "pilot_common acausal frequency-domain high-pass degradation on H5 processed acceleration",
            "no_raw_reprocessing": True,
            "no_baseline_reestimation": True,
            "no_E_recomputestion": True,
            "no_GM": True,
            "no_IMK": True,
            "no_new_filter_cuts": True,
            "no_R_grid_densification": True,
            "no_R_max_extension": True,
            "no_EH_solver_modification": True,
        },
        "project_config_files": {key: str(value) for key, value in config.get("config_files", {}).items()},
    }


def _build_run_summary(
    *,
    selected_n: pd.DataFrame,
    matched: pd.DataFrame,
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
    computational_health: pd.DataFrame,
    flags_summary: pd.DataFrame,
    component_comparison: pd.DataFrame,
    figure_paths: list[Path],
    run_counters: dict[str, int],
    warnings: list[str],
    errors: list[str],
    elapsed_seconds: float,
) -> dict[str, Any]:
    comparison_common = component_comparison.loc[
        component_comparison["n_E"].fillna(0).astype(int).gt(0)
        & component_comparison["n_N"].fillna(0).astype(int).gt(0)
        & np.isfinite(component_comparison["delta_theta_R_mu_median_N_minus_E"])
    ]
    return {
        "n_records": int(selected_n["RecordID"].nunique()),
        "n_E_source_records": int(matched.shape[0]),
        "n_matched_E_N": int(matched["used_in_N_pilot"].sum()),
        "components": [COMPONENT],
        "n_response_rows": int(len(response)),
        "n_r_mu_rows": int(len(r_mu)),
        "n_degradation_rows": int(len(degradation)),
        "n_monotonicity_rows": int(len(monotonicity)),
        "n_health_rows": int(len(computational_health)),
        "n_flags_summary_rows": int(len(flags_summary)),
        "n_component_comparison_rows": int(len(component_comparison)),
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
        "theta_R_mu_finite_count": int(np.isfinite(degradation["theta_R_mu"]).sum()) if not degradation.empty else 0,
        "delta_theta_R_mu_median_N_minus_E_median": _nanmedian(comparison_common["delta_theta_R_mu_median_N_minus_E"]),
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
    selected_n: pd.DataFrame,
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
        "records_processed": int(selected_n["RecordID"].nunique()),
        "components": [COMPONENT],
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
    source_e_output: Path,
    source_filter_grid_path: Path,
    runner_49_path: Path,
    runner_51_path: Path,
    selected_n: pd.DataFrame,
    matched: pd.DataFrame,
    filter_selection: pd.DataFrame,
    summary: dict[str, Any],
    response: pd.DataFrame,
    r_mu: pd.DataFrame,
    degradation: pd.DataFrame,
    monotonicity: pd.DataFrame,
    flags_summary: pd.DataFrame,
    component_comparison: pd.DataFrame,
    warnings: list[str],
    git_status_final: str,
) -> None:
    record_columns = ["selection_rank", "RecordID_E_source", "RecordID_N", "Component", "Mw", "TectonicType", "PGA_Hmax", "f_lc_H", "T_C_H"]
    records_md = _df_to_markdown(selected_n[record_columns])
    matched_md = _df_to_markdown(matched)
    filter_md = _df_to_markdown(
        filter_selection[["T", "filter_case", "eta_target", "target_f_lc", "case_id", "f_lc", "eta_requested", "availability_flag"]]
    )
    range_md = _df_to_markdown(pd.Series(summary["range_flag_counts"], name="count").rename_axis("range_flag").reset_index())
    mono_md = _df_to_markdown(pd.Series(summary["monotonicity_flag_counts"], name="count").rename_axis("monotonicity_flag").reset_index())
    collapse_md = _df_to_markdown(pd.Series(summary["collapse_mode_counts_response"], name="count").rename_axis("collapse_mode").reset_index())
    accept_md = _df_to_markdown(pd.Series(summary["acceptability_flag_counts"], name="count").rename_axis("acceptability_flag").reset_index())
    comparison_md = _df_to_markdown(
        component_comparison[
            [
                "T",
                "mu_target",
                "filter_case",
                "eta_bin",
                "n_E",
                "n_N",
                "frac_ok_E",
                "frac_ok_N",
                "frac_underestimation_fail_E",
                "frac_underestimation_fail_N",
                "frac_above_range_E",
                "frac_above_range_N",
                "theta_R_mu_median_E",
                "theta_R_mu_median_N",
                "delta_theta_R_mu_median_N_minus_E",
            ]
        ].head(30)
    )
    report = f"""# Milestone 3F.5 — Pilot R_mu component N

## Objective

Run to second controlled inverse-metrics pilot for component `N`, preserving the `E` pilot logic, to evaluate whether `theta_R_mu`, `range_flag`, `monotonicity_flag`, `underestimation_fail`, and `above_range` patterns depend on horizontal orientation.

## Inputs used

- Output E read for selection and comparison: `{_relative_to_project(source_e_output)}`.
- Selection E previous: `{_relative_to_project(source_e_output / "selection" / "selected_records.csv")}`.
- Cutoffs used: `{_relative_to_project(source_e_output / "selection" / "selected_filter_cases.csv")}`.
- Grid source of cutoffs existing: `{_relative_to_project(source_filter_grid_path)}`.
- Mechanics reusable of signals/degradation: `filtering_effect.damiani_sensitivity.pilot_common`.
- Runner that originated the grid Milestone 32: `{_relative_to_project(runner_49_path)}`.
- Runner reused for logic `R_mu`: `{_relative_to_project(runner_51_path)}`.

## Confirmaciones methodological

- Component used: `N`.
- Component `E`: does not recomputed; only is read CSV of `outputs/35_r_mu_sensitivity_pilot/`.
- GM horizontal: no used.
- IMK: no used.
- Grid `R`: no densificada.
- `R_max`: no extendido.
- Cutoffs of filter: does not generateon cutoffs new.
- Solver EH: does not modified.
- Signals: does not reprocessed from raw or is recomputed baseline.
- Identidad formal: `mu = R C_R0`; does not used `mu = R C_R`.
- `mu_c=8`: kept como threshold operativo and target tabular/diagnostic.

## Configuretion ejecutada

- `T_LIST`: {T_LIST_DEFAULT}.
- `DAMPING`: `0.05`.
- `HYSTERESIS_MODEL`: `EH`.
- `COMPONENT`: `N`.
- `R_GRID`: {R_GRID_DEFAULT}.
- `MU_TARGETS_TABLES`: {MU_TARGETS_TABLES_DEFAULT}.
- `MU_TARGETS_PRIMARY_FIGURES`: {MU_TARGETS_PRIMARY_FIGURES_DEFAULT}.
- `MU_TARGETS_DIAGNOSTIC_FIGURES`: {MU_TARGETS_DIAGNOSTIC_FIGURES_DEFAULT}.
- `MU_C`: `8.0`.
- `ETA`: `effective_f_lc * T`.

## Records used and matching E/N

Records used: {summary["n_records"]} of {summary["n_E_source_records"]} records source E.

{matched_md}

### Selection effective N

{records_md}

## Selection of filters

It reused exactly the cutoffs existing of the pilot E by period.

{filter_md}

## Number total of solves

- Solves elastics: {summary["n_elastic_solves"]}.
- Solves no lineares EH: {summary["n_nonlinear_solves"]}.
- Filas of response: {summary["n_total_solves_or_response_rows"]}.
- Warnings of solver: {summary["n_solver_warnings"]}.
- Errores of solver: {summary["n_solver_errors"]}.

## Tablas generadas

- `selection/selected_records.csv`: {len(selected_n)} rows.
- `selection/matched_records_E_N.csv`: {len(matched)} rows.
- `response/per_run_response.csv`: {len(response)} rows.
- `response/per_case_r_mu.csv`: {len(r_mu)} rows.
- `response/per_case_degradation.csv`: {len(degradation)} rows.
- `response/monotonicity_diagnostics.csv`: {len(monotonicity)} rows.
- `quality/computational_health_by_record.csv`: {summary["n_health_rows"]} rows.
- `quality/flags_summary.csv`: {len(flags_summary)} rows.
- `quality/component_comparison_summary.csv`: {len(component_comparison)} rows.

## Summary of range_flag

{range_md}

## Summary of monotonicity_flag

{mono_md}

## Summary of collapse_flag / collapse_mode

{collapse_md}

## Summary of acceptability

{accept_md}

## Identidad mu = R C_R0

- Maximum error absolute: `{summary["max_mu_identity_error"]:.6e}`.

## Comparison E vs N

- Median global of `delta_theta_R_mu_median_N_minus_E`: `{summary["delta_theta_R_mu_median_N_minus_E_median"]}`.
- Primeras rows of `component_comparison_summary.csv`:

{comparison_md}

## Figures generadas

{chr(10).join(f"- `{figure}`" for figure in summary["figures"])}

## What can be concluded

- The output allows contrastar if the patterns of the pilot `E` is repiten in `N` under records, cutoffs and grid `R` controlleds.
- The comparison usa `E` only from CSV previos and keeps traceability of flags separate.

## What cannot be concluded

- No es una inferencia poblacional.
- No evaluates GM horizontal.
- No evaluates IMK ni new modelos of hysteresis.
- No evaluates densification of `R`, `R_max>8` ni new cutoffs.

## Recommended next milestone

If `E` and `N` samplen patterns compatible, the next milestone should prepare GM horizontal reading both components without changing cutoffs or grid `R`; if they diverge, prioritize diagnostic by record/orientation before moving to GM.

## Result of tests

Pending of handoff-out.

## Warnings

{chr(10).join(f"- {warning}" for warning in warnings) if warnings else "- None."}

## git status --short final

```text
{git_status_final}
```
"""
    path.write_text(report, encoding="utf-8")


def _write_manifest(path: Path, output_dir: Path) -> None:
    rows: list[dict[str, Any]] = []
    for file_path in sorted(output_dir.rglob("*")):
        if not file_path.is_file() or file_path.resolve() == path.resolve():
            continue
        relative = _relative_to(file_path, output_dir)
        rows.append(
            {
                "relative_path": relative,
                "file_type": file_path.suffix.lstrip(".").lower() or "unknown",
                "description": _manifest_description(relative),
                "n_rows": _csv_n_rows(file_path) if file_path.suffix.lower() == ".csv" else math.nan,
                "size_bytes": file_path.stat().st_size,
            }
        )
    rows.append(
        {
            "relative_path": _relative_to(path, output_dir),
            "file_type": "csv",
            "description": "Manifest of files generated by the pilot Milestone 3F.5.",
            "n_rows": len(rows) + 1,
            "size_bytes": 0,
        }
    )
    manifest = pd.DataFrame(rows).sort_values("relative_path").reset_index(drop=True)
    manifest.to_csv(path, index=False)


def _manifest_description(relative: str) -> str:
    descriptions = {
        "selection/selected_records.csv": "Records component N selected from the pilot E.",
        "selection/matched_records_E_N.csv": "Matching of availability E/N for the RecordID of the pilot E.",
        "selection/selected_filter_cases.csv": "Cutoffs existing reuseds exactly from the pilot E.",
        "response/per_run_response.csv": "Response by record, component N, period, filter and R.",
        "response/per_case_r_mu.csv": "R_mu by case and target ductility, includedo mu=1.5 and mu=8.",
        "response/per_case_degradation.csv": "Theta_R_mu and theta_R_c against benchmark for component N.",
        "response/monotonicity_diagnostics.csv": "Diagnostics of monotonicity mu(R) for component N.",
        "quality/computational_health_by_record.csv": "Salud computacional by record N.",
        "quality/flags_summary.csv": "Summary aggregated of flags for component N.",
        "quality/component_comparison_summary.csv": "Comparison aggregated E vs N read from outputs 35 and 37.",
        "effective_config.yaml": "Configuretion effective of run.",
        "run_metadata.json": "Metadata technical of execution.",
        "run_summary.json": "Summary cuantitativo of run.",
        "report.md": "Report technical Milestone 3F.5.",
    }
    return descriptions.get(relative, "File generated by pilot Milestone 3F.5.")


def _eta_bin(value: Any) -> str:
    try:
        eta = float(value)
    except (TypeError, ValueError):
        return "missing"
    if not math.isfinite(eta):
        return "missing"
    if eta < 0.2:
        return "<0.2"
    if eta < 0.5:
        return "0.2-0.5"
    if eta < 0.8:
        return "0.5-0.8"
    if eta < 1.2:
        return "0.8-1.2"
    return ">=1.2"


def _fraction(mask: pd.Series) -> float:
    if len(mask) == 0:
        return math.nan
    return float(mask.sum() / len(mask))


def _bool_series(series: pd.Series) -> pd.Series:
    if series.empty:
        return pd.Series(dtype=bool)
    mapped = series.map(lambda value: bool(value) if pd.notna(value) else False)
    return mapped.astype(bool)


def _nanmedian(values: Any) -> float:
    array = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.median(finite)) if finite.size else math.nan


def _safe_subtract(left: Any, right: Any) -> float:
    left_value = _finite_or_nan(left)
    right_value = _finite_or_nan(right)
    if not (math.isfinite(left_value) and math.isfinite(right_value)):
        return math.nan
    return left_value - right_value


def _safe_max_abs(values: Any) -> float:
    array = pd.to_numeric(pd.Series(values), errors="coerce").to_numpy(dtype=float)
    finite = array[np.isfinite(array)]
    return float(np.max(np.abs(finite))) if finite.size else math.nan


def _value_counts_dict(series: pd.Series) -> dict[str, int]:
    return {str(key): int(value) for key, value in series.value_counts(dropna=False).sort_index().items()}


def _finite_or_nan(value: Any) -> float:
    try:
        candidate = float(value)
    except (TypeError, ValueError):
        return math.nan
    return candidate if math.isfinite(candidate) else math.nan


def _placeholder_axis(axis: plt.Axes, message: str) -> None:
    axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
    axis.set_axis_off()


def _write_yaml(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(yaml.safe_dump(_json_safe(payload), sort_keys=False, allow_unicode=True), encoding="utf-8")


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(_json_safe(payload), indent=2, ensure_ascii=False), encoding="utf-8")


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _file_metadata(path: Path) -> dict[str, Any]:
    exists = path.exists()
    return {
        "path": _relative_to_project(path),
        "exists": exists,
        "size_bytes": path.stat().st_size if exists and path.is_file() else math.nan,
        "modified_utc": datetime.fromtimestamp(path.stat().st_mtime, tz=UTC).isoformat() if exists else None,
    }


def _csv_n_rows(path: Path) -> int:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return max(sum(1 for _ in handle) - 1, 0)
    except UnicodeDecodeError:
        return math.nan


def _df_to_markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_Sin rows._"
    display = frame.copy()
    for column in display.columns:
        display[column] = display[column].map(_markdown_cell)
    header = "| " + " | ".join(display.columns.astype(str)) + " |"
    separator = "| " + " | ".join(["---"] * len(display.columns)) + " |"
    rows = ["| " + " | ".join(row) + " |" for row in display.astype(str).to_numpy()]
    return "\n".join([header, separator, *rows])


def _markdown_cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if not math.isfinite(value):
            return ""
        if abs(value) >= 1000 or (0 < abs(value) < 0.001):
            return f"{value:.4e}"
        return f"{value:.6g}"
    text = str(value)
    return text.replace("|", "\\|").replace("\n", " ")


def _relative_to_project(path: Path) -> str:
    return _relative_to(path, PROJECT_ROOT)


def _relative_to(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _git_status_short() -> str:
    return _run_git(["status", "--short"])


def _git_commit_hash() -> str:
    return _run_git(["rev-parse", "HEAD"])


def _run_git(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
    except OSError:
        return ""
    return completed.stdout.strip()


def _safe_user() -> str | None:
    try:
        import getpass

        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return None


if __name__ == "__main__":
    main()
