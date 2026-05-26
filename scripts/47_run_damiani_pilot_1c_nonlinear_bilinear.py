"""Run Damiani pilot 1C with nonlinear bilinear elastic-hardening SDOF response."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from efecto_filtrado.processing.response_spectra import compute_response_history_single_period


OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "30_damiani_pilot_1c_nonlinear_bilinear"
SELECTED_RECORD_JSON_DEFAULT = PROJECT_ROOT / "outputs" / "28_damiani_pilot_1_record" / "selection" / "selected_record.json"
FILTER_GRID_DEFAULT = PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "filter_grid" / "filter_grid.csv"
ELASTIC_DENSE_DEFAULT = (
    PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "response" / "elastic_sdof_response_dense.csv"
)
ELASTIC_GM_DEFAULT = (
    PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "response" / "elastic_sdof_response_horizontal_gm.csv"
)
ELASTIC_CROSSINGS_DEFAULT = (
    PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "response" / "theta_crossings_0p9.csv"
)
PILOT28_REPORT_DEFAULT = PROJECT_ROOT / "outputs" / "28_damiani_pilot_1_record" / "report.md"
PILOT29_REPORT_DEFAULT = PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "report.md"
PILOT29_UNITS_CHECK_DEFAULT = (
    PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "validation" / "sdof_units_check.md"
)
PILOT1B_SCRIPT = PROJECT_ROOT / "scripts" / "46_run_damiani_pilot_1b_dense_grid.py"

EXPECTED_RECORD_ID = "chRID000231"
EXPECTED_EVENT_ID = "20100227063515"
EXPECTED_STATION_ID = "ANGO01R"
COMPONENTS = ("E", "N")
DEFAULT_PERIODS = (0.5, 1.0, 2.0, 3.0, 4.0)
DEFAULT_R_FACTORS = (2.0, 4.0)
DEFAULT_ALPHA = 0.03
DEFAULT_DAMPING = 0.05
THETA_THRESHOLD = 0.90
DUCTILITY_COLLAPSE_THRESHOLD = 8.0
NEWMARK_BETA = 0.25
NEWMARK_GAMMA = 0.50
NEWTON_TOLERANCE = 1.0e-8
NEWTON_MAX_ITERATIONS = 30
FIGURE_DPI = 180
GRAVITY_CM_S2 = 980.665


@dataclass(frozen=True)
class BilinearMaterialTrial:
    force: float
    tangent: float
    plastic_displacement: float
    yielded: bool


@dataclass(frozen=True)
class BilinearSolverResult:
    period: float
    damping: float
    alpha: float
    k0: float
    c: float
    fy: float
    dy: float
    time: np.ndarray
    relative_displacement: np.ndarray
    relative_velocity: np.ndarray
    relative_acceleration: np.ndarray
    oscillator_absolute_acceleration: np.ndarray
    restoring_force: np.ndarray
    plastic_displacement: np.ndarray
    yielded: np.ndarray
    iteration_counts: np.ndarray
    converged: bool
    warning: str

    @property
    def max_relative_displacement(self) -> float:
        return _safe_absmax(self.relative_displacement)

    @property
    def max_restoring_force(self) -> float:
        return _safe_absmax(self.restoring_force)

    @property
    def max_plastic_displacement(self) -> float:
        return _safe_absmax(self.plastic_displacement)

    @property
    def max_iterations(self) -> int:
        return int(np.max(self.iteration_counts)) if self.iteration_counts.size else 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-record-json", type=Path, default=SELECTED_RECORD_JSON_DEFAULT)
    parser.add_argument("--filter-grid", type=Path, default=FILTER_GRID_DEFAULT)
    parser.add_argument("--elastic-dense", type=Path, default=ELASTIC_DENSE_DEFAULT)
    parser.add_argument("--elastic-gm", type=Path, default=ELASTIC_GM_DEFAULT)
    parser.add_argument("--elastic-crossings", type=Path, default=ELASTIC_CROSSINGS_DEFAULT)
    parser.add_argument("--pilot28-report", type=Path, default=PILOT28_REPORT_DEFAULT)
    parser.add_argument("--pilot29-report", type=Path, default=PILOT29_REPORT_DEFAULT)
    parser.add_argument("--pilot29-units-check", type=Path, default=PILOT29_UNITS_CHECK_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--periods", type=float, nargs="+", default=list(DEFAULT_PERIODS))
    parser.add_argument("--r-factors", type=float, nargs="+", default=list(DEFAULT_R_FACTORS))
    parser.add_argument("--damping", type=float, default=DEFAULT_DAMPING)
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA)
    parser.add_argument("--filter-order", type=int, default=4)
    parser.add_argument("--newton-tolerance", type=float, default=NEWTON_TOLERANCE)
    parser.add_argument("--newton-max-iterations", type=int, default=NEWTON_MAX_ITERATIONS)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _project_path(args.output_dir)
    selected_record_json = _project_path(args.selected_record_json)
    filter_grid_path = _project_path(args.filter_grid)
    elastic_dense_path = _project_path(args.elastic_dense)
    elastic_gm_path = _project_path(args.elastic_gm)
    elastic_crossings_path = _project_path(args.elastic_crossings)
    pilot28_report_path = _project_path(args.pilot28_report)
    pilot29_report_path = _project_path(args.pilot29_report)
    pilot29_units_check_path = _project_path(args.pilot29_units_check)
    dirs = _make_output_dirs(output_dir)

    selected_payload = json.loads(selected_record_json.read_text(encoding="utf-8"))
    selected_record = selected_payload.get("selected_record", selected_payload)
    _validate_selected_record(selected_record)

    filter_grid = pd.read_csv(filter_grid_path)
    _validate_filter_grid(filter_grid)
    shutil.copyfile(filter_grid_path, dirs["filter_grid"] / "filter_grid.csv")

    elastic_dense = pd.read_csv(elastic_dense_path, low_memory=False)
    elastic_gm = pd.read_csv(elastic_gm_path, low_memory=False)
    elastic_crossings = pd.read_csv(elastic_crossings_path, low_memory=False)
    _validate_elastic_inputs(elastic_dense, elastic_gm, elastic_crossings)

    pilot1b = _load_pilot1b_module()
    pilot1b._validate_selected_record(selected_record)
    signals = pilot1b._load_processed_horizontal_signals(selected_record)
    degraded_signals = pilot1b._build_degraded_signals(signals, filter_grid, int(args.filter_order))

    periods = np.asarray(args.periods, dtype=float)
    r_factors = np.asarray(args.r_factors, dtype=float)
    damping = float(args.damping)
    alpha = float(args.alpha)
    _validate_analysis_parameters(periods, r_factors, damping, alpha)

    nonlinear_response = _compute_nonlinear_response(
        selected_record,
        degraded_signals,
        filter_grid,
        elastic_dense,
        periods,
        r_factors,
        damping=damping,
        alpha=alpha,
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
    )
    nonlinear_response.to_csv(dirs["response"] / "nonlinear_bilinear_sdof_response_dense.csv", index=False)

    nonlinear_gm = _compute_nonlinear_horizontal_gm(nonlinear_response)
    nonlinear_gm.to_csv(dirs["response"] / "nonlinear_bilinear_horizontal_gm.csv", index=False)

    nonlinear_crossings = _compute_nonlinear_theta_crossings(
        nonlinear_response,
        nonlinear_gm,
        threshold=THETA_THRESHOLD,
    )
    nonlinear_crossings.to_csv(dirs["response"] / "nonlinear_theta_crossings_0p9.csv", index=False)

    validation_results = _run_solver_validations(
        selected_record,
        degraded_signals,
        elastic_dense,
        periods,
        damping=damping,
        alpha=alpha,
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
        nonlinear_response=nonlinear_response,
    )
    _write_validation_report(
        dirs["validation"] / "nonlinear_solver_validation.md",
        selected_record,
        validation_results,
        damping=damping,
        alpha=alpha,
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
    )

    _plot_nonlinear_theta_components(
        dirs["figures"] / "nonlinear_theta_vs_TC_components_R2.png",
        nonlinear_response,
        nonlinear_crossings,
        r_value=2.0,
    )
    _plot_nonlinear_theta_components(
        dirs["figures"] / "nonlinear_theta_vs_TC_components_R4.png",
        nonlinear_response,
        nonlinear_crossings,
        r_value=4.0,
    )
    _plot_nonlinear_theta_horizontal_gm(
        dirs["figures"] / "nonlinear_theta_vs_TC_horizontal_GM_R2.png",
        nonlinear_gm,
        nonlinear_crossings,
        r_value=2.0,
    )
    _plot_nonlinear_theta_horizontal_gm(
        dirs["figures"] / "nonlinear_theta_vs_TC_horizontal_GM_R4.png",
        nonlinear_gm,
        nonlinear_crossings,
        r_value=4.0,
    )
    _plot_tcmin_elastic_vs_nonlinear(
        dirs["figures"] / "TC_MIN_relative_vs_T_elastic_vs_nonlinear.png",
        elastic_crossings,
        nonlinear_crossings,
    )
    _plot_ductility_components(
        dirs["figures"] / "ductility_vs_TC_components_R2_R4.png",
        nonlinear_response,
    )
    _plot_hysteresis_examples(
        dirs["figures"] / "hysteresis_loop_examples.png",
        selected_record,
        degraded_signals,
        filter_grid,
        elastic_dense,
        nonlinear_crossings,
        damping=damping,
        alpha=alpha,
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
    )

    _write_report(
        output_dir / "report.md",
        selected_record,
        filter_grid,
        elastic_dense,
        elastic_crossings,
        nonlinear_response,
        nonlinear_gm,
        nonlinear_crossings,
        validation_results,
        damping=damping,
        alpha=alpha,
        r_factors=r_factors,
        periods=periods,
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
    )
    _write_readme(output_dir / "README.md", output_dir)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=1,
        input_paths=[
            selected_record_json,
            filter_grid_path,
            elastic_dense_path,
            elastic_gm_path,
            elastic_crossings_path,
            pilot28_report_path,
            pilot29_report_path,
            pilot29_units_check_path,
            Path(str(selected_record["h5_path"])),
        ],
    )
    _write_manifest(
        output_dir,
        selected_record,
        filter_grid_path,
        elastic_dense_path,
        nonlinear_response,
        nonlinear_gm,
        nonlinear_crossings,
        validation_results,
    )
    print(f"Done. Damiani pilot 1C outputs written to: {output_dir}")


def _project_path(path: str | Path) -> Path:
    candidate_path = Path(path)
    return candidate_path if candidate_path.is_absolute() else PROJECT_ROOT / candidate_path


def _make_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "filter_grid": output_dir / "filter_grid",
        "validation": output_dir / "validation",
        "response": output_dir / "response",
        "figures": output_dir / "figures",
    }
    for directory_path in dirs.values():
        directory_path.mkdir(parents=True, exist_ok=True)
    return dirs


def _load_pilot1b_module() -> Any:
    spec = importlib.util.spec_from_file_location("damiani_pilot_1b_dense_grid", PILOT1B_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import Pilot 1B helper script: {PILOT1B_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _validate_selected_record(selected_record: dict[str, Any]) -> None:
    record_id = str(selected_record.get("RecordID", ""))
    event_id = str(selected_record.get("EventID", ""))
    station_id = str(selected_record.get("StationID", ""))
    if record_id != EXPECTED_RECORD_ID or event_id != EXPECTED_EVENT_ID or station_id != EXPECTED_STATION_ID:
        raise SystemExit(
            "Pilot 1C must reuse chRID000231 / 20100227063515 / ANGO01R; "
            f"got {record_id} / {event_id} / {station_id}."
        )
    flc_h = _finite_float(selected_record.get("f_lc_H"))
    tc_h = _finite_float(selected_record.get("T_C_H"))
    if not np.isclose(flc_h, 0.02, rtol=0.0, atol=1.0e-12) or not np.isclose(tc_h, 50.0, rtol=0.0, atol=1.0e-9):
        raise SystemExit(f"Pilot 1C expects f_lc_H=0.02 Hz and T_C_H=50 s; got {flc_h:g} Hz and {tc_h:g} s.")


def _validate_filter_grid(filter_grid: pd.DataFrame) -> None:
    required = {"case_id", "f_lc", "T_C", "is_original_pilot_point", "is_dense_grid_point"}
    missing = required.difference(filter_grid.columns)
    if missing:
        raise ValueError(f"Filter grid is missing required columns: {sorted(missing)}")
    if len(filter_grid) != 58:
        raise ValueError(f"Pilot 1C expects the 58-point Pilot 1B dense grid; got {len(filter_grid)} rows.")
    first = filter_grid.sort_values("f_lc").iloc[0]
    if str(first["case_id"]) != "case_001_benchmark":
        raise ValueError("Filter grid benchmark case_id must be case_001_benchmark.")
    if not np.isclose(float(first["f_lc"]), 0.02, rtol=0.0, atol=1.0e-12):
        raise ValueError("Filter grid benchmark f_lc must be 0.02 Hz.")
    if not np.isclose(float(first["T_C"]), 50.0, rtol=0.0, atol=1.0e-9):
        raise ValueError("Filter grid benchmark T_C must be 50 s.")


def _validate_elastic_inputs(elastic_dense: pd.DataFrame, elastic_gm: pd.DataFrame, elastic_crossings: pd.DataFrame) -> None:
    if set(elastic_dense["RecordID"].astype(str).unique()) != {EXPECTED_RECORD_ID}:
        raise ValueError("Elastic dense input must contain only chRID000231.")
    if set(elastic_gm["RecordID"].astype(str).unique()) != {EXPECTED_RECORD_ID}:
        raise ValueError("Elastic GM input must contain only chRID000231.")
    if set(elastic_crossings["RecordID"].astype(str).unique()) != {EXPECTED_RECORD_ID}:
        raise ValueError("Elastic crossing input must contain only chRID000231.")


def _validate_analysis_parameters(periods: np.ndarray, r_factors: np.ndarray, damping: float, alpha: float) -> None:
    if not np.array_equal(np.asarray(periods, dtype=float), np.asarray(DEFAULT_PERIODS, dtype=float)):
        raise ValueError("Pilot 1C periods must be exactly [0.5, 1.0, 2.0, 3.0, 4.0] s.")
    if not np.array_equal(np.asarray(r_factors, dtype=float), np.asarray(DEFAULT_R_FACTORS, dtype=float)):
        raise ValueError("Pilot 1C nonlinear main results must use exactly R=[2, 4].")
    if not np.isclose(damping, DEFAULT_DAMPING, rtol=0.0, atol=1.0e-12):
        raise ValueError("Pilot 1C damping must be xi=0.05.")
    if not np.isclose(alpha, DEFAULT_ALPHA, rtol=0.0, atol=1.0e-12):
        raise ValueError("Pilot 1C bilinear EH alpha must be 0.03.")


def _compute_nonlinear_response(
    selected_record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    filter_grid: pd.DataFrame,
    elastic_dense: pd.DataFrame,
    periods: np.ndarray,
    r_factors: np.ndarray,
    *,
    damping: float,
    alpha: float,
    newton_tolerance: float,
    newton_max_iterations: int,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    benchmark_case_id = str(filter_grid.sort_values("f_lc").iloc[0]["case_id"])
    grid_lookup = filter_grid.set_index("case_id").to_dict(orient="index")
    elastic_benchmark = _elastic_benchmark_lookup(elastic_dense)
    benchmark_results: dict[tuple[str, float, float], BilinearSolverResult] = {}

    for component in COMPONENTS:
        for period in periods:
            k0 = _initial_stiffness(float(period))
            elastic_umax = elastic_benchmark[(component, float(period))]
            benchmark_signal = degraded_signals[component][benchmark_case_id]
            for r_value in r_factors:
                fy = k0 * elastic_umax / float(r_value)
                dy = elastic_umax / float(r_value)
                print(f"Computing nonlinear SDOF: Component={component}, T={period:g}s, R={r_value:g}")
                benchmark_results[(component, float(period), float(r_value))] = solve_bilinear_sdof_newmark(
                    benchmark_signal["time"],
                    benchmark_signal["acc"],
                    period=float(period),
                    damping=damping,
                    alpha=alpha,
                    fy=fy,
                    newton_tolerance=newton_tolerance,
                    newton_max_iterations=newton_max_iterations,
                )

    for component in COMPONENTS:
        for period in periods:
            k0 = _initial_stiffness(float(period))
            elastic_umax = elastic_benchmark[(component, float(period))]
            for r_value in r_factors:
                fy = k0 * elastic_umax / float(r_value)
                dy = elastic_umax / float(r_value)
                benchmark_result = benchmark_results[(component, float(period), float(r_value))]
                benchmark_umax = benchmark_result.max_relative_displacement
                for case_id, signal in degraded_signals[component].items():
                    if case_id == benchmark_case_id:
                        result = benchmark_result
                    else:
                        result = solve_bilinear_sdof_newmark(
                            signal["time"],
                            signal["acc"],
                            period=float(period),
                            damping=damping,
                            alpha=alpha,
                            fy=fy,
                            newton_tolerance=newton_tolerance,
                            newton_max_iterations=newton_max_iterations,
                        )
                    grid_row = grid_lookup[case_id]
                    umax = result.max_relative_displacement
                    mu_max = umax / dy if dy > 0.0 else math.nan
                    warning = result.warning
                    rows.append(
                        {
                            "RecordID": selected_record["RecordID"],
                            "Component": component,
                            "T": float(period),
                            "R": _clean_r_value(r_value),
                            "damping": float(damping),
                            "alpha": float(alpha),
                            "f_lc": float(grid_row["f_lc"]),
                            "T_C": float(grid_row["T_C"]),
                            "k0": k0,
                            "Fy": fy,
                            "dy": dy,
                            "u_max_nonlinear": umax,
                            "u_max_nonlinear_benchmark": benchmark_umax,
                            "theta_R_nonlinear": umax / benchmark_umax if benchmark_umax > 0.0 else math.nan,
                            "mu_max": mu_max,
                            "collapse_mu8_flag": bool(mu_max >= DUCTILITY_COLLAPSE_THRESHOLD),
                            "converged": bool(result.converged),
                            "iterations_max": result.max_iterations,
                            "solver_warning": warning,
                            "is_original_pilot_point": bool(grid_row["is_original_pilot_point"]),
                            "is_dense_grid_point": bool(grid_row["is_dense_grid_point"]),
                            "case_id": case_id,
                        }
                    )

    column_order = [
        "RecordID",
        "Component",
        "T",
        "R",
        "damping",
        "alpha",
        "f_lc",
        "T_C",
        "k0",
        "Fy",
        "dy",
        "u_max_nonlinear",
        "u_max_nonlinear_benchmark",
        "theta_R_nonlinear",
        "mu_max",
        "collapse_mu8_flag",
        "converged",
        "iterations_max",
        "solver_warning",
        "is_original_pilot_point",
        "is_dense_grid_point",
        "case_id",
    ]
    return pd.DataFrame(rows)[column_order].sort_values(["Component", "T", "R", "f_lc"]).reset_index(drop=True)


def _compute_nonlinear_horizontal_gm(nonlinear_response: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    group_columns = ["RecordID", "T", "R", "damping", "alpha", "f_lc", "T_C"]
    for (record_id, period, r_value, damping, alpha, flc, tc), group in nonlinear_response.groupby(group_columns, sort=True):
        values = group.set_index("Component")
        if not {"E", "N"}.issubset(values.index):
            continue
        umax_e = float(values.loc["E", "u_max_nonlinear"])
        umax_n = float(values.loc["N", "u_max_nonlinear"])
        bench_e = float(values.loc["E", "u_max_nonlinear_benchmark"])
        bench_n = float(values.loc["N", "u_max_nonlinear_benchmark"])
        mu_e = float(values.loc["E", "mu_max"])
        mu_n = float(values.loc["N", "mu_max"])
        umax_gm = math.sqrt(umax_e * umax_n) if umax_e >= 0.0 and umax_n >= 0.0 else math.nan
        bench_gm = math.sqrt(bench_e * bench_n) if bench_e > 0.0 and bench_n > 0.0 else math.nan
        mu_gm = math.sqrt(mu_e * mu_n) if mu_e >= 0.0 and mu_n >= 0.0 else math.nan
        warning_count = int(_has_warning(values.loc["E", "solver_warning"])) + int(_has_warning(values.loc["N", "solver_warning"]))
        rows.append(
            {
                "RecordID": record_id,
                "HorizontalMetric": "GM",
                "T": float(period),
                "R": _clean_r_value(r_value),
                "damping": float(damping),
                "alpha": float(alpha),
                "f_lc": float(flc),
                "T_C": float(tc),
                "u_max_NL_E": umax_e,
                "u_max_NL_N": umax_n,
                "u_max_NL_GM": umax_gm,
                "u_max_NL_GM_benchmark": bench_gm,
                "theta_R_NL_GM": umax_gm / bench_gm if bench_gm > 0.0 else math.nan,
                "mu_max_E": mu_e,
                "mu_max_N": mu_n,
                "mu_max_GM": mu_gm,
                "collapse_mu8_flag_E": bool(values.loc["E", "collapse_mu8_flag"]),
                "collapse_mu8_flag_N": bool(values.loc["N", "collapse_mu8_flag"]),
                "collapse_mu8_flag_GM": bool(
                    bool(values.loc["E", "collapse_mu8_flag"])
                    or bool(values.loc["N", "collapse_mu8_flag"])
                    or mu_gm >= DUCTILITY_COLLAPSE_THRESHOLD
                ),
                "solver_warning_count": warning_count,
                "case_id": str(values.loc["E", "case_id"]),
            }
        )
    column_order = [
        "RecordID",
        "HorizontalMetric",
        "T",
        "R",
        "damping",
        "alpha",
        "f_lc",
        "T_C",
        "u_max_NL_E",
        "u_max_NL_N",
        "u_max_NL_GM",
        "u_max_NL_GM_benchmark",
        "theta_R_NL_GM",
        "mu_max_E",
        "mu_max_N",
        "mu_max_GM",
        "collapse_mu8_flag_E",
        "collapse_mu8_flag_N",
        "collapse_mu8_flag_GM",
        "solver_warning_count",
        "case_id",
    ]
    return pd.DataFrame(rows)[column_order].sort_values(["T", "R", "f_lc"]).reset_index(drop=True)


def _compute_nonlinear_theta_crossings(
    nonlinear_response: pd.DataFrame,
    nonlinear_gm: pd.DataFrame,
    *,
    threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (record_id, component, period, r_value, damping, alpha), group in nonlinear_response.groupby(
        ["RecordID", "Component", "T", "R", "damping", "alpha"],
        sort=True,
    ):
        rows.append(
            _nonlinear_crossing_row(
                record_id=record_id,
                metric="Component",
                component=component,
                period=float(period),
                r_value=float(r_value),
                damping=float(damping),
                alpha=float(alpha),
                group=group.rename(columns={"theta_R_nonlinear": "theta", "collapse_mu8_flag": "collapse_flag"}),
                theta_column="theta",
                mu_column="mu_max",
                collapse_column="collapse_flag",
                warning_column="solver_warning",
                threshold=threshold,
            )
        )
    for (record_id, horizontal_metric, period, r_value, damping, alpha), group in nonlinear_gm.groupby(
        ["RecordID", "HorizontalMetric", "T", "R", "damping", "alpha"],
        sort=True,
    ):
        rows.append(
            _nonlinear_crossing_row(
                record_id=record_id,
                metric="HorizontalMetric",
                component=horizontal_metric,
                period=float(period),
                r_value=float(r_value),
                damping=float(damping),
                alpha=float(alpha),
                group=group.rename(columns={"theta_R_NL_GM": "theta", "collapse_mu8_flag_GM": "collapse_flag"}),
                theta_column="theta",
                mu_column="mu_max_GM",
                collapse_column="collapse_flag",
                warning_column="solver_warning_count",
                threshold=threshold,
            )
        )
    column_order = [
        "RecordID",
        "Metric",
        "Component",
        "T",
        "R",
        "damping",
        "alpha",
        "status",
        "min_theta_R_nonlinear",
        "first_f_lc_below_0_9",
        "first_T_C_below_0_9",
        "f_lc_lower_bracket",
        "f_lc_upper_bracket",
        "T_C_lower_bracket",
        "T_C_upper_bracket",
        "f_lc_cross_interp",
        "T_C_cross_interp",
        "T_C_MIN_rel_NL",
        "interpolation_domain",
        "max_mu_benchmark",
        "max_mu_over_grid",
        "any_collapse_mu8_flag",
        "solver_warning_count",
    ]
    return pd.DataFrame(rows)[column_order].sort_values(["Metric", "Component", "T", "R"]).reset_index(drop=True)


def _nonlinear_crossing_row(
    *,
    record_id: str,
    metric: str,
    component: str,
    period: float,
    r_value: float,
    damping: float,
    alpha: float,
    group: pd.DataFrame,
    theta_column: str,
    mu_column: str,
    collapse_column: str,
    warning_column: str,
    threshold: float,
) -> dict[str, Any]:
    ordered = group.sort_values("f_lc").reset_index(drop=True)
    theta = pd.to_numeric(ordered[theta_column], errors="coerce").to_numpy(dtype=float)
    mu = pd.to_numeric(ordered[mu_column], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(theta)
    below_mask = finite & (theta < float(threshold))
    warning_count = _group_warning_count(ordered[warning_column]) if warning_column in ordered else 0

    row: dict[str, Any] = {
        "RecordID": record_id,
        "Metric": metric,
        "Component": component,
        "T": float(period),
        "R": _clean_r_value(r_value),
        "damping": float(damping),
        "alpha": float(alpha),
        "status": "NEVER_BELOW_0.9",
        "min_theta_R_nonlinear": float(np.nanmin(theta)) if np.any(finite) else math.nan,
        "first_f_lc_below_0_9": math.nan,
        "first_T_C_below_0_9": math.nan,
        "f_lc_lower_bracket": math.nan,
        "f_lc_upper_bracket": math.nan,
        "T_C_lower_bracket": math.nan,
        "T_C_upper_bracket": math.nan,
        "f_lc_cross_interp": math.nan,
        "T_C_cross_interp": math.nan,
        "T_C_MIN_rel_NL": math.nan,
        "interpolation_domain": "log(T_C)",
        "max_mu_benchmark": float(mu[0]) if mu.size and np.isfinite(mu[0]) else math.nan,
        "max_mu_over_grid": float(np.nanmax(mu)) if np.any(np.isfinite(mu)) else math.nan,
        "any_collapse_mu8_flag": bool(ordered[collapse_column].astype(bool).any()) if collapse_column in ordered else False,
        "solver_warning_count": int(warning_count),
    }
    if not np.any(finite):
        return row
    if np.all(below_mask[finite]):
        row["status"] = "ALWAYS_BELOW_0.9"
        first_index = int(np.flatnonzero(below_mask)[0])
        row["first_f_lc_below_0_9"] = float(ordered.loc[first_index, "f_lc"])
        row["first_T_C_below_0_9"] = float(ordered.loc[first_index, "T_C"])
        return row
    if not np.any(below_mask):
        return row

    row["status"] = "CROSSES_0.9"
    first_index = int(np.flatnonzero(below_mask)[0])
    row["first_f_lc_below_0_9"] = float(ordered.loc[first_index, "f_lc"])
    row["first_T_C_below_0_9"] = float(ordered.loc[first_index, "T_C"])
    if first_index == 0:
        return row

    previous = ordered.loc[first_index - 1]
    current = ordered.loc[first_index]
    prev_theta = float(previous[theta_column])
    curr_theta = float(current[theta_column])
    prev_flc = float(previous["f_lc"])
    curr_flc = float(current["f_lc"])
    prev_tc = float(previous["T_C"])
    curr_tc = float(current["T_C"])
    row["f_lc_lower_bracket"] = min(prev_flc, curr_flc)
    row["f_lc_upper_bracket"] = max(prev_flc, curr_flc)
    row["T_C_lower_bracket"] = min(prev_tc, curr_tc)
    row["T_C_upper_bracket"] = max(prev_tc, curr_tc)
    if np.isfinite(prev_theta) and np.isfinite(curr_theta) and not np.isclose(curr_theta, prev_theta):
        log_prev_tc = math.log(prev_tc)
        log_curr_tc = math.log(curr_tc)
        log_cross_tc = log_prev_tc + (threshold - prev_theta) * (log_curr_tc - log_prev_tc) / (curr_theta - prev_theta)
        tc_cross = math.exp(log_cross_tc)
        row["T_C_cross_interp"] = tc_cross
        row["f_lc_cross_interp"] = 1.0 / tc_cross
        row["T_C_MIN_rel_NL"] = tc_cross
    return row


def solve_bilinear_sdof_newmark(
    time: np.ndarray,
    ground_acceleration: np.ndarray,
    *,
    period: float,
    damping: float,
    alpha: float,
    fy: float,
    mass: float = 1.0,
    beta: float = NEWMARK_BETA,
    gamma: float = NEWMARK_GAMMA,
    newton_tolerance: float = NEWTON_TOLERANCE,
    newton_max_iterations: int = NEWTON_MAX_ITERATIONS,
) -> BilinearSolverResult:
    time_values = np.asarray(time, dtype=float)
    acc_values = np.asarray(ground_acceleration, dtype=float)
    if time_values.ndim != 1 or acc_values.ndim != 1 or time_values.size != acc_values.size:
        raise ValueError("time and ground_acceleration must be one-dimensional arrays with the same length.")
    if time_values.size < 2:
        raise ValueError("At least two samples are required.")
    if not np.all(np.isfinite(time_values)) or not np.all(np.isfinite(acc_values)):
        raise ValueError("time and ground_acceleration must be finite.")
    dt = float(np.median(np.diff(time_values)))
    if not np.allclose(np.diff(time_values), dt, rtol=1.0e-6, atol=1.0e-10):
        raise ValueError("Newmark solver requires a constant time step.")
    if period <= 0.0 or not np.isfinite(period):
        raise ValueError("period must be positive and finite.")
    if mass <= 0.0 or not np.isfinite(mass):
        raise ValueError("mass must be positive and finite.")
    if fy <= 0.0 or not np.isfinite(fy):
        raise ValueError("fy must be positive and finite.")
    if not (0.0 <= damping < 1.0):
        raise ValueError("damping must be a fraction in [0, 1).")
    if not (0.0 <= alpha < 1.0):
        raise ValueError("alpha must be in [0, 1).")

    n_samples = acc_values.size
    omega = 2.0 * math.pi / float(period)
    k0 = float(mass) * omega**2
    c = 2.0 * float(damping) * float(mass) * omega
    dy = float(fy) / k0

    u = np.zeros(n_samples, dtype=float)
    v = np.zeros(n_samples, dtype=float)
    rel_acc = np.zeros(n_samples, dtype=float)
    abs_acc = np.zeros(n_samples, dtype=float)
    restoring_force = np.zeros(n_samples, dtype=float)
    plastic_displacement = np.zeros(n_samples, dtype=float)
    yielded = np.zeros(n_samples, dtype=bool)
    iteration_counts = np.zeros(n_samples, dtype=int)

    initial_trial = _bilinear_kinematic_trial(0.0, 0.0, k0=k0, fy=float(fy), alpha=float(alpha))
    restoring_force[0] = initial_trial.force
    rel_acc[0] = (-float(mass) * acc_values[0] - c * v[0] - restoring_force[0]) / float(mass)
    abs_acc[0] = rel_acc[0] + acc_values[0]

    converged = True
    warnings: list[str] = []
    for index in range(n_samples - 1):
        u_predictor = u[index] + dt * v[index] + dt * dt * (0.5 - beta) * rel_acc[index]
        v_predictor = v[index] + dt * (1.0 - gamma) * rel_acc[index]
        trial_u = u_predictor
        step_converged = False
        iteration = 0

        for iteration in range(1, int(newton_max_iterations) + 1):
            material = _bilinear_kinematic_trial(
                trial_u,
                plastic_displacement[index],
                k0=k0,
                fy=float(fy),
                alpha=float(alpha),
            )
            trial_acc = (trial_u - u_predictor) / (beta * dt * dt)
            trial_velocity = v_predictor + gamma * dt * trial_acc
            residual = float(mass) * trial_acc + c * trial_velocity + material.force + float(mass) * acc_values[index + 1]
            residual_scale = max(
                1.0,
                abs(float(mass) * trial_acc),
                abs(c * trial_velocity),
                abs(material.force),
                abs(float(mass) * acc_values[index + 1]),
            )
            if abs(residual) <= float(newton_tolerance) * residual_scale:
                step_converged = True
                break
            effective_stiffness = float(mass) / (beta * dt * dt) + c * gamma / (beta * dt) + material.tangent
            trial_u -= residual / effective_stiffness
            if not np.isfinite(trial_u):
                break

        material = _bilinear_kinematic_trial(
            trial_u,
            plastic_displacement[index],
            k0=k0,
            fy=float(fy),
            alpha=float(alpha),
        )
        trial_acc = (trial_u - u_predictor) / (beta * dt * dt)
        trial_velocity = v_predictor + gamma * dt * trial_acc

        u[index + 1] = trial_u
        v[index + 1] = trial_velocity
        rel_acc[index + 1] = trial_acc
        abs_acc[index + 1] = trial_acc + acc_values[index + 1]
        restoring_force[index + 1] = material.force
        plastic_displacement[index + 1] = material.plastic_displacement
        yielded[index + 1] = material.yielded
        iteration_counts[index + 1] = int(iteration)

        if not step_converged:
            converged = False
            if len(warnings) < 5:
                warnings.append(f"nonconvergence at step {index + 1} after {newton_max_iterations} iterations")

    finite_arrays = [u, v, rel_acc, abs_acc, restoring_force, plastic_displacement]
    if not all(np.all(np.isfinite(array)) for array in finite_arrays):
        converged = False
        warnings.append("nonfinite solver state detected")
    warning = "; ".join(warnings)
    return BilinearSolverResult(
        period=float(period),
        damping=float(damping),
        alpha=float(alpha),
        k0=k0,
        c=c,
        fy=float(fy),
        dy=dy,
        time=time_values.copy(),
        relative_displacement=u,
        relative_velocity=v,
        relative_acceleration=rel_acc,
        oscillator_absolute_acceleration=abs_acc,
        restoring_force=restoring_force,
        plastic_displacement=plastic_displacement,
        yielded=yielded,
        iteration_counts=iteration_counts,
        converged=bool(converged),
        warning=warning,
    )


def _bilinear_kinematic_trial(
    displacement: float,
    plastic_displacement_old: float,
    *,
    k0: float,
    fy: float,
    alpha: float,
) -> BilinearMaterialTrial:
    hardening_modulus = float(alpha) / (1.0 - float(alpha)) * float(k0)
    trial_force = float(k0) * (float(displacement) - float(plastic_displacement_old))
    backstress_old = hardening_modulus * float(plastic_displacement_old)
    shifted_trial_force = trial_force - backstress_old
    yield_excess = abs(shifted_trial_force) - float(fy)
    yield_tolerance = 1.0e-12 * max(1.0, abs(float(fy)))
    if yield_excess <= yield_tolerance:
        return BilinearMaterialTrial(
            force=trial_force,
            tangent=float(k0),
            plastic_displacement=float(plastic_displacement_old),
            yielded=False,
        )
    flow_direction = 1.0 if shifted_trial_force >= 0.0 else -1.0
    plastic_increment = yield_excess / (float(k0) + hardening_modulus)
    plastic_displacement = float(plastic_displacement_old) + plastic_increment * flow_direction
    force = trial_force - float(k0) * plastic_increment * flow_direction
    tangent = float(k0) * hardening_modulus / (float(k0) + hardening_modulus)
    return BilinearMaterialTrial(
        force=force,
        tangent=tangent,
        plastic_displacement=plastic_displacement,
        yielded=True,
    )


def _run_solver_validations(
    selected_record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    elastic_dense: pd.DataFrame,
    periods: np.ndarray,
    *,
    damping: float,
    alpha: float,
    newton_tolerance: float,
    newton_max_iterations: int,
    nonlinear_response: pd.DataFrame,
) -> dict[str, Any]:
    benchmark_case_id = "case_001_benchmark"
    elastic_validation_rows: list[dict[str, Any]] = []
    no_yield_rows: list[dict[str, Any]] = []
    elastic_benchmark = _elastic_benchmark_lookup(elastic_dense)

    for component in COMPONENTS:
        signal = degraded_signals[component][benchmark_case_id]
        for period in periods:
            project_history = compute_response_history_single_period(
                signal["time"],
                signal["acc"],
                float(period),
                damping=damping,
                algorithm="nigam_jennings",
            )
            elastic_limit_result = solve_bilinear_sdof_newmark(
                signal["time"],
                signal["acc"],
                period=float(period),
                damping=damping,
                alpha=alpha,
                fy=1.0e20,
                newton_tolerance=newton_tolerance,
                newton_max_iterations=newton_max_iterations,
            )
            max_project = float(project_history.max_relative_displacement)
            max_newmark = elastic_limit_result.max_relative_displacement
            history_error = _safe_absmax(elastic_limit_result.relative_displacement - project_history.relative_displacement) / max(
                max_project,
                1.0e-30,
            )
            umax_error = abs(max_newmark - max_project) / max(max_project, 1.0e-30)
            elastic_validation_rows.append(
                {
                    "Component": component,
                    "T": float(period),
                    "u_max_project_nigam_jennings": max_project,
                    "u_max_newmark_elastic_limit": max_newmark,
                    "relative_error_u_max": umax_error,
                    "relative_error_history_max": history_error,
                    "converged": elastic_limit_result.converged,
                    "iterations_max": elastic_limit_result.max_iterations,
                }
            )

            k0 = _initial_stiffness(float(period))
            dy_no_yield = 2.0 * elastic_benchmark[(component, float(period))]
            no_yield_result = solve_bilinear_sdof_newmark(
                signal["time"],
                signal["acc"],
                period=float(period),
                damping=damping,
                alpha=alpha,
                fy=k0 * dy_no_yield,
                newton_tolerance=newton_tolerance,
                newton_max_iterations=newton_max_iterations,
            )
            no_yield_rows.append(
                {
                    "Component": component,
                    "T": float(period),
                    "dy_cm": dy_no_yield,
                    "u_max_cm": no_yield_result.max_relative_displacement,
                    "max_abs_plastic_displacement_cm": no_yield_result.max_plastic_displacement,
                    "yielded_count": int(np.sum(no_yield_result.yielded)),
                    "plastic_ratio_to_dy": no_yield_result.max_plastic_displacement / dy_no_yield if dy_no_yield > 0.0 else math.nan,
                    "converged": no_yield_result.converged,
                }
            )

    backbone = _validate_bilinear_backbone(alpha=alpha)
    response_warning_count = int(nonlinear_response["solver_warning"].map(_has_warning).sum())
    response_nonconverged_count = int((~nonlinear_response["converged"].astype(bool)).sum())
    response_nonfinite_count = int(
        nonlinear_response[
            [
                "u_max_nonlinear",
                "theta_R_nonlinear",
                "mu_max",
                "Fy",
                "dy",
                "k0",
            ]
        ]
        .map(lambda value: not np.isfinite(float(value)))
        .to_numpy()
        .sum()
    )
    max_relative_u_error = max(row["relative_error_u_max"] for row in elastic_validation_rows)
    max_relative_history_error = max(row["relative_error_history_max"] for row in elastic_validation_rows)
    return {
        "elastic_validation": pd.DataFrame(elastic_validation_rows),
        "elastic_acceptance_max_relative_u_error": 0.01,
        "elastic_acceptance_max_relative_history_error": 0.025,
        "elastic_validation_pass": bool(max_relative_u_error <= 0.01 and max_relative_history_error <= 0.025),
        "no_yield_validation": pd.DataFrame(no_yield_rows),
        "no_yield_pass": bool(
            max(row["yielded_count"] for row in no_yield_rows) == 0
            and max(row["max_abs_plastic_displacement_cm"] for row in no_yield_rows) <= 1.0e-10
        ),
        "backbone_validation": backbone,
        "backbone_pass": bool(backbone["elastic_slope_relative_error"] <= 1.0e-10 and backbone["post_yield_slope_relative_error"] <= 1.0e-10),
        "stability": {
            "response_rows": int(len(nonlinear_response)),
            "nonfinite_numeric_values": response_nonfinite_count,
            "nonconverged_rows": response_nonconverged_count,
            "solver_warning_rows": response_warning_count,
            "max_iterations_observed": int(nonlinear_response["iterations_max"].max()),
            "pass": bool(response_nonfinite_count == 0 and response_nonconverged_count == 0),
        },
    }


def _validate_bilinear_backbone(*, alpha: float) -> dict[str, Any]:
    period = 1.0
    k0 = _initial_stiffness(period)
    dy = 1.0
    fy = k0 * dy
    displacements = np.r_[np.linspace(0.0, 0.9 * dy, 20), np.linspace(1.05 * dy, 4.0 * dy, 80)]
    plastic = 0.0
    forces: list[float] = []
    plastic_values: list[float] = []
    for displacement in displacements:
        material = _bilinear_kinematic_trial(displacement, plastic, k0=k0, fy=fy, alpha=alpha)
        forces.append(material.force)
        plastic = material.plastic_displacement
        plastic_values.append(plastic)
    forces_array = np.asarray(forces, dtype=float)
    elastic_mask = displacements <= 0.9 * dy
    post_mask = displacements >= 1.5 * dy
    elastic_slope = float(np.polyfit(displacements[elastic_mask], forces_array[elastic_mask], 1)[0])
    post_yield_slope = float(np.polyfit(displacements[post_mask], forces_array[post_mask], 1)[0])
    expected_post = float(alpha) * k0
    return {
        "period_s": period,
        "k0": k0,
        "dy": dy,
        "Fy": fy,
        "alpha": float(alpha),
        "elastic_slope_observed": elastic_slope,
        "elastic_slope_expected": k0,
        "elastic_slope_relative_error": abs(elastic_slope - k0) / k0,
        "post_yield_slope_observed": post_yield_slope,
        "post_yield_slope_expected": expected_post,
        "post_yield_slope_relative_error": abs(post_yield_slope - expected_post) / max(expected_post, 1.0e-30),
        "max_plastic_displacement": float(np.max(np.abs(plastic_values))),
    }


def _write_validation_report(
    path: Path,
    selected_record: dict[str, Any],
    validation_results: dict[str, Any],
    *,
    damping: float,
    alpha: float,
    newton_tolerance: float,
    newton_max_iterations: int,
) -> None:
    elastic_table = validation_results["elastic_validation"].copy()
    no_yield_table = validation_results["no_yield_validation"].copy()
    backbone = validation_results["backbone_validation"]
    stability = validation_results["stability"]
    for table in [elastic_table, no_yield_table]:
        for column in table.select_dtypes(include=[np.number]).columns:
            table[column] = table[column].map(lambda value: _round_or_nan(value, 6))
    backbone_table = pd.DataFrame([backbone]).copy()
    for column in backbone_table.select_dtypes(include=[np.number]).columns:
        backbone_table[column] = backbone_table[column].map(lambda value: _round_or_nan(value, 8))

    lines = [
        "# Validación del solver no lineal bilineal EH",
        "",
        f"- Registro operativo asociado: `{selected_record['RecordID']}`.",
        "- Alcance: solver local aislado para `scripts/47_run_damiani_pilot_1c_nonlinear_bilinear.py`; no modifica el flujo principal.",
        "",
        "## Ecuación implementada",
        "Se resuelve `m u¨ + c u˙ + f_s(u,z) = -m a_g(t)` con `m=1`, `k0=m(2π/T)^2` y `c=2ξm(2π/T)`.",
        "",
        "## Modelo constitutivo",
        "- Histéresis bilineal cinemática no degradante, sin pinching, sin deterioro de rigidez/resistencia y sin resistencia residual.",
        f"- `alpha = {alpha:.3f}`; por tanto la rigidez post-fluencia es `alpha*k0`.",
        "- La plasticidad se actualiza con retorno radial uniaxial y endurecimiento cinemático lineal equivalente.",
        "",
        "## Algoritmo de integración",
        f"- Newmark-beta average acceleration: `beta={NEWMARK_BETA:.2f}`, `gamma={NEWMARK_GAMMA:.2f}`.",
        "- En cada paso se resuelve equilibrio con Newton-Raphson usando tangente constitutiva consistente.",
        f"- Tolerancia relativa de equilibrio: `{newton_tolerance:.1e}`.",
        f"- Máximo de iteraciones por paso: `{newton_max_iterations}`.",
        "- La aceleración de entrada está en `cm/s²`; los desplazamientos resultan en `cm`.",
        "",
        "## Prueba 1 — caso elástico",
        f"- Criterio aceptable para `u_max`: error relativo máximo `{validation_results['elastic_acceptance_max_relative_u_error']:.1%}`.",
        f"- Criterio diagnóstico para historia completa: error relativo máximo `{validation_results['elastic_acceptance_max_relative_history_error']:.1%}`.",
        f"- Resultado global: `{'PASS' if validation_results['elastic_validation_pass'] else 'WARNING'}`.",
        elastic_table.to_markdown(index=False),
        "",
        "## Prueba 2 — caso sin fluencia",
        "- Se fija `dy = 2*max(abs(u_elastic_benchmark))`, por lo que no debe activarse plasticidad.",
        f"- Resultado global: `{'PASS' if validation_results['no_yield_pass'] else 'WARNING'}`.",
        no_yield_table.to_markdown(index=False),
        "",
        "## Prueba 3 — backbone monotónico",
        "- Se impone desplazamiento monotónico sintético y se verifican las pendientes antes/después de fluencia.",
        f"- Resultado global: `{'PASS' if validation_results['backbone_pass'] else 'WARNING'}`.",
        backbone_table.to_markdown(index=False),
        "",
        "## Prueba 4 — estabilidad de la corrida",
        pd.DataFrame([stability]).to_markdown(index=False),
        "",
        "## Limitaciones",
        "- El chequeo elástico compara Newmark contra Nigam-Jennings; no son integradores idénticos, por eso la tolerancia se aplica al error relativo observado.",
        "- El solver es suficiente para histéresis bilineal EH no degradante; no implementa IMK, pinching, degradación ni colapso físico.",
        "- El flag `mu>=8` es diagnóstico y no detiene la integración.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _plot_nonlinear_theta_components(
    path: Path,
    nonlinear_response: pd.DataFrame,
    nonlinear_crossings: pd.DataFrame,
    *,
    r_value: float,
) -> None:
    data = nonlinear_response[np.isclose(nonlinear_response["R"].astype(float), float(r_value))].copy()
    crossing_data = nonlinear_crossings[
        (nonlinear_crossings["Metric"] == "Component") & np.isclose(nonlinear_crossings["R"].astype(float), float(r_value))
    ].copy()
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    periods = sorted(data["T"].unique())
    color_map = plt.get_cmap("plasma")
    for axis_index, component in enumerate(COMPONENTS):
        axis = axes[axis_index]
        component_data = data[data["Component"] == component]
        for period_index, period in enumerate(periods):
            period_data = component_data[np.isclose(component_data["T"], period)].sort_values("f_lc")
            axis.plot(
                period_data["T_C"],
                period_data["theta_R_nonlinear"],
                marker="o",
                linewidth=1.0,
                markersize=2.7,
                color=color_map(period_index / max(len(periods) - 1, 1)),
                label=f"T={period:g}s",
            )
            crossing = crossing_data[
                (crossing_data["Component"] == component)
                & np.isclose(crossing_data["T"].astype(float), float(period))
                & crossing_data["T_C_cross_interp"].notna()
            ]
            if not crossing.empty:
                axis.scatter(crossing.iloc[0]["T_C_cross_interp"], THETA_THRESHOLD, marker="x", s=55, color="black", zorder=5)
        axis.axhline(THETA_THRESHOLD, color="#7f0000", linestyle="--", linewidth=0.9, label="theta_R=0.9")
        axis.set_xscale("log")
        axis.invert_xaxis()
        axis.set_xlabel("T_C = 1 / f_lc (s)")
        axis.set_title(f"Componente {component}")
        axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
    axes[0].set_ylabel("theta_R_NL")
    axes[1].legend(fontsize=7.3, loc="best")
    figure.suptitle(f"Respuesta no lineal bilineal EH — componentes — R={_clean_r_value(r_value)}")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    _save_figure_data(path, data, crossing_data)


def _plot_nonlinear_theta_horizontal_gm(
    path: Path,
    nonlinear_gm: pd.DataFrame,
    nonlinear_crossings: pd.DataFrame,
    *,
    r_value: float,
) -> None:
    data = nonlinear_gm[np.isclose(nonlinear_gm["R"].astype(float), float(r_value))].copy()
    crossing_data = nonlinear_crossings[
        (nonlinear_crossings["Metric"] == "HorizontalMetric")
        & (nonlinear_crossings["Component"] == "GM")
        & np.isclose(nonlinear_crossings["R"].astype(float), float(r_value))
    ].copy()
    figure, axis = plt.subplots(1, 1, figsize=(8.0, 5.0))
    periods = sorted(data["T"].unique())
    color_map = plt.get_cmap("plasma")
    for period_index, period in enumerate(periods):
        period_data = data[np.isclose(data["T"], period)].sort_values("f_lc")
        axis.plot(
            period_data["T_C"],
            period_data["theta_R_NL_GM"],
            marker="o",
            linewidth=1.05,
            markersize=2.8,
            color=color_map(period_index / max(len(periods) - 1, 1)),
            label=f"T={period:g}s",
        )
        crossing = crossing_data[np.isclose(crossing_data["T"].astype(float), float(period)) & crossing_data["T_C_cross_interp"].notna()]
        if not crossing.empty:
            axis.scatter(crossing.iloc[0]["T_C_cross_interp"], THETA_THRESHOLD, marker="x", s=55, color="black", zorder=5)
    axis.axhline(THETA_THRESHOLD, color="#7f0000", linestyle="--", linewidth=0.9, label="theta_R=0.9")
    axis.set_xscale("log")
    axis.invert_xaxis()
    axis.set_xlabel("T_C = 1 / f_lc (s)")
    axis.set_ylabel("theta_R_NL_GM")
    axis.set_title(f"Métrica horizontal GM — bilineal EH — R={_clean_r_value(r_value)}")
    axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
    axis.legend(fontsize=7.5, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    _save_figure_data(path, data, crossing_data)


def _plot_tcmin_elastic_vs_nonlinear(
    path: Path,
    elastic_crossings: pd.DataFrame,
    nonlinear_crossings: pd.DataFrame,
) -> None:
    periods = np.asarray(DEFAULT_PERIODS, dtype=float)
    rows: list[dict[str, Any]] = []
    elastic_gm = elastic_crossings[(elastic_crossings["Metric"] == "HorizontalMetric") & (elastic_crossings["Component"] == "GM")]
    nonlinear_gm = nonlinear_crossings[(nonlinear_crossings["Metric"] == "HorizontalMetric") & (nonlinear_crossings["Component"] == "GM")]
    for period in periods:
        elastic_row = elastic_gm[np.isclose(elastic_gm["T"].astype(float), float(period))]
        nl_r2 = nonlinear_gm[np.isclose(nonlinear_gm["T"].astype(float), float(period)) & np.isclose(nonlinear_gm["R"].astype(float), 2.0)]
        nl_r4 = nonlinear_gm[np.isclose(nonlinear_gm["T"].astype(float), float(period)) & np.isclose(nonlinear_gm["R"].astype(float), 4.0)]
        rows.append(
            {
                "T": float(period),
                "T_C_MIN_rel_elastic_GM": _first_float(elastic_row, "T_C_MIN_rel"),
                "T_C_MIN_rel_NL_GM_R2": _first_float(nl_r2, "T_C_MIN_rel_NL"),
                "T_C_MIN_rel_NL_GM_R4": _first_float(nl_r4, "T_C_MIN_rel_NL"),
                "T_C_classic_T_over_0p8": float(period) / 0.8,
            }
        )
    table = pd.DataFrame(rows)
    figure, axis = plt.subplots(1, 1, figsize=(8.2, 5.0))
    plot_specs = [
        ("T_C_MIN_rel_elastic_GM", "Elástico GM", "#222222", "o"),
        ("T_C_MIN_rel_NL_GM_R2", "No lineal GM R=2", "#1f77b4", "s"),
        ("T_C_MIN_rel_NL_GM_R4", "No lineal GM R=4", "#d62728", "^"),
        ("T_C_classic_T_over_0p8", "T_C = T / 0.8", "black", None),
    ]
    for column, label, color, marker in plot_specs:
        valid = table[column].notna()
        if marker is None:
            axis.plot(table.loc[valid, "T"], table.loc[valid, column], linestyle="--", linewidth=1.0, color=color, label=label)
        else:
            axis.plot(table.loc[valid, "T"], table.loc[valid, column], marker=marker, linewidth=1.15, color=color, label=label)
    axis.set_xlabel("T SDOF (s)")
    axis.set_ylabel("T_C_MIN_rel (s)")
    axis.set_title("Cruce relativo theta_R=0.9 — un solo registro")
    axis.grid(True, linewidth=0.35, alpha=0.35)
    axis.legend(fontsize=8.0, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    _save_figure_data(path, table)


def _plot_ductility_components(path: Path, nonlinear_response: pd.DataFrame) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(12.8, 8.2), sharex=True, sharey=True)
    color_map = plt.get_cmap("plasma")
    periods = sorted(nonlinear_response["T"].unique())
    for row_index, r_value in enumerate([2.0, 4.0]):
        for column_index, component in enumerate(COMPONENTS):
            axis = axes[row_index, column_index]
            data = nonlinear_response[
                np.isclose(nonlinear_response["R"].astype(float), r_value) & (nonlinear_response["Component"] == component)
            ]
            for period_index, period in enumerate(periods):
                period_data = data[np.isclose(data["T"], period)].sort_values("f_lc")
                axis.plot(
                    period_data["T_C"],
                    period_data["mu_max"],
                    marker="o",
                    linewidth=1.0,
                    markersize=2.5,
                    color=color_map(period_index / max(len(periods) - 1, 1)),
                    label=f"T={period:g}s",
                )
            axis.axhline(1.0, color="0.25", linestyle="--", linewidth=0.85, label="mu=1" if row_index == 0 and column_index == 0 else None)
            axis.axhline(
                DUCTILITY_COLLAPSE_THRESHOLD,
                color="#7f0000",
                linestyle=":",
                linewidth=1.0,
                label="mu=8" if row_index == 0 and column_index == 0 else None,
            )
            axis.set_xscale("log")
            axis.invert_xaxis()
            axis.set_title(f"R={_clean_r_value(r_value)} — Componente {component}")
            axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
            if row_index == 1:
                axis.set_xlabel("T_C = 1 / f_lc (s)")
            if column_index == 0:
                axis.set_ylabel("mu_max")
    axes[0, 1].legend(fontsize=7.3, loc="best")
    figure.suptitle("Demanda de ductilidad no lineal bilineal EH")
    figure.tight_layout(rect=(0, 0, 1, 0.96))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    _save_figure_data(path, nonlinear_response[["Component", "T", "R", "f_lc", "T_C", "mu_max", "collapse_mu8_flag"]])


def _plot_hysteresis_examples(
    path: Path,
    selected_record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    filter_grid: pd.DataFrame,
    elastic_dense: pd.DataFrame,
    nonlinear_crossings: pd.DataFrame,
    *,
    damping: float,
    alpha: float,
    newton_tolerance: float,
    newton_max_iterations: int,
) -> None:
    component = "N"
    period = 4.0
    r_value = 4.0
    benchmark_case_id = str(filter_grid.sort_values("f_lc").iloc[0]["case_id"])
    crossing = nonlinear_crossings[
        (nonlinear_crossings["Metric"] == "Component")
        & (nonlinear_crossings["Component"] == component)
        & np.isclose(nonlinear_crossings["T"].astype(float), period)
        & np.isclose(nonlinear_crossings["R"].astype(float), r_value)
    ]
    crossing_flc = _first_float(crossing, "f_lc_cross_interp")
    if not np.isfinite(crossing_flc):
        crossing_flc = _first_float(crossing, "first_f_lc_below_0_9")
    near_cross_case_id = _nearest_case_id(filter_grid, crossing_flc) if np.isfinite(crossing_flc) else benchmark_case_id
    aggressive_case_id = _nearest_case_id(filter_grid, 0.70)
    cases = [
        ("Benchmark", benchmark_case_id),
        ("Cercano cruce theta=0.9", near_cross_case_id),
        ("Agresivo f_lc≈0.7 Hz", aggressive_case_id),
    ]
    deduped_cases: list[tuple[str, str]] = []
    seen: set[str] = set()
    for label, case_id in cases:
        if case_id not in seen:
            deduped_cases.append((label, case_id))
            seen.add(case_id)

    k0 = _initial_stiffness(period)
    elastic_umax = _elastic_benchmark_lookup(elastic_dense)[(component, period)]
    dy = elastic_umax / r_value
    fy = k0 * dy
    figure, axes = plt.subplots(1, len(deduped_cases), figsize=(5.0 * len(deduped_cases), 4.9), sharex=False, sharey=False)
    if len(deduped_cases) == 1:
        axes = np.asarray([axes])
    source_rows: list[pd.DataFrame] = []
    for axis, (label, case_id) in zip(axes, deduped_cases):
        signal = degraded_signals[component][case_id]
        result = solve_bilinear_sdof_newmark(
            signal["time"],
            signal["acc"],
            period=period,
            damping=damping,
            alpha=alpha,
            fy=fy,
            newton_tolerance=newton_tolerance,
            newton_max_iterations=newton_max_iterations,
        )
        u_values = result.relative_displacement
        f_values = result.restoring_force
        displacement_limit = max(_safe_absmax(u_values), 1.2 * dy) * 1.08
        backbone_u = np.linspace(-displacement_limit, displacement_limit, 401)
        backbone_f = _bilinear_backbone_force(backbone_u, k0=k0, fy=fy, alpha=alpha)
        axis.plot(u_values, f_values, color="#1f77b4", linewidth=0.35, alpha=0.85)
        axis.plot(backbone_u, backbone_f, color="black", linestyle="--", linewidth=0.8, alpha=0.8, label="backbone")
        axis.axvline(dy, color="0.55", linestyle=":", linewidth=0.8)
        axis.axvline(-dy, color="0.55", linestyle=":", linewidth=0.8)
        axis.set_title(f"{label}\nf_lc={signal['f_lc']:.4g} Hz, T_C={signal['T_C']:.4g} s")
        axis.set_xlabel("u relativo (cm)")
        axis.set_ylabel("f_s (cm/s², m=1)")
        axis.grid(True, linewidth=0.35, alpha=0.35)
        axis.legend(fontsize=7.0, loc="best")
        source_rows.append(
            pd.DataFrame(
                {
                    "RecordID": selected_record["RecordID"],
                    "Component": component,
                    "T": period,
                    "R": _clean_r_value(r_value),
                    "case_label": label,
                    "case_id": case_id,
                    "f_lc": float(signal["f_lc"]),
                    "T_C": float(signal["T_C"]),
                    "time_s": result.time,
                    "u_cm": u_values,
                    "restoring_force": f_values,
                    "plastic_displacement_cm": result.plastic_displacement,
                    "dy_cm": dy,
                    "Fy": fy,
                }
            )
        )
    figure.suptitle("Ejemplos de lazo histerético bilineal EH — N, T=4.0 s, R=4")
    figure.tight_layout(rect=(0, 0, 1, 0.93))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)
    _save_figure_data(path, pd.concat(source_rows, ignore_index=True))


def _write_report(
    path: Path,
    selected_record: dict[str, Any],
    filter_grid: pd.DataFrame,
    elastic_dense: pd.DataFrame,
    elastic_crossings: pd.DataFrame,
    nonlinear_response: pd.DataFrame,
    nonlinear_gm: pd.DataFrame,
    nonlinear_crossings: pd.DataFrame,
    validation_results: dict[str, Any],
    *,
    damping: float,
    alpha: float,
    r_factors: np.ndarray,
    periods: np.ndarray,
    newton_tolerance: float,
    newton_max_iterations: int,
) -> None:
    component_summary = _component_summary_table(nonlinear_response)
    gm_summary = _gm_summary_table(nonlinear_gm)
    gm_tcmin = _gm_tcmin_comparison_table(elastic_crossings, nonlinear_crossings)
    ductility_summary = _ductility_summary_table(nonlinear_response, nonlinear_gm)
    interpretation = _interpretation_lines(nonlinear_response, nonlinear_gm, nonlinear_crossings, elastic_crossings)
    validation_status = "PASS" if _validation_overall_pass(validation_results) else "WARNING"
    solver_warning_count = int(nonlinear_response["solver_warning"].map(_has_warning).sum())
    nonconverged_count = int((~nonlinear_response["converged"].astype(bool)).sum())
    max_mu = float(nonlinear_response["mu_max"].max())
    max_mu_row = nonlinear_response.loc[nonlinear_response["mu_max"].idxmax()]
    lines = [
        "# Piloto 1C Damiani — respuesta no lineal bilineal EH",
        "",
        "## 1. Objetivo",
        "Agregar respuesta SDOF no lineal con histéresis bilineal elastic-hardening al piloto Damiani de un registro, usando el mismo registro, la misma grilla densa de low-cut y la misma lógica de degradación relativa de `outputs/29_damiani_pilot_1b_dense_grid/`.",
        "",
        "## 2. Registro usado y vínculo con Piloto 1B",
        f"- RecordID: `{selected_record['RecordID']}`",
        f"- EventID: `{selected_record['EventID']}`",
        f"- StationID: `{selected_record['StationID']}`",
        f"- Mw: `{_fmt(selected_record['Mw'])}`",
        f"- TectonicType: `{selected_record['TectonicType']}`",
        f"- f_lc_base_H: `{_fmt(selected_record['f_lc_H'])} Hz`",
        f"- T_C_base_H: `{_fmt(selected_record['T_C_H'])} s`",
        "- No se re-selecciona registro; se consume `outputs/28` y `outputs/29`.",
        "",
        "## 3. Advertencia de benchmark relativo",
        "El benchmark es relativo al registro H5 procesado disponible. Este piloto no reconstruye contenido de largo período ya eliminado por el procesamiento original ni estima estadística multi-registro.",
        "",
        "## 4. Modelo no lineal",
        "- Ecuación: `m u¨(t) + c u˙(t) + f_s(u,z) = -m a_g(t)`.",
        "- Masa: `m=1`.",
        f"- Amortiguamiento viscoso inicial: `xi={damping:.3f}`.",
        "- Rigidez inicial: `k0 = m*(2*pi/T)^2`.",
        f"- Histéresis: bilineal EH cinemática no degradante, `alpha={alpha:.3f}` y `k_post=alpha*k0`.",
        f"- Factores de reducción principales: `{', '.join(_fmt(value) for value in r_factors)}`.",
        "- Definición de resistencia: `Fy = k0*max(abs(u_elastic_benchmark))/R`; `dy=max(abs(u_elastic_benchmark))/R`.",
        "- `Fy` y `dy` se calculan solo con el benchmark elástico de Piloto 1B y se mantienen fijos para todas las degradaciones del mismo componente, período y R.",
        "",
        "## 5. Solver",
        f"- Integrador: Newmark average acceleration (`beta={NEWMARK_BETA:.2f}`, `gamma={NEWMARK_GAMMA:.2f}`).",
        "- Solución incremental: Newton-Raphson con tangente consistente.",
        f"- Tolerancia de equilibrio: `{newton_tolerance:.1e}`; máximo de iteraciones: `{newton_max_iterations}`.",
        f"- Validación: `{validation_status}`; detalle en `validation/nonlinear_solver_validation.md`.",
        f"- Filas con advertencia del solver: `{solver_warning_count}`; filas no convergidas: `{nonconverged_count}`.",
        "",
        "## 6. Parámetros de análisis",
        f"- Componentes: `{', '.join(COMPONENTS)}`.",
        f"- Períodos: `{', '.join(f'{value:g}' for value in periods)} s`.",
        f"- Grilla de filtrado: `{len(filter_grid)}` puntos copiados desde Piloto 1B, `T_C={filter_grid['T_C'].min():.5g}` a `{filter_grid['T_C'].max():.5g} s`.",
        f"- Umbral de cruce: `theta_R={THETA_THRESHOLD:.2f}`.",
        f"- Flag diagnóstico de ductilidad: `mu_max >= {DUCTILITY_COLLAPSE_THRESHOLD:g}`.",
        "",
        "## 7. Resumen de resultados por componente",
        component_summary.to_markdown(index=False),
        "",
        "## 8. Resumen de resultados GM",
        gm_summary.to_markdown(index=False),
        "",
        "## 9. Tabla de `T_C_MIN_rel_NL` para GM",
        gm_tcmin.to_markdown(index=False),
        "",
        "## 10. Comparación con elástico del Piloto 1B",
        "- La comparación usa la métrica GM de `outputs/29` y los cruces no lineales GM de este output.",
        "- Los valores `NaN` indican que la curva nunca baja de `theta_R=0.9` en la grilla evaluada.",
        "",
        "## 11. Comparación con criterio clásico `T_C = T/0.8`",
        "- La figura `TC_MIN_relative_vs_T_elastic_vs_nonlinear.png` incluye elástico GM, no lineal GM R=2, no lineal GM R=4 y la línea clásica.",
        "- La comparación es orientativa porque todos los cruces son relativos a un solo registro.",
        "",
        "## 12. Ductilidades alcanzadas",
        ductility_summary.to_markdown(index=False),
        "",
        f"- Máxima ductilidad observada: `mu={max_mu:.3f}` en componente `{max_mu_row['Component']}`, `T={float(max_mu_row['T']):g}s`, `R={_fmt(max_mu_row['R'])}`, `T_C={float(max_mu_row['T_C']):.4g}s`.",
        f"- Flags `mu>=8`: `{int(nonlinear_response['collapse_mu8_flag'].sum())}` filas componente.",
        "",
        "## 13. Interpretación",
        *interpretation,
        "",
        "## 14. Limitaciones",
        "- Un solo registro: no hay percentiles, dispersión entre eventos ni inferencia estadística.",
        "- Benchmark relativo: la señal base ya está procesada por H5.",
        "- Modelo bilineal simple: no hay IMK, pinching, degradación ni colapso físico.",
        "- El amortiguamiento viscoso se basa en rigidez inicial.",
        "- No hay estadística por percentiles ni calibración de coeficientes Damiani.",
        "- El filtro adicional conserva la aproximación práctica en frecuencia del Piloto 1B.",
        "",
        "## 15. Recomendación",
        "- El solver EH queda validado para este piloto bilineal no degradante.",
        "- Antes de escalar a 100 registros, conviene revisar manualmente más casos y luego escalar a una muestra no lineal de 20–30 registros con el mismo contrato de benchmark relativo.",
        "- No implementar IMK hasta congelar las verificaciones bilineales y la política de filtrado.",
        "",
        "## Figuras",
        "- `figures/nonlinear_theta_vs_TC_components_R2.png`",
        "- `figures/nonlinear_theta_vs_TC_components_R4.png`",
        "- `figures/nonlinear_theta_vs_TC_horizontal_GM_R2.png`",
        "- `figures/nonlinear_theta_vs_TC_horizontal_GM_R4.png`",
        "- `figures/TC_MIN_relative_vs_T_elastic_vs_nonlinear.png`",
        "- `figures/ductility_vs_TC_components_R2_R4.png`",
        "- `figures/hysteresis_loop_examples.png`",
        "",
        "## Reproducción",
        "- `python scripts/47_run_damiani_pilot_1c_nonlinear_bilinear.py`",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_readme(path: Path, output_dir: Path) -> None:
    lines = [
        "# `30_damiani_pilot_1c_nonlinear_bilinear`",
        "",
        "Output reproducible del Piloto 1C Damiani: respuesta no lineal SDOF bilineal elastic-hardening para el mismo registro y grilla de `outputs/29`.",
        "",
        "## Archivos principales",
        "- `response/nonlinear_bilinear_sdof_response_dense.csv`",
        "- `response/nonlinear_bilinear_horizontal_gm.csv`",
        "- `response/nonlinear_theta_crossings_0p9.csv`",
        "- `validation/nonlinear_solver_validation.md`",
        "- `report.md`",
        "",
        "## Reproducción",
        "- `python scripts/47_run_damiani_pilot_1c_nonlinear_bilinear.py`",
        "",
        f"Ruta absoluta al generar: `{output_dir}`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifest(
    output_dir: Path,
    selected_record: dict[str, Any],
    filter_grid_path: Path,
    elastic_dense_path: Path,
    nonlinear_response: pd.DataFrame,
    nonlinear_gm: pd.DataFrame,
    nonlinear_crossings: pd.DataFrame,
    validation_results: dict[str, Any],
) -> None:
    payload = {
        "created_utc": datetime.now(UTC).isoformat(),
        "RecordID": selected_record["RecordID"],
        "EventID": selected_record["EventID"],
        "StationID": selected_record["StationID"],
        "input_filter_grid": _relative_to_project(filter_grid_path),
        "input_elastic_dense": _relative_to_project(elastic_dense_path),
        "response_rows": int(len(nonlinear_response)),
        "horizontal_gm_rows": int(len(nonlinear_gm)),
        "crossing_rows": int(len(nonlinear_crossings)),
        "solver_validation_overall_pass": _validation_overall_pass(validation_results),
        "max_mu": float(nonlinear_response["mu_max"].max()),
        "collapse_mu8_rows": int(nonlinear_response["collapse_mu8_flag"].sum()),
        "solver_warning_rows": int(nonlinear_response["solver_warning"].map(_has_warning).sum()),
        "nonconverged_rows": int((~nonlinear_response["converged"].astype(bool)).sum()),
    }
    (output_dir / "run_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    files = sorted(path for path in output_dir.rglob("*") if path.is_file() and path.name != "manifest.csv")
    manifest = pd.DataFrame(
        [
            {
                "relative_path": _relative_to_project(path),
                "size_bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in files
        ]
    )
    manifest.to_csv(output_dir / "manifest.csv", index=False)


def _component_summary_table(nonlinear_response: pd.DataFrame) -> pd.DataFrame:
    table = (
        nonlinear_response.groupby(["Component", "T", "R"], sort=True)
        .agg(
            min_theta_R_nonlinear=("theta_R_nonlinear", "min"),
            theta_at_max_flc=("theta_R_nonlinear", lambda values: float(values.iloc[-1])),
            mu_benchmark=("mu_max", lambda values: float(values.iloc[0])),
            max_mu_over_grid=("mu_max", "max"),
            any_mu8=("collapse_mu8_flag", "any"),
            max_iterations=("iterations_max", "max"),
        )
        .reset_index()
    )
    for column in ["min_theta_R_nonlinear", "theta_at_max_flc", "mu_benchmark", "max_mu_over_grid"]:
        table[column] = table[column].map(lambda value: _round_or_nan(value, 5))
    return table


def _gm_summary_table(nonlinear_gm: pd.DataFrame) -> pd.DataFrame:
    table = (
        nonlinear_gm.groupby(["T", "R"], sort=True)
        .agg(
            min_theta_R_NL_GM=("theta_R_NL_GM", "min"),
            theta_GM_at_max_flc=("theta_R_NL_GM", lambda values: float(values.iloc[-1])),
            mu_GM_benchmark=("mu_max_GM", lambda values: float(values.iloc[0])),
            max_mu_GM_over_grid=("mu_max_GM", "max"),
            any_mu8_GM=("collapse_mu8_flag_GM", "any"),
        )
        .reset_index()
    )
    for column in ["min_theta_R_NL_GM", "theta_GM_at_max_flc", "mu_GM_benchmark", "max_mu_GM_over_grid"]:
        table[column] = table[column].map(lambda value: _round_or_nan(value, 5))
    return table


def _gm_tcmin_comparison_table(elastic_crossings: pd.DataFrame, nonlinear_crossings: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    elastic_gm = elastic_crossings[(elastic_crossings["Metric"] == "HorizontalMetric") & (elastic_crossings["Component"] == "GM")]
    nonlinear_gm = nonlinear_crossings[(nonlinear_crossings["Metric"] == "HorizontalMetric") & (nonlinear_crossings["Component"] == "GM")]
    for period in DEFAULT_PERIODS:
        elastic_row = elastic_gm[np.isclose(elastic_gm["T"].astype(float), float(period))]
        r2 = nonlinear_gm[np.isclose(nonlinear_gm["T"].astype(float), float(period)) & np.isclose(nonlinear_gm["R"].astype(float), 2.0)]
        r4 = nonlinear_gm[np.isclose(nonlinear_gm["T"].astype(float), float(period)) & np.isclose(nonlinear_gm["R"].astype(float), 4.0)]
        rows.append(
            {
                "T": float(period),
                "Elastic_GM": _round_or_nan(_first_float(elastic_row, "T_C_MIN_rel"), 5),
                "NL_GM_R2": _round_or_nan(_first_float(r2, "T_C_MIN_rel_NL"), 5),
                "NL_GM_R4": _round_or_nan(_first_float(r4, "T_C_MIN_rel_NL"), 5),
                "T_C_classic_T_over_0p8": _round_or_nan(float(period) / 0.8, 5),
            }
        )
    return pd.DataFrame(rows)


def _ductility_summary_table(nonlinear_response: pd.DataFrame, nonlinear_gm: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (component, r_value), group in nonlinear_response.groupby(["Component", "R"], sort=True):
        benchmark = group[np.isclose(group["f_lc"].astype(float), 0.02)]
        rows.append(
            {
                "Metric": "Component",
                "Component_or_Metric": component,
                "R": _clean_r_value(r_value),
                "mu_benchmark_max": float(benchmark["mu_max"].max()),
                "mu_grid_max": float(group["mu_max"].max()),
                "flags_mu8": int(group["collapse_mu8_flag"].sum()),
            }
        )
    for r_value, group in nonlinear_gm.groupby("R", sort=True):
        benchmark = group[np.isclose(group["f_lc"].astype(float), 0.02)]
        rows.append(
            {
                "Metric": "HorizontalMetric",
                "Component_or_Metric": "GM",
                "R": _clean_r_value(r_value),
                "mu_benchmark_max": float(benchmark["mu_max_GM"].max()),
                "mu_grid_max": float(group["mu_max_GM"].max()),
                "flags_mu8": int(group["collapse_mu8_flag_GM"].sum()),
            }
        )
    table = pd.DataFrame(rows)
    for column in ["mu_benchmark_max", "mu_grid_max"]:
        table[column] = table[column].map(lambda value: _round_or_nan(value, 5))
    return table


def _interpretation_lines(
    nonlinear_response: pd.DataFrame,
    nonlinear_gm: pd.DataFrame,
    nonlinear_crossings: pd.DataFrame,
    elastic_crossings: pd.DataFrame,
) -> list[str]:
    lines: list[str] = []
    min_row = nonlinear_response.loc[nonlinear_response["theta_R_nonlinear"].idxmin()]
    lines.append(
        f"- Mayor sensibilidad componente: `{min_row['Component']}` en `T={float(min_row['T']):g}s`, `R={_fmt(min_row['R'])}`, con `min(theta_R_NL)={float(min_row['theta_R_nonlinear']):.3f}`."
    )
    gm_tc = _gm_tcmin_comparison_table(elastic_crossings, nonlinear_crossings)
    r2_values = pd.to_numeric(gm_tc["NL_GM_R2"], errors="coerce")
    r4_values = pd.to_numeric(gm_tc["NL_GM_R4"], errors="coerce")
    comparable = np.isfinite(r2_values) & np.isfinite(r4_values)
    if np.any(comparable):
        greater_count = int(np.sum(r4_values[comparable] >= r2_values[comparable]))
        lines.append(f"- En GM, `R=4` exige `T_C_MIN_rel_NL` mayor o igual que `R=2` en `{greater_count}` de `{int(np.sum(comparable))}` períodos con cruce comparable.")
    else:
        lines.append("- En GM no hay suficientes cruces simultáneos para comparar `R=4` contra `R=2` en todos los períodos.")
    robust_periods = []
    sensitive_periods = []
    gm_cross = nonlinear_crossings[(nonlinear_crossings["Metric"] == "HorizontalMetric") & (nonlinear_crossings["Component"] == "GM")]
    for period in DEFAULT_PERIODS:
        period_rows = gm_cross[np.isclose(gm_cross["T"].astype(float), float(period))]
        statuses = set(period_rows["status"].astype(str))
        if statuses == {"NEVER_BELOW_0.9"}:
            robust_periods.append(f"{period:g}s")
        elif "CROSSES_0.9" in statuses or "ALWAYS_BELOW_0.9" in statuses:
            sensitive_periods.append(f"{period:g}s")
    lines.append(f"- Períodos robustos en GM dentro de la grilla: `{', '.join(robust_periods) if robust_periods else 'ninguno'}`.")
    lines.append(f"- Períodos sensibles en GM dentro de la grilla: `{', '.join(sensitive_periods) if sensitive_periods else 'ninguno'}`.")
    component_mins = (
        nonlinear_response.groupby("Component", sort=True)["theta_R_nonlinear"]
        .min()
        .reset_index()
        .sort_values("theta_R_nonlinear")
    )
    critical_component = str(component_mins.iloc[0]["Component"])
    lines.append(f"- La componente crítica por mínimo global de `theta_R_NL` es `{critical_component}`.")
    gm_min = float(nonlinear_gm["theta_R_NL_GM"].min())
    lines.append(f"- La métrica GM alcanza un mínimo `theta_R_NL_GM={gm_min:.3f}`; debe leerse como sensibilidad relativa de un solo registro.")
    return lines


def _validation_overall_pass(validation_results: dict[str, Any]) -> bool:
    stability = validation_results["stability"]
    return bool(
        validation_results["elastic_validation_pass"]
        and validation_results["no_yield_pass"]
        and validation_results["backbone_pass"]
        and stability["pass"]
    )


def _elastic_benchmark_lookup(elastic_dense: pd.DataFrame) -> dict[tuple[str, float], float]:
    lookup: dict[tuple[str, float], float] = {}
    for component in COMPONENTS:
        for period in DEFAULT_PERIODS:
            rows = elastic_dense[(elastic_dense["Component"] == component) & np.isclose(elastic_dense["T"].astype(float), float(period))]
            if rows.empty:
                raise ValueError(f"Missing elastic benchmark for Component={component}, T={period:g}s.")
            values = pd.to_numeric(rows["u_max_benchmark"], errors="coerce").dropna().unique()
            if len(values) != 1:
                raise ValueError(f"Elastic benchmark must be unique for Component={component}, T={period:g}s.")
            lookup[(component, float(period))] = float(values[0])
    return lookup


def _initial_stiffness(period: float) -> float:
    return (2.0 * math.pi / float(period)) ** 2


def _bilinear_backbone_force(displacement: np.ndarray, *, k0: float, fy: float, alpha: float) -> np.ndarray:
    u = np.asarray(displacement, dtype=float)
    dy = float(fy) / float(k0)
    abs_u = np.abs(u)
    elastic_force = float(k0) * u
    post_force = np.sign(u) * (float(fy) + float(alpha) * float(k0) * (abs_u - dy))
    return np.where(abs_u <= dy, elastic_force, post_force)


def _nearest_case_id(filter_grid: pd.DataFrame, flc: float) -> str:
    index = (filter_grid["f_lc"].astype(float) - float(flc)).abs().idxmin()
    return str(filter_grid.loc[index, "case_id"])


def _first_float(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame:
        return math.nan
    value = pd.to_numeric(frame.iloc[0:1][column], errors="coerce").iloc[0]
    return float(value) if np.isfinite(value) else math.nan


def _save_figure_data(path: Path, *frames: pd.DataFrame) -> None:
    prepared: list[pd.DataFrame] = []
    for index, frame in enumerate(frames):
        if frame is None or frame.empty:
            continue
        copy = frame.copy()
        copy.insert(0, "figure_data_block", index + 1)
        prepared.append(copy)
    if prepared:
        pd.concat(prepared, ignore_index=True, sort=False).to_csv(path.with_suffix(".csv"), index=False)


def _group_warning_count(values: pd.Series) -> int:
    if pd.api.types.is_numeric_dtype(values):
        return int(pd.to_numeric(values, errors="coerce").fillna(0).sum())
    return int(values.map(_has_warning).sum())


def _has_warning(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    text = str(value).strip()
    return bool(text and text.lower() not in {"nan", "none"})


def _safe_absmax(values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0 or not np.any(np.isfinite(array)):
        return math.nan
    return float(np.nanmax(np.abs(array)))


def _finite_float(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if np.isfinite(result) else math.nan


def _fmt(value: Any) -> str:
    number = _finite_float(value)
    if np.isfinite(number):
        return f"{number:g}"
    return str(value)


def _round_or_nan(value: Any, digits: int) -> float:
    number = _finite_float(value)
    return round(number, digits) if np.isfinite(number) else math.nan


def _clean_r_value(value: Any) -> int | float:
    number = float(value)
    return int(number) if number.is_integer() else number


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
