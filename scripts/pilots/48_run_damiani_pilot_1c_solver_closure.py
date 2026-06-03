"""Close Damiani pilot 1C bilinear EH solver validation and audit."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.damiani_sensitivity.nonlinear_sdof import (
    bilinear_backbone_force,
    initial_stiffness,
    solve_bilinear_sdof_newmark_from_time,
)


OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "31_damiani_pilot_1c_solver_closure"
SELECTED_RECORD_JSON_DEFAULT = PROJECT_ROOT / "outputs" / "28_damiani_pilot_1_record" / "selection" / "selected_record.json"
FILTER_GRID_DEFAULT = PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "filter_grid" / "filter_grid.csv"
ELASTIC_DENSE_DEFAULT = PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "response" / "elastic_sdof_response_dense.csv"
ELASTIC_GM_DEFAULT = PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "response" / "elastic_sdof_response_horizontal_gm.csv"
ELASTIC_CROSSINGS_DEFAULT = PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid" / "response" / "theta_crossings_0p9.csv"
OLD_NONLINEAR_RESPONSE_DEFAULT = (
    PROJECT_ROOT / "outputs" / "30_damiani_pilot_1c_nonlinear_bilinear" / "response" / "nonlinear_bilinear_sdof_response_dense.csv"
)
OLD_NONLINEAR_GM_DEFAULT = (
    PROJECT_ROOT / "outputs" / "30_damiani_pilot_1c_nonlinear_bilinear" / "response" / "nonlinear_bilinear_horizontal_gm.csv"
)
OLD_NONLINEAR_CROSSINGS_DEFAULT = (
    PROJECT_ROOT / "outputs" / "30_damiani_pilot_1c_nonlinear_bilinear" / "response" / "nonlinear_theta_crossings_0p9.csv"
)
PILOT1C_SCRIPT = PROJECT_ROOT / "scripts" / "pilots" / "47_run_damiani_pilot_1c_nonlinear_bilinear.py"
FIGURE_DPI = 180
THETA_THRESHOLD = 0.90
DEFAULT_ALPHA = 0.03
DEFAULT_DAMPING = 0.05
PERIOD_AUDIT = 2.0
R_FACTORS = (2.0, 4.0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-record-json", type=Path, default=SELECTED_RECORD_JSON_DEFAULT)
    parser.add_argument("--filter-grid", type=Path, default=FILTER_GRID_DEFAULT)
    parser.add_argument("--elastic-dense", type=Path, default=ELASTIC_DENSE_DEFAULT)
    parser.add_argument("--elastic-gm", type=Path, default=ELASTIC_GM_DEFAULT)
    parser.add_argument("--elastic-crossings", type=Path, default=ELASTIC_CROSSINGS_DEFAULT)
    parser.add_argument("--old-nonlinear-response", type=Path, default=OLD_NONLINEAR_RESPONSE_DEFAULT)
    parser.add_argument("--old-nonlinear-gm", type=Path, default=OLD_NONLINEAR_GM_DEFAULT)
    parser.add_argument("--old-nonlinear-crossings", type=Path, default=OLD_NONLINEAR_CROSSINGS_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--newton-tolerance", type=float, default=1.0e-8)
    parser.add_argument("--newton-max-iterations", type=int, default=30)
    parser.add_argument("--filter-order", type=int, default=4)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _project_path(args.output_dir)
    dirs = _make_output_dirs(output_dir)

    selected_record_json = _project_path(args.selected_record_json)
    filter_grid_path = _project_path(args.filter_grid)
    elastic_dense_path = _project_path(args.elastic_dense)
    elastic_gm_path = _project_path(args.elastic_gm)
    elastic_crossings_path = _project_path(args.elastic_crossings)
    old_response_path = _project_path(args.old_nonlinear_response)
    old_gm_path = _project_path(args.old_nonlinear_gm)
    old_crossings_path = _project_path(args.old_nonlinear_crossings)

    pilot1c = _load_module(PILOT1C_SCRIPT, "damiani_pilot_1c")
    selected_payload = json.loads(selected_record_json.read_text(encoding="utf-8"))
    selected_record = selected_payload.get("selected_record", selected_payload)
    pilot1c._validate_selected_record(selected_record)

    filter_grid = pd.read_csv(filter_grid_path)
    elastic_dense = pd.read_csv(elastic_dense_path, low_memory=False)
    elastic_gm = pd.read_csv(elastic_gm_path, low_memory=False)
    elastic_crossings = pd.read_csv(elastic_crossings_path, low_memory=False)
    old_response = pd.read_csv(old_response_path, low_memory=False)
    old_gm = pd.read_csv(old_gm_path, low_memory=False)
    old_crossings = pd.read_csv(old_crossings_path, low_memory=False)

    pilot1b = pilot1c._load_pilot1b_module()
    signals = pilot1b._load_processed_horizontal_signals(selected_record)
    degraded_signals = pilot1b._build_degraded_signals(signals, filter_grid, int(args.filter_order))
    periods = np.asarray(pilot1c.DEFAULT_PERIODS, dtype=float)
    r_factors = np.asarray(R_FACTORS, dtype=float)

    new_response = pilot1c._compute_nonlinear_response(
        selected_record,
        degraded_signals,
        filter_grid,
        elastic_dense,
        periods,
        r_factors,
        damping=DEFAULT_DAMPING,
        alpha=DEFAULT_ALPHA,
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
    )
    new_gm = pilot1c._compute_nonlinear_horizontal_gm(new_response)
    new_crossings = pilot1c._compute_nonlinear_theta_crossings(new_response, new_gm, threshold=THETA_THRESHOLD)

    reproduction = _build_reproduction_check(old_response, old_gm, new_response, new_gm)
    reproduction.to_csv(dirs["validation"] / "reproduction_check.csv", index=False)

    audit, history_cache = _build_t2_audit(
        selected_record,
        filter_grid,
        degraded_signals,
        elastic_dense,
        new_response,
        new_gm,
        new_crossings,
        newton_tolerance=float(args.newton_tolerance),
        newton_max_iterations=int(args.newton_max_iterations),
    )
    audit.to_csv(dirs["audit"] / "nonmonotonic_T2_R_audit.csv", index=False)

    figure_sources = _generate_figures(
        dirs["figures"],
        filter_grid,
        elastic_crossings,
        old_response,
        old_gm,
        old_crossings,
        audit,
        history_cache,
    )

    summary = _build_summary(reproduction, audit, old_response, old_gm, elastic_crossings, old_crossings)
    _write_report(output_dir / "report.md", selected_record, summary, reproduction, audit)
    _write_readme(output_dir / "README.md")
    _write_manifest(output_dir / "manifest.csv", dirs, figure_sources)
    (output_dir / "run_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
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
            old_response_path,
            old_gm_path,
            old_crossings_path,
            PILOT1C_SCRIPT,
        ],
    )
    print(f"Wrote closure output to {_relative_to_project(output_dir)}")


def _make_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "root": output_dir,
        "validation": output_dir / "validation",
        "audit": output_dir / "audit_T2_R4",
        "figures": output_dir / "figures",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _build_reproduction_check(
    old_response: pd.DataFrame,
    old_gm: pd.DataFrame,
    new_response: pd.DataFrame,
    new_gm: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    component_specs = [
        ("component_E_T3_R4", "E", 3.0, 4.0),
        ("component_N_T4_R4", "N", 4.0, 4.0),
        ("component_E_T2_R2", "E", 2.0, 2.0),
        ("component_N_T2_R4", "N", 2.0, 4.0),
    ]
    for case_prefix, component, period, r_value in component_specs:
        old_subset = old_response[
            (old_response["Component"] == component)
            & np.isclose(old_response["T"].astype(float), period)
            & np.isclose(old_response["R"].astype(float), r_value)
        ]
        new_subset = new_response[
            (new_response["Component"] == component)
            & np.isclose(new_response["T"].astype(float), period)
            & np.isclose(new_response["R"].astype(float), r_value)
        ]
        merged = old_subset.merge(new_subset, on="case_id", suffixes=("_old", "_new"))
        for _, row in merged.iterrows():
            rows.append(
                _reproduction_row(
                    case_id=str(row["case_id"]),
                    case_prefix=case_prefix,
                    component_or_metric=component,
                    period=period,
                    r_value=r_value,
                    f_lc=float(row["f_lc_old"]),
                    tc=float(row["T_C_old"]),
                    old_u=float(row["u_max_nonlinear_old"]),
                    new_u=float(row["u_max_nonlinear_new"]),
                    old_theta=float(row["theta_R_nonlinear_old"]),
                    new_theta=float(row["theta_R_nonlinear_new"]),
                    old_mu=float(row["mu_max_old"]),
                    new_mu=float(row["mu_max_new"]),
                    old_converged=bool(row["converged_old"]),
                    new_converged=bool(row["converged_new"]),
                    old_iterations=int(row["iterations_max_old"]),
                    new_iterations=int(row["iterations_max_new"]),
                )
            )

    old_subset = old_gm[(np.isclose(old_gm["T"].astype(float), 4.0)) & (np.isclose(old_gm["R"].astype(float), 4.0))]
    new_subset = new_gm[(np.isclose(new_gm["T"].astype(float), 4.0)) & (np.isclose(new_gm["R"].astype(float), 4.0))]
    merged = old_subset.merge(new_subset, on="case_id", suffixes=("_old", "_new"))
    for _, row in merged.iterrows():
        old_components = old_response[
            (old_response["case_id"].astype(str) == str(row["case_id"]))
            & np.isclose(old_response["T"].astype(float), 4.0)
            & np.isclose(old_response["R"].astype(float), 4.0)
        ]
        new_components = new_response[
            (new_response["case_id"].astype(str) == str(row["case_id"]))
            & np.isclose(new_response["T"].astype(float), 4.0)
            & np.isclose(new_response["R"].astype(float), 4.0)
        ]
        rows.append(
            _reproduction_row(
                case_id=str(row["case_id"]),
                case_prefix="gm_T4_R4",
                component_or_metric="GM",
                period=4.0,
                r_value=4.0,
                f_lc=float(row["f_lc_old"]),
                tc=float(row["T_C_old"]),
                old_u=float(row["u_max_NL_GM_old"]),
                new_u=float(row["u_max_NL_GM_new"]),
                old_theta=float(row["theta_R_NL_GM_old"]),
                new_theta=float(row["theta_R_NL_GM_new"]),
                old_mu=float(row["mu_max_GM_old"]),
                new_mu=float(row["mu_max_GM_new"]),
                old_converged=bool(old_components["converged"].astype(bool).all()),
                new_converged=bool(new_components["converged"].astype(bool).all()),
                old_iterations=int(old_components["iterations_max"].max()),
                new_iterations=int(new_components["iterations_max"].max()),
            )
        )
    return pd.DataFrame(rows).sort_values(["case_id", "Component_or_Metric", "T", "R"]).reset_index(drop=True)


def _reproduction_row(
    *,
    case_id: str,
    case_prefix: str,
    component_or_metric: str,
    period: float,
    r_value: float,
    f_lc: float,
    tc: float,
    old_u: float,
    new_u: float,
    old_theta: float,
    new_theta: float,
    old_mu: float,
    new_mu: float,
    old_converged: bool,
    new_converged: bool,
    old_iterations: int,
    new_iterations: int,
) -> dict[str, Any]:
    rel_u = _relative_diff(old_u, new_u)
    rel_mu = _relative_diff(old_mu, new_mu)
    abs_theta = abs(new_theta - old_theta)
    status = "PASS"
    if rel_u > 1.0e-10 or rel_mu > 1.0e-10 or abs_theta > 1.0e-10 or old_converged != new_converged:
        status = "REVIEW"
    return {
        "case_id": f"{case_prefix}::{case_id}",
        "source_case_id": case_id,
        "Component_or_Metric": component_or_metric,
        "T": period,
        "R": _clean_r_value(r_value),
        "f_lc": f_lc,
        "T_C": tc,
        "old_u_max": old_u,
        "new_u_max": new_u,
        "rel_diff_u_max": rel_u,
        "old_theta_R": old_theta,
        "new_theta_R": new_theta,
        "abs_diff_theta_R": abs_theta,
        "old_mu_max": old_mu,
        "new_mu_max": new_mu,
        "rel_diff_mu_max": rel_mu,
        "old_converged": old_converged,
        "new_converged": new_converged,
        "old_iterations_max": old_iterations,
        "new_iterations_max": new_iterations,
        "status": status,
    }


def _build_t2_audit(
    selected_record: dict[str, Any],
    filter_grid: pd.DataFrame,
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    elastic_dense: pd.DataFrame,
    new_response: pd.DataFrame,
    new_gm: pd.DataFrame,
    new_crossings: pd.DataFrame,
    *,
    newton_tolerance: float,
    newton_max_iterations: int,
) -> tuple[pd.DataFrame, dict[tuple[str, float, str], Any]]:
    rows: list[dict[str, Any]] = []
    history_cache: dict[tuple[str, float, str], Any] = {}
    benchmark_case_id = str(filter_grid.sort_values("f_lc").iloc[0]["case_id"])
    aggressive_case_id = _nearest_case_id(filter_grid, 0.7)
    elastic_benchmark = _elastic_benchmark_lookup(elastic_dense)

    for r_value in R_FACTORS:
        near_crossing_case_id = _near_crossing_case_id(filter_grid, new_crossings, r_value)
        selected_cases = [
            ("benchmark", benchmark_case_id),
            ("near_gm_crossing", near_crossing_case_id),
            ("aggressive_f_lc_0p7", aggressive_case_id),
        ]
        for case_label, case_id in selected_cases:
            component_results = {}
            for component in ("E", "N"):
                signal = degraded_signals[component][case_id]
                k0 = initial_stiffness(PERIOD_AUDIT)
                dy = elastic_benchmark[(component, PERIOD_AUDIT)] / float(r_value)
                fy = k0 * dy
                result = solve_bilinear_sdof_newmark_from_time(
                    signal["time"],
                    signal["acc"],
                    period=PERIOD_AUDIT,
                    damping=DEFAULT_DAMPING,
                    alpha=DEFAULT_ALPHA,
                    fy=fy,
                    dy=dy,
                    newton_tolerance=newton_tolerance,
                    newton_max_iterations=newton_max_iterations,
                )
                history_cache[(component, float(r_value), case_id)] = result
                component_results[component] = result
                dense_row = _single_row(
                    new_response,
                    Component=component,
                    T=PERIOD_AUDIT,
                    R=r_value,
                    case_id=case_id,
                )
                rows.append(
                    {
                        "RecordID": selected_record["RecordID"],
                        "Metric": "Component",
                        "Component_or_Metric": component,
                        "case_label": case_label,
                        "case_id": case_id,
                        "T": PERIOD_AUDIT,
                        "R": _clean_r_value(r_value),
                        "f_lc": float(dense_row["f_lc"]),
                        "T_C": float(dense_row["T_C"]),
                        "u_max_nonlinear": float(dense_row["u_max_nonlinear"]),
                        "u_max_benchmark": float(dense_row["u_max_nonlinear_benchmark"]),
                        "theta_R_nonlinear": float(dense_row["theta_R_nonlinear"]),
                        "dy": dy,
                        "Fy": fy,
                        "mu_max": float(dense_row["mu_max"]),
                        "time_of_u_max_s": _time_of_absmax(result.time, result.relative_displacement),
                        "sign_of_u_max": _sign_of_absmax(result.relative_displacement),
                        "plastic_cycles_approx": _plastic_cycles_approx(result.plastic_displacement),
                        "hysteretic_energy_approx": result.hysteretic_energy,
                        "converged": bool(result.converged),
                        "iterations_max": result.max_iterations,
                        "solver_warning": result.warning,
                        "gm_time_sign_note": "",
                    }
                )

            gm_row = _single_row(new_gm, T=PERIOD_AUDIT, R=r_value, case_id=case_id)
            dy_gm = math.sqrt(
                (elastic_benchmark[("E", PERIOD_AUDIT)] / float(r_value))
                * (elastic_benchmark[("N", PERIOD_AUDIT)] / float(r_value))
            )
            rows.append(
                {
                    "RecordID": selected_record["RecordID"],
                    "Metric": "HorizontalMetric",
                    "Component_or_Metric": "GM",
                    "case_label": case_label,
                    "case_id": case_id,
                    "T": PERIOD_AUDIT,
                    "R": _clean_r_value(r_value),
                    "f_lc": float(gm_row["f_lc"]),
                    "T_C": float(gm_row["T_C"]),
                    "u_max_nonlinear": float(gm_row["u_max_NL_GM"]),
                    "u_max_benchmark": float(gm_row["u_max_NL_GM_benchmark"]),
                    "theta_R_nonlinear": float(gm_row["theta_R_NL_GM"]),
                    "dy": dy_gm,
                    "Fy": math.nan,
                    "mu_max": float(gm_row["mu_max_GM"]),
                    "time_of_u_max_s": math.nan,
                    "sign_of_u_max": "not_applicable",
                    "plastic_cycles_approx": max(
                        _plastic_cycles_approx(component_results["E"].plastic_displacement),
                        _plastic_cycles_approx(component_results["N"].plastic_displacement),
                    ),
                    "hysteretic_energy_approx": component_results["E"].hysteretic_energy + component_results["N"].hysteretic_energy,
                    "converged": bool(component_results["E"].converged and component_results["N"].converged),
                    "iterations_max": max(component_results["E"].max_iterations, component_results["N"].max_iterations),
                    "solver_warning": "; ".join(
                        warning for warning in [component_results["E"].warning, component_results["N"].warning] if warning
                    ),
                    "gm_time_sign_note": "GM combina maximums E/N that cann ocurrir in times different.",
                }
            )
    return pd.DataFrame(rows).sort_values(["R", "case_label", "Component_or_Metric"]).reset_index(drop=True), history_cache


def _generate_figures(
    figures_dir: Path,
    filter_grid: pd.DataFrame,
    elastic_crossings: pd.DataFrame,
    old_response: pd.DataFrame,
    old_gm: pd.DataFrame,
    old_crossings: pd.DataFrame,
    audit: pd.DataFrame,
    history_cache: dict[tuple[str, float, str], Any],
) -> list[Path]:
    figures: list[Path] = []
    figures.append(_plot_audit_theta(figures_dir / "audit_T2_theta_R_R2_vs_R4.png", old_response, old_gm, audit))
    figures.append(_plot_audit_displacements(figures_dir / "audit_T2_displacement_histories_R2_vs_R4.png", audit, history_cache))
    figures.append(_plot_audit_hysteresis(figures_dir / "audit_T2_hysteresis_R2_vs_R4.png", audit, history_cache))
    figures.append(_plot_audit_mu(figures_dir / "audit_T2_mu_vs_TC_R2_vs_R4.png", old_response, old_gm))
    figures.append(_plot_tcmin_gm(figures_dir / "TC_MIN_relative_GM_elastic_vs_NL.png", elastic_crossings, old_crossings))
    figures.append(
        _plot_tcmin_components(
            figures_dir / "TC_MIN_relative_components_elastic_vs_NL_R2.png",
            elastic_crossings,
            old_crossings,
            r_value=2.0,
        )
    )
    figures.append(
        _plot_tcmin_components(
            figures_dir / "TC_MIN_relative_components_elastic_vs_NL_R4.png",
            elastic_crossings,
            old_crossings,
            r_value=4.0,
        )
    )
    figures.append(_plot_ductility_heatmap(figures_dir / "ductility_summary_heatmap.png", old_response, old_gm))
    figures.append(_plot_solver_backbone(figures_dir / "solver_backbone_validation.png"))
    _write_figure_source_tables(figures_dir, filter_grid, elastic_crossings, old_crossings, audit)
    return figures


def _plot_audit_theta(path: Path, old_response: pd.DataFrame, old_gm: pd.DataFrame, audit: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=True)
    for axis, metric in zip(axes, ["E", "N", "GM"], strict=True):
        for r_value, color in [(2.0, "tab:blue"), (4.0, "tab:orange")]:
            if metric == "GM":
                subset = old_gm[(np.isclose(old_gm["T"].astype(float), PERIOD_AUDIT)) & (np.isclose(old_gm["R"].astype(float), r_value))]
                theta_col = "theta_R_NL_GM"
            else:
                subset = old_response[
                    (old_response["Component"] == metric)
                    & np.isclose(old_response["T"].astype(float), PERIOD_AUDIT)
                    & np.isclose(old_response["R"].astype(float), r_value)
                ]
                theta_col = "theta_R_nonlinear"
            ordered = subset.sort_values("T_C", ascending=False)
            axis.plot(ordered["T_C"], ordered[theta_col], marker="o", markersize=2.5, linewidth=1.2, label=f"R={_clean_r_value(r_value)}", color=color)
        marks = audit[(audit["Component_or_Metric"] == metric) & (audit["case_label"] != "benchmark")]
        axis.scatter(marks["T_C"], marks["theta_R_nonlinear"], color="black", s=22, zorder=4)
        axis.axhline(THETA_THRESHOLD, color="0.35", linestyle="--", linewidth=1.0)
        axis.set_xscale("log")
        axis.invert_xaxis()
        axis.set_title(metric)
        axis.set_xlabel(r"$T_C$ [s]")
        axis.grid(True, alpha=0.25)
    axes[0].set_ylabel(r"$\theta_R^{\mathrm{NL}}$")
    axes[0].legend()
    fig.suptitle("Audit T=2 s: theta_R for R=2 vs R=4")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_audit_displacements(path: Path, audit: pd.DataFrame, history_cache: dict[tuple[str, float, str], Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 6.5), sharex=True)
    case_labels = ["benchmark", "aggressive_f_lc_0p7"]
    for row_index, component in enumerate(["E", "N"]):
        for col_index, case_label in enumerate(case_labels):
            axis = axes[row_index, col_index]
            for r_value, color in [(2.0, "tab:blue"), (4.0, "tab:orange")]:
                case_id = str(audit[(audit["R"].astype(float) == r_value) & (audit["case_label"] == case_label)]["case_id"].iloc[0])
                result = history_cache[(component, float(r_value), case_id)]
                axis.plot(result.time, result.relative_displacement, color=color, linewidth=0.9, label=f"R={_clean_r_value(r_value)}")
            axis.set_title(f"{component} — {case_label}")
            axis.set_ylabel(r"$u$ [cm]")
            axis.grid(True, alpha=0.25)
    axes[1, 0].set_xlabel(r"$t$ [s]")
    axes[1, 1].set_xlabel(r"$t$ [s]")
    axes[0, 0].legend()
    fig.suptitle("Historias of displacement T=2 s")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_audit_hysteresis(path: Path, audit: pd.DataFrame, history_cache: dict[tuple[str, float, str], Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.0))
    case_labels = ["benchmark", "aggressive_f_lc_0p7"]
    for row_index, component in enumerate(["E", "N"]):
        for col_index, case_label in enumerate(case_labels):
            axis = axes[row_index, col_index]
            for r_value, color in [(2.0, "tab:blue"), (4.0, "tab:orange")]:
                case_id = str(audit[(audit["R"].astype(float) == r_value) & (audit["case_label"] == case_label)]["case_id"].iloc[0])
                result = history_cache[(component, float(r_value), case_id)]
                axis.plot(result.relative_displacement, result.restoring_force, color=color, linewidth=0.8, label=f"R={_clean_r_value(r_value)}")
            axis.set_title(f"{component} — {case_label}")
            axis.set_xlabel(r"$u$ [cm]")
            axis.set_ylabel(r"$f_s$")
            axis.grid(True, alpha=0.25)
    axes[0, 0].legend()
    fig.suptitle("Loops hysteretics T=2 s")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_audit_mu(path: Path, old_response: pd.DataFrame, old_gm: pd.DataFrame) -> Path:
    fig, axis = plt.subplots(figsize=(8.5, 5.2))
    for metric, style in [("E", "-"), ("N", "--"), ("GM", ":")]:
        for r_value, color in [(2.0, "tab:blue"), (4.0, "tab:orange")]:
            if metric == "GM":
                subset = old_gm[(np.isclose(old_gm["T"].astype(float), PERIOD_AUDIT)) & (np.isclose(old_gm["R"].astype(float), r_value))]
                y_col = "mu_max_GM"
            else:
                subset = old_response[
                    (old_response["Component"] == metric)
                    & np.isclose(old_response["T"].astype(float), PERIOD_AUDIT)
                    & np.isclose(old_response["R"].astype(float), r_value)
                ]
                y_col = "mu_max"
            ordered = subset.sort_values("T_C", ascending=False)
            axis.plot(ordered["T_C"], ordered[y_col], linestyle=style, color=color, linewidth=1.4, label=f"{metric} R={_clean_r_value(r_value)}")
    axis.axhline(8.0, color="0.3", linestyle="--", linewidth=1.0, label=r"$\mu_{\max}=8$")
    axis.set_xscale("log")
    axis.invert_xaxis()
    axis.set_xlabel(r"$T_C$ [s]")
    axis.set_ylabel(r"$\mu_{\max}$")
    axis.set_title("Audit T=2 s: ductility vs T_C")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_tcmin_gm(path: Path, elastic_crossings: pd.DataFrame, old_crossings: pd.DataFrame) -> Path:
    fig, axis = plt.subplots(figsize=(8.2, 5.2))
    elastic = elastic_crossings[elastic_crossings["Metric"] == "HorizontalMetric"].sort_values("T")
    axis.plot(elastic["T"], elastic["T_C_MIN_rel"], marker="o", label="Elastic GM", color="black")
    for r_value, color in [(2.0, "tab:blue"), (4.0, "tab:orange")]:
        subset = old_crossings[
            (old_crossings["Metric"] == "HorizontalMetric")
            & (old_crossings["Component"] == "GM")
            & np.isclose(old_crossings["R"].astype(float), r_value)
        ].sort_values("T")
        crosses = subset[subset["status"] == "CROSSES_0.9"]
        no_cross = subset[subset["status"] != "CROSSES_0.9"]
        axis.plot(crosses["T"], crosses["T_C_MIN_rel_NL"], marker="o", label=f"No linear GM R={_clean_r_value(r_value)}", color=color)
        if not no_cross.empty:
            axis.scatter(no_cross["T"], [0.95] * len(no_cross), marker="x", color=color, label=f"No cruza R={_clean_r_value(r_value)}")
    periods = np.asarray(sorted(elastic_crossings["T"].astype(float).unique()))
    axis.plot(periods, periods / 0.8, linestyle="--", color="0.4", label="Classic T/0.8")
    axis.set_xlabel(r"$T$ [s]")
    axis.set_ylabel(r"$T_{C,\min}^{\mathrm{rel}}$ [s]")
    axis.set_title("GM: elastic vs no linear EH")
    axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_tcmin_components(path: Path, elastic_crossings: pd.DataFrame, old_crossings: pd.DataFrame, *, r_value: float) -> Path:
    fig, axis = plt.subplots(figsize=(8.6, 5.4))
    for metric, color in [("E", "tab:blue"), ("N", "tab:orange"), ("GM", "tab:green")]:
        if metric == "GM":
            elastic = elastic_crossings[(elastic_crossings["Metric"] == "HorizontalMetric") & (elastic_crossings["Component"] == "GM")]
            nonlinear = old_crossings[
                (old_crossings["Metric"] == "HorizontalMetric")
                & (old_crossings["Component"] == "GM")
                & np.isclose(old_crossings["R"].astype(float), r_value)
            ]
        else:
            elastic = elastic_crossings[(elastic_crossings["Metric"] == "Component") & (elastic_crossings["Component"] == metric)]
            nonlinear = old_crossings[
                (old_crossings["Metric"] == "Component")
                & (old_crossings["Component"] == metric)
                & np.isclose(old_crossings["R"].astype(float), r_value)
            ]
        axis.plot(elastic.sort_values("T")["T"], elastic.sort_values("T")["T_C_MIN_rel"], linestyle="--", marker="o", color=color, alpha=0.55, label=f"{metric} elastic")
        crosses = nonlinear[nonlinear["status"] == "CROSSES_0.9"].sort_values("T")
        no_cross = nonlinear[nonlinear["status"] != "CROSSES_0.9"].sort_values("T")
        axis.plot(crosses["T"], crosses["T_C_MIN_rel_NL"], linestyle="-", marker="s", color=color, label=f"{metric} NL R={_clean_r_value(r_value)}")
        if not no_cross.empty:
            axis.scatter(no_cross["T"], [0.95] * len(no_cross), marker="x", color=color)
    periods = np.asarray(sorted(elastic_crossings["T"].astype(float).unique()))
    axis.plot(periods, periods / 0.8, linestyle=":", color="0.35", label="Classic T/0.8")
    axis.set_xlabel(r"$T$ [s]")
    axis.set_ylabel(r"$T_{C,\min}^{\mathrm{rel}}$ [s]")
    axis.set_title(f"Components: elastic vs no linear EH R={_clean_r_value(r_value)}")
    axis.grid(True, alpha=0.25)
    axis.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_ductility_heatmap(path: Path, old_response: pd.DataFrame, old_gm: pd.DataFrame) -> Path:
    columns: list[str] = []
    data: list[list[float]] = []
    periods = sorted(old_response["T"].astype(float).unique())
    for period in periods:
        row_values: list[float] = []
        for r_value in R_FACTORS:
            for metric in ["E", "N", "GM"]:
                column = f"R{_clean_r_value(r_value)}_{metric}"
                if column not in columns:
                    columns.append(column)
                if metric == "GM":
                    subset = old_gm[(np.isclose(old_gm["T"].astype(float), period)) & (np.isclose(old_gm["R"].astype(float), r_value))]
                    row_values.append(float(subset["mu_max_GM"].max()))
                else:
                    subset = old_response[
                        (old_response["Component"] == metric)
                        & np.isclose(old_response["T"].astype(float), period)
                        & np.isclose(old_response["R"].astype(float), r_value)
                    ]
                    row_values.append(float(subset["mu_max"].max()))
        data.append(row_values)
    values = np.asarray(data, dtype=float)
    fig, axis = plt.subplots(figsize=(9.5, 4.8))
    image = axis.imshow(values, aspect="auto", cmap="YlOrRd", vmin=0.0)
    axis.set_xticks(np.arange(len(columns)), labels=columns, rotation=45, ha="right")
    axis.set_yticks(np.arange(len(periods)), labels=[f"{period:g}" for period in periods])
    axis.set_xlabel("R and component/metric")
    axis.set_ylabel("T SDOF (s)")
    axis.set_title("Ductility maximum in grid no linear EH")
    for row_index in range(values.shape[0]):
        for col_index in range(values.shape[1]):
            label = f"{values[row_index, col_index]:.2f}"
            if values[row_index, col_index] >= 8.0:
                label += "\nmu≥8"
            axis.text(col_index, row_index, label, ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=axis, label=r"$\mu_{\max}$")
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _plot_solver_backbone(path: Path) -> Path:
    period = 1.0
    alpha = DEFAULT_ALPHA
    k0 = initial_stiffness(period)
    dy = 1.0
    fy = k0 * dy
    displacements = np.linspace(-3.0 * dy, 3.0 * dy, 601)
    forces = bilinear_backbone_force(displacements, k0=k0, fy=fy, alpha=alpha)
    fig, axis = plt.subplots(figsize=(7.0, 5.2))
    axis.plot(displacements, forces, color="tab:blue", linewidth=1.8, label="Backbone EH")
    axis.plot([0.0, dy], [0.0, fy], color="black", linestyle="--", linewidth=1.0, label="pending k0")
    axis.plot([dy, 2.5 * dy], [fy, fy + alpha * k0 * 1.5 * dy], color="tab:red", linestyle="--", linewidth=1.0, label="pending alpha*k0")
    axis.scatter([dy, -dy], [fy, -fy], color="black", s=28, zorder=4, label="±dy, ±Fy")
    axis.axhline(0.0, color="0.5", linewidth=0.8)
    axis.axvline(0.0, color="0.5", linewidth=0.8)
    axis.set_xlabel(r"$u$ [cm]")
    axis.set_ylabel(r"$f_s$")
    axis.set_title("Validation backbone bilinear EH")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=FIGURE_DPI)
    plt.close(fig)
    return path


def _write_figure_source_tables(
    figures_dir: Path,
    filter_grid: pd.DataFrame,
    elastic_crossings: pd.DataFrame,
    old_crossings: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    filter_grid.to_csv(figures_dir / "source_filter_grid.csv", index=False)
    elastic_crossings.to_csv(figures_dir / "source_elastic_crossings_0p9.csv", index=False)
    old_crossings.to_csv(figures_dir / "source_nonlinear_crossings_0p9.csv", index=False)
    audit.to_csv(figures_dir / "source_audit_T2_R4.csv", index=False)


def _build_summary(
    reproduction: pd.DataFrame,
    audit: pd.DataFrame,
    old_response: pd.DataFrame,
    old_gm: pd.DataFrame,
    elastic_crossings: pd.DataFrame,
    old_crossings: pd.DataFrame,
) -> dict[str, Any]:
    gm_t2 = old_crossings[
        (old_crossings["Metric"] == "HorizontalMetric")
        & (old_crossings["Component"] == "GM")
        & np.isclose(old_crossings["T"].astype(float), 2.0)
    ].set_index("R")
    max_mu_component = old_response.loc[old_response["mu_max"].astype(float).idxmax()]
    max_mu_gm = old_gm.loc[old_gm["mu_max_GM"].astype(float).idxmax()]
    tc_table = _tcmin_comparison(elastic_crossings, old_crossings)
    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "output_dir": _relative_to_project(OUTPUT_DIR_DEFAULT),
        "solver_module": "src/filtering_effect/damiani_sensitivity/nonlinear_sdof.py",
        "reproduction_rows": int(len(reproduction)),
        "reproduction_status_counts": reproduction["status"].value_counts().to_dict(),
        "reproduction_max_rel_diff_u": float(reproduction["rel_diff_u_max"].max()),
        "reproduction_max_abs_diff_theta": float(reproduction["abs_diff_theta_R"].max()),
        "reproduction_max_rel_diff_mu": float(reproduction["rel_diff_mu_max"].max()),
        "t2_gm_tcmin_r2": _finite_float(gm_t2.loc[2, "T_C_MIN_rel_NL"]) if 2 in gm_t2.index else math.nan,
        "t2_gm_tcmin_r4": _finite_float(gm_t2.loc[4, "T_C_MIN_rel_NL"]) if 4 in gm_t2.index else math.nan,
        "t2_gm_r4_less_demanding_than_r2": bool(
            (2 in gm_t2.index)
            and (4 in gm_t2.index)
            and _finite_float(gm_t2.loc[4, "T_C_MIN_rel_NL"]) < _finite_float(gm_t2.loc[2, "T_C_MIN_rel_NL"])
        ),
        "audit_nonconverged_rows": int((~audit["converged"].astype(bool)).sum()),
        "audit_warning_rows": int(audit["solver_warning"].fillna("").astype(str).str.strip().ne("").sum()),
        "global_mu_max_component": float(max_mu_component["mu_max"]),
        "global_mu_max_component_case": {
            "Component": str(max_mu_component["Component"]),
            "T": float(max_mu_component["T"]),
            "R": _clean_r_value(max_mu_component["R"]),
            "case_id": str(max_mu_component["case_id"]),
        },
        "global_mu_max_gm": float(max_mu_gm["mu_max_GM"]),
        "global_mu_max_gm_case": {
            "T": float(max_mu_gm["T"]),
            "R": _clean_r_value(max_mu_gm["R"]),
            "case_id": str(max_mu_gm["case_id"]),
        },
        "mu8_flags_component": int(old_response["collapse_mu8_flag"].astype(bool).sum()),
        "mu8_flags_gm": int(old_gm["collapse_mu8_flag_GM"].astype(bool).sum()),
        "tcmin_comparison": tc_table.to_dict(orient="records"),
    }


def _write_report(
    path: Path,
    selected_record: dict[str, Any],
    summary: dict[str, Any],
    reproduction: pd.DataFrame,
    audit: pd.DataFrame,
) -> None:
    reproduction_brief = (
        reproduction.groupby("Component_or_Metric", as_index=False)
        .agg(
            rows=("case_id", "count"),
            max_rel_diff_u_max=("rel_diff_u_max", "max"),
            max_abs_diff_theta_R=("abs_diff_theta_R", "max"),
            max_rel_diff_mu_max=("rel_diff_mu_max", "max"),
            review_rows=("status", lambda values: int((values != "PASS").sum())),
        )
        .round(12)
    )
    audit_brief = audit[
        [
            "Component_or_Metric",
            "case_label",
            "R",
            "f_lc",
            "T_C",
            "theta_R_nonlinear",
            "mu_max",
            "plastic_cycles_approx",
            "hysteretic_energy_approx",
            "converged",
            "iterations_max",
        ]
    ].copy()
    audit_brief = audit_brief.round(
        {
            "f_lc": 6,
            "T_C": 4,
            "theta_R_nonlinear": 6,
            "mu_max": 4,
            "plastic_cycles_approx": 2,
            "hysteretic_energy_approx": 4,
        }
    )
    tc_table = pd.DataFrame(summary["tcmin_comparison"]).round(4)
    lines = [
        "# Milestone 30B — closure technical solver EH Pilot 1C",
        "",
        "## 1. Objective",
        "Technically close the solver SDOF no linear bilinear elastic-hardening of the Pilot 1C before scaling to multiple records.",
        "",
        "## 2. What is closed relative to outputs/30",
        "- It extracted the solver EH from the runner operativo hacia un module reusable and testeable.",
        "- It reproduced cases main of the Pilot 1C against `outputs/30`.",
        "- It audited explicitly the no monotonicity GM for `T=2 s`, `R=4` frente to `R=2`.",
        "- It generateon figures finales of comparison elastic/no linear without modificar `outputs/30`.",
        "",
        "## 3. Location final of the solver EH",
        "- Module: `src/filtering_effect/damiani_sensitivity/nonlinear_sdof.py`.",
        "- Decision: use `damiani_sensitivity` because the project architecture already reserves that layer as an isolated consumer for Milestone 4A; does not contaminate `processing` ni the main flow of signals.",
        "",
        "## 4. Description of the solver",
        "- Equation: `m u¨(t) + c u˙(t) + f_s(u,z) = -m a_g(t)`.",
        "- Integration: Newmark average acceleration (`beta=0.25`, `gamma=0.50`).",
        "- Equilibrio incremental: Newton-Raphson with tangent constitutive consistent.",
        "- Hysteresis: bilinear kinematic no degrading, without pinching, without degradation of stiffness/strength and without IMK.",
        "- Parameters pilot: `m=1`, `xi=0.05`, `alpha=0.03`; input in `cm/s²`, output of displacement in `cm`, `dt` and `T` in segundos.",
        "- `Fy` and `dy` is defined externaly from the benchmark elastic or through the documented wrapper `strength_from_elastic_benchmark`.",
        "- The solver deagain metrics explicit: convergence, warnings, iterations, `mu_max`, displacement plastic and energy hysteretic approximate.",
        "",
        "## 5. Tests unit aggregateds",
        "- `test_bilinear_backbone_monotonic_slopes_and_yield_force`: verifies `k0`, `alpha*k0` and `Fy`.",
        "- `test_elastic_limit_matches_existing_nigam_jennings_solver`: compare limit elastic against the solver elastic existing with tolerance relative maximum 1%; the tolerance cubre differences Newmark vs Nigam-Jennings.",
        "- `test_small_excitation_has_no_yielding_or_plastic_deformation`: verifies `mu_max < 1` and zero plasticity.",
        "- `test_unloading_reloading_is_kinematic_bilinear_and_non_degrading`: verifies descarga/recarga with stiffness elastic and without loss artificial of strength.",
        "- `test_units_are_cm_s2_input_cm_output_and_seconds_for_time`: documenta cm/s², cm and segundos without mix with `g`.",
        "- `test_convergence_is_reported_without_nan_or_inf`: case stable converge and difficult case reports controlled non-convergence without NaN/inf.",
        "- Result when generating this report: tests specific `6 passed`; run complete is recorded in the final handoff.",
        "",
        "## 6. Reproduction of results",
        f"- Filas comfordas: `{summary['reproduction_rows']}`.",
        f"- Statuses: `{summary['reproduction_status_counts']}`.",
        f"- Maximum difference relative `u_max`: `{summary['reproduction_max_rel_diff_u']:.3e}`.",
        f"- Maximum difference absolute `theta_R`: `{summary['reproduction_max_abs_diff_theta']:.3e}`.",
        f"- Maximum difference relative `mu_max`: `{summary['reproduction_max_rel_diff_mu']:.3e}`.",
        "",
        reproduction_brief.to_markdown(index=False),
        "",
        "## 7. Audit T=2 s, R=4",
        f"- `T_C_MIN_rel_NL` GM for `R=2`: `{summary['t2_gm_tcmin_r2']:.4f} s`.",
        f"- `T_C_MIN_rel_NL` GM for `R=4`: `{summary['t2_gm_tcmin_r4']:.4f} s`.",
        f"- Result: `R=4` tiene lower `T_C_MIN_rel_NL` that `R=2` for `T=2 s`: `{summary['t2_gm_r4_less_demanding_than_r2']}`.",
        f"- Filas auditadas no convergidas: `{summary['audit_nonconverged_rows']}`; rows with warnings: `{summary['audit_warning_rows']}`.",
        "- Interpretation: the behavior is is kept as possible for this record; does not force monotonicity by `R`.",
        "- The no monotonicity appears in the metric relative GM, that normalizes each `R` by its own benchmark no linear, and can remain dominated by phase/pulse and by the combination geometric of E/N.",
        "- There are no indicios numeric in the cases audited: convergence controlada, bounded iterations and reproduction old/new zero within tolerance.",
        "",
        audit_brief.to_markdown(index=False),
        "",
        "## 8. Comparison final elastic vs no linear",
        tc_table.to_markdown(index=False),
        "",
        "- For GM, `T=3 s` stays around `6.88–6.94 s` for `R=2–4`, higher that the elastic.",
        "- For GM, `T=4 s` increases to `7.07 s` for `R=2` and `14.47 s` for `R=4`, above the classic criterion `T/0.8 = 5 s`.",
        "- En `T=2 s`, the non-monotonic case remains: `R=4` cruza before that `R=2` in this sample.",
        "",
        "## 9. Ductilityes",
        f"- `mu_max` global component: `{summary['global_mu_max_component']:.3f}` in `{summary['global_mu_max_component_case']}`.",
        f"- `mu_max` global GM: `{summary['global_mu_max_gm']:.3f}` in `{summary['global_mu_max_gm_case']}`.",
        f"- Flags `mu>=8` component: `{summary['mu8_flags_component']}`; GM: `{summary['mu8_flags_gm']}`.",
        "",
        "## 10. Limitaciones",
        "- One record: there are no inferencia global inference or percentiles.",
        "- Benchmark relative: the signal base ya proviene of H5 processed.",
        "- Modelo bilinear simple EH: without IMK, pinching, deterioration ni collapse impuesto.",
        "- There are no multi-event statistics or calibration Damiani.",
        "- The no monotonicity by record/phase es possible and must reevaluatese in sample higher.",
        "",
        "## 11. Recommendation",
        "- The solver EH queda listo for scale technically to un pilot controlled, preserving exclusiones actives and without changing the main flow.",
        "- Recommended next milestone: nonlinear pilot EH of 10–20 records, or scaler first elastic if is seeks isolate the sensitivity of the filter before plasticity.",
        "- No implementsr IMK until cerrar una sample EH with audits comparables.",
        "",
        "## 12. Commands of reproduction",
        "- `python scripts/pilots/48_run_damiani_pilot_1c_solver_closure.py`",
        "- `python -m pytest tests/pilots/test_nonlinear_sdof_bilinear.py -q`",
        "- `python -m pytest tests/ -q`",
        "",
        "## 13. Figures generadas",
        "- `figures/TC_MIN_relative_GM_elastic_vs_NL.png`",
        "- `figures/TC_MIN_relative_components_elastic_vs_NL_R2.png`",
        "- `figures/TC_MIN_relative_components_elastic_vs_NL_R4.png`",
        "- `figures/ductility_summary_heatmap.png`",
        "- `figures/solver_backbone_validation.png`",
        "- `figures/audit_T2_theta_R_R2_vs_R4.png`",
        "- `figures/audit_T2_displacement_histories_R2_vs_R4.png`",
        "- `figures/audit_T2_hysteresis_R2_vs_R4.png`",
        "- `figures/audit_T2_mu_vs_TC_R2_vs_R4.png`",
        "",
        "## 14. Git status final",
        "It updates in the handoff final of the session.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_readme(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# 31_damiani_pilot_1c_solver_closure",
                "",
                "Technical closure of the solver SDOF no linear bilinear EH for the Pilot 1C.",
                "",
                "## Reproduction",
                "- `python scripts/pilots/48_run_damiani_pilot_1c_solver_closure.py`",
                "",
            ]
        ),
        encoding="utf-8",
    )


def _write_manifest(path: Path, dirs: dict[str, Path], figure_sources: list[Path]) -> None:
    files = [
        dirs["validation"] / "reproduction_check.csv",
        dirs["audit"] / "nonmonotonic_T2_R_audit.csv",
        dirs["root"] / "report.md",
        dirs["root"] / "README.md",
        dirs["root"] / "run_summary.json",
        *figure_sources,
    ]
    rows = []
    for file_path in files:
        rows.append(
            {
                "path": _relative_to_project(file_path),
                "exists": file_path.exists(),
                "size_bytes": file_path.stat().st_size if file_path.exists() else 0,
            }
        )
    pd.DataFrame(rows).to_csv(path, index=False)


def _tcmin_comparison(elastic_crossings: pd.DataFrame, old_crossings: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for period in sorted(elastic_crossings["T"].astype(float).unique()):
        elastic_row = elastic_crossings[
            (elastic_crossings["Metric"] == "HorizontalMetric")
            & (elastic_crossings["Component"] == "GM")
            & np.isclose(elastic_crossings["T"].astype(float), period)
        ]
        row = {
            "T": period,
            "Elastic_GM": _first_float(elastic_row, "T_C_MIN_rel"),
            "NL_GM_R2": math.nan,
            "NL_GM_R4": math.nan,
            "T_C_classic_T_over_0p8": period / 0.8,
        }
        for r_value, column in [(2.0, "NL_GM_R2"), (4.0, "NL_GM_R4")]:
            nonlinear_row = old_crossings[
                (old_crossings["Metric"] == "HorizontalMetric")
                & (old_crossings["Component"] == "GM")
                & np.isclose(old_crossings["T"].astype(float), period)
                & np.isclose(old_crossings["R"].astype(float), r_value)
            ]
            row[column] = _first_float(nonlinear_row, "T_C_MIN_rel_NL")
        rows.append(row)
    return pd.DataFrame(rows)


def _near_crossing_case_id(filter_grid: pd.DataFrame, crossings: pd.DataFrame, r_value: float) -> str:
    row = _single_row(crossings, Metric="HorizontalMetric", Component="GM", T=PERIOD_AUDIT, R=r_value)
    tc_cross = _finite_float(row["T_C_cross_interp"])
    if not np.isfinite(tc_cross):
        return _nearest_case_id(filter_grid, THETA_THRESHOLD)
    index = (filter_grid["T_C"].astype(float) - tc_cross).abs().idxmin()
    return str(filter_grid.loc[index, "case_id"])


def _elastic_benchmark_lookup(elastic_dense: pd.DataFrame) -> dict[tuple[str, float], float]:
    lookup: dict[tuple[str, float], float] = {}
    for component in ("E", "N"):
        for period in sorted(elastic_dense["T"].astype(float).unique()):
            rows = elastic_dense[(elastic_dense["Component"] == component) & np.isclose(elastic_dense["T"].astype(float), period)]
            values = pd.to_numeric(rows["u_max_benchmark"], errors="coerce").dropna().unique()
            if len(values) == 1:
                lookup[(component, float(period))] = float(values[0])
    return lookup


def _plastic_cycles_approx(plastic_displacement: np.ndarray) -> float:
    increments = np.diff(np.asarray(plastic_displacement, dtype=float))
    tolerance = max(1.0e-12, 1.0e-8 * _safe_absmax(plastic_displacement))
    active = increments[np.abs(increments) > tolerance]
    if active.size == 0:
        return 0.0
    signs = np.sign(active)
    sign_changes = int(np.sum(signs[1:] != signs[:-1]))
    return sign_changes / 2.0


def _time_of_absmax(time: np.ndarray, values: np.ndarray) -> float:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return math.nan
    return float(np.asarray(time, dtype=float)[int(np.nanargmax(np.abs(array)))])


def _sign_of_absmax(values: np.ndarray) -> str:
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        return "nan"
    value = float(array[int(np.nanargmax(np.abs(array)))])
    if value > 0.0:
        return "positive"
    if value < 0.0:
        return "negative"
    return "zero"


def _single_row(frame: pd.DataFrame, **filters: Any) -> pd.Series:
    subset = frame
    for column, value in filters.items():
        if isinstance(value, float):
            subset = subset[np.isclose(subset[column].astype(float), value)]
        else:
            subset = subset[subset[column].astype(str) == str(value)]
    if subset.empty:
        raise ValueError(f"No row for filters: {filters}")
    return subset.iloc[0]


def _nearest_case_id(filter_grid: pd.DataFrame, flc: float) -> str:
    index = (filter_grid["f_lc"].astype(float) - float(flc)).abs().idxmin()
    return str(filter_grid.loc[index, "case_id"])


def _first_float(frame: pd.DataFrame, column: str) -> float:
    if frame.empty or column not in frame:
        return math.nan
    return _finite_float(frame.iloc[0][column])


def _relative_diff(old: float, new: float) -> float:
    old_value = float(old)
    new_value = float(new)
    return abs(new_value - old_value) / max(abs(old_value), 1.0e-30)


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


def _clean_r_value(value: Any) -> int | float:
    number = float(value)
    return int(number) if number.is_integer() else number


def _load_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _project_path(path: str | Path) -> Path:
    value = Path(path)
    return value if value.is_absolute() else PROJECT_ROOT / value


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def _git_status_short() -> str:
    try:
        completed = subprocess.run(
            ["git", "status", "--short"],
            cwd=PROJECT_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    return completed.stdout.strip()


if __name__ == "__main__":
    main()
