"""Run Damiani pilot 1B with a dense low-cut degradation grid."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from efecto_filtrado.io.h5_reader import read_h5_signal
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.processing.filters import butterworth_highpass_gain
from efecto_filtrado.processing.intensities import compute_significant_durations, validate_time_series
from efecto_filtrado.processing.response_spectra import compute_response_history_single_period


OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "29_damiani_pilot_1b_dense_grid"
SELECTED_RECORD_JSON_DEFAULT = PROJECT_ROOT / "outputs" / "28_damiani_pilot_1_record" / "selection" / "selected_record.json"
PILOT28_RESPONSE_DEFAULT = PROJECT_ROOT / "outputs" / "28_damiani_pilot_1_record" / "response" / "elastic_sdof_response.csv"
PILOT28_REPORT_DEFAULT = PROJECT_ROOT / "outputs" / "28_damiani_pilot_1_record" / "report.md"

EXPECTED_RECORD_ID = "chRID000231"
EXPECTED_EVENT_ID = "20100227063515"
EXPECTED_STATION_ID = "ANGO01R"
COMPONENTS = ("E", "N")
GRAVITY_CM_S2 = 980.665
DEFAULT_ORIGINAL_PILOT_FLC = (0.05, 0.067, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70)
DEFAULT_PERIODS = (0.5, 1.0, 2.0, 3.0, 4.0)
THETA_THRESHOLD = 0.90
FIGURE_DPI = 180


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selected-record-json", type=Path, default=SELECTED_RECORD_JSON_DEFAULT)
    parser.add_argument("--pilot28-response", type=Path, default=PILOT28_RESPONSE_DEFAULT)
    parser.add_argument("--pilot28-report", type=Path, default=PILOT28_REPORT_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--dense-grid-size", type=int, default=50)
    parser.add_argument("--tc-base", type=float, default=50.0)
    parser.add_argument("--tc-min", type=float, default=1.43)
    parser.add_argument("--original-pilot-flc", type=float, nargs="+", default=list(DEFAULT_ORIGINAL_PILOT_FLC))
    parser.add_argument("--periods", type=float, nargs="+", default=list(DEFAULT_PERIODS))
    parser.add_argument("--damping", type=float, default=0.05)
    parser.add_argument("--filter-order", type=int, default=4)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    output_dir = _project_path(args.output_dir)
    selected_record_json = _project_path(args.selected_record_json)
    pilot28_response_path = _project_path(args.pilot28_response)
    pilot28_report_path = _project_path(args.pilot28_report)
    dirs = _make_output_dirs(output_dir)

    selected_payload = json.loads(selected_record_json.read_text(encoding="utf-8"))
    selected_record = selected_payload.get("selected_record", selected_payload)
    _validate_selected_record(selected_record)
    _ = pd.read_csv(pilot28_response_path, low_memory=False)
    _ = pilot28_report_path.read_text(encoding="utf-8")

    signals = _load_processed_horizontal_signals(selected_record)
    quality_metrics, integrated_signals = _compute_quality_metrics(selected_record, signals)

    filter_grid = _build_filter_grid(
        selected_record,
        dense_grid_size=int(args.dense_grid_size),
        tc_base=float(args.tc_base),
        tc_min=float(args.tc_min),
        original_pilot_flc=np.asarray(args.original_pilot_flc, dtype=float),
    )
    filter_grid.to_csv(dirs["filter_grid"] / "filter_grid.csv", index=False)

    filtering_parameters = _build_filtering_parameters(filter_grid, selected_record, int(args.filter_order))
    filtering_parameters.to_csv(dirs["filter_grid"] / "filtering_parameters.csv", index=False)

    degraded_signals = _build_degraded_signals(signals, filter_grid, int(args.filter_order))
    periods = np.asarray(args.periods, dtype=float)
    damping = float(args.damping)

    units_check = _build_units_check(selected_record, signals, quality_metrics, periods, damping)
    _write_sdof_units_check(dirs["validation"] / "sdof_units_check.md", selected_record, units_check)

    elastic_response = _compute_elastic_response(selected_record, degraded_signals, filter_grid, periods, damping)
    elastic_response.to_csv(dirs["response"] / "elastic_sdof_response_dense.csv", index=False)

    horizontal_gm = _compute_horizontal_gm(elastic_response)
    horizontal_gm.to_csv(dirs["response"] / "elastic_sdof_response_horizontal_gm.csv", index=False)

    crossings = _compute_theta_crossings(elastic_response, horizontal_gm, threshold=THETA_THRESHOLD)
    crossings.to_csv(dirs["response"] / "theta_crossings_0p9.csv", index=False)

    _plot_acc_vel_disp_clean(dirs["figures"] / "selected_record_acc_vel_disp_clean.png", selected_record, integrated_signals)
    _plot_fas_degradation_dense(
        dirs["figures"] / "selected_record_fas_degradation_dense.png",
        selected_record,
        degraded_signals,
        filter_grid,
    )
    _plot_theta_components(
        dirs["figures"] / "elastic_theta_vs_flc_dense_components.png",
        elastic_response,
        crossings,
        x_column="f_lc",
        x_label=r"$f_{\mathrm{lc}}$ adicional [Hz]",
        log_x=True,
        invert_x=False,
    )
    _plot_theta_components(
        dirs["figures"] / "elastic_theta_vs_TC_dense_components.png",
        elastic_response,
        crossings,
        x_column="T_C",
        x_label=r"$T_C = 1/f_{\mathrm{lc}}$ [s]",
        log_x=True,
        invert_x=True,
    )
    _plot_theta_horizontal_gm(
        dirs["figures"] / "elastic_theta_vs_TC_horizontal_GM.png",
        horizontal_gm,
        crossings,
    )
    _plot_tcmin_relative(
        dirs["figures"] / "TC_MIN_relative_vs_T.png",
        crossings,
    )

    _write_report(
        output_dir / "report.md",
        selected_record,
        quality_metrics,
        filter_grid,
        filtering_parameters,
        units_check,
        elastic_response,
        horizontal_gm,
        crossings,
    )
    _write_readme(output_dir / "README.md", output_dir)
    _write_manifest(output_dir, selected_record, filter_grid, crossings)

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=1,
        input_paths=[
            selected_record_json,
            pilot28_response_path,
            pilot28_report_path,
            Path(str(selected_record["h5_path"])),
        ],
    )
    print(f"Done. Damiani pilot 1B outputs written to: {output_dir}")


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


def _validate_selected_record(selected_record: dict[str, Any]) -> None:
    record_id = str(selected_record.get("RecordID", ""))
    event_id = str(selected_record.get("EventID", ""))
    station_id = str(selected_record.get("StationID", ""))
    if record_id != EXPECTED_RECORD_ID or event_id != EXPECTED_EVENT_ID or station_id != EXPECTED_STATION_ID:
        raise SystemExit(
            "Pilot 1B must reuse chRID000231 / 20100227063515 / ANGO01R; "
            f"got {record_id} / {event_id} / {station_id}."
        )
    flc_h = _finite_float(selected_record.get("f_lc_H"))
    tc_h = _finite_float(selected_record.get("T_C_H"))
    if not np.isclose(flc_h, 0.02, rtol=0.0, atol=1.0e-12) or not np.isclose(tc_h, 50.0, rtol=0.0, atol=1.0e-9):
        raise SystemExit(f"Pilot 1B expects f_lc_H=0.02 Hz and T_C_H=50 s; got {flc_h:g} Hz and {tc_h:g} s.")


def _load_processed_horizontal_signals(selected_record: dict[str, Any]) -> dict[str, dict[str, Any]]:
    h5_path = Path(str(selected_record["h5_path"]))
    dt_seconds = _finite_float(selected_record.get("dt_h5"))
    if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
        sampling_rate = _finite_float(selected_record.get("sampling_rate_hz"))
        if not np.isfinite(sampling_rate) or sampling_rate <= 0.0:
            raise ValueError("Selected record has no finite dt or sampling rate.")
        dt_seconds = 1.0 / sampling_rate

    signals: dict[str, dict[str, Any]] = {}
    for component in COMPONENTS:
        _, acc_values = read_h5_signal(h5_path, "Processed_data", f"{component}_acc")
        acc_array = np.asarray(acc_values, dtype=float)
        time_seconds = np.arange(acc_array.size, dtype=float) * dt_seconds
        signals[component] = {
            "component": component,
            "time": time_seconds,
            "acc": acc_array,
            "dt": dt_seconds,
            "n_samples": int(acc_array.size),
        }
    return signals


def _compute_quality_metrics(
    selected_record: dict[str, Any],
    signals: dict[str, dict[str, Any]],
) -> tuple[pd.DataFrame, dict[str, dict[str, np.ndarray]]]:
    rows: list[dict[str, Any]] = []
    integrated_signals: dict[str, dict[str, np.ndarray]] = {}
    for component, signal in signals.items():
        time_values = np.asarray(signal["time"], dtype=float)
        acc_values = np.asarray(signal["acc"], dtype=float)
        dt_seconds = float(signal["dt"])
        velocity_values = _cumulative_trapezoid(acc_values, dt_seconds)
        displacement_values = _cumulative_trapezoid(velocity_values, dt_seconds)
        pga_cm_s2 = _safe_absmax(acc_values)
        pgv_cm_s = _safe_absmax(velocity_values)
        pgd_cm = _safe_absmax(displacement_values)
        displacement_final = float(displacement_values[-1]) if displacement_values.size else math.nan
        drift_ratio = abs(displacement_final) / pgd_cm if pgd_cm > 0.0 else math.nan
        selected_pga_g = _finite_float(selected_record.get(f"PGA_g_{component}"))
        rows.append(
            {
                "RecordID": selected_record["RecordID"],
                "Component": component,
                "n_samples": int(acc_values.size),
                "dt_s": dt_seconds,
                "duration_s": float(time_values[-1] - time_values[0]) if time_values.size > 1 else math.nan,
                "pga_cm_s2": pga_cm_s2,
                "pga_g_from_signal": pga_cm_s2 / GRAVITY_CM_S2 if np.isfinite(pga_cm_s2) else math.nan,
                "pga_g_metadata": selected_pga_g,
                "pga_relative_diff": _relative_difference(
                    pga_cm_s2 / GRAVITY_CM_S2 if np.isfinite(pga_cm_s2) else math.nan,
                    selected_pga_g,
                ),
                "pgv_cm_s": pgv_cm_s,
                "pgd_cm": pgd_cm,
                "displacement_residual_final_cm": displacement_final,
                "r_d": drift_ratio,
                "d5_95_s": _safe_significant_duration(time_values, acc_values),
                "nonfinite_count": int(np.sum(~np.isfinite(acc_values))),
            }
        )
        integrated_signals[component] = {
            "time": time_values,
            "acc": acc_values,
            "vel": velocity_values,
            "dis": displacement_values,
        }
    return pd.DataFrame(rows), integrated_signals


def _build_filter_grid(
    selected_record: dict[str, Any],
    *,
    dense_grid_size: int,
    tc_base: float,
    tc_min: float,
    original_pilot_flc: np.ndarray,
) -> pd.DataFrame:
    if dense_grid_size < 2:
        raise ValueError("dense_grid_size must be >= 2.")
    if tc_base <= tc_min or tc_min <= 0.0:
        raise ValueError("Expected tc_base > tc_min > 0.")

    dense_tc_values = np.linspace(float(tc_base), float(tc_min), int(dense_grid_size))
    rows_by_key: dict[float, dict[str, Any]] = {}
    for tc_value in dense_tc_values:
        _merge_grid_row(rows_by_key, 1.0 / float(tc_value), True, False)
    for flc_value in original_pilot_flc:
        if np.isfinite(flc_value) and float(flc_value) > 0.0:
            _merge_grid_row(rows_by_key, float(flc_value), False, True)

    grid = pd.DataFrame(rows_by_key.values())
    grid = grid.sort_values("T_C", ascending=False).reset_index(drop=True)
    base_flc = _finite_float(selected_record["f_lc_H"])
    case_ids: list[str] = []
    for index, row in grid.iterrows():
        prefix = f"case_{index + 1:03d}"
        if np.isclose(float(row["f_lc"]), base_flc, rtol=0.0, atol=1.0e-12):
            case_ids.append(f"{prefix}_benchmark")
        else:
            case_ids.append(f"{prefix}_flc_{_slug_float(float(row['f_lc']))}_Hz")
    grid.insert(0, "case_id", case_ids)
    return grid[["case_id", "f_lc", "T_C", "is_original_pilot_point", "is_dense_grid_point"]]


def _merge_grid_row(rows_by_key: dict[float, dict[str, Any]], flc: float, is_dense: bool, is_original: bool) -> None:
    key = round(float(flc), 12)
    tc_value = 1.0 / float(flc)
    if key not in rows_by_key:
        rows_by_key[key] = {
            "f_lc": float(flc),
            "T_C": tc_value,
            "is_original_pilot_point": bool(is_original),
            "is_dense_grid_point": bool(is_dense),
        }
        return
    rows_by_key[key]["is_original_pilot_point"] = bool(rows_by_key[key]["is_original_pilot_point"] or is_original)
    rows_by_key[key]["is_dense_grid_point"] = bool(rows_by_key[key]["is_dense_grid_point"] or is_dense)


def _build_filtering_parameters(filter_grid: pd.DataFrame, selected_record: dict[str, Any], filter_order: int) -> pd.DataFrame:
    f_hc = _finite_float(selected_record.get("f_hc_H"))
    base_flc = _finite_float(selected_record["f_lc_H"])
    rows: list[dict[str, Any]] = []
    for _, row in filter_grid.iterrows():
        flc = float(row["f_lc"])
        is_benchmark = np.isclose(flc, base_flc, rtol=0.0, atol=1.0e-12)
        rows.append(
            {
                "case_id": row["case_id"],
                "f_lc": flc,
                "T_C": float(row["T_C"]),
                "f_hc": f_hc,
                "filter_order": int(filter_order),
                "filter_family": "Butterworth high-pass acausal",
                "implementation": (
                    "H5 Processed_data acceleration benchmark without additional filtering"
                    if is_benchmark
                    else "frequency_domain_rfft_gain_zero_phase_practical_pilot"
                ),
                "additional_lowpass_applied": False,
                "notes": (
                    "Benchmark relative to processed H5; removed long-period content is not reconstructed."
                    if is_benchmark
                    else "Additional order-4 high-pass applied equally to E and N; no baseline re-estimation and no additional low-pass."
                ),
            }
        )
    return pd.DataFrame(rows)


def _build_degraded_signals(
    signals: dict[str, dict[str, Any]],
    filter_grid: pd.DataFrame,
    filter_order: int,
) -> dict[str, dict[str, dict[str, Any]]]:
    degraded: dict[str, dict[str, dict[str, Any]]] = {}
    base_flc = float(filter_grid["f_lc"].min())
    for component, signal in signals.items():
        component_cases: dict[str, dict[str, Any]] = {}
        acc_values = np.asarray(signal["acc"], dtype=float)
        time_values = np.asarray(signal["time"], dtype=float)
        dt_seconds = float(signal["dt"])
        for _, grid_row in filter_grid.iterrows():
            flc = float(grid_row["f_lc"])
            if np.isclose(flc, base_flc, rtol=0.0, atol=1.0e-12):
                filtered_acc = acc_values.copy()
            else:
                filtered_acc = _apply_acausal_highpass_frequency_domain(acc_values, dt_seconds, flc, filter_order)
            component_cases[str(grid_row["case_id"])] = {
                "time": time_values,
                "acc": filtered_acc,
                "dt": dt_seconds,
                "f_lc": flc,
                "T_C": float(grid_row["T_C"]),
                "is_original_pilot_point": bool(grid_row["is_original_pilot_point"]),
                "is_dense_grid_point": bool(grid_row["is_dense_grid_point"]),
            }
        degraded[component] = component_cases
    return degraded


def _apply_acausal_highpass_frequency_domain(
    signal_values: np.ndarray,
    dt_seconds: float,
    flc_hz: float,
    filter_order: int,
) -> np.ndarray:
    signal_array = np.asarray(signal_values, dtype=float)
    freq = np.fft.rfftfreq(signal_array.size, d=float(dt_seconds))
    spectrum = np.fft.rfft(signal_array)
    gain = butterworth_highpass_gain(freq, float(flc_hz), int(filter_order))
    return np.fft.irfft(spectrum * gain, n=signal_array.size).real


def _build_units_check(
    selected_record: dict[str, Any],
    signals: dict[str, dict[str, Any]],
    quality_metrics: pd.DataFrame,
    periods: np.ndarray,
    damping: float,
) -> dict[str, Any]:
    component_rows: list[dict[str, Any]] = []
    for component, signal in signals.items():
        validation = validate_time_series(signal["time"], signal["acc"], name=f"{component}_acc")
        metric_row = quality_metrics[quality_metrics["Component"] == component].iloc[0].to_dict()
        inferred_units = "cm/s^2" if _finite_float(metric_row["pga_relative_diff"]) <= 0.01 else "unverified"
        component_rows.append(
            {
                "Component": component,
                "n_samples": int(validation.n_samples),
                "dt_s": float(validation.dt),
                "max_dt_error_s": float(validation.max_dt_error),
                "pga_signal_cm_s2": float(metric_row["pga_cm_s2"]),
                "pga_signal_g": float(metric_row["pga_g_from_signal"]),
                "pga_metadata_g": float(metric_row["pga_g_metadata"]),
                "pga_relative_diff": float(metric_row["pga_relative_diff"]),
                "inferred_acc_units": inferred_units,
            }
        )

    sanity_time = np.arange(0.0, 10.0, 0.01)
    sanity_acc = np.zeros_like(sanity_time)
    sanity_history = compute_response_history_single_period(
        sanity_time,
        sanity_acc,
        float(periods[0]),
        damping=float(damping),
        algorithm="nigam_jennings",
    )
    return {
        "response_function": "efecto_filtrado.processing.response_spectra.compute_response_history_single_period",
        "algorithm": sanity_history.algorithm,
        "history_units": sanity_history.units,
        "damping_fraction": float(damping),
        "periods_s": [float(value) for value in periods],
        "component_checks": component_rows,
        "zero_acceleration_sanity_umax": float(sanity_history.max_relative_displacement),
        "zero_acceleration_sanity_pass": bool(np.isclose(sanity_history.max_relative_displacement, 0.0, atol=1.0e-14)),
        "input_conversion_applied": "none",
        "gravity_cm_s2": GRAVITY_CM_S2,
        "selected_record_dt_h5": _finite_float(selected_record.get("dt_h5")),
        "selected_record_sampling_rate_hz": _finite_float(selected_record.get("sampling_rate_hz")),
    }


def _write_sdof_units_check(path: Path, selected_record: dict[str, Any], units_check: dict[str, Any]) -> None:
    component_table = pd.DataFrame(units_check["component_checks"])
    lines = [
        "# Verificación de unidades y solver SDOF elástico",
        "",
        f"- Registro: `{selected_record['RecordID']}`.",
        f"- Función usada: `{units_check['response_function']}`.",
        f"- Algoritmo declarado por el objeto de respuesta: `{units_check['algorithm']}`.",
        "- Ecuación resuelta por el módulo del proyecto: desplazamiento relativo SDOF con aceleración de suelo como entrada.",
        "- Entrada al solver: aceleración H5 procesada en `cm/s²` según comparación PGA señal vs metadata.",
        "- Conversión `g → cm/s²`: no se aplica a la señal; `980.665 cm/s²` se usa solo para verificar PGA contra metadata en `g`.",
        "- Salida usada: `max_relative_displacement`, por consistencia dimensional queda en `cm` si la entrada está en `cm/s²`.",
        f"- Amortiguamiento: `{units_check['damping_fraction']:.3f}` fracción (`5%`).",
        f"- Períodos SDOF: `{', '.join(f'{value:g}' for value in units_check['periods_s'])} s`.",
        f"- `dt_h5`: `{_fmt(units_check['selected_record_dt_h5'])} s`; sampling rate metadata: `{_fmt(units_check['selected_record_sampling_rate_hz'])} Hz`.",
        "- No se usa pseudoaceleración para `u_max`; `theta_R` se calcula con desplazamiento máximo relativo.",
        "",
        "## Chequeo por componente",
        component_table.to_markdown(index=False),
        "",
        "## Sanity check",
        f"- Entrada nula: `u_max = {units_check['zero_acceleration_sanity_umax']:.3e}`.",
        f"- Resultado: `{'PASS' if units_check['zero_acceleration_sanity_pass'] else 'WARNING'}`.",
        "",
        "## Advertencias",
        "- La verificación de unidades se basa en consistencia PGA señal/metadata; no inspecciona documentación externa del H5.",
        "- La comparación es relativa al registro H5 procesado disponible; no reconstruye contenido ya eliminado por el procesamiento original.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compute_elastic_response(
    selected_record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    filter_grid: pd.DataFrame,
    periods: np.ndarray,
    damping: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    benchmark_case_id = str(filter_grid.sort_values("f_lc").iloc[0]["case_id"])
    benchmark_umax: dict[tuple[str, float], float] = {}
    for component in COMPONENTS:
        benchmark_signal = degraded_signals[component][benchmark_case_id]
        for period in periods:
            history = compute_response_history_single_period(
                benchmark_signal["time"],
                benchmark_signal["acc"],
                float(period),
                damping=float(damping),
                algorithm="nigam_jennings",
            )
            benchmark_umax[(component, float(period))] = float(history.max_relative_displacement)

    grid_lookup = filter_grid.set_index("case_id").to_dict(orient="index")
    for component in COMPONENTS:
        for case_id, signal in degraded_signals[component].items():
            grid_row = grid_lookup[case_id]
            for period in periods:
                history = compute_response_history_single_period(
                    signal["time"],
                    signal["acc"],
                    float(period),
                    damping=float(damping),
                    algorithm="nigam_jennings",
                )
                umax = float(history.max_relative_displacement)
                benchmark = benchmark_umax[(component, float(period))]
                rows.append(
                    {
                        "RecordID": selected_record["RecordID"],
                        "Component": component,
                        "T": float(period),
                        "damping": float(damping),
                        "f_lc": float(grid_row["f_lc"]),
                        "T_C": float(grid_row["T_C"]),
                        "u_max": umax,
                        "u_max_benchmark": benchmark,
                        "theta_R": umax / benchmark if benchmark > 0.0 else math.nan,
                        "is_original_pilot_point": bool(grid_row["is_original_pilot_point"]),
                        "is_dense_grid_point": bool(grid_row["is_dense_grid_point"]),
                        "case_id": case_id,
                    }
                )
    column_order = [
        "RecordID",
        "Component",
        "T",
        "damping",
        "f_lc",
        "T_C",
        "u_max",
        "u_max_benchmark",
        "theta_R",
        "is_original_pilot_point",
        "is_dense_grid_point",
        "case_id",
    ]
    return pd.DataFrame(rows)[column_order].sort_values(["Component", "T", "f_lc"]).reset_index(drop=True)


def _compute_horizontal_gm(elastic_response: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    grouped = elastic_response.groupby(["RecordID", "T", "damping", "f_lc", "T_C"], sort=True)
    for (record_id, period, damping, flc, tc), group in grouped:
        values = group.set_index("Component")
        if not {"E", "N"}.issubset(values.index):
            continue
        umax_e = float(values.loc["E", "u_max"])
        umax_n = float(values.loc["N", "u_max"])
        bench_e = float(values.loc["E", "u_max_benchmark"])
        bench_n = float(values.loc["N", "u_max_benchmark"])
        umax_gm = math.sqrt(umax_e * umax_n) if umax_e >= 0.0 and umax_n >= 0.0 else math.nan
        bench_gm = math.sqrt(bench_e * bench_n) if bench_e > 0.0 and bench_n > 0.0 else math.nan
        rows.append(
            {
                "RecordID": record_id,
                "HorizontalMetric": "GM",
                "T": float(period),
                "damping": float(damping),
                "f_lc": float(flc),
                "T_C": float(tc),
                "u_max_E": umax_e,
                "u_max_N": umax_n,
                "u_max_GM": umax_gm,
                "u_max_GM_benchmark": bench_gm,
                "theta_R_GM": umax_gm / bench_gm if bench_gm > 0.0 else math.nan,
            }
        )
    column_order = [
        "RecordID",
        "HorizontalMetric",
        "T",
        "damping",
        "f_lc",
        "T_C",
        "u_max_E",
        "u_max_N",
        "u_max_GM",
        "u_max_GM_benchmark",
        "theta_R_GM",
    ]
    return pd.DataFrame(rows)[column_order].sort_values(["T", "f_lc"]).reset_index(drop=True)


def _compute_theta_crossings(
    elastic_response: pd.DataFrame,
    horizontal_gm: pd.DataFrame,
    *,
    threshold: float,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for (record_id, component, period, damping), group in elastic_response.groupby(
        ["RecordID", "Component", "T", "damping"],
        sort=True,
    ):
        rows.append(
            _crossing_row(
                record_id=record_id,
                metric="Component",
                component=component,
                period=float(period),
                damping=float(damping),
                group=group.rename(columns={"theta_R": "theta"}),
                theta_column="theta",
                threshold=threshold,
            )
        )
    for (record_id, horizontal_metric, period, damping), group in horizontal_gm.groupby(
        ["RecordID", "HorizontalMetric", "T", "damping"],
        sort=True,
    ):
        rows.append(
            _crossing_row(
                record_id=record_id,
                metric="HorizontalMetric",
                component=horizontal_metric,
                period=float(period),
                damping=float(damping),
                group=group.rename(columns={"theta_R_GM": "theta"}),
                theta_column="theta",
                threshold=threshold,
            )
        )
    column_order = [
        "RecordID",
        "Metric",
        "Component",
        "T",
        "damping",
        "status",
        "min_theta_R",
        "first_f_lc_below_0_9",
        "first_T_C_below_0_9",
        "f_lc_lower_bracket",
        "f_lc_upper_bracket",
        "T_C_lower_bracket",
        "T_C_upper_bracket",
        "f_lc_cross_interp",
        "T_C_cross_interp",
        "T_C_MIN_rel",
        "interpolation_domain",
    ]
    return pd.DataFrame(rows)[column_order].sort_values(["Metric", "Component", "T"]).reset_index(drop=True)


def _crossing_row(
    *,
    record_id: str,
    metric: str,
    component: str,
    period: float,
    damping: float,
    group: pd.DataFrame,
    theta_column: str,
    threshold: float,
) -> dict[str, Any]:
    ordered = group.sort_values("f_lc").reset_index(drop=True)
    theta = pd.to_numeric(ordered[theta_column], errors="coerce").to_numpy(dtype=float)
    finite = np.isfinite(theta)
    min_theta = float(np.nanmin(theta)) if np.any(finite) else math.nan
    below_mask = finite & (theta < float(threshold))

    row: dict[str, Any] = {
        "RecordID": record_id,
        "Metric": metric,
        "Component": component,
        "T": float(period),
        "damping": float(damping),
        "status": "NEVER_BELOW_0.9",
        "min_theta_R": min_theta,
        "first_f_lc_below_0_9": math.nan,
        "first_T_C_below_0_9": math.nan,
        "f_lc_lower_bracket": math.nan,
        "f_lc_upper_bracket": math.nan,
        "T_C_lower_bracket": math.nan,
        "T_C_upper_bracket": math.nan,
        "f_lc_cross_interp": math.nan,
        "T_C_cross_interp": math.nan,
        "T_C_MIN_rel": math.nan,
        "interpolation_domain": "log(T_C)",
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
        row["T_C_MIN_rel"] = tc_cross
    return row


def _plot_acc_vel_disp_clean(
    path: Path,
    selected_record: dict[str, Any],
    integrated_signals: dict[str, dict[str, np.ndarray]],
) -> None:
    figure, axes = plt.subplots(3, 2, figsize=(12.5, 8.5), sharex="col")
    colors = {"acc": "#222222", "vel": "#1f77b4", "dis": "#d62728"}
    for column_index, component in enumerate(COMPONENTS):
        signal = integrated_signals[component]
        time_values = signal["time"]
        acc_values = signal["acc"]
        velocity_values = signal["vel"]
        displacement_values = signal["dis"]
        pga_g = _safe_absmax(acc_values) / GRAVITY_CM_S2
        pgv_cm_s = _safe_absmax(velocity_values)
        pgd_cm = _safe_absmax(displacement_values)
        drift_ratio = abs(float(displacement_values[-1])) / pgd_cm if pgd_cm > 0.0 else math.nan
        axes[0, column_index].plot(time_values, acc_values, linewidth=0.55, color=colors["acc"])
        axes[1, column_index].plot(time_values, velocity_values, linewidth=0.65, color=colors["vel"])
        axes[2, column_index].plot(time_values, displacement_values, linewidth=0.65, color=colors["dis"])
        axes[0, column_index].set_title(f"Componente {component}")
        axes[0, column_index].text(
            0.01,
            0.97,
            f"PGA={pga_g:.3f} g\nPGV={pgv_cm_s:.2f} cm/s\nr_d={drift_ratio:.4f}",
            transform=axes[0, column_index].transAxes,
            va="top",
            ha="left",
            fontsize=8.5,
            bbox={"facecolor": "white", "edgecolor": "0.75", "alpha": 0.90},
        )
    axes[0, 0].set_ylabel(r"$a(t)$ [cm/s²]")
    axes[1, 0].set_ylabel(r"$v(t)$ [cm/s]")
    axes[2, 0].set_ylabel(r"$d(t)$ [cm]")
    for axis in axes[-1, :]:
        axis.set_xlabel(r"$t$ [s]")
    for axis in axes.ravel():
        axis.grid(True, linewidth=0.35, alpha=0.35)
    figure.suptitle(f"{selected_record['RecordID']} — aceleración, velocidad y desplazamiento integrados")
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _plot_fas_degradation_dense(
    path: Path,
    selected_record: dict[str, Any],
    degraded_signals: dict[str, dict[str, dict[str, Any]]],
    filter_grid: pd.DataFrame,
) -> None:
    representative_cases = _representative_fas_cases(filter_grid)
    figure, axes = plt.subplots(1, 2, figsize=(12.8, 4.9), sharey=True)
    color_map = plt.get_cmap("viridis")
    for axis_index, component in enumerate(COMPONENTS):
        axis = axes[axis_index]
        for case_index, case_id in enumerate(representative_cases):
            signal = degraded_signals[component][case_id]
            freq, fas = compute_fas(signal["time"], signal["acc"])
            positive = (freq > 0.0) & np.isfinite(fas) & (fas > 0.0)
            if "benchmark" in case_id:
                axis.loglog(freq[positive], fas[positive], color="black", linewidth=1.25, label=r"benchmark $f_{\mathrm{lc}}=0.02$ Hz")
            else:
                axis.loglog(
                    freq[positive],
                    fas[positive],
                    color=color_map(case_index / max(len(representative_cases) - 1, 1)),
                    linewidth=0.85,
                    alpha=0.90,
                    label=rf"$f_{{\mathrm{{lc}}}}={signal['f_lc']:.3g}$ Hz",
                )
        for reference_flc in [0.02, 0.05, 0.10, 0.20, 0.50, 0.70]:
            axis.axvline(reference_flc, color="0.35", linestyle="--", linewidth=0.65, alpha=0.70)
            axis.text(reference_flc, 0.03, f"{reference_flc:g}", transform=axis.get_xaxis_transform(), rotation=90, fontsize=7)
        axis.set_title(f"Componente {component}")
        axis.set_xlabel(r"$f$ [Hz]")
        axis.set_xlim(0.01, 2.0)
        axis.grid(True, which="both", linewidth=0.3, alpha=0.35)
    axes[0].set_ylabel(r"FAS $|A(f)|$")
    axes[1].legend(fontsize=7.0, ncol=1, loc="best")
    figure.suptitle(f"{selected_record['RecordID']} — FAS benchmark y subconjunto de degradación densa")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _representative_fas_cases(filter_grid: pd.DataFrame) -> list[str]:
    targets = [0.02, 0.05, 0.067, 0.10, 0.20, 0.30, 0.50, 1.0 / 1.43, 0.70]
    selected: list[str] = []
    for target in targets:
        index = (filter_grid["f_lc"] - target).abs().idxmin()
        case_id = str(filter_grid.loc[index, "case_id"])
        if case_id not in selected:
            selected.append(case_id)
    return selected


def _plot_theta_components(
    path: Path,
    elastic_response: pd.DataFrame,
    crossings: pd.DataFrame,
    *,
    x_column: str,
    x_label: str,
    log_x: bool,
    invert_x: bool,
) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 4.9), sharey=True)
    periods = sorted(elastic_response["T"].unique())
    color_map = plt.get_cmap("plasma")
    for axis_index, component in enumerate(COMPONENTS):
        axis = axes[axis_index]
        component_data = elastic_response[elastic_response["Component"] == component]
        for period_index, period in enumerate(periods):
            period_data = component_data[component_data["T"] == period].sort_values("f_lc")
            axis.plot(
                period_data[x_column],
                period_data["theta_R"],
                marker="o",
                linewidth=1.0,
                markersize=2.7,
                color=color_map(period_index / max(len(periods) - 1, 1)),
                label=f"T={period:g}s",
            )
            crossing = crossings[
                (crossings["Metric"] == "Component")
                & (crossings["Component"] == component)
                & np.isclose(crossings["T"], period)
                & crossings[f"{x_column}_cross_interp"].notna()
            ]
            if not crossing.empty:
                axis.scatter(
                    crossing.iloc[0][f"{x_column}_cross_interp"],
                    THETA_THRESHOLD,
                    marker="x",
                    s=52,
                    color="black",
                    zorder=5,
                )
        axis.axhline(THETA_THRESHOLD, color="#7f0000", linestyle="--", linewidth=0.9, label=r"$\theta_R=0.9$")
        if log_x:
            axis.set_xscale("log")
        if invert_x:
            axis.invert_xaxis()
        axis.set_xlabel(x_label)
        axis.set_title(f"Componente {component}")
        axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
    axes[0].set_ylabel(r"$\theta_R$")
    axes[1].legend(fontsize=7.3, loc="best")
    figure.suptitle("Respuesta elástica SDOF — grilla densa por componente")
    figure.tight_layout(rect=(0, 0, 1, 0.95))
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _plot_theta_horizontal_gm(path: Path, horizontal_gm: pd.DataFrame, crossings: pd.DataFrame) -> None:
    figure, axis = plt.subplots(1, 1, figsize=(8.0, 5.0))
    periods = sorted(horizontal_gm["T"].unique())
    color_map = plt.get_cmap("plasma")
    for period_index, period in enumerate(periods):
        period_data = horizontal_gm[horizontal_gm["T"] == period].sort_values("f_lc")
        axis.plot(
            period_data["T_C"],
            period_data["theta_R_GM"],
            marker="o",
            linewidth=1.05,
            markersize=2.8,
            color=color_map(period_index / max(len(periods) - 1, 1)),
            label=f"T={period:g}s",
        )
        crossing = crossings[
            (crossings["Metric"] == "HorizontalMetric")
            & (crossings["Component"] == "GM")
            & np.isclose(crossings["T"], period)
            & crossings["T_C_cross_interp"].notna()
        ]
        if not crossing.empty:
            axis.scatter(crossing.iloc[0]["T_C_cross_interp"], THETA_THRESHOLD, marker="x", s=55, color="black", zorder=5)
    axis.axhline(THETA_THRESHOLD, color="#7f0000", linestyle="--", linewidth=0.9, label=r"$\theta_R=0.9$")
    axis.set_xscale("log")
    axis.invert_xaxis()
    axis.set_xlabel(r"$T_C = 1/f_{\mathrm{lc}}$ [s]")
    axis.set_ylabel(r"$\theta_{R,\mathrm{GM}}$")
    axis.set_title("Métrica horizontal GM — degradación relativa")
    axis.grid(True, which="both", linewidth=0.35, alpha=0.35)
    axis.legend(fontsize=7.5, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _plot_tcmin_relative(path: Path, crossings: pd.DataFrame) -> None:
    figure, axis = plt.subplots(1, 1, figsize=(8.0, 5.0))
    plot_specs = [
        ("Component", "E", "E", "#1f77b4"),
        ("Component", "N", "N", "#d62728"),
        ("HorizontalMetric", "GM", "GM", "#2ca02c"),
    ]
    for metric, component, label, color in plot_specs:
        data = crossings[
            (crossings["Metric"] == metric)
            & (crossings["Component"] == component)
            & (crossings["status"] == "CROSSES_0.9")
        ].sort_values("T")
        if not data.empty:
            axis.plot(data["T"], data["T_C_MIN_rel"], marker="o", linewidth=1.2, color=color, label=label)
    periods = np.asarray(sorted(crossings["T"].unique()), dtype=float)
    axis.plot(periods, periods / 0.8, linestyle="--", linewidth=1.0, color="black", label=r"$T_C = T/0.8$")
    axis.set_xlabel(r"$T$ [s]")
    axis.set_ylabel(r"$T_{C,\min}^{\mathrm{rel}}$ [s]")
    axis.set_title("Cruce relativo theta_R=0.9 vs criterio clásico")
    axis.grid(True, linewidth=0.35, alpha=0.35)
    axis.legend(fontsize=8.0, loc="best")
    figure.tight_layout()
    figure.savefig(path, dpi=FIGURE_DPI)
    plt.close(figure)


def _write_report(
    path: Path,
    selected_record: dict[str, Any],
    quality_metrics: pd.DataFrame,
    filter_grid: pd.DataFrame,
    filtering_parameters: pd.DataFrame,
    units_check: dict[str, Any],
    elastic_response: pd.DataFrame,
    horizontal_gm: pd.DataFrame,
    crossings: pd.DataFrame,
) -> None:
    quality_table = quality_metrics[
        ["Component", "pga_g_from_signal", "pga_g_metadata", "pgv_cm_s", "pgd_cm", "r_d", "pga_relative_diff"]
    ].copy()
    crossings_table = _crossings_summary_table(crossings)
    tcmin_table = _tcmin_summary_table(crossings)
    component_theta_table = _theta_min_summary_table(elastic_response)
    gm_theta_table = _theta_gm_min_summary_table(horizontal_gm)
    grid_count = int(len(filter_grid))
    tc_min = float(filter_grid["T_C"].min())
    tc_max = float(filter_grid["T_C"].max())
    flc_min = float(filter_grid["f_lc"].min())
    flc_max = float(filter_grid["f_lc"].max())
    critical = _critical_interpretation(crossings)
    lines = [
        "# Piloto 1B Damiani — grilla densa y cruces theta_R=0.9",
        "",
        "## 1. Objetivo",
        "Refinar el piloto Damiani de un registro con una grilla densa de degradación en `T_C`, cruces `theta_R=0.9` por interpolación y métrica horizontal combinada, sin escalar a 100 registros ni implementar respuesta no lineal.",
        "",
        "## 2. Relación con `outputs/28`",
        "Este output reutiliza el registro seleccionado en `outputs/28_damiani_pilot_1_record/` y recalcula la sensibilidad elástica con mayor resolución. No se vuelve a seleccionar registro y no se sobrescribe `outputs/28`.",
        "",
        "## 3. Registro usado",
        f"- RecordID: `{selected_record['RecordID']}`",
        f"- EventID: `{selected_record['EventID']}`",
        f"- StationID: `{selected_record['StationID']}`",
        f"- Mw: `{_fmt(selected_record['Mw'])}`",
        f"- TectonicType: `{selected_record['TectonicType']}`",
        f"- f_lc_E/f_lc_N/f_lc_H Hz: `{_fmt(selected_record['f_lc_E_h5'])}` / `{_fmt(selected_record['f_lc_N_h5'])}` / `{_fmt(selected_record['f_lc_H'])}`",
        f"- T_C_H s: `{_fmt(selected_record['T_C_H'])}`",
        "",
        "## 4. Advertencia de benchmark relativo",
        "La comparación es relativa al registro H5 procesado disponible; no reconstruye contenido ya eliminado por el procesamiento original. El benchmark práctico no se interpreta como señal absoluta sin sesgo.",
        "",
        "## 5. Grilla densa usada",
        f"- Puntos finales: `{grid_count}`.",
        f"- Rango `T_C`: `{tc_min:.6g}` a `{tc_max:.6g}` s.",
        f"- Rango `f_lc`: `{flc_min:.6g}` a `{flc_max:.6g}` Hz.",
        "- La grilla base tiene 50 valores lineales en `T_C` entre `50.0 s` y `1.43 s`.",
        "- Se agregan explícitamente los puntos del piloto anterior: `0.05, 0.067, 0.10, 0.15, 0.20, 0.30, 0.50, 0.70 Hz`.",
        "- Duplicados numéricos se fusionan y el CSV queda ordenado por `T_C` decreciente.",
        "",
        "## 6. Parámetros de filtrado",
        "- Benchmark: aceleración `Processed_data` H5 disponible, sin high-pass adicional.",
        "- Degradación: high-pass adicional Butterworth acausal de 4º orden aplicado por igual a E y N.",
        "- Implementación: ganancia Butterworth real en dominio de frecuencia con `rFFT`; es una aproximación práctica de piloto, no una reconstrucción del procesamiento raw ni un `sosfiltfilt` con padding/taper validado.",
        "- High-cut: se conserva como metadata disponible (`f_hc_H = 40 Hz`) y no se aplica low-pass adicional.",
        "- Baseline: no se reestima línea base.",
        "",
        filtering_parameters.head(10).to_markdown(index=False),
        "",
        "## 7. Verificación de unidades SDOF",
        f"- Función: `{units_check['response_function']}`.",
        f"- Algoritmo: `{units_check['algorithm']}`.",
        "- Entrada: aceleración en `cm/s²`; salida usada: `max_relative_displacement` en `cm`.",
        "- Damping: `0.05` fracción.",
        "- Sanity check de aceleración nula: " + ("PASS." if units_check["zero_acceleration_sanity_pass"] else "WARNING."),
        "- Detalle completo: `validation/sdof_units_check.md`.",
        "",
        "## 8. Resultados por componente E/N",
        component_theta_table.to_markdown(index=False),
        "",
        "## 9. Resultados horizontales GM",
        gm_theta_table.to_markdown(index=False),
        "",
        "## 10. Cruces `theta_R = 0.9`",
        "La interpolación es lineal de `theta_R` contra `log(T_C)`, porque las curvas de degradación se interpretan naturalmente en escala logarítmica de período de corte. Los brackets de `f_lc` se reportan en orden creciente; los brackets de `T_C` se reportan como límites numéricos inferior/superior.",
        crossings_table.to_markdown(index=False),
        "",
        "## 11. `T_C_MIN_rel` vs `T`",
        "`T_C_MIN_rel(T)` se define en este piloto como `T_C_cross_interp`, relativo al benchmark práctico H5 de un solo registro. No equivale al `T_C_MIN` estadístico de Damiani.",
        tcmin_table.to_markdown(index=False),
        "",
        "## 12. Comparación contra `T_C = T/0.8`",
        "La figura `TC_MIN_relative_vs_T.png` compara los cruces relativos E, N y GM contra la línea clásica `T_C_classic = T / K_UP`, con `K_UP = 0.8`. La comparación es orientativa porque usa un solo registro y benchmark relativo.",
        "",
        "## 13. Interpretación",
        *critical,
        "",
        "## 14. Limitaciones",
        "- Un solo registro: no hay estadística por percentiles ni dispersión entre eventos/estaciones.",
        "- Benchmark relativo: la señal base ya está procesada por H5.",
        "- El filtrado adicional no reconstruye procesamiento raw ni contenido removido previamente.",
        "- No se implementa respuesta no lineal ni solver EH.",
        "- La implementación de filtro en frecuencia es suficiente para este piloto, pero antes de escalar conviene fijar una implementación operacional única con pruebas explícitas.",
        "",
        "## 15. Recomendación para escalar",
        "- Antes de 100 registros: congelar la convención de benchmark relativo, filtro adicional, grilla, brackets e interpolación; agregar pruebas unitarias para cruces e invariantes de unidades.",
        "- Escalar primero elástico es razonable para cerrar sensibilidad de `T_C_MIN_rel`; implementar EH primero solo conviene si se incorpora un solver no lineal validado y probado contra casos canónicos.",
        "- Mantener exclusiones activas por `RecordID` y no reutilizar selecciones top-PGA antiguas con registros restringidos.",
        "",
        "## Figuras",
        "- `figures/selected_record_acc_vel_disp_clean.png`",
        "- `figures/selected_record_fas_degradation_dense.png`",
        "- `figures/elastic_theta_vs_flc_dense_components.png`",
        "- `figures/elastic_theta_vs_TC_dense_components.png`",
        "- `figures/elastic_theta_vs_TC_horizontal_GM.png`",
        "- `figures/TC_MIN_relative_vs_T.png`",
        "",
        "## Métricas de calidad del registro",
        quality_table.to_markdown(index=False),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _crossings_summary_table(crossings: pd.DataFrame) -> pd.DataFrame:
    table = crossings[
        [
            "Metric",
            "Component",
            "T",
            "status",
            "min_theta_R",
            "first_f_lc_below_0_9",
            "first_T_C_below_0_9",
            "f_lc_cross_interp",
            "T_C_cross_interp",
        ]
    ].copy()
    for column in [
        "min_theta_R",
        "first_f_lc_below_0_9",
        "first_T_C_below_0_9",
        "f_lc_cross_interp",
        "T_C_cross_interp",
    ]:
        table[column] = table[column].map(lambda value: _round_or_nan(value, 5))
    return table


def _tcmin_summary_table(crossings: pd.DataFrame) -> pd.DataFrame:
    table = crossings.pivot_table(index="T", columns="Component", values="T_C_MIN_rel", aggfunc="first").reset_index()
    for column in ["E", "N", "GM"]:
        if column not in table:
            table[column] = math.nan
    table["T_C_classic_T_over_0p8"] = table["T"] / 0.8
    for column in ["E", "N", "GM", "T_C_classic_T_over_0p8"]:
        table[column] = table[column].map(lambda value: _round_or_nan(value, 5))
    return table[["T", "E", "N", "GM", "T_C_classic_T_over_0p8"]]


def _theta_min_summary_table(elastic_response: pd.DataFrame) -> pd.DataFrame:
    table = (
        elastic_response.groupby(["Component", "T"], sort=True)
        .agg(min_theta_R=("theta_R", "min"), theta_at_max_flc=("theta_R", lambda values: float(values.iloc[-1])))
        .reset_index()
    )
    table["min_theta_R"] = table["min_theta_R"].map(lambda value: _round_or_nan(value, 5))
    table["theta_at_max_flc"] = table["theta_at_max_flc"].map(lambda value: _round_or_nan(value, 5))
    return table


def _theta_gm_min_summary_table(horizontal_gm: pd.DataFrame) -> pd.DataFrame:
    table = (
        horizontal_gm.groupby("T", sort=True)
        .agg(min_theta_R_GM=("theta_R_GM", "min"), theta_GM_at_max_flc=("theta_R_GM", lambda values: float(values.iloc[-1])))
        .reset_index()
    )
    table["min_theta_R_GM"] = table["min_theta_R_GM"].map(lambda value: _round_or_nan(value, 5))
    table["theta_GM_at_max_flc"] = table["theta_GM_at_max_flc"].map(lambda value: _round_or_nan(value, 5))
    return table


def _critical_interpretation(crossings: pd.DataFrame) -> list[str]:
    finite_crossings = crossings[crossings["T_C_MIN_rel"].notna()].copy()
    rows: list[str] = []
    if finite_crossings.empty:
        rows.append("- En esta grilla ninguna curva cruza `theta_R=0.9`; los períodos evaluados son robustos respecto de este umbral relativo.")
        return rows
    robust_periods = sorted(crossings.groupby("T")["status"].apply(lambda values: bool((values == "NEVER_BELOW_0.9").all())).items())
    robust_labels = [f"{period:g}s" for period, is_robust in robust_periods if is_robust]
    sensitive = finite_crossings.sort_values("T_C_MIN_rel", ascending=False).iloc[0]
    component_min = crossings[crossings["Metric"] == "Component"].groupby("Component")["min_theta_R"].min().to_dict()
    critical_component = min(component_min, key=component_min.get) if component_min else "NA"
    gm_cross_count = int(((crossings["Metric"] == "HorizontalMetric") & (crossings["status"] == "CROSSES_0.9")).sum())
    rows.append(
        "- Períodos robustos: "
        + (", ".join(robust_labels) if robust_labels else "ninguno cruza-free en las tres métricas")
        + "."
    )
    rows.append(
        f"- Mayor sensibilidad relativa: `{sensitive['Component']}` en `T={float(sensitive['T']):g}s`, "
        f"con `T_C_MIN_rel={float(sensitive['T_C_MIN_rel']):.3g}s`."
    )
    rows.append(f"- Componente más crítica por mínimo global de `theta_R`: `{critical_component}`.")
    rows.append(f"- La métrica GM aporta una lectura horizontal agregada; cruza el umbral en `{gm_cross_count}` de los períodos evaluados.")
    rows.append(
        f"- La pérdida relevante empieza, en el peor caso relativo, al bajar de `T_C≈{float(finite_crossings['T_C_MIN_rel'].max()):.3g}s`."
    )
    return rows


def _write_readme(path: Path, output_dir: Path) -> None:
    lines = [
        "# Output 29 — Damiani pilot 1B dense grid",
        "",
        "Piloto aislado de un registro con grilla densa de degradación, cruces `theta_R=0.9` e indicador horizontal GM.",
        "",
        "## Reproducir",
        "",
        "```powershell",
        "python scripts\\46_run_damiani_pilot_1b_dense_grid.py",
        "```",
        "",
        "## Salidas principales",
        "- `filter_grid/filter_grid.csv`",
        "- `filter_grid/filtering_parameters.csv`",
        "- `validation/sdof_units_check.md`",
        "- `response/elastic_sdof_response_dense.csv`",
        "- `response/elastic_sdof_response_horizontal_gm.csv`",
        "- `response/theta_crossings_0p9.csv`",
        "- `figures/*.png`",
        "- `report.md`",
        "",
        f"Output raíz: `{_relative_to_project(output_dir)}`.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_manifest(output_dir: Path, selected_record: dict[str, Any], filter_grid: pd.DataFrame, crossings: pd.DataFrame) -> None:
    rows = [
        {"key": "output_dir", "value": _relative_to_project(output_dir)},
        {"key": "selected_RecordID", "value": selected_record["RecordID"]},
        {"key": "selected_EventID", "value": selected_record["EventID"]},
        {"key": "selected_StationID", "value": selected_record["StationID"]},
        {"key": "grid_points", "value": int(len(filter_grid))},
        {"key": "dense_grid_points", "value": int(filter_grid["is_dense_grid_point"].sum())},
        {"key": "original_pilot_points", "value": int(filter_grid["is_original_pilot_point"].sum())},
        {"key": "theta_crossing_rows", "value": int(len(crossings))},
        {"key": "nonlinear_status", "value": "not_implemented_by_design"},
    ]
    pd.DataFrame(rows).to_csv(output_dir / "damiani_pilot_1b_manifest.csv", index=False)


def _cumulative_trapezoid(values: np.ndarray, dt_seconds: float) -> np.ndarray:
    values_array = np.asarray(values, dtype=float)
    if values_array.size == 0:
        return np.array([], dtype=float)
    increments = 0.5 * (values_array[:-1] + values_array[1:]) * float(dt_seconds)
    return np.r_[0.0, np.cumsum(increments)]


def _safe_absmax(values: np.ndarray) -> float:
    values_array = np.asarray(values, dtype=float)
    finite_values = values_array[np.isfinite(values_array)]
    if finite_values.size == 0:
        return math.nan
    return float(np.max(np.abs(finite_values)))


def _safe_significant_duration(time_values: np.ndarray, acc_values: np.ndarray) -> float:
    try:
        durations = compute_significant_durations(time_values, acc_values)
    except Exception:
        return math.nan
    return float(durations.ds_5_95)


def _relative_difference(value: float, reference: float) -> float:
    if not np.isfinite(value) or not np.isfinite(reference) or reference == 0.0:
        return math.nan
    return abs(float(value) - float(reference)) / abs(float(reference))


def _finite_float(value: Any) -> float:
    try:
        numeric_value = float(value)
    except (TypeError, ValueError):
        return math.nan
    return numeric_value if math.isfinite(numeric_value) else math.nan


def _fmt(value: Any) -> str:
    numeric_value = _finite_float(value)
    if not np.isfinite(numeric_value):
        return "NA"
    if abs(numeric_value) >= 1000.0:
        return f"{numeric_value:.1f}"
    if abs(numeric_value) >= 10.0:
        return f"{numeric_value:.3f}"
    return f"{numeric_value:.6g}"


def _round_or_nan(value: Any, digits: int) -> float:
    numeric_value = _finite_float(value)
    return round(numeric_value, digits) if np.isfinite(numeric_value) else math.nan


def _slug_float(value: float) -> str:
    return f"{float(value):.12g}".replace(".", "p").replace("-", "m")


def _relative_to_project(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
