"""Plot visual diagnostics for components with failed own cutoff status."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io.h5_reader import read_all_available_signals
from filtering_effect.processing.fas import compute_fas


OUTPUT_DIR = "outputs/24_hito_3e1_error_component_diagnostics"
DEFAULT_CUTOFFS = "outputs/19_hito_3e_validation_closure/hito3e_visual_check_cutoffs.csv"
DEFAULT_MASTER = "data/index/master_record_index.csv"
DEFAULT_CASES = ("FAILED_INVALID_WINDOWS", "FAILED_ZERO_SIGNAL", "FAILED_ZERO_SIGNAL")
MANIFEST_COLUMNS = [
    "RecordID",
    "component",
    "StationID",
    "selection_rank",
    "own_cutoff_status",
    "failure_reason",
    "figure_png",
    "figure_pdf",
    "curves_csv",
    "raw_acc_absmax",
    "processed_acc_absmax",
    "raw_acc_nonzero_count",
    "raw_n_samples",
    "processed_n_samples",
    "NoiseStart_h5",
    "tP_rec_h5",
    "tS_rec_h5",
    "S_end_h5",
    "CodaEnd_h5",
    "f_lc_h5_hz",
    "f_hc_h5_hz",
    "f_hc_ours_hz",
]
CURVE_COLUMNS = ["RecordID", "component", "own_cutoff_status", "panel", "curve", "x", "y"]


@dataclass(frozen=True)
class DiagnosticCase:
    record_id: str
    component: str
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Grafica FAS and series for components with error of cutoff own.")
    parser.add_argument("--cutoffs", default=DEFAULT_CUTOFFS)
    parser.add_argument("--master-index", default=DEFAULT_MASTER)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument(
        "--case",
        action="append",
        default=None,
        help="Case explicit RecordID:component. Puede repetirse.",
    )
    parser.add_argument("--max-cases", type=int, default=3)
    parser.add_argument("--no-clean", action="store_true")
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    out_dir = Path(args.output_dir)
    dirs = _prepare_dirs(out_dir)
    if not args.no_clean:
        _clean_dirs(dirs, out_dir)
    cutoffs = pd.read_csv(args.cutoffs)
    master = pd.read_csv(args.master_index, low_memory=False)
    cases = _select_cases(cutoffs, args.case, args.max_cases)
    manifest_rows: list[dict[str, Any]] = []
    curve_rows: list[pd.DataFrame] = []
    for case in cases:
        master_row = _master_row(master, case.record_id)
        row = _cutoff_row(cutoffs, case.record_id, case.component)
        signals = read_all_available_signals(Path(str(master_row["h5_path"])), h5_config=_h5_config(config))
        context = _build_case_context(case, row, master_row, signals)
        figure_path = _plot_case(context, dirs)
        csv_path, curves = _write_case_curves(context, dirs)
        curve_rows.append(curves)
        manifest_rows.append(
            {
                "RecordID": case.record_id,
                "component": case.component,
                "StationID": row.get("StationID", master_row.get("StationID", "")),
                "selection_rank": _safe_float(row.get("selection_rank")),
                "own_cutoff_status": case.status,
                "failure_reason": context["failure_reason"],
                "figure_png": str(figure_path["png"]),
                "figure_pdf": str(figure_path["pdf"]),
                "curves_csv": str(csv_path),
                "raw_acc_absmax": _absmax(context["raw_acc"]),
                "processed_acc_absmax": _absmax(context["processed_acc"]),
                "raw_acc_nonzero_count": int(np.sum(np.isfinite(context["raw_acc"]) & (context["raw_acc"] != 0.0))),
                "raw_n_samples": int(context["raw_time"].size),
                "processed_n_samples": int(context["processed_time"].size),
                "NoiseStart_h5": _safe_float(master_row.get("NoiseStart_h5")),
                "tP_rec_h5": _safe_float(master_row.get("tP_rec_h5")),
                "tS_rec_h5": _safe_float(master_row.get("tS_rec_h5")),
                "S_end_h5": _safe_float(master_row.get("S_end_h5")),
                "CodaEnd_h5": _safe_float(master_row.get("CodaEnd_h5")),
                "f_lc_h5_hz": _safe_float(row.get("f_lc_h5_hz")),
                "f_hc_h5_hz": _safe_float(row.get("f_hc_h5_hz")),
                "f_hc_ours_hz": _safe_float(row.get("f_hc_ours_hz")),
            }
        )
    manifest = pd.DataFrame(manifest_rows, columns=MANIFEST_COLUMNS)
    manifest.to_csv(out_dir / "error_component_diagnostics_manifest.csv", index=False)
    all_curves = pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame(columns=CURVE_COLUMNS)
    all_curves.to_csv(out_dir / "error_component_diagnostics_curves_long.csv", index=False)
    _write_report(out_dir, manifest)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(cases),
        input_paths=[Path(args.cutoffs), Path(args.master_index)],
    )
    print(f"Done. Diagnostics written to: {out_dir}")


def _prepare_dirs(out_dir: Path) -> dict[str, Path]:
    dirs = {
        "png": out_dir / "figures" / "png",
        "pdf": out_dir / "figures" / "pdf",
        "csv": out_dir / "figures" / "csv",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _clean_dirs(dirs: dict[str, Path], out_dir: Path) -> None:
    figure_root = (out_dir / "figures").resolve()
    for directory in dirs.values():
        resolved = directory.resolve()
        if figure_root != resolved and figure_root not in resolved.parents:
            raise ValueError(f"Refusing to clean outside output figures: {resolved}")
        for path in resolved.glob("*"):
            if path.is_file():
                path.unlink()


def _select_cases(cutoffs: pd.DataFrame, explicit_cases: list[str] | None, max_cases: int) -> list[DiagnosticCase]:
    if explicit_cases:
        cases = []
        for raw_case in explicit_cases:
            record_id, component = raw_case.split(":", maxsplit=1)
            row = _cutoff_row(cutoffs, record_id, component)
            cases.append(DiagnosticCase(record_id=record_id, component=component, status=str(row["own_cutoff_status"])))
        return cases[:max_cases]
    failed = cutoffs[cutoffs["own_cutoff_status"].ne("OK")].copy()
    failed["selection_rank"] = pd.to_numeric(failed["selection_rank"], errors="coerce")
    cases: list[DiagnosticCase] = []
    used: set[tuple[str, str]] = set()
    for status in DEFAULT_CASES:
        candidates = failed[failed["own_cutoff_status"].eq(status)].sort_values(["selection_rank", "RecordID", "component"])
        for _, row in candidates.iterrows():
            key = (str(row["RecordID"]), str(row["component"]))
            if key in used:
                continue
            used.add(key)
            cases.append(DiagnosticCase(record_id=key[0], component=key[1], status=str(row["own_cutoff_status"])))
            break
    if len(cases) < max_cases:
        for _, row in failed.sort_values(["selection_rank", "RecordID", "component"]).iterrows():
            key = (str(row["RecordID"]), str(row["component"]))
            if key in used:
                continue
            used.add(key)
            cases.append(DiagnosticCase(record_id=key[0], component=key[1], status=str(row["own_cutoff_status"])))
            if len(cases) >= max_cases:
                break
    return cases[:max_cases]


def _build_case_context(
    case: DiagnosticCase,
    cutoff_row: pd.Series,
    master_row: pd.Series,
    signals: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    dt_h5 = _safe_float(master_row.get("dt_h5"))
    raw_key = f"raw_{case.component}_acc"
    processed_key = f"processed_{case.component}_acc"
    raw_signal = signals.get(raw_key, {})
    processed_signal = signals.get(processed_key, {})
    raw_time = _time_seconds(_array(raw_signal.get("time")), dt_h5)
    processed_time = _time_seconds(_array(processed_signal.get("time")), dt_h5)
    raw_acc = _array(raw_signal.get("values"))
    processed_acc = _array(processed_signal.get("values"))
    raw_time, raw_acc = _same_length(raw_time, raw_acc)
    processed_time, processed_acc = _same_length(processed_time, processed_acc)
    raw_vel, raw_dis = _integrate_acceleration(raw_time, _demean(raw_acc))
    processed_vel, processed_dis = _integrate_acceleration(processed_time, _demean(processed_acc))
    raw_freq, raw_fas = _safe_fas(raw_time, _demean(raw_acc))
    processed_freq, processed_fas = _safe_fas(processed_time, _demean(processed_acc))
    return {
        "case": case,
        "cutoff_row": cutoff_row,
        "master_row": master_row,
        "raw_time": raw_time,
        "raw_acc": raw_acc,
        "raw_vel": raw_vel,
        "raw_dis": raw_dis,
        "raw_freq": raw_freq,
        "raw_fas": raw_fas,
        "processed_time": processed_time,
        "processed_acc": processed_acc,
        "processed_vel": processed_vel,
        "processed_dis": processed_dis,
        "processed_freq": processed_freq,
        "processed_fas": processed_fas,
        "failure_reason": _failure_reason(case.status, master_row, raw_acc),
    }


def _plot_case(context: dict[str, Any], dirs: dict[str, Path]) -> dict[str, Path]:
    case: DiagnosticCase = context["case"]
    row = context["cutoff_row"]
    master_row = context["master_row"]
    station = row.get("StationID", master_row.get("StationID", ""))
    stem = f"{case.record_id}_{station}_{case.component}_{case.status}".replace(" ", "_")
    fig, axes = plt.subplots(4, 1, figsize=(12, 13), constrained_layout=True)
    fig.suptitle(
        f"{case.record_id} {station} component {case.component} — {case.status}\n{context['failure_reason']}",
        fontsize=13,
    )
    _plot_time_panel(
        axes[0],
        context["raw_time"],
        context["raw_acc"],
        context["processed_time"],
        context["processed_acc"],
        "Acceleration",
        "acc [unidad H5]",
        processed_label="processed H5",
    )
    _plot_time_panel(
        axes[1],
        context["raw_time"],
        context["raw_vel"],
        context["processed_time"],
        context["processed_vel"],
        "Velocity integrada",
        "vel [unidad H5·s]",
        processed_label="processed H5 integrado",
    )
    _plot_time_panel(
        axes[2],
        context["raw_time"],
        context["raw_dis"],
        context["processed_time"],
        context["processed_dis"],
        "Displacement integrado",
        "dis [unidad H5·s²]",
        processed_label="processed H5 integrado",
    )
    _plot_fas_panel(axes[3], context)
    for ax in axes[:3]:
        _add_window_markers(ax, master_row)
    for ax in axes:
        ax.grid(True, alpha=0.25)
        handles, labels = ax.get_legend_handles_labels()
        if handles and labels:
            ax.legend(loc="best", fontsize=8)
    png = dirs["png"] / f"{stem}.png"
    pdf = dirs["pdf"] / f"{stem}.pdf"
    fig.savefig(png, dpi=180)
    fig.savefig(pdf)
    plt.close(fig)
    return {"png": png, "pdf": pdf}


def _plot_time_panel(
    ax: plt.Axes,
    raw_time: np.ndarray,
    raw_values: np.ndarray,
    processed_time: np.ndarray,
    processed_values: np.ndarray,
    title: str,
    ylabel: str,
    *,
    processed_label: str,
) -> None:
    if raw_time.size and raw_values.size:
        ax.plot(raw_time, raw_values, lw=0.8, color="#2166ac", label="raw H5")
    if processed_time.size and processed_values.size:
        ax.plot(processed_time, processed_values, lw=0.8, color="#b2182b", alpha=0.85, label=processed_label)
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("time [s]")


def _plot_fas_panel(ax: plt.Axes, context: dict[str, Any]) -> None:
    plotted = False
    plotted |= _plot_positive_fas(ax, context["raw_freq"], context["raw_fas"], "#2166ac", "FAS raw")
    plotted |= _plot_positive_fas(ax, context["processed_freq"], context["processed_fas"], "#b2182b", "FAS processed")
    if not plotted:
        ax.text(0.5, 0.5, "FAS no positivo or no available", transform=ax.transAxes, ha="center", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_title("FAS of acceleration demeaned")
    ax.set_xlabel("frequency [Hz]")
    ax.set_ylabel("|FFT|")


def _plot_positive_fas(ax: plt.Axes, freq: np.ndarray, fas: np.ndarray, color: str, label: str) -> bool:
    mask = np.isfinite(freq) & np.isfinite(fas) & (freq > 0.0) & (fas > 0.0)
    if not bool(mask.any()):
        return False
    ax.plot(freq[mask], fas[mask], lw=0.9, color=color, label=label)
    return True


def _write_case_curves(context: dict[str, Any], dirs: dict[str, Path]) -> tuple[Path, pd.DataFrame]:
    case: DiagnosticCase = context["case"]
    station = context["cutoff_row"].get("StationID", context["master_row"].get("StationID", ""))
    stem = f"{case.record_id}_{station}_{case.component}_{case.status}".replace(" ", "_")
    rows: list[dict[str, Any]] = []
    for name, x_key, y_key, panel in [
        ("raw_acc", "raw_time", "raw_acc", "acceleration"),
        ("processed_acc", "processed_time", "processed_acc", "acceleration"),
        ("raw_vel_integrated", "raw_time", "raw_vel", "velocity"),
        ("processed_vel_integrated", "processed_time", "processed_vel", "velocity"),
        ("raw_dis_integrated", "raw_time", "raw_dis", "displacement"),
        ("processed_dis_integrated", "processed_time", "processed_dis", "displacement"),
        ("raw_fas", "raw_freq", "raw_fas", "fas"),
        ("processed_fas", "processed_freq", "processed_fas", "fas"),
    ]:
        x = context[x_key]
        y = context[y_key]
        n = min(x.size, y.size)
        for xi, yi in zip(x[:n], y[:n], strict=False):
            rows.append(
                {
                    "RecordID": case.record_id,
                    "component": case.component,
                    "own_cutoff_status": case.status,
                    "panel": panel,
                    "curve": name,
                    "x": xi,
                    "y": yi,
                }
            )
    data = pd.DataFrame(rows)
    path = dirs["csv"] / f"{stem}.csv"
    data.to_csv(path, index=False)
    return path, data


def _write_report(out_dir: Path, manifest: pd.DataFrame) -> None:
    lines = [
        "# Output 24 — Diagnostic visual of components with error",
        "",
        "Figures for inspection visual of components with `own_cutoff_status != OK`.",
        "",
        "## Cases plotted",
        "",
        "| RecordID | component | status | motivo | figure |",
        "|---|---:|---|---|---|",
    ]
    if manifest.empty:
        lines.append("| — | — | Sin components fallidos | There are no `own_cutoff_status != OK` in the cutoff current | — |")
    else:
        for row in manifest.itertuples(index=False):
            lines.append(
                f"| {row.RecordID} | {row.component} | {row.own_cutoff_status} | {row.failure_reason} | {row.figure_png} |"
            )
    lines.extend(
        [
            "",
            "## Nota",
            "",
            "The curves of velocity and displacement is integran from acceleration for inspection qualitative. "
            "En estos H5, `Processed_data/*_vel` and `Processed_data/*_dis` appearsn como placeholders of una sample.",
        ]
    )
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _add_window_markers(ax: plt.Axes, master_row: pd.Series) -> None:
    markers = [
        ("NoiseStart", "NoiseStart_h5", "#666666"),
        ("P", "tP_rec_h5", "#4d4d4d"),
        ("S", "tS_rec_h5", "#984ea3"),
        ("S_end", "S_end_h5", "#ff7f00"),
        ("CodaEnd", "CodaEnd_h5", "#8c510a"),
    ]
    for label, column, color in markers:
        value = _safe_float(master_row.get(column))
        if np.isfinite(value):
            ax.axvline(value, color=color, lw=0.8, alpha=0.55, ls="--", label=label)


def _failure_reason(status: str, master_row: pd.Series, raw_acc: np.ndarray) -> str:
    if status == "FAILED_INVALID_WINDOWS":
        noise_duration = _safe_float(master_row.get("tP_rec_h5")) - _safe_float(master_row.get("NoiseStart_h5"))
        return f"window of ruido no positiva: tP-NoiseStart={noise_duration:g} s"
    if status == "FAILED_ZERO_SIGNAL":
        return f"signal raw todo-cero: nonzero={int(np.sum(np.isfinite(raw_acc) & (raw_acc != 0.0)))}"
    return status


def _master_row(master: pd.DataFrame, record_id: str) -> pd.Series:
    rows = master[master["RecordID"].astype(str).eq(record_id)]
    if rows.empty:
        raise ValueError(f"RecordID not found in master index: {record_id}")
    return rows.iloc[0]


def _cutoff_row(cutoffs: pd.DataFrame, record_id: str, component: str) -> pd.Series:
    rows = cutoffs[cutoffs["RecordID"].astype(str).eq(record_id) & cutoffs["component"].astype(str).eq(component)]
    if rows.empty:
        raise ValueError(f"Cutoff row not found: {record_id}:{component}")
    return rows.iloc[0]


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = config.get("defaults", {})
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = defaults.get("flatfiles", {}).get("component_labels", ["N", "E", "Z"])
    return h5_config


def _safe_fas(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if time.size < 2 or values.size < 2 or time.size != values.size:
        return np.array([]), np.array([])
    try:
        return compute_fas(time, values, taper=None)
    except ValueError:
        return np.array([]), np.array([])


def _integrate_acceleration(time: np.ndarray, acc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if time.size < 2 or acc.size < 2 or time.size != acc.size:
        return np.array([]), np.array([])
    dt = np.diff(time)
    increments = 0.5 * (acc[1:] + acc[:-1]) * dt
    vel = np.concatenate([[0.0], np.cumsum(increments)])
    disp_increments = 0.5 * (vel[1:] + vel[:-1]) * dt
    disp = np.concatenate([[0.0], np.cumsum(disp_increments)])
    return vel, disp


def _time_seconds(time_values: np.ndarray, dt_h5: float) -> np.ndarray:
    if time_values.size < 2:
        return time_values
    median_dt = float(np.nanmedian(np.diff(time_values)))
    if np.isfinite(dt_h5) and dt_h5 > 0 and np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time_values * dt_h5
    return time_values


def _same_length(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(time.size, values.size)
    return time[:n], values[:n]


def _demean(values: np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return arr
    return arr - float(np.nanmean(finite))


def _array(values: Any) -> np.ndarray:
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return np.array([], dtype=float)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _absmax(values: np.ndarray) -> float:
    arr = np.asarray(values, dtype=float)
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return math.nan
    return float(np.nanmax(np.abs(finite)))


if __name__ == "__main__":
    main()
