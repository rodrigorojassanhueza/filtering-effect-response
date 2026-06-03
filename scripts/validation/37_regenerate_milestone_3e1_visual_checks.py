"""Regenerate Milestone 3E.1 visual checks and cutoff tables."""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
import re
import time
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

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.config import save_effective_config
from filtering_effect.core.database.restrictions import (
    assert_no_restricted_record_ids,
    load_restricted_records,
)
from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.io.h5_reader import read_all_available_signals
from filtering_effect.processing.fas import compute_fas
from filtering_effect.processing.process_bastias_single import compute_fhc_from_dt, process_single_h5_bastias
from filtering_effect.processing.response_spectra import compute_pseudo_spectral_acceleration
from filtering_effect.replication.database_replication_comparison import build_lag_corrected_candidate_from_arrays
from filtering_effect.replication.flatfile_intensity_mapping import extract_flatfile_intensities_for_record


COMPONENTS = ("N", "E", "Z")
FILTER_ORDERS = (4, 6, 8)
GRAVITY_SI = 9.80665
OUTPUT_DIR = "outputs/19_hito_3e_validation_closure"
CUTOFF_SOURCES = "h5_reported;snr_recomputed_ko_b20_min_0.02;0.8_nyquist"
RESTRICTION_LIST_DEFAULT = (
    "outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv"
)
ADDITIONAL_RESTRICTION_LIST_DEFAULT = (
    "outputs/19_hito_3e_validation_closure/hito3e_records_excluded_or_requires_review.csv"
)
SELECTION_SIZE_DEFAULT = 100


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenera visual checks Milestone 3E.1.")
    parser.add_argument("--selection", default=None)
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--restriction-list", default=RESTRICTION_LIST_DEFAULT)
    parser.add_argument("--additional-restriction-list", action="append", default=[ADDITIONAL_RESTRICTION_LIST_DEFAULT])
    parser.add_argument("--selection-size", type=int, default=SELECTION_SIZE_DEFAULT)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--reuse-selection", action="store_true")
    parser.add_argument("--allow-missing-restrictions", action="store_true")
    parser.add_argument("--no-clean", action="store_true")
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    start_total = time.monotonic()
    args = parse_args()
    config = load_config_from_args(args)
    out_dir = _project_path(args.output_dir)
    dirs = _visual_dirs(out_dir)
    if not args.no_clean:
        _clean_visual_dirs(dirs, out_dir)

    master = pd.read_csv(_project_path(args.master_index), low_memory=False)
    selection_path = _selection_path(args.selection, out_dir)
    selection = _load_or_build_selection(args, master, out_dir, selection_path)
    if args.max_records is not None:
        selection = selection.head(args.max_records).copy()
    records = _merge_selection_with_master(selection, master)
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_lookup = {str(row.RecordID): row for row in flatfiles["records"].itertuples(index=False)}

    results = _regenerate_visual_checks(records, flat_lookup, config, dirs, elapsed_start=start_total)
    _write_tables(out_dir, results)
    _write_reports(out_dir, results)
    save_effective_config(config, out_dir / "effective_config.yaml")
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(records),
        input_paths=[
            selection_path,
            _project_path(args.master_index),
            _project_path(args.restriction_list),
            *[_project_path(path) for path in args.additional_restriction_list],
        ],
    )
    print(f"Done. Regenerated visual checks in: {out_dir / 'figures' / 'visual_check'}")


def _regenerate_visual_checks(
    records: list[dict[str, Any]],
    flat_lookup: dict[str, Any],
    config: dict[str, Any],
    dirs: dict[str, Path],
    *,
    elapsed_start: float,
) -> dict[str, pd.DataFrame]:
    h5_config = _h5_config(config)
    order_configs = {order: _config_with_filter_order(config, order) for order in FILTER_ORDERS}
    manifest_rows: list[dict[str, Any]] = []
    failure_rows: list[dict[str, Any]] = []
    cutoff_rows: list[dict[str, Any]] = []

    for index, record in enumerate(records, start=1):
        record_start = time.monotonic()
        record_id = str(record.get("RecordID", ""))
        label = _visual_label(record)
        print(f"[{index}/{len(records)}] {record_id} {label}", flush=True)
        h5_path = Path(str(record.get("h5_path", "")))
        component_status = {component: "NOT_STARTED" for component in COMPONENTS}
        cutoff_status = {component: "NOT_STARTED" for component in COMPONENTS}
        component_candidates: dict[int, dict[str, dict[str, np.ndarray]]] = {order: {} for order in FILTER_ORDERS}
        raw_units: dict[str, str] = {component: "" for component in COMPONENTS}

        try:
            signals = read_all_available_signals(h5_path, h5_config=h5_config)
        except Exception as exc:  # noqa: BLE001
            for component in COMPONENTS:
                failure_rows.append(_failure_row(record_id, component, "", "h5_read", str(exc)))
                cutoff_status[component] = "FAILED_H5_READ"
            manifest_rows.append(
                _manifest_row(record, label, "FAILED_ALL_COMPONENTS", 0, component_status, cutoff_status, record_start, dirs)
            )
            continue

        flat_row = flat_lookup.get(record_id)
        flatfile_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict())) if flat_row else {}
        own_record = _safe_process_own_cutoffs(h5_path, config)

        for component in COMPONENTS:
            for order in FILTER_ORDERS:
                try:
                    candidate, status, raw_unit = _build_candidate_for_component(
                        record,
                        component,
                        signals,
                        order_configs[order],
                        flatfile_data,
                    )
                    raw_units[component] = raw_unit or raw_units[component]
                except Exception as exc:  # noqa: BLE001
                    candidate = {}
                    status = f"FAILED_EXCEPTION:{exc}"
                if candidate:
                    component_candidates[order][component] = candidate
                else:
                    failure_rows.append(
                        _failure_row(record_id, component, order, f"build_candidate_order{order}", status)
                    )
            available_orders = [order for order in FILTER_ORDERS if component in component_candidates[order]]
            component_status[component] = (
                "APPLIED_ORDERS_4_6_8" if len(available_orders) == len(FILTER_ORDERS) else _component_failure_status(available_orders)
            )

        cutoff_rows_for_record = _cutoff_rows_for_record(record, own_record, raw_units)
        cutoff_rows.extend(cutoff_rows_for_record)
        for row in cutoff_rows_for_record:
            cutoff_status[str(row["component"])] = str(row["own_cutoff_status"])
        cutoff_lookup = {str(row["component"]): row for row in cutoff_rows_for_record}
        components_plotted = [component for component in COMPONENTS if component_status[component] == "APPLIED_ORDERS_4_6_8"]
        visual_status = "OK" if len(components_plotted) == 3 else "FAILED_ALL_COMPONENTS" if not components_plotted else "PARTIAL"

        if components_plotted:
            _plot_waveforms(dirs, record, label, component_candidates, cutoff_lookup)
            _plot_fas(dirs, record, label, component_candidates, signals, flatfile_data, cutoff_lookup)
            _plot_spectrum(dirs, record, label, component_candidates, flatfile_data, cutoff_lookup)

        manifest_rows.append(
            _manifest_row(record, label, visual_status, len(components_plotted), component_status, cutoff_status, record_start, dirs)
        )

    summary = _summary_rows(records, manifest_rows, cutoff_rows, dirs, elapsed_start)
    return {
        "manifest": pd.DataFrame(manifest_rows),
        "failures": pd.DataFrame(failure_rows),
        "cutoffs": pd.DataFrame(cutoff_rows),
        "summary": pd.DataFrame(summary),
    }


def _build_candidate_for_component(
    record: dict[str, Any],
    component: str,
    signals: dict[str, dict[str, Any]],
    config: dict[str, Any],
    flatfile_data: dict[str, Any] | None = None,
) -> tuple[dict[str, np.ndarray], str, str]:
    raw_key = f"raw_{component}_acc"
    ref_key = f"processed_{component}_acc"
    if raw_key not in signals or ref_key not in signals:
        return {}, "MISSING_H5_SIGNAL", ""
    raw_vals = np.asarray(signals[raw_key]["values"], dtype=float)
    ref_vals = np.asarray(signals[ref_key]["values"], dtype=float)
    raw_acc, raw_unit = _convert_raw_acc(raw_vals, ref_vals, flatfile_data, component)
    ref_acc = _convert_reference_acc(ref_vals, flatfile_data, component)
    dt_h5 = _safe_float(record.get("dt_h5"))
    raw_time = _time_seconds(np.asarray(signals[raw_key]["time"], dtype=float), dt_h5)
    ref_time = _time_seconds(np.asarray(signals[ref_key]["time"], dtype=float), dt_h5)
    candidate, status = build_lag_corrected_candidate_from_arrays(
        raw_time,
        raw_acc,
        ref_time,
        ref_acc,
        noise_start=_safe_float(record.get("NoiseStart_h5")),
        flc=_safe_float(record.get(f"f_lc_{component}_h5")),
        fhc=_safe_float(record.get(f"f_hc_{component}_h5")),
        config=config,
    )
    return candidate, status, raw_unit


def _safe_process_own_cutoffs(h5_path: Path, config: dict[str, Any]):
    try:
        return process_single_h5_bastias(h5_path, config)
    except Exception:  # noqa: BLE001
        return None


def _cutoff_rows_for_record(record: dict[str, Any], own_record: Any, raw_units: dict[str, str]) -> list[dict[str, Any]]:
    rows = []
    for component in COMPONENTS:
        result = own_record.components.get(component) if own_record is not None else None
        status = getattr(result, "status", "FAILED_EXCEPTION")
        dt = _safe_float(getattr(result, "dt", math.nan))
        if not np.isfinite(dt) or dt <= 0:
            dt = _safe_float(record.get("dt_h5"))
        fhc_ours = math.nan
        if np.isfinite(dt) and dt > 0:
            try:
                fhc_ours = compute_fhc_from_dt(dt)
            except ValueError:
                fhc_ours = math.nan
        flc_ours = _safe_float(getattr(result, "flc_selected", math.nan)) if status == "OK" else math.nan
        rows.append(
            {
                "component": component,
                "f_lc_h5_hz": _safe_float(record.get(f"f_lc_{component}_h5")),
                "f_hc_h5_hz": _safe_float(record.get(f"f_hc_{component}_h5")),
                "f_lc_ours_hz": flc_ours,
                "f_hc_ours_hz": fhc_ours,
                "f_lc_ours_source": "snr_recomputed_ko_b20_min_0.02",
                "f_hc_ours_source": "0.8_nyquist",
                "own_cutoff_status": status,
                "raw_unit_for_snr": raw_units.get(component, ""),
                "RecordID": record.get("RecordID", ""),
                "selection_rank": _safe_float(record.get("selection_rank")),
                "EventDate": record.get("EventDate", ""),
                "StationID": record.get("StationID", ""),
                "Mw": _safe_float(record.get("Mw")),
                "TectonicType": record.get("TectonicType", ""),
            }
        )
    return rows


def _plot_waveforms(
    dirs: dict[str, Path],
    record: dict[str, Any],
    label: str,
    candidates_by_order: dict[int, dict[str, dict[str, np.ndarray]]],
    cutoff_lookup: dict[str, dict[str, Any]],
) -> None:
    components = [component for component in COMPONENTS if all(component in candidates_by_order[order] for order in FILTER_ORDERS)]
    if not components:
        return
    fig, axes = plt.subplots(3, len(components), figsize=(5 * len(components), 9), sharex=False)
    if len(components) == 1:
        axes = axes.reshape(3, 1)
    csv_rows: list[dict[str, Any]] = []
    for col, component in enumerate(components):
        for order in FILTER_ORDERS:
            candidate = candidates_by_order[order][component]
            curves = [
                ("acc_g", candidate["acc"] / GRAVITY_SI, "Acc (g)"),
                ("vel_cms", candidate["vel"] * 100.0, "Vel (cm/s)"),
                ("dis_cm", candidate["dis"] * 100.0, "Dis (cm)"),
            ]
            style = _order_style(order)
            for row_index, (signal_name, values, y_label) in enumerate(curves):
                ax = axes[row_index, col]
                ax.plot(candidate["time"], values, lw=style["lw"], color=style["color"], ls=style["ls"], label=style["label"])
                if order == FILTER_ORDERS[0]:
                    _add_rebased_h5_markers(ax, record)
                ax.axhline(0.0, color="gray", lw=0.4)
                ax.set_title(f"{component}" if row_index == 0 else "", fontsize=9)
                ax.set_ylabel(y_label if col == 0 else "")
                ax.set_xlabel("Tiempo H5 processed (s)" if row_index == 2 else "")
                for time_value, value in zip(candidate["time"][::10], values[::10]):
                    csv_rows.append(
                        {
                            "RecordID": record.get("RecordID", ""),
                            "component": component,
                            "signal": signal_name,
                            "curve": f"recomputed_orden_{order}",
                            "filter_order": order,
                            "time_s": float(time_value),
                            "value": float(value),
                        }
                    )
        _add_cutoff_text(axes[0, col], cutoff_lookup.get(component, {}))
        axes[0, col].legend(fontsize=6)
    stem = f"{record.get('RecordID', '')}_{label}_waveforms"
    fig.suptitle(f"{record.get('RecordID', '')} ({label}) - Acc/Vel/Dis orden 4, 6 and 8", fontsize=10)
    fig.tight_layout()
    _save_visual_fig(fig, dirs, stem)
    pd.DataFrame(csv_rows).to_csv(dirs["visual_csv"] / f"{stem}.csv", index=False)


def _plot_fas(
    dirs: dict[str, Path],
    record: dict[str, Any],
    label: str,
    candidates_by_order: dict[int, dict[str, dict[str, np.ndarray]]],
    signals: dict[str, dict[str, Any]],
    flatfile_data: dict[str, Any],
    cutoff_lookup: dict[str, dict[str, Any]],
) -> None:
    components = [component for component in COMPONENTS if all(component in candidates_by_order[order] for order in FILTER_ORDERS)]
    if not components:
        return
    fig, axes = plt.subplots(1, len(components), figsize=(5 * len(components), 4))
    if len(components) == 1:
        axes = [axes]
    csv_rows: list[dict[str, Any]] = []
    dt_h5 = _safe_float(record.get("dt_h5"))
    for index, component in enumerate(components):
        ax = axes[index]
        for order in FILTER_ORDERS:
            candidate = candidates_by_order[order][component]
            freq, fas = compute_fas(candidate["time"], candidate["acc"], taper="hann")
            mask = (freq > 0.01) & (freq <= 100.0)
            style = _order_style(order)
            ax.loglog(freq[mask], fas[mask], lw=style["lw"], color=style["color"], ls=style["ls"], label=style["label"])
            for freq_value, fas_value in zip(freq[mask][::5], fas[mask][::5]):
                csv_rows.append(_fas_row(record, component, f"recomputed_orden_{order}", order, freq_value, fas_value, "fas_curve"))
        ref_key = f"processed_{component}_acc"
        if ref_key in signals:
            ref_time = _time_seconds(np.asarray(signals[ref_key]["time"], dtype=float), dt_h5)
            ref_acc = _convert_reference_acc(np.asarray(signals[ref_key]["values"], dtype=float), flatfile_data, component)
            try:
                ref_freq, ref_fas = compute_fas(ref_time, ref_acc, taper="hann")
                ref_mask = (ref_freq > 0.01) & (ref_freq <= 100.0)
                ax.loglog(ref_freq[ref_mask], ref_fas[ref_mask], lw=0.8, color="#ff7f0e", alpha=0.75, label="H5 processed")
                for freq_value, fas_value in zip(ref_freq[ref_mask][::5], ref_fas[ref_mask][::5]):
                    csv_rows.append(_fas_row(record, component, "h5_processed", "", freq_value, fas_value, "fas_curve"))
            except Exception:  # noqa: BLE001
                pass
        for marker in _cutoff_markers(cutoff_lookup.get(component, {})):
            value = _safe_float(marker["freq"])
            if np.isfinite(value) and value > 0:
                ax.axvline(value, color=marker["color"], ls=marker["ls"], lw=0.9, alpha=0.85, label=marker["label"])
                csv_rows.append(_fas_row(record, component, marker["label"], "", value, math.nan, "cutoff_marker"))
        ax.set_title(f"Comp {component}", fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
        if index == 0:
            ax.set_ylabel("FAS")
        ax.legend(fontsize=6)
    stem = f"{record.get('RecordID', '')}_{label}_fas"
    fig.suptitle(f"{record.get('RecordID', '')} ({label}) - FAS and cutoffs H5 vs own", fontsize=10)
    fig.tight_layout()
    _save_visual_fig(fig, dirs, stem)
    pd.DataFrame(csv_rows).to_csv(dirs["visual_csv"] / f"{stem}.csv", index=False)


def _plot_spectrum(
    dirs: dict[str, Path],
    record: dict[str, Any],
    label: str,
    candidates_by_order: dict[int, dict[str, dict[str, np.ndarray]]],
    flatfile_data: dict[str, Any],
    cutoff_lookup: dict[str, dict[str, Any]],
) -> None:
    periods = flatfile_data.get("Tn")
    if periods is None or len(periods) == 0:
        return
    period_arr = np.asarray(periods, dtype=float)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    csv_rows: list[dict[str, Any]] = []
    for index, component in enumerate(COMPONENTS):
        ax = axes[index]
        if not all(component in candidates_by_order[order] for order in FILTER_ORDERS):
            ax.set_title(f"Comp {component} - without data")
            continue
        flat_psa = flatfile_data.get(f"PSa_{component}")
        if flat_psa is not None and len(flat_psa) == len(period_arr):
            ax.loglog(period_arr, flat_psa, lw=1.3, color="#ff7f0e", label="Base of data")
            for period, reported in zip(period_arr, flat_psa):
                csv_rows.append(_spectrum_row(record, component, period, "base_data", "", reported, reported, "spectrum_curve"))
        for order in FILTER_ORDERS:
            candidate = candidates_by_order[order][component]
            psa = compute_pseudo_spectral_acceleration(candidate["time"], candidate["acc"], period_arr, damping=0.05) / GRAVITY_SI
            style = _order_style(order)
            ax.loglog(period_arr, psa, lw=style["lw"], color=style["color"], ls=style["ls"], label=style["label"])
            reported_values = flat_psa if flat_psa is not None and len(flat_psa) == len(period_arr) else [math.nan] * len(period_arr)
            for period, reported, recomputed in zip(period_arr, reported_values, psa):
                csv_rows.append(
                    _spectrum_row(record, component, period, f"recomputed_orden_{order}", order, reported, recomputed, "spectrum_curve")
                )
        for marker in _cutoff_markers(cutoff_lookup.get(component, {})):
            freq = _safe_float(marker["freq"])
            if np.isfinite(freq) and freq > 0:
                period = 1.0 / freq
                ax.axvline(period, color=marker["color"], ls=marker["ls"], lw=0.9, alpha=0.85, label=f"T {marker['label']}")
                csv_rows.append(
                    _spectrum_row(record, component, period, f"T_{marker['label']}", "", math.nan, math.nan, "cutoff_period_marker", freq)
                )
        ax.set_title(f"Comp {component}", fontsize=9)
        ax.set_xlabel("Period (s)")
        if index == 0:
            ax.set_ylabel("PSa (g)")
        ax.legend(fontsize=6)
    stem = f"{record.get('RecordID', '')}_{label}_spectrum"
    fig.suptitle(f"{record.get('RecordID', '')} ({label}) - PSa and T=1/f", fontsize=10)
    fig.tight_layout()
    _save_visual_fig(fig, dirs, stem)
    pd.DataFrame(csv_rows).to_csv(dirs["visual_csv"] / f"{stem}.csv", index=False)


def _write_tables(out_dir: Path, results: dict[str, pd.DataFrame]) -> None:
    results["manifest"].to_csv(out_dir / "hito3e_visual_check_manifest.csv", index=False)
    results["failures"].to_csv(out_dir / "hito3e_visual_check_failure_log.csv", index=False)
    results["cutoffs"].to_csv(out_dir / "hito3e_visual_check_cutoffs.csv", index=False)
    results["summary"].to_csv(out_dir / "hito3e_visual_check_summary.csv", index=False)


def _write_reports(out_dir: Path, results: dict[str, pd.DataFrame]) -> None:
    summary = {str(row["metric"]): row["value"] for _, row in results["summary"].iterrows()}
    cutoff_counts = results["cutoffs"]["own_cutoff_status"].value_counts().to_dict() if not results["cutoffs"].empty else {}
    _write_readme(out_dir, summary)
    _update_closure_report(out_dir / "hito3e_closure_report.md", summary, cutoff_counts)
    _update_validation_status(out_dir / "hito3e_validation_status.md", summary)
    _sync_visual_failures_in_exclusions(out_dir, results["manifest"])


def _write_readme(out_dir: Path, summary: dict[str, Any]) -> None:
    text = "\n".join(
        [
            "# Output 19 — Milestone 3E.1 validation closure",
            "",
            "Cierre formal of validation scaleda of Milestone 3 and preparation condicionada of Milestone 4A / capa Damiani.",
            "",
            "## Contenido",
            "",
            "- Reports minimum: `hito3e_closure_report.md`, `hito3e_validation_status.md`, `hito3e_hito4_prerequisites.md`.",
            "- Tablas minimum: `hito3e_open_issues.csv`, `hito3e_methodological_decisions.csv`.",
            "- Tablas auxiliares: selection visual top-PGA restricted, manifest, failures, cutoffs H5 vs own, exclusiones/review and evidence.",
            (
                "- Figures: `figures/visual_check/png|pdf|csv/` with waveforms, FAS and spectra for the "
                f"{summary.get('selected_records', '')} records top PGA elegibles; "
                f"{summary.get('visual_ok', '')} complete, {summary.get('visual_failed_all_components', '')} fallido(s). "
                "The curves addsn filtered orden 4, 6 and 8; FAS incluye H5 processed and spectra include base of data. "
                "FAS and spectra show both `f_lc/f_hc` H5 and own; waveforms include the values in text boxes by component."
            ),
            "",
            "## Selection visual",
            "",
            "Universo: H5 existing, Mw>7, `TectonicType` `Interface` or `Inslab`, excluding listed records in `outputs/25_hito_3e1_h5_inconsistency_inventory/h5_cutoff_blocking_cases.csv` and `hito3e_records_excluded_or_requires_review.csv`. Ranking by `PGA_g_max=max(PGA_g_N,PGA_g_E,PGA_g_Z)`. The names of figures include magnitude, date, station and direction `dirNEZ`.",
            "",
        ]
    )
    (out_dir / "README.md").write_text(text, encoding="utf-8")


def _update_closure_report(path: Path, summary: dict[str, Any], cutoff_counts: dict[str, int]) -> None:
    if not path.exists():
        return
    lines = path.read_text(encoding="utf-8").splitlines()
    out: list[str] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("- **Visual checks Milestone 3E.1**:"):
            out.append(
                "- **Visual checks Milestone 3E.1**: selection top-PGA restricted for "
                "`Interface`/`Inslab`, Mw>7, H5 existing, excluding records in "
                "`h5_cutoff_blocking_cases.csv` and `hito3e_records_excluded_or_requires_review.csv`; "
                f"{summary.get('visual_ok', '')}/{summary.get('selected_records', '')} records plotted in N/E/Z."
            )
            index += 1
            continue
        if line.startswith("| Milestone 3E.1 visual checks top PGA |"):
            out.append(
                "| Milestone 3E.1 visual checks top PGA | VALIDADO_CON_LIMITACIONES | "
                f"{summary.get('selected_records', '')} selected tras exclusion of restrictions recorded; "
                f"{summary.get('visual_ok', '')} OK; {summary.get('visual_failed_all_components', '')} FAILED_ALL_COMPONENTS; "
                "curves orden 4/6/8; f_lc/f_hc H5 and own anotados; "
                f"{summary.get('cutoff_components_ok', '')}/{summary.get('cutoff_components_total', '')} own cutoffs OK. |"
            )
            index += 1
            continue
        if line.startswith("### Visual checks top-100 Milestone 3E.1"):
            out.append("### Visual checks top-PGA restringidos Milestone 3E.1")
            index += 1
            continue
        if line.startswith("- Selection:"):
            out.append(
                f"- Selection: {summary.get('selected_records', '')} records elegibles of higher PGA tras excluir restrictions recorded."
            )
            index += 1
            continue
        if line.startswith("- Result:"):
            failed = int(_safe_float(summary.get("visual_failed_all_components", 0)))
            if failed:
                out.append(f"- Result: {summary.get('visual_ok', '')} OK, {failed} `FAILED_ALL_COMPONENTS`.")
            else:
                out.append(f"- Result: {summary.get('visual_ok', '')} OK, 0 `FAILED_ALL_COMPONENTS`.")
            index += 1
            continue
        if line.startswith("Estado of own cutoffs:"):
            out.append(line)
            out.append("")
            out.extend(_cutoff_count_table(cutoff_counts))
            index += 1
            while index < len(lines) and not lines[index].startswith("## Records"):
                index += 1
            continue
        if line.startswith("8. The own cutoffs is pudieron recomputar"):
            out.append(
                f"8. The own cutoffs is pudieron recomputar in {summary.get('cutoff_components_ok', '')}/{summary.get('cutoff_components_total', '')} components; donde failure `f_lc`, the plot keeps the cutoffs H5 and marks the status in `hito3e_visual_check_cutoffs.csv`."
            )
            index += 1
            continue
        out.append(line)
        index += 1
    path.write_text("\n".join(out) + "\n", encoding="utf-8")


def _update_validation_status(path: Path, summary: dict[str, Any]) -> None:
    if not path.exists():
        return
    text = path.read_text(encoding="utf-8")
    visual_line = (
        "- Visual checks top-PGA by PGA Mw>7 `Interface`/`Inslab`, excluding restrictions recorded: "
        f"{summary.get('visual_ok', '')}/{summary.get('selected_records', '')} OK, "
        "con curves orden 4/6/8 and markers `f_lc/f_hc` H5 versus own; "
        f"{summary.get('cutoff_components_ok', '')}/{summary.get('cutoff_components_total', '')} own cutoffs OK."
    )
    text = re.sub(
        r"- Visual checks top-(?:100|PGA) by PGA Mw>7 `Interface`/`Inslab`(?:, excluding restrictions (?:H5 critical|recorded))?: .+",
        visual_line,
        text,
    )
    text = text.replace("- `chRID000217`, that failure in N/E/Z.\n", "")
    path.write_text(text, encoding="utf-8")


def _summary_rows(
    records: list[dict[str, Any]],
    manifest_rows: list[dict[str, Any]],
    cutoff_rows: list[dict[str, Any]],
    dirs: dict[str, Path],
    elapsed_start: float,
) -> list[dict[str, Any]]:
    manifest = pd.DataFrame(manifest_rows)
    cutoffs = pd.DataFrame(cutoff_rows)
    visual_ok = int((manifest["visual_status"] == "OK").sum()) if not manifest.empty else 0
    visual_partial = int((manifest["visual_status"] == "PARTIAL").sum()) if not manifest.empty else 0
    visual_failed = int((manifest["visual_status"] == "FAILED_ALL_COMPONENTS").sum()) if not manifest.empty else 0
    cutoff_ok = int((cutoffs["own_cutoff_status"] == "OK").sum()) if not cutoffs.empty else 0
    return [
        {"metric": "selected_records", "value": len(records)},
        {"metric": "processing_orders", "value": "4;6;8"},
        {"metric": "cutoff_sources", "value": CUTOFF_SOURCES},
        {"metric": "visual_ok", "value": visual_ok},
        {"metric": "visual_partial", "value": visual_partial},
        {"metric": "visual_failed_all_components", "value": visual_failed},
        {"metric": "cutoff_components_total", "value": len(cutoff_rows)},
        {"metric": "cutoff_components_ok", "value": cutoff_ok},
        {"metric": "cutoff_components_failed", "value": len(cutoff_rows) - cutoff_ok},
        {"metric": "visual_png_files", "value": len(list(dirs["visual_png"].glob("*.png")))},
        {"metric": "visual_pdf_files", "value": len(list(dirs["visual_pdf"].glob("*.pdf")))},
        {"metric": "visual_csv_files", "value": len(list(dirs["visual_csv"].glob("*.csv")))},
        {"metric": "elapsed_s", "value": round(time.monotonic() - elapsed_start, 3)},
    ]


def _load_or_build_selection(
    args: argparse.Namespace,
    master: pd.DataFrame,
    out_dir: Path,
    selection_path: Path,
) -> pd.DataFrame:
    restriction_path = _project_path(args.restriction_list)
    additional_paths = [_project_path(path) for path in args.additional_restriction_list]
    restricted_records = load_restricted_records(
        [restriction_path, *additional_paths],
        allow_missing=args.allow_missing_restrictions,
    )
    if args.reuse_selection:
        selection = pd.read_csv(selection_path)
        restricted_ids = set(restricted_records["RecordID"].dropna().astype(str).str.strip())
        assert_no_restricted_record_ids(
            selection,
            restricted_ids,
            context=f"reused selection {selection_path}",
        )
        return selection

    selection, restricted_exclusions = _build_top_pga_selection(
        master,
        restricted_records,
        selection_size=args.selection_size,
        restriction_paths=[restriction_path, *additional_paths],
    )
    selection_path.parent.mkdir(parents=True, exist_ok=True)
    selection.to_csv(selection_path, index=False)
    restricted_exclusions.to_csv(out_dir / "hito3e_visual_check_restricted_exclusions.csv", index=False)
    _update_records_excluded_or_requires_review(out_dir, restricted_records)
    print(
        "Selection rebuilt: "
        f"{len(selection)} top-PGA records, "
        f"{len(restricted_exclusions)} restricted eligible records excluded."
    )
    return selection


def _build_top_pga_selection(
    master: pd.DataFrame,
    restricted_records: pd.DataFrame,
    *,
    selection_size: int,
    restriction_paths: list[Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = ["RecordID", "h5_path", "Mw", "TectonicType", "PGA_g_N", "PGA_g_E", "PGA_g_Z"]
    missing = [column for column in required if column not in master.columns]
    if missing:
        raise ValueError(f"master index missing required columns for top-PGA selection: {missing}")

    table = master.copy()
    if "EventDate" not in table.columns:
        event_dates = pd.to_datetime(table["EventID"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        table["EventDate"] = event_dates.dt.strftime("%Y-%m-%d").fillna("")
    for column in ["Mw", "PGA_g_N", "PGA_g_E", "PGA_g_Z"]:
        table[column] = pd.to_numeric(table[column], errors="coerce")
    table["_h5_exists"] = table["h5_path"].astype(str).map(lambda value: Path(value).exists())
    table["PGA_g_max"] = table[["PGA_g_N", "PGA_g_E", "PGA_g_Z"]].max(axis=1, skipna=True)
    table["PGA_max_direction"] = table[["PGA_g_N", "PGA_g_E", "PGA_g_Z"]].idxmax(axis=1).str.removeprefix("PGA_g_")
    universe = table[
        table["_h5_exists"]
        & table["Mw"].gt(7.0)
        & table["TectonicType"].astype(str).isin(["Interface", "Inslab"])
        & table["PGA_g_max"].notna()
    ].copy()
    universe = universe.sort_values(["PGA_g_max", "RecordID"], ascending=[False, True]).reset_index(drop=True)
    universe["pre_exclusion_rank"] = np.arange(1, len(universe) + 1)

    restriction_map = _restriction_map(restricted_records)
    restricted_ids = set(restriction_map)
    restricted_exclusions = universe[universe["RecordID"].astype(str).isin(restricted_ids)].copy()
    if not restricted_exclusions.empty:
        restricted_exclusions["restriction_source"] = ";".join(str(path) for path in restriction_paths)
        restricted_exclusions["restricted_components"] = restricted_exclusions["RecordID"].astype(str).map(
            lambda record_id: restriction_map[record_id]["components"]
        )
        restricted_exclusions["restriction_reason"] = restricted_exclusions["RecordID"].astype(str).map(
            lambda record_id: restriction_map[record_id]["reasons"]
        )

    eligible = universe[~universe["RecordID"].astype(str).isin(restricted_ids)].copy()
    selected = eligible.head(selection_size).copy().reset_index(drop=True)
    selected["selection_rank"] = np.arange(1, len(selected) + 1)
    selected["selection_universe"] = (
        "has_h5_true_and_exists;Mw_gt_7;TectonicType_Interface_or_Inslab;"
        "exclude_restricted_records;top_pga_by_max_PGA_g_NEZ"
    )
    selected["restriction_source"] = ";".join(str(path) for path in restriction_paths)
    selected["restricted_records_excluded_from_universe"] = int(len(restricted_exclusions))
    selected["selection_size_requested"] = int(selection_size)

    selection_columns = [
        "selection_rank",
        "pre_exclusion_rank",
        "RecordID",
        "EventID",
        "EventDate",
        "StationID",
        "TectonicType",
        "Mw",
        "PGA_g_max",
        "PGA_max_direction",
        "PGA_g_N",
        "PGA_g_E",
        "PGA_g_Z",
        "h5_path",
        "selection_universe",
        "restriction_source",
        "restricted_records_excluded_from_universe",
        "selection_size_requested",
    ]
    exclusion_columns = [
        "pre_exclusion_rank",
        "RecordID",
        "EventID",
        "EventDate",
        "StationID",
        "TectonicType",
        "Mw",
        "PGA_g_max",
        "PGA_max_direction",
        "PGA_g_N",
        "PGA_g_E",
        "PGA_g_Z",
        "h5_path",
        "restriction_source",
        "restricted_components",
        "restriction_reason",
    ]
    return selected[selection_columns], restricted_exclusions[exclusion_columns] if not restricted_exclusions.empty else pd.DataFrame(columns=exclusion_columns)


def _load_all_restricted_records(paths: list[Path], *, allow_missing: bool) -> pd.DataFrame:
    frames = [_load_restricted_records(path, allow_missing=allow_missing) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=["RecordID", "component", "que_falta_o_failure", "restriction_file"])
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def _load_restricted_records(path: Path, *, allow_missing: bool) -> pd.DataFrame:
    if not path.exists():
        if allow_missing:
            return pd.DataFrame(columns=["RecordID", "component", "que_falta_o_failure", "restriction_file"])
        raise FileNotFoundError(
            f"Restriction list not found: {path}. Run scripts/diagnostics/42_audit_h5_inconsistency_inventory.py first "
            "or pass --allow-missing-restrictions explicitly."
        )
    restrictions = pd.read_csv(path, low_memory=False)
    if "RecordID" not in restrictions.columns:
        raise ValueError(f"Restriction list must contain RecordID: {path}")
    restrictions = restrictions.copy()
    restrictions["restriction_file"] = str(path)
    return restrictions


def _restriction_map(restricted_records: pd.DataFrame) -> dict[str, dict[str, str]]:
    if restricted_records.empty:
        return {}
    records: dict[str, dict[str, str]] = {}
    for record_id, group in restricted_records.groupby("RecordID", dropna=False):
        components = ";".join(_components_from_group(group)) or "record"
        reason_column = _restriction_reason_column(group)
        reasons = "; ".join(_unique_text(group.get(reason_column, pd.Series(dtype=str)).astype(str)))
        if "restriction_file" in group.columns:
            sources = "; ".join(_unique_text(group["restriction_file"].astype(str)))
            reasons = f"{reasons}; sources={sources}" if reasons else f"sources={sources}"
        records[str(record_id)] = {"components": components, "reasons": reasons}
    return records


def _components_from_group(group: pd.DataFrame) -> list[str]:
    values: list[str] = []
    for value in group.get("component", pd.Series(dtype=str)).astype(str):
        for part in value.split(";"):
            text = part.strip()
            if text and text.lower() != "nan":
                values.append(text)
    ordered = [component for component in COMPONENTS if component in set(values)]
    extras = sorted(value for value in set(values) if value not in set(COMPONENTS))
    return ordered + extras


def _restriction_reason_column(group: pd.DataFrame) -> str:
    for column in ["que_falta_o_failure", "evidence", "missing_or_invalid_items", "category", "status"]:
        if column in group.columns:
            return column
    return "RecordID"


def _update_records_excluded_or_requires_review(out_dir: Path, restricted_records: pd.DataFrame) -> None:
    if restricted_records.empty:
        return
    path = out_dir / "hito3e_records_excluded_or_requires_review.csv"
    columns = ["source", "RecordID", "component", "status", "category", "evidence", "action_for_hito4a"]
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    if "source" in existing.columns:
        existing = existing[existing["source"].astype(str).ne("h5_cutoff_blocking_cases")].copy()

    rows: list[dict[str, Any]] = []
    for record_id, group in restricted_records.groupby("RecordID", dropna=False):
        components = ";".join(sorted(group.get("component", pd.Series(dtype=str)).astype(str).unique()))
        reason_column = "que_falta_o_failure" if "que_falta_o_failure" in group.columns else "missing_or_invalid_items"
        evidence = "; ".join(_unique_text(group.get(reason_column, pd.Series(dtype=str)).astype(str)))
        rows.append(
            {
                "source": "h5_cutoff_blocking_cases",
                "RecordID": record_id,
                "component": components,
                "status": "excluded",
                "category": "h5_restricted_cutoff_blocker",
                "evidence": evidence,
                "action_for_hito4a": "exclude_from_top_pga_workflow_until_data_or_policy_fix",
            }
        )
    updated = pd.concat([existing[columns], pd.DataFrame(rows, columns=columns)], ignore_index=True)
    updated.to_csv(path, index=False)


def _sync_visual_failures_in_exclusions(out_dir: Path, manifest: pd.DataFrame) -> None:
    path = out_dir / "hito3e_records_excluded_or_requires_review.csv"
    columns = ["source", "RecordID", "component", "status", "category", "evidence", "action_for_hito4a"]
    existing = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=columns)
    if "source" in existing.columns:
        existing = existing[existing["source"].astype(str).ne("hito3e1_visual_check_top_pga")].copy()
        existing = existing[existing["source"].astype(str).ne("hito3e1_visual_check_top100")].copy()

    rows: list[dict[str, Any]] = []
    if not manifest.empty and "visual_status" in manifest.columns:
        failed = manifest[manifest["visual_status"].astype(str).ne("OK")]
        for row in failed.itertuples(index=False):
            components = []
            for component in COMPONENTS:
                status = str(getattr(row, f"{component}_status", ""))
                if status != "APPLIED_ORDERS_4_6_8":
                    components.append(component)
            rows.append(
                {
                    "source": "hito3e1_visual_check_top_pga",
                    "RecordID": getattr(row, "RecordID"),
                    "component": ";".join(components) if components else "N;E;Z",
                    "status": getattr(row, "visual_status"),
                    "category": "visual_check_failure",
                    "evidence": f"components_plotted={getattr(row, 'components_plotted', '')}; rank={getattr(row, 'selection_rank', '')}",
                    "action_for_hito4a": "exclude_or_fix_before_use",
                }
            )
    updated = pd.concat([existing[columns], pd.DataFrame(rows, columns=columns)], ignore_index=True)
    updated.to_csv(path, index=False)


def _unique_text(values: Any) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in values:
        text = str(value)
        if text and text.lower() != "nan" and text not in seen:
            seen.add(text)
            unique.append(text)
    return unique


def _selection_path(value: str | None, out_dir: Path) -> Path:
    if value is None:
        return out_dir / "hito3e_visual_check_selection.csv"
    return _project_path(value)


def _merge_selection_with_master(selection: pd.DataFrame, master: pd.DataFrame) -> list[dict[str, Any]]:
    master_lookup = {str(row["RecordID"]): row.to_dict() for _, row in master.iterrows()}
    records = []
    for _, row in selection.iterrows():
        record_id = str(row.get("RecordID", ""))
        merged = dict(master_lookup.get(record_id, {}))
        merged.update(row.to_dict())
        records.append(merged)
    return records


def _visual_dirs(out_dir: Path) -> dict[str, Path]:
    root = out_dir / "figures" / "visual_check"
    dirs = {
        "visual_png": root / "png",
        "visual_pdf": root / "pdf",
        "visual_csv": root / "csv",
    }
    for directory in dirs.values():
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _clean_visual_dirs(dirs: dict[str, Path], out_dir: Path) -> None:
    visual_root = (out_dir / "figures" / "visual_check").resolve()
    for directory in dirs.values():
        resolved = directory.resolve()
        if visual_root != resolved and visual_root not in resolved.parents:
            raise ValueError(f"Refusing to clean outside visual_check: {resolved}")
        for path in resolved.glob("*"):
            if path.is_file():
                path.unlink()


def _manifest_row(
    record: dict[str, Any],
    label: str,
    visual_status: str,
    components_plotted: int,
    component_status: dict[str, str],
    cutoff_status: dict[str, str],
    record_start: float,
    dirs: dict[str, Path],
) -> dict[str, Any]:
    record_id = str(record.get("RecordID", ""))
    base = dirs["visual_png"] / f"{record_id}_{label}"
    return {
        "RecordID": record_id,
        "selection_rank": _safe_float(record.get("selection_rank")),
        "EventDate": record.get("EventDate", ""),
        "StationID": record.get("StationID", ""),
        "Mw": _safe_float(record.get("Mw")),
        "TectonicType": record.get("TectonicType", ""),
        "PGA_g_max": _safe_float(record.get("PGA_g_max")),
        "PGA_max_direction": record.get("PGA_max_direction", ""),
        "label": label,
        "processing_orders": "4;6;8",
        "cutoff_sources": CUTOFF_SOURCES,
        "visual_status": visual_status,
        "components_plotted": components_plotted,
        "component_status_N": component_status.get("N", ""),
        "component_status_E": component_status.get("E", ""),
        "component_status_Z": component_status.get("Z", ""),
        "cutoff_status_N": cutoff_status.get("N", ""),
        "cutoff_status_E": cutoff_status.get("E", ""),
        "cutoff_status_Z": cutoff_status.get("Z", ""),
        "waveforms_png": str(base.with_name(base.name + "_waveforms.png")),
        "fas_png": str(base.with_name(base.name + "_fas.png")),
        "spectrum_png": str(base.with_name(base.name + "_spectrum.png")),
        "elapsed_s": round(time.monotonic() - record_start, 3),
    }


def _failure_row(record_id: str, component: str, filter_order: int | str, stage: str, error: str) -> dict[str, Any]:
    return {
        "RecordID": record_id,
        "component": component,
        "filter_order": filter_order,
        "stage": stage,
        "error": error,
    }


def _component_failure_status(available_orders: list[int]) -> str:
    if not available_orders:
        return "FAILED_ALL_ORDERS"
    return "PARTIAL_ORDERS_" + "_".join(str(order) for order in available_orders)


def _config_with_filter_order(config: dict[str, Any], order: int) -> dict[str, Any]:
    updated = deepcopy(config)
    updated.setdefault("processing", {}).setdefault("filter", {})["order"] = int(order)
    return updated


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = config.get("defaults", {})
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = defaults.get("flatfiles", {}).get("component_labels", ["N", "E", "Z"])
    h5_config["signal_units_assumed"] = defaults.get("diagnostics", {}).get(
        "signal_units_assumed",
        {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    )
    return h5_config


def _convert_raw_acc(
    raw_vals: np.ndarray,
    ref_vals: np.ndarray,
    flatfile_data: dict[str, Any] | None,
    component: str,
) -> tuple[np.ndarray, str]:
    raw_absmax = float(np.nanmax(np.abs(raw_vals))) if raw_vals.size else math.nan
    ref_absmax = float(np.nanmax(np.abs(ref_vals))) if ref_vals.size else math.nan
    ratio_raw_ref = raw_absmax / ref_absmax if np.isfinite(ref_absmax) and ref_absmax > 0 else 1.0
    flat_pga_comp = float((flatfile_data or {}).get(f"PGA_{component}") or 0.0)
    if ratio_raw_ref < 0.05:
        return raw_vals * GRAVITY_SI, "g"
    if np.isfinite(ref_absmax) and ref_absmax > 0 and flat_pga_comp > 0:
        rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
        rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
        if rel_mps2 < rel_cmps2:
            return raw_vals, "m/s2"
    return raw_vals / 100.0, "cm/s2"


def _convert_reference_acc(ref_vals: np.ndarray, flatfile_data: dict[str, Any] | None, component: str) -> np.ndarray:
    ref_absmax = float(np.nanmax(np.abs(ref_vals))) if ref_vals.size else math.nan
    flat_pga = float((flatfile_data or {}).get(f"PGA_{component}") or 0.0)
    if np.isfinite(ref_absmax) and ref_absmax > 0 and flat_pga > 0:
        rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga) / flat_pga
        rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga) / flat_pga
        return ref_vals if rel_mps2 < rel_cmps2 else ref_vals / 100.0
    return ref_vals / 100.0


def _time_seconds(time_values: np.ndarray, dt_h5: float) -> np.ndarray:
    if time_values.size < 2:
        return time_values
    median_dt = float(np.nanmedian(np.diff(time_values)))
    if np.isfinite(dt_h5) and dt_h5 > 0 and np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time_values * dt_h5
    return time_values


def _add_rebased_h5_markers(ax: plt.Axes, record: dict[str, Any]) -> None:
    noise_start = _safe_float(record.get("NoiseStart_h5"))
    if not np.isfinite(noise_start):
        return
    markers = [
        ("P", "tP_rec_h5", "#555555"),
        ("S", "tS_rec_h5", "#984ea3"),
        ("S_end", "S_end_h5", "#ff7f00"),
        ("CodaEnd", "CodaEnd_h5", "#a65628"),
    ]
    xmin, xmax = ax.get_xlim()
    for label, field, color in markers:
        value = _safe_float(record.get(field)) - noise_start
        if np.isfinite(value) and xmin <= value <= xmax:
            ax.axvline(value, color=color, lw=0.5, alpha=0.45)
            ax.text(value, 0.97, label, transform=ax.get_xaxis_transform(), rotation=90, fontsize=6, va="top")


def _add_cutoff_text(ax: plt.Axes, row: dict[str, Any]) -> None:
    if not row:
        return
    text = (
        f"H5 flc/fhc: {_fmt(row.get('f_lc_h5_hz'))}/{_fmt(row.get('f_hc_h5_hz'))} Hz\n"
        f"Own flc/fhc: {_fmt(row.get('f_lc_ours_hz'))}/{_fmt(row.get('f_hc_ours_hz'))} Hz\n"
        f"Own status: {row.get('own_cutoff_status', '')}"
    )
    ax.text(
        0.02,
        0.96,
        text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6,
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "#bbbbbb", "linewidth": 0.5},
    )


def _cutoff_markers(row: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {"label": "f_lc H5", "freq": row.get("f_lc_h5_hz"), "color": "#d62728", "ls": "--"},
        {"label": "f_hc H5", "freq": row.get("f_hc_h5_hz"), "color": "#9467bd", "ls": "--"},
        {"label": "f_lc mio (SNR)", "freq": row.get("f_lc_ours_hz"), "color": "#8c564b", "ls": ":"},
        {"label": "f_hc mio (0.8 Nyq)", "freq": row.get("f_hc_ours_hz"), "color": "#e377c2", "ls": ":"},
    ]


def _order_style(order: int) -> dict[str, Any]:
    styles = {
        4: {"color": "#1f77b4", "ls": "-", "lw": 0.85, "label": "Filtering orden 4"},
        6: {"color": "#2ca02c", "ls": "--", "lw": 0.85, "label": "Filtering orden 6"},
        8: {"color": "#111111", "ls": "-.", "lw": 0.9, "label": "Filtering orden 8"},
    }
    return styles[int(order)]


def _fas_row(
    record: dict[str, Any],
    component: str,
    curve: str,
    filter_order: int | str,
    freq_hz: float,
    fas: float,
    row_type: str,
) -> dict[str, Any]:
    return {
        "RecordID": record.get("RecordID", ""),
        "component": component,
        "curve": curve,
        "filter_order": filter_order,
        "freq_hz": float(freq_hz) if np.isfinite(freq_hz) else math.nan,
        "fas": float(fas) if np.isfinite(fas) else math.nan,
        "row_type": row_type,
    }


def _spectrum_row(
    record: dict[str, Any],
    component: str,
    period_s: float,
    curve: str,
    filter_order: int | str,
    psa_reported_g: float,
    psa_g: float,
    row_type: str,
    cutoff_freq_hz: float = math.nan,
) -> dict[str, Any]:
    return {
        "RecordID": record.get("RecordID", ""),
        "component": component,
        "period_s": float(period_s) if np.isfinite(period_s) else math.nan,
        "curve": curve,
        "filter_order": filter_order,
        "psa_reported_g": float(psa_reported_g) if np.isfinite(psa_reported_g) else math.nan,
        "psa_g": float(psa_g) if np.isfinite(psa_g) else math.nan,
        "row_type": row_type,
        "cutoff_freq_hz": float(cutoff_freq_hz) if np.isfinite(cutoff_freq_hz) else math.nan,
    }


def _cutoff_count_table(counts: dict[str, int]) -> list[str]:
    rows = ["| own_cutoff_status | n_components |", "|---|---:|"]
    for status, count in sorted(counts.items(), key=lambda item: (-item[1], item[0])):
        rows.append(f"| {status} | {count} |")
    rows.append("")
    return rows


def _save_visual_fig(fig: plt.Figure, dirs: dict[str, Path], stem: str) -> None:
    fig.savefig(dirs["visual_png"] / f"{stem}.png", dpi=160, bbox_inches="tight")
    fig.savefig(dirs["visual_pdf"] / f"{stem}.pdf", dpi=160, bbox_inches="tight")
    plt.close(fig)


def _visual_label(record: dict[str, Any]) -> str:
    mw = _safe_float(record.get("Mw"))
    mw_label = f"mw{mw:.2f}".replace(".", "p") if np.isfinite(mw) else "mwNA"
    event_date = str(record.get("EventDate", "")).split()[0]
    station = _safe_token(record.get("StationID", ""))
    return f"{mw_label}_date{event_date}_est{station}_dirNEZ"


def _safe_token(value: Any) -> str:
    text = str(value)
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in text)


def _fmt(value: Any) -> str:
    number = _safe_float(value)
    return f"{number:.4g}" if np.isfinite(number) else "NA"


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
