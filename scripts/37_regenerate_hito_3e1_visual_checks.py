"""Regenerate Hito 3E.1 visual checks and cutoff tables."""

from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from efecto_filtrado.config import save_effective_config
from efecto_filtrado.io.flatfiles import load_all_flatfiles
from efecto_filtrado.io.h5_reader import read_all_available_signals
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.processing.process_bastias_single import compute_fhc_from_dt, process_single_h5_bastias
from efecto_filtrado.processing.response_spectra import compute_pseudo_spectral_acceleration
from efecto_filtrado.replication.database_replication_comparison import build_lag_corrected_candidate_from_arrays
from efecto_filtrado.replication.flatfile_intensity_mapping import extract_flatfile_intensities_for_record


COMPONENTS = ("N", "E", "Z")
FILTER_ORDERS = (4, 6, 8)
GRAVITY_SI = 9.80665
OUTPUT_DIR = "outputs/19_hito_3e_validation_closure"
CUTOFF_SOURCES = "h5_reported;snr_recomputed_ko_b20_min_0.02;0.8_nyquist"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenera visual checks Hito 3E.1.")
    parser.add_argument("--selection", default=f"{OUTPUT_DIR}/hito3e_visual_check_selection.csv")
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--max-records", type=int, default=None)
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

    selection = pd.read_csv(_project_path(args.selection))
    if args.max_records is not None:
        selection = selection.head(args.max_records).copy()
    master = pd.read_csv(_project_path(args.master_index), low_memory=False)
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
        input_paths=[_project_path(args.selection), _project_path(args.master_index)],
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
                ax.set_xlabel("Tiempo H5 procesado (s)" if row_index == 2 else "")
                for time_value, value in zip(candidate["time"][::10], values[::10]):
                    csv_rows.append(
                        {
                            "RecordID": record.get("RecordID", ""),
                            "component": component,
                            "signal": signal_name,
                            "curve": f"recalculado_orden_{order}",
                            "filter_order": order,
                            "time_s": float(time_value),
                            "value": float(value),
                        }
                    )
        _add_cutoff_text(axes[0, col], cutoff_lookup.get(component, {}))
        axes[0, col].legend(fontsize=6)
    stem = f"{record.get('RecordID', '')}_{label}_waveforms"
    fig.suptitle(f"{record.get('RecordID', '')} ({label}) - Acc/Vel/Dis orden 4, 6 y 8", fontsize=10)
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
                csv_rows.append(_fas_row(record, component, f"recalculado_orden_{order}", order, freq_value, fas_value, "fas_curve"))
        ref_key = f"processed_{component}_acc"
        if ref_key in signals:
            ref_time = _time_seconds(np.asarray(signals[ref_key]["time"], dtype=float), dt_h5)
            ref_acc = _convert_reference_acc(np.asarray(signals[ref_key]["values"], dtype=float), flatfile_data, component)
            try:
                ref_freq, ref_fas = compute_fas(ref_time, ref_acc, taper="hann")
                ref_mask = (ref_freq > 0.01) & (ref_freq <= 100.0)
                ax.loglog(ref_freq[ref_mask], ref_fas[ref_mask], lw=0.8, color="#ff7f0e", alpha=0.75, label="H5 procesado")
                for freq_value, fas_value in zip(ref_freq[ref_mask][::5], ref_fas[ref_mask][::5]):
                    csv_rows.append(_fas_row(record, component, "h5_procesado", "", freq_value, fas_value, "fas_curve"))
            except Exception:  # noqa: BLE001
                pass
        for marker in _cutoff_markers(cutoff_lookup.get(component, {})):
            value = _safe_float(marker["freq"])
            if np.isfinite(value) and value > 0:
                ax.axvline(value, color=marker["color"], ls=marker["ls"], lw=0.9, alpha=0.85, label=marker["label"])
                csv_rows.append(_fas_row(record, component, marker["label"], "", value, math.nan, "cutoff_marker"))
        ax.set_title(f"Comp {component}", fontsize=9)
        ax.set_xlabel("Frecuencia (Hz)")
        if index == 0:
            ax.set_ylabel("FAS")
        ax.legend(fontsize=6)
    stem = f"{record.get('RecordID', '')}_{label}_fas"
    fig.suptitle(f"{record.get('RecordID', '')} ({label}) - FAS y cutoffs H5 vs propios", fontsize=10)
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
            ax.set_title(f"Comp {component} - sin datos")
            continue
        flat_psa = flatfile_data.get(f"PSa_{component}")
        if flat_psa is not None and len(flat_psa) == len(period_arr):
            ax.loglog(period_arr, flat_psa, lw=1.3, color="#ff7f0e", label="Base de datos")
            for period, reported in zip(period_arr, flat_psa):
                csv_rows.append(_spectrum_row(record, component, period, "base_datos", "", reported, reported, "spectrum_curve"))
        for order in FILTER_ORDERS:
            candidate = candidates_by_order[order][component]
            psa = compute_pseudo_spectral_acceleration(candidate["time"], candidate["acc"], period_arr, damping=0.05) / GRAVITY_SI
            style = _order_style(order)
            ax.loglog(period_arr, psa, lw=style["lw"], color=style["color"], ls=style["ls"], label=style["label"])
            reported_values = flat_psa if flat_psa is not None and len(flat_psa) == len(period_arr) else [math.nan] * len(period_arr)
            for period, reported, recomputed in zip(period_arr, reported_values, psa):
                csv_rows.append(
                    _spectrum_row(record, component, period, f"recalculado_orden_{order}", order, reported, recomputed, "spectrum_curve")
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
        ax.set_xlabel("Periodo (s)")
        if index == 0:
            ax.set_ylabel("PSa (g)")
        ax.legend(fontsize=6)
    stem = f"{record.get('RecordID', '')}_{label}_spectrum"
    fig.suptitle(f"{record.get('RecordID', '')} ({label}) - PSa y T=1/f", fontsize=10)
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


def _write_readme(out_dir: Path, summary: dict[str, Any]) -> None:
    text = "\n".join(
        [
            "# Output 19 — Hito 3E.1 validation closure",
            "",
            "Cierre formal de validación escalada de Hito 3 y preparación condicionada de Hito 4A / capa Damiani.",
            "",
            "## Contenido",
            "",
            "- Reportes mínimos: `hito3e_closure_report.md`, `hito3e_validation_status.md`, `hito3e_hito4_prerequisites.md`.",
            "- Tablas mínimas: `hito3e_open_issues.csv`, `hito3e_methodological_decisions.csv`.",
            "- Tablas auxiliares: selección visual top-100, manifest, fallos, cutoffs H5 vs propios, exclusiones/revisión y evidencia.",
            (
                "- Figuras: `figures/visual_check/png|pdf|csv/` con waveforms, FAS y espectros para los "
                f"{summary.get('selected_records', '')} registros top PGA elegibles; "
                f"{summary.get('visual_ok', '')} completos, {summary.get('visual_failed_all_components', '')} fallido(s). "
                "Las curvas incorporan filtrados orden 4, 6 y 8; FAS incluye H5 procesado y espectros incluyen base de datos. "
                "FAS y espectros muestran además `f_lc/f_hc` H5 y propios; waveforms incluyen los valores en cajas de texto por componente."
            ),
            "",
            "## Selección visual",
            "",
            "Universo: H5 existente, Mw>7, `TectonicType` `Interface` o `Inslab`. Ranking por `PGA_g_max=max(PGA_g_N,PGA_g_E,PGA_g_Z)`. Los nombres de figuras incluyen magnitud, fecha, estación y dirección `dirNEZ`.",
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
        if line.startswith("- Resultado:"):
            out.append(
                f"- Resultado: {summary.get('visual_ok', '')} OK, {summary.get('visual_failed_all_components', '')} `FAILED_ALL_COMPONENTS` (`chRID000217`)."
            )
            index += 1
            continue
        if line.startswith("Estado de cutoffs propios:"):
            out.append(line)
            out.append("")
            out.extend(_cutoff_count_table(cutoff_counts))
            index += 1
            while index < len(lines) and not lines[index].startswith("## Registros"):
                index += 1
            continue
        if line.startswith("8. Los cutoffs propios se pudieron recomputar"):
            out.append(
                f"8. Los cutoffs propios se pudieron recomputar en {summary.get('cutoff_components_ok', '')}/{summary.get('cutoff_components_total', '')} componentes; donde falla `f_lc`, el gráfico conserva los cutoffs H5 y marca el estado en `hito3e_visual_check_cutoffs.csv`."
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
    text = text.replace("99/100", f"{summary.get('visual_ok', '')}/{summary.get('selected_records', '')}")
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
        4: {"color": "#1f77b4", "ls": "-", "lw": 0.85, "label": "Filtrado orden 4"},
        6: {"color": "#2ca02c", "ls": "--", "lw": 0.85, "label": "Filtrado orden 6"},
        8: {"color": "#111111", "ls": "-.", "lw": 0.9, "label": "Filtrado orden 8"},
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
    return f"{mw_label}_fecha{event_date}_est{station}_dirNEZ"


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
