"""Milestone 3E: compliance matrix using H5 arrival/window metadata.

Outputs: outputs/18_hito_3e_h5_arrival_compliance/
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io.h5_reader import read_all_available_signals
from filtering_effect.processing.arrivals import (
    classify_late_trigger_from_arias,
    resolve_h5_arrival_windows,
    select_taper_from_trigger,
)


COMPONENTS = ("N", "E", "Z")
OUTPUT_COLUMNS_COMPONENT = [
    "RecordID",
    "component",
    "processing_status",
    "arrival_status",
    "arrival_source",
    "window_source",
    "NoiseStart_h5",
    "tP_rec_h5",
    "tS_rec_h5",
    "S_end_h5",
    "CodaStart_h5",
    "CodaEnd_h5",
    "P_duration_h5",
    "S_duration_h5",
    "noise_duration_h5",
    "coda_duration_h5",
    "filter_source_database_validation_h5",
    "filter_source_methodological_2026",
    "f_lc_h5",
    "f_hc_h5",
    "flc_source_database_validation_h5",
    "flc_source_methodological_2026",
    "fhc_source_database_validation_h5",
    "fhc_source_methodological_2026",
    "fhc_methodological_2026_hz",
    "T_usable_h5_s",
    "late_trigger_status",
    "late_trigger_ratio",
    "late_trigger_threshold",
    "taper_policy",
    "padding_mode",
    "padding_seconds",
    "trace_scope_database_validation_h5",
    "trace_scope_methodological_2026",
    "database_time_common_enabled",
    "notes",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Milestone 3E: compliance matrix with arrivals H5.")
    parser.add_argument("--pilot-manifest", default="outputs/14_hito_3b_pilot_100_records/hito3b_record_manifest.csv")
    parser.add_argument("--master-index", default="data/index/master_record_index.csv")
    parser.add_argument("--pilot-spectral", default="outputs/14_hito_3b_pilot_100_records/hito3b_spectral_comparison_all.csv")
    parser.add_argument("--output-dir", default="outputs/18_hito_3e_h5_arrival_compliance")
    parser.add_argument("--max-records", type=int, default=None)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    out_dir = _project_path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = _load_records(_project_path(args.pilot_manifest), _project_path(args.master_index), args.max_records)
    arrival_df, component_df = build_h5_arrival_compliance(records, config)
    periods = _load_current_periods(_project_path(args.pilot_spectral))
    compliance_df = build_compliance_matrix(arrival_df, component_df, config, periods)

    arrival_df.to_csv(out_dir / "hito3e_arrival_window_summary.csv", index=False)
    component_df.to_csv(out_dir / "hito3e_component_traceability.csv", index=False)
    compliance_df.to_csv(out_dir / "hito3e_compliance_matrix.csv", index=False)
    _write_report(out_dir / "hito3e_scope_and_compliance_report.md", arrival_df, component_df, compliance_df, config, periods)
    _write_readme(out_dir / "README.md")
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(records),
        input_paths=[
            _project_path(args.pilot_manifest),
            _project_path(args.master_index),
            _project_path(args.pilot_spectral),
        ],
    )
    print(f"Wrote Milestone 3E outputs to {out_dir}")


def build_h5_arrival_compliance(records: pd.DataFrame, config: dict[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    h5_config = _h5_config(config)
    arrival_rows: list[dict[str, Any]] = []
    component_rows: list[dict[str, Any]] = []
    for record in records.to_dict(orient="records"):
        record_id = str(record.get("RecordID", ""))
        processing_status = str(record.get("processing_status", ""))
        try:
            arrivals = resolve_h5_arrival_windows(record)
            arrival_status = arrivals.status
            arrival_error = ""
            arrival_values = arrivals.as_dict()
        except ValueError as exc:
            arrival_status = "INVALID_H5_ARRIVAL_WINDOWS"
            arrival_error = str(exc)
            arrival_values = {}

        arrival_rows.append(_arrival_summary_row(record, arrival_status, arrival_error, arrival_values))
        signals, signal_error = _read_record_signals(record, h5_config)
        for component in COMPONENTS:
            component_rows.append(
                _component_trace_row(
                    record,
                    component,
                    processing_status,
                    arrival_status,
                    arrival_error,
                    arrival_values,
                    signals,
                    signal_error,
                    config,
                )
            )
        print(f"Processed traceability for {record_id}")
    component_df = pd.DataFrame(component_rows).reindex(columns=OUTPUT_COLUMNS_COMPONENT)
    return pd.DataFrame(arrival_rows), component_df


def build_compliance_matrix(
    arrival_df: pd.DataFrame,
    component_df: pd.DataFrame,
    config: dict[str, Any],
    periods: list[float],
) -> pd.DataFrame:
    n_records = len(arrival_df)
    n_components = len(component_df)
    arrival_ok = _count_equal(arrival_df, "arrival_status", "OK")
    trigger_valid = int(component_df["late_trigger_status"].isin(["LATE_TRIGGER", "ON_TIME_TRIGGER"]).sum())
    filter_complete = int(
        (
            pd.to_numeric(component_df["f_lc_h5"], errors="coerce").notna()
            & pd.to_numeric(component_df["f_hc_h5"], errors="coerce").notna()
        ).sum()
    )
    late_trigger_count = _count_equal(component_df, "late_trigger_status", "LATE_TRIGGER")
    config_modes = config["processing"].get("pipeline_modes", {})
    database_mode = config_modes.get("database_validation_h5", {})
    methodological_mode = config_modes.get("methodological_replication_2026", {})
    rows = [
        _matrix_row("P0", "P0.1", "Archivar methodology complete Bastias 2026 and BM16", "Do not descarga ni copia bibliography in esta run.", "BLOCKED_EXTERNAL_SOURCE", "There are no files methodological new in the output 18.", "Archivar PDFs/sections authorized localmente before declarar replication exact."),
        _matrix_row("P0", "P0.2", "Seforr pipelines methodological_replication and database_validation_h5", "Contratos declarados in config and report.", "OK", f"database_validation_h5={database_mode.get('filter_source')}; methodological_replication_2026={methodological_mode.get('filter_source')}.", "Usar the modo explicit in scripts futuros."),
        _matrix_row("P0", "P0.3", "Declarar alcance of records analog", "Do not include rules new of inclusion analogic.", "PARTIAL", "The report declara that the alcance operativo sigue condicionado by metadata available.", "Add bandera analog/digital if there is in flatfile or H5."),
        _matrix_row("P0", "P0.4", "Keep RotD outside of the milestone if sigue the instruction active", "RotD queda outside of Milestone 3E.", "EXCLUDED_BY_SCOPE", f"rotd_enabled={methodological_mode.get('rotd_enabled')}.", "Reopen only with explicit instruction."),
        _matrix_row("P1", "P1.1", "Implementar arrivals P/S 2026", "It usa H5 como source of arrivals P/S and windows, without Kalkan/PhasePApy.", _ok_if(arrival_ok == n_records), f"{arrival_ok}/{n_records} records with windows H5 valid.", "Keep etiqueta of validation H5; not declarar estimation 2026 external."),
        _matrix_row("P1", "P1.2", "Clasificar late-trigger with Arias D00-05/D05-95 < 0.05 and conectar taper", "It calcula classification by component and is persiste taper_policy.", _ok_if(trigger_valid == n_components, partial="PARTIAL"), f"{trigger_valid}/{n_components} components clasificados; late={late_trigger_count}.", "Conectar taper_policy to the core if is decide reprocess signals with esta rule."),
        _matrix_row("P1", "P1.3", "Convertir windows BM16 in parte of the pipeline methodological", "The path 3E usa windows H5 como proxy operativo of BM16.", "PARTIAL", f"{arrival_ok}/{n_records} records hasn Noise/P/S/Coda H5 valid.", "Implementar reconstruction BM16 independing when the norma complete is archivada."),
        _matrix_row("P1", "P1.4", "Fijar fhc=0.8*fNyquist in path 2026", "The policy methodological_replication_2026 usa 0.8_nyquist; database_validation_h5 keeps H5.", "OK", f"high_cut_source={methodological_mode.get('high_cut_source')}.", "Appliesr only in scripts of replication methodological, not in validation H5."),
        _matrix_row("P1", "P1.5", "Garantizar flc by component from SNR KO b=20 with minimum 0.02 Hz and source registrada", "The policy methodological queda configureda; the validation H5 registra source H5.", "PARTIAL", f"{filter_complete}/{n_components} components with flc/fhc H5 traced; KO b={config['processing'].get('snr', {}).get('konno_ohmachi_b')}.", "Emitir flc recomputado in una ra methodological separate."),
        _matrix_row("P2", "P2.1", "Test equivalence Butterworth acausal 4 polos against reference", "Does not add implementstion external of reference.", "PARTIAL", "Tests exist of response high-pass/low-pass, not equivalence standard.", "Compare against implementstion MATLAB/BM16 when is available."),
        _matrix_row("P2", "P2.2", "Documentar taper and zero padding", "It persisten taper_policy, padding_mode and padding_seconds by component.", "OK", f"{n_components} rows in hito3e_component_traceability.csv.", "Completer porcentaje/forma exact to the cerrar norma."),
        _matrix_row("P2", "P2.3", "Reauditar baseline, velocity and displacement with H5 vel/dis", "Do not reaudita because H5 vel/dis son placeholders in parte of the pilot.", "BLOCKED_DATA_LIMITATION", "Milestones previos ya registran placeholders of vel/dis H5.", "Usar only records with vel/dis H5 valid or compare against signals processeds externals."),
        _matrix_row("P2", "P2.4", "Centralizar integration trapezoidal or reemplazarla", "The integration trapezoidal sigue centralizada in kernels existing.", "OK", "config integration.method=cumulative_trapezoid; intensities use np.trapezoid.", "Cambiar only if the implementstion original exige otro method."),
        _matrix_row("P3", "P3.1", "Persistir flc/fhc/T_usable/trigger/taper/padding/source of windows", "It genera traceability by component.", "OK", "hito3e_component_traceability.csv.", "Consumir esta tabla como contrato minimum in nexts runs."),
        _matrix_row("P3", "P3.2", "Add orientation instrumental to metadata e inventories", "Do not found orientation instrumental normalized in this flow.", "BLOCKED_DATA_LIMITATION", "Does not add column of orientation to the index master.", "Locate source of orientation before classify component_orientation."),
        _matrix_row("P3", "P3.3", "Fijar grid of 27 periods 2026 in configuration/test", "The grid observed current has periods different.", "PARTIAL", f"Periods detectados in pilot: {len(periods)}.", "Confirmar the 27 periods 2026 and addinglos to config/tests."),
        _matrix_row("P3", "P3.4", "Add duration bracketed only if needed", "Does not add bracketed duration.", "EXCLUDED_PENDING_CONFIRMATION", "There are no confirmation standard in esta run.", "Add only tras confirmation documental."),
        _matrix_row("P3", "P3.5", "Add tests e2e against use of filters H5 in replication methodological", "It adds tests of contrato of modo for not usar filters H5 in methodological_replication_2026.", "OK", "tests/validation/test_pipeline_mode_contracts.py.", "Extender to e2e with data reales when exista script methodological completo."),
    ]
    return pd.DataFrame(rows)


def _load_records(pilot_manifest_path: Path, master_index_path: Path, max_records: int | None) -> pd.DataFrame:
    manifest = pd.read_csv(pilot_manifest_path, low_memory=False)
    master = pd.read_csv(master_index_path, low_memory=False)
    manifest_ids = manifest["RecordID"].astype(str)
    records = master[master["RecordID"].astype(str).isin(set(manifest_ids))].copy()
    manifest_cols = [column for column in ["RecordID", "processing_status", "components_ok", "unit_scale_applied"] if column in manifest.columns]
    records = records.merge(manifest[manifest_cols], on="RecordID", how="left")
    records = records.sort_values("RecordID").reset_index(drop=True)
    if max_records is not None:
        records = records.head(max_records)
    return records


def _arrival_summary_row(
    record: dict[str, Any],
    arrival_status: str,
    arrival_error: str,
    arrival_values: dict[str, Any],
) -> dict[str, Any]:
    row = {
        "RecordID": record.get("RecordID", ""),
        "EventID": record.get("EventID", ""),
        "StationID": record.get("StationID", ""),
        "TectonicType": record.get("TectonicType", ""),
        "Mw": _safe_float(record.get("Mw")),
        "arrival_status": arrival_status,
        "arrival_source": arrival_values.get("source", ""),
        "arrival_error": arrival_error,
    }
    row.update(
        {
            "NoiseStart_h5": arrival_values.get("noise_start", math.nan),
            "tP_rec_h5": arrival_values.get("p_arrival", math.nan),
            "tS_rec_h5": arrival_values.get("s_arrival", math.nan),
            "S_end_h5": arrival_values.get("s_end", math.nan),
            "CodaStart_h5": arrival_values.get("coda_start", math.nan),
            "CodaEnd_h5": arrival_values.get("coda_end", math.nan),
            "P_duration_h5": arrival_values.get("p_duration", math.nan),
            "S_duration_h5": arrival_values.get("s_duration", math.nan),
            "noise_duration_h5": arrival_values.get("noise_duration", math.nan),
            "coda_duration_h5": arrival_values.get("coda_duration", math.nan),
        }
    )
    return row


def _component_trace_row(
    record: dict[str, Any],
    component: str,
    processing_status: str,
    arrival_status: str,
    arrival_error: str,
    arrival_values: dict[str, Any],
    signals: dict[str, dict[str, Any]],
    signal_error: str,
    config: dict[str, Any],
) -> dict[str, Any]:
    processing = config["processing"]
    modes = processing.get("pipeline_modes", {})
    database_mode = modes.get("database_validation_h5", {})
    methodological_mode = modes.get("methodological_replication_2026", {})
    late_cfg = processing.get("late_trigger", {})
    padding_cfg = processing.get("padding", {})
    dt_h5 = _safe_float(record.get("dt_h5"))
    flc_h5 = _safe_float(record.get(f"f_lc_{component}_h5"))
    fhc_h5 = _safe_float(record.get(f"f_hc_{component}_h5"))
    nyquist = 0.5 / dt_h5 if np.isfinite(dt_h5) and dt_h5 > 0 else math.nan
    fhc_methodological = 0.8 * nyquist if np.isfinite(nyquist) else math.nan
    trigger = _trigger_row(signals.get(f"processed_{component}_acc"), dt_h5, late_cfg)
    notes = "; ".join(value for value in [arrival_error, signal_error, trigger["notes"]] if value)
    return {
        "RecordID": record.get("RecordID", ""),
        "component": component,
        "processing_status": processing_status,
        "arrival_status": arrival_status,
        "arrival_source": arrival_values.get("source", ""),
        "window_source": arrival_values.get("source", ""),
        "NoiseStart_h5": arrival_values.get("noise_start", math.nan),
        "tP_rec_h5": arrival_values.get("p_arrival", math.nan),
        "tS_rec_h5": arrival_values.get("s_arrival", math.nan),
        "S_end_h5": arrival_values.get("s_end", math.nan),
        "CodaStart_h5": arrival_values.get("coda_start", math.nan),
        "CodaEnd_h5": arrival_values.get("coda_end", math.nan),
        "P_duration_h5": arrival_values.get("p_duration", math.nan),
        "S_duration_h5": arrival_values.get("s_duration", math.nan),
        "noise_duration_h5": arrival_values.get("noise_duration", math.nan),
        "coda_duration_h5": arrival_values.get("coda_duration", math.nan),
        "filter_source_database_validation_h5": database_mode.get("filter_source", ""),
        "filter_source_methodological_2026": methodological_mode.get("filter_source", ""),
        "f_lc_h5": flc_h5,
        "f_hc_h5": fhc_h5,
        "flc_source_database_validation_h5": "h5_metadata",
        "flc_source_methodological_2026": "snr_recomputed_ko_b20_min_0.02",
        "fhc_source_database_validation_h5": "h5_metadata",
        "fhc_source_methodological_2026": methodological_mode.get("high_cut_source", ""),
        "fhc_methodological_2026_hz": fhc_methodological,
        "T_usable_h5_s": _usable_period(flc_h5, processing),
        "late_trigger_status": trigger["status"],
        "late_trigger_ratio": trigger["ratio"],
        "late_trigger_threshold": trigger["threshold"],
        "taper_policy": trigger["taper_policy"],
        "padding_mode": padding_cfg.get("mode", ""),
        "padding_seconds": padding_cfg.get("n_seconds", math.nan),
        "trace_scope_database_validation_h5": database_mode.get("trace_scope", ""),
        "trace_scope_methodological_2026": methodological_mode.get("trace_scope", ""),
        "database_time_common_enabled": processing.get("database_time_common", {}).get("enabled", False),
        "notes": notes,
    }


def _trigger_row(signal: dict[str, Any] | None, dt_h5: float, late_cfg: dict[str, Any]) -> dict[str, Any]:
    threshold = float(late_cfg.get("arias_ratio_threshold", 0.05))
    default_taper = str(late_cfg.get("default_taper", "none"))
    late_taper = str(late_cfg.get("late_trigger_taper", "cosine_5_percent"))
    if not signal:
        return {
            "status": "MISSING_PROCESSED_ACC",
            "ratio": math.nan,
            "threshold": threshold,
            "taper_policy": default_taper,
            "notes": "missing processed acceleration for trigger classification",
        }
    try:
        time_seconds = _time_seconds(np.asarray(signal["time"], dtype=float), dt_h5)
        trigger = classify_late_trigger_from_arias(time_seconds, np.asarray(signal["values"], dtype=float), threshold=threshold)
        return {
            "status": trigger.status,
            "ratio": trigger.ratio_d00_05_over_d05_95,
            "threshold": trigger.threshold,
            "taper_policy": select_taper_from_trigger(
                trigger,
                default_taper=default_taper,
                late_trigger_taper=late_taper,
            ),
            "notes": "",
        }
    except Exception as exc:
        return {
            "status": "FAILED_TRIGGER_CLASSIFICATION",
            "ratio": math.nan,
            "threshold": threshold,
            "taper_policy": default_taper,
            "notes": str(exc),
        }


def _read_record_signals(record: dict[str, Any], h5_config: dict[str, Any]) -> tuple[dict[str, dict[str, Any]], str]:
    h5_path = Path(str(record.get("h5_path", "")))
    if not h5_path.exists():
        return {}, f"H5 path not found: {h5_path}"
    try:
        return read_all_available_signals(h5_path, h5_config=h5_config), ""
    except Exception as exc:
        return {}, f"H5 read failed: {exc}"


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = config.get("defaults", {})
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = defaults.get("flatfiles", {}).get("component_labels", list(COMPONENTS))
    h5_config["signal_units_assumed"] = defaults.get("diagnostics", {}).get(
        "signal_units_assumed",
        {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    )
    return h5_config


def _load_current_periods(path: Path) -> list[float]:
    if not path.exists():
        return []
    spectral = pd.read_csv(path, usecols=["period"], low_memory=False)
    periods = pd.to_numeric(spectral["period"], errors="coerce").dropna().unique()
    return [float(value) for value in sorted(periods)]


def _write_report(
    path: Path,
    arrival_df: pd.DataFrame,
    component_df: pd.DataFrame,
    compliance_df: pd.DataFrame,
    config: dict[str, Any],
    periods: list[float],
) -> None:
    n_records = len(arrival_df)
    n_components = len(component_df)
    arrival_ok = _count_equal(arrival_df, "arrival_status", "OK")
    trigger_valid = int(component_df["late_trigger_status"].isin(["LATE_TRIGGER", "ON_TIME_TRIGGER"]).sum())
    late_count = _count_equal(component_df, "late_trigger_status", "LATE_TRIGGER")
    status_counts = compliance_df["status"].value_counts().to_dict()
    modes = config["processing"].get("pipeline_modes", {})
    lines = [
        "# Milestone 3E - Alcance and matriz of compliance H5",
        "",
        "## Decision operational",
        "",
        "Esta iteration applies the recommendationes of the audit posterior, with una deviation explicit: the arrivals P/S, windows and markers relacionados is leen from metadata H5. Do not usa Kalkan, PhasePApy ni relationship hypocentral in esta run.",
        "",
        "The results siguen etiquetados como validation parcial against base H5; not son una replication exact Bastias 2026/BM16 until cerrar the norma complete.",
        "",
        "## Contratos of pipeline",
        "",
        "| Pipeline | Arrival source | Filter source | Trace scope | High-cut |",
        "|---|---|---|---|---|",
    ]
    for name in ["database_validation_h5", "methodological_replication_2026"]:
        mode = modes.get(name, {})
        lines.append(
            f"| `{name}` | `{mode.get('arrival_source', '')}` | `{mode.get('filter_source', '')}` | "
            f"`{mode.get('trace_scope', '')}` | `{mode.get('high_cut_source', 'h5_reported')}` |"
        )
    lines += [
        "",
        "## Evidencia generada",
        "",
        f"- Records audited: {n_records}.",
        f"- Components trazadas: {n_components}.",
        f"- Windows H5 valid: {arrival_ok}/{n_records}.",
        f"- Classification Arias valid: {trigger_valid}/{n_components}.",
        f"- Components late-trigger: {late_count}.",
        f"- Periods espectrales detectados in the pilot: {len(periods)}.",
        "",
        "## Estado of compliance",
        "",
        "| Status | N |",
        "|---|---:|",
    ]
    for status, count in sorted(status_counts.items()):
        lines.append(f"| `{status}` | {count} |")
    lines += [
        "",
        "## Files",
        "",
        "- `hito3e_compliance_matrix.csv`: matriz of compliance by recommendation.",
        "- `hito3e_component_traceability.csv`: traceability by record-component.",
        "- `hito3e_arrival_window_summary.csv`: summary of arrivals and windows H5 by record.",
        "- `effective_config.yaml` and `run_metadata.json`: configuration and metadata of execution.",
        "",
        "## Limitaciones actives",
        "",
        "- The grid 2026 of 27 periods not queda cerrada; the pilot current expone otra grid.",
        "- The orientation instrumental does not adds because there are no source normalized in this flow.",
        "- The rule late-trigger is persiste como policy by component; still not modifica the core of reprocessing.",
        "- Velocity/displacement H5 does not reauditan here because in parte of the dataset son placeholders.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_readme(path: Path) -> None:
    lines = [
        "# Milestone 3E H5 arrival compliance",
        "",
        "Matriz of compliance and traceability for continuar the audit using arrivals P/S and windows from H5.",
        "",
        "Files main:",
        "- `hito3e_compliance_matrix.csv`",
        "- `hito3e_component_traceability.csv`",
        "- `hito3e_arrival_window_summary.csv`",
        "- `hito3e_scope_and_compliance_report.md`",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _matrix_row(
    priority: str,
    item_id: str,
    requirement: str,
    milestone_3e_decision: str,
    status: str,
    evidence: str,
    next_action: str,
) -> dict[str, str]:
    return {
        "priority": priority,
        "item_id": item_id,
        "requirement": requirement,
        "milestone_3e_decision": milestone_3e_decision,
        "status": status,
        "evidence": evidence,
        "next_action": next_action,
    }


def _usable_period(flc: float, processing: dict[str, Any]) -> float:
    factor = float(processing.get("filter", {}).get("usable_period_factor", 1.25))
    if not np.isfinite(flc) or flc <= 0 or factor <= 0:
        return math.nan
    return 1.0 / (factor * flc)


def _time_seconds(time: np.ndarray, dt_h5: float) -> np.ndarray:
    if time.size < 2 or not np.isfinite(dt_h5) or dt_h5 <= 0:
        return time
    median_dt = float(np.nanmedian(np.diff(time)))
    if np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time * dt_h5
    return time


def _project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _count_equal(df: pd.DataFrame, column: str, value: str) -> int:
    if column not in df:
        return 0
    return int((df[column] == value).sum())


def _ok_if(condition: bool, *, partial: str = "PARTIAL") -> str:
    return "OK" if condition else partial


if __name__ == "__main__":
    main()
