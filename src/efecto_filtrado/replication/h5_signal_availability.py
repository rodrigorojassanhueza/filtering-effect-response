"""Auditoria de completitud de datasets de senales H5."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from efecto_filtrado.io.h5_reader import inspect_h5_file


def classify_signal_dataset_array(
    data: Any,
    *,
    dt: float | None = None,
    min_samples: int = 10,
    time_row_index: int = 0,
    signal_row_index: int = 1,
) -> dict[str, Any]:
    """Classify one H5 dataset array as valid time series or placeholder."""
    array = np.asarray(data)
    shape = tuple(array.shape)
    values, time, temporal_interpretable = _extract_values_and_time(
        array,
        dt=dt,
        time_row_index=time_row_index,
        signal_row_index=signal_row_index,
    )
    n_samples = int(values.size) if values is not None else 0
    is_placeholder = _is_placeholder_shape(shape) or n_samples < min_samples
    is_valid = bool(n_samples >= min_samples and temporal_interpretable and not is_placeholder)
    finite_values = values[np.isfinite(values)] if values is not None else np.array([])
    finite_time = time[np.isfinite(time)] if time is not None else np.array([])
    return {
        "exists": True,
        "shape": _shape_to_string(shape),
        "n_samples": n_samples,
        "is_valid_timeseries": is_valid,
        "is_placeholder": bool(is_placeholder),
        "has_interpretable_time": bool(temporal_interpretable),
        "t_min": float(np.min(finite_time)) if finite_time.size else np.nan,
        "t_max": float(np.max(finite_time)) if finite_time.size else np.nan,
        "duration": float(np.max(finite_time) - np.min(finite_time)) if finite_time.size else np.nan,
        "abs_max": float(np.max(np.abs(finite_values))) if finite_values.size else np.nan,
    }


def inspect_h5_signal_availability(
    path: str | Path,
    h5_config: dict[str, Any],
    audit_config: dict[str, Any],
) -> list[dict[str, Any]]:
    """Inspect configured signal datasets for one H5 file."""
    h5_path = Path(path)
    min_samples = int(audit_config.get("min_samples_valid_timeseries", 10))
    rows: list[dict[str, Any]] = []
    inspection = inspect_h5_file(h5_path, h5_config=h5_config)
    dt = _safe_float(inspection.get("dt"))
    dataset_plan = [
        ("raw", h5_config.get("unprocessed_group", "Unprocessed_data"), h5_config.get("unprocessed_datasets", [])),
        ("processed", h5_config.get("processed_group", "Processed_data"), h5_config.get("processed_datasets", [])),
    ]
    try:
        with h5py.File(h5_path, "r") as h5:
            for processing_state, group, datasets in dataset_plan:
                for dataset in datasets:
                    row = _base_row(h5_path, inspection, processing_state, group, dataset)
                    if group not in h5 or dataset not in h5[group]:
                        row.update(_missing_dataset_result())
                        rows.append(row)
                        continue
                    try:
                        classification = classify_signal_dataset_array(
                            h5[group][dataset][()],
                            dt=dt,
                            min_samples=min_samples,
                            time_row_index=int(h5_config.get("time_row_index", 0)),
                            signal_row_index=int(h5_config.get("signal_row_index", 1)),
                        )
                    except Exception as exc:  # noqa: BLE001 - keep the audit moving.
                        row.update(_missing_dataset_result(exists=True, error=str(exc)))
                    else:
                        row.update(classification)
                        row["error"] = ""
                    rows.append(row)
    except Exception as exc:  # noqa: BLE001 - one bad H5 should not stop the audit.
        for processing_state, group, datasets in dataset_plan:
            for dataset in datasets:
                row = _base_row(h5_path, inspection, processing_state, group, dataset)
                row.update(_missing_dataset_result(error=str(exc)))
                rows.append(row)
    return rows


def build_h5_signal_availability_summary(
    h5_index_df: pd.DataFrame,
    h5_config: dict[str, Any],
    audit_config: dict[str, Any],
) -> pd.DataFrame:
    """Build the long signal availability table for H5 files already indexed."""
    if h5_index_df.empty:
        return pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for h5_path in tqdm(h5_index_df["h5_path"], desc="Auditing H5 signal availability"):
        rows.extend(inspect_h5_signal_availability(h5_path, h5_config, audit_config))
    return pd.DataFrame(rows)


def summarize_signal_availability(availability: pd.DataFrame) -> dict[str, Any]:
    """Compute per-H5 completeness metrics for the Markdown report."""
    if availability.empty:
        return {
            "n_h5_inspected": 0,
            "raw_acc_complete_percent": 0.0,
            "processed_acc_complete_percent": 0.0,
            "processed_vel_complete_percent": 0.0,
            "processed_dis_complete_percent": 0.0,
            "vel_dis_any_placeholder_percent": 0.0,
            "vel_dis_all_placeholder_percent": 0.0,
        }
    per_h5 = build_per_h5_availability(availability)
    n_h5 = len(per_h5)
    return {
        "n_h5_inspected": int(n_h5),
        "raw_acc_complete_percent": _percent(per_h5["raw_acc_complete"]),
        "processed_acc_complete_percent": _percent(per_h5["processed_acc_complete"]),
        "processed_vel_complete_percent": _percent(per_h5["processed_vel_complete"]),
        "processed_dis_complete_percent": _percent(per_h5["processed_dis_complete"]),
        "vel_dis_any_placeholder_percent": _percent(per_h5["vel_dis_any_placeholder"]),
        "vel_dis_all_placeholder_percent": _percent(per_h5["vel_dis_all_placeholder"]),
    }


def build_per_h5_availability(availability: pd.DataFrame) -> pd.DataFrame:
    """Collapse long dataset rows into per-H5 completeness flags."""
    rows: list[dict[str, Any]] = []
    for h5_path, group in availability.groupby("h5_path", sort=False):
        row = {
            "h5_path": h5_path,
            "h5_filename": group["h5_filename"].iloc[0],
            "record_id_from_metadata": group["record_id_from_metadata"].iloc[0],
            "event_id_from_metadata": group["event_id_from_metadata"].iloc[0],
            "station_id_from_metadata": group["station_id_from_metadata"].iloc[0],
            "windows_complete": _windows_complete(group),
        }
        for state, signal_type, prefix in [
            ("raw", "acc", "raw_acc"),
            ("processed", "acc", "processed_acc"),
            ("processed", "vel", "processed_vel"),
            ("processed", "dis", "processed_dis"),
        ]:
            subset = group[(group["processing_state"] == state) & (group["signal_type"] == signal_type)]
            row[f"{prefix}_complete"] = _components_complete(subset)
        vel_dis = group[(group["processing_state"] == "processed") & (group["signal_type"].isin(["vel", "dis"]))]
        row["vel_dis_any_placeholder"] = bool(vel_dis["is_placeholder"].fillna(False).any()) if not vel_dis.empty else False
        row["vel_dis_all_placeholder"] = bool(vel_dis["is_placeholder"].fillna(False).all()) if not vel_dis.empty else False
        row["complete_for_hito2"] = bool(
            row["raw_acc_complete"]
            and row["processed_acc_complete"]
            and row["processed_vel_complete"]
            and row["processed_dis_complete"]
            and row["windows_complete"]
        )
        rows.append(row)
    return pd.DataFrame(rows)


def build_large_case_alternatives(
    per_h5: pd.DataFrame,
    master_df: pd.DataFrame,
) -> pd.DataFrame:
    """Join complete-signal H5 records with master metadata and rank by Mw."""
    if per_h5.empty or master_df.empty:
        return pd.DataFrame()
    complete = per_h5[per_h5["complete_for_hito2"]].copy()
    if complete.empty:
        return pd.DataFrame()
    master = master_df.copy()
    master["_h5_filename_key"] = master.get("h5_filename", pd.Series(index=master.index)).astype(str)
    complete["_h5_filename_key"] = complete["h5_filename"].astype(str)
    merged = complete.merge(master, how="left", on="_h5_filename_key", suffixes=("_availability", ""))
    merged["Mw"] = pd.to_numeric(merged.get("Mw"), errors="coerce")
    return merged.sort_values(
        ["Mw", "raw_acc_complete", "processed_acc_complete", "processed_vel_complete", "processed_dis_complete"],
        ascending=[False, False, False, False, False],
        na_position="last",
    )


def build_reference_record_status(
    per_h5: pd.DataFrame,
    master_df: pd.DataFrame,
    reference_record_ids: list[str],
) -> pd.DataFrame:
    """Build availability status rows for specific RecordIDs highlighted in the report."""
    columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "h5_filename",
        "raw_acc_complete",
        "processed_acc_complete",
        "processed_vel_complete",
        "processed_dis_complete",
        "vel_dis_any_placeholder",
        "complete_for_hito2",
    ]
    if not reference_record_ids or master_df.empty or per_h5.empty:
        return pd.DataFrame(columns=columns)
    master = master_df[master_df["RecordID"].astype(str).isin([str(item) for item in reference_record_ids])].copy()
    if master.empty:
        return pd.DataFrame(columns=columns)
    master["_h5_filename_key"] = master.get("h5_filename", pd.Series(index=master.index)).astype(str)
    per = per_h5.copy()
    per["_h5_filename_key"] = per["h5_filename"].astype(str)
    merged = master.merge(per, how="left", on="_h5_filename_key", suffixes=("", "_availability"))
    return merged.reindex(columns=columns)


def write_signal_availability_report(
    *,
    output_path: str | Path,
    summary: dict[str, Any],
    per_h5: pd.DataFrame,
    alternatives: pd.DataFrame,
    selected_large_case: pd.DataFrame,
    selected_was_updated: bool,
    reference_status: pd.DataFrame | None = None,
) -> Path:
    """Write a Markdown report for H5 signal availability."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    complete_vel_dis = per_h5[per_h5["processed_vel_complete"] & per_h5["processed_dis_complete"]].head(10)
    placeholder_vel_dis = per_h5[per_h5["vel_dis_any_placeholder"]].head(10)
    current_label = _current_large_label(selected_large_case)
    current_complete = _current_large_complete(per_h5, selected_large_case)
    recommendation = _recommendation_text(alternatives, current_complete, selected_was_updated)
    reference_status = reference_status if reference_status is not None else pd.DataFrame()
    conclusion = _systematic_conclusion(summary, reference_status)
    lines = [
        "# Auditoria de completitud de senales H5",
        "",
        "## Resumen",
        "",
        f"- H5 inspeccionados: {summary['n_h5_inspected']}",
        f"- Aceleracion cruda completa N/E/Z: {summary['raw_acc_complete_percent']:.1f}%",
        f"- Aceleracion procesada completa N/E/Z: {summary['processed_acc_complete_percent']:.1f}%",
        f"- Velocidad procesada completa N/E/Z: {summary['processed_vel_complete_percent']:.1f}%",
        f"- Desplazamiento procesado completo N/E/Z: {summary['processed_dis_complete_percent']:.1f}%",
        f"- H5 con algun placeholder vel/dis: {summary['vel_dis_any_placeholder_percent']:.1f}%",
        f"- H5 con todos vel/dis placeholder: {summary['vel_dis_all_placeholder_percent']:.1f}%",
        f"- Conclusion: {conclusion}",
        "",
        "## Caso grande actual",
        "",
        f"- Caso: `{current_label}`",
        f"- Senales completas para Hito 2: `{current_complete}`",
        f"- `selected_large_case.csv` actualizado: `{selected_was_updated}`",
        "",
        "## 10 H5 con vel/dis completos",
        "",
        _df_to_markdown(_display_h5_list(complete_vel_dis)),
        "",
        "## 10 H5 con vel/dis placeholders",
        "",
        _df_to_markdown(_display_h5_list(placeholder_vel_dis)),
        "",
        "## Registros de referencia",
        "",
        _df_to_markdown(reference_status),
        "",
        "## Candidatos alternativos para Hito 2",
        "",
        _df_to_markdown(_display_alternatives(alternatives.head(10))),
        "",
        "## Recomendacion automatica",
        "",
        recommendation,
        "",
        "> En esta auditoria no se reprocesan senales; solo se diagnostican datasets existentes.",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def maybe_update_selected_large_case(
    *,
    selected_large_case_path: str | Path,
    selected_large_case: pd.DataFrame,
    per_h5: pd.DataFrame,
    alternatives: pd.DataFrame,
    enabled: bool,
) -> bool:
    """Update selected_large_case.csv only when current case is incomplete and a complete candidate exists."""
    if not enabled or alternatives.empty or selected_large_case.empty:
        return False
    if _current_large_complete(per_h5, selected_large_case):
        return False
    replacement = alternatives.head(1)
    if replacement.empty or "RecordID" not in replacement:
        return False
    output_columns = list(selected_large_case.columns)
    row = replacement.iloc[[0]].copy()
    for column in output_columns:
        if column not in row:
            row[column] = pd.NA
    row[output_columns].to_csv(selected_large_case_path, index=False)
    return True


def _base_row(
    h5_path: Path,
    inspection: dict[str, Any],
    processing_state: str,
    group: str,
    dataset: str,
) -> dict[str, Any]:
    component, signal_type = dataset.split("_", 1) if "_" in dataset else ("", dataset)
    return {
        "h5_path": str(h5_path),
        "h5_filename": h5_path.name,
        "record_id_from_metadata": inspection.get("record_id_from_metadata"),
        "event_id_from_metadata": inspection.get("event_id_from_metadata"),
        "station_id_from_metadata": inspection.get("station_id_from_metadata"),
        "dt": inspection.get("dt"),
        "df": inspection.get("df"),
        "tP_rec": inspection.get("tP_rec"),
        "tS_rec": inspection.get("tS_rec"),
        "S_end": inspection.get("S_end"),
        "NoiseStart": inspection.get("NoiseStart"),
        "CodaStart": inspection.get("CodaStart"),
        "CodaEnd": inspection.get("CodaEnd"),
        "processing_state": processing_state,
        "group": group,
        "dataset": dataset,
        "component": component,
        "signal_type": signal_type,
    }


def _missing_dataset_result(exists: bool = False, error: str = "") -> dict[str, Any]:
    return {
        "exists": exists,
        "shape": "",
        "n_samples": 0,
        "is_valid_timeseries": False,
        "is_placeholder": not exists,
        "has_interpretable_time": False,
        "t_min": np.nan,
        "t_max": np.nan,
        "duration": np.nan,
        "abs_max": np.nan,
        "error": error,
    }


def _extract_values_and_time(
    array: np.ndarray,
    *,
    dt: float | None,
    time_row_index: int,
    signal_row_index: int,
) -> tuple[np.ndarray | None, np.ndarray | None, bool]:
    if array.shape == ():
        values = array.reshape(1).astype(float, copy=False)
        return values, np.array([0.0]), False
    if array.ndim == 1:
        values = array.astype(float, copy=False)
        return values, _time_from_dt(values.size, dt), _valid_dt(dt)
    if array.ndim != 2:
        values = array.ravel().astype(float, copy=False)
        return values, _time_from_dt(values.size, dt), _valid_dt(dt)
    if array.shape[0] == 1:
        values = np.asarray(array[0, :], dtype=float)
        return values, _time_from_dt(values.size, dt), _valid_dt(dt)
    if array.shape[1] == 1:
        values = np.asarray(array[:, 0], dtype=float)
        return values, _time_from_dt(values.size, dt), _valid_dt(dt)
    if array.shape[0] > max(time_row_index, signal_row_index) and (array.shape[0] == 2 or array.shape[0] <= array.shape[1]):
        return (
            np.asarray(array[signal_row_index, :], dtype=float),
            np.asarray(array[time_row_index, :], dtype=float),
            True,
        )
    if array.shape[1] > max(time_row_index, signal_row_index):
        return (
            np.asarray(array[:, signal_row_index], dtype=float),
            np.asarray(array[:, time_row_index], dtype=float),
            True,
        )
    values = array.ravel().astype(float, copy=False)
    return values, _time_from_dt(values.size, dt), _valid_dt(dt)


def _is_placeholder_shape(shape: tuple[int, ...]) -> bool:
    return shape in {(), (1,), (1, 1)}


def _shape_to_string(shape: tuple[int, ...]) -> str:
    return "(" + ", ".join(str(item) for item in shape) + ("," if len(shape) == 1 else "") + ")"


def _time_from_dt(n_samples: int, dt: float | None) -> np.ndarray:
    if _valid_dt(dt):
        return np.arange(n_samples, dtype=float) * float(dt)
    return np.array([])


def _valid_dt(dt: float | None) -> bool:
    try:
        return bool(dt is not None and np.isfinite(float(dt)) and float(dt) > 0)
    except (TypeError, ValueError):
        return False


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return np.nan
    return number if np.isfinite(number) else np.nan


def _components_complete(subset: pd.DataFrame) -> bool:
    required = {"N", "E", "Z"}
    valid = subset[subset["is_valid_timeseries"].fillna(False)]
    return required.issubset(set(valid["component"]))


def _windows_complete(group: pd.DataFrame) -> bool:
    row = group.iloc[0]
    return all(pd.notna(row.get(key)) for key in ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"])


def _percent(series: pd.Series) -> float:
    if series.empty:
        return 0.0
    return float(series.fillna(False).mean() * 100.0)


def _current_large_label(selected_large_case: pd.DataFrame) -> str:
    if selected_large_case.empty:
        return ""
    row = selected_large_case.iloc[0]
    return str(row.get("RecordID", row.get("h5_filename", "")))


def _current_large_complete(per_h5: pd.DataFrame, selected_large_case: pd.DataFrame) -> bool:
    if per_h5.empty or selected_large_case.empty:
        return False
    row = selected_large_case.iloc[0]
    h5_filename = str(row.get("h5_filename", Path(str(row.get("h5_path", ""))).name))
    matches = per_h5[per_h5["h5_filename"].astype(str) == h5_filename]
    if matches.empty:
        return False
    return bool(matches.iloc[0]["complete_for_hito2"])


def _display_h5_list(df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "h5_filename",
        "record_id_from_metadata",
        "raw_acc_complete",
        "processed_acc_complete",
        "processed_vel_complete",
        "processed_dis_complete",
        "windows_complete",
    ]
    if df.empty:
        return pd.DataFrame(columns=columns)
    return df.reindex(columns=columns)


def _display_alternatives(df: pd.DataFrame) -> pd.DataFrame:
    columns = ["RecordID", "EventID", "StationID", "Mw", "TectonicType", "h5_filename"]
    if df.empty:
        return pd.DataFrame(columns=columns)
    return df.reindex(columns=columns)


def _recommendation_text(alternatives: pd.DataFrame, current_complete: bool, selected_was_updated: bool) -> str:
    if selected_was_updated and not alternatives.empty:
        row = alternatives.iloc[0]
        return f"Se actualizo el caso grande a `{row.get('RecordID')}` porque tiene senales completas para Hito 2."
    if current_complete:
        return "El caso grande actual tiene aceleracion, velocidad, desplazamiento y ventanas completas; puede usarse en Hito 2."
    if not alternatives.empty:
        row = alternatives.iloc[0]
        return f"El caso grande actual no esta completo. Usar como alternativa `{row.get('RecordID')}` para Hito 2."
    return (
        "No se encontraron H5 con velocidad y desplazamiento procesados completos dentro de los H5 ya indexados. "
        "Para Hito 2 conviene ampliar primero `h5_file_index.csv` o trabajar solo con aceleracion existente."
    )


def _systematic_conclusion(summary: dict[str, Any], reference_status: pd.DataFrame) -> str:
    placeholder_percent = float(summary.get("vel_dis_any_placeholder_percent", 0.0))
    if reference_status.empty:
        reference_text = ""
    else:
        labels = []
        for _, row in reference_status.iterrows():
            status = "con placeholder vel/dis" if bool(row.get("vel_dis_any_placeholder")) else "sin placeholder vel/dis"
            labels.append(f"{row.get('RecordID')} {status}")
        reference_text = " (" + "; ".join(labels) + ")"
    if placeholder_percent > 0:
        return f"El problema no es aislado: {placeholder_percent:.1f}% de los H5 auditados tiene placeholder vel/dis{reference_text}."
    return f"No se detectaron placeholders vel/dis en los H5 auditados{reference_text}."


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin registros._"
    display = df.fillna("")
    headers = [str(column) for column in display.columns]
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(row[column]).replace("|", "\\|") for column in display.columns) + " |")
    return "\n".join(rows)
