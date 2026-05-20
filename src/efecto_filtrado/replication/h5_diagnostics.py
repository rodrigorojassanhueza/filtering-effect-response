"""Diagnosticos de un archivo H5 individual sin reprocesar senales."""

from __future__ import annotations

from datetime import datetime
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.io.parsers import parse_vector_string, safe_float


def build_signal_summary(signals: dict[str, dict[str, Any]]) -> pd.DataFrame:
    """Summarize available signal arrays without modifying them."""
    rows: list[dict[str, Any]] = []
    for signal in signals.values():
        if "time" not in signal or "values" not in signal:
            continue
        time = np.asarray(signal["time"], dtype=float)
        values = np.asarray(signal["values"], dtype=float)
        finite_time = time[np.isfinite(time)]
        finite_values = values[np.isfinite(values)]
        dt = np.diff(finite_time)
        dt = dt[np.isfinite(dt)]
        row = {
            "component": signal.get("component"),
            "signal_type": signal.get("signal_type"),
            "processing_state": signal.get("processing_state"),
            "group": signal.get("group"),
            "dataset": signal.get("dataset"),
            "n_samples": int(values.size),
            "t_min": _nan_if_empty(finite_time, "min"),
            "t_max": _nan_if_empty(finite_time, "max"),
            "duration": _duration(finite_time),
            "dt_median": float(np.median(dt)) if dt.size else math.nan,
            "dt_std": float(np.std(dt)) if dt.size else math.nan,
            "min_value": _nan_if_empty(finite_values, "min"),
            "max_value": _nan_if_empty(finite_values, "max"),
            "mean_value": float(np.mean(finite_values)) if finite_values.size else math.nan,
            "abs_max": float(np.max(np.abs(finite_values))) if finite_values.size else math.nan,
            "unit_assumed": signal.get("unit_assumed", ""),
        }
        rows.append(row)
    columns = [
        "component",
        "signal_type",
        "processing_state",
        "group",
        "dataset",
        "n_samples",
        "t_min",
        "t_max",
        "duration",
        "dt_median",
        "dt_std",
        "min_value",
        "max_value",
        "mean_value",
        "abs_max",
        "unit_assumed",
    ]
    return pd.DataFrame(rows).reindex(columns=columns)


def compare_h5_metadata_with_master(
    h5_metadata: dict[str, Any],
    master_row: pd.Series | dict[str, Any] | None,
    comparison_config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compare selected H5 metadata fields against one master-index row."""
    config = comparison_config or {}
    abs_tol = float(config.get("numeric_absolute_tolerance", 1.0e-6))
    rel_tol = float(config.get("numeric_relative_tolerance", 1.0e-3))
    master = _series_to_dict(master_row)

    comparisons = [
        ("RecordID", _h5_value(h5_metadata, "RecordID"), master.get("RecordID")),
        ("EventID", _h5_value(h5_metadata, "EventID"), master.get("EventID")),
        ("StationID", _h5_value(h5_metadata, "StationID"), master.get("StationID")),
        ("Mw", _h5_value(h5_metadata, "Mw"), master.get("Mw")),
        ("TectonicType", _h5_value(h5_metadata, "TectonicType"), master.get("TectonicType")),
        ("sampling_rate_hz", _h5_value(h5_metadata, "df"), master.get("Samp_Rate_Hz_")),
        ("StationVs30_m_s", _h5_value(h5_metadata, "StationVs30_m_s"), master.get("StationVs30_m_s")),
        ("Repi_km_", _h5_value(h5_metadata, "Repi", "Repi_km_"), master.get("Repi_km_")),
        ("Rhyp_km_", _h5_value(h5_metadata, "Rhyp", "Rhyp_km_"), master.get("Rhyp_km_")),
        ("Rjb_km_", _h5_value(h5_metadata, "Rjb", "Rjb_km_"), master.get("Rjb_km_")),
        ("Rrup_km_", _h5_value(h5_metadata, "Rrup", "Rrup_km_"), master.get("Rrup_km_")),
    ]
    for component, index in {"N": 0, "E": 1, "Z": 2}.items():
        comparisons.append(
            (
                f"f_lc_{component}",
                _h5_value(h5_metadata, f"f_lc_{component}"),
                _master_filter_value(master, "LowFrec_Filter_Hz_", f"f_lc_{component}_h5", index),
            )
        )
        comparisons.append(
            (
                f"f_hc_{component}",
                _h5_value(h5_metadata, f"f_hc_{component}"),
                _master_filter_value(master, "HighFrec_Filter_Hz_", f"f_hc_{component}_h5", index),
            )
        )
        comparisons.append((f"PGA_g_{component}", math.nan, master.get(f"PGA_g_{component}")))
        comparisons.append((f"PGV_cms_{component}", math.nan, master.get(f"PGV_cms_{component}")))

    rows = []
    text_fields = {"RecordID", "EventID", "StationID", "TectonicType"}
    for field, h5_value, master_value in comparisons:
        not_comparable = field.startswith(("PGA_g_", "PGV_cms_"))
        rows.append(
            _compare_one_field(
                field=field,
                value_h5=h5_value,
                value_master=master_value,
                abs_tol=abs_tol,
                rel_tol=rel_tol,
                not_comparable=not_comparable,
                force_text=field in text_fields,
            )
        )
    return pd.DataFrame(rows)


def resolve_single_h5_target(
    *,
    master_df: pd.DataFrame | None,
    selected_large_case_df: pd.DataFrame | None = None,
    record_id: str | None = None,
    h5_path: str | Path | None = None,
    use_large_case: bool = False,
) -> dict[str, Any]:
    """Resolve the H5 path and master row requested by the script arguments."""
    warnings: list[str] = []
    master = master_df if master_df is not None else pd.DataFrame()

    if h5_path:
        path = Path(h5_path)
        master_row = _find_master_row_by_h5(master, path)
        target_record_id = _row_value(master_row, "RecordID") or path.stem
        return {
            "record_id": target_record_id,
            "h5_path": path,
            "master_row": master_row,
            "target_label": sanitize_label(target_record_id or path.stem),
            "warnings": warnings,
        }

    if record_id:
        if master.empty or "RecordID" not in master:
            raise FileNotFoundError("master_record_index.csv is required when using --record-id.")
        rows = master[master["RecordID"].astype(str) == str(record_id)]
        if rows.empty:
            raise ValueError(f"RecordID not found in master index: {record_id}")
        row = rows.iloc[0]
        path_value = row.get("h5_path")
        if _is_missing(path_value):
            raise ValueError(f"RecordID has no H5 path in master index: {record_id}")
        return {
            "record_id": str(record_id),
            "h5_path": Path(path_value),
            "master_row": row,
            "target_label": sanitize_label(str(record_id)),
            "warnings": warnings,
        }

    if use_large_case or selected_large_case_df is not None:
        if selected_large_case_df is None or selected_large_case_df.empty:
            raise FileNotFoundError("selected_large_case.csv is required for default large-case diagnostics.")
        row = selected_large_case_df.iloc[0]
        path_value = row.get("h5_path")
        if _is_missing(path_value):
            raise ValueError("Selected large case has no H5 path.")
        record = str(row.get("RecordID", Path(path_value).stem))
        return {
            "record_id": record,
            "h5_path": Path(path_value),
            "master_row": row,
            "target_label": sanitize_label(record),
            "warnings": warnings,
        }

    raise ValueError("Provide --record-id, --h5-path or use the selected large case.")


def collect_missing_signal_warnings(
    signals: dict[str, dict[str, Any]],
    h5_config: dict[str, Any],
) -> list[str]:
    """Return warnings for configured signal datasets that were not available."""
    warnings: list[str] = []
    expected = [
        ("raw", h5_config.get("unprocessed_datasets", [])),
        ("processed", h5_config.get("processed_datasets", [])),
    ]
    for state, datasets in expected:
        for dataset in datasets:
            component, signal_type = dataset.split("_", 1) if "_" in dataset else ("", dataset)
            key = f"{state}_{component}_{signal_type}"
            if key not in signals:
                warnings.append(f"Missing signal: {state} {dataset}")
    return warnings


def collect_signal_summary_warnings(
    signal_summary: pd.DataFrame,
    diagnostics_config: dict[str, Any],
) -> list[str]:
    """Return warnings for available signals that are not useful time series."""
    minimum = int(diagnostics_config.get("minimum_samples_for_time_series", 2))
    warnings: list[str] = []
    if signal_summary.empty:
        return ["No signals were summarized."]
    short = signal_summary[pd.to_numeric(signal_summary["n_samples"], errors="coerce") < minimum]
    for _, row in short.iterrows():
        warnings.append(
            "Signal has fewer than "
            f"{minimum} samples: {row['processing_state']} {row['component']}_{row['signal_type']}"
        )
    return warnings


def write_metadata_json(metadata: dict[str, Any], output_path: str | Path) -> Path:
    """Write H5 metadata summary as JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_json_safe(metadata), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return path


def write_diagnostic_report(
    *,
    output_path: str | Path,
    record_id: str,
    h5_path: str | Path,
    run_datetime: datetime,
    metadata: dict[str, Any],
    signal_summary: pd.DataFrame,
    comparison: pd.DataFrame,
    warnings: list[str],
    figures: list[str],
) -> Path:
    """Write the single-H5 diagnostic Markdown report."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    metadata_table = pd.DataFrame(
        [
            {"field": key, "value": _display_value(metadata.get(key))}
            for key in [
                "RecordID",
                "EventID",
                "StationID",
                "Mw",
                "TectonicType",
                "dt",
                "df",
                "h5_filename",
            ]
        ]
    )
    filter_table = pd.DataFrame(
        [
            {
                "component": component,
                "f_lc": _display_value(metadata.get(f"f_lc_{component}")),
                "f_hc": _display_value(metadata.get(f"f_hc_{component}")),
            }
            for component in ["N", "E", "Z"]
        ]
    )
    windows_table = pd.DataFrame(
        [
            {"window_field": key, "time_s": _display_value(metadata.get(key))}
            for key in ["NoiseStart", "tP_rec", "tS_rec", "S_end", "CodaStart", "CodaEnd"]
        ]
    )
    comparison_counts = comparison["status"].value_counts(dropna=False).rename_axis("status").reset_index(name="count")
    figure_lines = [f"- `{figure}`" for figure in figures]
    warning_lines = [f"- {warning}" for warning in warnings] if warnings else ["- Sin warnings."]

    lines = [
        "# Diagnostico de H5 individual",
        "",
        f"- `RecordID/H5`: `{record_id}`",
        f"- `h5_path`: `{h5_path}`",
        f"- `run_datetime`: `{run_datetime.isoformat()}`",
        "",
        "> En este hito no se reprocesan señales; solo se diagnostican datos existentes.",
        "",
        "## Metadata resumida",
        "",
        _df_to_markdown(metadata_table),
        "",
        "## Senales disponibles",
        "",
        _df_to_markdown(signal_summary),
        "",
        "## Filtros por componente",
        "",
        _df_to_markdown(filter_table),
        "",
        "## Ventanas",
        "",
        _df_to_markdown(windows_table),
        "",
        "## Comparacion H5 vs master index",
        "",
        _df_to_markdown(comparison_counts),
        "",
        _df_to_markdown(comparison.head(30)),
        "",
        "## Warnings",
        "",
        *warning_lines,
        "",
        "## Figuras generadas",
        "",
        *figure_lines,
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def sanitize_label(value: str) -> str:
    """Create a Windows-safe folder label."""
    label = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(value).strip())
    return label or "h5_record"


def _compare_one_field(
    *,
    field: str,
    value_h5: Any,
    value_master: Any,
    abs_tol: float,
    rel_tol: float,
    not_comparable: bool = False,
    force_text: bool = False,
) -> dict[str, Any]:
    if not_comparable:
        return {
            "field": field,
            "value_h5": "",
            "value_master": _display_value(value_master),
            "difference": "",
            "relative_difference": "",
            "status": "NOT_COMPARABLE",
        }
    if _is_missing(value_h5) and _is_missing(value_master):
        status = "NOT_COMPARABLE"
        diff: Any = ""
        rel: Any = ""
    elif _is_missing(value_h5):
        status = "MISSING_H5"
        diff = ""
        rel = ""
    elif _is_missing(value_master):
        status = "MISSING_MASTER"
        diff = ""
        rel = ""
    else:
        h5_number = safe_float(value_h5)
        master_number = safe_float(value_master)
        if not force_text and not math.isnan(h5_number) and not math.isnan(master_number):
            diff = h5_number - master_number
            rel = abs(diff) / abs(master_number) if master_number != 0 else math.nan
            status = "OK" if abs(diff) <= abs_tol or (not math.isnan(rel) and rel <= rel_tol) else "DIFFERENT"
        else:
            diff = ""
            rel = ""
            status = "OK" if str(value_h5).strip() == str(value_master).strip() else "DIFFERENT"
    return {
        "field": field,
        "value_h5": _display_value(value_h5),
        "value_master": _display_value(value_master),
        "difference": diff,
        "relative_difference": rel,
        "status": status,
    }


def _h5_value(h5_metadata: dict[str, Any], *keys: str) -> Any:
    metadata = h5_metadata.get("metadata", h5_metadata)
    raw_metadata = h5_metadata.get("raw_metadata", {})
    for key in keys:
        if isinstance(metadata, dict) and key in metadata and not _is_missing(metadata[key]):
            return metadata[key]
    for key in keys:
        value = _find_raw_metadata_value(raw_metadata, key)
        if not _is_missing(value):
            return value
    return math.nan


def _find_raw_metadata_value(raw_metadata: dict[str, Any], field: str) -> Any:
    normalized_field = _normalize_key(field)
    for key, value in raw_metadata.items():
        if _normalize_key(Path(str(key)).name.split("@")[-1]) == normalized_field:
            return _scalar_or_first(value)
    return math.nan


def _master_filter_value(master: dict[str, Any], vector_column: str, h5_column: str, index: int) -> Any:
    parsed = parse_vector_string(master.get(vector_column))
    if len(parsed) > index:
        return parsed[index]
    return master.get(h5_column)


def _find_master_row_by_h5(master: pd.DataFrame, h5_path: Path) -> pd.Series:
    if master.empty:
        return pd.Series(dtype=object)
    if "h5_path" in master:
        rows = master[master["h5_path"].astype(str).map(lambda value: Path(value).name == h5_path.name)]
        if not rows.empty:
            return rows.iloc[0]
    if "h5_filename" in master:
        rows = master[master["h5_filename"].astype(str) == h5_path.name]
        if not rows.empty:
            return rows.iloc[0]
    return pd.Series(dtype=object)


def _series_to_dict(row: pd.Series | dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {}
    if isinstance(row, pd.Series):
        return row.to_dict()
    return dict(row)


def _row_value(row: pd.Series, key: str) -> Any:
    if row is None or row.empty or key not in row:
        return None
    value = row.get(key)
    return None if _is_missing(value) else value


def _nan_if_empty(values: np.ndarray, method: str) -> float:
    if values.size == 0:
        return math.nan
    return float(getattr(np, method)(values))


def _duration(time: np.ndarray) -> float:
    if time.size == 0:
        return math.nan
    return float(np.max(time) - np.min(time))


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _display_value(value: Any) -> Any:
    if _is_missing(value):
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    return value


def _normalize_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def _scalar_or_first(value: Any) -> Any:
    if isinstance(value, list):
        return _scalar_or_first(value[0]) if value else math.nan
    if isinstance(value, tuple):
        return _scalar_or_first(value[0]) if value else math.nan
    return value


def _json_safe(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_json_safe(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and math.isnan(value):
        return None
    if not isinstance(value, (list, tuple, dict)):
        try:
            if bool(pd.isna(value)):
                return None
        except (TypeError, ValueError):
            pass
    return value


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin datos._"
    display = df.fillna("")
    headers = [str(column) for column in display.columns]
    rows = []
    rows.append("| " + " | ".join(headers) + " |")
    rows.append("| " + " | ".join(["---"] * len(headers)) + " |")
    for _, row in display.iterrows():
        values = [str(row[column]).replace("|", "\\|") for column in display.columns]
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)
