"""Auditoria multi-registro del reporting/seleccion de frecuencia low-cut."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.io.parsers import parse_vector_string
from efecto_filtrado.processing.process_bastias_single import process_single_h5_bastias
from efecto_filtrado.processing.windows import get_windows_from_h5_metadata, slice_signal_by_time
from efecto_filtrado.replication.h5_signal_availability import build_per_h5_availability


COMPONENTS = ["N", "E", "Z"]
PADDING_MODES = ["none", "next_power_of_two", "double_length"]


def select_records_for_flc_diagnostics(
    master_df: pd.DataFrame,
    pilot_df: pd.DataFrame,
    availability_df: pd.DataFrame,
    config: dict[str, Any],
    n_records: int = 10,
    record_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Select a small, high-quality and reasonably diverse set of records for f_lc diagnostics."""
    cfg = _multi_config(config)
    source = _requested_records(master_df, pilot_df, record_ids) if record_ids else pilot_df.copy()
    if source.empty:
        return _empty_selection()
    source = _ensure_h5_filename(source)
    per_h5 = _availability_per_h5(availability_df)
    merged = source.merge(
        per_h5,
        how="left",
        on="h5_filename",
        suffixes=("", "_availability"),
    )
    merged = _add_selection_flags(merged)
    merged = _score_selection_candidates(merged, cfg)

    if record_ids:
        selected = _preserve_record_id_order(merged, record_ids)
    else:
        selected = _greedy_diverse_selection(merged, n_records=int(n_records))
    selected = selected.copy()
    selected["selection_reason"] = selected.apply(_selection_reason, axis=1)
    columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "Rrup_km_",
        "Rhyp_km_",
        "h5_path",
        "h5_filename",
        "has_complete_raw_acc",
        "has_complete_processed_acc",
        "has_complete_processed_vel",
        "has_complete_processed_dis",
        "has_complete_windows",
        "LowFrec_Filter_Hz_",
        "selection_score",
        "selection_reason",
    ]
    return selected.reindex(columns=columns)


def diagnose_flc_for_record(record_row: pd.Series | dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    """Run current single-record f_lc selection and compare it with H5/flatfile reporting."""
    row = _row_to_dict(record_row)
    record_id = str(row.get("RecordID", ""))
    h5_path = Path(str(row.get("h5_path", "")))
    output = _base_record_result(row)
    if not h5_path.exists():
        output["record_status"] = "FAILED_MISSING_H5"
        output["failure_reason"] = f"H5 path does not exist: {h5_path}"
        return output

    try:
        record = process_single_h5_bastias(h5_path, config)
        _fill_metadata_from_row(record.metadata, row)
        output.update(_h5_filter_values(record.metadata))
        output.update(_flatfile_filter_values(row))
        output.update(_h5_flatfile_consistency(output, _multi_config(config)))
        output.update(_common_flc_fields(output, _multi_config(config)))

        for component in COMPONENTS:
            result = record.components.get(component)
            if result is None:
                output[f"status_{component}"] = "FAILED_MISSING_COMPONENT"
                output[f"f_lc_{component}_recomputed"] = math.nan
                output[f"warnings_{component}"] = "Missing component result."
                continue
            output[f"status_{component}"] = result.status
            output[f"warnings_{component}"] = "; ".join(result.warnings)
            output[f"f_lc_{component}_recomputed"] = result.flc_selected
            output.update(_recomputed_differences(component, result.flc_selected, output.get(f"f_lc_{component}_h5")))
            output.update(_component_grid_checks(component, result.time, record.metadata, output.get(f"f_lc_{component}_h5"), _multi_config(config)))

        output.update(_recomputed_summary_fields(output, _multi_config(config)))
        output["failed_components_count"] = sum(
            1 for component in COMPONENTS if str(output.get(f"status_{component}", "")).upper() != "OK"
        )
        output["record_status"] = "OK" if output["failed_components_count"] == 0 else "PARTIAL_FAILURE"
        output["failure_reason"] = _component_failure_reason(output)
        return output
    except Exception as exc:  # noqa: BLE001 - one failed record should not stop the audit.
        output["record_status"] = "FAILED_EXCEPTION"
        output["failure_reason"] = str(exc)
        return output


def summarize_flc_multi_record_results(summary_df: pd.DataFrame) -> dict[str, Any]:
    """Compute aggregate indicators from the multi-record f_lc summary table."""
    if summary_df.empty:
        return {"n_records_analyzed": 0}
    df = summary_df.copy()
    result: dict[str, Any] = {"n_records_analyzed": int(len(df))}
    result["h5_flatfile_all_components_match_percent"] = _percent(df.get("h5_flatfile_all_components_match", False))
    result["h5_common_flc_percent"] = _percent(df.get("h5_uses_common_flc_boolean", False))
    result["flatfile_common_flc_percent"] = _percent(df.get("flatfile_uses_common_flc_boolean", False))
    for mode in PADDING_MODES:
        result[f"h5_flc_on_grid_{mode}_all_components_percent"] = _percent(
            df.get(f"grid_match_{mode}_all_components", False)
        )
    deltas = _component_delta_table(df)
    result["component_comparisons_count"] = int(len(deltas))
    result["recomputed_flc_lower_than_h5_percent"] = _percent(deltas["delta_ln"] < 0) if not deltas.empty else 0.0
    result["recomputed_flc_greater_than_h5_percent"] = _percent(deltas["delta_ln"] > 0) if not deltas.empty else 0.0
    result["h5_equals_max_recomputed_percent"] = _percent(df.get("does_h5_equal_max_recomputed", False))
    result["h5_equals_median_recomputed_percent"] = _percent(df.get("does_h5_equal_median_recomputed", False))
    result["h5_equals_min_recomputed_percent"] = _percent(df.get("does_h5_equal_min_recomputed", False))
    for component in COMPONENTS:
        values = pd.to_numeric(df.get(f"delta_ln_recomputed_vs_h5_{component}"), errors="coerce").dropna()
        result[f"delta_ln_{component}_median"] = float(values.median()) if not values.empty else math.nan
        result[f"delta_ln_{component}_mean"] = float(values.mean()) if not values.empty else math.nan
        result[f"delta_ln_{component}_q25"] = float(values.quantile(0.25)) if not values.empty else math.nan
        result[f"delta_ln_{component}_q75"] = float(values.quantile(0.75)) if not values.empty else math.nan
    result["failed_records_count"] = int((df["record_status"].astype(str) != "OK").sum()) if "record_status" in df else 0
    result["failed_components_count"] = int(pd.to_numeric(df.get("failed_components_count"), errors="coerce").fillna(0).sum())
    diagnostic_columns = [
        column
        for component in COMPONENTS
        for column in [f"status_{component}", f"warnings_{component}"]
        if column in df
    ]
    status_text = " ".join(df[diagnostic_columns].astype(str).to_numpy().ravel()).upper()
    result["window_failures_count"] = int(status_text.count("WINDOW"))
    result["snr_failures_count"] = int(status_text.count("SNR"))
    result["exception_failures_count"] = int(status_text.count("EXCEPTION"))
    result["read_failures_count"] = int(df["record_status"].astype(str).str.contains("MISSING|EXCEPTION", regex=True).sum())
    return result


def aggregate_summary_to_dataframe(summary: dict[str, Any]) -> pd.DataFrame:
    """Convert aggregate summary dict to a stable key/value CSV table."""
    return pd.DataFrame([{"metric": key, "value": value} for key, value in summary.items()])


def flc_values_are_common(values: list[float] | np.ndarray, tolerance_hz: float = 1.0e-6) -> tuple[bool, float]:
    """Return whether finite f_lc values are common within tolerance and the common value."""
    finite = np.array([float(value) for value in values if _is_finite(value)], dtype=float)
    if finite.size == 0:
        return False, math.nan
    reference = float(finite[0])
    return bool(np.nanmax(np.abs(finite - reference)) <= float(tolerance_hz)), reference


def h5_flatfile_values_match(value_h5: float, value_flatfile: float, tolerance_hz: float = 5.0e-4) -> bool:
    """Compare H5 and flatfile filter values with explicit tolerance for rounded flatfiles."""
    if not (_is_finite(value_h5) and _is_finite(value_flatfile)):
        return False
    return bool(abs(float(value_h5) - float(value_flatfile)) <= float(tolerance_hz))


def check_h5_flc_grid_match(
    *,
    target_flc: float,
    dt: float,
    n_samples: int,
    padding_mode: str,
    tolerance_hz: float = 1.0e-10,
) -> dict[str, Any]:
    """Check if a target f_lc is on the FFT grid implied by dt, samples and padding."""
    if not (_is_finite(target_flc) and _is_finite(dt)) or dt <= 0 or n_samples < 2:
        return _empty_grid_result(padding_mode)
    nfft = _nfft_for(int(n_samples), padding_mode)
    df = 1.0 / (float(nfft) * float(dt))
    index = int(round(float(target_flc) / df))
    closest = index * df
    diff = closest - float(target_flc)
    return {
        "padding_mode": padding_mode,
        "nfft": nfft,
        "df": df,
        "h5_flc_on_grid_boolean": bool(abs(diff) <= float(tolerance_hz)),
        "closest_grid_frequency_to_h5_flc": closest,
        "grid_frequency_difference": diff,
        "grid_index": index,
    }


def _requested_records(master_df: pd.DataFrame, pilot_df: pd.DataFrame, record_ids: list[str] | None) -> pd.DataFrame:
    ids = [str(item) for item in record_ids or []]
    if not ids:
        return pd.DataFrame()
    frames = []
    for df in [pilot_df, master_df]:
        if df.empty or "RecordID" not in df:
            continue
        frames.append(df[df["RecordID"].astype(str).isin(ids)].copy())
    if not frames:
        return pd.DataFrame()
    combined = pd.concat(frames, ignore_index=True).drop_duplicates("RecordID", keep="first")
    return _preserve_record_id_order(combined, ids)


def _availability_per_h5(availability_df: pd.DataFrame) -> pd.DataFrame:
    if availability_df.empty:
        return pd.DataFrame(columns=["h5_filename"])
    if {"processing_state", "signal_type", "is_valid_timeseries"}.issubset(availability_df.columns):
        per_h5 = build_per_h5_availability(availability_df)
    else:
        per_h5 = availability_df.copy()
    return _ensure_h5_filename(per_h5)


def _ensure_h5_filename(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "h5_filename" not in out or out["h5_filename"].isna().all():
        out["h5_filename"] = out.get("h5_path", pd.Series(index=out.index, dtype=str)).map(lambda value: Path(str(value)).name)
    return out


def _add_selection_flags(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["has_h5"] = out.get("has_h5", False).map(_as_bool) if "has_h5" in out else out["h5_path"].notna()
    out["has_complete_raw_acc"] = out.get("raw_acc_complete", False).map(_as_bool) if "raw_acc_complete" in out else False
    out["has_complete_processed_acc"] = (
        out.get("processed_acc_complete", False).map(_as_bool) if "processed_acc_complete" in out else False
    )
    out["has_complete_processed_vel"] = (
        out.get("processed_vel_complete", False).map(_as_bool) if "processed_vel_complete" in out else False
    )
    out["has_complete_processed_dis"] = (
        out.get("processed_dis_complete", False).map(_as_bool) if "processed_dis_complete" in out else False
    )
    out["has_complete_windows"] = out.get("windows_complete", False).map(_as_bool) if "windows_complete" in out else False
    return out


def _score_selection_candidates(df: pd.DataFrame, cfg: dict[str, Any]) -> pd.DataFrame:
    out = df.copy()
    out["selection_score"] = 0.0
    out["selection_score"] += out["has_h5"].astype(float) * 100.0 if cfg.get("require_h5", True) else 0.0
    out["selection_score"] += out["has_complete_raw_acc"].astype(float) * 80.0
    out["selection_score"] += out["has_complete_processed_acc"].astype(float) * 70.0
    out["selection_score"] += out["has_complete_windows"].astype(float) * 60.0
    out["selection_score"] += out["has_complete_processed_vel"].astype(float) * 15.0
    out["selection_score"] += out["has_complete_processed_dis"].astype(float) * 15.0
    out["selection_score"] += pd.to_numeric(_column(out, "Mw", 0.0), errors="coerce").fillna(0.0)
    out["_flc_key"] = _column(out, "LowFrec_Filter_Hz_", "").astype(str)
    out["_distance"] = pd.to_numeric(_column(out, "Rrup_km_", math.nan), errors="coerce").fillna(
        pd.to_numeric(_column(out, "Rhyp_km_", math.nan), errors="coerce")
    )
    return out.sort_values(["selection_score", "Mw"], ascending=[False, False], na_position="last")


def _greedy_diverse_selection(candidates: pd.DataFrame, n_records: int) -> pd.DataFrame:
    if candidates.empty:
        return candidates
    selected_rows = []
    remaining = candidates.copy()
    while len(selected_rows) < n_records and not remaining.empty:
        if not selected_rows:
            idx = remaining.index[0]
        else:
            scored = remaining.copy()
            selected = pd.DataFrame(selected_rows)
            scored["_diversity_score"] = scored.apply(lambda row: _diversity_score(row, selected), axis=1)
            scored["_total_greedy_score"] = scored["selection_score"] + scored["_diversity_score"]
            idx = scored.sort_values("_total_greedy_score", ascending=False).index[0]
        selected_rows.append(remaining.loc[idx].to_dict())
        remaining = remaining.drop(index=idx)
    return pd.DataFrame(selected_rows)


def _diversity_score(row: pd.Series, selected: pd.DataFrame) -> float:
    score = 0.0
    if str(row.get("TectonicType")) not in set(selected.get("TectonicType", pd.Series(dtype=str)).astype(str)):
        score += 12.0
    if str(row.get("_flc_key")) not in set(selected.get("_flc_key", pd.Series(dtype=str)).astype(str)):
        score += 8.0
    for column in ["Mw", "_distance"]:
        value = _safe_float(row.get(column))
        existing = pd.to_numeric(selected.get(column), errors="coerce").dropna()
        if np.isfinite(value) and not existing.empty:
            score += min(abs(value - float(existing.median())), 20.0) / 5.0
    return score


def _preserve_record_id_order(df: pd.DataFrame, record_ids: list[str]) -> pd.DataFrame:
    if df.empty or "RecordID" not in df:
        return df
    order = {str(record_id): index for index, record_id in enumerate(record_ids)}
    out = df.copy()
    out["_requested_order"] = out["RecordID"].astype(str).map(order)
    return out.sort_values("_requested_order").drop(columns=["_requested_order"], errors="ignore")


def _selection_reason(row: pd.Series) -> str:
    reasons = []
    for column, label in [
        ("has_h5", "h5_available"),
        ("has_complete_raw_acc", "raw_acc_complete"),
        ("has_complete_processed_acc", "processed_acc_complete"),
        ("has_complete_processed_vel", "processed_vel_complete"),
        ("has_complete_processed_dis", "processed_dis_complete"),
        ("has_complete_windows", "windows_complete"),
    ]:
        reasons.append(label if _as_bool(row.get(column)) else f"missing_{label}")
    return "; ".join(reasons)


def _base_record_result(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "RecordID": row.get("RecordID"),
        "EventID": row.get("EventID"),
        "StationID": row.get("StationID"),
        "Mw": _safe_float(row.get("Mw")),
        "TectonicType": row.get("TectonicType"),
        "Rrup_km_": _safe_float(row.get("Rrup_km_")),
        "Rhyp_km_": _safe_float(row.get("Rhyp_km_")),
        "h5_path": row.get("h5_path"),
        "h5_filename": row.get("h5_filename"),
        "record_status": "FAILED_NOT_STARTED",
        "failure_reason": "",
    }


def _h5_filter_values(metadata: dict[str, Any]) -> dict[str, float]:
    result = {}
    for component in COMPONENTS:
        result[f"f_lc_{component}_h5"] = _safe_float(metadata.get(f"f_lc_{component}"))
        result[f"f_hc_{component}_h5"] = _safe_float(metadata.get(f"f_hc_{component}"))
    return result


def _flatfile_filter_values(row: dict[str, Any]) -> dict[str, float]:
    low = parse_vector_string(row.get("LowFrec_Filter_Hz_"))
    high = parse_vector_string(row.get("HighFrec_Filter_Hz_"))
    result = {}
    for index, component in enumerate(COMPONENTS):
        result[f"f_lc_{component}_flatfile"] = low[index] if len(low) > index else math.nan
        result[f"f_hc_{component}_flatfile"] = high[index] if len(high) > index else math.nan
    return result


def _h5_flatfile_consistency(values: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    tolerance = float(cfg.get("flatfile_h5_tolerance_hz", 5.0e-4))
    result = {}
    diffs = []
    matches = []
    for component in COMPONENTS:
        h5 = values.get(f"f_lc_{component}_h5")
        flat = values.get(f"f_lc_{component}_flatfile")
        match = h5_flatfile_values_match(h5, flat, tolerance_hz=tolerance)
        diff = abs(float(h5) - float(flat)) if _is_finite(h5) and _is_finite(flat) else math.nan
        result[f"h5_flatfile_match_{component}"] = match
        diffs.append(diff)
        matches.append(match)
    finite_diffs = [diff for diff in diffs if np.isfinite(diff)]
    result["max_abs_h5_flatfile_diff"] = max(finite_diffs) if finite_diffs else math.nan
    result["h5_flatfile_all_components_match"] = bool(matches and all(matches))
    return result


def _common_flc_fields(values: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    tolerance = float(cfg.get("common_flc_tolerance_hz", 1.0e-6))
    h5_common, h5_value = flc_values_are_common([values.get(f"f_lc_{c}_h5") for c in COMPONENTS], tolerance)
    flat_common, flat_value = flc_values_are_common([values.get(f"f_lc_{c}_flatfile") for c in COMPONENTS], tolerance)
    return {
        "h5_uses_common_flc_boolean": h5_common,
        "flatfile_uses_common_flc_boolean": flat_common,
        "common_flc_value_h5": h5_value,
        "common_flc_value_flatfile": flat_value,
    }


def _recomputed_differences(component: str, recomputed: float, h5: float) -> dict[str, float]:
    if _is_finite(recomputed) and _is_finite(h5) and float(recomputed) > 0 and float(h5) > 0:
        delta_ln = math.log(float(recomputed) / float(h5))
        delta_abs = abs(float(recomputed) - float(h5))
    else:
        delta_ln = math.nan
        delta_abs = math.nan
    return {
        f"delta_ln_recomputed_vs_h5_{component}": delta_ln,
        f"delta_abs_recomputed_vs_h5_{component}": delta_abs,
    }


def _component_grid_checks(
    component: str,
    time: np.ndarray,
    metadata: dict[str, Any],
    h5_flc: float,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    result = {}
    modes = cfg.get("diagnostic_rules", {}).get("check_fft_grid_match", {}).get("padding_modes", PADDING_MODES)
    tolerance = float(cfg.get("grid_match_tolerance_hz", 1.0e-10))
    n_samples = _s_window_sample_count(time, metadata)
    dt = _median_dt(time)
    for mode in modes:
        grid = check_h5_flc_grid_match(
            target_flc=h5_flc,
            dt=dt,
            n_samples=n_samples,
            padding_mode=mode,
            tolerance_hz=tolerance,
        )
        prefix = f"grid_{component}_{mode}"
        result[f"{prefix}_nfft"] = grid["nfft"]
        result[f"{prefix}_df"] = grid["df"]
        result[f"{prefix}_h5_flc_on_grid_boolean"] = grid["h5_flc_on_grid_boolean"]
        result[f"{prefix}_closest_grid_frequency_to_h5_flc"] = grid["closest_grid_frequency_to_h5_flc"]
        result[f"{prefix}_grid_frequency_difference"] = grid["grid_frequency_difference"]
        result[f"{prefix}_grid_index"] = grid["grid_index"]
    return result


def _recomputed_summary_fields(values: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    recomputed = np.array([_safe_float(values.get(f"f_lc_{c}_recomputed")) for c in COMPONENTS], dtype=float)
    recomputed = recomputed[np.isfinite(recomputed)]
    h5_common = _safe_float(values.get("common_flc_value_h5"))
    result = {
        "max_recomputed_flc": float(np.max(recomputed)) if recomputed.size else math.nan,
        "min_recomputed_flc": float(np.min(recomputed)) if recomputed.size else math.nan,
        "median_recomputed_flc": float(np.median(recomputed)) if recomputed.size else math.nan,
    }
    tolerance = float(cfg.get("common_flc_tolerance_hz", 1.0e-6))
    for key in ["max", "min", "median"]:
        value = result[f"{key}_recomputed_flc"]
        result[f"does_h5_equal_{key}_recomputed"] = bool(
            _is_finite(h5_common) and _is_finite(value) and abs(float(h5_common) - float(value)) <= tolerance
        )
    for mode in cfg.get("diagnostic_rules", {}).get("check_fft_grid_match", {}).get("padding_modes", PADDING_MODES):
        flags = [values.get(f"grid_{component}_{mode}_h5_flc_on_grid_boolean") for component in COMPONENTS]
        result[f"grid_match_{mode}_all_components"] = bool(flags and all(_as_bool(flag) for flag in flags))
        result[f"grid_match_{mode}_any_component"] = bool(any(_as_bool(flag) for flag in flags))
    return result


def _s_window_sample_count(time: np.ndarray, metadata: dict[str, Any]) -> int:
    try:
        windows = get_windows_from_h5_metadata(metadata)
        time_s, _ = slice_signal_by_time(np.asarray(time, dtype=float), np.asarray(time, dtype=float), windows["s_wave"].start, windows["s_wave"].end)
        return int(time_s.size)
    except Exception:
        return 0


def _median_dt(time: np.ndarray) -> float:
    arr = np.asarray(time, dtype=float)
    if arr.size < 2:
        return math.nan
    diffs = np.diff(arr)
    diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
    return float(np.median(diffs)) if diffs.size else math.nan


def _nfft_for(n_samples: int, padding_mode: str) -> int:
    if padding_mode == "none":
        return int(n_samples)
    if padding_mode == "next_power_of_two":
        return int(2 ** math.ceil(math.log2(max(n_samples, 1))))
    if padding_mode == "double_length":
        return int(2 * n_samples)
    raise ValueError(f"Unsupported padding mode: {padding_mode}")


def _empty_grid_result(padding_mode: str) -> dict[str, Any]:
    return {
        "padding_mode": padding_mode,
        "nfft": math.nan,
        "df": math.nan,
        "h5_flc_on_grid_boolean": False,
        "closest_grid_frequency_to_h5_flc": math.nan,
        "grid_frequency_difference": math.nan,
        "grid_index": math.nan,
    }


def _component_delta_table(summary_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for component in COMPONENTS:
        if f"delta_ln_recomputed_vs_h5_{component}" not in summary_df:
            continue
        for value in pd.to_numeric(summary_df[f"delta_ln_recomputed_vs_h5_{component}"], errors="coerce").dropna():
            rows.append({"component": component, "delta_ln": float(value)})
    return pd.DataFrame(rows)


def _component_failure_reason(values: dict[str, Any]) -> str:
    failures = []
    for component in COMPONENTS:
        status = str(values.get(f"status_{component}", ""))
        if status and status != "OK":
            failures.append(f"{component}:{status}")
    return "; ".join(failures)


def _fill_metadata_from_row(metadata: dict[str, Any], row: dict[str, Any]) -> None:
    for key in ["RecordID", "EventID", "StationID", "Mw", "TectonicType"]:
        if key in row and (metadata.get(key) is None or str(metadata.get(key)).lower() == "nan"):
            metadata[key] = row[key]


def _multi_config(config: dict[str, Any]) -> dict[str, Any]:
    processing = config.get("processing", config)
    return processing.get("flc_multi_record_diagnostics", {})


def _empty_selection() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "RecordID",
            "EventID",
            "StationID",
            "Mw",
            "TectonicType",
            "Rrup_km_",
            "Rhyp_km_",
            "h5_path",
            "has_complete_raw_acc",
            "has_complete_processed_acc",
            "has_complete_processed_vel",
            "has_complete_processed_dis",
            "has_complete_windows",
            "LowFrec_Filter_Hz_",
            "selection_reason",
        ]
    )


def _row_to_dict(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    return row.to_dict() if isinstance(row, pd.Series) else dict(row)


def _percent(values: Any) -> float:
    if isinstance(values, pd.Series):
        series = values
    elif isinstance(values, (list, tuple, np.ndarray)):
        series = pd.Series(values)
    else:
        series = pd.Series([values])
    if series.empty:
        return 0.0
    return float(series.map(_as_bool).mean() * 100.0)


def _column(df: pd.DataFrame, name: str, default: Any) -> pd.Series:
    if name in df:
        return df[name]
    return pd.Series([default] * len(df), index=df.index)


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _is_finite(value: Any) -> bool:
    return np.isfinite(_safe_float(value))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(value) and not pd.isna(value)
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "si"}
