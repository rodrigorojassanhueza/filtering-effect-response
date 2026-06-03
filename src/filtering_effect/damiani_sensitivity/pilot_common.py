"""Shared helpers for Damiani pilot runners.

The command-line scripts remain the provenance layer for historical outputs.
This module holds reusable mechanics so pilots and scaletions do not depend on
private functions from other scripts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from filtering_effect.io.h5_reader import read_h5_signal
from filtering_effect.processing.filters import butterworth_highpass_gain


DEFAULT_HORIZONTAL_COMPONENTS = ("E", "N")


def attach_h5_availability(records: pd.DataFrame, h5_index: pd.DataFrame) -> pd.DataFrame:
    """Attach H5 availability columns used by Damiani pilot selection."""

    if h5_index.empty or "h5_path" not in h5_index:
        records = records.copy()
        records["available_processed_components"] = ""
        records["available_unprocessed_components"] = ""
        records["h5_warnings"] = ""
        records["h5_error"] = ""
        return records
    availability_columns = [
        "h5_path",
        "available_processed_components",
        "available_unprocessed_components",
        "warnings",
        "error",
    ]
    subset = h5_index[[column for column in availability_columns if column in h5_index]].copy()
    subset = subset.rename(columns={"warnings": "h5_warnings", "error": "h5_error"})
    merged = records.merge(subset, on="h5_path", how="left", suffixes=("", "_from_h5_index"))
    for column in ["available_processed_components", "available_unprocessed_components", "h5_warnings", "h5_error"]:
        if column not in merged:
            merged[column] = ""
        merged[column] = merged[column].fillna("")
    return merged


def select_high_quality_horizontal_candidates(
    master_index: pd.DataFrame,
    h5_index: pd.DataFrame,
    restricted_ids: set[str],
    *,
    min_mw: float,
    max_flc_h: float,
    min_sampling_rate_hz: float,
    required_metadata_columns: Iterable[str],
    include_rjb: bool = False,
    require_any_distance: bool = False,
    include_metadata_completeness: bool = False,
    rank_column: str = "rank",
    selection_notes: str | None = None,
) -> pd.DataFrame:
    """Select horizontal H5 candidates for Damiani-style pilots."""

    records = master_index.copy()
    records = attach_h5_availability(records, h5_index)
    numeric_columns = [
        "Mw",
        "StationVs30_m_s",
        "Repi_km_",
        "Rhyp_km_",
        "Rjb_km_",
        "Rrup_km_",
        "Samp_Rate_Hz_",
        "PGA_g_E",
        "PGA_g_N",
        "PGV_cms_E",
        "PGV_cms_N",
        "f_lc_E_h5",
        "f_lc_N_h5",
        "f_hc_E_h5",
        "f_hc_N_h5",
        "dt_h5",
        "CodaEnd_h5",
    ]
    for column in numeric_columns:
        if column in records:
            records[column] = pd.to_numeric(records[column], errors="coerce")

    records["f_lc_H"] = records[["f_lc_E_h5", "f_lc_N_h5"]].max(axis=1)
    records["f_hc_H"] = records[["f_hc_E_h5", "f_hc_N_h5"]].min(axis=1)
    records["PGA_Hmax"] = records[["PGA_g_E", "PGA_g_N"]].max(axis=1)
    records["PGV_Hmax"] = records[["PGV_cms_E", "PGV_cms_N"]].max(axis=1)
    records["sampling_rate_hz"] = records["Samp_Rate_Hz_"]
    dt_positive = records["dt_h5"].where(records["dt_h5"] > 0.0)
    records["sampling_rate_hz"] = records["sampling_rate_hz"].fillna(1.0 / dt_positive)
    records["T_C_H"] = 1.0 / records["f_lc_H"]
    records["T_usable_classic_H"] = 0.8 / records["f_lc_H"]
    if include_metadata_completeness:
        records["metadata_completeness_count"] = metadata_completeness(records)

    metadata_ok = pd.Series(True, index=records.index)
    for column in required_metadata_columns:
        if column in records:
            metadata_ok &= records[column].notna()

    distance_ok = pd.Series(True, index=records.index)
    if require_any_distance:
        distance_ok = records[["Repi_km_", "Rhyp_km_", "Rrup_km_"]].notna().any(axis=1)
    processed_ok = records["available_processed_components"].map(has_horizontal_acc_components)
    raw_ok = records["available_unprocessed_components"].map(has_horizontal_acc_components)
    h5_flags_ok = records["h5_error"].map(is_blank) & records["h5_warnings"].map(is_blank)
    tectonic_ok = records["TectonicType"].isin(["Interface", "Inslab"])

    hard_mask = (
        (records["Mw"] >= float(min_mw))
        & tectonic_ok
        & records["has_h5"].map(truthy)
        & metadata_ok
        & distance_ok
        & records["h5_path"].notna()
        & records["f_lc_E_h5"].notna()
        & records["f_lc_N_h5"].notna()
        & (records["f_lc_H"] <= float(max_flc_h))
        & records["PGA_g_E"].notna()
        & records["PGA_g_N"].notna()
        & (records["sampling_rate_hz"] >= float(min_sampling_rate_hz))
        & processed_ok
        & raw_ok
        & h5_flags_ok
        & ~records["RecordID"].astype(str).isin(restricted_ids)
    )

    columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "StationVs30_m_s",
        "Repi_km_",
        "Rhyp_km_",
    ]
    if include_rjb:
        columns.append("Rjb_km_")
    columns.extend(
        [
            "Rrup_km_",
            "Samp_Rate_Hz_",
            "sampling_rate_hz",
            "PGA_g_E",
            "PGA_g_N",
            "PGA_Hmax",
            "PGV_cms_E",
            "PGV_cms_N",
            "PGV_Hmax",
            "f_lc_E_h5",
            "f_lc_N_h5",
            "f_lc_H",
            "f_hc_E_h5",
            "f_hc_N_h5",
            "f_hc_H",
            "T_C_H",
            "T_usable_classic_H",
            "dt_h5",
            "CodaEnd_h5",
            "h5_path",
            "h5_filename",
            "available_processed_components",
            "available_unprocessed_components",
        ]
    )
    if include_metadata_completeness:
        columns.append("metadata_completeness_count")

    sort_columns = ["PGA_Hmax", "Mw", "f_lc_H", "PGV_Hmax"]
    sort_ascending = [False, False, True, False]
    if include_metadata_completeness:
        sort_columns.append("metadata_completeness_count")
        sort_ascending.append(False)
    candidates = records.loc[hard_mask, columns].copy()
    candidates = candidates.sort_values(by=sort_columns, ascending=sort_ascending).reset_index(drop=True)
    candidates.insert(0, rank_column, np.arange(1, len(candidates) + 1))
    candidates["selection_notes"] = selection_notes or (
        f"Mw>={min_mw:g}; Interface/Inslab; E/N processed/raw; "
        f"f_lc_H<={max_flc_h:g} Hz; restricted RecordID excluded; H5 flags blank."
    )
    return candidates


def metadata_completeness(records: pd.DataFrame) -> pd.Series:
    """Count non-null identifying metadata fields used to rank candidates."""

    columns = ["RecordID", "EventID", "StationID", "Mw", "TectonicType", "Repi_km_", "Rhyp_km_", "Rrup_km_", "StationVs30_m_s"]
    available_columns = [column for column in columns if column in records]
    if not available_columns:
        return pd.Series(0, index=records.index)
    return records[available_columns].notna().sum(axis=1)


def load_record_signals(
    record: dict[str, Any],
    *,
    components: Iterable[str] = DEFAULT_HORIZONTAL_COMPONENTS,
    dt_error_message: str = "record has non-finite dt_h5 or sampling_rate_hz",
) -> dict[str, dict[str, Any]]:
    """Load processed horizontal signals from one H5 record row."""

    h5_path = Path(str(record["h5_path"]))
    dt_seconds = finite_float(record.get("dt_h5"))
    if not np.isfinite(dt_seconds) or dt_seconds <= 0.0:
        sampling_rate = finite_float(record.get("sampling_rate_hz"))
        if not np.isfinite(sampling_rate) or sampling_rate <= 0.0:
            raise ValueError(dt_error_message)
        dt_seconds = 1.0 / sampling_rate

    signals: dict[str, dict[str, Any]] = {}
    for component in components:
        raw_time, raw_acc = read_h5_signal(h5_path, "Unprocessed_data", f"{component}_acc")
        _, processed_acc = read_h5_signal(h5_path, "Processed_data", f"{component}_acc")
        processed = np.asarray(processed_acc, dtype=float)
        raw_time_values = np.asarray(raw_time, dtype=float)
        raw_gap_count, raw_max_step_error = time_gap_metrics(raw_time_values)
        signals[str(component)] = {
            "component": str(component),
            "time": np.arange(processed.size, dtype=float) * dt_seconds,
            "acc": processed,
            "dt": dt_seconds,
            "raw_acc_n_samples": int(np.asarray(raw_acc).size),
            "processed_acc_n_samples": int(processed.size),
            "raw_time_gap_count": raw_gap_count,
            "raw_time_max_step_error": raw_max_step_error,
        }
    return signals


def build_degraded_signals(
    signals: dict[str, dict[str, Any]],
    filter_cases: pd.DataFrame,
    *,
    filter_order: int,
    case_column: str,
    benchmark_case: str | None = None,
    base_flc: float | None = None,
    relative_to_base: bool = False,
    extra_bool_columns: Iterable[str] = (),
    include_effective_fields: bool = False,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Build filtered signal variants for each component and filter case."""

    degraded: dict[str, dict[str, dict[str, Any]]] = {}
    base_flc_value = math.nan if base_flc is None else float(base_flc)
    for component, signal in signals.items():
        component_cases: dict[str, dict[str, Any]] = {}
        acc = np.asarray(signal["acc"], dtype=float)
        time_values = np.asarray(signal["time"], dtype=float)
        dt_seconds = float(signal["dt"])
        for _, filter_case in filter_cases.iterrows():
            case_name = str(filter_case[case_column])
            requested_flc = float(filter_case["f_lc"])
            is_benchmark = benchmark_case is not None and case_name == benchmark_case
            use_existing = is_benchmark or (
                relative_to_base and requested_flc <= base_flc_value + 1.0e-12
            )
            filtered = acc.copy() if use_existing else apply_acausal_highpass(acc, dt_seconds, requested_flc, filter_order)
            payload: dict[str, Any] = {
                "time": time_values,
                "acc": filtered,
                "dt": dt_seconds,
                "f_lc": requested_flc,
                "T_C": float(filter_case["T_C"]),
            }
            if include_effective_fields:
                payload["effective_f_lc"] = max(base_flc_value, requested_flc)
                payload["additional_highpass_applied"] = not use_existing
            for column in extra_bool_columns:
                payload[column] = bool(filter_case[column])
            component_cases[case_name] = payload
        degraded[component] = component_cases
    return degraded


def apply_acausal_highpass(signal_values: np.ndarray, dt_seconds: float, flc_hz: float, filter_order: int) -> np.ndarray:
    """Apply the acausal frequency-domain high-pass used by Damiani pilots."""

    values = np.asarray(signal_values, dtype=float)
    freq = np.fft.rfftfreq(values.size, d=float(dt_seconds))
    spectrum = np.fft.rfft(values)
    gain = butterworth_highpass_gain(freq, float(flc_hz), int(filter_order))
    return np.fft.irfft(spectrum * gain, n=values.size).real


def has_horizontal_acc_components(value: Any) -> bool:
    """Return True when an availability field includes E_acc and N_acc."""

    text = "" if pd.isna(value) else str(value)
    parts = {part.strip() for part in text.split(";")}
    return "E_acc" in parts and "N_acc" in parts


def is_blank(value: Any) -> bool:
    """Return True for empty, missing or textual NaN values."""

    if pd.isna(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() == "nan"


def truthy(value: Any) -> bool:
    """Parse truthy values from index CSV fields."""

    if isinstance(value, bool):
        return value
    if pd.isna(value):
        return False
    return str(value).strip().lower() in {"true", "1", "yes", "y"}


def finite_float(value: Any) -> float:
    """Convert to value to float, returning NaN on failure."""

    try:
        result = float(value)
    except (TypeError, ValueError):
        return math.nan
    return result if math.isfinite(result) else math.nan


def time_gap_metrics(time_values: np.ndarray) -> tuple[int, float]:
    """Return count and maximum deviation from the median time step."""

    if time_values.size < 3 or not np.all(np.isfinite(time_values)):
        return 0, math.nan
    diffs = np.diff(time_values.astype(float))
    positive_diffs = diffs[np.isfinite(diffs) & (diffs > 0.0)]
    if positive_diffs.size == 0:
        return 0, math.nan
    median_step = float(np.median(positive_diffs))
    max_step_error = float(np.max(np.abs(positive_diffs - median_step)))
    tolerance = max(1.0e-9, 1.0e-6 * abs(median_step))
    return int(np.sum(np.abs(positive_diffs - median_step) > tolerance)), max_step_error
