"""Construccion de inventarios derivados de flatfiles e indices H5."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd


MASTER_RECORD_COLUMNS = [
    "RecordID",
    "EventID",
    "StationID",
    "Mw",
    "TectonicType",
    "StationVs30_m_s",
    "Repi_km_",
    "Rhyp_km_",
    "Rjb_km_",
    "Rrup_km_",
    "Samp_Rate_Hz_",
    "LowFrec_Filter_Hz_",
    "HighFrec_Filter_Hz_",
    "Tn",
    "PGA_g_N",
    "PGA_g_E",
    "PGA_g_Z",
    "PGV_cms_N",
    "PGV_cms_E",
    "PGV_cms_Z",
    "CAV_ms_N",
    "CAV_ms_E",
    "CAV_ms_Z",
    "Tm_sec_N",
    "Tm_sec_E",
    "Tm_sec_Z",
    "h5_path",
    "has_h5",
    "h5_filename",
    "h5_match_method",
    "f_lc_N_h5",
    "f_lc_E_h5",
    "f_lc_Z_h5",
    "f_hc_N_h5",
    "f_hc_E_h5",
    "f_hc_Z_h5",
    "dt_h5",
    "df_h5",
    "tP_rec_h5",
    "tS_rec_h5",
    "S_end_h5",
    "NoiseStart_h5",
    "CodaStart_h5",
    "CodaEnd_h5",
]


def build_flatfile_inventory(
    events: pd.DataFrame,
    stations: pd.DataFrame,
    records: pd.DataFrame,
) -> dict[str, Any]:
    """Build summary counts for the three flatfiles."""
    summary: dict[str, Any] = {
        "n_events": int(len(events)),
        "n_stations": int(len(stations)),
        "n_records": int(len(records)),
        "records_mw_ge_7": _count_mw_ge(records, 7.0),
        "records_with_low_frequency_filter": _non_missing_count(records, "LowFrec_Filter_Hz_"),
        "records_with_psa_n_parsed": _parsed_vector_count(records, "PSa_g_N_parsed"),
        "records_with_psa_e_parsed": _parsed_vector_count(records, "PSa_g_E_parsed"),
        "records_with_psa_z_parsed": _parsed_vector_count(records, "PSa_g_Z_parsed"),
    }
    if "TectonicType" in records:
        summary["records_by_tectonic_type"] = (
            records["TectonicType"].fillna("missing").value_counts(dropna=False).to_dict()
        )
    else:
        summary["records_by_tectonic_type"] = {}
    return summary


def build_master_record_index(records_df: pd.DataFrame, h5_index_df: pd.DataFrame) -> pd.DataFrame:
    """Build a transparent master record index using simple available matches."""
    records = records_df.copy()
    h5 = _prepare_h5_index(h5_index_df)
    for column in MASTER_RECORD_COLUMNS:
        if column not in records.columns and column not in h5.columns:
            records[column] = np.nan

    master = records.copy()
    master["h5_path"] = pd.Series(pd.NA, index=master.index, dtype="object")
    master["h5_filename"] = pd.Series(pd.NA, index=master.index, dtype="object")
    master["h5_match_method"] = pd.Series(pd.NA, index=master.index, dtype="object")

    if not h5.empty and "RecordID" in master.columns:
        master = _match_on_record_id(master, h5)
        master = _match_on_event_station_stem(master, h5)
        master = _match_on_filename_stem(master, h5)

    master["has_h5"] = master["h5_path"].notna()
    for column in MASTER_RECORD_COLUMNS:
        if column not in master.columns:
            master[column] = np.nan
    return master[MASTER_RECORD_COLUMNS]


def summarize_master_index(master_df: pd.DataFrame) -> dict[str, Any]:
    """Summarize the master record index."""
    summary: dict[str, Any] = {
        "n_records": int(len(master_df)),
        "n_records_with_h5": int(master_df.get("has_h5", pd.Series(dtype=bool)).fillna(False).sum()),
        "n_records_without_h5": int((~master_df.get("has_h5", pd.Series(dtype=bool)).fillna(False)).sum()),
    }
    if "Mw" in master_df:
        mw = pd.to_numeric(master_df["Mw"], errors="coerce")
        summary["mw_min"] = _safe_stat(mw, "min")
        summary["mw_max"] = _safe_stat(mw, "max")
        summary["records_mw_ge_7"] = int((mw >= 7.0).sum())
    if "TectonicType" in master_df:
        summary["records_by_tectonic_type"] = (
            master_df["TectonicType"].fillna("missing").value_counts(dropna=False).to_dict()
        )
    return summary


def _prepare_h5_index(h5_index_df: pd.DataFrame) -> pd.DataFrame:
    if h5_index_df is None or h5_index_df.empty:
        return pd.DataFrame()
    h5 = h5_index_df.copy()
    rename = {
        "f_lc_N": "f_lc_N_h5",
        "f_lc_E": "f_lc_E_h5",
        "f_lc_Z": "f_lc_Z_h5",
        "f_hc_N": "f_hc_N_h5",
        "f_hc_E": "f_hc_E_h5",
        "f_hc_Z": "f_hc_Z_h5",
        "dt": "dt_h5",
        "df": "df_h5",
        "tP_rec": "tP_rec_h5",
        "tS_rec": "tS_rec_h5",
        "S_end": "S_end_h5",
        "NoiseStart": "NoiseStart_h5",
        "CodaStart": "CodaStart_h5",
        "CodaEnd": "CodaEnd_h5",
    }
    h5 = h5.rename(columns=rename)
    h5["_h5_record_key"] = h5.get("record_id_from_metadata", pd.Series(index=h5.index)).map(_clean_key)
    h5["_h5_filename_stem_key"] = h5.get("h5_filename", pd.Series(index=h5.index)).map(
        lambda value: _clean_key(str(value).rsplit(".", 1)[0]) if pd.notna(value) else ""
    )
    keep_columns = [
        "h5_path",
        "h5_filename",
        "_h5_record_key",
        "_h5_filename_stem_key",
        "f_lc_N_h5",
        "f_lc_E_h5",
        "f_lc_Z_h5",
        "f_hc_N_h5",
        "f_hc_E_h5",
        "f_hc_Z_h5",
        "dt_h5",
        "df_h5",
        "tP_rec_h5",
        "tS_rec_h5",
        "S_end_h5",
        "NoiseStart_h5",
        "CodaStart_h5",
        "CodaEnd_h5",
    ]
    for column in keep_columns:
        if column not in h5:
            h5[column] = np.nan
    return h5[keep_columns].drop_duplicates(subset=["_h5_record_key", "_h5_filename_stem_key"])


def _match_on_record_id(master: pd.DataFrame, h5: pd.DataFrame) -> pd.DataFrame:
    result = master.copy()
    result["_record_key"] = result["RecordID"].map(_clean_key)
    h5_record = h5[h5["_h5_record_key"].astype(str).str.len() > 0].drop_duplicates("_h5_record_key")
    merged = result.merge(
        h5_record,
        how="left",
        left_on="_record_key",
        right_on="_h5_record_key",
        suffixes=("", "_from_h5"),
    )
    _copy_h5_columns(merged, method="record_id_from_metadata")
    return merged.drop(columns=[col for col in merged.columns if col.startswith("_")], errors="ignore")


def _match_on_event_station_stem(master: pd.DataFrame, h5: pd.DataFrame) -> pd.DataFrame:
    if not {"EventID", "StationID"}.issubset(master.columns):
        return master
    result = master.copy()
    unmatched_mask = result["h5_path"].isna()
    if not unmatched_mask.any():
        return result
    h5_stem = h5[h5["_h5_filename_stem_key"].astype(str).str.len() > 0].drop_duplicates(
        "_h5_filename_stem_key"
    )
    working = result.loc[unmatched_mask].copy()
    working["_master_index"] = working.index
    working["_event_station_key"] = (
        working["EventID"].map(_clean_key) + "_" + working["StationID"].map(_clean_key)
    )
    merged = working.merge(
        h5_stem,
        how="left",
        left_on="_event_station_key",
        right_on="_h5_filename_stem_key",
        suffixes=("", "_from_h5"),
    )
    matched = merged["h5_path_from_h5"].notna()
    if matched.any():
        source_rows = merged.loc[matched]
        target_indices = source_rows["_master_index"]
        for h5_column in _h5_output_columns():
            result.loc[target_indices, h5_column] = source_rows[f"{h5_column}_from_h5"].values
        result.loc[target_indices, "h5_match_method"] = "h5_filename_stem_vs_EventID_StationID"
    return result


def _match_on_filename_stem(master: pd.DataFrame, h5: pd.DataFrame) -> pd.DataFrame:
    result = master.copy()
    unmatched_mask = result["h5_path"].isna()
    if not unmatched_mask.any():
        return result

    h5_stem = h5[h5["_h5_filename_stem_key"].astype(str).str.len() > 0].drop_duplicates(
        "_h5_filename_stem_key"
    )
    candidate_columns = [
        column
        for column in result.columns
        if column in {"RecordID", "record_id", "RecordName", "FileName", "filename", "h5_filename"}
    ]
    for column in candidate_columns:
        working = result.loc[unmatched_mask].copy()
        working["_master_index"] = working.index
        working["_candidate_key"] = working[column].map(_clean_key)
        merged = working.merge(
            h5_stem,
            how="left",
            left_on="_candidate_key",
            right_on="_h5_filename_stem_key",
            suffixes=("", "_from_h5"),
        )
        matched = merged["h5_path_from_h5"].notna()
        if matched.any():
            source_rows = merged.loc[matched]
            target_indices = source_rows["_master_index"]
            for h5_column in _h5_output_columns():
                result.loc[target_indices, h5_column] = source_rows[f"{h5_column}_from_h5"].values
            result.loc[target_indices, "h5_match_method"] = f"h5_filename_stem_vs_{column}"
            unmatched_mask = result["h5_path"].isna()
        if not unmatched_mask.any():
            break
    return result


def _copy_h5_columns(df: pd.DataFrame, method: str) -> None:
    for h5_column in _h5_output_columns():
        source_column = f"{h5_column}_from_h5"
        if source_column in df.columns:
            mask = df[source_column].notna()
            df.loc[mask, h5_column] = df.loc[mask, source_column]
    matched_mask = df["h5_path"].notna()
    df.loc[matched_mask, "h5_match_method"] = method
    drop_cols = [column for column in df.columns if column.endswith("_from_h5")]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")


def _h5_output_columns() -> list[str]:
    return [
        "h5_path",
        "h5_filename",
        "f_lc_N_h5",
        "f_lc_E_h5",
        "f_lc_Z_h5",
        "f_hc_N_h5",
        "f_hc_E_h5",
        "f_hc_Z_h5",
        "dt_h5",
        "df_h5",
        "tP_rec_h5",
        "tS_rec_h5",
        "S_end_h5",
        "NoiseStart_h5",
        "CodaStart_h5",
        "CodaEnd_h5",
    ]


def _clean_key(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    byte_list_match = re.fullmatch(r"\[\s*b['\"](.+?)['\"]\s*\]", text)
    byte_match = re.fullmatch(r"b['\"](.+?)['\"]", text)
    if byte_list_match:
        text = byte_list_match.group(1)
    elif byte_match:
        text = byte_match.group(1)
    if text.endswith(".0"):
        text = text[:-2]
    return text.lower()


def _count_mw_ge(records: pd.DataFrame, threshold: float) -> int:
    if "Mw" not in records:
        return 0
    return int((pd.to_numeric(records["Mw"], errors="coerce") >= threshold).sum())


def _non_missing_count(df: pd.DataFrame, column: str) -> int:
    return int(df[column].notna().sum()) if column in df else 0


def _parsed_vector_count(df: pd.DataFrame, column: str) -> int:
    if column not in df:
        return 0
    return int(df[column].apply(lambda value: isinstance(value, list) and len(value) > 0).sum())


def _safe_stat(series: pd.Series, method: str) -> float:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return math.nan
    return float(getattr(clean, method)())
