"""Selection preliminar reproducible of records pilot."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from filtering_effect.io.parsers import parse_vector_string


def select_large_case(master_df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Select one large-magnitudee record with transparent ranking criteria."""
    section = _selection_section(config, "large_case")
    min_mw = section.get("large_case_min_mw", section.get("min_mw"))
    preferred_types = section.get("preferred_tectonic_types", section.get("prefer_tectonic_types", []))
    require_h5 = bool(section.get("require_h5", False))

    candidates = _with_selection_helpers(master_df)
    warnings: list[str] = []
    if min_mw is not None:
        filtered = candidates[candidates["_Mw"] >= float(min_mw)]
        if filtered.empty:
            warnings.append(f"No records meet Mw >= {min_mw}; using all available records.")
        else:
            candidates = filtered.copy()

    if require_h5 and candidates["has_h5"].fillna(False).any():
        candidates = candidates[candidates["has_h5"].fillna(False)].copy()
    elif require_h5:
        warnings.append("No H5 matches available for large-case selection.")

    candidates["_selection_score"] = 0.0
    candidates["_selection_score"] += candidates["has_h5"].fillna(False).astype(float) * 1000.0
    candidates["_selection_score"] += candidates["TectonicType"].isin(preferred_types).astype(float) * 100.0
    candidates["_selection_score"] += candidates[["Rrup_km_", "Rhyp_km_"]].notna().any(axis=1).astype(float) * 10.0
    candidates["_selection_score"] += candidates["_Mw"].rank(method="average", ascending=True).fillna(0)
    candidates["_selection_score"] += candidates["_low_cut_score"]

    selected = candidates.sort_values(
        by=["_selection_score", "_Mw", "_min_low_cut_hz", "Rrup_km_"],
        ascending=[False, False, True, True],
        na_position="last",
    ).head(1)
    selected.attrs["warnings"] = warnings
    return _drop_helper_columns(selected)


def select_pilot_records(
    master_df: pd.DataFrame,
    config: dict[str, Any],
    n: int | None = None,
) -> pd.DataFrame:
    """Select to stratified pilot subset with deterministic ordering."""
    section = _selection_section(config, "pilot_100")
    target_n = int(n if n is not None else section.get("pilot_n_records", section.get("n_records")))
    min_mw = section.get("pilot_min_mw", section.get("min_mw"))
    require_h5 = bool(section.get("require_h5", False))
    stratify_by = section.get("stratification_variables", section.get("stratify_by", []))
    n_bins = int(section.get("stratification_bins", 4))
    random_state = int(section.get("random_state", 42))

    candidates = _with_selection_helpers(master_df)
    warnings: list[str] = []
    if min_mw is not None:
        filtered = candidates[candidates["_Mw"] >= float(min_mw)]
        if filtered.empty:
            warnings.append(f"No records meet Mw >= {min_mw}; using all available records.")
        else:
            candidates = filtered.copy()

    h5_candidates = candidates[candidates["has_h5"].fillna(False)]
    if require_h5 and len(h5_candidates) > 0:
        candidates = h5_candidates.copy()
        if len(candidates) < target_n:
            warnings.append(
                f"Only {len(candidates)} H5 records meet pilot criteria; selecting available records."
            )
    elif require_h5:
        warnings.append("No H5 records meet pilot criteria; using records without H5.")

    if candidates.empty:
        selected = candidates.head(0)
        selected.attrs["warnings"] = warnings + ["No records available for pilot selection."]
        return _drop_helper_columns(selected)

    candidates = candidates.sample(frac=1.0, random_state=random_state).copy()
    candidates["_base_score"] = (
        candidates["has_h5"].fillna(False).astype(float) * 1000.0
        + candidates["_Mw"].rank(method="average", ascending=True).fillna(0)
        + candidates["_low_cut_score"]
    )
    candidates["_stratum"] = _build_strata(candidates, stratify_by, n_bins)
    candidates = candidates.sort_values(["_stratum", "_base_score"], ascending=[True, False])

    selected_parts: list[pd.DataFrame] = []
    remaining = candidates.copy()
    while True:
        selected_count = sum(len(part) for part in selected_parts)
        if selected_count >= target_n:
            break
        before = len(remaining)
        one_round = remaining.groupby("_stratum", dropna=False, sort=True).head(1)
        if one_round.empty:
            break
        selected_parts.append(one_round)
        remaining = remaining.drop(index=one_round.index)
        if len(remaining) == before:
            break
        if remaining.empty:
            break

    selected = pd.concat(selected_parts).drop_duplicates().head(target_n) if selected_parts else candidates.head(0)
    if len(selected) < min(target_n, len(candidates)):
        fill_n = min(target_n, len(candidates)) - len(selected)
        filler = candidates.drop(index=selected.index, errors="ignore").sort_values(
            "_base_score", ascending=False
        ).head(fill_n)
        selected = pd.concat([selected, filler]).drop_duplicates().head(target_n)

    if len(selected) < target_n:
        warnings.append(f"Selected {len(selected)} records because fewer than {target_n} were available.")
    selected.attrs["warnings"] = warnings
    return _drop_helper_columns(selected)


def _selection_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    if section_name in config:
        return config[section_name]
    return config.get("selection", {}).get(section_name, {})


def _with_selection_helpers(master_df: pd.DataFrame) -> pd.DataFrame:
    df = master_df.copy()
    if "has_h5" not in df:
        df["has_h5"] = df.get("h5_path", pd.Series(index=df.index)).notna()
    df["_Mw"] = pd.to_numeric(df.get("Mw", pd.Series(index=df.index)), errors="coerce")
    df["_min_low_cut_hz"] = df.apply(_min_low_cut, axis=1)
    low_cut = pd.to_numeric(df["_min_low_cut_hz"], errors="coerce")
    df["_low_cut_score"] = (-low_cut).rank(method="average", ascending=True).fillna(0)
    return df


def _min_low_cut(row: pd.Series) -> float:
    h5_values = [
        row.get("f_lc_N_h5", math.nan),
        row.get("f_lc_E_h5", math.nan),
        row.get("f_lc_Z_h5", math.nan),
    ]
    numeric_h5 = []
    for value in h5_values:
        numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
        if pd.notna(numeric):
            numeric_h5.append(float(numeric))
    if numeric_h5:
        return float(np.nanmin(numeric_h5))
    parsed = parse_vector_string(row.get("LowFrec_Filter_Hz_", math.nan))
    numeric = [value for value in parsed if not math.isnan(value)]
    return float(np.nanmin(numeric)) if numeric else math.nan


def _build_strata(df: pd.DataFrame, variables: list[str], n_bins: int) -> pd.Series:
    parts: list[pd.Series] = []
    for variable in variables:
        if variable not in df:
            continue
        series = df[variable]
        numeric = pd.to_numeric(series, errors="coerce")
        if numeric.notna().sum() > n_bins:
            try:
                labels = pd.qcut(numeric.rank(method="first"), q=n_bins, duplicates="drop").astype(str)
            except ValueError:
                labels = numeric.fillna("missing").astype(str)
        else:
            labels = series.fillna("missing").astype(str)
        parts.append(labels.rename(variable))
    if not parts:
        return pd.Series("all", index=df.index)
    strata = parts[0].astype(str)
    for part in parts[1:]:
        strata = strata + "|" + part.astype(str)
    return strata


def _drop_helper_columns(df: pd.DataFrame) -> pd.DataFrame:
    helper_columns = [column for column in df.columns if column.startswith("_")]
    return df.drop(columns=helper_columns, errors="ignore")
