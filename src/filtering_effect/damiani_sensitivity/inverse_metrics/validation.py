"""Schema validators for future inverse-metrics DataFrames."""

from __future__ import annotations

from collections.abc import Iterable

import pandas as pd


RANGE_FLAGS = {"ok", "below_range", "above_range", "invalid_response"}
COLLAPSE_MODES = {"none", "mu_threshold", "solver_failure", "nonfinite_response"}
MONOTONICITY_FLAGS = {"monotonic", "minor_oscillation", "strong_non_monotonic", "invalid_response"}
ACCEPTABILITY_FLAGS = {"acceptable", "underestimation_fail", "overestimation_fail", "invalid_response"}

RESPONSE_GRID_COLUMNS = {
    "RecordID",
    "component",
    "T_s",
    "T_C_s",
    "R",
    "u_max",
    "u_e_max_filtered",
    "u_e_max_benchmark",
    "u_y",
    "mu",
    "C_R",
    "C_R0",
    "collapse_flag",
    "collapse_mode",
}

R_MU_COLUMNS = {
    "RecordID",
    "component",
    "T_s",
    "T_C_s",
    "mu_target",
    "R_mu",
    "range_flag",
    "collapse_flag",
    "collapse_mode",
    "monotonicity_flag",
    "finite_points",
    "invalid_points",
}

DEGRADATION_COLUMNS = {
    "RecordID",
    "component",
    "T_s",
    "T_C_s",
    "mu_target",
    "theta_R_mu",
    "acceptable_symmetric",
    "underestimation_fail",
    "overestimation_fail",
    "acceptability_flag",
}


def validate_response_grid_schema(df: pd.DataFrame) -> bool:
    """Validate the minimal future schema for `per_run_response.csv`."""

    _validate_dataframe(df)
    _require_columns(df, RESPONSE_GRID_COLUMNS)
    _validate_allowed_values(df, "collapse_mode", COLLAPSE_MODES)
    _validate_boolean_column(df, "collapse_flag")
    return True


def validate_r_mu_schema(df: pd.DataFrame) -> bool:
    """Validate the minimal future schema for `per_case_r_mu.csv`."""

    _validate_dataframe(df)
    _require_columns(df, R_MU_COLUMNS)
    _validate_allowed_values(df, "range_flag", RANGE_FLAGS)
    _validate_allowed_values(df, "collapse_mode", COLLAPSE_MODES)
    _validate_allowed_values(df, "monotonicity_flag", MONOTONICITY_FLAGS)
    _validate_boolean_column(df, "collapse_flag")
    return True


def validate_degradation_schema(df: pd.DataFrame) -> bool:
    """Validate the minimal future schema for `per_case_degradation.csv`."""

    _validate_dataframe(df)
    _require_columns(df, DEGRADATION_COLUMNS)
    _validate_allowed_values(df, "acceptability_flag", ACCEPTABILITY_FLAGS)
    for column in ["acceptable_symmetric", "underestimation_fail", "overestimation_fail"]:
        _validate_boolean_column(df, column)
    return True


def validate_no_missing_keys(df: pd.DataFrame, keys: Iterable[str]) -> bool:
    """Validate that key columns exist and have no missing values."""

    _validate_dataframe(df)
    key_list = list(keys)
    _require_columns(df, set(key_list))
    missing = [key for key in key_list if df[key].isna().any()]
    if missing:
        raise ValueError(f"Key columns contain missing values: {missing}")
    return True


def _validate_dataframe(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be to pandas DataFrame.")


def _require_columns(df: pd.DataFrame, required_columns: set[str]) -> None:
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _validate_allowed_values(df: pd.DataFrame, column: str, allowed_values: set[str]) -> None:
    values = set(df[column].dropna().astype(str).unique())
    invalid = sorted(values - allowed_values)
    if invalid:
        raise ValueError(f"Column {column} has invalid values: {invalid}")


def _validate_boolean_column(df: pd.DataFrame, column: str) -> None:
    if not pd.api.types.is_bool_dtype(df[column].dropna()):
        raise ValueError(f"Column {column} must contain booleans only.")
