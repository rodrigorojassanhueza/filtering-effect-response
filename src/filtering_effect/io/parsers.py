"""Parsers robustos for campos scaleres and vectoriales of flatfiles."""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np
import pandas as pd

_NUMBER_PATTERN = re.compile(
    r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
)


def safe_float(value: Any, missing_value: float = -999) -> float:
    """Convert to scalar value to float, returning NaN for missing or invalid values."""
    if _is_missing_scalar(value):
        return math.nan

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric = float(value)
        return math.nan if _is_missing_code(numeric, missing_value) else numeric

    text = str(value).strip().strip("'\"")
    if not text:
        return math.nan
    if text.startswith("[") and text.endswith("]"):
        parsed = parse_vector_string(text, missing_value=missing_value)
        return parsed[0] if len(parsed) == 1 else math.nan

    try:
        numeric = float(text)
    except ValueError:
        match = _NUMBER_PATTERN.search(text)
        if not match:
            return math.nan
        try:
            numeric = float(match.group(0))
        except ValueError:
            return math.nan
    return math.nan if _is_missing_code(numeric, missing_value) else numeric


def parse_vector_string(value: Any, missing_value: float = -999) -> list[float]:
    """Parse flatfile vector strings into a list of floats."""
    if _is_missing_scalar(value):
        return []

    if isinstance(value, np.ndarray):
        return [_normalize_missing(float(item), missing_value) for item in value.ravel()]

    if isinstance(value, (list, tuple)):
        parsed: list[float] = []
        for item in value:
            number = safe_float(item, missing_value=missing_value)
            parsed.append(number)
        return parsed

    if isinstance(value, (int, float, np.integer, np.floating)):
        number = safe_float(value, missing_value=missing_value)
        return [] if math.isnan(number) and not _is_missing_code(value, missing_value) else [number]

    text = str(value).strip()
    if not text:
        return []

    matches = _NUMBER_PATTERN.findall(text)
    if not matches:
        return []

    parsed_values: list[float] = []
    for token in matches:
        try:
            numeric = float(token)
        except ValueError:
            continue
        parsed_values.append(_normalize_missing(numeric, missing_value))
    return parsed_values


def parse_component_filter_vector(
    value: Any,
    component_labels: list[str] | tuple[str, ...] = ("N", "E", "Z"),
    missing_value: float = -999,
) -> dict[str, float]:
    """Map to filter vector to component labels."""
    parsed = parse_vector_string(value, missing_value=missing_value)
    result: dict[str, float] = {}
    for index, component in enumerate(component_labels):
        result[str(component)] = parsed[index] if index < len(parsed) else math.nan
    return result


def replace_missing_values(df: pd.DataFrame, missing_value: float = -999) -> pd.DataFrame:
    """Return a copy of a DataFrame with exact missing-value codes replaced by NaN."""
    text_code = str(int(missing_value)) if float(missing_value).is_integer() else str(missing_value)
    return df.replace({missing_value: np.nan, float(missing_value): np.nan, text_code: np.nan})


def _is_missing_scalar(value: Any) -> bool:
    if value is None:
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _is_missing_code(value: Any, missing_value: float) -> bool:
    try:
        return float(value) == float(missing_value)
    except (TypeError, ValueError):
        return False


def _normalize_missing(value: float, missing_value: float) -> float:
    return math.nan if _is_missing_code(value, missing_value) else value
