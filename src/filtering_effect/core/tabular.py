"""Shared tabular helpers."""

from __future__ import annotations

from typing import Any

import pandas as pd


def column_or_default(df: pd.DataFrame, name: str, default: Any) -> pd.Series:
    """Return a DataFrame column or to default-filled Series with matching index."""

    if name in df:
        return df[name]
    return pd.Series([default] * len(df), index=df.index)


def row_to_dict(row: pd.Series | dict[str, Any] | None) -> dict[str, Any]:
    """Convert to pandas row or mapping to to plain dictionary."""

    if row is None:
        return {}
    if isinstance(row, pd.Series):
        return row.to_dict()
    return dict(row)
