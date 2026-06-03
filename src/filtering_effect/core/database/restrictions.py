"""Utilities for DEC-009 record restriction lists."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import pandas as pd


RESTRICTION_COLUMNS = ["RecordID", "component", "que_falta_o_failure", "restriction_file"]


def load_restricted_records(paths: Iterable[str | Path], *, allow_missing: bool = False) -> pd.DataFrame:
    """Load and concatenate DEC-009 restriction records from CSV files."""

    frames = [_load_restricted_records_file(Path(path), allow_missing=allow_missing) for path in paths]
    frames = [frame for frame in frames if not frame.empty]
    if not frames:
        return pd.DataFrame(columns=RESTRICTION_COLUMNS)
    return pd.concat(frames, ignore_index=True).drop_duplicates()


def load_restricted_record_ids(paths: Iterable[str | Path], *, allow_missing: bool = False) -> set[str]:
    """Return restricted ``RecordID`` values from DEC-009 restriction CSV files."""

    records = load_restricted_records(paths, allow_missing=allow_missing)
    if records.empty or "RecordID" not in records.columns:
        return set()
    return {record_id for record_id in records["RecordID"].dropna().astype(str).str.strip() if record_id}


def assert_no_restricted_record_ids(
    records: pd.DataFrame,
    restricted_ids: set[str],
    *,
    record_column: str = "RecordID",
    context: str = "selection",
) -> None:
    """Raise if ``records`` includes to restricted ``RecordID``."""

    if record_column not in records.columns:
        raise ValueError(f"{context} must contain {record_column}.")
    selected_ids = set(records[record_column].dropna().astype(str).str.strip())
    blocked = sorted(selected_ids.intersection(restricted_ids))
    if blocked:
        raise ValueError(f"{context} includes restricted RecordID values: {blocked}")


def _load_restricted_records_file(path: Path, *, allow_missing: bool) -> pd.DataFrame:
    if not path.exists():
        if allow_missing:
            return pd.DataFrame(columns=RESTRICTION_COLUMNS)
        raise FileNotFoundError(
            f"Restriction list not found: {path}. Run the restriction inventory first "
            "or pass an explicit allow-missing option."
        )
    restrictions = pd.read_csv(path, low_memory=False)
    if "RecordID" not in restrictions.columns:
        raise ValueError(f"Restriction list must contain RecordID: {path}")
    restrictions = restrictions.copy()
    restrictions["restriction_file"] = str(path)
    return restrictions
