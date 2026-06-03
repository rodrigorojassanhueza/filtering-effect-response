"""Lectura of flatfiles Bastias 2026."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from filtering_effect.io.parsers import parse_vector_string, replace_missing_values

LOGGER = logging.getLogger(__name__)

DEFAULT_VECTOR_COLUMNS = (
    "LowFrec_Filter_Hz_",
    "HighFrec_Filter_Hz_",
    "Tn",
    "PSa_g_N",
    "PSa_g_E",
    "PSa_g_Z",
    "PSa_RotD00",
    "PSa_RotD50",
    "PSa_RotD100",
    "AzimutPSa_D100",
)


def read_events_flatfile(path: str | Path, missing_value: float = -999) -> pd.DataFrame:
    """Read the event metadata flatfile."""
    return _read_flatfile(path, missing_value=missing_value)


def read_stations_flatfile(path: str | Path, missing_value: float = -999) -> pd.DataFrame:
    """Read the station metadata flatfile."""
    return _read_flatfile(path, missing_value=missing_value)


def read_records_flatfile(
    path: str | Path,
    parse_vectors: bool = True,
    missing_value: float = -999,
    vector_columns: list[str] | tuple[str, ...] | None = None,
) -> pd.DataFrame:
    """Read the record flatfile and add parsed vector columns."""
    df = _read_flatfile(path, missing_value=missing_value)
    if not parse_vectors:
        return df

    columns = tuple(vector_columns) if vector_columns is not None else DEFAULT_VECTOR_COLUMNS
    for column in columns:
        if column in df.columns:
            parsed_column = f"{column}_parsed"
            df[parsed_column] = df[column].apply(
                lambda value: parse_vector_string(value, missing_value=missing_value)
            )
        else:
            LOGGER.warning("Vector column not found in records flatfile: %s", column)
    return df


def load_all_flatfiles(
    paths_config: dict[str, Any],
    defaults_config: dict[str, Any] | None = None,
) -> dict[str, pd.DataFrame]:
    """Load event, station and record flatfiles from project configuration."""
    flatfile_config = (defaults_config or {}).get("flatfiles", {})
    missing_value = flatfile_config.get("missing_value_code", -999)
    vector_columns = flatfile_config.get("vector_columns")
    return {
        "events": read_events_flatfile(paths_config["events_flatfile"], missing_value=missing_value),
        "stations": read_stations_flatfile(paths_config["stations_flatfile"], missing_value=missing_value),
        "records": read_records_flatfile(
            paths_config["records_flatfile"],
            missing_value=missing_value,
            vector_columns=vector_columns,
        ),
    }


def _read_flatfile(path: str | Path, missing_value: float) -> pd.DataFrame:
    csv_path = Path(path)
    LOGGER.info("Reading flatfile: %s", csv_path)
    df = pd.read_csv(csv_path, low_memory=False)
    return replace_missing_values(df, missing_value=missing_value)
