from __future__ import annotations

import math

import numpy as np
import pandas as pd

from filtering_effect.io.parsers import (
    parse_component_filter_vector,
    parse_vector_string,
    replace_missing_values,
    safe_float,
)


def test_parse_semicolon_vector_with_quotes() -> None:
    assert parse_vector_string("['0.020'; '0.020'; '0.020']") == [0.02, 0.02, 0.02]


def test_parse_period_vector() -> None:
    assert parse_vector_string("['0.01'; '0.05'; '0.1'; '0.2']") == [0.01, 0.05, 0.1, 0.2]


def test_parse_missing_vector_code() -> None:
    parsed = parse_vector_string("[-999]")
    assert len(parsed) == 1
    assert math.isnan(parsed[0])


def test_safe_float_missing_code() -> None:
    assert math.isnan(safe_float("-999"))


def test_empty_and_nan_vectors() -> None:
    assert parse_vector_string("") == []
    assert parse_vector_string(np.nan) == []


def test_component_filter_vector() -> None:
    parsed = parse_component_filter_vector("['0.020'; '0.030'; '0.040']")
    assert parsed == {"N": 0.02, "E": 0.03, "Z": 0.04}


def test_replace_missing_values_exact_code() -> None:
    df = pd.DataFrame({"a": [1, -999], "b": ["-999", "[-999]"]})
    clean = replace_missing_values(df)
    assert math.isnan(clean.loc[1, "a"])
    assert math.isnan(clean.loc[0, "b"])
    assert clean.loc[1, "b"] == "[-999]"
