import math

import numpy as np
import pandas as pd
import pytest

from filtering_effect.replication.flatfile_intensity_mapping import (
    compare_record_intensities,
    extract_flatfile_intensities_for_record,
    map_peak_intensity,
    map_spectral_vectors,
)


def test_map_peak_intensity_matches():
    # cm/s2 to g conversion
    recomp_cm_s2 = 981.0
    flatfile_g = 1.0
    
    result = map_peak_intensity(recomp_cm_s2, flatfile_g, unit_conversion_factor=1.0/981.0)
    assert pytest.approx(result["recomputed_converted"]) == 1.0
    assert result["flatfile"] == 1.0
    assert pytest.approx(result["ratio"]) == 1.0
    assert pytest.approx(result["error_pct"]) == 0.0


def test_map_peak_intensity_missing():
    result = map_peak_intensity(981.0, math.nan)
    assert math.isnan(result["ratio"])
    assert result["status"] == "MISSING_IN_FLATFILE"

    result_null_recomp = map_peak_intensity(math.nan, 1.0)
    assert math.isnan(result_null_recomp["ratio"])
    assert result_null_recomp["status"] == "MISSING_IN_RECOMPUTED"


def test_map_spectral_vectors_exact_match():
    recomp_Tn = np.array([0.01, 0.02, 0.03])
    recomp_PSa = np.array([1.5, 2.0, 1.0])
    
    flat_Tn = [0.01, 0.03]
    flat_PSa = [1.5, 1.0]

    df = map_spectral_vectors(recomp_Tn, recomp_PSa, flat_Tn, flat_PSa)
    assert len(df) == 2
    assert "ratio" in df.columns
    assert pytest.approx(df.iloc[0]["ratio"]) == 1.0
    assert pytest.approx(df.iloc[1]["ratio"]) == 1.0


def test_map_spectral_vectors_interpolated():
    # If period does not perfectly exist, it should interpolate
    recomp_Tn = np.array([0.01, 0.03, 0.05])
    recomp_PSa = np.array([1.0, 3.0, 5.0])
    
    flat_Tn = [0.02, 0.04]
    flat_PSa = [2.0, 4.0] # Expected linear values

    df = map_spectral_vectors(recomp_Tn, recomp_PSa, flat_Tn, flat_PSa)
    assert len(df) == 2
    # The linear interpolation at T=0.02 is 2.0, ratio = 2.0 / 2.0 = 1.0
    assert pytest.approx(df.iloc[0]["recomputed_psa"]) == 2.0
    assert pytest.approx(df.iloc[0]["ratio"]) == 1.0


def test_extract_flatfile_intensities():
    row = pd.Series({
        "PGA_g_N": 0.5,
        "PGV_cms_E": 10.0,
        "CAV_ms_Z": 1.5,
        "Tm_sec_N": 0.2,
        "Tn": [0.01, 0.02],
        "PSa_g_N": [0.1, 0.2],
        "PSa_RotD50": [0.15, 0.25],
        "Missing_Col": math.nan
    })
    
    extracted = extract_flatfile_intensities_for_record(row)
    assert extracted["PGA_N"] == 0.5
    assert extracted["PGV_E"] == 10.0
    assert extracted["CAV_Z"] == 1.5
    assert extracted["Tm_N"] == 0.2
    assert extracted["Tn"] == [0.01, 0.02]
    assert extracted["PSa_N"] == [0.1, 0.2]
    assert extracted["PSa_RotD50"] == [0.15, 0.25]
    assert "PGA_Z" not in extracted or math.isnan(extracted.get("PGA_Z", math.nan))


def test_compare_record_intensities():
    flat_intensities = {
        "PGA_N": 1.0,
        "PGV_N": 98.1,
        "Tn": [0.01, 0.02],
        "PSa_N": [2.0, 3.0]
    }
    
    recomp_intensities = {
        "PGA_N": 981.0,  # cm/s2
        "PGV_N": 98.1,   # cm/s
        "Tn": np.array([0.01, 0.02]),
        "PSa_N": np.array([2.0, 3.0]) # already converted to g ideally, or not? 
                                      # Wait, PSa is typically calculated in cm/s2 if not converted. 
                                      # Let's assume recomputed PSa is passed in the same units or we provide to config.
                                      # For this test, let's assume recomp passes PSa in g, PGA in cm/s2.
    }
    
    # compare_record_intensities should take conversion factors mapping
    conversion_factors = {
        "PGA_N": 1.0 / 981.0,
        "PGV_N": 1.0,
        "PSa_N": 1.0
    }
    
    report = compare_record_intensities(recomp_intensities, flat_intensities, conversion_factors)
    assert report["PGA_N"]["ratio"] == 1.0
    assert report["PGV_N"]["ratio"] == 1.0
    assert "ratio" in report["PSa_N"].columns
    assert list(report["PSa_N"]["ratio"]) == [1.0, 1.0]
