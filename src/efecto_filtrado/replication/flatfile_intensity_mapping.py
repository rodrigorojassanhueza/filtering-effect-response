"""Mapping e interpolación de intensidades calculadas vs flatfiles (Hito 3A)."""

import math
from typing import Any

import numpy as np
import pandas as pd


def map_peak_intensity(
    recomputed_val: float, flatfile_val: float, unit_conversion_factor: float = 1.0
) -> dict[str, Any]:
    """
    Compara un valor pico recomputado vs el reportado en el flatfile.
    
    Parameters
    ----------
    recomputed_val : float
        Valor calculado por los pipelines del agente.
    flatfile_val : float
        Valor reportado en el CSV (ej. PGA_g_N).
    unit_conversion_factor : float
        Factor para multiplicar el recomputed_val y llevarlo a la unidad del flatfile.
        Ej: Si recomputed_val está en cm/s2 y flatfile en g, usar 1/981.0.
        
    Returns
    -------
    dict
        Diccionario con ratio, error_pct, y estado de la comparación.
    """
    if math.isnan(recomputed_val) and math.isnan(flatfile_val):
        return {"status": "MISSING_BOTH", "ratio": math.nan, "error_pct": math.nan}
    if math.isnan(flatfile_val):
        return {"status": "MISSING_IN_FLATFILE", "ratio": math.nan, "error_pct": math.nan}
    if math.isnan(recomputed_val):
        return {"status": "MISSING_IN_RECOMPUTED", "ratio": math.nan, "error_pct": math.nan}

    converted = float(recomputed_val) * unit_conversion_factor
    flat_val = float(flatfile_val)
    
    ratio = converted / flat_val if flat_val != 0 else math.nan
    error_pct = abs(converted - flat_val) / abs(flat_val) * 100 if flat_val != 0 else math.nan
    
    return {
        "status": "OK",
        "recomputed_converted": converted,
        "flatfile": flat_val,
        "ratio": ratio,
        "error_pct": error_pct,
    }


def map_spectral_vectors(
    recomputed_periods: np.ndarray,
    recomputed_psa: np.ndarray,
    flatfile_periods: list[float],
    flatfile_psa: list[float],
) -> pd.DataFrame:
    """
    Mapea el espectro calculado contra los puntos pre-definidos en el flatfile.
    Si un período no existe exactamente, lo interpola.
    """
    if not isinstance(flatfile_periods, list) or not isinstance(flatfile_psa, list):
        return pd.DataFrame()
    if len(flatfile_periods) != len(flatfile_psa):
        return pd.DataFrame()
        
    # Interpolamos los valores del flatfile en el grid del flatfile a partir de las curvas recomputadas
    # Se asume np.interp (x, xp, fp) donde x son los puntos a evaluar (flatfile_periods)
    interpolated_recomp = np.interp(
        x=flatfile_periods,
        xp=recomputed_periods,
        fp=recomputed_psa,
        left=math.nan,
        right=math.nan
    )
    
    df = pd.DataFrame({
        "period": flatfile_periods,
        "flatfile_psa": flatfile_psa,
        "recomputed_psa": interpolated_recomp
    })
    
    df["ratio"] = df["recomputed_psa"] / df["flatfile_psa"]
    df["error_pct"] = (df["recomputed_psa"] - df["flatfile_psa"]).abs() / df["flatfile_psa"].abs() * 100
    return df


def extract_flatfile_intensities_for_record(record_row: pd.Series) -> dict[str, Any]:
    """
    Extrae de forma normalizada las intensidades de una fila del master index.
    Mapea nombres como 'PGA_g_N' a 'PGA_N'.
    """
    mapping = {}
    
    # Single values
    single_mappings = {
        "PGA_N": "PGA_g_N", "PGA_E": "PGA_g_E", "PGA_Z": "PGA_g_Z",
        "PGV_N": "PGV_cms_N", "PGV_E": "PGV_cms_E", "PGV_Z": "PGV_cms_Z",
        "CAV_N": "CAV_ms_N", "CAV_E": "CAV_ms_E", "CAV_Z": "CAV_ms_Z",
        "Tm_N": "Tm_sec_N", "Tm_E": "Tm_sec_E", "Tm_Z": "Tm_sec_Z",
    }
    
    for norm_name, flat_name in single_mappings.items():
        val = record_row.get(flat_name, math.nan)
        if pd.notna(val) and val != -999:
            mapping[norm_name] = float(val)
            
    # Vectors (we assume they are already parsed lists if parse_vectors=True in flatfiles.py)
    # The flatfiles.py uses '_parsed' suffix normally if parse_vectors was called, 
    # but the master_index might not have '_parsed' suffix. We will check both.
    vector_mappings = {
        "Tn": ["Tn", "Tn_parsed"],
        "PSa_N": ["PSa_g_N", "PSa_g_N_parsed"],
        "PSa_E": ["PSa_g_E", "PSa_g_E_parsed"],
        "PSa_Z": ["PSa_g_Z", "PSa_g_Z_parsed"],
        "PSa_RotD00": ["PSa_RotD00", "PSa_RotD00_parsed"],
        "PSa_RotD50": ["PSa_RotD50", "PSa_RotD50_parsed"],
        "PSa_RotD100": ["PSa_RotD100", "PSa_RotD100_parsed"],
    }
    
    for norm_name, candidates in vector_mappings.items():
        for cand in candidates:
            val = record_row.get(cand)
            if isinstance(val, list):
                mapping[norm_name] = val
                break
                
    return mapping


def compare_record_intensities(
    recomputed_intensities: dict[str, Any],
    flatfile_intensities: dict[str, Any],
    conversion_factors: dict[str, float] | None = None
) -> dict[str, Any]:
    """
    Compara las intensidades consolidadas de un registro completo.
    """
    if conversion_factors is None:
        conversion_factors = {}
        
    report = {}
    
    for key, flat_val in flatfile_intensities.items():
        if key == "Tn":
            continue
            
        recomp_val = recomputed_intensities.get(key)
        if recomp_val is None:
            continue
            
        if isinstance(flat_val, list):
            # Es un vector espectral
            if "Tn" not in flatfile_intensities or "Tn" not in recomputed_intensities:
                continue
            
            flat_tn = flatfile_intensities["Tn"]
            recomp_tn = recomputed_intensities["Tn"]
            
            # Aplicar conversión si existe
            factor = conversion_factors.get(key, 1.0)
            scaled_recomp_val = np.array(recomp_val) * factor
            
            df = map_spectral_vectors(recomp_tn, scaled_recomp_val, flat_tn, flat_val)
            report[key] = df
            
        else:
            # Es un valor escalar
            factor = conversion_factors.get(key, 1.0)
            report[key] = map_peak_intensity(recomp_val, flat_val, factor)
            
    return report
