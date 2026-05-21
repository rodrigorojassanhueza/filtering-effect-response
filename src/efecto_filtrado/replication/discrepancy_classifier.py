"""Clasificación y triaje de discrepancias del piloto Hito 3C.

Lógica pura: sin I/O, sin matplotlib. Consumida por scripts 26, 27, 28.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Catálogo de categorías
# ---------------------------------------------------------------------------

DISCREPANCY_CATEGORIES: list[str] = [
    "mapping",
    "unidad",
    "trace_scope",
    "filter_source",
    "interpolacion_periodos",
    "componente_orientacion",
    "algoritmo_espectral",
    "integracion_vel_dis",
    "metadata_incompleta",
    "registro_problematico",
    "causa_no_identificada",
]

# Umbrales por defecto (ajustables vía argumentos CLI en los scripts)
_CRITICAL_THRESHOLD = 80.0
_HIGH_THRESHOLD = 20.0
_MODERATE_THRESHOLD = 10.0
_LONG_PERIOD_MIN_TN = 5.0


# ---------------------------------------------------------------------------
# Función 1: assign_outlier_tier
# ---------------------------------------------------------------------------

def assign_outlier_tier(
    error_pct: float,
    critical_threshold: float = _CRITICAL_THRESHOLD,
    high_threshold: float = _HIGH_THRESHOLD,
    moderate_threshold: float = _MODERATE_THRESHOLD,
) -> str:
    """Asigna nivel de outlier basado en error porcentual.

    Returns
    -------
    str
        "critical" | "high" | "moderate" | "acceptable"
    """
    if error_pct > critical_threshold:
        return "critical"
    if error_pct > high_threshold:
        return "high"
    if error_pct > moderate_threshold:
        return "moderate"
    return "acceptable"


# ---------------------------------------------------------------------------
# Función 2: triage_outliers
# ---------------------------------------------------------------------------

def triage_outliers(
    intensity_df: pd.DataFrame,
    spectral_df: pd.DataFrame,
    scalar_threshold: float = _HIGH_THRESHOLD,
    spectral_median_threshold: float = _HIGH_THRESHOLD,
    critical_threshold: float = _CRITICAL_THRESHOLD,
    long_period_min_tn: float = _LONG_PERIOD_MIN_TN,
) -> pd.DataFrame:
    """Calcula métricas de triaje por (RecordID, component).

    Parameters
    ----------
    intensity_df : pd.DataFrame
        hito3b_intensity_comparison_all.csv
    spectral_df : pd.DataFrame
        hito3b_spectral_comparison_all.csv

    Returns
    -------
    pd.DataFrame
        Una fila por (RecordID, component) con columnas de triaje.
    """
    rows = []

    groups = intensity_df.groupby(["RecordID", "component"])
    for (record_id, component), int_grp in groups:
        spec_grp = spectral_df[
            (spectral_df["RecordID"] == record_id)
            & (spectral_df["component"] == component)
        ]
        long_spec = spec_grp[spec_grp["period"] >= long_period_min_tn]

        scalar_errors = int_grp["error_pct"].dropna()
        spectral_errors = spec_grp["error_pct"].dropna()
        long_errors = long_spec["error_pct"].dropna()

        max_scalar = float(scalar_errors.max()) if len(scalar_errors) else np.nan
        med_scalar = float(scalar_errors.median()) if len(scalar_errors) else np.nan
        max_spec = float(spectral_errors.max()) if len(spectral_errors) else np.nan
        med_spec = float(spectral_errors.median()) if len(spectral_errors) else np.nan
        med_long = float(long_errors.median()) if len(long_errors) else np.nan

        scalar_tier = assign_outlier_tier(
            max_scalar if np.isfinite(max_scalar) else 0.0,
            critical_threshold=critical_threshold,
            high_threshold=scalar_threshold,
        )
        spectral_tier = assign_outlier_tier(
            med_spec if np.isfinite(med_spec) else 0.0,
            critical_threshold=critical_threshold,
            high_threshold=spectral_median_threshold,
        )

        is_long_period_outlier = (
            np.isfinite(med_long) and med_long > spectral_median_threshold
        )

        _tier_order = {"critical": 3, "high": 2, "moderate": 1, "acceptable": 0}
        needs_review = (
            _tier_order.get(scalar_tier, 0) >= _tier_order["high"]
            or _tier_order.get(spectral_tier, 0) >= _tier_order["high"]
            or is_long_period_outlier
        )

        rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "max_scalar_error": max_scalar,
                "median_scalar_error": med_scalar,
                "max_spectral_error": max_spec,
                "median_spectral_error": med_spec,
                "median_long_period_error": med_long,
                "scalar_tier": scalar_tier,
                "spectral_tier": spectral_tier,
                "is_long_period_outlier": is_long_period_outlier,
                "needs_review": needs_review,
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Función 3: classify_discrepancy
# ---------------------------------------------------------------------------

def classify_discrepancy(
    record_id: str,
    component: str,
    intensity_rows: pd.DataFrame,
    spectral_rows: pd.DataFrame,
    metadata: dict,
    triage_row: pd.Series,
) -> dict:
    """Clasifica la discrepancia de un (RecordID, component) aplicando reglas en prioridad.

    Returns
    -------
    dict
        RecordID, component, primary_category, secondary_category,
        evidence, confidence, requires_manual_review
    """
    ratios = intensity_rows["ratio"].dropna().values
    errors = intensity_rows["error_pct"].dropna().values

    pga_key = f"PGA_{component}"
    pgv_key = f"PGV_{component}"
    tm_key = f"Tm_{component}"

    pga_rows = intensity_rows[intensity_rows["intensity_key"] == pga_key]
    pgv_rows = intensity_rows[intensity_rows["intensity_key"] == pgv_key]
    tm_rows = intensity_rows[intensity_rows["intensity_key"] == tm_key]

    pga_err = float(pga_rows["error_pct"].iloc[0]) if len(pga_rows) else np.nan
    pgv_err = float(pgv_rows["error_pct"].iloc[0]) if len(pgv_rows) else np.nan
    tm_err = float(tm_rows["error_pct"].iloc[0]) if len(tm_rows) else np.nan

    pga_ratio = float(pga_rows["ratio"].iloc[0]) if len(pga_rows) else np.nan

    f_lc = float(metadata.get(f"f_lc_{component}", metadata.get("f_lc_N", 0.05)))
    status = metadata.get("processing_status", "OK")
    components_ok = metadata.get("components_ok", 3)

    long_period_min = _LONG_PERIOD_MIN_TN
    long_spec = spectral_rows[spectral_rows["period"] >= long_period_min]
    short_spec = spectral_rows[spectral_rows["period"] < long_period_min]

    med_long_err = float(long_spec["error_pct"].median()) if len(long_spec) else np.nan
    med_short_err = float(short_spec["error_pct"].median()) if len(short_spec) else np.nan
    med_all_spec = float(spectral_rows["error_pct"].median()) if len(spectral_rows) else np.nan

    # Helpers
    def _ratio_uniform_near(target: float, tol: float = 0.05) -> bool:
        """True si todos los ratios están dentro de tol de target."""
        if len(ratios) < 3:
            return False
        return bool(np.all(np.abs(ratios - target) <= tol))

    def _finite(x: float) -> bool:
        return np.isfinite(x)

    primary = "causa_no_identificada"
    secondary = None
    evidence = ""
    confidence = "low"
    requires_manual_review = False

    # --- Regla 1: unidad — ratio uniforme ≈ 0.1 o ≈ 10 ---
    if _ratio_uniform_near(0.1) or _ratio_uniform_near(10.0):
        primary = "unidad"
        target = 0.1 if _ratio_uniform_near(0.1) else 10.0
        evidence = f"todos los ratios de intensidad ≈ {target:.1f} (factor 10)"
        confidence = "high"

    # --- Regla 2: mapping — ratio uniforme pero ≠ 1 y ≠ factor 10 ---
    elif len(ratios) >= 3 and not _ratio_uniform_near(1.0, tol=0.2):
        mean_ratio = float(np.mean(ratios))
        std_ratio = float(np.std(ratios))
        if std_ratio < 0.05 * abs(mean_ratio) and abs(mean_ratio - 1.0) > 0.2:
            primary = "mapping"
            evidence = f"ratio uniforme ≈ {mean_ratio:.3f} (std={std_ratio:.4f})"
            confidence = "medium"

    # --- Regla 3: metadata_incompleta ---
    elif not _finite(f_lc) or f_lc <= 0:
        primary = "metadata_incompleta"
        evidence = f"f_lc inválido o ausente: {f_lc}"
        confidence = "high"

    # --- Regla 4: registro_problematico ---
    elif status in ("FAILED", "PARTIAL") or components_ok < 3:
        primary = "registro_problematico"
        evidence = f"status={status}, components_ok={components_ok}"
        confidence = "high"
        requires_manual_review = True

    # --- Regla 5: trace_scope ---
    # PGV/CAV error alto pero PGA bajo, con f_lc > 0.1 Hz
    elif (
        _finite(pga_err) and pga_err < 5.0
        and _finite(pgv_err) and pgv_err > 20.0
        and f_lc > 0.1
    ):
        primary = "trace_scope"
        evidence = (
            f"PGA error={pga_err:.1f}% (bajo) pero PGV error={pgv_err:.1f}% "
            f"con f_lc={f_lc:.3f} Hz > 0.1"
        )
        confidence = "medium"

    # --- Regla 6: filter_source — error espectral crece con el periodo ---
    elif (
        triage_row.get("is_long_period_outlier", False)
        and _finite(med_long_err) and _finite(med_short_err)
        and med_long_err > 2.0 * max(med_short_err, 1.0)
        and (_finite(pga_err) and pga_err < 10.0)
    ):
        primary = "filter_source"
        evidence = (
            f"error espectral crece con periodo: "
            f"mediana Tn<5s={med_short_err:.1f}% vs Tn≥5s={med_long_err:.1f}% "
            f"(f_lc={f_lc:.3f} Hz)"
        )
        confidence = "high" if med_long_err > 30.0 else "medium"

    # --- Regla 7: interpolacion_periodos — pico de error en periodos específicos ---
    elif len(spectral_rows) > 3:
        spec_errors = spectral_rows["error_pct"].dropna().values
        if len(spec_errors) >= 4:
            p90 = float(np.percentile(spec_errors, 90))
            p50 = float(np.percentile(spec_errors, 50))
            # Pico localizado: p90 muy superior a mediana pero no todo el espectro es malo
            if p90 > 50.0 and p50 < 15.0 and (_finite(pga_err) and pga_err < 10.0):
                primary = "interpolacion_periodos"
                evidence = (
                    f"pico espectral localizado: p90={p90:.1f}% vs mediana={p50:.1f}%, "
                    f"PGA error={pga_err:.1f}%"
                )
                confidence = "medium"

    # --- Regla 8: integracion_vel_dis — PGA bien pero PGV alto ---
    if primary == "causa_no_identificada":
        if (
            _finite(pga_err) and pga_err < 5.0
            and _finite(pgv_err) and pgv_err > 20.0
        ):
            primary = "integracion_vel_dis"
            evidence = (
                f"PGA error={pga_err:.1f}% (bajo) pero PGV error={pgv_err:.1f}% (alto)"
            )
            confidence = "medium"

    # --- Regla 9: algoritmo_espectral — Tm error alto, PGA/CAV bien ---
    if primary == "causa_no_identificada":
        if (
            _finite(tm_err) and tm_err > 30.0
            and _finite(pga_err) and pga_err < 5.0
        ):
            primary = "algoritmo_espectral"
            evidence = (
                f"Tm error={tm_err:.1f}% (alto) pero PGA error={pga_err:.1f}% (bajo)"
            )
            confidence = "medium"

    # --- Regla 10: componente_orientacion ---
    # (requiere datos de otras componentes del mismo registro; señal débil con datos actuales)
    # Se deja como low confidence si el error es alto solo en Z vs H
    if primary == "causa_no_identificada":
        if component == "Z" and triage_row.get("scalar_tier") in ("high", "critical"):
            primary = "componente_orientacion"
            evidence = "error alto en componente Z; posible diferencia de orientación vs H"
            confidence = "low"
            requires_manual_review = True

    # --- Fallback con requires_manual_review si error es alto ---
    if primary == "causa_no_identificada":
        if triage_row.get("scalar_tier") in ("high", "critical"):
            requires_manual_review = True
            evidence = "error alto sin patrón diagnóstico claro"
            confidence = "low"

    return {
        "RecordID": record_id,
        "component": component,
        "primary_category": primary,
        "secondary_category": secondary,
        "evidence": evidence,
        "confidence": confidence,
        "requires_manual_review": bool(requires_manual_review),
    }


# ---------------------------------------------------------------------------
# Función 4: summarize_discrepancy_categories
# ---------------------------------------------------------------------------

def summarize_discrepancy_categories(classified_df: pd.DataFrame) -> pd.DataFrame:
    """Tabla resumen de categorías de discrepancia.

    Returns
    -------
    pd.DataFrame
        Columnas: primary_category, n_record_components, pct_of_reviewed,
                  mean_max_scalar_error, mean_max_spectral_error
        Ordenada por n_record_components desc.
    """
    total = len(classified_df)
    if total == 0:
        return pd.DataFrame(
            columns=[
                "primary_category", "n_record_components",
                "pct_of_reviewed", "mean_max_scalar_error", "mean_max_spectral_error",
            ]
        )

    agg = (
        classified_df.groupby("primary_category")
        .agg(
            n_record_components=("primary_category", "count"),
            mean_max_scalar_error=("max_scalar_error", "mean"),
            mean_max_spectral_error=("max_spectral_error", "mean"),
        )
        .reset_index()
    )
    agg["pct_of_reviewed"] = agg["n_record_components"] / total * 100.0
    return agg.sort_values("n_record_components", ascending=False).reset_index(drop=True)
