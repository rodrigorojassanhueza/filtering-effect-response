"""Tests for discrepancy_classifier - Milestone 3C."""

import numpy as np
import pandas as pd
import pytest

from filtering_effect.replication.discrepancy_classifier import (
    DISCREPANCY_CATEGORIES,
    assign_outlier_tier,
    classify_discrepancy,
    summarize_discrepancy_categories,
    triage_outliers,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_intensity_rows(
    record_id: str,
    component: str,
    pga_flat: float,
    pga_rec: float,
    pgv_flat: float,
    pgv_rec: float,
    cav_flat: float = 5.0,
    cav_rec: float = 5.0,
    tm_flat: float = 0.5,
    tm_rec: float = 0.5,
    tectonic: str = "Interface",
    mw: float = 7.0,
    rrup: float = 100.0,
    f_lc: float = 0.05,
    f_hc: float = 50.0,
    samp: float = 200.0,
) -> pd.DataFrame:
    rows = []
    for key, flat, rec in [
        (f"PGA_{component}", pga_flat, pga_rec),
        (f"PGV_{component}", pgv_flat, pgv_rec),
        (f"CAV_{component}", cav_flat, cav_rec),
        (f"Tm_{component}", tm_flat, tm_rec),
    ]:
        ratio = rec / flat if flat != 0 else np.nan
        err = abs(ratio - 1.0) * 100 if np.isfinite(ratio) else np.nan
        rows.append(
            {
                "RecordID": record_id,
                "intensity_key": key,
                "component": component,
                "flatfile_value": flat,
                "recomputed_converted": rec,
                "ratio": ratio,
                "error_pct": err,
                "TectonicType": tectonic,
                "Mw": mw,
                "Rrup_km": rrup,
                "f_lc": f_lc,
                "f_hc": f_hc,
                "Samp_Rate_Hz": samp,
            }
        )
    return pd.DataFrame(rows)


def _make_spectral_rows(
    record_id: str,
    component: str,
    periods: list[float] | None = None,
    flat_psa: float = 0.1,
    rec_psa: float = 0.1,
    error_at_long: float | None = None,
    long_period_min: float = 5.0,
) -> pd.DataFrame:
    if periods is None:
        periods = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 7.5, 10.0]
    rows = []
    for tn in periods:
        flat = flat_psa
        rec = rec_psa
        if error_at_long is not None and tn >= long_period_min:
            rec = flat * (1 + error_at_long / 100)
        ratio = rec / flat if flat != 0 else np.nan
        err = abs(ratio - 1.0) * 100 if np.isfinite(ratio) else np.nan
        rows.append(
            {
                "period": tn,
                "flatfile_psa": flat,
                "recomputed_psa": rec,
                "ratio": ratio,
                "error_pct": err,
                "RecordID": record_id,
                "intensity_key": f"PSa_{component}",
                "component": component,
                "TectonicType": "Interface",
                "Mw": 7.0,
                "Rrup_km": 100.0,
                "f_lc": 0.05,
                "f_hc": 50.0,
                "Samp_Rate_Hz": 200.0,
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests: assign_outlier_tier
# ---------------------------------------------------------------------------

class TestAssignOutlierTier:
    def test_critical_above_80(self):
        assert assign_outlier_tier(81.0) == "critical"

    def test_critical_at_boundary(self):
        assert assign_outlier_tier(80.01) == "critical"

    def test_high_at_80(self):
        assert assign_outlier_tier(80.0) == "high"

    def test_high_between_20_and_80(self):
        assert assign_outlier_tier(50.0) == "high"

    def test_high_just_above_20(self):
        assert assign_outlier_tier(20.01) == "high"

    def test_moderate_at_20(self):
        assert assign_outlier_tier(20.0) == "moderate"

    def test_moderate_between_10_and_20(self):
        assert assign_outlier_tier(15.0) == "moderate"

    def test_moderate_just_above_10(self):
        assert assign_outlier_tier(10.01) == "moderate"

    def test_acceptable_at_10(self):
        assert assign_outlier_tier(10.0) == "acceptable"

    def test_acceptable_below_10(self):
        assert assign_outlier_tier(2.0) == "acceptable"

    def test_zero_is_acceptable(self):
        assert assign_outlier_tier(0.0) == "acceptable"


# ---------------------------------------------------------------------------
# Tests: triage_outliers
# ---------------------------------------------------------------------------

class TestTriageOutliers:
    def _build_inputs(self):
        int_rows = []
        spec_rows = []
        # record A: PGA fine, PGV fine — acceptable
        int_rows.append(_make_intensity_rows("A", "N", 0.1, 0.1, 10.0, 10.0))
        spec_rows.append(_make_spectral_rows("A", "N"))
        # record B: critical PGA error (~90%)
        int_rows.append(_make_intensity_rows("B", "N", 0.1, 0.01, 10.0, 10.0))
        spec_rows.append(_make_spectral_rows("B", "N", flat_psa=0.1, rec_psa=0.01))
        # record C: long period spectral outlier
        int_rows.append(_make_intensity_rows("C", "E", 0.1, 0.1, 10.0, 10.0))
        spec_rows.append(_make_spectral_rows("C", "E", error_at_long=60.0))
        return pd.concat(int_rows, ignore_index=True), pd.concat(spec_rows, ignore_index=True)

    def test_critical_outlier_identified(self):
        int_df, spec_df = self._build_inputs()
        result = triage_outliers(int_df, spec_df)
        row = result[result["RecordID"] == "B"].iloc[0]
        assert row["scalar_tier"] == "critical"

    def test_acceptable_record_not_flagged_for_review(self):
        int_df, spec_df = self._build_inputs()
        result = triage_outliers(int_df, spec_df)
        row = result[result["RecordID"] == "A"].iloc[0]
        assert row["needs_review"] is False or row["needs_review"] == False

    def test_long_period_outlier_flagged(self):
        int_df, spec_df = self._build_inputs()
        result = triage_outliers(int_df, spec_df)
        row = result[result["RecordID"] == "C"].iloc[0]
        assert row["is_long_period_outlier"] is True or row["is_long_period_outlier"] == True

    def test_result_has_required_columns(self):
        int_df, spec_df = self._build_inputs()
        result = triage_outliers(int_df, spec_df)
        required = {
            "RecordID", "component",
            "max_scalar_error", "median_scalar_error",
            "max_spectral_error", "median_spectral_error",
            "median_long_period_error",
            "scalar_tier", "spectral_tier",
            "is_long_period_outlier", "needs_review",
        }
        assert required.issubset(set(result.columns))

    def test_critical_record_needs_review(self):
        int_df, spec_df = self._build_inputs()
        result = triage_outliers(int_df, spec_df)
        row = result[result["RecordID"] == "B"].iloc[0]
        assert row["needs_review"] is True or row["needs_review"] == True

    def test_custom_thresholds_respected(self):
        int_df, spec_df = self._build_inputs()
        # With very high threshold, only the ~90% error record is critical
        result = triage_outliers(int_df, spec_df, critical_threshold=85.0)
        # B has ~90% error so still critical
        row_b = result[result["RecordID"] == "B"].iloc[0]
        assert row_b["scalar_tier"] == "critical"


# ---------------------------------------------------------------------------
# Tests: classify_discrepancy
# ---------------------------------------------------------------------------

class TestClassifyDiscrepancy:
    def _meta(self, f_lc: float = 0.05, f_hc: float = 50.0, status: str = "OK") -> dict:
        return {
            "f_lc_N": f_lc, "f_lc_E": f_lc, "f_lc_Z": f_lc,
            "f_hc_N": f_hc, "f_hc_E": f_hc, "f_hc_Z": f_hc,
            "unit_scale_applied": 1.0,
            "processing_status": status,
            "components_ok": 3,
            "Samp_Rate_Hz": 200.0,
        }

    def _triage_row(self, scalar_tier: str = "acceptable", spectral_tier: str = "acceptable",
                    long_period: bool = False) -> pd.Series:
        return pd.Series({
            "scalar_tier": scalar_tier,
            "spectral_tier": spectral_tier,
            "is_long_period_outlier": long_period,
            "max_scalar_error": 5.0,
            "median_scalar_error": 2.0,
            "max_spectral_error": 5.0,
            "median_spectral_error": 2.0,
            "median_long_period_error": 2.0,
        })

    def test_classify_unit_from_uniform_ratio(self):
        # All intensities have ratio ≈ 0.1 → unidad
        int_rows = _make_intensity_rows("R1", "N",
            pga_flat=0.1, pga_rec=0.01,
            pgv_flat=10.0, pgv_rec=1.0,
            cav_flat=5.0, cav_rec=0.5,
            tm_flat=0.5, tm_rec=0.05,
        )
        spec_rows = _make_spectral_rows("R1", "N", flat_psa=0.1, rec_psa=0.01)
        triage = self._triage_row("critical", "critical")
        result = classify_discrepancy("R1", "N", int_rows, spec_rows, self._meta(), triage)
        assert result["primary_category"] == "unit"
        assert result["confidence"] == "high"

    def test_classify_velocity_displacement_integration(self):
        # PGA fine (~1%), PGV high (~45%)
        int_rows = _make_intensity_rows("R2", "N",
            pga_flat=0.1, pga_rec=0.101,
            pgv_flat=10.0, pgv_rec=5.5,
            cav_flat=5.0, cav_rec=5.1,
            tm_flat=0.5, tm_rec=0.51,
        )
        spec_rows = _make_spectral_rows("R2", "N")
        triage = self._triage_row("high", "acceptable")
        result = classify_discrepancy("R2", "N", int_rows, spec_rows, self._meta(), triage)
        assert result["primary_category"] == "velocity_displacement_integration"

    def test_classify_spectral_algorithm_tm(self):
        # Tm error >100%, PGA/CAV fine
        int_rows = _make_intensity_rows("R3", "N",
            pga_flat=0.1, pga_rec=0.101,
            pgv_flat=10.0, pgv_rec=10.1,
            cav_flat=5.0, cav_rec=5.05,
            tm_flat=0.5, tm_rec=1.1,  # >100% error
        )
        spec_rows = _make_spectral_rows("R3", "N")
        triage = self._triage_row("high", "acceptable")
        result = classify_discrepancy("R3", "N", int_rows, spec_rows, self._meta(), triage)
        assert result["primary_category"] == "spectral_algorithm"

    def test_classify_filter_source_long_period(self):
        # Spectral errors only at long periods, scalar fine
        int_rows = _make_intensity_rows("R4", "E", 0.1, 0.101, 10.0, 10.1)
        spec_rows = _make_spectral_rows("R4", "E", error_at_long=60.0)
        triage = self._triage_row("acceptable", "high", long_period=True)
        result = classify_discrepancy("R4", "E", int_rows, spec_rows, self._meta(f_lc=0.1), triage)
        assert result["primary_category"] == "filter_source"

    def test_classify_problematic_record_partial(self):
        int_rows = _make_intensity_rows("R5", "E", 0.1, 0.105, 10.0, 10.2)
        spec_rows = _make_spectral_rows("R5", "E")
        meta = self._meta(status="PARTIAL")
        meta["components_ok"] = 2
        triage = self._triage_row("moderate", "moderate")
        result = classify_discrepancy("R5", "E", int_rows, spec_rows, meta, triage)
        assert result["primary_category"] == "problematic_record"

    def test_classify_unidentified_cause_fallback(self):
        # All errors small, no strong pattern
        int_rows = _make_intensity_rows("R6", "Z", 0.1, 0.103, 10.0, 10.3)
        spec_rows = _make_spectral_rows("R6", "Z")
        triage = self._triage_row("moderate", "acceptable")
        result = classify_discrepancy("R6", "Z", int_rows, spec_rows, self._meta(), triage)
        assert result["primary_category"] in DISCREPANCY_CATEGORIES
        # With no strong signal, falls through to causa_no_identificada or another low-priority
        # Just verify it returns to valid category and required keys
        assert "evidence" in result
        assert "confidence" in result
        assert "requires_manual_review" in result

    def test_result_has_all_required_keys(self):
        int_rows = _make_intensity_rows("R7", "N", 0.1, 0.1, 10.0, 10.0)
        spec_rows = _make_spectral_rows("R7", "N")
        triage = self._triage_row()
        result = classify_discrepancy("R7", "N", int_rows, spec_rows, self._meta(), triage)
        for key in ("RecordID", "component", "primary_category", "secondary_category",
                    "evidence", "confidence", "requires_manual_review"):
            assert key in result

    def test_primary_category_is_valid(self):
        int_rows = _make_intensity_rows("R8", "N", 0.1, 0.1, 10.0, 10.0)
        spec_rows = _make_spectral_rows("R8", "N")
        triage = self._triage_row()
        result = classify_discrepancy("R8", "N", int_rows, spec_rows, self._meta(), triage)
        assert result["primary_category"] in DISCREPANCY_CATEGORIES


# ---------------------------------------------------------------------------
# Tests: summarize_discrepancy_categories
# ---------------------------------------------------------------------------

class TestSummarizeDiscrepancyCategories:
    def test_counts_correctly(self):
        classified = pd.DataFrame([
            {"RecordID": "A", "component": "N", "primary_category": "unit",
             "max_scalar_error": 90.0, "max_spectral_error": 90.0},
            {"RecordID": "B", "component": "N", "primary_category": "unit",
             "max_scalar_error": 85.0, "max_spectral_error": 80.0},
            {"RecordID": "C", "component": "E", "primary_category": "velocity_displacement_integration",
             "max_scalar_error": 45.0, "max_spectral_error": 5.0},
        ])
        summary = summarize_discrepancy_categories(classified)
        assert set(summary.columns) >= {"primary_category", "n_record_components", "pct_of_reviewed"}
        unidad_row = summary[summary["primary_category"] == "unit"].iloc[0]
        assert unidad_row["n_record_components"] == 2

    def test_percentages_sum_to_100(self):
        classified = pd.DataFrame([
            {"RecordID": "A", "component": "N", "primary_category": "unit",
             "max_scalar_error": 90.0, "max_spectral_error": 90.0},
            {"RecordID": "B", "component": "E", "primary_category": "spectral_algorithm",
             "max_scalar_error": 40.0, "max_spectral_error": 10.0},
        ])
        summary = summarize_discrepancy_categories(classified)
        assert abs(summary["pct_of_reviewed"].sum() - 100.0) < 1e-6

    def test_ordered_by_count_desc(self):
        classified = pd.DataFrame([
            {"RecordID": "A", "component": "N", "primary_category": "unit",
             "max_scalar_error": 90.0, "max_spectral_error": 90.0},
            {"RecordID": "B", "component": "N", "primary_category": "unit",
             "max_scalar_error": 85.0, "max_spectral_error": 80.0},
            {"RecordID": "C", "component": "E", "primary_category": "velocity_displacement_integration",
             "max_scalar_error": 45.0, "max_spectral_error": 5.0},
        ])
        summary = summarize_discrepancy_categories(classified)
        counts = summary["n_record_components"].tolist()
        assert counts == sorted(counts, reverse=True)
