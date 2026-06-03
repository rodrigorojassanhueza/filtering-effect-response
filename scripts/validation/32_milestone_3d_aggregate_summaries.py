"""Milestone 3D — Summaries aggregateds finales post-corrections 3C.1.

Lee outputs 14 (pilot 100), 15 (diagnostic 3C) and 16 (fixes 3C.1).
Genera summaries finales of intensities, spectra, outliers and modos of failure,
junto with figures diagnostics with CSV source.

Outputs: outputs/17_hito_3d_validation_report/
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

OUT_DIR = PROJECT_ROOT / "outputs/17_hito_3d_validation_report"
FIG_DIR = OUT_DIR / "figures"
CSV_DIR = FIG_DIR / "csv"

PILOT_DIR = PROJECT_ROOT / "outputs/14_hito_3b_pilot_100_records"
TRIAGE_DIR = PROJECT_ROOT / "outputs/15_hito_3c_discrepancy_diagnostics"
FIX_DIR = PROJECT_ROOT / "outputs/16_hito_3c1_targeted_fixes"

INTENSITIES_ORDER = ["PGA", "PGV", "CAV", "Tm"]


def _mkdir() -> None:
    for d in [OUT_DIR, FIG_DIR, CSV_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def _load_pilot_intensity() -> pd.DataFrame:
    return pd.read_csv(PILOT_DIR / "hito3b_intensity_comparison_all.csv", low_memory=False)


def _load_pilot_spectral() -> pd.DataFrame:
    return pd.read_csv(PILOT_DIR / "hito3b_spectral_comparison_all.csv", low_memory=False)


def _load_triage() -> pd.DataFrame:
    return pd.read_csv(TRIAGE_DIR / "hito3c_outlier_triage.csv", low_memory=False)


def _load_classifications() -> pd.DataFrame:
    return pd.read_csv(TRIAGE_DIR / "hito3c_classifications.csv", low_memory=False)


def _load_fix_comparison() -> pd.DataFrame:
    p = FIX_DIR / "hito3c1_before_after_comparison.csv"
    if p.exists():
        return pd.read_csv(p, low_memory=False)
    return pd.DataFrame()


def _apply_fixes(intensity_df: pd.DataFrame, fix_df: pd.DataFrame) -> pd.DataFrame:
    """Override error_pct for Tm records with post-fix values."""
    if fix_df.empty:
        return intensity_df.copy()
    fix_tm = fix_df[fix_df["fix_tag"] == "Bug1_Tm_freq_range"].copy()
    if fix_tm.empty:
        return intensity_df.copy()

    df = intensity_df.copy()
    fix_index = {
        (str(r.RecordID), str(r.intensity_key), str(r.component)): r.after_error_pct
        for r in fix_tm.itertuples(index=False)
    }
    for i, row in df.iterrows():
        key = (str(row["RecordID"]), str(row["intensity_key"]), str(row["component"]))
        if key in fix_index and not np.isnan(fix_index[key]):
            df.at[i, "error_pct"] = fix_index[key]
    return df


def build_intensity_summary(intensity_df: pd.DataFrame) -> pd.DataFrame:
    """Summary by intensity_key: n, mean, median, p90, max error_pct."""
    rows = []
    for key in intensity_df["intensity_key"].unique():
        sub = intensity_df[intensity_df["intensity_key"] == key]["error_pct"].dropna()
        if sub.empty:
            continue
        rows.append({
            "intensity_key": key,
            "n": len(sub),
            "mean_error_pct": round(sub.mean(), 2),
            "median_error_pct": round(sub.median(), 2),
            "p90_error_pct": round(sub.quantile(0.90), 2),
            "max_error_pct": round(sub.max(), 2),
        })
    df = pd.DataFrame(rows)
    order = {k: i for i, k in enumerate(["PGA_N", "PGA_E", "PGA_Z",
                                          "PGV_N", "PGV_E", "PGV_Z",
                                          "CAV_N", "CAV_E", "CAV_Z",
                                          "Tm_N", "Tm_E", "Tm_Z"])}
    df["_order"] = df["intensity_key"].map(order).fillna(99)
    df = df.sort_values("_order").drop(columns=["_order"])
    return df


def build_spectral_summary(spectral_df: pd.DataFrame) -> pd.DataFrame:
    """Summary by period: n, mean, median, p90, max error_pct."""
    rows = []
    for period in sorted(spectral_df["period"].unique()):
        sub = spectral_df[spectral_df["period"] == period]["error_pct"].dropna()
        if sub.empty:
            continue
        rows.append({
            "period_s": round(period, 4),
            "n": len(sub),
            "mean_error_pct": round(sub.mean(), 2),
            "median_error_pct": round(sub.median(), 2),
            "p90_error_pct": round(sub.quantile(0.90), 2),
            "max_error_pct": round(sub.max(), 2),
        })
    return pd.DataFrame(rows)


def build_outlier_inventory(triage_df: pd.DataFrame, class_df: pd.DataFrame) -> pd.DataFrame:
    """Join triage tiers with categories from classification."""
    cat_cols = ["RecordID", "component", "primary_category", "secondary_category",
                "confidence", "requires_manual_review"]
    cat_available = [c for c in cat_cols if c in class_df.columns]
    merged = triage_df.merge(class_df[cat_available], on=["RecordID", "component"], how="left")
    keep = ["RecordID", "component", "scalar_tier", "spectral_tier", "is_long_period_outlier",
            "max_scalar_error", "median_scalar_error", "max_spectral_error", "median_spectral_error",
            "primary_category", "secondary_category", "confidence", "requires_manual_review",
            "TectonicType", "Mw", "Rrup_km", "f_lc_N", "f_hc_N", "processing_status"]
    keep = [c for c in keep if c in merged.columns]
    return merged[keep].sort_values("max_scalar_error", ascending=False).reset_index(drop=True)


def build_failure_modes_summary(class_df: pd.DataFrame, triage_df: pd.DataFrame) -> pd.DataFrame:
    """Mode of failure summary: n cases, mean errors, tier breakdown."""
    if class_df.empty:
        return pd.DataFrame()
    # Merge with triage for columns not already in class_df
    triage_cols = ["RecordID", "component", "is_long_period_outlier"]
    extra = [c for c in triage_cols if c not in class_df.columns]
    triage_sub = triage_df[["RecordID", "component"] + [c for c in ["is_long_period_outlier"]
                             if c in triage_df.columns]].copy()
    merged = class_df.merge(triage_sub, on=["RecordID", "component"], how="left")

    rows = []
    for cat in sorted(merged["primary_category"].unique()):
        sub = merged[merged["primary_category"] == cat]
        rows.append({
            "primary_category": cat,
            "n_cases": len(sub),
            "pct_of_total": round(100 * len(sub) / len(merged), 1),
            "mean_max_scalar_error": round(sub["max_scalar_error"].mean(), 1),
            "n_critical": (sub["scalar_tier"] == "critical").sum(),
            "n_high": (sub["scalar_tier"] == "high").sum(),
            "n_moderate": (sub["scalar_tier"] == "moderate").sum(),
            "n_acceptable": (sub["scalar_tier"] == "acceptable").sum(),
            "n_long_period": sub["is_long_period_outlier"].sum(),
            "n_requires_manual": sub.get("requires_manual_review", pd.Series(False)).sum(),
        })
    return pd.DataFrame(rows).sort_values("n_cases", ascending=False)


def _savefig(fig: plt.Figure, stem: str) -> None:
    for ext in ["png", "pdf"]:
        subdir = FIG_DIR / ext
        subdir.mkdir(parents=True, exist_ok=True)
        fig.savefig(subdir / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_scatter_intensity(intensity_df: pd.DataFrame, key: str) -> None:
    sub = intensity_df[intensity_df["intensity_key"] == key].dropna(
        subset=["flatfile_value", "recomputed_converted"])
    if sub.empty:
        return

    csv_row = sub[["RecordID", "component", "flatfile_value", "recomputed_converted", "error_pct",
                    "TectonicType"]].copy()
    csv_row.to_csv(CSV_DIR / f"scatter_{key}.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    colors = {"Interface": "#1f77b4", "Inslab": "#ff7f0e", "ShallowCrust": "#2ca02c"}
    for ttype, grp in sub.groupby("TectonicType"):
        ax.scatter(grp["flatfile_value"], grp["recomputed_converted"],
                   color=colors.get(ttype, "gray"), label=ttype, s=18, alpha=0.75)
    lims = [min(sub["flatfile_value"].min(), sub["recomputed_converted"].min()) * 0.9,
            max(sub["flatfile_value"].max(), sub["recomputed_converted"].max()) * 1.1]
    ax.plot(lims, lims, "k--", lw=0.8, label="1:1")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Flatfile (reported)")
    ax.set_ylabel("Recomputed")
    ax.set_title(f"{key} — reported vs recomputed\n(post-3C.1, n={len(sub)})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    _savefig(fig, f"scatter_{key}")


def plot_error_vs_period(spectral_df: pd.DataFrame) -> None:
    spec_summary = build_spectral_summary(spectral_df)
    if spec_summary.empty:
        return
    spec_summary.to_csv(CSV_DIR / "error_vs_Tn.csv", index=False)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.fill_between(spec_summary["period_s"], spec_summary["median_error_pct"],
                    spec_summary["p90_error_pct"], alpha=0.25, color="#1f77b4", label="Median–P90")
    ax.plot(spec_summary["period_s"], spec_summary["median_error_pct"],
            color="#1f77b4", lw=1.5, label="Median")
    ax.plot(spec_summary["period_s"], spec_summary["mean_error_pct"],
            color="#ff7f0e", lw=1.2, ls="--", label="Media")
    ax.axhline(10, color="gray", lw=0.7, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("Period (s)")
    ax.set_ylabel("Error (%)")
    ax.set_title("Error espectral PSa vs period\n(post-3C.1, pilot 100 records)")
    ax.legend(fontsize=8)
    ax.set_ylim(0, min(spec_summary["p90_error_pct"].max() * 1.15, 200))
    fig.tight_layout()
    _savefig(fig, "error_vs_Tn")


def plot_tier_distribution(triage_df: pd.DataFrame) -> None:
    tiers = ["critical", "high", "moderate", "acceptable"]
    scalar_counts = triage_df["scalar_tier"].value_counts().reindex(tiers, fill_value=0)
    spectral_counts = triage_df["spectral_tier"].value_counts().reindex(tiers, fill_value=0)

    csv_data = pd.DataFrame({"tier": tiers, "scalar_n": scalar_counts.values,
                              "spectral_n": spectral_counts.values})
    csv_data.to_csv(CSV_DIR / "tier_distribution.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    colors = ["#d62728", "#ff7f0e", "#bcbd22", "#2ca02c"]
    for ax, counts, title in zip(axes, [scalar_counts, spectral_counts],
                                  ["Scalar (PGA/PGV/CAV/Tm)", "Spectral (PSa)"]):
        bars = ax.bar(tiers, counts.values, color=colors)
        ax.set_title(f"Tier distribution — {title}")
        ax.set_ylabel("N components")
        for bar, v in zip(bars, counts.values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    str(v), ha="center", va="bottom", fontsize=9)
    fig.suptitle(f"Distribution of tiers — {len(triage_df)} components")
    fig.tight_layout()
    _savefig(fig, "tier_distribution")


def plot_category_distribution(class_df: pd.DataFrame) -> None:
    if class_df.empty:
        return
    counts = class_df["primary_category"].value_counts()
    counts.to_frame("n").to_csv(CSV_DIR / "category_distribution.csv")

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.barh(counts.index[::-1], counts.values[::-1], color="#1f77b4")
    ax.set_xlabel("N cases")
    ax.set_title("Modos of failure dominbefore — Milestone 3C (105 classifications)")
    for i, (cat, n) in enumerate(zip(counts.index[::-1], counts.values[::-1])):
        ax.text(n + 0.3, i, str(n), va="center", fontsize=8)
    fig.tight_layout()
    _savefig(fig, "category_distribution")


def plot_fix_comparison(fix_df: pd.DataFrame) -> None:
    if fix_df.empty:
        return
    tm_fix = fix_df[fix_df["fix_tag"] == "Bug1_Tm_freq_range"].copy()
    if tm_fix.empty:
        return
    tm_fix_clean = tm_fix.dropna(subset=["before_error_pct", "after_error_pct"])
    tm_fix_clean.to_csv(CSV_DIR / "fix_tm_before_after.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(tm_fix_clean["before_error_pct"], tm_fix_clean["after_error_pct"],
               s=25, alpha=0.75, color="#1f77b4")
    lmax = max(tm_fix_clean["before_error_pct"].max(), tm_fix_clean["after_error_pct"].max()) * 1.05
    ax.plot([0, lmax], [0, lmax], "k--", lw=0.8, label="sin improvement")
    ax.set_xlabel("Error Tm before (%)")
    ax.set_ylabel("Error Tm after (%)")
    ax.set_title("FIX-01 Tm: before vs despues\n(restriction frequencys 0.25-25 Hz)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _savefig(fig, "fix_tm_before_after")


def main() -> None:
    _mkdir()

    print("Cargando data...")
    intensity_df = _load_pilot_intensity()
    spectral_df = _load_pilot_spectral()
    triage_df = _load_triage()
    class_df = _load_classifications()
    fix_df = _load_fix_comparison()

    # Apply 3C.1 fixes to Tm error values
    intensity_fixed = _apply_fixes(intensity_df, fix_df)

    print("Generating summaryes finales...")
    int_summary = build_intensity_summary(intensity_fixed)
    spec_summary = build_spectral_summary(spectral_df)
    outlier_inv = build_outlier_inventory(triage_df, class_df)
    failure_modes = build_failure_modes_summary(class_df, triage_df)

    int_summary.to_csv(OUT_DIR / "hito3d_intensity_summary_final.csv", index=False)
    spec_summary.to_csv(OUT_DIR / "hito3d_spectral_summary_final.csv", index=False)
    outlier_inv.to_csv(OUT_DIR / "hito3d_outlier_inventory.csv", index=False)
    failure_modes.to_csv(OUT_DIR / "hito3d_failure_modes_summary.csv", index=False)
    print(f"  Intensity summary: {len(int_summary)} rows")
    print(f"  Spectral summary: {len(spec_summary)} periods")
    print(f"  Outlier inventory: {len(outlier_inv)} components")
    print(f"  Failure modes: {len(failure_modes)} categorias")

    print("\nGenerating figures...")
    for key in ["PGA_N", "PGA_E", "PGA_Z", "PGV_N", "PGV_E", "PGV_Z",
                "CAV_N", "CAV_E", "CAV_Z", "Tm_N", "Tm_E", "Tm_Z"]:
        plot_scatter_intensity(intensity_fixed, key)

    plot_error_vs_period(spectral_df)
    plot_tier_distribution(triage_df)
    plot_category_distribution(class_df)
    plot_fix_comparison(fix_df)

    print(f"\nOutputs en: {OUT_DIR}")
    print("Script 32 completedo.")


if __name__ == "__main__":
    main()
