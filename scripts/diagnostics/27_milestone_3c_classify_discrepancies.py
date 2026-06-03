"""Milestone 3C — Script 27: Classification of discrepancias.

Applies classify_discrepancy to cada (RecordID, component) with needs_review=True.
Produce tabla of classifications and figures diagnostics per-record for top N.

Output: outputs/15_hito_3c_discrepancy_diagnostics/
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parent))
import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT

from filtering_effect.replication.discrepancy_classifier import (
    DISCREPANCY_CATEGORIES,
    classify_discrepancy,
    summarize_discrepancy_categories,
)

TIER_COLORS = {
    "critical": "#d62728",
    "high": "#ff7f0e",
    "moderate": "#2ca02c",
    "acceptable": "#1f77b4",
}
CONFIDENCE_COLORS = {"high": "#1a9641", "medium": "#fdae61", "low": "#d7191c"}

PILOT_DIR = PROJECT_ROOT / "outputs" / "14_hito_3b_pilot_100_records"
OUT_DIR = PROJECT_ROOT / "outputs" / "15_hito_3c_discrepancy_diagnostics"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Milestone 3C - classification of discrepancias.")
    p.add_argument("--pilot-dir", default=str(PILOT_DIR))
    p.add_argument("--output-dir", default=str(OUT_DIR))
    p.add_argument("--top-n", type=int, default=15, help="Records for figures individuales")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Core logic
# ---------------------------------------------------------------------------

def classify_all_reviewed_records(
    triage_df: pd.DataFrame,
    intensity_df: pd.DataFrame,
    spectral_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
) -> pd.DataFrame:
    """Itera sobre triage_df[needs_review], applies classify_discrepancy."""
    to_review = triage_df[triage_df["needs_review"]].copy()
    manifest_lookup = manifest_df.set_index("RecordID").to_dict("index")

    results = []
    for _, triage_row in to_review.iterrows():
        record_id = triage_row["RecordID"]
        component = triage_row["component"]

        int_rows = intensity_df[
            (intensity_df["RecordID"] == record_id)
            & (intensity_df["component"] == component)
        ]
        spec_rows = spectral_df[
            (spectral_df["RecordID"] == record_id)
            & (spectral_df["component"] == component)
        ]
        meta = manifest_lookup.get(record_id, {})

        result = classify_discrepancy(
            record_id, component, int_rows, spec_rows, meta, triage_row
        )
        result["scalar_tier"] = triage_row["scalar_tier"]
        result["spectral_tier"] = triage_row["spectral_tier"]
        result["max_scalar_error"] = triage_row["max_scalar_error"]
        result["max_spectral_error"] = triage_row["max_spectral_error"]
        result["median_scalar_error"] = triage_row["median_scalar_error"]
        result["median_spectral_error"] = triage_row["median_spectral_error"]
        results.append(result)

    df = pd.DataFrame(results)
    if not df.empty:
        df = df.sort_values("max_scalar_error", ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, path_noext: Path, dpi: int = 150) -> None:
    path_noext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_noext) + ".png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_category_distribution(classified_df: pd.DataFrame, out_dir: Path) -> None:
    summary = summarize_discrepancy_categories(classified_df)

    csv_path = out_dir / "figures" / "csv" / "hito3c_category_distribution.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(8, max(4, len(summary) * 0.5)))
    colors = plt.cm.tab10(np.linspace(0, 1, len(summary)))
    ax.barh(summary["primary_category"], summary["n_record_components"], color=colors)
    for i, (_, row) in enumerate(summary.iterrows()):
        ax.text(
            row["n_record_components"] + 0.2, i,
            f"{row['n_record_components']} ({row['pct_of_reviewed']:.0f}%)",
            va="center", fontsize=8,
        )
    ax.set_xlabel("N records-component")
    ax.set_title("Distribution of categorys of discrepancia — Milestone 3C")
    ax.invert_yaxis()
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_category_distribution")


def plot_error_vs_category_boxplot(
    classified_df: pd.DataFrame, intensity_df: pd.DataFrame, out_dir: Path
) -> None:
    merged = classified_df[["RecordID", "component", "primary_category"]].merge(
        intensity_df[["RecordID", "component", "error_pct"]], on=["RecordID", "component"], how="left"
    )

    csv_path = out_dir / "figures" / "csv" / "hito3c_error_vs_category_boxplot.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(csv_path, index=False)

    cats = (
        classified_df.groupby("primary_category")["max_scalar_error"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )
    data = [merged[merged["primary_category"] == cat]["error_pct"].dropna().values for cat in cats]

    fig, ax = plt.subplots(figsize=(10, 5))
    bp = ax.boxplot(data, tick_labels=cats, patch_artist=True, vert=True)
    colors = plt.cm.tab10(np.linspace(0, 1, len(cats)))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    ax.set_ylabel("error_pct (%)")
    ax.set_title("Distribution of error scaler by category")
    plt.xticks(rotation=30, ha="right")
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_error_vs_category_boxplot")


def plot_per_record_diagnostic_panel(
    record_id: str,
    component: str,
    intensity_rows: pd.DataFrame,
    spectral_rows: pd.DataFrame,
    classification: dict,
    out_dir: Path,
    f_lc: float = np.nan,
) -> None:
    per_dir = out_dir / "figures" / "per_record"
    csv_dir = out_dir / "figures" / "csv" / "per_record"
    per_dir.mkdir(parents=True, exist_ok=True)
    csv_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        f"{record_id} — {component}  |  "
        f"{classification['primary_category']} ({classification['confidence']})",
        fontsize=10,
    )

    # --- Panel 0: scatter scaleres ---
    ax = axes[0]
    keys = intensity_rows["intensity_key"].tolist()
    flat_vals = intensity_rows["flatfile_value"].tolist()
    rec_vals = intensity_rows["recomputed_converted"].tolist()
    errs = intensity_rows["error_pct"].tolist()
    colors = [
        TIER_COLORS.get(
            "critical" if (e is not None and np.isfinite(e) and e > 80) else
            "high" if (e is not None and np.isfinite(e) and e > 20) else
            "moderate" if (e is not None and np.isfinite(e) and e > 10) else
            "acceptable", "#999999"
        )
        for e in errs
    ]
    ax.scatter(flat_vals, rec_vals, c=colors, s=60, zorder=3)
    for k, fv, rv in zip(keys, flat_vals, rec_vals):
        ax.annotate(k.split("_")[0], (fv, rv), fontsize=6, xytext=(3, 3), textcoords="offset points")
    lims_all = [v for v in flat_vals + rec_vals if v is not None and np.isfinite(v)]
    if lims_all:
        lo, hi = min(lims_all) * 0.8, max(lims_all) * 1.2
        ax.plot([lo, hi], [lo, hi], "k--", lw=0.8)
    ax.set_xlabel("Flatfile")
    ax.set_ylabel("Recomputed")
    ax.set_title("Intensityes scaleres")

    # --- Panel 1: error_pct vs Tn ---
    ax = axes[1]
    if not spectral_rows.empty:
        sp_sorted = spectral_rows.sort_values("period")
        ax.plot(sp_sorted["period"], sp_sorted["error_pct"], "o-", markersize=3, lw=1)
        ax.axhline(20, color="orange", lw=0.8, linestyle="--", label="20%")
        ax.axhline(80, color="red", lw=0.8, linestyle="--", label="80%")
        if np.isfinite(f_lc) and f_lc > 0:
            t_usable = 1.0 / f_lc
            ax.axvline(t_usable, color="purple", lw=0.8, linestyle=":", label=f"1/f_lc={t_usable:.1f}s")
        ax.set_xlabel("Period (s)")
        ax.set_ylabel("error_pct (%)")
        ax.set_title("Error espectral vs Tn")
        ax.legend(fontsize=6)
    else:
        ax.text(0.5, 0.5, "Sin data espectrales", ha="center", va="center", transform=ax.transAxes)

    # --- Panel 2: tabla of classification ---
    ax = axes[2]
    ax.axis("off")
    table_data = [
        ["RecordID", record_id],
        ["Component", component],
        ["Category", classification["primary_category"]],
        ["Confianza", classification["confidence"]],
        ["Review manual", str(classification["requires_manual_review"])],
        ["Evidencia", classification["evidence"][:60]],
        ["Scalar tier", classification.get("scalar_tier", "—")],
        ["Spectral tier", classification.get("spectral_tier", "—")],
    ]
    tbl = ax.table(
        cellText=table_data, colWidths=[0.35, 0.65],
        cellLoc="left", loc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    ax.set_title("Classification")

    fig.tight_layout()
    name = f"hito3c_diag_{record_id}_{component}"
    _save_fig(fig, per_dir / name)

    # CSV source
    csv_out = csv_dir / (name + ".csv")
    combined = pd.concat([
        intensity_rows[["intensity_key", "flatfile_value", "recomputed_converted", "error_pct"]].assign(type="scalar"),
        spectral_rows[["period", "flatfile_psa", "recomputed_psa", "error_pct"]].rename(
            columns={"period": "intensity_key", "flatfile_psa": "flatfile_value",
                     "recomputed_psa": "recomputed_converted"}
        ).assign(type="spectral") if not spectral_rows.empty else pd.DataFrame(),
    ], ignore_index=True)
    combined.to_csv(csv_out, index=False)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    pilot_dir = Path(args.pilot_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    triage_path = out_dir / "hito3c_outlier_triage.csv"
    if not triage_path.exists():
        raise FileNotFoundError(
            f"Ejecutar first 26_milestone_3c_outlier_triage.py. No encontrado: {triage_path}"
        )

    print("Cargando data...")
    triage_df = pd.read_csv(triage_path)
    int_df = pd.read_csv(pilot_dir / "hito3b_intensity_comparison_all.csv")
    spec_df = pd.read_csv(pilot_dir / "hito3b_spectral_comparison_all.csv")
    manifest_df = pd.read_csv(pilot_dir / "hito3b_record_manifest.csv")

    print(f"  Records-component to clasificar: {triage_df['needs_review'].sum()}")

    print("Clasificando discrepancias...")
    classified_df = classify_all_reviewed_records(triage_df, int_df, spec_df, manifest_df)

    class_path = out_dir / "hito3c_classifications.csv"
    classified_df.to_csv(class_path, index=False)
    print(f"  Clasificaciones guardadas: {class_path}")

    summary = summarize_discrepancy_categories(classified_df)
    summary.to_csv(out_dir / "hito3c_category_summary.csv", index=False)

    print("\n--- Summary of categorys ---")
    print(summary.to_string(index=False))

    print("\nGenerating figures of categorys...")
    plot_category_distribution(classified_df, out_dir)
    plot_error_vs_category_boxplot(classified_df, int_df, out_dir)

    # Figures per-record for top N
    top_records = classified_df.head(args.top_n)
    manifest_lookup = manifest_df.set_index("RecordID").to_dict("index")
    print(f"\nGenerating figures diagnostics for top {args.top_n} outliers...")
    for i, (_, row) in enumerate(top_records.iterrows()):
        rid, comp = row["RecordID"], row["component"]
        int_rows = int_df[(int_df["RecordID"] == rid) & (int_df["component"] == comp)]
        spec_rows = spec_df[(spec_df["RecordID"] == rid) & (spec_df["component"] == comp)]
        meta = manifest_lookup.get(rid, {})
        f_lc = float(meta.get(f"f_lc_{comp}", np.nan))
        plot_per_record_diagnostic_panel(
            rid, comp, int_rows, spec_rows, row.to_dict(), out_dir, f_lc=f_lc
        )
        print(f"  [{i+1}/{args.top_n}] {rid} {comp} -> {row['primary_category']}")

    # Checklist review manual
    manual = classified_df[classified_df["requires_manual_review"]].copy()
    manual_path = out_dir / "hito3c_manual_review_checklist.csv"
    manual[["RecordID", "component", "primary_category", "confidence", "evidence",
            "max_scalar_error", "max_spectral_error"]].to_csv(manual_path, index=False)
    print(f"\nRecords for revision manual: {len(manual)}  -> {manual_path}")

    # Metadata
    meta_run = {
        "script": "27_milestone_3c_classify_discrepancies.py",
        "n_classified": len(classified_df),
        "n_manual_review": len(manual),
        "top_n_figures": args.top_n,
    }
    (out_dir / "run_metadata_27.json").write_text(
        json.dumps(meta_run, indent=2), encoding="utf-8"
    )

    print(f"\nOutputs en: {out_dir}")


if __name__ == "__main__":
    main()
