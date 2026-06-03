"""Milestone 3C — Script 26: Triaje of outliers of the pilot 3B.

Carga the CSV of Milestone 3B, applies triage_outliers, produce the tabla de
triaje rankeada and figures of distribution general.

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
    assign_outlier_tier,
    triage_outliers,
)

TIER_COLORS = {
    "critical": "#d62728",
    "high": "#ff7f0e",
    "moderate": "#2ca02c",
    "acceptable": "#1f77b4",
}
TIER_ORDER = ["critical", "high", "moderate", "acceptable"]

PILOT_DIR = PROJECT_ROOT / "outputs" / "14_hito_3b_pilot_100_records"
OUT_DIR = PROJECT_ROOT / "outputs" / "15_hito_3c_discrepancy_diagnostics"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Milestone 3C - triaje of outliers.")
    p.add_argument("--pilot-dir", default=str(PILOT_DIR))
    p.add_argument("--output-dir", default=str(OUT_DIR))
    p.add_argument("--scalar-threshold", type=float, default=20.0)
    p.add_argument("--spectral-median-threshold", type=float, default=20.0)
    p.add_argument("--critical-threshold", type=float, default=80.0)
    p.add_argument("--long-period-min-tn", type=float, default=5.0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def load_3b_outputs(pilot_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    int_df = pd.read_csv(pilot_dir / "hito3b_intensity_comparison_all.csv")
    spec_df = pd.read_csv(pilot_dir / "hito3b_spectral_comparison_all.csv")
    manifest_df = pd.read_csv(pilot_dir / "hito3b_record_manifest.csv")
    status_df = pd.read_csv(pilot_dir / "hito3b_run_status_by_record.csv")
    return int_df, spec_df, manifest_df, status_df


def run_triage(
    intensity_df: pd.DataFrame,
    spectral_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    status_df: pd.DataFrame,
    scalar_threshold: float,
    spectral_median_threshold: float,
    critical_threshold: float,
    long_period_min_tn: float,
) -> pd.DataFrame:
    triage_df = triage_outliers(
        intensity_df,
        spectral_df,
        scalar_threshold=scalar_threshold,
        spectral_median_threshold=spectral_median_threshold,
        critical_threshold=critical_threshold,
        long_period_min_tn=long_period_min_tn,
    )
    triage_df = triage_df.merge(
        manifest_df[["RecordID", "TectonicType", "Mw", "Rrup_km", "f_lc_N", "f_lc_E", "f_lc_Z",
                     "f_hc_N", "f_hc_E", "f_hc_Z", "processing_status", "unit_scale_applied"]],
        on="RecordID",
        how="left",
    )
    triage_df = triage_df.merge(status_df[["RecordID", "status"]], on="RecordID", how="left")
    triage_df = triage_df.sort_values("max_scalar_error", ascending=False).reset_index(drop=True)
    return triage_df


def build_triage_summary(triage_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tier in TIER_ORDER:
        mask = triage_df["scalar_tier"] == tier
        rows.append({
            "tier": tier,
            "n_record_components_scalar": int(mask.sum()),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, path_noext: Path, dpi: int = 150) -> None:
    path_noext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_noext) + ".png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_tier_distribution(triage_df: pd.DataFrame, out_dir: Path) -> None:
    counts = triage_df.groupby("scalar_tier")["RecordID"].count().reindex(TIER_ORDER, fill_value=0)
    csv_path = out_dir / "figures" / "csv" / "hito3c_triage_tier_distribution.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    counts.reset_index(name="n").rename(columns={"scalar_tier": "tier"}).to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = [TIER_COLORS[t] for t in TIER_ORDER]
    ax.bar(TIER_ORDER, counts.values, color=colors, edgecolor="white")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 0.3, str(v), ha="center", fontsize=10)
    ax.set_xlabel("Nivel of outlier (scalar_tier)")
    ax.set_ylabel("N records-component")
    ax.set_title("Distribution of niveles of outlier — Pilot 3B")
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_triage_tier_distribution")


def plot_scalar_heatmap(
    intensity_df: pd.DataFrame, triage_df: pd.DataFrame, out_dir: Path
) -> None:
    reviewed = triage_df[triage_df["scalar_tier"].isin(["critical", "high", "moderate"])][
        "RecordID"
    ].unique()
    sub = intensity_df[intensity_df["RecordID"].isin(reviewed)].copy()
    if sub.empty:
        return
    pivot = sub.pivot_table(index="RecordID", columns="intensity_key", values="error_pct", aggfunc="max")
    pivot = pivot.reindex(
        triage_df[triage_df["RecordID"].isin(reviewed)]
        .drop_duplicates("RecordID")
        .sort_values("max_scalar_error", ascending=False)["RecordID"]
    )

    csv_path = out_dir / "figures" / "csv" / "hito3c_scalar_error_heatmap.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pivot.to_csv(csv_path)

    fig, ax = plt.subplots(figsize=(12, max(4, len(pivot) * 0.3)))
    im = ax.imshow(pivot.values, aspect="auto", vmin=0, vmax=100, cmap="RdYlGn_r")
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels(pivot.columns, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels(pivot.index, fontsize=7)
    plt.colorbar(im, ax=ax, label="error_pct")
    ax.set_title("Error (%) by record and intensity type (tier ≥ moderate)")
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_scalar_error_heatmap")


def plot_pga_scatter_annotated(
    intensity_df: pd.DataFrame, triage_df: pd.DataFrame, out_dir: Path
) -> None:
    pga = intensity_df[intensity_df["intensity_key"].str.startswith("PGA_")].copy()
    pga = pga.merge(triage_df[["RecordID", "component", "scalar_tier"]], on=["RecordID", "component"], how="left")

    csv_path = out_dir / "figures" / "csv" / "hito3c_pga_error_scatter_annotated.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pga[["RecordID", "component", "flatfile_value", "recomputed_converted", "error_pct", "scalar_tier"]].to_csv(
        csv_path, index=False
    )

    fig, ax = plt.subplots(figsize=(6, 6))
    for tier in TIER_ORDER:
        sub = pga[pga["scalar_tier"] == tier]
        ax.scatter(
            sub["flatfile_value"], sub["recomputed_converted"],
            c=TIER_COLORS[tier], label=tier, alpha=0.7, s=25, zorder=3,
        )
    # Anotar outliers critical
    crit = pga[pga["scalar_tier"] == "critical"]
    for _, row in crit.iterrows():
        ax.annotate(
            f"{row['RecordID']}\n{row['component']}",
            (row["flatfile_value"], row["recomputed_converted"]),
            fontsize=5, color="darkred",
            xytext=(4, 4), textcoords="offset points",
        )
    lims = [
        min(pga["flatfile_value"].min(), pga["recomputed_converted"].min()) * 0.9,
        max(pga["flatfile_value"].max(), pga["recomputed_converted"].max()) * 1.1,
    ]
    ax.plot(lims, lims, "k--", lw=0.8, label="1:1")
    ax.set_xlabel("PGA flatfile (g)")
    ax.set_ylabel("PGA recomputed (g)")
    ax.set_title("PGA: flatfile vs recomputed — outliers anotados")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_pga_error_scatter_annotated")


def plot_spectral_median_vs_flc(
    spectral_df: pd.DataFrame, manifest_df: pd.DataFrame, triage_df: pd.DataFrame, out_dir: Path
) -> None:
    med_spec = (
        spectral_df.groupby(["RecordID", "component"])["error_pct"]
        .median()
        .reset_index()
        .rename(columns={"error_pct": "median_spectral_error"})
    )
    # Obtener f_lc by component from manifest
    flc_rows = []
    for _, row in manifest_df.iterrows():
        for comp in ["N", "E", "Z"]:
            flc_rows.append({
                "RecordID": row["RecordID"],
                "component": comp,
                "f_lc": row.get(f"f_lc_{comp}", np.nan),
            })
    flc_df = pd.DataFrame(flc_rows)
    merged = med_spec.merge(flc_df, on=["RecordID", "component"], how="left")
    merged = merged.merge(triage_df[["RecordID", "component", "spectral_tier"]], on=["RecordID", "component"], how="left")

    csv_path = out_dir / "figures" / "csv" / "hito3c_spectral_median_error_vs_flc.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(6, 5))
    for tier in TIER_ORDER:
        sub = merged[merged["spectral_tier"] == tier]
        ax.scatter(sub["f_lc"], sub["median_spectral_error"],
                   c=TIER_COLORS[tier], label=tier, alpha=0.7, s=25)
    ax.set_xlabel("f_lc (Hz)")
    ax.set_ylabel("Median error espectral (%)")
    ax.set_title("Error espectral median vs f_lc by component")
    ax.legend(fontsize=8)
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_spectral_median_error_vs_flc")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    pilot_dir = Path(args.pilot_dir)
    out_dir = Path(args.output_dir)
    fig_dir = out_dir / "figures"
    fig_csv_dir = fig_dir / "csv"
    for d in [out_dir, fig_dir, fig_csv_dir]:
        d.mkdir(parents=True, exist_ok=True)

    print("Cargando outputs of Milestone 3B...")
    int_df, spec_df, manifest_df, status_df = load_3b_outputs(pilot_dir)
    print(f"  intensity rows: {len(int_df):,}  |  spectral rows: {len(spec_df):,}")

    print("Ejecutando triaje...")
    triage_df = run_triage(
        int_df, spec_df, manifest_df, status_df,
        scalar_threshold=args.scalar_threshold,
        spectral_median_threshold=args.spectral_median_threshold,
        critical_threshold=args.critical_threshold,
        long_period_min_tn=args.long_period_min_tn,
    )

    triage_path = out_dir / "hito3c_outlier_triage.csv"
    triage_df.to_csv(triage_path, index=False)
    print(f"  Triaje guardado: {triage_path}")

    summary = build_triage_summary(triage_df)
    summary_path = out_dir / "hito3c_outlier_triage_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n--- Summary of triaje ---")
    print(summary.to_string(index=False))
    print(f"\nRecords-component that require review: {triage_df['needs_review'].sum()}")

    print("\nGenerating figures...")
    plot_tier_distribution(triage_df, out_dir)
    plot_scalar_heatmap(int_df, triage_df, out_dir)
    plot_pga_scatter_annotated(int_df, triage_df, out_dir)
    plot_spectral_median_vs_flc(spec_df, manifest_df, triage_df, out_dir)
    print("  Figures generadas.")

    # Guardar metadata of execution
    meta = {
        "script": "26_milestone_3c_outlier_triage.py",
        "pilot_dir": str(pilot_dir),
        "thresholds": {
            "scalar_threshold": args.scalar_threshold,
            "spectral_median_threshold": args.spectral_median_threshold,
            "critical_threshold": args.critical_threshold,
            "long_period_min_tn": args.long_period_min_tn,
        },
        "n_record_components": len(triage_df),
        "n_needs_review": int(triage_df["needs_review"].sum()),
    }
    (out_dir / "run_metadata_26.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    print(f"\nOutputs en: {out_dir}")


if __name__ == "__main__":
    main()
