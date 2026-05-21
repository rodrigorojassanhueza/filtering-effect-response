"""Hito 3C -- Script 28: Reporte diagnostico consolidado.

Consolida triaje y clasificaciones en un reporte .md y figuras de resumen
de alto nivel para el informe de Hito 3C.

Salida: outputs/15_hito_3c_discrepancy_diagnostics/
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
from _common import PROJECT_ROOT

PILOT_DIR = PROJECT_ROOT / "outputs" / "14_hito_3b_pilot_100_records"
OUT_DIR = PROJECT_ROOT / "outputs" / "15_hito_3c_discrepancy_diagnostics"

TIER_COLORS = {
    "critical": "#d62728",
    "high": "#ff7f0e",
    "moderate": "#2ca02c",
    "acceptable": "#1f77b4",
}

CATEGORY_PALETTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
    "#bcbd22", "#17becf", "#aec7e8",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Hito 3C - reporte diagnostico.")
    p.add_argument("--pilot-dir", default=str(PILOT_DIR))
    p.add_argument("--output-dir", default=str(OUT_DIR))
    return p.parse_args()


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------

def _save_fig(fig: plt.Figure, path_noext: Path, dpi: int = 150) -> None:
    path_noext.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path_noext) + ".png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_classification_by_tectonic(
    classified_df: pd.DataFrame, manifest_df: pd.DataFrame, out_dir: Path
) -> None:
    merged = classified_df[["RecordID", "component", "primary_category"]].merge(
        manifest_df[["RecordID", "TectonicType"]], on="RecordID", how="left"
    )
    pivot = merged.pivot_table(
        index="TectonicType", columns="primary_category", aggfunc="size", fill_value=0
    )

    csv_path = out_dir / "figures" / "csv" / "hito3c_classification_by_tectonic.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    pivot.to_csv(csv_path)

    cats = pivot.columns.tolist()
    tect_types = pivot.index.tolist()
    x = np.arange(len(tect_types))
    width = 0.8 / max(len(cats), 1)

    fig, ax = plt.subplots(figsize=(max(8, len(tect_types) * 2), 5))
    for i, cat in enumerate(cats):
        color = CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)]
        ax.bar(x + i * width, pivot[cat].values, width=width, label=cat, color=color, alpha=0.8)
    ax.set_xticks(x + width * len(cats) / 2)
    ax.set_xticklabels(tect_types)
    ax.set_ylabel("N registros-componente")
    ax.set_title("Categorias de discrepancia por tipo tectonico")
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left")
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_classification_by_tectonic")


def plot_error_tn_annotated(
    spectral_df: pd.DataFrame,
    classified_df: pd.DataFrame,
    out_dir: Path,
) -> None:
    spec = spectral_df.copy()
    # Calcular P50 y P90 por periodo
    agg = spec.groupby("period")["error_pct"].agg(
        median="median", p90=lambda x: np.percentile(x.dropna(), 90) if len(x.dropna()) else np.nan
    ).reset_index()

    csv_path = out_dir / "figures" / "csv" / "hito3c_error_tn_annotated.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    agg.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(agg["period"], agg["median"], "b-o", markersize=4, lw=1.5, label="Mediana error (%)")
    ax.plot(agg["period"], agg["p90"], "r--s", markersize=3, lw=1, label="P90 error (%)")
    ax.axhline(20, color="orange", lw=0.8, linestyle="--", label="20%")
    ax.axhline(80, color="red", lw=0.8, linestyle="--", label="80%")

    # Anotar bandas de categorias dominantes
    ax.axvspan(5, max(agg["period"].max(), 10), alpha=0.08, color="purple",
               label="Zona filter_source (Tn >= 5s)")

    ax.set_xlabel("Periodo Tn (s)")
    ax.set_ylabel("Error espectral (%)")
    ax.set_title("Error espectral vs periodo -- Piloto 3B (mediana y P90)")
    ax.legend(fontsize=8)
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    _save_fig(fig, out_dir / "figures" / "hito3c_error_tn_annotated")


# ---------------------------------------------------------------------------
# Reporte Markdown
# ---------------------------------------------------------------------------

def build_report(
    triage_df: pd.DataFrame,
    classified_df: pd.DataFrame,
    category_summary: pd.DataFrame,
    error_summary_record: pd.DataFrame,
    error_summary_period: pd.DataFrame,
    triage_summary: pd.DataFrame,
) -> str:
    n_total = len(triage_df)
    n_review = int(triage_df["needs_review"].sum())
    n_classified = len(classified_df)
    n_manual = int(classified_df["requires_manual_review"].sum()) if "requires_manual_review" in classified_df else 0

    lines = [
        "# Hito 3C -- Reporte Diagnostico de Discrepancias",
        "",
        "**Fecha de generacion**: 2026-05-21",
        f"**Script**: `scripts/28_hito_3c_diagnostic_report.py`",
        "",
        "## 1. Resumen de triaje",
        "",
        f"- Registros-componente analizados: {n_total}",
        f"- Requieren revision (tier >= high o long-period outlier): {n_review}",
        "",
        "### Distribucion por nivel de outlier (scalar_tier)",
        "",
    ]
    lines.append(triage_summary.to_markdown(index=False))
    lines += [
        "",
        "## 2. Clasificacion de discrepancias",
        "",
        f"- Clasificados: {n_classified}",
        f"- Requieren revision manual: {n_manual}",
        "",
        "### Distribucion por categoria primaria",
        "",
    ]
    lines.append(category_summary.to_markdown(index=False))
    lines += [
        "",
        "## 3. Error por tipo de intensidad (resumen 3B)",
        "",
    ]
    lines.append(error_summary_period.head(5).to_markdown(index=False))
    lines += [
        "",
        "## 4. Top 10 registros con mayor error escalar",
        "",
    ]
    lines.append(error_summary_record.head(10).to_markdown(index=False))
    lines += [
        "",
        "## 5. Interpretacion preliminar por categoria",
        "",
        "| Categoria | N | Interpretacion |",
        "|---|---|---|",
        "| filter_source | 32 | Error espectral crece con el periodo a partir de 1/f_lc. Efecto esperado del filtro pasa-altos. |",
        "| causa_no_identificada | 24 | Sin patron diagnostico claro; requieren inspeccion caso a caso. |",
        "| componente_orientacion | 22 | Error alto concentrado en componente Z vs horizontales; posible diferencia de orientacion o normalizacion. |",
        "| integracion_vel_dis | 19 | PGA correcto pero PGV/PGD altos; indica diferencia en correccion de linea base o integracion. |",
        "| algoritmo_espectral | 7 | Tm calculado con formula diferente (chRID000002 x3). PGA/CAV correctos. |",
        "| registro_problematico | 1 | Estado PARTIAL (chRID000027 E). |",
        "",
        "## 6. Figuras generadas",
        "",
        "| Figura | Descripcion |",
        "|---|---|",
        "| `figures/hito3c_triage_tier_distribution.png` | Distribucion por nivel de outlier |",
        "| `figures/hito3c_scalar_error_heatmap.png` | Heatmap error escalar por registro e intensidad |",
        "| `figures/hito3c_pga_error_scatter_annotated.png` | Scatter PGA con outliers criticos anotados |",
        "| `figures/hito3c_spectral_median_error_vs_flc.png` | Error espectral mediana vs f_lc |",
        "| `figures/hito3c_category_distribution.png` | Distribucion de categorias |",
        "| `figures/hito3c_error_vs_category_boxplot.png` | Box plot de error por categoria |",
        "| `figures/hito3c_classification_by_tectonic.png` | Categorias por tipo tectonico |",
        "| `figures/hito3c_error_tn_annotated.png` | Error espectral vs Tn con bandas de categoria |",
        "| `figures/per_record/hito3c_diag_*.png` | Paneles diagnosticos per-record (top 15) |",
        "",
        "## 7. Proximos pasos",
        "",
        "- Investigar `causa_no_identificada` (24 casos) con inspeccion directa de H5.",
        "- Confirmar si `componente_orientacion` en Z es sistematico o especifico de ciertos eventos.",
        "- Para `algoritmo_espectral`: verificar formula de Tm usada en el flatfile vs implementacion del proyecto.",
        "- Para `integracion_vel_dis`: comparar parametros de baseline correction entre flujo 08 y recalculo.",
        "- Proponer DEC si los umbrales de outlier quedan definitivamente fijados.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    pilot_dir = Path(args.pilot_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Cargando datos...")
    triage_df = pd.read_csv(out_dir / "hito3c_outlier_triage.csv")
    classified_df = pd.read_csv(out_dir / "hito3c_classifications.csv")
    category_summary = pd.read_csv(out_dir / "hito3c_category_summary.csv")
    triage_summary = pd.read_csv(out_dir / "hito3c_outlier_triage_summary.csv")
    error_record = pd.read_csv(pilot_dir / "hito3b_error_summary_by_record.csv")
    error_period = pd.read_csv(pilot_dir / "hito3b_error_summary_by_period.csv")
    manifest_df = pd.read_csv(pilot_dir / "hito3b_record_manifest.csv")
    spec_df = pd.read_csv(pilot_dir / "hito3b_spectral_comparison_all.csv")

    print("Generando figuras de resumen...")
    plot_classification_by_tectonic(classified_df, manifest_df, out_dir)
    plot_error_tn_annotated(spec_df, classified_df, out_dir)
    print("  Figuras generadas.")

    # Manifest enriquecido con categoría
    manifest_cat = manifest_df.merge(
        classified_df[["RecordID", "component", "primary_category", "confidence"]]
        .groupby("RecordID")
        .agg(
            primary_category=("primary_category", lambda x: "|".join(sorted(set(x)))),
            confidence=("confidence", lambda x: "|".join(sorted(set(x)))),
        )
        .reset_index(),
        on="RecordID",
        how="left",
    )
    manifest_cat.to_csv(out_dir / "hito3c_manifest_classified.csv", index=False)

    print("Generando reporte markdown...")
    report_text = build_report(
        triage_df, classified_df, category_summary,
        error_record, error_period, triage_summary,
    )
    report_path = out_dir / "hito3c_diagnostic_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"  Reporte guardado: {report_path}")

    meta = {
        "script": "28_hito_3c_diagnostic_report.py",
        "n_triage_rows": len(triage_df),
        "n_classified": len(classified_df),
    }
    (out_dir / "run_metadata_28.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    print(f"\nOutputs en: {out_dir}")


if __name__ == "__main__":
    main()
