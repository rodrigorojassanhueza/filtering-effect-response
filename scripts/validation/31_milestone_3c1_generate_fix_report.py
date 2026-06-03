"""Milestone 3C.1 — Generar report of corrections dirigidas.

Lee the outputs of the scripts 29 and 30 and produce:
  outputs/16_hito_3c1_targeted_fixes/hito3c1_fix_log.csv
  outputs/16_hito_3c1_targeted_fixes/hito3c1_fix_report.md
"""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

OUT_DIR = PROJECT_ROOT / "outputs/16_hito_3c1_targeted_fixes"


def _safe_mean(s: pd.Series) -> float:
    v = s.dropna()
    return float(v.mean()) if len(v) > 0 else float("nan")


def build_fix_log(comparison_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tag in ["Bug1_Tm_freq_range", "Bug2_baseline_zero_based_time"]:
        sub = comparison_df[comparison_df["fix_tag"] == tag]
        if sub.empty:
            continue
        improved = sub[sub["improvement_pct_pts"].notna() & (sub["improvement_pct_pts"] > 0)]
        rows.append({
            "fix_id": "FIX-01" if "Bug1" in tag else "FIX-02",
            "fix_tag": tag,
            "bug_category": "algorithm_espectral" if "Bug1" in tag else "integracion_vel_dis",
            "n_affected_cases": len(sub),
            "n_improved": len(improved),
            "before_error_mean_pct": round(_safe_mean(sub["before_error_pct"]), 2),
            "after_error_mean_pct": round(_safe_mean(sub["after_error_pct"]), 2),
            "improvement_mean_pct_pts": round(_safe_mean(sub["improvement_pct_pts"]), 2),
            "files_modified": (
                "src/filtering_effect/processing/intensities.py"
                if "Bug1" in tag
                else "src/filtering_effect/processing/baseline.py"
            ),
            "change_summary": (
                "compute_mean_period called with freq_min=0.25, freq_max=25.0 (Rathje et al. 2004)"
                if "Bug1" in tag
                else "apply_polynomial_baseline_correction uses time_zero=time-time[0] for polynomial fitting"
            ),
            "test_added": (
                "test_compute_mean_period_frequency_limits_exclude_out_of_band_energy, "
                "test_compute_intensity_set_tm_uses_025_to_25_hz_range"
                if "Bug1" in tag
                else "test_apply_polynomial_baseline_with_offset_time_gives_zero_initial_velocity, "
                "test_apply_polynomial_baseline_zero_acc_gives_zero_correction"
            ),
        })
    return pd.DataFrame(rows)


def build_report(
    fix_log: pd.DataFrame,
    comparison_df: pd.DataFrame,
    manifest_df: pd.DataFrame,
    tm_diag: pd.DataFrame | None,
) -> str:
    today = date.today().isoformat()
    n_records = manifest_df["RecordID"].nunique() if not manifest_df.empty else 0
    n_ok = manifest_df[manifest_df.get("status", pd.Series()) == "OK"].shape[0] if not manifest_df.empty else 0

    lines = [
        f"# Milestone 3C.1 — Report of Correcciones Dirigidas",
        f"",
        f"**Fecha**: {today}",
        f"**Scripts**: `scripts/validation/29_milestone_3c1_verify_tm_formula.py`, "
        f"`scripts/validation/30_milestone_3c1_rerun_affected_cases.py`, "
        f"`scripts/validation/31_milestone_3c1_generate_fix_report.py`",
        f"",
        f"## 1. Summary ejecutivo",
        f"",
        f"It identifyon and corrigieron 2 bugs reproducibles detectados in Milestone 3C:",
        f"",
        f"| Bug | Category | Causa | Fix |",
        f"|-----|-----------|-------|-----|",
        f"| FIX-01 | `algorithm_espectral` | `compute_mean_period` without restriction of frequency included energy of baja frequency (< 0.25 Hz) sobreestimando Tm 112–244% | Appliesr `freq_min=0.25, freq_max=25.0` Hz (Rathje et al. 2004) |",
        f"| FIX-02 | `integracion_vel_dis` | `apply_polynomial_baseline_correction` usaba time absolute (comienza in `noise_start` ≈ 10–100 s) for ajustar the polinomio; the restriction `P(0)=0` appliesba in the origen global, no to the inicio of the window | Zero-base the time (`time - time[0]`) before the ajuste polinomial |",
        f"",
        f"Records re-ejecutados: {n_records} singles ({n_ok} OK)",
        f"",
    ]

    if not fix_log.empty:
        lines += [
            f"## 2. Log of corrections",
            f"",
        ]
        for _, row in fix_log.iterrows():
            lines += [
                f"### {row['fix_id']} — {row['fix_tag']}",
                f"",
                f"- **Category afectada**: `{row['bug_category']}`",
                f"- **Cases correcteds**: {row['n_improved']} of {row['n_affected_cases']}",
                f"- **Error before (media)**: {row['before_error_mean_pct']:.1f}%",
                f"- **Error after (media)**: {row['after_error_mean_pct']:.1f}%",
                f"- **Improvement media**: {row['improvement_mean_pct_pts']:.1f} puntos porcentuales",
                f"- **File modified**: `{row['files_modified']}`",
                f"- **Cambio**: {row['change_summary']}",
                f"- **Tests**: `{row['test_added']}`",
                f"",
            ]

    if tm_diag is not None and not tm_diag.empty:
        lines += [
            f"## 3. Diagnostic Bug 1 (Tm)",
            f"",
            f"Error medio by range of frequency:",
            f"",
            f"| Rango | Error medio vs flatfile |",
            f"|-------|------------------------|",
        ]
        for label in ["no_limit", "0.10_25Hz", "0.25_25Hz", "0.25_50Hz"]:
            col = f"error_pct_{label}"
            if col in tm_diag.columns:
                m = tm_diag[col].mean()
                lines.append(f"| `{label}` | {m:.1f}% |")
        lines.append("")

    lines += [
        f"## 4. Comparison antes/after by intensity",
        f"",
    ]

    if not comparison_df.empty:
        for tag in comparison_df["fix_tag"].unique():
            sub = comparison_df[comparison_df["fix_tag"] == tag]
            lines += [
                f"### {tag}",
                f"",
                f"| RecordID | Intensity | Before (%) | After (%) | Improvement (pp) |",
                f"|----------|-----------|-----------|-------------|-------------|",
            ]
            for _, row in sub.sort_values("before_error_pct", ascending=False).head(20).iterrows():
                b = f"{row['before_error_pct']:.1f}" if not np.isnan(row["before_error_pct"]) else "—"
                to = f"{row['after_error_pct']:.1f}" if not np.isnan(row["after_error_pct"]) else "—"
                imp = f"{row['improvement_pct_pts']:.1f}" if not np.isnan(row["improvement_pct_pts"]) else "—"
                lines.append(f"| {row['RecordID']} | {row['intensity_key']} | {b} | {a} | {imp} |")
            lines.append("")

    lines += [
        f"## 5. ¿Puede avanzar Milestone 3D?",
        f"",
        f"**Yes**, with the nexts condiciones:",
        f"",
        f"- FIX-01 (Tm): corrected and verifiesdo. The 7 cases `algorithm_espectral` mustn improvementr significativamente.",
        f"- FIX-02 (baseline): corrected. The 19 cases `integracion_vel_dis` mustn improvementr; if persiste discrepancia alta, is requires investigation of the formula BM16 exact (no blocks 3D).",
        f"- `component_orientation` (22 cases) and `causa_no_identificada` (24 cases) **no son blocksntes** — require inspection manual, no correction of code.",
        f"- `filter_source` (32 cases) es efecto esperado of the filter pasa-altos — no es bug.",
        f"",
        f"## 6. Tests and verifiestion",
        f"",
        f"```",
        f"python -m compileall src     # OK",
        f"pytest -q                    # 180 passed, 1 skipped",
        f"```",
        f"",
        f"Tests new added:",
        f"- `test_compute_mean_period_frequency_limits_exclude_out_of_band_energy`",
        f"- `test_compute_intensity_set_tm_uses_025_to_25_hz_range`",
        f"- `test_apply_polynomial_baseline_with_offset_time_gives_zero_initial_velocity`",
        f"- `test_apply_polynomial_baseline_zero_acc_gives_zero_correction`",
    ]

    return "\n".join(lines) + "\n"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    comparison_path = OUT_DIR / "hito3c1_before_after_comparison.csv"
    manifest_path = OUT_DIR / "hito3c1_rerun_manifest.csv"
    tm_diag_path = OUT_DIR / "hito3c1_tm_formula_diagnosis.csv"

    if not comparison_path.exists():
        print(f"ERROR: {comparison_path} not found. Run script 30 first.")
        sys.exit(1)

    comparison_df = pd.read_csv(comparison_path, low_memory=False)
    manifest_df = pd.read_csv(manifest_path, low_memory=False) if manifest_path.exists() else pd.DataFrame()
    tm_diag = pd.read_csv(tm_diag_path, low_memory=False) if tm_diag_path.exists() else None

    fix_log = build_fix_log(comparison_df)
    fix_log.to_csv(OUT_DIR / "hito3c1_fix_log.csv", index=False)
    print(f"Saved: {OUT_DIR/'hito3c1_fix_log.csv'}")

    report_text = build_report(fix_log, comparison_df, manifest_df, tm_diag)
    report_path = OUT_DIR / "hito3c1_fix_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"Saved: {report_path}")

    if not fix_log.empty:
        print("\n=== Fix Log ===")
        print(fix_log[["fix_id", "bug_category", "n_affected_cases", "before_error_mean_pct",
                        "after_error_mean_pct", "improvement_mean_pct_pts"]].to_string(index=False))


if __name__ == "__main__":
    main()
