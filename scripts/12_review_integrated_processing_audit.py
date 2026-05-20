"""Review integrated processing audit classifications before Hito 3."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts

from efecto_filtrado.plotting.audit_review_plots import write_review_figures
from efecto_filtrado.validation.audit_review import (
    build_filter_baseline_time_units_check,
    build_final_decision_table,
    build_invalid_windows_review,
    build_manual_checklist,
    build_snr_smoothing_review,
    build_window_noise_quality_review,
    load_integrated_audit_components,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Review integrated processing audit classifications.")
    parser.add_argument("--audit-dir", default="outputs/04_integrated_processing_audit")
    parser.add_argument("--output-dir", default="outputs/05_integrated_processing_audit_review")
    parser.add_argument("--record-ids", nargs="*", default=None)
    parser.add_argument("--components", nargs="*", default=None)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    audit_dir = _resolve_project_path(args.audit_dir)
    output_dir = _resolve_project_path(args.output_dir)
    figures_dir = output_dir / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    component_table = load_integrated_audit_components(
        audit_dir,
        record_ids=args.record_ids,
        components=args.components,
        config=config,
    )
    noise_review = build_window_noise_quality_review(component_table, config)
    invalid_review = build_invalid_windows_review(component_table)
    smoothing_review = build_snr_smoothing_review(audit_dir, component_table)
    non_dominant_check = build_filter_baseline_time_units_check(audit_dir, component_table)
    component_table = _merge_non_dominant_flags(component_table, non_dominant_check)
    manual_checklist = build_manual_checklist(component_table)
    final_decision = build_final_decision_table(
        component_table,
        noise_review,
        invalid_review,
        smoothing_review,
        non_dominant_check,
    )

    component_table.to_csv(output_dir / "review_component_table.csv", index=False)
    noise_review.to_csv(output_dir / "review_window_noise_quality.csv", index=False)
    invalid_review.to_csv(output_dir / "review_invalid_windows.csv", index=False)
    smoothing_review.to_csv(output_dir / "review_snr_smoothing_cases.csv", index=False)
    non_dominant_check.to_csv(output_dir / "review_filter_baseline_time_units_check.csv", index=False)
    manual_checklist.to_csv(output_dir / "review_manual_checklist.csv", index=False)
    final_decision.to_csv(output_dir / "review_final_decision_table.csv", index=False)

    figures = write_review_figures(
        component_table=component_table,
        final_decision=final_decision,
        noise_review=noise_review,
        invalid_review=invalid_review,
        smoothing_review=smoothing_review,
        non_dominant_check=non_dominant_check,
        audit_dir=audit_dir,
        output_dir=figures_dir,
    )
    _write_report(output_dir, audit_dir, component_table, noise_review, invalid_review, smoothing_review, non_dominant_check, final_decision, figures)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=component_table["RecordID"].nunique() if not component_table.empty else 0,
        input_paths=[audit_dir],
    )
    print(f"Output: {output_dir}")
    print(f"Componentes revisados: {len(component_table)}")
    print(f"Figuras generadas: {len(figures)}")


def _write_report(
    output_dir: Path,
    audit_dir: Path,
    component_table: pd.DataFrame,
    noise_review: pd.DataFrame,
    invalid_review: pd.DataFrame,
    smoothing_review: pd.DataFrame,
    non_dominant_check: pd.DataFrame,
    final_decision: pd.DataFrame,
    figures: list[Path],
) -> None:
    original_counts = _counts(component_table, "original_classification")
    reviewed_counts = _counts(final_decision, "reviewed_classification")
    noise_confirmed = int((final_decision["reviewed_classification"] == "CONFIRMED_WINDOW_NOISE_QUALITY").sum()) if not final_decision.empty else 0
    smoothing_confirmed = int((final_decision["reviewed_classification"] == "CONFIRMED_SNR_SMOOTHING").sum()) if not final_decision.empty else 0
    invalid_confirmed = int((final_decision["reviewed_classification"] == "CONFIRMED_INVALID_WINDOWS").sum()) if not final_decision.empty else 0
    non_dominant_flags = _non_dominant_flag_counts(non_dominant_check)
    decision = _final_block_decision(final_decision, non_dominant_check)
    lines = [
        "# Revision de auditoria integrada de procesamiento",
        "",
        "## Objetivo",
        "",
        "Revisar visual y tabularmente las clasificaciones automaticas del Hito 2.4 antes de cerrar el bloque `f_lc`.",
        "",
        f"- Auditoria fuente: `{audit_dir}`",
        f"- Componentes revisados: `{len(component_table)}`",
        f"- Registros revisados: `{component_table['RecordID'].nunique() if not component_table.empty else 0}`",
        "",
        "## Clasificacion original",
        "",
        _df_to_markdown(original_counts),
        "",
        "## Clasificacion revisada",
        "",
        _df_to_markdown(reviewed_counts),
        "",
        "## MAINLY_WINDOW_NOISE_QUALITY",
        "",
        f"- Confirmados automaticamente: `{noise_confirmed}`.",
        "- Tipos secundarios observados:",
        "",
        _df_to_markdown(_counts(noise_review, "secondary_noise_classification")),
        "",
        "Los campos `noise_to_s_peak_ratio`, `noise_to_s_rms_ratio`, `noise_nonstationarity_index` y `contains_large_transient_boolean` quedan trazados en `review_window_noise_quality.csv`.",
        "",
        "## MAINLY_SNR_SMOOTHING",
        "",
        f"- Confirmados automaticamente: `{smoothing_confirmed}`.",
        "- Resumen de mejores variantes:",
        "",
        _df_to_markdown(smoothing_review[["RecordID", "component", "best_method", "best_b", "best_crossing_rule", "f_lc_best_variant", "improvement_fraction", "does_smoothing_explain_boolean"]] if not smoothing_review.empty else smoothing_review),
        "",
        "Esta revision distingue `smooth_ratio` de `ratio_of_smoothed_fas`; no aplica cambios al pipeline.",
        "",
        "## INVALID_WINDOWS",
        "",
        f"- Confirmados automaticamente: `{invalid_confirmed}`.",
        "",
        _df_to_markdown(invalid_review[["RecordID", "component", "non_positive_window_durations", "possible_code_interpretation_issue", "possible_h5_metadata_issue", "recommended_action"]] if not invalid_review.empty else invalid_review),
        "",
        "## Causas no dominantes",
        "",
        _df_to_markdown(non_dominant_flags),
        "",
        "La revision mantiene filtro/transferencia, baseline, alineamiento temporal y unidades como causas no dominantes salvo que un flag especifico indique lo contrario.",
        "",
        "## Implicancias sobre f_lc",
        "",
        "- No se recomienda forzar `f_lc_recomputed` para coincidir con `f_lc_H5`.",
        "- Para validacion contra la base, usar `filter_source = h5_reported`.",
        "- Para replica metodologica, mantener `filter_source = snr_recomputed`.",
        "- Para diagnostico, conservar variantes de ventanas, SNR, nfft y suavizado.",
        "",
        "## Implicancias para Hito 3",
        "",
        decision,
        "",
        "## Acciones pendientes",
        "",
        _df_to_markdown(_pending_actions(final_decision)),
        "",
        "## Figuras",
        "",
    ]
    for path in figures:
        if path.suffix.lower() == ".png":
            lines.append(f"- `{path.relative_to(output_dir)}`")
    (output_dir / "integrated_processing_audit_review_report.md").write_text("\n".join(lines), encoding="utf-8")


def _merge_non_dominant_flags(component_table: pd.DataFrame, check: pd.DataFrame) -> pd.DataFrame:
    if component_table.empty or check.empty:
        return component_table
    flag_cols = ["filter_transfer_flag", "baseline_flag", "time_alignment_flag", "units_scale_flag"]
    merged = component_table.copy()
    for _, row in check.iterrows():
        mask = (merged["RecordID"].astype(str) == str(row["RecordID"])) & (merged["component"].astype(str) == str(row["component"]))
        for col in flag_cols:
            if col in row:
                merged.loc[mask, col] = row[col]
    return merged


def _final_block_decision(final_decision: pd.DataFrame, non_dominant_check: pd.DataFrame) -> str:
    if final_decision.empty:
        return "Decision: no cerrar el bloque porque no hay componentes revisados."
    serious_reclass = final_decision["reviewed_classification"].astype(str).str.startswith("RECLASSIFIED_").any()
    uncertain_count = int((final_decision["reviewed_classification"] == "UNCERTAIN_NEEDS_MANUAL_REVIEW").sum())
    non_dominant_flags = 0
    for col in ["filter_transfer_flag", "baseline_flag", "time_alignment_flag", "units_scale_flag"]:
        if col in non_dominant_check:
            non_dominant_flags += int(non_dominant_check[col].astype(str).str.lower().isin(["true", "1"]).sum())
    if not serious_reclass and non_dominant_flags == 0:
        return (
            "Decision: cerrar el bloque de diagnostico `f_lc` y avanzar al Hito 3 usando "
            "`filter_source = h5_reported` para validacion contra la base. Mantener `snr_recomputed` "
            "como modo metodologico y dejar los casos inciertos para revision manual puntual."
        )
    return (
        "Decision: no cerrar completamente el bloque hasta revisar los componentes reclasificados o con flags "
        f"no dominantes. Componentes inciertos: {uncertain_count}; flags no dominantes: {non_dominant_flags}."
    )


def _pending_actions(final_decision: pd.DataFrame) -> pd.DataFrame:
    if final_decision.empty:
        return pd.DataFrame()
    return (
        final_decision.groupby("recommended_next_step", dropna=False)
        .size()
        .reset_index(name="component_count")
        .sort_values("component_count", ascending=False)
    )


def _non_dominant_flag_counts(check: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ["filter_transfer_flag", "baseline_flag", "time_alignment_flag", "units_scale_flag"]:
        count = int(check.get(col, pd.Series(dtype=bool)).astype(str).str.lower().isin(["true", "1"]).sum()) if not check.empty else 0
        rows.append({"flag": col, "count": count})
    return pd.DataFrame(rows)


def _counts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if df.empty or column not in df:
        return pd.DataFrame(columns=[column, "count", "percent"])
    out = df[column].astype(str).value_counts(dropna=False).reset_index()
    out.columns = [column, "count"]
    out["percent"] = 100.0 * out["count"] / out["count"].sum()
    return out


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_Sin datos._"
    display = df.head(max_rows).copy()
    for col in display.columns:
        display[col] = display[col].map(_format_cell)
    lines = ["| " + " | ".join(map(str, display.columns)) + " |"]
    lines.append("| " + " | ".join(["---"] * len(display.columns)) + " |")
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in display.columns) + " |")
    return "\n".join(lines)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        return "" if not np.isfinite(value) else f"{value:.4g}"
    if pd.isna(value):
        return ""
    return str(value).replace("|", "/")


def _resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


if __name__ == "__main__":
    main()
