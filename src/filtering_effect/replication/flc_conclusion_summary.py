"""Summary helpers for final f_lc conclusion figures."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from filtering_effect.replication.flc_impact_metrics import compute_usable_period_from_flc


FIGURE_SPECS = [
    {
        "figure_id": "fig01_flc_audit_classification_summary",
        "title": "Summary of f_lc audit classifications",
        "main_message": "The reviewed discrepancy classes are dominated by window/noise issues, with non-dominant filter, baseline, time and unit flags equal to zero in the reviewed cases.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig02_flc_and_tusable_impact",
        "title": "Database-reported versus SNR-recomputed f_lc and usable period impact",
        "main_message": "Differences between database-reported f_lc and SNR-recomputed f_lc can translate into relevant changes in usable period.",
        "recommended_use": "report",
    },
    {
        "figure_id": "fig03_representstive_noise_window_issue",
        "title": "Representative noise-window problem",
        "main_message": "A nonstationary noise window can control the reconstructed SNR and shift the SNR-recomputed f_lc.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig04_snr_smoothing_and_crossing_example",
        "title": "SNR smoothing and crossing example",
        "main_message": "In selected components, smoothing and crossing-rule choices explain much of the f_lc difference.",
        "recommended_use": "appendix",
    },
    {
        "figure_id": "fig05_invalid_windows_case",
        "title": "Invalid-window case",
        "main_message": "Some records have non-positive H5 window durations and should not be used for SNR recomputation without manual window reconstruction.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig06_corrected_transfer_and_fas_comparison",
        "title": "Corrected empirical transfer and FAS comparison",
        "main_message": "Direct FAS comparisons and denominator-masked empirical transfer avoid unstable raw-to-processed ratios near FAS zeros.",
        "recommended_use": "report",
    },
    {
        "figure_id": "fig07_processing_mode_decision_diagram",
        "title": "Decision diagram for subsequent stages",
        "main_message": "Validation, methodological replication and diagnostics use separate filter-source modes.",
        "recommended_use": "presentation",
    },
    {
        "figure_id": "fig08_flc_block_final_dashboard",
        "title": "Final conclusion dashboard",
        "main_message": "The f_lc block closes with database-reported filters for database validation and SNR-recomputed filters for methodological audit.",
        "recommended_use": "presentation",
    },
]

DATABASE_ELEMENTS_BY_FIGURE = {
    "fig01_flc_audit_classification_summary": "Bastias H5/flatfile metadata; reviewed database-validation decision tables",
    "fig02_flc_and_tusable_impact": "Database-reported f_lc from Bastias H5/flatfile metadata",
    "fig03_representstive_noise_window_issue": "Database raw record; H5 window metadata; database-reported f_lc",
    "fig04_snr_smoothing_and_crossing_example": "Database raw record; H5 window metadata; database-reported f_lc",
    "fig05_invalid_windows_case": "Database raw record; H5 window metadata",
    "fig06_corrected_transfer_and_fas_comparison": "Database raw record; Database processed record; database-reported f_lc",
    "fig07_processing_mode_decision_diagram": "Database-reported filters from Bastias H5/flatfile metadata",
    "fig08_flc_block_final_dashboard": "Database raw record; database-reported f_lc; H5 window metadata",
}

PROJECT_ELEMENTS_BY_FIGURE = {
    "fig01_flc_audit_classification_summary": "Reviewed classifications; non-dominant cause flags; recommended next-step counts",
    "fig02_flc_and_tusable_impact": "SNR-recomputed f_lc; Tusable computed by this project",
    "fig03_representstive_noise_window_issue": "Noise-window FAS; S-window FAS; SNR-recomputed f_lc; SNR curves computed by this project",
    "fig04_snr_smoothing_and_crossing_example": "Diagnostic SNR smoothing curves; SNR-recomputed f_lc; crossing-rule variants",
    "fig05_invalid_windows_case": "Invalid-window classification and recommended action from this project's audit",
    "fig06_corrected_transfer_and_fas_comparison": "Our reprocessing using database-reported filter; our reprocessing using SNR-recomputed filter; empirical transfer computed by this project",
    "fig07_processing_mode_decision_diagram": "Decision logic separating database validation, methodological replication and diagnostics",
    "fig08_flc_block_final_dashboard": "SNR-recomputed f_lc; reviewed classifications; final processing-mode recommendation",
}

TERMINOLOGY_NOTE = (
    '"Database-reported" denotes quantities read directly from the Bastias H5/flatfile metadata '
    'or Database processed record signals. "SNR-recomputed" denotes quantities obtained by the present project '
    "from the stored raw records and H5 window metadata."
)


@dataclass(frozen=True)
class ConclusionInputs:
    """Container for tables used by final conclusion figures."""

    audit_review_dir: Path
    integrated_audit_dir: Path
    component_table: pd.DataFrame
    final_decision: pd.DataFrame
    noise_review: pd.DataFrame
    invalid_review: pd.DataFrame
    smoothing_review: pd.DataFrame
    non_dominant_check: pd.DataFrame
    selected_records: pd.DataFrame


def load_conclusion_inputs(
    audit_review_dir: str | Path,
    integrated_audit_dir: str | Path,
) -> ConclusionInputs:
    """Load required and optional conclusion input tables."""
    review_root = Path(audit_review_dir)
    audit_root = Path(integrated_audit_dir)
    return ConclusionInputs(
        audit_review_dir=review_root,
        integrated_audit_dir=audit_root,
        component_table=_required_csv(review_root / "review_component_table.csv"),
        final_decision=_required_csv(review_root / "review_final_decision_table.csv"),
        noise_review=_optional_csv(review_root / "review_window_noise_quality.csv"),
        invalid_review=_optional_csv(review_root / "review_invalid_windows.csv"),
        smoothing_review=_optional_csv(review_root / "review_snr_smoothing_cases.csv"),
        non_dominant_check=_optional_csv(review_root / "review_filter_baseline_time_units_check.csv"),
        selected_records=_optional_csv(audit_root / "selected_records_for_integrated_processing_audit.csv"),
    )


def select_representstive_cases(inputs: ConclusionInputs, include_record_ids: list[str] | None = None) -> dict[str, dict[str, str]]:
    """Select representstive record/component cases for conclusion figures."""
    include_ids = {str(value) for value in include_record_ids or []}
    merged = merge_reviewed_classification(inputs.component_table, inputs.final_decision)
    cases: dict[str, dict[str, str]] = {}

    noise_df = merged[merged["reviewed_classification"] == "CONFIRMED_WINDOW_NOISE_QUALITY"].copy()
    if not noise_df.empty:
        priority = noise_df["RecordID"].astype(str).isin(include_ids)
        noise_df["_priority"] = priority.astype(int)
        noise_df["_score"] = (
            pd.to_numeric(noise_df.get("noise_nonstationarity_index"), errors="coerce").fillna(0.0)
            + pd.to_numeric(noise_df.get("noise_to_s_rms_ratio"), errors="coerce").fillna(0.0)
        )
        row = noise_df.sort_values(["_priority", "_score"], ascending=[False, False]).iloc[0]
        cases["noise"] = _case(row)

    smoothing_df = merged[merged["reviewed_classification"] == "CONFIRMED_SNR_SMOOTHING"].copy()
    preferred_smoothing = smoothing_df[
        (smoothing_df["RecordID"].astype(str) == "chRID000250") & (smoothing_df["component"].astype(str) == "N")
    ]
    if not preferred_smoothing.empty:
        cases["smoothing"] = _case(preferred_smoothing.iloc[0])
    elif not smoothing_df.empty:
        cases["smoothing"] = _case(smoothing_df.iloc[0])

    invalid_df = merged[merged["reviewed_classification"] == "CONFIRMED_INVALID_WINDOWS"].copy()
    preferred_invalid = invalid_df[invalid_df["RecordID"].astype(str) == "chRID000196"]
    if not preferred_invalid.empty:
        cases["invalid"] = _case(preferred_invalid.iloc[0])
    elif not invalid_df.empty:
        cases["invalid"] = _case(invalid_df.iloc[0])

    transfer_preferences = [
        ("chRID000250", "E"),
        ("chRID000250", "N"),
        ("chRID000253", "E"),
        ("chRID000253", "N"),
        ("chRID000253", "Z"),
    ]
    for record_id, component in transfer_preferences:
        row = merged[
            (merged["RecordID"].astype(str) == record_id)
            & (merged["component"].astype(str) == component)
            & pd.to_numeric(merged.get("f_lc_H5"), errors="coerce").notna()
            & pd.to_numeric(merged.get("f_lc_recomputed"), errors="coerce").notna()
        ]
        if not row.empty:
            cases["transfer"] = _case(row.iloc[0])
            break
    if "transfer" not in cases:
        valid = merged[
            pd.to_numeric(merged.get("f_lc_H5"), errors="coerce").notna()
            & pd.to_numeric(merged.get("f_lc_recomputed"), errors="coerce").notna()
        ]
        if not valid.empty:
            cases["transfer"] = _case(valid.iloc[0])
    return cases


def merge_reviewed_classification(component_table: pd.DataFrame, final_decision: pd.DataFrame) -> pd.DataFrame:
    """Attach reviewed classification and next-step fields to component rows."""
    if component_table.empty:
        return component_table.copy()
    if final_decision.empty:
        out = component_table.copy()
        out["reviewed_classification"] = out.get("original_classification", "")
        out["recommended_next_step"] = ""
        return out
    cols = [
        "RecordID",
        "component",
        "reviewed_classification",
        "confidence_level",
        "recommended_next_step",
    ]
    available = [col for col in cols if col in final_decision]
    merged = component_table.merge(final_decision[available], on=["RecordID", "component"], how="left")
    if "reviewed_classification" not in merged:
        merged["reviewed_classification"] = merged.get("original_classification", "")
    else:
        merged["reviewed_classification"] = merged["reviewed_classification"].fillna(merged.get("original_classification", ""))
    return merged


def get_h5_path(inputs: ConclusionInputs, record_id: str) -> Path | None:
    """Return the H5 path associated with to record id if available."""
    selected = inputs.selected_records
    if selected.empty or "h5_path" not in selected:
        return None
    match = selected[selected["RecordID"].astype(str) == str(record_id)]
    if match.empty:
        return None
    path = Path(str(match.iloc[0]["h5_path"]))
    return path if str(path) else None


def copy_input_data_tables(inputs: ConclusionInputs, output_data_dir: str | Path) -> list[Path]:
    """Copy compact input tables into the conclusion data folder."""
    output = Path(output_data_dir)
    output.mkdir(parents=True, exist_ok=True)
    tables = {
        "review_component_table.csv": inputs.component_table,
        "review_final_decision_table.csv": inputs.final_decision,
        "review_window_noise_quality.csv": inputs.noise_review,
        "review_invalid_windows.csv": inputs.invalid_review,
        "review_snr_smoothing_cases.csv": inputs.smoothing_review,
        "review_filter_baseline_time_units_check.csv": inputs.non_dominant_check,
    }
    written: list[Path] = []
    for name, df in tables.items():
        path = output / name
        df.to_csv(path, index=False)
        written.append(path)
    return written


def build_figure_manifest(figure_paths: dict[str, dict[str, Path]], output_dir: str | Path) -> pd.DataFrame:
    """Build the required figure manifest table."""
    out = Path(output_dir)
    rows = []
    specs = {item["figure_id"]: item for item in FIGURE_SPECS}
    for figure_id in [item["figure_id"] for item in FIGURE_SPECS]:
        paths = figure_paths.get(figure_id, {})
        spec = specs[figure_id]
        rows.append(
            {
                "figure_id": figure_id,
                "title": spec["title"],
                "png_path": _relative(paths.get("png"), out),
                "pdf_path": _relative(paths.get("pdf"), out),
                "svg_path": _relative(paths.get("svg"), out),
                "caption_path": f"captions/{figure_id[:5]}_caption.md",
                "input_files": "review_component_table.csv;review_final_decision_table.csv;integrated_processing_audit",
                "database_elements": DATABASE_ELEMENTS_BY_FIGURE.get(figure_id, ""),
                "project_generated_elements": PROJECT_ELEMENTS_BY_FIGURE.get(figure_id, ""),
                "main_message": spec["main_message"],
                "recommended_use": spec["recommended_use"],
            }
        )
    return pd.DataFrame(rows)


def write_captions(output_dir: str | Path, manifest: pd.DataFrame) -> list[Path]:
    """Write one caption per figure and to combined caption file."""
    caption_dir = Path(output_dir) / "captions"
    caption_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    all_lines = ["# Figure captions", ""]
    for _, row in manifest.iterrows():
        figure_id = str(row["figure_id"])
        caption_name = f"{figure_id[:5]}_caption.md"
        text = _caption_text(figure_id, row)
        path = caption_dir / caption_name
        path.write_text(text, encoding="utf-8")
        written.append(path)
        all_lines.append(text)
        all_lines.append("")
    all_path = caption_dir / "all_captions.md"
    all_path.write_text("\n".join(all_lines), encoding="utf-8")
    written.append(all_path)
    return written


def write_conclusion_report(
    output_dir: str | Path,
    inputs: ConclusionInputs,
    manifest: pd.DataFrame,
    cases: dict[str, dict[str, str]],
) -> Path:
    """Write the final conclusion-figures report."""
    out = Path(output_dir)
    reviewed_counts = _counts(inputs.final_decision, "reviewed_classification")
    next_steps = _counts(inputs.final_decision, "recommended_next_step")
    lines = [
        "# f_lc conclusion figures",
        "",
        "## Objective",
        "",
        "Create final, presentation-ready figures for the f_lc diagnostic block without modifying the processing pipeline or the source database.",
        "",
        "## Input data",
        "",
        f"- Audit review directory: `{inputs.audit_review_dir}`",
        f"- Integrated audit directory: `{inputs.integrated_audit_dir}`",
        "- Main tables: `review_component_table.csv`, `review_final_decision_table.csv`, `review_window_noise_quality.csv`, `review_invalid_windows.csv`, `review_snr_smoothing_cases.csv`.",
        "",
        "## Color convention",
        "",
        "- Database raw record: black or dark gray.",
        "- Database processed record: dark red.",
        "- Database-reported f_lc and database-reported filter: dark red.",
        "- Our reprocessing using database-reported filter: light red.",
        "- SNR-recomputed f_lc and our reprocessing using SNR-recomputed filter: blue.",
        "- Empirical: black.",
        "- Noise: gray.",
        "- S window/signal: orange.",
        "- Invalid/excluded: dark gray.",
        "",
        "## Terminology used in the conclusion figures",
        "",
        "- **Database raw record**: signal read directly from `Unprocessed_data` in the Bastias H5 file.",
        "- **Database processed record**: signal read directly from `Processed_data` in the Bastias H5 file.",
        "- **Database-reported f_lc**: low-cut frequency stored in Bastias H5/flatfile metadata.",
        "- **SNR-recomputed f_lc**: low-cut frequency obtained by this project from stored raw records, H5 windows, FAS noise/S, SNR and Konno-Ohmachi smoothing.",
        "- **Our reprocessing using database-reported filter**: this project's processing of the database raw record using the database-reported f_lc/f_hc.",
        "- **Our reprocessing using SNR-recomputed filter**: this project's processing of the database raw record using the SNR-recomputed f_lc.",
        "- **Empirical transfer**: spectral ratio computed by this project from Database processed record / Database raw record; it is not stored in the H5 file.",
        "",
        "## Figures generated",
        "",
        _df_to_markdown(manifest[["figure_id", "title", "database_elements", "project_generated_elements", "recommended_use"]]),
        "",
        "## Representative cases",
        "",
        _df_to_markdown(pd.DataFrame([{"case_type": key, **value} for key, value in cases.items()])),
        "",
        "## Reviewed classification summary",
        "",
        _df_to_markdown(reviewed_counts),
        "",
        "## Recommended next steps",
        "",
        _df_to_markdown(next_steps),
        "",
        "## Conclusions summarized by the figures",
        "",
        "- Database-reported filters are internally consistent across H5 and flatfile metadata in the reviewed cases.",
        "- SNR-recomputed f_lc does not universally reproduce the database-reported f_lc.",
        "- The dominant reviewed explanation is nonstationary or problematic noise-window quality.",
        "- Invalid windows exist and should be excluded from SNR recomputation unless windows are reconstructed.",
        "- SNR smoothing/crossing explains selected cases but is not the dominant explanation.",
        "- Filter transfer, baseline, time alignment and units were not dominant causes in the reviewed cases.",
        "- Milestone 3 should use `filter_source = h5_reported` for validation against the database.",
        "- `filter_source = snr_recomputed` remains useful for methodological replication and audit.",
        "",
        "## Empirical transfer warning",
        "",
        "Raw-to-processed transfer ratios are unstable when the raw FAS is near zero. The final transfer figure therefore shows direct FAS comparisons and to masked robust empirical transfer estimate.",
        "",
        "## Final recommendation",
        "",
        "Close the f_lc diagnostic block for the current milestone and proceed to Milestone 3 using database-reported filters for validation, while retaining SNR-recomputed filters as to separate methodological mode.",
    ]
    path = out / "flc_conclusion_figures_report.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def compute_tusable(flc: float, factor: float = 1.25) -> float:
    """Public wrapper used by tests and plotting."""
    return compute_usable_period_from_flc(flc, factor=factor)


def _case(row: pd.Series) -> dict[str, str]:
    return {"RecordID": str(row["RecordID"]), "component": str(row["component"])}


def _required_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Required input file missing: {path}")
    return pd.read_csv(path)


def _optional_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _counts(df: pd.DataFrame, column: str) -> pd.DataFrame:
    if df.empty or column not in df:
        return pd.DataFrame(columns=[column, "count", "percent"])
    counts = df[column].astype(str).value_counts(dropna=False).reset_index()
    counts.columns = [column, "count"]
    counts["percent"] = 100.0 * counts["count"] / counts["count"].sum()
    return counts


def _caption_text(figure_id: str, row: pd.Series) -> str:
    title = str(row["title"])
    main_message = str(row["main_message"])
    base = [
        f"## {figure_id}: {title}",
        "",
        f"This figure supports the following message: {main_message}",
        TERMINOLOGY_NOTE,
        "Our reprocessing refers to signals generated by this project from the Database raw record; the Database processed record is read directly from the Bastias H5 file when shown.",
    ]
    if figure_id in {"fig02_flc_and_tusable_impact", "fig08_flc_block_final_dashboard"}:
        base.append(
            "`Database-reported f_lc` denotes the official low-cut frequency in the Bastias H5/flatfile metadata, `SNR-recomputed f_lc` denotes the low-cut frequency reconstructed by this project, and `Tusable = 1 / (1.25 f_lc)`."
        )
    elif figure_id in {"fig03_representstive_noise_window_issue", "fig04_snr_smoothing_and_crossing_example"}:
        base.append(
            "`Database-reported f_lc` is treated as the database reference and `SNR-recomputed f_lc` is the SNR-based reconstruction from the stored raw records and H5 window metadata."
        )
    elif figure_id == "fig06_corrected_transfer_and_fas_comparison":
        base.append(
            "The empirical transfer is computed by this project from Database raw record and Database processed record and is shown with denominator masking because raw-to-processed ratios can become unstable when raw FAS values are near zero."
        )
    base.append(
        "The figure should not be interpreted as evidence that the source database is incorrectly processed; it indicates that the stored metadata do not support a single universal reconstruction rule."
    )
    return "\n\n".join(base) + "\n"


def _relative(path: Path | None, root: Path) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(root)).replace("\\", "/")
    except ValueError:
        return str(path)


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 30) -> str:
    if df.empty:
        return "_No data._"
    display = df.head(max_rows).copy()
    for column in display.columns:
        display[column] = display[column].map(_format_cell)
    lines = ["| " + " | ".join(map(str, display.columns)) + " |"]
    lines.append("| " + " | ".join(["---"] * len(display.columns)) + " |")
    for _, row in display.iterrows():
        lines.append("| " + " | ".join(str(row[column]) for column in display.columns) + " |")
    return "\n".join(lines)


def _format_cell(value: Any) -> str:
    if isinstance(value, float):
        if not np.isfinite(value):
            return ""
        return f"{value:.4g}"
    if value is None:
        return ""
    if isinstance(value, str) and value.lower() == "nan":
        return ""
    if isinstance(value, (np.integer, int)):
        return str(value)
    if isinstance(value, (np.floating,)):
        number = float(value)
        return f"{number:.4g}" if math.isfinite(number) else ""
    return str(value)
