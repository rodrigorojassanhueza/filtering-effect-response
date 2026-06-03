from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, data_index_path, load_config_from_args, save_direct_run_artifacts

from filtering_effect.io.paths import assert_not_inside_source
from filtering_effect.io.flc_diagnostic_plots import (
    plot_common_flc_frequency,
    plot_delta_ln_flc_by_component,
    plot_flc_h5_flatfile_consistency,
    plot_grid_match_by_padding_mode,
    plot_h5_vs_recomputed_flc_scatter,
)
from filtering_effect.replication.flc_multi_record_diagnostics import (
    aggregate_summary_to_dataframe,
    diagnose_flc_for_record,
    select_records_for_flc_diagnostics,
    summarize_flc_multi_record_results,
)


REFERENCE_RECORD_ID = "chRID000250"


def main() -> None:
    parser = add_config_arguments(
        argparse.ArgumentParser(description="Audit multi-record of selection/reporting of f_lc.")
    )
    parser.add_argument("--n-records", type=int, default=None)
    parser.add_argument("--record-ids", nargs="+", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config_from_args(args)
    paths = config["paths"]
    processing = config["processing"]
    multi_cfg = processing["02_flc_multi_record_diagnostics"]
    n_records = int(args.n_records or multi_cfg.get("default_n_records", 10))

    master_path = data_index_path(config, "master_record_index")
    pilot_path = data_index_path(config, "selected_pilot_100")
    availability_path = Path(paths["data_index_dir"]) / config["defaults"]["h5_signal_availability"]["output_summary_csv"]
    master = pd.read_csv(master_path, low_memory=False) if master_path.exists() else pd.DataFrame()
    pilot = pd.read_csv(pilot_path, low_memory=False) if pilot_path.exists() else pd.DataFrame()
    availability = pd.read_csv(availability_path, low_memory=False) if availability_path.exists() else pd.DataFrame()

    output_dir = Path(args.output_dir) if args.output_dir else Path(paths["outputs_dir"]) / "02_flc_multi_record_diagnostics"
    assert_not_inside_source(output_dir, paths["source_dataset_root"])
    output_dir.mkdir(parents=True, exist_ok=True)

    selected = select_records_for_flc_diagnostics(
        master_df=master,
        pilot_df=pilot,
        availability_df=availability,
        config=config,
        n_records=n_records,
        record_ids=args.record_ids,
    )
    if not args.record_ids:
        selected = _ensure_reference_record_selected(
            selected=selected,
            master=master,
            pilot=pilot,
            availability=availability,
            config=config,
            n_records=n_records,
        )
    selected.to_csv(output_dir / "selected_records_for_flc_diagnostics.csv", index=False)

    rows = []
    for _, row in selected.iterrows():
        rows.append(diagnose_flc_for_record(row, config))
    summary = pd.DataFrame(rows)
    aggregate = summarize_flc_multi_record_results(summary)
    aggregate_table = aggregate_summary_to_dataframe(aggregate)

    summary.to_csv(output_dir / "flc_multi_record_summary.csv", index=False)
    aggregate_table.to_csv(output_dir / "flc_multi_record_aggregate_summary.csv", index=False)

    figures = _make_figures(output_dir, summary, aggregate)
    _write_report(
        output_path=output_dir / "flc_multi_record_diagnostic_report.md",
        selected=selected,
        summary=summary,
        aggregate=aggregate,
        figures=[path.name for path in figures],
        n_requested=n_records,
        used_record_ids=args.record_ids,
    )
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(summary),
        input_paths=[master_path, pilot_path, availability_path],
    )

    print(f"Output: {output_dir}")
    print(f"Records diagnosticados: {len(summary)}")
    print(
        "H5/flatfile f_lc match: "
        f"{_count_true(summary, 'h5_flatfile_all_components_match')}/{len(summary)}"
    )
    print(
        "H5 f_lc comun N/E/Z: "
        f"{_count_true(summary, 'h5_uses_common_flc_boolean')}/{len(summary)}"
    )
    print(
        "H5 f_lc in grid next_power_of_two: "
        f"{_count_true(summary, 'grid_match_next_power_of_two_all_components')}/{len(summary)}"
    )


def _ensure_reference_record_selected(
    *,
    selected: pd.DataFrame,
    master: pd.DataFrame,
    pilot: pd.DataFrame,
    availability: pd.DataFrame,
    config: dict[str, Any],
    n_records: int,
) -> pd.DataFrame:
    if selected.empty or REFERENCE_RECORD_ID in set(selected["RecordID"].astype(str)):
        return selected
    if pilot.empty or REFERENCE_RECORD_ID not in set(pilot.get("RecordID", pd.Series(dtype=str)).astype(str)):
        return selected
    reference = select_records_for_flc_diagnostics(
        master_df=master,
        pilot_df=pilot,
        availability_df=availability,
        config=config,
        n_records=1,
        record_ids=[REFERENCE_RECORD_ID],
    )
    if reference.empty:
        return selected
    combined = pd.concat([reference, selected], ignore_index=True).drop_duplicates("RecordID", keep="first")
    return combined.head(n_records)


def _make_figures(output_dir: Path, summary: pd.DataFrame, aggregate: dict[str, Any]) -> list[Path]:
    specs = [
        (
            plot_h5_vs_recomputed_flc_scatter,
            "fig_h5_vs_recomputed_flc_scatter.png",
            "fig_h5_vs_recomputed_flc_scatter.pdf",
            (summary,),
        ),
        (
            plot_delta_ln_flc_by_component,
            "fig_delta_ln_flc_by_component.png",
            "fig_delta_ln_flc_by_component.pdf",
            (summary,),
        ),
        (
            plot_common_flc_frequency,
            "fig_common_flc_frequency.png",
            "fig_common_flc_frequency.pdf",
            (aggregate,),
        ),
        (
            plot_grid_match_by_padding_mode,
            "fig_grid_match_by_padding_mode.png",
            "fig_grid_match_by_padding_mode.pdf",
            (aggregate,),
        ),
        (
            plot_flc_h5_flatfile_consistency,
            "fig_flc_h5_flatfile_consistency.png",
            "fig_flc_h5_flatfile_consistency.pdf",
            (summary,),
        ),
    ]
    generated: list[Path] = []
    for plotter, png_name, pdf_name, plot_args in specs:
        png = output_dir / png_name
        pdf = output_dir / pdf_name
        plotter(*plot_args, png, pdf)
        generated.extend([png, pdf])
    return generated


def _write_report(
    *,
    output_path: Path,
    selected: pd.DataFrame,
    summary: pd.DataFrame,
    aggregate: dict[str, Any],
    figures: list[str],
    n_requested: int,
    used_record_ids: list[str] | None,
) -> None:
    n = len(summary)
    h5_flatfile = _count_true(summary, "h5_flatfile_all_components_match")
    h5_common = _count_true(summary, "h5_uses_common_flc_boolean")
    flat_common = _count_true(summary, "flatfile_uses_common_flc_boolean")
    grid_next = _count_true(summary, "grid_match_next_power_of_two_all_components")
    grid_none = _count_true(summary, "grid_match_none_all_components")
    grid_double = _count_true(summary, "grid_match_double_length_all_components")
    lower_pct = aggregate.get("recomputed_flc_lower_than_h5_percent", 0.0)
    greater_pct = aggregate.get("recomputed_flc_greater_than_h5_percent", 0.0)
    lines = [
        "# Audit multi-record of f_lc",
        "",
        f"- `run_datetime`: `{datetime.now().astimezone().isoformat()}`",
        f"- Records requested: `{n_requested}`",
        f"- Records diagnosticados: `{n}`",
        f"- RecordIDs especificos: `{used_record_ids or ''}`",
        "",
        "## Objective",
        "",
        "Evaluate whether the patron observed in `chRID000250` is repite in otros records pilot: `f_lc` comun N/E/Z in H5/flatfile and coincidencia exact with grids FFT, especialmente `next_power_of_two`.",
        "",
        "Do not modifica the pipeline principal or is forces coincidencia with H5.",
        "",
        "## Criteria of selection",
        "",
        "- H5 available.",
        "- Aceleracion raw N/E/Z complete.",
        "- Aceleracion processed N/E/Z complete.",
        "- Preference by velocity/displacement processeds complete.",
        "- Preference by windows H5 completes.",
        "- Diversidad reasonable in Mw, distancia, tectonic type and `LowFrec_Filter_Hz_`.",
        "",
        "## Records analizados",
        "",
        _df_to_markdown(selected.drop(columns=["selection_score"], errors="ignore")),
        "",
        "## Results main",
        "",
        f"- H5 and flatfile consistents in `f_lc`: `{h5_flatfile}/{n}` records.",
        f"- H5 usa `f_lc` comun N/E/Z: `{h5_common}/{n}` records.",
        f"- Flatfile usa `f_lc` comun N/E/Z: `{flat_common}/{n}` records.",
        f"- `f_lc` H5 cae exactly in grid FFT without padding: `{grid_none}/{n}` records.",
        f"- `f_lc` H5 cae exactly in grid FFT `next_power_of_two`: `{grid_next}/{n}` records.",
        f"- `f_lc` H5 cae exactly in grid FFT `double_length`: `{grid_double}/{n}` records.",
        f"- Comparisones component to component with `f_lc` recomputed lower that H5: `{lower_pct:.1f}%`.",
        f"- Comparisones component to component with `f_lc` recomputed higher that H5: `{greater_pct:.1f}%`.",
        "",
        "## Summary aggregated",
        "",
        _df_to_markdown(pd.DataFrame([{"metric": key, "value": value} for key, value in aggregate.items()])),
        "",
        "## Interpretacion",
        "",
        *_interpretation_lines(summary, aggregate),
        "",
        "## Recommendation",
        "",
        *_recommendation_lines(summary, aggregate),
        "",
        "## Figures generadas",
        "",
        *[f"- `{figure}`" for figure in figures],
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _interpretation_lines(summary: pd.DataFrame, aggregate: dict[str, Any]) -> list[str]:
    n = len(summary)
    if n == 0:
        return ["- There are no records sufficients for interpretar the patron."]
    lines = []
    h5_common_pct = float(aggregate.get("h5_common_flc_percent", 0.0))
    next_pct = float(aggregate.get("h5_flc_on_grid_next_power_of_two_all_components_percent", 0.0))
    lower_pct = float(aggregate.get("recomputed_flc_lower_than_h5_percent", 0.0))
    if h5_common_pct >= 70:
        lines.append("- The use of `f_lc` comun N/E/Z in H5 parece frecuente within of this sample pilot.")
    else:
        lines.append("- The use of `f_lc` comun N/E/Z in H5 no appears como claramente sistematico in this sample.")
    if next_pct >= 70:
        lines.append("- The coincidencia with grid `next_power_of_two` parece frecuente and merece tratarse como hipotesis operational.")
    else:
        lines.append("- The coincidencia with grid `next_power_of_two` no domina claramente the sample.")
    if lower_pct > 60:
        lines.append("- The pipeline current tiende to select `f_lc` lower that H5 in the comparisones component to component.")
    elif lower_pct < 40:
        lines.append("- The pipeline current no sample una tendencia dominante to subestimar `f_lc` relative to H5.")
    else:
        lines.append("- The tendencia lower/higher of the pipeline current relative to H5 es mixta.")
    lines.append(_reference_record_interpretation(summary))
    return lines


def _recommendation_lines(summary: pd.DataFrame, aggregate: dict[str, Any]) -> list[str]:
    if summary.empty:
        return ["- Repeat the audit with available records before closing the Milestone 2."]
    h5_common_pct = float(aggregate.get("h5_common_flc_percent", 0.0))
    next_pct = float(aggregate.get("h5_flc_on_grid_next_power_of_two_all_components_percent", 0.0))
    if h5_common_pct >= 70 and next_pct >= 70:
        return [
            "- No appliesr cambios automaticos todavia.",
            "- Documentar como hipotesis fuerte that the processing original reporta un `f_lc` comun by record in una grid FFT with padding to potencia of dos.",
            "- Before of scaler, implementsr esa option como modo configureble and comparela against the selection component by component.",
        ]
    return [
        "- Mantener the pipeline principal without cambios by now.",
        "- Cerrar Milestone 2 only if the nivel of discrepancia observed es aceptable for una first replica functional.",
        "- If is requires higher traceability, expand esta audit to most records before the batch of 100.",
    ]


def _reference_record_interpretation(summary: pd.DataFrame) -> str:
    if summary.empty or "RecordID" not in summary:
        return "- Do not pudo evaluate the representstividad of `chRID000250`."
    rows = summary[summary["RecordID"].astype(str) == REFERENCE_RECORD_ID]
    if rows.empty:
        return "- `chRID000250` no fue parte of esta run, by which does not evalua su representstividad."
    row = rows.iloc[0]
    traits = {
        "h5_common": bool(row.get("h5_uses_common_flc_boolean")),
        "flatfile_match": bool(row.get("h5_flatfile_all_components_match")),
        "next_grid": bool(row.get("grid_match_next_power_of_two_all_components")),
    }
    population = {
        "h5_common": _count_true(summary, "h5_uses_common_flc_boolean") >= max(1, len(summary) / 2),
        "flatfile_match": _count_true(summary, "h5_flatfile_all_components_match") >= max(1, len(summary) / 2),
        "next_grid": _count_true(summary, "grid_match_next_power_of_two_all_components") >= max(1, len(summary) / 2),
    }
    if traits == population:
        return "- `chRID000250` parece representstivo of the patterns higheritarios evaluated in this sample."
    return "- `chRID000250` comparte algunos patterns with the sample, pero no todos; tratarlo como case informativo, no neededmente representstivo."


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin data._"
    display = df.copy()
    for column in display.columns:
        display[column] = display[column].map(_format_cell)
    headers = [str(column) for column in display.columns]
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(row[column]).replace("|", "\\|") for column in display.columns) + " |")
    return "\n".join(rows)


def _format_cell(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    text = str(value)
    return text if len(text) <= 140 else text[:137] + "..."


def _count_true(df: pd.DataFrame, column: str) -> int:
    if df.empty or column not in df:
        return 0
    return int(df[column].map(_as_bool).sum())


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    return text in {"true", "1", "yes", "y", "si"}


if __name__ == "__main__":
    main()
