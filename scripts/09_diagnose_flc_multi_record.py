from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from _common import add_config_arguments, data_index_path, load_config_from_args, save_direct_run_artifacts

from efecto_filtrado.io.paths import assert_not_inside_source
from efecto_filtrado.plotting.flc_diagnostic_plots import (
    plot_common_flc_frequency,
    plot_delta_ln_flc_by_component,
    plot_flc_h5_flatfile_consistency,
    plot_grid_match_by_padding_mode,
    plot_h5_vs_recomputed_flc_scatter,
)
from efecto_filtrado.validation.flc_multi_record_diagnostics import (
    aggregate_summary_to_dataframe,
    diagnose_flc_for_record,
    select_records_for_flc_diagnostics,
    summarize_flc_multi_record_results,
)


REFERENCE_RECORD_ID = "chRID000250"


def main() -> None:
    parser = add_config_arguments(
        argparse.ArgumentParser(description="Auditoria multi-registro de seleccion/reporting de f_lc.")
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
    print(f"Registros diagnosticados: {len(summary)}")
    print(
        "H5/flatfile f_lc match: "
        f"{_count_true(summary, 'h5_flatfile_all_components_match')}/{len(summary)}"
    )
    print(
        "H5 f_lc comun N/E/Z: "
        f"{_count_true(summary, 'h5_uses_common_flc_boolean')}/{len(summary)}"
    )
    print(
        "H5 f_lc en grilla next_power_of_two: "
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
        "# Auditoria multi-registro de f_lc",
        "",
        f"- `run_datetime`: `{datetime.now().astimezone().isoformat()}`",
        f"- Registros solicitados: `{n_requested}`",
        f"- Registros diagnosticados: `{n}`",
        f"- RecordIDs especificos: `{used_record_ids or ''}`",
        "",
        "## Objetivo",
        "",
        "Evaluar si el patron observado en `chRID000250` se repite en otros registros piloto: `f_lc` comun N/E/Z en H5/flatfile y coincidencia exacta con grillas FFT, especialmente `next_power_of_two`.",
        "",
        "No se modifica el pipeline principal ni se fuerza coincidencia con H5.",
        "",
        "## Criterios de seleccion",
        "",
        "- H5 disponible.",
        "- Aceleracion cruda N/E/Z completa.",
        "- Aceleracion procesada N/E/Z completa.",
        "- Preferencia por velocidad/desplazamiento procesados completos.",
        "- Preferencia por ventanas H5 completas.",
        "- Diversidad razonable en Mw, distancia, tipo tectonico y `LowFrec_Filter_Hz_`.",
        "",
        "## Registros analizados",
        "",
        _df_to_markdown(selected.drop(columns=["selection_score"], errors="ignore")),
        "",
        "## Resultados principales",
        "",
        f"- H5 y flatfile consistentes en `f_lc`: `{h5_flatfile}/{n}` registros.",
        f"- H5 usa `f_lc` comun N/E/Z: `{h5_common}/{n}` registros.",
        f"- Flatfile usa `f_lc` comun N/E/Z: `{flat_common}/{n}` registros.",
        f"- `f_lc` H5 cae exactamente en grilla FFT sin padding: `{grid_none}/{n}` registros.",
        f"- `f_lc` H5 cae exactamente en grilla FFT `next_power_of_two`: `{grid_next}/{n}` registros.",
        f"- `f_lc` H5 cae exactamente en grilla FFT `double_length`: `{grid_double}/{n}` registros.",
        f"- Comparaciones componente a componente con `f_lc` recalculado menor que H5: `{lower_pct:.1f}%`.",
        f"- Comparaciones componente a componente con `f_lc` recalculado mayor que H5: `{greater_pct:.1f}%`.",
        "",
        "## Resumen agregado",
        "",
        _df_to_markdown(pd.DataFrame([{"metric": key, "value": value} for key, value in aggregate.items()])),
        "",
        "## Interpretacion",
        "",
        *_interpretation_lines(summary, aggregate),
        "",
        "## Recomendacion",
        "",
        *_recommendation_lines(summary, aggregate),
        "",
        "## Figuras generadas",
        "",
        *[f"- `{figure}`" for figure in figures],
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _interpretation_lines(summary: pd.DataFrame, aggregate: dict[str, Any]) -> list[str]:
    n = len(summary)
    if n == 0:
        return ["- No hay registros suficientes para interpretar el patron."]
    lines = []
    h5_common_pct = float(aggregate.get("h5_common_flc_percent", 0.0))
    next_pct = float(aggregate.get("h5_flc_on_grid_next_power_of_two_all_components_percent", 0.0))
    lower_pct = float(aggregate.get("recomputed_flc_lower_than_h5_percent", 0.0))
    if h5_common_pct >= 70:
        lines.append("- El uso de `f_lc` comun N/E/Z en H5 parece frecuente dentro de esta muestra piloto.")
    else:
        lines.append("- El uso de `f_lc` comun N/E/Z en H5 no aparece como claramente sistematico en esta muestra.")
    if next_pct >= 70:
        lines.append("- La coincidencia con grilla `next_power_of_two` parece frecuente y merece tratarse como hipotesis operacional.")
    else:
        lines.append("- La coincidencia con grilla `next_power_of_two` no domina claramente la muestra.")
    if lower_pct > 60:
        lines.append("- El pipeline actual tiende a seleccionar `f_lc` menor que H5 en las comparaciones componente a componente.")
    elif lower_pct < 40:
        lines.append("- El pipeline actual no muestra una tendencia dominante a subestimar `f_lc` respecto a H5.")
    else:
        lines.append("- La tendencia menor/mayor del pipeline actual respecto a H5 es mixta.")
    lines.append(_reference_record_interpretation(summary))
    return lines


def _recommendation_lines(summary: pd.DataFrame, aggregate: dict[str, Any]) -> list[str]:
    if summary.empty:
        return ["- Repetir la auditoria con registros disponibles antes de cerrar el Hito 2."]
    h5_common_pct = float(aggregate.get("h5_common_flc_percent", 0.0))
    next_pct = float(aggregate.get("h5_flc_on_grid_next_power_of_two_all_components_percent", 0.0))
    if h5_common_pct >= 70 and next_pct >= 70:
        return [
            "- No aplicar cambios automaticos todavia.",
            "- Documentar como hipotesis fuerte que el procesamiento original reporta un `f_lc` comun por registro en una grilla FFT con padding a potencia de dos.",
            "- Antes de escalar, implementar esa opcion como modo configurable y compararla contra la seleccion componente por componente.",
        ]
    return [
        "- Mantener el pipeline principal sin cambios por ahora.",
        "- Cerrar Hito 2 solo si el nivel de discrepancia observado es aceptable para una primera replica funcional.",
        "- Si se requiere mayor trazabilidad, ampliar esta auditoria a mas registros antes del batch de 100.",
    ]


def _reference_record_interpretation(summary: pd.DataFrame) -> str:
    if summary.empty or "RecordID" not in summary:
        return "- No se pudo evaluar la representatividad de `chRID000250`."
    rows = summary[summary["RecordID"].astype(str) == REFERENCE_RECORD_ID]
    if rows.empty:
        return "- `chRID000250` no fue parte de esta corrida, por lo que no se evalua su representatividad."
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
        return "- `chRID000250` parece representativo de los patrones mayoritarios evaluados en esta muestra."
    return "- `chRID000250` comparte algunos patrones con la muestra, pero no todos; tratarlo como caso informativo, no necesariamente representativo."


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin datos._"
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
