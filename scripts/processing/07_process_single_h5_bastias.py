from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, data_index_path, load_config_from_args, save_direct_run_artifacts

from filtering_effect.io.paths import assert_not_inside_source
from filtering_effect.io.processing_plots import (
    plot_acc_rep_vs_h5_processed,
    plot_baseline_polynomial_correction,
    plot_filter_windows_by_component,
    plot_processing_windows,
    plot_snr_by_component,
    plot_vel_dis_rep_vs_h5_processed,
)
from filtering_effect.processing.process_bastias_single import (
    component_summary_rows,
    process_single_h5_bastias,
    selected_filter_rows,
    signals_summary_rows,
    snr_curve_rows,
)
from filtering_effect.replication.compare_processed_signals import compare_record_against_h5
from filtering_effect.replication.h5_diagnostics import resolve_single_h5_target, sanitize_label, write_metadata_json


def main() -> None:
    parser = add_config_arguments(
        argparse.ArgumentParser(description="Procesa un H5 individual with una first replica Bastias/BM16.")
    )
    parser.add_argument("--record-id", default=None)
    parser.add_argument("--h5-path", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config_from_args(args)
    paths = config["paths"]
    defaults = config["defaults"]

    master_path = data_index_path(config, "master_record_index")
    selected_large_path = data_index_path(config, "selected_large_case")
    master = pd.read_csv(master_path, low_memory=False) if master_path.exists() else pd.DataFrame()
    selected_large = pd.read_csv(selected_large_path, low_memory=False) if selected_large_path.exists() else pd.DataFrame()

    target = resolve_single_h5_target(
        master_df=master,
        selected_large_case_df=selected_large,
        record_id=args.record_id,
        h5_path=args.h5_path,
        use_large_case=args.record_id is None and args.h5_path is None,
    )
    h5_path = Path(target["h5_path"])
    record_id = str(target["record_id"])
    output_root = (
        Path(args.output_dir)
        if args.output_dir
        else Path(paths["outputs_dir"]) / defaults["bastias_single_processing"]["output_dir_name"]
    )
    assert_not_inside_source(output_root, paths["source_dataset_root"])
    case_dir = output_root / sanitize_label(record_id)
    case_dir.mkdir(parents=True, exist_ok=True)

    record = process_single_h5_bastias(h5_path, config)
    _fill_metadata_from_master(record.metadata, target.get("master_row"))
    component_summary = pd.DataFrame(component_summary_rows(record))
    selected_filters = pd.DataFrame(selected_filter_rows(record))
    signals_summary = pd.DataFrame(signals_summary_rows(record))
    comparison = compare_record_against_h5(
        record.components,
        record.h5_processed_signals,
        min_samples_valid=int(defaults["bastias_single_processing"]["min_samples_valid_h5_processed"]),
    )

    component_summary.to_csv(case_dir / "component_summary.csv", index=False)
    selected_filters.to_csv(case_dir / "selected_filters.csv", index=False)
    signals_summary.to_csv(case_dir / "signals_reprocessed_summary.csv", index=False)
    comparison.to_csv(case_dir / "comparison_against_h5.csv", index=False)
    for component, result in record.components.items():
        pd.DataFrame(snr_curve_rows(result)).to_csv(case_dir / f"snr_curves_{component}.csv", index=False)

    write_metadata_json(
        {
            "metadata": record.metadata,
            "raw_metadata": record.raw_metadata,
            "processing_config": config["processing"],
            "h5_path": str(h5_path),
        },
        case_dir / "metadata_used.json",
    )
    _save_reprocessed_npz(case_dir / "reprocessed_signals.npz", record)
    figures = _make_figures(case_dir, record, config)
    _write_processing_report(
        output_path=case_dir / "processing_report.md",
        record_id=record_id,
        h5_path=h5_path,
        record=record,
        component_summary=component_summary,
        selected_filters=selected_filters,
        comparison=comparison,
        figures=[path.name for path in figures],
    )
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=case_dir,
        records_processed=1,
        input_paths=[master_path, selected_large_path, h5_path],
    )

    print(f"RecordID/H5: {record_id}")
    print(f"H5: {h5_path}")
    print(f"Output: {case_dir}")
    print(f"Component statuses: {component_summary[['component', 'status']].to_dict(orient='records')}")
    print(f"Comparison rows: {len(comparison)}")


def _make_figures(case_dir: Path, record, config: dict) -> list[Path]:
    order = int(config["processing"]["filter"]["order"])
    specs = [
        (plot_snr_by_component, "fig_snr_by_component.png", "fig_snr_by_component.pdf", {}),
        (
            plot_filter_windows_by_component,
            "fig_filter_windows_by_component.png",
            "fig_filter_windows_by_component.pdf",
            {"order": order},
        ),
        (plot_acc_rep_vs_h5_processed, "fig_acc_rep_vs_h5_processed.png", "fig_acc_rep_vs_h5_processed.pdf", {}),
        (
            plot_vel_dis_rep_vs_h5_processed,
            "fig_vel_dis_rep_vs_h5_processed.png",
            "fig_vel_dis_rep_vs_h5_processed.pdf",
            {},
        ),
        (
            plot_baseline_polynomial_correction,
            "fig_baseline_polynomial_correction.png",
            "fig_baseline_polynomial_correction.pdf",
            {},
        ),
        (plot_processing_windows, "fig_processing_windows.png", "fig_processing_windows.pdf", {}),
    ]
    generated: list[Path] = []
    for plotter, png_name, pdf_name, kwargs in specs:
        png = case_dir / png_name
        pdf = case_dir / pdf_name
        plotter(record, png, pdf, **kwargs)
        generated.extend([png, pdf])
    return generated


def _save_reprocessed_npz(output_path: Path, record) -> None:
    arrays = {}
    for component, result in record.components.items():
        arrays[f"time_{component}"] = result.time
        arrays[f"acc_raw_demeaned_{component}"] = result.acc_raw_demeaned
        arrays[f"acc_filtered_{component}"] = result.acc_filtered
        arrays[f"acc_corrected_{component}"] = result.acc_corrected
        arrays[f"vel_corrected_{component}"] = result.vel_corrected
        arrays[f"disp_corrected_{component}"] = result.disp_corrected
    np.savez_compressed(output_path, **arrays)


def _fill_metadata_from_master(metadata: dict, master_row) -> None:
    if master_row is None or getattr(master_row, "empty", False):
        return
    for key in ["RecordID", "EventID", "StationID", "Mw", "TectonicType"]:
        value = master_row.get(key) if hasattr(master_row, "get") else None
        current = metadata.get(key)
        if (current is None or str(current).lower() == "nan") and value is not None:
            metadata[key] = value


def _write_processing_report(
    *,
    output_path: Path,
    record_id: str,
    h5_path: Path,
    record,
    component_summary: pd.DataFrame,
    selected_filters: pd.DataFrame,
    comparison: pd.DataFrame,
    figures: list[str],
) -> None:
    metadata = record.metadata
    windows = _window_table(record)
    warnings = _collect_warnings(record)
    warning_lines = [f"- {warning}" for warning in warnings] if warnings else ["- Sin warnings."]
    lines = [
        "# Processing Bastias/BM16 of un H5 individual",
        "",
        f"- `RecordID`: `{record_id}`",
        f"- `H5`: `{h5_path}`",
        f"- `run_datetime`: `{datetime.now().astimezone().isoformat()}`",
        f"- `EventID`: `{metadata.get('EventID', '')}`",
        f"- `StationID`: `{metadata.get('StationID', '')}`",
        f"- `Mw`: `{metadata.get('Mw', '')}`",
        "",
        "> Este milestone usa windows H5 ya existing and no implements pickers P/S.",
        "",
        "## Windows used",
        "",
        _df_to_markdown(windows),
        "",
        "## Summary by component",
        "",
        _df_to_markdown(component_summary),
        "",
        "## Filters H5 vs recomputeds",
        "",
        _df_to_markdown(selected_filters),
        "",
        "## Comparison against H5 processed",
        "",
        _df_to_markdown(comparison),
        "",
        "## Warnings",
        "",
        *warning_lines,
        "",
        "## Figures generadas",
        "",
        *[f"- `{figure}`" for figure in figures],
        "",
        "## Notas sobre differences esperables",
        "",
        "- Do not expect coincidencia perfecta in este milestone.",
        "- Posibles causas: taper no implementsdo, padding distinto, definicion exact of FAS, normalizescion of Fourier, high-cut distinto, correccion of linea base distinta, windows no equivalents or convencion of filter in frequency diferente.",
        "- No manual parameters were adjusted parameters manualmente for forzar coincidencia.",
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _window_table(record) -> pd.DataFrame:
    rows = []
    for component, result in record.components.items():
        for name, window in result.windows.items():
            rows.append(
                {
                    "component": component,
                    "window": name,
                    "start": window.start,
                    "end": window.end,
                    "duration": window.duration,
                }
            )
    return pd.DataFrame(rows)


def _collect_warnings(record) -> list[str]:
    warnings = list(record.warnings)
    for component, result in record.components.items():
        warnings.extend([f"{component}: {warning}" for warning in result.warnings])
    return warnings


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin data._"
    display = df.fillna("")
    headers = [str(column) for column in display.columns]
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(row[column]).replace("|", "\\|") for column in display.columns) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
