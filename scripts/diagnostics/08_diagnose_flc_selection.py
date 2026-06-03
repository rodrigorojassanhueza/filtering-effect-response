from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, data_index_path, load_config_from_args, save_direct_run_artifacts

from filtering_effect.io.h5_reader import get_h5_record_summary, read_all_available_signals
from filtering_effect.io.paths import assert_not_inside_source
from filtering_effect.io.flc_diagnostic_plots import (
    plot_common_flc_hypotheses,
    plot_flc_sensitivity_heatmap,
    plot_frequency_grid_near_h5_flc,
    plot_snr_variants_by_component,
)
from filtering_effect.replication.flc_diagnostics import (
    COMPONENTS,
    FLCVariantSpec,
    build_base_specs,
    build_fas_normalization_specs,
    build_taper_padding_specs,
    build_window_specs,
    check_frequency_grid_for_target,
    compare_h5_flatfile_filter_values,
    compute_flc_variant_for_component,
    find_all_snr_crossings,
    flatten_variant_result,
    get_reference_flc_values,
    select_flc_with_rule,
    test_common_flc_hypotheses as evaluate_common_flc_hypotheses,
)
from filtering_effect.replication.h5_diagnostics import resolve_single_h5_target, sanitize_label


def main() -> None:
    parser = add_config_arguments(
        argparse.ArgumentParser(description="Diagnostica differences in the selection of f_lc by SNR.")
    )
    parser.add_argument("--record-id", default=None)
    parser.add_argument("--h5-path", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config_from_args(args)
    paths = config["paths"]
    defaults = config["defaults"]
    processing = config["processing"]

    master_path = data_index_path(config, "master_record_index")
    selected_large_path = data_index_path(config, "selected_large_case")
    master = pd.read_csv(master_path, low_memory=False) if master_path.exists() else pd.DataFrame()
    selected_large = pd.read_csv(selected_large_path, low_memory=False) if selected_large_path.exists() else pd.DataFrame()

    target = resolve_single_h5_target(
        master_df=master,
        selected_large_case_df=selected_large,
        record_id=args.record_id or processing.get("flc_diagnostics", {}).get("target_record_id"),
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
    diag_dir = case_dir / "flc_diagnostics"
    diag_dir.mkdir(parents=True, exist_ok=True)

    h5_config = _h5_config(config)
    summary = get_h5_record_summary(h5_path, h5_config=h5_config)
    metadata = dict(summary["metadata"])
    _fill_metadata_from_master(metadata, target.get("master_row"))
    signals = read_all_available_signals(h5_path, h5_config=h5_config)

    selected_filters_path = case_dir / "selected_filters.csv"
    selected_filters = pd.read_csv(selected_filters_path) if selected_filters_path.exists() else pd.DataFrame()
    reference_values = get_reference_flc_values(
        record_id,
        metadata,
        target.get("master_row"),
        selected_filters_df=selected_filters,
    )
    h5_flatfile_comparison = compare_h5_flatfile_filter_values(record_id, metadata, target.get("master_row"))

    reference_values.to_csv(diag_dir / "flc_reference_values.csv", index=False)
    h5_flatfile_comparison.to_csv(diag_dir / "h5_vs_flatfile_filter_comparison.csv", index=False)

    component_data = _load_component_data(signals, processing)
    curve_cache: dict[tuple[Any, ...], dict[str, Any]] = {}

    base_specs = build_base_specs(processing)
    taper_padding_specs = build_taper_padding_specs(processing)
    fas_normalization_specs = build_fas_normalization_specs(processing)
    window_specs = build_window_specs(processing)

    base_rows = _evaluate_specs(
        component_data,
        metadata,
        processing,
        base_specs,
        reference_values,
        curve_cache,
        analysis_set="base_crossing_smoothing",
    )
    taper_padding_rows = _evaluate_specs(
        component_data,
        metadata,
        processing,
        taper_padding_specs,
        reference_values,
        curve_cache,
        analysis_set="taper_padding",
    )
    fas_normalization_rows = _evaluate_specs(
        component_data,
        metadata,
        processing,
        fas_normalization_specs,
        reference_values,
        curve_cache,
        analysis_set="fas_normalization",
    )
    window_rows = _evaluate_specs(
        component_data,
        metadata,
        processing,
        window_specs,
        reference_values,
        curve_cache,
        analysis_set="window",
    )

    selection_variants = pd.DataFrame(
        [*base_rows, *taper_padding_rows, *fas_normalization_rows, *window_rows]
    )
    smoothing_sensitivity = pd.DataFrame(base_rows)
    taper_padding_sensitivity = pd.DataFrame(taper_padding_rows)
    fas_normalization_sensitivity = pd.DataFrame(fas_normalization_rows)
    window_sensitivity = pd.DataFrame(window_rows)

    selection_variants.to_csv(diag_dir / "flc_selection_variants.csv", index=False)
    smoothing_sensitivity.to_csv(diag_dir / "smoothing_sensitivity.csv", index=False)
    taper_padding_sensitivity.to_csv(diag_dir / "taper_padding_sensitivity.csv", index=False)
    fas_normalization_sensitivity.to_csv(diag_dir / "fas_normalization_sensitivity.csv", index=False)
    window_sensitivity.to_csv(diag_dir / "window_sensitivity.csv", index=False)

    base_curves = _base_curves(component_data, metadata, processing, curve_cache)
    crossing_tables = _write_crossing_candidates(diag_dir, base_curves, processing)
    grid_check = _build_frequency_grid_check(component_data, metadata, processing, curve_cache)
    grid_check.to_csv(diag_dir / "fft_frequency_grid_check.csv", index=False)

    common_hypotheses = evaluate_common_flc_hypotheses(
        _component_values(reference_values, "milestone2_recomputed"),
        _component_values(reference_values, "h5_metadata"),
    )
    common_hypotheses.to_csv(diag_dir / "common_flc_hypothesis.csv", index=False)

    figures = _make_figures(
        diag_dir=diag_dir,
        base_curves=base_curves,
        reference_values=reference_values,
        selection_variants=selection_variants,
        grid_check=grid_check,
        common_hypotheses=common_hypotheses,
    )
    _write_report(
        output_path=diag_dir / "flc_diagnostic_report.md",
        record_id=record_id,
        h5_path=h5_path,
        metadata=metadata,
        reference_values=reference_values,
        grid_check=grid_check,
        selection_variants=selection_variants,
        smoothing_sensitivity=smoothing_sensitivity,
        taper_padding_sensitivity=taper_padding_sensitivity,
        fas_normalization_sensitivity=fas_normalization_sensitivity,
        window_sensitivity=window_sensitivity,
        common_hypotheses=common_hypotheses,
        h5_flatfile_comparison=h5_flatfile_comparison,
        crossing_tables=crossing_tables,
        figures=[path.name for path in figures],
        warnings=[*target.get("warnings", []), *summary.get("warnings", [])],
    )

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=diag_dir,
        records_processed=1,
        input_paths=[master_path, selected_large_path, h5_path, selected_filters_path],
    )

    print(f"RecordID/H5: {record_id}")
    print(f"H5: {h5_path}")
    print(f"Output: {diag_dir}")
    print(_console_summary(reference_values, grid_check, selection_variants, h5_flatfile_comparison))


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    defaults = config["defaults"]
    h5_config = dict(defaults.get("h5", {}))
    h5_config["component_labels"] = defaults.get("flatfiles", {}).get("component_labels", COMPONENTS)
    h5_config["signal_units_assumed"] = defaults.get("diagnostics", {}).get(
        "signal_units_assumed",
        {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    )
    return h5_config


def _fill_metadata_from_master(metadata: dict[str, Any], master_row: Any) -> None:
    if master_row is None or getattr(master_row, "empty", False):
        return
    for key in ["RecordID", "EventID", "StationID", "Mw", "TectonicType"]:
        value = master_row.get(key) if hasattr(master_row, "get") else None
        current = metadata.get(key)
        if (current is None or str(current).lower() == "nan") and value is not None:
            metadata[key] = value


def _load_component_data(signals: dict[str, dict[str, Any]], processing: dict[str, Any]) -> dict[str, dict[str, np.ndarray]]:
    remove_mean = bool(processing.get("demean", {}).get("remove_mean_before_filter", True))
    components: dict[str, dict[str, np.ndarray]] = {}
    for component in COMPONENTS:
        key = f"raw_{component}_acc"
        if key not in signals:
            continue
        time = np.asarray(signals[key]["time"], dtype=float)
        acc = np.asarray(signals[key]["values"], dtype=float)
        if remove_mean and acc.size:
            acc = acc - float(np.nanmean(acc))
        components[component] = {"time": time, "acc": acc}
    return components


def _evaluate_specs(
    component_data: dict[str, dict[str, np.ndarray]],
    metadata: dict[str, Any],
    processing: dict[str, Any],
    specs: list[FLCVariantSpec],
    reference_values: pd.DataFrame,
    curve_cache: dict[tuple[Any, ...], dict[str, Any]],
    *,
    analysis_set: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for component, data in component_data.items():
        flatfile_flc = _reference_value(reference_values, component, "flatfile")
        for spec in specs:
            result = _evaluate_spec(component, data["time"], data["acc"], metadata, processing, spec, curve_cache)
            row = flatten_variant_result(result, flatfile_flc=flatfile_flc)
            row["analysis_set"] = analysis_set
            rows.append(row)
    return rows


def _evaluate_spec(
    component: str,
    time: np.ndarray,
    acc: np.ndarray,
    metadata: dict[str, Any],
    processing: dict[str, Any],
    spec: FLCVariantSpec,
    curve_cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    curve = _curve_for_spec(component, time, acc, metadata, processing, spec, curve_cache)
    freq = np.asarray(curve.get("freq", np.array([])), dtype=float)
    snr = np.asarray(curve.get("snr_smoothed" if spec.use_smoothed_snr else "snr_raw", np.array([])), dtype=float)
    persistent = processing["flc_diagnostics"]["persistent_crossing"]
    h5_flc = _metadata_float(metadata, f"f_lc_{component}")
    selected = select_flc_with_rule(
        freq,
        snr,
        spec.snr_threshold,
        spec.crossing_rule,
        {
            "min_consecutive_points": persistent["min_consecutive_points"],
            "min_bandwidth_hz": persistent["min_bandwidth_hz"],
            "target_flc_h5": h5_flc,
            "flc_min_hz": processing.get("snr", {}).get("flc_min_hz", 0.02),
        },
    )
    selected_flc = selected["selected_flc"]
    status = selected["status"] if freq.size else curve.get("status", selected["status"])
    notes = selected["notes"] or curve.get("notes", "")
    result = dict(curve)
    result.update(
        {
            "variant_id": spec.variant_id,
            "snr_threshold": spec.snr_threshold,
            "use_smoothed_snr": spec.use_smoothed_snr,
            "konno_b": spec.konno_b,
            "crossing_rule": spec.crossing_rule,
            "taper": spec.taper,
            "zero_padding": spec.zero_padding,
            "fas_normalization": spec.fas_normalization,
            "selected_flc": selected_flc,
            "h5_flc": h5_flc,
            "delta_flc_vs_h5": selected_flc - h5_flc
            if np.isfinite(selected_flc) and np.isfinite(h5_flc)
            else math.nan,
            "delta_ln_flc_vs_h5": math.log(selected_flc / h5_flc)
            if np.isfinite(selected_flc) and np.isfinite(h5_flc) and selected_flc > 0 and h5_flc > 0
            else math.nan,
            "selected_index": _nearest_index(freq, selected_flc),
            "status": status,
            "notes": notes,
        }
    )
    return result


def _curve_for_spec(
    component: str,
    time: np.ndarray,
    acc: np.ndarray,
    metadata: dict[str, Any],
    processing: dict[str, Any],
    spec: FLCVariantSpec,
    curve_cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    key = (
        component,
        spec.konno_b,
        spec.taper,
        spec.zero_padding,
        spec.fas_normalization,
        spec.noise_end_variant,
        spec.s_start_variant,
        spec.s_end_variant,
    )
    if key not in curve_cache:
        base_spec = FLCVariantSpec(
            snr_threshold=3.0,
            use_smoothed_snr=True,
            konno_b=spec.konno_b,
            crossing_rule="first_crossing_from_low_frequency",
            taper=spec.taper,
            zero_padding=spec.zero_padding,
            fas_normalization=spec.fas_normalization,
            noise_end_variant=spec.noise_end_variant,
            s_start_variant=spec.s_start_variant,
            s_end_variant=spec.s_end_variant,
        )
        curve_cache[key] = compute_flc_variant_for_component(component, time, acc, metadata, base_spec, processing)
    return curve_cache[key]


def _base_curves(
    component_data: dict[str, dict[str, np.ndarray]],
    metadata: dict[str, Any],
    processing: dict[str, Any],
    curve_cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    spec = FLCVariantSpec(snr_threshold=3.0, use_smoothed_snr=True, konno_b=20.0)
    curves = {}
    for component, data in component_data.items():
        curves[component] = _curve_for_spec(component, data["time"], data["acc"], metadata, processing, spec, curve_cache)
    return curves


def _write_crossing_candidates(
    diag_dir: Path,
    base_curves: dict[str, dict[str, Any]],
    processing: dict[str, Any],
) -> dict[str, pd.DataFrame]:
    persistent = processing["flc_diagnostics"]["persistent_crossing"]
    flc_min = float(processing.get("snr", {}).get("flc_min_hz", 0.02))
    output: dict[str, pd.DataFrame] = {}
    for component in COMPONENTS:
        curve = base_curves.get(component, {})
        rows = []
        for use_smoothed, snr_key in [(False, "snr_raw"), (True, "snr_smoothed")]:
            freq = np.asarray(curve.get("freq", np.array([])), dtype=float)
            snr = np.asarray(curve.get(snr_key, np.array([])), dtype=float).copy()
            snr[freq < flc_min] = np.nan
            crossings = find_all_snr_crossings(
                freq,
                snr,
                threshold=3.0,
                min_consecutive_points=int(persistent["min_consecutive_points"]),
                min_bandwidth_hz=float(persistent["min_bandwidth_hz"]),
            )
            if not crossings.empty:
                crossings = crossings.copy()
                crossings.insert(0, "use_smoothed_snr", use_smoothed)
                crossings.insert(0, "component", component)
                rows.append(crossings)
        table = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
        table.to_csv(diag_dir / f"snr_crossing_candidates_{component}.csv", index=False)
        output[component] = table
    return output


def _build_frequency_grid_check(
    component_data: dict[str, dict[str, np.ndarray]],
    metadata: dict[str, Any],
    processing: dict[str, Any],
    curve_cache: dict[tuple[Any, ...], dict[str, Any]],
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for component, data in component_data.items():
        for zero_padding in processing["flc_diagnostics"]["zero_padding_options"]:
            spec = FLCVariantSpec(zero_padding=zero_padding, konno_b=20.0)
            curve = _curve_for_spec(component, data["time"], data["acc"], metadata, processing, spec, curve_cache)
            row = check_frequency_grid_for_target(
                np.asarray(curve.get("freq", np.array([])), dtype=float),
                _metadata_float(metadata, f"f_lc_{component}"),
                nfft=int(curve.get("nfft")) if _finite(curve.get("nfft")) else None,
                signal_window_duration=curve.get("signal_window_duration"),
                noise_window_duration=curve.get("noise_window_duration"),
            )
            row.update(
                {
                    "component": component,
                    "taper": spec.taper,
                    "zero_padding": zero_padding,
                    "fas_normalization": spec.fas_normalization,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def _component_values(reference_values: pd.DataFrame, source: str) -> dict[str, float]:
    return {component: _reference_value(reference_values, component, source) for component in COMPONENTS}


def _reference_value(reference_values: pd.DataFrame, component: str, source: str) -> float:
    rows = reference_values[(reference_values["component"] == component) & (reference_values["source"] == source)]
    if rows.empty:
        return math.nan
    try:
        return float(rows.iloc[0]["flc_hz"])
    except (TypeError, ValueError):
        return math.nan


def _make_figures(
    *,
    diag_dir: Path,
    base_curves: dict[str, dict[str, Any]],
    reference_values: pd.DataFrame,
    selection_variants: pd.DataFrame,
    grid_check: pd.DataFrame,
    common_hypotheses: pd.DataFrame,
) -> list[Path]:
    specs = [
        (
            plot_snr_variants_by_component,
            "fig_snr_variants_by_component.png",
            "fig_snr_variants_by_component.pdf",
            (base_curves, reference_values, selection_variants),
        ),
        (
            plot_flc_sensitivity_heatmap,
            "fig_flc_sensitivity_heatmap.png",
            "fig_flc_sensitivity_heatmap.pdf",
            (selection_variants,),
        ),
        (
            plot_frequency_grid_near_h5_flc,
            "fig_frequency_grid_near_h5_flc.png",
            "fig_frequency_grid_near_h5_flc.pdf",
            (grid_check,),
        ),
        (
            plot_common_flc_hypotheses,
            "fig_common_flc_hypotheses.png",
            "fig_common_flc_hypotheses.pdf",
            (common_hypotheses,),
        ),
    ]
    generated: list[Path] = []
    for plotter, png_name, pdf_name, plot_args in specs:
        png = diag_dir / png_name
        pdf = diag_dir / pdf_name
        plotter(*plot_args, png, pdf)
        generated.extend([png, pdf])
    return generated


def _write_report(
    *,
    output_path: Path,
    record_id: str,
    h5_path: Path,
    metadata: dict[str, Any],
    reference_values: pd.DataFrame,
    grid_check: pd.DataFrame,
    selection_variants: pd.DataFrame,
    smoothing_sensitivity: pd.DataFrame,
    taper_padding_sensitivity: pd.DataFrame,
    fas_normalization_sensitivity: pd.DataFrame,
    window_sensitivity: pd.DataFrame,
    common_hypotheses: pd.DataFrame,
    h5_flatfile_comparison: pd.DataFrame,
    crossing_tables: dict[str, pd.DataFrame],
    figures: list[str],
    warnings: list[str],
) -> None:
    h5_common = _h5_uses_common_flc(reference_values)
    grid_summary = _grid_summary_text(grid_check)
    flatfile_summary = _flatfile_filter_summary(h5_flatfile_comparison)
    closest_variant = _closest_variants(selection_variants)
    conclusion = _automatic_conclusion(
        reference_values=reference_values,
        grid_check=grid_check,
        selection_variants=selection_variants,
        smoothing_sensitivity=smoothing_sensitivity,
        taper_padding_sensitivity=taper_padding_sensitivity,
        fas_normalization_sensitivity=fas_normalization_sensitivity,
        window_sensitivity=window_sensitivity,
        common_hypotheses=common_hypotheses,
        h5_common=h5_common,
    )
    warning_lines = [f"- {warning}" for warning in warnings if warning] or ["- Sin warnings."]
    lines = [
        "# Diagnostic of selection of f_lc",
        "",
        f"- `RecordID`: `{record_id}`",
        f"- `H5`: `{h5_path}`",
        f"- `run_datetime`: `{datetime.now().astimezone().isoformat()}`",
        f"- `EventID`: `{metadata.get('EventID', '')}`",
        f"- `StationID`: `{metadata.get('StationID', '')}`",
        f"- `Mw`: `{metadata.get('Mw', '')}`",
        "",
        "> Este diagnostic no reprocesa the base original ni modifica the pipeline principal of the Milestone 2.",
        "",
        "## Reference values",
        "",
        _df_to_markdown(reference_values),
        "",
        "## H5 vs flatfile",
        "",
        flatfile_summary,
        "",
        _df_to_markdown(h5_flatfile_comparison),
        "",
        "## Diagnostic of grid FFT",
        "",
        grid_summary,
        "",
        _df_to_markdown(grid_check),
        "",
        "## Diagnostic of SNR",
        "",
        "- Primeros crossings and crossings persistentes is guardan in `snr_crossing_candidates_N/E/Z.csv`.",
        "- The tabla complete of rules alternativas esta in `flc_selection_variants.csv`.",
        "",
        _crossing_summary(crossing_tables),
        "",
        "## Varibefore most closes to the H5",
        "",
        _df_to_markdown(closest_variant),
        "",
        "## Sensibilidades",
        "",
        f"- Filas of suavizado/KO: `{len(smoothing_sensitivity)}`.",
        f"- Filas taper/padding: `{len(taper_padding_sensitivity)}`.",
        f"- Filas normalizescion FAS: `{len(fas_normalization_sensitivity)}`.",
        f"- Filas windows: `{len(window_sensitivity)}`.",
        "",
        "## Hipotesis of f_lc comun",
        "",
        f"- H5 usa un valor comun N/E/Z: `{h5_common}`.",
        "",
        _df_to_markdown(common_hypotheses.groupby("hypothesis", as_index=False)["hypothesis_flc"].first()),
        "",
        "## Conclusion automatica",
        "",
        *[f"- {item}" for item in conclusion],
        "",
        "## Warnings",
        "",
        *warning_lines,
        "",
        "## Figures generadas",
        "",
        *[f"- `{figure}`" for figure in figures],
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _grid_summary_text(grid_check: pd.DataFrame) -> str:
    if grid_check.empty:
        return "Do not pudo build the grid FFT."
    exact = grid_check[grid_check["exact_match_boolean"].astype(bool)]
    lines = []
    if exact.empty:
        lines.append("- The f_lc H5 no appears exactly in the grids FFT evaluated.")
    else:
        combos = exact[["component", "zero_padding", "df", "nfft"]].to_dict(orient="records")
        lines.append(f"- The f_lc H5 appears exactly in to least una grid evaluated: `{combos}`.")
    nearest = grid_check.loc[grid_check["frequency_difference"].abs().idxmin()]
    lines.append(
        "- Frequency most close global: "
        f"{nearest['closest_frequency_in_grid']:.9g} Hz "
        f"(component {nearest['component']}, padding {nearest['zero_padding']}, "
        f"delta {nearest['frequency_difference']:.3g} Hz)."
    )
    return "\n".join(lines)


def _flatfile_filter_summary(comparison: pd.DataFrame) -> str:
    low = comparison[comparison["filter_type"] == "low_cut"]
    if low.empty:
        return "- There are no comparison low-cut H5 vs flatfile."
    statuses = sorted(low["status"].dropna().astype(str).unique())
    if set(statuses).issubset({"OK", "OK_ROUNDED_3_DECIMALS"}):
        return "- H5 and flatfile son consistents for `LowFrec_Filter_Hz_` within of the precision reportada."
    return f"- H5 and flatfile do not match plenamente for `LowFrec_Filter_Hz_`; statuss: `{statuses}`."


def _crossing_summary(crossing_tables: dict[str, pd.DataFrame]) -> str:
    rows = []
    for component, table in crossing_tables.items():
        if table.empty:
            rows.append({"component": component, "use_smoothed_snr": "", "first_crossing_hz": math.nan})
            continue
        for use_smoothed, group in table.groupby("use_smoothed_snr"):
            first = group.sort_values("crossing_frequency").iloc[0]
            rows.append(
                {
                    "component": component,
                    "use_smoothed_snr": use_smoothed,
                    "first_crossing_hz": first["crossing_frequency"],
                    "persistent": first["persistent_crossing_boolean"],
                }
            )
    return _df_to_markdown(pd.DataFrame(rows))


def _closest_variants(selection_variants: pd.DataFrame) -> pd.DataFrame:
    if selection_variants.empty or "delta_ln_flc_vs_h5" not in selection_variants:
        return pd.DataFrame()
    table = selection_variants[selection_variants["status"] == "OK"].copy()
    if table.empty:
        return table
    table["abs_delta_ln_flc_vs_h5"] = table["delta_ln_flc_vs_h5"].abs()
    table = table.drop_duplicates(
        [
            "component",
            "selected_flc",
            "snr_threshold",
            "use_smoothed_snr",
            "konno_b",
            "crossing_rule",
            "taper",
            "zero_padding",
            "fas_normalization",
            "noise_end",
            "s_end",
        ]
    )
    cols = [
        "component",
        "selected_flc",
        "h5_flc",
        "delta_flc_vs_h5",
        "abs_delta_ln_flc_vs_h5",
        "snr_threshold",
        "use_smoothed_snr",
        "konno_b",
        "crossing_rule",
        "taper",
        "zero_padding",
        "fas_normalization",
        "noise_end",
        "s_end",
    ]
    return table.sort_values("abs_delta_ln_flc_vs_h5").groupby("component", as_index=False).head(5)[cols]


def _automatic_conclusion(
    *,
    reference_values: pd.DataFrame,
    grid_check: pd.DataFrame,
    selection_variants: pd.DataFrame,
    smoothing_sensitivity: pd.DataFrame,
    taper_padding_sensitivity: pd.DataFrame,
    fas_normalization_sensitivity: pd.DataFrame,
    window_sensitivity: pd.DataFrame,
    common_hypotheses: pd.DataFrame,
    h5_common: bool,
) -> list[str]:
    conclusions: list[str] = []
    if not grid_check.empty and grid_check["exact_match_boolean"].astype(bool).any():
        conclusions.append("The valor H5 pertenece to to least una grid FFT evaluated; by tanto the discretizacion can ser parte of the explicacion.")
    else:
        conclusions.append("Do not observo coincidencia exact between f_lc H5 and the grids evaluated; the grid by if sola no explica completemente the difference.")

    base = _base_milestone2_like_rows(selection_variants)
    if not base.empty:
        conclusions.append(
            "The rule base of the Milestone 2 reproduce the f_lc recomputeds current, pero no the valor H5 comun."
        )

    if _has_close_variant(smoothing_sensitivity):
        conclusions.append("Alguna variante of suavizado or rule of cruce is acerca to the H5 in to least una component; revisar `smoothing_sensitivity.csv`.")
    else:
        conclusions.append("The barrido of b of Konno-Ohmachi no sample by if only una reproduccion clara of the H5.")

    for name, table in [
        ("taper/padding", taper_padding_sensitivity),
        ("normalizescion FAS", fas_normalization_sensitivity),
        ("windows", window_sensitivity),
    ]:
        if _has_close_variant(table):
            conclusions.append(f"Hay una variante of {name} close to the H5 in to least una component; is advisable revisarla before modificar the pipeline.")
        else:
            conclusions.append(f"There is no evidence fuerte of that {name} explique by if only the difference.")

    if h5_common:
        conclusions.append("The H5 reporta un f_lc comun for N/E/Z; esto es evidence of una rule comun or of un rounding/reporting posterior.")
    else:
        conclusions.append("The H5 no reporta un f_lc comun for the tres components.")

    best_common = _best_common_hypothesis(common_hypotheses)
    if best_common:
        conclusions.append(best_common)

    milestone2 = _component_values(reference_values, "milestone2_recomputed")
    h5 = _component_values(reference_values, "h5_metadata")
    if _all_finite(milestone2.values()) and _all_finite(h5.values()):
        max_milestone2 = max(milestone2.values())
        h5_unique = list({round(value, 12) for value in h5.values()})
        if len(h5_unique) == 1 and not math.isclose(max_milestone2, h5_unique[0], rel_tol=0.02, abs_tol=0.005):
            conclusions.append("The maximum of the f_lc recomputeds of the Milestone 2 tampoco coincide with the f_lc H5 comun.")

    conclusions.append("Do not recomienda forzar coincidencia in the pipeline principal without revisar the rule operational exact of cruce/reporting.")
    return conclusions


def _base_milestone2_like_rows(selection_variants: pd.DataFrame) -> pd.DataFrame:
    if selection_variants.empty:
        return selection_variants
    table = selection_variants
    if "analysis_set" in table:
        table = table[table["analysis_set"] == "base_crossing_smoothing"]
    return table[
        (table["snr_threshold"] == 3.0)
        & (table["use_smoothed_snr"] == True)  # noqa: E712
        & (table["konno_b"] == 20.0)
        & (table["crossing_rule"] == "first_crossing_from_low_frequency")
        & (table["taper"] == "none")
        & (table["zero_padding"] == "none")
        & (table["fas_normalization"] == "raw_fft_amplitude")
    ]


def _has_close_variant(table: pd.DataFrame) -> bool:
    if table.empty or "delta_ln_flc_vs_h5" not in table:
        return False
    deltas = table.loc[table["status"] == "OK", "delta_ln_flc_vs_h5"].abs()
    return bool((deltas < 0.05).any())


def _h5_uses_common_flc(reference_values: pd.DataFrame) -> bool:
    values = [
        _reference_value(reference_values, component, "h5_metadata")
        for component in COMPONENTS
    ]
    finite = [value for value in values if np.isfinite(value)]
    return bool(finite and np.allclose(finite, finite[0]))


def _best_common_hypothesis(common_hypotheses: pd.DataFrame) -> str:
    if common_hypotheses.empty:
        return ""
    summary = common_hypotheses.groupby("hypothesis", as_index=False)["abs_delta_flc_vs_h5"].mean()
    summary = summary.dropna(subset=["abs_delta_flc_vs_h5"]).sort_values("abs_delta_flc_vs_h5")
    if summary.empty:
        return ""
    row = summary.iloc[0]
    return (
        "The hipotesis comun most close to the H5 between the evaluated es "
        f"`{row['hypothesis']}` with difference media {row['abs_delta_flc_vs_h5']:.4g} Hz."
    )


def _console_summary(
    reference_values: pd.DataFrame,
    grid_check: pd.DataFrame,
    selection_variants: pd.DataFrame,
    h5_flatfile_comparison: pd.DataFrame,
) -> str:
    h5 = _component_values(reference_values, "h5_metadata")
    milestone2 = _component_values(reference_values, "milestone2_recomputed")
    exact_grid = bool(not grid_check.empty and grid_check["exact_match_boolean"].astype(bool).any())
    low_status = h5_flatfile_comparison[h5_flatfile_comparison["filter_type"] == "low_cut"]["status"].tolist()
    return (
        f"f_lc H5: {h5}\n"
        f"f_lc Milestone 2: {milestone2}\n"
        f"H5 f_lc in evaluated FFT grid: {exact_grid}\n"
        f"H5 vs flatfile low-cut statuses: {low_status}\n"
        f"Selection variant rows: {len(selection_variants)}"
    )


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin data._"
    display = df.copy()
    for column in display.columns:
        display[column] = display[column].map(_format_markdown_cell)
    headers = [str(column) for column in display.columns]
    rows = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(row[column]).replace("|", "\\|") for column in display.columns) + " |")
    return "\n".join(rows)


def _format_markdown_cell(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def _metadata_float(metadata: dict[str, Any], key: str) -> float:
    try:
        return float(metadata.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan


def _finite(value: Any) -> bool:
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def _all_finite(values: Any) -> bool:
    try:
        return all(np.isfinite(float(value)) for value in values)
    except (TypeError, ValueError):
        return False


def _nearest_index(freq: np.ndarray, selected_flc: float) -> int:
    if freq.size == 0 or not np.isfinite(selected_flc):
        return -1
    return int(np.nanargmin(np.abs(freq - selected_flc)))


if __name__ == "__main__":
    main()
