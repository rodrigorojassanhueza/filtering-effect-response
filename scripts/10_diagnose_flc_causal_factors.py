from __future__ import annotations

import argparse
from datetime import datetime
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _common import add_config_arguments, load_config_from_args, save_direct_run_artifacts

from efecto_filtrado.io.paths import assert_not_inside_source
from efecto_filtrado.plotting.flc_diagnostic_plots import (
    plot_ablation_improvement_by_factor,
    plot_best_variant_matches,
    plot_filter_gain_impact_examples,
    plot_implied_threshold_distribution,
    plot_signal_impact_examples,
    plot_snr_at_h5_flc_by_component,
    plot_usable_period_impact,
)
from efecto_filtrado.processing.process_bastias_single import process_single_h5_bastias
from efecto_filtrado.validation.flc_causal_diagnostics import (
    COMPONENTS,
    best_variant_by_record_component,
    classify_flc_discrepancy,
    compute_implied_threshold_at_h5,
    compute_snr_at_reference_flc,
    current_curve_for_record_component,
    run_flc_ablation_grid,
    summarize_ablation_factor_importance,
)
from efecto_filtrado.validation.flc_impact_metrics import (
    compare_filter_gain,
    compare_processed_signal_sets,
    compute_usable_period_from_flc,
    process_signal_with_flc,
)


def main() -> None:
    parser = add_config_arguments(
        argparse.ArgumentParser(description="Diagnostico causal de diferencias de f_lc contra H5/flatfile.")
    )
    parser.add_argument("--n-records", type=int, default=None)
    parser.add_argument("--record-ids", nargs="+", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()

    config = load_config_from_args(args)
    paths = config["paths"]
    causal_cfg = config["processing"]["03_flc_causal_diagnostics"]
    n_records = int(args.n_records or causal_cfg.get("default_n_records", 10))
    output_dir = Path(args.output_dir) if args.output_dir else Path(paths["outputs_dir"]) / "03_flc_causal_diagnostics"
    figures_dir = output_dir / "figures"
    assert_not_inside_source(output_dir, paths["source_dataset_root"])
    output_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    selected = _load_selected_records(config, args.record_ids, n_records)
    selected.to_csv(output_dir / "records_used_for_causal_diagnostics.csv", index=False)

    snr_at_rows: list[dict[str, Any]] = []
    implied_rows: list[dict[str, Any]] = []
    ablation_frames: list[pd.DataFrame] = []
    usable_rows: list[dict[str, Any]] = []
    gain_rows: list[dict[str, Any]] = []
    signal_rows: list[dict[str, Any]] = []
    snr_curve_rows: list[dict[str, Any]] = []
    signal_examples: dict[str, dict[str, Any]] = {}

    for _, row in selected.iterrows():
        record_rows = _diagnose_record(
            row=row,
            config=config,
            snr_at_rows=snr_at_rows,
            implied_rows=implied_rows,
            ablation_frames=ablation_frames,
            usable_rows=usable_rows,
            gain_rows=gain_rows,
            signal_rows=signal_rows,
            snr_curve_rows=snr_curve_rows,
            signal_examples=signal_examples,
        )
        if record_rows:
            continue

    snr_at_h5 = pd.DataFrame(snr_at_rows)
    implied = pd.DataFrame(implied_rows)
    ablation = pd.concat(ablation_frames, ignore_index=True) if ablation_frames else pd.DataFrame()
    factor_importance = summarize_ablation_factor_importance(ablation)
    best_variants = best_variant_by_record_component(ablation)
    matlab_results = ablation[ablation.get("variant_label", pd.Series(dtype=str)) == "matlab_compatibility"].copy()
    usable_period = pd.DataFrame(usable_rows)
    filter_gain = pd.DataFrame(gain_rows)
    signal_impact = pd.DataFrame(signal_rows)
    classification = _build_classification(snr_at_h5, best_variants, ablation)

    snr_at_h5.to_csv(output_dir / "snr_at_h5_flc.csv", index=False)
    implied.to_csv(output_dir / "implied_snr_thresholds.csv", index=False)
    ablation.to_csv(output_dir / "flc_ablation_results.csv", index=False)
    factor_importance.to_csv(output_dir / "flc_factor_importance.csv", index=False)
    best_variants.to_csv(output_dir / "best_variant_by_record_component.csv", index=False)
    matlab_results.to_csv(output_dir / "matlab_compatibility_results.csv", index=False)
    usable_period.to_csv(output_dir / "usable_period_impact.csv", index=False)
    filter_gain.to_csv(output_dir / "filter_gain_impact.csv", index=False)
    signal_impact.to_csv(output_dir / "signal_impact_metrics.csv", index=False)
    classification.to_csv(output_dir / "flc_discrepancy_classification.csv", index=False)

    figures = _make_figures(
        figures_dir,
        pd.DataFrame(snr_curve_rows),
        snr_at_h5,
        implied,
        factor_importance,
        best_variants,
        usable_period,
        filter_gain,
        signal_examples,
    )
    _write_report(
        output_dir / "flc_causal_diagnostic_report.md",
        selected=selected,
        snr_at_h5=snr_at_h5,
        implied=implied,
        factor_importance=factor_importance,
        best_variants=best_variants,
        matlab_results=matlab_results,
        usable_period=usable_period,
        filter_gain=filter_gain,
        signal_impact=signal_impact,
        classification=classification,
        figures=[str(path.relative_to(output_dir)) for path in figures],
    )
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(selected),
        input_paths=[Path(path) for path in causal_cfg.get("use_records_from", [])],
    )

    print(f"Output: {output_dir}")
    print(f"Registros usados: {len(selected)}")
    valid_snr = snr_at_h5[snr_at_h5.get("status", "") == "OK"] if not snr_at_h5.empty else snr_at_h5
    print(f"Componentes validas con SNR en f_lc H5: {len(valid_snr)}")
    print(f"H5 cumple SNR>=3: {_count_true(valid_snr, 'h5_flc_satisfies_snr_threshold')}/{len(valid_snr)}")
    print(f"Variantes ablation: {len(ablation)}")


def _load_selected_records(config: dict[str, Any], record_ids: list[str] | None, n_records: int) -> pd.DataFrame:
    project_root = Path(config["paths"]["project_root"])
    causal_cfg = config["processing"]["03_flc_causal_diagnostics"]
    frames = []
    for raw_path in causal_cfg.get("use_records_from", []):
        path = Path(raw_path)
        if not path.is_absolute():
            path = project_root / path
        if path.exists():
            frames.append(pd.read_csv(path, low_memory=False))
    if not frames:
        raise FileNotFoundError("No se encontro selected_records_for_flc_diagnostics.csv del Hito 2.2.")
    selected = pd.concat(frames, ignore_index=True).drop_duplicates("RecordID", keep="first")
    if record_ids:
        requested = [str(item) for item in record_ids]
        selected = selected[selected["RecordID"].astype(str).isin(requested)].copy()
        selected["_order"] = selected["RecordID"].astype(str).map({value: idx for idx, value in enumerate(requested)})
        selected = selected.sort_values("_order").drop(columns="_order")
    return selected.head(int(n_records)).copy()


def _diagnose_record(
    *,
    row: pd.Series,
    config: dict[str, Any],
    snr_at_rows: list[dict[str, Any]],
    implied_rows: list[dict[str, Any]],
    ablation_frames: list[pd.DataFrame],
    usable_rows: list[dict[str, Any]],
    gain_rows: list[dict[str, Any]],
    signal_rows: list[dict[str, Any]],
    snr_curve_rows: list[dict[str, Any]],
    signal_examples: dict[str, dict[str, Any]],
) -> bool:
    h5_path = Path(str(row["h5_path"]))
    if not h5_path.exists():
        _append_invalid_components(row, snr_at_rows, implied_rows, "FAILED_MISSING_H5")
        return False
    record_id = str(row["RecordID"])
    record = process_single_h5_bastias(h5_path, config)
    _fill_metadata(record.metadata, row)
    processing = config["processing"]
    causal_cfg = processing["03_flc_causal_diagnostics"]
    threshold = float(processing["snr"]["threshold"])
    persistent = causal_cfg["ablation"]["persistent_crossing"]
    usable_factor = float(processing["filter"].get("usable_period_factor", 1.25))
    order = int(processing["filter"]["order"])
    periods = causal_cfg["impact_metrics"]["periods_for_gain_check_sec"]

    for component in COMPONENTS:
        result = record.components.get(component)
        h5_flc = _safe_float(record.metadata.get(f"f_lc_{component}"))
        fhc = _safe_float(record.metadata.get(f"f_hc_{component}"))
        if result is None or result.status != "OK":
            status = result.status if result is not None else "FAILED_MISSING_COMPONENT"
            snr_at_rows.append({"RecordID": record_id, "component": component, "status": status, "flc_h5": h5_flc})
            implied_rows.append({"RecordID": record_id, "component": component, "status": status, "flc_h5": h5_flc})
            continue
        context = {
            "RecordID": record_id,
            "component": component,
            "time": result.time,
            "acc": result.acc_raw_demeaned,
            "metadata": record.metadata,
            f"f_lc_{component}_h5": h5_flc,
            "flc_h5": h5_flc,
        }
        curve = current_curve_for_record_component(context, component, processing)
        snr_at = compute_snr_at_reference_flc(
            curve["freq"],
            curve["snr"],
            h5_flc,
            snr_threshold=threshold,
            min_consecutive_points=int(persistent["min_consecutive_points"]),
            min_bandwidth_hz=float(persistent["min_bandwidth_hz"]),
        )
        snr_at_rows.append({"RecordID": record_id, "component": component, "status": "OK", **snr_at})
        implied = compute_implied_threshold_at_h5(curve["freq"], curve["snr"], h5_flc, nominal_threshold=threshold)
        implied_rows.append({"RecordID": record_id, "component": component, "status": "OK", **implied})
        snr_curve_rows.extend(_snr_curve_rows(record_id, component, curve))

        ablation = run_flc_ablation_grid(context, component, config)
        ablation_frames.append(ablation)
        best = best_variant_by_record_component(ablation)
        best_row = best.iloc[0].to_dict() if not best.empty else {}
        matlab = ablation[ablation["variant_label"] == "matlab_compatibility"]
        matlab_row = matlab.iloc[0].to_dict() if not matlab.empty else {}
        usable_rows.append(
            _usable_period_row(
                record_id,
                component,
                h5_flc,
                result.flc_selected,
                best_row.get("selected_flc"),
                matlab_row.get("selected_flc"),
                usable_factor,
            )
        )
        gain_rows.extend(
            _filter_gain_rows(
                record_id,
                component,
                h5_flc,
                result.flc_selected,
                best_row.get("selected_flc"),
                matlab_row.get("selected_flc"),
                fhc,
                order,
                periods,
            )
        )
        _signal_impact_rows(
            record_id,
            component,
            result,
            h5_flc,
            result.flc_selected,
            best_row.get("selected_flc"),
            matlab_row.get("selected_flc"),
            fhc,
            config,
            signal_rows,
            signal_examples,
        )
    return True


def _append_invalid_components(row: pd.Series, snr_at_rows: list[dict[str, Any]], implied_rows: list[dict[str, Any]], status: str) -> None:
    for component in COMPONENTS:
        item = {"RecordID": row.get("RecordID"), "component": component, "status": status, "flc_h5": math.nan}
        snr_at_rows.append(item.copy())
        implied_rows.append(item.copy())


def _snr_curve_rows(record_id: str, component: str, curve: dict[str, Any]) -> list[dict[str, Any]]:
    freq = np.asarray(curve.get("freq", np.array([])), dtype=float)
    snr = np.asarray(curve.get("snr", np.array([])), dtype=float)
    if freq.size > 800:
        indices = np.unique(np.linspace(0, freq.size - 1, 800).astype(int))
        freq = freq[indices]
        snr = snr[indices]
    return [
        {"RecordID": record_id, "component": component, "frequency_hz": float(f), "snr": float(s) if np.isfinite(s) else math.nan}
        for f, s in zip(freq, snr, strict=False)
    ]


def _usable_period_row(
    record_id: str,
    component: str,
    h5_flc: float,
    recomputed_flc: float,
    best_flc: float,
    matlab_flc: float,
    factor: float,
) -> dict[str, Any]:
    t_h5 = compute_usable_period_from_flc(h5_flc, factor=factor)
    t_recomputed = compute_usable_period_from_flc(recomputed_flc, factor=factor)
    t_best = compute_usable_period_from_flc(best_flc, factor=factor)
    t_matlab = compute_usable_period_from_flc(matlab_flc, factor=factor)
    return {
        "RecordID": record_id,
        "component": component,
        "f_lc_h5": h5_flc,
        "f_lc_recomputed": recomputed_flc,
        "f_lc_best_variant": best_flc,
        "f_lc_matlab_compatibility": matlab_flc,
        "Tusable_h5": t_h5,
        "Tusable_recomputed": t_recomputed,
        "Tusable_best_variant": t_best,
        "Tusable_matlab_compatibility": t_matlab,
        "delta_Tusable_recomputed_minus_h5": t_recomputed - t_h5
        if np.isfinite(t_h5) and np.isfinite(t_recomputed)
        else math.nan,
        "relative_delta_Tusable": (t_recomputed - t_h5) / t_h5
        if np.isfinite(t_h5) and t_h5 != 0 and np.isfinite(t_recomputed)
        else math.nan,
    }


def _filter_gain_rows(
    record_id: str,
    component: str,
    h5_flc: float,
    recomputed_flc: float,
    best_flc: float,
    matlab_flc: float,
    fhc: float,
    order: int,
    periods: list[float],
) -> list[dict[str, Any]]:
    rows = []
    frequencies = np.logspace(-3, 2, 1200)
    for label, flc in [
        ("snr_recomputed", recomputed_flc),
        ("best_ablation_variant", best_flc),
        ("matlab_compatibility_variant", matlab_flc),
    ]:
        table = compare_filter_gain(
            frequencies,
            h5_flc,
            flc,
            fhc,
            order,
            periods_for_gain_check_sec=periods,
        )
        row = table.iloc[0].to_dict()
        row.update({"RecordID": record_id, "component": component, "variant_label": label})
        rows.append(row)
    return rows


def _signal_impact_rows(
    record_id: str,
    component: str,
    result,
    h5_flc: float,
    recomputed_flc: float,
    best_flc: float,
    matlab_flc: float,
    fhc: float,
    config: dict[str, Any],
    signal_rows: list[dict[str, Any]],
    signal_examples: dict[str, dict[str, Any]],
) -> None:
    if not all(np.isfinite(value) and value > 0 for value in [h5_flc, fhc]):
        return
    try:
        reference = process_signal_with_flc(result.time, result.acc_raw_demeaned, flc=h5_flc, fhc=fhc, config=config)
    except Exception:
        return
    variants = [
        ("snr_recomputed", recomputed_flc),
        ("best_ablation_variant", best_flc),
        ("matlab_compatibility_variant", matlab_flc),
    ]
    for label, flc in variants:
        if not np.isfinite(_safe_float(flc)) or _safe_float(flc) <= 0:
            continue
        try:
            candidate = process_signal_with_flc(result.time, result.acc_raw_demeaned, flc=float(flc), fhc=fhc, config=config)
        except Exception:
            continue
        signal_rows.extend(
            compare_processed_signal_sets(reference, candidate, record_id=record_id, component=component, variant_label=label)
        )
        if label == "snr_recomputed" and len(signal_examples) < 3:
            signal_examples[f"{record_id}_{component}"] = {
                "time": result.time,
                "reference": reference,
                "candidate": candidate,
            }


def _build_classification(snr_at_h5: pd.DataFrame, best_variants: pd.DataFrame, ablation: pd.DataFrame) -> pd.DataFrame:
    if snr_at_h5.empty:
        return pd.DataFrame()
    baseline = ablation[ablation.get("variant_label", pd.Series(dtype=str)) == "current_pipeline"][
        ["RecordID", "component", "error_log_abs"]
    ].rename(columns={"error_log_abs": "baseline_error_log_abs"})
    best = best_variants[
        ["RecordID", "component", "error_log_abs", "factor_changed", "variant_label"]
    ].rename(
        columns={
            "error_log_abs": "best_error_log_abs",
            "factor_changed": "best_factor_changed",
            "variant_label": "best_variant_label",
        }
    )
    merged = snr_at_h5.merge(baseline, how="left", on=["RecordID", "component"]).merge(
        best,
        how="left",
        on=["RecordID", "component"],
    )
    merged["classification"] = merged.apply(classify_flc_discrepancy, axis=1)
    return merged


def _make_figures(
    figures_dir: Path,
    snr_curves: pd.DataFrame,
    snr_at_h5: pd.DataFrame,
    implied: pd.DataFrame,
    factor_importance: pd.DataFrame,
    best_variants: pd.DataFrame,
    usable_period: pd.DataFrame,
    filter_gain: pd.DataFrame,
    signal_examples: dict[str, dict[str, Any]],
) -> list[Path]:
    specs = [
        (
            plot_snr_at_h5_flc_by_component,
            "fig_snr_at_h5_flc_by_component.png",
            "fig_snr_at_h5_flc_by_component.pdf",
            (snr_curves, snr_at_h5),
        ),
        (
            plot_implied_threshold_distribution,
            "fig_implied_threshold_distribution.png",
            "fig_implied_threshold_distribution.pdf",
            (implied,),
        ),
        (
            plot_ablation_improvement_by_factor,
            "fig_ablation_improvement_by_factor.png",
            "fig_ablation_improvement_by_factor.pdf",
            (factor_importance,),
        ),
        (
            plot_best_variant_matches,
            "fig_best_variant_matches.png",
            "fig_best_variant_matches.pdf",
            (best_variants,),
        ),
        (
            plot_usable_period_impact,
            "fig_usable_period_impact.png",
            "fig_usable_period_impact.pdf",
            (usable_period,),
        ),
        (
            plot_filter_gain_impact_examples,
            "fig_filter_gain_impact_examples.png",
            "fig_filter_gain_impact_examples.pdf",
            (filter_gain,),
        ),
        (
            plot_signal_impact_examples,
            "fig_signal_impact_examples.png",
            "fig_signal_impact_examples.pdf",
            (signal_examples,),
        ),
    ]
    generated = []
    for plotter, png_name, pdf_name, plot_args in specs:
        png = figures_dir / png_name
        pdf = figures_dir / pdf_name
        plotter(*plot_args, png, pdf)
        generated.extend([png, pdf])
    return generated


def _write_report(
    output_path: Path,
    *,
    selected: pd.DataFrame,
    snr_at_h5: pd.DataFrame,
    implied: pd.DataFrame,
    factor_importance: pd.DataFrame,
    best_variants: pd.DataFrame,
    matlab_results: pd.DataFrame,
    usable_period: pd.DataFrame,
    filter_gain: pd.DataFrame,
    signal_impact: pd.DataFrame,
    classification: pd.DataFrame,
    figures: list[str],
) -> None:
    n_components = len(snr_at_h5[snr_at_h5.get("status", "") == "OK"]) if not snr_at_h5.empty else 0
    h5_satisfies = _count_true(snr_at_h5, "h5_flc_satisfies_snr_threshold")
    conservative = _count_true(snr_at_h5, "is_h5_at_or_after_first_crossing")
    matlab_near = _count_true(matlab_results, "is_exact_or_near_match")
    usable_delta = pd.to_numeric(usable_period.get("relative_delta_Tusable"), errors="coerce").abs().dropna()
    gain_delta = pd.to_numeric(filter_gain.get("max_abs_gain_difference"), errors="coerce").dropna()
    signal_rmse = pd.to_numeric(signal_impact.get("rmse"), errors="coerce").dropna()
    signal_peak = pd.to_numeric(signal_impact.get("relative_peak_error"), errors="coerce").abs().dropna()
    lines = [
        "# Diagnostico causal de diferencias en f_lc",
        "",
        f"- `run_datetime`: `{datetime.now().astimezone().isoformat()}`",
        f"- Registros analizados: `{len(selected)}`",
        f"- Componentes validas: `{n_components}`",
        "",
        "## Objetivo",
        "",
        "Identificar que operaciones metodologicas explican mejor las diferencias entre `f_lc` reconstruido y `f_lc` H5/flatfile, y cuantificar si esas diferencias tienen impacto relevante en periodo usable, ganancia de filtro y senales procesadas.",
        "",
        "## Registros analizados",
        "",
        _df_to_markdown(selected[["RecordID", "EventID", "StationID", "Mw", "TectonicType", "LowFrec_Filter_Hz_"]]),
        "",
        "## SNR en f_lc H5",
        "",
        f"- Componentes donde `f_lc_H5` cumple SNR >= 3 reconstruido: `{h5_satisfies}/{n_components}`.",
        f"- Componentes donde H5 esta en o despues del primer cruce: `{conservative}/{n_components}`.",
        "",
        _df_to_markdown(_compact_snr_table(snr_at_h5)),
        "",
        "## Umbral implicito",
        "",
        _df_to_markdown(implied.groupby("interpretation", as_index=False).size() if not implied.empty and "interpretation" in implied else pd.DataFrame()),
        "",
        "## Ablation study",
        "",
        _df_to_markdown(factor_importance),
        "",
        "## Variante MATLAB compatibility",
        "",
        f"- Casos near-match con MATLAB compatibility: `{matlab_near}/{len(matlab_results)}`.",
        "",
        _df_to_markdown(matlab_results[["RecordID", "component", "selected_flc", "flc_h5", "error_log_abs", "is_exact_or_near_match", "status"]].head(30) if not matlab_results.empty else pd.DataFrame()),
        "",
        "## Impacto en Tusable",
        "",
        f"- Mediana de |delta relativo Tusable|: `{usable_delta.median():.4g}`." if not usable_delta.empty else "- Sin datos validos de Tusable.",
        "",
        "## Impacto en ganancia del filtro",
        "",
        f"- Mediana de max |delta ganancia|: `{gain_delta.median():.4g}`." if not gain_delta.empty else "- Sin datos validos de ganancia.",
        "",
        "## Impacto en senales procesadas",
        "",
        f"- Mediana RMSE entre senales generadas con f_lc H5 y variantes: `{signal_rmse.median():.4g}`." if not signal_rmse.empty else "- Sin datos validos de senales.",
        f"- Mediana de |error relativo de peak|: `{signal_peak.median():.4g}`." if not signal_peak.empty else "- Sin datos validos de peak relativo.",
        "",
        "## Clasificacion causal",
        "",
        _df_to_markdown(classification.groupby("classification", as_index=False).size() if not classification.empty else pd.DataFrame()),
        "",
        "## Conclusion",
        "",
        *_conclusion_lines(snr_at_h5, factor_importance, matlab_results, usable_period, filter_gain, signal_impact, classification),
        "",
        "## Figuras generadas",
        "",
        *[f"- `{figure}`" for figure in figures],
        "",
    ]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def _compact_snr_table(snr_at_h5: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "RecordID",
        "component",
        "flc_h5",
        "snr_interpolated_at_h5",
        "h5_flc_satisfies_snr_threshold",
        "first_crossing",
        "first_persistent_crossing",
        "is_h5_at_or_after_first_crossing",
    ]
    return snr_at_h5.reindex(columns=columns) if not snr_at_h5.empty else pd.DataFrame(columns=columns)


def _conclusion_lines(
    snr_at_h5: pd.DataFrame,
    factor_importance: pd.DataFrame,
    matlab_results: pd.DataFrame,
    usable_period: pd.DataFrame,
    filter_gain: pd.DataFrame,
    signal_impact: pd.DataFrame,
    classification: pd.DataFrame,
) -> list[str]:
    lines = []
    n = len(snr_at_h5[snr_at_h5.get("status", "") == "OK"]) if not snr_at_h5.empty else 0
    if n:
        h5_satisfies = _count_true(snr_at_h5, "h5_flc_satisfies_snr_threshold")
        if h5_satisfies >= 0.7 * n:
            lines.append("- En la mayoria de componentes, `f_lc_H5` satisface SNR >= 3 con la reconstruccion actual.")
        else:
            lines.append("- `f_lc_H5` no satisface SNR >= 3 de forma mayoritaria con la reconstruccion actual.")
    if not factor_importance.empty:
        best_factor = factor_importance.iloc[0]["factor_changed"]
        lines.append(f"- El factor con mayor mejora media en el ablation fue `{best_factor}`.")
    if not matlab_results.empty:
        matlab_rate = _count_true(matlab_results, "is_exact_or_near_match") / len(matlab_results)
        if matlab_rate >= 0.5:
            lines.append("- La variante MATLAB compatibility mejora suficientes casos como para considerarla modo configurable candidato.")
        else:
            lines.append("- La variante MATLAB compatibility no explica la mayoria de discrepancias evaluadas.")
    usable_delta = pd.to_numeric(usable_period.get("relative_delta_Tusable"), errors="coerce").abs().dropna()
    if not usable_delta.empty:
        if usable_delta.median() < 0.1:
            lines.append("- La diferencia mediana en `Tusable` es pequena (<10%).")
        else:
            lines.append("- La diferencia mediana en `Tusable` es relevante y debe considerarse antes de escalar.")
    gain_delta = pd.to_numeric(filter_gain.get("max_abs_gain_difference"), errors="coerce").dropna()
    if not gain_delta.empty:
        if gain_delta.median() < 0.05:
            lines.append("- La diferencia mediana de ganancia del filtro es pequena.")
        else:
            lines.append("- La diferencia de ganancia del filtro puede ser relevante en banda baja.")
    signal_peak = pd.to_numeric(signal_impact.get("relative_peak_error"), errors="coerce").abs().dropna()
    if not signal_peak.empty:
        if signal_peak.median() < 0.05:
            lines.append("- Las diferencias medianas en peaks de senal son pequenas para las variantes evaluadas.")
        else:
            lines.append("- Las diferencias medianas en peaks de senal son relevantes para las variantes evaluadas.")
    if not classification.empty:
        top_class = classification["classification"].value_counts().idxmax()
        lines.append(f"- La clase causal mas frecuente fue `{top_class}`.")
    lines.append("- No se recomienda modificar automaticamente el pipeline principal; el siguiente paso razonable es decidir si se agrega un modo configurable alternativo.")
    return lines


def _fill_metadata(metadata: dict[str, Any], row: pd.Series) -> None:
    for key in ["RecordID", "EventID", "StationID", "Mw", "TectonicType"]:
        if key in row and (metadata.get(key) is None or str(metadata.get(key)).lower() == "nan"):
            metadata[key] = row[key]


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
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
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
    return str(value).strip().lower() in {"true", "1", "yes", "y", "si"}


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


if __name__ == "__main__":
    main()
