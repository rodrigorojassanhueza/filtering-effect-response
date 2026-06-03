"""Run integrated processing audit for representstive Bastias H5 records."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import math
from pathlib import Path
import sys
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts

from filtering_effect.io.h5_reader import read_all_available_signals
from filtering_effect.io.parsers import parse_vector_string
from filtering_effect.io.processing_audit_plots import make_component_audit_figures
from filtering_effect.processing.filters import butterworth_bandpass_frequency_domain
from filtering_effect.processing.process_bastias_single import process_single_h5_bastias
from filtering_effect.replication.baseline_audit import run_baseline_audit
from filtering_effect.replication.filter_transfer_audit import (
    audit_filter_implementstion,
    compute_empirical_transfer,
    summarize_empirical_transfer,
)
from filtering_effect.replication.processing_audit import (
    aggregate_component_classifications,
    audit_time_alignment_and_units,
    audit_trigger_and_taper,
    classify_processing_discrepancy,
    compute_fas_audit_variants,
    compute_processing_impact_metrics,
    select_records_for_integrated_audit,
)
from filtering_effect.replication.snr_smoothing_audit import (
    compute_snr_construction_curves,
    local_snr_table_around_h5,
    run_snr_smoothing_audit,
)
from filtering_effect.replication.window_audit import audit_h5_windows, compute_window_quality_metrics


COMPONENTS = ["N", "E", "Z"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run integrated processing audit for f_lc discrepancies.")
    parser.add_argument("--n-records", type=int, default=None)
    parser.add_argument("--record-ids", nargs="*", default=None)
    parser.add_argument("--output-dir", default=None)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    processing = config["processing"]
    audit_cfg = processing.get("integrated_processing_audit", {})
    n_records = int(args.n_records or audit_cfg.get("default_n_records", 5))
    outputs_dir = Path(config["paths"]["outputs_dir"])
    output_root = Path(args.output_dir) if args.output_dir else outputs_dir / "integrated_processing_audit"
    output_root.mkdir(parents=True, exist_ok=True)
    aggregate_dir = output_root / "aggregate"
    aggregate_dir.mkdir(parents=True, exist_ok=True)

    classification_path = PROJECT_ROOT / "outputs/03_flc_causal_diagnostics/flc_discrepancy_classification.csv"
    multi_summary_path = PROJECT_ROOT / "outputs/02_flc_multi_record_diagnostics/flc_multi_record_summary.csv"
    pilot_path = PROJECT_ROOT / "data/index/selected_pilot_100.csv"
    best_variant_path = PROJECT_ROOT / "outputs/03_flc_causal_diagnostics/best_variant_by_record_component.csv"
    matlab_path = PROJECT_ROOT / "outputs/03_flc_causal_diagnostics/matlab_compatibility_results.csv"

    classification_df = _read_csv(classification_path)
    multi_summary_df = _read_csv(multi_summary_path)
    pilot_df = _read_csv(pilot_path)
    best_variant_df = _read_csv(best_variant_path)
    matlab_df = _read_csv(matlab_path)

    selected = select_records_for_integrated_audit(
        classification_df,
        multi_summary_df,
        pilot_df,
        config,
        n_records=n_records,
        record_ids=args.record_ids,
    )
    selected.to_csv(output_root / "selected_records_for_integrated_processing_audit.csv", index=False)

    aggregate_rows: list[dict[str, Any]] = []
    classification_rows: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []
    records_done = 0
    for _, selected_row in selected.iterrows():
        record_id = str(selected_row.get("RecordID", ""))
        if not record_id or record_id.lower() == "nan":
            continue
        source_row = _row_for_record(multi_summary_df, pilot_df, record_id)
        h5_path = Path(str(source_row.get("h5_path", selected_row.get("h5_path", ""))))
        record_dir = output_root / record_id
        record_dir.mkdir(parents=True, exist_ok=True)
        if not h5_path.exists():
            _write_missing_record(record_dir, record_id, h5_path)
            continue
        record = process_single_h5_bastias(h5_path, config)
        _fill_metadata_from_row(record.metadata, source_row)
        all_signals = read_all_available_signals(h5_path, _h5_config(config))
        raw_signals = {key: value for key, value in all_signals.items() if key.startswith("raw_")}
        window_audit = audit_h5_windows(record, record.metadata, raw_signals, config)
        window_audit.to_csv(record_dir / "window_audit.csv", index=False)

        window_quality_rows: list[pd.DataFrame] = []
        alignment_rows: list[pd.DataFrame] = []
        trigger_rows: list[pd.DataFrame] = []
        component_rows: list[dict[str, Any]] = []
        record_figures: list[Path] = []

        for component in COMPONENTS:
            component_dir = record_dir / component
            component_dir.mkdir(parents=True, exist_ok=True)
            figures_dir = component_dir / "figures"
            figures_dir.mkdir(parents=True, exist_ok=True)
            result = record.components.get(component)
            flc_h5 = _metadata_or_row_filter(record.metadata, source_row, "f_lc", component)
            fhc = _metadata_or_row_filter(record.metadata, source_row, "f_hc", component)
            flc_recomputed = _safe_float(getattr(result, "flc_selected", math.nan))
            best_flc = _best_variant_flc(best_variant_df, record_id, component)
            matlab_flc = _matlab_variant_flc(matlab_df, record_id, component)
            component_status = getattr(result, "status", "FAILED_MISSING_COMPONENT")
            component_context = _component_context(
                record_id=record_id,
                component=component,
                result=result,
                record=record,
                source_row=source_row,
                config=config,
                flc_h5=flc_h5,
                fhc=fhc,
                flc_recomputed=flc_recomputed,
                best_flc=best_flc,
                matlab_flc=matlab_flc,
            )
            if result is None or result.time.size < 2:
                _write_component_failure(component_dir, record_id, component, component_status)
                class_row = {
                    "RecordID": record_id,
                    "component": component,
                    "status": component_status,
                    **classify_processing_discrepancy({"status": component_status}),
                }
                component_rows.append(class_row)
                classification_rows.append(class_row)
                record_figures.extend(make_component_audit_figures(component_context, figures_dir))
                continue

            acc_for_snr = result.acc_raw_demeaned if result.acc_raw_demeaned.size else result.acc_raw
            audit_record = {
                "RecordID": record_id,
                "time": result.time,
                "acc": acc_for_snr,
                "metadata": record.metadata,
                f"f_lc_{component}_h5": flc_h5,
                f"f_lc_{component}_recomputed": flc_recomputed,
                "flc_h5": flc_h5,
                "flc_recomputed": flc_recomputed,
            }

            window_quality = _window_quality_for_component(result, record_id, component)
            window_quality_rows.append(window_quality)
            fas_audit = compute_fas_audit_variants(audit_record, component, config)
            fas_audit.to_csv(component_dir / f"fas_audit_variants_{component}.csv", index=False)
            snr_audit = run_snr_smoothing_audit(audit_record, component, config)
            snr_audit.to_csv(component_dir / f"snr_smoothing_audit_{component}.csv", index=False)
            local_table, snr_curves = _local_snr_table(audit_record, flc_h5, config)
            local_table.to_csv(component_dir / f"local_snr_table_{component}.csv", index=False)

            h5_acc = record.h5_processed_signals.get(f"processed_{component}_acc", {})
            transfer = compute_empirical_transfer(
                acc_for_snr,
                np.asarray(h5_acc.get("values", []), dtype=float),
                result.dt,
                config,
                flc_h5=flc_h5,
                flc_recomputed=flc_recomputed,
                fhc=fhc,
                order=int(processing.get("filter", {}).get("order", 4)),
            )
            transfer.to_csv(component_dir / f"empirical_transfer_{component}.csv", index=False)
            transfer_summary = summarize_empirical_transfer(transfer, flc_h5=flc_h5, flc_recomputed=flc_recomputed)
            filter_impl = audit_filter_implementstion(result.time, acc_for_snr, h5_acc, flc=flc_h5, fhc=fhc)
            filter_impl.to_csv(component_dir / f"filter_implementstion_audit_{component}.csv", index=False)

            baseline_record = {
                "RecordID": record_id,
                "time": result.time,
                "acc_filtered": result.acc_filtered if result.acc_filtered.size else _filter_for_baseline(result, flc_h5, fhc, config),
                "h5_processed_dis": record.h5_processed_signals.get(f"processed_{component}_dis", {}),
            }
            baseline_audit = run_baseline_audit(baseline_record, component, config)
            baseline_audit.to_csv(component_dir / f"baseline_audit_{component}.csv", index=False)

            rep_h5 = _safe_reprocess(result.time, acc_for_snr, flc_h5, fhc, config)
            rep_recomputed = _safe_reprocess(result.time, acc_for_snr, flc_recomputed, fhc, config)
            alignment = audit_time_alignment_and_units(
                record_id,
                component,
                {"time": result.time, "values": result.acc_raw},
                h5_acc,
                {"time": rep_h5.get("time", np.array([])), "values": rep_h5.get("acc", np.array([]))},
            )
            alignment.to_csv(component_dir / f"time_alignment_units_audit_{component}.csv", index=False)
            alignment_rows.append(alignment)
            trigger = audit_trigger_and_taper(record_id, component, result.time, result.acc_raw, config)
            trigger.to_csv(component_dir / f"trigger_taper_audit_{component}.csv", index=False)
            trigger_rows.append(trigger)

            impact = compute_processing_impact_metrics(
                record_id=record_id,
                component=component,
                time=result.time,
                acc_raw=acc_for_snr,
                h5_processed_signals=record.h5_processed_signals,
                flc_h5=flc_h5,
                flc_recomputed=flc_recomputed,
                fhc=fhc,
                config=config,
                best_variant_flc=best_flc,
                matlab_flc=matlab_flc,
            )
            impact.to_csv(component_dir / f"processing_impact_metrics_{component}.csv", index=False)

            component_context.update(
                {
                    "snr_curves": snr_curves,
                    "local_snr_table": local_table,
                    "empirical_transfer": transfer,
                    "h5_processed_acc": h5_acc,
                    "h5_processed_dis": record.h5_processed_signals.get(f"processed_{component}_dis", {}),
                    "reprocessed_h5_flc": rep_h5,
                    "reprocessed_recomputed_flc": rep_recomputed,
                    "best_variant_flc": best_flc,
                }
            )
            record_figures.extend(make_component_audit_figures(component_context, figures_dir))

            class_inputs = _classification_inputs(
                result,
                flc_h5,
                flc_recomputed,
                window_quality,
                snr_audit,
                transfer_summary,
                baseline_audit,
                alignment,
            )
            class_row = {
                "RecordID": record_id,
                "component": component,
                "status": result.status,
                **classify_processing_discrepancy(class_inputs),
            }
            component_rows.append(class_row)
            classification_rows.append(class_row)
            aggregate_rows.append(_aggregate_component_row(record_id, component, source_row, class_row, class_inputs))

        _concat_or_empty(window_quality_rows).to_csv(record_dir / "window_quality_metrics.csv", index=False)
        _concat_or_empty(alignment_rows).to_csv(record_dir / "time_alignment_units_audit.csv", index=False)
        _concat_or_empty(trigger_rows).to_csv(record_dir / "trigger_taper_audit.csv", index=False)
        pd.DataFrame(component_rows).to_csv(record_dir / "component_discrepancy_classification.csv", index=False)
        _write_record_report(record_dir, record_id, source_row, component_rows, window_audit, record_figures)
        records_done += 1

    aggregate_classification = aggregate_component_classifications(pd.DataFrame(classification_rows))
    aggregate_classification.to_csv(aggregate_dir / "aggregate_component_classification.csv", index=False)
    aggregate_summary = _aggregate_summary(pd.DataFrame(aggregate_rows), aggregate_classification)
    aggregate_summary.to_csv(aggregate_dir / "aggregate_audit_summary.csv", index=False)
    recommendations_df = _aggregate_recommendations(aggregate_summary, aggregate_classification)
    recommendations_df.to_csv(aggregate_dir / "aggregate_recommendations.csv", index=False)
    _aggregate_figures(aggregate_classification, aggregate_dir / "figures")
    _write_aggregate_report(aggregate_dir, selected, aggregate_summary, aggregate_classification, recommendations_df)

    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_root,
        records_processed=records_done,
        input_paths=[classification_path, multi_summary_path, pilot_path],
    )
    print(f"Output: {output_root}")
    print(f"Records audited: {records_done}")


def _component_context(
    *,
    record_id: str,
    component: str,
    result: Any,
    record: Any,
    source_row: pd.Series,
    config: dict[str, Any],
    flc_h5: float,
    fhc: float,
    flc_recomputed: float,
    best_flc: float,
    matlab_flc: float,
) -> dict[str, Any]:
    if result is None:
        return {"RecordID": record_id, "component": component, "status": "FAILED_MISSING_COMPONENT", "metadata": record.metadata}
    time = result.time
    acc_for_snr = result.acc_raw_demeaned if result.acc_raw_demeaned.size else result.acc_raw
    fas_raw_freq, fas_raw = _fas(time, acc_for_snr)
    return {
        "RecordID": record_id,
        "component": component,
        "status": result.status,
        "metadata": record.metadata,
        "time": time,
        "acc_raw": result.acc_raw,
        "acc_demeaned": acc_for_snr,
        "dt": result.dt,
        "h5_flc": flc_h5,
        "flc_recomputed": flc_recomputed,
        "fhc": fhc,
        "best_variant_flc": best_flc,
        "matlab_flc": matlab_flc,
        "filter_order": int(config["processing"].get("filter", {}).get("order", 4)),
        "freq_noise": result.freq_noise,
        "fas_noise": result.fas_noise,
        "freq_s": result.freq_s,
        "fas_s": result.fas_s,
        "freq_snr": result.freq_snr,
        "snr_raw": result.snr_raw,
        "snr_smoothed": result.snr_smoothed,
        "fas_raw_freq": fas_raw_freq,
        "fas_raw": fas_raw,
        "disp_raw": result.disp_raw,
        "poly_disp": result.poly_disp,
        "disp_corrected": result.disp_corrected,
    }


def _window_quality_for_component(result: Any, record_id: str, component: str) -> pd.DataFrame:
    try:
        quality = compute_window_quality_metrics(result.time, result.acc_raw, result.windows)
    except Exception as exc:  # noqa: BLE001
        quality = pd.DataFrame([{"quality_class": "INVALID_WINDOWS", "quality_notes": str(exc)}])
    quality.insert(0, "component", component)
    quality.insert(0, "RecordID", record_id)
    return quality


def _local_snr_table(audit_record: dict[str, Any], flc_h5: float, config: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    try:
        curves = compute_snr_construction_curves(audit_record["time"], audit_record["acc"], audit_record["metadata"], b_values=[10, 20, 40])
        raw = curves["raw"]
        table = local_snr_table_around_h5(
            raw["freq"],
            raw["fas_noise"],
            raw["fas_s"],
            raw["snr"],
            curves,
            flc_h5,
            half_bins=15,
            threshold=float(config["processing"].get("snr", {}).get("threshold", 3.0)),
        )
        return table, curves
    except Exception:
        return pd.DataFrame(), {}


def _classification_inputs(
    result: Any,
    flc_h5: float,
    flc_recomputed: float,
    window_quality: pd.DataFrame,
    snr_audit: pd.DataFrame,
    transfer_summary: dict[str, Any],
    baseline_audit: pd.DataFrame,
    alignment: pd.DataFrame,
) -> dict[str, Any]:
    best_snr = _best_snr_row(snr_audit)
    baseline_row = baseline_audit.iloc[0].to_dict() if not baseline_audit.empty else {}
    alignment_row = alignment.iloc[0].to_dict() if not alignment.empty else {}
    quality_row = window_quality.iloc[0].to_dict() if not window_quality.empty else {}
    return {
        "status": result.status,
        "window_quality_class": quality_row.get("quality_class", ""),
        "best_snr_method": best_snr.get("smoothing_method", ""),
        "best_snr_improvement": best_snr.get("improvement_vs_current", math.nan),
        "empirical_transfer_matches_h5": transfer_summary.get("does_empirical_transfer_match_h5_flc_boolean", False),
        "transfer_rmse_h5": transfer_summary.get("low_frequency_transfer_rmse_vs_butterworth_h5_flc", math.nan),
        "baseline_h5_rmse": baseline_row.get("comparison_to_h5_displacement_rmse", math.nan),
        "baseline_fit_rmse": baseline_row.get("polynomial_fit_rmse", math.nan),
        "best_lag_samples_by_cross_correlation": alignment_row.get("best_lag_samples_by_cross_correlation", math.nan),
        "scale_factor_reprocessed_to_h5_processed": alignment_row.get("scale_factor_reprocessed_to_h5_processed", math.nan),
        "flc_error_log_abs": abs(math.log(flc_recomputed / flc_h5)) if flc_recomputed > 0 and flc_h5 > 0 else math.nan,
    }


def _aggregate_component_row(
    record_id: str,
    component: str,
    source_row: pd.Series,
    class_row: dict[str, Any],
    class_inputs: dict[str, Any],
) -> dict[str, Any]:
    return {
        "RecordID": record_id,
        "component": component,
        "Mw": source_row.get("Mw", math.nan),
        "TectonicType": source_row.get("TectonicType", ""),
        "classification": class_row.get("classification", ""),
        "evidence_summary": class_row.get("evidence_summary", ""),
        **{key: class_inputs.get(key) for key in sorted(class_inputs)},
    }


def _write_record_report(
    record_dir: Path,
    record_id: str,
    source_row: pd.Series,
    component_rows: list[dict[str, Any]],
    window_audit: pd.DataFrame,
    figures: list[Path],
) -> None:
    lines = [
        f"# Integrated processing audit: {record_id}",
        "",
        "Este report no modifica the pipeline principal ni the base original.",
        "",
        "## Metadata",
        "",
        f"- H5: `{source_row.get('h5_path', '')}`",
        f"- Mw: `{source_row.get('Mw', '')}`",
        f"- EventID: `{source_row.get('EventID', '')}`",
        f"- StationID: `{source_row.get('StationID', '')}`",
        "",
        "## Windows H5 vs BM16",
        "",
        _df_to_markdown(window_audit[["component", "window_status", "delta_S_end", "delta_NoiseStart", "delta_CodaStart", "delta_CodaEnd"]]),
        "",
        "## Clasificacion by component",
        "",
        _df_to_markdown(pd.DataFrame(component_rows)),
        "",
        "## Figures",
        "",
    ]
    for path in figures:
        if path.suffix.lower() == ".png":
            lines.append(f"- `{path.relative_to(record_dir)}`")
    lines.extend(
        [
            "",
            "## Recommendation",
            "",
            _record_recommendation(pd.DataFrame(component_rows)),
        ]
    )
    (record_dir / "processing_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_aggregate_report(
    aggregate_dir: Path,
    selected: pd.DataFrame,
    aggregate_summary: pd.DataFrame,
    aggregate_classification: pd.DataFrame,
    recommendations: pd.DataFrame,
) -> None:
    total_components = int(aggregate_classification["count"].sum()) if not aggregate_classification.empty else 0
    noise_count = _classification_count(aggregate_classification, "MAINLY_WINDOW_NOISE_QUALITY")
    invalid_count = _classification_count(aggregate_classification, "INVALID_WINDOWS")
    snr_count = _classification_count(aggregate_classification, "MAINLY_SNR_SMOOTHING")
    filter_count = _classification_count(aggregate_classification, "MAINLY_FILTER_IMPLEMENTATION")
    baseline_count = _classification_count(aggregate_classification, "MAINLY_BASELINE_CORRECTION")
    time_count = _classification_count(aggregate_classification, "MAINLY_TIME_ALIGNMENT")
    units_count = _classification_count(aggregate_classification, "MAINLY_UNITS_OR_SCALE")
    operational_count = _classification_count(aggregate_classification, "LIKELY_OPERATIONAL_OR_MANUAL_CRITERION")
    questions = {
        "A. Windows H5 vs BM16": (
            f"The audit marco {invalid_count}/{total_components} components como windows invalidas. "
            "The differences H5-BM16 by marcador estan in cada `window_audit.csv`."
        ),
        "B. Ruido limpio/estacionario": (
            f"The calidad of ruido appears como causa dominante in {noise_count}/{total_components} components."
        ),
        "C. Components problematicas": "The tabla aggregated separate clasificacion by component in `aggregate_component_classification.csv`.",
        "D. smooth_ratio vs ratio_of_smoothed_fas": "The CSV `snr_smoothing_audit_<component>.csv` reportan the mejor metodo by component.",
        "E. b Konno-Ohmachi": (
            f"SNR/suavizado appears como causa dominante in {snr_count}/{total_components} components; "
            "los CSV by component samplen that b reduce or no reduce the error."
        ),
        "F. Cruce persistente": (
            "The audit SNR incluye first_crossing, first_persistent_crossing, first_stable_band and "
            "closest_crossing_to_h5 for distinguir cruce temprano no persistente of selection conservativea."
        ),
        "G. nfft/grid": (
            "Este milestone no modifica the diagnostic previous causal: nfft sigue siendo un factor candidato, "
            "pero here does not applies automaticamente to the pipeline principal."
        ),
        "H. Transferencia empirica": (
            f"Filter/transferencia appears como causa dominante in {filter_count}/{total_components} components "
            "bajo the rules automaticas; the CSV `empirical_transfer_<component>.csv` samplen H_emp vs Butterworth."
        ),
        "I. Distancia aun using f_lc_H5": (
            "The CSV `processing_impact_metrics_<component>.csv` comforn H5 processed against reprocess_with_h5_flc "
            "y reprocess_with_recomputed_flc for verifiesr if the discrepancia persiste although is use f_lc oficial."
        ),
        "J. Source principal": (
            f"Counts dominantes: ruido={noise_count}, SNR={snr_count}, filter={filter_count}, "
            f"baseline={baseline_count}, time={time_count}, units={units_count}, "
            f"operational/no explicado={operational_count}, invalidas={invalid_count}."
        ),
        "K. Baja frequency": "Tusable, gain and energia residual baja frequency estan in the tables of impacto.",
        "L. Recommendation Milestone 3": "Mantener modos separate: validation with h5_reported, replica methodologicala with snr_recomputed and diagnostic with variantes.",
    }
    lines = [
        "# Integrated processing audit report",
        "",
        f"- Fecha: `{datetime.now().isoformat()}`",
        f"- Records selected: `{len(selected)}`",
        "",
        "## Records",
        "",
        _df_to_markdown(selected[["RecordID", "case_reason", "h5_path"]] if "h5_path" in selected else selected),
        "",
        "## Clasificacion aggregated",
        "",
        _df_to_markdown(aggregate_classification),
        "",
        "## Responses explicit",
        "",
    ]
    for question, answer in questions.items():
        lines.extend([f"### {question}", "", answer, ""])
    lines.extend(["## Recommendations", "", _df_to_markdown(recommendations)])
    (aggregate_dir / "integrated_processing_audit_report.md").write_text("\n".join(lines), encoding="utf-8")


def _aggregate_summary(rows: pd.DataFrame, classifications: pd.DataFrame) -> pd.DataFrame:
    if rows.empty:
        return pd.DataFrame([{"metric": "n_components", "value": 0}])
    out = [
        {"metric": "n_components", "value": len(rows)},
        {"metric": "n_records", "value": rows["RecordID"].nunique()},
        {"metric": "median_flc_error_log_abs", "value": pd.to_numeric(rows.get("flc_error_log_abs"), errors="coerce").median()},
        {
            "metric": "window_noise_quality_classifications",
            "value": int((rows.get("classification", "").astype(str) == "MAINLY_WINDOW_NOISE_QUALITY").sum()),
        },
        {
            "metric": "filter_implementstion_classifications",
            "value": int((rows.get("classification", "").astype(str) == "MAINLY_FILTER_IMPLEMENTATION").sum()),
        },
        {
            "metric": "baseline_classifications",
            "value": int((rows.get("classification", "").astype(str) == "MAINLY_BASELINE_CORRECTION").sum()),
        },
    ]
    for _, row in classifications.iterrows():
        out.append({"metric": f"classification_{row['classification']}", "value": row["count"]})
    return pd.DataFrame(out)


def _aggregate_recommendations(summary: pd.DataFrame, classifications: pd.DataFrame) -> pd.DataFrame:
    class_text = " ".join(classifications.get("classification", pd.Series(dtype=str)).astype(str))
    rows = [
        {
            "topic": "pipeline_main",
            "recommendation": "No forzar coincidencia with H5; keep traceability of filter_source.",
        },
        {
            "topic": "windows",
            "recommendation": "Revisar manualmente components clasificados como window of ruido/S before scaling.",
        },
        {
            "topic": "filter_baseline",
            "recommendation": "If H_emp does not parece to Butterworth H5, investigar implementscion exact before ajustar f_lc.",
        },
    ]
    if "LIKELY_OPERATIONAL_OR_MANUAL_CRITERION" in class_text:
        rows.append(
            {
                "topic": "operational_criterion",
                "recommendation": "Documentar como criterion operational no recuperable until tener evidence adicional.",
            }
        )
    return pd.DataFrame(rows)


def _aggregate_figures(classifications: pd.DataFrame, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    if classifications.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(classifications["classification"].astype(str), classifications["count"].astype(float))
    ax.set_ylabel("Component count")
    ax.set_title("Integrated audit component classifications")
    ax.tick_forms(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(figures_dir / "aggregate_component_classification.png", dpi=160)
    fig.savefig(figures_dir / "aggregate_component_classification.pdf")
    plt.close(fig)


def _write_missing_record(record_dir: Path, record_id: str, h5_path: Path) -> None:
    pd.DataFrame([{"RecordID": record_id, "status": "FAILED_MISSING_H5", "h5_path": str(h5_path)}]).to_csv(
        record_dir / "component_discrepancy_classification.csv", index=False
    )
    (record_dir / "processing_audit_report.md").write_text(
        f"# Integrated processing audit: {record_id}\n\nMissing H5 path: `{h5_path}`\n",
        encoding="utf-8",
    )


def _write_component_failure(component_dir: Path, record_id: str, component: str, status: str) -> None:
    row = {"RecordID": record_id, "component": component, "status": status}
    for name in [
        f"local_snr_table_{component}.csv",
        f"snr_smoothing_audit_{component}.csv",
        f"empirical_transfer_{component}.csv",
        f"baseline_audit_{component}.csv",
        f"processing_impact_metrics_{component}.csv",
        f"fas_audit_variants_{component}.csv",
        f"filter_implementstion_audit_{component}.csv",
    ]:
        pd.DataFrame([row]).to_csv(component_dir / name, index=False)


def _read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


def _row_for_record(multi_summary: pd.DataFrame, pilot: pd.DataFrame, record_id: str) -> pd.Series:
    for df in [multi_summary, pilot]:
        if not df.empty and "RecordID" in df:
            rows = df[df["RecordID"].astype(str) == str(record_id)]
            if not rows.empty:
                return rows.iloc[0]
    return pd.Series({"RecordID": record_id})


def _fill_metadata_from_row(metadata: dict[str, Any], row: pd.Series) -> None:
    for key in ["RecordID", "EventID", "StationID", "Mw", "TectonicType"]:
        if key in row and (metadata.get(key) is None or str(metadata.get(key)).lower() == "nan"):
            metadata[key] = row[key]


def _metadata_or_row_filter(metadata: dict[str, Any], row: pd.Series, prefix: str, component: str) -> float:
    value = _safe_float(metadata.get(f"{prefix}_{component}"))
    if np.isfinite(value):
        return value
    flat_col = "LowFrec_Filter_Hz_" if prefix == "f_lc" else "HighFrec_Filter_Hz_"
    parsed = parse_vector_string(row.get(flat_col, ""))
    idx = COMPONENTS.index(component)
    return _safe_float(parsed[idx]) if len(parsed) > idx else math.nan


def _best_variant_flc(df: pd.DataFrame, record_id: str, component: str) -> float:
    if df.empty:
        return math.nan
    rows = df[(df["RecordID"].astype(str) == str(record_id)) & (df["component"].astype(str) == component)]
    return _safe_float(rows.iloc[0].get("selected_flc")) if not rows.empty else math.nan


def _matlab_variant_flc(df: pd.DataFrame, record_id: str, component: str) -> float:
    if df.empty:
        return math.nan
    rows = df[(df["RecordID"].astype(str) == str(record_id)) & (df["component"].astype(str) == component)]
    return _safe_float(rows.iloc[0].get("selected_flc")) if not rows.empty else math.nan


def _safe_reprocess(time: np.ndarray, acc: np.ndarray, flc: float, fhc: float, config: dict[str, Any]) -> dict[str, np.ndarray]:
    if not (flc > 0 and fhc > 0):
        return {}
    try:
        from filtering_effect.replication.flc_impact_metrics import process_signal_with_flc

        return process_signal_with_flc(time, acc, flc=flc, fhc=fhc, config=config)
    except Exception:
        return {}


def _filter_for_baseline(result: Any, flc: float, fhc: float, config: dict[str, Any]) -> np.ndarray:
    if not (flc > 0 and fhc > 0) or result.time.size < 2:
        return np.array([])
    try:
        return butterworth_bandpass_frequency_domain(
            result.acc_raw_demeaned if result.acc_raw_demeaned.size else result.acc_raw,
            result.dt,
            flc,
            fhc,
            order=int(config["processing"].get("filter", {}).get("order", 4)),
        )
    except Exception:
        return np.array([])


def _best_snr_row(snr_audit: pd.DataFrame) -> dict[str, Any]:
    if snr_audit.empty or "error_log_abs" not in snr_audit:
        return {}
    df = snr_audit.copy()
    df["error_log_abs"] = pd.to_numeric(df["error_log_abs"], errors="coerce")
    df = df.dropna(subset=["error_log_abs"])
    return df.sort_values("error_log_abs").iloc[0].to_dict() if not df.empty else {}


def _fas(time: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if time.size < 2 or values.size < 2:
        return np.array([]), np.array([])
    dt = float(np.nanmedian(np.diff(time)))
    freq = np.fft.rfftfreq(values.size, d=dt)
    return freq, np.abs(np.fft.rfft(values))


def _concat_or_empty(frames: list[pd.DataFrame]) -> pd.DataFrame:
    valid = [frame for frame in frames if frame is not None and not frame.empty]
    return pd.concat(valid, ignore_index=True) if valid else pd.DataFrame()


def _df_to_markdown(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_Sin data._"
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


def _record_recommendation(rows: pd.DataFrame) -> str:
    if rows.empty:
        return "There is no evidence sufficient for recomendar cambios."
    classes = set(rows["classification"].astype(str))
    if "INVALID_WINDOWS" in classes:
        return "No usar este record for calibrar the pipeline until resolver windows invalidas."
    if "MAINLY_FILTER_IMPLEMENTATION" in classes:
        return "Priorizar audit of filter/padding before switch the rule f_lc."
    if "MAINLY_WINDOW_NOISE_QUALITY" in classes:
        return "Revisar definicion/calidad of window of ruido before scaling."
    return "Mantener pipeline principal and documentar differences by component."


def _answer_from_classification(classifications: pd.DataFrame, label: str) -> str:
    if classifications.empty:
        return "There are no components clasificados."
    rows = classifications[classifications["classification"].astype(str) == label]
    if rows.empty:
        return f"No appears `{label}` como causa dominante in the components audited."
    return f"`{label}` appears in {int(rows.iloc[0]['count'])} component(s)."


def _classification_count(classifications: pd.DataFrame, label: str) -> int:
    if classifications.empty:
        return 0
    rows = classifications[classifications["classification"].astype(str) == label]
    return 0 if rows.empty else int(rows.iloc[0]["count"])


def _h5_config(config: dict[str, Any]) -> dict[str, Any]:
    h5_config = dict(config["defaults"].get("h5", {}))
    h5_config["component_labels"] = config["defaults"].get("flatfiles", {}).get("component_labels", COMPONENTS)
    h5_config["signal_units_assumed"] = config["defaults"].get("diagnostics", {}).get("signal_units_assumed", {})
    return h5_config


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


if __name__ == "__main__":
    main()
