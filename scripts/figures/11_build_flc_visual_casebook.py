from __future__ import annotations

import argparse
from datetime import datetime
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

from filtering_effect.cli.common import add_config_arguments, load_config_from_args, save_direct_run_artifacts

from filtering_effect.io.parsers import parse_vector_string
from filtering_effect.io.paths import assert_not_inside_source
from filtering_effect.processing.fas import compute_fas, resample_or_interpolate_fas
from filtering_effect.processing.filters import butterworth_bandpass_gain
from filtering_effect.processing.process_bastias_single import process_single_h5_bastias
from filtering_effect.processing.snr import compute_snr
from filtering_effect.processing.windows import get_windows_from_h5_metadata
from filtering_effect.replication.compare_processed_signals import compare_time_series
from filtering_effect.replication.flc_impact_metrics import (
    compute_usable_period_from_flc,
    process_signal_with_flc,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
COMPONENTS = ["N", "E", "Z"]


def main() -> None:
    parser = add_config_arguments(argparse.ArgumentParser(description="Crea casebook visual of discrepancias f_lc."))
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-records", type=int, default=5)
    args = parser.parse_args()

    config = load_config_from_args(args)
    paths = config["paths"]
    output_dir = Path(args.output_dir) if args.output_dir else Path(paths["outputs_dir"]) / "02_flc_visual_casebook"
    assert_not_inside_source(output_dir, paths["source_dataset_root"])
    figures_dir = output_dir / "figures"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    causal_dir = Path(paths["outputs_dir"]) / "03_flc_causal_diagnostics"
    classification = pd.read_csv(causal_dir / "flc_discrepancy_classification.csv", low_memory=False)
    usable = pd.read_csv(causal_dir / "usable_period_impact.csv", low_memory=False)
    records = pd.read_csv(causal_dir / "records_used_for_causal_diagnostics.csv", low_memory=False)
    signal_metrics = pd.read_csv(causal_dir / "signal_impact_metrics.csv", low_memory=False)

    selected_cases = select_visual_cases(classification, usable, records, max_records=args.max_records)
    selected_cases.to_csv(output_dir / "selected_visual_cases.csv", index=False)

    generated_figures: list[Path] = []
    generated_tables: list[Path] = []
    component_summaries: list[dict[str, Any]] = []

    for _, case in selected_cases.iterrows():
        record_id = str(case["RecordID"])
        record_row = records[records["RecordID"].astype(str) == record_id].iloc[0]
        h5_path = Path(str(record_row["h5_path"]))
        try:
            record = process_single_h5_bastias(h5_path, config)
            _fill_metadata_from_row(record.metadata, record_row)
        except Exception as exc:  # noqa: BLE001 - keep the casebook moving.
            component_summaries.append(
                {
                    "RecordID": record_id,
                    "component": "",
                    "case_reason": case["case_reason"],
                    "status": "FAILED_RECORD_READ",
                    "visual_interpretation": str(exc),
                }
            )
            continue
        for component in COMPONENTS:
            context = build_component_context(
                record=record,
                record_row=record_row,
                component=component,
                config=config,
                signal_metrics=signal_metrics,
            )
            context["case_reason"] = case["case_reason"]
            context["representstive_component"] = case["representstive_component"]
            context["classification"] = _classification_for(classification, record_id, component)
            context["is_representstive_component"] = component == str(case["representstive_component"])
            table_path = tables_dir / f"{record_id}_{component}_snr_bins_around_h5.csv"
            context["local_bins"].to_csv(table_path, index=False)
            metrics_path = tables_dir / f"{record_id}_{component}_metrics.csv"
            context["metrics_table"].to_csv(metrics_path, index=False)
            generated_tables.extend([table_path, metrics_path])
            fig1 = figures_dir / f"{record_id}_{component}_windows_snr_fas.png"
            fig1_pdf = figures_dir / f"{record_id}_{component}_windows_snr_fas.pdf"
            fig2 = figures_dir / f"{record_id}_{component}_impact.png"
            fig2_pdf = figures_dir / f"{record_id}_{component}_impact.pdf"
            plot_windows_snr_fas(context, fig1, fig1_pdf)
            plot_impact(context, fig2, fig2_pdf)
            generated_figures.extend([fig1, fig1_pdf, fig2, fig2_pdf])
            component_summaries.append(component_summary_row(context, table_path, metrics_path, fig1, fig2))

    summary = pd.DataFrame(component_summaries)
    summary.to_csv(output_dir / "flc_visual_casebook_component_summary.csv", index=False)
    write_casebook_report(
        output_dir / "flc_visual_casebook_report.md",
        selected_cases=selected_cases,
        summary=summary,
        generated_figures=generated_figures,
        generated_tables=generated_tables,
    )
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(selected_cases),
        input_paths=[
            causal_dir / "flc_discrepancy_classification.csv",
            causal_dir / "usable_period_impact.csv",
            causal_dir / "records_used_for_causal_diagnostics.csv",
            causal_dir / "signal_impact_metrics.csv",
        ],
    )

    print(f"Output: {output_dir}")
    print(f"Records selected: {len(selected_cases)}")
    print(f"Figures generadas: {len(generated_figures)}")


def select_visual_cases(
    classification: pd.DataFrame,
    usable: pd.DataFrame,
    records: pd.DataFrame,
    *,
    max_records: int = 5,
) -> pd.DataFrame:
    """Select representstive record-component cases for visual inspection."""
    usable = usable.copy()
    usable["signed_log_delta"] = np.log(
        pd.to_numeric(usable["f_lc_recomputed"], errors="coerce")
        / pd.to_numeric(usable["f_lc_h5"], errors="coerce")
    )
    merged = classification.merge(
        usable[["RecordID", "component", "f_lc_h5", "f_lc_recomputed", "signed_log_delta"]],
        how="left",
        on=["RecordID", "component"],
        suffixes=("", "_usable"),
    )
    selected: list[dict[str, Any]] = []
    _add_case(selected, _extreme_case(merged, lambda df: df[df["signed_log_delta"] < 0].sort_values("signed_log_delta").head(1)), "largest_recomputed_below_h5")
    _add_case(
        selected,
        _extreme_case(merged, lambda df: df[df["signed_log_delta"] > 0].sort_values("signed_log_delta", ascending=False).head(1)),
        "largest_recomputed_above_h5",
    )
    _add_case(
        selected,
        _extreme_case(
            merged[merged["classification"] == "NEAR_MATCH_SMALL_DIFFERENCE"],
            lambda df: df.sort_values("best_error_log_abs").head(1),
        ),
        "near_match",
    )
    common_record = _common_flc_case(records, usable, selected)
    if common_record is not None:
        selected.append(common_record)
    invalid = merged[merged["classification"] == "INVALID_WINDOWS_OR_PARTIAL"].head(1)
    _add_case(selected, invalid, "invalid_or_partial_windows")
    out = _merge_duplicate_case_reasons(pd.DataFrame(selected)).head(int(max_records))
    return out.reset_index(drop=True)


def build_component_context(
    *,
    record,
    record_row: pd.Series,
    component: str,
    config: dict[str, Any],
    signal_metrics: pd.DataFrame,
) -> dict[str, Any]:
    result = record.components.get(component)
    metadata = record.metadata
    h5_flc = _safe_float(metadata.get(f"f_lc_{component}"))
    fhc = _safe_float(metadata.get(f"f_hc_{component}"))
    flatfile_flc = _component_flatfile_value(record_row.get("LowFrec_Filter_Hz_"), component)
    context: dict[str, Any] = {
        "RecordID": record_row.get("RecordID"),
        "component": component,
        "metadata": metadata,
        "status": result.status if result is not None else "FAILED_MISSING_COMPONENT",
        "warnings": "; ".join(result.warnings) if result is not None else "Missing component.",
        "h5_flc": h5_flc,
        "fhc": fhc,
        "flatfile_flc": flatfile_flc,
        "h5_processed_signals": record.h5_processed_signals,
        "metrics_from_causal": signal_metrics[
            (signal_metrics["RecordID"].astype(str) == str(record_row.get("RecordID")))
            & (signal_metrics["component"].astype(str) == component)
        ].copy(),
    }
    if result is None or result.time.size < 2:
        return _failed_context(context)
    context.update(
        {
            "time": result.time,
            "acc_raw": result.acc_raw,
            "acc_demeaned": result.acc_raw_demeaned,
            "flc_recomputed": result.flc_selected,
            "freq_noise": result.freq_noise,
            "fas_noise": result.fas_noise,
            "freq_s": result.freq_s,
            "fas_s": result.fas_s,
            "freq_snr": result.freq_snr,
            "snr_raw": result.snr_raw,
            "snr_smoothed": result.snr_smoothed,
            "windows": result.windows,
            "disp_raw": result.disp_raw,
            "poly_disp": result.poly_disp,
            "disp_corrected": result.disp_corrected,
            "acc_recomputed": result.acc_corrected,
            "vel_recomputed": result.vel_corrected,
        }
    )
    context["snr_at_h5"] = _interp(context["freq_snr"], context["snr_smoothed"], h5_flc)
    context["Tusable_h5"] = compute_usable_period_from_flc(h5_flc, factor=_usable_factor(config))
    context["Tusable_recomputed"] = compute_usable_period_from_flc(result.flc_selected, factor=_usable_factor(config))
    context["local_bins"] = local_bins_table(context["freq_snr"], context["snr_raw"], context["snr_smoothed"], h5_flc)
    context.update(_reprocessed_variants(context, config))
    context["metrics_table"] = build_metrics_table(context)
    return context


def plot_windows_snr_fas(context: dict[str, Any], output_png: Path, output_pdf: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
    fig.suptitle(f"{context['RecordID']} {context['component']} - windows, FAS and SNR")
    if context["status"] != "OK":
        _plot_failed(axes, context)
        _save(fig, output_png, output_pdf)
        return
    time = context["time"]
    acc = context["acc_demeaned"]
    axes[0, 0].plot(time, acc, color="0.25", linewidth=0.7)
    _mark_windows(axes[0, 0], context.get("windows", {}))
    axes[0, 0].set_title("Raw acceleration with windows")
    axes[0, 0].set_xlabel("Tiempo (s)")
    axes[0, 0].set_ylabel("acc")
    _zoom_window(axes[0, 1], time, acc, context.get("windows", {}).get("noise"), "Zoom ruido")
    _zoom_window(axes[1, 0], time, acc, context.get("windows", {}).get("s_wave"), "Zoom S")
    axes[1, 1].loglog(context["freq_noise"][1:], context["fas_noise"][1:], label="FAS ruido")
    axes[1, 1].loglog(context["freq_s"][1:], context["fas_s"][1:], label="FAS S")
    axes[1, 1].set_title("FAS ruido and S")
    axes[1, 1].set_xlabel("Hz")
    axes[1, 1].legend(loc="best")
    axes[2, 0].semilogx(context["freq_snr"][1:], context["snr_raw"][1:], label="SNR raw", alpha=0.55)
    axes[2, 0].semilogx(context["freq_snr"][1:], context["snr_smoothed"][1:], label="smoothed SNR")
    axes[2, 0].axhline(3.0, color="black", linestyle=":")
    _axvline(axes[2, 0], context["h5_flc"], "f_lc H5", "tab:red")
    _axvline(axes[2, 0], context["flc_recomputed"], "f_lc recalc", "tab:green")
    axes[2, 0].set_title("SNR and cutoffs")
    axes[2, 0].set_xlabel("Hz")
    axes[2, 0].legend(loc="best")
    _table_axis(axes[2, 1], context["local_bins"].head(21), "±10 bins around f_lc H5")
    for ax in axes.ravel():
        ax.grid(True, alpha=0.25)
    _save(fig, output_png, output_pdf)


def plot_impact(context: dict[str, Any], output_png: Path, output_pdf: Path) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 11), constrained_layout=True)
    fig.suptitle(f"{context['RecordID']} {context['component']} - impacto of f_lc")
    if context["status"] != "OK":
        _plot_failed(axes, context)
        _save(fig, output_png, output_pdf)
        return
    _plot_fas_comparison(axes[0, 0], context)
    _plot_time_series_comparison(axes[0, 1], context)
    _plot_residual(axes[1, 0], context)
    _plot_displacement(axes[1, 1], context)
    _plot_filter_gain(axes[2, 0], context)
    _table_axis(axes[2, 1], context["metrics_table"], "Metrics local")
    for ax in axes.ravel():
        ax.grid(True, alpha=0.25)
    _save(fig, output_png, output_pdf)


def local_bins_table(freq: np.ndarray, snr_raw: np.ndarray, snr_smoothed: np.ndarray, flc_h5: float) -> pd.DataFrame:
    if freq.size == 0 or not np.isfinite(flc_h5):
        return pd.DataFrame(columns=["index", "frequency_hz", "snr_raw", "snr_smoothed", "delta_to_h5"])
    idx = int(np.nanargmin(np.abs(freq - flc_h5)))
    start = max(0, idx - 10)
    end = min(freq.size, idx + 11)
    rows = []
    for index in range(start, end):
        rows.append(
            {
                "index": index,
                "frequency_hz": _safe_index(freq, index),
                "snr_raw": _safe_index(snr_raw, index),
                "snr_smoothed": _safe_index(snr_smoothed, index),
                "delta_to_h5": _safe_index(freq, index) - flc_h5,
            }
        )
    return pd.DataFrame(rows)


def build_metrics_table(context: dict[str, Any]) -> pd.DataFrame:
    rows = [
        {"metric": "f_lc_H5", "value": context.get("h5_flc")},
        {"metric": "f_lc_flatfile", "value": context.get("flatfile_flc")},
        {"metric": "f_lc_recomputed", "value": context.get("flc_recomputed")},
        {"metric": "SNR(f_lc_H5)", "value": context.get("snr_at_h5")},
        {"metric": "Tusable_H5", "value": context.get("Tusable_h5")},
        {"metric": "Tusable_recomputed", "value": context.get("Tusable_recomputed")},
    ]
    metrics = context.get("metrics_from_causal", pd.DataFrame())
    for _, row in metrics.iterrows():
        if row.get("variant_label") != "snr_recomputed":
            continue
        signal_type = row.get("signal_type")
        rows.extend(
            [
                {"metric": f"{signal_type}_RMSE", "value": row.get("rmse")},
                {"metric": f"{signal_type}_correlation", "value": row.get("correlation")},
                {"metric": f"{signal_type}_relative_peak_error", "value": row.get("relative_peak_error")},
                {"metric": f"{signal_type}_PG_peak_difference", "value": row.get("pgd_difference")},
            ]
        )
    return pd.DataFrame(rows)


def component_summary_row(context: dict[str, Any], table_path: Path, metrics_path: Path, fig1: Path, fig2: Path) -> dict[str, Any]:
    return {
        "RecordID": context.get("RecordID"),
        "component": context.get("component"),
        "case_reason": context.get("case_reason"),
        "representstive_component": context.get("representstive_component"),
        "classification": context.get("classification"),
        "status": context.get("status"),
        "f_lc_H5": context.get("h5_flc"),
        "f_lc_flatfile": context.get("flatfile_flc"),
        "f_lc_recomputed": context.get("flc_recomputed"),
        "SNR_at_h5": context.get("snr_at_h5"),
        "Tusable_H5": context.get("Tusable_h5"),
        "Tusable_recomputed": context.get("Tusable_recomputed"),
        "visual_interpretation": infer_visual_interpretation(context),
        "snr_bins_csv": str(table_path),
        "metrics_csv": str(metrics_path),
        "windows_snr_fas_figure": str(fig1),
        "impact_figure": str(fig2),
    }


def infer_visual_interpretation(context: dict[str, Any]) -> str:
    if context.get("status") != "OK":
        return "windows invalid or processing parcial; no es possible atribuir visually the difference."
    snr_at_h5 = _safe_float(context.get("snr_at_h5"))
    h5 = _safe_float(context.get("h5_flc"))
    rec = _safe_float(context.get("flc_recomputed"))
    if np.isfinite(snr_at_h5) and snr_at_h5 < 3:
        return "f_lc_H5 no meets SNR>=3 in the reconstruction; possible difference of windows/FAS/SNR or criterion external."
    if np.isfinite(h5) and np.isfinite(rec) and rec < h5:
        return "H5 parece more conservative that the primer cruce reconstruido; revisar persistencia of cruce, f_lc common or reporting."
    if np.isfinite(h5) and np.isfinite(rec) and rec > h5:
        return "The cruce reconstruido occurs after the f_lc H5; revisar window of ruido/S and SNR reconstruido."
    return "difference small or no identificable visually."


def write_casebook_report(
    output_path: Path,
    *,
    selected_cases: pd.DataFrame,
    summary: pd.DataFrame,
    generated_figures: list[Path],
    generated_tables: list[Path],
) -> None:
    lines = [
        "# Visual casebook of discrepancias f_lc",
        "",
        f"- `run_datetime`: `{datetime.now().astimezone().isoformat()}`",
        f"- Records selected: `{len(selected_cases)}`",
        f"- Figures generadas: `{len(generated_figures)}`",
        "",
        "Este casebook no modifica the pipeline principal ni the base original. The figures seeksn inspeccionar visually windows, FAS, SNR, filters, baseline and differences of signal.",
        "",
        "## Cases selected",
        "",
        _df_to_markdown(selected_cases),
        "",
    ]
    for record_id, group in summary.groupby("RecordID", sort=False):
        lines.extend(
            [
                f"## {record_id}",
                "",
                f"- Ratio of selection: `{group['case_reason'].iloc[0]}`",
                "",
                _df_to_markdown(
                    group[
                        [
                            "component",
                            "classification",
                            "status",
                            "f_lc_H5",
                            "f_lc_recomputed",
                            "SNR_at_h5",
                            "Tusable_H5",
                            "Tusable_recomputed",
                            "visual_interpretation",
                        ]
                    ]
                ),
                "",
                "Figures and tables:",
                "",
            ]
        )
        for _, row in group.iterrows():
            lines.extend(
                [
                    f"- `{row['component']}` windows/SNR/FAS: `{Path(row['windows_snr_fas_figure']).name}`",
                    f"- `{row['component']}` impacto: `{Path(row['impact_figure']).name}`",
                    f"- `{row['component']}` bins SNR: `{Path(row['snr_bins_csv']).name}`",
                    f"- `{row['component']}` metrics: `{Path(row['metrics_csv']).name}`",
                ]
            )
        lines.append("")
    lines.extend(["## Conclusion", "", *conclusion_lines(summary), ""])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def conclusion_lines(summary: pd.DataFrame) -> list[str]:
    if summary.empty:
        return ["- Do not generateon cases valid."]
    text = " ".join(summary["visual_interpretation"].dropna().astype(str))
    lines = []
    if "windows invalid" in text:
        lines.append("- Hay to least un case donde the causa inmediata es window invalid or processing parcial.")
    if "H5 parece more conservative" in text:
        lines.append("- En algunos components the difference parece associated to un criterion of cruce more conservative that the primer cruce reconstruido.")
    if "no meets SNR>=3" in text:
        lines.append("- En algunos components `f_lc_H5` no meets SNR>=3 with the reconstruction current; visually apunta to differences of FAS/SNR/windows or to un criterion external no reproducido.")
    if "occurs after" in text:
        lines.append("- En algunos components the cruce reconstruido occurs after H5; revisar windows of ruido/S and stability of the SNR.")
    lines.append("- Padding/taper/filter/baseline mustn interpretarse case to case: the casebook sample su impacto, pero no applies cambios automatics.")
    lines.append("- If una causa no appears clara in the curves, clasificarla como no identificable visually and keep the pipeline without cambios.")
    return lines


def _reprocessed_variants(context: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if not all(np.isfinite(_safe_float(value)) and _safe_float(value) > 0 for value in [context.get("h5_flc"), context.get("fhc")]):
        return out
    try:
        out["reprocessed_h5_flc"] = process_signal_with_flc(
            context["time"],
            context["acc_demeaned"],
            flc=context["h5_flc"],
            fhc=context["fhc"],
            config=config,
        )
    except Exception as exc:  # noqa: BLE001
        out["reprocessed_h5_error"] = str(exc)
    if np.isfinite(_safe_float(context.get("flc_recomputed"))) and _safe_float(context.get("flc_recomputed")) > 0:
        try:
            out["reprocessed_recomputed_flc"] = process_signal_with_flc(
                context["time"],
                context["acc_demeaned"],
                flc=context["flc_recomputed"],
                fhc=context["fhc"],
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            out["reprocessed_recomputed_error"] = str(exc)
    return out


def _plot_fas_comparison(ax, context: dict[str, Any]) -> None:
    series = {
        "raw": (context["time"], context["acc_demeaned"]),
    }
    h5_acc = _h5_signal(context, "acc")
    if h5_acc:
        series["H5 processed"] = (h5_acc["time"], h5_acc["values"])
    if "reprocessed_h5_flc" in context:
        series["reproc H5 flc"] = (context["time"], context["reprocessed_h5_flc"]["acc"])
    if "reprocessed_recomputed_flc" in context:
        series["reproc recomputed flc"] = (context["time"], context["reprocessed_recomputed_flc"]["acc"])
    for label, (time, values) in series.items():
        try:
            freq, fas = compute_fas(np.asarray(time), np.asarray(values))
            ax.loglog(freq[1:], fas[1:], label=label, alpha=0.8)
        except Exception:
            continue
    ax.set_title("FAS acceleration")
    ax.set_xlabel("Hz")
    ax.legend(loc="best", fontsize="small")


def _plot_time_series_comparison(ax, context: dict[str, Any]) -> None:
    h5_acc = _h5_signal(context, "acc")
    if h5_acc:
        ax.plot(h5_acc["time"], h5_acc["values"], color="black", linewidth=0.8, label="H5 processed")
    if "reprocessed_h5_flc" in context:
        ax.plot(context["time"], context["reprocessed_h5_flc"]["acc"], linewidth=0.75, label="reproc H5 flc")
    if "reprocessed_recomputed_flc" in context:
        ax.plot(context["time"], context["reprocessed_recomputed_flc"]["acc"], linewidth=0.75, label="reproc recomputed flc")
    ax.set_title("Acceleration processed")
    ax.set_xlabel("Tiempo (s)")
    ax.legend(loc="best", fontsize="small")


def _plot_residual(ax, context: dict[str, Any]) -> None:
    h5_acc = _h5_signal(context, "acc")
    if h5_acc and "reprocessed_recomputed_flc" in context:
        common = context["time"]
        ref = np.interp(common, h5_acc["time"], h5_acc["values"])
        residual = ref - context["reprocessed_recomputed_flc"]["acc"]
        ax.plot(common, residual, color="tab:red", linewidth=0.75)
    ax.set_title("Residual H5 - reproc recomputed")
    ax.set_xlabel("Tiempo (s)")


def _plot_displacement(ax, context: dict[str, Any]) -> None:
    ax.plot(context["time"], context.get("disp_raw", np.array([])), label="disp before baseline", alpha=0.75)
    ax.plot(context["time"], context.get("poly_disp", np.array([])), label="polinomio", alpha=0.75)
    ax.plot(context["time"], context.get("disp_corrected", np.array([])), label="disp corrected", alpha=0.75)
    h5_dis = _h5_signal(context, "dis")
    if h5_dis:
        ax.plot(h5_dis["time"], h5_dis["values"], label="H5 dis", color="black", linewidth=0.8)
    ax.set_title("Displacement and baseline")
    ax.set_xlabel("Tiempo (s)")
    ax.legend(loc="best", fontsize="small")


def _plot_filter_gain(ax, context: dict[str, Any]) -> None:
    freq = np.logspace(-3, 2, 1000)
    order = 4
    if np.isfinite(context.get("h5_flc", np.nan)) and np.isfinite(context.get("fhc", np.nan)):
        ax.semilogx(freq, butterworth_bandpass_gain(freq, context["h5_flc"], context["fhc"], order), label="H5 flc")
    if np.isfinite(context.get("flc_recomputed", np.nan)) and np.isfinite(context.get("fhc", np.nan)):
        ax.semilogx(freq, butterworth_bandpass_gain(freq, context["flc_recomputed"], context["fhc"], order), label="recomputed flc")
    ax.set_title("Ganancia filter")
    ax.set_xlabel("Hz")
    ax.legend(loc="best", fontsize="small")


def _zoom_window(ax, time: np.ndarray, values: np.ndarray, window, title: str) -> None:
    if window is None:
        ax.text(0.5, 0.5, "Window no available", ha="center", va="center")
        ax.set_title(title)
        return
    mask = (time >= window.start) & (time <= window.end)
    ax.plot(time[mask], values[mask], color="0.25", linewidth=0.75)
    ax.set_title(title)
    ax.set_xlabel("Tiempo (s)")


def _mark_windows(ax, windows: dict[str, Any]) -> None:
    colors = {"noise": "tab:gray", "p_wave": "tab:blue", "s_wave": "tab:orange", "coda": "tab:green"}
    for name, window in windows.items():
        ax.axvspan(window.start, window.end, alpha=0.12, color=colors.get(name, "tab:purple"), label=name)
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(handles, labels, loc="best", fontsize="small")


def _h5_signal(context: dict[str, Any], signal_type: str) -> dict[str, np.ndarray] | None:
    key = f"processed_{context['component']}_{signal_type}"
    signal = context["h5_processed_signals"].get(key)
    if not signal:
        return None
    values = np.asarray(signal["values"], dtype=float)
    if values.size < 10:
        return None
    return {"time": np.asarray(signal["time"], dtype=float), "values": values}


def _table_axis(ax, df: pd.DataFrame, title: str) -> None:
    ax.axis("off")
    ax.set_title(title)
    if df.empty:
        ax.text(0.5, 0.5, "Sin data", ha="center", va="center")
        return
    display = df.copy().head(12)
    for col in display.columns:
        display[col] = display[col].map(_fmt)
    table = ax.table(cellText=display.values, colLabels=display.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.25)


def _plot_failed(axes, context: dict[str, Any]) -> None:
    for ax in axes.ravel():
        ax.axis("off")
    axes[0, 0].text(
        0.02,
        0.7,
        f"Status: {context.get('status')}\nWarnings: {context.get('warnings')}",
        va="top",
        ha="left",
        wrap=True,
    )


def _save(fig, output_png: Path, output_pdf: Path) -> None:
    fig.savefig(output_png, dpi=180)
    fig.savefig(output_pdf)
    plt.close(fig)


def _add_case(selected: list[dict[str, Any]], row: pd.DataFrame, reason: str) -> None:
    if row is None or row.empty:
        return
    item = row.iloc[0].to_dict()
    selected.append(
        {
            "RecordID": item["RecordID"],
            "representstive_component": item.get("component", ""),
            "case_reason": reason,
            "classification": item.get("classification", ""),
            "signed_log_delta": item.get("signed_log_delta", np.nan),
            "best_error_log_abs": item.get("best_error_log_abs", np.nan),
        }
    )


def _merge_duplicate_case_reasons(selected: pd.DataFrame) -> pd.DataFrame:
    if selected.empty:
        return selected
    rows: list[dict[str, Any]] = []
    for record_id, group in selected.groupby("RecordID", sort=False):
        first = group.iloc[0].to_dict()
        first["case_reason"] = "; ".join(
            dict.fromkeys(str(reason) for reason in group["case_reason"].dropna() if str(reason))
        )
        first["representstive_component"] = "; ".join(
            dict.fromkeys(
                str(component)
                for component in group["representstive_component"].dropna()
                if str(component)
            )
        )
        classifications = [
            str(value)
            for value in group["classification"].dropna()
            if str(value) and str(value).lower() != "nan"
        ]
        first["classification"] = "; ".join(dict.fromkeys(classifications))
        rows.append(first)
    return pd.DataFrame(rows)


def _extreme_case(df: pd.DataFrame, selector) -> pd.DataFrame:
    if df.empty:
        return df
    return selector(df)


def _common_flc_case(records: pd.DataFrame, usable: pd.DataFrame, selected: list[dict[str, Any]]) -> dict[str, Any] | None:
    selected_ids = {item["RecordID"] for item in selected}
    for record_id, group in usable.groupby("RecordID", sort=False):
        if record_id in selected_ids:
            continue
        h5 = pd.to_numeric(group["f_lc_h5"], errors="coerce").dropna()
        if len(h5) >= 3 and np.allclose(h5, h5.iloc[0]):
            idx = group["signed_log_delta"].abs().idxmax() if "signed_log_delta" in group else group.index[0]
            component = group.loc[idx, "component"]
            return {
                "RecordID": record_id,
                "representstive_component": component,
                "case_reason": "common_flc_nez",
                "classification": "",
                "signed_log_delta": group.loc[idx, "signed_log_delta"] if "signed_log_delta" in group else np.nan,
                "best_error_log_abs": np.nan,
            }
    return None


def _classification_for(classification: pd.DataFrame, record_id: str, component: str) -> str:
    rows = classification[
        (classification["RecordID"].astype(str) == str(record_id)) & (classification["component"].astype(str) == component)
    ]
    return "" if rows.empty else str(rows.iloc[0].get("classification", ""))


def _failed_context(context: dict[str, Any]) -> dict[str, Any]:
    context["local_bins"] = pd.DataFrame()
    context["metrics_table"] = pd.DataFrame([{"metric": "status", "value": context.get("status")}])
    return context


def _fill_metadata_from_row(metadata: dict[str, Any], row: pd.Series) -> None:
    for key in ["RecordID", "EventID", "StationID", "Mw", "TectonicType"]:
        if key in row and (metadata.get(key) is None or str(metadata.get(key)).lower() == "nan"):
            metadata[key] = row[key]


def _component_flatfile_value(value: Any, component: str) -> float:
    values = parse_vector_string(value)
    index = COMPONENTS.index(component)
    return values[index] if len(values) > index else math.nan


def _usable_factor(config: dict[str, Any]) -> float:
    return float(config["processing"]["filter"].get("usable_period_factor", 1.25))


def _interp(freq: np.ndarray, values: np.ndarray, target: float) -> float:
    if freq.size == 0 or values.size == 0 or not np.isfinite(target):
        return math.nan
    return float(np.interp(target, freq, values, left=np.nan, right=np.nan))


def _axvline(ax, value: float, label: str, color: str) -> None:
    if np.isfinite(_safe_float(value)):
        ax.axvline(float(value), color=color, linestyle="--", linewidth=0.9, label=label)


def _safe_index(values: np.ndarray, index: int) -> float:
    if index < 0 or index >= values.size:
        return math.nan
    value = values[index]
    return float(value) if np.isfinite(value) else math.nan


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _fmt(value: Any) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, float):
        return f"{value:.4g}"
    return str(value)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin data._"
    display = df.copy()
    for column in display.columns:
        display[column] = display[column].map(_fmt)
    rows = ["| " + " | ".join(display.columns) + " |", "| " + " | ".join(["---"] * len(display.columns)) + " |"]
    for _, row in display.iterrows():
        rows.append("| " + " | ".join(str(row[column]).replace("|", "\\|") for column in display.columns) + " |")
    return "\n".join(rows)


if __name__ == "__main__":
    main()
