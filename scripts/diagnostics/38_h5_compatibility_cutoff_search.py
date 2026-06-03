"""Search cutoff variants that best reproduce H5-reported f_lc/f_hc."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import UTC, datetime
import hashlib
import math
from pathlib import Path
import sys
from typing import Any, Iterable

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import add_config_arguments, load_config_from_args, save_direct_run_artifacts  # noqa: E402
from filtering_effect.io.h5_reader import get_h5_record_summary, read_all_available_signals  # noqa: E402
from filtering_effect.processing.windows import get_windows_from_h5_metadata  # noqa: E402


COMPONENTS = ("N", "E", "Z")
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "21_flc_fhc_h5_compatibility_search"
CUTOFFS_DEFAULT = PROJECT_ROOT / "outputs" / "19_hito_3e_validation_closure" / "hito3e_visual_check_cutoffs.csv"
MASTER_INDEX_DEFAULT = PROJECT_ROOT / "data" / "index" / "master_record_index.csv"


@dataclass(frozen=True)
class FLCSearchVariant:
    """Low-cut compatibility variant."""

    nfft_mode: str
    snr_construction: str
    konno_b: float
    taper: str
    demean_policy: str
    fas_normalization: str
    endpoint_policy: str
    crossing_rule: str

    @property
    def variant_label(self) -> str:
        return (
            f"nfft={self.nfft_mode}|snr={self.snr_construction}|b={self.konno_b:g}|"
            f"taper={self.taper}|demean={self.demean_policy}|norm={self.fas_normalization}|"
            f"endpoint={self.endpoint_policy}|cross={self.crossing_rule}"
        )

    @property
    def variant_id(self) -> str:
        return hashlib.sha1(self.variant_label.encode("utf-8")).hexdigest()[:12]

    @property
    def uses_h5_target(self) -> bool:
        return "oracle" in self.crossing_rule


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", type=Path, default=CUTOFFS_DEFAULT)
    parser.add_argument("--master-index", type=Path, default=MASTER_INDEX_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--max-components", type=int, default=None)
    parser.add_argument("--design", choices=["focused", "full"], default="focused")
    parser.add_argument("--max-flc-eval-hz", type=float, default=2.0)
    parser.add_argument("--include-oracle", action="store_true", default=True)
    parser.add_argument("--exclude-oracle", action="store_false", dest="include_oracle")
    parser.add_argument("--record-id", action="append", default=[])
    add_config_arguments(parser)
    args = parser.parse_args()

    config = load_config_from_args(args)
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    cutoffs = _load_cutoffs(args.cutoffs)
    master = pd.read_csv(args.master_index, low_memory=False)
    selection = _build_selection(cutoffs, master, args.record_id, args.max_records, args.max_components)
    variants = build_flc_variants(args.design, include_oracle=args.include_oracle)

    flc_rows: list[dict[str, Any]] = []
    component_context_rows: list[dict[str, Any]] = []
    h5_cfg = config["defaults"]["h5"]
    started = datetime.now(UTC)
    for idx, (record_id, group) in enumerate(selection.groupby("RecordID", sort=False), start=1):
        print(f"[{idx}/{selection['RecordID'].nunique()}] {record_id}")
        master_row = master.loc[master["RecordID"].astype(str).eq(str(record_id))]
        if master_row.empty:
            _append_missing_record(group, flc_rows, component_context_rows, "FAILED_MISSING_MASTER_ROW")
            continue
        record_row = master_row.iloc[0]
        h5_path = Path(str(record_row.get("h5_path", "")))
        if not h5_path.exists():
            _append_missing_record(group, flc_rows, component_context_rows, "FAILED_MISSING_H5")
            continue
        try:
            summary = get_h5_record_summary(h5_path, h5_cfg)
            metadata = _metadata_with_master_values(summary["metadata"], record_row)
            signals = read_all_available_signals(h5_path, h5_cfg)
        except Exception as exc:  # noqa: BLE001 - diagnostics should continue.
            _append_missing_record(group, flc_rows, component_context_rows, f"FAILED_H5_READ: {exc}")
            continue
        for _, target in group.iterrows():
            component = str(target["component"])
            context = _component_context(record_row, target, metadata, signals, component)
            component_context_rows.append(context["context_row"])
            if context["status"] != "OK":
                flc_rows.extend(_failed_variant_rows(target, variants, context["status"]))
                continue
            cache: dict[tuple[Any, ...], dict[str, Any]] = {}
            for variant in variants:
                flc_rows.append(evaluate_flc_variant(context, variant, args.max_flc_eval_hz, cache))

    flc_results = pd.DataFrame(flc_rows)
    component_context = pd.DataFrame(component_context_rows)
    fhc_results = evaluate_fhc_variants(component_context)
    flc_ranking = rank_flc_variants(flc_results)
    fhc_ranking = rank_fhc_variants(fhc_results)
    combined_ranking = rank_combined_policies(flc_ranking, fhc_ranking)
    componentwise_best = best_componentwise_summary(flc_results, fhc_results)
    recommended_policies = build_recommended_policy_summary(flc_ranking, fhc_ranking, combined_ranking)

    flc_results.to_csv(output_dir / "flc_variant_results.csv", index=False)
    flc_ranking.to_csv(output_dir / "flc_variant_global_ranking.csv", index=False)
    fhc_results.to_csv(output_dir / "fhc_variant_results.csv", index=False)
    fhc_ranking.to_csv(output_dir / "fhc_variant_global_ranking.csv", index=False)
    combined_ranking.to_csv(output_dir / "combined_policy_ranking.csv", index=False)
    recommended_policies.to_csv(output_dir / "recommended_policy_summary.csv", index=False)
    component_context.to_csv(output_dir / "component_context.csv", index=False)
    componentwise_best.to_csv(output_dir / "componentwise_best_upper_bound.csv", index=False)

    write_report(
        output_dir / "audit_report.md",
        flc_results,
        flc_ranking,
        fhc_results,
        fhc_ranking,
        combined_ranking,
        componentwise_best,
        recommended_policies,
        args,
        elapsed_s=(datetime.now(UTC) - started).total_seconds(),
    )
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=int(selection["RecordID"].nunique()),
        input_paths=[args.cutoffs, args.master_index],
    )
    print(f"Done. Wrote compatibility search to: {output_dir}")


def build_flc_variants(design: str, *, include_oracle: bool) -> list[FLCSearchVariant]:
    """Build bounded compatibility variants."""
    if design == "focused":
        nfft_modes = ["window_length", "next_power_of_two"]
        endpoint_policies = ["matlab_inclusive"]
        snr_constructions = ["smooth_ratio", "ratio_of_smoothed_fas"]
        konno_bs = [10.0, 20.0, 40.0]
        tapers = ["none", "cosine_5_percent"]
        demean_policies = ["none", "full_record_mean"]
        normalizations = ["raw_fft_amplitude", "amplitude_divided_by_n"]
        crossing_rules = [
            "methodological_2026_strict",
            "legacy_first_ge_prefilter",
            "legacy_persistent_ge_prefilter",
        ]
    else:
        nfft_modes = ["window_length", "next_power_of_two", "double_length"]
        endpoint_policies = ["matlab_inclusive", "python_exclusive"]
        snr_constructions = ["smooth_ratio", "ratio_of_smoothed_fas"]
        konno_bs = [10.0, 20.0, 30.0, 40.0]
        tapers = ["none", "cosine_5_percent"]
        demean_policies = ["none", "full_record_mean"]
        normalizations = ["raw_fft_amplitude", "amplitude_divided_by_n", "one_sided_amplitude"]
        crossing_rules = [
            "methodological_2026_strict",
            "legacy_first_ge_prefilter",
            "legacy_first_gt_prefilter",
            "legacy_persistent_ge_prefilter",
            "legacy_last_persistent_ge_prefilter",
        ]
    if include_oracle:
        crossing_rules = [*crossing_rules, "oracle_closest_ge_crossing_to_h5"]

    variants = [
        FLCSearchVariant(
            nfft_mode=nfft_mode,
            endpoint_policy=endpoint_policy,
            snr_construction=snr_construction,
            konno_b=konno_b,
            taper=taper,
            demean_policy=demean_policy,
            fas_normalization=normalization,
            crossing_rule=crossing_rule,
        )
        for nfft_mode in nfft_modes
        for endpoint_policy in endpoint_policies
        for snr_construction in snr_constructions
        for konno_b in konno_bs
        for taper in tapers
        for demean_policy in demean_policies
        for normalization in normalizations
        for crossing_rule in crossing_rules
    ]
    return variants


def evaluate_flc_variant(
    context: dict[str, Any],
    variant: FLCSearchVariant,
    max_eval_hz: float,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    target = _safe_float(context.get("f_lc_h5_hz"))
    try:
        curve = _curve_for_variant(context, variant, max_eval_hz, cache)
        selected = _select_flc(curve["freq"], curve["snr"], target, variant.crossing_rule)
        status = selected["status"]
        selected_flc = selected["selected_flc"]
        notes = selected["notes"]
    except Exception as exc:  # noqa: BLE001 - variant failures are diagnostic rows.
        curve = {}
        status = "FAILED_EXCEPTION"
        selected_flc = math.nan
        notes = str(exc)
    error_log = abs(math.log(selected_flc / target)) if selected_flc > 0 and target > 0 else math.nan
    abs_diff = abs(selected_flc - target) if np.isfinite(selected_flc) and np.isfinite(target) else math.nan
    return {
        "RecordID": context.get("RecordID"),
        "component": context.get("component"),
        "variant_id": variant.variant_id,
        "variant_label": variant.variant_label,
        "uses_h5_target": variant.uses_h5_target,
        "selected_flc_hz": selected_flc,
        "f_lc_h5_hz": target,
        "flc_abs_diff_hz": abs_diff,
        "flc_error_log_abs": error_log,
        "flc_match_abs_0p005_hz": bool(np.isfinite(abs_diff) and abs_diff <= 0.005),
        "flc_match_log_5pct": bool(np.isfinite(error_log) and error_log <= math.log(1.05)),
        "status": status,
        "notes": notes,
        "nfft_mode": variant.nfft_mode,
        "endpoint_policy": variant.endpoint_policy,
        "snr_construction": variant.snr_construction,
        "konno_b": variant.konno_b,
        "taper": variant.taper,
        "demean_policy": variant.demean_policy,
        "fas_normalization": variant.fas_normalization,
        "crossing_rule": variant.crossing_rule,
        "nfft": curve.get("nfft", math.nan),
        "df_hz": curve.get("df_hz", math.nan),
        "max_eval_hz": max_eval_hz,
    }


def evaluate_fhc_variants(component_context: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if component_context.empty:
        return pd.DataFrame()
    table = component_context.copy()
    table["fs_hz"] = pd.to_numeric(table["fs_hz"], errors="coerce")
    table["f_hc_h5_hz"] = pd.to_numeric(table["f_hc_h5_hz"], errors="coerce")
    fs_modes = _learned_fhc_by_group(table, ["fs_hz"])
    fs_component_modes = _learned_fhc_by_group(table, ["fs_hz", "component"])
    global_mode = _mode_numeric(table["f_hc_h5_hz"])
    for _, row in table.iterrows():
        fs = _safe_float(row.get("fs_hz"))
        h5 = _safe_float(row.get("f_hc_h5_hz"))
        component = str(row.get("component", ""))
        values = {
            "paper_2026_0p8_nyquist": 0.4 * fs if fs > 0 else math.nan,
            "full_nyquist": 0.5 * fs if fs > 0 else math.nan,
            "round_0p8_nyq_to_5hz": _round_to_step(0.4 * fs, 5.0),
            "floor_0p8_nyq_to_5hz": _floor_to_step(0.4 * fs, 5.0),
            "global_h5_mode_learned": global_mode,
            "fs_h5_mode_learned": fs_modes.get((round(fs, 6),), math.nan),
            "fs_component_h5_mode_learned": fs_component_modes.get((round(fs, 6), component), math.nan),
            "h5_reported_oracle": h5,
        }
        for label, value in values.items():
            error_log = abs(math.log(value / h5)) if value > 0 and h5 > 0 else math.nan
            abs_diff = abs(value - h5) if np.isfinite(value) and np.isfinite(h5) else math.nan
            rows.append(
                {
                    "RecordID": row.get("RecordID"),
                    "component": component,
                    "fhc_rule": label,
                    "uses_h5_target": label == "h5_reported_oracle",
                    "learned_from_h5": "learned" in label,
                    "fs_hz": fs,
                    "selected_fhc_hz": value,
                    "f_hc_h5_hz": h5,
                    "fhc_abs_diff_hz": abs_diff,
                    "fhc_error_log_abs": error_log,
                    "fhc_match_abs_1hz": bool(np.isfinite(abs_diff) and abs_diff <= 1.0),
                    "fhc_match_abs_5hz": bool(np.isfinite(abs_diff) and abs_diff <= 5.0),
                    "status": "OK" if np.isfinite(value) and np.isfinite(h5) else "FAILED_NONFINITE",
                }
            )
    return pd.DataFrame(rows)


def rank_flc_variants(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    df = results.copy()
    ok = df[df["status"].eq("OK")].copy()
    rows = []
    for (variant_id, variant_label), group in ok.groupby(["variant_id", "variant_label"], sort=False):
        errors = pd.to_numeric(group["flc_error_log_abs"], errors="coerce").dropna()
        abs_diff = pd.to_numeric(group["flc_abs_diff_hz"], errors="coerce").dropna()
        first = group.iloc[0]
        rows.append(
            {
                "variant_id": variant_id,
                "variant_label": variant_label,
                "uses_h5_target": bool(first["uses_h5_target"]),
                "n_ok": int(len(errors)),
                "median_flc_error_log_abs": float(errors.median()) if not errors.empty else math.nan,
                "mean_flc_error_log_abs": float(errors.mean()) if not errors.empty else math.nan,
                "p90_flc_error_log_abs": float(errors.quantile(0.9)) if not errors.empty else math.nan,
                "median_flc_abs_diff_hz": float(abs_diff.median()) if not abs_diff.empty else math.nan,
                "match_abs_0p005_count": int(group["flc_match_abs_0p005_hz"].fillna(False).sum()),
                "match_log_5pct_count": int(group["flc_match_log_5pct"].fillna(False).sum()),
                "match_log_5pct_rate": float(group["flc_match_log_5pct"].fillna(False).mean()),
                "nfft_mode": first["nfft_mode"],
                "endpoint_policy": first["endpoint_policy"],
                "snr_construction": first["snr_construction"],
                "konno_b": first["konno_b"],
                "taper": first["taper"],
                "demean_policy": first["demean_policy"],
                "fas_normalization": first["fas_normalization"],
                "crossing_rule": first["crossing_rule"],
            }
        )
    ranking = pd.DataFrame(rows)
    return ranking.sort_values(
        ["uses_h5_target", "median_flc_error_log_abs", "p90_flc_error_log_abs", "match_log_5pct_rate"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def rank_fhc_variants(results: pd.DataFrame) -> pd.DataFrame:
    if results.empty:
        return pd.DataFrame()
    ok = results[results["status"].eq("OK")].copy()
    rows = []
    for rule, group in ok.groupby("fhc_rule", sort=False):
        errors = pd.to_numeric(group["fhc_error_log_abs"], errors="coerce").dropna()
        abs_diff = pd.to_numeric(group["fhc_abs_diff_hz"], errors="coerce").dropna()
        rows.append(
            {
                "fhc_rule": rule,
                "uses_h5_target": bool(group.iloc[0]["uses_h5_target"]),
                "learned_from_h5": bool(group.iloc[0].get("learned_from_h5", False)),
                "n_ok": int(len(errors)),
                "median_fhc_error_log_abs": float(errors.median()) if not errors.empty else math.nan,
                "mean_fhc_error_log_abs": float(errors.mean()) if not errors.empty else math.nan,
                "p90_fhc_error_log_abs": float(errors.quantile(0.9)) if not errors.empty else math.nan,
                "median_fhc_abs_diff_hz": float(abs_diff.median()) if not abs_diff.empty else math.nan,
                "match_abs_1hz_count": int(group["fhc_match_abs_1hz"].fillna(False).sum()),
                "match_abs_5hz_count": int(group["fhc_match_abs_5hz"].fillna(False).sum()),
                "match_abs_5hz_rate": float(group["fhc_match_abs_5hz"].fillna(False).mean()),
            }
        )
    ranking = pd.DataFrame(rows)
    return ranking.sort_values(
        ["uses_h5_target", "median_fhc_error_log_abs", "p90_fhc_error_log_abs", "match_abs_5hz_rate"],
        ascending=[True, True, True, False],
    ).reset_index(drop=True)


def rank_combined_policies(flc_ranking: pd.DataFrame, fhc_ranking: pd.DataFrame) -> pd.DataFrame:
    if flc_ranking.empty or fhc_ranking.empty:
        return pd.DataFrame()
    flc = flc_ranking.copy()
    fhc = fhc_ranking.copy()
    flc["_key"] = 1
    fhc["_key"] = 1
    combined = flc.merge(fhc, on="_key", suffixes=("_flc", "_fhc")).drop(columns="_key")
    combined["uses_h5_target_any"] = combined["uses_h5_target_flc"] | combined["uses_h5_target_fhc"]
    combined["combined_median_log_error"] = (
        pd.to_numeric(combined["median_flc_error_log_abs"], errors="coerce")
        + pd.to_numeric(combined["median_fhc_error_log_abs"], errors="coerce")
    )
    combined["combined_p90_log_error"] = (
        pd.to_numeric(combined["p90_flc_error_log_abs"], errors="coerce")
        + pd.to_numeric(combined["p90_fhc_error_log_abs"], errors="coerce")
    )
    columns = [
        "uses_h5_target_any",
        "variant_id",
        "variant_label",
        "fhc_rule",
        "learned_from_h5",
        "combined_median_log_error",
        "combined_p90_log_error",
        "median_flc_error_log_abs",
        "median_fhc_error_log_abs",
        "match_log_5pct_rate",
        "match_abs_5hz_rate",
        "nfft_mode",
        "snr_construction",
        "konno_b",
        "taper",
        "demean_policy",
        "fas_normalization",
        "crossing_rule",
    ]
    return combined.sort_values(
        ["uses_h5_target_any", "combined_median_log_error", "combined_p90_log_error"],
        ascending=[True, True, True],
    )[columns].reset_index(drop=True)


def best_componentwise_summary(flc_results: pd.DataFrame, fhc_results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    if not flc_results.empty:
        flc_ok = flc_results[flc_results["status"].eq("OK")].copy()
        flc_ok["flc_error_log_abs"] = pd.to_numeric(flc_ok["flc_error_log_abs"], errors="coerce")
        flc_ok = flc_ok.dropna(subset=["flc_error_log_abs"])
        if not flc_ok.empty:
            best_idx = flc_ok.groupby(["RecordID", "component"])["flc_error_log_abs"].idxmin()
            for _, row in flc_ok.loc[best_idx].iterrows():
                rows.append(
                    {
                        "RecordID": row["RecordID"],
                        "component": row["component"],
                        "best_kind": "flc",
                        "best_rule": row["variant_label"],
                        "uses_h5_target": row["uses_h5_target"],
                        "target_h5": row["f_lc_h5_hz"],
                        "selected_value": row["selected_flc_hz"],
                        "error_log_abs": row["flc_error_log_abs"],
                    }
                )
    if not fhc_results.empty:
        fhc_ok = fhc_results[fhc_results["status"].eq("OK")].copy()
        fhc_ok["fhc_error_log_abs"] = pd.to_numeric(fhc_ok["fhc_error_log_abs"], errors="coerce")
        fhc_ok = fhc_ok.dropna(subset=["fhc_error_log_abs"])
        if not fhc_ok.empty:
            best_idx = fhc_ok.groupby(["RecordID", "component"])["fhc_error_log_abs"].idxmin()
            for _, row in fhc_ok.loc[best_idx].iterrows():
                rows.append(
                    {
                        "RecordID": row["RecordID"],
                        "component": row["component"],
                        "best_kind": "fhc",
                        "best_rule": row["fhc_rule"],
                        "uses_h5_target": row["uses_h5_target"],
                        "target_h5": row["f_hc_h5_hz"],
                        "selected_value": row["selected_fhc_hz"],
                        "error_log_abs": row["fhc_error_log_abs"],
                    }
                )
    return pd.DataFrame(rows)


def build_recommended_policy_summary(
    flc_ranking: pd.DataFrame,
    fhc_ranking: pd.DataFrame,
    combined_ranking: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    if not combined_ranking.empty:
        operational = combined_ranking[~combined_ranking["uses_h5_target_any"]].copy()
        if not operational.empty:
            rows.append(_recommendation_row("best_combined_operational_median", operational.iloc[0]))
            nonlearned = operational[~operational.get("learned_from_h5", pd.Series(False, index=operational.index)).astype(bool)]
            if not nonlearned.empty:
                rows.append(_recommendation_row("best_combined_no_h5_learning", nonlearned.iloc[0]))
        oracle = combined_ranking.sort_values(["combined_median_log_error", "combined_p90_log_error"])
        if not oracle.empty:
            rows.append(_recommendation_row("best_combined_including_oracle", oracle.iloc[0]))
    if not flc_ranking.empty:
        operational_flc = flc_ranking[~flc_ranking["uses_h5_target"]].copy()
        if not operational_flc.empty:
            rows.append(_recommendation_row("best_flc_operational_median", operational_flc.iloc[0]))
            by_match = operational_flc.sort_values(
                ["match_log_5pct_rate", "median_flc_error_log_abs"],
                ascending=[False, True],
            )
            rows.append(_recommendation_row("best_flc_operational_match_rate", by_match.iloc[0]))
    if not fhc_ranking.empty:
        operational_fhc = fhc_ranking[~fhc_ranking["uses_h5_target"]].copy()
        if not operational_fhc.empty:
            rows.append(_recommendation_row("best_fhc_operational_median", operational_fhc.iloc[0]))
            nonlearned = operational_fhc[
                ~operational_fhc.get("learned_from_h5", pd.Series(False, index=operational_fhc.index)).astype(bool)
            ]
            if not nonlearned.empty:
                rows.append(_recommendation_row("best_fhc_no_h5_learning", nonlearned.iloc[0]))
    return pd.DataFrame(rows)


def _recommendation_row(label: str, row: pd.Series) -> dict[str, Any]:
    return {
        "recommendation": label,
        "uses_h5_target": row.get("uses_h5_target_any", row.get("uses_h5_target", math.nan)),
        "learned_from_h5": row.get("learned_from_h5", math.nan),
        "variant_id": row.get("variant_id", ""),
        "variant_label": row.get("variant_label", ""),
        "fhc_rule": row.get("fhc_rule", ""),
        "combined_median_log_error": row.get("combined_median_log_error", math.nan),
        "combined_p90_log_error": row.get("combined_p90_log_error", math.nan),
        "median_flc_error_log_abs": row.get("median_flc_error_log_abs", math.nan),
        "p90_flc_error_log_abs": row.get("p90_flc_error_log_abs", math.nan),
        "match_log_5pct_rate": row.get("match_log_5pct_rate", math.nan),
        "median_fhc_error_log_abs": row.get("median_fhc_error_log_abs", math.nan),
        "p90_fhc_error_log_abs": row.get("p90_fhc_error_log_abs", math.nan),
        "match_abs_5hz_rate": row.get("match_abs_5hz_rate", math.nan),
        "nfft_mode": row.get("nfft_mode", ""),
        "snr_construction": row.get("snr_construction", ""),
        "konno_b": row.get("konno_b", math.nan),
        "taper": row.get("taper", ""),
        "demean_policy": row.get("demean_policy", ""),
        "fas_normalization": row.get("fas_normalization", ""),
        "crossing_rule": row.get("crossing_rule", ""),
    }


def write_report(
    path: Path,
    flc_results: pd.DataFrame,
    flc_ranking: pd.DataFrame,
    fhc_results: pd.DataFrame,
    fhc_ranking: pd.DataFrame,
    combined_ranking: pd.DataFrame,
    componentwise_best: pd.DataFrame,
    recommended_policies: pd.DataFrame,
    args: argparse.Namespace,
    *,
    elapsed_s: float,
) -> None:
    flc_ok = flc_results[flc_results.get("status", pd.Series(dtype=str)).eq("OK")] if not flc_results.empty else pd.DataFrame()
    fhc_ok = fhc_results[fhc_results.get("status", pd.Series(dtype=str)).eq("OK")] if not fhc_results.empty else pd.DataFrame()
    best_operational = combined_ranking[~combined_ranking["uses_h5_target_any"]].head(10) if not combined_ranking.empty else pd.DataFrame()
    best_any = (
        combined_ranking.sort_values(["combined_median_log_error", "combined_p90_log_error"]).head(10)
        if not combined_ranking.empty
        else pd.DataFrame()
    )
    flc_any = (
        flc_ranking.sort_values(["median_flc_error_log_abs", "p90_flc_error_log_abs"]).head(15)
        if not flc_ranking.empty
        else pd.DataFrame()
    )
    lines = [
        "# Search of compatibility H5 for `f_lc` and `f_hc`",
        "",
        "## Alcance",
        "",
        "- Capa separate of compatibility: no modifica the core methodological 2026.",
        f"- Design of grid: `{args.design}`.",
        f"- Frequency maximum evaluated for crossings `f_lc`: `{args.max_flc_eval_hz}` Hz.",
        f"- Varibefore FLC evaluated: `{flc_results['variant_id'].nunique() if not flc_results.empty else 0}`.",
        f"- Filas FLC OK: `{len(flc_ok)}`.",
        f"- Filas FHC OK: `{len(fhc_ok)}`.",
        f"- Tiempo of run: `{elapsed_s:.1f}` s.",
        "",
        "## Mejor policy combinada operational",
        "",
        _df_to_markdown(best_operational),
        "",
        "## Summary of policys recomendadas",
        "",
        _df_to_markdown(recommended_policies),
        "",
        "## Mejor policy combinada includedo oracle",
        "",
        _df_to_markdown(best_any),
        "",
        "## Top `f_lc` operativo",
        "",
        _df_to_markdown(flc_ranking[~flc_ranking["uses_h5_target"]].head(15) if not flc_ranking.empty else pd.DataFrame()),
        "",
        "## Top `f_lc` includedo oracle",
        "",
        _df_to_markdown(flc_any),
        "",
        "## Ranking `f_hc`",
        "",
        _df_to_markdown(fhc_ranking if not fhc_ranking.empty else pd.DataFrame()),
        "",
        "## Limit upper component to component",
        "",
        _componentwise_summary_lines(componentwise_best),
        "",
        "## Interpretation",
        "",
        "- If the mejor policy usa `uses_h5_target_any=True`, es una cota upper u oracle, no una rule transferible without H5.",
        "- The mejor policy operational es the candidata reasonable for una futura capa `h5_compatibility`.",
        "- `methodological` must remain separate: its target is to reproduce Bastias 2026, not necessarily H5 metadata.",
        "",
        "## Files generated",
        "",
        "- `flc_variant_results.csv`",
        "- `flc_variant_global_ranking.csv`",
        "- `fhc_variant_results.csv`",
        "- `fhc_variant_global_ranking.csv`",
        "- `combined_policy_ranking.csv`",
        "- `recommended_policy_summary.csv`",
        "- `component_context.csv`",
        "- `componentwise_best_upper_bound.csv`",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def _load_cutoffs(path: Path) -> pd.DataFrame:
    cutoffs = pd.read_csv(path)
    for column in ["f_lc_h5_hz", "f_hc_h5_hz", "f_lc_ours_hz", "f_hc_ours_hz", "selection_rank"]:
        if column in cutoffs:
            cutoffs[column] = pd.to_numeric(cutoffs[column], errors="coerce")
    return cutoffs


def _build_selection(
    cutoffs: pd.DataFrame,
    master: pd.DataFrame,
    record_ids: list[str],
    max_records: int | None,
    max_components: int | None,
) -> pd.DataFrame:
    selection = cutoffs.copy()
    if record_ids:
        order = {record_id: idx for idx, record_id in enumerate(record_ids)}
        selection = selection[selection["RecordID"].astype(str).isin(order)].copy()
        selection["_record_order"] = selection["RecordID"].astype(str).map(order)
    else:
        selection["_record_order"] = selection.get("selection_rank", pd.Series(np.arange(len(selection)), index=selection.index))
    selection = selection[selection["RecordID"].astype(str).isin(master["RecordID"].astype(str))].copy()
    selection = selection.sort_values(["_record_order", "RecordID", "component"]).reset_index(drop=True)
    if max_records is not None:
        keep = selection["RecordID"].drop_duplicates().head(int(max_records))
        selection = selection[selection["RecordID"].isin(keep)].copy()
    if max_components is not None:
        selection = selection.head(int(max_components)).copy()
    return selection


def _component_context(
    record_row: pd.Series,
    target: pd.Series,
    metadata: dict[str, Any],
    signals: dict[str, dict[str, Any]],
    component: str,
) -> dict[str, Any]:
    record_id = str(target["RecordID"])
    h5_flc = _safe_float(target.get("f_lc_h5_hz"))
    h5_fhc = _safe_float(target.get("f_hc_h5_hz"))
    dt_h5 = _safe_float(record_row.get("dt_h5"))
    key = f"raw_{component}_acc"
    context_row = {
        "RecordID": record_id,
        "component": component,
        "StationID": target.get("StationID"),
        "EventDate": target.get("EventDate"),
        "Mw": target.get("Mw"),
        "TectonicType": target.get("TectonicType"),
        "dt_h5": dt_h5,
        "fs_hz": 1.0 / dt_h5 if dt_h5 > 0 else math.nan,
        "f_lc_h5_hz": h5_flc,
        "f_hc_h5_hz": h5_fhc,
        "status": "OK",
    }
    if key not in signals:
        context_row["status"] = "FAILED_MISSING_RAW_SIGNAL"
        return {"status": context_row["status"], "context_row": context_row}
    signal = signals[key]
    time = _time_seconds(np.asarray(signal["time"], dtype=float), dt_h5)
    acc = np.asarray(signal["values"], dtype=float)
    if time.shape != acc.shape or time.size < 2:
        context_row["status"] = "FAILED_INVALID_RAW_SIGNAL"
        return {"status": context_row["status"], "context_row": context_row}
    context_row["n_samples"] = int(time.size)
    context_row["raw_time_min"] = float(np.nanmin(time))
    context_row["raw_time_max"] = float(np.nanmax(time))
    return {
        "status": "OK",
        "context_row": context_row,
        "RecordID": record_id,
        "component": component,
        "time": time,
        "acc": acc,
        "metadata": metadata,
        "f_lc_h5_hz": h5_flc,
        "f_hc_h5_hz": h5_fhc,
    }


def _curve_for_variant(
    context: dict[str, Any],
    variant: FLCSearchVariant,
    max_eval_hz: float,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    key = (
        variant.nfft_mode,
        variant.snr_construction,
        variant.konno_b,
        variant.taper,
        variant.demean_policy,
        variant.fas_normalization,
        variant.endpoint_policy,
        max_eval_hz,
    )
    if key in cache:
        return cache[key]
    time = np.asarray(context["time"], dtype=float)
    acc = np.asarray(context["acc"], dtype=float)
    if variant.demean_policy == "full_record_mean":
        acc = acc - float(np.nanmean(acc))
    elif variant.demean_policy != "none":
        raise ValueError(f"Unsupported demean policy: {variant.demean_policy}")
    windows = get_windows_from_h5_metadata(context["metadata"])
    time_noise, acc_noise = _slice_by_policy(time, acc, windows["noise"].start, windows["noise"].end, variant.endpoint_policy)
    time_s, acc_s = _slice_by_policy(time, acc, windows["s_wave"].start, windows["s_wave"].end, variant.endpoint_policy)
    if time_noise.size < 2 or time_s.size < 2:
        raise ValueError("Noise or S window has fewer than two samples.")
    freq_noise, fas_noise, _ = _compute_fas(time_noise, acc_noise, variant)
    freq_s, fas_s, nfft_s = _compute_fas(time_s, acc_s, variant)
    noise_interp = np.interp(freq_s, freq_noise, fas_noise, left=np.nan, right=np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw_snr = fas_s / noise_interp
    raw_snr[~np.isfinite(raw_snr)] = np.nan
    max_target = max(float(max_eval_hz), 2.0 * _safe_float(context.get("f_lc_h5_hz")))
    mask = (freq_s > 0) & (freq_s <= max_target)
    freq_eval = freq_s[mask]
    raw_eval = raw_snr[mask]
    fas_s_eval = fas_s[mask]
    noise_eval = noise_interp[mask]
    if freq_eval.size == 0:
        raise ValueError("No frequency samples in f_lc evaluation range.")
    if variant.snr_construction == "smooth_ratio":
        snr = _konno_ohmachi_smooth_vectorized(freq_eval, raw_eval, variant.konno_b)
    elif variant.snr_construction == "ratio_of_smoothed_fas":
        fas_s_smooth = _konno_ohmachi_smooth_vectorized(freq_eval, fas_s_eval, variant.konno_b)
        noise_smooth = _konno_ohmachi_smooth_vectorized(freq_eval, noise_eval, variant.konno_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = fas_s_smooth / noise_smooth
        snr[~np.isfinite(snr)] = np.nan
    else:
        raise ValueError(f"Unsupported SNR construction: {variant.snr_construction}")
    curve = {
        "freq": freq_eval,
        "snr": snr,
        "nfft": nfft_s,
        "df_hz": float(np.nanmedian(np.diff(freq_s))) if freq_s.size > 1 else math.nan,
    }
    cache[key] = curve
    return curve


def _select_flc(freq: np.ndarray, snr: np.ndarray, h5_target: float, crossing_rule: str) -> dict[str, Any]:
    freq_arr = np.asarray(freq, dtype=float)
    snr_arr = np.asarray(snr, dtype=float)
    threshold = 3.0
    flc_min = 0.02
    if crossing_rule == "methodological_2026_strict":
        mask = np.isfinite(freq_arr) & np.isfinite(snr_arr) & (snr_arr > threshold)
        indices = np.where(mask)[0]
        if indices.size == 0:
            return _selection("FAILED_NO_SNR_CROSSING", math.nan, "No strict crossing.")
        return _selection("OK", float(max(freq_arr[indices[0]], flc_min)), "")
    if crossing_rule == "legacy_first_ge_prefilter":
        indices = _crossing_start_indices(freq_arr, snr_arr, threshold, strict=False, flc_min=flc_min)
        if indices.size == 0:
            return _selection("FAILED_NO_SNR_CROSSING", math.nan, "No legacy crossing.")
        return _selection("OK", float(freq_arr[indices[0]]), "")
    if crossing_rule == "legacy_first_gt_prefilter":
        indices = _crossing_start_indices(freq_arr, snr_arr, threshold, strict=True, flc_min=flc_min)
        if indices.size == 0:
            return _selection("FAILED_NO_SNR_CROSSING", math.nan, "No legacy strict crossing.")
        return _selection("OK", float(freq_arr[indices[0]]), "")
    if crossing_rule in {"legacy_persistent_ge_prefilter", "legacy_last_persistent_ge_prefilter"}:
        indices = _persistent_crossing_indices(freq_arr, snr_arr, threshold, flc_min=flc_min)
        if indices.size == 0:
            return _selection("FAILED_NO_PERSISTENT_CROSSING", math.nan, "No persistent crossing.")
        selected = indices[-1] if crossing_rule == "legacy_last_persistent_ge_prefilter" else indices[0]
        return _selection("OK", float(freq_arr[selected]), "")
    if crossing_rule == "oracle_closest_ge_crossing_to_h5":
        indices = _crossing_start_indices(freq_arr, snr_arr, threshold, strict=False, flc_min=flc_min)
        if indices.size == 0 or not np.isfinite(h5_target):
            return _selection("FAILED_NO_ORACLE_TARGET_OR_CROSSING", math.nan, "No crossing or H5 target.")
        selected = indices[int(np.nanargmin(np.abs(freq_arr[indices] - h5_target)))]
        return _selection("OK", float(freq_arr[selected]), "Uses H5 target; oracle only.")
    return _selection("FAILED_UNKNOWN_RULE", math.nan, f"Unknown crossing rule: {crossing_rule}")


def _crossing_start_indices(
    freq: np.ndarray,
    snr: np.ndarray,
    threshold: float,
    *,
    strict: bool,
    flc_min: float,
) -> np.ndarray:
    valid = np.isfinite(freq) & np.isfinite(snr) & (freq >= float(flc_min))
    above = valid & ((snr > threshold) if strict else (snr >= threshold))
    previous = np.r_[False, above[:-1]]
    return np.where(above & ~previous)[0]


def _persistent_crossing_indices(freq: np.ndarray, snr: np.ndarray, threshold: float, *, flc_min: float) -> np.ndarray:
    indices = _crossing_start_indices(freq, snr, threshold, strict=False, flc_min=flc_min)
    keep = []
    above = np.isfinite(freq) & np.isfinite(snr) & (freq >= float(flc_min)) & (snr >= float(threshold))
    for idx in indices:
        end = idx
        while end + 1 < above.size and above[end + 1]:
            end += 1
        n_consecutive = end - idx + 1
        bandwidth = float(freq[end] - freq[idx]) if end > idx else 0.0
        if n_consecutive >= 3 or bandwidth >= 0.02:
            keep.append(idx)
    return np.asarray(keep, dtype=int)


def _selection(status: str, selected_flc: float, notes: str) -> dict[str, Any]:
    return {"status": status, "selected_flc": selected_flc, "notes": notes}


def _compute_fas(time: np.ndarray, signal: np.ndarray, variant: FLCSearchVariant) -> tuple[np.ndarray, np.ndarray, int]:
    dt = float(np.nanmedian(np.diff(time)))
    values = _apply_taper(np.asarray(signal, dtype=float), variant.taper)
    nfft = _nfft_for(values.size, variant.nfft_mode)
    freq = np.fft.rfftfreq(nfft, d=dt)
    fas = np.abs(np.fft.rfft(values, n=nfft))
    fas = _normalize_fas(fas, values.size, variant.fas_normalization)
    return freq, fas, nfft


def _konno_ohmachi_smooth_vectorized(freq: np.ndarray, values: np.ndarray, b: float) -> np.ndarray:
    freq_arr = np.asarray(freq, dtype=float)
    values_arr = np.asarray(values, dtype=float)
    out = np.full_like(values_arr, np.nan, dtype=float)
    source_mask = (freq_arr > 0) & np.isfinite(freq_arr) & np.isfinite(values_arr)
    target_mask = (freq_arr > 0) & np.isfinite(freq_arr)
    if not source_mask.any() or not target_mask.any():
        return out
    source_freq = freq_arr[source_mask]
    source_values = values_arr[source_mask]
    target_freq = freq_arr[target_mask]
    ratio = source_freq[None, :] / target_freq[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = float(b) * np.log10(ratio)
        weights = np.ones_like(x)
        nonzero = np.abs(x) > 1.0e-12
        weights[nonzero] = (np.sin(x[nonzero]) / x[nonzero]) ** 4
    weights[~np.isfinite(weights)] = 0.0
    totals = weights.sum(axis=1)
    valid = totals > 0
    smoothed = np.full(target_freq.shape, np.nan, dtype=float)
    smoothed[valid] = (weights[valid] @ source_values) / totals[valid]
    out[target_mask] = smoothed
    return out


def _slice_by_policy(
    time: np.ndarray,
    signal: np.ndarray,
    start: float,
    end: float,
    endpoint_policy: str,
) -> tuple[np.ndarray, np.ndarray]:
    if endpoint_policy == "matlab_inclusive":
        mask = (time >= float(start)) & (time <= float(end))
    elif endpoint_policy == "python_exclusive":
        mask = (time >= float(start)) & (time < float(end))
    else:
        raise ValueError(f"Unsupported endpoint policy: {endpoint_policy}")
    return time[mask], signal[mask]


def _apply_taper(signal: np.ndarray, taper: str) -> np.ndarray:
    if taper == "none":
        return signal.copy()
    if taper == "cosine_5_percent":
        n_taper = int(round(signal.size * 0.05))
        window = np.ones(signal.size, dtype=float)
        if n_taper > 0:
            ramp = np.sin(np.linspace(0.0, np.pi / 2.0, n_taper)) ** 2
            window[:n_taper] = ramp
            window[-n_taper:] = ramp[::-1]
        return signal * window
    raise ValueError(f"Unsupported taper: {taper}")


def _nfft_for(n_samples: int, nfft_mode: str) -> int:
    if nfft_mode == "window_length":
        return int(n_samples)
    if nfft_mode == "next_power_of_two":
        return int(2 ** math.ceil(math.log2(max(n_samples, 1))))
    if nfft_mode == "double_length":
        return int(2 * n_samples)
    raise ValueError(f"Unsupported nfft mode: {nfft_mode}")


def _normalize_fas(fas: np.ndarray, n_samples: int, normalization: str) -> np.ndarray:
    if normalization == "raw_fft_amplitude":
        return fas
    if normalization == "amplitude_divided_by_n":
        return fas / float(n_samples)
    if normalization == "one_sided_amplitude":
        out = 2.0 * fas / float(n_samples)
        if out.size:
            out[0] = fas[0] / float(n_samples)
            if n_samples % 2 == 0:
                out[-1] = fas[-1] / float(n_samples)
        return out
    raise ValueError(f"Unsupported FAS normalization: {normalization}")


def _metadata_with_master_values(metadata: dict[str, Any], record_row: pd.Series) -> dict[str, Any]:
    out = dict(metadata)
    mapping = {
        "NoiseStart_h5": "NoiseStart",
        "tP_rec_h5": "tP_rec",
        "tS_rec_h5": "tS_rec",
        "S_end_h5": "S_end",
        "CodaStart_h5": "CodaStart",
        "CodaEnd_h5": "CodaEnd",
        "dt_h5": "dt",
    }
    for source, target in mapping.items():
        if source in record_row and _is_missing(out.get(target)):
            out[target] = _safe_float(record_row.get(source))
    for component in COMPONENTS:
        for prefix in ["f_lc", "f_hc"]:
            key = f"{prefix}_{component}"
            master_key = f"{key}_h5"
            if master_key in record_row and _is_missing(out.get(key)):
                out[key] = _safe_float(record_row.get(master_key))
    return out


def _append_missing_record(
    group: pd.DataFrame,
    flc_rows: list[dict[str, Any]],
    component_context_rows: list[dict[str, Any]],
    status: str,
) -> None:
    dummy_variants = build_flc_variants("focused", include_oracle=True)
    for _, target in group.iterrows():
        context_row = {
            "RecordID": target.get("RecordID"),
            "component": target.get("component"),
            "f_lc_h5_hz": target.get("f_lc_h5_hz"),
            "f_hc_h5_hz": target.get("f_hc_h5_hz"),
            "status": status,
        }
        component_context_rows.append(context_row)
        flc_rows.extend(_failed_variant_rows(target, dummy_variants, status))


def _failed_variant_rows(target: pd.Series, variants: Iterable[FLCSearchVariant], status: str) -> list[dict[str, Any]]:
    rows = []
    for variant in variants:
        rows.append(
            {
                "RecordID": target.get("RecordID"),
                "component": target.get("component"),
                "variant_id": variant.variant_id,
                "variant_label": variant.variant_label,
                "uses_h5_target": variant.uses_h5_target,
                "selected_flc_hz": math.nan,
                "f_lc_h5_hz": _safe_float(target.get("f_lc_h5_hz")),
                "flc_abs_diff_hz": math.nan,
                "flc_error_log_abs": math.nan,
                "flc_match_abs_0p005_hz": False,
                "flc_match_log_5pct": False,
                "status": status,
                "notes": status,
                "nfft_mode": variant.nfft_mode,
                "endpoint_policy": variant.endpoint_policy,
                "snr_construction": variant.snr_construction,
                "konno_b": variant.konno_b,
                "taper": variant.taper,
                "demean_policy": variant.demean_policy,
                "fas_normalization": variant.fas_normalization,
                "crossing_rule": variant.crossing_rule,
            }
        )
    return rows


def _learned_fhc_by_group(table: pd.DataFrame, group_columns: list[str]) -> dict[tuple[Any, ...], float]:
    out: dict[tuple[Any, ...], float] = {}
    local = table.copy()
    local["fs_hz"] = local["fs_hz"].round(6)
    for key, group in local.groupby(group_columns, dropna=False):
        key_tuple = key if isinstance(key, tuple) else (key,)
        out[key_tuple] = _mode_numeric(group["f_hc_h5_hz"])
    return out


def _mode_numeric(values: pd.Series) -> float:
    finite = pd.to_numeric(values, errors="coerce").dropna()
    if finite.empty:
        return math.nan
    counts = finite.round(6).value_counts()
    return float(counts.index[0])


def _round_to_step(value: float, step: float) -> float:
    return float(round(float(value) / float(step)) * float(step)) if np.isfinite(value) else math.nan


def _floor_to_step(value: float, step: float) -> float:
    return float(math.floor(float(value) / float(step)) * float(step)) if np.isfinite(value) else math.nan


def _time_seconds(time_values: np.ndarray, dt_h5: float) -> np.ndarray:
    if time_values.size < 2:
        return time_values
    median_dt = float(np.nanmedian(np.diff(time_values)))
    if np.isfinite(dt_h5) and dt_h5 > 0 and np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time_values * dt_h5
    return time_values


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _is_missing(value: Any) -> bool:
    number = _safe_float(value)
    return not np.isfinite(number)


def _df_to_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin data._"
    return df.to_markdown(index=False)


def _componentwise_summary_lines(df: pd.DataFrame) -> str:
    if df.empty:
        return "_Sin data._"
    rows = []
    for kind, group in df.groupby("best_kind"):
        operational = group[~group["uses_h5_target"].astype(bool)]
        all_errors = pd.to_numeric(group["error_log_abs"], errors="coerce").dropna()
        op_errors = pd.to_numeric(operational["error_log_abs"], errors="coerce").dropna()
        rows.append(
            f"- `{kind}`: mejor component to component median total `{all_errors.median():.4g}`; "
            f"median operational `{op_errors.median():.4g}`."
        )
    return "\n".join(rows)


if __name__ == "__main__":
    main()
