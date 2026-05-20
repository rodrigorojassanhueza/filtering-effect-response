"""Integrated processing audit helpers for Hito 2.4."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.filters import butterworth_bandpass_gain
from efecto_filtrado.processing.windows import get_windows_from_h5_metadata
from efecto_filtrado.replication.compare_processed_signals import compare_time_series
from efecto_filtrado.replication.flc_impact_metrics import compute_usable_period_from_flc, process_signal_with_flc


COMPONENTS = ["N", "E", "Z"]


def compute_fas_audit_variants(record: dict[str, Any], component: str, config: dict[str, Any]) -> pd.DataFrame:
    """Compute bounded FAS variants for noise and S windows."""
    processing = config.get("processing", config)
    fas_cfg = processing.get("integrated_processing_audit", {}).get("fas", {})
    nfft_modes = fas_cfg.get("nfft_modes", ["window_length", "next_power_of_two"])
    normalizations = fas_cfg.get("normalization_modes", ["raw_fft_amplitude"])
    tapers = fas_cfg.get("taper_options", ["none"])
    endpoint_policies = processing.get("integrated_processing_audit", {}).get("windows", {}).get(
        "check_window_endpoint_policies", ["python_exclusive", "matlab_inclusive"]
    )
    time = np.asarray(record.get("time", []), dtype=float)
    acc = np.asarray(record.get("acc", []), dtype=float)
    if time.size < 2 or acc.size != time.size:
        return pd.DataFrame([{"RecordID": record.get("RecordID"), "component": component, "status": "FAILED_INVALID_SIGNAL"}])
    try:
        windows = get_windows_from_h5_metadata(record["metadata"])
    except Exception as exc:  # noqa: BLE001 - invalid windows are an audit result.
        return pd.DataFrame(
            [
                {
                    "RecordID": record.get("RecordID"),
                    "component": component,
                    "status": f"FAILED_INVALID_WINDOWS: {exc}",
                }
            ]
        )
    rows: list[dict[str, Any]] = []
    for window_name, marker in [("noise", windows["noise"]), ("s_wave", windows["s_wave"])]:
        for endpoint_policy in endpoint_policies:
            t_win, y_win = _slice_window(time, acc, marker.start, marker.end, endpoint_policy)
            for nfft_mode in nfft_modes:
                for normalization in normalizations:
                    for taper in tapers:
                        try:
                            freq, fas, nfft = _fas_variant(t_win, y_win, nfft_mode, normalization, taper)
                            status = "OK"
                            peak_frequency = float(freq[int(np.nanargmax(fas))]) if fas.size else math.nan
                            fas_peak = float(np.nanmax(fas)) if fas.size else math.nan
                        except Exception as exc:  # noqa: BLE001
                            nfft = math.nan
                            peak_frequency = math.nan
                            fas_peak = math.nan
                            status = f"FAILED_{exc}"
                        rows.append(
                            {
                                "RecordID": record.get("RecordID"),
                                "component": component,
                                "window": window_name,
                                "endpoint_policy": endpoint_policy,
                                "nfft_mode": nfft_mode,
                                "normalization": normalization,
                                "taper": taper,
                                "n_samples": int(t_win.size),
                                "nfft": nfft,
                                "df": 1.0 / (nfft * _median_dt(t_win)) if np.isfinite(nfft) and t_win.size > 1 else math.nan,
                                "peak_frequency_hz": peak_frequency,
                                "fas_peak": fas_peak,
                                "status": status,
                            }
                        )
    return pd.DataFrame(rows)


def select_records_for_integrated_audit(
    classification_df: pd.DataFrame,
    multi_summary_df: pd.DataFrame,
    pilot_df: pd.DataFrame,
    config: dict[str, Any],
    *,
    n_records: int = 5,
    record_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Select representative records for the integrated processing audit."""
    source = _merge_record_sources(multi_summary_df, pilot_df)
    if record_ids:
        return _records_by_id(source, record_ids, "requested")
    selected: list[dict[str, Any]] = []
    usable = _classification_with_signed_delta(classification_df)
    if (usable.empty or pd.to_numeric(usable.get("signed_log_delta"), errors="coerce").dropna().empty) and not multi_summary_df.empty:
        usable = _component_delta_rows_from_multi_summary(multi_summary_df, classification_df)
    _add_case(selected, usable[usable["signed_log_delta"] < 0].sort_values("signed_log_delta").head(1), "largest_recomputed_below_h5")
    _add_case(
        selected,
        usable[usable["signed_log_delta"] > 0].sort_values("signed_log_delta", ascending=False).head(1),
        "largest_recomputed_above_h5",
    )
    _add_case(
        selected,
        usable[usable["classification"] == "NEAR_MATCH_SMALL_DIFFERENCE"].sort_values("best_error_log_abs").head(1),
        "near_match",
    )
    common = _common_flc_case(multi_summary_df, usable)
    if common is not None:
        selected.append(common)
    _add_case(selected, usable[usable["classification"] == "INVALID_WINDOWS_OR_PARTIAL"].head(1), "invalid_or_partial_window")
    cfg = config.get("processing", config).get("integrated_processing_audit", {}).get("record_selection", {})
    reps = cfg.get("representative_cases", {})
    for record_id in ["chRID000098", "chRID000250"]:
        key = f"include_{record_id}_if_available"
        if reps.get(key, True):
            rows = source[source["RecordID"].astype(str) == record_id]
            if not rows.empty:
                selected.append({"RecordID": record_id, "case_reason": "forced_reference_case"})
    if not selected:
        return source.head(int(n_records)).assign(case_reason="fallback_from_pilot")
    selected_df = _merge_reasons(pd.DataFrame(selected))
    selected_df = selected_df.merge(source, how="left", on="RecordID", suffixes=("", "_source"))
    selected_df["case_reason"] = selected_df["case_reason"].fillna("selected")
    keep = selected_df.drop_duplicates("RecordID", keep="first")
    # Keep forced chRID000098/chRID000250 even if this slightly exceeds n_records.
    forced = keep[keep["case_reason"].astype(str).str.contains("forced_reference_case", na=False)]
    regular = keep[~keep["RecordID"].isin(forced["RecordID"])].head(int(n_records))
    return pd.concat([regular, forced], ignore_index=True).drop_duplicates("RecordID", keep="first")


def compute_processing_impact_metrics(
    *,
    record_id: str,
    component: str,
    time: np.ndarray,
    acc_raw: np.ndarray,
    h5_processed_signals: dict[str, dict[str, Any]],
    flc_h5: float,
    flc_recomputed: float,
    fhc: float,
    config: dict[str, Any],
    best_variant_flc: float = math.nan,
    matlab_flc: float = math.nan,
) -> pd.DataFrame:
    """Compare H5 processed signals against diagnostic reprocessing modes."""
    modes = {
        "reprocess_with_h5_flc": flc_h5,
        "reprocess_with_recomputed_flc": flc_recomputed,
        "reprocess_with_best_snr_variant": best_variant_flc,
        "reprocess_with_matlab_compatibility": matlab_flc,
    }
    rows: list[dict[str, Any]] = []
    for mode, flc in modes.items():
        if not (_finite(flc) and _finite(fhc)):
            rows.extend(_empty_mode_rows(record_id, component, mode, "SKIPPED_MISSING_FILTER"))
            continue
        try:
            processed = process_signal_with_flc(time, acc_raw, flc=flc, fhc=fhc, config=config)
        except Exception as exc:  # noqa: BLE001 - keep audit non-fatal.
            rows.extend(_empty_mode_rows(record_id, component, mode, f"FAILED_{exc}"))
            continue
        for signal_type, key_suffix in [("acc", "acc"), ("vel", "vel"), ("dis", "dis")]:
            key = f"processed_{component}_{key_suffix}"
            ref = h5_processed_signals.get(key, {})
            comparison = compare_time_series(
                processed["time"],
                processed[signal_type],
                np.asarray(ref.get("time", []), dtype=float),
                np.asarray(ref.get("values", []), dtype=float),
            )
            rows.append(
                {
                    "RecordID": record_id,
                    "component": component,
                    "processing_mode": mode,
                    "signal_type": signal_type,
                    "flc_used": flc,
                    "Tusable": compute_usable_period_from_flc(flc, _usable_factor(config)),
                    "PGA": _abs_peak(processed["acc"]),
                    "PGV": _abs_peak(processed["vel"]),
                    "PGD": _abs_peak(processed["dis"]),
                    "final_displacement": _last(processed["dis"]),
                    "residual_low_frequency_energy": _residual_low_frequency_energy(
                        processed[signal_type],
                        np.asarray(ref.get("values", []), dtype=float),
                        _median_dt(processed["time"]),
                        max(flc_h5, flc_recomputed) if _finite(flc_h5) and _finite(flc_recomputed) else 1.0,
                    ),
                    **comparison,
                }
            )
    rows.extend(_h5_peak_rows(record_id, component, h5_processed_signals, flc_h5, config))
    return pd.DataFrame(rows)


def audit_time_alignment_and_units(
    record_id: str,
    component: str,
    raw_signal: dict[str, Any],
    h5_processed_signal: dict[str, Any],
    reprocessed_signal: dict[str, Any],
) -> pd.DataFrame:
    """Audit sample counts, time alignment, lags and possible scale factors."""
    raw_t = np.asarray(raw_signal.get("time", []), dtype=float)
    raw_y = np.asarray(raw_signal.get("values", []), dtype=float)
    h5_t = np.asarray(h5_processed_signal.get("time", []), dtype=float)
    h5_y = np.asarray(h5_processed_signal.get("values", []), dtype=float)
    rep_t = np.asarray(reprocessed_signal.get("time", []), dtype=float)
    rep_y = np.asarray(reprocessed_signal.get("values", []), dtype=float)
    return pd.DataFrame(
        [
            {
                "RecordID": record_id,
                "component": component,
                "n_raw": int(raw_t.size),
                "n_h5_processed": int(h5_t.size),
                "n_reprocessed": int(rep_t.size),
                "dt_raw": _median_dt(raw_t),
                "dt_h5_processed": _median_dt(h5_t),
                "dt_reprocessed": _median_dt(rep_t),
                "t_start_raw": _first(raw_t),
                "t_start_h5_processed": _first(h5_t),
                "t_start_reprocessed": _first(rep_t),
                "t_end_raw": _last(raw_t),
                "t_end_h5_processed": _last(h5_t),
                "t_end_reprocessed": _last(rep_t),
                "possible_one_sample_shift": _possible_one_sample_shift(h5_y, rep_y),
                "best_lag_samples_by_cross_correlation": _best_lag(h5_y, rep_y),
                "scale_factor_raw_to_h5_processed": _scale_factor(raw_y, h5_y),
                "scale_factor_reprocessed_to_h5_processed": _scale_factor(rep_y, h5_y),
            }
        ]
    )


def audit_trigger_and_taper(
    record_id: str,
    component: str,
    time: np.ndarray,
    acc: np.ndarray,
    config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Compute a simple late-trigger indicator from cumulative absolute acceleration."""
    time_arr = np.asarray(time, dtype=float)
    acc_arr = np.asarray(acc, dtype=float)
    if time_arr.size < 2 or acc_arr.size != time_arr.size:
        return pd.DataFrame([{"RecordID": record_id, "component": component, "trigger_status": "NOT_AVAILABLE"}])
    cav = _cumulative_abs(time_arr, acc_arr)
    total = cav[-1]
    if total <= 0:
        return pd.DataFrame([{"RecordID": record_id, "component": component, "trigger_status": "NOT_AVAILABLE"}])
    t05 = float(np.interp(0.05 * total, cav, time_arr))
    t95 = float(np.interp(0.95 * total, cav, time_arr))
    d00_05 = t05 - time_arr[0]
    d05_95 = t95 - t05
    ratio = d00_05 / d05_95 if d05_95 > 0 else math.nan
    return pd.DataFrame(
        [
            {
                "RecordID": record_id,
                "component": component,
                "D00_05": d00_05,
                "D05_95": d05_95,
                "D00_05_to_D05_95_ratio": ratio,
                "late_triggered_boolean": bool(np.isfinite(ratio) and ratio < 0.05),
                "trigger_status": "OK",
            }
        ]
    )


def classify_processing_discrepancy(component_audit_results: dict[str, Any]) -> dict[str, Any]:
    """Classify likely discrepancy source from audit evidence."""
    status = str(component_audit_results.get("status", "OK"))
    if "FAILED" in status or "INVALID" in status:
        return _classification("INVALID_WINDOWS", "Component failed or windows are invalid.")
    window_quality = str(component_audit_results.get("window_quality_class", ""))
    if window_quality.startswith("NOISE_WINDOW"):
        return _classification("MAINLY_WINDOW_NOISE_QUALITY", f"Window quality class is {window_quality}.")
    if window_quality.startswith("S_WINDOW"):
        return _classification("MAINLY_WINDOW_S_DEFINITION", f"Window quality class is {window_quality}.")
    best_snr = str(component_audit_results.get("best_snr_method", ""))
    if "ratio_of_smoothed" in best_snr or "smooth_ratio" in best_snr:
        improvement = _safe_float(component_audit_results.get("best_snr_improvement"))
        if np.isfinite(improvement) and improvement > 0.5:
            return _classification("MAINLY_SNR_SMOOTHING", f"SNR variant improves log error by {improvement:.2f}.")
    transfer_match = bool(component_audit_results.get("empirical_transfer_matches_h5", False))
    if not transfer_match and _safe_float(component_audit_results.get("transfer_rmse_h5")) > 0.25:
        return _classification("MAINLY_FILTER_IMPLEMENTATION", "Empirical raw-to-H5 transfer is far from H5 Butterworth gain.")
    baseline_rmse = _safe_float(component_audit_results.get("baseline_h5_rmse"))
    if np.isfinite(baseline_rmse) and baseline_rmse > _safe_float(component_audit_results.get("baseline_fit_rmse", 0.0)) * 5:
        return _classification("MAINLY_BASELINE_CORRECTION", "Corrected displacement remains far from H5 displacement.")
    lag = abs(_safe_float(component_audit_results.get("best_lag_samples_by_cross_correlation")))
    if np.isfinite(lag) and lag >= 1:
        return _classification("MAINLY_TIME_ALIGNMENT", f"Best lag is {lag:.0f} samples.")
    scale = _safe_float(component_audit_results.get("scale_factor_reprocessed_to_h5_processed"))
    if np.isfinite(scale) and (scale < 0.5 or scale > 2.0):
        return _classification("MAINLY_UNITS_OR_SCALE", f"Estimated scale factor is {scale:.3g}.")
    if _safe_float(component_audit_results.get("flc_error_log_abs")) <= 0.05:
        return _classification("MATCHES_OFFICIAL_PROCESSING", "Low-cut frequency is near H5 value.")
    return _classification(
        "LIKELY_OPERATIONAL_OR_MANUAL_CRITERION",
        "No tested diagnostic dominates; an operational/manual criterion or undocumented step remains plausible.",
    )


def aggregate_component_classifications(classification_df: pd.DataFrame) -> pd.DataFrame:
    """Count component classifications for the aggregate report."""
    if classification_df.empty:
        return pd.DataFrame(columns=["classification", "count", "percent"])
    counts = classification_df["classification"].value_counts(dropna=False).reset_index()
    counts.columns = ["classification", "count"]
    counts["percent"] = 100.0 * counts["count"] / counts["count"].sum()
    return counts


def _classification(label: str, evidence: str) -> dict[str, str]:
    return {"classification": label, "evidence_summary": evidence}


def _merge_record_sources(multi_summary: pd.DataFrame, pilot: pd.DataFrame) -> pd.DataFrame:
    frames = [df.copy() for df in [multi_summary, pilot] if not df.empty and "RecordID" in df]
    if not frames:
        return pd.DataFrame(columns=["RecordID"])
    return pd.concat(frames, ignore_index=True).drop_duplicates("RecordID", keep="first")


def _classification_with_signed_delta(classification: pd.DataFrame) -> pd.DataFrame:
    if classification.empty:
        return classification.copy()
    out = classification.copy()
    if "signed_log_delta" not in out:
        out["signed_log_delta"] = np.nan
        if {"flc_h5", "flc_recomputed"}.issubset(out.columns):
            h5 = pd.to_numeric(out["flc_h5"], errors="coerce")
            rec = pd.to_numeric(out["flc_recomputed"], errors="coerce")
            out["signed_log_delta"] = np.log(rec / h5)
    return out


def _component_delta_rows_from_multi_summary(multi_summary: pd.DataFrame, classification: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, record in multi_summary.iterrows():
        for component in COMPONENTS:
            rows.append(
                {
                    "RecordID": record.get("RecordID"),
                    "component": component,
                    "classification": _classification_lookup(classification, record.get("RecordID"), component),
                    "signed_log_delta": _safe_float(record.get(f"delta_ln_recomputed_vs_h5_{component}")),
                    "flc_h5": _safe_float(record.get(f"f_lc_{component}_h5")),
                    "flc_recomputed": _safe_float(record.get(f"f_lc_{component}_recomputed")),
                    "best_error_log_abs": math.nan,
                }
            )
    return pd.DataFrame(rows)


def _classification_lookup(classification: pd.DataFrame, record_id: Any, component: str) -> str:
    if classification.empty:
        return ""
    rows = classification[
        (classification["RecordID"].astype(str) == str(record_id))
        & (classification["component"].astype(str) == component)
    ]
    return "" if rows.empty else str(rows.iloc[0].get("classification", ""))


def _add_case(selected: list[dict[str, Any]], rows: pd.DataFrame, reason: str) -> None:
    if rows is None or rows.empty:
        return
    row = rows.iloc[0].to_dict()
    selected.append(
        {
            "RecordID": row.get("RecordID"),
            "case_reason": reason,
            "representative_component": row.get("component", ""),
            "classification_source": row.get("classification", ""),
            "signed_log_delta": row.get("signed_log_delta", math.nan),
        }
    )


def _common_flc_case(multi_summary: pd.DataFrame, usable: pd.DataFrame) -> dict[str, Any] | None:
    if multi_summary.empty:
        return None
    common_col = "h5_uses_common_flc_boolean"
    candidates = multi_summary[multi_summary.get(common_col, False).map(_as_bool)] if common_col in multi_summary else pd.DataFrame()
    if candidates.empty:
        return None
    record_id = str(candidates.iloc[0]["RecordID"])
    rows = usable[usable["RecordID"].astype(str) == record_id]
    component = rows.iloc[0].get("component", "") if not rows.empty else ""
    return {"RecordID": record_id, "case_reason": "common_flc_nez", "representative_component": component}


def _merge_reasons(selected: pd.DataFrame) -> pd.DataFrame:
    if selected.empty:
        return selected
    rows = []
    for record_id, group in selected.groupby("RecordID", sort=False):
        row = group.iloc[0].to_dict()
        row["case_reason"] = "; ".join(dict.fromkeys(group["case_reason"].astype(str)))
        row["representative_component"] = "; ".join(dict.fromkeys(group.get("representative_component", "").astype(str)))
        rows.append(row)
    return pd.DataFrame(rows)


def _records_by_id(source: pd.DataFrame, record_ids: list[str], reason: str) -> pd.DataFrame:
    rows = []
    for record_id in record_ids:
        match = source[source["RecordID"].astype(str) == str(record_id)] if "RecordID" in source else pd.DataFrame()
        if match.empty:
            rows.append({"RecordID": str(record_id), "case_reason": reason})
        else:
            item = match.iloc[0].to_dict()
            item["case_reason"] = reason
            rows.append(item)
    return pd.DataFrame(rows)


def _empty_mode_rows(record_id: str, component: str, mode: str, status: str) -> list[dict[str, Any]]:
    return [
        {"RecordID": record_id, "component": component, "processing_mode": mode, "signal_type": signal, "status": status}
        for signal in ["acc", "vel", "dis"]
    ]


def _h5_peak_rows(
    record_id: str,
    component: str,
    h5_processed_signals: dict[str, dict[str, Any]],
    flc_h5: float,
    config: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for signal_type in ["acc", "vel", "dis"]:
        key = f"processed_{component}_{signal_type}"
        values = np.asarray(h5_processed_signals.get(key, {}).get("values", []), dtype=float)
        rows.append(
            {
                "RecordID": record_id,
                "component": component,
                "processing_mode": "h5_processed",
                "signal_type": signal_type,
                "flc_used": flc_h5,
                "Tusable": compute_usable_period_from_flc(flc_h5, _usable_factor(config)),
                "PGA": _abs_peak(values) if signal_type == "acc" else math.nan,
                "PGV": _abs_peak(values) if signal_type == "vel" else math.nan,
                "PGD": _abs_peak(values) if signal_type == "dis" else math.nan,
                "final_displacement": _last(values) if signal_type == "dis" else math.nan,
                "status": "REFERENCE",
            }
        )
    return rows


def _slice_window(
    time: np.ndarray,
    signal: np.ndarray,
    start: float,
    end: float,
    endpoint_policy: str,
) -> tuple[np.ndarray, np.ndarray]:
    if endpoint_policy == "matlab_inclusive":
        mask = (time >= start) & (time <= end)
    else:
        mask = (time >= start) & (time < end)
    return time[mask], signal[mask]


def _fas_variant(
    time: np.ndarray,
    signal: np.ndarray,
    nfft_mode: str,
    normalization: str,
    taper: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    if time.size < 2:
        raise ValueError("window_too_short")
    dt = _median_dt(time)
    values = _apply_taper(np.asarray(signal, dtype=float), taper)
    nfft = _nfft_for(values.size, nfft_mode)
    freq = np.fft.rfftfreq(nfft, d=dt)
    fas = np.abs(np.fft.rfft(values, n=nfft))
    return freq, _normalize_fas(fas, values.size, dt, normalization), nfft


def _apply_taper(values: np.ndarray, taper: str) -> np.ndarray:
    if taper == "none":
        return values.copy()
    if taper == "hann":
        return values * np.hanning(values.size)
    if taper == "cosine_5_percent":
        n_taper = int(round(values.size * 0.05))
        window = np.ones(values.size)
        if n_taper > 0:
            ramp = np.sin(np.linspace(0.0, np.pi / 2.0, n_taper)) ** 2
            window[:n_taper] = ramp
            window[-n_taper:] = ramp[::-1]
        return values * window
    raise ValueError(f"unsupported_taper_{taper}")


def _nfft_for(n_samples: int, nfft_mode: str) -> int:
    if nfft_mode == "window_length":
        return int(n_samples)
    if nfft_mode == "next_power_of_two":
        return int(2 ** math.ceil(math.log2(max(n_samples, 1))))
    if nfft_mode == "double_length":
        return int(2 * n_samples)
    raise ValueError(f"unsupported_nfft_{nfft_mode}")


def _normalize_fas(fas: np.ndarray, n_samples: int, dt: float, normalization: str) -> np.ndarray:
    if normalization == "raw_fft_amplitude":
        return fas
    if normalization == "amplitude_divided_by_n":
        return fas / float(n_samples)
    if normalization == "amplitude_times_dt":
        return fas * float(dt)
    if normalization == "one_sided_amplitude":
        out = 2.0 * fas / float(n_samples)
        if out.size:
            out[0] = fas[0] / float(n_samples)
            if n_samples % 2 == 0:
                out[-1] = fas[-1] / float(n_samples)
        return out
    raise ValueError(f"unsupported_normalization_{normalization}")


def _residual_low_frequency_energy(candidate: np.ndarray, reference: np.ndarray, dt: float, cutoff: float) -> float:
    n = min(candidate.size, reference.size)
    if n < 2 or not np.isfinite(dt) or dt <= 0:
        return math.nan
    residual = candidate[:n] - reference[:n]
    freq = np.fft.rfftfreq(n, d=dt)
    spectrum = np.abs(np.fft.rfft(residual)) ** 2
    mask = freq <= float(cutoff)
    return float(np.sum(spectrum[mask])) if mask.any() else math.nan


def _cumulative_abs(time: np.ndarray, values: np.ndarray) -> np.ndarray:
    increments = 0.5 * (np.abs(values[1:]) + np.abs(values[:-1])) * np.diff(time)
    return np.concatenate([[0.0], np.cumsum(increments)])


def _best_lag(reference: np.ndarray, candidate: np.ndarray) -> float:
    n = min(reference.size, candidate.size)
    if n < 3:
        return math.nan
    ref = reference[:n] - np.nanmean(reference[:n])
    cand = candidate[:n] - np.nanmean(candidate[:n])
    if np.nanstd(ref) == 0 or np.nanstd(cand) == 0:
        return math.nan
    corr = np.correlate(cand, ref, mode="full")
    return float(np.argmax(corr) - (n - 1))


def _possible_one_sample_shift(reference: np.ndarray, candidate: np.ndarray) -> bool:
    lag = _best_lag(reference, candidate)
    return bool(np.isfinite(lag) and abs(lag) == 1)


def _scale_factor(source: np.ndarray, target: np.ndarray) -> float:
    n = min(source.size, target.size)
    if n < 2:
        return math.nan
    src = source[:n]
    tgt = target[:n]
    denom = float(np.dot(src, src))
    return float(np.dot(src, tgt) / denom) if denom > 0 else math.nan


def _usable_factor(config: dict[str, Any]) -> float:
    return float(config.get("processing", config).get("filter", {}).get("usable_period_factor", 1.25))


def _median_dt(time: np.ndarray) -> float:
    return float(np.nanmedian(np.diff(time))) if time.size >= 2 else math.nan


def _first(values: np.ndarray) -> float:
    return float(values[0]) if values.size and np.isfinite(values[0]) else math.nan


def _last(values: np.ndarray) -> float:
    return float(values[-1]) if values.size and np.isfinite(values[-1]) else math.nan


def _abs_peak(values: np.ndarray) -> float:
    finite = np.asarray(values, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.max(np.abs(finite))) if finite.size else math.nan


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _finite(value: Any) -> bool:
    return np.isfinite(_safe_float(value))


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y", "si"}
