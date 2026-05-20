"""Diagnostico causal de diferencias entre f_lc recalculado y f_lc H5."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.processing.snr import compute_snr, konno_ohmachi_smooth
from efecto_filtrado.processing.windows import get_windows_from_h5_metadata
from efecto_filtrado.replication.flc_diagnostics import find_all_snr_crossings, select_flc_with_rule


COMPONENTS = ["N", "E", "Z"]


@dataclass(frozen=True)
class CausalFLCVariant:
    """Variant settings for causal f_lc ablation."""

    variant_label: str
    nfft_mode: str = "window_length"
    endpoint_policy: str = "matlab_inclusive"
    snr_construction: str = "smooth_ratio"
    konno_b: float = 20.0
    taper: str = "none"
    fas_normalization: str = "raw_fft_amplitude"
    crossing_rule: str = "first_crossing"
    factor_changed: str = "baseline"

    @property
    def variant_id(self) -> str:
        text = "|".join(str(value) for value in self.__dict__.values())
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def compute_snr_at_reference_flc(
    freq: np.ndarray,
    snr: np.ndarray,
    flc_h5: float,
    *,
    snr_threshold: float = 3.0,
    min_consecutive_points: int = 3,
    min_bandwidth_hz: float = 0.02,
) -> dict[str, Any]:
    """Evaluate reconstructed SNR at the official H5 low-cut frequency."""
    freq_arr = np.asarray(freq, dtype=float)
    snr_arr = np.asarray(snr, dtype=float)
    target = _safe_float(flc_h5)
    if freq_arr.size == 0 or snr_arr.size == 0 or freq_arr.size != snr_arr.size or not np.isfinite(target):
        return _empty_snr_at_h5(target, snr_threshold)
    finite = np.isfinite(freq_arr) & np.isfinite(snr_arr)
    if finite.sum() == 0:
        return _empty_snr_at_h5(target, snr_threshold)
    freq_finite = freq_arr[finite]
    snr_finite = snr_arr[finite]
    order = np.argsort(freq_finite)
    freq_finite = freq_finite[order]
    snr_finite = snr_finite[order]
    closest_index = int(np.nanargmin(np.abs(freq_finite - target)))
    closest_freq = float(freq_finite[closest_index])
    snr_closest = float(snr_finite[closest_index])
    snr_interp = float(np.interp(target, freq_finite, snr_finite, left=np.nan, right=np.nan))
    crossings = find_all_snr_crossings(
        freq_finite,
        snr_finite,
        snr_threshold,
        min_consecutive_points=min_consecutive_points,
        min_bandwidth_hz=min_bandwidth_hz,
    )
    before, after = _nearest_crossings(crossings, target)
    persistent = crossings[crossings["persistent_crossing_boolean"]] if not crossings.empty else pd.DataFrame()
    first = float(crossings.iloc[0]["crossing_frequency"]) if not crossings.empty else math.nan
    first_persistent = float(persistent.iloc[0]["crossing_frequency"]) if not persistent.empty else math.nan
    return {
        "flc_h5": target,
        "closest_freq": closest_freq,
        "snr_at_closest_freq": snr_closest,
        "snr_interpolated_at_h5": snr_interp,
        "snr_threshold": float(snr_threshold),
        "h5_flc_satisfies_snr_threshold": bool(np.isfinite(snr_interp) and snr_interp >= float(snr_threshold)),
        "nearest_crossing_before_h5": before,
        "nearest_crossing_after_h5": after,
        "first_crossing": first,
        "first_persistent_crossing": first_persistent,
        "is_h5_at_or_after_first_crossing": bool(np.isfinite(first) and target >= first),
        "is_h5_at_or_after_persistent_crossing": bool(np.isfinite(first_persistent) and target >= first_persistent),
    }


def compute_implied_threshold_at_h5(
    freq: np.ndarray,
    snr: np.ndarray,
    flc_h5: float,
    *,
    nominal_threshold: float = 3.0,
) -> dict[str, Any]:
    """Return the SNR threshold implied by accepting the H5 f_lc."""
    snr_at_h5 = compute_snr_at_reference_flc(freq, snr, flc_h5, snr_threshold=nominal_threshold)
    implied = _safe_float(snr_at_h5.get("snr_interpolated_at_h5"))
    if not np.isfinite(implied):
        interpretation = "incompatible_with_reconstructed_snr"
    elif 2.5 <= implied <= 3.5:
        interpretation = "near_nominal"
    elif implied > 3.5:
        interpretation = "conservative"
    else:
        interpretation = "incompatible_with_reconstructed_snr"
    return {
        "flc_h5": _safe_float(flc_h5),
        "implied_threshold": implied,
        "nominal_threshold": float(nominal_threshold),
        "ratio_implied_to_nominal": implied / float(nominal_threshold)
        if np.isfinite(implied) and nominal_threshold != 0
        else math.nan,
        "interpretation": interpretation,
    }


def run_flc_ablation_grid(record: dict[str, Any], component: str, config: dict[str, Any]) -> pd.DataFrame:
    """Evaluate causal f_lc variants for one record/component."""
    processing = config.get("processing", config)
    causal_cfg = processing["flc_causal_diagnostics"]
    variants = build_ablation_variants(causal_cfg)
    rows = []
    baseline_error = math.nan
    cache: dict[tuple[Any, ...], dict[str, Any]] = {}
    for variant in variants:
        result = evaluate_causal_variant(record, component, variant, processing, cache)
        if variant.variant_label == causal_cfg["ablation"].get("baseline_variant", "current_pipeline"):
            baseline_error = result["error_log_abs"]
        rows.append(result)
    for row in rows:
        row["baseline_error_log_abs"] = baseline_error
        if np.isfinite(baseline_error) and baseline_error > 0 and np.isfinite(row["error_log_abs"]):
            row["improvement_fraction"] = (baseline_error - row["error_log_abs"]) / baseline_error
        else:
            row["improvement_fraction"] = math.nan
    return pd.DataFrame(rows)


def build_ablation_variants(causal_cfg: dict[str, Any]) -> list[CausalFLCVariant]:
    """Build a bounded one-factor-at-a-time ablation design plus MATLAB compatibility."""
    ablation = causal_cfg["ablation"]
    baseline = CausalFLCVariant(
        variant_label=ablation.get("baseline_variant", "current_pipeline"),
        nfft_mode="window_length",
        endpoint_policy="matlab_inclusive",
        snr_construction="smooth_ratio",
        konno_b=20.0,
        taper="none",
        fas_normalization="raw_fft_amplitude",
        crossing_rule="first_crossing",
        factor_changed="baseline",
    )
    variants = [baseline]
    for value in ablation["nfft_modes"]:
        if value != baseline.nfft_mode:
            variants.append(_replace_variant(baseline, f"nfft_{value}", "nfft_mode", value, "nfft_mode"))
    for value in ablation["endpoint_policies"]:
        if value != baseline.endpoint_policy:
            variants.append(_replace_variant(baseline, f"endpoint_{value}", "endpoint_policy", value, "endpoint_policy"))
    for value in ablation["snr_construction"]:
        if value != baseline.snr_construction:
            variants.append(_replace_variant(baseline, f"snr_{value}", "snr_construction", value, "snr_construction"))
    for value in ablation["konno_b_values"]:
        if float(value) != baseline.konno_b:
            variants.append(_replace_variant(baseline, f"konno_b_{value}", "konno_b", float(value), "konno_b"))
    for value in ablation["taper_options"]:
        if value != baseline.taper:
            variants.append(_replace_variant(baseline, f"taper_{value}", "taper", value, "taper"))
    for value in ablation["fas_normalization"]:
        if value != baseline.fas_normalization:
            variants.append(_replace_variant(baseline, f"norm_{value}", "fas_normalization", value, "fas_normalization"))
    for value in ablation["crossing_rules"]:
        if value != baseline.crossing_rule:
            variants.append(_replace_variant(baseline, f"crossing_{value}", "crossing_rule", value, "crossing_rule"))
    matlab = causal_cfg.get("matlab_compatibility_variant", {})
    if matlab.get("enabled", True):
        variants.append(
            CausalFLCVariant(
                variant_label="matlab_compatibility",
                nfft_mode=matlab.get("nfft_mode", "next_power_of_two"),
                endpoint_policy=matlab.get("endpoint_policy", "matlab_inclusive"),
                snr_construction=matlab.get("snr_construction", "ratio_of_smoothed_fas"),
                konno_b=float(matlab.get("konno_b", 20)),
                taper="none",
                fas_normalization=matlab.get("fft_normalization", "raw_fft_amplitude"),
                crossing_rule=matlab.get("crossing_rule", "first_persistent_crossing"),
                factor_changed="matlab_compatibility",
            )
        )
    return variants


def evaluate_causal_variant(
    record: dict[str, Any],
    component: str,
    variant: CausalFLCVariant,
    processing: dict[str, Any],
    cache: dict[tuple[Any, ...], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute selected f_lc for one causal variant."""
    cache = cache if cache is not None else {}
    h5_flc = _safe_float(record.get(f"f_lc_{component}_h5", record.get("flc_h5", math.nan)))
    threshold = float(processing.get("snr", {}).get("threshold", 3.0))
    flc_min = float(processing.get("snr", {}).get("flc_min_hz", 0.02))
    try:
        curve = _curve_for_variant(record, variant, cache)
        snr_for_selection = curve["snr"]
        freq = curve["freq"]
        rule = "first_crossing_from_low_frequency" if variant.crossing_rule == "first_crossing" else "first_persistent_crossing"
        persistent = processing["flc_causal_diagnostics"]["ablation"]["persistent_crossing"]
        selected = select_flc_with_rule(
            freq,
            snr_for_selection,
            threshold,
            rule,
            {
                "min_consecutive_points": persistent["min_consecutive_points"],
                "min_bandwidth_hz": persistent["min_bandwidth_hz"],
                "flc_min_hz": flc_min,
            },
        )
        selected_flc = _safe_float(selected["selected_flc"])
        status = selected["status"]
        notes = selected["notes"]
    except Exception as exc:  # noqa: BLE001 - diagnostic variants should be non-fatal.
        curve = {}
        selected_flc = math.nan
        status = "FAILED_EXCEPTION"
        notes = str(exc)
    error = abs(math.log(selected_flc / h5_flc)) if selected_flc > 0 and h5_flc > 0 else math.nan
    return {
        "RecordID": record.get("RecordID"),
        "component": component,
        "variant_id": variant.variant_id,
        "variant_label": variant.variant_label,
        "factor_changed": variant.factor_changed,
        "selected_flc": selected_flc,
        "flc_h5": h5_flc,
        "error_log_abs": error,
        "is_exact_or_near_match": bool(np.isfinite(error) and error <= 0.05),
        "status": status,
        "notes": notes,
        "nfft_mode": variant.nfft_mode,
        "endpoint_policy": variant.endpoint_policy,
        "snr_construction": variant.snr_construction,
        "konno_b": variant.konno_b,
        "taper": variant.taper,
        "fas_normalization": variant.fas_normalization,
        "crossing_rule": variant.crossing_rule,
        "nfft": curve.get("nfft", math.nan),
        "df": curve.get("df", math.nan),
    }


def summarize_ablation_factor_importance(ablation_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize which ablation factor reduces f_lc error most often and on average."""
    if ablation_df.empty:
        return pd.DataFrame()
    df = ablation_df.copy()
    rows = []
    best = best_variant_by_record_component(df)
    for factor, group in df.groupby("factor_changed", dropna=False):
        rows.append(
            {
                "factor_changed": factor,
                "n_variants": int(len(group)),
                "mean_error_log_abs": float(pd.to_numeric(group["error_log_abs"], errors="coerce").mean()),
                "mean_improvement_fraction": float(
                    pd.to_numeric(group["improvement_fraction"], errors="coerce").mean()
                ),
                "near_match_count": int(group["is_exact_or_near_match"].fillna(False).sum()),
                "best_case_count": int((best["factor_changed"] == factor).sum()) if not best.empty else 0,
            }
        )
    return pd.DataFrame(rows).sort_values("mean_improvement_fraction", ascending=False, na_position="last")


def best_variant_by_record_component(ablation_df: pd.DataFrame) -> pd.DataFrame:
    """Return the best f_lc variant for each record/component."""
    if ablation_df.empty:
        return pd.DataFrame()
    df = ablation_df.copy()
    df["error_log_abs"] = pd.to_numeric(df["error_log_abs"], errors="coerce")
    df = df.dropna(subset=["error_log_abs"])
    if df.empty:
        return df
    indices = df.groupby(["RecordID", "component"])["error_log_abs"].idxmin()
    return df.loc[indices].sort_values(["RecordID", "component"]).reset_index(drop=True)


def classify_flc_discrepancy(row: pd.Series | dict[str, Any]) -> str:
    """Classify the likely causal status of one record/component f_lc discrepancy."""
    data = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    status = str(data.get("status", data.get("record_status", "OK")))
    if "FAILED" in status or "INVALID" in status:
        return "INVALID_WINDOWS_OR_PARTIAL"
    baseline_error = _safe_float(data.get("baseline_error_log_abs"))
    best_error = _safe_float(data.get("best_error_log_abs", data.get("error_log_abs")))
    h5_satisfies = _as_bool(data.get("h5_flc_satisfies_snr_threshold", True))
    best_factor = str(data.get("best_factor_changed", data.get("factor_changed", "")))
    if np.isfinite(best_error) and best_error <= 0.01:
        return "MATCHES_H5"
    if np.isfinite(best_error) and best_error <= 0.05:
        return "NEAR_MATCH_SMALL_DIFFERENCE"
    if not h5_satisfies:
        return "H5_DOES_NOT_SATISFY_RECONSTRUCTED_SNR"
    if best_factor == "nfft_mode":
        return "EXPLAINED_BY_NFFT_OR_GRID"
    if best_factor == "konno_b":
        return "EXPLAINED_BY_SMOOTHING_ORDER"
    if best_factor == "crossing_rule":
        return "EXPLAINED_BY_PERSISTENT_CROSSING"
    if best_factor == "matlab_compatibility":
        return "EXPLAINED_BY_MATLAB_COMPATIBILITY"
    if _as_bool(data.get("is_h5_at_or_after_first_crossing")) and np.isfinite(baseline_error) and baseline_error > 0.05:
        return "H5_MORE_CONSERVATIVE_THAN_FIRST_CROSSING"
    return "NOT_EXPLAINED_BY_TESTED_FACTORS"


def current_curve_for_record_component(record: dict[str, Any], component: str, processing: dict[str, Any]) -> dict[str, Any]:
    """Return current-pipeline SNR curve for one record/component."""
    variant = CausalFLCVariant(variant_label="current_pipeline")
    return _curve_for_variant(record, variant, {})


def _curve_for_variant(
    record: dict[str, Any],
    variant: CausalFLCVariant,
    cache: dict[tuple[Any, ...], dict[str, Any]],
) -> dict[str, Any]:
    key = (
        variant.nfft_mode,
        variant.endpoint_policy,
        variant.snr_construction,
        variant.konno_b,
        variant.taper,
        variant.fas_normalization,
    )
    if key in cache:
        return cache[key]
    time = np.asarray(record["time"], dtype=float)
    acc = np.asarray(record["acc"], dtype=float)
    metadata = record["metadata"]
    windows = get_windows_from_h5_metadata(metadata)
    time_noise, acc_noise = _slice_by_policy(time, acc, windows["noise"].start, windows["noise"].end, variant.endpoint_policy)
    time_s, acc_s = _slice_by_policy(time, acc, windows["s_wave"].start, windows["s_wave"].end, variant.endpoint_policy)
    if time_noise.size < 2 or time_s.size < 2:
        raise ValueError("Noise or S window has fewer than two samples.")
    freq_noise, fas_noise, _ = _compute_fas(time_noise, acc_noise, variant)
    freq_s, fas_s, nfft_s = _compute_fas(time_s, acc_s, variant)
    freq, snr_raw = compute_snr(freq_s, fas_s, freq_noise, fas_noise)
    if variant.snr_construction == "smooth_ratio":
        snr = konno_ohmachi_smooth(freq, snr_raw, b=variant.konno_b)
    elif variant.snr_construction == "ratio_of_smoothed_fas":
        noise_interp = np.interp(freq, freq_noise, fas_noise, left=np.nan, right=np.nan)
        fas_s_smooth = konno_ohmachi_smooth(freq, fas_s, b=variant.konno_b)
        fas_noise_smooth = konno_ohmachi_smooth(freq, noise_interp, b=variant.konno_b)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr = fas_s_smooth / fas_noise_smooth
        snr[~np.isfinite(snr)] = np.nan
    else:
        raise ValueError(f"Unsupported SNR construction: {variant.snr_construction}")
    result = {
        "freq": freq,
        "snr": snr,
        "snr_raw": snr_raw,
        "nfft": nfft_s,
        "df": float(np.nanmedian(np.diff(freq))) if freq.size > 1 else math.nan,
    }
    cache[key] = result
    return result


def _compute_fas(time: np.ndarray, signal: np.ndarray, variant: CausalFLCVariant) -> tuple[np.ndarray, np.ndarray, int]:
    dt = float(np.nanmedian(np.diff(time)))
    values = _apply_taper(np.asarray(signal, dtype=float), variant.taper)
    nfft = _nfft_for(values.size, variant.nfft_mode)
    freq = np.fft.rfftfreq(nfft, d=dt)
    fas = np.abs(np.fft.rfft(values, n=nfft))
    fas = _normalize_fas(fas, values.size, dt, variant.fas_normalization)
    return freq, fas, nfft


def _slice_by_policy(
    time: np.ndarray,
    signal: np.ndarray,
    start: float,
    end: float,
    endpoint_policy: str,
) -> tuple[np.ndarray, np.ndarray]:
    if end <= start:
        raise ValueError("Window has non-positive duration.")
    if endpoint_policy == "python_exclusive":
        mask = (time >= float(start)) & (time < float(end))
    elif endpoint_policy == "matlab_inclusive":
        mask = (time >= float(start)) & (time <= float(end))
    else:
        raise ValueError(f"Unsupported endpoint policy: {endpoint_policy}")
    return time[mask], signal[mask]


def _replace_variant(
    base: CausalFLCVariant,
    label: str,
    field_name: str,
    value: Any,
    factor_changed: str,
) -> CausalFLCVariant:
    values = dict(base.__dict__)
    values["variant_label"] = label
    values[field_name] = value
    values["factor_changed"] = factor_changed
    return CausalFLCVariant(**values)


def _nearest_crossings(crossings: pd.DataFrame, target: float) -> tuple[float, float]:
    if crossings.empty:
        return math.nan, math.nan
    freqs = pd.to_numeric(crossings["crossing_frequency"], errors="coerce").dropna()
    before = freqs[freqs <= target]
    after = freqs[freqs >= target]
    return (
        float(before.max()) if not before.empty else math.nan,
        float(after.min()) if not after.empty else math.nan,
    )


def _empty_snr_at_h5(flc_h5: float, snr_threshold: float) -> dict[str, Any]:
    return {
        "flc_h5": flc_h5,
        "closest_freq": math.nan,
        "snr_at_closest_freq": math.nan,
        "snr_interpolated_at_h5": math.nan,
        "snr_threshold": snr_threshold,
        "h5_flc_satisfies_snr_threshold": False,
        "nearest_crossing_before_h5": math.nan,
        "nearest_crossing_after_h5": math.nan,
        "first_crossing": math.nan,
        "first_persistent_crossing": math.nan,
        "is_h5_at_or_after_first_crossing": False,
        "is_h5_at_or_after_persistent_crossing": False,
    }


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


def _normalize_fas(fas: np.ndarray, n_samples: int, dt: float, normalization: str) -> np.ndarray:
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


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _as_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"true", "1", "yes", "y", "si"}
