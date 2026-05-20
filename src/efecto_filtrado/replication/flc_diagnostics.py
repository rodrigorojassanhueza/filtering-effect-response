"""Diagnosticos metodologicos para seleccion de frecuencia low-cut."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
from typing import Any

import numpy as np
import pandas as pd

from efecto_filtrado.io.parsers import parse_vector_string
from efecto_filtrado.processing.fas import resample_or_interpolate_fas
from efecto_filtrado.processing.snr import compute_snr, konno_ohmachi_smooth
from efecto_filtrado.processing.windows import get_windows_from_h5_metadata, slice_signal_by_time


COMPONENTS = ["N", "E", "Z"]


@dataclass(frozen=True)
class FLCVariantSpec:
    """Variant definition for low-cut diagnostics."""

    snr_threshold: float = 3.0
    use_smoothed_snr: bool = True
    konno_b: float = 20.0
    crossing_rule: str = "first_crossing_from_low_frequency"
    taper: str = "none"
    zero_padding: str = "none"
    fas_normalization: str = "raw_fft_amplitude"
    noise_end_variant: str = "tP_rec"
    s_start_variant: str = "tS_rec"
    s_end_variant: str = "S_end"

    @property
    def variant_id(self) -> str:
        text = "|".join(
            map(
                str,
                [
                    self.snr_threshold,
                    self.use_smoothed_snr,
                    self.konno_b,
                    self.crossing_rule,
                    self.taper,
                    self.zero_padding,
                    self.fas_normalization,
                    self.noise_end_variant,
                    self.s_start_variant,
                    self.s_end_variant,
                ],
            )
        )
        return hashlib.sha1(text.encode("utf-8")).hexdigest()[:12]


def get_reference_flc_values(
    record_id: str,
    h5_metadata: dict[str, Any],
    master_index_row: pd.Series | dict[str, Any] | None,
    selected_filters_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Collect H5, flatfile and Hito 2 low-cut values in one table."""
    master = _row_to_dict(master_index_row)
    flatfile_values = parse_vector_string(master.get("LowFrec_Filter_Hz_"))
    selected_filters = selected_filters_df if selected_filters_df is not None else pd.DataFrame()
    rows: list[dict[str, Any]] = []
    for index, component in enumerate(COMPONENTS):
        h5_value = _metadata_value(h5_metadata, f"f_lc_{component}")
        flat_value = flatfile_values[index] if len(flatfile_values) > index else math.nan
        hito2_value = _selected_filter_value(selected_filters, component)
        rows.extend(
            [
                {"record_id": record_id, "component": component, "source": "h5_metadata", "flc_hz": h5_value},
                {"record_id": record_id, "component": component, "source": "flatfile", "flc_hz": flat_value},
                {"record_id": record_id, "component": component, "source": "hito2_recomputed", "flc_hz": hito2_value},
            ]
        )
    return pd.DataFrame(rows)


def check_frequency_grid_for_target(
    freq: np.ndarray,
    target_flc: float,
    *,
    nfft: int | None = None,
    signal_window_duration: float | None = None,
    noise_window_duration: float | None = None,
    tolerance: float = 1.0e-10,
) -> dict[str, Any]:
    """Check whether target low-cut frequency belongs to a frequency grid."""
    freq_arr = np.asarray(freq, dtype=float)
    target = float(target_flc)
    if freq_arr.size == 0 or not np.isfinite(target):
        return {
            "target_flc_h5": target_flc,
            "closest_frequency_in_grid": math.nan,
            "frequency_difference": math.nan,
            "relative_difference": math.nan,
            "exact_match_boolean": False,
            "index_of_closest_frequency": -1,
            "df": math.nan,
            "nfft": nfft,
            "signal_window_duration": signal_window_duration,
            "noise_window_duration": noise_window_duration,
        }
    index = int(np.nanargmin(np.abs(freq_arr - target)))
    closest = float(freq_arr[index])
    diff = closest - target
    df = float(np.nanmedian(np.diff(freq_arr))) if freq_arr.size > 1 else math.nan
    return {
        "target_flc_h5": target,
        "closest_frequency_in_grid": closest,
        "frequency_difference": diff,
        "relative_difference": abs(diff) / abs(target) if target != 0 else math.nan,
        "exact_match_boolean": bool(abs(diff) <= tolerance),
        "index_of_closest_frequency": index,
        "df": df,
        "nfft": nfft,
        "signal_window_duration": signal_window_duration,
        "noise_window_duration": noise_window_duration,
    }


def find_all_snr_crossings(
    freq: np.ndarray,
    snr: np.ndarray,
    threshold: float,
    *,
    min_consecutive_points: int = 3,
    min_bandwidth_hz: float = 0.02,
) -> pd.DataFrame:
    """Find all upward threshold crossings and annotate persistence."""
    freq_arr = np.asarray(freq, dtype=float)
    snr_arr = np.asarray(snr, dtype=float)
    if freq_arr.size == 0 or snr_arr.size == 0 or freq_arr.size != snr_arr.size:
        return _empty_crossing_df()
    above = np.isfinite(snr_arr) & (snr_arr >= float(threshold))
    crossings: list[dict[str, Any]] = []
    for idx, is_above in enumerate(above):
        previous_above = bool(above[idx - 1]) if idx > 0 else False
        if not is_above or previous_above:
            continue
        n_consecutive, bandwidth = _above_run(freq_arr, above, idx)
        crossings.append(
            {
                "crossing_index": idx,
                "crossing_frequency": float(freq_arr[idx]),
                "snr_at_crossing": _safe_value(snr_arr, idx),
                "previous_frequency": _safe_value(freq_arr, idx - 1),
                "previous_snr": _safe_value(snr_arr, idx - 1),
                "next_frequency": _safe_value(freq_arr, idx + 1),
                "next_snr": _safe_value(snr_arr, idx + 1),
                "crossing_type": "upward",
                "persistent_crossing_boolean": bool(
                    n_consecutive >= int(min_consecutive_points) or bandwidth >= float(min_bandwidth_hz)
                ),
                "n_consecutive_points_above_threshold": n_consecutive,
                "bandwidth_above_threshold": bandwidth,
            }
        )
    return pd.DataFrame(crossings) if crossings else _empty_crossing_df()


def select_flc_with_rule(
    freq: np.ndarray,
    snr: np.ndarray,
    threshold: float,
    rule: str,
    options: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select low-cut frequency using an explicit diagnostic rule."""
    opts = options or {}
    freq_arr = np.asarray(freq, dtype=float)
    snr_arr = np.asarray(snr, dtype=float).copy()
    flc_min = opts.get("flc_min_hz")
    if flc_min is not None:
        snr_arr[freq_arr < float(flc_min)] = np.nan
    crossings = find_all_snr_crossings(
        freq_arr,
        snr_arr,
        threshold,
        min_consecutive_points=int(opts.get("min_consecutive_points", 3)),
        min_bandwidth_hz=float(opts.get("min_bandwidth_hz", 0.02)),
    )
    if crossings.empty:
        return _selection_result(rule, "FAILED_NO_SNR_CROSSING", math.nan, -1, "No SNR crossing found.")
    if rule == "first_crossing_from_low_frequency":
        row = crossings.iloc[0]
    elif rule == "first_persistent_crossing":
        persistent = crossings[crossings["persistent_crossing_boolean"]]
        if persistent.empty:
            return _selection_result(rule, "FAILED_NO_PERSISTENT_CROSSING", math.nan, -1, "No persistent crossing.")
        row = persistent.iloc[0]
    elif rule == "last_crossing_before_stable_band":
        persistent = crossings[crossings["persistent_crossing_boolean"]]
        row = persistent.iloc[-1] if not persistent.empty else crossings.iloc[-1]
    elif rule == "closest_crossing_to_h5_value":
        target = float(opts.get("target_flc_h5", math.nan))
        if not np.isfinite(target):
            return _selection_result(rule, "FAILED_MISSING_H5_TARGET", math.nan, -1, "Missing H5 target.")
        idx = (crossings["crossing_frequency"] - target).abs().idxmin()
        row = crossings.loc[idx]
    else:
        return _selection_result(rule, "FAILED_UNKNOWN_RULE", math.nan, -1, f"Unknown rule: {rule}")
    return _selection_result(
        rule,
        "OK",
        float(row["crossing_frequency"]),
        int(row["crossing_index"]),
        "",
    )


def test_common_flc_hypotheses(
    component_flc_values: dict[str, float],
    h5_flc_values: dict[str, float],
) -> pd.DataFrame:
    """Evaluate common low-cut hypotheses against H5 values."""
    component_values = {component: _as_float(value) for component, value in component_flc_values.items()}
    h5_values = {component: _as_float(value) for component, value in h5_flc_values.items()}
    finite_component = np.array([value for value in component_values.values() if np.isfinite(value)], dtype=float)
    finite_h5 = np.array([value for value in h5_values.values() if np.isfinite(value)], dtype=float)
    h5_common = float(finite_h5[0]) if finite_h5.size and np.allclose(finite_h5, finite_h5[0]) else math.nan
    hypotheses = []
    for component, value in component_values.items():
        hypotheses.append({"hypothesis": f"componentwise_{component}", "flc_hz": value})
    if finite_component.size:
        hypotheses.extend(
            [
                {"hypothesis": "minimum_across_components", "flc_hz": float(np.min(finite_component))},
                {"hypothesis": "median_across_components", "flc_hz": float(np.median(finite_component))},
                {"hypothesis": "mean_across_components", "flc_hz": float(np.mean(finite_component))},
                {"hypothesis": "maximum_across_components", "flc_hz": float(np.max(finite_component))},
            ]
        )
    hypotheses.append({"hypothesis": "same_h5_flc_all_components", "flc_hz": h5_common})
    rows = []
    for item in hypotheses:
        value = item["flc_hz"]
        for component in COMPONENTS:
            h5_value = h5_values.get(component, math.nan)
            rows.append(
                {
                    "hypothesis": item["hypothesis"],
                    "component": component,
                    "hypothesis_flc": value,
                    "h5_flc": h5_value,
                    "delta_flc_vs_h5": value - h5_value if np.isfinite(value) and np.isfinite(h5_value) else math.nan,
                    "abs_delta_flc_vs_h5": abs(value - h5_value)
                    if np.isfinite(value) and np.isfinite(h5_value)
                    else math.nan,
                }
            )
    return pd.DataFrame(rows)


def compare_h5_flatfile_filter_values(
    record_id: str,
    h5_metadata: dict[str, Any],
    master_index_row: pd.Series | dict[str, Any] | None,
) -> pd.DataFrame:
    """Compare H5 metadata filter values against flatfile vectors."""
    master = _row_to_dict(master_index_row)
    low = parse_vector_string(master.get("LowFrec_Filter_Hz_"))
    high = parse_vector_string(master.get("HighFrec_Filter_Hz_"))
    rows = []
    for index, component in enumerate(COMPONENTS):
        rows.append(
            _filter_comparison_row(
                record_id,
                component,
                "low_cut",
                _metadata_value(h5_metadata, f"f_lc_{component}"),
                low[index] if len(low) > index else math.nan,
            )
        )
        rows.append(
            _filter_comparison_row(
                record_id,
                component,
                "high_cut",
                _metadata_value(h5_metadata, f"f_hc_{component}"),
                high[index] if len(high) > index else math.nan,
            )
        )
    return pd.DataFrame(rows)


def compute_flc_variant_for_component(
    component: str,
    time: np.ndarray,
    acc: np.ndarray,
    metadata: dict[str, Any],
    spec: FLCVariantSpec,
    processing_config: dict[str, Any],
) -> dict[str, Any]:
    """Compute SNR and selected FLC for one component and one diagnostic variant."""
    h5_flc = _metadata_value(metadata, f"f_lc_{component}")
    try:
        windows = _variant_windows(metadata, spec)
        time_noise, acc_noise = slice_signal_by_time(time, acc, windows["noise_start"], windows["noise_end"])
        time_s, acc_s = slice_signal_by_time(time, acc, windows["s_start"], windows["s_end"])
        if time_noise.size < 2 or time_s.size < 2:
            raise ValueError("Window has fewer than two samples.")
        freq_noise, fas_noise, nfft_noise = compute_fas_variant(
            time_noise,
            acc_noise,
            taper=spec.taper,
            zero_padding=spec.zero_padding,
            normalization=spec.fas_normalization,
        )
        freq_s, fas_s, nfft_s = compute_fas_variant(
            time_s,
            acc_s,
            taper=spec.taper,
            zero_padding=spec.zero_padding,
            normalization=spec.fas_normalization,
        )
        freq_snr, snr_raw = compute_snr(freq_s, fas_s, freq_noise, fas_noise)
        snr_smoothed = konno_ohmachi_smooth(freq_snr, snr_raw, b=spec.konno_b)
        snr_for_selection = snr_smoothed if spec.use_smoothed_snr else snr_raw
        persistent = processing_config["flc_diagnostics"]["persistent_crossing"]
        selected = select_flc_with_rule(
            freq_snr,
            snr_for_selection,
            spec.snr_threshold,
            spec.crossing_rule,
            {
                "min_consecutive_points": persistent["min_consecutive_points"],
                "min_bandwidth_hz": persistent["min_bandwidth_hz"],
                "target_flc_h5": h5_flc,
                "flc_min_hz": processing_config.get("snr", {}).get("flc_min_hz", 0.02),
            },
        )
        selected_flc = selected["selected_flc"]
        status = selected["status"]
        notes = selected["notes"]
    except Exception as exc:  # noqa: BLE001 - diagnostic variants should not stop the script.
        freq_snr = np.array([])
        snr_raw = np.array([])
        snr_smoothed = np.array([])
        nfft_s = math.nan
        time_noise = np.array([])
        time_s = np.array([])
        selected_flc = math.nan
        status = "FAILED_EXCEPTION"
        notes = str(exc)
        windows = _variant_windows(metadata, spec, tolerate=True)
    return {
        "component": component,
        "variant_id": spec.variant_id,
        "snr_threshold": spec.snr_threshold,
        "use_smoothed_snr": spec.use_smoothed_snr,
        "smoothing_method": "konno_ohmachi",
        "konno_b": spec.konno_b,
        "crossing_rule": spec.crossing_rule,
        "taper": spec.taper,
        "zero_padding": spec.zero_padding,
        "fas_normalization": spec.fas_normalization,
        "noise_start": windows.get("noise_start", math.nan),
        "noise_end": windows.get("noise_end", math.nan),
        "s_start": windows.get("s_start", math.nan),
        "s_end": windows.get("s_end", math.nan),
        "nfft": nfft_s,
        "df": _grid_df(freq_snr),
        "selected_flc": selected_flc,
        "h5_flc": h5_flc,
        "delta_flc_vs_h5": selected_flc - h5_flc if np.isfinite(selected_flc) and np.isfinite(h5_flc) else math.nan,
        "delta_ln_flc_vs_h5": math.log(selected_flc / h5_flc)
        if np.isfinite(selected_flc) and np.isfinite(h5_flc) and selected_flc > 0 and h5_flc > 0
        else math.nan,
        "selected_index": _selected_index(freq_snr, selected_flc),
        "status": status,
        "notes": notes,
        "freq": freq_snr,
        "snr_raw": snr_raw,
        "snr_smoothed": snr_smoothed,
        "signal_window_duration": _duration(time_s),
        "noise_window_duration": _duration(time_noise),
    }


def compute_fas_variant(
    time: np.ndarray,
    signal: np.ndarray,
    *,
    taper: str,
    zero_padding: str,
    normalization: str,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Compute FAS for a diagnostic variant."""
    time_arr = np.asarray(time, dtype=float)
    signal_arr = np.asarray(signal, dtype=float)
    dt = float(np.median(np.diff(time_arr)))
    values = _apply_taper(signal_arr, taper)
    nfft = _nfft_for(values.size, zero_padding)
    freq = np.fft.rfftfreq(nfft, d=dt)
    fas = np.abs(np.fft.rfft(values, n=nfft))
    fas = _normalize_fas(fas, values.size, dt, normalization)
    return freq, fas, nfft


def build_base_specs(config: dict[str, Any]) -> list[FLCVariantSpec]:
    """Build bounded main variants for crossing/smoothing sensitivity."""
    cfg = config["flc_diagnostics"]
    specs: list[FLCVariantSpec] = []
    for threshold in cfg["snr_thresholds"]:
        for use_smoothed in cfg["use_smoothed_snr_options"]:
            b_values = cfg["konno_ohmachi_b_values"] if use_smoothed else [cfg["konno_ohmachi_b_values"][0]]
            for b in b_values:
                for rule in cfg["crossing_rules"]:
                    specs.append(
                        FLCVariantSpec(
                            snr_threshold=float(threshold),
                            use_smoothed_snr=bool(use_smoothed),
                            konno_b=float(b),
                            crossing_rule=rule,
                        )
                    )
    return specs


def build_taper_padding_specs(config: dict[str, Any]) -> list[FLCVariantSpec]:
    cfg = config["flc_diagnostics"]
    return [
        FLCVariantSpec(taper=taper, zero_padding=padding)
        for taper in cfg["taper_options"]
        for padding in cfg["zero_padding_options"]
    ]


def build_fas_normalization_specs(config: dict[str, Any]) -> list[FLCVariantSpec]:
    return [
        FLCVariantSpec(fas_normalization=normalization)
        for normalization in config["flc_diagnostics"]["fas_normalization_options"]
    ]


def build_window_specs(config: dict[str, Any]) -> list[FLCVariantSpec]:
    variants = config["flc_diagnostics"]["window_variants"]
    return [
        FLCVariantSpec(noise_end_variant=noise_end, s_end_variant=s_end)
        for noise_end in variants["noise_end_variants"]
        for s_end in variants["s_window_end_variants"]
    ]


def flatten_variant_result(result: dict[str, Any], flatfile_flc: float = math.nan) -> dict[str, Any]:
    """Drop arrays from a variant result for CSV output."""
    keys = [
        "component",
        "variant_id",
        "snr_threshold",
        "use_smoothed_snr",
        "smoothing_method",
        "konno_b",
        "crossing_rule",
        "taper",
        "zero_padding",
        "fas_normalization",
        "noise_start",
        "noise_end",
        "s_start",
        "s_end",
        "nfft",
        "df",
        "selected_flc",
        "h5_flc",
        "delta_flc_vs_h5",
        "delta_ln_flc_vs_h5",
        "selected_index",
        "status",
        "notes",
        "signal_window_duration",
        "noise_window_duration",
    ]
    row = {key: result.get(key) for key in keys}
    row["flatfile_flc"] = flatfile_flc
    return row


def _variant_windows(metadata: dict[str, Any], spec: FLCVariantSpec, tolerate: bool = False) -> dict[str, float]:
    values = metadata.get("metadata", metadata)
    try:
        base = get_windows_from_h5_metadata(values)
        t_p = base["noise"].end
        t_s = base["s_wave"].start
        s_end = base["s_wave"].end
        coda_start = base["coda"].start
        noise_end = {
            "tP_rec": t_p,
            "tP_rec_minus_1s": t_p - 1.0,
            "tP_rec_minus_2s": t_p - 2.0,
        }.get(spec.noise_end_variant, t_p)
        s_window_end = {"S_end": s_end, "CodaStart": coda_start}.get(spec.s_end_variant, s_end)
        return {
            "noise_start": base["noise"].start,
            "noise_end": noise_end,
            "s_start": t_s,
            "s_end": s_window_end,
        }
    except Exception:
        if tolerate:
            return {}
        raise


def _apply_taper(signal: np.ndarray, taper: str) -> np.ndarray:
    if taper == "none" or taper is None:
        return signal.copy()
    if taper == "hann":
        return signal * np.hanning(signal.size)
    if taper == "cosine_5_percent":
        return signal * _cosine_taper(signal.size, 0.05)
    raise ValueError(f"Unsupported taper: {taper}")


def _cosine_taper(n_samples: int, fraction: float) -> np.ndarray:
    window = np.ones(n_samples, dtype=float)
    n_taper = int(round(n_samples * fraction))
    if n_taper <= 0:
        return window
    ramp = np.sin(np.linspace(0.0, np.pi / 2.0, n_taper)) ** 2
    window[:n_taper] = ramp
    window[-n_taper:] = ramp[::-1]
    return window


def _nfft_for(n_samples: int, zero_padding: str) -> int:
    if zero_padding == "none":
        return int(n_samples)
    if zero_padding == "next_power_of_two":
        return int(2 ** math.ceil(math.log2(max(n_samples, 1))))
    if zero_padding == "double_length":
        return int(2 * n_samples)
    raise ValueError(f"Unsupported zero padding option: {zero_padding}")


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
    raise ValueError(f"Unsupported FAS normalization: {normalization}")


def _selection_result(rule: str, status: str, selected_flc: float, selected_index: int, notes: str) -> dict[str, Any]:
    return {
        "crossing_rule": rule,
        "status": status,
        "selected_flc": selected_flc,
        "selected_index": selected_index,
        "notes": notes,
    }


def _above_run(freq: np.ndarray, above: np.ndarray, start: int) -> tuple[int, float]:
    end = start
    while end + 1 < above.size and above[end + 1]:
        end += 1
    bandwidth = float(freq[end] - freq[start]) if end > start else 0.0
    return int(end - start + 1), bandwidth


def _empty_crossing_df() -> pd.DataFrame:
    return pd.DataFrame(
        columns=[
            "crossing_index",
            "crossing_frequency",
            "snr_at_crossing",
            "previous_frequency",
            "previous_snr",
            "next_frequency",
            "next_snr",
            "crossing_type",
            "persistent_crossing_boolean",
            "n_consecutive_points_above_threshold",
            "bandwidth_above_threshold",
        ]
    )


def _filter_comparison_row(record_id: str, component: str, filter_type: str, value_h5: float, value_flatfile: float) -> dict[str, Any]:
    delta = value_h5 - value_flatfile if np.isfinite(value_h5) and np.isfinite(value_flatfile) else math.nan
    relative = abs(delta) / abs(value_h5) if np.isfinite(delta) and value_h5 != 0 else math.nan
    if not np.isfinite(value_h5):
        status = "MISSING_H5"
    elif not np.isfinite(value_flatfile):
        status = "MISSING_FLATFILE"
    elif abs(delta) <= 1.0e-8:
        status = "OK"
    elif round(value_h5, 3) == round(value_flatfile, 3):
        status = "OK_ROUNDED_3_DECIMALS"
    else:
        status = "DIFFERENT"
    return {
        "record_id": record_id,
        "component": component,
        "filter_type": filter_type,
        "value_h5": value_h5,
        "value_flatfile": value_flatfile,
        "difference": delta,
        "relative_difference": relative,
        "status": status,
    }


def _row_to_dict(row: pd.Series | dict[str, Any] | None) -> dict[str, Any]:
    if row is None:
        return {}
    if isinstance(row, pd.Series):
        return row.to_dict()
    return dict(row)


def _metadata_value(metadata: dict[str, Any], key: str) -> float:
    values = metadata.get("metadata", metadata)
    try:
        return float(values.get(key, math.nan))
    except (TypeError, ValueError):
        return math.nan


def _selected_filter_value(selected_filters: pd.DataFrame, component: str) -> float:
    if selected_filters.empty or "component" not in selected_filters:
        return math.nan
    rows = selected_filters[selected_filters["component"].astype(str) == component]
    if rows.empty:
        return math.nan
    try:
        return float(rows.iloc[0].get("flc_recomputed", math.nan))
    except (TypeError, ValueError):
        return math.nan


def _safe_value(values: np.ndarray, index: int) -> float:
    if index < 0 or index >= values.size:
        return math.nan
    value = values[index]
    return float(value) if np.isfinite(value) else math.nan


def _as_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return math.nan
    return number if np.isfinite(number) else math.nan


def _duration(time: np.ndarray) -> float:
    if time.size < 2:
        return math.nan
    return float(np.nanmax(time) - np.nanmin(time))


def _grid_df(freq: np.ndarray) -> float:
    if freq.size < 2:
        return math.nan
    return float(np.nanmedian(np.diff(freq)))


def _selected_index(freq: np.ndarray, selected_flc: float) -> int:
    if freq.size == 0 or not np.isfinite(selected_flc):
        return -1
    return int(np.nanargmin(np.abs(freq - selected_flc)))
