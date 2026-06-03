"""Defensive reading and inspection of files H5 Bastias."""

from __future__ import annotations

from filtering_effect.core.text import normalize_key as _normalize_key
from datetime import datetime
import logging
import math
import os
from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from filtering_effect.io.parsers import parse_component_filter_vector, parse_vector_string, safe_float

LOGGER = logging.getLogger(__name__)


H5_INDEX_COLUMNS = [
    "h5_path",
    "h5_filename",
    "groups",
    "has_processed_data",
    "has_unprocessed_data",
    "has_metadata",
    "record_id_from_metadata",
    "event_id_from_metadata",
    "station_id_from_metadata",
    "dt",
    "df",
    "available_unprocessed_components",
    "available_processed_components",
    "n_samples_unprocessed_N",
    "n_samples_processed_N",
    "f_lc_N",
    "f_lc_E",
    "f_lc_Z",
    "f_hc_N",
    "f_hc_E",
    "f_hc_Z",
    "tP_rec",
    "tS_rec",
    "S_end",
    "NoiseStart",
    "CodaStart",
    "CodaEnd",
    "file_size_bytes",
    "modified_time",
    "warnings",
    "error",
]


def list_h5_files(records_dir: str | Path, max_files: int | None = None) -> pd.DataFrame:
    """List H5/HDF5 files below to records directory."""
    root = Path(records_dir)
    files = list(_iter_h5_paths(root, max_files=max_files)) if root.exists() else []
    rows = []
    for path in files:
        stat = path.stat()
        rows.append(
            {
                "h5_path": str(path),
                "h5_filename": path.name,
                "file_size_bytes": stat.st_size,
                "modified_time": datetime.fromtimestamp(stat.st_mtime).isoformat(),
            }
        )
    return pd.DataFrame(rows)


def inspect_h5_file(path: str | Path, h5_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Inspect one H5 file and return a flat summary row."""
    h5_path = Path(path)
    result = _empty_h5_result(h5_path)
    warnings: list[str] = []
    config = h5_config or {}
    processed_group = config.get("processed_group", "Processed_data")
    unprocessed_group = config.get("unprocessed_group", "Unprocessed_data")
    metadata_group = config.get("metadata_group", "metadata")
    component_labels = config.get("component_labels", ["N", "E", "Z"])

    try:
        with h5py.File(h5_path, "r") as h5:
            groups = list(h5.keys())
            result["groups"] = ";".join(groups)
            result["has_processed_data"] = processed_group in h5
            result["has_unprocessed_data"] = unprocessed_group in h5
            result["has_metadata"] = metadata_group in h5

            result["available_unprocessed_components"] = _available_dataset_names(h5, unprocessed_group)
            result["available_processed_components"] = _available_dataset_names(h5, processed_group)
            result["n_samples_unprocessed_N"] = _n_samples(h5, unprocessed_group, "N_acc")
            result["n_samples_processed_N"] = _n_samples(h5, processed_group, "N_acc")

            metadata = _read_metadata_from_open_h5(h5, metadata_group=metadata_group)
            result.update(_extract_ids(metadata, config))
            _fill_ids_from_filename_stem(result, h5_path, config)
            result.update(_extract_timing(metadata, config))
            result.update(_extract_filters(metadata, component_labels, config))

            dt_from_signal, df_from_signal = _compute_dt_df(h5, config)
            if _is_nan(result["dt"]) and not _is_nan(dt_from_signal):
                result["dt"] = dt_from_signal
            if _is_nan(result["df"]) and not _is_nan(df_from_signal):
                result["df"] = df_from_signal

            missing_groups = [
                group
                for group in config.get("expected_groups", [])
                if group not in groups
            ]
            if missing_groups:
                warnings.append(f"missing_groups={','.join(missing_groups)}")
    except Exception as exc:  # noqa: BLE001 - H5 inventories should continue after bad files.
        LOGGER.warning("Could not inspect H5 file %s: %s", h5_path, exc)
        result["error"] = str(exc)

    result["warnings"] = "; ".join(warnings)
    return result


def read_h5_metadata(path: str | Path, h5_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Read metadata datasets and attributes from one H5 file."""
    metadata_group = (h5_config or {}).get("metadata_group", "metadata")
    with h5py.File(Path(path), "r") as h5:
        return _read_metadata_from_open_h5(h5, metadata_group=metadata_group)


def read_h5_signal(
    path: str | Path,
    group: str,
    dataset: str,
    h5_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Read one signal dataset and return time and signal arrays."""
    config = h5_config or {}
    time_row_index = int(config.get("time_row_index", 0))
    signal_row_index = int(config.get("signal_row_index", 1))
    with h5py.File(Path(path), "r") as h5:
        data = np.asarray(h5[group][dataset])
        if (
            data.ndim == 2
            and data.shape[0] > max(time_row_index, signal_row_index)
            and (data.shape[0] == 2 or data.shape[0] <= data.shape[1])
        ):
            return data[time_row_index, :], data[signal_row_index, :]
        if data.ndim == 2 and data.shape[0] == 1:
            values = data[0, :]
            return _synthetic_time_from_metadata(h5, values.size, config), values
        if data.ndim == 2 and data.shape[1] == 1:
            values = data[:, 0]
            return _synthetic_time_from_metadata(h5, values.size, config), values
        if data.ndim == 2 and data.shape[1] > max(time_row_index, signal_row_index):
            return data[:, time_row_index], data[:, signal_row_index]
        if data.ndim == 1:
            return _synthetic_time_from_metadata(h5, data.shape[0], config), data
    raise ValueError(f"Unsupported signal dataset shape for {group}/{dataset}: {data.shape}")


def read_all_available_signals(
    path: str | Path,
    h5_config: dict[str, Any] | None = None,
) -> dict[str, dict[str, Any]]:
    """Read all configured signal datasets that exist in one H5 file."""
    config = h5_config or {}
    processed_group = config.get("processed_group", "Processed_data")
    unprocessed_group = config.get("unprocessed_group", "Unprocessed_data")
    units = config.get("signal_units_assumed", {"acc": "m/s^2", "vel": "m/s", "dis": "m"})
    dataset_plan = [
        ("raw", unprocessed_group, config.get("unprocessed_datasets", ["N_acc", "E_acc", "Z_acc"])),
        (
            "processed",
            processed_group,
            config.get(
                "processed_datasets",
                ["N_acc", "E_acc", "Z_acc", "N_vel", "E_vel", "Z_vel", "N_dis", "E_dis", "Z_dis"],
            ),
        ),
    ]
    signals: dict[str, dict[str, Any]] = {}
    for processing_state, group, datasets in dataset_plan:
        for dataset in datasets:
            component, signal_type = _parse_signal_dataset_name(dataset)
            key = f"{processing_state}_{component}_{signal_type}"
            try:
                time, values = read_h5_signal(path, group, dataset, h5_config=config)
            except KeyError:
                LOGGER.warning("Missing H5 dataset %s/%s in %s", group, dataset, path)
                continue
            except Exception as exc:  # noqa: BLE001 - diagnostic reads should continue.
                LOGGER.warning("Could not read H5 dataset %s/%s in %s: %s", group, dataset, path, exc)
                continue
            signals[key] = {
                "time": np.asarray(time, dtype=float),
                "values": np.asarray(values, dtype=float),
                "component": component,
                "signal_type": signal_type,
                "processing_state": processing_state,
                "group": group,
                "dataset": dataset,
                "unit_assumed": units.get(signal_type, ""),
            }
    return signals


def get_h5_record_summary(
    path: str | Path,
    h5_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Return normalized metadata, raw metadata and inspection summary for one H5 file."""
    h5_path = Path(path)
    config = h5_config or {}
    inspection = inspect_h5_file(h5_path, h5_config=config)
    raw_metadata = read_h5_metadata(h5_path, h5_config=config)
    metadata = _build_normalized_metadata(h5_path, raw_metadata, inspection)
    return {
        "h5_path": str(h5_path),
        "h5_filename": h5_path.name,
        "metadata": metadata,
        "raw_metadata": raw_metadata,
        "inspection": inspection,
        "warnings": _split_warning_string(inspection.get("warnings", "")),
        "error": inspection.get("error", ""),
    }


def summarize_h5_structure(path: str | Path, h5_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Alias for `inspect_h5_file` kept for readable script code."""
    return inspect_h5_file(path, h5_config=h5_config)


def build_h5_file_index(
    records_dir: str | Path,
    max_files: int | None = None,
    h5_config: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Inspect H5 files and build to tabular index."""
    files_df = list_h5_files(records_dir, max_files=max_files)
    if files_df.empty:
        return pd.DataFrame(columns=H5_INDEX_COLUMNS)

    rows = [
        inspect_h5_file(path, h5_config=h5_config)
        for path in tqdm(files_df["h5_path"], desc="Inspecting H5 files")
    ]
    return pd.DataFrame(rows).reindex(columns=H5_INDEX_COLUMNS)


def _iter_h5_paths(root: Path, max_files: int | None = None):
    yielded = 0
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames.sort()
        for filename in sorted(filenames):
            if not filename.lower().endswith((".h5", ".hdf5")):
                continue
            yield Path(dirpath) / filename
            yielded += 1
            if max_files is not None and yielded >= max_files:
                return


def _empty_h5_result(path: Path) -> dict[str, Any]:
    try:
        stat = path.stat()
        size = stat.st_size
        modified = datetime.fromtimestamp(stat.st_mtime).isoformat()
    except OSError:
        size = math.nan
        modified = ""

    result = {column: math.nan for column in H5_INDEX_COLUMNS}
    result.update(
        {
            "h5_path": str(path),
            "h5_filename": path.name,
            "groups": "",
            "has_processed_data": False,
            "has_unprocessed_data": False,
            "has_metadata": False,
            "available_unprocessed_components": "",
            "available_processed_components": "",
            "file_size_bytes": size,
            "modified_time": modified,
            "warnings": "",
            "error": "",
        }
    )
    return result


def _available_dataset_names(h5: h5py.File, group_name: str) -> str:
    if group_name not in h5 or not isinstance(h5[group_name], h5py.Group):
        return ""
    return ";".join(sorted(h5[group_name].keys()))


def _n_samples(h5: h5py.File, group_name: str, dataset_name: str) -> float:
    if group_name not in h5 or dataset_name not in h5[group_name]:
        return math.nan
    shape = h5[group_name][dataset_name].shape
    if not shape:
        return math.nan
    if len(shape) == 2:
        return float(max(shape))
    return float(shape[0])


def _parse_signal_dataset_name(dataset: str) -> tuple[str, str]:
    parts = dataset.split("_", 1)
    if len(parts) != 2:
        return "", dataset
    return parts[0], parts[1]


def _read_metadata_from_open_h5(h5: h5py.File, metadata_group: str) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    _collect_attrs(h5, "/", metadata)
    if metadata_group in h5:
        _collect_node_metadata(h5[metadata_group], metadata_group, metadata)
    return metadata


def _collect_node_metadata(node: h5py.Group | h5py.Dataset, prefix: str, out: dict[str, Any]) -> None:
    _collect_attrs(node, prefix, out)
    if isinstance(node, h5py.Dataset):
        if node.size <= 100:
            out[prefix] = _to_python(node[()])
        return
    for key, child in node.items():
        _collect_node_metadata(child, f"{prefix}/{key}", out)


def _collect_attrs(node: h5py.Group | h5py.Dataset | h5py.File, prefix: str, out: dict[str, Any]) -> None:
    for key, value in node.attrs.items():
        out[f"{prefix}@{key}"] = _to_python(value)


def _to_python(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return _to_python(value.item())
        return [_to_python(item) for item in value.tolist()]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _extract_ids(metadata: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    id_keys = config.get("id_metadata_keys", {})
    return {
        "record_id_from_metadata": _find_metadata_value(metadata, id_keys.get("record", []), "record"),
        "event_id_from_metadata": _find_metadata_value(metadata, id_keys.get("event", []), "event"),
        "station_id_from_metadata": _find_metadata_value(metadata, id_keys.get("station", []), "station"),
    }


def _extract_timing(metadata: dict[str, Any], config: dict[str, Any]) -> dict[str, Any]:
    timing_keys = config.get("timing_metadata_keys", {})
    return {
        output_key: safe_float(_find_metadata_value(metadata, candidates))
        for output_key, candidates in timing_keys.items()
    }


def _extract_filters(
    metadata: dict[str, Any],
    component_labels: list[str],
    config: dict[str, Any],
) -> dict[str, Any]:
    filter_keys = config.get("filter_metadata_keys", {})
    result: dict[str, Any] = {}
    low = _find_component_values(metadata, filter_keys.get("f_lc", []), component_labels)
    high = _find_component_values(metadata, filter_keys.get("f_hc", []), component_labels)
    for component in component_labels:
        result[f"f_lc_{component}"] = low.get(component, math.nan)
        result[f"f_hc_{component}"] = high.get(component, math.nan)
    return result


def _find_metadata_value(
    metadata: dict[str, Any],
    candidates: list[str],
    group_hint: str | None = None,
) -> Any:
    if not candidates:
        return math.nan
    normalized_candidates = {_normalize_key(candidate) for candidate in candidates}
    passes = [True, False] if group_hint else [False]
    for require_hint in passes:
        for key, value in metadata.items():
            key_norm = _normalize_key(_basename(key))
            if key_norm not in normalized_candidates:
                continue
            if require_hint and group_hint and group_hint.lower() not in key.lower():
                continue
            return _scalar_or_first(value)
    return math.nan


def _find_component_values(
    metadata: dict[str, Any],
    base_candidates: list[str],
    component_labels: list[str],
) -> dict[str, float]:
    result = {component: math.nan for component in component_labels}
    normalized_bases = [_normalize_key(candidate) for candidate in base_candidates]
    for key, value in metadata.items():
        raw_basename = _basename(key)
        basename = _normalize_key(raw_basename)
        if not any(base in basename for base in normalized_bases):
            continue
        numbers = _numbers_from_value(value)
        if not numbers:
            continue
        for component in component_labels:
            if _component_in_basename(raw_basename, component, normalized_bases) and len(numbers) == 1:
                result[component] = numbers[0]
        if len(numbers) >= len(component_labels):
            mapped = parse_component_filter_vector(numbers, component_labels=component_labels)
            for component, number in mapped.items():
                if _is_nan(result[component]):
                    result[component] = number
    return result


def _numbers_from_value(value: Any) -> list[float]:
    if isinstance(value, (list, tuple, np.ndarray)):
        return parse_vector_string(value)
    number = safe_float(value)
    if not _is_nan(number):
        return [number]
    return parse_vector_string(value)


def _compute_dt_df(h5: h5py.File, config: dict[str, Any]) -> tuple[float, float]:
    groups = [
        config.get("processed_group", "Processed_data"),
        config.get("unprocessed_group", "Unprocessed_data"),
    ]
    datasets = [
        "N_acc",
        "E_acc",
        "Z_acc",
    ]
    for group in groups:
        if group not in h5:
            continue
        for dataset in datasets:
            if dataset not in h5[group]:
                continue
            data = np.asarray(h5[group][dataset])
            time = _time_vector_from_data(data, config)
            if time.size < 2:
                continue
            diffs = np.diff(time.astype(float))
            diffs = diffs[np.isfinite(diffs) & (diffs > 0)]
            if diffs.size == 0:
                continue
            dt = float(np.median(diffs))
            return dt, float(1.0 / dt) if dt > 0 else math.nan
    return math.nan, math.nan


def _synthetic_time_from_metadata(h5: h5py.File, n_samples: int, config: dict[str, Any]) -> np.ndarray:
    metadata_group = config.get("metadata_group", "metadata")
    metadata = _read_metadata_from_open_h5(h5, metadata_group=metadata_group)
    timing = _extract_timing(metadata, config)
    dt = safe_float(timing.get("dt", math.nan))
    if math.isnan(dt) or dt <= 0:
        return np.arange(n_samples, dtype=float)
    return np.arange(n_samples, dtype=float) * dt


def _time_vector_from_data(data: np.ndarray, config: dict[str, Any]) -> np.ndarray:
    time_row_index = int(config.get("time_row_index", 0))
    signal_row_index = int(config.get("signal_row_index", 1))
    if (
        data.ndim == 2
        and data.shape[0] > max(time_row_index, signal_row_index)
        and (data.shape[0] == 2 or data.shape[0] <= data.shape[1])
    ):
        return np.asarray(data[time_row_index, :])
    if data.ndim == 2 and data.shape[1] > time_row_index:
        return np.asarray(data[:, time_row_index])
    return np.array([])


def _scalar_or_first(value: Any) -> Any:
    if isinstance(value, list):
        return _scalar_or_first(value[0]) if value else math.nan
    if isinstance(value, tuple):
        return _scalar_or_first(value[0]) if value else math.nan
    return _clean_metadata_scalar(value)


def _clean_metadata_scalar(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8", errors="replace")
    if isinstance(value, str):
        text = value.strip()
        byte_list_match = re.fullmatch(r"\[\s*b['\"](.+?)['\"]\s*\]", text)
        byte_match = re.fullmatch(r"b['\"](.+?)['\"]", text)
        if byte_list_match:
            return byte_list_match.group(1)
        if byte_match:
            return byte_match.group(1)
    return value


def _fill_ids_from_filename_stem(result: dict[str, Any], h5_path: Path, config: dict[str, Any]) -> None:
    separator = config.get("filename_event_station_separator", "_")
    stem = h5_path.stem
    if separator not in stem:
        return
    event_id, station_id = stem.split(separator, 1)
    if _is_nan(result.get("record_id_from_metadata")):
        result["record_id_from_metadata"] = stem
    if _is_nan(result.get("event_id_from_metadata")):
        result["event_id_from_metadata"] = event_id
    if _is_nan(result.get("station_id_from_metadata")):
        result["station_id_from_metadata"] = station_id


def _build_normalized_metadata(
    h5_path: Path,
    raw_metadata: dict[str, Any],
    inspection: dict[str, Any],
) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "RecordID": _scalar_or_first(inspection.get("record_id_from_metadata", math.nan)),
        "EventID": _scalar_or_first(inspection.get("event_id_from_metadata", math.nan)),
        "StationID": _scalar_or_first(inspection.get("station_id_from_metadata", math.nan)),
        "h5_path": str(h5_path),
        "h5_filename": h5_path.name,
    }
    for key in [
        "dt",
        "df",
        "f_lc_N",
        "f_lc_E",
        "f_lc_Z",
        "f_hc_N",
        "f_hc_E",
        "f_hc_Z",
        "tP_rec",
        "tS_rec",
        "S_end",
        "NoiseStart",
        "CodaStart",
        "CodaEnd",
    ]:
        metadata[key] = _scalar_or_first(inspection.get(key, math.nan))

    extra_candidates = {
        "Mw": ["Mw", "Magnitude", "mag", "MomentMagnitude"],
        "TectonicType": ["TectonicType", "tectonic_type", "Tect_Type"],
        "EventLatitude_deg": ["EventLatitude_deg", "EventLatitude", "event_latitude", "ev_lat", "Lat_event"],
        "EventLongitude_deg": ["EventLongitude_deg", "EventLongitude", "event_longitude", "ev_lon", "Lon_event"],
        "EventDepth_km": ["EventDepth_km", "EventDepth", "event_depth", "Depth_event"],
        "StationLatitude_deg": ["StationLatitude_deg", "StationLatitude", "station_latitude", "sta_lat", "Lat_station"],
        "StationLongitude_deg": [
            "StationLongitude_deg",
            "StationLongitude",
            "station_longitude",
            "sta_lon",
            "Lon_station",
        ],
        "StationVs30_m_s": ["StationVs30_m_s", "Vs30", "station_vs30"],
    }
    for output_key, candidates in extra_candidates.items():
        metadata[output_key] = _scalar_or_first(_find_metadata_value(raw_metadata, candidates))

    return metadata


def _split_warning_string(value: Any) -> list[str]:
    if _is_nan(value):
        return []
    text = str(value).strip()
    return [item.strip() for item in text.split(";") if item.strip()]


def _basename(key: str) -> str:
    return re.split(r"[/@]", key)[-1]



def _component_in_basename(raw_basename: str, component: str, normalized_bases: list[str]) -> bool:
    component_norm = component.lower()
    tokens = [token for token in re.split(r"[^a-z0-9]+", raw_basename.lower()) if token]
    if component_norm in tokens:
        return True
    basename = _normalize_key(raw_basename)
    return any(
        basename == f"{base}{component_norm}" or basename == f"{component_norm}{base}"
        for base in normalized_bases
    )


def _is_nan(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False
