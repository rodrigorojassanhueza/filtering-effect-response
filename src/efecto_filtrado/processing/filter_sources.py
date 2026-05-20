"""Resolve filter-source contracts for Database raw record reprocessing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

import numpy as np


FILTER_SOURCE_H5_REPORTED = "h5_reported"
FILTER_SOURCE_SNR_RECOMPUTED = "snr_recomputed"
FILTER_SOURCE_DIAGNOSTIC_VARIANT = "diagnostic_variant"
ALLOWED_FILTER_SOURCES = {
    FILTER_SOURCE_H5_REPORTED,
    FILTER_SOURCE_SNR_RECOMPUTED,
    FILTER_SOURCE_DIAGNOSTIC_VARIANT,
}
COMPONENT_INDEX = {"N": 0, "E": 1, "Z": 2}


@dataclass(frozen=True)
class FilterValues:
    """Low-cut/high-cut values used to reprocess a Database raw record."""

    f_lc: float | None
    f_hc: float | None
    source: str
    component: str | None = None
    record_id: str | None = None
    units: str = "Hz"
    notes: str = ""


@dataclass(frozen=True)
class FilterSourceDecision:
    """Decision result for a requested filter source."""

    requested_filter_source: str
    used_filter_source: str
    filter_values: FilterValues
    can_process: bool
    reason: str
    confidence: str
    notes: str = ""


def resolve_h5_reported_filter(record_metadata: dict[str, Any], component: str | None = None) -> FilterValues:
    """Resolve the Database-reported filter from H5 or flatfile metadata."""
    values = _metadata_values(record_metadata)
    comp = _normalize_component(component)
    f_lc = _first_filter_value(values, _low_cut_keys(comp), comp)
    f_hc = _first_filter_value(values, _high_cut_keys(comp), comp)
    record_id = _record_id(values)
    notes = "Database-reported filter from H5/flatfile metadata."
    if f_lc is None or f_hc is None:
        missing = []
        if f_lc is None:
            missing.append("f_lc")
        if f_hc is None:
            missing.append("f_hc")
        notes = f"Missing Database-reported filter value(s): {', '.join(missing)}."
    return FilterValues(
        f_lc=f_lc,
        f_hc=f_hc,
        source=FILTER_SOURCE_H5_REPORTED,
        component=comp,
        record_id=record_id,
        notes=notes,
    )


def resolve_snr_recomputed_filter(snr_result: Any, component: str | None = None) -> FilterValues:
    """Resolve an SNR-recomputed f_lc from a dict or result object."""
    comp = _normalize_component(component)
    f_lc = _first_result_value(snr_result, _snr_flc_keys(comp), comp)
    f_hc = _first_result_value(snr_result, _snr_fhc_keys(comp), comp)
    record_id = _record_id(_metadata_values(snr_result) if isinstance(snr_result, dict) else {})
    notes = "SNR-recomputed f_lc from our windows/FAS/SNR/smoothing pipeline."
    if f_lc is None:
        notes = "Missing SNR-recomputed f_lc."
    elif f_hc is None:
        notes = "SNR-recomputed f_lc found; f_hc is missing."
    return FilterValues(
        f_lc=f_lc,
        f_hc=f_hc,
        source=FILTER_SOURCE_SNR_RECOMPUTED,
        component=comp,
        record_id=record_id,
        notes=notes,
    )


def resolve_filter_source(
    filter_source: str,
    record_metadata: dict[str, Any] | None = None,
    snr_result: Any | None = None,
    component: str | None = None,
) -> FilterSourceDecision:
    """Resolve a requested filter source into processable filter values."""
    requested = str(filter_source).strip().lower()
    if requested == FILTER_SOURCE_H5_REPORTED:
        values = resolve_h5_reported_filter(record_metadata or {}, component=component)
    elif requested == FILTER_SOURCE_SNR_RECOMPUTED:
        values = resolve_snr_recomputed_filter(snr_result or {}, component=component)
    elif requested == FILTER_SOURCE_DIAGNOSTIC_VARIANT:
        values = _resolve_diagnostic_variant(record_metadata or snr_result or {}, component=component)
    else:
        values = FilterValues(None, None, source="", component=_normalize_component(component), notes="Unsupported filter source.")
        return FilterSourceDecision(
            requested_filter_source=str(filter_source),
            used_filter_source="",
            filter_values=values,
            can_process=False,
            reason=f"Unsupported filter_source: {filter_source!r}.",
            confidence="LOW",
            notes="Allowed values are h5_reported, snr_recomputed and diagnostic_variant.",
        )

    can_process, reason = _can_process(values)
    return FilterSourceDecision(
        requested_filter_source=requested,
        used_filter_source=values.source if can_process else "",
        filter_values=values,
        can_process=can_process,
        reason=reason,
        confidence="HIGH" if can_process else "LOW",
        notes=values.notes,
    )


def summarize_filter_source_decision(decision: FilterSourceDecision) -> dict[str, Any]:
    """Return a flat summary suitable for CSV rows or run metadata."""
    values = decision.filter_values
    return {
        "filter_source_requested": decision.requested_filter_source,
        "filter_source_used": decision.used_filter_source,
        "f_lc_used_hz": values.f_lc,
        "f_hc_used_hz": values.f_hc,
        "filter_source_component": values.component,
        "filter_source_reason": decision.reason,
        "filter_source_confidence": decision.confidence,
        "filter_source_notes": decision.notes,
    }


def _resolve_diagnostic_variant(source: Any, component: str | None = None) -> FilterValues:
    values = _metadata_values(source) if isinstance(source, dict) else {}
    comp = _normalize_component(component)
    f_lc = _first_filter_value(values, _diagnostic_low_cut_keys(comp), comp)
    f_hc = _first_filter_value(values, _diagnostic_high_cut_keys(comp), comp)
    return FilterValues(
        f_lc=f_lc,
        f_hc=f_hc,
        source=FILTER_SOURCE_DIAGNOSTIC_VARIANT,
        component=comp,
        record_id=_record_id(values),
        notes="Diagnostic variant filter values supplied explicitly.",
    )


def _can_process(values: FilterValues) -> tuple[bool, str]:
    if values.f_lc is None:
        return False, "Missing f_lc for requested filter_source."
    if values.f_hc is None:
        return False, "Missing f_hc for requested filter_source."
    if values.f_lc <= 0:
        return False, "f_lc must be positive."
    if values.f_hc <= 0:
        return False, "f_hc must be positive."
    if values.f_hc <= values.f_lc:
        return False, "f_hc must be greater than f_lc."
    return True, f"Resolved {values.source} filter values."


def _metadata_values(metadata: Any) -> dict[str, Any]:
    if isinstance(metadata, dict) and isinstance(metadata.get("metadata"), dict):
        return metadata["metadata"]
    return metadata if isinstance(metadata, dict) else {}


def _normalize_component(component: str | None) -> str | None:
    if component is None:
        return None
    text = str(component).strip().upper()
    return text if text else None


def _record_id(values: dict[str, Any]) -> str | None:
    for key in ["RecordID", "record_id", "recordId", "record_id_from_metadata"]:
        value = values.get(key)
        if value is not None and str(value):
            return str(value)
    return None


def _first_filter_value(values: dict[str, Any], keys: list[str], component: str | None) -> float | None:
    for key in keys:
        if key in values:
            parsed = _parse_value(values[key], component)
            if parsed is not None:
                return parsed
    return None


def _first_result_value(source: Any, keys: list[str], component: str | None) -> float | None:
    if isinstance(source, dict):
        return _first_filter_value(_metadata_values(source), keys, component)
    for key in keys:
        if hasattr(source, key):
            parsed = _parse_value(getattr(source, key), component)
            if parsed is not None:
                return parsed
    return None


def _parse_value(value: Any, component: str | None) -> float | None:
    if isinstance(value, dict):
        if component is not None:
            for key in [component, component.lower(), f"{component}_value"]:
                if key in value:
                    parsed = _parse_scalar(value[key])
                    if parsed is not None:
                        return parsed
        for key in ["value", "f_lc", "f_hc", "flc", "fhc"]:
            if key in value:
                parsed = _parse_scalar(value[key])
                if parsed is not None:
                    return parsed
        return None
    if isinstance(value, (list, tuple, np.ndarray)):
        return _parse_sequence(value, component)
    if isinstance(value, str):
        numbers = _numbers_from_text(value)
        if len(numbers) > 1:
            return _pick_component_value(numbers, component)
    return _parse_scalar(value)


def _parse_sequence(value: Any, component: str | None) -> float | None:
    try:
        values = list(value)
    except TypeError:
        return None
    if len(values) == 1:
        return _parse_scalar(values[0])
    return _pick_component_value([_parse_scalar(v) for v in values], component)


def _pick_component_value(values: list[float | None], component: str | None) -> float | None:
    finite_values = [v for v in values if v is not None]
    if not finite_values:
        return None
    if component in COMPONENT_INDEX and COMPONENT_INDEX[component] < len(values):
        return values[COMPONENT_INDEX[component]]
    return finite_values[0]


def _parse_scalar(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _numbers_from_text(value: str) -> list[float | None]:
    matches = re.findall(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", value)
    return [_parse_scalar(match) for match in matches]


def _low_cut_keys(component: str | None) -> list[str]:
    component_keys = []
    if component:
        component_keys = [
            f"f_lc_{component}",
            f"flc_{component}",
            f"LowFrec_Filter_Hz_{component}",
            f"LowFrec_Filter_Hz_{component}_h5",
            f"{component}_f_lc",
            f"{component}_flc",
        ]
    return [
        *component_keys,
        "f_lc",
        "flc",
        "LowFrec_Filter_Hz_",
        "LowFrec_Filter_Hz",
        "f_lc_h5",
    ]


def _high_cut_keys(component: str | None) -> list[str]:
    component_keys = []
    if component:
        component_keys = [
            f"f_hc_{component}",
            f"fhc_{component}",
            f"HighFrec_Filter_Hz_{component}",
            f"HighFrec_Filter_Hz_{component}_h5",
            f"{component}_f_hc",
            f"{component}_fhc",
        ]
    return [
        *component_keys,
        "f_hc",
        "fhc",
        "HighFrec_Filter_Hz_",
        "HighFrec_Filter_Hz",
        "f_hc_h5",
    ]


def _snr_flc_keys(component: str | None) -> list[str]:
    component_keys = []
    if component:
        component_keys = [
            f"flc_selected_{component}",
            f"f_lc_recomputed_{component}",
            f"snr_recomputed_f_lc_{component}",
            f"flc_recomputed_{component}",
        ]
    return [
        *component_keys,
        "flc_selected",
        "f_lc_recomputed",
        "snr_recomputed_f_lc",
        "flc_recomputed",
        "f_lc",
    ]


def _snr_fhc_keys(component: str | None) -> list[str]:
    component_keys = []
    if component:
        component_keys = [
            f"fhc_used_{component}",
            f"f_hc_{component}",
            f"f_hc_recomputed_{component}",
        ]
    return [
        *component_keys,
        "fhc_used",
        "f_hc",
        "f_hc_recomputed",
        "fhc",
    ]


def _diagnostic_low_cut_keys(component: str | None) -> list[str]:
    component_keys = []
    if component:
        component_keys = [f"diagnostic_f_lc_{component}", f"variant_f_lc_{component}", f"f_lc_{component}"]
    return [*component_keys, "diagnostic_f_lc", "variant_f_lc", "f_lc", "flc"]


def _diagnostic_high_cut_keys(component: str | None) -> list[str]:
    component_keys = []
    if component:
        component_keys = [f"diagnostic_f_hc_{component}", f"variant_f_hc_{component}", f"f_hc_{component}"]
    return [*component_keys, "diagnostic_f_hc", "variant_f_hc", "f_hc", "fhc"]
