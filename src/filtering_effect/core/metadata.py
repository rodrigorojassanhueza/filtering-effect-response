"""Shared metadata access helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def metadata_values(metadata: Mapping[str, Any] | dict[str, Any]) -> Mapping[str, Any]:
    """Return nested ``metadata`` mapping when present, otherwise the input mapping."""

    nested = metadata.get("metadata") if isinstance(metadata, Mapping) else None
    if isinstance(nested, Mapping):
        return nested
    return metadata if isinstance(metadata, Mapping) else {}
