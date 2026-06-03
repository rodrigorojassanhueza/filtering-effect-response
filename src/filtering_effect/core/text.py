"""Shared text normalization helpers."""

from __future__ import annotations

import re


def normalize_key(key: str) -> str:
    """Normalize metadata/H5 keys for tolerant matching."""

    return re.sub(r"[^a-z0-9]", "", str(key).lower())
