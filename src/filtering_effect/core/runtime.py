"""Shared runtime metadata helpers."""

from __future__ import annotations

from datetime import UTC, datetime
import getpass
from pathlib import Path
from typing import Any


def input_file_metadata(input_paths: list[str | Path]) -> list[dict[str, Any]]:
    """Return size and modified-time metadata for input files."""

    metadata: list[dict[str, Any]] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        item: dict[str, Any] = {"path": str(path)}
        try:
            stat = path.stat()
        except OSError as exc:
            item["error"] = str(exc)
        else:
            item["size_bytes"] = stat.st_size
            item["modified_time_utc"] = datetime.fromtimestamp(stat.st_mtime, UTC).isoformat()
        metadata.append(item)
    return metadata


def safe_user() -> str | None:
    """Return current user when available."""

    try:
        return getpass.getuser()
    except OSError:
        return None
