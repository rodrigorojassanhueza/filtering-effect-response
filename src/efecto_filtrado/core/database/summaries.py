"""Escritura de reportes Markdown simples."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


def write_inventory_report(summary_dict: dict[str, Any], output_path: str | Path) -> Path:
    """Write a nested inventory summary as Markdown."""
    sections = {"Resumen": summary_dict}
    return create_markdown_report("Inventario", sections, output_path)


def write_dataframe_summary(df: pd.DataFrame, output_path: str | Path) -> Path:
    """Write shape, columns and numeric summary for a DataFrame."""
    sections: dict[str, Any] = {
        "Dimensiones": {"rows": len(df), "columns": len(df.columns)},
        "Columnas": list(df.columns),
    }
    numeric = df.select_dtypes(include="number")
    if not numeric.empty:
        sections["Resumen numerico"] = "```\n" + numeric.describe().to_string() + "\n```"
    return create_markdown_report("Resumen DataFrame", sections, output_path)


def create_markdown_report(
    title: str,
    sections: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Create a Markdown report from named sections."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"# {title}", ""]
    for section_title, content in sections.items():
        lines.extend([f"## {section_title}", ""])
        lines.extend(_markdown_lines(content))
        lines.append("")
    path.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return path


def _markdown_lines(content: Any) -> list[str]:
    if isinstance(content, pd.DataFrame):
        return ["```", content.to_string(index=False), "```"]
    if isinstance(content, dict):
        lines: list[str] = []
        for key, value in content.items():
            if isinstance(value, dict):
                lines.append(f"- `{key}`:")
                for child_key, child_value in value.items():
                    lines.append(f"  - `{child_key}`: {child_value}")
            elif isinstance(value, list):
                lines.append(f"- `{key}`: {', '.join(map(str, value))}")
            else:
                lines.append(f"- `{key}`: {value}")
        return lines
    if isinstance(content, list):
        return [f"- {item}" for item in content]
    return [str(content)]
