"""Plot database f_lc as a function of Mw for all indexed records."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from efecto_filtrado.io.parsers import parse_component_filter_vector


MASTER_INDEX_DEFAULT = PROJECT_ROOT / "data" / "index" / "master_record_index.csv"
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "27_flc_database_all_records"
FIGURE_BASENAME = "fig_flc_database_vs_mw_all_records"
SOURCE_COLUMN = "LowFrec_Filter_Hz_"
COMPONENTS = ("N", "E", "Z")
TECTONIC_STYLES = {
    "Interface": {"color": "#1f77b4", "marker": "o"},
    "Inslab": {"color": "#d62728", "marker": "s"},
    "ShallowCrust": {"color": "#2ca02c", "marker": "^"},
    "OuterRise": {"color": "#9467bd", "marker": "D"},
}
COMPONENT_MARKERS = {"N": "o", "E": "s", "Z": "^"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master-index", type=Path, default=MASTER_INDEX_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--mw-jitter", type=float, default=0.015)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    master_index_path = _project_path(args.master_index)
    output_dir = _project_path(args.output_dir)
    dirs = _make_output_dirs(output_dir)

    master = _load_master_index(master_index_path)
    record_summary = _build_record_summary(master)
    component_data = _build_component_data(record_summary)
    plot_data = _build_plot_data(component_data, args.mw_jitter)

    record_summary.to_csv(output_dir / "database_flc_record_summary.csv", index=False)
    component_data.to_csv(output_dir / "database_flc_components_long.csv", index=False)
    plot_data.to_csv(dirs["csv"] / f"{FIGURE_BASENAME}.csv", index=False)

    figure_paths = _plot_flc_vs_magnitude(plot_data, dirs, args.mw_jitter)
    manifest = _write_manifest(output_dir, figure_paths, plot_data, record_summary)
    _write_report(output_dir, master_index_path, record_summary, component_data, plot_data, manifest)
    _write_readme(output_dir, record_summary, component_data, plot_data)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(record_summary),
        input_paths=[master_index_path],
    )
    print(f"Done. Figure written to: {output_dir / 'figures'}")


def _project_path(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _make_output_dirs(output_dir: Path) -> dict[str, Path]:
    dirs = {
        "png": output_dir / "figures" / "png",
        "pdf": output_dir / "figures" / "pdf",
        "csv": output_dir / "figures" / "csv",
    }
    for directory in [output_dir, *dirs.values()]:
        directory.mkdir(parents=True, exist_ok=True)
    return dirs


def _load_master_index(master_index_path: Path) -> pd.DataFrame:
    master = pd.read_csv(master_index_path, low_memory=False)
    required = {"RecordID", "EventID", "StationID", "Mw", "TectonicType", SOURCE_COLUMN}
    missing = sorted(required.difference(master.columns))
    if missing:
        raise ValueError(f"Missing required master-index columns: {missing}")
    master["Mw"] = pd.to_numeric(master["Mw"], errors="coerce")
    return master


def _build_record_summary(master: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for _, record in master.iterrows():
        component_values = parse_component_filter_vector(record.get(SOURCE_COLUMN), component_labels=COMPONENTS)
        positive_values = _positive_values(component_values.values())
        summary: dict[str, Any] = {
            "RecordID": record.get("RecordID"),
            "EventID": record.get("EventID"),
            "StationID": record.get("StationID"),
            "Mw": _safe_float(record.get("Mw")),
            "TectonicType": record.get("TectonicType"),
            "has_h5": record.get("has_h5", math.nan),
            "source_column": SOURCE_COLUMN,
            "raw_database_f_lc": record.get(SOURCE_COLUMN),
            "f_lc_database_component_count": int(len(positive_values)),
            "f_lc_database_median_hz": _nanmedian(positive_values),
            "f_lc_database_min_hz": _nanmin(positive_values),
            "f_lc_database_max_hz": _nanmax(positive_values),
        }
        for component in COMPONENTS:
            summary[f"f_lc_database_{component}_hz"] = _safe_float(component_values.get(component, math.nan))
        rows.append(summary)
    return pd.DataFrame(rows).sort_values(["Mw", "RecordID"], na_position="last").reset_index(drop=True)


def _build_component_data(record_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    metadata_columns = ["RecordID", "EventID", "StationID", "Mw", "TectonicType", "has_h5", "source_column"]
    for _, record in record_summary.iterrows():
        metadata = {column: record.get(column) for column in metadata_columns}
        for component in COMPONENTS:
            flc_value = _safe_float(record.get(f"f_lc_database_{component}_hz"))
            rows.append(
                {
                    **metadata,
                    "component": component,
                    "f_lc_database_hz": flc_value,
                    "is_plot_candidate": bool(np.isfinite(flc_value) and flc_value > 0.0 and np.isfinite(record.get("Mw"))),
                }
            )
    return pd.DataFrame(rows)


def _build_plot_data(component_data: pd.DataFrame, jitter: float) -> pd.DataFrame:
    columns = [
        "RecordID",
        "EventID",
        "StationID",
        "Mw",
        "TectonicType",
        "has_h5",
        "component",
        "f_lc_database_hz",
    ]
    plot_data = component_data.loc[component_data["is_plot_candidate"], columns].copy()
    if plot_data.empty:
        raise ValueError("No components with finite Mw and positive database f_lc were found.")
    plot_data["Mw_plot"] = plot_data["Mw"]
    if jitter > 0.0:
        for _, indexes in plot_data.groupby("Mw", dropna=False).groups.items():
            ordered = plot_data.loc[indexes].sort_values(["RecordID", "component"]).index
            if len(ordered) > 1:
                offsets = np.linspace(-jitter, jitter, len(ordered))
                plot_data.loc[ordered, "Mw_plot"] = plot_data.loc[ordered, "Mw"].to_numpy(dtype=float) + offsets
    return plot_data.sort_values(["Mw", "RecordID", "component"]).reset_index(drop=True)


def _plot_flc_vs_magnitude(plot_data: pd.DataFrame, dirs: dict[str, Path], jitter: float) -> dict[str, Path]:
    fig, ax = plt.subplots(figsize=(9.2, 5.6))
    for (tectonic_type, component), group in plot_data.groupby(["TectonicType", "component"], sort=True):
        tectonic_style = TECTONIC_STYLES.get(str(tectonic_type), {"color": "#7f7f7f"})
        ax.scatter(
            group["Mw_plot"],
            group["f_lc_database_hz"],
            s=10,
            alpha=0.22,
            edgecolor="none",
            label=f"{tectonic_type} {component} (n={len(group)})",
            rasterized=True,
            color=tectonic_style["color"],
            marker=COMPONENT_MARKERS.get(str(component), "o"),
        )
    ax.axhline(0.02, color="#444444", linewidth=1.0, linestyle="--", alpha=0.75, label="0.02 Hz")
    ax.set_yscale("log")
    ax.set_xlabel(f"Mw (jitter visual ±{jitter:g}; valor exacto en CSV)")
    ax.set_ylabel("f_lc de base de datos [Hz], componente")
    ax.set_title(f"f_lc de base de datos vs magnitud, {len(plot_data)} componentes")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.42)
    ax.legend(frameon=True, fontsize=7, markerscale=1.8, ncols=2)
    fig.tight_layout()
    return _save_figure(fig, dirs, FIGURE_BASENAME)


def _save_figure(fig: plt.Figure, dirs: dict[str, Path], basename: str) -> dict[str, Path]:
    paths = {
        "png": dirs["png"] / f"{basename}.png",
        "pdf": dirs["pdf"] / f"{basename}.pdf",
    }
    fig.savefig(paths["png"], dpi=220)
    fig.savefig(paths["pdf"])
    plt.close(fig)
    return paths


def _write_manifest(
    output_dir: Path,
    figure_paths: dict[str, Path],
    plot_data: pd.DataFrame,
    record_summary: pd.DataFrame,
) -> pd.DataFrame:
    rows = [
        {
            "figure_id": FIGURE_BASENAME,
            "title": "f_lc de base de datos vs magnitud",
            "png_path": _relative(figure_paths["png"]),
            "pdf_path": _relative(figure_paths["pdf"]),
            "csv_path": _relative(output_dir / "figures" / "csv" / f"{FIGURE_BASENAME}.csv"),
            "records_plotted": int(plot_data["RecordID"].nunique()),
            "records_total": len(record_summary),
            "components_plotted": len(plot_data),
            "components_total": int(len(record_summary) * len(COMPONENTS)),
            "components_source": "N/E/Z",
            "aggregation": "none; one point per component",
            "source_column": SOURCE_COLUMN,
        }
    ]
    manifest = pd.DataFrame(rows)
    manifest.to_csv(output_dir / "flc_database_all_records_manifest.csv", index=False)
    return manifest


def _write_report(
    output_dir: Path,
    master_index_path: Path,
    record_summary: pd.DataFrame,
    component_data: pd.DataFrame,
    plot_data: pd.DataFrame,
    manifest: pd.DataFrame,
) -> None:
    records_plotted = int(plot_data["RecordID"].nunique())
    missing_records = len(record_summary) - records_plotted
    component_valid = len(plot_data)
    component_total = len(component_data)
    tectonic_counts = (
        plot_data.groupby("TectonicType", dropna=False)
        .agg(components_plotted=("component", "size"), records_plotted=("RecordID", "nunique"))
        .reset_index()
    )
    flc_values = plot_data["f_lc_database_hz"]
    lines = [
        "# f_lc de base de datos vs Mw — todos los registros",
        "",
        "## Insumos",
        f"- Índice maestro: `{_relative(master_index_path)}`.",
        f"- Columna fuente de `f_lc`: `{SOURCE_COLUMN}`.",
        "",
        "## Criterio",
        "- Un punto por componente N/E/Z de cada registro.",
        "- No se usa mediana ni otra agregación para la figura principal.",
        "- El jitter se aplica solo a la coordenada visual `Mw_plot`; `Mw` exacto queda en CSV.",
        "",
        "## Resultados",
        f"- Registros totales leídos: {len(record_summary)}.",
        f"- Registros con al menos un componente graficado: {records_plotted}.",
        f"- Registros omitidos por `Mw`/`f_lc` no graficable: {missing_records}.",
        f"- Componentes graficados: {component_valid}/{component_total}.",
        f"- Rango `f_lc` por componente: {flc_values.min():.4g}–{flc_values.max():.4g} Hz.",
        f"- Mediana global de `f_lc`: {flc_values.median():.4g} Hz.",
        "",
        "## Conteos por tipo tectónico",
        "",
        tectonic_counts.to_markdown(index=False),
        "",
        "## Manifest",
        "",
        manifest.to_markdown(index=False),
        "",
    ]
    (output_dir / "flc_database_all_records_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_readme(
    output_dir: Path,
    record_summary: pd.DataFrame,
    component_data: pd.DataFrame,
    plot_data: pd.DataFrame,
) -> None:
    lines = [
        "# Output 27 — f_lc de base de datos vs Mw",
        "",
        f"Gráfico de `f_lc` de base de datos para {len(plot_data)} componentes graficables de {len(record_summary)} registros del índice maestro.",
        "",
        "## Contenido",
        "- `database_flc_record_summary.csv`: resumen por registro con valores N/E/Z y mediana/min/max.",
        "- `database_flc_components_long.csv`: tabla larga por componente.",
        "- `figures/png/` y `figures/pdf/`: figura exportada.",
        "- `figures/csv/`: datos exactos usados por la figura.",
        "- `flc_database_all_records_manifest.csv`: índice de figura.",
        "- `flc_database_all_records_report.md`: reporte breve de criterios y conteos.",
        "",
        "## Notas",
        f"- La fuente es `{SOURCE_COLUMN}` de `data/index/master_record_index.csv`.",
        "- La figura usa un punto por componente N/E/Z; no usa mediana por registro.",
        "- La figura usa escala logarítmica en `f_lc` para preservar valores bajos y altos.",
        "- La coordenada `Mw_plot` incluye jitter visual; `Mw` conserva el valor exacto.",
        f"- La tabla larga contiene {len(component_data)} filas componente-registro.",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _positive_values(values: Any) -> np.ndarray:
    numeric = np.array([_safe_float(value) for value in values], dtype=float)
    return numeric[np.isfinite(numeric) & (numeric > 0.0)]


def _nanmedian(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) else float("nan")


def _nanmin(values: np.ndarray) -> float:
    return float(np.min(values)) if len(values) else float("nan")


def _nanmax(values: np.ndarray) -> float:
    return float(np.max(values)) if len(values) else float("nan")


def _safe_float(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return float("nan")
    return number if math.isfinite(number) else float("nan")


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
