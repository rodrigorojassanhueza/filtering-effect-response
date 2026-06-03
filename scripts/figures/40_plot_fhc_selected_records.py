"""Plot f_hc summaries for the selected Milestone 3E.1 records."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts


CUTOFFS_DEFAULT = PROJECT_ROOT / "outputs" / "19_hito_3e_validation_closure" / "hito3e_visual_check_cutoffs.csv"
OUTPUT_DIR_DEFAULT = PROJECT_ROOT / "outputs" / "23_hito_3e1_fhc_selected_record_figures"
FIGURE_BASENAME_H5_MW = "fig_fhc_h5_vs_mw_selected_records"
FIGURE_BASENAME_OURS_H5 = "fig_fhc_ours_vs_h5_selected_records"
TECTONIC_STYLES = {
    "Interface": {"color": "#1f77b4", "marker": "o"},
    "Inslab": {"color": "#d62728", "marker": "s"},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cutoffs", type=Path, default=CUTOFFS_DEFAULT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR_DEFAULT)
    parser.add_argument("--mw-jitter", type=float, default=0.015)
    add_config_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config_from_args(args)
    cutoffs_path = _project_path(args.cutoffs)
    output_dir = _project_path(args.output_dir)
    dirs = _make_output_dirs(output_dir)

    cutoffs = _load_cutoffs(cutoffs_path)
    record_summary = _build_record_summary(cutoffs)
    h5_plot_data = _build_h5_magnitudee_plot_data(record_summary, args.mw_jitter)
    pair_plot_data = _build_ours_h5_pair_plot_data(cutoffs)

    record_summary.to_csv(output_dir / "hito3e1_record_fhc_summary.csv", index=False)
    h5_plot_data.to_csv(dirs["csv"] / f"{FIGURE_BASENAME_H5_MW}.csv", index=False)
    pair_plot_data.to_csv(dirs["csv"] / f"{FIGURE_BASENAME_OURS_H5}.csv", index=False)

    h5_paths = _plot_h5_fhc_vs_magnitudee(h5_plot_data, dirs, args.mw_jitter)
    pair_paths = _plot_ours_vs_h5_fhc(pair_plot_data, dirs, total_components=len(cutoffs))
    manifest = _write_manifest(output_dir, h5_paths, pair_paths, h5_plot_data, pair_plot_data, len(record_summary))
    _write_report(output_dir, cutoffs_path, record_summary, h5_plot_data, pair_plot_data, manifest)
    _write_readme(output_dir, record_summary, pair_plot_data)
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=output_dir,
        records_processed=len(record_summary),
        input_paths=[cutoffs_path],
    )
    print(f"Done. Figures written to: {output_dir / 'figures'}")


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


def _load_cutoffs(cutoffs_path: Path) -> pd.DataFrame:
    cutoffs = pd.read_csv(cutoffs_path)
    required = {
        "RecordID",
        "component",
        "selection_rank",
        "EventDate",
        "StationID",
        "Mw",
        "TectonicType",
        "f_hc_h5_hz",
        "f_hc_ours_hz",
        "f_hc_ours_source",
    }
    missing = sorted(required.difference(cutoffs.columns))
    if missing:
        raise ValueError(f"Missing required cutoff columns: {missing}")
    for column in ["selection_rank", "Mw", "f_hc_h5_hz", "f_hc_ours_hz"]:
        cutoffs[column] = pd.to_numeric(cutoffs[column], errors="coerce")
    return cutoffs.sort_values(["selection_rank", "RecordID", "component"]).reset_index(drop=True)


def _build_record_summary(cutoffs: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for record_id, group in cutoffs.groupby("RecordID", sort=False):
        group = group.sort_values("component")
        metadata = group.iloc[0]
        h5_values = _positive_values(group["f_hc_h5_hz"])
        own_values = _positive_values(group["f_hc_ours_hz"])
        h5_pair_group = group[
            group["f_hc_h5_hz"].notna()
            & group["f_hc_ours_hz"].notna()
            & (group["f_hc_h5_hz"] > 0.0)
            & (group["f_hc_ours_hz"] > 0.0)
        ].copy()
        paired_h5_values = _positive_values(h5_pair_group["f_hc_h5_hz"])
        paired_own_values = _positive_values(h5_pair_group["f_hc_ours_hz"])
        h5_pair_median = _nanmedian(paired_h5_values)
        own_pair_median = _nanmedian(paired_own_values)
        rows.append(
            {
                "selection_rank": int(metadata["selection_rank"]) if pd.notna(metadata["selection_rank"]) else np.nan,
                "RecordID": record_id,
                "EventDate": metadata["EventDate"],
                "StationID": metadata["StationID"],
                "Mw": float(metadata["Mw"]) if pd.notna(metadata["Mw"]) else np.nan,
                "TectonicType": metadata["TectonicType"],
                "components_available": _join_values(group["component"]),
                "component_count": int(group["component"].nunique()),
                "f_hc_h5_median_hz": _nanmedian(h5_values),
                "f_hc_h5_min_hz": _nanmin(h5_values),
                "f_hc_h5_max_hz": _nanmax(h5_values),
                "f_hc_h5_component_count": int(len(h5_values)),
                "f_hc_ours_median_hz": _nanmedian(own_values),
                "f_hc_ours_min_hz": _nanmin(own_values),
                "f_hc_ours_max_hz": _nanmax(own_values),
                "f_hc_ours_component_count": int(len(own_values)),
                "f_hc_ours_sources": _join_values(group["f_hc_ours_source"]),
                "paired_component_count": int(h5_pair_group["component"].nunique()),
                "f_hc_h5_median_on_paired_components_hz": h5_pair_median,
                "f_hc_ours_median_on_paired_components_hz": own_pair_median,
                "f_hc_ours_over_h5_ratio": _safe_ratio(own_pair_median, h5_pair_median),
                "f_hc_ours_minus_h5_hz": _safe_diff(own_pair_median, h5_pair_median),
                "pair_status": "OK" if len(paired_own_values) else "NO_FHC_PAIR",
            }
        )
    return pd.DataFrame(rows).sort_values("selection_rank").reset_index(drop=True)


def _positive_values(series: pd.Series) -> np.ndarray:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return values[np.isfinite(values) & (values > 0.0)]


def _nanmedian(values: np.ndarray) -> float:
    return float(np.median(values)) if len(values) else float("nan")


def _nanmin(values: np.ndarray) -> float:
    return float(np.min(values)) if len(values) else float("nan")


def _nanmax(values: np.ndarray) -> float:
    return float(np.max(values)) if len(values) else float("nan")


def _safe_ratio(numerator: float, denominator: float) -> float:
    if not np.isfinite(numerator) or not np.isfinite(denominator) or denominator <= 0.0:
        return float("nan")
    return float(numerator / denominator)


def _safe_diff(left: float, right: float) -> float:
    if not np.isfinite(left) or not np.isfinite(right):
        return float("nan")
    return float(left - right)


def _join_values(values: pd.Series) -> str:
    items = [str(value) for value in values.dropna().unique()]
    return ";".join(items)


def _build_h5_magnitudee_plot_data(record_summary: pd.DataFrame, jitter: float) -> pd.DataFrame:
    columns = [
        "selection_rank",
        "RecordID",
        "EventDate",
        "StationID",
        "Mw",
        "TectonicType",
        "f_hc_h5_median_hz",
        "f_hc_h5_min_hz",
        "f_hc_h5_max_hz",
        "f_hc_h5_component_count",
    ]
    plot_data = record_summary[columns].copy()
    plot_data["Mw_plot"] = plot_data["Mw"]
    for _, indexes in plot_data.groupby("Mw", dropna=False).groups.items():
        ordered = plot_data.loc[indexes].sort_values("selection_rank").index
        if len(ordered) > 1 and jitter > 0.0:
            offsets = np.linspace(-jitter, jitter, len(ordered))
            plot_data.loc[ordered, "Mw_plot"] = plot_data.loc[ordered, "Mw"].to_numpy(dtype=float) + offsets
    return plot_data.sort_values("selection_rank").reset_index(drop=True)


def _build_ours_h5_pair_plot_data(cutoffs: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "selection_rank",
        "RecordID",
        "component",
        "EventDate",
        "StationID",
        "Mw",
        "TectonicType",
        "f_hc_h5_hz",
        "f_hc_ours_hz",
        "f_hc_ours_source",
        "own_cutoff_status",
    ]
    mask = (
        cutoffs["f_hc_h5_hz"].notna()
        & cutoffs["f_hc_ours_hz"].notna()
        & (cutoffs["f_hc_h5_hz"] > 0.0)
        & (cutoffs["f_hc_ours_hz"] > 0.0)
    )
    plot_data = cutoffs.loc[mask, columns].copy()
    plot_data["f_hc_ours_over_h5_ratio"] = plot_data["f_hc_ours_hz"] / plot_data["f_hc_h5_hz"]
    plot_data["f_hc_ours_minus_h5_hz"] = plot_data["f_hc_ours_hz"] - plot_data["f_hc_h5_hz"]
    return plot_data.sort_values("selection_rank").reset_index(drop=True)


def _plot_h5_fhc_vs_magnitudee(plot_data: pd.DataFrame, dirs: dict[str, Path], jitter: float) -> dict[str, Path]:
    fig, ax = plt.subplots(figsize=(8.2, 5.2))
    for tectonic_type, group in plot_data.groupby("TectonicType", sort=True):
        style = TECTONIC_STYLES.get(str(tectonic_type), {"color": "#7f7f7f", "marker": "o"})
        ax.scatter(
            group["Mw_plot"],
            group["f_hc_h5_median_hz"],
            s=46,
            alpha=0.82,
            edgecolor="white",
            linewidth=0.45,
            label=f"{tectonic_type} (n={len(group)})",
            **style,
        )
    ax.set_yscale("log")
    ax.set_xlabel(f"Mw (jitter visual ±{jitter:g}; valor exact in CSV)")
    ax.set_ylabel("f_hc H5 by record [Hz], median N/E/Z")
    ax.set_title(f"f_hc H5 vs magnitude, {len(plot_data)} records selected")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=True, fontsize=8)
    fig.tight_layout()
    return _save_figure(fig, dirs, FIGURE_BASENAME_H5_MW)


def _plot_ours_vs_h5_fhc(plot_data: pd.DataFrame, dirs: dict[str, Path], *, total_components: int) -> dict[str, Path]:
    fig, ax = plt.subplots(figsize=(6.6, 6.1))
    valid_values = pd.concat(
        [
            plot_data["f_hc_h5_hz"],
            plot_data["f_hc_ours_hz"],
        ],
        ignore_index=True,
    )
    positive = valid_values[np.isfinite(valid_values) & (valid_values > 0.0)]
    axis_min = float(positive.min() * 0.75)
    axis_max = float(positive.max() * 1.35)
    line = np.logspace(np.log10(axis_min), np.log10(axis_max), 200)
    ax.plot(line, line, color="#222222", linewidth=1.2, label="1:1")
    ax.plot(line, 2.0 * line, color="#888888", linewidth=0.8, linestyle="--", alpha=0.7, label="×2 / ×0.5")
    ax.plot(line, 0.5 * line, color="#888888", linewidth=0.8, linestyle="--", alpha=0.7)
    for tectonic_type, group in plot_data.groupby("TectonicType", sort=True):
        style = TECTONIC_STYLES.get(str(tectonic_type), {"color": "#7f7f7f", "marker": "o"})
        ax.scatter(
            group["f_hc_h5_hz"],
            group["f_hc_ours_hz"],
            s=48,
            alpha=0.84,
            edgecolor="white",
            linewidth=0.45,
            label=f"{tectonic_type} (components n={len(group)})",
            **style,
        )
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(axis_min, axis_max)
    ax.set_ylim(axis_min, axis_max)
    ax.set_xlabel("f_hc H5 [Hz], component")
    ax.set_ylabel("f_hc own [Hz], component")
    ax.set_title("f_hc own vs f_hc H5, components selected")
    ax.grid(True, which="both", linestyle=":", linewidth=0.6, alpha=0.45)
    ax.legend(frameon=True, fontsize=8, loc="upper left")
    ax.text(
        0.98,
        0.02,
        f"n={len(plot_data)} pares component\n{total_components - len(plot_data)} without plottable pair",
        transform=ax.transAxes,
        fontsize=8,
        va="bottom",
        ha="right",
        bbox={"boxstyle": "round,pad=0.25", "facecolor": "white", "edgecolor": "#cccccc", "alpha": 0.9},
    )
    fig.tight_layout()
    return _save_figure(fig, dirs, FIGURE_BASENAME_OURS_H5)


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
    h5_paths: dict[str, Path],
    pair_paths: dict[str, Path],
    h5_plot_data: pd.DataFrame,
    pair_plot_data: pd.DataFrame,
    total_records: int,
) -> pd.DataFrame:
    rows = [
        {
            "figure_id": FIGURE_BASENAME_H5_MW,
            "title": "f_hc H5 vs magnitude",
            "png_path": _relative(h5_paths["png"]),
            "pdf_path": _relative(h5_paths["pdf"]),
            "csv_path": _relative(output_dir / "figures" / "csv" / f"{FIGURE_BASENAME_H5_MW}.csv"),
            "records_plotted": len(h5_plot_data),
            "records_total": total_records,
            "notes": "Un punto by record; f_hc H5 es median N/E/Z.",
        },
        {
            "figure_id": FIGURE_BASENAME_OURS_H5,
            "title": "f_hc mio vs f_hc H5",
            "png_path": _relative(pair_paths["png"]),
            "pdf_path": _relative(pair_paths["pdf"]),
            "csv_path": _relative(output_dir / "figures" / "csv" / f"{FIGURE_BASENAME_OURS_H5}.csv"),
            "records_plotted": int(pair_plot_data["RecordID"].nunique()),
            "records_total": total_records,
            "components_plotted": len(pair_plot_data),
            "components_total": int(total_records * 3),
            "notes": "One point per component with H5 and own-computation values.",
        },
    ]
    manifest = pd.DataFrame(rows)
    manifest.to_csv(output_dir / "hito3e1_fhc_figure_manifest.csv", index=False)
    return manifest


def _write_report(
    output_dir: Path,
    cutoffs_path: Path,
    record_summary: pd.DataFrame,
    h5_plot_data: pd.DataFrame,
    pair_plot_data: pd.DataFrame,
    manifest: pd.DataFrame,
) -> None:
    total_components = int(record_summary["component_count"].sum())
    missing_component_pairs = total_components - len(pair_plot_data)
    h5_multi = int((record_summary["f_hc_h5_min_hz"] != record_summary["f_hc_h5_max_hz"]).sum())
    own_multi = int((record_summary["f_hc_ours_min_hz"] != record_summary["f_hc_ours_max_hz"]).sum())
    ratio = pair_plot_data["f_hc_ours_over_h5_ratio"].replace([np.inf, -np.inf], np.nan).dropna()
    median_ratio = float(ratio.median()) if len(ratio) else float("nan")
    lines = [
        "# Figures f_hc for records selected",
        "",
        "## Insumos",
        f"- Cutoffs source: `{_relative(cutoffs_path)}`.",
        f"- Records resumidos: {len(record_summary)}.",
        "",
        "## Criterion of aggregation",
        "- H5 vs magnitude keeps un punto by record and resume `f_hc H5` como median of components N/E/Z.",
        "- Own vs H5 usa un punto by component, without resumir N/E/Z.",
        "- Do not filtra by `own_cutoff_status`, because `f_hc` own is available for todos the components como `0.8_nyquist`.",
        "",
        "## Results",
        f"- Figure H5 vs magnitude: {len(h5_plot_data)} puntos.",
        f"- Figure own vs H5: {len(pair_plot_data)} components; {missing_component_pairs} components without plottable pair.",
        f"- Records with variation of `f_hc H5` between components: {h5_multi}.",
        f"- Records with variation of `f_hc own` between components: {own_multi}.",
        f"- Median of ratio `f_hc_mio / f_hc_H5` in components plotted: {median_ratio:.3g}.",
        "",
        "## Manifest",
        "",
        manifest.to_markdown(index=False),
        "",
    ]
    (output_dir / "hito3e1_fhc_figures_report.md").write_text("\n".join(lines), encoding="utf-8")


def _write_readme(output_dir: Path, record_summary: pd.DataFrame, pair_plot_data: pd.DataFrame) -> None:
    lines = [
        "# Output 23 — Figures f_hc records selected",
        "",
        f"Plots for the {len(record_summary)} records selected in `outputs/19_hito_3e_validation_closure/`.",
        "",
        "## Contenido",
        "- `hito3e1_record_fhc_summary.csv`: summary by record with median/min/max by components.",
        "- `figures/png/` and `figures/pdf/`: figures exportadas.",
        "- `figures/csv/`: data exacts used by cada figure.",
        "- `hito3e1_fhc_figure_manifest.csv`: index of figures.",
        "- `hito3e1_fhc_figures_report.md`: brief report of criteria and counts.",
        "",
        "## Notas",
        f"- H5 vs Mw contains {len(record_summary)} puntos, uno by record.",
        f"- Own vs H5 contains {len(pair_plot_data)} puntos component to component.",
        "- The summary record-level keeps median/min/max for auditar scatter interna.",
        "",
    ]
    (output_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve())).replace("\\", "/")
    except ValueError:
        return str(path)


if __name__ == "__main__":
    main()
