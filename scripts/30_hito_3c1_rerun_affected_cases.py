"""Hito 3C.1 — Re-ejecutar casos afectados con correcciones aplicadas.

Compara los resultados antes (hito3b pilot) y después (código corregido) para:
- 7 casos algoritmo_espectral  (Bug 1: Tm freq range)
- 19 casos integracion_vel_dis (Bug 2: zero-based time en baseline)

Outputs:
  outputs/16_hito_3c1_targeted_fixes/hito3c1_rerun_manifest.csv
  outputs/16_hito_3c1_targeted_fixes/hito3c1_before_after_comparison.csv
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from efecto_filtrado.config import load_project_config
from efecto_filtrado.io.flatfiles import load_all_flatfiles
from efecto_filtrado.io.h5_reader import get_h5_record_summary, read_all_available_signals
from efecto_filtrado.processing.intensities import compute_intensity_set
from efecto_filtrado.processing.process_bastias_single import process_component_bastias
from efecto_filtrado.processing.response_spectra import compute_pseudo_spectral_acceleration
from efecto_filtrado.replication.flatfile_intensity_mapping import (
    compare_record_intensities,
    extract_flatfile_intensities_for_record,
)

GRAVITY_CMS2 = 980.665
COMPONENTS = ["N", "E", "Z"]

AFFECTED_RECORDS = {
    "algoritmo_espectral": [
        ("chRID000002", ["Z", "E", "N"]),
        ("chRID000145", ["Z"]),
        ("chRID000216", ["Z"]),
        ("chRID000064", ["Z"]),
        ("chRID000089", ["E"]),
    ],
    "integracion_vel_dis": [
        ("chRID000250", ["Z", "N", "E"]),
        ("chRID000016", ["E", "Z"]),
        ("chRID000059", ["Z"]),
        ("chRID000007", ["Z"]),
        ("chRID000028", ["Z"]),
        ("chRID000023", ["N"]),
        ("chRID000004", ["Z", "N"]),
        ("chRID000214", ["Z"]),
        ("chRID000064", ["N"]),
        ("chRID000006", ["N", "Z", "E"]),
        ("chRID000089", ["E"]),
        ("chRID000208", ["N", "Z"]),
        ("chRID000019", ["N"]),
    ],
}

ALL_AFFECTED: dict[str, list[str]] = {}
for cat, pairs in AFFECTED_RECORDS.items():
    for record_id, comps in pairs:
        if record_id not in ALL_AFFECTED:
            ALL_AFFECTED[record_id] = []
        for c in comps:
            if c not in ALL_AFFECTED[record_id]:
                ALL_AFFECTED[record_id].append(c)


def _load_config() -> dict:
    config = load_project_config(
        paths_yaml=PROJECT_ROOT / "config/paths.yaml",
        processing_yaml=PROJECT_ROOT / "config/processing_bastias.yaml",
        selection_yaml=PROJECT_ROOT / "config/selection.yaml",
        defaults_yaml=PROJECT_ROOT / "config/defaults.yaml",
        structural_yaml=PROJECT_ROOT / "config/structural_response.yaml",
        logging_yaml=PROJECT_ROOT / "config/logging.yaml",
    )
    ref_path = PROJECT_ROOT / "outputs/08_database_replication_comparison/effective_config.yaml"
    with open(ref_path) as f:
        ref_cfg = yaml.safe_load(f)
    config["processing"] = ref_cfg.get("processing", config["processing"])
    config["processing"]["use_database_time_common"] = True
    return config


def _get_h5_path(record_id: str, master_df: pd.DataFrame) -> Path | None:
    row = master_df[master_df["RecordID"].astype(str) == record_id]
    if row.empty:
        return None
    p = Path(str(row.iloc[0]["h5_path"]))
    if not p.exists():
        alt = PROJECT_ROOT / "data" / "h5" / p.name
        return alt if alt.exists() else None
    return p


def _safe_float(val) -> float:
    try:
        v = float(val)
        return v if not np.isnan(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _build_before_lookup(pilot_csv: Path) -> dict[tuple[str, str, str], float]:
    """Load hito3b pilot comparison: key=(RecordID, intensity_key, component) → error_pct."""
    df = pd.read_csv(pilot_csv, low_memory=False)
    lookup: dict[tuple[str, str, str], float] = {}
    for _, row in df.iterrows():
        key = (str(row["RecordID"]), str(row["intensity_key"]), str(row["component"]))
        lookup[key] = _safe_float(row.get("error_pct"))
    return lookup


def main() -> None:
    out_dir = PROJECT_ROOT / "outputs/16_hito_3c1_targeted_fixes"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = _load_config()
    master_df = pd.read_csv(PROJECT_ROOT / "data/index/master_record_index.csv", low_memory=False)
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_records = flatfiles["records"]
    flat_lookup = {str(r.RecordID): r for r in flat_records.itertuples(index=False)}

    pilot_csv = PROJECT_ROOT / "outputs/14_hito_3b_pilot_100_records/hito3b_intensity_comparison_all.csv"
    before_lookup = _build_before_lookup(pilot_csv)

    h5_config = {
        **config.get("defaults", {}).get("h5", {}),
        "component_labels": COMPONENTS,
        "signal_units_assumed": {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    }

    gravity = GRAVITY_CMS2

    manifest_rows: list[dict] = []
    comparison_rows: list[dict] = []

    for record_id, affected_comps in ALL_AFFECTED.items():
        print(f"\n{record_id} (components: {affected_comps})")
        t0 = time.monotonic()

        h5_path = _get_h5_path(record_id, master_df)
        if h5_path is None:
            print(f"  SKIP: H5 not found")
            manifest_rows.append({"RecordID": record_id, "status": "SKIP_H5_NOT_FOUND", "elapsed_s": 0})
            continue

        flat_row = flat_lookup.get(record_id)
        if flat_row is None:
            print(f"  SKIP: not in flatfile")
            manifest_rows.append({"RecordID": record_id, "status": "SKIP_NOT_IN_FLATFILE", "elapsed_s": 0})
            continue

        flatfile_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict()))
        flatfile_tn = flatfile_data.get("Tn")

        summary = get_h5_record_summary(h5_path, h5_config=h5_config)
        signals = read_all_available_signals(h5_path, h5_config=h5_config)

        recomputed_data: dict = {}
        if flatfile_tn is not None:
            recomputed_data["Tn"] = np.array(flatfile_tn)

        components_ok = 0
        for comp in COMPONENTS:
            raw_key = f"raw_{comp}_acc"
            proc_key = f"processed_{comp}_acc"
            if raw_key not in signals:
                continue

            metadata = dict(summary["metadata"])
            if proc_key in signals:
                metadata["database_processed_time"] = signals[proc_key]["time"]
                metadata["database_processed_acc"] = signals[proc_key]["values"]

            result = process_component_bastias(
                signals[raw_key]["time"],
                signals[raw_key]["values"],
                comp,
                metadata,
                config,
            )
            if result.status != "OK" or result.acc_corrected.size == 0:
                continue
            if result.vel_corrected.size == 0 or result.disp_corrected.size == 0:
                continue

            try:
                intensities = compute_intensity_set(
                    time=result.time,
                    acc=result.acc_corrected,
                    vel=result.vel_corrected,
                    dis=result.disp_corrected,
                    gravity=gravity / 100.0,
                )
            except Exception as exc:
                print(f"  {comp}: intensity error: {exc}")
                continue

            recomputed_data[f"PGA_{comp}"] = intensities.pga
            recomputed_data[f"PGV_{comp}"] = intensities.pgv if intensities.pgv is not None else -999.0
            recomputed_data[f"CAV_{comp}"] = intensities.cav
            recomputed_data[f"Tm_{comp}"] = (
                intensities.mean_period if intensities.mean_period is not None else -999.0
            )

            if flatfile_tn is not None and len(flatfile_tn) > 0:
                try:
                    psa = compute_pseudo_spectral_acceleration(
                        time=result.time,
                        acc=result.acc_corrected,
                        periods=np.array(flatfile_tn),
                        damping=0.05,
                    )
                    recomputed_data[f"PSa_{comp}"] = psa
                except Exception:
                    pass

            components_ok += 1

        # Auto unit scale
        unit_scale = 1.0
        pga_n_flat = _safe_float(flatfile_data.get("PGA_N"))
        if pga_n_flat > 0 and "PGA_N" in recomputed_data:
            pga_recomp_g = recomputed_data["PGA_N"] / gravity
            if pga_recomp_g > 0 and (pga_recomp_g / pga_n_flat) < 0.1:
                unit_scale = 100.0

        conversion = {f"PGA_{c}": unit_scale / gravity for c in COMPONENTS}
        conversion.update({f"PSa_{c}": unit_scale / gravity for c in COMPONENTS})
        conversion.update({f"PGV_{c}": unit_scale for c in COMPONENTS})
        conversion.update({f"CAV_{c}": unit_scale / 100.0 for c in COMPONENTS})

        elapsed = time.monotonic() - t0

        try:
            comparison = compare_record_intensities(recomputed_data, flatfile_data, conversion)
        except Exception as exc:
            print(f"  comparison error: {exc}")
            manifest_rows.append({"RecordID": record_id, "status": "FAILED_COMPARISON",
                                   "elapsed_s": elapsed, "components_ok": components_ok})
            continue

        manifest_rows.append({
            "RecordID": record_id,
            "status": "OK",
            "elapsed_s": round(elapsed, 2),
            "components_ok": components_ok,
            "unit_scale": unit_scale,
        })

        for key, metrics in comparison.items():
            if not isinstance(metrics, dict) or "error_pct" not in metrics:
                continue
            comp_part = key.split("_")[-1] if "_" in key else ""
            if comp_part not in affected_comps:
                continue

            before_key = (record_id, key, comp_part)
            before_error = before_lookup.get(before_key, float("nan"))
            after_error = _safe_float(metrics.get("error_pct"))

            # Determine which fix applies
            if key.startswith("Tm_"):
                fix_tag = "Bug1_Tm_freq_range"
            elif key.startswith(("PGV_", "PGD_")):
                fix_tag = "Bug2_baseline_zero_based_time"
            else:
                fix_tag = "general"

            comparison_rows.append({
                "RecordID": record_id,
                "intensity_key": key,
                "component": comp_part,
                "fix_tag": fix_tag,
                "flatfile_value": metrics.get("flatfile"),
                "after_recomputed_converted": metrics.get("recomputed_converted"),
                "after_error_pct": after_error,
                "before_error_pct": before_error,
                "improvement_pct_pts": _safe_float(before_error) - after_error
                    if not np.isnan(_safe_float(before_error)) and not np.isnan(after_error)
                    else float("nan"),
            })

            icon = "✓" if after_error < before_error else "?"
            print(f"  {key}: before={before_error:.1f}% → after={after_error:.1f}% {icon}")

    manifest_df = pd.DataFrame(manifest_rows)
    comparison_df = pd.DataFrame(comparison_rows)

    manifest_df.to_csv(out_dir / "hito3c1_rerun_manifest.csv", index=False)
    comparison_df.to_csv(out_dir / "hito3c1_before_after_comparison.csv", index=False)

    print(f"\nManifest: {out_dir/'hito3c1_rerun_manifest.csv'}")
    print(f"Comparison: {out_dir/'hito3c1_before_after_comparison.csv'}")

    if not comparison_df.empty:
        print("\n=== Summary by fix_tag ===")
        for tag in comparison_df["fix_tag"].unique():
            sub = comparison_df[comparison_df["fix_tag"] == tag]
            print(f"\n  {tag}:")
            print(f"    N cases: {len(sub)}")
            print(f"    Before error mean: {sub['before_error_pct'].mean():.1f}%")
            print(f"    After error mean:  {sub['after_error_pct'].mean():.1f}%")
            print(f"    Improvement:       {sub['improvement_pct_pts'].mean():.1f} pct pts")


if __name__ == "__main__":
    main()
