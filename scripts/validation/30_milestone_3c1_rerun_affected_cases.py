"""Milestone 3C.1 — Re-run cases afectados with corrections appliesdas.

Compare the results before (hito3b pilot) and after (corrected code) for:
- 7 cases algorithm_espectral  (Bug 1: Tm freq range)
- 19 cases integracion_vel_dis (Bug 2: zero-based time in baseline)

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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from filtering_effect.config import load_project_config
from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.io.h5_reader import get_h5_record_summary, read_all_available_signals
from filtering_effect.processing.intensities import compute_intensity_set
from filtering_effect.processing.response_spectra import compute_pseudo_spectral_acceleration
from filtering_effect.replication.database_replication_comparison import build_lag_corrected_candidate_from_arrays
from filtering_effect.replication.flatfile_intensity_mapping import (
    compare_record_intensities,
    extract_flatfile_intensities_for_record,
)

GRAVITY_SI = 9.80665  # m/s² — canonical flow always operates in SI units
COMPONENTS = ["N", "E", "Z"]

AFFECTED_RECORDS = {
    "algorithm_espectral": [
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

        signals = read_all_available_signals(h5_path, h5_config=h5_config)

        # Filter/window metadata from master_record_index (suffix _h5)
        master_row = master_df[master_df["RecordID"].astype(str) == record_id]
        master_row = master_row.iloc[0] if not master_row.empty else pd.Series(dtype=object)
        noise_start = _safe_float(master_row.get("NoiseStart_h5"))

        recomputed_data: dict = {}
        if flatfile_tn is not None:
            recomputed_data["Tn"] = np.array(flatfile_tn)

        components_ok = 0
        for comp in COMPONENTS:
            raw_key = f"raw_{comp}_acc"
            ref_key = f"processed_{comp}_acc"
            if raw_key not in signals or ref_key not in signals:
                continue

            flc = _safe_float(master_row.get(f"f_lc_{comp}_h5"))
            fhc = _safe_float(master_row.get(f"f_hc_{comp}_h5"))

            try:
                raw_vals = np.asarray(signals[raw_key]["values"], dtype=float)
                ref_vals = np.asarray(signals[ref_key]["values"], dtype=float)
                raw_absmax = float(np.abs(raw_vals).max()) if raw_vals.size else 0.0
                ref_absmax = float(np.abs(ref_vals).max()) if ref_vals.size else 1.0
                ratio_raw_ref = raw_absmax / ref_absmax if ref_absmax > 0 else 1.0
                flat_pga_comp = float(flatfile_data.get(f"PGA_{comp}") or 0.0)
                # Three cases: g (ratio<<1), m/s² or cm/s² (use flatfile PGA comparison)
                if ratio_raw_ref < 0.05:
                    raw_acc = raw_vals * GRAVITY_SI   # g → m/s²
                elif ref_absmax > 0 and flat_pga_comp > 0:
                    rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
                    rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
                    if rel_mps2 < rel_cmps2:
                        raw_acc = raw_vals             # already m/s²
                    else:
                        raw_acc = raw_vals / 100.0     # cm/s² → m/s²
                else:
                    raw_acc = raw_vals / 100.0         # fallback cm/s²
                # Processed signal: same unit determination
                if ref_absmax > 0 and flat_pga_comp > 0:
                    rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
                    rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
                    ref_acc = ref_vals if rel_mps2 < rel_cmps2 else ref_vals / 100.0
                else:
                    ref_acc = ref_vals / 100.0
                candidate, cand_status = build_lag_corrected_candidate_from_arrays(
                    signals[raw_key]["time"],
                    raw_acc,
                    signals[ref_key]["time"],
                    ref_acc,
                    noise_start=noise_start, flc=flc, fhc=fhc, config=config,
                )
            except Exception as exc:
                print(f"  {comp}: canonical processing error: {exc}")
                continue

            if not candidate:
                print(f"  {comp}: candidate failed ({cand_status})")
                continue

            try:
                intensities = compute_intensity_set(
                    time=candidate["time"],
                    acc=candidate["acc"],
                    vel=candidate["vel"],
                    dis=candidate["dis"],
                    gravity=GRAVITY_SI,
                )
            except Exception as exc:
                print(f"  {comp}: intensity error: {exc}")
                continue

            # Canonical units: acc in m/s², vel in m/s → convert to flatfile units
            recomputed_data[f"PGA_{comp}"] = intensities.pga / GRAVITY_SI
            recomputed_data[f"PGV_{comp}"] = (intensities.pgv * 100.0) if intensities.pgv is not None else -999.0
            recomputed_data[f"CAV_{comp}"] = intensities.cav
            recomputed_data[f"Tm_{comp}"] = intensities.mean_period if intensities.mean_period is not None else -999.0

            if flatfile_tn is not None and len(flatfile_tn) > 0:
                try:
                    psa = compute_pseudo_spectral_acceleration(
                        time=candidate["time"],
                        acc=candidate["acc"],
                        periods=np.array(flatfile_tn),
                        damping=0.05,
                    )
                    recomputed_data[f"PSa_{comp}"] = np.asarray(psa) / GRAVITY_SI
                except Exception:
                    pass

            components_ok += 1

        # All values already in flatfile units — conversion factors are all 1.0
        conversion = {f"PGA_{c}": 1.0 for c in COMPONENTS}
        conversion.update({f"PSa_{c}": 1.0 for c in COMPONENTS})
        conversion.update({f"PGV_{c}": 1.0 for c in COMPONENTS})
        conversion.update({f"CAV_{c}": 1.0 for c in COMPONENTS})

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
            "unit_scale": 1.0,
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

            icon = "OK" if after_error < before_error else "??"
            print(f"  {key}: before={before_error:.1f}% -> after={after_error:.1f}% {icon}")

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
