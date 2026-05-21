"""Hito 3C.1 — Verificación diagnóstica: restricción de frecuencias para Tm.

Muestra que sin límites de frecuencia (antes) el Tm se sobreestima vs flatfile,
y con freq_min=0.25, freq_max=25.0 Hz (Rathje et al. 2004) se corrige.

Outputs: outputs/16_hito_3c1_targeted_fixes/hito3c1_tm_formula_diagnosis.csv
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from efecto_filtrado.io.flatfiles import load_all_flatfiles
from efecto_filtrado.io.h5_reader import read_all_available_signals, get_h5_record_summary
from efecto_filtrado.processing.process_bastias_single import process_component_bastias
from efecto_filtrado.processing.intensities import compute_mean_period
from efecto_filtrado.config import load_project_config

GRAVITY_CMS2 = 980.665
COMPONENTS = ["N", "E", "Z"]

# Records classified as algoritmo_espectral in hito3c
ALGORITMO_ESPECTRAL_RECORDS = [
    ("chRID000002", ["Z", "E", "N"]),
    ("chRID000145", ["Z"]),
    ("chRID000216", ["Z"]),
    ("chRID000064", ["Z"]),
    ("chRID000089", ["E"]),
]

FREQ_RANGES = [
    ("no_limit", None, None),
    ("0.10_25Hz", 0.10, 25.0),
    ("0.25_25Hz", 0.25, 25.0),
    ("0.25_50Hz", 0.25, 50.0),
]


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


def main() -> None:
    out_dir = PROJECT_ROOT / "outputs/16_hito_3c1_targeted_fixes"
    out_dir.mkdir(parents=True, exist_ok=True)

    config = _load_config()
    master_df = pd.read_csv(PROJECT_ROOT / "data/index/master_record_index.csv", low_memory=False)
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_records = flatfiles["records"]
    flat_lookup = {str(r.RecordID): r for r in flat_records.itertuples(index=False)}

    h5_config = {
        **config.get("defaults", {}).get("h5", {}),
        "component_labels": COMPONENTS,
        "signal_units_assumed": {"acc": "m/s^2", "vel": "m/s", "dis": "m"},
    }

    rows = []
    for record_id, components in ALGORITMO_ESPECTRAL_RECORDS:
        print(f"\nProcessing {record_id}...")
        h5_path = _get_h5_path(record_id, master_df)
        if h5_path is None:
            print(f"  SKIP: H5 not found")
            continue

        flat_row = flat_lookup.get(record_id)
        if flat_row is None:
            print(f"  SKIP: not in flatfile")
            continue

        summary = get_h5_record_summary(h5_path, h5_config=h5_config)
        signals = read_all_available_signals(h5_path, h5_config=h5_config)

        for comp in components:
            raw_key = f"raw_{comp}_acc"
            proc_key = f"processed_{comp}_acc"
            if raw_key not in signals:
                print(f"  {comp}: missing raw acc")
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
            if result.status != "OK":
                print(f"  {comp}: {result.status}")
                continue

            # Flatfile Tm
            flat_tm_key = f"Tm_sec_{comp}"
            flat_tm = getattr(flat_row, flat_tm_key, float("nan"))
            try:
                flat_tm = float(flat_tm)
                if flat_tm == -999:
                    flat_tm = float("nan")
            except (TypeError, ValueError):
                flat_tm = float("nan")

            acc = result.acc_corrected
            time_arr = result.time

            row: dict = {
                "RecordID": record_id,
                "component": comp,
                "flatfile_Tm_sec": flat_tm,
            }
            for label, fmin, fmax in FREQ_RANGES:
                tm = compute_mean_period(time_arr, acc, freq_min=fmin, freq_max=fmax)
                row[f"Tm_{label}"] = tm
                if not np.isnan(flat_tm) and tm is not None:
                    row[f"error_pct_{label}"] = abs(tm - flat_tm) / abs(flat_tm) * 100
                else:
                    row[f"error_pct_{label}"] = float("nan")

            # Best label (0.25_25Hz used in the fix)
            row["fix_applied"] = "freq_min=0.25 freq_max=25.0"
            rows.append(row)
            print(f"  {comp}: flat={flat_tm:.3f}s  no_limit={row['Tm_no_limit']:.3f}s  0.25-25Hz={row['Tm_0.25_25Hz']:.3f}s")

    df = pd.DataFrame(rows)
    out_path = out_dir / "hito3c1_tm_formula_diagnosis.csv"
    df.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    if not df.empty:
        print("\n=== Mean error % by freq range (algoritmo_espectral records) ===")
        for label, _, _ in FREQ_RANGES:
            col = f"error_pct_{label}"
            if col in df.columns:
                m = df[col].mean()
                print(f"  {label:20s}: {m:.1f}%")


if __name__ == "__main__":
    main()
