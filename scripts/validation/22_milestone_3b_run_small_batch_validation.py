"""Ejecuta Milestone 3B: Validation multi-record of intensities activendo the database-time-common."""

import argparse
from pathlib import Path
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys as _sys
from pathlib import Path as _Path

_PROJECT_ROOT = _Path(__file__).resolve().parents[2]
_SRC_DIR = _PROJECT_ROOT / "src"
if str(_SRC_DIR) not in _sys.path:
    _sys.path.insert(0, str(_SRC_DIR))

from filtering_effect.cli.common import PROJECT_ROOT, add_config_arguments, load_config_from_args, save_direct_run_artifacts
from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.processing.process_bastias_single import process_single_h5_bastias
from filtering_effect.processing.intensities import compute_intensity_set
from filtering_effect.processing.response_spectra import compute_pseudo_spectral_acceleration
from filtering_effect.replication.flatfile_intensity_mapping import extract_flatfile_intensities_for_record, compare_record_intensities

SELECTED_RECORDS = [
    "chRID000081", "chRID000039", "chRID000112",
    "chRID000010", "chRID000418", "chRID000222",
    "chRID000449", "chRID000485", "chRID000244", "chRID000363"
]
GRAVITY_SI = 9.80665  # m/s²

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run small batch validation (Milestone 3B)")
    add_config_arguments(parser)
    return parser.parse_args()

def run_validation():
    args = parse_args()
    config = load_config_from_args(args)
    
    if "processing" not in config:
        config["processing"] = {}
    config["processing"]["use_database_time_common"] = True
    
    out_dir = PROJECT_ROOT / "outputs/13_hito_3b_small_batch_validation"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    print("Loading flatfiles...")
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    
    index_path = PROJECT_ROOT / "data/index/master_record_index.csv"
    master_index = pd.read_csv(index_path, low_memory=False)
    
    records_to_process = master_index[master_index["RecordID"].isin(SELECTED_RECORDS)].copy()
    records_to_process.to_csv(out_dir / "hito3b_record_manifest.csv", index=False)
    
    all_scalar_results = []
    all_spectral_results = []
    
    for idx, row in records_to_process.iterrows():
        record_id = row["RecordID"]
        print(f"Processing {record_id}...")
        
        flatfile_row = flatfiles["records"][flatfiles["records"]["RecordID"] == record_id]
        if flatfile_row.empty:
            print(f"Skipping {record_id}, missing flatfile data")
            continue
        
        flatfile_data = extract_flatfile_intensities_for_record(flatfile_row.iloc[0])
        
        h5_path = Path(str(row["h5_path"]))
        if not h5_path.exists():
            h5_path = PROJECT_ROOT / "data/h5" / h5_path.name
        if not h5_path.exists():
            print(f"Skipping {record_id}, missing h5")
            continue
            
        try:
            processed = process_single_h5_bastias(h5_path, config)
        except Exception as e:
            print(f"Failed processing {record_id}: {e}")
            continue
            
        recomputed_data = {}
        
        flatfile_tn = flatfile_data.get("Tn")
        if flatfile_tn is not None:
            recomputed_data["Tn"] = np.array(flatfile_tn)
            
        for comp in ["N", "E", "Z"]:
            if comp not in processed.components:
                continue
            res = processed.components[comp]
            if res.status != "OK" or res.acc_corrected.size == 0:
                continue

            # Detect raw H5 units: three cases — g, cm/s², or m/s².
            # ratio << 1 → g; otherwise use flatfile PGA to distinguish cm/s² from m/s².
            proc_key = f"processed_{comp}_acc"
            h5_proc_vals = np.asarray(
                processed.h5_processed_signals.get(proc_key, {}).get("values", []), dtype=float
            )
            raw_absmax = float(np.abs(res.acc_corrected).max())
            ref_absmax = float(np.abs(h5_proc_vals).max()) if h5_proc_vals.size else 0.0
            ratio = raw_absmax / ref_absmax if ref_absmax > 0 else 1.0
            flat_pga_comp = float(flatfile_data.get(f"PGA_{comp}") or 0.0)
            if ratio < 0.05:
                # Raw is in g (factor ~980 smaller than cm/s² processed signal)
                acc_ms2 = res.acc_corrected * GRAVITY_SI
                vel_ms = res.vel_corrected * GRAVITY_SI if res.vel_corrected.size else None
                dis_m = res.disp_corrected * GRAVITY_SI if res.disp_corrected.size else None
            elif ref_absmax > 0 and flat_pga_comp > 0:
                # Use flatfile PGA to distinguish m/s² from cm/s²
                rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
                rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
                if rel_mps2 < rel_cmps2:
                    # Already in m/s² — no conversion needed
                    acc_ms2 = res.acc_corrected
                    vel_ms = res.vel_corrected if res.vel_corrected.size else None
                    dis_m = res.disp_corrected if res.disp_corrected.size else None
                else:
                    acc_ms2 = res.acc_corrected / 100.0   # cm/s² → m/s²
                    vel_ms = res.vel_corrected / 100.0 if res.vel_corrected.size else None
                    dis_m = res.disp_corrected / 100.0 if res.disp_corrected.size else None
            else:
                # Fallback: assume cm/s²
                acc_ms2 = res.acc_corrected / 100.0
                vel_ms = res.vel_corrected / 100.0 if res.vel_corrected.size else None
                dis_m = res.disp_corrected / 100.0 if res.disp_corrected.size else None

            intensities = compute_intensity_set(
                time=res.time,
                acc=acc_ms2,
                vel=vel_ms,
                dis=dis_m,
                gravity=GRAVITY_SI,
            )

            # Convert to flatfile units: PGA/PSa in g, PGV in cm/s, CAV in m/s
            recomputed_data[f"PGA_{comp}"] = intensities.pga / GRAVITY_SI
            recomputed_data[f"PGV_{comp}"] = (intensities.pgv * 100.0) if intensities.pgv is not None else -999
            recomputed_data[f"PGD_{comp}"] = intensities.pgd if intensities.pgd is not None else -999
            recomputed_data[f"CAV_{comp}"] = intensities.cav
            recomputed_data[f"Arias_{comp}"] = intensities.arias_intensity
            recomputed_data[f"Tm_{comp}"] = intensities.mean_period if intensities.mean_period is not None else -999

            if flatfile_tn is not None and len(flatfile_tn) > 0:
                psa = compute_pseudo_spectral_acceleration(
                    time=res.time,
                    acc=acc_ms2,
                    periods=np.array(flatfile_tn),
                    damping=0.05
                )
                recomputed_data[f"PSa_{comp}"] = np.asarray(psa) / GRAVITY_SI

        # All values already in flatfile units — conversion factors are all 1.0
        conversion = {
            "PGA_N": 1.0, "PGA_E": 1.0, "PGA_Z": 1.0,
            "PSa_N": 1.0, "PSa_E": 1.0, "PSa_Z": 1.0,
            "PGV_N": 1.0, "PGV_E": 1.0, "PGV_Z": 1.0,
            "CAV_N": 1.0, "CAV_E": 1.0, "CAV_Z": 1.0,
        }
                
        comparison = compare_record_intensities(recomputed_data, flatfile_data, conversion)
        
        for key, metrics in comparison.items():
            if isinstance(metrics, dict) and "ratio" in metrics:
                # It's to scalar
                all_scalar_results.append({
                    "RecordID": record_id,
                    "intensity_key": key,
                    "flatfile_value": metrics["flatfile"],
                    "recomputed_converted": metrics["recomputed_converted"],
                    "ratio": metrics["ratio"],
                    "error_pct": metrics["error_pct"]
                })
            elif isinstance(metrics, pd.DataFrame):
                # It's to vector dataframe
                df_spec = metrics.copy()
                df_spec["RecordID"] = record_id
                df_spec["intensity_key"] = key
                all_spectral_results.append(df_spec)

    df_scalars = pd.DataFrame(all_scalar_results)
    df_scalars.to_csv(out_dir / "hito3b_intensity_comparison_all.csv", index=False)
    
    if len(all_spectral_results) > 0:
        df_spectral = pd.concat(all_spectral_results, ignore_index=True)
    else:
        df_spectral = pd.DataFrame()
    df_spectral.to_csv(out_dir / "hito3b_spectral_comparison_all.csv", index=False)
    
    # Error summaries
    if not df_scalars.empty:
        by_record = df_scalars.groupby("RecordID")["error_pct"].mean().reset_index()
        by_record.to_csv(out_dir / "hito3b_error_summary_by_record.csv", index=False)
        
        by_intensity = df_scalars.groupby("intensity_key")["error_pct"].agg(["mean", "max", "count"]).reset_index()
        by_intensity.to_csv(out_dir / "hito3b_error_summary_by_intensity.csv", index=False)
        
    if not df_spectral.empty:
        by_period = df_spectral.groupby("period")["error_pct"].agg(["mean", "max", "count"]).reset_index()
        by_period.to_csv(out_dir / "hito3b_error_summary_by_period.csv", index=False)
    else:
        by_period = pd.DataFrame()
    
    # Figures
    # 1. Scalars
    if not df_scalars.empty:
        for intensity in ["PGA", "PGV", "CAV"]:
            d_sub = df_scalars[df_scalars["intensity_key"].str.startswith(intensity)]
            if d_sub.empty: continue
            plt.figure(figsize=(6, 6))
            plt.scatter(d_sub["flatfile_value"], d_sub["recomputed_converted"], alpha=0.7)
            m = max(d_sub["flatfile_value"].max(), d_sub["recomputed_converted"].max())
            if m > 0 and np.isfinite(m):
                plt.plot([0, m], [0, m], "k--")
            plt.xlabel("Flatfile Value")
            plt.ylabel("Recomputed Value")
            plt.title(f"{intensity} Comparison")
            plt.grid(True, alpha=0.3)
            plt.tight_layout()
            plt.savefig(fig_dir / f"scatter_{intensity}.png", dpi=150)
            plt.close()
            
    # 2. Spectral (one plot showing all PSa pairs)
    if not df_spectral.empty:
        plt.figure(figsize=(6, 6))
        plt.scatter(df_spectral["flatfile_psa"], df_spectral["recomputed_psa"], alpha=0.2, s=2)
        m = max(df_spectral["flatfile_psa"].max(), df_spectral["recomputed_psa"].max())
        if m > 0 and np.isfinite(m):
            plt.plot([0, m], [0, m], "k--")
        plt.xscale("log")
        plt.yscale("log")
        plt.xlabel("Flatfile PSa (g)")
        plt.ylabel("Recomputed PSa (g)")
        plt.title("Spectral Acceleration (PSa) Comparison")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "scatter_PSa.png", dpi=150)
        plt.close()
        
        # 3. Mean error vs Tn
        plt.figure(figsize=(8, 4))
        plt.plot(by_period["period"], by_period["mean"], 'o-')
        plt.xscale("log")
        plt.xlabel("Period Tn (s)")
        plt.ylabel("Mean Abs Error (%)")
        plt.title("Spectral Error vs Period")
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(fig_dir / "error_vs_Tn.png", dpi=150)
        plt.close()

    # Markdown report
    lines = [
        "# Milestone 3B Small Batch Validation Report",
        "",
        "## Summary",
        "Esta run active the recutoff `use_database_time_common` for igualar to the pipeline Bastias.",
        "",
        f"Records processeds: {len(by_record) if not df_scalars.empty else 0}",
        f"Metrics scaleres analizadas: {len(df_scalars)}",
        f"Ordenadas espectrales analizadas: {len(df_spectral)}",
        "",
    ]
    if not df_scalars.empty:
        lines.extend([
            "## Errores by Intensity (Error Relativo %)",
            by_intensity.to_markdown(index=False),
            ""
        ])
    if not df_spectral.empty:
        lines.extend([
            "## Peores 5 Periods",
            by_period.sort_values("mean", ascending=False).head(5).to_markdown(index=False),
            ""
        ])
        
    lines.extend([
        "## Figures",
        "- ![PGA](figures/scatter_PGA.png)",
        "- ![PGV](figures/scatter_PGV.png)",
        "- ![CAV](figures/scatter_CAV.png)",
        "- ![PSa](figures/scatter_PSa.png)",
        "- ![ErrorVsTn](figures/error_vs_Tn.png)"
    ])
    
    (out_dir / "hito3b_validation_report.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "README.md").write_text("# Outputs Milestone 3B\n\nValidation of 10 records with database time common activedo.", encoding="utf-8")
    
    save_direct_run_artifacts(
        script_file=__file__,
        config=config,
        output_dir=out_dir,
        records_processed=len(by_record) if not df_scalars.empty else 0,
        input_paths=[index_path]
    )
    
    print(f"Successfully finished validation. Outputs in {out_dir}")

if __name__ == "__main__":
    run_validation()
