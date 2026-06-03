"""Script for generate plots of validation in domain of the time (Milestone 3B)."""

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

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

from filtering_effect.cli.common import add_config_arguments, load_config_from_args
from filtering_effect.processing.process_bastias_single import process_single_h5_bastias
from filtering_effect.processing.fas import compute_fas

PROJECT_ROOT = Path(__file__).resolve().parents[2]

def _auto_scale(our_values: np.ndarray, db_values: np.ndarray) -> float:
    """Infiere the factor of scale (x1, x100, x0.01) for correct units."""
    if our_values.size == 0 or db_values.size == 0:
        return 1.0
    our_max = float(np.nanmax(np.abs(our_values)))
    db_max = float(np.nanmax(np.abs(db_values)))
    if our_max == 0 or not np.isfinite(our_max) or db_max == 0 or not np.isfinite(db_max):
        return 1.0
    ratio = db_max / our_max
    if 50 < ratio < 150:
        return 100.0
    if 0.005 < ratio < 0.02:
        return 0.01
    return 1.0

def _common_time_arrays(cand_time, cand_values, ref_time, ref_values):
    cand_t = np.asarray(cand_time, dtype=float)
    cand_y = np.asarray(cand_values, dtype=float)
    ref_t = np.asarray(ref_time, dtype=float)
    ref_y = np.asarray(ref_values, dtype=float)
    if cand_t.size < 2 or ref_t.size < 2:
        return np.array([]), np.array([]), np.array([])
    start = max(float(np.nanmin(cand_t)), float(np.nanmin(ref_t)))
    end = min(float(np.nanmax(cand_t)), float(np.nanmax(ref_t)))
    if end <= start:
        return np.array([]), np.array([]), np.array([])
    mask = (cand_t >= start) & (cand_t <= end)
    common_t = cand_t[mask]
    common_our = cand_y[mask]
    if common_t.size < 2:
        return np.array([]), np.array([]), np.array([])
    order = np.argsort(ref_t)
    ref_t_sorted = ref_t[order]
    ref_y_sorted = ref_y[order]
    finite = np.isfinite(ref_t_sorted) & np.isfinite(ref_y_sorted)
    common_database = np.interp(common_t, ref_t_sorted[finite], ref_y_sorted[finite])
    return common_t, common_our, common_database

def parse_args():
    parser = argparse.ArgumentParser()
    add_config_arguments(parser)
    return parser.parse_args()

def main():
    args = parse_args()
    config = load_config_from_args(args)
    
    if "processing" not in config:
        config["processing"] = {}
    config["processing"]["use_database_time_common"] = True
    
    out_dir = PROJECT_ROOT / "outputs/13_hito_3b_small_batch_validation"
    fig_dir = out_dir / "figures/time_series"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    manifest_path = out_dir / "hito3b_record_manifest.csv"
    if not manifest_path.exists():
        print(f"Manifest not found: {manifest_path}")
        return
        
    manifest = pd.read_csv(manifest_path)
    
    colors = {"db": "#4c78a8", "our": "#f58518"}
    
    for idx, row in manifest.iterrows():
        record_id = row["RecordID"]
        print(f"Plotting {record_id}...")
        h5_path = Path(row["h5_path"])
        if not h5_path.is_absolute():
            h5_path = PROJECT_ROOT / h5_path
            
        if not h5_path.exists():
            print(f"  Missing {h5_path}")
            continue
            
        processed = process_single_h5_bastias(h5_path, config)
        
        for comp in ["N", "E", "Z"]:
            if comp not in processed.components:
                continue
            res = processed.components[comp]
            if res.status != "OK" or res.acc_corrected.size == 0:
                continue
                
            db_acc = processed.h5_processed_signals.get(f"processed_{comp}_acc", {})
            db_vel = processed.h5_processed_signals.get(f"processed_{comp}_vel", {})
            db_dis = processed.h5_processed_signals.get(f"processed_{comp}_dis", {})
            
            if not db_acc or "time" not in db_acc:
                continue
                
            scale = _auto_scale(res.acc_corrected, db_acc["values"])
            
            fig, axes = plt.subplots(4, 1, figsize=(10, 12))
            
            # 1. Acceleration
            ax = axes[0]
            ax.plot(db_acc["time"], db_acc["values"], color=colors["db"], label="Database Processed", linewidth=1.5, alpha=0.8)
            ax.plot(res.time, res.acc_corrected * scale, color=colors["our"], label="Our Database-Time Replication", linestyle="--", linewidth=1.0)
            ax.set_title(f"Acceleration ({comp})")
            ax.set_ylabel("Acc")
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # 2. Velocity
            ax = axes[1]
            if db_vel and "time" in db_vel:
                ax.plot(db_vel["time"], db_vel["values"], color=colors["db"], linewidth=1.5, alpha=0.8)
            if res.vel_corrected.size > 0:
                ax.plot(res.time, res.vel_corrected * scale, color=colors["our"], linestyle="--", linewidth=1.0)
            ax.set_title(f"Velocity ({comp})")
            ax.set_ylabel("Vel")
            ax.grid(True, alpha=0.3)
            
            # 3. Displacement
            ax = axes[2]
            if db_dis and "time" in db_dis:
                ax.plot(db_dis["time"], db_dis["values"], color=colors["db"], linewidth=1.5, alpha=0.8)
            if res.disp_corrected.size > 0:
                ax.plot(res.time, res.disp_corrected * scale, color=colors["our"], linestyle="--", linewidth=1.0)
            ax.set_title(f"Displacement ({comp})")
            ax.set_ylabel("Dis")
            ax.set_xlabel("Time (s)")
            ax.grid(True, alpha=0.3)
            
            # 4. FAS
            ax = axes[3]
            t_comm, our_comm, db_comm = _common_time_arrays(res.time, res.acc_corrected * scale, db_acc["time"], db_acc["values"])
            if t_comm.size > 0:
                try:
                    f_db, fas_db = compute_fas(t_comm, db_comm)
                    f_our, fas_our = compute_fas(t_comm, our_comm)
                    m = (f_db > 0) & np.isfinite(fas_db) & np.isfinite(fas_our)
                    ax.loglog(f_db[m], fas_db[m], color=colors["db"], alpha=0.8)
                    ax.loglog(f_our[m], fas_our[m], color=colors["our"], linestyle="--", linewidth=1.0)
                except Exception:
                    pass
            ax.set_title(f"Processed FAS ({comp})")
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Amplitude")
            ax.grid(True, which="both", alpha=0.3)
            
            fig.suptitle(f"Milestone 3B Replication Check: {record_id} {comp}", fontsize=14)
            fig.tight_layout(rect=[0, 0, 1, 0.96])
            
            fig.savefig(fig_dir / f"time_series_{record_id}_{comp}.png", dpi=150)
            plt.close(fig)

if __name__ == "__main__":
    main()
