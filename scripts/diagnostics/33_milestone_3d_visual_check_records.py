"""Milestone 3D — Chequeo visual detallado for 4 records representstivos.

Reprocesa 4 records selected with the flujo canonico (build_lag_corrected_candidate_from_arrays),
includedo deteccion of units raw (g vs cm/s2). Genera figures of acc / vel / dis / FAS
by component plus reported-vs-recomputed spectrum. Each figure has a CSV source.

Records selected:
  chRID000042 — case bien reproducido (lower error of the pilot)
  chRID000031 — discrepancia moderada (tiers acceptable/moderate)
  chRID000206 — outlier extremo (critical/critical, ~90% error, causa_no_identificada)
  chRID000250 — case diverso (ShallowCrust, integracion_vel_dis, unit_scale=100)

Outputs: outputs/17_hito_3d_validation_report/figures/visual_check/
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from filtering_effect.config import load_project_config
from filtering_effect.io.flatfiles import load_all_flatfiles
from filtering_effect.io.h5_reader import read_all_available_signals
from filtering_effect.processing.fas import compute_fas
from filtering_effect.processing.response_spectra import compute_pseudo_spectral_acceleration
from filtering_effect.replication.database_replication_comparison import build_lag_corrected_candidate_from_arrays
from filtering_effect.replication.flatfile_intensity_mapping import extract_flatfile_intensities_for_record

GRAVITY_SI = 9.80665   # m/s²
COMPONENTS = ["N", "E", "Z"]

SELECTED_RECORDS = [
    ("chRID000042", "bien_reproducido",
     "Lower error of the pilot: media 1.4%, median 0.8%, max 3.7%"),
    ("chRID000031", "discrepancia_moderada",
     "Error media 10%, median 6.9%, max 31%; tiers acceptable/moderate"),
    ("chRID000206", "outlier_extremo",
     "Raw H5 in g (no cm/s2); corrected with deteccion of ratio raw/proc < 0.05"),
    ("chRID000250", "case_diverso",
     "ShallowCrust (unico tipo no-Interface); integracion_vel_dis; dropped signal is zero"),
]

OUT_DIR = PROJECT_ROOT / "outputs/17_hito_3d_validation_report"
VIS_DIR = OUT_DIR / "figures" / "visual_check"
CSV_DIR = VIS_DIR / "csv"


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


def _time_seconds_33(time_values: np.ndarray, dt_h5: float) -> np.ndarray:
    """Convert time array to seconds only if it contains sample indices (median step ≈ 1)."""
    if time_values.size < 2:
        return time_values
    median_dt = float(np.nanmedian(np.diff(time_values)))
    if np.isfinite(dt_h5) and dt_h5 > 0 and np.isfinite(median_dt) and abs(median_dt - 1.0) < 1.0e-6:
        return time_values * dt_h5
    return time_values


def _build_candidates(
    record_id: str,
    master_df: pd.DataFrame,
    config: dict,
    flat_lookup: dict | None = None,
) -> tuple[dict[str, dict], dict, float, dict[str, str]]:
    """Run canonical pipeline for all components. Returns (candidates, signals, dt_h5, detected_ref_units)."""
    h5_path = _get_h5_path(record_id, master_df)
    if h5_path is None:
        return {}, {}, float("nan"), {}

    h5_config = {
        "component_labels": COMPONENTS,
        "signal_units_assumed": {"acc": "mixed", "vel": "m/s", "dis": "m"},
    }
    signals = read_all_available_signals(h5_path, h5_config=h5_config)

    master_row = master_df[master_df["RecordID"].astype(str) == record_id].iloc[0]
    dt_h5 = _safe_float(master_row.get("dt_h5"))
    noise_start = _safe_float(master_row.get("NoiseStart_h5"))

    flat_row = flat_lookup.get(record_id) if flat_lookup else None
    flatfile_data = extract_flatfile_intensities_for_record(pd.Series(flat_row._asdict())) if flat_row else {}

    candidates: dict[str, dict] = {}
    detected_ref_units: dict[str, str] = {}
    for comp in COMPONENTS:
        raw_key = f"raw_{comp}_acc"
        ref_key = f"processed_{comp}_acc"
        if raw_key not in signals or ref_key not in signals:
            continue

        raw_vals = signals[raw_key]["values"]
        ref_vals = signals[ref_key]["values"]

        raw_absmax = np.abs(raw_vals).max()
        ref_absmax = np.abs(ref_vals).max()
        ratio = raw_absmax / ref_absmax if ref_absmax > 0 else 1.0
        flat_pga_comp = float(flatfile_data.get(f"PGA_{comp}") or 0.0)
        if ratio < 0.05:
            raw_acc = raw_vals * GRAVITY_SI   # g → m/s²
            print(f"  {comp}: raw in g detectado (ratio={ratio:.4f}) -> *GRAVITY_SI")
            detected_ref_units[comp] = "cm/s2"
        elif ref_absmax > 0 and flat_pga_comp > 0:
            rel_mps2 = abs(ref_absmax / GRAVITY_SI - flat_pga_comp) / flat_pga_comp
            rel_cmps2 = abs(ref_absmax / (GRAVITY_SI * 100.0) - flat_pga_comp) / flat_pga_comp
            if rel_mps2 < rel_cmps2:
                raw_acc = raw_vals        # already m/s²
                detected_ref_units[comp] = "m/s2"
            else:
                raw_acc = raw_vals / 100.0
                detected_ref_units[comp] = "cm/s2"
        else:
            raw_acc = raw_vals / 100.0
            detected_ref_units[comp] = "cm/s2"

        raw_time = _time_seconds_33(np.asarray(signals[raw_key]["time"], dtype=float), dt_h5)
        ref_time = _time_seconds_33(np.asarray(signals[ref_key]["time"], dtype=float), dt_h5)
        unit = detected_ref_units.get(comp, "cm/s2")
        ref_acc = ref_vals if unit == "m/s2" else ref_vals / 100.0

        flc = _safe_float(master_row.get(f"f_lc_{comp}_h5"))
        fhc = _safe_float(master_row.get(f"f_hc_{comp}_h5"))

        try:
            candidate, status = build_lag_corrected_candidate_from_arrays(
                raw_time, raw_acc, ref_time, ref_acc,
                noise_start=noise_start, flc=flc, fhc=fhc, config=config,
            )
        except Exception as exc:
            print(f"  {comp}: error in pipeline canonico: {exc}")
            continue

        if not candidate:
            print(f"  {comp}: candidato fallido ({status})")
            continue

        candidates[comp] = candidate

    return candidates, signals, dt_h5, detected_ref_units


def _savefig(fig: plt.Figure, stem: str, subdir: Path) -> None:
    for ext in ["png", "pdf"]:
        d = subdir / ext
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_waveforms(record_id: str, label: str, candidates: dict[str, dict]) -> None:
    """Plot acc / vel / dis per component. Candidate units: acc m/s², vel m/s, dis m."""
    comps = [c for c in COMPONENTS if c in candidates]
    if not comps:
        print(f"  {record_id}: without components for waveforms")
        return

    fig, axes = plt.subplots(3, len(comps), figsize=(5 * len(comps), 9),
                              sharex=False, sharey=False)
    if len(comps) == 1:
        axes = axes.reshape(3, 1)

    csv_rows = []
    for ci, comp in enumerate(comps):
        cand = candidates[comp]
        time = cand["time"]
        acc_g = cand["acc"] / GRAVITY_SI          # m/s² → g
        vel_cms = cand["vel"] * 100.0             # m/s → cm/s
        dis_cm = cand["dis"] * 100.0              # m → cm

        axes[0, ci].plot(time, acc_g, lw=0.6, color="#1f77b4")
        axes[0, ci].set_title(f"Comp {comp}", fontsize=9)
        axes[0, ci].set_ylabel("Acc (g)" if ci == 0 else "")
        axes[0, ci].axhline(0, color="gray", lw=0.4)

        axes[1, ci].plot(time, vel_cms, lw=0.6, color="#2ca02c")
        axes[1, ci].set_ylabel("Vel (cm/s)" if ci == 0 else "")
        axes[1, ci].axhline(0, color="gray", lw=0.4)

        axes[2, ci].plot(time, dis_cm, lw=0.6, color="#d62728")
        axes[2, ci].set_ylabel("Dis (cm)" if ci == 0 else "")
        axes[2, ci].set_xlabel("Tiempo (s)")
        axes[2, ci].axhline(0, color="gray", lw=0.4)

        for arr, col_name in [(acc_g, "acc_g"), (vel_cms, "vel_cms"), (dis_cm, "dis_cm")]:
            for t_val, a_val in zip(time[::10], arr[::10]):
                csv_rows.append({"component": comp, "signal": col_name,
                                  "time_s": round(t_val, 4), "value": round(a_val, 6)})

    fig.suptitle(f"{record_id} ({label})\nAcc / Vel / Dis processeds (flujo canonico)", fontsize=10)
    fig.tight_layout()

    stem = f"{record_id}_{label}_waveforms"
    _savefig(fig, stem, VIS_DIR)
    pd.DataFrame(csv_rows).to_csv(CSV_DIR / f"{stem}.csv", index=False)
    print(f"  Waveforms guardados: {stem}")


def plot_fas(record_id: str, label: str, candidates: dict[str, dict],
             signals: dict, dt_h5: float,
             detected_ref_units: dict[str, str] | None = None) -> None:
    """Plot FAS per component. acc in m/s²; H5 processed converted using detected units."""
    comps = [c for c in COMPONENTS if c in candidates]
    if not comps:
        return

    fig, axes = plt.subplots(1, len(comps), figsize=(5 * len(comps), 4), sharey=False)
    if len(comps) == 1:
        axes = [axes]

    csv_rows = []
    for ci, comp in enumerate(comps):
        cand = candidates[comp]
        try:
            freq, fas = compute_fas(cand["time"], cand["acc"], taper="hann")
        except Exception as exc:
            print(f"  FAS error {comp}: {exc}")
            continue

        mask = (freq > 0.01) & (freq <= 100)
        axes[ci].loglog(freq[mask], fas[mask], lw=0.7, color="#1f77b4", label="Recomputed")

        # H5 processed signal for comparison (convert to m/s² using detected units)
        ref_key = f"processed_{comp}_acc"
        if ref_key in signals:
            _rv = signals[ref_key]["values"]
            _unit = (detected_ref_units or {}).get(comp, "cm/s2")
            ref_vals = _rv * GRAVITY_SI if _unit == "g" else (_rv if _unit == "m/s2" else _rv / 100.0)
            n = len(ref_vals)
            ref_time = np.arange(n) * dt_h5
            try:
                freq_h5, fas_h5 = compute_fas(ref_time, ref_vals, taper="hann")
                mask_h5 = (freq_h5 > 0.01) & (freq_h5 <= 100)
                axes[ci].loglog(freq_h5[mask_h5], fas_h5[mask_h5],
                                lw=0.7, color="#ff7f0e", alpha=0.7, label="H5 processed")
            except Exception:
                pass

        axes[ci].set_title(f"Comp {comp}", fontsize=9)
        axes[ci].set_xlabel("Frequency (Hz)")
        if ci == 0:
            axes[ci].set_ylabel("FAS (m/s)")
        if ci == len(comps) - 1:
            axes[ci].legend(fontsize=7)

        for f_val, a_val in zip(freq[mask][::5], fas[mask][::5]):
            csv_rows.append({"component": comp, "freq_hz": round(float(f_val), 5),
                              "fas_ms": round(float(a_val), 6)})

    fig.suptitle(f"{record_id} ({label})\nFAS processed", fontsize=10)
    fig.tight_layout()

    stem = f"{record_id}_{label}_fas"
    _savefig(fig, stem, VIS_DIR)
    pd.DataFrame(csv_rows).to_csv(CSV_DIR / f"{stem}.csv", index=False)
    print(f"  FAS guardado: {stem}")


def plot_spectrum(record_id: str, label: str, candidates: dict[str, dict],
                  flat_lookup: dict) -> None:
    """Plot PSa reported vs recomputed. acc in m/s² → PSa in m/s² → g."""
    flat_row = flat_lookup.get(record_id)
    if flat_row is None:
        print(f"  {record_id}: without flatfile, skipping spectrum")
        return

    flat_series = pd.Series(flat_row._asdict())
    flat_data = extract_flatfile_intensities_for_record(flat_series)
    flatfile_tn = flat_data.get("Tn")
    if flatfile_tn is None or len(flatfile_tn) == 0:
        print(f"  {record_id}: without Tn in flatfile, skipping spectrum")
        return

    tn_arr = np.array(flatfile_tn)
    csv_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)

    for ci, comp in enumerate(COMPONENTS):
        ax = axes[ci]
        cand = candidates.get(comp)
        if cand is None:
            ax.set_title(f"Comp {comp} — without data")
            continue

        try:
            psa = compute_pseudo_spectral_acceleration(
                time=cand["time"],
                acc=cand["acc"],   # m/s²
                periods=tn_arr,
                damping=0.05,
            )
        except Exception as exc:
            ax.set_title(f"Comp {comp} — error PSa: {exc}")
            continue

        psa_g = np.asarray(psa) / GRAVITY_SI   # m/s² → g

        flat_psa = flat_data.get(f"PSa_{comp}")
        if flat_psa is not None and len(flat_psa) == len(tn_arr):
            ax.loglog(tn_arr, flat_psa, lw=1.4, color="#ff7f0e", label="Reported", zorder=3)
            for tn_v, fp, rp in zip(tn_arr, flat_psa, psa_g):
                csv_rows.append({"component": comp, "period_s": round(tn_v, 4),
                                  "psa_reported_g": round(float(fp), 6),
                                  "psa_recomputed_g": round(float(rp), 6)})

        ax.loglog(tn_arr, psa_g, lw=1.2, color="#1f77b4", ls="--", label="Recomputed", zorder=2)
        ax.set_title(f"Comp {comp}", fontsize=9)
        ax.set_xlabel("Period (s)")
        if ci == 0:
            ax.set_ylabel("PSa (g)")
        ax.legend(fontsize=7)

    fig.suptitle(f"{record_id} ({label})\nPSa spectrum — reported vs recomputed (xi=5%)",
                 fontsize=10)
    fig.tight_layout()

    stem = f"{record_id}_{label}_spectrum"
    _savefig(fig, stem, VIS_DIR)
    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(CSV_DIR / f"{stem}.csv", index=False)
    print(f"  Saved spectrum: {stem}")


def main() -> None:
    for d in [VIS_DIR, CSV_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    config = _load_config()
    master_df = pd.read_csv(PROJECT_ROOT / "data/index/master_record_index.csv", low_memory=False)
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_records = flatfiles["records"]
    flat_lookup = {str(r.RecordID): r for r in flat_records.itertuples(index=False)}

    sel_rows = [{"RecordID": rid, "label": lbl, "selection_reason": reason}
                for rid, lbl, reason in SELECTED_RECORDS]
    pd.DataFrame(sel_rows).to_csv(OUT_DIR / "hito3d_record_selection_criteria.csv", index=False)
    print("Criteria of selection guardados.")

    for record_id, label, reason in SELECTED_RECORDS:
        print(f"\n=== {record_id} ({label}) ===")

        candidates, signals, dt_h5, detected_ref_units = _build_candidates(record_id, master_df, config, flat_lookup)
        if not candidates:
            print(f"  SKIP: without candidata validos")
            continue

        plot_waveforms(record_id, label, candidates)
        plot_fas(record_id, label, candidates, signals, dt_h5, detected_ref_units)
        plot_spectrum(record_id, label, candidates, flat_lookup)

    print(f"\nChequeo visual completedo. Figures en: {VIS_DIR}")


if __name__ == "__main__":
    main()
