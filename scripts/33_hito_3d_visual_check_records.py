"""Hito 3D — Chequeo visual detallado para 4 registros representativos.

Reprocesa 4 registros seleccionados (sin recorrer el piloto completo) y genera
figuras de acc / vel / dis / FAS por componente + espectro reportado vs recalculado.
Cada figura tiene CSV fuente.

Registros seleccionados:
  chRID000042 — caso bien reproducido (menor error del piloto)
  chRID000031 — discrepancia moderada (tiers acceptable/moderate)
  chRID000206 — outlier extremo (critical/critical, ~90% error, causa_no_identificada)
  chRID000250 — caso diverso (ShallowCrust, integracion_vel_dis, unit_scale=100)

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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from efecto_filtrado.config import load_project_config
from efecto_filtrado.io.flatfiles import load_all_flatfiles
from efecto_filtrado.io.h5_reader import get_h5_record_summary, read_all_available_signals
from efecto_filtrado.processing.fas import compute_fas
from efecto_filtrado.processing.intensities import compute_intensity_set
from efecto_filtrado.processing.process_bastias_single import process_single_h5_bastias
from efecto_filtrado.processing.response_spectra import compute_pseudo_spectral_acceleration
from efecto_filtrado.replication.flatfile_intensity_mapping import (
    extract_flatfile_intensities_for_record,
)

GRAVITY_CMS2 = 980.665
COMPONENTS = ["N", "E", "Z"]

# Records to check: (id, label, selection_reason)
SELECTED_RECORDS = [
    ("chRID000042", "bien_reproducido",
     "Menor error del piloto: media 1.4%, mediana 0.8%, max 3.7%"),
    ("chRID000031", "discrepancia_moderada",
     "Error media 10%, mediana 6.9%, max 31%; tiers acceptable/moderate"),
    ("chRID000206", "outlier_extremo",
     "Critical/critical en escalar y espectral (~90% error); causa_no_identificada; unit_scale=100"),
    ("chRID000250", "caso_diverso",
     "ShallowCrust (unico tipo no-Interface); integracion_vel_dis; unit_scale=100"),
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


def _detect_unit_scale(record_id: str, flat_lookup: dict, processed) -> float:
    """Detect unit scale from PGA comparison (same logic as pilot script)."""
    flat_row = flat_lookup.get(record_id)
    if flat_row is None:
        return 1.0
    flat_series = pd.Series(flat_row._asdict())
    flat_data = extract_flatfile_intensities_for_record(flat_series)
    pga_n_flat = float(flat_data.get("PGA_N", 0) or 0)
    if pga_n_flat <= 0:
        return 1.0
    comp_n = processed.components.get("N")
    if comp_n is None or comp_n.status != "OK" or comp_n.acc_corrected.size == 0:
        return 1.0
    pga_recomp_g = float(np.max(np.abs(comp_n.acc_corrected))) / GRAVITY_CMS2
    if pga_recomp_g > 0 and (pga_recomp_g / pga_n_flat) < 0.1:
        return 100.0
    return 1.0


def _savefig(fig: plt.Figure, stem: str, subdir: Path) -> None:
    for ext in ["png", "pdf"]:
        d = subdir / ext
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{stem}.{ext}", dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_waveforms(record_id: str, label: str, processed, unit_scale: float) -> None:
    """Plot acc / vel / dis per component. 3 rows x 3 cols."""
    signals_available = [
        c for c in COMPONENTS
        if c in processed.components and processed.components[c].status == "OK"
        and processed.components[c].acc_corrected.size > 0
    ]
    if not signals_available:
        print(f"  {record_id}: no components available for waveform plot")
        return

    fig, axes = plt.subplots(3, len(signals_available), figsize=(5 * len(signals_available), 9),
                              sharex=False, sharey=False)
    if len(signals_available) == 1:
        axes = axes.reshape(3, 1)

    csv_rows = []
    for ci, comp in enumerate(signals_available):
        res = processed.components[comp]
        time = res.time
        # Convert acceleration to g (with unit scale)
        acc_g = res.acc_corrected * unit_scale / GRAVITY_CMS2
        vel = res.vel_corrected * unit_scale      # cm/s (if m/s -> cm/s)
        dis = res.disp_corrected * unit_scale * 100  # cm (m -> cm)

        axes[0, ci].plot(time, acc_g, lw=0.6, color="#1f77b4")
        axes[0, ci].set_title(f"Comp {comp}", fontsize=9)
        axes[0, ci].set_ylabel("Acc (g)" if ci == 0 else "")
        axes[0, ci].axhline(0, color="gray", lw=0.4)

        axes[1, ci].plot(time, vel, lw=0.6, color="#2ca02c")
        axes[1, ci].set_ylabel("Vel (cm/s)" if ci == 0 else "")
        axes[1, ci].axhline(0, color="gray", lw=0.4)

        axes[2, ci].plot(time, dis, lw=0.6, color="#d62728")
        axes[2, ci].set_ylabel("Dis (cm)" if ci == 0 else "")
        axes[2, ci].set_xlabel("Tiempo (s)")
        axes[2, ci].axhline(0, color="gray", lw=0.4)

        for row_t, arr, col_name in [(time, acc_g, "acc_g"), (time, vel, "vel_cms"),
                                      (time, dis, "dis_cm")]:
            for t_val, a_val in zip(row_t[::10], arr[::10]):  # decimate for CSV
                csv_rows.append({"component": comp, "signal": col_name,
                                  "time_s": round(t_val, 4), "value": round(a_val, 6)})

    fig.suptitle(f"{record_id} ({label})\nAcc / Vel / Dis procesados", fontsize=10)
    fig.tight_layout()

    stem = f"{record_id}_{label}_waveforms"
    _savefig(fig, stem, VIS_DIR)
    pd.DataFrame(csv_rows).to_csv(CSV_DIR / f"{stem}.csv", index=False)
    print(f"  Waveforms guardados: {stem}")


def plot_fas(record_id: str, label: str, processed, unit_scale: float) -> None:
    """Plot FAS per component."""
    signals_available = [
        c for c in COMPONENTS
        if c in processed.components and processed.components[c].status == "OK"
        and processed.components[c].acc_corrected.size > 0
    ]
    if not signals_available:
        return

    fig, axes = plt.subplots(1, len(signals_available),
                              figsize=(5 * len(signals_available), 4), sharey=False)
    if len(signals_available) == 1:
        axes = [axes]

    csv_rows = []
    for ci, comp in enumerate(signals_available):
        res = processed.components[comp]
        acc = res.acc_corrected * unit_scale  # cm/s² (converted)
        try:
            freq, fas = compute_fas(res.time, acc, taper="hann")
        except Exception as exc:
            print(f"  FAS error {comp}: {exc}")
            continue

        mask = (freq > 0.01) & (freq <= 100)
        freq_m, fas_m = freq[mask], fas[mask]

        axes[ci].loglog(freq_m, fas_m, lw=0.7, color="#1f77b4", label="Recalculado")

        # Add H5 processed FAS if available
        h5_key = f"processed_{comp}_acc"
        if h5_key in processed.h5_processed_signals:
            h5sig = processed.h5_processed_signals[h5_key]
            try:
                freq_h5, fas_h5 = compute_fas(h5sig["time"], h5sig["values"] * unit_scale, taper="hann")
                mask_h5 = (freq_h5 > 0.01) & (freq_h5 <= 100)
                axes[ci].loglog(freq_h5[mask_h5], fas_h5[mask_h5],
                                lw=0.7, color="#ff7f0e", alpha=0.7, label="H5 procesado")
            except Exception:
                pass

        axes[ci].set_title(f"Comp {comp}", fontsize=9)
        axes[ci].set_xlabel("Frecuencia (Hz)")
        if ci == 0:
            axes[ci].set_ylabel("FAS (cm/s)")
        if ci == len(signals_available) - 1:
            axes[ci].legend(fontsize=7)

        for f_val, a_val in zip(freq_m[::5], fas_m[::5]):
            csv_rows.append({"component": comp, "freq_hz": round(float(f_val), 5),
                              "fas_cms": round(float(a_val), 6)})

    fig.suptitle(f"{record_id} ({label})\nFAS procesado", fontsize=10)
    fig.tight_layout()

    stem = f"{record_id}_{label}_fas"
    _savefig(fig, stem, VIS_DIR)
    pd.DataFrame(csv_rows).to_csv(CSV_DIR / f"{stem}.csv", index=False)
    print(f"  FAS guardado: {stem}")


def plot_spectrum(record_id: str, label: str, processed, unit_scale: float,
                  flat_lookup: dict) -> None:
    """Plot PSa reportado vs recalculado."""
    flat_row = flat_lookup.get(record_id)
    if flat_row is None:
        print(f"  {record_id}: no flatfile data, skipping spectrum")
        return

    flat_series = pd.Series(flat_row._asdict())
    flat_data = extract_flatfile_intensities_for_record(flat_series)
    flatfile_tn = flat_data.get("Tn")
    if flatfile_tn is None or len(flatfile_tn) == 0:
        print(f"  {record_id}: no Tn in flatfile, skipping spectrum")
        return

    tn_arr = np.array(flatfile_tn)
    gravity_si = GRAVITY_CMS2 / 100.0  # m/s² or cm/s² depending on unit_scale

    csv_rows = []
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=False)

    for ci, comp in enumerate(COMPONENTS):
        ax = axes[ci]
        res = processed.components.get(comp)
        if res is None or res.status != "OK" or res.acc_corrected.size == 0:
            ax.set_title(f"Comp {comp} — no data")
            continue

        try:
            psa = compute_pseudo_spectral_acceleration(
                time=res.time,
                acc=res.acc_corrected,
                periods=tn_arr,
                damping=0.05,
            )
        except Exception as exc:
            ax.set_title(f"Comp {comp} — PSa error: {exc}")
            continue

        psa_converted_g = psa * unit_scale / GRAVITY_CMS2

        # Flatfile PSa
        psa_flat_key = f"PSa_{comp}"
        flat_psa = flat_data.get(psa_flat_key)
        if flat_psa is not None and len(flat_psa) == len(tn_arr):
            ax.loglog(tn_arr, flat_psa, lw=1.4, color="#ff7f0e", label="Reportado", zorder=3)
            for tn_v, fp, rp in zip(tn_arr, flat_psa, psa_converted_g):
                csv_rows.append({"component": comp, "period_s": round(tn_v, 4),
                                  "psa_reportado_g": round(float(fp), 6),
                                  "psa_recalculado_g": round(float(rp), 6)})
        ax.loglog(tn_arr, psa_converted_g, lw=1.2, color="#1f77b4",
                  ls="--", label="Recalculado", zorder=2)

        ax.set_title(f"Comp {comp}", fontsize=9)
        ax.set_xlabel("Periodo (s)")
        if ci == 0:
            ax.set_ylabel("PSa (g)")
        ax.legend(fontsize=7)

    fig.suptitle(f"{record_id} ({label})\nEspectro PSa — reportado vs recalculado (xi=5%)",
                 fontsize=10)
    fig.tight_layout()

    stem = f"{record_id}_{label}_spectrum"
    _savefig(fig, stem, VIS_DIR)
    if csv_rows:
        pd.DataFrame(csv_rows).to_csv(CSV_DIR / f"{stem}.csv", index=False)
    print(f"  Espectro guardado: {stem}")


def main() -> None:
    for d in [VIS_DIR, CSV_DIR]:
        d.mkdir(parents=True, exist_ok=True)

    config = _load_config()
    master_df = pd.read_csv(PROJECT_ROOT / "data/index/master_record_index.csv", low_memory=False)
    flatfiles = load_all_flatfiles(config["paths"], config.get("defaults", {}))
    flat_records = flatfiles["records"]
    flat_lookup = {str(r.RecordID): r for r in flat_records.itertuples(index=False)}

    # Write selection criteria
    sel_rows = [{"RecordID": rid, "label": lbl, "selection_reason": reason}
                for rid, lbl, reason in SELECTED_RECORDS]
    pd.DataFrame(sel_rows).to_csv(OUT_DIR / "hito3d_record_selection_criteria.csv", index=False)
    print("Criterios de seleccion guardados.")

    for record_id, label, reason in SELECTED_RECORDS:
        print(f"\n=== {record_id} ({label}) ===")
        h5_path = _get_h5_path(record_id, master_df)
        if h5_path is None:
            print(f"  SKIP: H5 no encontrado")
            continue

        try:
            processed = process_single_h5_bastias(h5_path, config)
        except Exception as exc:
            print(f"  ERROR procesando: {exc}")
            continue

        unit_scale = _detect_unit_scale(record_id, flat_lookup, processed)
        print(f"  unit_scale detectado: {unit_scale}")

        plot_waveforms(record_id, label, processed, unit_scale)
        plot_fas(record_id, label, processed, unit_scale)
        plot_spectrum(record_id, label, processed, unit_scale, flat_lookup)

    print(f"\nChequeo visual completado. Figuras en: {VIS_DIR}")


if __name__ == "__main__":
    main()
