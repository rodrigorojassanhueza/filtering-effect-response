import numpy as np

from filtering_effect.replication.snr_smoothing_audit import compute_snr_construction_curves, run_snr_smoothing_audit


def _synthetic_record():
    time = np.linspace(0.0, 40.0, 4001)
    acc = 0.01 * np.sin(2 * np.pi * 0.3 * time)
    acc[(time >= 12.0) & (time <= 24.0)] += 1.0 * np.sin(2 * np.pi * 1.0 * time[(time >= 12.0) & (time <= 24.0)])
    metadata = {
        "NoiseStart": 0.0,
        "tP_rec": 10.0,
        "tS_rec": 12.0,
        "S_end": 24.0,
        "CodaStart": 24.0,
        "CodaEnd": 35.0,
    }
    return {"RecordID": "synthetic", "time": time, "acc": acc, "metadata": metadata, "flc_h5": 0.2}


def test_snr_construction_curves_have_matching_shapes():
    record = _synthetic_record()
    curves = compute_snr_construction_curves(record["time"], record["acc"], record["metadata"], b_values=[10, 20])
    assert "smooth_ratio_b20" in curves
    assert "ratio_of_smoothed_fas_b20" in curves
    assert curves["smooth_ratio_b20"]["freq"].shape == curves["smooth_ratio_b20"]["snr"].shape
    assert np.isfinite(curves["smooth_ratio_b20"]["snr"]).sum() > 0


def test_run_snr_smoothing_audit_returns_variants():
    record = _synthetic_record()
    config = {
        "processing": {
            "snr": {"threshold": 3.0, "flc_min_hz": 0.02},
            "integrated_processing_audit": {
                "snr": {
                    "threshold": 3.0,
                    "konno_b_values": [10, 20],
                    "smoothing_methods": ["smooth_ratio", "ratio_of_smoothed_fas"],
                    "crossing_rules": ["first_crossing", "first_persistent_crossing"],
                    "persistent_crossing": {"min_consecutive_points": 2, "min_bandwidth_hz": 0.01},
                }
            },
        }
    }
    df = run_snr_smoothing_audit(record, "N", config)
    assert {"smoothing_method", "konno_b", "crossing_rule", "f_lc_selected"}.issubset(df.columns)
    assert len(df) >= 4
