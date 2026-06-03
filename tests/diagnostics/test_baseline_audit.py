import numpy as np

from filtering_effect.replication.baseline_audit import audit_baseline_variants, polynomial_fit_diagnostics


def test_audit_baseline_variants_returns_rows():
    time = np.linspace(0.0, 20.0, 2001)
    acc = 0.1 * np.sin(2 * np.pi * 1.0 * time)
    df = audit_baseline_variants(time, acc, order=3, time_origin_options=["zero_based"], record_id="r1", component="N")
    assert not df.empty
    assert "polynomial_fit_rmse" in df.columns
    assert df.iloc[0]["baseline_status"] in {"OK_NO_H5_DISPLACEMENT", "SKIPPED_PLACEHOLDER"}


def test_polynomial_fit_diagnostics_lengths_match():
    time = np.linspace(0.0, 10.0, 1001)
    acc = np.ones_like(time) * 0.01
    out = polynomial_fit_diagnostics(time, acc, order=3, constrain_0_1=True)
    assert out["disp_raw"].shape == time.shape
    assert out["poly_disp"].shape == time.shape
    assert out["disp_corrected"].shape == time.shape
