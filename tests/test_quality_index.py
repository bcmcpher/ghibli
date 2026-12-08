"""Unit tests for dual-index scanner-invariant quality estimation (Q_abs + Q_rel)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ghibli.iqm.quality_index import (
    ScannerInvariantQualityModel,
    SiteRelativeQualityCalibrator,
    classify_dual_quality,
    load_default_t1w_q_abs_model,
    plot_dual_quality_quadrants,
    score_quality_table,
    select_tier1_columns,
)


def _make_multisite_toy(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    # 4 sites with huge scanner shift on snr_wm/fber AND realistic site-varying fail rates (shortcut trap!)
    site_specs = [("S1", -3.0, 0.05), ("S2", -1.0, 0.15), ("S3", 1.0, 0.35), ("S4", 3.0, 0.55)]
    for site, off, p_fail in site_specs:
        for _ in range(40):
            fail = int(rng.random() < p_fail)
            rows.append(
                {
                    "site": site,
                    "age": float(rng.uniform(20, 80)),
                    "fail": fail,
                    "iqm_cjv": float(rng.normal(0.45 + 0.25 * fail, 0.16)),
                    "iqm_cat_ncr": float(rng.normal(0.20 + 0.25 * fail, 0.16)),
                    "iqm_snr_wm": float(rng.normal(12.0 + off - 0.5 * fail, 0.9)),
                    "iqm_fber": float(rng.normal(500.0 + 180.0 * off - 20.0 * fail, 30.0)),
                }
            )
    return pd.DataFrame(rows)


def test_site_invariance_penalty_reduces_clean_site_variance() -> None:
    df = _make_multisite_toy(seed=11)
    feat_cols = ["iqm_cjv", "iqm_cat_ncr", "iqm_snr_wm", "iqm_fber"]
    y = df["fail"].to_numpy()
    clean = df[df["fail"] == 0]

    m_raw = ScannerInvariantQualityModel(lambda_ridge=0.5, lambda_site=0.0).fit(
        df, feat_cols, y, clean_ref_df=clean, clean_site_col="site"
    )
    m_inv = ScannerInvariantQualityModel(lambda_ridge=0.5, lambda_site=50.0).fit(
        df, feat_cols, y, clean_ref_df=clean, clean_site_col="site"
    )

    q_raw = m_raw.predict_q_abs(clean)
    q_inv = m_inv.predict_q_abs(clean)

    spread_raw = np.std([q_raw[clean["site"] == s].mean() for s in clean["site"].unique()])
    spread_inv = np.std([q_inv[clean["site"] == s].mean() for s in clean["site"].unique()])
    assert spread_inv < spread_raw * 0.5

    # Preset round-trip reproduces identical Q_abs and z_abs
    restored = ScannerInvariantQualityModel.from_preset_dict(m_inv.to_preset_dict())
    np.testing.assert_allclose(restored.predict_q_abs(df), m_inv.predict_q_abs(df), atol=1e-3)
    np.testing.assert_allclose(restored.predict_z_abs(df), m_inv.predict_z_abs(df), atol=1e-3)
    assert m_inv.predict_q_abs(df[df["fail"] == 0]).mean() > m_inv.predict_q_abs(df[df["fail"] == 1]).mean() + 20.0


def test_dual_index_option_a_and_b_components_and_whole_site() -> None:
    df = _make_multisite_toy(seed=23)
    assert select_tier1_columns(list(df.columns), modality="T1w") == ["iqm_cjv", "iqm_cat_ncr"]
    assert select_tier1_columns(["iqm_fd_mean", "iqm_tsnr", "iqm_gcor"], modality="bold") == [
        "iqm_fd_mean",
        "iqm_gcor",
    ]
    assert select_tier1_columns(["iqm_gradient_table_ratio", "iqm_raw_b0_snr"], modality="dwi") == [
        "iqm_gradient_table_ratio",
    ]

    tier1 = select_tier1_columns(list(df.columns))
    m_abs = ScannerInvariantQualityModel(lambda_ridge=0.5, lambda_site=20.0).fit(
        df, tier1, df["fail"].to_numpy(), clean_ref_df=df[df["fail"] == 0], clean_site_col="site"
    )

    # Create a new site S_BAD where EVERY scan is degraded (whole-site failure)
    rng = np.random.default_rng(99)
    bad_site = pd.DataFrame(
        {
            "site": ["S_BAD"] * 30,
            "age": rng.uniform(20, 80, 30),
            "iqm_cjv": rng.normal(0.95, 0.06, 30),
            "iqm_cat_ncr": rng.normal(0.75, 0.06, 30),
            "iqm_snr_wm": rng.normal(6.0, 0.5, 30),
            "iqm_fber": rng.normal(120.0, 15.0, 30),
        }
    )
    cal = SiteRelativeQualityCalibrator(min_site_n=8).fit(
        pd.concat([df, bad_site], ignore_index=True),
        ["iqm_cjv", "iqm_cat_ncr", "iqm_snr_wm", "iqm_fber"],
        site_col="site",
        covar_cols=["age"],
    )
    q_abs_bad = m_abs.predict_q_abs(bad_site)
    z_abs_bad = m_abs.predict_z_abs(bad_site)
    rel_out = cal.transform(bad_site, site_col="site", return_components=True)
    assert isinstance(rel_out, tuple)
    summary_df, z_df, contrib_df = rel_out
    assert list(z_df.columns) == ["z_cjv", "z_cat_ncr", "z_snr_wm", "z_fber"]
    assert contrib_df.shape == (30, 4)
    assert "top3_culprits" in summary_df.columns

    # Option A default: Q_abs in [0, 100] vs q_rel_pct in [0, 100]
    quads_a = classify_dual_quality(q_abs_bad, summary_df["q_rel_pct"].to_numpy(), mode="pct")
    assert float(np.mean(q_abs_bad < 50.0)) > 0.90
    assert float(np.mean(quads_a == "whole_site_degradation")) > 0.70

    # Option B: signed (z_abs, z_rel)
    quads_b = classify_dual_quality(z_abs_bad, summary_df["z_rel"].to_numpy(), mode="z")
    assert float(np.mean(quads_b == "whole_site_degradation")) > 0.70


def test_default_t1w_q_abs_preset_single_scan_inference() -> None:
    mod = load_default_t1w_q_abs_model()
    clean_scan = pd.DataFrame([{"cjv": 0.48, "cnr": 2.4, "rpve_wm": 0.34, "wm2max": 0.55, "cat_ncr": 0.06}])
    degraded_scan = pd.DataFrame([{"cjv": 0.85, "cnr": 1.3, "rpve_wm": 0.55, "wm2max": 0.40, "cat_ncr": 0.14}])
    q_clean = float(mod.predict_q_abs(clean_scan)[0])
    q_deg = float(mod.predict_q_abs(degraded_scan)[0])
    assert 0.0 <= q_deg < q_clean <= 100.0
    assert q_clean - q_deg > 25.0


def test_score_quality_table_and_quadrant_plot(tmp_path: Path) -> None:
    df = _make_multisite_toy(seed=41)
    df["subject"] = [f"{i:03d}" for i in range(len(df))]
    df["modality"] = "T1w"
    scored, z_comp = score_quality_table(df, site_col="site", covar_cols=["age"], min_site_n=8)
    assert {"q_abs", "z_abs", "q_rel_pct", "z_rel", "q_rel_mag", "top3_culprits", "quadrant"}.issubset(scored.columns)
    assert (scored["q_rel_status"] == "calibrated").all()
    assert len(z_comp) == len(df)
    png = plot_dual_quality_quadrants(scored, tmp_path / "quads.png", mode="pct")
    assert png.exists() and png.stat().st_size > 1000
