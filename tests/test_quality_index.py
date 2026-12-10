"""Unit tests for dual-index scanner-invariant quality estimation (Q_abs + Q_rel)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ghibli.iqm.quality_index import (
    ScannerInvariantQualityModel,
    ScannerInvariantRegressor,
    SiteRelativeQualityCalibrator,
    aggregate_federated_moments,
    classify_dual_quality,
    compute_longitudinal_qc_deltas,
    compute_site_moments,
    fit_federated_b_abs,
    load_default_bold_q_abs_model,
    load_default_dwi_q_abs_model,
    load_default_q_abs_model,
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


def _make_multisite_brain_age_toy(seed: int = 19) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    # Sites differ in BOTH scanner offset AND mean age (realistic site-age confounding shortcut!)
    specs = [
        ("S1", -2.5, 25.0, 50.0),
        ("S2", -0.8, 35.0, 60.0),
        ("S3", +1.0, 45.0, 70.0),
        ("S4", +2.5, 55.0, 80.0),
    ]
    for site, off, a_lo, a_hi in specs:
        for _ in range(45):
            age = float(rng.uniform(a_lo, a_hi))
            a_std = (age - 50.0) / 15.0
            rows.append(
                {
                    "site": site,
                    "age": age,
                    "roi_bio1": float(-0.9 * a_std + rng.normal(0.0, 0.45)),
                    "roi_bio2": float(-0.7 * a_std + rng.normal(0.0, 0.45)),
                    "roi_site1": float(-0.3 * a_std + off + rng.normal(0.0, 0.25)),
                    "roi_site2": float(-0.3 * a_std + 0.9 * off + rng.normal(0.0, 0.25)),
                }
            )
    return pd.DataFrame(rows)


def test_scanner_invariant_regressor_b_abs_and_federated_exact_equivalence() -> None:
    df = _make_multisite_brain_age_toy(seed=19)
    feats = ["roi_bio1", "roi_bio2", "roi_site1", "roi_site2"]
    y = df["age"].to_numpy()

    m_raw = ScannerInvariantRegressor(lambda_ridge=0.1, lambda_site=0.0, clip_z=100.0).fit(
        df, feats, y, site_col="site"
    )
    m_inv = ScannerInvariantRegressor(
        lambda_ridge=0.1, lambda_site=20.0, clip_z=100.0, residualize_target=True
    ).fit(df, feats, y, site_col="site")

    # Test on an unseen site with reversed scanner offset (-3.5) and broad age span
    rng = np.random.default_rng(77)
    ages_unseen = rng.uniform(30.0, 70.0, 40)
    a_std = (ages_unseen - 50.0) / 15.0
    unseen = pd.DataFrame(
        {
            "roi_bio1": -0.9 * a_std + rng.normal(0.0, 0.45, 40),
            "roi_bio2": -0.7 * a_std + rng.normal(0.0, 0.45, 40),
            "roi_site1": -0.3 * a_std - 3.5 + rng.normal(0.0, 0.25, 40),
            "roi_site2": -0.3 * a_std - 3.15 + rng.normal(0.0, 0.25, 40),
        }
    )
    mae_raw = float(np.mean(np.abs(m_raw.predict_gap(unseen, ages_unseen))))
    mae_inv = float(np.mean(np.abs(m_inv.predict_gap(unseen, ages_unseen))))
    assert mae_inv < mae_raw * 0.75

    # Preset JSON serialization round-trip
    restored = ScannerInvariantRegressor.from_preset_dict(m_inv.to_preset_dict())
    np.testing.assert_allclose(restored.predict(unseen), m_inv.predict(unseen), atol=1e-3)

    # Exact federated equivalence (zero raw subject rows shared across sites)
    payloads = [
        compute_site_moments(grp, feats, site_id=str(s), target_col="age")
        for s, grp in df.groupby("site")
    ]
    agg = aggregate_federated_moments(payloads, residualize_target=True)
    assert agg["n_sites"] == 4 and agg["n_total"] == len(df)
    m_fed = fit_federated_b_abs(
        payloads, lambda_ridge=0.1, lambda_site=20.0, residualize_target=True, clip_z=100.0
    )
    assert m_fed.weights_ is not None and m_inv.weights_ is not None
    assert m_fed.sigma_site_ is not None and m_inv.sigma_site_ is not None
    np.testing.assert_allclose(m_fed.sigma_site_, m_inv.sigma_site_, atol=1e-6)
    np.testing.assert_allclose(m_fed.weights_, m_inv.weights_, atol=1e-6)
    np.testing.assert_allclose(m_fed.bias_, m_inv.bias_, atol=1e-6)
    np.testing.assert_allclose(m_fed.predict(unseen), m_inv.predict(unseen), atol=1e-6)


def test_longitudinal_q_rel_subject_clustering_and_delta_qc_and_velocity() -> None:
    rng = np.random.default_rng(55)
    # 1. Subject-clustered Q_rel guardrail: 15 subjects x 4 closely correlated visits = 60 rows
    rows = []
    for s_i in range(15):
        base = rng.normal(0.0, 1.0, size=4)
        for v_i in range(4):
            obs = base + rng.normal(0.0, 0.15, size=4)
            rows.append(
                {
                    "site": "Site1",
                    "subject": f"sub-{s_i:02d}",
                    "visit": v_i,
                    "iqm_cjv": 0.50 + 0.05 * obs[0],
                    "iqm_cnr": 2.20 + 0.25 * obs[1],
                    "iqm_cat_ncr": 0.10 + 0.02 * obs[2],
                    "iqm_rpve_wm": 0.35 + 0.04 * obs[3],
                }
            )
    tr_long = pd.DataFrame(rows)
    feats = ["iqm_cjv", "iqm_cnr", "iqm_cat_ncr", "iqm_rpve_wm"]

    # Held-out brand-new subjects from the exact same site distribution
    new_rows = []
    for s_i in range(40):
        obs = rng.normal(0.0, 1.0, size=4) + rng.normal(0.0, 0.15, size=4)
        new_rows.append(
            {
                "site": "Site1",
                "subject": f"new-{s_i:02d}",
                "visit": 0,
                "iqm_cjv": 0.50 + 0.05 * obs[0],
                "iqm_cnr": 2.20 + 0.25 * obs[1],
                "iqm_cat_ncr": 0.10 + 0.02 * obs[2],
                "iqm_rpve_wm": 0.35 + 0.04 * obs[3],
            }
        )
    te_new = pd.DataFrame(new_rows)
    cal_clust = SiteRelativeQualityCalibrator(min_site_n=8).fit(
        tr_long, feats, site_col="site", subject_col="subject", time_col="visit"
    )
    sc_clust = cal_clust.transform(te_new, site_col="site")
    assert np.all(np.isfinite(sc_clust["q_rel_pct"].to_numpy()))

    # 2. Longitudinal ΔQ_abs & q_rel_delta_pct catch a degraded follow-up visit
    tr_long_deg = tr_long.copy()
    # Degrade visit 3 of sub-00 sharply (motion spike)
    bad_mask = (tr_long_deg["subject"] == "sub-00") & (tr_long_deg["visit"] == 3)
    tr_long_deg.loc[bad_mask, "iqm_cjv"] = 0.95
    tr_long_deg.loc[bad_mask, "iqm_cnr"] = 1.05
    tr_long_deg.loc[bad_mask, "iqm_rpve_wm"] = 0.62

    scored_long, _ = score_quality_table(
        tr_long_deg,
        site_col="site",
        subject_col="subject",
        time_col="visit",
        min_site_n=8,
        longitudinal_drop_thresh=-10.0,
    )
    assert {"delta_q_abs_base", "delta_q_abs_prev", "q_rel_delta_pct", "longitudinal_qc_drop"}.issubset(
        scored_long.columns
    )
    bad_row = scored_long.loc[bad_mask].iloc[0]
    assert bool(bad_row["longitudinal_qc_drop"]) is True
    assert float(bad_row["delta_q_abs_base"]) < -15.0
    assert float(bad_row["q_rel_delta_pct"]) < 5.0
    # Clean follow-ups should mostly NOT trigger longitudinal_qc_drop
    clean_fu = scored_long[(scored_long["visit"] > 0) & (~bad_mask)]
    assert float(clean_fu["longitudinal_qc_drop"].mean()) < 0.10

    # Direct helper check
    deltas_only = compute_longitudinal_qc_deltas(
        scored_long, subject_col="subject", time_col="visit", feature_cols=feats
    )
    assert bool(deltas_only.loc[bad_mask, "longitudinal_qc_drop"].iloc[0]) is True

    # 3. ScannerInvariantRegressor.predict_velocity tracks accelerated aging cleanly
    ba_df = _make_multisite_brain_age_toy(seed=19)
    ba_feats = ["roi_bio1", "roi_bio2", "roi_site1", "roi_site2"]
    reg = ScannerInvariantRegressor(lambda_ridge=0.1, lambda_site=10.0).fit(
        ba_df, ba_feats, ba_df["age"].to_numpy(), site_col="site"
    )
    # 2 subjects over 4 years: normal aging (+1 yr/yr) vs accelerated aging (+2.5 yr/yr)
    vel_rows = []
    for subj, rate in [("normal", 1.0), ("accel", 2.5)]:
        for t_yr in (0.0, 2.0, 4.0):
            eff_age = 60.0 + rate * t_yr
            a_std = (eff_age - 50.0) / 15.0
            vel_rows.append(
                {
                    "subject": subj,
                    "year": t_yr,
                    "roi_bio1": -0.9 * a_std,
                    "roi_bio2": -0.7 * a_std,
                    "roi_site1": -0.3 * a_std,
                    "roi_site2": -0.3 * a_std,
                }
            )
    vel_out = reg.predict_velocity(pd.DataFrame(vel_rows), subject_col="subject", time_col="year")
    v_norm = float(vel_out.loc[2, "b_abs_velocity"])
    v_accel = float(vel_out.loc[5, "b_abs_velocity"])
    assert v_accel > v_norm * 1.8


def test_cloglog_link_boundary_alignment_and_legacy_preset_compat() -> None:
    df = _make_multisite_toy(seed=31)
    feats = ["iqm_cjv", "iqm_cat_ncr"]
    y = df["fail"].to_numpy()
    clean = df[df["fail"] == 0]

    m_cl = ScannerInvariantQualityModel(lambda_ridge=0.5, lambda_site=10.0, link="cloglog").fit(
        df, feats, y, clean_ref_df=clean, clean_site_col="site"
    )
    m_lg = ScannerInvariantQualityModel(lambda_ridge=0.5, lambda_site=10.0, link="logit").fit(
        df, feats, y, clean_ref_df=clean, clean_site_col="site"
    )

    # Option A (Q_abs >= 50) and Option B (z_abs >= 0) stay strictly aligned for both links
    for mod in (m_cl, m_lg):
        q = mod.predict_q_abs(df)
        z = mod.predict_z_abs(df)
        p_fail = mod.predict_fail_prob(df)
        np.testing.assert_allclose(q / 100.0 + p_fail, 1.0, atol=1e-6)
        assert np.array_equal(q >= 50.0, z >= 0.0)
        restored = ScannerInvariantQualityModel.from_preset_dict(mod.to_preset_dict())
        assert restored.link == mod.link
        np.testing.assert_allclose(restored.predict_q_abs(df), q, atol=1e-3)
        np.testing.assert_allclose(restored.predict_z_abs(df), z, atol=1e-3)

    # Legacy preset dicts omitting "link" default to "logit" for exact backward compatibility
    legacy_dict = m_lg.to_preset_dict()
    legacy_dict.pop("link", None)
    restored_legacy = ScannerInvariantQualityModel.from_preset_dict(legacy_dict)
    assert restored_legacy.link == "logit"
    np.testing.assert_allclose(restored_legacy.predict_q_abs(df), m_lg.predict_q_abs(df), atol=1e-3)

    # Both default cloglog and legacy logit presets work for single-scan inference
    m_def_cl = load_default_t1w_q_abs_model(link="cloglog")
    m_def_lg = load_default_t1w_q_abs_model(link="logit")
    assert m_def_cl.link == "cloglog" and m_def_lg.link == "logit"


def test_q_rel_loo_log_t_eliminates_ceiling_pileup_and_small_n_fpr_inflation() -> None:
    rng = np.random.default_rng(101)
    # Heavy-tailed t(df=3) synthetic IQMs (p=24): legacy chi2 piles near 100 at large N
    # and inflates FPR at small N, whereas loo_log_t stays calibrated in both regimes.
    n_large, p = 180, 24
    X_large = rng.standard_t(df=3.0, size=(n_large, p))
    cols = [f"iqm_f{j:02d}" for j in range(p)]
    df_large = pd.DataFrame(X_large, columns=cols)
    df_large["site"] = "S1"

    cal_new = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode="loo_log_t")
    s_new = cal_new.fit_transform(df_large, cols, site_col="site")
    assert isinstance(s_new, pd.DataFrame)
    v_new = s_new["q_rel_pct"].to_numpy()
    assert 35.0 <= float(np.median(v_new)) <= 65.0
    assert float(np.mean(v_new > 98.0)) < 0.08
    assert float(np.mean(v_new < 10.0)) < 0.18

    # Small-N OOS check (n_tr = 10, p = 24): legacy chi2 over-flags, loo_log_t stays controlled
    X_tr = rng.standard_t(df=3.0, size=(10, p))
    X_te = rng.standard_t(df=3.0, size=(80, p))
    df_tr = pd.DataFrame(X_tr, columns=cols).assign(site="S_SMALL")
    df_te = pd.DataFrame(X_te, columns=cols).assign(site="S_SMALL")

    cal_small_new = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode="loo_log_t").fit(
        df_tr, cols, site_col="site"
    )
    cal_small_old = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode="chi2").fit(
        df_tr, cols, site_col="site"
    )
    s_te_new = cal_small_new.transform(df_te, site_col="site")
    s_te_old = cal_small_old.transform(df_te, site_col="site")
    assert isinstance(s_te_new, pd.DataFrame) and isinstance(s_te_old, pd.DataFrame)
    fpr_new = float(np.mean(s_te_new["q_rel_pct"].to_numpy() < 10.0))
    fpr_old = float(np.mean(s_te_old["q_rel_pct"].to_numpy() < 10.0))
    assert fpr_new < 0.25
    assert fpr_new < fpr_old


def test_multimodal_bold_dwi_clinical_presets_and_auto_dispatch() -> None:
    # 1. Physics sign constraints enforce ARTIFACT_DIRECTION bounds strictly
    df = _make_multisite_toy(seed=61)
    m_signed = ScannerInvariantQualityModel(lambda_ridge=0.5, lambda_site=10.0, sign_constrained=True).fit(
        df, ["iqm_cjv", "iqm_cat_ncr", "iqm_snr_wm"], df["fail"].to_numpy(), clean_ref_df=df[df["fail"] == 0], clean_site_col="site"
    )
    w = m_signed.feature_weights()
    assert w["cjv"] >= 0.0 and w["cat_ncr"] >= 0.0 and w["snr_wm"] <= 0.0

    # 2. BOLD preset discriminates clean vs high-motion/ghosting run
    m_bold = load_default_bold_q_abs_model()
    b_clean = pd.DataFrame([{"fd_mean": 0.06, "fd_max": 0.18, "fd_perc": 0.0, "dvars_std": 1.08, "gsr_y": 0.03, "aqi": 0.006, "aor": 0.001}])
    b_bad = pd.DataFrame([{"fd_mean": 0.35, "fd_max": 2.0, "fd_perc": 25.0, "dvars_std": 1.45, "gsr_y": 0.16, "aqi": 0.08, "aor": 0.015}])
    assert float(m_bold.predict_q_abs(b_clean)[0]) > float(m_bold.predict_q_abs(b_bad)[0]) + 30.0

    # 3. DWI preset discriminates clean vs high-motion AND catches flipped .bvec (gradient_table_ratio)
    m_dwi = load_default_dwi_q_abs_model()
    d_clean = pd.DataFrame([{"raw_neighbor_corr": 0.90, "raw_num_bad_slices": 0.0, "gradient_table_ratio": 1.0, "mean_fd": 0.25, "max_fd": 0.85, "gsr_y_b0": 0.01}])
    d_flip = d_clean.assign(gradient_table_ratio=1.83)
    d_mot = d_clean.assign(mean_fd=1.2, max_fd=4.5, raw_num_bad_slices=18.0)
    q_d_clean = float(m_dwi.predict_q_abs(d_clean)[0])
    q_d_flip = float(m_dwi.predict_q_abs(d_flip)[0])
    q_d_mot = float(m_dwi.predict_q_abs(d_mot)[0])
    assert q_d_clean > q_d_flip + 35.0
    assert q_d_clean > q_d_mot + 20.0

    # 4. Mask-free clinical T1w preset ignores rpve_wm / cjv lesion inflation while still flagging blur/contrast loss
    m_clin = load_default_t1w_q_abs_model(clinical_lesion_robust=True)
    assert "rpve_wm" not in m_clin.feature_weights() and "cjv" not in m_clin.feature_weights()
    t1_clean = pd.DataFrame([{"cnr": 2.4, "wm2max": 0.55, "laplacian_var": 0.14, "gibbs_ringing_index": 1.15}])
    t1_deg = pd.DataFrame([{"cnr": 1.1, "wm2max": 0.30, "laplacian_var": 0.04, "gibbs_ringing_index": 1.90}])
    assert float(m_clin.predict_q_abs(t1_clean)[0]) > float(m_clin.predict_q_abs(t1_deg)[0]) + 25.0

    # 5. Automatic modality dispatch inside score_quality_table (T1w + bold + dwi in one table!)
    assert load_default_q_abs_model("bold").feature_cols == m_bold.feature_cols
    assert load_default_q_abs_model("dwi").feature_cols == m_dwi.feature_cols
    mixed = pd.DataFrame(
        [
            {"subject": "01", "modality": "T1w", "site": "S1", "iqm_cjv": 0.48, "iqm_cnr": 2.4, "iqm_rpve_wm": 0.35, "iqm_wm2max": 0.55},
            {"subject": "01", "modality": "bold", "site": "S1", "iqm_fd_mean": 0.06, "iqm_fd_max": 0.18, "iqm_dvars_std": 1.08, "iqm_gsr_y": 0.03},
            {"subject": "01", "modality": "dwi", "site": "S1", "iqm_raw_neighbor_corr": 0.90, "iqm_gradient_table_ratio": 1.0, "iqm_mean_fd": 0.25, "iqm_max_fd": 0.85},
        ]
    )
    scored_mix, _ = score_quality_table(mixed, site_col="site", min_site_n=8)
    assert scored_mix["q_abs"].notna().all()
    assert (scored_mix["q_abs"] > 50.0).all()


def test_extractor_exclude_mask_dir_and_cli_longitudinal_flags(tmp_path: Path) -> None:
    import nibabel as nib
    from typer.testing import CliRunner

    from ghibli.cli import app
    from ghibli.iqm.extractor import extract_iqms_for_bids_dir

    # Minimal 1-subject BIDS + lesion mask dir check
    bids = tmp_path / "bids"
    anat = bids / "sub-01" / "anat"
    anat.mkdir(parents=True)
    rng = np.random.default_rng(7)
    vol = np.zeros((32, 32, 32), dtype=np.float32)
    vol[6:26, 6:26, 6:26] = 100.0 + rng.normal(0.0, 5.0, (20, 20, 20))
    vol[10:15, 10:15, 10:15] = 20.0  # focal dark lesion
    aff = np.eye(4, dtype=np.float64)
    nib.save(nib.Nifti1Image(vol, aff), anat / "sub-01_T1w.nii.gz")

    masks = tmp_path / "masks"
    m_anat = masks / "sub-01" / "anat"
    m_anat.mkdir(parents=True)
    m = np.zeros((32, 32, 32), dtype=np.uint8)
    m[10:15, 10:15, 10:15] = 1
    nib.save(nib.Nifti1Image(m, aff), m_anat / "sub-01_label-lesion_mask.nii.gz")

    df_unm = extract_iqms_for_bids_dir(bids, tmp_path / "unm.tsv", device="cpu")
    df_msk = extract_iqms_for_bids_dir(bids, tmp_path / "msk.tsv", exclude_mask_dir=masks, device="cpu")
    assert len(df_unm) == 1 and len(df_msk) == 1
    assert np.isfinite(df_msk["iqm_cjv"].iloc[0])

    # CLI qc-index longitudinal + clinical-lesion-robust + calibration-mode smoke test
    rows = []
    for s_i in range(10):
        for v_i in range(2):
            rows.append(
                {
                    "subject": f"sub-{s_i:02d}",
                    "visit": v_i,
                    "site": "SiteA",
                    "modality": "T1w",
                    "iqm_cjv": 0.50 + 0.02 * rng.normal(),
                    "iqm_cnr": 2.30 + 0.10 * rng.normal(),
                    "iqm_wm2max": 0.55 + 0.02 * rng.normal(),
                    "iqm_rpve_wm": 0.35 + 0.02 * rng.normal(),
                    "iqm_laplacian_var": 0.12 + 0.01 * rng.normal(),
                }
            )
    in_tsv = tmp_path / "long_iqms.tsv"
    pd.DataFrame(rows).to_csv(in_tsv, sep="\t", index=False)
    out_tsv = tmp_path / "qc_out.tsv"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "qc-index",
            "--iqms-tsv",
            str(in_tsv),
            "--site-col",
            "site",
            "--subject-col",
            "subject",
            "--time-col",
            "visit",
            "--clinical-lesion-robust",
            "--calibration-mode",
            "loo_log_t",
            "--link",
            "cloglog",
            "--out",
            str(out_tsv),
        ],
    )
    assert res.exit_code == 0, res.output
    out_df = pd.read_csv(out_tsv, sep="\t")
    assert {"q_abs", "q_rel_pct", "delta_q_abs_base", "q_rel_delta_pct", "longitudinal_qc_drop"}.issubset(
        out_df.columns
    )


def test_hpc_subject_sharding_sidecar_site_and_merge_iqms(tmp_path: Path) -> None:
    import json

    import nibabel as nib
    from typer.testing import CliRunner

    from ghibli.cli import app

    bids = tmp_path / "bids"
    rng = np.random.default_rng(19)
    aff = np.eye(4, dtype=np.float64)
    for s_i, serial in enumerate(["SER1", "SER1", "SER2", "SER2"]):
        anat = bids / f"sub-{s_i:02d}" / "anat"
        anat.mkdir(parents=True)
        vol = np.zeros((32, 32, 32), dtype=np.float32)
        vol[6:26, 6:26, 6:26] = 100.0 + rng.normal(0.0, 5.0, (20, 20, 20))
        nib.save(nib.Nifti1Image(vol, aff), anat / f"sub-{s_i:02d}_T1w.nii.gz")
        (anat / f"sub-{s_i:02d}_T1w.json").write_text(
            json.dumps({"Manufacturer": "Siemens", "ManufacturersModelName": "Prisma", "MagneticFieldStrength": 3, "DeviceSerialNumber": serial})
        )

    runner = CliRunner()
    shards = tmp_path / "shards"
    for idx in range(2):
        r = runner.invoke(
            app,
            [
                "extract-iqms",
                "--bids-dir",
                str(bids),
                "--shard-index",
                str(idx),
                "--num-shards",
                "2",
                "--device",
                "cpu",
                "--out",
                str(shards / f"iqms_{idx}.tsv"),
            ],
        )
        assert r.exit_code == 0, r.output

    merged_tsv = tmp_path / "merged.tsv"
    r_m = runner.invoke(
        app,
        [
            "merge-iqms",
            "--inputs",
            str(shards / "iqms_*.tsv"),
            "--inputs",
            str(shards / "iqms_0.tsv"),  # duplicate shard to test deduplication
            "--out",
            str(merged_tsv),
        ],
    )
    assert r_m.exit_code == 0, r_m.output
    mdf = pd.read_csv(merged_tsv, sep="\t", dtype={"subject": str})
    assert len(mdf) == 4
    assert set(mdf["subject"]) == {"00", "01", "02", "03"}
    assert set(mdf["sidecar_site"]) == {"Siemens_Prisma_3T_SER1", "Siemens_Prisma_3T_SER2"}


def test_bio_ref_df_reduces_external_age_drift() -> None:
    rng = np.random.default_rng(42)
    n_train = 180
    fail = (rng.random(n_train) < 0.35).astype(int)
    # Training cohort has narrow age range (10-25), so age confounding is invisible in-sample
    train_df = pd.DataFrame(
        {
            "site": rng.choice(["S1", "S2", "S3"], size=n_train),
            "iqm_cjv": rng.normal(0.50 + 0.35 * fail, 0.14, size=n_train),
            "iqm_cat_ncr": rng.normal(0.20 + 0.35 * fail, 0.14, size=n_train),
        }
    )
    # Unlabeled external lifespan cohort (ages 20-85) where cjv drifts strongly with healthy aging
    # while cat_ncr stays age-invariant
    n_bio = 240
    age = rng.uniform(20.0, 85.0, size=n_bio)
    age_z = (age - age.mean()) / age.std()
    bio_df = pd.DataFrame(
        {
            "age": age,
            "iqm_cjv": 0.50 + 0.30 * age_z + rng.normal(0.0, 0.08, size=n_bio),
            "iqm_cat_ncr": 0.20 + rng.normal(0.0, 0.08, size=n_bio),
        }
    )
    feats = ["iqm_cjv", "iqm_cat_ncr"]
    m_base = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0, lambda_bio=0.0).fit(
        train_df, feats, fail
    )
    m_bio = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0, lambda_bio=50.0).fit(
        train_df, feats, fail, bio_covar_cols=["age"], bio_ref_df=bio_df
    )
    corr_base = abs(float(np.corrcoef(m_base.predict_q_abs(bio_df), age)[0, 1]))
    corr_bio = abs(float(np.corrcoef(m_bio.predict_q_abs(bio_df), age)[0, 1]))
    assert corr_bio < corr_base * 0.4
    assert m_bio.predict_q_abs(train_df[fail == 0]).mean() > m_bio.predict_q_abs(train_df[fail == 1]).mean() + 20.0


def test_leading_zero_subject_ids_preserved_in_merge_and_load_tsv(tmp_path: Path) -> None:
    from ghibli.cli import _load_tsv
    from ghibli.iqm import merge_iqm_shards

    s0 = tmp_path / "s0.tsv"
    s1 = tmp_path / "s1.tsv"
    pd.DataFrame(
        [
            {"scan_id": "sub-0202_T1w", "subject": "0202", "session": "01", "sidecar_site": "001234", "iqm_cjv": 0.55},
        ]
    ).to_csv(s0, sep="\t", index=False)
    pd.DataFrame(
        [
            {"scan_id": "sub-0005_T1w", "subject": "0005", "session": "02", "sidecar_site": "001234", "iqm_cjv": 0.61},
        ]
    ).to_csv(s1, sep="\t", index=False)

    out = tmp_path / "merged.tsv"
    merged = merge_iqm_shards([s0, s1], out_tsv=out)
    assert list(merged["subject"]) == ["0005", "0202"]
    assert list(merged["session"]) == ["02", "01"]
    assert list(merged["sidecar_site"]) == ["001234", "001234"]

    loaded = _load_tsv(out)
    assert list(loaded["subject"]) == ["0005", "0202"]
    assert list(loaded["session"]) == ["02", "01"]


def test_q_abs_preset_registry_provenance_and_cli_selection(tmp_path: Path) -> None:
    import json

    from typer.testing import CliRunner

    from ghibli.cli import app
    from ghibli.iqm import Q_ABS_PRESET_REGISTRY, list_q_abs_presets, load_q_abs_preset

    expected_names = {
        "t1w_default",
        "t1w_lifespan_linear",
        "t1w_motion_sensitive",
        "t1w_clinical",
        "t1w_clinical_abide_only",
        "t1w_legacy_logit",
        "bold_default",
        "dwi_default",
    }
    assert expected_names.issubset(set(Q_ABS_PRESET_REGISTRY))

    rows = list_q_abs_presets()
    assert len(rows) == len(Q_ABS_PRESET_REGISTRY)
    for row in rows:
        assert row["training_cohorts"] and row["target"]
        mod = load_q_abs_preset(row["name"])
        assert len(mod.feature_cols) == row["n_features"]

    # CLI `list-presets --json` returns complete catalog
    runner = CliRunner()
    r_list = runner.invoke(app, ["list-presets", "--json"])
    assert r_list.exit_code == 0, r_list.output
    parsed = json.loads(r_list.output)
    assert {p["name"] for p in parsed} == set(Q_ABS_PRESET_REGISTRY)

    # CLI `qc-index --preset t1w_lifespan_linear` applies named preset to T1w while preserving BOLD dispatch
    in_tsv = tmp_path / "mixed.tsv"
    out_tsv = tmp_path / "scored.tsv"
    pd.DataFrame(
        [
            {"scan_id": "sub-01_T1w", "subject": "01", "modality": "T1w", "site": "S1", "iqm_cjv": 0.48, "iqm_cnr": 2.4, "iqm_rpve_wm": 0.35, "iqm_wm2max": 0.55},
            {"scan_id": "sub-01_bold", "subject": "01", "modality": "bold", "site": "S1", "iqm_fd_mean": 0.06, "iqm_fd_max": 0.18, "iqm_dvars_std": 1.08, "iqm_gsr_y": 0.03},
        ]
    ).to_csv(in_tsv, sep="\t", index=False)
    r_qc = runner.invoke(
        app,
        ["qc-index", "--iqms-tsv", str(in_tsv), "--site-col", "site", "--preset", "t1w_lifespan_linear", "--out", str(out_tsv)],
    )
    assert r_qc.exit_code == 0, r_qc.output
    out_df = pd.read_csv(out_tsv, sep="\t")
    assert out_df["q_abs"].notna().all()
    assert (out_df["q_abs"] > 50.0).all()






