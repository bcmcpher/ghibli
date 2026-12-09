"""Unit tests for Track 2B distributional, longitudinal, OT, and adversarial cVAE harmonizers."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ghibli.harmonization.distributional import (
    fit_transform_adversarial_cvae_split,
    fit_transform_bures_wasserstein_ot_split,
    fit_transform_combat_gam_split,
    fit_transform_longitudinal_bw_ot_split,
    fit_transform_longitudinal_combat_split,
    fit_transform_quantile_barycenter_split,
)


def _make_nongaussian_multisite_df(n_per_site: int = 45, seed: int = 123) -> pd.DataFrame:
    """Synthetic 3-site dataset with nonlinear age curve, subject repeats, & skewed site shifts."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, float | str]] = []
    sites = ["SiteA", "SiteB", "SiteC"]
    # Site-specific mean, scale, covariance rotation, and skewness
    site_loc = {"SiteA": -2.0, "SiteB": 0.0, "SiteC": 2.5}
    site_scale = {"SiteA": 0.7, "SiteB": 1.0, "SiteC": 1.6}
    site_skew = {"SiteA": 0.2, "SiteB": 0.6, "SiteC": 1.2}
    site_corr = {"SiteA": 0.75, "SiteB": 0.10, "SiteC": -0.65}

    n_subjs = n_per_site
    subj_ages = rng.uniform(20.0, 80.0, size=n_subjs)
    subj_intercept = rng.normal(0.0, 1.2, size=n_subjs)

    for s in sites:
        rho = site_corr[s]
        cov = np.array([[1.0, rho, 0.3, 0.0], [rho, 1.0, 0.0, 0.2], [0.3, 0.0, 1.0, 0.1], [0.0, 0.2, 0.1, 1.0]])
        chol = np.linalg.cholesky(cov)
        for i in range(n_subjs):
            age = float(subj_ages[i])
            # Strong nonlinear quadratic aging trajectory
            age_eff = -0.003 * (age - 35.0) ** 2 + 0.02 * (age - 50.0)
            eps = chol @ rng.normal(0.0, 1.0, size=4)
            # Inject site-specific right skew on f0/f1
            eps_skew = eps.copy()
            eps_skew[0] = np.exp(site_skew[s] * np.clip(eps[0], -2.5, 2.5))
            vals = site_loc[s] + site_scale[s] * eps_skew + age_eff + subj_intercept[i]
            rows.append(
                {
                    "subject": f"sub-{i:03d}",
                    "site_id": s,
                    "age": age,
                    "f0": float(vals[0]),
                    "f1": float(vals[1]),
                    "f2": float(vals[2]),
                    "f3": float(vals[3]),
                }
            )
    return pd.DataFrame(rows)


def _site_mean_spread(df: pd.DataFrame, cols: list[str]) -> float:
    means = df.groupby("site_id")[cols].mean().to_numpy()
    return float(np.mean(np.std(means, axis=0)))


def test_distributional_harmonizers_strict_oos_isolation_and_site_reduction() -> None:
    df = _make_nongaussian_multisite_df(n_per_site=45, seed=7)
    cols = ["f0", "f1", "f2", "f3"]
    tr = df.iloc[::2].reset_index(drop=True)
    te = df.iloc[1::2].reset_index(drop=True)
    te_perturbed = te.copy()
    te_perturbed[cols] = te_perturbed[cols] * 10.0 + 999.0

    raw_spread = _site_mean_spread(te, cols)

    split_fns = [
        ("combat_gam", lambda a, b: fit_transform_combat_gam_split(a, b, cols, covar_cols=["age"], spline_cols=["age"])),
        (
            "long_combat",
            lambda a, b: fit_transform_longitudinal_combat_split(a, b, cols, subject_col="subject", covar_cols=["age"]),
        ),
        (
            "quantile",
            lambda a, b: fit_transform_quantile_barycenter_split(a, b, cols, covar_cols=["age"], spline_cols=["age"]),
        ),
        (
            "bw_ot",
            lambda a, b: fit_transform_bures_wasserstein_ot_split(
                a, b, cols, covar_cols=["age"], spline_cols=["age"], quantile_pre=True
            ),
        ),
        (
            "adv_cvae",
            lambda a, b: fit_transform_adversarial_cvae_split(
                a, b, cols, covar_cols=["age"], epochs=80, device="cpu", seed=17
            ),
        ),
    ]

    for name, fn in split_fns:
        tr1, te1 = fn(tr, te)
        tr2, _te2 = fn(tr, te_perturbed)

        # 1. Strict train/test isolation: perturbing test_df MUST NOT change train_df outputs
        np.testing.assert_allclose(
            tr1[cols].to_numpy(),
            tr2[cols].to_numpy(),
            atol=1e-5,
            err_msg=f"{name} leaked test data into train fit!",
        )

        # 2. All outputs finite and site mean spread sharply reduced on held-out test_df
        assert np.all(np.isfinite(te1[cols].to_numpy())), f"{name} produced non-finite values"
        te_spread = _site_mean_spread(te1, cols)
        assert te_spread < raw_spread * 0.45, f"{name} failed to reduce site spread: {te_spread} vs {raw_spread}"


def test_bw_ot_matches_site_covariances_and_combat_gam_preserves_nonlinear_age() -> None:
    df = _make_nongaussian_multisite_df(n_per_site=80, seed=19)
    cols = ["f0", "f1", "f2", "f3"]
    tr = df.iloc[::2].reset_index(drop=True)
    te = df.iloc[1::2].reset_index(drop=True)

    # Bures-Wasserstein OT reduces cross-site covariance Frobenius discrepancy on held-out test set
    def _cov_disp(d: pd.DataFrame) -> float:
        covs = [np.cov(d.loc[d["site_id"] == s, cols].to_numpy().T) for s in ("SiteA", "SiteB", "SiteC")]
        return float(np.mean([np.linalg.norm(covs[i] - covs[j]) for i in range(3) for j in range(i + 1, 3)]))

    _, te_ot = fit_transform_bures_wasserstein_ot_split(
        tr, te, cols, covar_cols=["age"], spline_cols=["age"], quantile_pre=True
    )
    assert _cov_disp(te_ot) < _cov_disp(te) * 0.70

    # ComBat-GAM preserves nonlinear quadratic age curve strongly on held-out test scans
    _, te_gam = fit_transform_combat_gam_split(tr, te, cols, covar_cols=["age"], spline_cols=["age"])
    poly_pred = np.polyval(np.polyfit(te_gam["age"], te_gam["f2"], 2), te_gam["age"])
    ss_res = float(np.sum((te_gam["f2"] - poly_pred) ** 2))
    ss_tot = float(np.sum((te_gam["f2"] - float(te_gam["f2"].mean())) ** 2))
    quad_r2 = 1.0 - ss_res / max(ss_tot, 1e-8)
    assert quad_r2 > 0.30


def test_longitudinal_bw_ot_strict_oos_preserves_subject_identity_and_covariance() -> None:
    df = _make_nongaussian_multisite_df(n_per_site=60, seed=31)
    cols = ["f0", "f1", "f2", "f3"]
    # Returning-subject split: train on SiteA+SiteB, test on SiteC (same subjects!) + strict OOS isolation check
    tr = df[df["site_id"].isin(["SiteA", "SiteB"])].reset_index(drop=True)
    # Include half of SiteC in train so SiteC map is learned on train_df only, test on held-out half of SiteC
    c_df = df[df["site_id"] == "SiteC"].reset_index(drop=True)
    tr_full = pd.concat([tr, c_df.iloc[:30]], ignore_index=True)
    te_full = c_df.iloc[30:].reset_index(drop=True)
    te_perturbed = te_full.copy()
    te_perturbed[cols] = te_perturbed[cols] * 8.0 + 500.0

    tr1, te1 = fit_transform_longitudinal_bw_ot_split(
        tr_full, te_full, cols, subject_col="subject", covar_cols=["age"], quantile_pre=True
    )
    tr2, _ = fit_transform_longitudinal_bw_ot_split(
        tr_full, te_perturbed, cols, subject_col="subject", covar_cols=["age"], quantile_pre=True
    )
    # 1. Zero test-to-train leakage
    np.testing.assert_allclose(tr1[cols].to_numpy(), tr2[cols].to_numpy(), atol=1e-5)

    # 2. Returning-subject cross-scanner alignment beats raw SiteC vs SiteA correlation
    a_ref = tr1[tr1["site_id"] == "SiteA"].set_index("subject").loc[te1["subject"], cols].to_numpy()
    raw_err = float(np.mean(np.abs(te_full[cols].to_numpy() - df[df["site_id"] == "SiteA"].set_index("subject").loc[te_full["subject"], cols].to_numpy())))
    harm_err = float(np.mean(np.abs(te1[cols].to_numpy() - a_ref)))
    assert harm_err < raw_err * 0.65

    # 3. Unseen brand-new subject (not in train_df) still receives finite harmonized outputs (u_hat = 0)
    unseen = te_full.head(5).copy()
    unseen["subject"] = [f"unseen-{i}" for i in range(5)]
    _, te_unseen = fit_transform_longitudinal_bw_ot_split(
        tr_full, unseen, cols, subject_col="subject", covar_cols=["age"], quantile_pre=False
    )
    assert np.all(np.isfinite(te_unseen[cols].to_numpy()))


def test_shrink_quantile_bw_ot_small_n_and_cov_shrinkage_modes() -> None:
    df = _make_nongaussian_multisite_df(n_per_site=24, seed=41)
    cols = ["f0", "f1", "f2", "f3"]
    tr = df.groupby("site_id", group_keys=False).head(12).reset_index(drop=True)
    te = df.groupby("site_id", group_keys=False).tail(12).reset_index(drop=True)

    # Exact backward compatibility when quantile_shrinkage_n0 == 0.0
    tr_a, te_a = fit_transform_bures_wasserstein_ot_split(tr, te, cols, covar_cols=["age"], quantile_pre=True)
    tr_b, te_b = fit_transform_bures_wasserstein_ot_split(
        tr, te, cols, covar_cols=["age"], quantile_pre=True, quantile_shrinkage_n0=0.0, cov_shrinkage="double"
    )
    np.testing.assert_allclose(tr_a[cols].to_numpy(), tr_b[cols].to_numpy(), atol=1e-12)
    np.testing.assert_allclose(te_a[cols].to_numpy(), te_b[cols].to_numpy(), atol=1e-12)

    # Shrinkage quantile (n0=25) & all covariance shrinkage modes produce finite, low-site-eta2 outputs
    for mode in ("none", "lw", "double"):
        tr_m, te_m = fit_transform_bures_wasserstein_ot_split(
            tr, te, cols, covar_cols=["age"], quantile_pre=True, quantile_shrinkage_n0=25.0, cov_shrinkage=mode
        )
        assert np.all(np.isfinite(tr_m[cols].to_numpy()))
        assert np.all(np.isfinite(te_m[cols].to_numpy()))
        assert _site_mean_spread(te_m, cols) < _site_mean_spread(te, cols) * 0.55
