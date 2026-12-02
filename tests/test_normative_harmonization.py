"""Unit tests for PCNtoolkit Warped-BLR & Hybrid W-BLR + CovBat normative harmonization."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats

pytest.importorskip("pcntoolkit")

from ghibli.harmonization import (
    fit_predict_normative_zscores,
    harmonize_pcntoolkit,
    harmonize_wblr_covbat,
)


def _make_skewed_multisite_df(seed: int = 42, n_per_site: int = 30) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    sites = np.repeat(["SiteA", "SiteB", "SiteC"], n_per_site)
    n = len(sites)
    defect = rng.uniform(0.0, 1.0, size=n)

    shift = np.where(sites == "SiteA", 0.0, np.where(sites == "SiteB", 1.4, -0.9))
    scale = np.where(sites == "SiteA", 1.0, np.where(sites == "SiteB", 1.8, 0.7))

    # Correlated skewed features with site-specific covariance
    z_shared = rng.normal(0.0, 1.0, size=n)
    corr_sign = np.where(sites == "SiteB", -0.6, 0.7)
    x1 = np.exp(0.35 * (shift + scale * (0.6 * z_shared + 0.5 * rng.normal(0, 1, size=n)) + 0.8 * defect))
    x2 = np.exp(
        0.35
        * (
            -0.8 * shift
            + scale * (corr_sign * z_shared + 0.5 * rng.normal(0, 1, size=n))
            + 0.7 * defect
        )
    )
    x3 = 5.0 + 2.0 * shift + scale * rng.exponential(0.8, size=n) + 1.5 * defect
    return pd.DataFrame(
        {
            "scan_id": [f"scan_{i:03d}" for i in range(n)],
            "site_id": sites,
            "defect_burden": defect,
            "iqm_skew1": x1,
            "iqm_skew2": x2,
            "iqm_exp": x3,
        }
    )


def _mean_site_f(df: pd.DataFrame, cols: list[str]) -> float:
    sites = df["site_id"].to_numpy()
    fs = []
    for c in cols:
        groups = [df.loc[sites == s, c].to_numpy(dtype=np.float64) for s in sorted(pd.unique(sites))]
        fs.append(float(stats.f_oneway(*groups).statistic))
    return float(np.mean(fs))


def test_harmonize_pcntoolkit_mode_a_and_mode_b() -> None:
    """Verify Warped BLR collapses site F in Mode A (Y_harmonized) and Gaussianizes in Mode B (Z)."""
    df = _make_skewed_multisite_df(seed=101)
    cols = ["iqm_skew1", "iqm_skew2", "iqm_exp"]

    raw_f = _mean_site_f(df, cols)
    assert raw_f > 20.0

    # Mode A: harmonized in original IQM units (no covariates)
    df_harm = harmonize_pcntoolkit(df, cols, site_col="site_id", return_zscores=False)
    harm_f = _mean_site_f(df_harm, cols)
    assert harm_f < raw_f * 0.10
    assert np.all(np.isfinite(df_harm[cols].to_numpy()))

    # Mode B: Gaussianized normative deviation Z-scores (with covariate)
    df_z = harmonize_pcntoolkit(
        df, cols, site_col="site_id", covar_cols=["defect_burden"], return_zscores=True
    )
    z_f = _mean_site_f(df_z, cols)
    assert z_f < raw_f * 0.10
    raw_skew = float(np.mean(np.abs(stats.skew(df[cols].to_numpy(), axis=0))))
    z_skew = float(np.mean(np.abs(stats.skew(df_z[cols].to_numpy(), axis=0))))
    assert z_skew < raw_skew


def test_harmonize_wblr_covbat_hybrid_and_out_of_sample_zscores() -> None:
    """Verify W-BLR + CovBat hybrid and strict train/test out-of-sample normative Z-scores."""
    df = _make_skewed_multisite_df(seed=202, n_per_site=35)
    cols = ["iqm_skew1", "iqm_skew2", "iqm_exp"]

    df_hyb = harmonize_wblr_covbat(df, cols, site_col="site_id")
    assert _mean_site_f(df_hyb, cols) < 1.0
    assert np.all(np.isfinite(df_hyb[cols].to_numpy()))

    # Strict train/test split (out-of-sample Z-scores)
    train_df = df.iloc[::2].reset_index(drop=True)
    test_df = df.iloc[1::2].reset_index(drop=True)
    tr_z, te_z = fit_predict_normative_zscores(train_df, test_df, cols, site_col="site_id")
    assert tr_z.shape == train_df.shape
    assert te_z.shape == test_df.shape
    assert np.all(np.isfinite(te_z[cols].to_numpy()))
    assert _mean_site_f(te_z, cols) < _mean_site_f(test_df, cols) * 0.25
