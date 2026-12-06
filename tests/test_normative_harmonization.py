"""Unit tests for PCNtoolkit Warped-BLR & Hybrid W-BLR + CovBat normative harmonization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

pytest.importorskip("pcntoolkit")

from ghibli.harmonization import (
    fit_predict_normative_zscores,
    harmonize_pcntoolkit,
    harmonize_wblr_covbat,
    transfer_normative_zscores,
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


def test_transfer_normative_zscores_unseen_sites_and_defect_detection() -> None:
    """Mode B unseen-site transfer collapses unseen-site bias while flagging corrupted scans."""
    rng = np.random.default_rng(777)
    # Single source scanner (clean + defective scans)
    n_src = 90
    src_clean = np.arange(n_src) < 60
    src_df = pd.DataFrame(
        {
            "site_id": ["SRC_PRISMA"] * n_src,
            "is_clean": src_clean,
            "iqm_a": np.exp(
                np.where(src_clean, rng.normal(0.0, 0.25, n_src), rng.normal(0.95, 0.30, n_src))
            ),
            "iqm_b": 4.0
            + np.where(src_clean, rng.exponential(0.5, n_src), rng.exponential(0.5, n_src) + 2.2),
        }
    )

    # Two completely unseen scanners with large site shifts & different scales
    rows = []
    for sid, sh_a, sc_a, sh_b in [("UNSEEN_GE", 1.3, 0.7, 3.0), ("UNSEEN_PHI", -0.8, 1.4, -1.5)]:
        for i in range(40):
            clean = i < 30
            a = np.exp(sh_a + sc_a * rng.normal(0.0 if clean else 1.2, 0.25))
            b = 4.0 + sh_b + (rng.exponential(0.5) if clean else rng.exponential(0.5) + 2.5)
            rows.append({"site_id": sid, "is_clean": clean, "iqm_a": a, "iqm_b": b})
    tgt_df = pd.DataFrame(rows)
    cols = ["iqm_a", "iqm_b"]

    src_z, tgt_z = transfer_normative_zscores(
        src_df,
        tgt_df,
        cols,
        site_col="site_id",
        source_fit_mask=src_df["is_clean"].to_numpy(),
        target_cal_mask=tgt_df["is_clean"].to_numpy(),
    )
    assert src_z.shape == src_df.shape
    assert tgt_z.shape == tgt_df.shape
    assert np.all(np.isfinite(src_z[cols].to_numpy()))
    assert np.all(np.isfinite(tgt_z[cols].to_numpy()))

    # Clean unseen-site bias should collapse to near zero
    clean_tgt_raw = tgt_df.loc[tgt_df["is_clean"]]
    clean_tgt_z = tgt_z.loc[tgt_z["is_clean"]]
    assert _mean_site_f(clean_tgt_z, cols) < _mean_site_f(clean_tgt_raw, cols) * 0.05

    # Defective scans on unseen sites must have much higher normative Z than clean scans
    z_norm = np.linalg.norm(tgt_z[cols].to_numpy(dtype=np.float64), axis=1)
    assert float(z_norm[~tgt_df["is_clean"]].mean()) > float(z_norm[tgt_df["is_clean"]].mean()) + 1.5


def test_cli_verify_harmonization_include_normative(tmp_path: Path) -> None:
    """Verify `ghibli verify-harmonization --include-normative` runs ComBat, CovBat, W-BLR & Hybrid."""
    from typer.testing import CliRunner

    from ghibli.cli import app

    df = _make_skewed_multisite_df(seed=303, n_per_site=20)
    df["modality"] = "T1w"
    manifest_tsv = tmp_path / "manifest.tsv"
    df.to_csv(manifest_tsv, sep="\t", index=False)

    out_dir = tmp_path / "audit_out"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "verify-harmonization",
            "--manifest",
            str(manifest_tsv),
            "--out-dir",
            str(out_dir),
            "--modality",
            "T1w",
            "--include-normative",
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "harmonization_report.json").exists()
    assert (out_dir / "iqms_wblr_z.tsv").exists()
    assert (out_dir / "iqms_wblr_covbat_hybrid.tsv").exists()
    assert (out_dir / "site_pca_comparison.png").exists()


def test_fit_transform_wblr_covbat_split_and_cli_oos(tmp_path: Path) -> None:
    """Verify split-safe W-BLR+CovBat and `ghibli verify-harmonization --include-normative --out-of-sample`."""
    import json

    from typer.testing import CliRunner

    from ghibli.cli import app
    from ghibli.harmonization import fit_transform_wblr_covbat_split

    df = _make_skewed_multisite_df(seed=404, n_per_site=24)
    df["modality"] = "T1w"
    cols = [c for c in df.columns if c.startswith("iqm_")]

    tr = df.iloc[::2].reset_index(drop=True)
    te = df.iloc[1::2].reset_index(drop=True)
    tr_h, te_h = fit_transform_wblr_covbat_split(tr, te, cols, site_col="site_id")
    assert tr_h.shape == tr.shape and te_h.shape == te.shape
    assert np.all(np.isfinite(tr_h[cols].to_numpy()))
    assert np.all(np.isfinite(te_h[cols].to_numpy()))
    assert _mean_site_f(te_h, cols) < _mean_site_f(te, cols) * 0.15

    manifest_tsv = tmp_path / "manifest.tsv"
    df.to_csv(manifest_tsv, sep="\t", index=False)
    out_dir = tmp_path / "audit_oos"
    res = CliRunner().invoke(
        app,
        [
            "verify-harmonization",
            "--manifest",
            str(manifest_tsv),
            "--out-dir",
            str(out_dir),
            "--modality",
            "T1w",
            "--include-normative",
            "--out-of-sample",
        ],
    )
    assert res.exit_code == 0, res.output
    rep = json.loads((out_dir / "harmonization_report.json").read_text(encoding="utf-8"))
    assert "out_of_sample_cv" in rep
    for key in ("raw", "combat", "covbat", "wblr_z", "wblr_covbat_hybrid"):
        assert key in rep["out_of_sample_cv"]
        assert np.isfinite(rep["out_of_sample_cv"][key]["site_rf_auc"])
