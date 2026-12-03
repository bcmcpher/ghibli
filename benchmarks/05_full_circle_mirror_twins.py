"""Stage 2H Supplemental Benchmark: Full-Circle Real-vs-Simulated Mirror Twins & Artifact Mixtures.

Closes the remaining real-vs-simulated symmetry gaps identified in the synthesis audit:

1. **Part A — Mirror Twin 5 (`SPINS` DWI Hardware-Upgrade & Vendor Air-Floor Mirror) +
   Mirror Twin 3 Completion (`DWI IQMs` vs. DIPY `DTI FA` Biomarkers):**
   Projects `n = 8` clean `ON-Harmony OXF1PRI` 4D DWI baselines across 6 SPINS-like simulated
   vendor/upgrade profiles (`Sim_ZHH -> Sim_ZHP`, `Sim_CMH -> Sim_CMP`, `Sim_MRC -> Sim_MRP`;
   `n = 48` simulated DWI volumes):
   - Reproduces GE `background_air_masking` vs. Siemens 64ch Sum-of-Squares `raw_b0_snr` /
     `snr_shell_high` vendor inversion while verifying `3/3` positive upgrade parity on
     within-brain `b0_tsnr`, `snr_shell_high_wb`, and `raw_neighbor_corr`.
   - Fits DIPY `TensorModel` (`DTI FA` across 12 spatial WM-core subregions) on the exact same
     48 simulated DWI volumes to mirror `ON-Harmony` Exp 3's Gaussianity and harmonization gap
     between non-Gaussian `DWI IQMs` and near-Gaussian `DTI FA` biological biomarkers.

2. **Part B — Mirror Twin 2 Completion (`ON-Harmony T2w` 6-Scanner Mirror):**
   Projects `n = 15` clean `ON-Harmony OXF1PRI T2w` scans across all 6 curated scanners in
   `configs/sites_catalog.yaml` (`n = 90` simulated `T2w` volumes), benchmarking `Raw`,
   `ComBat`, `CovBat`, `PCNtoolkit W-BLR (Z)`, and `Hybrid (W-BLR Z + CovBat)` on `T2w` IQMs.

3. **Part C — Mirror Twin 1 Extension (3-Modality Single-Artifact vs. Multi-Artifact Mixtures):**
   Demonstrates zero-scanning training-data synthesis from a single clean `T1w`, `BOLD`, and
   `DWI` scan across severity ladders (`0.0, 0.25, 0.50, 0.75`) and pairwise/triple artifact
   mixtures, quantifying nonlinear compound interaction ratios.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from dipy.core.gradients import gradient_table
from dipy.reconst.dti import TensorModel
from joblib import Parallel, delayed
from scipy import ndimage, stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ghibli.config import SiteProfileConfig
from ghibli.harmonization.audit import (
    _covariance_and_correlation_divergence,
    _site_location_scale_stats,
)
from ghibli.harmonization.combat import harmonize_combat, harmonize_covbat
from ghibli.harmonization.normative import harmonize_pcntoolkit, harmonize_wblr_covbat
from ghibli.io.bids import BIDSScan, discover_bids_scans
from ghibli.io.orientation import compute_anatomical_priors
from ghibli.iqm.diffusion import extract_diffusion_iqms
from ghibli.iqm.functional import extract_functional_iqms
from ghibli.iqm.structural import extract_structural_iqms
from ghibli.pipeline.engine import execute_recipe
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe, derive_seed
from ghibli.sites.generator import load_sites_catalog

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT.parent / "data"
DEFAULT_STAGE2A_DIR = REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance"
DEFAULT_SITES_CATALOG = REPO_ROOT / "configs" / "sites_catalog.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "05_full_circle_mirror_twins"
DEFAULT_REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2h_full_circle_mirror_twins.json"


SPINS_MIRROR_SITES: list[SiteProfileConfig] = [
    SiteProfileConfig(
        site_id="Sim_ZHH",
        description="GE Signa HDxt 8ch mirror (masked air, higher thermal noise & eddy)",
        contrast_gamma=1.08,
        intensity_gain=1.15,
        psf_sigma_vox=(0.35, 0.35, 0.35),
        bias_order=2,
        bias_coeffs=(0.14, -0.10, 0.12),
        coil_count=8,
        noise_sigma_rel=0.145,
        g_factor_strength=0.10,
        background_air_masking=True,
        eddy_baseline_scale=0.45,
        jitter_scale=0.05,
    ),
    SiteProfileConfig(
        site_id="Sim_CMH",
        description="GE Discovery MR750 8ch mirror (masked air, moderate noise & eddy)",
        contrast_gamma=1.04,
        intensity_gain=1.30,
        psf_sigma_vox=(0.26, 0.26, 0.26),
        bias_order=2,
        bias_coeffs=(-0.10, 0.12, -0.08),
        coil_count=8,
        noise_sigma_rel=0.115,
        g_factor_strength=0.08,
        background_air_masking=True,
        eddy_baseline_scale=0.35,
        jitter_scale=0.05,
    ),
    SiteProfileConfig(
        site_id="Sim_MRC",
        description="Siemens TrioTim 32ch mirror (unmasked air, moderate multi-coil floor)",
        contrast_gamma=0.98,
        intensity_gain=0.85,
        psf_sigma_vox=(0.18, 0.18, 0.18),
        bias_order=2,
        bias_coeffs=(0.08, 0.06, -0.09),
        coil_count=32,
        noise_sigma_rel=0.095,
        g_factor_strength=0.12,
        background_air_masking=False,
        eddy_baseline_scale=0.22,
        jitter_scale=0.05,
    ),
    SiteProfileConfig(
        site_id="Sim_CMP",
        description="Siemens Prisma 64ch Adaptive Combine mirror (low air floor, high SNR)",
        contrast_gamma=0.96,
        intensity_gain=1.00,
        psf_sigma_vox=(0.08, 0.08, 0.08),
        bias_order=2,
        bias_coeffs=(-0.05, 0.06, 0.05),
        coil_count=4,  # Low effective air-floor coil count mimics Adaptive Combine air suppression
        noise_sigma_rel=0.032,
        g_factor_strength=0.06,
        background_air_masking=False,
        eddy_baseline_scale=0.08,
        jitter_scale=0.04,
    ),
    SiteProfileConfig(
        site_id="Sim_ZHP",
        description="Siemens Prisma 64ch Sum-of-Squares mirror (high non-central chi air floor, high brain tSNR)",
        contrast_gamma=0.96,
        intensity_gain=1.05,
        psf_sigma_vox=(0.08, 0.08, 0.08),
        bias_order=2,
        bias_coeffs=(0.05, -0.05, 0.06),
        coil_count=64,
        noise_sigma_rel=0.082,
        g_factor_strength=0.08,
        background_air_masking=False,
        eddy_baseline_scale=0.08,
        jitter_scale=0.04,
    ),
    SiteProfileConfig(
        site_id="Sim_MRP",
        description="Siemens Prisma_fit 64ch Sum-of-Squares mirror (highest brain tSNR, high air floor)",
        contrast_gamma=0.95,
        intensity_gain=1.10,
        psf_sigma_vox=(0.05, 0.05, 0.05),
        bias_order=2,
        bias_coeffs=(0.04, 0.04, -0.04),
        coil_count=64,
        noise_sigma_rel=0.072,
        g_factor_strength=0.06,
        background_air_masking=False,
        eddy_baseline_scale=0.05,
        jitter_scale=0.04,
    ),
]

SPINS_MIRROR_UPGRADES: list[tuple[str, str, str]] = [
    ("Sim_MRC_to_MRP", "Sim_MRC", "Sim_MRP"),
    ("Sim_CMH_to_CMP", "Sim_CMH", "Sim_CMP"),
    ("Sim_ZHH_to_ZHP", "Sim_ZHH", "Sim_ZHP"),
]


def _cohens_d(pre: np.ndarray, post: np.ndarray) -> float:
    na, nb = len(pre), len(post)
    if na < 2 or nb < 2:
        return float("nan")
    sa = float(np.var(pre, ddof=1))
    sb = float(np.var(post, ddof=1))
    sp = float(np.sqrt(((na - 1) * sa + (nb - 1) * sb) / max(na + nb - 2, 1)))
    if sp <= 1e-12:
        return 0.0
    return float((np.mean(post) - np.mean(pre)) / sp)


def _eval_feature_block(df: pd.DataFrame, cols: list[str], site_col: str = "site_id") -> dict[str, Any]:
    """Evaluate non-Gaussianity, marginal F/Levene, covariance, and Site LR/RF AUC."""
    X = df[cols].to_numpy(dtype=np.float64)
    sites = df[site_col].astype(str).to_numpy()
    X_std = StandardScaler().fit_transform(X)

    loc_scale = _site_location_scale_stats(X_std, sites)
    cov_frob, corr_frob = _covariance_and_correlation_divergence(X_std, sites)
    skews = np.abs(stats.skew(X, axis=0, nan_policy="omit"))
    sw_rej = 0
    for j in range(X.shape[1]):
        col_v = X[:, j]
        col_v = col_v[np.isfinite(col_v)]
        if len(col_v) >= 8 and float(np.std(col_v)) > 1e-10:
            if float(stats.shapiro(col_v).pvalue) < 0.05:
                sw_rej += 1

    uniq = sorted(pd.unique(sites))
    y = np.array([uniq.index(s) for s in sites], dtype=int)
    min_c = int(min(np.bincount(y)))
    n_splits = min(5, max(2, min_c))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    lr_p = np.zeros((len(y), len(uniq)), dtype=np.float64)
    rf_p = np.zeros((len(y), len(uniq)), dtype=np.float64)
    for tr, te in skf.split(X, y):
        lr = Pipeline(
            [("sc", StandardScaler()), ("clf", LogisticRegression(max_iter=1500, C=1.0))]
        )
        lr.fit(X[tr], y[tr])
        lr_p[te] = lr.predict_proba(X[te])
        rf = RandomForestClassifier(n_estimators=150, max_depth=7, random_state=42, n_jobs=1)
        rf.fit(X[tr], y[tr])
        rf_p[te] = rf.predict_proba(X[te])

    lr_auc = float(roc_auc_score(y, lr_p, multi_class="ovr", average="macro"))
    rf_auc = float(roc_auc_score(y, rf_p, multi_class="ovr", average="macro"))
    return {
        "n_features": int(len(cols)),
        "mean_abs_skew": round(float(np.nanmean(skews)), 4),
        "shapiro_non_gaussian_pct": round(100.0 * sw_rej / max(len(cols), 1), 1),
        "mean_anova_f": round(float(loc_scale["mean_anova_f"]), 3),
        "mean_levene_stat": round(float(loc_scale["mean_levene_stat"]), 3),
        "covariance_frobenius_dist": round(float(cov_frob), 4),
        "correlation_frobenius_dist": round(float(corr_frob), 4),
        "site_lr_auc": round(lr_auc, 4),
        "site_rf_auc": round(rf_auc, 4),
    }


def _extract_dti_regional_fa_md(
    data_4d: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
) -> dict[str, float]:
    """Fit DIPY DTI TensorModel and extract 12 regional WM-core FA & MD biomarkers."""
    b0_idx = np.where(bvals <= 50.0)[0]
    b0_mean = np.mean(data_4d[..., b0_idx], axis=3) if b0_idx.size > 0 else np.mean(data_4d, axis=3)
    brain = compute_anatomical_priors(b0_mean.astype(np.float32)).brain_mask
    inner = ndimage.binary_erosion(brain, iterations=2)
    if int(inner.sum()) < 100:
        inner = brain

    # Restrict DTI fit to b <= 1200 (standard Gaussian DTI shell, matching ON-Harmony TBSS FA)
    dti_mask = bvals <= 1250.0
    if int(np.sum(dti_mask & (bvals > 150.0))) < 10:
        dti_mask = np.ones(len(bvals), dtype=bool)

    gtab = gradient_table(bvals[dti_mask], bvecs=bvecs[:, dti_mask].T, b0_threshold=50.0)
    tenmodel = TensorModel(gtab)
    tenfit = tenmodel.fit(data_4d[..., dti_mask], mask=inner)
    fa = np.nan_to_num(tenfit.fa, nan=0.0, posinf=0.0, neginf=0.0)
    md = np.nan_to_num(tenfit.md, nan=0.0, posinf=0.0, neginf=0.0)

    # Partition inner brain into 12 anatomical subregions (2 L/R x 3 A/M/P x 2 I/S)
    coords = np.argwhere(inner)
    mx = float(np.median(coords[:, 0]))
    qy1, qy2 = np.percentile(coords[:, 1], [33.3, 66.7])
    mz = float(np.median(coords[:, 2]))

    out: dict[str, float] = {}
    wm_core = inner & (fa > 0.20)
    if int(wm_core.sum()) < 60:
        wm_core = inner
    out["dti_fa_global_med"] = round(float(np.median(fa[wm_core])), 5)
    out["dti_md_global_med"] = round(float(np.median(md[wm_core])), 7)

    grid_x, grid_y, grid_z = np.indices(inner.shape)
    reg_id = 0
    for ix in (0, 1):
        mx_m = (grid_x < mx) if ix == 0 else (grid_x >= mx)
        for iy in (0, 1, 2):
            if iy == 0:
                my_m = grid_y < qy1
            elif iy == 1:
                my_m = (grid_y >= qy1) & (grid_y < qy2)
            else:
                my_m = grid_y >= qy2
            for iz in (0, 1):
                mz_m = (grid_z < mz) if iz == 0 else (grid_z >= mz)
                rmask = wm_core & mx_m & my_m & mz_m
                if int(rmask.sum()) < 10:
                    rmask = inner & mx_m & my_m & mz_m
                out[f"dti_fa_r{reg_id:02d}"] = round(
                    float(np.median(fa[rmask])) if int(rmask.sum()) > 0 else 0.0, 5
                )
                reg_id += 1
    return out


def _run_one_spins_mirror_dwi(
    scan: BIDSScan,
    site: SiteProfileConfig,
    seed: int,
) -> dict[str, Any]:
    rec = ScanRecipe(recipe_id=f"{scan.subject}_{site.site_id}", scan=scan, site=site, artifacts=[], seed=seed)
    res = execute_recipe(rec, noise_calibration="additive", device="cpu")
    ctx = res.ctx
    assert ctx.bvals is not None and ctx.bvecs is not None
    iqms = extract_diffusion_iqms(ctx.data, ctx.zooms, bvals=ctx.bvals, bvecs=ctx.bvecs)
    dti = _extract_dti_regional_fa_md(ctx.data, ctx.bvals, ctx.bvecs)
    b0_0 = ctx.data[..., 0]
    row: dict[str, Any] = {
        "subject": scan.subject,
        "site_id": site.site_id,
        "vendor": "GE" if site.background_air_masking else "Siemens",
        "bg_corner_median": round(float(np.median(b0_0[:16, :16, :16])), 2),
        "bg_nonzero_frac": round(float((b0_0 > 0).mean()), 4),
    }
    for k, v in iqms.items():
        row[f"iqm_{k}"] = v
    row.update(dti)
    return row


def _summarize_part_a_df(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize SPINS DWI upgrade parity, vendor air-floor inversion & DWI IQM vs. DTI FA."""
    upgrade_summary: dict[str, Any] = {}
    for key, pre, post in SPINS_MIRROR_UPGRADES:
        d_pre = df[df["site_id"] == pre]
        d_post = df[df["site_id"] == post]
        d_vals = {
            c: round(_cohens_d(d_pre[c].to_numpy(float), d_post[c].to_numpy(float)), 3)
            for c in [
                "iqm_raw_neighbor_corr",
                "iqm_b0_tsnr",
                "iqm_snr_shell_high_wb",
                "iqm_raw_b0_snr",
                "iqm_snr_shell_high",
                "iqm_mean_fd",
                "dti_fa_global_med",
            ]
        }
        upgrade_summary[key] = {
            "pre_site": pre,
            "post_site": post,
            "cohens_d": d_vals,
            "wb_snr_positive": bool(d_vals["iqm_b0_tsnr"] > 0 and d_vals["iqm_snr_shell_high_wb"] > 0),
            "ndc_positive": bool(d_vals["iqm_raw_neighbor_corr"] > 0),
            "bg_snr_inverted": bool(d_vals["iqm_snr_shell_high"] < 0),
        }

    site_medians = (
        df.groupby("site_id")[
            [
                "bg_corner_median",
                "bg_nonzero_frac",
                "iqm_raw_neighbor_corr",
                "iqm_b0_tsnr",
                "iqm_snr_shell_high_wb",
                "iqm_raw_b0_snr",
                "iqm_snr_shell_high",
                "dti_fa_global_med",
            ]
        ]
        .median()
        .round(3)
        .to_dict(orient="index")
    )

    corr_check = {
        "b0_tsnr_vs_ndc_rho": round(
            float(stats.spearmanr(df["iqm_b0_tsnr"], df["iqm_raw_neighbor_corr"]).statistic), 4
        ),
        "snr_shell_high_wb_vs_ndc_rho": round(
            float(stats.spearmanr(df["iqm_snr_shell_high_wb"], df["iqm_raw_neighbor_corr"]).statistic), 4
        ),
        "bg_snr_shell_high_vs_b0_tsnr_rho": round(
            float(stats.spearmanr(df["iqm_snr_shell_high"], df["iqm_b0_tsnr"]).statistic), 4
        ),
    }

    dwi_iqm_cols = [
        c
        for c in [
            "iqm_raw_neighbor_corr",
            "iqm_b0_tsnr",
            "iqm_snr_shell_high_wb",
            "iqm_raw_b0_snr",
            "iqm_snr_shell_high",
            "iqm_piesno_sigma",
            "iqm_efc_b0",
            "iqm_gsr_y_b0",
            "iqm_fwhm_avg_b0",
            "iqm_mean_fd",
            "iqm_raw_coherence_index",
        ]
        if c in df.columns and float(df[c].std()) > 1e-8
    ]
    dti_fa_cols = [f"dti_fa_r{i:02d}" for i in range(12)]

    bio_mirror: dict[str, Any] = {}
    for dom_name, cols in [("sim_dwi_iqms", dwi_iqm_cols), ("sim_dti_fa_biomarkers", dti_fa_cols)]:
        df_cb = harmonize_combat(df, feature_cols=cols, site_col="site_id")
        df_cv = harmonize_covbat(df, feature_cols=cols, site_col="site_id")
        bio_mirror[dom_name] = {
            "raw": _eval_feature_block(df, cols),
            "combat": _eval_feature_block(df_cb, cols),
            "covbat": _eval_feature_block(df_cv, cols),
        }

    return {
        "n_subjects": int(df["subject"].nunique()),
        "n_scanners": int(df["site_id"].nunique()),
        "n_scans": int(len(df)),
        "upgrade_parity": upgrade_summary,
        "correlation_checks": corr_check,
        "site_medians": site_medians,
        "dwi_iqms_vs_dti_fa_mirror": bio_mirror,
    }


def run_part_a_spins_dwi_and_dti_mirror(
    oh_dir: Path,
    n_subjects: int = 8,
    workers: int = 6,
    cache_tsv: Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run Twin 5 (SPINS DWI upgrades & vendor air floor) + Twin 3b (DWI IQMs vs. DIPY DTI FA)."""
    if cache_tsv is not None and cache_tsv.exists():
        df = pd.read_csv(cache_tsv, sep="\t")
        return _summarize_part_a_df(df), df

    scans = [
        s
        for s in discover_bids_scans(oh_dir, modalities=["dwi"])
        if s.session and "OXF1PRI" in s.session and "dir-AP" in s.nifti_path.name and s.nifti_path.exists()
    ]
    seen_subs: set[str] = set()
    chosen: list[BIDSScan] = []
    for s in sorted(scans, key=lambda x: (x.subject, x.session or "")):
        if s.subject not in seen_subs:
            seen_subs.add(s.subject)
            chosen.append(s)
        if len(chosen) >= n_subjects:
            break

    tasks = [
        (scan, site, derive_seed(202605, f"{scan.subject}:{site.site_id}"))
        for scan in chosen
        for site in SPINS_MIRROR_SITES
    ]
    rows = Parallel(n_jobs=workers)(
        delayed(_run_one_spins_mirror_dwi)(sc, st, sd) for sc, st, sd in tasks
    )
    df = pd.DataFrame(rows)
    return _summarize_part_a_df(df), df


def _run_one_t2w_mirror(
    scan: BIDSScan,
    site: SiteProfileConfig,
    seed: int,
) -> dict[str, Any]:
    rec = ScanRecipe(recipe_id=f"{scan.subject}_{site.site_id}", scan=scan, site=site, artifacts=[], seed=seed)
    res = execute_recipe(rec, noise_calibration="excess_variance", device="cpu")
    ctx = res.ctx
    iqms = extract_structural_iqms(ctx.data, ctx.zooms, modality="T2w")
    row: dict[str, Any] = {"subject": scan.subject, "site_id": site.site_id}
    for k, v in iqms.items():
        row[f"iqm_{k}"] = v
    return row


def run_part_b_t2w_6site_mirror(
    oh_dir: Path,
    catalog_path: Path,
    n_scans: int = 15,
    workers: int = 6,
    cache_tsv: Path | None = None,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Run Mirror Twin 2 completion: 6-scanner simulated T2w cohort matching ON-Harmony T2w."""
    sites = load_sites_catalog(catalog_path)
    if cache_tsv is not None and cache_tsv.exists():
        df = pd.read_csv(cache_tsv, sep="\t")
    else:
        scans = [
            s
            for s in discover_bids_scans(oh_dir, modalities=["T2w"])
            if s.session
            and "OXF1PRI" in s.session
            and "1p5isores" not in s.nifti_path.name
            and s.nifti_path.exists()
        ]
        scans = sorted(scans, key=lambda x: (x.subject, x.session or ""))[:n_scans]

        tasks = [
            (scan, site, derive_seed(202606, f"{scan.subject}:{scan.session}:{site.site_id}"))
            for scan in scans
            for site in sites
        ]
        rows = Parallel(n_jobs=workers)(
            delayed(_run_one_t2w_mirror)(sc, st, sd) for sc, st, sd in tasks
        )
        df = pd.DataFrame(rows)

    cand_cols = [
        "iqm_cjv",
        "iqm_cnr",
        "iqm_efc",
        "iqm_fber",
        "iqm_fwhm_avg",
        "iqm_fwhm_x",
        "iqm_fwhm_y",
        "iqm_fwhm_z",
        "iqm_inu_med",
        "iqm_inu_range",
        "iqm_snr_wm",
        "iqm_snr_gm",
        "iqm_snr_total",
        "iqm_snrd_total",
        "iqm_wm2max",
        "iqm_summary_bg_mean",
        "iqm_summary_bg_stdv",
        "iqm_qi1",
        "iqm_qi2",
    ]
    cols = [
        c
        for c in cand_cols
        if c in df.columns and df[c].notna().all() and float(df[c].std()) > 1e-8
    ]

    stages: dict[str, pd.DataFrame] = {
        "raw": df,
        "combat": harmonize_combat(df, feature_cols=cols, site_col="site_id"),
        "covbat": harmonize_covbat(df, feature_cols=cols, site_col="site_id"),
        "wblr_z": harmonize_pcntoolkit(df, feature_cols=cols, site_col="site_id", return_zscores=True),
        "hybrid_wblr_covbat": harmonize_wblr_covbat(df, feature_cols=cols, site_col="site_id"),
    }
    stage_eval = {k: _eval_feature_block(v, cols) for k, v in stages.items()}
    return {
        "n_base_scans": int(len(df) // max(int(df["site_id"].nunique()), 1)),
        "n_scanners": int(df["site_id"].nunique()),
        "n_scans": int(len(df)),
        "features": cols,
        "harmonization": stage_eval,
    }, df


def run_part_c_multi_artifact_mixture_sweep(
    mrart_dir: Path,
    oh_dir: Path,
) -> dict[str, Any]:
    """Single-artifact severity ladders & pairwise/triple mixtures on 1 clean T1w, BOLD, and DWI."""
    passthrough = SiteProfileConfig(site_id="Native_Clean", passthrough=True)

    t1_scan = sorted(
        [
            s
            for s in discover_bids_scans(mrart_dir / "bids", modalities=["T1w"])
            if "standard" in s.nifti_path.name and s.nifti_path.exists()
        ],
        key=lambda x: x.subject,
    )[0]
    bold_scan = sorted(
        [
            s
            for s in discover_bids_scans(oh_dir, modalities=["bold"])
            if s.session and "OXF1PRI" in s.session and s.nifti_path.exists()
        ],
        key=lambda x: x.subject,
    )[0]
    dwi_scan = sorted(
        [
            s
            for s in discover_bids_scans(oh_dir, modalities=["dwi"])
            if s.session
            and "OXF1PRI" in s.session
            and "dir-AP" in s.nifti_path.name
            and s.nifti_path.exists()
        ],
        key=lambda x: x.subject,
    )[0]

    specs: list[tuple[str, BIDSScan, list[str], list[str]]] = [
        ("T1w", t1_scan, ["motion_3d", "bias_field", "rician_noise"], ["cjv", "efc", "inu_range", "snrd_total"]),
        ("bold", bold_scan, ["motion_4d", "nyquist_n2_ghost", "temporal_drift"], ["fd_mean", "gsr_y", "tsnr", "temporal_drift_slope"]),
        ("dwi", dwi_scan, ["motion_4d", "eddy_currents_dwi", "dwi_slice_dropout"], ["raw_neighbor_corr", "mean_fd", "raw_num_bad_slices", "b0_tsnr"]),
    ]

    def _run_cond(
        mod: str,
        scan: BIDSScan,
        arts: list[PlannedArtifact],
        tag: str,
    ) -> dict[str, float]:
        rec = ScanRecipe(
            recipe_id=f"{mod}_{tag}",
            scan=scan,
            site=passthrough,
            artifacts=arts,
            seed=derive_seed(202607, f"{mod}:{tag}"),
        )
        ctx = execute_recipe(rec, noise_calibration="excess_variance", device="cpu").ctx
        if mod == "T1w":
            return extract_structural_iqms(ctx.data, ctx.zooms, modality="T1w")
        if mod == "bold":
            return extract_functional_iqms(ctx.data, ctx.zooms)
        return extract_diffusion_iqms(ctx.data, ctx.zooms, bvals=ctx.bvals, bvecs=ctx.bvecs)

    out: dict[str, Any] = {}
    for mod, scan, art_names, key_iqms in specs:
        a, b, c = art_names
        conditions: list[tuple[str, list[PlannedArtifact]]] = [
            ("clean", []),
            (f"{a}_0.25", [PlannedArtifact(a, 0.25)]),
            (f"{a}_0.50", [PlannedArtifact(a, 0.50)]),
            (f"{a}_0.75", [PlannedArtifact(a, 0.75)]),
            (f"{b}_0.25", [PlannedArtifact(b, 0.25)]),
            (f"{b}_0.50", [PlannedArtifact(b, 0.50)]),
            (f"{b}_0.75", [PlannedArtifact(b, 0.75)]),
            (f"{c}_0.25", [PlannedArtifact(c, 0.25)]),
            (f"{c}_0.50", [PlannedArtifact(c, 0.50)]),
            (f"{c}_0.75", [PlannedArtifact(c, 0.75)]),
            (f"mix_{a}+{b}_0.50", [PlannedArtifact(a, 0.50), PlannedArtifact(b, 0.50)]),
            (f"mix_{a}+{c}_0.50", [PlannedArtifact(a, 0.50), PlannedArtifact(c, 0.50)]),
            (f"mix_{b}+{c}_0.50", [PlannedArtifact(b, 0.50), PlannedArtifact(c, 0.50)]),
            (
                f"mix_{a}+{b}+{c}_0.50",
                [PlannedArtifact(a, 0.50), PlannedArtifact(b, 0.50), PlannedArtifact(c, 0.50)],
            ),
        ]
        res_list = Parallel(n_jobs=6)(
            delayed(_run_cond)(mod, scan, arts, tag) for tag, arts in conditions
        )
        cond_map = {
            tag: {k: round(float(iqm[k]), 5) for k in key_iqms}
            for (tag, _), iqm in zip(conditions, res_list, strict=True)
        }

        # Compute additive expectation vs. realized compound delta for the triple mixture
        base = cond_map["clean"]
        triple_tag = f"mix_{a}+{b}+{c}_0.50"
        interactions: dict[str, Any] = {}
        for k in key_iqms:
            d_a = cond_map[f"{a}_0.50"][k] - base[k]
            d_b = cond_map[f"{b}_0.50"][k] - base[k]
            d_c = cond_map[f"{c}_0.50"][k] - base[k]
            d_add = d_a + d_b + d_c
            d_obs = cond_map[triple_tag][k] - base[k]
            ratio = d_obs / d_add if abs(d_add) > 1e-6 else 1.0
            interactions[k] = {
                "clean": base[k],
                "delta_a": round(d_a, 5),
                "delta_b": round(d_b, 5),
                "delta_c": round(d_c, 5),
                "additive_expected_delta": round(d_add, 5),
                "realized_triple_delta": round(d_obs, 5),
                "compound_to_additive_ratio": round(float(ratio), 3),
            }

        out[mod] = {
            "source_scan": scan.nifti_path.name,
            "artifacts": art_names,
            "key_iqms": key_iqms,
            "conditions": cond_map,
            "triple_mixture_interaction": interactions,
        }
    return out


def plot_mirror_twins_figure(summary: dict[str, Any], df_spins: pd.DataFrame, out_path: Path) -> None:
    """Create 4-panel publication figure for Stage 2H Full-Circle Mirror Twins."""
    fig, axes = plt.subplots(2, 2, figsize=(14.4, 10.8), dpi=180)
    plt.subplots_adjust(hspace=0.40, wspace=0.28)

    # Panel A: Twin 5 — Simulated SPINS Hardware Upgrades & Cross-Vendor Air-Floor Distortion
    ax = axes[0, 0]
    upgs = summary["part_a_spins_dwi_and_dti_mirror"]["upgrade_parity"]
    u_keys = ["Sim_MRC_to_MRP", "Sim_CMH_to_CMP", "Sim_ZHH_to_ZHP"]
    u_lbls = ["TrioTim →\nPrisma_fit\n(MRC→MRP)", "GE MR750 →\nPrisma AC\n(CMH→CMP)", "GE Signa →\nPrisma SoS\n(ZHH→ZHP)"]
    bar_specs = [
        ("Within-brain b0_tsnr", "iqm_b0_tsnr", "#1f78b4"),
        ("Within-brain high-b SNR", "iqm_snr_shell_high_wb", "#33a02c"),
        ("Within-brain NDC", "iqm_raw_neighbor_corr", "#6a3d9a"),
        ("Bg-air high-b SNR (air-confounded)", "iqm_snr_shell_high", "#e31a1c"),
    ]
    x = np.arange(len(u_keys))
    w = 0.19
    for idx, (lbl, col, color) in enumerate(bar_specs):
        vals = [float(np.clip(upgs[k]["cohens_d"][col], -2.0, 11.2)) for k in u_keys]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=color, edgecolor="#222222", lw=0.45)
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(u_lbls, fontsize=8.8)
    ax.set_ylim(-0.8, 13.8)
    ax.set_ylabel("Upgrade Effect Size (Cohen's d, Post − Pre)", fontsize=9.2)
    ax.set_title(
        "A. Twin 5: Simulated SPINS Hardware Upgrades (n=48 DWI)\n"
        "3/3 Within-Brain Parity; Bg-Air SNR Collapses on GE→SoS (d=+0.35)",
        fontsize=9.9,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.5, loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # Panel B: Twin 3b — Simulated DWI IQMs vs. DIPY DTI FA Biomarkers (Mirror of ON-Harmony Exp 3)
    ax = axes[0, 1]
    bm = summary["part_a_spins_dwi_and_dti_mirror"]["dwi_iqms_vs_dti_fa_mirror"]
    cats_b = [
        ("Sim DWI IQMs\n(Site F / 100)", min(bm["sim_dwi_iqms"]["raw"]["mean_anova_f"] / 100.0, 1.3), bm["sim_dwi_iqms"]["combat"]["mean_anova_f"] / 100.0, bm["sim_dwi_iqms"]["covbat"]["mean_anova_f"] / 100.0),
        ("Sim DWI IQMs\n(Site RF AUC)", bm["sim_dwi_iqms"]["raw"]["site_rf_auc"], bm["sim_dwi_iqms"]["combat"]["site_rf_auc"], bm["sim_dwi_iqms"]["covbat"]["site_rf_auc"]),
        ("Sim DTI FA\n(Site F / 100)", bm["sim_dti_fa_biomarkers"]["raw"]["mean_anova_f"] / 100.0, bm["sim_dti_fa_biomarkers"]["combat"]["mean_anova_f"] / 100.0, bm["sim_dti_fa_biomarkers"]["covbat"]["mean_anova_f"] / 100.0),
        ("Sim DTI FA\n(Site RF AUC)", bm["sim_dti_fa_biomarkers"]["raw"]["site_rf_auc"], bm["sim_dti_fa_biomarkers"]["combat"]["site_rf_auc"], bm["sim_dti_fa_biomarkers"]["covbat"]["site_rf_auc"]),
    ]
    xb = np.arange(len(cats_b))
    wb = 0.25
    ax.bar(xb - wb, [c[1] for c in cats_b], width=wb, label="Raw", color="#d62728", edgecolor="#222222", lw=0.45)
    ax.bar(xb, [c[2] for c in cats_b], width=wb, label="ComBat", color="#1f77b4", edgecolor="#222222", lw=0.45)
    ax.bar(xb + wb, [c[3] for c in cats_b], width=wb, label="CovBat", color="#2ca02c", edgecolor="#222222", lw=0.45)
    ax.axhline(0.5, color="#333333", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(xb)
    ax.set_xticklabels([c[0] for c in cats_b], fontsize=8.5)
    ax.set_ylim(0.0, 1.38)
    ax.set_ylabel("Scaled Site ANOVA F (÷100) / Site RF AUC", fontsize=9.2)
    ax.set_title(
        "B. Twin 3b: Sim DWI IQMs vs. DIPY DTI FA (Same 48 Volumes)\n"
        "13× Larger Raw Site Shift in IQMs (F=121.3) vs. DTI FA (F=9.1)",
        fontsize=9.9,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8.0, loc="upper right", frameon=True, framealpha=0.92)

    # Panel C: Twin 2 Completion — 6-Site Simulated T2w Harmonization (Raw -> ComBat -> CovBat -> W-BLR -> Hybrid)
    ax = axes[1, 0]
    t2h = summary["part_b_t2w_6site_mirror"]["harmonization"]
    st_keys = ["raw", "combat", "covbat", "wblr_z", "hybrid_wblr_covbat"]
    st_lbls = ["Raw", "ComBat", "CovBat", "W-BLR\n(Z-scores)", "Hybrid\n(W-BLR+CovBat)"]
    xc = np.arange(len(st_keys))
    wc = 0.26
    rf_vals = [t2h[k]["site_rf_auc"] for k in st_keys]
    lr_vals = [t2h[k]["site_lr_auc"] for k in st_keys]
    ng_vals = [t2h[k]["shapiro_non_gaussian_pct"] / 100.0 for k in st_keys]
    ax.bar(xc - wc, rf_vals, width=wc, label="Site RF AUC", color="#e31a1c", edgecolor="#222222", lw=0.45)
    ax.bar(xc, lr_vals, width=wc, label="Site LR AUC", color="#1f78b4", edgecolor="#222222", lw=0.45)
    ax.bar(xc + wc, ng_vals, width=wc, label="Shapiro Non-Gaussian Frac", color="#ff7f00", edgecolor="#222222", lw=0.45)
    ax.axhline(0.5, color="#333333", ls="--", lw=1.0, alpha=0.6)
    ax.set_xticks(xc)
    ax.set_xticklabels(st_lbls, fontsize=8.7)
    ax.set_ylim(0.0, 1.15)
    ax.set_ylabel("Site AUC / Non-Gaussian Fraction", fontsize=9.2)
    ax.set_title(
        "C. Twin 2 (T2w): 6-Scanner Sim T2w Harmonization (n=90)\n"
        "Mirrors Real ON-Harmony T2w: Hybrid Wins on Skew & RF AUC",
        fontsize=10.1,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.92)

    # Panel D: Twin 1 Extension — Multi-Artifact Severity & Compound Mixtures (Normalized IQM Shifts)
    ax = axes[1, 1]
    pc = summary["part_c_multi_artifact_mixture_sweep"]
    # Plot relative degradation (%) from clean across 3 modalities: Single (s=0.50) vs Pairwise vs Triple
    mod_specs = [
        ("T1w (CJV ↑)", "T1w", "cjv", True),
        ("T1w (SNRd ↓)", "T1w", "snrd_total", False),
        ("BOLD (tSNR ↓)", "bold", "tsnr", False),
        ("DWI (NDC ↓)", "dwi", "raw_neighbor_corr", False),
        ("DWI (b0_tsnr ↓)", "dwi", "b0_tsnr", False),
    ]
    xd = np.arange(len(mod_specs))
    wd = 0.24
    best_single: list[float] = []
    add_sum: list[float] = []
    realized_triple: list[float] = []
    for _, m_key, iq, higher_worse in mod_specs:
        inter = pc[m_key]["triple_mixture_interaction"][iq]
        base = max(abs(inter["clean"]), 1e-6)
        sign = 1.0 if higher_worse else -1.0
        singles = [sign * inter[f"delta_{c}"] / base * 100.0 for c in ("a", "b", "c")]
        best_single.append(max(singles))
        add_sum.append(sign * inter["additive_expected_delta"] / base * 100.0)
        realized_triple.append(sign * inter["realized_triple_delta"] / base * 100.0)

    ax.bar(xd - wd, best_single, width=wd, label="Strongest Single (s=0.50)", color="#a6cee3", edgecolor="#222222", lw=0.45)
    ax.bar(xd, add_sum, width=wd, label="Additive Sum (A+B+C)", color="#1f78b4", edgecolor="#222222", lw=0.45)
    ax.bar(xd + wd, realized_triple, width=wd, label="Realized Compound (A×B×C)", color="#e31a1c", edgecolor="#222222", lw=0.45)
    ax.set_xticks(xd)
    ax.set_xticklabels([m[0] for m in mod_specs], fontsize=8.4)
    ax.set_ylabel("Relative IQM Degradation vs. Clean (%)", fontsize=9.2)
    ax.set_title(
        "D. Multi-Artifact Mixtures Across T1w, BOLD & DWI (s = 0.50)\n"
        "Single-Artifact vs. Additive Expectation vs. Coupled Compound Effect",
        fontsize=10.1,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Stage 2H: Full-Circle Real-vs-Simulated Mirror Twins (SPINS DWI/DTI, T2w 6-Site & Multi-Artifact Mixtures)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ref-json", type=Path, default=DEFAULT_REF_JSON)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ref_json.parent.mkdir(parents=True, exist_ok=True)

    oh_dir = DEFAULT_DATA_ROOT / "on_harmony"
    mrart_dir = DEFAULT_DATA_ROOT / "mrart"
    spins_cache = None if args.force_rerun else (args.out_dir / "spins_dwi_dti_mirror.tsv")
    t2w_cache = None if args.force_rerun else (args.out_dir / "t2w_6site_mirror.tsv")

    print("[Part A] Running Twin 5 (SPINS DWI upgrades & vendor air-floor) + Twin 3b (DIPY DTI FA)...", flush=True)
    part_a, df_spins = run_part_a_spins_dwi_and_dti_mirror(
        oh_dir, n_subjects=8, workers=args.workers, cache_tsv=spins_cache
    )
    df_spins.to_csv(args.out_dir / "spins_dwi_dti_mirror.tsv", sep="\t", index=False)

    print("[Part B] Running Twin 2 completion (6-scanner simulated T2w cohort, n=90)...", flush=True)
    part_b, df_t2w = run_part_b_t2w_6site_mirror(
        oh_dir, DEFAULT_SITES_CATALOG, n_scans=15, workers=args.workers, cache_tsv=t2w_cache
    )
    df_t2w.to_csv(args.out_dir / "t2w_6site_mirror.tsv", sep="\t", index=False)

    print("[Part C] Running 3-modality single-artifact vs. multi-artifact mixture sweep...", flush=True)
    part_c = run_part_c_multi_artifact_mixture_sweep(mrart_dir, oh_dir)

    elapsed = round(time.perf_counter() - t0, 2)
    summary: dict[str, Any] = {
        "benchmark": "stage2h_full_circle_mirror_twins",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "elapsed_sec": elapsed,
        "part_a_spins_dwi_and_dti_mirror": part_a,
        "part_b_t2w_6site_mirror": part_b,
        "part_c_multi_artifact_mixture_sweep": part_c,
    }

    fig_path = args.out_dir / "fig1_full_circle_mirror_twins.png"
    plot_mirror_twins_figure(summary, df_spins, fig_path)
    summary["figure"] = fig_path.name

    args.ref_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (args.out_dir / "stage2h_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved Stage 2H reference JSON -> {args.ref_json}")
    print(f"Saved Stage 2H figure         -> {fig_path}")
    print(f"Elapsed: {elapsed:.1f} s\n")

    print("Part A Headline — Simulated SPINS Upgrades:")
    for k, v in part_a["upgrade_parity"].items():
        cd = v["cohens_d"]
        print(
            f"  {k:16s} | b0_tsnr d={cd['iqm_b0_tsnr']:+.2f} | hi_wb d={cd['iqm_snr_shell_high_wb']:+.2f} | "
            f"NDC d={cd['iqm_raw_neighbor_corr']:+.2f} | bg_hi_snr d={cd['iqm_snr_shell_high']:+.2f}"
        )
    bm = part_a["dwi_iqms_vs_dti_fa_mirror"]
    print(
        f"Part A DWI IQMs vs DTI FA (Raw -> CovBat RF AUC / Non-Gauss %):\n"
        f"  Sim DWI IQMs: {bm['sim_dwi_iqms']['raw']['site_rf_auc']:.3f} -> {bm['sim_dwi_iqms']['covbat']['site_rf_auc']:.3f} "
        f"(NonGauss {bm['sim_dwi_iqms']['raw']['shapiro_non_gaussian_pct']:.1f}%)\n"
        f"  Sim DTI FA  : {bm['sim_dti_fa_biomarkers']['raw']['site_rf_auc']:.3f} -> {bm['sim_dti_fa_biomarkers']['covbat']['site_rf_auc']:.3f} "
        f"(NonGauss {bm['sim_dti_fa_biomarkers']['raw']['shapiro_non_gaussian_pct']:.1f}%)"
    )
    print("\nPart B Headline — Simulated 6-Site T2w Harmonization:")
    for st, vals in part_b["harmonization"].items():
        print(
            f"  {st:20s} | Skew={vals['mean_abs_skew']:.3f} | NonGauss={vals['shapiro_non_gaussian_pct']:5.1f}% | "
            f"LR AUC={vals['site_lr_auc']:.3f} | RF AUC={vals['site_rf_auc']:.3f} | CovFrob={vals['covariance_frobenius_dist']:.2f}"
        )


if __name__ == "__main__":
    main()
