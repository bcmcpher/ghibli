"""Priority 2 Addendum (Track 2D): Scanner-Invariant Dual-Index Quality Audit (Q_abs + Q_rel).

Evaluates whether MRI IQMs can be scaled/combined to quantify scan quality across
heterogeneous scanners without collapsing on whole-site hardware failures:

  - Part A (Quality-to-Site Pareto Audit):
      Maps all 43 T1w IQMs (plus 23 BOLD & 18 DWI ON-Harmony IQMs) by clean
      scanner leakage (`Site eta^2`) vs. true artifact sensitivity (MR-ART real
      motion AUC, ABIDE-I within-site human-fail AUC, FastSurfer surface Euler |rho|).
  - Part B (17-Site ABIDE-I LOSO + Harmonized-IQM Comparison, n = 1,101):
      Compares Raw All-43, Tier-1 `Q_abs` (lambda_site sweep), `ComBat`-IQMs,
      `CovBat`-IQMs, `BW-OT`-IQMs, `W-BLR (PCN)` Z-scores, `Q_rel`, and Dual-Index
      `(Q_abs, Q_rel)` on unseen-site human-fail AUC and clean-pass cross-site bias.
  - Part C (Zero-Shot External Cross-Cohort Audit across 5 Unseen Cohorts):
      Applies ABIDE-trained `Raw All-43` vs. `Tier-1 Site-Invariant Q_abs` zero-shot
      to IXI (3-vendor invariance + age leakage), MR-ART (436 real motion scans),
      FastSurfer (surface Euler number), OASIS-2 (AD/age leakage), and Stage 3A lesions.
  - Part D (Whole-Site Failure vs. Cross-Era Hardware Ceiling — Harmonized IQMs vs. Dual-Index):
      Proves that ALL site-harmonized IQMs (`ComBat`, `CovBat`, `BW-OT`, `W-BLR`, `Q_rel`)
      collapse (~0.50 AUC) on systemic whole-site hardware failure while `Q_abs` catches it,
      and maps the exact Option A (`Q_abs` vs. exact chi2 survival `Q_rel_pct`) 4 quadrants.
  - Part E (Full-Circle Injected-Artifact Trajectories & Downstream FastSurfer Calibration):
      Runs 5 distinct ghibli physics artifacts (`motion_3d`, `rician_noise`, `bias_field`,
      `ghosting_3d`, `gibbs_ringing`) across severities s in {0.0, 0.30, 0.60, 0.90} on
      3 clean IXI vendors (48 scans), tracks trajectories + `top3_culprits` in the 2D
      `(Q_abs, Q_rel_pct)` plane, and calibrates `Delta Q_abs` against FastSurfer cortical
      thinning (%) and FreeSurfer surface Euler number defects.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from ghibli.config import SiteProfileConfig
from ghibli.harmonization.combat import harmonize_combat, harmonize_covbat
from ghibli.harmonization.distributional import harmonize_bures_wasserstein_ot
from ghibli.harmonization.normative import harmonize_pcntoolkit
from ghibli.io.bids import BIDSScan
from ghibli.iqm.quality_index import (
    T1W_TIER1_SELF_NORMALIZED,
    ScannerInvariantQualityModel,
    SiteRelativeQualityCalibrator,
    classify_dual_quality,
    select_tier1_columns,
    strip_iqm_prefix,
)
from ghibli.iqm.structural import extract_structural_iqms
from ghibli.pipeline.engine import execute_recipe
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe, derive_seed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ABIDE_PATH = Path("benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv")
IXI_PATH = Path("benchmark_output/09a_stage4_ixi_lifespan_covariates/ixi_features.tsv")
IXI_MANIFEST = Path("/media/data/qc-studio/data/external_cohorts/ixi/ixi_manifest.tsv")
OASIS_PATH = Path("benchmark_output/09b_stage4_oasis2_longitudinal_atrophy/oasis2_features.tsv")
MRART_PATH = Path("benchmark_output/09d_stage4_new_iqm_real_validation/mrart_t1w_new_iqms.tsv")
FASTSURFER_PATH = Path("benchmark_output/10d_priority2a_fastsurfer_audit/fastsurfer_full_merged.tsv")
ONH_T1_PATH = Path("benchmark_output/03a_empirical_site_variance/on_harmony_T1w_iqms.tsv")
ONH_BOLD_PATH = Path("benchmark_output/03a_empirical_site_variance/on_harmony_bold_iqms.tsv")
ONH_DWI_PATH = Path("benchmark_output/03a_empirical_site_variance/on_harmony_dwi_iqms.tsv")
LESION_PATH = Path("benchmark_output/08a_stage3a_real_lesion_audit/all_real_lesion_iqms.tsv")

OUT_DIR = Path("benchmark_output/10f_scanner_invariant_quality_index")
REF_JSON = Path("benchmarks/references/priority2_scanner_invariant_quality_index.json")


def _site_eta2(values: np.ndarray, sites: np.ndarray) -> float:
    mask = np.isfinite(values)
    v = values[mask]
    s = sites[mask]
    if len(v) < 6 or np.var(v) < 1e-12:
        return float("nan")
    grand = float(np.mean(v))
    ss_tot = float(np.sum((v - grand) ** 2))
    ss_between = 0.0
    for grp in np.unique(s):
        gv = v[s == grp]
        if len(gv) > 0:
            ss_between += len(gv) * (float(np.mean(gv)) - grand) ** 2
    return float(np.clip(ss_between / (ss_tot + 1e-12), 0.0, 1.0))


def _safe_auc(y: np.ndarray, scores: np.ndarray, unsigned: bool = True) -> float | None:
    mask = np.isfinite(y) & np.isfinite(scores)
    if mask.sum() < 10 or len(np.unique(y[mask])) < 2:
        return None
    a = float(roc_auc_score(y[mask], scores[mask]))
    return max(a, 1.0 - a) if unsigned else a


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float | None:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 4 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return None
    r, _ = stats.spearmanr(x[mask], y[mask])
    return float(r)


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float | None:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return None
    sp = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / (sp + 1e-12))


def _part_a_pareto_audit(
    abide: pd.DataFrame,
    ixi: pd.DataFrame,
    mrart: pd.DataFrame,
    fs: pd.DataFrame,
    onh_t1: pd.DataFrame,
    onh_bold: pd.DataFrame,
    onh_dwi: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Part A: Compute clean scanner leakage vs. true artifact sensitivity for every IQM."""
    ab_pass = abide[abide["human_fail"] == 0].copy()
    iqm_cols = [c for c in abide.columns if c.startswith("iqm_")]
    tier1_set = set(T1W_TIER1_SELF_NORMALIZED)
    fs_renamed = fs.rename(columns={c: f"iqm_{c[7:]}" for c in fs.columns if c.startswith("ghibli_")})

    rows: list[dict[str, Any]] = []
    for col in iqm_cols:
        base = strip_iqm_prefix(col)
        eta_ixi = (
            _site_eta2(pd.to_numeric(ixi[col], errors="coerce").to_numpy(), ixi["site"].astype(str).to_numpy())
            if col in ixi.columns
            else np.nan
        )
        eta_ab = _site_eta2(pd.to_numeric(ab_pass[col], errors="coerce").to_numpy(), ab_pass["site"].astype(str).to_numpy())
        eta_onh = (
            _site_eta2(pd.to_numeric(onh_t1[col], errors="coerce").to_numpy(), onh_t1["site_id"].astype(str).to_numpy())
            if col in onh_t1.columns
            else np.nan
        )

        mr_auc = (
            _safe_auc((mrart["score"].to_numpy() >= 2).astype(int), pd.to_numeric(mrart[col], errors="coerce").to_numpy())
            if col in mrart.columns
            else None
        )
        ws_aucs: list[float] = []
        for _, sdf in abide.groupby("site"):
            y_s = sdf["human_fail"].to_numpy()
            if len(np.unique(y_s)) == 2 and (y_s == 1).sum() >= 3 and (y_s == 0).sum() >= 3:
                a_s = _safe_auc(y_s, pd.to_numeric(sdf[col], errors="coerce").to_numpy(), unsigned=True)
                if a_s is not None:
                    ws_aucs.append(a_s)
        ab_ws_auc = float(np.mean(ws_aucs)) if ws_aucs else np.nan

        fs_euler_rho = (
            abs(_safe_spearman(pd.to_numeric(fs_renamed[col], errors="coerce").to_numpy(), fs_renamed["mean_euler"].to_numpy()) or 0.0)
            if col in fs_renamed.columns
            else np.nan
        )

        clean_etas = [x for x in [eta_ixi, eta_ab, eta_onh] if np.isfinite(x)]
        mean_site_eta2 = float(np.mean(clean_etas)) if clean_etas else np.nan
        qual_parts = [x for x in [mr_auc, ab_ws_auc] if x is not None and np.isfinite(x)]
        mean_qual_auc = float(np.mean(qual_parts)) if qual_parts else np.nan
        qsr = float(max(mean_qual_auc - 0.5, 0.0) / (mean_site_eta2 + 0.05)) if np.isfinite(mean_qual_auc) and np.isfinite(mean_site_eta2) else np.nan

        rows.append(
            {
                "iqm": base,
                "col": col,
                "tier": "Tier1_SelfNorm" if base in tier1_set else "Tier2_ScannerCoupled",
                "eta2_ixi_3vendor": round(float(eta_ixi), 4) if np.isfinite(eta_ixi) else None,
                "eta2_abide17_clean": round(float(eta_ab), 4) if np.isfinite(eta_ab) else None,
                "eta2_onh6_traveling": round(float(eta_onh), 4) if np.isfinite(eta_onh) else None,
                "mean_clean_site_eta2": round(mean_site_eta2, 4) if np.isfinite(mean_site_eta2) else None,
                "mrart_motion_auc": round(float(mr_auc), 4) if mr_auc is not None else None,
                "abide_withinsite_fail_auc": round(float(ab_ws_auc), 4) if np.isfinite(ab_ws_auc) else None,
                "fastsurfer_euler_abs_rho": round(float(fs_euler_rho), 4) if np.isfinite(fs_euler_rho) else None,
                "mean_quality_auc": round(mean_qual_auc, 4) if np.isfinite(mean_qual_auc) else None,
                "quality_to_site_ratio": round(qsr, 4) if np.isfinite(qsr) else None,
            }
        )

    pareto_df = pd.DataFrame(rows).sort_values("quality_to_site_ratio", ascending=False).reset_index(drop=True)
    pareto_df.to_csv(OUT_DIR / "t1w_pareto_audit.tsv", sep="\t", index=False)

    bold_eta = {
        strip_iqm_prefix(c): round(_site_eta2(pd.to_numeric(onh_bold[c], errors="coerce").to_numpy(), onh_bold["site_id"].astype(str).to_numpy()), 4)
        for c in onh_bold.columns
        if c.startswith("iqm_")
    }
    dwi_eta = {
        strip_iqm_prefix(c): round(_site_eta2(pd.to_numeric(onh_dwi[c], errors="coerce").to_numpy(), onh_dwi["site_id"].astype(str).to_numpy()), 4)
        for c in onh_dwi.columns
        if c.startswith("iqm_")
    }

    t1_tier_summary = {
        tier: {
            "n_iqms": int(len(gdf)),
            "median_clean_site_eta2": round(float(gdf["mean_clean_site_eta2"].median()), 4),
            "median_mrart_auc": round(float(gdf["mrart_motion_auc"].median()), 4),
            "median_abide_ws_auc": round(float(gdf["abide_withinsite_fail_auc"].median()), 4),
            "median_euler_abs_rho": round(float(gdf["fastsurfer_euler_abs_rho"].median()), 4),
            "median_qsr": round(float(gdf["quality_to_site_ratio"].median()), 4),
        }
        for tier, gdf in pareto_df.groupby("tier")
    }

    summary_a = {
        "tier_comparison_t1w": t1_tier_summary,
        "top_10_golden_quadrant_t1w": pareto_df.head(10)[
            ["iqm", "tier", "mean_clean_site_eta2", "mrart_motion_auc", "abide_withinsite_fail_auc", "fastsurfer_euler_abs_rho", "quality_to_site_ratio"]
        ].to_dict("records"),
        "bottom_5_most_scanner_locked_t1w": pareto_df.sort_values("mean_clean_site_eta2", ascending=False).head(5)[
            ["iqm", "tier", "mean_clean_site_eta2", "mrart_motion_auc", "abide_withinsite_fail_auc"]
        ].to_dict("records"),
        "onh_bold_site_eta2_sorted": dict(sorted(bold_eta.items(), key=lambda kv: (kv[1] if np.isfinite(kv[1]) else 9.0))),
        "onh_dwi_site_eta2_sorted": dict(sorted(dwi_eta.items(), key=lambda kv: (kv[1] if np.isfinite(kv[1]) else 9.0))),
    }
    return pareto_df, summary_a


def _eval_abide_oof_score(abide: pd.DataFrame, score: np.ndarray, higher_is_better: bool) -> dict[str, Any]:
    y = abide["human_fail"].to_numpy(dtype=int)
    fail_score = -score if higher_is_better else score
    pooled_auc = float(roc_auc_score(y, fail_score))

    per_site_aucs: list[float] = []
    pass_site_means: list[float] = []
    for _, sdf in abide.groupby("site"):
        idx = sdf.index.to_numpy()
        ys = y[idx]
        if len(np.unique(ys)) == 2 and (ys == 1).sum() >= 3 and (ys == 0).sum() >= 3:
            per_site_aucs.append(float(roc_auc_score(ys, fail_score[idx])))
        pass_idx = idx[ys == 0]
        if len(pass_idx) >= 5:
            pass_site_means.append(float(np.mean(score[pass_idx])))

    pass_m = y == 0
    clean_eta2 = _site_eta2(score[pass_m], abide.loc[pass_m, "site"].astype(str).to_numpy())
    med_thresh = float(np.percentile(fail_score, 80))
    clean_fprs = [
        float(np.mean(fail_score[sdf.index.to_numpy()[y[sdf.index.to_numpy()] == 0]] >= med_thresh))
        for _, sdf in abide.groupby("site")
        if (y[sdf.index.to_numpy()] == 0).sum() >= 5
    ]
    return {
        "loso_pooled_auc": round(pooled_auc, 4),
        "loso_mean_persite_auc": round(float(np.mean(per_site_aucs)), 4),
        "loso_median_persite_auc": round(float(np.median(per_site_aucs)), 4),
        "clean_pass_site_eta2": round(float(clean_eta2), 4),
        "clean_pass_site_mean_sd": round(float(np.std(pass_site_means)), 3),
        "clean_site_fpr_sd_at_p80": round(float(np.std(clean_fprs)), 4),
    }


def _part_b_abide_loso(abide: pd.DataFrame) -> dict[str, Any]:
    """Part B: 17-site ABIDE-I LOSO comparing Raw, Site-Invariant Q_abs, Harmonized IQMs, and Q_rel."""
    all_43 = [c for c in abide.columns if c.startswith("iqm_")]
    tier1 = select_tier1_columns(all_43)
    sites = sorted(abide["site"].astype(str).unique().tolist())

    # 1. Zero-target-site Q_abs models (strict LOSO)
    configs = [
        ("All43_Raw_lam0", all_43, 0.0),
        ("All43_SiteInv_lam5", all_43, 5.0),
        ("All43_SiteInv_lam20", all_43, 20.0),
        ("Tier1_Raw_lam0", tier1, 0.0),
        ("Tier1_SiteInv_lam1", tier1, 1.0),
        ("Tier1_SiteInv_lam5", tier1, 5.0),
        ("Tier1_SiteInv_lam20", tier1, 20.0),
        ("Tier1_SiteInv_lam100", tier1, 100.0),
    ]
    results: dict[str, Any] = {}
    oof_store: dict[str, np.ndarray] = {}

    for name, fcols, lam_s in configs:
        oof_q = np.zeros(len(abide), dtype=np.float64)
        for held_site in sites:
            tr_m = (abide["site"].astype(str) != held_site).to_numpy()
            te_m = ~tr_m
            tr_df = abide.iloc[tr_m]
            te_df = abide.iloc[te_m]
            mod = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=lam_s, class_balanced=True).fit(
                tr_df, fcols, tr_df["human_fail"].to_numpy(dtype=float), clean_ref_df=tr_df[tr_df["human_fail"] == 0], clean_site_col="site"
            )
            oof_q[te_m] = mod.predict_q_abs(te_df)
        oof_store[name] = oof_q
        results[name] = _eval_abide_oof_score(abide, oof_q, higher_is_better=True)

    # 2. Harmonized-IQM competitors (Oracle access to target site's scans to harmonize before LOSO classification!)
    # Compare ComBat, CovBat, BW-OT, and W-BLR (PCN) on Tier-1 IQMs
    ab_clean_num = abide.copy()
    ab_clean_num["age_fill"] = pd.to_numeric(ab_clean_num["age"], errors="coerce").fillna(
        pd.to_numeric(ab_clean_num["age"], errors="coerce").median()
    )
    harm_tables: dict[str, pd.DataFrame] = {
        "ComBat_Tier1_Oracle": harmonize_combat(ab_clean_num, tier1, site_col="site", covar_cols=["age_fill"]),
        "CovBat_Tier1_Oracle": harmonize_covbat(ab_clean_num, tier1, site_col="site", covar_cols=["age_fill"]),
        "BW_OT_Tier1_Oracle": harmonize_bures_wasserstein_ot(
            ab_clean_num, tier1, site_col="site", covar_cols=["age_fill"], quantile_pre=False
        ),
        "WBLR_PCN_Tier1_Oracle": harmonize_pcntoolkit(
            ab_clean_num, tier1, site_col="site", covar_cols=["age_fill"], n_iter=60, quiet=True
        ),
    }
    for hname, hdf in harm_tables.items():
        oof_h = np.zeros(len(abide), dtype=np.float64)
        for held_site in sites:
            tr_m = (abide["site"].astype(str) != held_site).to_numpy()
            te_m = ~tr_m
            mod_h = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0, class_balanced=True).fit(
                hdf.iloc[tr_m], tier1, abide.iloc[tr_m]["human_fail"].to_numpy(dtype=float)
            )
            oof_h[te_m] = mod_h.predict_q_abs(hdf.iloc[te_m])
        results[hname] = _eval_abide_oof_score(abide, oof_h, higher_is_better=True)

    # 3. Within-site Q_rel (unsupervised site-relative calibration) & Dual-Index blend
    cal = SiteRelativeQualityCalibrator(min_site_n=8).fit(ab_clean_num, all_43, site_col="site", covar_cols=["age_fill"])
    q_rel_df = cal.transform(ab_clean_num, site_col="site")
    assert isinstance(q_rel_df, pd.DataFrame)
    results["WithinSite_Qrel_Pct_Oracle"] = _eval_abide_oof_score(abide, q_rel_df["q_rel_pct"].to_numpy(), higher_is_better=True)
    results["WithinSite_Qrel_Zrel_Oracle"] = _eval_abide_oof_score(abide, q_rel_df["z_rel"].to_numpy(), higher_is_better=True)

    q_abs_best = oof_store["Tier1_SiteInv_lam5"]
    z_rel = q_rel_df["z_rel"].to_numpy()
    dual_score = q_abs_best + 12.0 * z_rel
    results["DualIndex_Qabs_plus_Qrel"] = _eval_abide_oof_score(abide, dual_score, higher_is_better=True)
    return results


def _part_c_zeroshot_external(
    abide: pd.DataFrame,
    ixi: pd.DataFrame,
    mrart: pd.DataFrame,
    fs: pd.DataFrame,
    oasis: pd.DataFrame,
    lesions: pd.DataFrame,
) -> tuple[dict[str, Any], ScannerInvariantQualityModel]:
    """Part C: Train strictly on ABIDE-I (17 sites), test ZERO-SHOT on 5 unseen external cohorts."""
    all_43 = [c for c in abide.columns if c.startswith("iqm_")]
    tier1 = select_tier1_columns(all_43)
    y_ab = abide["human_fail"].to_numpy(dtype=float)
    clean_ab = abide[abide["human_fail"] == 0]

    les_t1 = lesions[(lesions["modality"] == "T1w") & (lesions["status"] == "ok")].copy()
    overlap_tier1 = [c for c in tier1 if c in les_t1.columns]

    models = {
        "All43_Raw_lam0": ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0).fit(
            abide, all_43, y_ab, clean_ref_df=clean_ab, clean_site_col="site"
        ),
        "Tier1_Raw_lam0": ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0).fit(
            abide, tier1, y_ab, clean_ref_df=clean_ab, clean_site_col="site"
        ),
        "Tier1_SiteInv_lam5": ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0).fit(
            abide, tier1, y_ab, clean_ref_df=clean_ab, clean_site_col="site"
        ),
        "Tier1_SiteInv_lam20": ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=20.0).fit(
            abide, tier1, y_ab, clean_ref_df=clean_ab, clean_site_col="site"
        ),
        "Tier1_SiteInv_BioInv_lam20": ScannerInvariantQualityModel(
            lambda_ridge=1.0, lambda_site=20.0, lambda_bio=10.0
        ).fit(abide, tier1, y_ab, clean_ref_df=clean_ab, clean_site_col="site", bio_covar_cols=["age"]),
    }

    fs_renamed = fs.rename(columns={c: f"iqm_{c[7:]}" for c in fs.columns if c.startswith("ghibli_")})
    out: dict[str, Any] = {}
    for mname, mod in models.items():
        q_ixi = mod.predict_q_abs(ixi)
        ixi_site_means = {s: round(float(q_ixi[ixi["site"] == s].mean()), 2) for s in sorted(ixi["site"].unique())}
        ixi_eta2 = _site_eta2(q_ixi, ixi["site"].astype(str).to_numpy())
        ixi_age_rho = _safe_spearman(q_ixi, pd.to_numeric(ixi["age"], errors="coerce").to_numpy())

        q_mr = mod.predict_q_abs(mrart)
        mr_s = mrart["score"].to_numpy(dtype=int)
        mr_auc_123 = float(roc_auc_score((mr_s >= 2).astype(int), -q_mr))
        m13 = (mr_s == 1) | (mr_s == 3)
        mr_auc_13 = float(roc_auc_score((mr_s[m13] == 3).astype(int), -q_mr[m13]))
        mr_rho = _safe_spearman(q_mr, mr_s.astype(float))

        q_fs = mod.predict_q_abs(fs_renamed)
        fs_euler_rho = _safe_spearman(q_fs, fs_renamed["mean_euler"].to_numpy(dtype=float))
        fs_real_m = (fs_renamed["domain"] == "real_mrart").to_numpy()
        fs_real_euler_rho = _safe_spearman(q_fs[fs_real_m], fs_renamed.loc[fs_real_m, "mean_euler"].to_numpy(dtype=float))

        q_oas = mod.predict_q_abs(oasis)
        oas_d = _cohens_d(q_oas[oasis["group"] == "Demented"], q_oas[oasis["group"] == "Nondemented"])
        oas_age_rho = _safe_spearman(q_oas, pd.to_numeric(oasis["age"], errors="coerce").to_numpy())

        out[mname] = {
            "ixi_3vendor_site_eta2": round(float(ixi_eta2), 4),
            "ixi_3vendor_means": ixi_site_means,
            "ixi_3vendor_mean_range": round(float(max(ixi_site_means.values()) - min(ixi_site_means.values())), 2),
            "ixi_age_spearman_rho": round(float(ixi_age_rho), 4) if ixi_age_rho is not None else None,
            "mrart_zeroshot_auc_1vs23": round(mr_auc_123, 4),
            "mrart_zeroshot_auc_1vs3": round(mr_auc_13, 4),
            "mrart_zeroshot_spearman_rho": round(float(mr_rho), 4) if mr_rho is not None else None,
            "fastsurfer_euler_rho_all30": round(float(fs_euler_rho), 4) if fs_euler_rho is not None else None,
            "fastsurfer_euler_rho_real18": round(float(fs_real_euler_rho), 4) if fs_real_euler_rho is not None else None,
            "oasis2_ad_vs_cn_cohens_d": round(float(oas_d), 4) if oas_d is not None else None,
            "oasis2_age_spearman_rho": round(float(oas_age_rho), 4) if oas_age_rho is not None else None,
        }

    overlap_core = [c for c in all_43 if c in les_t1.columns]
    m_les_core = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0).fit(
        abide, overlap_core, y_ab, clean_ref_df=clean_ab, clean_site_col="site"
    )
    m_les_t1 = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0).fit(
        abide, overlap_tier1, y_ab, clean_ref_df=clean_ab, clean_site_col="site"
    )
    les_pos = les_t1[les_t1["lesion_vol_cm3"] > 0].copy()
    out["stage3a_lesion_confounding"] = {
        "n_lesion_scans": int(len(les_pos)),
        "core31_raw_rho_vs_lesion_vol": round(float(_safe_spearman(m_les_core.predict_q_abs(les_pos), les_pos["lesion_vol_cm3"].to_numpy()) or 0.0), 4),
        "tier1_siteinv_rho_vs_lesion_vol": round(float(_safe_spearman(m_les_t1.predict_q_abs(les_pos), les_pos["lesion_vol_cm3"].to_numpy()) or 0.0), 4),
    }
    return out, models["Tier1_SiteInv_lam5"]


def _part_d_whole_site_and_harmonized_stress(
    abide: pd.DataFrame,
    ixi: pd.DataFrame,
    mrart: pd.DataFrame,
    m_abs: ScannerInvariantQualityModel,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Part D: Whole-site failure stress test comparing Q_abs vs Q_rel vs ComBat/CovBat/BW-OT/W-BLR IQMs."""
    all_43 = [c for c in abide.columns if c.startswith("iqm_")]
    tier1 = select_tier1_columns(all_43)

    mr_s1 = mrart[mrart["score"] == 1].set_index("subject")[all_43]
    mr_s3 = mrart[mrart["score"] == 3].set_index("subject")[all_43]
    common_subs = sorted(set(mr_s1.index).intersection(set(mr_s3.index)))
    emp_deltas = (mr_s3.loc[common_subs] - mr_s1.loc[common_subs]).to_numpy(dtype=np.float64)

    rng = np.random.default_rng(20261207)
    clean_deploy = ixi.copy().reset_index(drop=True)
    clean_deploy["deploy_site"] = clean_deploy["site"].astype(str)
    clean_deploy["true_regime"] = "clean"

    trans_parts = []
    for s_i, s_name in enumerate(sorted(ixi["site"].unique())):
        sdf = ixi[ixi["site"] == s_name].sample(n=6, random_state=42 + s_i).copy()
        d_idx = rng.integers(0, len(emp_deltas), size=len(sdf))
        sdf[all_43] = sdf[all_43].to_numpy(dtype=np.float64) + emp_deltas[d_idx]
        sdf["deploy_site"] = str(s_name)
        sdf["true_regime"] = "transient_artifact"
        trans_parts.append(sdf)
    transient_rows = pd.concat(trans_parts, ignore_index=True)

    whole_bad = ixi[ixi["site"] == "HH_Philips_3T"].sample(n=60, random_state=99).copy()
    d_idx_w = rng.integers(0, len(emp_deltas), size=len(whole_bad))
    whole_bad[all_43] = whole_bad[all_43].to_numpy(dtype=np.float64) + emp_deltas[d_idx_w]
    whole_bad["deploy_site"] = "Site_WholeDegraded"
    whole_bad["true_regime"] = "whole_site_degradation"

    keep_cols = all_43 + ["deploy_site", "true_regime"]
    deploy = pd.concat([clean_deploy[keep_cols], transient_rows[keep_cols], whole_bad[keep_cols]], ignore_index=True)

    # 1. Dual-Index (Option A: Q_abs & q_rel_pct; Option B: z_abs & z_rel)
    q_abs = m_abs.predict_q_abs(deploy)
    z_abs = m_abs.predict_z_abs(deploy)
    cal = SiteRelativeQualityCalibrator(min_site_n=8).fit(deploy, all_43, site_col="deploy_site")
    q_rel_df = cal.transform(deploy, site_col="deploy_site")
    assert isinstance(q_rel_df, pd.DataFrame)
    q_rel_pct = q_rel_df["q_rel_pct"].to_numpy()
    z_rel = q_rel_df["z_rel"].to_numpy()
    q_rel_mag = q_rel_df["q_rel_mag"].to_numpy()

    # 2. Harmonized-IQM competitors applied to the deployment pool (then scored by m_abs!)
    dep_cb = harmonize_combat(deploy, tier1, site_col="deploy_site")
    dep_cov = harmonize_covbat(deploy, tier1, site_col="deploy_site")
    dep_bw = harmonize_bures_wasserstein_ot(deploy, tier1, site_col="deploy_site", quantile_pre=False)
    dep_wblr = harmonize_pcntoolkit(deploy, tier1, site_col="deploy_site", n_iter=60, quiet=True)

    # Score harmonized tables with ABIDE-trained m_abs (or directional Z mean for W-BLR Z-scores)
    q_cb = m_abs.predict_q_abs(dep_cb)
    q_cov = m_abs.predict_q_abs(dep_cov)
    q_bw = m_abs.predict_q_abs(dep_bw)
    # Fit raw classifier on W-BLR ABIDE to score W-BLR deployment Z-scores on identical scale
    ab_wblr = harmonize_pcntoolkit(abide, tier1, site_col="site", n_iter=60, quiet=True)
    m_wblr = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0).fit(
        ab_wblr, tier1, abide["human_fail"].to_numpy(dtype=float)
    )
    q_wblr = m_wblr.predict_q_abs(dep_wblr)

    clean_m = (deploy["true_regime"] == "clean").to_numpy()
    trans_m = (deploy["true_regime"] == "transient_artifact").to_numpy()
    whole_m = (deploy["true_regime"] == "whole_site_degradation").to_numpy()

    def _pair_auc(pos_mask: np.ndarray, neg_mask: np.ndarray, fail_score: np.ndarray) -> float:
        m = pos_mask | neg_mask
        return round(float(roc_auc_score(pos_mask[m].astype(int), fail_score[m])), 4)

    # Option A quadrant classification (using clean IXI p10 cutoff for Q_abs and chi2 10% survival for q_rel_pct)
    q_abs_thresh = float(np.percentile(q_abs[clean_m], 10))
    q_rel_pct_thresh = 10.0
    quads_a = classify_dual_quality(q_abs, q_rel_pct, mode="pct", x_thresh=q_abs_thresh, y_thresh=q_rel_pct_thresh)

    # Cross-era hardware ceiling (D2)
    q_abs_mr1 = m_abs.predict_q_abs(mrart[mrart["score"] == 1])
    q_abs_mr3 = m_abs.predict_q_abs(mrart[mrart["score"] == 3])
    cross_era_auc = round(
        float(roc_auc_score(np.r_[np.zeros(int(clean_m.sum())), np.ones(len(q_abs_mr3))], np.r_[-q_abs[clean_m], -q_abs_mr3])),
        4,
    )
    within_prisma_auc = round(
        float(roc_auc_score(np.r_[np.zeros(len(q_abs_mr1)), np.ones(len(q_abs_mr3))], np.r_[-q_abs_mr1, -q_abs_mr3])),
        4,
    )

    summary_d = {
        "n_clean": int(clean_m.sum()),
        "n_transient_artifacts": int(trans_m.sum()),
        "n_whole_site_degraded": int(whole_m.sum()),
        "option_a_thresholds": {"q_abs_thresh": round(q_abs_thresh, 2), "q_rel_pct_thresh": q_rel_pct_thresh},
        "d1_transient_artifact_vs_clean_auc": {
            "Q_abs_SiteInvariant": _pair_auc(trans_m, clean_m, -q_abs),
            "Q_rel_Chi2_Pct": _pair_auc(trans_m, clean_m, -q_rel_pct),
            "Q_rel_DirZ": _pair_auc(trans_m, clean_m, -z_rel),
            "ComBat_IQMs": _pair_auc(trans_m, clean_m, -q_cb),
            "CovBat_IQMs": _pair_auc(trans_m, clean_m, -q_cov),
            "BW_OT_IQMs": _pair_auc(trans_m, clean_m, -q_bw),
            "WBLR_PCN_Zscores": _pair_auc(trans_m, clean_m, -q_wblr),
        },
        "d1_whole_site_degraded_vs_clean_auc": {
            "Q_abs_SiteInvariant": _pair_auc(whole_m, clean_m, -q_abs),
            "Q_rel_Chi2_Pct": _pair_auc(whole_m, clean_m, -q_rel_pct),
            "Q_rel_DirZ": _pair_auc(whole_m, clean_m, -z_rel),
            "ComBat_IQMs": _pair_auc(whole_m, clean_m, -q_cb),
            "CovBat_IQMs": _pair_auc(whole_m, clean_m, -q_cov),
            "BW_OT_IQMs": _pair_auc(whole_m, clean_m, -q_bw),
            "WBLR_PCN_Zscores": _pair_auc(whole_m, clean_m, -q_wblr),
        },
        "d2_cross_era_hardware_ceiling": {
            "clean_2005_ixi_vs_severe_motion_2022_prisma_q_abs_auc": cross_era_auc,
            "clean_2005_ixi_q_abs_median": round(float(np.median(q_abs[clean_m])), 2),
            "clean_2022_prisma_mrart_s1_q_abs_median": round(float(np.median(q_abs_mr1)), 2),
            "severe_motion_2022_prisma_mrart_s3_q_abs_median": round(float(np.median(q_abs_mr3)), 2),
            "within_2022_prisma_s1_vs_s3_q_abs_auc": within_prisma_auc,
        },
        "regime_medians": {
            reg: {
                "q_abs_median": round(float(np.median(q_abs[deploy["true_regime"] == reg])), 2),
                "q_rel_pct_median": round(float(np.median(q_rel_pct[deploy["true_regime"] == reg])), 2),
                "z_rel_median": round(float(np.median(z_rel[deploy["true_regime"] == reg])), 3),
                "quadrant_breakdown_option_a": pd.Series(quads_a[deploy["true_regime"] == reg]).value_counts(normalize=True).round(3).to_dict(),
            }
            for reg in ["clean", "transient_artifact", "whole_site_degradation"]
        },
    }

    deploy_out = deploy[["deploy_site", "true_regime"]].copy()
    deploy_out["q_abs"] = q_abs
    deploy_out["z_abs"] = z_abs
    deploy_out["q_rel_pct"] = q_rel_pct
    deploy_out["z_rel"] = z_rel
    deploy_out["q_rel_mag"] = q_rel_mag
    deploy_out["top3_culprits"] = q_rel_df["top3_culprits"]
    deploy_out["quadrant_option_a"] = quads_a
    deploy_out.to_csv(OUT_DIR / "part_d_whole_site_stress.tsv", sep="\t", index=False)
    return summary_d, deploy_out


def _part_e_full_circle_injected_and_fastsurfer(
    ixi: pd.DataFrame,
    fs: pd.DataFrame,
    m_abs: ScannerInvariantQualityModel,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Part E: Full-circle validation on 5 ghibli-injected artifacts across 3 vendors + FastSurfer calibration."""
    ramp_cache = OUT_DIR / "part_e_injected_ramps.tsv"
    artifacts = ["motion_3d", "rician_noise", "bias_field", "ghosting_3d", "gibbs_ringing"]
    severities = [0.30, 0.60, 0.90]
    all_43 = [c for c in ixi.columns if c.startswith("iqm_")]

    if ramp_cache.exists():
        ramp_df = pd.read_csv(ramp_cache, sep="\t")
    else:
        ixi_man = pd.read_csv(IXI_MANIFEST, sep="\t")
        ixi_man = ixi_man[ixi_man["nifti_path"].apply(lambda p: Path(str(p)).exists())].copy()
        passthrough = SiteProfileConfig(site_id="Native", passthrough=True)
        ramp_rows: list[dict[str, Any]] = []

        # Pick 1 representative middle-aged scan per vendor (3 clean base scans)
        for site in sorted(ixi_man["site"].unique()):
            sdf = ixi_man[ixi_man["site"] == site].dropna(subset=["age"]).sort_values("age").reset_index(drop=True)
            r0 = sdf.iloc[len(sdf) // 2]
            src_path = Path(str(r0["nifti_path"]))
            scan_in = BIDSScan(
                subject=str(r0["subject"]),
                session=None,
                modality="T1w",
                datatype="anat",
                nifti_path=src_path,
            )
            # Clean baseline s = 0.0
            img0 = nib.load(str(src_path))
            ras0 = nib.as_closest_canonical(img0)
            data0 = np.asarray(ras0.get_fdata(dtype=np.float32), dtype=np.float32)
            zooms0 = tuple(float(z) for z in ras0.header.get_zooms()[:3])
            iqms0 = extract_structural_iqms(data0, zooms0)
            for art in artifacts:
                row0: dict[str, Any] = {
                    "scan_id": str(r0["scan_id"]),
                    "site": str(site),
                    "artifact": art,
                    "severity": 0.0,
                }
                for k, v in iqms0.items():
                    row0[f"iqm_{k}"] = float(v)
                ramp_rows.append(row0)

            for art in artifacts:
                for sev in severities:
                    rec = ScanRecipe(
                        recipe_id=f"ramp_{r0['subject']}_{art}_{sev:.2f}",
                        scan=scan_in,
                        site=passthrough,
                        artifacts=[PlannedArtifact(art, sev)],
                        seed=derive_seed(20261207, f"ramp_{r0['subject']}_{art}_{sev:.2f}"),
                    )
                    ctx = execute_recipe(rec, noise_calibration="excess_variance", device="cpu").ctx
                    iqms = extract_structural_iqms(ctx.data, ctx.zooms)
                    row: dict[str, Any] = {
                        "scan_id": str(r0["scan_id"]),
                        "site": str(site),
                        "artifact": art,
                        "severity": float(sev),
                    }
                    for k, v in iqms.items():
                        row[f"iqm_{k}"] = float(v)
                    ramp_rows.append(row)
        ramp_df = pd.DataFrame(ramp_rows)
        ramp_df.to_csv(ramp_cache, sep="\t", index=False)

    # Fit site-relative calibrator on the 581 clean IXI scans, then score all injected ramps!
    cal_ixi = SiteRelativeQualityCalibrator(min_site_n=8).fit(ixi, all_43, site_col="site")
    ramp_df = ramp_df.copy()
    ramp_df["q_abs"] = m_abs.predict_q_abs(ramp_df)
    ramp_df["z_abs"] = m_abs.predict_z_abs(ramp_df)
    rel_ramp = cal_ixi.transform(ramp_df, site_col="site")
    assert isinstance(rel_ramp, pd.DataFrame)
    ramp_df["q_rel_pct"] = rel_ramp["q_rel_pct"].to_numpy()
    ramp_df["z_rel"] = rel_ramp["z_rel"].to_numpy()
    ramp_df["q_rel_mag"] = rel_ramp["q_rel_mag"].to_numpy()
    ramp_df["top3_culprits"] = rel_ramp["top3_culprits"].to_numpy()
    ramp_df.to_csv(OUT_DIR / "part_e_injected_ramps_scored.tsv", sep="\t", index=False)

    per_artifact: dict[str, Any] = {}
    for art in artifacts:
        adf = ramp_df[ramp_df["artifact"] == art]
        sevs = adf["severity"].to_numpy(dtype=float)
        by_sev = {}
        for s_val in [0.0, 0.30, 0.60, 0.90]:
            sub_s = adf[adf["severity"] == s_val]
            by_sev[f"s_{s_val:.2f}"] = {
                "q_abs_mean": round(float(sub_s["q_abs"].mean()), 2),
                "q_rel_pct_mean": round(float(sub_s["q_rel_pct"].mean()), 2),
                "z_rel_mean": round(float(sub_s["z_rel"].mean()), 3),
                "sample_culprits": str(sub_s["top3_culprits"].iloc[0]),
            }
        per_artifact[art] = {
            "spearman_q_abs_vs_severity": round(float(_safe_spearman(adf["q_abs"].to_numpy(), sevs) or 0.0), 4),
            "spearman_q_rel_pct_vs_severity": round(float(_safe_spearman(adf["q_rel_pct"].to_numpy(), sevs) or 0.0), 4),
            "spearman_z_rel_vs_severity": round(float(_safe_spearman(adf["z_rel"].to_numpy(), sevs) or 0.0), 4),
            "delta_q_abs_s0_to_s090": round(
                float(adf[adf["severity"] == 0.90]["q_abs"].mean() - adf[adf["severity"] == 0.0]["q_abs"].mean()), 2
            ),
            "delta_q_rel_pct_s0_to_s090": round(
                float(adf[adf["severity"] == 0.90]["q_rel_pct"].mean() - adf[adf["severity"] == 0.0]["q_rel_pct"].mean()), 2
            ),
            "by_severity": by_sev,
        }

    # Downstream FastSurfer Calibration (30 scans: Real MR-ART + ghibli Motion3D twins)
    fs_r = fs.rename(columns={c: f"iqm_{c[7:]}" for c in fs.columns if c.startswith("ghibli_")}).copy()
    fs_r["q_abs"] = m_abs.predict_q_abs(fs_r)
    base_fs = fs_r[fs_r["condition"] == "score_1"].set_index("subject")
    delta_rows: list[dict[str, float]] = []
    for _, row in fs_r[fs_r["condition"] != "score_1"].iterrows():
        sub = str(row["subject"])
        if sub not in base_fs.index:
            continue
        b = base_fs.loc[sub]
        dq = float(row["q_abs"] - b["q_abs"])
        d_thick_pct = 100.0 * float(row["mean_thickness_mm"] - b["mean_thickness_mm"]) / float(b["mean_thickness_mm"])
        d_euler = float(row["mean_euler"] - b["mean_euler"])
        delta_rows.append({"delta_q_abs": dq, "delta_thick_pct": d_thick_pct, "delta_euler": d_euler})
    ddf = pd.DataFrame(delta_rows)
    # OLS slopes: per 10-point drop in Q_abs
    slope_thick_per_10 = float(np.polyfit(-ddf["delta_q_abs"], ddf["delta_thick_pct"], 1)[0] * 10.0)
    slope_euler_per_10 = float(np.polyfit(-ddf["delta_q_abs"], ddf["delta_euler"], 1)[0] * 10.0)

    fs_calib = {
        "n_paired_motion_scans": int(len(ddf)),
        "rho_q_abs_vs_mean_euler_all30": round(float(_safe_spearman(fs_r["q_abs"].to_numpy(), fs_r["mean_euler"].to_numpy()) or 0.0), 4),
        "rho_delta_q_abs_vs_delta_thickness_pct": round(
            float(_safe_spearman(ddf["delta_q_abs"].to_numpy(), ddf["delta_thick_pct"].to_numpy()) or 0.0), 4
        ),
        "rho_delta_q_abs_vs_delta_euler": round(
            float(_safe_spearman(ddf["delta_q_abs"].to_numpy(), ddf["delta_euler"].to_numpy()) or 0.0), 4
        ),
        "cortical_thinning_pct_per_10pt_q_abs_drop": round(slope_thick_per_10, 3),
        "euler_drop_per_10pt_q_abs_drop": round(slope_euler_per_10, 2),
    }

    return {"per_artifact_ramps": per_artifact, "fastsurfer_physical_calibration": fs_calib}, ramp_df


def _plot_figure(
    pareto_df: pd.DataFrame,
    loso_res: dict[str, Any],
    stress_df: pd.DataFrame,
    stress_res: dict[str, Any],
    ramp_df: pd.DataFrame,
) -> Path:
    """Generate 4-panel publication figure featuring Option A (Q_abs vs chi2 Q_rel_pct) quadrants + full-circle ramps."""
    fig, axes = plt.subplots(2, 2, figsize=(15.2, 10.6), dpi=180)

    # Panel A: Quality-to-Site Pareto Frontier across all 43 T1w IQMs
    ax = axes[0, 0]
    for tier, col, mk, lbl in [
        ("Tier1_SelfNorm", "#2ca02c", "o", "Tier 1: Self-Normalized (n=17)"),
        ("Tier2_ScannerCoupled", "#e45756", "s", "Tier 2: Scanner-Coupled (n=26)"),
    ]:
        sub = pareto_df[pareto_df["tier"] == tier].dropna(subset=["mean_clean_site_eta2", "mean_quality_auc"])
        ax.scatter(sub["mean_clean_site_eta2"], sub["mean_quality_auc"], c=col, marker=mk, s=55, alpha=0.85, edgecolors="black", linewidths=0.4, label=lbl)
    for _, r in pareto_df.iterrows():
        if r["iqm"] in {"cat_ncr", "cjv", "cnr", "rpve_wm", "gibbs_ringing_index", "wm2max", "fber", "snrd_total", "fwhm_avg", "snr_wm"}:
            if pd.notna(r["mean_clean_site_eta2"]) and pd.notna(r["mean_quality_auc"]):
                ax.annotate(r["iqm"], (r["mean_clean_site_eta2"] + 0.012, r["mean_quality_auc"] + 0.005), fontsize=7.5)
    ax.axhline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Clean Multi-Site Scanner Leakage (Mean Site η², ↓ more invariant)")
    ax.set_ylabel("Mean Artifact Sensitivity (MR-ART & ABIDE AUC, ↑)")
    ax.set_title("A. Quality-to-Site Pareto Audit (43 T1w IQMs)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Harmonized IQMs vs Dual-Index on Whole-Site Failure vs Transient Artifacts
    ax = axes[0, 1]
    methods = [
        ("Q_abs_SiteInvariant", "Q_abs\n(0-shot)"),
        ("Q_rel_Chi2_Pct", "Q_rel\n(χ² pct)"),
        ("ComBat_IQMs", "ComBat\nIQMs"),
        ("CovBat_IQMs", "CovBat\nIQMs"),
        ("BW_OT_IQMs", "BW-OT\nIQMs"),
        ("WBLR_PCN_Zscores", "W-BLR\n(PCN)"),
    ]
    xb = np.arange(len(methods))
    w = 0.36
    t_aucs = [stress_res["d1_transient_artifact_vs_clean_auc"][k] for k, _ in methods]
    w_aucs = [stress_res["d1_whole_site_degraded_vs_clean_auc"][k] for k, _ in methods]
    ax.bar(xb - w / 2, t_aucs, width=w, label="Transient Subject Artifact AUC (↑)", color="#4c78a8")
    ax.bar(xb + w / 2, w_aucs, width=w, label="Whole-Site Hardware Failure AUC (↑)", color="#e45756")
    ax.axhline(0.5, color="black", ls="--", lw=0.9)
    ax.set_xticks(xb)
    ax.set_xticklabels([lbl for _, lbl in methods], fontsize=8.2)
    ax.set_ylim(0.35, 1.05)
    ax.set_ylabel("Detection ROC-AUC")
    ax.set_title("B. Why Harmonized IQMs Miss Whole-Site Failure (vs. Q_abs)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Option A Default 4-Quadrant Scatter (Q_abs [0-100] vs Exact Chi2 Q_rel_pct [0-100], Top-Right = Pass!)
    ax = axes[1, 0]
    styles = [
        ("clean", "#4c78a8", "o", 22, 0.35, "Clean 3-Vendor IXI (n=581)"),
        ("transient_artifact", "#f58518", "^", 65, 0.92, "Transient Subject Motion (n=18)"),
        ("whole_site_degradation", "#e45756", "s", 45, 0.85, "Whole-Site Degraded Scanner (n=60)"),
    ]
    for reg, col, mk, sz, alp, lbl in styles:
        sub = stress_df[stress_df["true_regime"] == reg]
        ax.scatter(sub["q_abs"], sub["q_rel_pct"], c=col, marker=mk, s=sz, alpha=alp, edgecolors="black" if reg != "clean" else "none", linewidths=0.4, label=lbl)
    xt = stress_res["option_a_thresholds"]["q_abs_thresh"]
    yt = stress_res["option_a_thresholds"]["q_rel_pct_thresh"]
    ax.axvline(xt, color="black", ls="--", lw=1.0)
    ax.axhline(yt, color="black", ls="--", lw=1.0)
    ax.text(85, 88, "PASS CLEAN", fontsize=8, fontweight="bold", color="#2ca02c", ha="center")
    ax.text(12, 88, "WHOLE-SITE\nDEGRADATION", fontsize=7.5, fontweight="bold", color="#d62728", ha="center")
    ax.text(12, 3, "TRANSIENT\nARTIFACT", fontsize=7.5, fontweight="bold", color="#d95f02", ha="center")
    ax.set_xlim(0, 102)
    ax.set_ylim(-3, 103)
    ax.set_xlabel("Absolute Usability Q_abs (0–100, ↑ cleaner)")
    ax.set_ylabel("Site-Relative χ² Survival Percentile Q_rel_pct (0–100, ↑ typical)")
    ax.set_title("C. Option A 4-Quadrant Triage (Top-Right = Clean Pass)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.6, loc="center right")
    ax.grid(alpha=0.25)

    # Panel D: Full-Circle Injected Artifact Trajectories (Mean across 3 IXI Vendors in Option A Plane!)
    ax = axes[1, 1]
    art_styles = [
        ("motion_3d", "#e45756", "o-", "Motion3D"),
        ("rician_noise", "#4c78a8", "s-", "RicianNoise"),
        ("bias_field", "#54a24b", "^-", "BiasField"),
        ("ghosting_3d", "#f58518", "D-", "Ghosting3D"),
        ("gibbs_ringing", "#9467bd", "v-", "GibbsRinging"),
    ]
    for art, col, fmt, lbl in art_styles:
        adf = ramp_df[ramp_df["artifact"] == art].groupby("severity")[["q_abs", "q_rel_pct"]].mean().reset_index()
        ax.plot(adf["q_abs"], adf["q_rel_pct"], fmt, color=col, lw=2.2, ms=7.0, label=lbl)
        # Label s=0.90 endpoint
        end = adf.iloc[-1]
        ax.annotate(f"{lbl}\n(s=0.9)", (end["q_abs"] + 1.0, end["q_rel_pct"] + 2.0), fontsize=7.2, color=col)
    ax.axvline(xt, color="black", ls="--", lw=0.9)
    ax.axhline(yt, color="black", ls="--", lw=0.9)
    ax.set_xlim(0, 85)
    ax.set_ylim(-5, 105)
    ax.set_xlabel("Absolute Usability Q_abs (0–100, ↑ cleaner)")
    ax.set_ylabel("Site-Relative χ² Survival Percentile Q_rel_pct (0–100, ↑ typical)")
    ax.set_title("D. Full-Circle Injected Artifact Trajectories (s = 0.0 → 0.9)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig1_scanner_invariant_quality_index.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)
    return fig_path


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    abide = pd.read_csv(ABIDE_PATH, sep="\t")
    ixi = pd.read_csv(IXI_PATH, sep="\t")
    oasis = pd.read_csv(OASIS_PATH, sep="\t")
    mrart = pd.read_csv(MRART_PATH, sep="\t")
    fs = pd.read_csv(FASTSURFER_PATH, sep="\t")
    onh_t1 = pd.read_csv(ONH_T1_PATH, sep="\t")
    onh_bold = pd.read_csv(ONH_BOLD_PATH, sep="\t")
    onh_dwi = pd.read_csv(ONH_DWI_PATH, sep="\t")
    lesions = pd.read_csv(LESION_PATH, sep="\t")

    pareto_df, part_a = _part_a_pareto_audit(abide, ixi, mrart, fs, onh_t1, onh_bold, onh_dwi)
    part_b = _part_b_abide_loso(abide)
    part_c, m_abs_preset = _part_c_zeroshot_external(abide, ixi, mrart, fs, oasis, lesions)
    part_d, stress_df = _part_d_whole_site_and_harmonized_stress(abide, ixi, mrart, m_abs_preset)
    part_e, ramp_df = _part_e_full_circle_injected_and_fastsurfer(ixi, fs, m_abs_preset)

    fig_path = _plot_figure(pareto_df, part_b, stress_df, part_d, ramp_df)

    summary = {
        "benchmark": "priority2_scanner_invariant_quality_index",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "t1w_abide17_q_abs_preset": m_abs_preset.to_preset_dict(),
        "part_a_pareto_audit": part_a,
        "part_b_abide17_loso": part_b,
        "part_c_zeroshot_external": part_c,
        "part_d_whole_site_and_harmonized_stress": part_d,
        "part_e_full_circle_injected_and_fastsurfer": part_e,
        "figure": str(fig_path),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(summary, indent=2))
    print(f"Saved {REF_JSON} and {fig_path} in {summary['elapsed_s']}s", flush=True)
    print(
        json.dumps(
            {
                "part_b_loso_key": {
                    k: part_b[k]
                    for k in [
                        "All43_Raw_lam0",
                        "Tier1_SiteInv_lam5",
                        "ComBat_Tier1_Oracle",
                        "CovBat_Tier1_Oracle",
                        "BW_OT_Tier1_Oracle",
                        "WBLR_PCN_Tier1_Oracle",
                        "WithinSite_Qrel_Pct_Oracle",
                        "DualIndex_Qabs_plus_Qrel",
                    ]
                },
                "part_d_transient_auc": part_d["d1_transient_artifact_vs_clean_auc"],
                "part_d_whole_site_auc": part_d["d1_whole_site_degraded_vs_clean_auc"],
                "part_e_fastsurfer": part_e["fastsurfer_physical_calibration"],
                "part_e_ramps": {
                    k: {
                        "rho_q_abs": v["spearman_q_abs_vs_severity"],
                        "rho_q_rel_pct": v["spearman_q_rel_pct_vs_severity"],
                        "d_q_abs": v["delta_q_abs_s0_to_s090"],
                        "culprits_s090": v["by_severity"]["s_0.90"]["sample_culprits"],
                    }
                    for k, v in part_e["per_artifact_ramps"].items()
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
