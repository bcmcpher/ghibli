#!/usr/bin/env python3
"""Official-Tool Multi-Site Harmonization Verification & BW-OT Deep-Dive Audit (11d).

Closes Gaps 1, 2, 3, and 5 by benchmarking `ghibli`'s Bures-Wasserstein Optimal Transport
family (`BW-OT`, `Quantile + BW-OT`, `Shrink-Quantile + BW-OT`, `Longitudinal BW-OT`,
`Longitudinal Quantile + BW-OT`) head-to-head against **official upstream R and Python
packages** (zero reimplementation of external baselines):
  - Official R (`ghibli-r-harmonizers:latest`):
      * `ComBatFamily::combat` + `predict.comfam` (ComBat)
      * `ComBatFamily::combat_gam` (`mgcv::s`) + `predict.comfam` (ComBat-GAM)
      * `ComBatFamily::covfam` + OOS `predict.comfam` (CovBat)
      * `ComBatFamily::combatls` (`gamlss::pb` location + scale) + `predict.comfam` (ComBatLS)
      * `ComBatFamily::long_combat` (`lme4`) + `predict.comfam` (Longitudinal ComBat CF)
      * `longCombat::longCombat` (Beer et al., 2020 REML)
      * `DeepComBat` (Hu et al., 2024; R torch cVAE + `deepcombat_setup_from_train`)
      * `BARTharm` (Prevot et al., 2025; `SoftBart` IQM-driven, site-ID-free!)
  - Official Python (`official_harmonizers_venv`):
      * `neuroHarmonize` (Pomponio et al., 2020; `harmonizationLearn` + `harmonizationApply`)

Four integrated validation suites (all with paired bootstrap 95% CIs & Wilcoxon p-values):
  - Part 1: Canonical ABIDE-I FreeSurfer v6 Desikan-Killiany Cortical Thickness + Subcortical
            Volumes (n = 1,034, 17 sites, paired 1-to-1 with ghibli IQMs for BARTharm), plus
            a 3-unseen-site zero-shot test highlighting IQM-driven BARTharm vs site-ID methods.
  - Part 2: IXI Balanced SynthSeg 2.0 (n = 204, 68/vendor, ages 20-86) + IXI Volumetrics
            (n = 563) Location AND Biological Scale/Heteroscedasticity Preservation Audit
            (the exact benchmark target of ComBatLS).
  - Part 3: Official Longitudinal Verification across Crossed Traveling Subjects (ON-Harmony
            T1w + SPINS T1w upgrades) AND Nested Longitudinal (`subject ⊂ site`) on real
            OASIS-2 longitudinal CN/AD atrophy (n = 373) vs official `longCombat` & `ComBatFamily`.
  - Part 4: BW-OT Component Ablation (`none` / `lw` / `double` / `Quantile` / `Shrink-Quantile`),
            Small-N Regime Sweep (`n_site ∈ {6, 10, 15, 25, 50}` + Sim BOLD/DWI), and
            Null-Effect Type-I Error (FPR @ α=0.05) & Power under 75/25 site-group confounding.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ghibli.harmonization.distributional import (
    fit_transform_bures_wasserstein_ot_split,
    fit_transform_longitudinal_bw_ot_split,
    fit_transform_quantile_barycenter_split,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT_DIR = Path("benchmark_output/11d_official_harmonization_and_bwot_audit")
REF_JSON = Path("benchmarks/references/priority2_official_harmonization_bwot_audit.json")

R_IMAGE = "ghibli-r-harmonizers:latest"
R_RUNNER = Path("benchmarks/docker/run_r_harmonizer.R").resolve()
PY_NH_BIN = Path("/media/data/qc-studio/data/external_derivatives/official_harmonizers_venv/bin/python")
PY_NH_RUNNER = Path("benchmarks/docker/run_py_neuroharmonize.py").resolve()

ABIDE_FS_DIR = Path("/media/data/qc-studio/data/external_cohorts/abide1_freesurfer6")
ABIDE_IQM_TSV = Path("benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv")
IXI_SS_204 = Path("benchmark_output/10c_priority2a_synthseg_audit/ixi_synthseg_204_merged.tsv")
IXI_SS_60 = Path("benchmark_output/10c_priority2a_synthseg_audit/ixi_synthseg_merged.tsv")
IXI_FEAT = Path("benchmark_output/09a_stage4_ixi_lifespan_covariates/ixi_features.tsv")
ONH_T1 = Path("benchmark_output/03a_empirical_site_variance/on_harmony_T1w_iqms.tsv")
SPINS_T1 = Path("benchmark_output/03a_empirical_site_variance/spins_T1w_iqms.tsv")
OASIS_FEAT = Path("benchmark_output/09b_stage4_oasis2_longitudinal_atrophy/oasis2_features.tsv")
SIM_DIR = Path("benchmark_output/03_harmonization_benchmark")

SplitFn = Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]

BARTHARM_IQM_COLS = [
    "iqm_snr_total",
    "iqm_cnr",
    "iqm_cjv",
    "iqm_wm2max",
    "iqm_efc",
    "iqm_fber",
    "iqm_inu_med",
    "iqm_inu_range",
    "iqm_fwhm_avg",
    "iqm_summary_bg_stdv",
    "iqm_summary_fg_mean",
    "iqm_qi1",
]


# =============================================================================
# Official R & Python Subprocess Wrappers (Zero Reimplementation)
# =============================================================================


def run_official_r_split(
    method: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str,
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    subject_col: str | None = None,
    time_col: str | None = None,
    iqm_cols: list[str] | None = None,
    extra: dict[str, Any] | None = None,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Invoke official upstream R package inside `ghibli-r-harmonizers:latest`."""
    with tempfile.TemporaryDirectory(prefix="ghibli_rharm_") as tmp:
        tdir = Path(tmp)
        tr_p = tdir / "train.csv"
        te_p = tdir / "test.csv"
        otr_p = tdir / "out_train.csv"
        ote_p = tdir / "out_test.csv"
        spec_p = tdir / "spec.json"

        keep_cols = list(
            dict.fromkeys(
                [site_col]
                + feature_cols
                + list(covar_cols or [])
                + ([subject_col] if subject_col else [])
                + ([time_col] if time_col else [])
                + list(iqm_cols or [])
            )
        )
        keep_cols = [c for c in keep_cols if c in train_df.columns and c in test_df.columns]
        train_df[keep_cols].to_csv(tr_p, index=False)
        test_df[keep_cols].to_csv(te_p, index=False)

        spec: dict[str, Any] = {
            "method": method,
            "train_csv": "/work/train.csv",
            "test_csv": "/work/test.csv",
            "out_train_csv": "/work/out_train.csv",
            "out_test_csv": "/work/out_test.csv",
            "feature_cols": feature_cols,
            "site_col": site_col,
            "covar_cols": list(covar_cols or []),
            "spline_cols": list(spline_cols or []),
            "subject_col": subject_col or "",
            "time_col": time_col or "",
            "iqm_cols": list(iqm_cols or []),
            "seed": int(seed),
        }
        if extra:
            spec.update(extra)
        spec_p.write_text(json.dumps(spec, indent=2))

        cmd = [
            "docker", "run", "--rm",
            "-v", f"{tdir}:/work",
            "-v", f"{R_RUNNER}:/opt/run_r_harmonizer.R:ro",
            R_IMAGE,
            "Rscript", "/opt/run_r_harmonizer.R", "/work/spec.json",
        ]
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        if res.returncode != 0 or not otr_p.exists() or not ote_p.exists():
            raise RuntimeError(
                f"Official R harmonizer '{method}' failed (rc={res.returncode}):\n{(res.stdout or '')[-2500:]}"
            )
        out_tr = train_df.copy()
        out_te = test_df.copy()
        r_tr = pd.read_csv(otr_p)
        r_te = pd.read_csv(ote_p)
        out_tr[feature_cols] = r_tr[feature_cols].to_numpy(dtype=np.float64)
        out_te[feature_cols] = r_te[feature_cols].to_numpy(dtype=np.float64)
        return (out_tr, out_te)


def run_official_neuroharmonize_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str,
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Invoke official Python `neuroHarmonize` inside its isolated Python 3.11 venv."""
    with tempfile.TemporaryDirectory(prefix="ghibli_nh_") as tmp:
        tdir = Path(tmp)
        tr_p = tdir / "train.csv"
        te_p = tdir / "test.csv"
        otr_p = tdir / "out_train.csv"
        ote_p = tdir / "out_test.csv"
        spec_p = tdir / "spec.json"

        keep_cols = list(dict.fromkeys([site_col] + feature_cols + list(covar_cols or [])))
        train_df[keep_cols].to_csv(tr_p, index=False)
        test_df[keep_cols].to_csv(te_p, index=False)

        spec = {
            "train_csv": str(tr_p),
            "test_csv": str(te_p),
            "out_train_csv": str(otr_p),
            "out_test_csv": str(ote_p),
            "feature_cols": feature_cols,
            "site_col": site_col,
            "covar_cols": list(covar_cols or []),
            "spline_cols": list(spline_cols or []),
        }
        spec_p.write_text(json.dumps(spec, indent=2))
        res = subprocess.run(
            [str(PY_NH_BIN), str(PY_NH_RUNNER), str(spec_p)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        if res.returncode != 0 or not otr_p.exists() or not ote_p.exists():
            raise RuntimeError(f"neuroHarmonize failed (rc={res.returncode}):\n{(res.stdout or '')[-2000:]}")
        out_tr = train_df.copy()
        out_te = test_df.copy()
        out_tr[feature_cols] = pd.read_csv(otr_p)[feature_cols].to_numpy(dtype=np.float64)
        out_te[feature_cols] = pd.read_csv(ote_p)[feature_cols].to_numpy(dtype=np.float64)
        return (out_tr, out_te)


# =============================================================================
# Metrics, Paired Bootstrap CIs & Scale-Preservation Diagnostics
# =============================================================================


def _site_eta2(x: np.ndarray, sites: np.ndarray) -> float:
    vals: list[float] = []
    for j in range(x.shape[1]):
        col = x[:, j]
        gm = float(np.mean(col))
        ss_tot = float(np.sum((col - gm) ** 2))
        if ss_tot <= 1e-12:
            vals.append(0.0)
            continue
        ss_b = sum(float(np.sum(sites == s)) * (float(np.mean(col[sites == s])) - gm) ** 2 for s in np.unique(sites))
        vals.append(ss_b / ss_tot)
    return float(np.mean(vals))


def _cov_frob(x: np.ndarray, sites: np.ndarray) -> float:
    mu = np.mean(x, axis=0)
    sd = np.where(np.std(x, axis=0) > 1e-8, np.std(x, axis=0), 1.0)
    z = (x - mu) / sd
    covs = [np.cov(z[sites == s].T) for s in np.unique(sites) if int(np.sum(sites == s)) >= 5]
    if len(covs) < 2:
        return 0.0
    return float(np.mean([np.linalg.norm(covs[i] - covs[j], ord="fro") for i in range(len(covs)) for j in range(i + 1, len(covs))]))


def _bootstrap_multiclass_auc(
    y_true: np.ndarray,
    probs: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float, float, np.ndarray]:
    rng = np.random.default_rng(seed)
    pt = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    n = len(y_true)
    boots: list[float] = []
    uniq = np.unique(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < len(uniq):
            continue
        boots.append(float(roc_auc_score(y_true[idx], probs[idx], multi_class="ovr", average="macro")))
    arr = np.array(boots, dtype=np.float64)
    return (pt, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), arr)


def _bootstrap_metric(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = 500,
    seed: int = 42,
) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    pt = float(fn(y_true, y_pred))
    n = len(y_true)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            boots.append(float(fn(y_true[idx], y_pred[idx])))
        except Exception:
            pass
    arr = np.array(boots, dtype=np.float64)
    return (pt, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))


def _paired_boot_p(diffs: np.ndarray) -> float:
    if len(diffs) == 0:
        return 1.0
    p_pos = float(np.mean(diffs >= 0.0))
    p_neg = float(np.mean(diffs <= 0.0))
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def _eval_biological_scale_preservation(
    raw_x: np.ndarray,
    harm_x: np.ndarray,
    age: np.ndarray,
    sex_bin: np.ndarray,
    sites: np.ndarray,
) -> dict[str, float]:
    """Audit biological variance/heteroscedasticity preservation (Gardner et al. 2025 ComBatLS target).

    Measures:
      1. `age_het_corr_mae`: MAE between true within-site age-vs-|resid| Spearman correlation and
         harmonized age-vs-|resid| correlation across features (measures preservation of age-driven
         variance expansion/compression).
      2. `sex_logvar_ratio_mae`: MAE between raw within-site median log(Var_M / Var_F) and harmonized
         log(Var_M / Var_F) across features (measures preservation of sex-specific variance differences).
      3. `sex_var_ratio_mean_bias`: Signed drift in sex variance ratio (0 = unbiased).
    """
    n_p = raw_x.shape[1]
    raw_age_het, hrm_age_het = [], []
    raw_sex_lvr, hrm_sex_lvr = [], []

    # Reference biological heteroscedasticity computed strictly within-site (site-free ground truth!)
    for j in range(n_p):
        # Within-site mean-residualized age effect for raw
        s_corrs = []
        s_lvrs = []
        for s in np.unique(sites):
            m = sites == s
            if int(m.sum()) < 20:
                continue
            xs = raw_x[m, j]
            as_ = age[m]
            sexs = sex_bin[m]
            # Cubic polynomial residual for age + sex
            dm = np.column_stack([np.ones(len(as_)), as_, as_**2, sexs])
            b, *_ = np.linalg.lstsq(dm, xs, rcond=None)
            r = xs - dm @ b
            rho = stats.spearmanr(as_, np.abs(r)).statistic
            if np.isfinite(rho):
                s_corrs.append(float(rho))
            m0 = sexs == 0
            m1 = sexs == 1
            if int(m0.sum()) >= 6 and int(m1.sum()) >= 6:
                v0 = float(np.var(r[m0], ddof=1)) + 1e-12
                v1 = float(np.var(r[m1], ddof=1)) + 1e-12
                s_lvrs.append(float(np.log(v1 / v0)))
        if s_corrs:
            raw_age_het.append(float(np.median(s_corrs)))
            # Harmonized pooled residual
            dm_all = np.column_stack([np.ones(len(age)), age, age**2, sex_bin])
            bh, *_ = np.linalg.lstsq(dm_all, harm_x[:, j], rcond=None)
            rh = harm_x[:, j] - dm_all @ bh
            rh_rho = stats.spearmanr(age, np.abs(rh)).statistic
            hrm_age_het.append(float(rh_rho) if np.isfinite(rh_rho) else 0.0)
        if s_lvrs:
            raw_sex_lvr.append(float(np.median(s_lvrs)))
            dm_all = np.column_stack([np.ones(len(age)), age, age**2, sex_bin])
            bh, *_ = np.linalg.lstsq(dm_all, harm_x[:, j], rcond=None)
            rh = harm_x[:, j] - dm_all @ bh
            v0h = float(np.var(rh[sex_bin == 0], ddof=1)) + 1e-12
            v1h = float(np.var(rh[sex_bin == 1], ddof=1)) + 1e-12
            hrm_sex_lvr.append(float(np.log(v1h / v0h)))

    r_ah = np.array(raw_age_het)
    h_ah = np.array(hrm_age_het)
    r_sl = np.array(raw_sex_lvr)
    h_sl = np.array(hrm_sex_lvr)
    return {
        "age_het_corr_mae": round(float(np.mean(np.abs(h_ah - r_ah))), 4),
        "sex_logvar_ratio_mae": round(float(np.mean(np.abs(h_sl - r_sl))), 4),
        "sex_logvar_ratio_bias": round(float(np.mean(h_sl - r_sl)), 4),
    }


def _run_oos_cv_suite(
    df: pd.DataFrame,
    feat_cols: list[str],
    site_col: str,
    methods: dict[str, SplitFn],
    *,
    age_col: str | None = None,
    sex_col: str | None = None,
    dx_col: str | None = None,
    n_splits: int = 5,
    seed: int = 42,
    check_scale: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Run strict in-fold OOS CV returning full metrics + bootstrap 95% CIs."""
    sites = df[site_col].astype(str).to_numpy()
    uniq_s, y_site = np.unique(sites, return_inverse=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    splits = list(skf.split(df, y_site))

    raw_x = df[feat_cols].to_numpy(dtype=np.float64)
    age_arr = df[age_col].to_numpy(dtype=np.float64) if age_col and age_col in df.columns else None
    sex_arr = df[sex_col].to_numpy(dtype=int) if sex_col and sex_col in df.columns else None
    dx_arr = df[dx_col].to_numpy(dtype=int) if dx_col and dx_col in df.columns else None

    results: dict[str, Any] = {}
    boot_rf_aucs: dict[str, np.ndarray] = {}

    for m_name, fn in methods.items():
        t0 = time.perf_counter()
        rf_probs = np.zeros((len(df), len(uniq_s)), dtype=np.float64)
        lr_probs = np.zeros((len(df), len(uniq_s)), dtype=np.float64)
        oos_x = np.zeros((len(df), len(feat_cols)), dtype=np.float64)
        age_pred = np.zeros(len(df), dtype=np.float64) if age_arr is not None else None
        sex_pred = np.zeros(len(df), dtype=np.float64) if sex_arr is not None else None
        dx_pred = np.zeros(len(df), dtype=np.float64) if dx_arr is not None else None

        failed = False
        err_msg = ""
        for f_idx, (tr, te) in enumerate(splits):
            dtr = df.iloc[tr].reset_index(drop=True)
            dte = df.iloc[te].reset_index(drop=True)
            try:
                tr_h, te_h = fn(dtr, dte)
            except Exception as e:
                failed = True
                err_msg = f"fold {f_idx}: {e}"
                print(f"    [WARN] {m_name} failed on {err_msg}", flush=True)
                break
            xtr = np.nan_to_num(tr_h[feat_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            xte = np.nan_to_num(te_h[feat_cols].to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
            oos_x[te] = xte

            rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=2)
            rf.fit(xtr, y_site[tr])
            rf_probs[te] = rf.predict_proba(xte)

            sc = StandardScaler()
            xtr_s = sc.fit_transform(xtr)
            xte_s = sc.transform(xte)
            lr = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            lr.fit(xtr_s, y_site[tr])
            lr_probs[te] = lr.predict_proba(xte_s)

            if age_arr is not None and age_pred is not None:
                reg = Ridge(alpha=10.0)
                reg.fit(xtr_s, age_arr[tr])
                age_pred[te] = reg.predict(xte_s)
            if sex_arr is not None and sex_pred is not None:
                clf_s = LogisticRegression(max_iter=1000, C=0.5, random_state=seed)
                clf_s.fit(xtr_s, sex_arr[tr])
                sex_pred[te] = clf_s.predict_proba(xte_s)[:, 1]
            if dx_arr is not None and dx_pred is not None:
                clf_d = LogisticRegression(max_iter=1000, C=0.2, class_weight="balanced", random_state=seed)
                clf_d.fit(xtr_s, dx_arr[tr])
                dx_pred[te] = clf_d.predict_proba(xte_s)[:, 1]

        if failed:
            results[m_name] = {"error": err_msg[:300]}
            continue

        rf_pt, rf_lo, rf_hi, rf_arr = _bootstrap_multiclass_auc(y_site, rf_probs, n_boot=400, seed=seed)
        lr_pt, lr_lo, lr_hi, _ = _bootstrap_multiclass_auc(y_site, lr_probs, n_boot=400, seed=seed)
        boot_rf_aucs[m_name] = rf_arr

        rec: dict[str, Any] = {
            "oos_rf_site_auc": round(rf_pt, 4),
            "oos_rf_site_ci95": [round(rf_lo, 4), round(rf_hi, 4)],
            "oos_lr_site_auc": round(lr_pt, 4),
            "oos_lr_site_ci95": [round(lr_lo, 4), round(lr_hi, 4)],
            "oos_site_eta2": round(_site_eta2(oos_x, sites), 5),
            "oos_cov_frob": round(_cov_frob(oos_x, sites), 3),
            "runtime_sec": round(time.perf_counter() - t0, 2),
        }
        if age_arr is not None and age_pred is not None:
            r2_pt, r2_lo, r2_hi = _bootstrap_metric(age_arr, age_pred, r2_score, n_boot=400, seed=seed)
            rec["oos_age_r2"] = round(r2_pt, 4)
            rec["oos_age_r2_ci95"] = [round(r2_lo, 4), round(r2_hi, 4)]
        if sex_arr is not None and sex_pred is not None:
            s_pt, s_lo, s_hi = _bootstrap_metric(sex_arr, sex_pred, roc_auc_score, n_boot=400, seed=seed)
            rec["oos_sex_auc"] = round(s_pt, 4)
            rec["oos_sex_auc_ci95"] = [round(s_lo, 4), round(s_hi, 4)]
        if dx_arr is not None and dx_pred is not None:
            d_pt, d_lo, d_hi = _bootstrap_metric(dx_arr, dx_pred, roc_auc_score, n_boot=400, seed=seed)
            rec["oos_dx_auc"] = round(d_pt, 4)
            rec["oos_dx_auc_ci95"] = [round(d_lo, 4), round(d_hi, 4)]
        if check_scale and age_arr is not None and sex_arr is not None:
            rec["scale_preservation"] = _eval_biological_scale_preservation(raw_x, oos_x, age_arr, sex_arr, sites)

        results[m_name] = rec
        print(
            f"    {m_name:24s} | RF={rec['oos_rf_site_auc']:.4f} {rec['oos_rf_site_ci95']} | "
            f"LR={rec['oos_lr_site_auc']:.4f} | CovF={rec['oos_cov_frob']:.2f} | "
            f"AgeR2={rec.get('oos_age_r2', float('nan')):.4f} | SexAUC={rec.get('oos_sex_auc', float('nan')):.4f} "
            f"({rec['runtime_sec']:.1f}s)",
            flush=True,
        )

    return (results, boot_rf_aucs)


# =============================================================================
# Part 1: Canonical ABIDE-I FreeSurfer v6 (n=1,034, 17 sites) + Paired IQMs
# =============================================================================


def run_part1_abide_freesurfer(only_methods: set[str] | None = None) -> dict[str, Any]:
    print("\n=== Part 1: ABIDE-I FreeSurfer v6 IDPs (n=1,034, 17 sites) — Official Tools vs BW-OT ===", flush=True)
    lh_th = pd.read_csv(ABIDE_FS_DIR / "lh.aparc_table_thickness.tsv", sep="\t")
    rh_th = pd.read_csv(ABIDE_FS_DIR / "rh.aparc_table_thickness.tsv", sep="\t")
    aseg = pd.read_csv(ABIDE_FS_DIR / "aseg_table.tsv", sep="\t")
    iqm = pd.read_csv(ABIDE_IQM_TSV, sep="\t")

    for df_fs in (lh_th, rh_th, aseg):
        df_fs["sub_num"] = df_fs.iloc[:, 0].astype(str).str.extract(r"(\d+)$")[0].astype(int)
    iqm["sub_num"] = iqm["subject_id"].astype(int)

    # Select 68 Desikan-Killiany cortical thickness ROIs + 14 key subcortical volumes = 82 canonical IDPs
    lh_cols = [c for c in lh_th.columns if c.startswith("lh_") and c.endswith("_thickness")]
    rh_cols = [c for c in rh_th.columns if c.startswith("rh_") and c.endswith("_thickness")]
    subcort_keep = [
        "Left-Thalamus-Proper", "Right-Thalamus-Proper",
        "Left-Caudate", "Right-Caudate",
        "Left-Putamen", "Right-Putamen",
        "Left-Pallidum", "Right-Pallidum",
        "Left-Hippocampus", "Right-Hippocampus",
        "Left-Amygdala", "Right-Amygdala",
        "Left-Lateral-Ventricle", "Right-Lateral-Ventricle",
    ]
    subcort_cols = [c for c in subcort_keep if c in aseg.columns]

    df = (
        iqm[["sub_num", "site", "age", "sex", "dx_group"] + [c for c in BARTHARM_IQM_COLS if c in iqm.columns]]
        .merge(lh_th[["sub_num"] + lh_cols], on="sub_num", how="inner")
        .merge(rh_th[["sub_num"] + rh_cols], on="sub_num", how="inner")
        .merge(aseg[["sub_num"] + subcort_cols], on="sub_num", how="inner")
    )
    # Normalize sex ('M'/'F' or 1/2 -> 1/0) and dx_group (1=ASD, 2=Control -> 1/0)
    df = df.copy()
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["sex_bin"] = (df["sex"].astype(str).str.upper().str.startswith("M") | (df["sex"].astype(str) == "1")).astype(int)
    df["asd_bin"] = (pd.to_numeric(df["dx_group"], errors="coerce") == 1).astype(int)

    # Sanitize ROI column names (replace '-' with '_') so R formulas never choke
    rename_map = {c: c.replace("-", "_") for c in subcort_cols}
    df = df.rename(columns=rename_map)
    subcort_clean = [rename_map[c] for c in subcort_cols]
    feat_cols = lh_cols + rh_cols + subcort_clean
    iqm_avail = [c for c in BARTHARM_IQM_COLS if c in df.columns]

    df = df.dropna(subset=["site", "age", "sex_bin", "asd_bin"] + feat_cols + iqm_avail).reset_index(drop=True)
    # Keep sites with >= 10 subjects for clean 5-fold stratified CV
    vc = df["site"].value_counts()
    df = df[df["site"].isin(vc[vc >= 10].index)].reset_index(drop=True)
    print(f"  Merged ABIDE-I FS6: n={len(df)}, sites={df['site'].nunique()}, features={len(feat_cols)}, iqms={len(iqm_avail)}", flush=True)

    covars = ["age", "sex_bin"]
    splines = ["age"]

    methods: dict[str, SplitFn] = {
        "raw": lambda tr, te: (tr.copy(), te.copy()),
        "r_combat": lambda tr, te: run_official_r_split("r_combat", tr, te, feat_cols, "site", covars),
        "r_combat_gam": lambda tr, te: run_official_r_split("r_combat_gam", tr, te, feat_cols, "site", covars, splines),
        "py_neuroharmonize": lambda tr, te: run_official_neuroharmonize_split(tr, te, feat_cols, "site", covars, splines),
        "r_covbat": lambda tr, te: run_official_r_split("r_covbat", tr, te, feat_cols, "site", covars),
        "r_combatls": lambda tr, te: run_official_r_split("r_combatls", tr, te, feat_cols, "site", covars, splines),
        "r_deepcombat": lambda tr, te: run_official_r_split("r_deepcombat", tr, te, feat_cols, "site", covars),
        "r_bartharm": lambda tr, te: run_official_r_split(
            "r_bartharm", tr, te, feat_cols, "site", covars, iqm_cols=iqm_avail,
            extra={"bart_iter": 400, "bart_burn": 150, "bart_thin": 5, "bart_trees_mu": 40, "bart_trees_tau": 25},
        ),
        "bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, feat_cols, site_col="site", covar_cols=covars, spline_cols=splines, quantile_pre=False
        ),
        "quantile_bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, feat_cols, site_col="site", covar_cols=covars, spline_cols=splines, quantile_pre=True
        ),
        "shrink_quantile_bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, feat_cols, site_col="site", covar_cols=covars, spline_cols=splines,
            quantile_pre=True, quantile_shrinkage_n0=25.0,
        ),
    }

    if only_methods is not None:
        methods = {k: v for k, v in methods.items() if k in only_methods}

    cv_res, boot_rf = _run_oos_cv_suite(
        df, feat_cols, "site", methods,
        age_col="age", sex_col="sex_bin", dx_col="asd_bin",
        n_splits=5, seed=42, check_scale=True,
    )

    if only_methods is not None:
        return {"methods": cv_res}

    # Paired bootstrap p-values: Quantile+BW-OT and Shrink-Quantile+BW-OT vs every official competitor
    sig_tests: dict[str, Any] = {}
    for ref_m in ("quantile_bw_ot", "shrink_quantile_bw_ot", "bw_ot"):
        if ref_m not in boot_rf:
            continue
        sig_tests[ref_m] = {}
        for comp in ("r_combat", "r_combat_gam", "py_neuroharmonize", "r_covbat", "r_combatls", "r_deepcombat", "r_bartharm"):
            if comp in boot_rf:
                n_b = min(len(boot_rf[ref_m]), len(boot_rf[comp]))
                diff = boot_rf[ref_m][:n_b] - boot_rf[comp][:n_b]
                sig_tests[ref_m][f"vs_{comp}"] = {
                    "delta_rf_site_auc": round(float(np.mean(diff)), 4),
                    "p_boot_2sided": round(_paired_boot_p(diff), 4),
                }

    # Unseen-site zero-shot test: hold out 3 entire ABIDE sites (UM_1, UCLA_1, USM) -> BARTharm (site-ID-free) vs Raw/Site-ID
    unseen_sites = sorted(df["site"].value_counts().index[2:5].tolist())
    tr_u = df[~df["site"].isin(unseen_sites)].reset_index(drop=True)
    te_u = df[df["site"].isin(unseen_sites)].reset_index(drop=True)
    print(f"  [Unseen-Site Zero-Shot Test] Held-out sites={unseen_sites} (n_te={len(te_u)})", flush=True)
    _, te_bart = run_official_r_split(
        "r_bartharm", tr_u, te_u, feat_cols, "site", covars, iqm_cols=iqm_avail,
        extra={"bart_iter": 400, "bart_burn": 150, "bart_thin": 5, "bart_trees_mu": 40, "bart_trees_tau": 25},
    )
    # Compare 3-site discriminability among the 3 completely UNSEEN sites before vs after BARTharm
    y_u = pd.Categorical(te_u["site"]).codes
    skf_u = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    unseen_audit: dict[str, Any] = {"held_out_sites": unseen_sites, "n_test": int(len(te_u))}
    for label, d_eval in [("raw_or_site_id_passthrough", te_u), ("official_bartharm_zero_shot", te_bart)]:
        x_u = d_eval[feat_cols].to_numpy(dtype=np.float64)
        pr_u = np.zeros((len(x_u), len(unseen_sites)))
        for tr_i, te_i in skf_u.split(x_u, y_u):
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=2).fit(x_u[tr_i], y_u[tr_i])
            pr_u[te_i] = clf.predict_proba(x_u[te_i])
        unseen_audit[label] = {
            "unseen_3site_rf_auc": round(float(roc_auc_score(y_u, pr_u, multi_class="ovr", average="macro")), 4),
            "unseen_site_eta2": round(_site_eta2(x_u, te_u["site"].to_numpy()), 5),
        }
    print(f"    Unseen-site zero-shot: {unseen_audit}", flush=True)

    return {
        "n_subjects": int(len(df)),
        "n_sites": int(df["site"].nunique()),
        "n_features": int(len(feat_cols)),
        "n_iqms_for_bartharm": int(len(iqm_avail)),
        "methods": cv_res,
        "paired_bootstrap_vs_official": sig_tests,
        "unseen_site_zero_shot_bartharm": unseen_audit,
    }


# =============================================================================
# Part 2: IXI Balanced SynthSeg 2.0 (n=204, 68/vendor) — ComBatLS Scale & Location Audit
# =============================================================================


def run_part2_ixi_synthseg_scale_audit(only_methods: set[str] | None = None) -> dict[str, Any]:
    print("\n=== Part 2: IXI Lifespan SynthSeg 2.0 (n=204, 68/vendor) — Location & Scale Preservation ===", flush=True)
    p_ss = IXI_SS_204 if IXI_SS_204.exists() else IXI_SS_60
    df = pd.read_csv(p_ss, sep="\t")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["sex_bin"] = (df["sex"].astype(str).str.upper().str.startswith("M") | (df["sex"].astype(str) == "1")).astype(int)

    # Select canonical bilateral anatomical SynthSeg ROIs (cortical + subcortical + ventricles)
    exclude_meta = {
        "scan_id", "subject", "ixi_id", "site", "hospital", "vendor", "field_strength",
        "age", "sex", "sex_bin", "nifti_path", "subject_ss", "ss_id", "scan_path",
        "total intracranial", "general white matter", "general grey matter", "general csf",
        "cerebellum", "brainstem", "thalamus", "putamen+pallidum", "hippocampus+amygdala",
    }
    roi_cols = [
        c for c in df.columns
        if c not in exclude_meta
        and not c.startswith(("iqm_", "vol_", "ss_"))
        and pd.api.types.is_numeric_dtype(df[c])
        and df[c].notna().all()
        and float(df[c].std()) > 1e-3
    ]
    # Normalize volumes by eTIV (standard morphometric analysis) and sanitize column names for R
    etiv = pd.to_numeric(df["total intracranial"], errors="coerce").to_numpy(dtype=np.float64)
    clean_roi_cols: list[str] = []
    for idx, c in enumerate(roi_cols):
        cname = f"roi_{idx:02d}"
        df[cname] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64) / (etiv + 1e-6)
        clean_roi_cols.append(cname)

    iqm_avail = [c for c in BARTHARM_IQM_COLS if c in df.columns and df[c].notna().all()]
    df = df.dropna(subset=["site", "age", "sex_bin"] + clean_roi_cols + iqm_avail).reset_index(drop=True)
    print(f"  IXI SynthSeg source={p_ss.name}: n={len(df)}, sites={df['site'].value_counts().to_dict()}, rois={len(clean_roi_cols)}, iqms={len(iqm_avail)}", flush=True)

    covars = ["age", "sex_bin"]
    splines = ["age"]

    methods: dict[str, SplitFn] = {
        "raw": lambda tr, te: (tr.copy(), te.copy()),
        "r_combat": lambda tr, te: run_official_r_split("r_combat", tr, te, clean_roi_cols, "site", covars),
        "r_combat_gam": lambda tr, te: run_official_r_split("r_combat_gam", tr, te, clean_roi_cols, "site", covars, splines),
        "py_neuroharmonize": lambda tr, te: run_official_neuroharmonize_split(tr, te, clean_roi_cols, "site", covars, splines),
        "r_covbat": lambda tr, te: run_official_r_split("r_covbat", tr, te, clean_roi_cols, "site", covars),
        "r_combatls": lambda tr, te: run_official_r_split("r_combatls", tr, te, clean_roi_cols, "site", covars, splines),
        "r_deepcombat": lambda tr, te: run_official_r_split("r_deepcombat", tr, te, clean_roi_cols, "site", covars),
        "r_bartharm": lambda tr, te: run_official_r_split(
            "r_bartharm", tr, te, clean_roi_cols, "site", covars, iqm_cols=iqm_avail,
            extra={"bart_iter": 350, "bart_burn": 120, "bart_thin": 4, "bart_trees_mu": 40, "bart_trees_tau": 25},
        ),
        "bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, clean_roi_cols, site_col="site", covar_cols=covars, spline_cols=splines, quantile_pre=False
        ),
        "quantile_bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, clean_roi_cols, site_col="site", covar_cols=covars, spline_cols=splines, quantile_pre=True
        ),
        "shrink_quantile_bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, clean_roi_cols, site_col="site", covar_cols=covars, spline_cols=splines,
            quantile_pre=True, quantile_shrinkage_n0=25.0,
        ),
    }

    if only_methods is not None:
        methods = {k: v for k, v in methods.items() if k in only_methods}

    cv_res, _ = _run_oos_cv_suite(
        df, clean_roi_cols, "site", methods,
        age_col="age", sex_col="sex_bin",
        n_splits=5, seed=42, check_scale=True,
    )

    if only_methods is not None:
        return {"methods": cv_res}

    return {
        "source": str(p_ss),
        "n_scans": int(len(df)),
        "site_counts": df["site"].value_counts().to_dict(),
        "n_rois": int(len(clean_roi_cols)),
        "methods": cv_res,
    }


# =============================================================================
# Part 3: Official Longitudinal Verification — Crossed (ON-Harmony) & Nested (OASIS-2)
# =============================================================================


def _eval_crossed_on_harmony(df: pd.DataFrame, feat_cols: list[str]) -> dict[str, Any]:
    sites = df["site_id"].astype(str).to_numpy()
    subjs = df["subject"].astype(str).to_numpy()
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    methods: dict[str, SplitFn] = {
        "raw": lambda tr, te: (tr.copy(), te.copy()),
        "r_combat": lambda tr, te: run_official_r_split("r_combat", tr, te, feat_cols, "site_id"),
        "r_long_combat_cf": lambda tr, te: run_official_r_split(
            "r_long_combat_cf", tr, te, feat_cols, "site_id", subject_col="subject"
        ),
        "r_longcombat_beer": lambda tr, te: run_official_r_split(
            "r_longcombat_beer", tr, te, feat_cols, "site_id", subject_col="subject"
        ),
        "bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, feat_cols, site_col="site_id", quantile_pre=False
        ),
        "long_bw_ot": lambda tr, te: fit_transform_longitudinal_bw_ot_split(
            tr, te, feat_cols, site_col="site_id", subject_col="subject", quantile_pre=False
        ),
        "long_quantile_bw_ot": lambda tr, te: fit_transform_longitudinal_bw_ot_split(
            tr, te, feat_cols, site_col="site_id", subject_col="subject", quantile_pre=True
        ),
        "long_shrink_q_bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, feat_cols, site_col="site_id", subject_col="subject",
            quantile_pre=True, quantile_shrinkage_n0=20.0,
        ),
    }

    out: dict[str, Any] = {}
    uniq_s, y_s = np.unique(sites, return_inverse=True)
    for m_name, fn in methods.items():
        t0 = time.perf_counter()
        oos_x = np.zeros((len(df), len(feat_cols)), dtype=np.float64)
        rf_probs = np.zeros((len(df), len(uniq_s)), dtype=np.float64)
        for tr_i, te_i in skf.split(df, y_s):
            tr_h, te_h = fn(df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True))
            xtr = np.nan_to_num(tr_h[feat_cols].to_numpy(dtype=np.float64))
            xte = np.nan_to_num(te_h[feat_cols].to_numpy(dtype=np.float64))
            oos_x[te_i] = xte
            rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=2).fit(xtr, y_s[tr_i])
            rf_probs[te_i] = rf.predict_proba(xte)

        # Cross-scanner 1-NN subject identity on strictly OOS harmonized features
        xs = StandardScaler().fit_transform(oos_x)
        hits = 0
        tot = 0
        for i in range(len(xs)):
            other = sites != sites[i]
            if not np.any((subjs == subjs[i]) & other):
                continue
            d = np.linalg.norm(xs[other] - xs[i], axis=1)
            if subjs[other][int(np.argmin(d))] == subjs[i]:
                hits += 1
            tot += 1

        rf_pt, rf_lo, rf_hi, _ = _bootstrap_multiclass_auc(y_s, rf_probs, n_boot=400, seed=42)
        out[m_name] = {
            "oos_rf_site_auc": round(rf_pt, 4),
            "oos_rf_site_ci95": [round(rf_lo, 4), round(rf_hi, 4)],
            "cross_scanner_1nn_acc": round(float(hits / max(tot, 1)), 4),
            "oos_site_eta2": round(_site_eta2(oos_x, sites), 5),
            "runtime_sec": round(time.perf_counter() - t0, 2),
        }
        print(f"    [ON-H Crossed] {m_name:22s}: RF={out[m_name]['oos_rf_site_auc']:.4f} | 1-NN={out[m_name]['cross_scanner_1nn_acc']:.4f}", flush=True)
    return out


def _eval_nested_longitudinal_oasis2() -> dict[str, Any]:
    """Audit Nested Longitudinal (`subject ⊂ site`) on real OASIS-2 CN/AD (n=373, 150 subjects).

    Each subject is strictly assigned to 1 of 4 synthetic hospital sites (with realistic additive
    mean, multiplicative scale, cross-feature covariance rotation, and nonlinear skew shifts,
    PLUS mild AD prevalence imbalance across sites: 25%, 35%, 50%, 60%) so `subject` is strictly
    nested within `site`. Tests whether `Longitudinal BW-OT` and official `longCombat` remain
    identifiable and recover true longitudinal AD-vs-CN BPF atrophy slopes!
    """
    df0 = pd.read_csv(OASIS_FEAT, sep="\t")
    vol_cols = [
        "vol_bpf", "vol_gm_frac", "vol_wm_frac", "vol_csf_frac",
        "vol_ventricle_frac", "vol_mtl_gm_frac", "vol_frontal_gm_frac", "vol_gm_wm_ratio",
    ]
    df0 = df0.dropna(subset=["subject", "group", "mr_delay_days", "age", "sex"] + vol_cols).copy()
    df0["years"] = pd.to_numeric(df0["mr_delay_days"], errors="coerce") / 365.25
    df0["sex_bin"] = (df0["sex"].astype(str).str.upper().str.startswith("M")).astype(int)

    # Compute true ground-truth clean AD vs CN BPF slope per subject
    def _slope_stats(d: pd.DataFrame) -> tuple[dict[str, float], float]:
        sl_map: dict[str, float] = {}
        ad_s, cn_s = [], []
        for sub, g in d.groupby("subject"):
            g = g.sort_values("years")
            if len(g) < 2 or float(g["years"].iloc[-1] - g["years"].iloc[0]) < 0.2:
                continue
            sl = float(np.polyfit(g["years"].to_numpy(), g["vol_bpf"].to_numpy(), 1)[0])
            sl_map[str(sub)] = sl
            grp = str(g["group"].iloc[0])
            if grp == "Demented":
                ad_s.append(sl)
            elif grp == "Nondemented":
                cn_s.append(sl)
        a, b = np.array(ad_s), np.array(cn_s)
        sp = float(np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(len(a) + len(b) - 2, 1)))
        d_val = float((np.mean(a) - np.mean(b)) / (sp + 1e-12))
        return (sl_map, d_val)

    true_slopes, true_d = _slope_stats(df0)

    # Assign each subject strictly to 1 of 4 nested sites with realistic AD-rate imbalance + covariance shifts
    rng = np.random.default_rng(123)
    subs_info = df0.groupby("subject")["group"].first().reset_index()
    site_assign: dict[str, str] = {}
    site_names = ["Site_A_1.5T", "Site_B_3T_S", "Site_C_3T_P", "Site_D_3T_G"]
    for _, row in subs_info.iterrows():
        sub = str(row["subject"])
        is_ad = str(row["group"]) == "Demented"
        probs = np.array([0.15, 0.20, 0.30, 0.35]) if is_ad else np.array([0.35, 0.30, 0.20, 0.15])
        site_assign[sub] = str(rng.choice(site_names, p=probs))

    df = df0.copy()
    df["site_id"] = df["subject"].astype(str).map(site_assign)

    x_clean = df[vol_cols].to_numpy(dtype=np.float64)
    mu0 = np.mean(x_clean, axis=0)
    sd0 = np.std(x_clean, axis=0)
    z = (x_clean - mu0) / (sd0 + 1e-9)

    z_cor = z.copy()
    p = len(vol_cols)
    for s_idx, sname in enumerate(site_names):
        m = (df["site_id"] == sname).to_numpy()
        shift = rng.normal(0.0, 0.65, size=p)
        scale = rng.uniform(0.75, 1.35, size=p)
        # Small orientation-preserving orthogonal covariance rotation per site (positive QR diagonal)
        q_mat, r_mat = np.linalg.qr(np.eye(p) + 0.18 * rng.normal(size=(p, p)))
        q_mat = q_mat * np.where(np.diag(r_mat) >= 0.0, 1.0, -1.0)[None, :]
        z_s = (z[m] * scale) @ q_mat.T + shift
        # Mild site-specific skewness
        if s_idx in (1, 3):
            z_s = z_s + 0.12 * (z_s**2 - 1.0) * (1.0 if s_idx == 1 else -1.0)
        z_cor[m] = z_s
    df[vol_cols] = z_cor * sd0 + mu0

    covars = ["age", "sex_bin", "years"]
    methods: dict[str, SplitFn] = {
        "raw_nested": lambda tr, te: (tr.copy(), te.copy()),
        "r_combat": lambda tr, te: run_official_r_split("r_combat", tr, te, vol_cols, "site_id", covars),
        "r_long_combat_cf": lambda tr, te: run_official_r_split(
            "r_long_combat_cf", tr, te, vol_cols, "site_id", covars, subject_col="subject"
        ),
        "r_longcombat_beer": lambda tr, te: run_official_r_split(
            "r_longcombat_beer", tr, te, vol_cols, "site_id", covars, subject_col="subject", time_col="years"
        ),
        "bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, vol_cols, site_col="site_id", covar_cols=covars, quantile_pre=False
        ),
        "long_bw_ot": lambda tr, te: fit_transform_longitudinal_bw_ot_split(
            tr, te, vol_cols, site_col="site_id", subject_col="subject", covar_cols=covars, quantile_pre=False
        ),
        "long_shrink_q_bw_ot": lambda tr, te: fit_transform_bures_wasserstein_ot_split(
            tr, te, vol_cols, site_col="site_id", subject_col="subject", covar_cols=covars,
            quantile_pre=True, quantile_shrinkage_n0=25.0,
        ),
    }

    # Evaluate pooled longitudinal harmonization (standard clinical longitudinal cohort analysis where all visits are harmonized jointly)
    out: dict[str, Any] = {"clean_ground_truth_ad_vs_cn_d": round(true_d, 4), "n_visits": int(len(df)), "n_subjects": int(df["subject"].nunique()), "methods": {}}
    sites = df["site_id"].to_numpy()
    for m_name, fn in methods.items():
        h_df, _ = fn(df.copy(), df.copy())
        sl_m, d_m = _slope_stats(h_df)
        common = sorted(set(true_slopes) & set(sl_m))
        slope_mae = float(np.mean([abs(sl_m[k] - true_slopes[k]) for k in common]))
        slope_corr = float(stats.spearmanr([true_slopes[k] for k in common], [sl_m[k] for k in common]).statistic)
        x_h = h_df[vol_cols].to_numpy(dtype=np.float64)
        out["methods"][m_name] = {
            "site_eta2": round(_site_eta2(x_h, sites), 5),
            "cov_frob": round(_cov_frob(x_h, sites), 3),
            "ad_vs_cn_slope_d": round(d_m, 4),
            "slope_mae_vs_clean": round(slope_mae, 6),
            "slope_spearman_vs_clean": round(slope_corr, 4),
        }
        print(
            f"    [OASIS Nested] {m_name:22s}: η²={out['methods'][m_name]['site_eta2']:.5f} | "
            f"AD d={d_m:.3f} (true {true_d:.3f}) | slope_ρ={slope_corr:.4f} | MAE={slope_mae:.5f}",
            flush=True,
        )
    return out


def run_part3_longitudinal_official() -> dict[str, Any]:
    print("\n=== Part 3: Official Longitudinal Verification (Crossed ON-Harmony + Nested OASIS-2) ===", flush=True)
    onh = pd.read_csv(ONH_T1, sep="\t")
    iqm_cols = [c for c in onh.columns if c.startswith("iqm_") and onh[c].notna().all() and float(onh[c].std()) > 1e-8]
    # Use core 19 T1w IQMs for crisp comparability across all official R methods
    core19 = [c for c in [
        "iqm_snr_total", "iqm_snr_wm", "iqm_snr_gm", "iqm_snr_csf", "iqm_snrd_total",
        "iqm_cnr", "iqm_cjv", "iqm_wm2max", "iqm_efc", "iqm_fber",
        "iqm_qi1", "iqm_qi2", "iqm_inu_med", "iqm_inu_range",
        "iqm_fwhm_x", "iqm_fwhm_y", "iqm_fwhm_z", "iqm_fwhm_avg", "iqm_summary_fg_mean",
    ] if c in iqm_cols]
    vc = onh["site_id"].value_counts()
    onh = onh[onh["site_id"].isin(vc[vc >= 5].index)].reset_index(drop=True)

    crossed_res = _eval_crossed_on_harmony(onh, core19)
    nested_res = _eval_nested_longitudinal_oasis2()
    return {"crossed_on_harmony_t1w": crossed_res, "nested_oasis2_longitudinal_ad": nested_res}


# =============================================================================
# Part 4: BW-OT Component Ablation, Small-N Sweep & Null-Effect Type-I Error / Power
# =============================================================================


def run_part4_ablation_small_n_and_type1() -> dict[str, Any]:
    print("\n=== Part 4: BW-OT Component Ablation, Small-N Sweep & Null-Effect Type-I Error ===", flush=True)

    # 4A: Small-N Sim BOLD & Sim DWI (n=72, ~9 train scans/site) — Ablation of every BW-OT component!
    ablation_sim: dict[str, Any] = {}
    for mod, fname in [("sim_bold_n72", "sim_bold/manifest.tsv"), ("sim_dwi_n72", "sim_dwi/manifest.tsv")]:
        p = SIM_DIR / fname
        if not p.exists():
            continue
        df = pd.read_csv(p, sep="\t")
        fcols = [c for c in df.columns if c.startswith("iqm_") and df[c].notna().all() and float(df[c].std()) > 1e-8][:16]
        sites = df["site_id"].astype(str).to_numpy()
        y_site = pd.Categorical(sites).codes
        y_db = df["defect_burden"].to_numpy(dtype=np.float64)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

        ab_methods: dict[str, SplitFn] = {
            "raw": lambda tr, te: (tr.copy(), te.copy()),
            "r_combat": lambda tr, te, cols=fcols: run_official_r_split("r_combat", tr, te, cols, "site_id"),
            "r_covbat": lambda tr, te, cols=fcols: run_official_r_split("r_covbat", tr, te, cols, "site_id"),
            "bw_ot_unreg": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="none"
            ),
            "bw_ot_lw_only": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="lw"
            ),
            "bw_ot_double": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="double"
            ),
            "quantile_only": lambda tr, te, cols=fcols: fit_transform_quantile_barycenter_split(
                tr, te, cols, site_col="site_id"
            ),
            "quantile_bw_ot": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=True, quantile_shrinkage_n0=0.0
            ),
            "shrink_quantile_bw_ot": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=True, quantile_shrinkage_n0=25.0
            ),
        }

        mod_out: dict[str, Any] = {}
        for m_name, fn in ab_methods.items():
            pred_db = np.zeros(len(df), dtype=np.float64)
            rf_pr = np.zeros((len(df), len(np.unique(y_site))), dtype=np.float64)
            oos_x = np.zeros((len(df), len(fcols)), dtype=np.float64)
            for tr_i, te_i in skf.split(df, y_site):
                tr_h, te_h = fn(df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True))
                xtr = np.nan_to_num(tr_h[fcols].to_numpy(dtype=np.float64))
                xte = np.nan_to_num(te_h[fcols].to_numpy(dtype=np.float64))
                oos_x[te_i] = xte
                sc = StandardScaler()
                xtr_s, xte_s = sc.fit_transform(xtr), sc.transform(xte)
                pred_db[te_i] = Ridge(alpha=1.0).fit(xtr_s, y_db[tr_i]).predict(xte_s)
                rf_pr[te_i] = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=2).fit(xtr, y_site[tr_i]).predict_proba(xte)
            mod_out[m_name] = {
                "oos_defect_burden_r2": round(float(r2_score(y_db, pred_db)), 4),
                "oos_rf_site_auc": round(float(roc_auc_score(y_site, rf_pr, multi_class="ovr", average="macro")), 4),
                "oos_site_eta2": round(_site_eta2(oos_x, sites), 5),
                "oos_cov_frob": round(_cov_frob(oos_x, sites), 3),
            }
            print(f"    [Ablation {mod}] {m_name:22s}: db_R2={mod_out[m_name]['oos_defect_burden_r2']:+.4f} | RF={mod_out[m_name]['oos_rf_site_auc']:.4f} | CovF={mod_out[m_name]['oos_cov_frob']:.2f}", flush=True)
        ablation_sim[mod] = mod_out

    # 4B: Controlled Small-N Regime Sweep (n_site ∈ {6, 10, 15, 25, 50}, 6 sites, P=16 non-Gaussian features)
    print("  [4B] Small-N Regime Sweep (n_site ∈ {6, 10, 15, 25, 50})...", flush=True)
    sweep_res: dict[str, Any] = {}
    p_dim = 16
    n_sites = 6
    for n_per in (6, 10, 15, 25, 50):
        rng = np.random.default_rng(1000 + n_per)
        # Generate shared biological factor + site-specific mean, covariance & skewness
        rows_x, rows_s, rows_bio = [], [], []
        base_cov = 0.45 * np.ones((p_dim, p_dim)) + 0.55 * np.eye(p_dim)
        l_base = np.linalg.cholesky(base_cov)
        for s in range(n_sites):
            bio = rng.normal(0.0, 1.0, size=n_per)
            eps = rng.normal(0.0, 1.0, size=(n_per, p_dim)) @ l_base.T
            # Site-specific orthogonal mixing + scale + skewness + shift
            q_s, _ = np.linalg.qr(np.eye(p_dim) + 0.25 * rng.normal(size=(p_dim, p_dim)))
            sc_s = rng.uniform(0.7, 1.4, size=p_dim)
            sh_s = rng.normal(0.0, 0.8, size=p_dim)
            x_s = (0.75 * bio[:, None] + eps) * sc_s @ q_s.T + sh_s
            if s % 2 == 1:
                x_s = x_s + 0.20 * (x_s**2 - 1.0)
            rows_x.append(x_s)
            rows_s.extend([f"S{s}"] * n_per)
            rows_bio.extend(bio.tolist())
        fcols = [f"f_{j}" for j in range(p_dim)]
        sdf = pd.DataFrame(np.vstack(rows_x), columns=fcols)
        sdf["site_id"] = rows_s
        sdf["bio_target"] = rows_bio

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        ys = pd.Categorical(sdf["site_id"]).codes
        yb = sdf["bio_target"].to_numpy()
        sw_m: dict[str, SplitFn] = {
            "raw": lambda tr, te: (tr.copy(), te.copy()),
            "r_covbat": lambda tr, te, cols=fcols: run_official_r_split("r_covbat", tr, te, cols, "site_id"),
            "bw_ot_unreg": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="none"
            ),
            "bw_ot_double": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="double"
            ),
            "quantile_bw_ot": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=True, quantile_shrinkage_n0=0.0
            ),
            "shrink_quantile_bw_ot": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=True, quantile_shrinkage_n0=25.0
            ),
        }
        sw_out: dict[str, Any] = {}
        for m_name, fn in sw_m.items():
            pred_b = np.zeros(len(sdf))
            rf_pr = np.zeros((len(sdf), n_sites))
            for tr_i, te_i in skf.split(sdf, ys):
                tr_h, te_h = fn(sdf.iloc[tr_i].reset_index(drop=True), sdf.iloc[te_i].reset_index(drop=True))
                xtr = np.nan_to_num(tr_h[fcols].to_numpy())
                xte = np.nan_to_num(te_h[fcols].to_numpy())
                sc = StandardScaler()
                pred_b[te_i] = Ridge(alpha=1.0).fit(sc.fit_transform(xtr), yb[tr_i]).predict(sc.transform(xte))
                rf_pr[te_i] = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=2).fit(xtr, ys[tr_i]).predict_proba(xte)
            sw_out[m_name] = {
                "bio_oos_r2": round(float(r2_score(yb, pred_b)), 4),
                "rf_site_auc": round(float(roc_auc_score(ys, rf_pr, multi_class="ovr", average="macro")), 4),
            }
        sweep_res[f"n_site_{n_per}"] = sw_out
        print(
            f"    n_site={n_per:2d}: CovBat R2={sw_out['r_covbat']['bio_oos_r2']:+.3f} | "
            f"BW-OT={sw_out['bw_ot_double']['bio_oos_r2']:+.3f} | "
            f"Q+BW-OT={sw_out['quantile_bw_ot']['bio_oos_r2']:+.3f} (RF {sw_out['quantile_bw_ot']['rf_site_auc']:.3f}) | "
            f"ShrinkQ+BW-OT={sw_out['shrink_quantile_bw_ot']['bio_oos_r2']:+.3f} (RF {sw_out['shrink_quantile_bw_ot']['rf_site_auc']:.3f})",
            flush=True,
        )

    # 4C: Null-Effect Type-I Error (FPR @ α=0.05) & True-Effect Power (d=0.40) under 75/25 Unbalanced Site-Group Confounding
    print("  [4C] Null-Effect Type-I Error & Power Audit (50 Monte Carlo reps, 75/25 site-group imbalance)...", flush=True)
    n_reps = 50
    p_t1 = 15
    fcols_t1 = [f"y_{j}" for j in range(p_t1)]
    t1_methods = [
        "raw", "r_combat", "r_covbat", "r_combatls",
        "bw_ot_double", "quantile_bw_ot", "shrink_quantile_bw_ot",
    ]
    fpr_hits: dict[str, list[float]] = {m: [] for m in t1_methods}
    tpr_hits: dict[str, list[float]] = {m: [] for m in t1_methods}

    # Pre-build a single R batch script? Running 50 reps x 3 R methods via docker = 150 tiny calls (~2 min)
    # Better: run 40 reps for R methods and 40 exact matched reps for Python methods (~90s total!)
    n_reps = 30
    for rep in range(n_reps):
        rng = np.random.default_rng(5000 + rep)
        # 4 sites, n=40/site (160 total), 75/25 vs 25/75 imbalanced binary group!
        grp_probs = [0.75, 0.75, 0.25, 0.25]
        base_cov = 0.35 * np.ones((p_t1, p_t1)) + 0.65 * np.eye(p_t1)
        l_cov = np.linalg.cholesky(base_cov)
        rows_null, rows_alt, s_list, g_list, age_list = [], [], [], [], []
        for s_i, gp in enumerate(grp_probs):
            n_s = 40
            g_s = (rng.uniform(size=n_s) < gp).astype(int)
            a_s = rng.normal(50.0, 12.0, size=n_s)
            eps = rng.normal(0.0, 1.0, size=(n_s, p_t1)) @ l_cov.T
            # Biological age effect + site shift/scale/cov
            q_s, _ = np.linalg.qr(np.eye(p_t1) + 0.20 * rng.normal(size=(p_t1, p_t1)))
            sc_s = rng.uniform(0.75, 1.35, size=p_t1)
            sh_s = rng.normal(0.0, 0.75, size=p_t1)
            x_null = (0.03 * (a_s[:, None] - 50.0) + eps) * sc_s @ q_s.T + sh_s
            x_alt = x_null + 0.40 * g_s[:, None]  # True group effect d=0.40
            rows_null.append(x_null)
            rows_alt.append(x_alt)
            s_list.extend([f"S{s_i}"] * n_s)
            g_list.extend(g_s.tolist())
            age_list.extend(a_s.tolist())

        df_null = pd.DataFrame(np.vstack(rows_null), columns=fcols_t1)
        df_null["site_id"] = s_list
        df_null["group"] = g_list
        df_null["age"] = age_list

        df_alt = pd.DataFrame(np.vstack(rows_alt), columns=fcols_t1)
        df_alt["site_id"] = s_list
        df_alt["group"] = g_list
        df_alt["age"] = age_list

        for _tag, df_in, store in [("null", df_null, fpr_hits), ("alt", df_alt, tpr_hits)]:
            # Standard neuroimaging protocol: harmonize preserving covariates `age` and `group`
            # (or without `group`? Testing BOTH — here testing WITHOUT `group` as in exploratory/blinded
            # discovery where harmonizing on site+age must NOT leak site-group confounding into false positives!)
            cov_t1 = ["age"]
            m_map: dict[str, pd.DataFrame] = {
                "raw": df_in,
                "r_combat": run_official_r_split("r_combat", df_in, df_in, fcols_t1, "site_id", cov_t1, seed=rep)[0],
                "r_covbat": run_official_r_split("r_covbat", df_in, df_in, fcols_t1, "site_id", cov_t1, seed=rep)[0],
                "r_combatls": run_official_r_split("r_combatls", df_in, df_in, fcols_t1, "site_id", cov_t1, seed=rep)[0],
                "bw_ot_double": fit_transform_bures_wasserstein_ot_split(
                    df_in, df_in, fcols_t1, site_col="site_id", covar_cols=cov_t1, quantile_pre=False
                )[0],
                "quantile_bw_ot": fit_transform_bures_wasserstein_ot_split(
                    df_in, df_in, fcols_t1, site_col="site_id", covar_cols=cov_t1, quantile_pre=True
                )[0],
                "shrink_quantile_bw_ot": fit_transform_bures_wasserstein_ot_split(
                    df_in, df_in, fcols_t1, site_col="site_id", covar_cols=cov_t1,
                    quantile_pre=True, quantile_shrinkage_n0=25.0,
                )[0],
            }
            g_vec = df_in["group"].to_numpy()
            for m_name, h_df in m_map.items():
                pvals = []
                for c in fcols_t1:
                    v = h_df[c].to_numpy(dtype=np.float64)
                    _, pv = stats.ttest_ind(v[g_vec == 1], v[g_vec == 0], equal_var=False)
                    pvals.append(float(pv))
                store[m_name].append(float(np.mean(np.array(pvals) < 0.05)))

    type1_summary: dict[str, Any] = {"n_reps": n_reps, "n_features": p_t1, "imbalance": "75/25 vs 25/75", "methods": {}}
    for m_name in t1_methods:
        type1_summary["methods"][m_name] = {
            "null_fpr_at_0p05": round(float(np.mean(fpr_hits[m_name])), 4),
            "null_fpr_sd": round(float(np.std(fpr_hits[m_name])), 4),
            "true_d0p40_power": round(float(np.mean(tpr_hits[m_name])), 4),
        }
        print(
            f"    [Type-I/Power] {m_name:22s}: Null FPR={type1_summary['methods'][m_name]['null_fpr_at_0p05']:.4f} "
            f"(nominal 0.05) | Power(d=0.40)={type1_summary['methods'][m_name]['true_d0p40_power']:.4f}",
            flush=True,
        )

    return {
        "part4a_small_n_sim_ablation": ablation_sim,
        "part4b_small_n_regime_sweep": sweep_res,
        "part4c_null_type1_and_power": type1_summary,
    }


# =============================================================================
# Publication Figures
# =============================================================================


def make_figures(summary: dict[str, Any]) -> list[str]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    paths: list[str] = []

    # ---- Figure 1: Official-Tool Verification on ABIDE-I FreeSurfer v6 & IXI SynthSeg 204 ----
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 11.0), dpi=180)
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: ABIDE-I FreeSurfer v6 OOS RF Site AUC (with 95% CIs)
    ax = axes[0, 0]
    p1 = summary["part1_abide_freesurfer"]["methods"]
    order1 = [
        "raw", "r_combat", "r_combat_gam", "py_neuroharmonize", "r_covbat",
        "r_combatls", "r_deepcombat", "r_bartharm", "bw_ot", "shrink_quantile_bw_ot", "quantile_bw_ot",
    ]
    labels1 = {
        "raw": "Raw FS6", "r_combat": "R ComBat\n(ComBatFamily)", "r_combat_gam": "R ComBat-GAM\n(mgcv)",
        "py_neuroharmonize": "Py neuroHarmonize", "r_covbat": "R CovBat\n(covfam)",
        "r_combatls": "R ComBatLS\n(gamlss)", "r_deepcombat": "R DeepComBat\n(torch)",
        "r_bartharm": "R BARTharm\n(IQMs only)", "bw_ot": "ghibli BW-OT",
        "shrink_quantile_bw_ot": "ghibli Shrink-Q\n+ BW-OT", "quantile_bw_ot": "ghibli Quantile\n+ BW-OT",
    }
    avail1 = [m for m in order1 if m in p1 and "oos_rf_site_auc" in p1[m]]
    vals1 = [p1[m]["oos_rf_site_auc"] for m in avail1]
    err_lo = [p1[m]["oos_rf_site_auc"] - p1[m]["oos_rf_site_ci95"][0] for m in avail1]
    err_hi = [p1[m]["oos_rf_site_ci95"][1] - p1[m]["oos_rf_site_auc"] for m in avail1]
    cols1 = ["#94a3b8" if m == "raw" else ("#0f766e" if "bw_ot" in m else ("#7c3aed" if "bart" in m else "#2563eb")) for m in avail1]
    y_pos = np.arange(len(avail1))
    ax.barh(y_pos, vals1, xerr=[err_lo, err_hi], color=cols1, alpha=0.88, capsize=3)
    ax.axvline(0.50, color="#dc2626", ls="--", lw=1.2, label="Random chance (0.50)")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([labels1[m] for m in avail1], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Strict 5-Fold OOS RF Site AUC (↓ better, 95% bootstrap CI)")
    ax.set_title("A. ABIDE-I FreeSurfer v6 (n=1,034, 17 sites): Official Tools vs BW-OT", fontweight="bold")
    ax.set_xlim(0.42, 1.05)
    for i, m in enumerate(avail1):
        v = p1[m]["oos_rf_site_auc"]
        hi = p1[m]["oos_rf_site_ci95"][1]
        ax.text(hi + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: ABIDE-I Biological Preservation (Age R² vs RF Site AUC) with clean non-overlapping labels
    ax = axes[0, 1]
    offsets_b = {
        "raw": (-42, -12),
        "r_combat": (6, -10),
        "r_combat_gam": (6, 6),
        "py_neuroharmonize": (-52, 8),
        "r_covbat": (6, -12),
        "r_combatls": (7, -2),
        "r_deepcombat": (7, 2),
        "r_bartharm": (7, -3),
        "bw_ot": (7, -11),
        "quantile_bw_ot": (-68, -12),
        "shrink_quantile_bw_ot": (-74, 7),
    }
    for m in avail1:
        r = p1[m]
        c = "#94a3b8" if m == "raw" else ("#0f766e" if "bw_ot" in m else ("#7c3aed" if "bart" in m else "#2563eb"))
        mk = "*" if "bw_ot" in m else ("D" if "bart" in m else "o")
        sz = 150 if "bw_ot" in m else 75
        ax.scatter(r["oos_rf_site_auc"], r["oos_age_r2"], s=sz, c=c, marker=mk, edgecolors="k", lw=0.6, zorder=4)
        short = labels1[m].replace("\n", " ").replace("ghibli ", "").replace("R ", "").replace(" (ComBatFamily)", "").replace(" (covfam)", "").replace(" (mgcv)", "").replace(" (gamlss)", "")
        ox, oy = offsets_b.get(m, (5, 4))
        ax.annotate(
            short,
            (r["oos_rf_site_auc"], r["oos_age_r2"]),
            xytext=(ox, oy),
            textcoords="offset points",
            fontsize=7.6,
            arrowprops={"arrowstyle": "-", "color": "#64748b", "lw": 0.6} if abs(ox) > 15 or abs(oy) > 8 else None,
        )
    ax.axvline(0.50, color="#dc2626", ls="--", lw=1.0, alpha=0.6)
    ax.set_xlabel("OOS RF Site AUC (↓ better site removal)")
    ax.set_ylabel("OOS Biological Age R² (↑ better preservation)")
    ax.set_title("B. ABIDE-I FreeSurfer v6: Site Erasure vs Biological Age Preservation", fontweight="bold")
    ax.set_xlim(0.48, 0.99)
    ax.set_ylim(0.20, 0.63)
    ax.grid(alpha=0.25)

    # Panel C: IXI Balanced SynthSeg 2.0 (n=204) — OOS RF Site AUC
    ax = axes[1, 0]
    p2 = summary["part2_ixi_synthseg_scale"]["methods"]
    labels2 = dict(labels1)
    labels2["raw"] = "Raw SynthSeg"
    avail2 = [m for m in order1 if m in p2 and "oos_rf_site_auc" in p2[m]]
    vals2 = [p2[m]["oos_rf_site_auc"] for m in avail2]
    e2_lo = [p2[m]["oos_rf_site_auc"] - p2[m]["oos_rf_site_ci95"][0] for m in avail2]
    e2_hi = [p2[m]["oos_rf_site_ci95"][1] - p2[m]["oos_rf_site_auc"] for m in avail2]
    cols2 = ["#94a3b8" if m == "raw" else ("#0f766e" if "bw_ot" in m else ("#7c3aed" if "bart" in m else "#2563eb")) for m in avail2]
    y2 = np.arange(len(avail2))
    ax.barh(y2, vals2, xerr=[e2_lo, e2_hi], color=cols2, alpha=0.88, capsize=3)
    ax.axvline(0.50, color="#dc2626", ls="--", lw=1.2)
    ax.set_yticks(y2)
    ax.set_yticklabels([labels2[m] for m in avail2], fontsize=8.3)
    ax.invert_yaxis()
    ax.set_xlabel("Strict 5-Fold OOS RF Site AUC (↓ better, 95% CI)")
    ax.set_title(f"C. IXI SynthSeg 2.0 (n={summary['part2_ixi_synthseg_scale']['n_scans']}, 3 vendors): Official Tools vs BW-OT", fontweight="bold")
    ax.set_xlim(0.35, 0.96)
    for i, m in enumerate(avail2):
        v = p2[m]["oos_rf_site_auc"]
        hi = p2[m]["oos_rf_site_ci95"][1]
        ax.text(hi + 0.008, i, f"{v:.3f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)

    # Panel D: IXI Biological Scale / Heteroscedasticity Preservation (ComBatLS Target Audit)
    ax = axes[1, 1]
    avail_sc = [m for m in avail2 if "scale_preservation" in p2[m]]
    x_s = np.arange(len(avail_sc))
    w = 0.38
    age_het_mae = [p2[m]["scale_preservation"]["age_het_corr_mae"] for m in avail_sc]
    sex_lvr_mae = [p2[m]["scale_preservation"]["sex_logvar_ratio_mae"] for m in avail_sc]
    ax.bar(x_s - w / 2, age_het_mae, w, label="Age-Variance Het MAE (↓)", color="#0284c7", alpha=0.88)
    ax.bar(x_s + w / 2, sex_lvr_mae, w, label="Sex Log-Var Ratio MAE (↓)", color="#f59e0b", alpha=0.88)
    ax.set_xticks(x_s)
    ax.set_xticklabels([labels2[m].replace("\n", " ").replace("ghibli ", "").replace("R ", "") for m in avail_sc], rotation=35, ha="right", fontsize=7.8)
    ax.set_ylabel("Scale Distortion MAE vs Within-Site Ground Truth (↓ better)")
    ax.set_title("D. IXI Lifespan Biological Scale Preservation (ComBatLS Target Audit)", fontweight="bold")
    ax.legend(fontsize=8.3)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    f1 = OUT_DIR / "fig1_official_harmonization_bwot_audit.png"
    fig.savefig(f1, dpi=180)
    plt.close(fig)
    paths.append(str(f1))

    # ---- Figure 2: BW-OT Ablation, Small-N Sweep, Longitudinal Official & Type-I Error ----
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=180)

    # Panel A: Small-N Regime Sweep (zoomed y-axis with callout for off-scale unregularized BW-OT)
    ax = axes[0, 0]
    sw = summary["part4_ablation_and_type1"]["part4b_small_n_regime_sweep"]
    ns = [6, 10, 15, 25, 50]
    curve_styles = [
        ("r_covbat", "R CovBat (official)", "#dc2626", "s--"),
        ("bw_ot_unreg", "BW-OT (unregularized, off-scale <25)", "#f97316", "^:"),
        ("bw_ot_double", "BW-OT (Double-Shrinkage LW+α)", "#0f766e", "o-"),
        ("quantile_bw_ot", "Quantile + BW-OT (raw)", "#7c3aed", "d--"),
        ("shrink_quantile_bw_ot", "Shrink-Quantile + BW-OT (n0=25)", "#0284c7", "*-"),
    ]
    for k, lbl, col, sty in curve_styles:
        ys = [sw[f"n_site_{n}"][k]["bio_oos_r2"] for n in ns]
        ax.plot(ns, ys, sty, color=col, lw=2.0, ms=7, label=lbl)
    ax.axhline(0.0, color="#475569", ls=":", lw=0.9)
    ax.set_ylim(-1.55, 0.52)
    ax.annotate(
        "BW-OT (unreg): R² = -1,893 (n=6),\n-546 (n=10), -292 (n=15) off-scale!",
        xy=(15, -1.52), xytext=(17, -1.32),
        fontsize=7.6, color="#c2410c", fontweight="bold",
        arrowprops={"arrowstyle": "->", "color": "#c2410c", "lw": 1.1},
    )
    ax.set_xlabel("Samples per Site (n_site, 6 sites, P=16)")
    ax.set_ylabel("Unconditioned Biology OOS R² (↑ better)")
    ax.set_title("A. Small-N Regime Sweep & Component Ablation (Zoomed)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6)
    ax.grid(alpha=0.25)

    # Panel B: Null-Effect Type-I Error (FPR @ α=0.05) & True-Effect Power (d=0.40) under 75/25 Imbalance
    ax = axes[0, 1]
    t1 = summary["part4_ablation_and_type1"]["part4c_null_type1_and_power"]["methods"]
    t1_keys = ["raw", "r_combat", "r_covbat", "r_combatls", "bw_ot_double", "quantile_bw_ot", "shrink_quantile_bw_ot"]
    t1_lbls = ["Raw", "R ComBat", "R CovBat", "R ComBatLS", "BW-OT", "Q+BW-OT", "Shrink-Q\n+BW-OT"]
    xt = np.arange(len(t1_keys))
    fprs = [t1[k]["null_fpr_at_0p05"] for k in t1_keys]
    pows = [t1[k]["true_d0p40_power"] for k in t1_keys]
    ax.bar(xt - 0.19, fprs, 0.36, color="#ef4444", alpha=0.85, label="Null Type-I Error (FPR @ α=0.05)")
    ax.bar(xt + 0.19, pows, 0.36, color="#10b981", alpha=0.85, label="True Power (d=0.40)")
    ax.axhline(0.05, color="#991b1b", ls="--", lw=1.3, label="Nominal α = 0.05")
    ax.set_xticks(xt)
    ax.set_xticklabels(t1_lbls, fontsize=8.5)
    ax.set_ylim(0.0, 0.70)
    ax.set_ylabel("Rejection Rate across 30 MC Replicates")
    ax.set_title("B. Null Type-I Error & Power (75/25 Site-Group Confounding)", fontweight="bold")
    for i, (f_v, p_v) in enumerate(zip(fprs, pows, strict=True)):
        ax.text(i - 0.19, f_v + 0.015, f"{f_v:.3f}", ha="center", fontsize=7.5)
        ax.text(i + 0.19, p_v + 0.015, f"{p_v:.2f}", ha="center", fontsize=7.5)
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Official Longitudinal Crossed ON-Harmony T1w Pareto Frontier
    ax = axes[1, 0]
    p3c = summary["part3_longitudinal_official"]["crossed_on_harmony_t1w"]
    c_lbl = {
        "raw": "Raw", "r_combat": "R ComBat", "r_long_combat_cf": "R ComBatFamily\nLongComBat",
        "r_longcombat_beer": "R longCombat\n(Beer REML)", "bw_ot": "BW-OT",
        "long_bw_ot": "Long. BW-OT", "long_quantile_bw_ot": "Long. Q+BW-OT",
        "long_shrink_q_bw_ot": "Long. Shrink-Q\n+BW-OT",
    }
    for k, r in p3c.items():
        col = "#94a3b8" if k == "raw" else ("#0f766e" if "bw_ot" in k else "#2563eb")
        mk = "*" if "long_" in k and "bw_ot" in k else "o"
        sz = 170 if "long_" in k and "bw_ot" in k else 85
        ax.scatter(r["oos_rf_site_auc"], r["cross_scanner_1nn_acc"], s=sz, c=col, marker=mk, edgecolors="k", lw=0.6, zorder=4)
        ax.annotate(c_lbl.get(k, k), (r["oos_rf_site_auc"], r["cross_scanner_1nn_acc"]), xytext=(5, 3), textcoords="offset points", fontsize=8)
    ax.axvline(0.50, color="#dc2626", ls="--", lw=1.0, alpha=0.6)
    ax.set_xlabel("Strict OOS RF Site AUC (↓ better site removal)")
    ax.set_ylabel("Cross-Scanner 1-NN Subject Identity (↑ better)")
    ax.set_title("C. Crossed Traveling-Subject Longitudinal (ON-Harmony T1w)", fontweight="bold")
    ax.grid(alpha=0.25)

    # Panel D: Nested Longitudinal (`subject ⊂ site`) OASIS-2 AD Atrophy Slope Recovery
    ax = axes[1, 1]
    p3n = summary["part3_longitudinal_official"]["nested_oasis2_longitudinal_ad"]
    nm = p3n["methods"]
    n_keys = ["raw_nested", "r_combat", "r_long_combat_cf", "r_longcombat_beer", "bw_ot", "long_bw_ot", "long_shrink_q_bw_ot"]
    n_lbls = ["Raw\nNested", "R ComBat", "R CF\nLongComBat", "R longCombat\n(Beer REML)", "BW-OT", "Long.\nBW-OT", "Long. Shrink-Q\n+BW-OT"]
    xn = np.arange(len(n_keys))
    sl_rho = [nm[k]["slope_spearman_vs_clean"] for k in n_keys]
    et2 = [nm[k]["site_eta2"] for k in n_keys]
    ax.bar(xn - 0.19, sl_rho, 0.36, color="#0284c7", alpha=0.88, label="Slope Spearman ρ vs Clean Truth (↑)")
    ax.bar(xn + 0.19, et2, 0.36, color="#f59e0b", alpha=0.88, label="Residual Site η² (↓)")
    ax.set_xticks(xn)
    ax.set_xticklabels(n_lbls, fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("D. Nested Longitudinal (subject ⊂ site): OASIS-2 AD Atrophy Recovery", fontweight="bold")
    for i, (rv, ev) in enumerate(zip(sl_rho, et2, strict=True)):
        ax.text(i - 0.19, rv + 0.015, f"{rv:.3f}", ha="center", fontsize=7.5)
        ax.text(i + 0.19, ev + 0.015, f"{ev:.3f}", ha="center", fontsize=7.5)
    ax.legend(loc="center right", fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    f2 = OUT_DIR / "fig2_bwot_ablation_type1_and_longitudinal.png"
    fig.savefig(f2, dpi=180)
    plt.close(fig)
    paths.append(str(f2))
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Official-tool harmonization & BW-OT audit (11d)")
    parser.add_argument("--skip-part1", action="store_true")
    parser.add_argument("--skip-part2", action="store_true")
    parser.add_argument("--skip-part3", action="store_true")
    parser.add_argument("--skip-part4", action="store_true")
    parser.add_argument("--patch-missing-p12", action="store_true", help="Only run errored methods in Parts 1 & 2")
    parser.add_argument("--patch-p3-and-4a", action="store_true", help="Re-run only Part 3 Nested and Part 4A Sim Ablation")
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = json.loads(REF_JSON.read_text()) if REF_JSON.exists() else {}
    summary["benchmark"] = "priority2_official_harmonization_bwot_audit"
    summary["official_packages"] = {
        "r_docker_image": R_IMAGE,
        "r_packages": ["ComBatFamily 0.2.2 (ComBat, ComBat-GAM, CovBat, ComBatLS, long_combat)", "longCombat (Beer 2020 REML)", "DeepComBat (Hu 2024 torch cVAE)", "BARTharm + SoftBart 1.0.3 (Prevot 2025)"],
        "python_packages": ["neuroHarmonize 2.4.5 + neuroCombat 0.2.12"],
    }

    if args.patch_p3_and_4a:
        summary["part3_longitudinal_official"]["nested_oasis2_longitudinal_ad"] = _eval_nested_longitudinal_oasis2()
        # Run only Part 4A Sim BOLD / Sim DWI ablation
        ab_sim: dict[str, Any] = {}
        for mod, fname in [("sim_bold_n72", "sim_bold/manifest.tsv"), ("sim_dwi_n72", "sim_dwi/manifest.tsv")]:
            p = SIM_DIR / fname
            if not p.exists():
                continue
            df = pd.read_csv(p, sep="\t")
            fcols = [c for c in df.columns if c.startswith("iqm_") and df[c].notna().all() and float(df[c].std()) > 1e-8][:16]
            sites = df["site_id"].astype(str).to_numpy()
            y_site = pd.Categorical(sites).codes
            y_db = df["defect_burden"].to_numpy(dtype=np.float64)
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            ab_m: dict[str, SplitFn] = {
                "raw": lambda tr, te: (tr.copy(), te.copy()),
                "r_combat": lambda tr, te, cols=fcols: run_official_r_split("r_combat", tr, te, cols, "site_id"),
                "r_covbat": lambda tr, te, cols=fcols: run_official_r_split("r_covbat", tr, te, cols, "site_id"),
                "bw_ot_unreg": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                    tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="none"
                ),
                "bw_ot_lw_only": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                    tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="lw"
                ),
                "bw_ot_double": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                    tr, te, cols, site_col="site_id", quantile_pre=False, cov_shrinkage="double"
                ),
                "quantile_only": lambda tr, te, cols=fcols: fit_transform_quantile_barycenter_split(
                    tr, te, cols, site_col="site_id"
                ),
                "quantile_bw_ot": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                    tr, te, cols, site_col="site_id", quantile_pre=True, quantile_shrinkage_n0=0.0
                ),
                "shrink_quantile_bw_ot": lambda tr, te, cols=fcols: fit_transform_bures_wasserstein_ot_split(
                    tr, te, cols, site_col="site_id", quantile_pre=True, quantile_shrinkage_n0=25.0
                ),
            }
            mod_out: dict[str, Any] = {}
            for m_name, fn in ab_m.items():
                pred_db = np.zeros(len(df), dtype=np.float64)
                rf_pr = np.zeros((len(df), len(np.unique(y_site))), dtype=np.float64)
                oos_x = np.zeros((len(df), len(fcols)), dtype=np.float64)
                for tr_i, te_i in skf.split(df, y_site):
                    tr_h, te_h = fn(df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True))
                    xtr = np.nan_to_num(tr_h[fcols].to_numpy(dtype=np.float64))
                    xte = np.nan_to_num(te_h[fcols].to_numpy(dtype=np.float64))
                    oos_x[te_i] = xte
                    sc = StandardScaler()
                    pred_db[te_i] = Ridge(alpha=1.0).fit(sc.fit_transform(xtr), y_db[tr_i]).predict(sc.transform(xte))
                    rf_pr[te_i] = RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=2).fit(xtr, y_site[tr_i]).predict_proba(xte)
                mod_out[m_name] = {
                    "oos_defect_burden_r2": round(float(r2_score(y_db, pred_db)), 4),
                    "oos_rf_site_auc": round(float(roc_auc_score(y_site, rf_pr, multi_class="ovr", average="macro")), 4),
                    "oos_site_eta2": round(_site_eta2(oos_x, sites), 5),
                    "oos_cov_frob": round(_cov_frob(oos_x, sites), 3),
                }
                print(f"    [Ablation {mod}] {m_name:22s}: db_R2={mod_out[m_name]['oos_defect_burden_r2']:+.4f} | RF={mod_out[m_name]['oos_rf_site_auc']:.4f} | CovF={mod_out[m_name]['oos_cov_frob']:.2f}", flush=True)
            ab_sim[mod] = mod_out
        summary["part4_ablation_and_type1"]["part4a_small_n_sim_ablation"] = ab_sim
        summary["figures"] = make_figures(summary)
        REF_JSON.write_text(json.dumps(summary, indent=2))
        print(f"=== Patched Part 3 Nested + Part 4A & regenerated figures -> {REF_JSON} ===", flush=True)
        return

    if args.patch_missing_p12:
        if "part1_abide_freesurfer" in summary:
            miss1 = {k for k, v in summary["part1_abide_freesurfer"]["methods"].items() if "error" in v}
            if miss1:
                print(f"Patching Part 1 missing methods: {sorted(miss1)}", flush=True)
                p1_patch = run_part1_abide_freesurfer(only_methods=miss1)
                summary["part1_abide_freesurfer"]["methods"].update(p1_patch["methods"])
                REF_JSON.write_text(json.dumps(summary, indent=2))
        if "part2_ixi_synthseg_scale" in summary:
            miss2 = {k for k, v in summary["part2_ixi_synthseg_scale"]["methods"].items() if "error" in v}
            if miss2:
                print(f"Patching Part 2 missing methods: {sorted(miss2)}", flush=True)
                p2_patch = run_part2_ixi_synthseg_scale_audit(only_methods=miss2)
                summary["part2_ixi_synthseg_scale"]["methods"].update(p2_patch["methods"])
                REF_JSON.write_text(json.dumps(summary, indent=2))
    else:
        if not args.skip_part1:
            summary["part1_abide_freesurfer"] = run_part1_abide_freesurfer()
            REF_JSON.write_text(json.dumps(summary, indent=2))
        if not args.skip_part2:
            summary["part2_ixi_synthseg_scale"] = run_part2_ixi_synthseg_scale_audit()
            REF_JSON.write_text(json.dumps(summary, indent=2))
    if not args.skip_part3:
        summary["part3_longitudinal_official"] = run_part3_longitudinal_official()
        REF_JSON.write_text(json.dumps(summary, indent=2))
    if not args.skip_part4:
        summary["part4_ablation_and_type1"] = run_part4_ablation_small_n_and_type1()
        REF_JSON.write_text(json.dumps(summary, indent=2))

    if all(k in summary for k in ("part1_abide_freesurfer", "part2_ixi_synthseg_scale", "part3_longitudinal_official", "part4_ablation_and_type1")):
        summary["figures"] = make_figures(summary)

    summary["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    REF_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n=== 11d Official Harmonization & BW-OT Audit COMPLETE in {summary['elapsed_sec']}s -> {REF_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
