"""Stage 2C Benchmark: Nonlinear QC Transfer, Prevalence-Robust Harmonization & IQMs vs. Biomarkers.

Directly resolves three empirical ambiguities surfaced by Stage 2 & Stage 2B:

1. **Experiment 1 (Follow-Up 1 — Linear vs. Nonlinear QC Models After CovBat):**
   Because `Site RF AUC` remains elevated (`0.57–0.86`) even after CovBat collapses linear
   site effects (`Site LR AUC ~ 0.11–0.21`), we test whether nonlinear QC classifiers
   (`RandomForest`—matching MRIQC's RFC—and `HistGradientBoosting`) degrade more severely
   than linear `LogisticRegression` / `Ridge` across:
   - (1A) Real MR-ART Prisma QC model -> 26 real unseen scanners (`ON-Harmony`, `SRPBS`, `SPINS`).
   - (1B) Zero-shot MR-ART -> 6 curated simulated scanners (Balanced & Prevalence-Shift).
   - (1C) Multimodal `T1w`, `bold`, `dwi` LOSO (5->1) & Single-Site (1->5) defect regression.

2. **Experiment 2 (Follow-Up 2 — Unsupervised Prevalence-Robust Harmonization):**
   Tests two zero-target-label harmonization strategies designed to resist unequal artifact
   prevalence across sites without requiring target-site QC labels:
   - `trimmed_robust`: Anchors source on labeled clean scans and each unseen target site on
     its cleanest `q=65%` interior core via unsupervised within-site robust MAD distance.
   - `iterative_pseudo_clean`: Runs 2 rounds of source-classifier-guided pseudo-clean
     anchoring (`P(clean) >= 0.50`, with safe per-site minimum floor `>= 30%`) to fit
     ComBat/CovBat strictly on clean-like scans before transforming all scans.
   Evaluated head-to-head against `raw`, `naive_pooled`, and `oracle_clean_anchored` on
   both 26 real unseen scanners and the 6-site prevalence-shift stress test.

3. **Experiment 3 (IQMs vs. Biological Biomarkers on Identical ON-Harmony Subjects):**
   Compares feature skewness and `Raw -> ComBat -> CovBat` site suppression (`ANOVA F`,
   `Site η²`, `Cov Frobenius`, `Site LR AUC`, `Site RF AUC`) across matched-dimension
   feature sets on the exact same `n=165` ON-Harmony traveling-subject cohort (8 scanners):
   `T1w` IQMs vs. `FreeSurfer` cortical thickness vs. `DTI TBSS FA` vs. `Resting-State fMRI FC`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    cohen_kappa_score,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ghibli.harmonization.audit import run_harmonization_audit
from ghibli.harmonization.combat import harmonize_combat, harmonize_covbat

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "04b_nonlinear_and_robust_qc"
DEFAULT_REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2c_nonlinear_and_robust_qc.json"
DEFAULT_DATA_ROOT = REPO_ROOT.parent / "data"


def _load_stage2b_module() -> Any:
    mod_path = REPO_ROOT / "benchmarks" / "04_cross_site_qc_transfer.py"
    spec = importlib.util.spec_from_file_location("stage2b_mod", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _make_clf(model_name: str) -> Any:
    if model_name == "lr":
        return Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")),
            ]
        )
    if model_name == "rf":
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=8,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=1,
        )
    if model_name == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            min_samples_leaf=10,
            learning_rate=0.06,
            random_state=42,
        )
    raise ValueError(f"Unknown classifier: {model_name}")


def _make_reg(model_name: str) -> Any:
    if model_name == "ridge":
        return Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=5.0))])
    if model_name == "rf":
        return RandomForestRegressor(
            n_estimators=150,
            max_depth=8,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=1,
        )
    if model_name == "hgb":
        return HistGradientBoostingRegressor(
            max_iter=120,
            max_depth=4,
            min_samples_leaf=5,
            learning_rate=0.06,
            random_state=42,
        )
    raise ValueError(f"Unknown regressor: {model_name}")


def _fit_eval_mrart_cv(
    df: pd.DataFrame,
    features: list[str],
    model_name: str,
) -> tuple[Any, dict[str, float]]:
    """5-fold subject-grouped CV on MR-ART + full-fit model."""
    X = df[features].to_numpy(dtype=np.float64)
    y = df["score"].to_numpy(dtype=int)
    groups = df["subject"].astype(str).to_numpy()
    gkf = GroupKFold(n_splits=5)
    probs = np.zeros((len(y), 3), dtype=np.float64)
    preds = np.zeros(len(y), dtype=int)
    for tr, te in gkf.split(X, y, groups):
        m = _make_clf(model_name)
        m.fit(X[tr], y[tr])
        preds[te] = m.predict(X[te])
        probs[te] = m.predict_proba(X[te])

    full_model = _make_clf(model_name)
    full_model.fit(X, y)
    metrics = {
        "cv_macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "cv_qwk": round(float(cohen_kappa_score(y, preds, weights="quadratic")), 4),
        "cv_auc_1v23": round(float(roc_auc_score((y >= 2).astype(int), 1.0 - probs[:, 0])), 4),
        "cv_auc_3v12": round(float(roc_auc_score((y == 3).astype(int), probs[:, 2])), 4),
    }
    return full_model, metrics


def _eval_target_clean_cohort(
    model: Any,
    target_df: pd.DataFrame,
    features: list[str],
) -> dict[str, Any]:
    X = target_df[features].to_numpy(dtype=np.float64)
    preds = model.predict(X)
    probs = model.predict_proba(X)
    exp_score = probs @ np.array([1.0, 2.0, 3.0])

    tmp = target_df[["site_id"]].copy()
    tmp["pred"] = preds
    tmp["exp_score"] = exp_score
    site_fprs = tmp.groupby("site_id")["pred"].apply(lambda s: float(np.mean(s >= 2)))
    site_exp = tmp.groupby("site_id")["exp_score"].mean()
    return {
        "overall_fpr_ge2": round(float(np.mean(preds >= 2)), 4),
        "overall_severe_fpr_eq3": round(float(np.mean(preds == 3)), 4),
        "mean_expected_score": round(float(np.mean(exp_score)), 4),
        "site_fpr_range": round(float(site_fprs.max() - site_fprs.min()), 4),
        "site_exp_score_sd": round(float(site_exp.std(ddof=1)) if len(site_exp) > 1 else 0.0, 4),
    }


def _eval_sim_transfer(
    model: Any,
    sim_df: pd.DataFrame,
    features: list[str],
) -> dict[str, Any]:
    X = sim_df[features].to_numpy(dtype=np.float64)
    y = sim_df["score"].to_numpy(dtype=int)
    preds = model.predict(X)
    probs = model.predict_proba(X)
    p_mot = 1.0 - probs[:, 0]

    clean_m = y == 1
    mot_m = y >= 2
    site_f1s: list[float] = []
    site_fprs: list[float] = []
    for _, grp in sim_df.assign(pred=preds).groupby("site_id"):
        gy = grp["score"].to_numpy(dtype=int)
        gp = grp["pred"].to_numpy(dtype=int)
        site_f1s.append(float(f1_score(gy, gp, average="macro", zero_division=0)))
        if np.any(gy == 1):
            site_fprs.append(float(np.mean(gp[gy == 1] >= 2)))
    return {
        "macro_f1": round(float(f1_score(y, preds, average="macro", zero_division=0)), 4),
        "qwk": round(float(cohen_kappa_score(y, preds, weights="quadratic")), 4),
        "auc_1v23": round(float(roc_auc_score((y >= 2).astype(int), p_mot)), 4),
        "clean_fpr": round(float(np.mean(preds[clean_m] >= 2)), 4) if np.any(clean_m) else 0.0,
        "motion_recall": round(float(np.mean(preds[mot_m] >= 2)), 4) if np.any(mot_m) else 0.0,
        "min_site_f1": round(float(min(site_f1s)), 4) if site_f1s else 0.0,
        "site_fpr_range": round(float(max(site_fprs) - min(site_fprs)), 4) if len(site_fprs) > 1 else 0.0,
    }


def _fit_transform_anchored(
    df_all: pd.DataFrame,
    features: list[str],
    anchor_mask: np.ndarray,
    method: str,
) -> pd.DataFrame:
    """Fit ComBat or CovBat strictly on `anchor_mask` rows and transport each site's shift/scale to ALL rows.

    When an anchor subset at a site is small (`n < 10`), scale estimates are shrunk toward 1.0
    so small-sample anchor variance never distorts out-of-anchor motion tails.
    """
    keep = anchor_mask.copy()
    site_counts = df_all.loc[keep, "site_id"].value_counts()
    for sid in df_all["site_id"].unique():
        if int(site_counts.get(sid, 0)) < 3:
            keep |= (df_all["site_id"] == sid).to_numpy()

    anchor_df = df_all.loc[keep].reset_index(drop=True)
    fn = harmonize_combat if method == "combat" else harmonize_covbat
    harm_anchor = fn(anchor_df, feature_cols=features, site_col="site_id", covar_cols=None)

    out = df_all.copy()
    for sid in df_all["site_id"].unique():
        m_all = (df_all["site_id"] == sid).to_numpy()
        m_anc = (anchor_df["site_id"] == sid).to_numpy()
        n_anc = int(m_anc.sum())
        X_raw_a = anchor_df.loc[m_anc, features].to_numpy(dtype=np.float64)
        X_hrm_a = harm_anchor.loc[m_anc, features].to_numpy(dtype=np.float64)
        X_raw_all = df_all.loc[m_all, features].to_numpy(dtype=np.float64)

        mu_raw = np.mean(X_raw_a, axis=0)
        mu_hrm = np.mean(X_hrm_a, axis=0)
        sd_raw = np.std(X_raw_a, axis=0)
        sd_hrm = np.std(X_hrm_a, axis=0)
        raw_scale = np.divide(
            sd_hrm,
            sd_raw,
            out=np.ones_like(sd_raw),
            where=sd_raw > 1e-6,
        )
        # Shrink scale ratio toward 1.0 on tiny anchor subsets (prevents tail distortion)
        shrink_w = min(1.0, max(0.0, (n_anc - 3.0) / 12.0))
        scale = 1.0 + shrink_w * (np.clip(raw_scale, 0.4, 2.5) - 1.0)
        out.loc[m_all, features] = (X_raw_all - mu_raw) * scale + mu_hrm
    return out


def _within_site_trimmed_anchor_mask(
    df_all: pd.DataFrame,
    features: list[str],
    source_mask: np.ndarray,
    keep_frac: float = 0.65,
) -> np.ndarray:
    """Unsupervised target anchor: keep cleanest `keep_frac` interior core per target site.

    Source batch uses its known clean labels (`score == 1`). Each unseen target batch
    uses zero labels: it computes a within-site robust median/MAD L2 outlier distance across
    features and retains the most central `keep_frac` scans (min 3 scans per site).
    """
    anchor = np.zeros(len(df_all), dtype=bool)
    anchor[source_mask] = df_all.loc[source_mask, "score"].to_numpy(dtype=int) == 1

    target_idx = np.where(~source_mask)[0]
    for _sid, grp in df_all.iloc[target_idx].groupby("site_id"):
        g_idx = grp.index.to_numpy()
        X = grp[features].to_numpy(dtype=np.float64)
        if len(g_idx) <= 3:
            anchor[g_idx] = True
            continue
        med = np.median(X, axis=0)
        mad = np.median(np.abs(X - med), axis=0)
        scale = np.where(mad > 1e-6, 1.4826 * mad, np.maximum(np.std(X, axis=0), 1e-6))
        z = (X - med) / scale
        dist = np.sqrt(np.mean(np.minimum(z**2, 25.0), axis=1))
        n_keep = max(3, int(np.ceil(keep_frac * len(g_idx))))
        best_local = np.argsort(dist)[:n_keep]
        anchor[g_idx[best_local]] = True
    return anchor


def _iterative_pseudo_clean_harmonize(
    df_all: pd.DataFrame,
    features: list[str],
    source_mask: np.ndarray,
    method: str,
    clf_name: str = "lr",
    n_rounds: int = 3,
    prob_thresh: float = 0.45,
    min_site_frac: float = 0.25,
) -> pd.DataFrame:
    """Zero-target-label iterative pseudo-clean-anchored ComBat/CovBat.

    Round 0: Run unsupervised ComBat/CovBat so within-site scan ranking is approximately aligned
    to the source classifier (high within-site AUC even under prevalence shift).
    Rounds 1..R: Score unseen target scans with the source classifier -> select each site's
    pseudo-clean anchor (`P(clean) >= prob_thresh`, falling back to at least the top
    `max(3, ceil(min_site_frac * n_site))` highest-`P(clean)` scans per site) -> fit
    ComBat/CovBat strictly on `(source Score 1 U target pseudo-clean)` and transport every
    site's learned shift/scale to ALL scans (avoiding covariate-slope extrapolation bias).
    """
    fn = harmonize_combat if method == "combat" else harmonize_covbat
    harm = fn(df_all, feature_cols=features, site_col="site_id", covar_cols=None)

    target_idx = np.where(~source_mask)[0]
    for _ in range(n_rounds):
        src_df = harm.loc[source_mask]
        clf = _make_clf(clf_name)
        clf.fit(src_df[features].to_numpy(dtype=np.float64), src_df["score"].to_numpy(dtype=int))

        probs_t = clf.predict_proba(harm.iloc[target_idx][features].to_numpy(dtype=np.float64))
        p_clean_t = pd.Series(probs_t[:, 0], index=df_all.index[target_idx])

        next_anchor = np.zeros(len(df_all), dtype=bool)
        next_anchor[source_mask] = df_all.loc[source_mask, "score"].to_numpy(dtype=int) == 1
        for _sid, grp in df_all.iloc[target_idx].groupby("site_id"):
            g_idx = grp.index.to_numpy()
            pc = p_clean_t.loc[g_idx].to_numpy()
            sel = pc >= prob_thresh
            min_k = min(len(g_idx), max(3, int(np.ceil(min_site_frac * len(g_idx)))))
            if int(sel.sum()) < min_k:
                top_local = np.argsort(-pc)[:min_k]
                next_anchor[g_idx[top_local]] = True
            else:
                next_anchor[g_idx[sel]] = True

        harm = _fit_transform_anchored(df_all, features, next_anchor, method=method)
    return harm


def run_exp1_and_exp2_real_cohorts(
    s2b: Any,
    mrart_df: pd.DataFrame,
    stage2_real_dir: Path,
    features: list[str],
) -> dict[str, Any]:
    """Run Linear vs. Nonlinear QC models + Prevalence-Robust harmonization on 26 real scanners."""
    results: dict[str, Any] = {}
    for ds_name in ("on_harmony", "srpbs", "spins"):
        t_path = stage2_real_dir / f"{ds_name}_T1w_iqms.tsv"
        if not t_path.exists():
            continue
        tdf = pd.read_csv(t_path, sep="\t")
        if ds_name == "spins":
            vc = tdf["site_id"].value_counts()
            tdf = tdf[tdf["site_id"].isin(vc[vc >= 6].index)].copy()
        tdf = tdf.dropna(subset=features).copy()
        tdf["site_id"] = f"{ds_name}_" + tdf["site_id"].astype(str)
        tdf["score"] = 1
        tdf["is_mrart"] = False
        if "scan_id" not in tdf.columns:
            tdf["scan_id"] = [f"{ds_name}_{i}" for i in range(len(tdf))]

        mdf = mrart_df.copy()
        mdf["site_id"] = "MRART_Prisma"
        mdf["is_mrart"] = True
        common_cols = ["scan_id", "subject", "site_id", "score", "is_mrart", *features]
        combined = pd.concat([mdf[common_cols], tdf[common_cols]], ignore_index=True)
        src_mask = combined["is_mrart"].to_numpy(dtype=bool)
        trimmed_anchor = _within_site_trimmed_anchor_mask(combined, features, src_mask, keep_frac=0.65)

        combined_prot = combined.copy()
        combined_prot["is_motion"] = (combined_prot["score"] >= 2).astype(float)
        stages: dict[str, pd.DataFrame] = {
            "raw": combined,
            "combat_naive_pooled": harmonize_combat(combined, feature_cols=features, site_col="site_id"),
            "covbat_naive_pooled": harmonize_covbat(combined, feature_cols=features, site_col="site_id"),
            "combat_trimmed_robust": _fit_transform_anchored(combined, features, trimmed_anchor, "combat"),
            "covbat_trimmed_robust": _fit_transform_anchored(combined, features, trimmed_anchor, "covbat"),
            "combat_iter_pseudo_clean": _iterative_pseudo_clean_harmonize(combined, features, src_mask, "combat"),
            "covbat_iter_pseudo_clean": _iterative_pseudo_clean_harmonize(combined, features, src_mask, "covbat"),
            "combat_oracle_clean": harmonize_combat(
                combined_prot, feature_cols=features, site_col="site_id", covar_cols=["is_motion"]
            ),
            "covbat_oracle_clean": harmonize_covbat(
                combined_prot, feature_cols=features, site_col="site_id", covar_cols=["is_motion"]
            ),
        }

        ds_res: dict[str, Any] = {
            "n_target_scans": int(len(tdf)),
            "n_target_sites": int(tdf["site_id"].nunique()),
            "models": {},
        }
        for model_name in ("lr", "rf", "hgb"):
            m_res: dict[str, Any] = {}
            for st_name, df_s in stages.items():
                src_s = df_s[df_s["is_mrart"]].reset_index(drop=True)
                tgt_s = df_s[~df_s["is_mrart"]].reset_index(drop=True)
                clf, cv_m = _fit_eval_mrart_cv(src_s, features, model_name=model_name)
                tgt_m = _eval_target_clean_cohort(clf, tgt_s, features)
                m_res[st_name] = {**cv_m, **tgt_m}
            ds_res["models"][model_name] = m_res
        results[ds_name] = ds_res
    return results


def run_exp1_and_exp2_sim_6sites(
    mrart_df: pd.DataFrame,
    sim_manifest_path: Path,
    features: list[str],
) -> dict[str, Any]:
    """Run Linear vs. Nonlinear QC models + Prevalence-Robust harmonization on 6 simulated sites."""
    sim_df = pd.read_csv(sim_manifest_path, sep="\t", dtype={"subject": str})
    sim_df["subject"] = sim_df["subject"].astype(str).str.strip().str.zfill(6)
    held_out_subs = set(sim_df["subject"].unique().tolist())

    # Assign clinical grade from dose_level (0.0 -> 1, 0.45 -> 2, 0.75 -> 3)
    def _grade(d: float) -> int:
        if d <= 0.05:
            return 1
        return 2 if d < 0.60 else 3

    sim_df["score"] = sim_df["dose_level"].astype(float).apply(_grade)
    train_mrart = mrart_df[~mrart_df["subject"].isin(held_out_subs)].copy()
    train_mrart["site_id"] = "MRART_Prisma"
    train_mrart["is_mrart"] = True

    sim_eval = sim_df.dropna(subset=features).copy()
    sim_eval["is_mrart"] = False
    common_cols = ["scan_id", "subject", "site_id", "score", "is_mrart", *features]

    # Build prevalence-shift subset (identical to Stage 2B Exp 2 stress test)
    skew_parts: list[pd.DataFrame] = []
    rng = np.random.default_rng(2026)
    for sid, grp in sim_eval.groupby("site_id"):
        g1 = grp[grp["score"] == 1]
        gm = grp[grp["score"] >= 2]
        if sid == "GE_15T_8ch":
            # ~89% motion
            keep_1 = g1.iloc[: max(2, len(g1) // 4)]
            skew_parts.append(pd.concat([keep_1, gm], ignore_index=True))
        elif sid == "Siemens_3T_32ch":
            # ~20% motion
            idx_m = rng.choice(len(gm), size=max(2, len(g1) // 4), replace=False)
            skew_parts.append(pd.concat([g1, gm.iloc[idx_m]], ignore_index=True))
        else:
            skew_parts.append(grp)
    sim_skew = pd.concat(skew_parts, ignore_index=True)

    out: dict[str, Any] = {
        "n_mrart_train": int(len(train_mrart)),
        "n_sim_balanced": int(len(sim_eval)),
        "n_sim_prevalence_shift": int(len(sim_skew)),
        "regimes": {},
    }

    for reg_name, tgt_df in (("balanced", sim_eval), ("prevalence_shift", sim_skew)):
        combined = pd.concat([train_mrart[common_cols], tgt_df[common_cols]], ignore_index=True)
        src_mask = combined["is_mrart"].to_numpy(dtype=bool)
        trimmed_anchor = _within_site_trimmed_anchor_mask(combined, features, src_mask, keep_frac=0.65)

        oracle_anchor = combined["score"].to_numpy(dtype=int) == 1
        stages: dict[str, pd.DataFrame] = {
            "raw": combined,
            "combat_unsupervised": harmonize_combat(combined, feature_cols=features, site_col="site_id"),
            "covbat_unsupervised": harmonize_covbat(combined, feature_cols=features, site_col="site_id"),
            "combat_trimmed_robust": _fit_transform_anchored(combined, features, trimmed_anchor, "combat"),
            "covbat_trimmed_robust": _fit_transform_anchored(combined, features, trimmed_anchor, "covbat"),
            "combat_iter_pseudo_clean": _iterative_pseudo_clean_harmonize(combined, features, src_mask, "combat"),
            "covbat_iter_pseudo_clean": _iterative_pseudo_clean_harmonize(combined, features, src_mask, "covbat"),
            "combat_oracle_clean": _fit_transform_anchored(combined, features, oracle_anchor, "combat"),
            "covbat_oracle_clean": _fit_transform_anchored(combined, features, oracle_anchor, "covbat"),
        }

        reg_res: dict[str, Any] = {}
        for model_name in ("lr", "rf", "hgb"):
            m_res: dict[str, Any] = {}
            for st_name, df_s in stages.items():
                src_s = df_s[df_s["is_mrart"]].reset_index(drop=True)
                tgt_s = df_s[~df_s["is_mrart"]].reset_index(drop=True)
                clf = _make_clf(model_name)
                clf.fit(src_s[features].to_numpy(dtype=np.float64), src_s["score"].to_numpy(dtype=int))
                m_res[st_name] = _eval_sim_transfer(clf, tgt_s, features)
            reg_res[model_name] = m_res
        out["regimes"][reg_name] = reg_res
    return out


def run_exp1c_multimodal_loso_regressors(
    stage2_sim_dir: Path,
) -> dict[str, Any]:
    """Compare Ridge vs. RandomForest vs. HistGradientBoosting on multimodal LOSO & Single-Site R²."""
    feats_by_mod = {
        "T1w": [
            "iqm_cjv", "iqm_cnr", "iqm_efc", "iqm_fwhm_avg", "iqm_inu_range",
            "iqm_snr_wm", "iqm_snr_total", "iqm_snrd_total", "iqm_wm2max",
            "iqm_summary_bg_mean", "iqm_summary_bg_stdv", "iqm_qi1", "iqm_qi2",
        ],
        "bold": [
            "iqm_snr", "iqm_efc", "iqm_fber", "iqm_fwhm_avg", "iqm_gsr_x",
            "iqm_gsr_y", "iqm_tsnr", "iqm_dvars_nstd", "iqm_dvars_std",
            "iqm_fd_mean", "iqm_aqi", "iqm_aor", "iqm_global_signal_cv",
        ],
        "dwi": [
            "iqm_raw_neighbor_corr", "iqm_raw_num_bad_slices", "iqm_raw_coherence_index",
            "iqm_raw_b0_snr", "iqm_snr_shell_high", "iqm_piesno_sigma",
            "iqm_efc_b0", "iqm_gsr_x_b0", "iqm_gsr_y_b0", "iqm_fwhm_avg_b0", "iqm_mean_fd",
        ],
    }

    out: dict[str, Any] = {}
    for mod, cand_feats in feats_by_mod.items():
        mp = stage2_sim_dir / f"sim_{mod}" / "manifest.tsv"
        if not mp.exists():
            continue
        df = pd.read_csv(mp, sep="\t")
        feats = [f for f in cand_feats if f in df.columns]
        df = df.dropna(subset=[*feats, "defect_burden"]).reset_index(drop=True)
        sites = sorted(df["site_id"].astype(str).unique().tolist())

        stages = {
            "raw": df,
            "combat_unsupervised": harmonize_combat(df, feature_cols=feats, site_col="site_id"),
            "covbat_unsupervised": harmonize_covbat(df, feature_cols=feats, site_col="site_id"),
        }

        mod_res: dict[str, Any] = {"n_scans": int(len(df)), "models": {}}
        for reg_name in ("ridge", "rf", "hgb"):
            r_res: dict[str, Any] = {}
            for st_name, df_s in stages.items():
                X = df_s[feats].to_numpy(dtype=np.float64)
                y = df_s["defect_burden"].to_numpy(dtype=np.float64)
                s_arr = df_s["site_id"].astype(str).to_numpy()

                loso_r2s: list[float] = []
                loso_maes: list[float] = []
                single_r2s: list[float] = []
                for sid in sites:
                    te = s_arr == sid
                    tr = ~te
                    m = _make_reg(reg_name)
                    m.fit(X[tr], y[tr])
                    p = m.predict(X[te])
                    loso_r2s.append(float(r2_score(y[te], p)))
                    loso_maes.append(float(mean_absolute_error(y[te], p)))

                    m_s = _make_reg(reg_name)
                    m_s.fit(X[te], y[te])
                    p_s = m_s.predict(X[tr])
                    single_r2s.append(float(r2_score(y[tr], p_s)))

                r_res[st_name] = {
                    "loso_mean_r2": round(float(np.mean(loso_r2s)), 4),
                    "loso_worst_site_r2": round(float(np.min(loso_r2s)), 4),
                    "loso_mae": round(float(np.mean(loso_maes)), 4),
                    "single_site_mean_r2": round(float(np.mean(single_r2s)), 4),
                }
            mod_res["models"][reg_name] = r_res
        out[mod] = mod_res
    return out


def run_exp3_iqms_vs_biomarkers_on_harmony(
    stage2_real_dir: Path,
    on_harmony_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Compare ComBat/CovBat reliability on IQMs vs. biological biomarkers (exact same 165 scans)."""
    idp_csv = on_harmony_dir / "all_idps.csv"
    t1_tsv = stage2_real_dir / "on_harmony_T1w_iqms.tsv"
    if not idp_csv.exists() or not t1_tsv.exists():
        return {}

    idps = pd.read_csv(idp_csv)
    t1_iqm = pd.read_csv(t1_tsv, sep="\t")

    # Select matched-dimensionality (~18-20 features) biological domains from all_idps.csv
    thick_cols = sorted([c for c in idps.columns if "ThickAvg" in c])[:20]
    fa_cols = sorted([c for c in idps.columns if c.startswith("dMRI_TBSS_FA_")])[:20]
    fc_all = [c for c in idps.columns if c.startswith("rfMRI_d25_fullcorr_")]
    # Pick top 20 highest-variance resting-state FC edges (avoiding near-zero edges)
    fc_vars = idps[fc_all].var(numeric_only=True).dropna().sort_values(ascending=False)
    fc_cols = list(fc_vars.index[:20])

    iqm_cols = [
        c for c in [
            "iqm_cjv", "iqm_cnr", "iqm_efc", "iqm_fber", "iqm_fwhm_avg",
            "iqm_inu_med", "iqm_inu_range", "iqm_snr_wm", "iqm_snr_gm",
            "iqm_snr_total", "iqm_snrd_total", "iqm_wm2max",
            "iqm_summary_bg_mean", "iqm_summary_bg_stdv", "iqm_qi1", "iqm_qi2",
        ] if c in t1_iqm.columns
    ]

    domains: list[tuple[str, pd.DataFrame, list[str], str]] = [
        ("T1w_IQMs_ghibli", t1_iqm.rename(columns={"site_id": "site_id"}), iqm_cols, "T1w"),
        ("FreeSurfer_Cortical_Thickness", idps.rename(columns={"scanner_code": "site_id"}), thick_cols, "T1w"),
        ("DTI_TBSS_FA", idps.rename(columns={"scanner_code": "site_id"}), fa_cols, "dwi"),
        ("RestingState_fMRI_FC_d25", idps.rename(columns={"scanner_code": "site_id"}), fc_cols, "bold"),
    ]

    out: dict[str, Any] = {}
    for name, raw_df, cols, mod_tag in domains:
        sub = raw_df[["subject", "site_id", *cols]].copy()
        for c in cols:
            sub[c] = pd.to_numeric(sub[c], errors="coerce")
        sub = sub.dropna(subset=cols).reset_index(drop=True)
        sub["scan_id"] = [f"{name}_{i:04d}" for i in range(len(sub))]
        sub["modality"] = mod_tag

        # Prefix with iqm_ so run_harmonization_audit recognizes them cleanly
        rename_map = {c: (c if c.startswith("iqm_") else f"iqm_{c}") for c in cols}
        sub = sub.rename(columns=rename_map)
        audit_cols = [rename_map[c] for c in cols]

        # Distribution non-Gaussianity (mean |skewness| & |excess kurtosis|)
        X = sub[audit_cols].to_numpy(dtype=np.float64)
        abs_skew = float(np.mean(np.abs(stats.skew(X, axis=0, nan_policy="omit"))))
        abs_kurt = float(np.mean(np.abs(stats.kurtosis(X, axis=0, nan_policy="omit"))))

        audit = run_harmonization_audit(
            sub[["scan_id", "subject", "modality", "site_id", *audit_cols]],
            out_dir=out_dir / f"audit_domain_{name}",
            modality=mod_tag,
            backend="auto",
        )
        rep = audit.report
        out[name] = {
            "n_scans": int(len(sub)),
            "n_sites": int(sub["site_id"].nunique()),
            "n_features": int(len(audit_cols)),
            "mean_abs_skewness": round(abs_skew, 3),
            "mean_abs_excess_kurtosis": round(abs_kurt, 3),
            "raw": rep["raw"],
            "combat": rep["combat"],
            "covbat": rep["covbat"],
        }
    return out


def _plot_figures(summary: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # Figure 1: Linear vs. Nonlinear QC models (Exp 1A real FPR + Exp 1B 6-site F1 + Exp 1C LOSO R²)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    models = ["lr", "rf", "hgb"]
    m_labels = ["Logistic / Ridge\n(Linear)", "Random Forest\n(Nonlinear)", "HistGradBoost\n(Nonlinear)"]
    x = np.arange(len(models))
    w = 0.25

    # Panel A: Mean Clean FPR across 3 real unseen cohorts (oracle clean-anchored)
    ax = axes[0]
    real_res = summary["exp1_exp2_real_26scanners"]
    for i, (st, lbl, clr) in enumerate([
        ("raw", "Raw", "#d62728"),
        ("combat_oracle_clean", "ComBat (Clean-Anch)", "#1f77b4"),
        ("covbat_oracle_clean", "CovBat (Clean-Anch)", "#2ca02c"),
    ]):
        vals = [
            float(np.mean([real_res[ds]["models"][m][st]["overall_fpr_ge2"] for ds in real_res]))
            for m in models
        ]
        ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Mean Clean FPR (≥2) across 26 Real Scanners")
    ax.set_title("A. Real Unseen Scanners (Clean FPR ↓)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exp 1B Zero-Shot 6-site Macro-F1 (Balanced)
    ax = axes[1]
    sim_bal = summary["exp1_exp2_sim_6sites"]["regimes"]["balanced"]
    for i, (st, lbl, clr) in enumerate([
        ("raw", "Raw", "#d62728"),
        ("combat_unsupervised", "ComBat (Unsup)", "#1f77b4"),
        ("covbat_unsupervised", "CovBat (Unsup)", "#2ca02c"),
    ]):
        vals = [sim_bal[m][st]["macro_f1"] for m in models]
        ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Zero-Shot Macro-F1 (6 Curated Sites)")
    ax.set_title("B. Zero-Shot MR-ART -> 6 Sites (F1 ↑)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 1C T1w LOSO (5->1) Defect Burden R²
    ax = axes[2]
    loso_t1 = summary["exp1c_multimodal_loso"]["T1w"]["models"]
    reg_keys = ["ridge", "rf", "hgb"]
    for i, (st, lbl, clr) in enumerate([
        ("raw", "Raw", "#d62728"),
        ("combat_unsupervised", "ComBat (Unsup)", "#1f77b4"),
        ("covbat_unsupervised", "CovBat (Unsup)", "#2ca02c"),
    ]):
        vals = [loso_t1[r][st]["loso_mean_r2"] for r in reg_keys]
        ax.bar(x + (i - 1) * w, vals, w, label=lbl, color=clr, alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(m_labels, fontsize=8.5)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("T1w LOSO (5→1) Defect Burden R²")
    ax.set_title("C. Out-of-Site T1w Regression (R² ↑)", fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Stage 2C Exp 1: Linear vs. Nonlinear Automated QC Models Under ComBat & CovBat", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p1 = fig_dir / "fig1_linear_vs_nonlinear_qc.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    paths["fig1"] = str(p1)

    # Figure 2: Prevalence-Robust Zero-Target-Label Harmonization (Exp 2)
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))
    stages_order = [
        ("raw", "Raw"),
        ("combat_naive_pooled", "ComBat\nNaive"),
        ("combat_trimmed_robust", "ComBat\nTrimmed"),
        ("combat_iter_pseudo_clean", "ComBat\nIter-Clean"),
        ("covbat_iter_pseudo_clean", "CovBat\nIter-Clean"),
        ("combat_oracle_clean", "ComBat\nOracle"),
    ]
    # Panel A: 26 Real Unseen Scanners Clean FPR (LR)
    ax = axes[0]
    xs = np.arange(len(stages_order))
    w2 = 0.25
    for idx, (ds, ds_lbl, clr) in enumerate([
        ("on_harmony", "ON-Harmony (8 sites)", "#1f77b4"),
        ("srpbs", "SRPBS (12 sites)", "#ff7f0e"),
        ("spins", "SPINS (4 sites)", "#2ca02c"),
    ]):
        vals = [real_res[ds]["models"]["lr"][st]["overall_fpr_ge2"] for st, _ in stages_order]
        ax.bar(xs + (idx - 1) * w2, vals, w2, label=ds_lbl, color=clr, alpha=0.88)
    ax.set_xticks(xs)
    ax.set_xticklabels([lbl for _, lbl in stages_order], fontsize=8)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Clean False-Positive Rate (≥2, ↓ better)")
    ax.set_title("A. Real Unseen Scanners (Zero Target Labels)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 6-Site Prevalence-Shift Stress Test (Macro-F1, Min-Site F1, Site FPR Range)
    ax = axes[1]
    sim_skew = summary["exp1_exp2_sim_6sites"]["regimes"]["prevalence_shift"]["lr"]
    sim_stages = [
        ("raw", "Raw"),
        ("combat_unsupervised", "ComBat\nUnsup"),
        ("covbat_unsupervised", "CovBat\nUnsup"),
        ("combat_trimmed_robust", "ComBat\nTrimmed"),
        ("combat_iter_pseudo_clean", "ComBat\nIter-Clean"),
        ("covbat_iter_pseudo_clean", "CovBat\nIter-Clean"),
        ("combat_oracle_clean", "ComBat\nOracle"),
    ]
    xs2 = np.arange(len(sim_stages))
    ax.bar(xs2 - w2, [sim_skew[s]["macro_f1"] for s, _ in sim_stages], w2, label="Macro-F1 (↑)", color="#1f77b4")
    ax.bar(xs2, [sim_skew[s]["min_site_f1"] for s, _ in sim_stages], w2, label="Worst-Site F1 (↑)", color="#2ca02c")
    ax.bar(xs2 + w2, [sim_skew[s]["site_fpr_range"] for s, _ in sim_stages], w2, label="Site FPR Range (↓)", color="#d62728")
    ax.set_xticks(xs2)
    ax.set_xticklabels([lbl for _, lbl in sim_stages], fontsize=7.8)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score / Disparity")
    ax.set_title("B. 6-Site Prevalence-Shift Stress Test (89% vs 20% Motion)", fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Stage 2C Exp 2: Unsupervised Trimmed & Iterative Pseudo-Clean Harmonization", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p2 = fig_dir / "fig2_robust_prevalence_harmonization.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    paths["fig2"] = str(p2)

    # Figure 3: ON-Harmony IQMs vs. Classical Biological Biomarkers (Exp 3)
    exp3 = summary.get("exp3_iqms_vs_biomarkers", {})
    if exp3:
        doms = list(exp3.keys())
        d_labels = [d.replace("_", "\n") for d in doms]
        fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
        xd = np.arange(len(doms))

        # Skewness
        axes[0].bar(xd, [exp3[d]["mean_abs_skewness"] for d in doms], color=["#d62728", "#1f77b4", "#2ca02c", "#9467bd"])
        axes[0].set_xticks(xd)
        axes[0].set_xticklabels(d_labels, fontsize=8)
        axes[0].set_ylabel("Mean |Skewness|")
        axes[0].set_title("A. Distribution Non-Gaussianity", fontweight="bold")
        axes[0].grid(axis="y", alpha=0.25)

        # Raw vs CovBat Site LR AUC & RF AUC
        axes[1].bar(xd - 0.25, [exp3[d]["raw"]["site_rf_auc"] for d in doms], 0.25, label="Raw RF AUC", color="#d62728")
        axes[1].bar(xd, [exp3[d]["combat"]["site_rf_auc"] for d in doms], 0.25, label="ComBat RF AUC", color="#1f77b4")
        axes[1].bar(xd + 0.25, [exp3[d]["covbat"]["site_rf_auc"] for d in doms], 0.25, label="CovBat RF AUC", color="#2ca02c")
        axes[1].axhline(0.5, color="black", ls="--", lw=1, alpha=0.6)
        axes[1].set_xticks(xd)
        axes[1].set_xticklabels(d_labels, fontsize=8)
        axes[1].set_ylim(0, 1.08)
        axes[1].set_ylabel("Nonlinear Site Decoder RF AUC")
        axes[1].set_title("B. Residual Nonlinear Site Signature", fontweight="bold")
        axes[1].legend(fontsize=7.5)
        axes[1].grid(axis="y", alpha=0.25)

        # Raw vs ComBat vs CovBat Cov Frobenius
        axes[2].bar(xd - 0.25, [exp3[d]["raw"]["covariance_frobenius_dist"] for d in doms], 0.25, label="Raw", color="#d62728")
        axes[2].bar(xd, [exp3[d]["combat"]["covariance_frobenius_dist"] for d in doms], 0.25, label="ComBat", color="#1f77b4")
        axes[2].bar(xd + 0.25, [exp3[d]["covbat"]["covariance_frobenius_dist"] for d in doms], 0.25, label="CovBat", color="#2ca02c")
        axes[2].set_xticks(xd)
        axes[2].set_xticklabels(d_labels, fontsize=8)
        axes[2].set_ylabel("Mean Inter-Site Covariance Frobenius")
        axes[2].set_title("C. Covariance Alignment", fontweight="bold")
        axes[2].legend(fontsize=7.5)
        axes[2].grid(axis="y", alpha=0.25)

        fig.suptitle("Stage 2C Exp 3: IQMs vs. Biological Biomarkers on Identical ON-Harmony Scans (n=165, 8 Scanners)", fontsize=10.5, fontweight="bold")
        fig.tight_layout()
        p3 = fig_dir / "fig3_iqms_vs_biomarkers_harmonization.png"
        fig.savefig(p3, dpi=180)
        plt.close(fig)
        paths["fig3"] = str(p3)

    return paths


def _write_report_md(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Stage 2C Benchmark: Nonlinear QC Models, Prevalence-Robust Harmonization & IQMs vs. Biomarkers",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        "",
        "## Exp 1A & 2A: Real MR-ART Prisma QC Models -> 26 Real Unseen Scanners (Clean FPR ≥2)",
        "",
        "| Cohort | Model | Raw | Naive ComBat | Trimmed ComBat | Iter-Pseudo ComBat | Iter-Pseudo CovBat | Oracle Clean ComBat | Oracle Clean CovBat |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    real_res = summary["exp1_exp2_real_26scanners"]
    for ds, dval in real_res.items():
        for m in ("lr", "rf", "hgb"):
            md = dval["models"][m]
            lines.append(
                f"| `{ds}` (n={dval['n_target_scans']}) | `{m}` | "
                f"{md['raw']['overall_fpr_ge2']:.3f} | {md['combat_naive_pooled']['overall_fpr_ge2']:.3f} | "
                f"{md['combat_trimmed_robust']['overall_fpr_ge2']:.3f} | {md['combat_iter_pseudo_clean']['overall_fpr_ge2']:.3f} | "
                f"{md['covbat_iter_pseudo_clean']['overall_fpr_ge2']:.3f} | {md['combat_oracle_clean']['overall_fpr_ge2']:.3f} | "
                f"{md['covbat_oracle_clean']['overall_fpr_ge2']:.3f} |"
            )

    lines += [
        "",
        "## Exp 1B & 2B: Zero-Shot MR-ART -> 6 Curated Simulated Scanners (Macro-F1 / Worst-Site F1 / FPR Range)",
        "",
        "| Regime | Model | Stage | Macro-F1 | QWK | Clean FPR | Motion Recall | Min Site F1 | Site FPR Range |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    sim_regs = summary["exp1_exp2_sim_6sites"]["regimes"]
    for reg in ("balanced", "prevalence_shift"):
        for m in ("lr", "rf", "hgb"):
            for st in ("raw", "combat_unsupervised", "covbat_unsupervised", "combat_trimmed_robust", "combat_iter_pseudo_clean", "covbat_iter_pseudo_clean", "combat_oracle_clean"):
                v = sim_regs[reg][m][st]
                lines.append(
                    f"| `{reg}` | `{m}` | `{st}` | {v['macro_f1']:.4f} | {v['qwk']:.4f} | "
                    f"{v['clean_fpr']:.4f} | {v['motion_recall']:.4f} | {v['min_site_f1']:.4f} | {v['site_fpr_range']:.4f} |"
                )

    lines += [
        "",
        "## Exp 1C: Multimodal Out-of-Site Defect Burden Regression (Ridge vs. RF vs. HGB)",
        "",
        "| Modality | Model | Raw LOSO R² | ComBat LOSO R² | CovBat LOSO R² | Raw Worst-Site R² | CovBat Worst-Site R² | Raw Single-Site R² | CovBat Single-Site R² |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mod, mval in summary["exp1c_multimodal_loso"].items():
        for r in ("ridge", "rf", "hgb"):
            rv = mval["models"][r]
            lines.append(
                f"| `{mod}` | `{r}` | {rv['raw']['loso_mean_r2']:.4f} | {rv['combat_unsupervised']['loso_mean_r2']:.4f} | "
                f"{rv['covbat_unsupervised']['loso_mean_r2']:.4f} | {rv['raw']['loso_worst_site_r2']:.4f} | "
                f"{rv['covbat_unsupervised']['loso_worst_site_r2']:.4f} | {rv['raw']['single_site_mean_r2']:.4f} | "
                f"{rv['covbat_unsupervised']['single_site_mean_r2']:.4f} |"
            )

    exp3 = summary.get("exp3_iqms_vs_biomarkers", {})
    if exp3:
        lines += [
            "",
            "## Exp 3: ON-Harmony IQMs vs. Classical Biological Biomarkers (n=165, 8 Scanners)",
            "",
            "| Feature Domain | Feats | Mean |Skew| | ANOVA F (Raw→ComBat→CovBat) | Raw Site η² | Cov Frob (Raw→ComBat→CovBat) | Site LR AUC (Raw→CovBat) | Site RF AUC (Raw→ComBat→CovBat) |",
            "| :--- | ---: | ---: | :--- | ---: | :--- | :--- | :--- |",
        ]
        for name, dv in exp3.items():
            lines.append(
                f"| `{name}` | {dv['n_features']} | {dv['mean_abs_skewness']:.2f} | "
                f"{dv['raw']['mean_anova_f']:.1f} → {dv['combat']['mean_anova_f']:.2f} → {dv['covbat']['mean_anova_f']:.2f} | "
                f"{dv['raw']['mean_site_eta2']:.3f} | "
                f"{dv['raw']['covariance_frobenius_dist']:.2f} → {dv['combat']['covariance_frobenius_dist']:.2f} → {dv['covbat']['covariance_frobenius_dist']:.2f} | "
                f"{dv['raw']['site_linear_auc']:.3f} → {dv['covbat']['site_linear_auc']:.3f} | "
                f"{dv['raw']['site_rf_auc']:.3f} → {dv['combat']['site_rf_auc']:.3f} → {dv['covbat']['site_rf_auc']:.3f} |"
            )

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2C: Nonlinear QC, robust harmonization & IQMs vs. biomarkers.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--write-reference-json", type=Path, default=DEFAULT_REF_JSON)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    s2b = _load_stage2b_module()

    mrart_iqms_tsv = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "ghibli_iqms.tsv"
    mrart_scores_tsv = DEFAULT_DATA_ROOT / "mrart" / "derivatives" / "scores.tsv"
    stage2_real_dir = REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance"
    stage2_sim_dir = REPO_ROOT / "benchmark_output" / "03_harmonization_benchmark"
    sim_mrart_manifest = REPO_ROOT / "benchmark_output" / "04_cross_site_qc_transfer" / "sim_mrart_6sites" / "manifest.tsv"

    mrart_df = s2b._load_mrart_labeled(mrart_iqms_tsv, mrart_scores_tsv)
    features = [f for f in s2b.SHARED_T1_FEATURES if f in mrart_df.columns]
    mrart_df = mrart_df.dropna(subset=features).reset_index(drop=True)

    print("[Exp 1A & 2A] Linear vs. Nonlinear QC & Robust Harmonization on 26 real unseen scanners...", flush=True)
    exp_real = run_exp1_and_exp2_real_cohorts(s2b, mrart_df, stage2_real_dir, features)

    print("[Exp 1B & 2B] Zero-Shot MR-ART -> 6 simulated sites (Balanced & Prevalence-Shift)...", flush=True)
    exp_sim = run_exp1_and_exp2_sim_6sites(mrart_df, sim_mrart_manifest, features)

    print("[Exp 1C] Multimodal LOSO & Single-Site Ridge vs. RF vs. HGB...", flush=True)
    exp_loso = run_exp1c_multimodal_loso_regressors(stage2_sim_dir)

    print("[Exp 3] ON-Harmony IQMs vs. FreeSurfer / DTI FA / Resting-State fMRI FC...", flush=True)
    exp_bio = run_exp3_iqms_vs_biomarkers_on_harmony(
        stage2_real_dir, DEFAULT_DATA_ROOT / "on_harmony", args.out_dir
    )

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "t1w_features": features,
        "exp1_exp2_real_26scanners": exp_real,
        "exp1_exp2_sim_6sites": exp_sim,
        "exp1c_multimodal_loso": exp_loso,
        "exp3_iqms_vs_biomarkers": exp_bio,
    }

    fig_paths = _plot_figures(summary, args.out_dir / "figures")
    summary["figures"] = {k: Path(v).name for k, v in fig_paths.items()}

    out_json = args.out_dir / "stage2c_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.write_reference_json.parent.mkdir(parents=True, exist_ok=True)
    args.write_reference_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report_md(summary, args.out_dir / "report.md")
    print(f"Wrote Stage 2C benchmark -> {out_json} and {args.write_reference_json}", flush=True)


if __name__ == "__main__":
    main()
