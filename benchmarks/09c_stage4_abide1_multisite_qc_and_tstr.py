"""Stage 4C: ABIDE-I (n~1,100, 17 sites, Esteban et al. 2017 Human QC Ratings) Multi-Site Audit.

Large-scale real-data validation across 17 international sites and 3 expert human QC raters:
  - Part A: 17-site ghibli <-> Official MRIQC IQM alignment + univariate human-fail AUC for both
    core MRIQC-aligned IQMs and the newly added CAT12/MRQy/rPVE/GSR/Gibbs/Clip blind IQMs.
  - Part B: 17-site harmonization scaling (Raw, ComBat, CovBat, W-BLR, W-BLR+CovBat, optional HBR)
    under both pooled and strict in-fold 5-fold OOS CV preserving Age + Sex.
  - Part C: Leave-One-Site-Out (LOSO) real human QC classification (Esteban et al. 2017 benchmark),
    directly comparing Official MRIQC vs. ghibli Core-19 vs. ghibli Expanded-31 (quantifying the
    real-world predictive gain of the new blind IQM additions).
  - Part D: Zero-Shot TSTR transfer from synthetic `ON-Harmony Clean + ghibli` artifacts onto all
    ~1,100 real 17-site ABIDE-I scans predicting expert human QC fail ratings.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ghibli.harmonization.combat import (
    fit_transform_combat_split,
    fit_transform_covbat_split,
    harmonize_combat,
    harmonize_covbat,
)
from ghibli.harmonization.normative import (
    fit_transform_wblr_covbat_split,
    harmonize_pcntoolkit,
    harmonize_pcntoolkit_hbr,
    harmonize_wblr_covbat,
    transfer_normative_zscores,
)
from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.structural import extract_structural_iqms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ABIDE_DIR = Path("/media/data/qc-studio/data/external_cohorts/abide1")
MANIFEST_PATH = ABIDE_DIR / "abide1_manifest.tsv"
MRIQC_PATH = ABIDE_DIR / "abide_mriqc_ratings.tsv"
ONH_SYNTH_CACHE = Path("benchmark_output/06_tstr_mriqc_realism/onh_clean_tstr_synth.tsv")
MRART_MERGED = Path("benchmark_output/01_mriqc_alignment_v2/merged_alignment.tsv")
OUT_DIR = Path("benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr")
REF_JSON = Path("benchmarks/references/stage4_abide1_multisite_qc.json")

# Mapping (ghibli_col, official_mriqc_col)
MRIQC_OVERLAP_PAIRS = [
    ("iqm_cjv", "cjv"),
    ("iqm_cnr", "cnr"),
    ("iqm_efc", "efc"),
    ("iqm_fber", "fber"),
    ("iqm_fwhm_avg", "fwhm_avg"),
    ("iqm_fwhm_x", "fwhm_x"),
    ("iqm_fwhm_y", "fwhm_y"),
    ("iqm_fwhm_z", "fwhm_z"),
    ("iqm_inu_med", "inu_med"),
    ("iqm_inu_range", "inu_range"),
    ("iqm_qi1", "qi_1"),
    ("iqm_qi2", "qi_2"),
    ("iqm_snr_csf", "snr_csf"),
    ("iqm_snr_gm", "snr_gm"),
    ("iqm_snr_wm", "snr_wm"),
    ("iqm_snr_total", "snr_total"),
    ("iqm_snrd_total", "snrd_total"),
    ("iqm_wm2max", "wm2max"),
]

CORE_19 = [p[0] for p in MRIQC_OVERLAP_PAIRS] + ["iqm_summary_fg_mean"]

NEW_12 = [
    "iqm_gsr_x",
    "iqm_gsr_y",
    "iqm_rpve_wm",
    "iqm_rpve_gm",
    "iqm_rpve_csf",
    "iqm_cat_ncr",
    "iqm_cat_icr",
    "iqm_cat_res",
    "iqm_laplacian_var",
    "iqm_tenengrad",
    "iqm_intensity_clip_fraction",
    "iqm_gibbs_ringing_index",
]

EXPANDED_31 = CORE_19 + NEW_12


def _worker_extract_abide(row_dict: dict[str, Any]) -> dict[str, Any] | None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    p = Path(str(row_dict["nifti_path"]))
    if not p.exists():
        return None
    try:
        img = nib.load(str(p))
        data, affine, zooms = canonicalize_to_ras(img)
        vol = data[..., 0] if data.ndim == 4 else data
        iqms = extract_structural_iqms(vol, zooms=zooms, affine=affine, modality="T1w", device="cpu")
        out = dict(row_dict)
        for k, v in iqms.items():
            out[f"iqm_{k}"] = float(v)
        return out
    except Exception as exc:
        print(f"[ABIDE-I WARN] Failed {p.name}: {exc}", flush=True)
        return None


def _site_eta2(x: np.ndarray, sites: np.ndarray) -> float:
    gm = float(np.mean(x))
    ss_tot = float(np.sum((x - gm) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_bet = 0.0
    for s in np.unique(sites):
        xs = x[sites == s]
        ss_bet += xs.size * (float(np.mean(xs)) - gm) ** 2
    return float(ss_bet / ss_tot)


def _rf_site_auc(x: np.ndarray, sites: np.ndarray, seed: int = 42) -> float:
    uniq, y = np.unique(sites, return_inverse=True)
    counts = np.bincount(y)
    keep_cls = np.where(counts >= 5)[0]
    mask = np.isin(y, keep_cls)
    xm = x[mask]
    _, ym = np.unique(y[mask], return_inverse=True)
    if np.unique(ym).size < 2:
        return 0.5
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = np.zeros((len(ym), np.unique(ym).size), dtype=np.float64)
    for tr, te in skf.split(xm, ym):
        clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
        clf.fit(xm[tr], ym[tr])
        probs[te] = clf.predict_proba(xm[te])
    return float(roc_auc_score(ym, probs, multi_class="ovr", average="macro"))


def _audit_iqm_matrix(x: np.ndarray, sites: np.ndarray) -> dict[str, Any]:
    kw_sig = 0
    sw_non_norm = 0
    skews: list[float] = []
    eta2s: list[float] = []
    for j in range(x.shape[1]):
        col = x[:, j]
        groups = [col[sites == s] for s in np.unique(sites) if np.sum(sites == s) >= 5]
        try:
            p_kw = float(stats.kruskal(*groups).pvalue) if len(groups) >= 2 else 1.0
        except Exception:
            p_kw = 1.0
        if p_kw < 0.05:
            kw_sig += 1
        try:
            p_sw = float(stats.shapiro(col[:500]).pvalue)
        except Exception:
            p_sw = 1.0
        if p_sw < 0.05:
            sw_non_norm += 1
        skews.append(abs(float(stats.skew(col))))
        eta2s.append(_site_eta2(col, sites))
    return {
        "rf_site_auc": round(_rf_site_auc(x, sites), 4),
        "mean_site_eta2": round(float(np.mean(eta2s)), 5),
        "kw_sig_pct": round(100.0 * kw_sig / x.shape[1], 1),
        "mean_abs_skew": round(float(np.mean(skews)), 4),
        "shapiro_nonnormal_pct": round(100.0 * sw_non_norm / x.shape[1], 1),
    }


def _loso_human_qc(
    df: pd.DataFrame,
    cols: list[str],
    y_col: str = "human_fail",
    per_site_zscore: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Leave-One-Site-Out (LOSO) CV predicting real human QC failure across all ABIDE-I sites."""
    sub = df.dropna(subset=cols + [y_col]).copy().reset_index(drop=True)
    x_all = sub[cols].to_numpy(dtype=np.float64)
    y_all = sub[y_col].to_numpy(dtype=int)
    sites = sub["site"].to_numpy()

    if per_site_zscore:
        x_proc = np.zeros_like(x_all)
        for s in np.unique(sites):
            m = sites == s
            med = np.median(x_all[m], axis=0)
            iqr = np.percentile(x_all[m], 75.0, axis=0) - np.percentile(x_all[m], 25.0, axis=0)
            sd = np.where(iqr > 1e-6, iqr / 1.349, np.std(x_all[m], axis=0) + 1e-6)
            x_proc[m] = np.clip((x_all[m] - med) / sd, -8.0, 8.0)
        x_all = x_proc

    models = ("rf", "hgb", "lr")
    preds = {m: np.zeros(len(sub), dtype=np.float64) for m in models}
    for site in np.unique(sites):
        te = sites == site
        tr = ~te
        if np.unique(y_all[tr]).size < 2:
            continue
        x_tr, y_tr = x_all[tr], y_all[tr]
        x_te = x_all[te]

        rf = RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1
        )
        rf.fit(x_tr, y_tr)
        preds["rf"][te] = rf.predict_proba(x_te)[:, 1]

        hgb = HistGradientBoostingClassifier(
            max_iter=200, max_depth=4, learning_rate=0.05, class_weight="balanced", random_state=seed
        )
        hgb.fit(x_tr, y_tr)
        preds["hgb"][te] = hgb.predict_proba(x_te)[:, 1]

        scaler = StandardScaler()
        x_tr_s = scaler.fit_transform(x_tr)
        x_te_s = scaler.transform(x_te)
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=seed)
        lr.fit(x_tr_s, y_tr)
        preds["lr"][te] = lr.predict_proba(x_te_s)[:, 1]

    out: dict[str, Any] = {"n": int(len(sub)), "n_pos": int(y_all.sum())}
    for m in models:
        site_aucs: list[float] = []
        for s in np.unique(sites):
            ms = sites == s
            if np.unique(y_all[ms]).size == 2:
                site_aucs.append(float(roc_auc_score(y_all[ms], preds[m][ms])))
        out[m] = {
            "pooled_roc_auc": round(float(roc_auc_score(y_all, preds[m])), 4),
            "pooled_pr_auc": round(float(average_precision_score(y_all, preds[m])), 4),
            "mean_per_site_roc_auc": round(float(np.mean(site_aucs)), 4) if site_aucs else 0.0,
            "n_evaluable_sites": len(site_aucs),
        }
    return out


def _zero_shot_tstr_onh_to_abide(df_abide: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """Train purely on ON-Harmony Clean + ghibli synthetic motion -> zero-shot on ALL ABIDE-I."""
    if not ONH_SYNTH_CACHE.exists():
        return {"skipped": f"Missing {ONH_SYNTH_CACHE}"}
    synth = pd.read_csv(ONH_SYNTH_CACHE, sep="\t")
    # Overlap core features available in both cached ON-Harmony synthetic TSV and ABIDE-I
    feat_cols = [c for c in CORE_19 if c in synth.columns and c in df_abide.columns]
    if len(feat_cols) < 10:
        return {"skipped": f"Too few overlapping features ({len(feat_cols)})"}

    # Clean vs motion-corrupted binary target in synthetic training set
    if "score_gt" in synth.columns:
        y_synth = (synth["score_gt"].to_numpy(dtype=int) >= 2).astype(int)
    elif "score" in synth.columns:
        y_synth = (synth["score"].to_numpy(dtype=int) >= 2).astype(int)
    elif "severity" in synth.columns:
        y_synth = (synth["severity"].to_numpy(dtype=float) > 0.0).astype(int)
    else:
        return {"skipped": "No synthetic motion label column in onh_clean_tstr_synth.tsv"}

    sub = df_abide.dropna(subset=feat_cols + ["human_fail"]).copy().reset_index(drop=True)
    y_fail = sub["human_fail"].to_numpy(dtype=int)
    y_nonpass = sub["human_nonpass"].to_numpy(dtype=int)

    x_tr_raw = synth[feat_cols].to_numpy(dtype=np.float64)
    x_te_raw = sub[feat_cols].to_numpy(dtype=np.float64)

    # 1. Raw transfer
    # 2. Per-cohort robust Z-score alignment (zero label leakage; uses unlabeled ABIDE site stats)
    tr_med = np.median(x_tr_raw, axis=0)
    tr_iqr = np.percentile(x_tr_raw, 75.0, axis=0) - np.percentile(x_tr_raw, 25.0, axis=0)
    tr_sd = np.where(tr_iqr > 1e-6, tr_iqr / 1.349, np.std(x_tr_raw, axis=0) + 1e-6)
    x_tr_z = np.clip((x_tr_raw - tr_med) / tr_sd, -8.0, 8.0)

    x_te_z = np.zeros_like(x_te_raw)
    sites_te = sub["site"].to_numpy()
    for s in np.unique(sites_te):
        m = sites_te == s
        med = np.median(x_te_raw[m], axis=0)
        iqr = np.percentile(x_te_raw[m], 75.0, axis=0) - np.percentile(x_te_raw[m], 25.0, axis=0)
        sd = np.where(iqr > 1e-6, iqr / 1.349, np.std(x_te_raw[m], axis=0) + 1e-6)
        x_te_z[m] = np.clip((x_te_raw[m] - med) / sd, -8.0, 8.0)

    # 3. Unsupervised CovBat harmonization across ON-Harmony + ABIDE-I sites (no target labels)
    tr_comb = synth[feat_cols].copy()
    tr_comb["site"] = "ONH_SYNTH"
    te_comb = sub[feat_cols].copy()
    te_comb["site"] = sub["site"].astype(str).to_numpy()
    comb = pd.concat([tr_comb, te_comb], ignore_index=True)
    comb_cv = harmonize_covbat(comb, feat_cols, site_col="site")
    x_tr_cv = comb_cv.iloc[: len(tr_comb)][feat_cols].to_numpy(dtype=np.float64)
    x_te_cv = comb_cv.iloc[len(tr_comb) :][feat_cols].to_numpy(dtype=np.float64)

    out: dict[str, Any] = {
        "n_synth_train": int(len(synth)),
        "n_abide_test": int(len(sub)),
        "n_features": len(feat_cols),
        "regimes": {},
    }
    for regime, (xtr, xte) in (
        ("raw", (x_tr_raw, x_te_raw)),
        ("per_site_robust_z", (x_tr_z, x_te_z)),
        ("covbat_unsupervised", (x_tr_cv, x_te_cv)),
    ):
        res_r: dict[str, Any] = {}
        for m_name, clf in (
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1
                ),
            ),
            (
                "hgb",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    max_depth=4,
                    learning_rate=0.05,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
            (
                "lr",
                LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=seed),
            ),
        ):
            if m_name == "lr":
                sc = StandardScaler()
                clf.fit(sc.fit_transform(xtr), y_synth)
                p = clf.predict_proba(sc.transform(xte))[:, 1]
            else:
                clf.fit(xtr, y_synth)
                p = clf.predict_proba(xte)[:, 1]
            res_r[m_name] = {
                "human_fail_roc_auc": round(float(roc_auc_score(y_fail, p)), 4),
                "human_fail_pr_auc": round(float(average_precision_score(y_fail, p)), 4),
                "human_nonpass_roc_auc": round(float(roc_auc_score(y_nonpass, p)), 4),
                "mean_per_site_fail_roc_auc": round(
                    float(
                        np.mean(
                            [
                                roc_auc_score(y_fail[sites_te == s], p[sites_te == s])
                                for s in np.unique(sites_te)
                                if np.unique(y_fail[sites_te == s]).size == 2
                            ]
                        )
                    ),
                    4,
                ),
            }
        out["regimes"][regime] = res_r
    return out


def _real_mrart_to_abide_transfer(df_abide: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """S1: Real MR-ART (n=436) -> ALL 1,101 ABIDE-I 17-site transfer (TRTR companion to TSTR)."""
    if not MRART_MERGED.exists():
        return {"skipped": f"Missing {MRART_MERGED}"}
    mr = pd.read_csv(MRART_MERGED, sep="\t")
    feat_cols = [c for c in CORE_19 if c in mr.columns and c in df_abide.columns]
    mr = mr.dropna(subset=feat_cols + ["score"]).copy().reset_index(drop=True)
    mr["site"] = "MRART_Prisma"
    y_mr = (mr["score"].to_numpy(dtype=int) >= 2).astype(int)
    mr_clean_mask = (mr["score"].to_numpy(dtype=int) == 1)

    sub = df_abide.dropna(subset=feat_cols + ["human_fail"]).copy().reset_index(drop=True)
    y_fail = sub["human_fail"].to_numpy(dtype=int)
    y_nonpass = sub["human_nonpass"].to_numpy(dtype=int)
    sites_te = sub["site"].to_numpy()

    x_tr_raw = mr[feat_cols].to_numpy(dtype=np.float64)
    x_te_raw = sub[feat_cols].to_numpy(dtype=np.float64)

    # Per-site robust Z
    tr_med = np.median(x_tr_raw, axis=0)
    tr_iqr = np.percentile(x_tr_raw, 75.0, axis=0) - np.percentile(x_tr_raw, 25.0, axis=0)
    tr_sd = np.where(tr_iqr > 1e-6, tr_iqr / 1.349, np.std(x_tr_raw, axis=0) + 1e-6)
    x_tr_z = np.clip((x_tr_raw - tr_med) / tr_sd, -8.0, 8.0)

    x_te_z = np.zeros_like(x_te_raw)
    for s in np.unique(sites_te):
        m = sites_te == s
        med = np.median(x_te_raw[m], axis=0)
        iqr = np.percentile(x_te_raw[m], 75.0, axis=0) - np.percentile(x_te_raw[m], 25.0, axis=0)
        sd = np.where(iqr > 1e-6, iqr / 1.349, np.std(x_te_raw[m], axis=0) + 1e-6)
        x_te_z[m] = np.clip((x_te_raw[m] - med) / sd, -8.0, 8.0)

    # Unsupervised CovBat across MR-ART + 17 ABIDE-I sites
    comb = pd.concat(
        [
            mr[feat_cols].assign(site="MRART_Prisma"),
            sub[feat_cols].assign(site=sub["site"].astype(str).to_numpy()),
        ],
        ignore_index=True,
    )
    comb_cv = harmonize_covbat(comb, feat_cols, site_col="site")
    x_tr_cv = comb_cv.iloc[: len(mr)][feat_cols].to_numpy(dtype=np.float64)
    x_te_cv = comb_cv.iloc[len(mr) :][feat_cols].to_numpy(dtype=np.float64)

    # Mode B W-BLR using n_cal = 5 human-pass scans per ABIDE-I site
    rng = np.random.default_rng(seed)
    cal_mask = np.zeros(len(sub), dtype=bool)
    for s in sorted(np.unique(sites_te)):
        pass_idxs = np.where((sites_te == s) & (y_fail == 0))[0]
        pool = pass_idxs if pass_idxs.size >= 5 else np.where(sites_te == s)[0]
        chosen = rng.choice(pool, size=min(5, pool.size), replace=False)
        cal_mask[chosen] = True
    mr_wb, ab_wb = transfer_normative_zscores(
        source_df=mr,
        target_df=sub,
        feature_cols=feat_cols,
        site_col="site",
        source_fit_mask=mr_clean_mask,
        target_cal_mask=cal_mask,
    )
    x_tr_wb = mr_wb[feat_cols].to_numpy(dtype=np.float64)
    x_te_wb = ab_wb[feat_cols].to_numpy(dtype=np.float64)

    out: dict[str, Any] = {
        "n_mrart_train": int(len(mr)),
        "n_abide_test": int(len(sub)),
        "n_features": len(feat_cols),
        "regimes": {},
    }
    for regime, (xtr, xte) in (
        ("raw", (x_tr_raw, x_te_raw)),
        ("per_site_robust_z", (x_tr_z, x_te_z)),
        ("covbat_unsupervised", (x_tr_cv, x_te_cv)),
        ("mode_b_wblr_ncal5", (x_tr_wb, x_te_wb)),
    ):
        res_r: dict[str, Any] = {}
        for m_name, clf in (
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300, class_weight="balanced", random_state=seed, n_jobs=1
                ),
            ),
            (
                "hgb",
                HistGradientBoostingClassifier(
                    max_iter=200,
                    max_depth=4,
                    learning_rate=0.05,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
            (
                "lr",
                LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=seed),
            ),
        ):
            if m_name == "lr":
                sc = StandardScaler()
                clf.fit(sc.fit_transform(xtr), y_mr)
                p = clf.predict_proba(sc.transform(xte))[:, 1]
            else:
                clf.fit(xtr, y_mr)
                p = clf.predict_proba(xte)[:, 1]
            site_aucs = [
                roc_auc_score(y_fail[sites_te == s], p[sites_te == s])
                for s in np.unique(sites_te)
                if np.unique(y_fail[sites_te == s]).size == 2
            ]
            res_r[m_name] = {
                "human_fail_roc_auc": round(float(roc_auc_score(y_fail, p)), 4),
                "human_fail_pr_auc": round(float(average_precision_score(y_fail, p)), 4),
                "human_nonpass_roc_auc": round(float(roc_auc_score(y_nonpass, p)), 4),
                "mean_per_site_fail_roc_auc": round(float(np.mean(site_aucs)), 4),
            }
        out["regimes"][regime] = res_r
    return out


def _plot_abide_figure(
    alignment: dict[str, float],
    loso_summary: dict[str, Any],
    harm_audit: dict[str, Any],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=150)

    # Panel A: 17-site ghibli <-> Official MRIQC Spearman rho
    ax = axes[0]
    items = sorted(alignment.items(), key=lambda kv: kv[1])
    labels = [k.replace("iqm_", "") for k, _ in items]
    vals = [v for _, v in items]
    ax.barh(labels, vals, color="#2c7fb8", alpha=0.85)
    ax.axvline(0.8, color="#d95f02", ls="--", lw=1.0)
    ax.set_xlim(0.0, 1.05)
    ax.set_xlabel("Spearman ρ (n ~ 1,100 across 17 sites)")
    ax.set_title("A. ghibli ↔ Official MRIQC Alignment")
    ax.tick_params(axis="y", labelsize=7)
    ax.grid(axis="x", alpha=0.25)

    # Panel B: 17-site Harmonization RF Site AUC
    ax = axes[1]
    h_names = list(harm_audit.keys())
    h_aucs = [harm_audit[k]["rf_site_auc"] for k in h_names]
    ax.bar(range(len(h_names)), h_aucs, color="#41ab5d", alpha=0.85)
    ax.axhline(0.5, color="black", ls="--", lw=0.8)
    ax.set_xticks(range(len(h_names)))
    ax.set_xticklabels(h_names, rotation=25, ha="right", fontsize=8)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("5-Fold RF Site AUC (lower = better)")
    ax.set_title("B. 17-Site Harmonization Scaling")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: LOSO Human Fail ROC-AUC comparison
    ax = axes[2]
    l_keys = ["official_mriqc_raw", "ghibli_core19_raw", "ghibli_expanded31_raw", "ghibli_expanded31_site_z"]
    l_labels = ["Official\nMRIQC", "ghibli\nCore-19", "ghibli\nExp-31", "ghibli Exp-31\n+ Site-Z"]
    l_rf = [loso_summary[k]["rf"]["pooled_roc_auc"] for k in l_keys]
    l_hgb = [loso_summary[k]["hgb"]["pooled_roc_auc"] for k in l_keys]
    x = np.arange(len(l_keys))
    w = 0.35
    ax.bar(x - w / 2, l_rf, width=w, label="RF", color="#386cb0")
    ax.bar(x + w / 2, l_hgb, width=w, label="HGB", color="#f0027f", alpha=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(l_labels, fontsize=8)
    ax.set_ylim(0.60, 0.95)
    ax.set_ylabel("LOSO ROC-AUC (Human Fail)")
    ax.set_title("C. 17-Site LOSO Human QC Transfer")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4C ABIDE-I 17-Site Human QC Benchmark")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-hbr", action="store_true")
    parser.add_argument("--tstr-only", action="store_true", help="Refresh Part D TSTR only")
    parser.add_argument(
        "--s1-only",
        action="store_true",
        help="Append S1 (17-site SHASH HBR + Real MR-ART->ABIDE transfer) to cached JSON",
    )
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat_tsv = OUT_DIR / "abide1_ghibli_iqms.tsv"

    manifest = pd.read_csv(MANIFEST_PATH, sep="\t")
    if feat_tsv.exists():
        df_g = pd.read_csv(feat_tsv, sep="\t")
        print(f"[ABIDE-I] Loaded cached ghibli IQMs: {len(df_g)} scans <- {feat_tsv}", flush=True)
    else:
        print(
            f"[ABIDE-I] Extracting blind ghibli structural IQMs for {len(manifest)} scans "
            f"({args.workers} workers)...",
            flush=True,
        )
        rows = Parallel(n_jobs=args.workers, prefer="processes")(
            delayed(_worker_extract_abide)(r) for r in manifest.to_dict(orient="records")
        )
        df_g = pd.DataFrame([r for r in rows if r is not None])
        df_g.to_csv(feat_tsv, sep="\t", index=False)
        print(f"[ABIDE-I] Saved {len(df_g)} rows -> {feat_tsv}", flush=True)

    # Merge official Esteban et al. 2017 MRIQC IQMs
    mriqc_df = pd.read_csv(MRIQC_PATH, sep="\t")
    mriqc_df["subject_id"] = pd.to_numeric(mriqc_df["subject_id"], errors="coerce")
    mriqc_df = mriqc_df.dropna(subset=["subject_id"]).drop_duplicates("subject_id", keep="first")
    mriqc_df["subject_id"] = mriqc_df["subject_id"].astype(int)
    mriqc_cols = [p[1] for p in MRIQC_OVERLAP_PAIRS if p[1] in mriqc_df.columns]
    mriqc_renamed = mriqc_df[["subject_id"] + mriqc_cols].rename(
        columns={c: f"mriqc_{c}" for c in mriqc_cols}
    )

    df = df_g.merge(mriqc_renamed, on="subject_id", how="inner")
    df = df[df["human_fail"].isin([0, 1])].reset_index(drop=True)
    print(
        f"[ABIDE-I] Merged cohort: n={len(df)} across {df['site'].nunique()} sites "
        f"(human_fail={int(df['human_fail'].sum())}, human_nonpass={int(df['human_nonpass'].sum())})",
        flush=True,
    )

    if args.tstr_only and REF_JSON.exists():
        report = json.loads(REF_JSON.read_text())
        report["zero_shot_tstr_onh_to_abide1"] = _zero_shot_tstr_onh_to_abide(df)
        REF_JSON.write_text(json.dumps(report, indent=2))
        print(json.dumps(report["zero_shot_tstr_onh_to_abide1"], indent=2), flush=True)
        return

    if args.s1_only and REF_JSON.exists():
        report = json.loads(REF_JSON.read_text())
        print("[ABIDE-I S1] Running real MR-ART -> ALL 1,101 ABIDE-I transfer...", flush=True)
        report["real_mrart_to_abide1_transfer"] = _real_mrart_to_abide_transfer(df)
        site_counts = df["site"].value_counts()
        keep_sites = site_counts[site_counts >= 10].index.tolist()
        df_h = df[df["site"].isin(keep_sites)].dropna(subset=CORE_19).copy().reset_index(drop=True)
        df_h["age_fill"] = df_h["age"].fillna(df_h["age"].median())
        df_h["sex_num"] = (df_h["sex"] == "M").astype(np.float64)
        print("[ABIDE-I S1] Running 17-site SHASH HBR on 19 ABIDE-I IQMs...", flush=True)
        hbr_df = harmonize_pcntoolkit_hbr(
            df_h,
            CORE_19,
            site_col="site",
            covar_cols=["age_fill", "sex_num"],
            draws=300,
            tune=300,
            chains=2,
            n_jobs=min(4, args.workers),
        )
        report["harmonization_17site_pooled"]["shash_hbr"] = _audit_iqm_matrix(
            hbr_df[CORE_19].to_numpy(dtype=np.float64), df_h["site"].to_numpy()
        )
        REF_JSON.write_text(json.dumps(report, indent=2))
        print("SHASH HBR 17-site:", json.dumps(report["harmonization_17site_pooled"]["shash_hbr"], indent=2), flush=True)
        print("MR-ART->ABIDE-I:", json.dumps(report["real_mrart_to_abide1_transfer"]["regimes"], indent=2), flush=True)
        return

    # Part A1: 17-site ghibli <-> Official MRIQC Spearman alignment
    mriqc_alignment: dict[str, float] = {}
    for g_col, m_col in MRIQC_OVERLAP_PAIRS:
        mc = f"mriqc_{m_col}"
        if g_col in df.columns and mc in df.columns:
            sub_p = df[[g_col, mc]].dropna()
            if len(sub_p) >= 20:
                rho = float(stats.spearmanr(sub_p[g_col], sub_p[mc]).statistic)
                mriqc_alignment[g_col] = round(rho, 4)

    # Part A2: Univariate ROC-AUC predicting expert human fail ratings (core + new IQMs)
    y_fail = df["human_fail"].to_numpy(dtype=int)
    univariate_fail_auc: dict[str, float] = {}
    for col in EXPANDED_31:
        if col in df.columns:
            vals = df[col].to_numpy(dtype=np.float64)
            ok = np.isfinite(vals)
            auc_raw = float(roc_auc_score(y_fail[ok], vals[ok]))
            # Record signed direction: >0.5 if higher predicts fail, else report max(auc, 1-auc) & sign
            univariate_fail_auc[col] = round(max(auc_raw, 1.0 - auc_raw), 4)

    # Part B: 17-site harmonization scaling (sites with n >= 10 for stable EB covariance)
    site_counts = df["site"].value_counts()
    keep_sites = site_counts[site_counts >= 10].index.tolist()
    df_h = df[df["site"].isin(keep_sites)].dropna(subset=CORE_19).copy().reset_index(drop=True)
    df_h["age_fill"] = df_h["age"].fillna(df_h["age"].median())
    df_h["sex_num"] = (df_h["sex"] == "M").astype(np.float64)
    sites_h = df_h["site"].to_numpy()

    harm_mats = {
        "raw": df_h[CORE_19].to_numpy(dtype=np.float64),
        "combat": harmonize_combat(
            df_h, CORE_19, site_col="site", covar_cols=["age_fill", "sex_num"]
        )[CORE_19].to_numpy(dtype=np.float64),
        "covbat": harmonize_covbat(
            df_h, CORE_19, site_col="site", covar_cols=["age_fill", "sex_num"]
        )[CORE_19].to_numpy(dtype=np.float64),
        "wblr": harmonize_pcntoolkit(
            df_h, CORE_19, site_col="site", covar_cols=["age_fill", "sex_num"]
        )[CORE_19].to_numpy(dtype=np.float64),
        "wblr_covbat": harmonize_wblr_covbat(
            df_h, CORE_19, site_col="site", covar_cols=["age_fill", "sex_num"]
        )[CORE_19].to_numpy(dtype=np.float64),
    }
    if args.run_hbr:
        print("[ABIDE-I] Running SHASH HBR on 19 ABIDE-I IQMs across sites...", flush=True)
        hbr_df = harmonize_pcntoolkit_hbr(
            df_h,
            CORE_19,
            site_col="site",
            covar_cols=["age_fill", "sex_num"],
            draws=350,
            tune=350,
            chains=2,
            n_jobs=min(4, args.workers),
        )
        harm_mats["shash_hbr"] = hbr_df[CORE_19].to_numpy(dtype=np.float64)

    harm_pooled_audit = {k: _audit_iqm_matrix(mat, sites_h) for k, mat in harm_mats.items()}

    # Strict 5-fold OOS CV across all 17 sites
    uniq_s, y_s = np.unique(sites_h, return_inverse=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oos_probs = {
        m: np.zeros((len(df_h), uniq_s.size), dtype=np.float64)
        for m in ("raw", "combat", "covbat", "wblr_covbat")
    }
    for tr, te in skf.split(df_h, y_s):
        dtr = df_h.iloc[tr].reset_index(drop=True)
        dte = df_h.iloc[te].reset_index(drop=True)
        tr_cb, te_cb = fit_transform_combat_split(
            dtr, dte, CORE_19, site_col="site", covar_cols=["age_fill", "sex_num"]
        )
        tr_cv, te_cv = fit_transform_covbat_split(
            dtr, dte, CORE_19, site_col="site", covar_cols=["age_fill", "sex_num"]
        )
        tr_wc, te_wc = fit_transform_wblr_covbat_split(
            dtr, dte, CORE_19, site_col="site", covar_cols=["age_fill", "sex_num"]
        )
        for m, (xtr, xte) in (
            ("raw", (dtr[CORE_19].to_numpy(), dte[CORE_19].to_numpy())),
            ("combat", (tr_cb[CORE_19].to_numpy(), te_cb[CORE_19].to_numpy())),
            ("covbat", (tr_cv[CORE_19].to_numpy(), te_cv[CORE_19].to_numpy())),
            ("wblr_covbat", (tr_wc[CORE_19].to_numpy(), te_wc[CORE_19].to_numpy())),
        ):
            clf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=1)
            clf.fit(xtr, y_s[tr])
            oos_probs[m][te] = clf.predict_proba(xte)
    harm_oos_cv = {
        m: {
            "oos_rf_site_auc": round(
                float(roc_auc_score(y_s, oos_probs[m], multi_class="ovr", average="macro")), 4
            )
        }
        for m in oos_probs
    }

    # Part C: Leave-One-Site-Out (LOSO) real human QC classification
    mriqc_feature_cols = [f"mriqc_{c}" for c in mriqc_cols]
    loso_results = {
        "official_mriqc_raw": _loso_human_qc(df, mriqc_feature_cols, per_site_zscore=False),
        "official_mriqc_site_z": _loso_human_qc(df, mriqc_feature_cols, per_site_zscore=True),
        "ghibli_core19_raw": _loso_human_qc(df, CORE_19, per_site_zscore=False),
        "ghibli_core19_site_z": _loso_human_qc(df, CORE_19, per_site_zscore=True),
        "ghibli_expanded31_raw": _loso_human_qc(df, EXPANDED_31, per_site_zscore=False),
        "ghibli_expanded31_site_z": _loso_human_qc(df, EXPANDED_31, per_site_zscore=True),
    }

    # Part D: Zero-shot TSTR (ON-Harmony Clean + ghibli synthetic -> ALL ~1,100 ABIDE-I human fails)
    tstr_abide = _zero_shot_tstr_onh_to_abide(df)

    fig_path = OUT_DIR / "fig1_abide1_multisite_qc_and_tstr.png"
    _plot_abide_figure(mriqc_alignment, loso_results, harm_pooled_audit, fig_path)

    report = {
        "cohort": "ABIDE1_MultiSite_HumanQC_T1w",
        "n_scans": int(len(df)),
        "n_sites": int(df["site"].nunique()),
        "n_human_fail": int(df["human_fail"].sum()),
        "n_human_nonpass": int(df["human_nonpass"].sum()),
        "mriqc_alignment_spearman": mriqc_alignment,
        "mriqc_alignment_median_rho": round(float(np.median(list(mriqc_alignment.values()))), 4),
        "univariate_human_fail_auc": dict(
            sorted(univariate_fail_auc.items(), key=lambda kv: kv[1], reverse=True)
        ),
        "harmonization_17site_pooled": harm_pooled_audit,
        "harmonization_17site_strict_oos_cv": harm_oos_cv,
        "loso_human_fail_classification": loso_results,
        "zero_shot_tstr_onh_to_abide1": tstr_abide,
        "figure": str(fig_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2))
    print(f"[ABIDE-I] Complete in {report['elapsed_sec']}s -> {REF_JSON}", flush=True)
    print("Median ghibli<->MRIQC rho:", report["mriqc_alignment_median_rho"], flush=True)
    print("LOSO Summary:", json.dumps(loso_results, indent=2), flush=True)


if __name__ == "__main__":
    main()
