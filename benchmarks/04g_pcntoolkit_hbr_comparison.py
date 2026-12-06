#!/usr/bin/env python3
"""Stage 2E Extension: PCNtoolkit SHASH HBR (MCMC) vs. Warped-BLR, ComBat & CovBat.

Completes the full harmonization comparator matrix proposed in
`discussions/harmonization-addendum-pcntoolkit.md` across all 19 core T1w IQMs:
  - Methods: Raw, ComBat, CovBat, W-BLR (Z), W-BLR + CovBat, SHASH HBR (Z), SHASH HBR + CovBat
  - Part A: Real ON-Harmony T1w (n = 165, 8 scanners, ~20 scans/site)
  - Part B: Simulated 6-Site T1w Confounded Stress Test (site x defect_burden confounding),
            both pooled AND strict leakage-free 5-fold out-of-sample CV
  - Part C: Real WMH 2017 3-Training -> 5-Test (2 Unseen: GE 1.5T & Philips PET/MR) Mode B
            transfer comparing `BLR.transfer()` vs. hierarchical Bayesian `HBR.transfer()`
            with small local calibration (n_cal = 5).
"""

from __future__ import annotations

import argparse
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ghibli.harmonization.audit import (
    _covariance_and_correlation_divergence,
    _site_location_scale_stats,
)
from ghibli.harmonization.combat import (
    fit_transform_combat_split,
    fit_transform_covbat_split,
    harmonize_combat,
    harmonize_covbat,
)
from ghibli.harmonization.normative import (
    fit_predict_hbr_zscores,
    fit_predict_normative_zscores,
    fit_transform_wblr_covbat_split,
    harmonize_pcntoolkit,
    harmonize_pcntoolkit_hbr,
    harmonize_wblr_covbat,
    transfer_hbr_zscores,
    transfer_normative_zscores,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STAGE2A_DIR = REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance"
STAGE2A_T1_TSV = STAGE2A_DIR / "on_harmony_T1w_iqms.tsv"
STAGE2_DIR = REPO_ROOT / "benchmark_output" / "03_harmonization_benchmark"
STAGE2_SIM_T1_TSV = STAGE2_DIR / "sim_T1w" / "manifest.tsv"
WMH_5SC_TSV = REPO_ROOT / "benchmark_output" / "08c_stage3a_wmh_5scanner" / "wmh_5scanner_all_iqms.tsv"

OUT_DIR = REPO_ROOT / "benchmark_output" / "04g_pcntoolkit_hbr_comparison"
REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2e_hbr_comparison.json"

CORE_IQMS_BY_MOD: dict[str, list[str]] = {
    "T1w": [
        "iqm_cjv", "iqm_cnr", "iqm_efc", "iqm_fber", "iqm_fwhm_avg",
        "iqm_fwhm_x", "iqm_fwhm_y", "iqm_fwhm_z", "iqm_inu_med", "iqm_inu_range",
        "iqm_snr_wm", "iqm_snr_gm", "iqm_snr_total", "iqm_snrd_total", "iqm_wm2max",
        "iqm_summary_bg_mean", "iqm_summary_bg_stdv", "iqm_qi1", "iqm_qi2",
    ],
    "T2w": [
        "iqm_cjv", "iqm_cnr", "iqm_efc", "iqm_fber", "iqm_fwhm_avg",
        "iqm_fwhm_x", "iqm_fwhm_y", "iqm_fwhm_z", "iqm_inu_med", "iqm_inu_range",
        "iqm_snr_wm", "iqm_snr_gm", "iqm_snr_total", "iqm_snrd_total", "iqm_wm2max",
        "iqm_summary_bg_mean", "iqm_summary_bg_stdv", "iqm_qi1", "iqm_qi2",
    ],
    "bold": [
        "iqm_snr", "iqm_efc", "iqm_fber", "iqm_fwhm_avg", "iqm_gsr_x", "iqm_gsr_y",
        "iqm_tsnr", "iqm_tsnr_iqr", "iqm_dvars_nstd", "iqm_dvars_std", "iqm_dvars_vstd",
        "iqm_fd_mean", "iqm_aqi", "iqm_aor", "iqm_global_signal_cv", "iqm_temporal_drift_slope",
    ],
    "dwi": [
        "iqm_raw_neighbor_corr", "iqm_raw_num_bad_slices", "iqm_raw_coherence_index",
        "iqm_raw_b0_snr", "iqm_snr_shell_high", "iqm_piesno_sigma", "iqm_efc_b0",
        "iqm_gsr_y_b0", "iqm_fwhm_avg_b0", "iqm_mean_fd", "iqm_max_fd",
    ],
}
CORE_T1W_IQMS = CORE_IQMS_BY_MOD["T1w"]


def _usable_cols(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    out = []
    for c in candidates:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.isna().mean() < 0.05 and float(s.std(skipna=True)) > 1e-8:
            out.append(c)
    return out


def _summarize_diags(diags: dict[str, Any]) -> dict[str, Any]:
    rhats = [d["rhat_max"] for d in diags.values() if isinstance(d, dict) and d.get("rhat_max") is not None]
    esses = [d["ess_min"] for d in diags.values() if isinstance(d, dict) and d.get("ess_min") is not None]
    divs = [int(d.get("n_divergences", 0)) for d in diags.values() if isinstance(d, dict)]
    likes = [str(d.get("likelihood", "unknown")) for d in diags.values() if isinstance(d, dict)]
    times = [float(d.get("elapsed_s", 0.0)) for d in diags.values() if isinstance(d, dict)]
    n_shash = sum(1 for lk in likes if lk == "SHASHb")
    n_norm = sum(1 for lk in likes if lk == "Normal")
    n_fb = sum(1 for d in diags.values() if isinstance(d, dict) and d.get("status") == "fallback_zscore")
    return {
        "n_features": int(len(diags)),
        "n_shash_ok": int(n_shash),
        "n_normal_fallback": int(n_norm),
        "n_zscore_fallback": int(n_fb),
        "median_rhat_max": round(float(np.median(rhats)), 4) if rhats else None,
        "max_rhat_max": round(float(np.max(rhats)), 4) if rhats else None,
        "median_ess_min": round(float(np.median(esses)), 1) if esses else None,
        "min_ess_min": round(float(np.min(esses)), 1) if esses else None,
        "total_divergences": int(sum(divs)),
        "mean_feature_sec": round(float(np.mean(times)), 2) if times else None,
    }


def _eval_stage(
    df: pd.DataFrame,
    cols: list[str],
    site_col: str = "site_id",
    burden_col: str | None = None,
) -> dict[str, Any]:
    X = np.nan_to_num(df[cols].to_numpy(dtype=np.float64), nan=0.0)
    sites = df[site_col].astype(str).to_numpy()
    X_std = StandardScaler().fit_transform(X)

    loc_scale = _site_location_scale_stats(X_std, sites)
    cov_frob, corr_frob = _covariance_and_correlation_divergence(X_std, sites)
    skews = np.abs(stats.skew(X, axis=0, nan_policy="omit"))
    sw_rej = 0
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) >= 8 and float(np.std(col)) > 1e-8:
            _, p = stats.shapiro(col[: min(len(col), 5000)])
            if p < 0.01:
                sw_rej += 1

    uniq, counts = np.unique(sites, return_counts=True)
    n_splits = min(5, int(counts.min()))
    lr_auc = rf_auc = np.nan
    if len(uniq) >= 2 and n_splits >= 2:
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        lr_probs = np.zeros((len(sites), len(uniq)), dtype=np.float64)
        rf_probs = np.zeros((len(sites), len(uniq)), dtype=np.float64)
        y_idx = np.searchsorted(uniq, sites)
        for tr, te in cv.split(X_std, y_idx):
            lr = LogisticRegression(max_iter=1000, random_state=42)
            lr.fit(X_std[tr], y_idx[tr])
            lr_probs[te] = lr.predict_proba(X_std[te])
            rf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42)
            rf.fit(X_std[tr], y_idx[tr])
            rf_probs[te] = rf.predict_proba(X_std[te])
        if len(uniq) == 2:
            lr_auc = float(roc_auc_score(y_idx, lr_probs[:, 1]))
            rf_auc = float(roc_auc_score(y_idx, rf_probs[:, 1]))
        else:
            lr_auc = float(roc_auc_score(y_idx, lr_probs, multi_class="ovr", average="macro"))
            rf_auc = float(roc_auc_score(y_idx, rf_probs, multi_class="ovr", average="macro"))

    res: dict[str, Any] = {
        **loc_scale,
        "covariance_frobenius_dist": round(float(cov_frob), 4),
        "correlation_frobenius_dist": round(float(corr_frob), 4),
        "mean_abs_skewness": round(float(np.nanmean(skews)), 3),
        "shapiro_non_gaussian_pct": round(100.0 * sw_rej / max(1, X.shape[1]), 1),
        "site_linear_auc": round(lr_auc, 4) if np.isfinite(lr_auc) else None,
        "site_rf_auc": round(rf_auc, 4) if np.isfinite(rf_auc) else None,
    }
    if burden_col is not None and burden_col in df.columns:
        y = pd.to_numeric(df[burden_col], errors="coerce").to_numpy(dtype=np.float64)
        if np.all(np.isfinite(y)) and float(np.std(y)) > 1e-8:
            kf = KFold(n_splits=5, shuffle=True, random_state=42)
            preds = np.zeros_like(y)
            for tr, te in kf.split(X_std):
                reg = Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
                reg.fit(X_std[tr], y[tr])
                preds[te] = reg.predict(X_std[te])
            res["defect_burden_r2"] = round(float(r2_score(y, preds)), 4)
    return res


def _build_confounded_sim_df(sim_t1_df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    df = sim_t1_df.dropna(subset=[*cols, "defect_burden"]).reset_index(drop=True)
    site_order = sorted(df["site_id"].astype(str).unique().tolist())
    keep_idx: list[int] = []
    for rank, site in enumerate(site_order):
        sdf = df[df["site_id"].astype(str) == site]
        q_lo = 0.0 if rank < 2 else (0.15 if rank < 4 else 0.35)
        q_hi = 0.65 if rank < 2 else (0.85 if rank < 4 else 1.0)
        lo_v, hi_v = np.quantile(sdf["defect_burden"], [q_lo, q_hi])
        chosen = sdf[(sdf["defect_burden"] >= lo_v) & (sdf["defect_burden"] <= hi_v)]
        keep_idx.extend(chosen.index.tolist())
    return df.loc[sorted(set(keep_idx))].reset_index(drop=True)


def _plot_figure(summary: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.5), constrained_layout=True)

    methods = [
        ("raw", "Raw", "#6b7280"),
        ("combat", "ComBat", "#2563eb"),
        ("covbat", "CovBat", "#059669"),
        ("wblr_z", "W-BLR\n(Z)", "#7c3aed"),
        ("wblr_covbat", "W-BLR\n+CovBat", "#dc2626"),
        ("shash_hbr_z", "SHASH HBR\n(Z)", "#d97706"),
        ("shash_hbr_covbat", "SHASH HBR\n+CovBat", "#0891b2"),
    ]
    mods = [m for m in ("T1w", "T2w", "bold", "dwi") if m in summary.get("part_a_on_harmony_4modalities", {})]
    xm = np.arange(len(mods))
    bw = 0.115

    # Panel A: 4-Modality ON-Harmony Mean |Skewness|
    oh4 = summary.get("part_a_on_harmony_4modalities", {})
    for i, (mkey, lbl, col) in enumerate(methods):
        vals = [oh4[m]["methods"][mkey]["mean_abs_skewness"] for m in mods]
        axes[0, 0].bar(xm + (i - 3.0) * bw, vals, bw, label=lbl.replace("\n", " "), color=col, alpha=0.9)
    axes[0, 0].set_xticks(xm)
    axes[0, 0].set_xticklabels(mods, fontsize=9)
    axes[0, 0].set_ylabel("Mean |Skewness| (↓ More Gaussian)")
    axes[0, 0].set_title("A. Real ON-Harmony 4-Modality IQM Skewness", fontweight="bold")
    axes[0, 0].legend(fontsize=7.2, ncol=2)
    axes[0, 0].grid(axis="y", alpha=0.25)

    # Panel B: 4-Modality ON-Harmony Nonlinear Site RF AUC
    for i, (mkey, lbl, col) in enumerate(methods):
        vals = [oh4[m]["methods"][mkey]["site_rf_auc"] for m in mods]
        axes[0, 1].bar(xm + (i - 3.0) * bw, vals, bw, label=lbl.replace("\n", " "), color=col, alpha=0.9)
    axes[0, 1].axhline(0.5, color="#111827", ls="--", lw=0.9)
    axes[0, 1].set_xticks(xm)
    axes[0, 1].set_xticklabels(mods, fontsize=9)
    axes[0, 1].set_ylim(0, 1.08)
    axes[0, 1].set_ylabel("Site RF AUC (↓ Better Removal)")
    axes[0, 1].set_title("B. Real ON-Harmony 4-Modality Nonlinear Site RF AUC", fontweight="bold")
    axes[0, 1].grid(axis="y", alpha=0.25)

    # Panel C: Confounded T1w & Balanced Multimodal Strict OOS CV Defect Burden R^2
    oos_groups: list[tuple[str, dict[str, Any]]] = [
        ("Confounded\nT1w", summary["part_b_confounded_t1w"]["strict_oos_5fold_cv"])
    ]
    for m in ("T1w", "bold", "dwi"):
        if m in summary.get("part_b2_sim_multimodal_oos_cv", {}):
            oos_groups.append((f"Sim {m}\n(Balanced)", summary["part_b2_sim_multimodal_oos_cv"][m]["strict_oos_cv"]))
    xg = np.arange(len(oos_groups))
    for i, (mkey, lbl, col) in enumerate(methods):
        vals = [grp[mkey]["defect_burden_r2"] for _, grp in oos_groups]
        axes[1, 0].bar(xg + (i - 3.0) * bw, vals, bw, label=lbl.replace("\n", " "), color=col, alpha=0.9)
    axes[1, 0].set_xticks(xg)
    axes[1, 0].set_xticklabels([n for n, _ in oos_groups], fontsize=8.5)
    axes[1, 0].set_ylim(0, 1.05)
    axes[1, 0].set_ylabel("Strict In-Fold OOS Defect Burden R² (↑)")
    axes[1, 0].set_title("C. Strict In-Fold OOS Defect Burden R² (Confounded & Balanced)", fontweight="bold")
    axes[1, 0].grid(axis="y", alpha=0.25)

    # Panel D: WMH 2017 3->5 Unseen-Scanner Mode B Transfer (W-BLR vs SHASH HBR)
    wt = summary.get("part_c_wmh_3to5_transfer", {})
    if wt and "methods" in wt:
        wkeys = [("Raw_Test", "Raw Test", "#6b7280"), ("ModeB_WBLR", "Mode B\nW-BLR", "#7c3aed"), ("ModeB_SHASH_HBR", "Mode B\nSHASH HBR", "#d97706")]
        xw = np.arange(len(wkeys))
        axes[1, 1].bar(xw - 0.18, [wt["methods"][k]["mean_site_eta2_5scanners"] for k, _, _ in wkeys], width=0.35, color="#2563eb", label="Mean Site η² (↓)")
        axes[1, 1].bar(xw + 0.18, [wt["methods"][k]["site_rf_auc_5scanners"] for k, _, _ in wkeys], width=0.35, color="#dc2626", label="Site RF AUC (↓)")
        axes[1, 1].axhline(0.5, color="#111827", ls="--", lw=0.9)
        axes[1, 1].set_xticks(xw)
        axes[1, 1].set_xticklabels([lbl for _, lbl, _ in wkeys], fontsize=8.5)
        axes[1, 1].set_ylim(0, 1.08)
        axes[1, 1].set_title("D. WMH 2017 3→5 Unseen-Scanner Transfer (n_cal=5)", fontweight="bold")
        axes[1, 1].legend(fontsize=8)
        axes[1, 1].grid(axis="y", alpha=0.25)
    else:
        axes[1, 1].axis("off")

    fig.suptitle(
        "Stage 2E Full Multimodal Extension: SHASH HBR (MCMC) vs. Warped-BLR, ComBat & CovBat",
        fontsize=12.0,
        fontweight="bold",
    )
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _run_oos_cv_7methods(
    df: pd.DataFrame,
    cols: list[str],
    *,
    draws: int,
    tune: int,
    chains: int,
    n_jobs: int,
    include_hbr: bool = True,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    """Run strict leakage-free stratified K-fold OOS CV across all 7 harmonization methods."""
    sites_c = df["site_id"].astype(str).to_numpy()
    y_c = df["defect_burden"].to_numpy(dtype=np.float64)
    uniq_c, counts_c = np.unique(sites_c, return_counts=True)
    y_site_idx = np.searchsorted(uniq_c, sites_c)
    n_splits = min(5, max(2, int(counts_c.min()) // 2))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    method_keys = ["raw", "combat", "covbat", "wblr_z", "wblr_covbat"]
    if include_hbr:
        method_keys.extend(["shash_hbr_z", "shash_hbr_covbat"])

    oos_preds = {k: np.zeros(len(df), dtype=np.float64) for k in method_keys}
    oos_lr_probs = {k: np.zeros((len(df), len(uniq_c)), dtype=np.float64) for k in method_keys}
    oos_rf_probs = {k: np.zeros((len(df), len(uniq_c)), dtype=np.float64) for k in method_keys}
    hbr_fold_diags: dict[str, Any] = {}

    for fold_i, (tr, te) in enumerate(skf.split(df, y_site_idx), 1):
        tr_df = df.iloc[tr].reset_index(drop=True)
        te_df = df.iloc[te].reset_index(drop=True)
        y_tr_b = tr_df["defect_burden"].to_numpy(dtype=np.float64)

        tr_cb, te_cb = fit_transform_combat_split(tr_df, te_df, cols, site_col="site_id")
        tr_cv, te_cv = fit_transform_covbat_split(tr_df, te_df, cols, site_col="site_id")
        tr_wb, te_wb = fit_predict_normative_zscores(tr_df, te_df, cols, site_col="site_id")
        tr_wbc, te_wbc = fit_transform_wblr_covbat_split(tr_df, te_df, cols, site_col="site_id")
        fold_pairs: dict[str, tuple[pd.DataFrame, pd.DataFrame]] = {
            "raw": (tr_df, te_df),
            "combat": (tr_cb, te_cb),
            "covbat": (tr_cv, te_cv),
            "wblr_z": (tr_wb, te_wb),
            "wblr_covbat": (tr_wbc, te_wbc),
        }
        if include_hbr:
            hbr_fold = fit_predict_hbr_zscores(
                tr_df,
                te_df,
                cols,
                site_col="site_id",
                draws=draws,
                tune=tune,
                chains=chains,
                n_jobs=n_jobs,
                return_diagnostics=True,
            )
            assert len(hbr_fold) == 3
            tr_hb, te_hb, fd = hbr_fold
            tr_hbc, te_hbc = fit_transform_covbat_split(tr_hb, te_hb, cols, site_col="site_id")
            hbr_fold_diags[f"fold_{fold_i}"] = _summarize_diags(fd)
            fold_pairs["shash_hbr_z"] = (tr_hb, te_hb)
            fold_pairs["shash_hbr_covbat"] = (tr_hbc, te_hbc)

        for k, (ftr, fte) in fold_pairs.items():
            X_tr_f = np.nan_to_num(ftr[cols].to_numpy(dtype=np.float64), nan=0.0)
            X_te_f = np.nan_to_num(fte[cols].to_numpy(dtype=np.float64), nan=0.0)

            reg = Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
            reg.fit(X_tr_f, y_tr_b)
            oos_preds[k][te] = reg.predict(X_te_f)

            lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, random_state=42))])
            lr.fit(X_tr_f, y_site_idx[tr])
            oos_lr_probs[k][te] = lr.predict_proba(X_te_f)

            rf = Pipeline([("sc", StandardScaler()), ("rf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42))])
            rf.fit(X_tr_f, y_site_idx[tr])
            oos_rf_probs[k][te] = rf.predict_proba(X_te_f)

    oos_eval = {
        k: {
            "defect_burden_r2": round(float(r2_score(y_c, oos_preds[k])), 4),
            "site_linear_auc": round(
                float(roc_auc_score(y_site_idx, oos_lr_probs[k], multi_class="ovr", average="macro")), 4
            ),
            "site_rf_auc": round(
                float(roc_auc_score(y_site_idx, oos_rf_probs[k], multi_class="ovr", average="macro")), 4
            ),
        }
        for k in method_keys
    }
    return oos_eval, hbr_fold_diags


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 2E Extension: SHASH HBR MCMC vs W-BLR/ComBat/CovBat (4 Modalities).")
    ap.add_argument("--n-jobs", type=int, default=6)
    ap.add_argument("--draws", type=int, default=450)
    ap.add_argument("--tune", type=int, default=450)
    ap.add_argument("--chains", type=int, default=2)
    ap.add_argument("--reuse-t1w", action="store_true", help="Reuse cached T1w Parts A/B/C from existing reference JSON.")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    prior_ref: dict[str, Any] = {}
    if args.reuse_t1w and REF_JSON.exists():
        prior_ref = json.loads(REF_JSON.read_text(encoding="utf-8"))

    summary: dict[str, Any] = {
        "stage": "2E-shash-hbr-comparison",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "mcmc_config": {
            "draws": args.draws,
            "tune": args.tune,
            "chains": args.chains,
            "nuts_sampler": "nutpie",
            "likelihood": "SHASHbLikelihood",
        },
    }

    # -------------------------------------------------------------------------
    # Part A: Real ON-Harmony 4-Modality Symmetry (T1w, T2w, bold, dwi)
    # -------------------------------------------------------------------------
    onh_multimodal: dict[str, Any] = {}
    if args.reuse_t1w and "part_a_on_harmony_t1w" in prior_ref:
        print("[Part A] Reusing cached ON-Harmony T1w results from reference JSON.", flush=True)
        summary["part_a_on_harmony_t1w"] = prior_ref["part_a_on_harmony_t1w"]
        onh_multimodal["T1w"] = prior_ref["part_a_on_harmony_t1w"]
    else:
        print("[Part A] Real ON-Harmony T1w (n=165, 8 scanners, 19 IQMs)...", flush=True)
        oh_df = pd.read_csv(STAGE2A_T1_TSV, sep="\t")
        oh_cols = _usable_cols(oh_df, CORE_T1W_IQMS)
        oh_sub = oh_df.dropna(subset=oh_cols).reset_index(drop=True)
        t0 = time.time()
        oh_wblr = harmonize_pcntoolkit(oh_sub, oh_cols, site_col="site_id", return_zscores=True)
        oh_wblr_sec = round(time.time() - t0, 2)
        t0 = time.time()
        oh_hbr_res = harmonize_pcntoolkit_hbr(
            oh_sub, oh_cols, site_col="site_id", draws=args.draws, tune=args.tune,
            chains=args.chains, n_jobs=args.n_jobs, return_diagnostics=True,
        )
        assert isinstance(oh_hbr_res, tuple)
        oh_hbr, oh_hbr_diags = oh_hbr_res
        oh_hbr_sec = round(time.time() - t0, 2)
        oh_variants = {
            "raw": oh_sub,
            "combat": harmonize_combat(oh_sub, oh_cols, site_col="site_id"),
            "covbat": harmonize_covbat(oh_sub, oh_cols, site_col="site_id"),
            "wblr_z": oh_wblr,
            "wblr_covbat": harmonize_wblr_covbat(oh_sub, oh_cols, site_col="site_id"),
            "shash_hbr_z": oh_hbr,
            "shash_hbr_covbat": harmonize_covbat(oh_hbr, oh_cols, site_col="site_id"),
        }
        oh_eval = {k: _eval_stage(v, oh_cols, site_col="site_id") for k, v in oh_variants.items()}
        t1_block = {
            "n_scans": int(len(oh_sub)),
            "n_sites": int(oh_sub["site_id"].nunique()),
            "n_features": int(len(oh_cols)),
            "features": oh_cols,
            "wall_sec_wblr": oh_wblr_sec,
            "wall_sec_shash_hbr": oh_hbr_sec,
            "hbr_diagnostics": _summarize_diags(oh_hbr_diags),
            "methods": oh_eval,
        }
        summary["part_a_on_harmony_t1w"] = t1_block
        onh_multimodal["T1w"] = t1_block

    for mod in ("T2w", "bold", "dwi"):
        tsv_m = STAGE2A_DIR / f"on_harmony_{mod}_iqms.tsv"
        if not tsv_m.exists():
            continue
        print(f"[Part A2] Real ON-Harmony {mod} (SHASH HBR vs W-BLR/ComBat/CovBat)...", flush=True)
        mdf = pd.read_csv(tsv_m, sep="\t")
        mcols = _usable_cols(mdf, CORE_IQMS_BY_MOD[mod])
        msub = mdf.dropna(subset=mcols).reset_index(drop=True)
        t0 = time.time()
        mwblr = harmonize_pcntoolkit(msub, mcols, site_col="site_id", return_zscores=True)
        mwblr_sec = round(time.time() - t0, 2)
        t0 = time.time()
        mhbr_res = harmonize_pcntoolkit_hbr(
            msub, mcols, site_col="site_id", draws=args.draws, tune=args.tune,
            chains=args.chains, n_jobs=args.n_jobs, return_diagnostics=True,
        )
        assert isinstance(mhbr_res, tuple)
        mhbr, mhbr_diags = mhbr_res
        mhbr_sec = round(time.time() - t0, 2)
        mvars = {
            "raw": msub,
            "combat": harmonize_combat(msub, mcols, site_col="site_id"),
            "covbat": harmonize_covbat(msub, mcols, site_col="site_id"),
            "wblr_z": mwblr,
            "wblr_covbat": harmonize_wblr_covbat(msub, mcols, site_col="site_id"),
            "shash_hbr_z": mhbr,
            "shash_hbr_covbat": harmonize_covbat(mhbr, mcols, site_col="site_id"),
        }
        meval = {k: _eval_stage(v, mcols, site_col="site_id") for k, v in mvars.items()}
        onh_multimodal[mod] = {
            "n_scans": int(len(msub)),
            "n_sites": int(msub["site_id"].nunique()),
            "n_features": int(len(mcols)),
            "features": mcols,
            "wall_sec_wblr": mwblr_sec,
            "wall_sec_shash_hbr": mhbr_sec,
            "hbr_diagnostics": _summarize_diags(mhbr_diags),
            "methods": meval,
        }
        print(
            f"  ON-Harmony {mod:4s} ({len(mcols)} IQMs): W-BLR={mwblr_sec}s vs HBR={mhbr_sec}s | "
            f"Skew raw={meval['raw']['mean_abs_skewness']:.2f} wblr={meval['wblr_z']['mean_abs_skewness']:.2f} "
            f"hbr={meval['shash_hbr_z']['mean_abs_skewness']:.2f} | "
            f"RF_AUC covbat={meval['covbat']['site_rf_auc']:.3f} wblr+cb={meval['wblr_covbat']['site_rf_auc']:.3f} "
            f"hbr={meval['shash_hbr_z']['site_rf_auc']:.3f} hbr+cb={meval['shash_hbr_covbat']['site_rf_auc']:.3f}",
            flush=True,
        )
    summary["part_a_on_harmony_4modalities"] = onh_multimodal

    # -------------------------------------------------------------------------
    # Part B: Simulated 6-Site T1w Confounded Stress Test (Pooled + Strict 5-Fold OOS CV)
    # -------------------------------------------------------------------------
    if args.reuse_t1w and "part_b_confounded_t1w" in prior_ref:
        print("[Part B] Reusing cached Confounded T1w results from reference JSON.", flush=True)
        summary["part_b_confounded_t1w"] = prior_ref["part_b_confounded_t1w"]
    else:
        print("[Part B] Simulated 6-Site T1w Confounded Stress Test (Pooled + Strict 5-Fold OOS CV)...", flush=True)
        sim_df = pd.read_csv(STAGE2_SIM_T1_TSV, sep="\t")
        sim_cols = _usable_cols(sim_df, CORE_T1W_IQMS)
        cdf = _build_confounded_sim_df(sim_df, sim_cols)

        t0 = time.time()
        c_hbr_res = harmonize_pcntoolkit_hbr(
            cdf, sim_cols, site_col="site_id", draws=args.draws, tune=args.tune,
            chains=args.chains, n_jobs=args.n_jobs, return_diagnostics=True,
        )
        assert isinstance(c_hbr_res, tuple)
        c_hbr, c_hbr_diags = c_hbr_res
        c_hbr_pooled_sec = round(time.time() - t0, 2)
        pooled_variants = {
            "raw": cdf,
            "combat": harmonize_combat(cdf, sim_cols, site_col="site_id"),
            "covbat": harmonize_covbat(cdf, sim_cols, site_col="site_id"),
            "wblr_z": harmonize_pcntoolkit(cdf, sim_cols, site_col="site_id", return_zscores=True),
            "wblr_covbat": harmonize_wblr_covbat(cdf, sim_cols, site_col="site_id"),
            "shash_hbr_z": c_hbr,
            "shash_hbr_covbat": harmonize_covbat(c_hbr, sim_cols, site_col="site_id"),
        }
        pooled_eval = {k: _eval_stage(v, sim_cols, site_col="site_id", burden_col="defect_burden") for k, v in pooled_variants.items()}
        t_oos = time.time()
        oos_eval, hbr_oos_diags_all = _run_oos_cv_7methods(
            cdf, sim_cols, draws=args.draws, tune=args.tune, chains=args.chains, n_jobs=args.n_jobs, include_hbr=True
        )
        summary["part_b_confounded_t1w"] = {
            "n_scans": int(len(cdf)),
            "n_sites": int(cdf["site_id"].nunique()),
            "n_features": int(len(sim_cols)),
            "wall_sec_hbr_pooled": c_hbr_pooled_sec,
            "wall_sec_oos_5fold": round(time.time() - t_oos, 1),
            "hbr_pooled_diagnostics": _summarize_diags(c_hbr_diags),
            "hbr_oos_fold_diagnostics": hbr_oos_diags_all,
            "pooled": pooled_eval,
            "strict_oos_5fold_cv": oos_eval,
        }

    # -------------------------------------------------------------------------
    # Part B2: Multimodal Balanced Simulated Strict OOS CV (Sim T1w, bold, dwi)
    # -------------------------------------------------------------------------
    sim_multimodal_oos: dict[str, Any] = {}
    for mod in ("T1w", "bold", "dwi"):
        stsv = STAGE2_DIR / f"sim_{mod}" / "manifest.tsv"
        if not stsv.exists():
            continue
        print(f"[Part B2] Simulated 6-Site {mod} Strict OOS CV (7 methods incl. SHASH HBR)...", flush=True)
        sdf = pd.read_csv(stsv, sep="\t")
        scols = _usable_cols(sdf, CORE_IQMS_BY_MOD[mod])
        ssub = sdf.dropna(subset=[*scols, "defect_burden"]).reset_index(drop=True)
        t_m = time.time()
        oos_m, fdiag_m = _run_oos_cv_7methods(
            ssub, scols, draws=args.draws, tune=args.tune, chains=args.chains, n_jobs=args.n_jobs, include_hbr=True
        )
        sim_multimodal_oos[mod] = {
            "n_scans": int(len(ssub)),
            "n_sites": int(ssub["site_id"].nunique()),
            "n_features": int(len(scols)),
            "wall_sec": round(time.time() - t_m, 1),
            "hbr_fold_diagnostics": fdiag_m,
            "strict_oos_cv": oos_m,
        }
        print(
            f"  Sim {mod:4s} OOS R2: raw={oos_m['raw']['defect_burden_r2']:.3f} "
            f"combat={oos_m['combat']['defect_burden_r2']:.3f} covbat={oos_m['covbat']['defect_burden_r2']:.3f} "
            f"wblr={oos_m['wblr_z']['defect_burden_r2']:.3f} hbr={oos_m['shash_hbr_z']['defect_burden_r2']:.3f} "
            f"hbr+cb={oos_m['shash_hbr_covbat']['defect_burden_r2']:.3f}",
            flush=True,
        )
    summary["part_b2_sim_multimodal_oos_cv"] = sim_multimodal_oos

    # -------------------------------------------------------------------------
    # Part C: Real WMH 2017 3-Training -> 5-Test (2 Unseen: GE 1.5T & PET/MR) Mode B Transfer
    # -------------------------------------------------------------------------
    if args.reuse_t1w and "part_c_wmh_3to5_transfer" in prior_ref:
        print("[Part C] Reusing cached WMH 3->5 Transfer results from reference JSON.", flush=True)
        summary["part_c_wmh_3to5_transfer"] = prior_ref["part_c_wmh_3to5_transfer"]
    elif WMH_5SC_TSV.exists():
        print("[Part C] Real WMH 2017 3->5 Unseen-Scanner Mode B Transfer (W-BLR vs SHASH HBR)...", flush=True)
        wdf = pd.read_csv(WMH_5SC_TSV, sep="\t")
        wt1 = wdf[(wdf["modality"] == "T1w") & (wdf["status"] == "ok")].copy().reset_index(drop=True)
        w_cols = _usable_cols(wt1, CORE_T1W_IQMS)
        tr_w = wt1[wt1["split"] == "training"].copy().reset_index(drop=True)
        te_w = wt1[wt1["split"] == "test"].copy().reset_index(drop=True)
        w_meds = tr_w[w_cols].replace([np.inf, -np.inf], np.nan).median()
        tr_in = tr_w[w_cols].replace([np.inf, -np.inf], np.nan).fillna(w_meds).copy()
        tr_in["site"] = tr_w["site"].astype(str).to_numpy()
        te_in = te_w[w_cols].replace([np.inf, -np.inf], np.nan).fillna(w_meds).copy()
        te_in["site"] = te_w["site"].astype(str).to_numpy()

        cal_mask = np.zeros(len(te_in), dtype=bool)
        for _st, idxs in te_in.groupby("site").groups.items():
            k = min(5, max(4, len(idxs) // 2))
            cal_mask[te_w.loc[list(idxs), "wmh_vol_cm3"].nsmallest(k).index] = True

        t0 = time.time()
        _, te_wblr = transfer_normative_zscores(
            source_df=tr_in, target_df=te_in, feature_cols=w_cols, site_col="site",
            target_cal_mask=cal_mask, min_scale_n=5,
        )
        wblr_tx_sec = round(time.time() - t0, 2)

        t0 = time.time()
        hbr_tx_res = transfer_hbr_zscores(
            source_df=tr_in,
            target_df=te_in,
            feature_cols=w_cols,
            site_col="site",
            target_cal_mask=cal_mask,
            draws=args.draws,
            tune=args.tune,
            chains=args.chains,
            n_jobs=args.n_jobs,
            return_diagnostics=True,
        )
        assert len(hbr_tx_res) == 3
        _, te_hbr, tx_diags = hbr_tx_res
        hbr_tx_sec = round(time.time() - t0, 2)

        eval_m = ~cal_mask
        sites_ev = te_w["site"].astype(str).to_numpy()[eval_m]
        y_ev = pd.Categorical(sites_ev).codes
        cv_ev = StratifiedKFold(n_splits=min(5, int(pd.Series(y_ev).value_counts().min())), shuffle=True, random_state=42)

        def _score_transfer(mat: np.ndarray) -> dict[str, Any]:
            X_ev = np.nan_to_num(mat[eval_m], nan=0.0)
            X_std = StandardScaler().fit_transform(X_ev)
            ls = _site_location_scale_stats(X_std, sites_ev)
            rf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42, n_jobs=4)
            probs = np.zeros((len(y_ev), len(np.unique(y_ev))), dtype=np.float64)
            for tr_i, te_i in cv_ev.split(X_ev, y_ev):
                rf.fit(X_ev[tr_i], y_ev[tr_i])
                probs[te_i] = rf.predict_proba(X_ev[te_i])
            rf_auc = float(roc_auc_score(y_ev, probs, multi_class="ovr", average="macro"))
            return {
                "n_heldout_eval": int(eval_m.sum()),
                "mean_site_eta2_5scanners": ls["mean_site_eta2"],
                "mean_anova_f_5scanners": ls["mean_anova_f"],
                "site_rf_auc_5scanners": round(rf_auc, 4),
            }

        wmh_methods = {
            "Raw_Test": _score_transfer(te_in[w_cols].to_numpy(dtype=np.float64)),
            "ModeB_WBLR": _score_transfer(te_wblr[w_cols].to_numpy(dtype=np.float64)),
            "ModeB_SHASH_HBR": _score_transfer(te_hbr[w_cols].to_numpy(dtype=np.float64)),
        }
        summary["part_c_wmh_3to5_transfer"] = {
            "n_train": int(len(tr_in)),
            "n_test_total": int(len(te_in)),
            "n_features": int(len(w_cols)),
            "wall_sec_wblr": wblr_tx_sec,
            "wall_sec_shash_hbr": hbr_tx_sec,
            "hbr_diagnostics": _summarize_diags(tx_diags),
            "methods": wmh_methods,
        }
        print(
            f"  WMH 3->5 Transfer: W-BLR eta2={wmh_methods['ModeB_WBLR']['mean_site_eta2_5scanners']:.4f} "
            f"(AUC={wmh_methods['ModeB_WBLR']['site_rf_auc_5scanners']:.3f}) | "
            f"SHASH HBR eta2={wmh_methods['ModeB_SHASH_HBR']['mean_site_eta2_5scanners']:.4f} "
            f"(AUC={wmh_methods['ModeB_SHASH_HBR']['site_rf_auc_5scanners']:.3f})",
            flush=True,
        )

    fig_path = OUT_DIR / "fig1_shash_hbr_vs_wblr_combat_covbat.png"
    _plot_figure(summary, fig_path)
    summary["figure"] = str(fig_path.relative_to(REPO_ROOT))
    summary["elapsed_sec"] = round(time.time() - t_start, 1)

    (OUT_DIR / "stage2e_hbr_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    REF_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Done in {summary['elapsed_sec']}s -> {REF_JSON}", flush=True)


if __name__ == "__main__":
    main()
