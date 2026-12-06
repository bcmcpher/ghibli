"""Stage 2E Benchmark: PCNtoolkit Warped-BLR vs. ComBat vs. CovBat vs. W-BLR+CovBat Hybrid.

Empirically tests the hypotheses laid out in `discussions/harmonization-addendum-pcntoolkit.md`
directly on cached real traveling-subject cohorts (`ON-Harmony`, 8 scanners across `T1w`, `T2w`,
`bold`, `dwi`) and curated 6-scanner simulated artifact cohorts (`T1w`, `bold`, `dwi`):

1. **Part A — Real ON-Harmony 8-Scanner Benchmark (`T1w`, `T2w`, `bold`, `dwi`):**
   Head-to-head comparison of `Raw`, `ComBat`, `CovBat`, `PCNtoolkit W-BLR (Y_harm)` (Mode A),
   `PCNtoolkit W-BLR (Z-scores)` (Mode B), and `Hybrid (W-BLR Z + CovBat)` across marginal
   location/scale (`ANOVA F`, `Levene`), non-Gaussianity (`|Skew|`, Shapiro-Wilk `%`),
   multivariate covariance/correlation Frobenius divergence, and `Site LR / RF AUC`.
2. **Part B — Ground-Truth Simulated Multi-Site + Artifacts (`T1w`, `bold`, `dwi`) &
   Site x Defect-Burden Confounding Stress Test:**
   Evaluates whether Warped BLR / Hybrid preserves continuous `defect_burden R²` while removing
   site shifts under both balanced and site-confounded designs (including strict out-of-sample
   fold-safe `fit_predict_normative_zscores`).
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
    fit_predict_normative_zscores,
    fit_transform_wblr_covbat_split,
    harmonize_pcntoolkit,
    harmonize_wblr_covbat,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STAGE2A_DIR = REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance"
DEFAULT_STAGE2_DIR = REPO_ROOT / "benchmark_output" / "03_harmonization_benchmark"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "04d_pcntoolkit_comparison"
DEFAULT_REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2e_pcntoolkit_comparison.json"

CORE_IQMS: dict[str, list[str]] = {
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


def _usable_cols(df: pd.DataFrame, candidates: list[str]) -> list[str]:
    out = []
    for c in candidates:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.isna().mean() < 0.05 and float(s.std(skipna=True)) > 1e-8:
            out.append(c)
    return out


def _eval_stage(
    df: pd.DataFrame,
    cols: list[str],
    site_col: str = "site_id",
    burden_col: str | None = None,
) -> dict[str, Any]:
    X = df[cols].to_numpy(dtype=np.float64)
    sites = df[site_col].astype(str).to_numpy()
    X_std = StandardScaler().fit_transform(X)

    loc_scale = _site_location_scale_stats(X_std, sites)
    cov_frob, corr_frob = _covariance_and_correlation_divergence(X_std, sites)
    cov_corr = {
        "covariance_frobenius_dist": round(float(cov_frob), 4),
        "correlation_frobenius_dist": round(float(corr_frob), 4),
    }

    # Non-Gaussianity profile
    skews = np.abs(stats.skew(X, axis=0, nan_policy="omit"))
    sw_rej = 0
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) >= 8 and float(np.std(col)) > 1e-8:
            _, p = stats.shapiro(col[: min(len(col), 5000)])
            if p < 0.01:
                sw_rej += 1

    # Site identifiability (5-fold stratified CV)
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
        **cov_corr,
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


def _run_six_methods(
    df: pd.DataFrame,
    cols: list[str],
    site_col: str = "site_id",
    burden_col: str | None = None,
) -> dict[str, Any]:
    sub = df.dropna(subset=cols).reset_index(drop=True)
    results: dict[str, Any] = {
        "n_scans": int(len(sub)),
        "n_sites": int(sub[site_col].nunique()),
        "n_features": int(len(cols)),
    }
    variants = {
        "raw": sub,
        "combat": harmonize_combat(sub, cols, site_col=site_col),
        "covbat": harmonize_covbat(sub, cols, site_col=site_col),
        "pcntoolkit_wblr_harm": harmonize_pcntoolkit(sub, cols, site_col=site_col, return_zscores=False),
        "pcntoolkit_wblr_z": harmonize_pcntoolkit(sub, cols, site_col=site_col, return_zscores=True),
        "hybrid_wblr_covbat": harmonize_wblr_covbat(sub, cols, site_col=site_col),
    }
    for name, vdf in variants.items():
        results[name] = _eval_stage(vdf, cols, site_col=site_col, burden_col=burden_col)
    return results


def _run_confounded_oos_stress_test(sim_t1_df: pd.DataFrame, cols: list[str]) -> dict[str, Any]:
    """Stress-test site x defect_burden confounding with strict out-of-sample 5-fold CV."""
    df = sim_t1_df.dropna(subset=[*cols, "defect_burden"]).reset_index(drop=True)
    # Create a strong site x defect_burden correlation (~0.62) by assigning site-tiered burden windows
    site_order = sorted(df["site_id"].astype(str).unique().tolist())
    keep_idx: list[int] = []
    for rank, site in enumerate(site_order):
        sdf = df[df["site_id"].astype(str) == site]
        q_lo = 0.0 if rank < 2 else (0.15 if rank < 4 else 0.35)
        q_hi = 0.65 if rank < 2 else (0.85 if rank < 4 else 1.0)
        lo_v, hi_v = np.quantile(sdf["defect_burden"], [q_lo, q_hi])
        chosen = sdf[(sdf["defect_burden"] >= lo_v) & (sdf["defect_burden"] <= hi_v)]
        keep_idx.extend(chosen.index.tolist())
    cdf = df.loc[sorted(set(keep_idx))].reset_index(drop=True)

    # Quantify actual site-burden correlation (eta^2 of defect_burden by site)
    sites = cdf["site_id"].astype(str).to_numpy()
    y = cdf["defect_burden"].to_numpy(dtype=np.float64)
    groups = [y[sites == s] for s in sorted(pd.unique(sites))]
    f_conf, _ = stats.f_oneway(*groups)
    grand = float(np.mean(y))
    eta2_conf = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups) / (
        float(np.sum((y - grand) ** 2)) + 1e-10
    )

    # Full-table comparison across all 6 methods (both unadjusted and covariate-protected where supported)
    summary: dict[str, Any] = {
        "n_scans": int(len(cdf)),
        "n_sites": int(cdf["site_id"].nunique()),
        "confounding_site_burden_anova_f": round(float(f_conf), 3),
        "confounding_site_burden_eta2": round(float(eta2_conf), 4),
        "unadjusted": _run_six_methods(cdf, cols, site_col="site_id", burden_col="defect_burden"),
    }

    # Strict out-of-sample (fold-safe) 5-fold CV across ALL 5 methods (zero test leakage)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    uniq_sites = sorted(pd.unique(sites).tolist())
    y_site_idx = np.searchsorted(uniq_sites, sites)

    oos_methods: dict[str, Any] = {
        "raw": lambda tr, te: (tr, te),
        "combat": lambda tr, te: fit_transform_combat_split(tr, te, cols, site_col="site_id"),
        "covbat": lambda tr, te: fit_transform_covbat_split(tr, te, cols, site_col="site_id"),
        "pcntoolkit_wblr_z": lambda tr, te: fit_predict_normative_zscores(tr, te, cols, site_col="site_id"),
        "hybrid_wblr_covbat": lambda tr, te: fit_transform_wblr_covbat_split(tr, te, cols, site_col="site_id"),
    }
    oos_preds: dict[str, np.ndarray] = {m: np.zeros(len(cdf), dtype=np.float64) for m in oos_methods}
    oos_lr_probs: dict[str, np.ndarray] = {
        m: np.zeros((len(cdf), len(uniq_sites)), dtype=np.float64) for m in oos_methods
    }
    oos_rf_probs: dict[str, np.ndarray] = {
        m: np.zeros((len(cdf), len(uniq_sites)), dtype=np.float64) for m in oos_methods
    }

    for tr, te in skf.split(cdf, y_site_idx):
        tr_df = cdf.iloc[tr].reset_index(drop=True)
        te_df = cdf.iloc[te].reset_index(drop=True)
        y_tr_b = tr_df["defect_burden"].to_numpy(dtype=np.float64)

        for mname, fn in oos_methods.items():
            tr_h, te_h = fn(tr_df, te_df)
            X_tr_h = tr_h[cols].to_numpy(dtype=np.float64)
            X_te_h = te_h[cols].to_numpy(dtype=np.float64)

            reg = Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
            reg.fit(X_tr_h, y_tr_b)
            oos_preds[mname][te] = reg.predict(X_te_h)

            lr = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, random_state=42))])
            lr.fit(X_tr_h, y_site_idx[tr])
            oos_lr_probs[mname][te] = lr.predict_proba(X_te_h)

            rf = Pipeline([("sc", StandardScaler()), ("rf", RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42))])
            rf.fit(X_tr_h, y_site_idx[tr])
            oos_rf_probs[mname][te] = rf.predict_proba(X_te_h)

    oos_by_method: dict[str, dict[str, float]] = {}
    for mname in oos_methods:
        oos_by_method[mname] = {
            "defect_burden_r2": round(float(r2_score(y, oos_preds[mname])), 4),
            "site_linear_auc": round(
                float(roc_auc_score(y_site_idx, oos_lr_probs[mname], multi_class="ovr", average="macro")), 4
            ),
            "site_rf_auc": round(
                float(roc_auc_score(y_site_idx, oos_rf_probs[mname], multi_class="ovr", average="macro")), 4
            ),
        }

    summary["strict_oos_5fold_cv"] = {
        "raw_defect_burden_r2": oos_by_method["raw"]["defect_burden_r2"],
        "combat_oos_defect_burden_r2": oos_by_method["combat"]["defect_burden_r2"],
        "covbat_oos_defect_burden_r2": oos_by_method["covbat"]["defect_burden_r2"],
        "pcntoolkit_wblr_z_oos_defect_burden_r2": oos_by_method["pcntoolkit_wblr_z"]["defect_burden_r2"],
        "hybrid_wblr_covbat_oos_defect_burden_r2": oos_by_method["hybrid_wblr_covbat"]["defect_burden_r2"],
        "by_method": oos_by_method,
    }
    return summary


def _plot_figure(summary: dict[str, Any], fig_dir: Path) -> str:
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(16.8, 5.0))

    methods = [
        ("raw", "Raw", "#7f7f7f"),
        ("combat", "ComBat", "#1f77b4"),
        ("covbat", "CovBat", "#2ca02c"),
        ("pcntoolkit_wblr_harm", "W-BLR\n(Y_harm)", "#ff7f0e"),
        ("pcntoolkit_wblr_z", "W-BLR\n(Z-score)", "#9467bd"),
        ("hybrid_wblr_covbat", "Hybrid\n(W-BLR+CovBat)", "#d62728"),
    ]
    mods = [m for m in ("T1w", "T2w", "bold", "dwi") if m in summary["part_a_on_harmony"]]
    x = np.arange(len(mods))
    w = 0.13

    # Panel A: Non-Gaussianity (Mean |Skewness|) across real ON-Harmony modalities
    for i, (mkey, lbl, col) in enumerate(methods):
        vals = [summary["part_a_on_harmony"][m][mkey]["mean_abs_skewness"] for m in mods]
        axes[0].bar(x + (i - 2.5) * w, vals, w, label=lbl, color=col, alpha=0.9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(mods, fontsize=9)
    axes[0].set_ylabel("Mean |Skewness| (↓ More Gaussian)")
    axes[0].set_title("A. ON-Harmony IQM Skewness Reduction", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Multivariate Nonlinear Site RF AUC across real ON-Harmony modalities
    for i, (mkey, lbl, col) in enumerate(methods):
        vals = [summary["part_a_on_harmony"][m][mkey]["site_rf_auc"] for m in mods]
        axes[1].bar(x + (i - 2.5) * w, vals, w, label=lbl, color=col, alpha=0.9)
    axes[1].axhline(0.5, color="black", ls="--", lw=0.9, label="Chance (0.50)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(mods, fontsize=9)
    axes[1].set_ylim(0.0, 1.08)
    axes[1].set_ylabel("Nonlinear Site RF AUC (↓ Better Removal)")
    axes[1].set_title("B. ON-Harmony Residual Nonlinear Site AUC", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Ground-Truth Simulated Multimodal Defect Burden R^2
    s_mods = [m for m in ("T1w", "bold", "dwi") if m in summary["part_b_simulated_multisite"]]
    xs = np.arange(len(s_mods))
    for i, (mkey, lbl, col) in enumerate(methods):
        vals = [summary["part_b_simulated_multisite"][m][mkey]["defect_burden_r2"] for m in s_mods]
        axes[2].bar(xs + (i - 2.5) * w, vals, w, label=lbl, color=col, alpha=0.9)
    axes[2].set_xticks(xs)
    axes[2].set_xticklabels([f"Sim {m}" for m in s_mods], fontsize=9)
    axes[2].set_ylim(0.0, 1.05)
    axes[2].set_ylabel("5-Fold CV Defect Burden R² (↑ Better)")
    axes[2].set_title("C. Ground-Truth Artifact Signal Preservation", fontweight="bold")
    axes[2].legend(fontsize=7.2, loc="lower right", ncol=2)
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Stage 2E: PCNtoolkit Warped-BLR vs. ComBat vs. CovBat vs. W-BLR+CovBat Hybrid",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout()
    out_p = fig_dir / "fig1_pcntoolkit_vs_combat_covbat.png"
    fig.savefig(out_p, dpi=180)
    plt.close(fig)
    return str(out_p)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2E PCNtoolkit vs ComBat/CovBat benchmark.")
    parser.add_argument("--stage2a-dir", type=Path, default=DEFAULT_STAGE2A_DIR)
    parser.add_argument("--stage2-dir", type=Path, default=DEFAULT_STAGE2_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ref-json", type=Path, default=DEFAULT_REF_JSON)
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ref_json.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "part_a_on_harmony": {},
        "part_b_simulated_multisite": {},
        "part_c_confounded_t1w_stress_test": {},
    }

    print("[Part A] Running 6-method comparison on real ON-Harmony (T1w, T2w, bold, dwi)...", flush=True)
    for mod in ("T1w", "T2w", "bold", "dwi"):
        tsv = args.stage2a_dir / f"on_harmony_{mod}_iqms.tsv"
        if not tsv.exists():
            continue
        df = pd.read_csv(tsv, sep="\t")
        cols = _usable_cols(df, CORE_IQMS[mod])
        summary["part_a_on_harmony"][mod] = _run_six_methods(df, cols, site_col="site_id")
        r = summary["part_a_on_harmony"][mod]
        print(
            f"  ON-Harmony {mod:4s}: Skew raw={r['raw']['mean_abs_skewness']:.2f} "
            f"-> covbat={r['covbat']['mean_abs_skewness']:.2f} "
            f"-> wblr_z={r['pcntoolkit_wblr_z']['mean_abs_skewness']:.2f} "
            f"-> hybrid={r['hybrid_wblr_covbat']['mean_abs_skewness']:.2f} | "
            f"RF_AUC covbat={r['covbat']['site_rf_auc']:.3f} "
            f"wblr_z={r['pcntoolkit_wblr_z']['site_rf_auc']:.3f} "
            f"hybrid={r['hybrid_wblr_covbat']['site_rf_auc']:.3f}",
            flush=True,
        )

    print("[Part B] Running 6-method comparison on curated 6-site simulated cohorts...", flush=True)
    sim_t1_df: pd.DataFrame | None = None
    sim_t1_cols: list[str] = []
    for mod in ("T1w", "bold", "dwi"):
        tsv = args.stage2_dir / f"sim_{mod}" / "manifest.tsv"
        if not tsv.exists():
            continue
        df = pd.read_csv(tsv, sep="\t")
        cols = _usable_cols(df, CORE_IQMS[mod])
        if mod == "T1w":
            sim_t1_df = df
            sim_t1_cols = cols
        summary["part_b_simulated_multisite"][mod] = _run_six_methods(
            df, cols, site_col="site_id", burden_col="defect_burden"
        )
        r = summary["part_b_simulated_multisite"][mod]
        print(
            f"  Sim {mod:4s}: R2 raw={r['raw']['defect_burden_r2']:.3f} "
            f"combat={r['combat']['defect_burden_r2']:.3f} "
            f"covbat={r['covbat']['defect_burden_r2']:.3f} "
            f"wblr_h={r['pcntoolkit_wblr_harm']['defect_burden_r2']:.3f} "
            f"wblr_z={r['pcntoolkit_wblr_z']['defect_burden_r2']:.3f} "
            f"hybrid={r['hybrid_wblr_covbat']['defect_burden_r2']:.3f}",
            flush=True,
        )

    if sim_t1_df is not None and sim_t1_cols:
        print("[Part C] Running Site x Defect-Burden Confounding + Strict OOS 5-Fold CV...", flush=True)
        summary["part_c_confounded_t1w_stress_test"] = _run_confounded_oos_stress_test(
            sim_t1_df, sim_t1_cols
        )
        c = summary["part_c_confounded_t1w_stress_test"]
        print(
            f"  Confounded T1w (site-burden eta2={c['confounding_site_burden_eta2']:.3f}): "
            f"OOS R2 raw={c['strict_oos_5fold_cv']['raw_defect_burden_r2']:.3f} "
            f"-> wblr_z_oos={c['strict_oos_5fold_cv']['pcntoolkit_wblr_z_oos_defect_burden_r2']:.3f}",
            flush=True,
        )

    fig_p = _plot_figure(summary, args.out_dir / "figures")
    summary["figure_path"] = fig_p
    summary["elapsed_sec"] = round(time.time() - t0, 1)

    (args.out_dir / "stage2e_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    args.ref_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Done in {summary['elapsed_sec']}s -> {args.ref_json}", flush=True)


if __name__ == "__main__":
    main()
