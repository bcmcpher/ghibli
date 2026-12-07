"""Priority 2 — Track 2B: Distributional, Longitudinal, Optimal-Transport & GPU cVAE Benchmark.

Strict leakage-free 5-fold in-fold out-of-sample (OOS) cross-validation comparing 10 multi-site
harmonization methods across four real & simulated benchmarks:
  - Baselines: Raw, ComBat, CovBat, W-BLR (Z), W-BLR + CovBat
  - New Track 2B Competitors: ComBat-GAM (nonlinear splines), CovBat-GAM, Longitudinal ComBat
    (subject random intercepts), Marginal Quantile Barycenter (W1), Ledoit-Wolf Bures-Wasserstein
    Optimal Transport (BW-OT), Quantile + BW-OT (Gaussian-copula OT), and GPU PyTorch
    Site-Adversarial Conditional VAE (Adv-cVAE on RTX 5080).

Cohorts evaluated (all from already-cached TSVs, zero new NIfTI extractions):
  - Part A: Real ON-Harmony 4 modalities (T1w, T2w, bold, dwi; traveling subjects)
  - Part B: Real IXI Lifespan (n=563, 3 hospital vendors, ages 20-86; volumetrics & 19 IQMs)
  - Part C: Real ABIDE-I 17-site scaling (n=1,101; OOS site removal + human-fail preservation)
  - Part D: Simulated 6-site multimodal OOS stress test (Sim T1w n=216, small-N Sim bold/dwi n=72)
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

from ghibli.harmonization.combat import fit_transform_combat_split, fit_transform_covbat_split
from ghibli.harmonization.distributional import (
    fit_transform_adversarial_cvae_split,
    fit_transform_bures_wasserstein_ot_split,
    fit_transform_combat_gam_split,
    fit_transform_longitudinal_combat_split,
    fit_transform_quantile_barycenter_split,
)
from ghibli.harmonization.normative import (
    fit_predict_normative_zscores,
    fit_transform_wblr_covbat_split,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT_DIR = Path("benchmark_output/10a_priority2b_distributional_harmonization")
REF_JSON = Path("benchmarks/references/priority2b_distributional_harmonization.json")

ONH_DIR = Path("benchmark_output/03a_empirical_site_variance")
SIM_DIR = Path("benchmark_output/03_harmonization_benchmark")
IXI_FEAT = Path("benchmark_output/09a_stage4_ixi_lifespan_covariates/ixi_features.tsv")
IXI_MAN = Path("/media/data/qc-studio/data/external_cohorts/ixi/ixi_manifest.tsv")
ABIDE_FEAT = Path("benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv")

T1_CORE = [
    "iqm_snr_total",
    "iqm_snr_wm",
    "iqm_snr_gm",
    "iqm_snr_csf",
    "iqm_snrd_total",
    "iqm_cnr",
    "iqm_cjv",
    "iqm_wm2max",
    "iqm_efc",
    "iqm_fber",
    "iqm_qi1",
    "iqm_qi2",
    "iqm_inu_med",
    "iqm_inu_range",
    "iqm_fwhm_x",
    "iqm_fwhm_y",
    "iqm_fwhm_z",
    "iqm_fwhm_avg",
    "iqm_summary_fg_mean",
]

BOLD_CORE = [
    "iqm_snr",
    "iqm_efc",
    "iqm_fber",
    "iqm_fwhm_x",
    "iqm_fwhm_y",
    "iqm_fwhm_z",
    "iqm_fwhm_avg",
    "iqm_gsr_x",
    "iqm_gsr_y",
    "iqm_tsnr",
    "iqm_dvars_nstd",
    "iqm_dvars_std",
    "iqm_fd_mean",
    "iqm_aqi",
    "iqm_aor",
    "iqm_global_signal_cv",
]

DWI_CORE = [
    "iqm_raw_neighbor_corr",
    "iqm_raw_coherence_index",
    "iqm_raw_b0_snr",
    "iqm_snr_shell_high",
    "iqm_piesno_sigma",
    "iqm_spikes_ppm",
    "iqm_efc_b0",
    "iqm_gsr_x_b0",
    "iqm_gsr_y_b0",
    "iqm_fwhm_avg_b0",
    "iqm_mean_fd",
]

IXI_VOL_COLS = [
    "vol_icv_ml",
    "vol_gm_vol_ml",
    "vol_wm_vol_ml",
    "vol_csf_vol_ml",
    "vol_bpf",
    "vol_gm_frac",
    "vol_wm_frac",
    "vol_csf_frac",
    "vol_ventricle_frac",
    "vol_mtl_gm_frac",
    "vol_frontal_gm_frac",
]

SplitFn = Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]


def _cov_frob_discrepancy(x: np.ndarray, sites: np.ndarray) -> float:
    """Mean pairwise Frobenius distance between per-site standardized covariance matrices."""
    mu = np.mean(x, axis=0)
    sd = np.std(x, axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    z = (x - mu) / sd
    covs: list[np.ndarray] = []
    for s in np.unique(sites):
        xs = z[sites == s]
        if xs.shape[0] >= 5:
            covs.append(np.cov(xs.T))
    if len(covs) < 2:
        return 0.0
    dists = [
        float(np.linalg.norm(covs[i] - covs[j], ord="fro"))
        for i in range(len(covs))
        for j in range(i + 1, len(covs))
    ]
    return float(np.mean(dists))


def _site_eta2_mean(x: np.ndarray, sites: np.ndarray) -> float:
    eta2s: list[float] = []
    for j in range(x.shape[1]):
        col = x[:, j]
        gm = float(np.mean(col))
        ss_tot = float(np.sum((col - gm) ** 2))
        if ss_tot <= 1e-12:
            eta2s.append(0.0)
            continue
        ss_bet = sum(
            float(np.sum(sites == s)) * (float(np.mean(col[sites == s])) - gm) ** 2
            for s in np.unique(sites)
        )
        eta2s.append(ss_bet / ss_tot)
    return float(np.mean(eta2s))


def _eval_strict_oos_cv(
    df: pd.DataFrame,
    cols: list[str],
    site_col: str,
    methods: dict[str, SplitFn],
    *,
    reg_target_col: str | None = None,
    bin_target_col: str | None = None,
    subj_id_col: str | None = None,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict in-fold OOS CV: fit each harmonizer & evaluator solely on tr, score on te."""
    sites = df[site_col].astype(str).to_numpy()
    uniq_s, y_site = np.unique(sites, return_inverse=True)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    results: dict[str, Any] = {}
    for m_name, fn in methods.items():
        t_m = time.time()
        site_rf_probs = np.zeros((len(df), uniq_s.size), dtype=np.float64)
        site_lr_probs = np.zeros((len(df), uniq_s.size), dtype=np.float64)
        oos_x = np.zeros((len(df), len(cols)), dtype=np.float64)
        reg_pred = np.zeros(len(df), dtype=np.float64) if reg_target_col else None
        bin_pred = np.zeros(len(df), dtype=np.float64) if bin_target_col else None
        subj_hits = 0
        subj_total = 0

        for tr, te in skf.split(df, y_site):
            dtr = df.iloc[tr].reset_index(drop=True)
            dte = df.iloc[te].reset_index(drop=True)
            tr_h, te_h = fn(dtr, dte)
            xtr = tr_h[cols].to_numpy(dtype=np.float64)
            xte = te_h[cols].to_numpy(dtype=np.float64)
            xtr = np.nan_to_num(xtr, nan=0.0, posinf=0.0, neginf=0.0)
            xte = np.nan_to_num(xte, nan=0.0, posinf=0.0, neginf=0.0)
            oos_x[te] = xte

            rf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
            rf.fit(xtr, y_site[tr])
            site_rf_probs[te] = rf.predict_proba(xte)

            sc = StandardScaler()
            xtr_s = sc.fit_transform(xtr)
            xte_s = sc.transform(xte)
            lr = LogisticRegression(max_iter=1000, C=1.0, random_state=seed)
            lr.fit(xtr_s, y_site[tr])
            site_lr_probs[te] = lr.predict_proba(xte_s)

            if reg_target_col is not None and reg_pred is not None:
                y_r = df[reg_target_col].to_numpy(dtype=np.float64)
                reg = Ridge(alpha=1.0)
                reg.fit(xtr_s, y_r[tr])
                reg_pred[te] = reg.predict(xte_s)

            if bin_target_col is not None and bin_pred is not None:
                y_b = df[bin_target_col].to_numpy(dtype=int)
                clf_b = RandomForestClassifier(
                    n_estimators=200, class_weight="balanced", random_state=seed, n_jobs=1
                )
                clf_b.fit(xtr, y_b[tr])
                bin_pred[te] = clf_b.predict_proba(xte)[:, 1]

            if subj_id_col is not None:
                u_tr = dtr[subj_id_col].astype(str).to_numpy()
                u_te = dte[subj_id_col].astype(str).to_numpy()
                knn = KNeighborsClassifier(n_neighbors=1, metric="cosine")
                knn.fit(xtr_s, u_tr)
                u_pred = knn.predict(xte_s)
                in_tr = np.isin(u_te, u_tr)
                subj_hits += int(np.sum(u_pred[in_tr] == u_te[in_tr]))
                subj_total += int(np.sum(in_tr))

        skews = [abs(float(stats.skew(oos_x[:, j]))) for j in range(len(cols))]
        sw_bad = 0
        for j in range(len(cols)):
            try:
                if float(stats.shapiro(oos_x[:500, j]).pvalue) < 0.05:
                    sw_bad += 1
            except Exception:
                pass

        rec: dict[str, Any] = {
            "oos_rf_site_auc": round(
                float(roc_auc_score(y_site, site_rf_probs, multi_class="ovr", average="macro")), 4
            ),
            "oos_lr_site_auc": round(
                float(roc_auc_score(y_site, site_lr_probs, multi_class="ovr", average="macro")), 4
            ),
            "oos_site_eta2": round(_site_eta2_mean(oos_x, sites), 5),
            "oos_cov_frob": round(_cov_frob_discrepancy(oos_x, sites), 3),
            "oos_mean_abs_skew": round(float(np.mean(skews)), 4),
            "oos_shapiro_nonnormal_pct": round(100.0 * sw_bad / len(cols), 1),
            "runtime_sec": round(time.time() - t_m, 2),
        }
        if reg_target_col is not None and reg_pred is not None:
            y_r = df[reg_target_col].to_numpy(dtype=np.float64)
            rec[f"oos_{reg_target_col}_r2"] = round(float(r2_score(y_r, reg_pred)), 4)
        if bin_target_col is not None and bin_pred is not None:
            y_b = df[bin_target_col].to_numpy(dtype=int)
            rec[f"oos_{bin_target_col}_roc_auc"] = round(float(roc_auc_score(y_b, bin_pred)), 4)
        if subj_id_col is not None and subj_total > 0:
            rec["oos_subject_1nn_acc"] = round(float(subj_hits / subj_total), 4)
        results[m_name] = rec
        print(f"    {m_name:18s}: {rec}", flush=True)
    return results


def _build_methods(
    cols: list[str],
    site_col: str,
    *,
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    subject_col: str | None = None,
    include_wblr: bool = True,
    device: str = "auto",
    cvae_epochs: int = 160,
) -> dict[str, SplitFn]:
    m: dict[str, SplitFn] = {
        "raw": lambda tr, te: (tr.copy(), te.copy()),
        "combat": lambda tr, te: fit_transform_combat_split(
            tr, te, cols, site_col=site_col, covar_cols=covar_cols
        ),
        "covbat": lambda tr, te: fit_transform_covbat_split(
            tr, te, cols, site_col=site_col, covar_cols=covar_cols
        ),
    }
    if include_wblr:
        m["wblr_z"] = lambda tr, te: fit_predict_normative_zscores(
            tr, te, cols, site_col=site_col, covar_cols=covar_cols
        )
        m["wblr_covbat"] = lambda tr, te: fit_transform_wblr_covbat_split(
            tr, te, cols, site_col=site_col, covar_cols=covar_cols
        )
    if spline_cols:
        m["combat_gam"] = lambda tr, te: fit_transform_combat_gam_split(
            tr, te, cols, site_col=site_col, covar_cols=covar_cols, spline_cols=spline_cols
        )
        m["covbat_gam"] = lambda tr, te: fit_transform_combat_gam_split(
            tr,
            te,
            cols,
            site_col=site_col,
            covar_cols=covar_cols,
            spline_cols=spline_cols,
            use_covbat=True,
        )
    if subject_col:
        m["long_combat"] = lambda tr, te: fit_transform_longitudinal_combat_split(
            tr,
            te,
            cols,
            site_col=site_col,
            subject_col=subject_col,
            covar_cols=covar_cols,
        )
    m["quantile_w1"] = lambda tr, te: fit_transform_quantile_barycenter_split(
        tr, te, cols, site_col=site_col, covar_cols=covar_cols, spline_cols=spline_cols
    )
    m["bw_ot"] = lambda tr, te: fit_transform_bures_wasserstein_ot_split(
        tr,
        te,
        cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        quantile_pre=False,
    )
    m["quantile_bw_ot"] = lambda tr, te: fit_transform_bures_wasserstein_ot_split(
        tr,
        te,
        cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        quantile_pre=True,
    )
    m["adv_cvae"] = lambda tr, te: fit_transform_adversarial_cvae_split(
        tr,
        te,
        cols,
        site_col=site_col,
        covar_cols=covar_cols,
        epochs=cvae_epochs,
        device=device,
        seed=42,
    )
    return m


def _plot_summary_figure(report: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=150)

    # Panel A: ON-Harmony T1w OOS RF Site AUC vs Subject 1-NN Identification
    ax = axes[0]
    onh_t1 = report["part_a_on_harmony_4mod"]["T1w"]
    names = list(onh_t1.keys())
    aucs = [onh_t1[k]["oos_rf_site_auc"] for k in names]
    s_acc = [onh_t1[k].get("oos_subject_1nn_acc", 0.0) for k in names]
    x = np.arange(len(names))
    w = 0.38
    ax.bar(x - w / 2, aucs, width=w, label="OOS RF Site AUC (↓)", color="#d95f02")
    ax.bar(x + w / 2, s_acc, width=w, label="Subject 1-NN Acc (↑)", color="#1b9e77")
    ax.axhline(0.5, color="black", ls="--", lw=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("A. Real ON-Harmony T1w (Strict OOS)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Real ABIDE-I 17-Site OOS RF Site AUC vs Human-Fail ROC-AUC
    ax = axes[1]
    ab = report["part_c_abide1_17site"]
    anames = list(ab.keys())
    a_site = [ab[k]["oos_rf_site_auc"] for k in anames]
    a_fail = [ab[k]["oos_human_fail_roc_auc"] for k in anames]
    x2 = np.arange(len(anames))
    ax.bar(x2 - w / 2, a_site, width=w, label="17-Site RF AUC (↓)", color="#7570b3")
    ax.bar(x2 + w / 2, a_fail, width=w, label="Human Fail AUC (↑)", color="#e7298a")
    ax.set_xticks(x2)
    ax.set_xticklabels(anames, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(0.5, 1.05)
    ax.set_title("B. Real ABIDE-I 17-Site Scaling (OOS)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Small-N Sim BOLD & Sim DWI OOS defect_burden R^2 (fixing CovBat OOS collapse!)
    ax = axes[2]
    sb = report["part_d_sim_6site_multimodal"]["bold"]
    sd = report["part_d_sim_6site_multimodal"]["dwi"]
    snames = list(sb.keys())
    r2_b = [max(sb[k]["oos_defect_burden_r2"], -0.5) for k in snames]
    r2_d = [max(sd[k]["oos_defect_burden_r2"], -0.5) for k in snames]
    x3 = np.arange(len(snames))
    ax.bar(x3 - w / 2, r2_b, width=w, label="Sim BOLD OOS R²", color="#386cb0")
    ax.bar(x3 + w / 2, r2_d, width=w, label="Sim DWI OOS R²", color="#66a61e")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x3)
    ax.set_xticklabels(snames, rotation=35, ha="right", fontsize=7.5)
    ax.set_ylim(-0.55, 1.0)
    ax.set_ylabel("OOS defect_burden R² (clamped ≥ -0.5)")
    ax.set_title("C. Small-N OOS Stability (Sim BOLD/DWI)")
    ax.legend(fontsize=7.5, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 2 Track 2B Distributional Benchmark")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--cvae-epochs", type=int, default=160)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev_used = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device
    print(f"[Track 2B] Running on device={dev_used} (CUDA avail={torch.cuda.is_available()})", flush=True)

    # Part A: Real ON-Harmony 4 Modalities (traveling subjects)
    part_a: dict[str, Any] = {}
    for mod, fname, cols in (
        ("T1w", "on_harmony_T1w_iqms.tsv", T1_CORE),
        ("T2w", "on_harmony_T2w_iqms.tsv", T1_CORE),
        ("bold", "on_harmony_bold_iqms.tsv", BOLD_CORE),
        ("dwi", "on_harmony_dwi_iqms.tsv", DWI_CORE),
    ):
        df = pd.read_csv(ONH_DIR / fname, sep="\t")
        use_cols = [c for c in cols if c in df.columns]
        df = df.dropna(subset=use_cols + ["site_id"]).reset_index(drop=True)
        print(f"\n[Track 2B / Part A] ON-Harmony {mod} (n={len(df)}, p={len(use_cols)})", flush=True)
        methods = _build_methods(
            use_cols,
            site_col="site_id",
            subject_col="subject" if "subject" in df.columns else None,
            include_wblr=True,
            device=dev_used,
            cvae_epochs=args.cvae_epochs,
        )
        part_a[mod] = _eval_strict_oos_cv(
            df,
            use_cols,
            "site_id",
            methods,
            subj_id_col="subject" if "subject" in df.columns else None,
        )

    # Part B: Real IXI Lifespan (n=563, 3 hospital scanners, ages 20-86)
    df_ixi = pd.read_csv(IXI_FEAT, sep="\t")
    man_ixi = pd.read_csv(IXI_MAN, sep="\t")
    meta_cols = [c for c in ("scan_id", "age", "sex", "site") if c in man_ixi.columns]
    df_ixi = df_ixi.drop(columns=[c for c in meta_cols if c != "scan_id" and c in df_ixi.columns]).merge(
        man_ixi[meta_cols], on="scan_id", how="left"
    )
    df_ixi = df_ixi.dropna(subset=["age"] + IXI_VOL_COLS + T1_CORE).copy()
    df_ixi = df_ixi[df_ixi["sex"].isin(["M", "F"])].reset_index(drop=True)
    df_ixi["sex_num"] = (df_ixi["sex"] == "M").astype(np.float64)

    part_b: dict[str, Any] = {}
    for label, cols in (("volumetrics_11", IXI_VOL_COLS), ("iqms_19", T1_CORE)):
        print(f"\n[Track 2B / Part B] IXI Lifespan {label} (n={len(df_ixi)}, p={len(cols)})", flush=True)
        methods_b = _build_methods(
            cols,
            site_col="site",
            covar_cols=["age", "sex_num"],
            spline_cols=["age"],
            include_wblr=False,  # W-BLR Z intentionally residualizes age/sex; already audited in 09a
            device=dev_used,
            cvae_epochs=args.cvae_epochs,
        )
        part_b[label] = _eval_strict_oos_cv(
            df_ixi, cols, "site", methods_b, reg_target_col="age"
        )

    # Part C: Real ABIDE-I 17-Site Scaling (n=1,101)
    df_ab = pd.read_csv(ABIDE_FEAT, sep="\t")
    site_counts = df_ab["site"].value_counts()
    keep_sites = site_counts[site_counts >= 10].index.tolist()
    df_ab = (
        df_ab[df_ab["site"].isin(keep_sites) & df_ab["human_fail"].isin([0, 1])]
        .dropna(subset=T1_CORE)
        .copy()
        .reset_index(drop=True)
    )
    df_ab["age_fill"] = df_ab["age"].fillna(df_ab["age"].median())
    df_ab["sex_num"] = (df_ab["sex"] == "M").astype(np.float64)
    print(f"\n[Track 2B / Part C] ABIDE-I 17-Site (n={len(df_ab)}, sites={df_ab['site'].nunique()})", flush=True)
    methods_c = _build_methods(
        T1_CORE,
        site_col="site",
        covar_cols=["age_fill", "sex_num"],
        spline_cols=["age_fill"],
        include_wblr=False,  # W-BLR+CovBat OOS already logged in 09c (0.8774); keep runtime crisp
        device=dev_used,
        cvae_epochs=args.cvae_epochs,
    )
    part_c = _eval_strict_oos_cv(
        df_ab, T1_CORE, "site", methods_c, bin_target_col="human_fail"
    )

    # Part D: Simulated 6-site multimodal OOS stress test (incl. small-N Sim bold/dwi n=72)
    part_d: dict[str, Any] = {}
    for mod, sub_dir, cols in (
        ("T1w", "sim_T1w", T1_CORE),
        ("bold", "sim_bold", BOLD_CORE),
        ("dwi", "sim_dwi", DWI_CORE),
    ):
        df_s = pd.read_csv(SIM_DIR / sub_dir / "manifest.tsv", sep="\t")
        use_cols = [c for c in cols if c in df_s.columns]
        df_s = df_s.dropna(subset=use_cols + ["site_id", "defect_burden"]).reset_index(drop=True)
        print(f"\n[Track 2B / Part D] Sim 6-Site {mod} (n={len(df_s)}, p={len(use_cols)})", flush=True)
        methods_d = _build_methods(
            use_cols,
            site_col="site_id",
            include_wblr=True,
            device=dev_used,
            cvae_epochs=args.cvae_epochs,
        )
        part_d[mod] = _eval_strict_oos_cv(
            df_s, use_cols, "site_id", methods_d, reg_target_col="defect_burden"
        )

    fig_path = OUT_DIR / "fig1_priority2b_distributional_harmonization.png"
    report = {
        "device": dev_used,
        "cvae_epochs": args.cvae_epochs,
        "part_a_on_harmony_4mod": part_a,
        "part_b_ixi_lifespan": part_b,
        "part_c_abide1_17site": part_c,
        "part_d_sim_6site_multimodal": part_d,
        "figure": str(fig_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    _plot_summary_figure(report, fig_path)
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2))
    print(f"\n[Track 2B] Complete in {report['elapsed_sec']}s -> {REF_JSON}", flush=True)


if __name__ == "__main__":
    main()
