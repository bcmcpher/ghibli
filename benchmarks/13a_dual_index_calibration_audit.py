"""Track V1.1 + V1.2 Calibration Audit for GHIBLI Dual-Index Quality (Q_abs + Q_rel_pct).

Compares legacy vs. calibrated Dual-Index estimators on staged real & mirror-twin cohorts:
  - Part 1 (V1.1 Q_rel_pct): Legacy unadjusted `chi2.sf(D^2, df=p)` vs. LOO/CV predictive
    log-Student-t (`calibration_mode="loo_log_t"`):
      * Clean OOS uniformity on IXI (3 vendors, n=581) and ABIDE-I clean (17 sites, n=741)
      * In-sample `fit_transform` cross-fitted uniformity on IXI (age/sex adjusted)
      * Small-N calibration curve (n in {8, 12, 15, 25, 50, 100}) for FPR@10%, FPR@5%, & AUC
      * Whole-site failure + transient artifact 2D plane separation (IXI stress test)
  - Part 2 (V1.2 Q_abs): Legacy symmetric `logit` vs. skew-aware convex `cloglog`:
      * ABIDE-I 17-site strictly unseen-site LOSO (AUC, Brier, ECE, >90% ceiling rate)
      * External zero-shot clinical DS030 (n=265; AUC, ECE, >90% rate, Ex/Db/Ac medians)
      * Real MR-ART clinical motion (n=436; Score 1/2/3 medians & 1v3 AUC)
      * Independent FastSurfer GPU downstream linearity (n=30; Pearson r & Spearman rho)

Outputs:
  - `benchmarks/references/validation_v1_dual_index_calibration.json`
  - `benchmark_output/13a_dual_index_calibration_audit/fig1_dual_index_calibration_before_after.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kstest, spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

from ghibli.iqm.quality_index import (
    DEFAULT_T1W_Q_ABS_PRESET,
    ScannerInvariantQualityModel,
    SiteRelativeQualityCalibrator,
    classify_dual_quality,
    load_default_t1w_q_abs_model,
)

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "benchmark_output" / "13a_dual_index_calibration_audit"
REF_JSON = REPO / "benchmarks" / "references" / "validation_v1_dual_index_calibration.json"


def _ece(y_true: np.ndarray, p_pred: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (p_pred >= lo) & (p_pred <= hi if hi == 1.0 else p_pred < hi)
        if m.any():
            ece += float(m.sum() / len(y_true)) * abs(float(y_true[m].mean() - p_pred[m].mean()))
    return float(ece)


def _site_eta2(vals: np.ndarray, sites: np.ndarray) -> float:
    gm = float(np.mean(vals))
    ss_tot = float(np.sum((vals - gm) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_b = 0.0
    for s in np.unique(sites):
        m = sites == s
        ss_b += float(m.sum()) * (float(np.mean(vals[m])) - gm) ** 2
    return float(ss_b / ss_tot)


def run_v11_q_rel_audit(
    ixi: pd.DataFrame, abide: pd.DataFrame, ramps: pd.DataFrame, mrart: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, Any]]:
    iqm_cols = [c for c in ixi.columns if c.startswith("iqm_") and c in ramps.columns]
    modes: tuple[Literal["chi2", "loo_log_t"], ...] = ("chi2", "loo_log_t")
    out: dict[str, Any] = {"n_iqms": len(iqm_cols)}

    # 1A: IXI 3-site 5-fold OOS clean uniformity
    rng = np.random.default_rng(123)
    ixi_oos: dict[str, Any] = {}
    for mode in modes:
        vals = []
        for _, g in ixi.groupby("site"):
            g = g.reset_index(drop=True)
            idx = rng.permutation(len(g))
            for f_idx in np.array_split(idx, 5):
                tr_mask = np.ones(len(g), dtype=bool)
                tr_mask[f_idx] = False
                cal = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode=mode).fit(
                    g.loc[tr_mask], iqm_cols, site_col="site"
                )
                s_te = cal.transform(g.loc[f_idx], site_col="site")
                assert isinstance(s_te, pd.DataFrame)
                vals.append(s_te["q_rel_pct"].to_numpy())
        v = np.concatenate(vals)
        ixi_oos[mode] = {
            "median": round(float(np.median(v)), 2),
            "pct_gt_90": round(float(np.mean(v > 90.0) * 100.0), 2),
            "pct_gt_98": round(float(np.mean(v > 98.0) * 100.0), 2),
            "fpr_at_10": round(float(np.mean(v < 10.0) * 100.0), 2),
            "fpr_at_5": round(float(np.mean(v < 5.0) * 100.0), 2),
            "ks_uniform": round(float(kstest(v / 100.0, "uniform").statistic), 4),
        }
    out["ixi_clean_oos_uniformity"] = ixi_oos

    # 1B: IXI in-sample fit_transform (with age & sex covariates)
    ixi_cov = ixi.copy()
    ixi_cov["_sex_num"] = ixi_cov["sex"].astype(str).str.lower().isin(["m", "male", "1"]).astype(float)
    ixi_insample: dict[str, Any] = {}
    ixi_insample_arrays: dict[str, np.ndarray] = {}
    for mode in modes:
        cal = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode=mode)
        s_in = cal.fit_transform(ixi_cov, iqm_cols, site_col="site", covar_cols=["age", "_sex_num"])
        assert isinstance(s_in, pd.DataFrame)
        v = s_in["q_rel_pct"].to_numpy()
        ixi_insample_arrays[mode] = v
        ixi_insample[mode] = {
            "median": round(float(np.median(v)), 2),
            "pct_gt_90": round(float(np.mean(v > 90.0) * 100.0), 2),
            "pct_gt_98": round(float(np.mean(v > 98.0) * 100.0), 2),
            "fpr_at_10": round(float(np.mean(v < 10.0) * 100.0), 2),
            "ks_uniform": round(float(kstest(v / 100.0, "uniform").statistic), 4),
        }
    out["ixi_insample_fit_transform"] = ixi_insample

    # 1C: ABIDE-I 17-site clean OOS uniformity
    ab_clean = abide[abide["human_fail"] == 0].copy()
    ab_iqms = [c for c in iqm_cols if c in ab_clean.columns]
    ab_oos: dict[str, Any] = {}
    rng_ab = np.random.default_rng(42)
    for mode in modes:
        vals = []
        for _, g in ab_clean.groupby("site"):
            if len(g) < 12:
                continue
            g = g.reset_index(drop=True)
            idx = rng_ab.permutation(len(g))
            k_folds = min(5, len(g) // 3)
            for f_idx in np.array_split(idx, k_folds):
                tr_mask = np.ones(len(g), dtype=bool)
                tr_mask[f_idx] = False
                if int(tr_mask.sum()) < 8:
                    continue
                cal = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode=mode).fit(
                    g.loc[tr_mask], ab_iqms, site_col="site"
                )
                s_te = cal.transform(g.loc[f_idx], site_col="site")
                assert isinstance(s_te, pd.DataFrame)
                vals.append(s_te["q_rel_pct"].to_numpy())
        v = np.concatenate(vals)
        ab_oos[mode] = {
            "n_eval": int(len(v)),
            "median": round(float(np.median(v)), 2),
            "pct_gt_90": round(float(np.mean(v > 90.0) * 100.0), 2),
            "pct_gt_98": round(float(np.mean(v > 98.0) * 100.0), 2),
            "fpr_at_10": round(float(np.mean(v < 10.0) * 100.0), 2),
            "ks_uniform": round(float(kstest(v / 100.0, "uniform").statistic), 4),
        }
    out["abide_clean_oos_uniformity"] = ab_oos

    # 1D: Small-N sweep on IXI Guys_Philips_1.5T (n in {8, 12, 15, 25, 50, 100}, 25 reps)
    g_guys = ixi[ixi["site"] == "Guys_Philips_1.5T"].reset_index(drop=True)
    r_guys = ramps[(ramps["site"] == "Guys_Philips_1.5T") & (ramps["severity"] >= 0.6)].reset_index(drop=True)
    n_grid = [8, 12, 15, 25, 50, 100]
    small_n: dict[str, dict[str, Any]] = {m: {} for m in modes}
    for n_tr in n_grid:
        for mode in modes:
            fprs10, fprs5, aucs, meds = [], [], [], []
            for rep in range(25):
                r = np.random.default_rng(1000 + rep)
                perm = r.permutation(len(g_guys))
                df_tr = g_guys.iloc[perm[:n_tr]]
                df_cl = g_guys.iloc[perm[n_tr : n_tr + 80]]
                df_ev = pd.concat([df_cl, r_guys], ignore_index=True)
                cal = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode=mode).fit(
                    df_tr, iqm_cols, site_col="site"
                )
                s_ev = cal.transform(df_ev, site_col="site")
                assert isinstance(s_ev, pd.DataFrame)
                pct = s_ev["q_rel_pct"].to_numpy()
                p_cl = pct[: len(df_cl)]
                fprs10.append(float(np.mean(p_cl < 10.0)))
                fprs5.append(float(np.mean(p_cl < 5.0)))
                meds.append(float(np.median(p_cl)))
                y = np.concatenate([np.zeros(len(df_cl)), np.ones(len(r_guys))])
                aucs.append(float(roc_auc_score(y, -pct)))
            small_n[mode][str(n_tr)] = {
                "median_clean": round(float(np.mean(meds)), 2),
                "fpr_at_10_pct": round(float(np.mean(fprs10) * 100.0), 2),
                "fpr_at_5_pct": round(float(np.mean(fprs5) * 100.0), 2),
                "transient_auc": round(float(np.mean(aucs)), 4),
            }
    out["small_n_sweep"] = small_n

    # 1E: Exact 10f Part D whole-site stress plane (paired real MR-ART Score 3 - Score 1 deltas on IXI)
    all_43 = [c for c in abide.columns if c.startswith("iqm_") and c in ixi.columns and c in mrart.columns]
    mr_s1 = mrart[mrart["score"] == 1].set_index("subject")[all_43]
    mr_s3 = mrart[mrart["score"] == 3].set_index("subject")[all_43]
    common_subs = sorted(set(mr_s1.index).intersection(set(mr_s3.index)))
    emp_deltas = (mr_s3.loc[common_subs] - mr_s1.loc[common_subs]).to_numpy(dtype=np.float64)

    rng_d = np.random.default_rng(20261207)
    clean_deploy = ixi.copy().reset_index(drop=True)
    clean_deploy["deploy_site"] = clean_deploy["site"].astype(str)
    clean_deploy["true_regime"] = "clean"

    trans_parts = []
    for s_i, s_name in enumerate(sorted(ixi["site"].unique())):
        sdf = ixi[ixi["site"] == s_name].sample(n=6, random_state=42 + s_i).copy()
        d_idx = rng_d.integers(0, len(emp_deltas), size=len(sdf))
        sdf[all_43] = sdf[all_43].to_numpy(dtype=np.float64) + emp_deltas[d_idx]
        sdf["deploy_site"] = str(s_name)
        sdf["true_regime"] = "transient_artifact"
        trans_parts.append(sdf)
    transient_rows = pd.concat(trans_parts, ignore_index=True)

    whole_bad = ixi[ixi["site"] == "HH_Philips_3T"].sample(n=60, random_state=99).copy()
    d_idx_w = rng_d.integers(0, len(emp_deltas), size=len(whole_bad))
    whole_bad[all_43] = whole_bad[all_43].to_numpy(dtype=np.float64) + emp_deltas[d_idx_w]
    whole_bad["deploy_site"] = "Site_WholeDegraded"
    whole_bad["true_regime"] = "whole_site_degradation"

    keep_cols = all_43 + ["deploy_site", "true_regime"]
    deploy = pd.concat([clean_deploy[keep_cols], transient_rows[keep_cols], whole_bad[keep_cols]], ignore_index=True)

    plane_dfs: dict[str, pd.DataFrame] = {}
    plane_summary: dict[str, Any] = {}
    for mode, link in [("chi2", "logit"), ("loo_log_t", "cloglog")]:
        mod_abs = load_default_t1w_q_abs_model(link=link)
        cal = SiteRelativeQualityCalibrator(min_site_n=8, calibration_mode=mode)
        rel_all = cal.fit_transform(deploy, all_43, site_col="deploy_site")
        assert isinstance(rel_all, pd.DataFrame)

        comb = deploy[["true_regime", "deploy_site"]].rename(columns={"deploy_site": "site"}).copy()
        comb["q_abs"] = mod_abs.predict_q_abs(deploy)
        comb["q_rel_pct"] = rel_all["q_rel_pct"].to_numpy()
        cl_mask = (comb["true_regime"] == "clean").to_numpy()
        qa_thr = float(np.percentile(comb.loc[cl_mask, "q_abs"], 10))
        comb["quadrant"] = classify_dual_quality(
            comb["q_abs"].to_numpy(), comb["q_rel_pct"].to_numpy(), mode="pct", x_thresh=qa_thr, y_thresh=10.0
        )
        comb["qa_thresh"] = qa_thr
        plane_dfs[f"{mode}_{link}"] = comb

        cl = comb[comb["true_regime"] == "clean"]
        tr = comb[comb["true_regime"] == "transient_artifact"]
        ws = comb[comb["true_regime"] == "whole_site_degradation"]
        y_tr = np.concatenate([np.zeros(len(cl)), np.ones(len(tr))])
        y_ws = np.concatenate([np.zeros(len(cl)), np.ones(len(ws))])
        plane_summary[f"{mode}_{link}"] = {
            "q_abs_p10_thresh": round(qa_thr, 2),
            "clean_q_rel_median": round(float(cl["q_rel_pct"].median()), 2),
            "clean_q_rel_gt_90_pct": round(float((cl["q_rel_pct"] > 90.0).mean() * 100.0), 2),
            "clean_q_rel_gt_98_pct": round(float((cl["q_rel_pct"] > 98.0).mean() * 100.0), 2),
            "transient_auc_q_rel": round(float(roc_auc_score(y_tr, -np.concatenate([cl["q_rel_pct"], tr["q_rel_pct"]]))), 4),
            "transient_auc_q_abs": round(float(roc_auc_score(y_tr, -np.concatenate([cl["q_abs"], tr["q_abs"]]))), 4),
            "whole_site_auc_q_abs": round(float(roc_auc_score(y_ws, -np.concatenate([cl["q_abs"], ws["q_abs"]]))), 4),
            "whole_site_auc_q_rel": round(float(roc_auc_score(y_ws, -np.concatenate([cl["q_rel_pct"], ws["q_rel_pct"]]))), 4),
            "ws_quadrant_recall": round(float((ws["quadrant"] == "whole_site_degradation").mean()), 4),
            "tr_low_qrel_recall": round(float((tr["q_rel_pct"] < 10.0).mean()), 4),
        }
    out["whole_site_plane"] = plane_summary
    return out, {"plane_dfs": plane_dfs, "small_n": small_n, "n_grid": n_grid}


def run_v12_q_abs_audit(
    abide: pd.DataFrame, ds030: pd.DataFrame, mrart: pd.DataFrame, ixi: pd.DataFrame, fs: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, Any]]:
    feat_bare = DEFAULT_T1W_Q_ABS_PRESET["feature_names"]
    feat_iqm = [f"iqm_{c}" for c in feat_bare]
    y_ab = abide["human_fail"].to_numpy(dtype=np.float64)
    links: tuple[Literal["logit", "cloglog"], ...] = ("logit", "cloglog")

    out: dict[str, Any] = {}
    plot_data: dict[str, Any] = {}

    # 2A: ABIDE-I 17-site LOSO
    loso_res: dict[str, Any] = {}
    for link in links:
        oof_q = np.zeros(len(abide), dtype=np.float64)
        for s in abide["site"].unique():
            tr = abide["site"] != s
            te = ~tr
            df_tr = abide.loc[tr]
            m = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0, link=link).fit(
                df_tr,
                feat_iqm,
                df_tr["human_fail"].to_numpy(dtype=np.float64),
                clean_ref_df=df_tr[df_tr["human_fail"] == 0],
                clean_site_col="site",
            )
            oof_q[te] = m.predict_q_abs(abide.loc[te])
        loso_res[link] = {
            "unseen_site_pooled_auc": round(float(roc_auc_score(y_ab, -oof_q)), 4),
            "brier": round(float(brier_score_loss(1.0 - y_ab, oof_q / 100.0)), 4),
            "ece": round(_ece(1.0 - y_ab, oof_q / 100.0), 4),
            "pct_gt_90": round(float(np.mean(oof_q > 90.0) * 100.0), 2),
            "median_pass": round(float(np.median(oof_q[y_ab == 0])), 2),
            "median_fail": round(float(np.median(oof_q[y_ab == 1])), 2),
        }
    out["abide_17site_loso"] = loso_res

    # 2B: External zero-shot cohorts using shipped presets
    ext_res: dict[str, Any] = {}
    for link in links:
        mod = load_default_t1w_q_abs_model(link=link)
        q_ds = mod.predict_q_abs(ds030)
        z_ds = mod.predict_z_abs(ds030)
        m_ea = ds030["rater_1"] != 0
        ds_auc_ea = float(roc_auc_score((ds030.loc[m_ea, "rater_1"] == -1).astype(int), -q_ds[m_ea]))
        ds_auc_all = float(roc_auc_score((ds030["rater_1"] == -1).astype(int), -q_ds))
        ds_ece = _ece((ds030["rater_1"] != -1).astype(float).to_numpy(), q_ds / 100.0)

        q_mr = mod.predict_q_abs(mrart)
        m_13 = mrart["score"] != 2
        mr_auc_13 = float(roc_auc_score((mrart.loc[m_13, "score"] == 3).astype(int), -q_mr[m_13]))
        mr_auc_1_23 = float(roc_auc_score((mrart["score"] > 1).astype(int), -q_mr))

        q_ix = mod.predict_q_abs(ixi)
        q_fs = mod.predict_q_abs(fs)
        fs_r_eul = float(np.corrcoef(q_fs, fs["mean_euler"])[0, 1])
        fs_rho_eul = float(spearmanr(q_fs, fs["mean_euler"]).statistic)
        fs_r_thk = float(np.corrcoef(q_fs, fs["mean_thickness_mm"])[0, 1])

        plot_data[f"ds030_{link}"] = q_ds
        plot_data[f"ds030_z_{link}"] = z_ds
        plot_data[f"fs_q_{link}"] = q_fs
        plot_data["fs_euler"] = fs["mean_euler"].to_numpy()

        ext_res[link] = {
            "ds030": {
                "auc_exclude_vs_accept": round(ds_auc_ea, 4),
                "auc_exclude_vs_all": round(ds_auc_all, 4),
                "ece": round(ds_ece, 4),
                "pct_gt_90": round(float(np.mean(q_ds > 90.0) * 100.0), 2),
                "median_exclude": round(float(np.median(q_ds[ds030["rater_1"] == -1])), 2),
                "median_doubtful": round(float(np.median(q_ds[ds030["rater_1"] == 0])), 2),
                "median_accept": round(float(np.median(q_ds[ds030["rater_1"] == 1])), 2),
            },
            "mrart": {
                "auc_1_vs_3": round(mr_auc_13, 4),
                "auc_1_vs_23": round(mr_auc_1_23, 4),
                "median_s1": round(float(np.median(q_mr[mrart["score"] == 1])), 2),
                "median_s2": round(float(np.median(q_mr[mrart["score"] == 2])), 2),
                "median_s3": round(float(np.median(q_mr[mrart["score"] == 3])), 2),
            },
            "ixi": {
                "median": round(float(np.median(q_ix)), 2),
                "site_eta2": round(_site_eta2(q_ix, ixi["site"].astype(str).to_numpy()), 4),
            },
            "fastsurfer_n30": {
                "pearson_r_euler": round(fs_r_eul, 4),
                "spearman_rho_euler": round(fs_rho_eul, 4),
                "pearson_r_thickness": round(fs_r_thk, 4),
            },
        }
    out["external_zero_shot"] = ext_res
    return out, plot_data


def make_figure(v11_plot: dict[str, Any], v12_plot: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4), dpi=160)
    BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#b8b8b8"

    # Panel A: Before vs After 2D Dual-Index plane (Overlay comparison via side-by-side or calibrated plane)
    ax = axes[0, 0]
    df_new = v11_plot["plane_dfs"]["loo_log_t_cloglog"]
    df_old = v11_plot["plane_dfs"]["chi2_logit"]
    for key, lbl, col, mk, sz in [
        ("clean", "Clean IXI (3 vendors)", GRAY, "o", 16),
        ("whole_site_degradation", "Whole-site degraded", BLUE, "s", 34),
        ("transient_artifact", "Transient artifact", ORANGE, "^", 44),
    ]:
        d = df_new[df_new["true_regime"] == key]
        ax.scatter(d["q_abs"], d["q_rel_pct"], c=col, marker=mk, s=sz, alpha=0.82, edgecolors="white", lw=0.4, label=f"{lbl} (n={len(d)})")
    ax.axvline(float(df_new["qa_thresh"].iloc[0]), color="#444", ls="--", lw=1.0)
    ax.axhline(10.0, color="#444", ls="--", lw=1.0)
    ax.set_xlim(0, 100)
    ax.set_ylim(-4, 104)
    old_med = float(df_old[df_old["true_regime"] == "clean"]["q_rel_pct"].median())
    new_med = float(df_new[df_new["true_regime"] == "clean"]["q_rel_pct"].median())
    ax.set_title(f"A. Calibrated Dual-Index Plane (LOO log-t + cloglog)\nClean Q_rel_pct median: {old_med:.1f} -> {new_med:.1f} (no ceiling pile-up)", fontsize=10, fontweight="bold")
    ax.set_xlabel("Q_abs (cloglog, 0–100)")
    ax.set_ylabel("Q_rel_pct (LOO log-t survival %, 0–100)")
    ax.legend(fontsize=8.2, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: Small-N FPR@10% calibration curve
    ax = axes[0, 1]
    n_grid = v11_plot["n_grid"]
    sn = v11_plot["small_n"]
    y_old = [sn["chi2"][str(n)]["fpr_at_10_pct"] for n in n_grid]
    y_new = [sn["loo_log_t"][str(n)]["fpr_at_10_pct"] for n in n_grid]
    ax.plot(n_grid, y_old, "o--", color="#d62728", lw=2.0, label="Legacy chi2(df=p) FPR@10%")
    ax.plot(n_grid, y_new, "s-", color="#2ca02c", lw=2.2, label="New LOO log-t FPR@10%")
    ax.axhline(10.0, color="#333", ls=":", lw=1.3, label="Nominal 10% target")
    ax.set_xscale("log")
    ax.set_xticks(n_grid)
    ax.set_xticklabels([str(n) for n in n_grid])
    ax.set_ylim(0, 56)
    ax.set_xlabel("Site Reference Sample Size n (log scale)")
    ax.set_ylabel("Empirical Clean FPR at Q_rel_pct < 10 (%)")
    ax.set_title("B. Small-N Q_rel_pct Calibration Stability (IXI Guys)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: External DS030 Q_abs ceiling reduction (logit vs cloglog)
    ax = axes[1, 0]
    q_old = v12_plot["ds030_logit"]
    q_new = v12_plot["ds030_cloglog"]
    bins = np.linspace(45, 100, 23)
    ax.hist(q_old, bins=bins, alpha=0.50, color="#d62728", label=f"Legacy logit (>90: {np.mean(q_old > 90) * 100:.1f}%)")
    ax.hist(q_new, bins=bins, alpha=0.60, color="#257de0", label=f"New cloglog (>90: {np.mean(q_new > 90) * 100:.1f}%)")
    ax.axvline(90.0, color="#333", ls="--", lw=1.0)
    ax.set_xlabel("External DS030 Zero-Shot Q_abs (0–100)")
    ax.set_ylabel("Scan Count (n = 265)")
    ax.set_title("C. Anti-Ceiling Skew Calibration on Modern 3T (DS030)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel D: Downstream FastSurfer Euler linearity
    ax = axes[1, 1]
    eul = v12_plot["fs_euler"]
    qf_old = v12_plot["fs_q_logit"]
    qf_new = v12_plot["fs_q_cloglog"]
    r_old = float(np.corrcoef(qf_old, eul)[0, 1])
    r_new = float(np.corrcoef(qf_new, eul)[0, 1])
    ax.scatter(qf_old, eul, c="#d62728", alpha=0.65, marker="o", s=38, label=f"Legacy logit (r = {r_old:.3f})")
    ax.scatter(qf_new, eul, c="#257de0", alpha=0.80, marker="D", s=38, label=f"New cloglog (r = {r_new:.3f})")
    ax.set_xlabel("Zero-Shot Q_abs (0–100)")
    ax.set_ylabel("Independent FastSurfer Mean Euler Number")
    ax.set_title("D. Downstream Linearity vs. FreeSurfer Surface Topology", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ixi = pd.read_csv(REPO / "benchmark_output/09a_stage4_ixi_lifespan_covariates/ixi_features.tsv", sep="\t")
    abide = pd.read_csv(REPO / "benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv", sep="\t")
    ramps = pd.read_csv(REPO / "benchmark_output/10f_scanner_invariant_quality_index/part_e_injected_ramps.tsv", sep="\t")
    ds030 = pd.read_csv(REPO / "benchmark_output/11e_ds030_external_qc_validation/ds030_ghibli_iqms.tsv", sep="\t")
    mrart = pd.read_csv(REPO / "benchmark_output/09d_stage4_new_iqm_real_validation/mrart_t1w_new_iqms.tsv", sep="\t")
    fs = pd.read_csv(REPO / "benchmark_output/10d_priority2a_fastsurfer_audit/fastsurfer_full_merged.tsv", sep="\t")

    v11_res, v11_plot = run_v11_q_rel_audit(ixi, abide, ramps, mrart)
    v12_res, v12_plot = run_v12_q_abs_audit(abide, ds030, mrart, ixi, fs)

    report = {
        "benchmark": "13a_dual_index_calibration_audit",
        "track": "V1.1 (Q_rel_pct LOO log-t) + V1.2 (Q_abs cloglog skew link)",
        "v11_q_rel_calibration": v11_res,
        "v12_q_abs_skew_calibration": v12_res,
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2) + "\n")
    fig_path = OUT_DIR / "fig1_dual_index_calibration_before_after.png"
    make_figure(v11_plot, v12_plot, fig_path)

    print(json.dumps(report, indent=2))
    print(f"\nSaved reference JSON: {REF_JSON}")
    print(f"Saved diagnostic figure: {fig_path}")


if __name__ == "__main__":
    main()
