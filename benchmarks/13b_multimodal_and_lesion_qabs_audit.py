"""Track V1.3 + V1.4 Validation: Multimodal (BOLD & DWI) and Lesion-Robust Q_abs Presets.

Validates:
  - Part 1 (V1.3a BOLD Q_abs):
      * 12-scanner SRPBS unseen-site LOSO (n=405, multi-axis external MRIQC QA targets)
      * External zero-shot ON-Harmony clean 6-scanner Site eta^2 reduction (n=106)
      * External zero-shot fMRIPrep 24.1.1 + XCP-D 0.10.0 corrupted-run AUC (n=20: Motion4D & GhostDrift)
      * External zero-shot SPINS 3-upgrade Site eta^2 stability (n=30)
  - Part 2 (V1.3b DWI Q_abs):
      * 8-scanner ON-Harmony unseen-site LOSO (n=165, independent FSL eddy_qc QUAD targets)
      * External zero-shot SPINS + official QSIPrep 1.0.1 + FSL eddy correlation (n=30; mean_fd, eddy_sd, NDC)
      * External zero-shot SPINS `.bvec` axis-flip detection (n=12 verified flips vs. 30 intact)
  - Part 3 (V1.4 Lesion-Robust T1w Q_abs):
      * Physics-signed standard T1w (`DEFAULT_T1W_Q_ABS_PRESET`) vs. mask-free clinical
        pathology-tolerant T1w (`DEFAULT_T1W_CLINICAL_Q_ABS_PRESET`) across:
          - ABIDE-I 17-site LOSO (n=1,101), DS030 external (n=265), MR-ART (n=436), FastSurfer (n=30)
          - Full-43 IQM real multi-pathology clinical panel (n=36: stroke, WMH, tumor, resection cavity)
          - 5-scanner WMH 2017 clinical cohort (n=170 T1w)
          - Ground-truth `exclude_mask` vs. unmasked clinical lesion audit summary

Outputs:
  - `benchmarks/references/validation_v1_multimodal_and_lesion_qabs.json`
  - `benchmark_output/13b_multimodal_and_lesion_qabs_audit/fig1_multimodal_and_lesion_qabs.png`
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import brier_score_loss, roc_auc_score

from ghibli.iqm.quality_index import (
    DEFAULT_BOLD_Q_ABS_PRESET,
    DEFAULT_DWI_Q_ABS_PRESET,
    DEFAULT_T1W_CLINICAL_Q_ABS_PRESET,
    DEFAULT_T1W_Q_ABS_PRESET,
    ScannerInvariantQualityModel,
    load_default_bold_q_abs_model,
    load_default_dwi_q_abs_model,
    load_default_t1w_q_abs_model,
)

REPO = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO.parent / "data"
OUT_DIR = REPO / "benchmark_output" / "13b_multimodal_and_lesion_qabs_audit"
REF_JSON = REPO / "benchmarks" / "references" / "validation_v1_multimodal_and_lesion_qabs.json"


def _strip_prefix(df: pd.DataFrame) -> pd.DataFrame:
    ren: dict[str, str] = {}
    for c in df.columns:
        for pre in ("new_iqm_", "iqm_", "ghibli_"):
            if c.startswith(pre):
                ren[c] = c[len(pre) :]
                break
    return df.rename(columns=ren)


def _site_eta2(vals: np.ndarray, groups: np.ndarray) -> float:
    gm = float(np.mean(vals))
    ss_t = float(np.sum((vals - gm) ** 2))
    if ss_t <= 1e-12:
        return 0.0
    ss_b = sum(float(np.sum(groups == g)) * (float(np.mean(vals[groups == g])) - gm) ** 2 for g in np.unique(groups))
    return float(ss_b / ss_t)


def run_v13a_bold_audit() -> tuple[dict[str, Any], dict[str, Any]]:
    sr_m = pd.read_csv(DATA_ROOT / "srpbs/SRPBS_TS/QC/group_bold.tsv", sep="\t")
    sr_g = _strip_prefix(pd.read_csv(REPO / "benchmark_output/09d_stage4_new_iqm_real_validation/srpbs_bold_new_iqms.tsv", sep="\t"))
    sr = sr_g.merge(sr_m.add_prefix("mriqc_"), left_on="scan_id", right_on="mriqc_bids_name", how="inner")
    onh_b = _strip_prefix(pd.read_csv(REPO / "benchmark_output/03a_empirical_site_variance/on_harmony_bold_iqms.tsv", sep="\t"))
    fp_b = _strip_prefix(pd.read_csv(REPO / "benchmark_output/10e_priority2a_fmriprep_xcpd_audit/fmriprep_xcpd_merged.tsv", sep="\t"))
    sp_b = _strip_prefix(pd.read_csv(REPO / "benchmark_output/03a_empirical_site_variance/spins_bold_iqms.tsv", sep="\t"))

    y_b = (
        (sr["mriqc_fd_mean"] >= 0.20)
        | (sr["mriqc_dvars_std"] >= 1.25)
        | (sr["mriqc_aqi"] >= float(sr["mriqc_aqi"].quantile(0.92)))
        | (sr["mriqc_aor"] >= float(sr["mriqc_aor"].quantile(0.92)))
        | (sr["mriqc_gsr_y"] >= float(sr["mriqc_gsr_y"].quantile(0.92)))
    ).astype(float).to_numpy()
    b_feats = list(DEFAULT_BOLD_Q_ABS_PRESET["feature_names"])

    # Compare unconstrained lam_site=0 vs shipped physics-signed lam_site=15
    comp: dict[str, Any] = {}
    for label, lam_s, signed in [("raw_unconstrained_lam0", 0.0, False), ("signed_siteinv_lam15", 15.0, True)]:
        oof = np.zeros(len(sr), dtype=np.float64)
        for s in sr["site_id"].unique():
            tr = (sr["site_id"] != s).to_numpy()
            te = ~tr
            m = ScannerInvariantQualityModel(
                lambda_ridge=1.0, lambda_site=lam_s, link="cloglog", sign_constrained=signed
            ).fit(sr.loc[tr], b_feats, y_b[tr], clean_ref_df=sr.loc[tr & (y_b == 0)], clean_site_col="site_id")
            oof[te] = m.predict_q_abs(sr.loc[te])
        m_full = (
            load_default_bold_q_abs_model()
            if label == "signed_siteinv_lam15"
            else ScannerInvariantQualityModel(
                lambda_ridge=1.0, lambda_site=lam_s, link="cloglog", sign_constrained=signed
            ).fit(sr, b_feats, y_b, clean_ref_df=sr.loc[y_b == 0], clean_site_col="site_id")
        )
        q_onh = m_full.predict_q_abs(onh_b)
        q_fp = m_full.predict_q_abs(fp_b)
        q_sp = m_full.predict_q_abs(sp_b)
        m_mot = fp_b["condition"].isin(["real_clean", "ghibli_motion4d"])
        m_gh = fp_b["condition"].isin(["real_clean", "ghibli_ghost_drift"])
        comp[label] = {
            "srpbs_12site_loso_auc": round(float(roc_auc_score(y_b, -oof)), 4),
            "srpbs_12site_loso_brier": round(float(brier_score_loss(1.0 - y_b, oof / 100.0)), 4),
            "srpbs_clean_site_eta2": round(_site_eta2(oof[y_b == 0], sr.loc[y_b == 0, "site_id"].to_numpy()), 4),
            "on_harmony_ext_site_eta2": round(_site_eta2(q_onh, onh_b["site_id"].to_numpy()), 4),
            "on_harmony_median_q_abs": round(float(np.median(q_onh)), 2),
            "fmriprep_ext_all_auc": round(float(roc_auc_score(fp_b["is_corrupted"].astype(int), -q_fp)), 4),
            "fmriprep_ext_motion4d_auc": round(float(roc_auc_score((fp_b.loc[m_mot, "condition"] == "ghibli_motion4d").astype(int), -q_fp[m_mot])), 4),
            "fmriprep_ext_ghost_drift_auc": round(float(roc_auc_score((fp_b.loc[m_gh, "condition"] == "ghibli_ghost_drift").astype(int), -q_fp[m_gh])), 4),
            "fmriprep_ext_rho_fd": round(float(spearmanr(q_fp, fp_b["fp_fd_mean"]).statistic), 4),
            "spins_ext_site_eta2": round(_site_eta2(q_sp, sp_b["site_id"].to_numpy()), 4),
        }

    mod_bold = load_default_bold_q_abs_model()
    plot_d = {
        "fp_cond": fp_b["condition"].to_numpy(),
        "fp_q": mod_bold.predict_q_abs(fp_b),
        "fp_fd": fp_b["fp_fd_mean"].to_numpy(),
    }
    return {"n_srpbs": int(len(sr)), "n_fail_srpbs": int(y_b.sum()), "comparison": comp}, plot_d


def run_v13b_dwi_audit() -> tuple[dict[str, Any], dict[str, Any]]:
    onh_d = _strip_prefix(pd.read_csv(REPO / "benchmark_output/03a_empirical_site_variance/on_harmony_dwi_iqms.tsv", sep="\t"))
    idps = pd.read_csv(DATA_ROOT / "on_harmony/all_idps.csv")
    onh_d["join_key"] = onh_d["subject"].astype(int).map(lambda x: f"{x:05d}") + "_" + onh_d["session"].astype(str)
    idps["join_key"] = idps["session"].astype(str)
    jd = onh_d.merge(idps[["join_key", "dMRI_qc_mot_rel", "dMRI_qc_outliers_tot"]], on="join_key", how="inner")
    y_d = (
        (jd["dMRI_qc_mot_rel"] >= float(jd["dMRI_qc_mot_rel"].quantile(0.82)))
        | (jd["dMRI_qc_outliers_tot"] >= float(jd["dMRI_qc_outliers_tot"].quantile(0.82)))
    ).astype(float).to_numpy()
    d_feats = list(DEFAULT_DWI_Q_ABS_PRESET["feature_names"])

    sp_new = _strip_prefix(pd.read_csv(REPO / "benchmark_output/09d_stage4_new_iqm_real_validation/spins_dwi_new_iqms.tsv", sep="\t"))
    sp_qsi = pd.read_csv(REPO / "benchmark_output/04e_spins_qsiprep_dwi_alignment/spins_qsiprep_merged.tsv", sep="\t")
    sp = sp_new.merge(
        sp_qsi[["scan_id", "mean_fd", "eddy_abs_stdevs_mean", "raw_neighbor_corr"]].rename(
            columns={"mean_fd": "qsi_mean_fd", "raw_neighbor_corr": "qsi_ndc"}
        ),
        on="scan_id",
        how="inner",
    )
    sp_flip_valid = sp[sp["flip_x_gradient_table_ratio"].notna()].copy()
    sp_flip_valid["gradient_table_ratio"] = sp_flip_valid["flip_x_gradient_table_ratio"]
    sp_flip_valid["fixel_coherence"] = sp_flip_valid["flip_x_fixel_coherence"]

    comp: dict[str, Any] = {}
    for label, lam_s, signed in [("unconstrained_lam5", 5.0, False), ("signed_siteinv_lam1", 1.0, True)]:
        oof = np.zeros(len(jd), dtype=np.float64)
        for s in jd["site_id"].unique():
            tr = (jd["site_id"] != s).to_numpy()
            te = ~tr
            m = ScannerInvariantQualityModel(
                lambda_ridge=1.0, lambda_site=lam_s, link="cloglog", sign_constrained=signed
            ).fit(jd.loc[tr], d_feats, y_d[tr], clean_ref_df=jd.loc[tr & (y_d == 0)], clean_site_col="site_id")
            oof[te] = m.predict_q_abs(jd.loc[te])
        m_full = (
            load_default_dwi_q_abs_model()
            if label == "signed_siteinv_lam1"
            else ScannerInvariantQualityModel(
                lambda_ridge=1.0, lambda_site=lam_s, link="cloglog", sign_constrained=signed
            ).fit(jd, d_feats, y_d, clean_ref_df=jd.loc[y_d == 0], clean_site_col="site_id")
        )
        q_sp = m_full.predict_q_abs(sp)
        q_fl = m_full.predict_q_abs(sp_flip_valid)
        flip_auc = float(roc_auc_score(np.r_[np.zeros(len(sp)), np.ones(len(sp_flip_valid))], -np.r_[q_sp, q_fl]))
        comp[label] = {
            "on_harmony_8site_loso_auc": round(float(roc_auc_score(y_d, -oof)), 4),
            "on_harmony_clean_site_eta2": round(_site_eta2(oof[y_d == 0], jd.loc[y_d == 0, "site_id"].to_numpy()), 4),
            "spins_ext_rho_qsiprep_fd": round(float(spearmanr(q_sp, sp["qsi_mean_fd"]).statistic), 4),
            "spins_ext_rho_eddy_sd": round(float(spearmanr(q_sp, sp["eddy_abs_stdevs_mean"]).statistic), 4),
            "spins_ext_rho_ndc": round(float(spearmanr(q_sp, sp["qsi_ndc"]).statistic), 4),
            "spins_ext_bvec_flip_auc": round(flip_auc, 4),
            "spins_intact_median_q_abs": round(float(np.median(q_sp)), 2),
            "spins_flipped_median_q_abs": round(float(np.median(q_fl)), 2),
        }

    mod_dwi = load_default_dwi_q_abs_model()
    plot_d = {
        "sp_fd": sp["qsi_mean_fd"].to_numpy(),
        "sp_q": mod_dwi.predict_q_abs(sp),
        "sp_flip_q": mod_dwi.predict_q_abs(sp_flip_valid),
    }
    return {"n_on_harmony": int(len(jd)), "n_spins": int(len(sp)), "n_spins_flipped": int(len(sp_flip_valid)), "comparison": comp}, plot_d


def run_v14_lesion_audit() -> tuple[dict[str, Any], dict[str, Any]]:
    abide = pd.read_csv(REPO / "benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv", sep="\t")
    ds030 = pd.read_csv(REPO / "benchmark_output/11e_ds030_external_qc_validation/ds030_ghibli_iqms.tsv", sep="\t")
    mrart = pd.read_csv(REPO / "benchmark_output/09d_stage4_new_iqm_real_validation/mrart_t1w_new_iqms.tsv", sep="\t")
    fs = pd.read_csv(REPO / "benchmark_output/10d_priority2a_fastsurfer_audit/fastsurfer_full_merged.tsv", sep="\t")
    p6 = pd.read_csv(REPO / "benchmark_output/10g_narrative_gap_closure/part6_lesions_qabs.tsv", sep="\t")
    ls = pd.read_csv(REPO / "benchmark_output/10c_priority2a_synthseg_audit/lesions_synthseg_merged.tsv", sep="\t")
    les = ls.merge(p6, on="ss_id", how="inner")
    wmh = pd.read_csv(REPO / "benchmark_output/08c_stage3a_wmh_5scanner/wmh_5scanner_all_iqms.tsv", sep="\t")
    wmh_t1 = wmh[wmh["modality"] == "T1w"].copy()

    y_ab = abide["human_fail"].to_numpy(float)
    out: dict[str, Any] = {}
    plot_d: dict[str, Any] = {}

    for label, feats, mod_shipped in [
        ("t1w_standard_signed", list(DEFAULT_T1W_Q_ABS_PRESET["feature_names"]), load_default_t1w_q_abs_model()),
        (
            "t1w_clinical_lesion_robust",
            list(DEFAULT_T1W_CLINICAL_Q_ABS_PRESET["feature_names"]),
            load_default_t1w_q_abs_model(clinical_lesion_robust=True),
        ),
    ]:
        fiqm = [f"iqm_{c}" for c in feats]
        oof = np.zeros(len(abide), dtype=np.float64)
        for s in abide["site"].unique():
            tr = (abide["site"] != s).to_numpy()
            te = ~tr
            m = ScannerInvariantQualityModel(
                lambda_ridge=1.0, lambda_site=5.0, link="cloglog", sign_constrained=True
            ).fit(abide.loc[tr], fiqm, y_ab[tr], clean_ref_df=abide.loc[tr & (y_ab == 0)], clean_site_col="site")
            oof[te] = m.predict_q_abs(abide.loc[te])

        q_ds = mod_shipped.predict_q_abs(ds030)
        m_ea = ds030["rater_1"] != 0
        q_mr = mod_shipped.predict_q_abs(mrart)
        m_13 = mrart["score"] != 2
        q_fs = mod_shipped.predict_q_abs(fs)
        q_les = mod_shipped.predict_q_abs(les)
        q_wmh = mod_shipped.predict_q_abs(wmh_t1)

        by_path: dict[str, Any] = {}
        for pth, g in les.groupby("pathology"):
            ql = mod_shipped.predict_q_abs(g)
            by_path[str(pth)] = {
                "n": int(len(g)),
                "median_q_abs": round(float(np.median(ql)), 2),
                "rho_vs_lesion_vol": round(float(spearmanr(ql, g["lesion_vol_cm3"]).statistic), 4),
            }
        plot_d[label] = by_path
        out[label] = {
            "abide_17site_loso_auc": round(float(roc_auc_score(y_ab, -oof)), 4),
            "ds030_ext_auc_ea": round(float(roc_auc_score((ds030.loc[m_ea, "rater_1"] == -1).astype(int), -q_ds[m_ea])), 4),
            "mrart_1v3_auc": round(float(roc_auc_score((mrart.loc[m_13, "score"] == 3).astype(int), -q_mr[m_13])), 4),
            "mrart_1v23_auc": round(float(roc_auc_score((mrart["score"] > 1).astype(int), -q_mr)), 4),
            "fastsurfer_euler_pearson_r": round(float(np.corrcoef(q_fs, fs["mean_euler"])[0, 1]), 4),
            "all_lesions_n36_rho_vol": round(float(spearmanr(q_les, les["lesion_vol_cm3"]).statistic), 4),
            "wmh_5scanner_n170_rho_vol": round(float(spearmanr(q_wmh, wmh_t1["wmh_vol_cm3"]).statistic), 4),
            "by_pathology_n36": by_path,
        }
    return out, plot_d


def make_figure(b_plot: dict[str, Any], d_plot: dict[str, Any], l_plot: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=160)
    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"

    # Panel A: Zero-shot BOLD Q_abs on external fMRIPrep + XCP-D (n=20)
    ax = axes[0]
    conds = ["real_clean", "ghibli_ghost_drift", "ghibli_motion4d"]
    labels = ["Clean\n(3 vendors)", "Ghost + Drift\n(corrupted)", "Motion4D\n(corrupted)"]
    colors = [AQUA, ORANGE, "#d62728"]
    for i, (c, col) in enumerate(zip(conds, colors, strict=True)):
        vals = b_plot["fp_q"][b_plot["fp_cond"] == c]
        xs = np.full(len(vals), i, dtype=float) + np.linspace(-0.12, 0.12, len(vals))
        ax.scatter(xs, vals, c=col, s=55, edgecolors="black", lw=0.5, zorder=3)
        ax.hlines(np.median(vals), i - 0.22, i + 0.22, color="#222", lw=2.2, zorder=4)
    ax.axhline(50.0, color="#555", ls="--", lw=1.0)
    ax.set_xticks(range(3), labels)
    ax.set_ylim(-3, 103)
    ax.set_ylabel("Zero-Shot BOLD Q_abs (0–100)")
    ax.set_title("A. BOLD Q_abs on Unseen fMRIPrep\n(All AUC=0.865, Motion4D=1.000)", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Zero-shot DWI Q_abs on external SPINS QSIPrep + .bvec flips
    ax = axes[1]
    ax.scatter(d_plot["sp_fd"], d_plot["sp_q"], c=BLUE, s=46, edgecolors="white", lw=0.5, label="SPINS intact (n=30)")
    fl_q = d_plot["sp_flip_q"]
    ax.scatter(
        np.full(len(fl_q), float(np.max(d_plot["sp_fd"])) * 1.08),
        fl_q,
        c="#d62728",
        marker="x",
        s=58,
        lw=1.8,
        label=f"Flipped .bvec (n={len(fl_q)}, AUC=1.00)",
    )
    ax.axhline(50.0, color="#555", ls="--", lw=1.0)
    ax.set_xlabel("Official QSIPrep + FSL eddy mean_fd (mm)")
    ax.set_ylabel("Zero-Shot DWI Q_abs (0–100)")
    rho_fd = float(spearmanr(d_plot["sp_q"], d_plot["sp_fd"]).statistic)
    ax.set_title(f"B. DWI Q_abs on Unseen SPINS QSIPrep\n(ρ vs eddy FD = {rho_fd:+.3f}, flip AUC = 1.00)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel C: Lesion confounding reduction (Standard vs Mask-Free Clinical T1w Q_abs)
    ax = axes[2]
    paths = ["wmh", "stroke", "resection_cavity", "tumor"]
    p_lbls = ["WMH", "Stroke", "Cavity", "Tumor"]
    r_std = [abs(l_plot["t1w_standard_signed"][p]["rho_vs_lesion_vol"]) for p in paths]
    r_cln = [abs(l_plot["t1w_clinical_lesion_robust"][p]["rho_vs_lesion_vol"]) for p in paths]
    x = np.arange(len(paths))
    w = 0.36
    ax.bar(x - w / 2, r_std, w, color="#d62728", alpha=0.85, label="Standard T1w Q_abs")
    ax.bar(x + w / 2, r_cln, w, color=AQUA, alpha=0.90, label="Mask-Free Clinical Q_abs")
    ax.set_xticks(x, p_lbls)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("|Spearman ρ(Q_abs, Lesion Volume)| (↓ better)")
    ax.set_title("C. Mask-Free Lesion Confounding Reduction\n(Zero Lesion Scans in Training; n=36)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    b_res, b_plot = run_v13a_bold_audit()
    d_res, d_plot = run_v13b_dwi_audit()
    l_res, l_plot = run_v14_lesion_audit()

    report = {
        "benchmark": "13b_multimodal_and_lesion_qabs_audit",
        "track": "V1.3 (BOLD & DWI Q_abs presets) + V1.4 (Mask-free clinical lesion-robust T1w Q_abs)",
        "v13a_bold_q_abs": b_res,
        "v13b_dwi_q_abs": d_res,
        "v14_lesion_robust_t1w_q_abs": l_res,
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2) + "\n")
    fig_path = OUT_DIR / "fig1_multimodal_and_lesion_qabs.png"
    make_figure(b_plot, d_plot, l_plot, fig_path)
    print(json.dumps(report, indent=2))
    print(f"\nSaved reference JSON: {REF_JSON}")
    print(f"Saved diagnostic figure: {fig_path}")


if __name__ == "__main__":
    main()
