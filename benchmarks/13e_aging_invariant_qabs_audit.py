"""Track V5 Aging-Invariant T1w Q_abs Audit (`lambda_bio > 0` with unlabeled IXI lifespan reference).

Diagnoses and mitigates healthy-aging drift in zero-shot T1w `Q_abs` by passing an
unlabeled healthy lifespan cohort (`IXI`, ages 20–86, n=563) via `bio_ref_df` to
`ScannerInvariantQualityModel.fit(..., bio_covar_cols=..., bio_ref_df=...)`, without
requiring any QC pass/fail labels on `IXI` or touching any external aging/PD test cohort.

Evaluates the full artifact-sensitivity vs. aging-invariance Pareto frontier across 9 cohorts:
  - Artifact / QC sensitivity (must stay high):
      * ABIDE-I 17-site unseen-site LOSO AUC (n=1,101)
      * DS030 external UCLA Exclude-vs-Accept AUC (n=265)
      * MR-ART real head motion Score 1 vs 3 & 1 vs 2/3 AUC (n=436)
      * FastSurfer cortical surface Euler linearity r (n=30)
  - Biological aging & lesion specificity (drift should shrink):
      * IXI healthy lifespan (ages 20–86, n=563; older subset >59, n=189; site-clean eta^2)
      * OASIS-2 cognitively normal older adults (CDR=0, ages 60–97, n=190) — unseen external
      * OpenNeuro ds004392 PD/aging (ages 55–89, n=58, full leading-zero-fixed join) — unseen external
      * OpenNeuro ds000245 PD/aging + controls (ages 52–78, n=45) — unseen external
      * Stage 3A + WMH 2017 full-43 real clinical lesions (n=315; WMH n=170) — unseen external

Also evaluates combining `lambda_bio` with the mask-free clinical feature set
(`DEFAULT_T1W_CLINICAL_Q_ABS_PRESET`, dropping `rpve_*` and `cjv`) to quantify
joint aging + lesion invariance.

Outputs:
  - `benchmarks/references/validation_v5_aging_invariant_qabs.json`
  - `benchmark_output/13e_aging_invariant_qabs_audit/fig1_aging_invariant_qabs.png`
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
from sklearn.metrics import roc_auc_score

from ghibli.iqm.quality_index import (
    DEFAULT_T1W_CLINICAL_Q_ABS_PRESET,
    DEFAULT_T1W_Q_ABS_PRESET,
    ScannerInvariantQualityModel,
)

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "benchmark_output" / "13e_aging_invariant_qabs_audit"
REF_JSON = REPO / "benchmarks" / "references" / "validation_v5_aging_invariant_qabs.json"


def _site_eta2(vals: np.ndarray, groups: np.ndarray) -> float:
    gm = float(np.mean(vals))
    ss_t = float(np.sum((vals - gm) ** 2))
    if ss_t <= 1e-12:
        return 0.0
    ss_b = sum(float(np.sum(groups == g)) * (float(np.mean(vals[groups == g])) - gm) ** 2 for g in np.unique(groups))
    return float(ss_b / ss_t)


def _age_stats(q: np.ndarray, age: np.ndarray) -> dict[str, float]:
    ok = np.isfinite(q) & np.isfinite(age)
    qv = q[ok]
    av = age[ok]
    if len(qv) < 5:
        return {"n": int(len(qv)), "rho": float("nan"), "pts_per_decade": float("nan")}
    rho = float(spearmanr(qv, av).statistic)
    slope = float(np.polyfit(av, qv, 1)[0]) * 10.0
    return {"n": int(len(qv)), "rho": round(rho, 4), "pts_per_decade": round(slope, 2)}


def _build_bio_ref(ixi_clean: pd.DataFrame, mode: str) -> tuple[pd.DataFrame | None, list[str] | None]:
    if mode == "none":
        return None, None
    ref = ixi_clean.copy()
    if mode == "ixi_age":
        return ref, ["age"]
    if mode == "ixi_age_quad":
        a = ref["age"].to_numpy(dtype=np.float64)
        a_std = (a - float(np.mean(a))) / max(float(np.std(a)), 1e-6)
        ref["age_z"] = a_std
        ref["age_z2"] = a_std**2
        return ref, ["age_z", "age_z2"]
    if mode == "ixi_old55_age":
        ref = ref.loc[ref["age"] >= 55.0].copy()
        return ref, ["age"]
    raise ValueError(f"Unknown bio_ref mode: {mode}")


def _evaluate_config(
    *,
    label: str,
    feats: list[str],
    lambda_bio: float,
    bio_mode: str,
    abide: pd.DataFrame,
    ixi_valid: pd.DataFrame,
    ds030: pd.DataFrame,
    mrart: pd.DataFrame,
    fs: pd.DataFrame,
    oasis2_cn: pd.DataFrame,
    pd_4392: pd.DataFrame,
    pd_0245: pd.DataFrame,
    les315: pd.DataFrame,
) -> dict[str, Any]:
    fiqm = [f"iqm_{c}" for c in feats]
    y_ab = abide["human_fail"].to_numpy(dtype=np.float64)
    bio_ref_df, bio_covar_cols = _build_bio_ref(ixi_valid, bio_mode)

    # 17-site LOSO on ABIDE-I (unlabeled IXI bio_ref_df never leaks ABIDE labels)
    oof = np.zeros(len(abide), dtype=np.float64)
    for s in abide["site"].unique():
        tr = (abide["site"] != s).to_numpy()
        te = ~tr
        m_cv = ScannerInvariantQualityModel(
            lambda_ridge=1.0,
            lambda_site=5.0,
            lambda_bio=lambda_bio,
            link="cloglog",
            sign_constrained=True,
        ).fit(
            abide.loc[tr],
            fiqm,
            y_ab[tr],
            clean_ref_df=abide.loc[tr & (y_ab == 0)],
            clean_site_col="site",
            bio_covar_cols=bio_covar_cols,
            bio_ref_df=bio_ref_df,
        )
        oof[te] = m_cv.predict_q_abs(abide.loc[te])

    # Full-ABIDE fitted model for zero-shot external evaluation
    mod = ScannerInvariantQualityModel(
        lambda_ridge=1.0,
        lambda_site=5.0,
        lambda_bio=lambda_bio,
        link="cloglog",
        sign_constrained=True,
    ).fit(
        abide,
        fiqm,
        y_ab,
        clean_ref_df=abide.loc[y_ab == 0],
        clean_site_col="site",
        bio_covar_cols=bio_covar_cols,
        bio_ref_df=bio_ref_df,
    )

    q_ds = mod.predict_q_abs(ds030)
    m_ea = ds030["rater_1"] != 0
    q_mr = mod.predict_q_abs(mrart)
    m_13 = mrart["score"] != 2
    q_fs = mod.predict_q_abs(fs)
    q_ixi = mod.predict_q_abs(ixi_valid)
    ixi_old_mask = ixi_valid["age"].to_numpy() >= 59.0
    q_o2 = mod.predict_q_abs(oasis2_cn)
    q_4392 = mod.predict_q_abs(pd_4392)
    q_0245 = mod.predict_q_abs(pd_0245)
    q_les = mod.predict_q_abs(les315)
    wmh_mask = (les315["cohort"] == "wmh_2017").to_numpy()

    top_weights = {
        c: round(float(w), 4)
        for c, w in sorted(
            zip(feats, mod.weights_.tolist(), strict=True),
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )
    }

    return {
        "label": label,
        "feature_set": "t1w_clinical" if len(feats) < 16 else "t1w_standard",
        "n_features": len(feats),
        "bio_mode": bio_mode,
        "lambda_bio": float(lambda_bio),
        "artifact_metrics": {
            "abide_17site_loso_auc": round(float(roc_auc_score(y_ab, -oof)), 4),
            "ds030_ext_auc_ea": round(float(roc_auc_score((ds030.loc[m_ea, "rater_1"] == -1).astype(int), -q_ds[m_ea])), 4),
            "mrart_1v3_auc": round(float(roc_auc_score((mrart.loc[m_13, "score"] == 3).astype(int), -q_mr[m_13])), 4),
            "mrart_1v23_auc": round(float(roc_auc_score((mrart["score"] > 1).astype(int), -q_mr)), 4),
            "fastsurfer_euler_pearson_r": round(float(np.corrcoef(q_fs, fs["mean_euler"])[0, 1]), 4),
        },
        "site_invariance": {
            "ixi_3site_eta2": round(_site_eta2(q_ixi, ixi_valid["site"].astype(str).to_numpy()), 4),
            "abide_clean_oof_site_eta2": round(_site_eta2(oof[y_ab == 0], abide.loc[y_ab == 0, "site"].astype(str).to_numpy()), 4),
        },
        "aging_metrics": {
            "ixi_20_86": _age_stats(q_ixi, ixi_valid["age"].to_numpy()),
            "ixi_gt59": _age_stats(q_ixi[ixi_old_mask], ixi_valid.loc[ixi_old_mask, "age"].to_numpy()),
            "oasis2_cn_60_97": _age_stats(q_o2, oasis2_cn["age"].to_numpy()),
            "ds004392_55_89": _age_stats(q_4392, pd_4392["age"].to_numpy()),
            "ds000245_52_78": _age_stats(q_0245, pd_0245["age"].to_numpy()),
        },
        "lesion_metrics": {
            "all_315_rho_vol": round(float(spearmanr(q_les, les315["lesion_vol_cm3"]).statistic), 4),
            "wmh_170_rho_vol": round(float(spearmanr(q_les[wmh_mask], les315.loc[wmh_mask, "lesion_vol_cm3"]).statistic), 4),
        },
        "weights": top_weights,
        "_model_preset": mod.to_preset_dict(),
    }


def _make_figure(results: list[dict[str, Any]], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.8), dpi=160)

    # Panel A: Standard 16-IQM sweep — Aging drift (|rho|) vs lambda_bio
    ax = axes[0]
    quad_rows = [r for r in results if r["feature_set"] == "t1w_standard" and r["bio_mode"] in {"none", "ixi_age_quad"}]
    quad_rows = sorted(quad_rows, key=lambda r: r["lambda_bio"])
    lams = [r["lambda_bio"] for r in quad_rows]
    series = [
        ("IXI 20–86 (ref)", "ixi_20_86", "#257de0", "o"),
        ("IXI >59 (ref)", "ixi_gt59", "#00b894", "s"),
        ("OASIS-2 CN 60–97 (ext)", "oasis2_cn_60_97", "#f47230", "^"),
        ("ds004392 PD 55–89 (ext)", "ds004392_55_89", "#d62728", "D"),
        ("ds000245 PD 52–78 (ext)", "ds000245_52_78", "#7f5af0", "v"),
    ]
    for lbl, key, col, mk in series:
        vals = [abs(r["aging_metrics"][key]["rho"]) for r in quad_rows]
        ax.plot(lams, vals, marker=mk, color=col, lw=2.0, ms=6.5, label=lbl)
    ax.axvline(25.0, color="#444", ls="--", lw=1.0, alpha=0.8)
    ax.set_xlabel("Biological invariance weight λ_bio (IXI [age, age²])")
    ax.set_ylabel("|Spearman ρ(T1w Q_abs, Age)|")
    ax.set_ylim(0.0, 0.60)
    ax.set_title("A. Aging Drift vs. λ_bio (Standard 16-IQM)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.6, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel B: Artifact sensitivity retention across same λ_bio sweep
    ax = axes[1]
    art_series = [
        ("ABIDE 17-site LOSO AUC", "abide_17site_loso_auc", "#257de0", "o"),
        ("DS030 External E/A AUC", "ds030_ext_auc_ea", "#00b894", "s"),
        ("MR-ART Motion 1v3 AUC", "mrart_1v3_auc", "#f47230", "^"),
        ("FastSurfer Euler r", "fastsurfer_euler_pearson_r", "#7f5af0", "D"),
    ]
    for lbl, key, col, mk in art_series:
        vals = [r["artifact_metrics"][key] for r in quad_rows]
        ax.plot(lams, vals, marker=mk, color=col, lw=2.0, ms=6.5, label=lbl)
    ax.axvline(25.0, color="#444", ls="--", lw=1.0, alpha=0.8)
    ax.set_xlabel("Biological invariance weight λ_bio (IXI [age, age²])")
    ax.set_ylabel("Artifact / Cortical QC Metric")
    ax.set_ylim(0.65, 1.00)
    ax.set_title("B. Artifact Detection Retention vs. λ_bio", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel C: Headline model comparison (age slope pts/decade + WMH rho)
    ax = axes[2]
    pick_labels = [
        ("std_lam0", "Std\nλ=0"),
        ("std_ixi_age_lam25", "Std+IXI\n[age] λ=25"),
        ("std_ixi_quad_lam25", "Std+IXI\n[age,age²] λ=25"),
        ("clin_lam0", "Clinical\nλ=0"),
        ("clin_ixi_quad_lam25", "Clinical+IXI\n[age,age²] λ=25"),
    ]
    by_lbl = {r["label"]: r for r in results}
    picked = [(short, by_lbl[k]) for k, short in pick_labels if k in by_lbl]
    x = np.arange(len(picked))
    w = 0.26
    o2_slopes = [abs(r["aging_metrics"]["oasis2_cn_60_97"]["pts_per_decade"]) for _, r in picked]
    pd_slopes = [abs(r["aging_metrics"]["ds004392_55_89"]["pts_per_decade"]) for _, r in picked]
    ix_slopes = [abs(r["aging_metrics"]["ixi_20_86"]["pts_per_decade"]) for _, r in picked]
    ax.bar(x - w, ix_slopes, w, color="#257de0", alpha=0.88, label="IXI 20–86")
    ax.bar(x, o2_slopes, w, color="#f47230", alpha=0.88, label="OASIS-2 CN")
    ax.bar(x + w, pd_slopes, w, color="#d62728", alpha=0.88, label="ds004392 PD")
    ax.set_xticks(x, [s for s, _ in picked], fontsize=8.0)
    ax.set_ylabel("|Q_abs Slope| (points per decade)")
    ax.set_title("C. Age Slope Comparison: Standard vs. Clinical", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.0, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    abide = pd.read_csv(REPO / "benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv", sep="\t")
    ds030 = pd.read_csv(REPO / "benchmark_output/11e_ds030_external_qc_validation/ds030_ghibli_iqms.tsv", sep="\t")
    mrart = pd.read_csv(REPO / "benchmark_output/09d_stage4_new_iqm_real_validation/mrart_t1w_new_iqms.tsv", sep="\t")
    fs = pd.read_csv(REPO / "benchmark_output/10d_priority2a_fastsurfer_audit/fastsurfer_full_merged.tsv", sep="\t")
    ixi = pd.read_csv(REPO / "benchmark_output/09a_stage4_ixi_lifespan_covariates/ixi_features.tsv", sep="\t")
    ixi_valid = ixi.loc[ixi["age"].notna()].copy()

    oasis2 = pd.read_csv(REPO / "benchmark_output/09b_stage4_oasis2_longitudinal_atrophy/oasis2_features.tsv", sep="\t")
    oasis2_cn = oasis2.loc[(oasis2["group"] == "Nondemented") & (oasis2["cdr"] == 0.0) & oasis2["age"].notna()].copy()

    pd_all = pd.read_csv(
        REPO / "benchmark_output/13d_openneuro_pd_initial_pass/pd_openneuro_dual_qc.tsv",
        sep="\t",
        dtype={"subject": str, "session": str, "scan_id": str},
    )
    pd_4392 = pd_all.loc[(pd_all["cohort"] == "ds004392") & (pd_all["modality"] == "T1w") & pd_all["age"].notna()].copy()
    pd_0245 = pd_all.loc[(pd_all["cohort"] == "ds000245") & (pd_all["modality"] == "T1w") & pd_all["age"].notna()].copy()

    les315 = pd.read_csv(REPO / "benchmark_output/13c_stage3a_wmh_full43_lesion_audit/full43_lesion_unmasked.tsv", sep="\t")

    std_feats = list(DEFAULT_T1W_Q_ABS_PRESET["feature_names"])
    clin_feats = list(DEFAULT_T1W_CLINICAL_Q_ABS_PRESET["feature_names"])

    configs = [
        # Standard 16-IQM sweep
        ("std_lam0", std_feats, 0.0, "none"),
        ("std_ixi_age_lam10", std_feats, 10.0, "ixi_age"),
        ("std_ixi_age_lam25", std_feats, 25.0, "ixi_age"),
        ("std_ixi_quad_lam10", std_feats, 10.0, "ixi_age_quad"),
        ("std_ixi_quad_lam25", std_feats, 25.0, "ixi_age_quad"),
        ("std_ixi_quad_lam50", std_feats, 50.0, "ixi_age_quad"),
        ("std_ixi_old55_lam25", std_feats, 25.0, "ixi_old55_age"),
        ("std_ixi_old55_lam50", std_feats, 50.0, "ixi_old55_age"),
        # Clinical 13-IQM (mask-free pathology-tolerant) + aging invariance
        ("clin_lam0", clin_feats, 0.0, "none"),
        ("clin_ixi_age_lam25", clin_feats, 25.0, "ixi_age"),
        ("clin_ixi_quad_lam25", clin_feats, 25.0, "ixi_age_quad"),
        ("clin_ixi_quad_lam50", clin_feats, 50.0, "ixi_age_quad"),
    ]

    results: list[dict[str, Any]] = []
    hdr = (
        f"{'Config':<22} | {'ABIDE':>6} | {'DS030':>6} | {'MR1v3':>6} | {'FS_r':>6} | "
        f"{'IXI':>7} | {'IXI>59':>7} | {'O2_CN (pts/d)':>14} | {'4392 (pts/d)':>14} | {'0245':>7} | {'WMH170':>7} | {'Les315':>7}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, feats, lam_b, bio_mode in configs:
        res = _evaluate_config(
            label=label,
            feats=feats,
            lambda_bio=lam_b,
            bio_mode=bio_mode,
            abide=abide,
            ixi_valid=ixi_valid,
            ds030=ds030,
            mrart=mrart,
            fs=fs,
            oasis2_cn=oasis2_cn,
            pd_4392=pd_4392,
            pd_0245=pd_0245,
            les315=les315,
        )
        results.append(res)
        am = res["artifact_metrics"]
        ag = res["aging_metrics"]
        lm = res["lesion_metrics"]
        print(
            f"{label:<22} | {am['abide_17site_loso_auc']:>6.4f} | {am['ds030_ext_auc_ea']:>6.4f} | "
            f"{am['mrart_1v3_auc']:>6.4f} | {am['fastsurfer_euler_pearson_r']:>6.4f} | "
            f"{ag['ixi_20_86']['rho']:>+7.3f} | {ag['ixi_gt59']['rho']:>+7.3f} | "
            f"{ag['oasis2_cn_60_97']['rho']:>+6.3f} ({ag['oasis2_cn_60_97']['pts_per_decade']:>+5.1f}) | "
            f"{ag['ds004392_55_89']['rho']:>+6.3f} ({ag['ds004392_55_89']['pts_per_decade']:>+5.1f}) | "
            f"{ag['ds000245_52_78']['rho']:>+7.3f} | {lm['wmh_170_rho_vol']:>+7.3f} | {lm['all_315_rho_vol']:>+7.3f}"
        )

    fig_path = OUT_DIR / "fig1_aging_invariant_qabs.png"
    _make_figure(results, fig_path)

    # Strip full serialized preset dicts from top-level summary except for the two candidate presets
    candidate_presets = {
        r["label"]: r["_model_preset"]
        for r in results
        if r["label"] in {"std_ixi_quad_lam25", "std_ixi_age_lam25", "clin_ixi_quad_lam25"}
    }
    clean_results = [{k: v for k, v in r.items() if k != "_model_preset"} for r in results]

    payload = {
        "benchmark": "13e_aging_invariant_qabs_audit",
        "cohorts": {
            "abide1_n": int(len(abide)),
            "ixi_bio_ref_n": int(len(ixi_valid)),
            "ds030_n": int(len(ds030)),
            "mrart_n": int(len(mrart)),
            "fastsurfer_n": int(len(fs)),
            "oasis2_cn_n": int(len(oasis2_cn)),
            "ds004392_t1w_n": int(len(pd_4392)),
            "ds000245_t1w_n": int(len(pd_0245)),
            "stage3a_wmh_n": int(len(les315)),
        },
        "results": clean_results,
        "candidate_presets": candidate_presets,
        "figure_path": str(fig_path.relative_to(REPO)),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nWrote {REF_JSON} and {fig_path}")


if __name__ == "__main__":
    main()
