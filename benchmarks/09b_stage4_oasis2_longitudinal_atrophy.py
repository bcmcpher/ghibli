"""Stage 4B: OASIS-2 Longitudinal (150 subjects, 373 sessions, ages 60-96) Real Atrophy & QC Audit.

Validates Stage 3B-2 synthetic longitudinal neurodegeneration claims on real elderly clinical MRI:
  - Part A: Blind ghibli volumetrics (BPF, ICV) vs. official OASIS-2 nWBV & eTIV + clinical MMSE/CDR.
  - Part B: Real longitudinal within-subject atrophy slopes (Nondemented vs. Converted vs. Demented)
    across BPF, GM_frac, Ventricle_frac, MTL_GM_frac, and official nWBV.
  - Part C: Real disease-vs-quality confound audit (do Demented subjects have systematically lower
    blind IQMs?) and QC-gated longitudinal slope stability.
  - Part D: Real within-session test-retest reliability (mpr-1 vs. mpr-2) across volumetrics & IQMs.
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
from sklearn.metrics import roc_auc_score

from ghibli.biology.volumetrics import extract_structural_volumetrics
from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.structural import _resolve_icv_mask, extract_structural_iqms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MANIFEST_PATH = Path("/media/data/qc-studio/data/external_cohorts/oasis2/oasis2_manifest.tsv")
OUT_DIR = Path("benchmark_output/09b_stage4_oasis2_longitudinal_atrophy")
REF_JSON = Path("benchmarks/references/stage4_oasis2_longitudinal_atrophy.json")


def _extract_one_scan(path_str: str) -> dict[str, float] | None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        img = nib.load(str(p))
        data, affine, zooms = canonicalize_to_ras(img)
        vol = data[..., 0] if data.ndim == 4 else data
        icv, _, _ = _resolve_icv_mask(vol, affine, modality="T1w", icv_mask=None, device="cpu")
        iqms = extract_structural_iqms(
            vol, zooms=zooms, affine=affine, modality="T1w", icv_mask=icv, device="cpu"
        )
        vols = extract_structural_volumetrics(
            vol, zooms=zooms, affine=affine, modality="T1w", icv_mask=icv, device="cpu"
        )
        out: dict[str, float] = {}
        for k, v in iqms.items():
            out[f"iqm_{k}"] = float(v)
        for k, v in vols.items():
            out[f"vol_{k}"] = float(v)
        return out
    except Exception as exc:
        print(f"[OASIS-2 WARN] Failed {p}: {exc}", flush=True)
        return None


def _worker_extract_session(row_dict: dict[str, Any]) -> dict[str, Any] | None:
    feats = _extract_one_scan(str(row_dict["nifti_path"]))
    if feats is None:
        return None
    out = dict(row_dict)
    out.update(feats)
    return out


def _worker_extract_retest(row_dict: dict[str, Any]) -> dict[str, Any] | None:
    rpath = str(row_dict.get("retest_path", "")).strip()
    if not rpath:
        return None
    feats = _extract_one_scan(rpath)
    if feats is None:
        return None
    out = {"scan_id": row_dict["scan_id"], "subject": row_dict["subject"], "group": row_dict["group"]}
    out.update(feats)
    return out


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return 0.0
    vp = ((a.size - 1) * np.var(a, ddof=1) + (b.size - 1) * np.var(b, ddof=1)) / max(
        a.size + b.size - 2, 1
    )
    return float((np.mean(a) - np.mean(b)) / max(np.sqrt(vp), 1e-8))


def _binary_auc(pos: np.ndarray, neg: np.ndarray, higher_is_pos: bool = True) -> float:
    pos = pos[np.isfinite(pos)]
    neg = neg[np.isfinite(neg)]
    if pos.size < 3 or neg.size < 3:
        return 0.5
    y = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
    s = np.concatenate([pos, neg])
    if not higher_is_pos:
        s = -s
    return float(roc_auc_score(y, s))


def _compute_subject_slopes(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for subj, sub in df.groupby("subject"):
        sub = sub.sort_values("mr_delay_days")
        years = sub["mr_delay_days"].to_numpy(dtype=np.float64) / 365.25
        span = float(years.max() - years.min())
        if len(sub) < 2 or span < 0.4:
            continue
        rec: dict[str, Any] = {
            "subject": str(subj),
            "group": str(sub["group"].iloc[0]),
            "n_visits": int(len(sub)),
            "span_years": round(span, 3),
            "baseline_age": float(sub["age"].iloc[0]),
            "sex": str(sub["sex"].iloc[0]),
        }
        for m in metrics:
            vals = sub[m].to_numpy(dtype=np.float64)
            ok = np.isfinite(vals) & np.isfinite(years)
            if int(ok.sum()) >= 2 and float(np.ptp(years[ok])) >= 0.4:
                rec[f"slope_{m}"] = float(np.polyfit(years[ok], vals[ok], 1)[0])
            else:
                rec[f"slope_{m}"] = float("nan")
        rows.append(rec)
    return pd.DataFrame(rows)


def _icc_2_1(x1: np.ndarray, x2: np.ndarray) -> float:
    """Two-way random effects absolute-agreement single-measure ICC(2,1)."""
    ok = np.isfinite(x1) & np.isfinite(x2)
    if int(ok.sum()) < 5:
        return 0.0
    mat = np.column_stack([x1[ok], x2[ok]])
    n, k = mat.shape
    grand = float(np.mean(mat))
    row_means = np.mean(mat, axis=1)
    col_means = np.mean(mat, axis=0)
    ms_r = k * float(np.sum((row_means - grand) ** 2)) / max(n - 1, 1)
    ms_c = n * float(np.sum((col_means - grand) ** 2)) / max(k - 1, 1)
    resid = mat - row_means[:, None] - col_means[None, :] + grand
    ms_e = float(np.sum(resid**2)) / max((n - 1) * (k - 1), 1)
    denom = ms_r + (k - 1) * ms_e + k * (ms_c - ms_e) / max(n, 1)
    if abs(denom) <= 1e-12:
        return 0.0
    return float((ms_r - ms_e) / denom)


def _plot_oasis2_figure(df: pd.DataFrame, slopes: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    colors = {"Nondemented": "#2b8cbe", "Converted": "#fdae61", "Demented": "#d7191c"}

    # Panel A: Blind ghibli BPF vs Official OASIS-2 nWBV
    ax = axes[0]
    for grp in ("Nondemented", "Converted", "Demented"):
        sub = df[df["group"] == grp]
        ax.scatter(sub["nwbv"], sub["vol_bpf"], s=16, alpha=0.65, label=grp, color=colors[grp])
    r_val = float(stats.pearsonr(df["nwbv"], df["vol_bpf"]).statistic)
    ax.set_title(f"A. Blind ghibli BPF vs Official nWBV (r={r_val:.3f})")
    ax.set_xlabel("Official OASIS-2 nWBV")
    ax.set_ylabel("Blind ghibli BPF")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    # Panel B: Longitudinal Annual BPF Slope by Clinical Group
    ax = axes[1]
    order = ["Nondemented", "Converted", "Demented"]
    data_box = [
        slopes.loc[slopes["group"] == g, "slope_vol_bpf"].dropna().to_numpy() for g in order
    ]
    bp = ax.boxplot(data_box, tick_labels=order, patch_artist=True, showfliers=False)
    for patch, g in zip(bp["boxes"], order, strict=True):
        patch.set_facecolor(colors[g])
        patch.set_alpha(0.7)
    ax.axhline(0.0, color="black", ls="--", lw=0.8)
    ax.set_title("B. Real Longitudinal Atrophy Slopes")
    ax.set_ylabel("Annual ΔBPF / year")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Real Quality Confound (CN vs Demented CAT12 NCR & CJV)
    ax = axes[2]
    iqm_check = ["iqm_cjv", "iqm_cat_ncr", "iqm_rpve_gm", "iqm_efc"]
    ds = [
        _cohens_d(
            df.loc[df["group"] == "Demented", c].to_numpy(),
            df.loc[df["group"] == "Nondemented", c].to_numpy(),
        )
        for c in iqm_check
    ]
    ax.barh([c.replace("iqm_", "") for c in iqm_check], ds, color="#6a51a3", alpha=0.8)
    ax.axvline(0.0, color="black", lw=0.8)
    ax.set_xlabel("Cohen's d (Demented − Nondemented)")
    ax.set_title("C. Real Disease–Quality Confound in IQMs")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4B OASIS-2 Longitudinal Atrophy Benchmark")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--n-retest", type=int, default=60)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat_tsv = OUT_DIR / "oasis2_features.tsv"
    retest_tsv = OUT_DIR / "oasis2_retest_features.tsv"

    manifest = pd.read_csv(MANIFEST_PATH, sep="\t")
    if feat_tsv.exists():
        df = pd.read_csv(feat_tsv, sep="\t")
        print(f"[OASIS-2] Loaded cached features: {len(df)} sessions <- {feat_tsv}", flush=True)
    else:
        print(
            f"[OASIS-2] Extracting blind IQMs + volumetrics for {len(manifest)} sessions "
            f"({args.workers} workers)...",
            flush=True,
        )
        rows = Parallel(n_jobs=args.workers, prefer="processes")(
            delayed(_worker_extract_session)(r) for r in manifest.to_dict(orient="records")
        )
        df = pd.DataFrame([r for r in rows if r is not None])
        df.to_csv(feat_tsv, sep="\t", index=False)
        print(f"[OASIS-2] Saved {len(df)} sessions -> {feat_tsv}", flush=True)

    # Part A: Validation against official OASIS-2 volumetrics & clinical scores
    def _corr_pair(col_a: str, col_b: str) -> dict[str, float]:
        sub = df[[col_a, col_b]].dropna()
        if len(sub) < 5:
            return {"n": 0, "pearson_r": 0.0, "spearman_rho": 0.0}
        return {
            "n": int(len(sub)),
            "pearson_r": round(float(stats.pearsonr(sub[col_a], sub[col_b]).statistic), 4),
            "spearman_rho": round(float(stats.spearmanr(sub[col_a], sub[col_b]).statistic), 4),
        }

    official_alignment = {
        "ghibli_bpf_vs_official_nwbv": _corr_pair("vol_bpf", "nwbv"),
        "ghibli_icv_vs_official_etiv": _corr_pair("vol_icv_ml", "etiv"),
        "ghibli_bpf_vs_age": _corr_pair("vol_bpf", "age"),
        "official_nwbv_vs_age": _corr_pair("nwbv", "age"),
        "ghibli_ventricle_vs_age": _corr_pair("vol_ventricle_frac", "age"),
        "ghibli_bpf_vs_mmse": _corr_pair("vol_bpf", "mmse"),
        "ghibli_mtl_gm_vs_mmse": _corr_pair("vol_mtl_gm_frac", "mmse"),
    }

    # Baseline Visit 1 CN vs AD cross-sectional separation
    base_df = df.sort_values(["subject", "visit"]).drop_duplicates("subject", keep="first")
    cn_b = base_df[base_df["group"] == "Nondemented"]
    ad_b = base_df[base_df["group"] == "Demented"]
    baseline_cn_vs_ad = {
        "n_cn": int(len(cn_b)),
        "n_ad": int(len(ad_b)),
        "ghibli_bpf": {
            "cohens_d_cn_minus_ad": round(
                _cohens_d(cn_b["vol_bpf"].to_numpy(), ad_b["vol_bpf"].to_numpy()), 4
            ),
            "roc_auc": round(
                _binary_auc(ad_b["vol_bpf"].to_numpy(), cn_b["vol_bpf"].to_numpy(), False), 4
            ),
        },
        "official_nwbv": {
            "cohens_d_cn_minus_ad": round(
                _cohens_d(cn_b["nwbv"].to_numpy(), ad_b["nwbv"].to_numpy()), 4
            ),
            "roc_auc": round(
                _binary_auc(ad_b["nwbv"].to_numpy(), cn_b["nwbv"].to_numpy(), False), 4
            ),
        },
        "ghibli_ventricle_frac": {
            "cohens_d_ad_minus_cn": round(
                _cohens_d(
                    ad_b["vol_ventricle_frac"].to_numpy(), cn_b["vol_ventricle_frac"].to_numpy()
                ),
                4,
            ),
            "roc_auc": round(
                _binary_auc(
                    ad_b["vol_ventricle_frac"].to_numpy(),
                    cn_b["vol_ventricle_frac"].to_numpy(),
                    True,
                ),
                4,
            ),
        },
        "ghibli_mtl_gm_frac": {
            "cohens_d_cn_minus_ad": round(
                _cohens_d(cn_b["vol_mtl_gm_frac"].to_numpy(), ad_b["vol_mtl_gm_frac"].to_numpy()),
                4,
            ),
            "roc_auc": round(
                _binary_auc(
                    ad_b["vol_mtl_gm_frac"].to_numpy(), cn_b["vol_mtl_gm_frac"].to_numpy(), False
                ),
                4,
            ),
        },
    }

    # Part B: Real longitudinal within-subject atrophy slopes
    slope_metrics = ["vol_bpf", "vol_gm_frac", "vol_ventricle_frac", "vol_mtl_gm_frac", "nwbv"]
    slopes = _compute_subject_slopes(df, slope_metrics)
    longitudinal_summary: dict[str, Any] = {
        "n_longitudinal_subjects": int(len(slopes)),
        "groups": {str(k): int(v) for k, v in slopes["group"].value_counts().items()},
        "metrics": {},
    }
    for m in slope_metrics:
        col = f"slope_{m}"
        cn_s = slopes.loc[slopes["group"] == "Nondemented", col].dropna().to_numpy()
        conv_s = slopes.loc[slopes["group"] == "Converted", col].dropna().to_numpy()
        ad_s = slopes.loc[slopes["group"] == "Demented", col].dropna().to_numpy()
        higher_ad = m == "vol_ventricle_frac"
        longitudinal_summary["metrics"][m] = {
            "cn_mean_per_yr": round(float(np.mean(cn_s)), 5) if cn_s.size else 0.0,
            "converted_mean_per_yr": round(float(np.mean(conv_s)), 5) if conv_s.size else 0.0,
            "ad_mean_per_yr": round(float(np.mean(ad_s)), 5) if ad_s.size else 0.0,
            "cohens_d_ad_vs_cn": round(_cohens_d(ad_s, cn_s), 4),
            "roc_auc_ad_vs_cn": round(_binary_auc(ad_s, cn_s, higher_is_pos=higher_ad), 4),
            "roc_auc_converted_vs_cn": round(
                _binary_auc(conv_s, cn_s, higher_is_pos=higher_ad), 4
            ),
        }

    # Part C: Disease-vs-Quality confound & QC-gating sensitivity
    qc_cols = [
        "iqm_cjv",
        "iqm_cnr",
        "iqm_efc",
        "iqm_fwhm_avg",
        "iqm_cat_ncr",
        "iqm_cat_icr",
        "iqm_rpve_gm",
        "iqm_laplacian_var",
        "iqm_tenengrad",
        "iqm_gibbs_ringing_index",
    ]
    disease_quality_confound: dict[str, Any] = {}
    for c in qc_cols:
        if c in df.columns:
            a = df.loc[df["group"] == "Demented", c].dropna().to_numpy()
            b = df.loc[df["group"] == "Nondemented", c].dropna().to_numpy()
            disease_quality_confound[c] = {
                "demented_mean": round(float(np.mean(a)), 5),
                "nondemented_mean": round(float(np.mean(b)), 5),
                "cohens_d_ad_minus_cn": round(_cohens_d(a, b), 4),
            }

    # QC-gating out worst 10% real quality sessions (highest composite z of cjv + cat_ncr + efc)
    z_bad = (
        stats.zscore(df["iqm_cjv"].to_numpy())
        + stats.zscore(df["iqm_cat_ncr"].to_numpy())
        + stats.zscore(df["iqm_efc"].to_numpy())
    ) / 3.0
    q90 = float(np.percentile(z_bad, 90.0))
    df_gated = df[z_bad <= q90].copy()
    slopes_gated = _compute_subject_slopes(df_gated, ["vol_bpf", "nwbv"])
    cn_g = slopes_gated.loc[slopes_gated["group"] == "Nondemented", "slope_vol_bpf"].dropna().to_numpy()
    ad_g = slopes_gated.loc[slopes_gated["group"] == "Demented", "slope_vol_bpf"].dropna().to_numpy()
    cn_raw = slopes.loc[slopes["group"] == "Nondemented", "slope_vol_bpf"].dropna().to_numpy()
    ad_raw = slopes.loc[slopes["group"] == "Demented", "slope_vol_bpf"].dropna().to_numpy()
    qc_gating_effect = {
        "n_sessions_raw": int(len(df)),
        "n_sessions_gated": int(len(df_gated)),
        "n_subjects_gated": int(len(slopes_gated)),
        "raw_cn_slope_sd": round(float(np.std(cn_raw, ddof=1)), 5),
        "gated_cn_slope_sd": round(float(np.std(cn_g, ddof=1)), 5),
        "raw_ad_vs_cn_auc": round(_binary_auc(ad_raw, cn_raw, False), 4),
        "gated_ad_vs_cn_auc": round(_binary_auc(ad_g, cn_g, False), 4),
        "raw_ad_vs_cn_d": round(_cohens_d(ad_raw, cn_raw), 4),
        "gated_ad_vs_cn_d": round(_cohens_d(ad_g, cn_g), 4),
    }

    # Part D: Within-session test-retest reliability (mpr-1 vs. mpr-2)
    if retest_tsv.exists():
        df_rt = pd.read_csv(retest_tsv, sep="\t")
        print(f"[OASIS-2] Loaded cached retest features: {len(df_rt)} <- {retest_tsv}", flush=True)
    else:
        cand_rt = manifest[manifest["retest_path"].fillna("").str.len() > 0].head(args.n_retest)
        print(
            f"[OASIS-2] Extracting within-session mpr-2 retest scans (n={len(cand_rt)})...",
            flush=True,
        )
        rt_rows = Parallel(n_jobs=args.workers, prefer="processes")(
            delayed(_worker_extract_retest)(r) for r in cand_rt.to_dict(orient="records")
        )
        df_rt = pd.DataFrame([r for r in rt_rows if r is not None])
        df_rt.to_csv(retest_tsv, sep="\t", index=False)

    merged_rt = df.merge(df_rt, on="scan_id", suffixes=("_mpr1", "_mpr2"))
    rt_cols = [
        "vol_bpf",
        "vol_icv_ml",
        "vol_gm_frac",
        "vol_ventricle_frac",
        "iqm_cjv",
        "iqm_cnr",
        "iqm_efc",
        "iqm_fwhm_avg",
        "iqm_inu_range",
        "iqm_cat_ncr",
        "iqm_cat_icr",
        "iqm_rpve_gm",
        "iqm_laplacian_var",
        "iqm_tenengrad",
        "iqm_gibbs_ringing_index",
    ]
    test_retest: dict[str, Any] = {"n_pairs": int(len(merged_rt)), "metrics": {}}
    for c in rt_cols:
        c1, c2 = f"{c}_mpr1", f"{c}_mpr2"
        if c1 in merged_rt.columns and c2 in merged_rt.columns:
            x1 = merged_rt[c1].to_numpy(dtype=np.float64)
            x2 = merged_rt[c2].to_numpy(dtype=np.float64)
            ok = np.isfinite(x1) & np.isfinite(x2)
            if int(ok.sum()) >= 5:
                test_retest["metrics"][c] = {
                    "pearson_r": round(float(stats.pearsonr(x1[ok], x2[ok]).statistic), 4),
                    "icc_2_1": round(_icc_2_1(x1, x2), 4),
                }

    fig_path = OUT_DIR / "fig1_oasis2_longitudinal_and_qc.png"
    _plot_oasis2_figure(df, slopes, fig_path)

    report = {
        "cohort": "OASIS2_Longitudinal_T1w",
        "n_sessions": int(len(df)),
        "n_subjects": int(df["subject"].nunique()),
        "official_alignment": official_alignment,
        "baseline_cn_vs_ad": baseline_cn_vs_ad,
        "longitudinal_atrophy_slopes": longitudinal_summary,
        "disease_quality_confound": disease_quality_confound,
        "qc_gating_effect": qc_gating_effect,
        "within_session_test_retest": test_retest,
        "figure": str(fig_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2))
    print(f"[OASIS-2] Complete in {report['elapsed_sec']}s -> {REF_JSON}", flush=True)
    print(json.dumps(official_alignment, indent=2), flush=True)
    print(json.dumps(longitudinal_summary["metrics"]["vol_bpf"], indent=2), flush=True)


if __name__ == "__main__":
    main()
