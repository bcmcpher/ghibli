"""Stage 4A: IXI Lifespan (n~581, ages 20-86, 3 hospital scanners) Real Covariate & Harmonization Audit.

Validates Stage 3B-3 synthetic covariate claims on real multi-vendor human lifespan data:
  - Guys Hospital (Philips 1.5T), Hammersmith Hospital (Philips 3.0T), IoP (GE 1.5T)
  - Part A: Real lifespan brain atrophy curves (Age <-> BPF, GM_frac, Ventricle_frac, MTL/Frontal)
    and sex ICV dimorphism (M vs F Cohen's d) using strictly blind ghibli soft-PVE volumetrics.
  - Part B: Multi-vendor harmonization of volumetrics & structural IQMs (Raw, ComBat, CovBat,
    W-BLR, W-BLR+CovBat, SHASH HBR) with vs. without Age+Sex biological covariates, including
    strict in-fold out-of-sample (OOS) 5-fold cross-validation.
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ghibli.biology.volumetrics import extract_structural_volumetrics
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
from ghibli.iqm.structural import _resolve_icv_mask, extract_structural_iqms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MANIFEST_PATH = Path("/media/data/qc-studio/data/external_cohorts/ixi/ixi_manifest.tsv")
MRART_MERGED = Path("benchmark_output/01_mriqc_alignment_v2/merged_alignment.tsv")
OUT_DIR = Path("benchmark_output/09a_stage4_ixi_lifespan_covariates")
REF_JSON = Path("benchmarks/references/stage4_ixi_lifespan_covariates.json")

VOL_COLS = [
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

CORE_IQM_COLS = [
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

NEW_IQM_COLS = [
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


def _worker_extract_ixi(row_dict: dict[str, Any]) -> dict[str, Any] | None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass
    p = Path(str(row_dict["nifti_path"]))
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
        out: dict[str, Any] = dict(row_dict)
        for k, v in iqms.items():
            out[f"iqm_{k}"] = v
        for k, v in vols.items():
            out[f"vol_{k}"] = v
        return out
    except Exception as exc:
        print(f"[IXI WARN] Failed {p.name}: {exc}", flush=True)
        return None


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if a.size < 3 or b.size < 3:
        return 0.0
    v_pool = ((a.size - 1) * np.var(a, ddof=1) + (b.size - 1) * np.var(b, ddof=1)) / max(
        a.size + b.size - 2, 1
    )
    return float((np.mean(a) - np.mean(b)) / max(np.sqrt(v_pool), 1e-8))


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
    if uniq.size < 2:
        return 0.5
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    probs = np.zeros((len(y), uniq.size), dtype=np.float64)
    for tr, te in skf.split(x, y):
        clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
        clf.fit(x[tr], y[tr])
        probs[te] = clf.predict_proba(x[te])
    return float(roc_auc_score(y, probs, multi_class="ovr", average="macro"))


def _audit_vol_matrix(df: pd.DataFrame, x: np.ndarray, cols: list[str]) -> dict[str, Any]:
    sites = df["site"].to_numpy()
    ages = df["age"].to_numpy(dtype=np.float64)
    sex_m = (df["sex"] == "M").to_numpy()

    idx_bpf = cols.index("vol_bpf")
    idx_gm = cols.index("vol_gm_frac")
    idx_vent = cols.index("vol_ventricle_frac")
    idx_icv = cols.index("vol_icv_ml")

    bpf = x[:, idx_bpf]
    gm = x[:, idx_gm]
    vent = x[:, idx_vent]
    icv = x[:, idx_icv]

    slope_bpf_dec = float(np.polyfit(ages / 10.0, bpf, 1)[0])
    r_age_bpf = float(stats.pearsonr(ages, bpf).statistic)
    r_age_gm = float(stats.pearsonr(ages, gm).statistic)
    r_age_vent = float(stats.pearsonr(ages, vent).statistic)
    d_sex_icv = _cohens_d(icv[sex_m], icv[~sex_m])

    # Ridge 5-fold CV Age R^2 from volumetrics
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    age_pred = np.zeros_like(ages)
    for tr, te in skf.split(x, sites):
        mu = np.mean(x[tr], axis=0)
        sd = np.std(x[tr], axis=0) + 1e-8
        reg = Ridge(alpha=1.0)
        reg.fit((x[tr] - mu) / sd, ages[tr])
        age_pred[te] = reg.predict((x[te] - mu) / sd)
    age_r2 = float(r2_score(ages, age_pred))

    eta2s = [_site_eta2(x[:, j], sites) for j in range(x.shape[1])]
    return {
        "rf_site_auc": round(_rf_site_auc(x, sites), 4),
        "mean_site_eta2": round(float(np.mean(eta2s)), 5),
        "age_bpf_slope_per_decade": round(slope_bpf_dec, 5),
        "age_bpf_r": round(r_age_bpf, 4),
        "age_gm_frac_r": round(r_age_gm, 4),
        "age_vent_frac_r": round(r_age_vent, 4),
        "sex_icv_cohens_d": round(d_sex_icv, 4),
        "age_cv_r2": round(age_r2, 4),
    }


def _audit_iqm_matrix(x: np.ndarray, sites: np.ndarray, ages: np.ndarray) -> dict[str, Any]:
    kw_sig = 0
    sw_non_norm = 0
    skews: list[float] = []
    eta2s: list[float] = []
    for j in range(x.shape[1]):
        col = x[:, j]
        groups = [col[sites == s] for s in np.unique(sites)]
        try:
            p_kw = float(stats.kruskal(*groups).pvalue)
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

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    age_pred = np.zeros_like(ages)
    for tr, te in skf.split(x, sites):
        mu = np.mean(x[tr], axis=0)
        sd = np.std(x[tr], axis=0) + 1e-8
        reg = Ridge(alpha=10.0)
        reg.fit((x[tr] - mu) / sd, ages[tr])
        age_pred[te] = reg.predict((x[te] - mu) / sd)

    return {
        "rf_site_auc": round(_rf_site_auc(x, sites), 4),
        "mean_site_eta2": round(float(np.mean(eta2s)), 5),
        "kw_sig_pct": round(100.0 * kw_sig / x.shape[1], 1),
        "mean_abs_skew": round(float(np.mean(skews)), 4),
        "shapiro_nonnormal_pct": round(100.0 * sw_non_norm / x.shape[1], 1),
        "age_cv_r2": round(float(r2_score(ages, age_pred)), 4),
    }


def _run_strict_oos_cv(
    df: pd.DataFrame,
    cols: list[str],
    include_covs: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    sites = df["site"].to_numpy()
    ages = df["age"].to_numpy(dtype=np.float64)
    cov_cols = ["age", "sex_num"] if include_covs else None

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    uniq, y_site = np.unique(sites, return_inverse=True)

    methods = ("raw", "combat", "covbat", "wblr_covbat")
    site_probs = {m: np.zeros((len(df), uniq.size), dtype=np.float64) for m in methods}
    age_preds = {m: np.zeros(len(df), dtype=np.float64) for m in methods}

    for tr, te in skf.split(df, y_site):
        df_tr = df.iloc[tr].reset_index(drop=True)
        df_te = df.iloc[te].reset_index(drop=True)

        x_tr_raw = df_tr[cols].to_numpy(dtype=np.float64)
        x_te_raw = df_te[cols].to_numpy(dtype=np.float64)

        tr_cb, te_cb = fit_transform_combat_split(
            df_tr, df_te, cols, site_col="site", covar_cols=cov_cols
        )
        tr_cv, te_cv = fit_transform_covbat_split(
            df_tr, df_te, cols, site_col="site", covar_cols=cov_cols
        )
        tr_wc, te_wc = fit_transform_wblr_covbat_split(
            df_tr,
            df_te,
            cols,
            site_col="site",
            covar_cols=cov_cols,
        )

        mats = {
            "raw": (x_tr_raw, x_te_raw),
            "combat": (tr_cb[cols].to_numpy(dtype=np.float64), te_cb[cols].to_numpy(dtype=np.float64)),
            "covbat": (tr_cv[cols].to_numpy(dtype=np.float64), te_cv[cols].to_numpy(dtype=np.float64)),
            "wblr_covbat": (
                tr_wc[cols].to_numpy(dtype=np.float64),
                te_wc[cols].to_numpy(dtype=np.float64),
            ),
        }
        for m, (xtr, xte) in mats.items():
            clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=1)
            clf.fit(xtr, y_site[tr])
            site_probs[m][te] = clf.predict_proba(xte)

            mu = np.mean(xtr, axis=0)
            sd = np.std(xtr, axis=0) + 1e-8
            reg = Ridge(alpha=1.0)
            reg.fit((xtr - mu) / sd, ages[tr])
            age_preds[m][te] = reg.predict((xte - mu) / sd)

    return {
        m: {
            "oos_rf_site_auc": round(
                float(roc_auc_score(y_site, site_probs[m], multi_class="ovr", average="macro")), 4
            ),
            "oos_age_r2": round(float(r2_score(ages, age_preds[m])), 4),
        }
        for m in methods
    }


def _plot_ixi_figure(df: pd.DataFrame, vol_harm: dict[str, np.ndarray], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), dpi=150)
    palette = {
        "Guys_Philips_1.5T": "#1f77b4",
        "HH_Philips_3T": "#d62728",
        "IOP_GE_1.5T": "#2ca02c",
    }

    # Panel 1: Raw BPF vs Age by hospital scanner
    ax = axes[0]
    for site, sub in df.groupby("site"):
        ax.scatter(
            sub["age"],
            sub["vol_bpf"],
            s=14,
            alpha=0.55,
            label=f"{site} (n={len(sub)})",
            color=palette.get(str(site), "#555555"),
        )
        m, b = np.polyfit(sub["age"], sub["vol_bpf"], 1)
        xs = np.linspace(sub["age"].min(), sub["age"].max(), 50)
        ax.plot(xs, m * xs + b, color=palette.get(str(site), "#555555"), lw=2.0)
    ax.set_title("A. IXI Raw Lifespan BPF vs Age (3 Scanners)")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Brain Parenchymal Fraction (BPF)")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(alpha=0.25)

    # Panel 2: CovBat (Age+Sex) Harmonized BPF vs Age
    ax = axes[1]
    bpf_idx = VOL_COLS.index("vol_bpf")
    bpf_cv = vol_harm["covbat_age_sex"][:, bpf_idx]
    for site, idx in df.groupby("site").groups.items():
        pos = df.index.get_indexer(idx)
        ages_s = df.loc[idx, "age"].to_numpy()
        ax.scatter(
            ages_s,
            bpf_cv[pos],
            s=14,
            alpha=0.55,
            label=str(site),
            color=palette.get(str(site), "#555555"),
        )
        m, b = np.polyfit(ages_s, bpf_cv[pos], 1)
        xs = np.linspace(ages_s.min(), ages_s.max(), 50)
        ax.plot(xs, m * xs + b, color=palette.get(str(site), "#555555"), lw=2.0)
    ax.set_title("B. CovBat (Age+Sex) Harmonized BPF")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Harmonized BPF")
    ax.grid(alpha=0.25)

    # Panel 3: Sex ICV Dimorphism across sites (Raw vs CovBat Age+Sex)
    ax = axes[2]
    icv_idx = VOL_COLS.index("vol_icv_ml")
    icv_cv = vol_harm["covbat_age_sex"][:, icv_idx]
    sites_sorted = sorted(df["site"].unique())
    x_pos = np.arange(len(sites_sorted))
    w = 0.34
    m_vals = [float(np.mean(icv_cv[(df["site"] == s) & (df["sex"] == "M")])) for s in sites_sorted]
    f_vals = [float(np.mean(icv_cv[(df["site"] == s) & (df["sex"] == "F")])) for s in sites_sorted]
    ax.bar(x_pos - w / 2, m_vals, width=w, label="Male", color="#3b75af")
    ax.bar(x_pos + w / 2, f_vals, width=w, label="Female", color="#ef8636")
    ax.set_xticks(x_pos)
    ax.set_xticklabels([s.replace("_", "\n") for s in sites_sorted], fontsize=8)
    ax.set_ylabel("Harmonized ICV (mL)")
    ax.set_title("C. Preserved Sex ICV Dimorphism")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def _run_mrart_to_ixi_qc_transfer(df_ixi: pd.DataFrame, seed: int = 42) -> dict[str, Any]:
    """S3: Real MR-ART -> IXI 3-vendor unseen-scanner QC transfer & healthy-aging FPR audit."""
    if not MRART_MERGED.exists():
        return {"skipped": f"Missing {MRART_MERGED}"}
    mr = pd.read_csv(MRART_MERGED, sep="\t")
    cols = [c for c in CORE_IQM_COLS if c in mr.columns and c in df_ixi.columns]
    mr = mr.dropna(subset=cols + ["score"]).copy().reset_index(drop=True)
    mr["site"] = "MRART_Prisma"
    y_mr = (mr["score"].to_numpy(dtype=int) >= 2).astype(int)
    mr_clean_mask = (mr["score"].to_numpy(dtype=int) == 1)

    ixi = df_ixi.dropna(subset=cols + ["age"]).copy().reset_index(drop=True)
    ages = ixi["age"].to_numpy(dtype=np.float64)
    sites = ixi["site"].to_numpy()

    def _fit_predict(x_tr: np.ndarray, x_te: np.ndarray) -> dict[str, np.ndarray]:
        sc = StandardScaler()
        lr = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=seed)
        lr.fit(sc.fit_transform(x_tr), y_mr)
        p_lr = lr.predict_proba(sc.transform(x_te))[:, 1]

        hgb = HistGradientBoostingClassifier(
            max_iter=200, max_depth=4, learning_rate=0.05, class_weight="balanced", random_state=seed
        )
        hgb.fit(x_tr, y_mr)
        p_hgb = hgb.predict_proba(x_te)[:, 1]
        return {"lr": p_lr, "hgb": p_hgb}

    def _summarize_regime(probs_map: dict[str, np.ndarray]) -> dict[str, Any]:
        out_r: dict[str, Any] = {}
        for m, p in probs_map.items():
            pred = (p >= 0.5).astype(int)
            young = ages < 40.0
            old = ages >= 65.0
            per_site = {}
            for s in sorted(np.unique(sites)):
                ms = sites == s
                per_site[str(s)] = {
                    "n": int(ms.sum()),
                    "fpr_pct": round(100.0 * float(np.mean(pred[ms])), 2),
                    "age_prob_rho": round(float(stats.spearmanr(ages[ms], p[ms]).statistic), 4),
                }
            out_r[m] = {
                "overall_fpr_pct": round(100.0 * float(np.mean(pred)), 2),
                "young_lt40_fpr_pct": round(100.0 * float(np.mean(pred[young])), 2),
                "old_ge65_fpr_pct": round(100.0 * float(np.mean(pred[old])), 2),
                "age_prob_rho": round(float(stats.spearmanr(ages, p).statistic), 4),
                "per_site": per_site,
            }
        return out_r

    # 1. Raw transfer
    raw_probs = _fit_predict(mr[cols].to_numpy(dtype=np.float64), ixi[cols].to_numpy(dtype=np.float64))

    # 2. Mode B W-BLR (n_cal = 10 random calibration scans per IXI site, unconditioned)
    rng = np.random.default_rng(seed)
    cal_mask = np.zeros(len(ixi), dtype=bool)
    for s in sorted(np.unique(sites)):
        idxs = np.where(sites == s)[0]
        chosen = rng.choice(idxs, size=min(10, idxs.size), replace=False)
        cal_mask[chosen] = True
    mr_z_df, ixi_z_df = transfer_normative_zscores(
        source_df=mr,
        target_df=ixi,
        feature_cols=cols,
        site_col="site",
        source_fit_mask=mr_clean_mask,
        target_cal_mask=cal_mask,
    )
    x_mr_z = mr_z_df[cols].to_numpy(dtype=np.float64)
    x_ixi_z = ixi_z_df[cols].to_numpy(dtype=np.float64)
    wblr_probs = _fit_predict(x_mr_z, x_ixi_z)

    # 3. Age-Conditioned Mode B W-BLR (remove healthy aging slope in IXI Z-scores per site)
    x_ixi_z_age = x_ixi_z.copy()
    age_centered = ages - float(np.median(ages))
    for s in sorted(np.unique(sites)):
        ms = sites == s
        a_s = age_centered[ms]
        denom = float(np.dot(a_s, a_s)) + 1e-8
        for j in range(x_ixi_z_age.shape[1]):
            y_s = x_ixi_z_age[ms, j]
            slope = float(np.dot(a_s, y_s - float(np.mean(y_s))) / denom)
            x_ixi_z_age[ms, j] = y_s - slope * a_s
    wblr_age_probs = _fit_predict(x_mr_z, x_ixi_z_age)

    return {
        "n_mrart_train": int(len(mr)),
        "n_ixi_eval": int(len(ixi)),
        "n_cal_per_site": 10,
        "raw": _summarize_regime(raw_probs),
        "mode_b_wblr": _summarize_regime(wblr_probs),
        "mode_b_wblr_age_conditioned": _summarize_regime(wblr_age_probs),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4A IXI Lifespan & Covariate Benchmark")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--run-hbr", action="store_true", help="Also run SHASH HBR on 19 IXI IQMs")
    parser.add_argument("--s3-only", action="store_true", help="Append S3 MR-ART->IXI transfer only")
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    feat_tsv = OUT_DIR / "ixi_features.tsv"

    manifest = pd.read_csv(MANIFEST_PATH, sep="\t")
    if feat_tsv.exists():
        df_all = pd.read_csv(feat_tsv, sep="\t")
        # Refresh demographic metadata (age, sex, site) from manifest if updated
        meta_cols = ["scan_id", "age", "sex", "site", "vendor", "field_strength"]
        meta_cols = [c for c in meta_cols if c in manifest.columns]
        drop_old = [c for c in meta_cols if c != "scan_id" and c in df_all.columns]
        df_all = df_all.drop(columns=drop_old).merge(manifest[meta_cols], on="scan_id", how="left")
        print(f"[IXI] Loaded cached features: {len(df_all)} rows <- {feat_tsv}", flush=True)
    else:
        print(
            f"[IXI] Extracting blind IQMs + volumetrics for {len(manifest)} scans "
            f"({args.workers} workers)...",
            flush=True,
        )
        rows = Parallel(n_jobs=args.workers, prefer="processes")(
            delayed(_worker_extract_ixi)(r) for r in manifest.to_dict(orient="records")
        )
        df_all = pd.DataFrame([r for r in rows if r is not None])
        df_all.to_csv(feat_tsv, sep="\t", index=False)
        print(f"[IXI] Saved {len(df_all)} rows -> {feat_tsv}", flush=True)

    # Filter to scans with valid age & known sex for covariate analysis
    df = df_all.dropna(subset=["age"] + VOL_COLS + CORE_IQM_COLS).copy()
    df = df[df["sex"].isin(["M", "F"])].reset_index(drop=True)
    df["sex_num"] = (df["sex"] == "M").astype(np.float64)
    print(
        f"[IXI] Analysis cohort: n={len(df)} (age {df['age'].min():.1f}-{df['age'].max():.1f} yr, "
        f"sites={df['site'].value_counts().to_dict()})",
        flush=True,
    )

    if args.s3_only and REF_JSON.exists():
        rep = json.loads(REF_JSON.read_text())
        rep["mrart_to_ixi_unseen_scanner_qc"] = _run_mrart_to_ixi_qc_transfer(df)
        REF_JSON.write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep["mrart_to_ixi_unseen_scanner_qc"], indent=2), flush=True)
        return

    # Part A: Raw lifespan & site baseline
    per_site_aging: dict[str, Any] = {}
    for site, sub in df.groupby("site"):
        per_site_aging[str(site)] = {
            "n": int(len(sub)),
            "age_mean": round(float(sub["age"].mean()), 2),
            "age_bpf_r": round(float(stats.pearsonr(sub["age"], sub["vol_bpf"]).statistic), 4),
            "age_bpf_slope_per_decade": round(
                float(np.polyfit(sub["age"] / 10.0, sub["vol_bpf"], 1)[0]), 5
            ),
            "age_gm_frac_r": round(
                float(stats.pearsonr(sub["age"], sub["vol_gm_frac"]).statistic), 4
            ),
            "age_vent_frac_r": round(
                float(stats.pearsonr(sub["age"], sub["vol_ventricle_frac"]).statistic), 4
            ),
            "sex_icv_cohens_d": round(
                _cohens_d(
                    sub.loc[sub["sex"] == "M", "vol_icv_ml"].to_numpy(),
                    sub.loc[sub["sex"] == "F", "vol_icv_ml"].to_numpy(),
                ),
                4,
            ),
        }

    # Part B1: Volumetric harmonization (with vs. without Age+Sex covariates)
    x_vol_raw = df[VOL_COLS].to_numpy(dtype=np.float64)
    df_vol_cb_nocov = harmonize_combat(df, VOL_COLS, site_col="site")
    df_vol_cb_cov = harmonize_combat(
        df, VOL_COLS, site_col="site", covar_cols=["age", "sex_num"]
    )
    df_vol_cv_nocov = harmonize_covbat(df, VOL_COLS, site_col="site")
    df_vol_cv_cov = harmonize_covbat(
        df, VOL_COLS, site_col="site", covar_cols=["age", "sex_num"]
    )
    df_vol_wblr_cov = harmonize_pcntoolkit(
        df, VOL_COLS, site_col="site", covar_cols=["age", "sex_num"]
    )
    df_vol_wc_cov = harmonize_wblr_covbat(
        df, VOL_COLS, site_col="site", covar_cols=["age", "sex_num"]
    )

    vol_mats = {
        "raw": x_vol_raw,
        "combat_no_cov": df_vol_cb_nocov[VOL_COLS].to_numpy(dtype=np.float64),
        "combat_age_sex": df_vol_cb_cov[VOL_COLS].to_numpy(dtype=np.float64),
        "covbat_no_cov": df_vol_cv_nocov[VOL_COLS].to_numpy(dtype=np.float64),
        "covbat_age_sex": df_vol_cv_cov[VOL_COLS].to_numpy(dtype=np.float64),
        "wblr_age_sex": df_vol_wblr_cov[VOL_COLS].to_numpy(dtype=np.float64),
        "wblr_covbat_age_sex": df_vol_wc_cov[VOL_COLS].to_numpy(dtype=np.float64),
    }
    vol_pooled_audit = {
        name: _audit_vol_matrix(df, mat, VOL_COLS) for name, mat in vol_mats.items()
    }
    vol_oos_cv = _run_strict_oos_cv(df, VOL_COLS, include_covs=True, seed=42)

    # Part B2: Structural IQM harmonization (19 core MRIQC-aligned IQMs)
    sites_arr = df["site"].to_numpy()
    ages_arr = df["age"].to_numpy(dtype=np.float64)
    iqm_mats = {
        "raw": df[CORE_IQM_COLS].to_numpy(dtype=np.float64),
        "combat_age_sex": harmonize_combat(
            df, CORE_IQM_COLS, site_col="site", covar_cols=["age", "sex_num"]
        )[CORE_IQM_COLS].to_numpy(dtype=np.float64),
        "covbat_age_sex": harmonize_covbat(
            df, CORE_IQM_COLS, site_col="site", covar_cols=["age", "sex_num"]
        )[CORE_IQM_COLS].to_numpy(dtype=np.float64),
        "wblr_age_sex": harmonize_pcntoolkit(
            df, CORE_IQM_COLS, site_col="site", covar_cols=["age", "sex_num"]
        )[CORE_IQM_COLS].to_numpy(dtype=np.float64),
        "wblr_covbat_age_sex": harmonize_wblr_covbat(
            df, CORE_IQM_COLS, site_col="site", covar_cols=["age", "sex_num"]
        )[CORE_IQM_COLS].to_numpy(dtype=np.float64),
    }
    if args.run_hbr:
        print("[IXI] Running SHASH HBR on 19 IXI structural IQMs...", flush=True)
        hbr_df = harmonize_pcntoolkit_hbr(
            df,
            CORE_IQM_COLS,
            site_col="site",
            covar_cols=["age", "sex_num"],
            draws=400,
            tune=400,
            chains=2,
            n_jobs=min(4, args.workers),
        )
        iqm_mats["shash_hbr_age_sex"] = hbr_df[CORE_IQM_COLS].to_numpy(dtype=np.float64)

    iqm_pooled_audit = {
        name: _audit_iqm_matrix(mat, sites_arr, ages_arr) for name, mat in iqm_mats.items()
    }
    iqm_oos_cv = _run_strict_oos_cv(df, CORE_IQM_COLS, include_covs=True, seed=42)

    # Part C: New blind structural IQMs age/site diagnostic profile
    new_iqm_profile: dict[str, Any] = {}
    for col in NEW_IQM_COLS:
        if col in df.columns:
            vals = df[col].to_numpy(dtype=np.float64)
            new_iqm_profile[col] = {
                "mean": round(float(np.mean(vals)), 5),
                "std": round(float(np.std(vals)), 5),
                "site_eta2": round(_site_eta2(vals, sites_arr), 4),
                "age_rho": round(float(stats.spearmanr(ages_arr, vals).statistic), 4),
            }

    fig_path = OUT_DIR / "fig1_ixi_lifespan_and_harmonization.png"
    _plot_ixi_figure(df, vol_mats, fig_path)

    report = {
        "cohort": "IXI_Lifespan_T1w",
        "n_extracted": int(len(df_all)),
        "n_analyzed_with_age_sex": int(len(df)),
        "age_range": [round(float(df["age"].min()), 2), round(float(df["age"].max()), 2)],
        "sites": {str(k): int(v) for k, v in df["site"].value_counts().items()},
        "per_site_raw_lifespan_aging": per_site_aging,
        "volumetrics_harmonization_pooled": vol_pooled_audit,
        "volumetrics_strict_oos_cv": vol_oos_cv,
        "iqm19_harmonization_pooled": iqm_pooled_audit,
        "iqm19_strict_oos_cv": iqm_oos_cv,
        "new_structural_iqms_profile": new_iqm_profile,
        "mrart_to_ixi_unseen_scanner_qc": _run_mrart_to_ixi_qc_transfer(df),
        "figure": str(fig_path),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2))
    print(f"[IXI] Complete in {report['elapsed_sec']}s -> {REF_JSON}", flush=True)
    print(json.dumps(vol_pooled_audit, indent=2), flush=True)


if __name__ == "__main__":
    main()
