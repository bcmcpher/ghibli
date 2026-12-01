"""Stage 2D Quick Win: ON-Harmony External QA Cross-Check (DWI eddy_qc & T2w MRIQC) + Seeded rs-FC Benchmark.

1. **Part A — External Reference QA Cross-Check (Zero New Preprocessing):**
   Cross-validates `ghibli`'s blind IQMs against official QA columns shipped in ON-Harmony
   `all_idps.csv` across all 8 scanners (Siemens, GE, Philips):
   - **DWI (`n = 165`):** `ghibli` raw DWI IQMs (`raw_b0_snr`, `snr_shell_high`, `raw_neighbor_corr`,
     `raw_num_bad_slices`, `mean_fd`, `efc_b0`, `gsr_y_b0`) vs. official **FSL `eddy_qc` (`QUAD`)**
     (`dMRI_qc_cnr_avg_1/2/3`, `dMRI_qc_mot_rel`, `dMRI_qc_mot_abs`, `dMRI_qc_outliers_tot`,
     `dMRI_eddy_outlier`).
   - **`T2w` (`n = 165` primary scans):** `ghibli` structural IQMs vs. official **MRIQC `T2w_*`**
     (`fwhm_avg/x/y/z`, `snr_total/gm/wm/csf`, `snrd_total`, `cnr`, `efc`).
   - **`T1w` (`n = 165`) & `bold` (`n = 106`):** Cross-check vs. `T1w_*`, `fmri_*`, `rfMRI_head_motion`,
     and `rfMRI_TSNR`.

2. **Part B — Non-Gaussianity Audit (Real ON-Harmony IQMs vs. Biological Biomarkers):**
   Quantifies skewness, excess kurtosis, and Shapiro-Wilk normality rejection rates across
   `T1w`/`T2w`/`bold`/`dwi` IQMs vs. `FreeSurfer` cortical thickness, `DTI TBSS FA`, and
   `Resting-State fMRI FC` (`all_idps.csv`).

3. **Part C — Seeded Resting-State Functional Connectivity (rs-FC) Multi-Site Benchmark:**
   Uses deterministic in-memory `execute_recipe` simulation on real clean ON-Harmony `OXF1PRI`
   4D BOLD scans swept across all 6 curated scanners in `configs/sites_catalog.yaml` (clean +
   controlled `motion_4d` / `nyquist_n2_ghost` / `temporal_drift` / `rician_noise` mixtures):
   - Compares Gaussianity and ComBat/CovBat site-removal (`Site RF AUC`) on **simulated BOLD IQMs**
     vs. **16-ROI Fisher-z rs-FC edges** from the exact same volumes.
   - Quantifies downstream **rs-FC fidelity ($r$, MAE)** and **cross-site subject fingerprinting
     identifiability** under `Raw`, `Ungated ComBat/CovBat`, and `Blind QC-Gated ComBat/CovBat`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from ghibli.config import SiteProfileConfig
from ghibli.harmonization.audit import run_harmonization_audit
from ghibli.harmonization.combat import harmonize_combat, harmonize_covbat
from ghibli.io.bids import BIDSScan, discover_bids_scans, load_bids_scan
from ghibli.io.orientation import canonicalize_to_ras, compute_anatomical_priors
from ghibli.iqm.functional import _compute_epi_automask, _detect_dummy_trs, extract_functional_iqms
from ghibli.pipeline.engine import execute_recipe
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe, derive_seed
from ghibli.sites.generator import load_sites_catalog

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ON_HARMONY_DIR = REPO_ROOT.parent / "data" / "on_harmony"
DEFAULT_STAGE2A_DIR = REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance"
DEFAULT_SITES_CATALOG = REPO_ROOT / "configs" / "sites_catalog.yaml"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "04c_dwi_t2w_qa_and_rsfc"
DEFAULT_REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2d_dwi_t2w_qa_and_rsfc.json"


def _make_on_harmony_session_key(df: pd.DataFrame) -> pd.Series:
    subs = df["subject"].astype(str).str.strip().str.lstrip("_").str.zfill(5)
    sess = df["session"].astype(str).str.strip()
    return subs + "_" + sess


def _pair_spearman(df: pd.DataFrame, col_a: str, col_b: str, site_col: str = "site_id") -> dict[str, Any]:
    sub = df[[col_a, col_b, site_col]].copy()
    sub[col_a] = pd.to_numeric(sub[col_a], errors="coerce")
    sub[col_b] = pd.to_numeric(sub[col_b], errors="coerce")
    sub = sub.dropna()
    if len(sub) < 6:
        return {"n": int(len(sub)), "scan_rho": None, "site_median_rho": None}
    r_scan = float(stats.spearmanr(sub[col_a], sub[col_b]).statistic)
    sm = sub.groupby(site_col)[[col_a, col_b]].median()
    r_site = float(stats.spearmanr(sm[col_a], sm[col_b]).statistic) if len(sm) >= 4 else np.nan
    return {
        "n": int(len(sub)),
        "scan_rho": round(r_scan, 4) if np.isfinite(r_scan) else None,
        "site_median_rho": round(r_site, 4) if np.isfinite(r_site) else None,
        "ghibli_median": round(float(sub[col_a].median()), 4),
        "ref_median": round(float(sub[col_b].median()), 4),
    }


def run_part_a_external_qa_crosscheck(
    on_harmony_dir: Path,
    stage2a_dir: Path,
) -> dict[str, Any]:
    """Cross-validate ghibli DWI, T2w, T1w, and BOLD IQMs against ON-Harmony all_idps.csv QA."""
    idps = pd.read_csv(on_harmony_dir / "all_idps.csv")
    idps["join_key"] = idps["session"].astype(str).str.strip()
    out: dict[str, Any] = {}

    # 1. DWI vs FSL eddy_qc (QUAD)
    dwi_tsv = stage2a_dir / "on_harmony_dwi_iqms.tsv"
    if dwi_tsv.exists():
        gd = pd.read_csv(dwi_tsv, sep="\t")
        gd["join_key"] = _make_on_harmony_session_key(gd)
        jd = gd.merge(idps, on="join_key", how="inner", suffixes=("", "_idp"))
        dwi_pairs = [
            ("iqm_raw_b0_snr", "dMRI_qc_cnr_avg_1"),
            ("iqm_snr_shell_high", "dMRI_qc_cnr_avg_2"),
            ("iqm_snr_shell_high", "dMRI_qc_cnr_avg_3"),
            ("iqm_raw_neighbor_corr", "dMRI_qc_cnr_avg_2"),
            ("iqm_raw_neighbor_corr", "dMRI_qc_cnr_avg_3"),
            ("iqm_mean_fd", "dMRI_qc_mot_rel"),
            ("iqm_mean_fd", "dMRI_qc_mot_abs"),
            ("iqm_raw_num_bad_slices", "dMRI_qc_outliers_tot"),
            ("iqm_raw_num_bad_slices", "dMRI_eddy_outlier"),
            ("iqm_piesno_sigma", "dMRI_qc_cnr_avg_1"),
            ("iqm_efc_b0", "dMRI_qc_cnr_avg_1"),
        ]
        out["dwi_vs_eddy_qc"] = {
            "n_matched": int(len(jd)),
            "n_sites": int(jd["site_id"].nunique()),
            "pairs": {
                f"{a}__vs__{b}": _pair_spearman(jd, a, b)
                for a, b in dwi_pairs
                if a in jd.columns and b in jd.columns
            },
        }

    # 2. T2w vs MRIQC T2w_*
    t2_tsv = stage2a_dir / "on_harmony_T2w_iqms.tsv"
    if t2_tsv.exists():
        gt2 = pd.read_csv(t2_tsv, sep="\t")
        # Exclude alternate 1.5mm acquisition so join is clean 1:1 with primary UKB-matched T2w
        gt2 = gt2[~gt2["scan_id"].astype(str).str.contains("1p5isores", na=False)].copy()
        gt2["join_key"] = _make_on_harmony_session_key(gt2)
        gt2 = gt2.drop_duplicates(subset=["join_key"])
        jt2 = gt2.merge(idps, on="join_key", how="inner", suffixes=("", "_idp"))
        t2_pairs = [
            ("iqm_fwhm_avg", "T2w_fwhm_avg"),
            ("iqm_fwhm_x", "T2w_fwhm_x"),
            ("iqm_fwhm_y", "T2w_fwhm_y"),
            ("iqm_fwhm_z", "T2w_fwhm_z"),
            ("iqm_snr_total", "T2w_snr_total"),
            ("iqm_snr_gm", "T2w_snr_gm"),
            ("iqm_snr_wm", "T2w_snr_wm"),
            ("iqm_snr_csf", "T2w_snr_csf"),
            ("iqm_snrd_total", "T2w_snrd_total"),
            ("iqm_cnr", "T2w_cnr"),
            ("iqm_efc", "T2w_efc"),
        ]
        cohort_strat: dict[str, Any] = {}
        if "cohort" in jt2.columns:
            for coh, sub_coh in jt2.groupby("cohort"):
                cohort_strat[str(coh)] = {
                    "n_matched": int(len(sub_coh)),
                    "n_sites": int(sub_coh["site_id"].nunique()),
                    "dark_is_wm_count": int((sub_coh["T2w_snr_wm"] < sub_coh["T2w_snr_csf"]).sum()),
                    "dark_is_csf_count": int((sub_coh["T2w_snr_csf"] < sub_coh["T2w_snr_wm"]).sum()),
                    "pairs": {
                        f"{a}__vs__{b}": _pair_spearman(sub_coh, a, b)
                        for a, b in t2_pairs
                        if a in sub_coh.columns and b in sub_coh.columns
                    },
                }
        out["T2w_vs_mriqc"] = {
            "n_matched": int(len(jt2)),
            "n_sites": int(jt2["site_id"].nunique()),
            "pairs": {
                f"{a}__vs__{b}": _pair_spearman(jt2, a, b)
                for a, b in t2_pairs
                if a in jt2.columns and b in jt2.columns
            },
            "cohort_stratified": cohort_strat,
        }

    # 3. T1w vs MRIQC T1w_*
    t1_tsv = stage2a_dir / "on_harmony_T1w_iqms.tsv"
    if t1_tsv.exists():
        gt1 = pd.read_csv(t1_tsv, sep="\t")
        gt1["join_key"] = _make_on_harmony_session_key(gt1)
        jt1 = gt1.merge(idps, on="join_key", how="inner", suffixes=("", "_idp"))
        t1_pairs = [
            ("iqm_fwhm_avg", "T1w_fwhm_avg"),
            ("iqm_snr_total", "T1w_snr_total"),
            ("iqm_snr_wm", "T1w_snr_wm"),
            ("iqm_snrd_total", "T1w_snrd_total"),
            ("iqm_cnr", "T1w_cnr"),
            ("iqm_efc", "T1w_efc"),
        ]
        out["T1w_vs_mriqc"] = {
            "n_matched": int(len(jt1)),
            "n_sites": int(jt1["site_id"].nunique()),
            "pairs": {
                f"{a}__vs__{b}": _pair_spearman(jt1, a, b)
                for a, b in t1_pairs
                if a in jt1.columns and b in jt1.columns
            },
        }

    # 4. BOLD vs MRIQC/UKB fmri_* & rfMRI_*
    bold_tsv = stage2a_dir / "on_harmony_bold_iqms.tsv"
    if bold_tsv.exists():
        gb = pd.read_csv(bold_tsv, sep="\t")
        gb["join_key"] = _make_on_harmony_session_key(gb)
        gb = gb.drop_duplicates(subset=["join_key"])
        jb = gb.merge(idps, on="join_key", how="inner", suffixes=("", "_idp"))
        bold_pairs = [
            ("iqm_tsnr", "fmri_tsnr"),
            ("iqm_tsnr", "rfMRI_TSNR"),
            ("iqm_snr", "fmri_snr"),
            ("iqm_efc", "fmri_efc"),
            ("iqm_fd_mean", "rfMRI_head_motion"),
            ("iqm_fwhm_avg", "fmri_fwhm_avg"),
        ]
        out["bold_vs_mriqc_ukb"] = {
            "n_matched": int(len(jb)),
            "n_sites": int(jb["site_id"].nunique()),
            "pairs": {
                f"{a}__vs__{b}": _pair_spearman(jb, a, b)
                for a, b in bold_pairs
                if a in jb.columns and b in jb.columns
            },
        }
    return out


def _distribution_profile(X: np.ndarray) -> dict[str, float]:
    """Compute skewness, excess kurtosis, and Shapiro-Wilk non-normality fraction across features."""
    skews = np.abs(stats.skew(X, axis=0, nan_policy="omit"))
    kurts = np.abs(stats.kurtosis(X, axis=0, nan_policy="omit"))
    sw_reject = 0
    sw_total = 0
    for j in range(X.shape[1]):
        col = X[:, j]
        col = col[np.isfinite(col)]
        if len(col) >= 8 and float(np.std(col)) > 1e-8:
            _, p = stats.shapiro(col[: min(len(col), 5000)])
            sw_total += 1
            if p < 0.01:
                sw_reject += 1
    return {
        "mean_abs_skewness": round(float(np.nanmean(skews)), 3),
        "max_abs_skewness": round(float(np.nanmax(skews)), 3),
        "mean_abs_excess_kurtosis": round(float(np.nanmean(kurts)), 3),
        "shapiro_non_gaussian_pct": round(100.0 * sw_reject / max(1, sw_total), 1),
    }


def run_part_b_gaussianity_audit(
    on_harmony_dir: Path,
    stage2a_dir: Path,
) -> dict[str, Any]:
    """Quantify Gaussianity across all 4 real IQM modalities vs. classical biological biomarkers."""
    idps = pd.read_csv(on_harmony_dir / "all_idps.csv")
    out: dict[str, Any] = {}

    iqm_specs = [
        ("T1w_IQMs", stage2a_dir / "on_harmony_T1w_iqms.tsv"),
        ("T2w_IQMs", stage2a_dir / "on_harmony_T2w_iqms.tsv"),
        ("BOLD_IQMs", stage2a_dir / "on_harmony_bold_iqms.tsv"),
        ("DWI_IQMs", stage2a_dir / "on_harmony_dwi_iqms.tsv"),
    ]
    for label, path in iqm_specs:
        if not path.exists():
            continue
        df = pd.read_csv(path, sep="\t")
        cols = [
            c for c in df.columns
            if c.startswith("iqm_") and c not in ("iqm_dummy_trs",)
        ]
        # Exclude constant or >20% NaN columns
        clean_cols = [c for c in cols if df[c].notna().mean() > 0.8 and float(df[c].std()) > 1e-8]
        X = df[clean_cols].dropna().to_numpy(dtype=np.float64)
        out[label] = {"n_scans": int(len(X)), "n_features": int(len(clean_cols)), **_distribution_profile(X)}

    bio_specs = [
        ("FreeSurfer_Cortical_Thickness", sorted([c for c in idps.columns if "ThickAvg" in c])[:20]),
        ("FSL_FIRST_Subcortical_Volumes", sorted([c for c in idps.columns if c.startswith("T1_FIRST_")])[:15]),
        ("DTI_TBSS_FA", sorted([c for c in idps.columns if c.startswith("dMRI_TBSS_FA_")])[:20]),
        (
            "RestingState_fMRI_FC_d25",
            list(
                idps[[c for c in idps.columns if c.startswith("rfMRI_d25_fullcorr_")]]
                .var(numeric_only=True)
                .dropna()
                .sort_values(ascending=False)
                .index[:20]
            ),
        ),
    ]
    for label, cols in bio_specs:
        sub = idps[cols].apply(pd.to_numeric, errors="coerce").dropna()
        X = sub.to_numpy(dtype=np.float64)
        out[label] = {"n_scans": int(len(X)), "n_features": int(len(cols)), **_distribution_profile(X)}
    return out


def _build_16_roi_labels(brain_mask: np.ndarray) -> np.ndarray:
    """Create 16 deterministic anatomical octant/shell ROIs inside a subject's RAS+ brain mask."""
    coords = np.argwhere(brain_mask)
    bmin = coords.min(axis=0).astype(np.float64)
    bmax = coords.max(axis=0).astype(np.float64)
    span = np.maximum(bmax - bmin, 1.0)
    norm = (coords.astype(np.float64) - bmin) / span  # in [0, 1]^3

    # 2 (L/R) x 2 (P/A) x 2 (I/S) x 2 (inner/outer radial shell) = 16 ROIs
    lr = (norm[:, 0] >= 0.5).astype(int)
    pa = (norm[:, 1] >= 0.5).astype(int)
    is_ = (norm[:, 2] >= 0.5).astype(int)
    r2 = (norm[:, 0] - 0.5) ** 2 + (norm[:, 1] - 0.5) ** 2 + (norm[:, 2] - 0.5) ** 2
    shell = (r2 >= float(np.median(r2))).astype(int)
    roi_ids = (lr * 8 + pa * 4 + is_ * 2 + shell + 1).astype(np.int16)

    label_vol = np.zeros(brain_mask.shape, dtype=np.int16)
    label_vol[coords[:, 0], coords[:, 1], coords[:, 2]] = roi_ids
    return label_vol


def _extract_rsfc_vector(data_4d: np.ndarray, roi_labels: np.ndarray) -> np.ndarray:
    """Extract 120-edge (16x16 upper triangle) Fisher-z resting-state FC vector after linear detrending."""
    brain = roi_labels > 0
    ts_all = data_4d[brain].astype(np.float64)
    n_dum = _detect_dummy_trs(np.mean(ts_all, axis=0))
    arr = data_4d[..., n_dum:] if 0 < n_dum < data_4d.shape[3] - 10 else data_4d
    n_t = arr.shape[3]

    # Linear detrending basis (intercept + linear slope)
    t_grid = np.linspace(-1.0, 1.0, n_t, dtype=np.float64)
    X_det = np.column_stack([np.ones(n_t, dtype=np.float64), t_grid])
    pinv_det = np.linalg.pinv(X_det)

    roi_ts = np.zeros((16, n_t), dtype=np.float64)
    for r_id in range(1, 17):
        m = roi_labels == r_id
        if int(m.sum()) < 4:
            continue
        sig = np.mean(arr[m].astype(np.float64), axis=0)
        beta = pinv_det @ sig
        resid = sig - X_det @ beta
        sd = float(np.std(resid))
        roi_ts[r_id - 1] = (resid - np.mean(resid)) / sd if sd > 1e-8 else 0.0

    corr = (roi_ts @ roi_ts.T) / max(1, n_t)
    corr = np.clip(corr, -0.995, 0.995)
    iu = np.triu_indices(16, k=1)
    return np.arctanh(corr[iu]).astype(np.float64)


def _simulate_one_rsfc_case(
    scan: BIDSScan,
    site: SiteProfileConfig,
    condition: str,
    artifacts: list[PlannedArtifact],
    seed: int,
    site_seed: int,
    roi_labels: np.ndarray,
) -> dict[str, Any]:
    recipe = ScanRecipe(
        recipe_id=f"{scan.subject}_{site.site_id}_{condition}",
        scan=scan,
        site=site,
        artifacts=artifacts,
        seed=seed,
        site_seed=site_seed,
        coupled_trajectory=True,
    )
    executed = execute_recipe(recipe, noise_calibration="excess_variance", device="cpu")
    iqms = extract_functional_iqms(executed.ctx.data, zooms=executed.ctx.zooms)
    fc_vec = _extract_rsfc_vector(executed.ctx.data, roi_labels)

    row: dict[str, Any] = {
        "scan_id": recipe.recipe_id,
        "subject": scan.subject,
        "site_id": site.site_id,
        "condition": condition,
        "is_corrupted": int(condition != "clean"),
        "severity_tier": 0 if condition == "clean" else (1 if condition == "mild_mix" else 2),
        "modality": "bold",
    }
    for k, v in iqms.items():
        row[f"iqm_{k}"] = float(v)
    for i, val in enumerate(fc_vec):
        row[f"fc_{i:03d}"] = float(val)
    return row


def _eval_rsfc_fidelity(
    df: pd.DataFrame,
    fc_cols: list[str],
    gt_by_sub: dict[str, np.ndarray],
) -> dict[str, float]:
    """Compute edge Pearson r, Fisher-z MAE, and Top-1 cross-site subject fingerprinting accuracy."""
    subs = sorted(gt_by_sub.keys())
    gt_mat = np.vstack([gt_by_sub[s] for s in subs])  # (S, E)
    gt_centered = gt_mat - gt_mat.mean(axis=1, keepdims=True)
    gt_norm = np.linalg.norm(gt_centered, axis=1, keepdims=True) + 1e-12
    gt_unit = gt_centered / gt_norm

    X = df[fc_cols].to_numpy(dtype=np.float64)
    corrs: list[float] = []
    maes: list[float] = []
    id_hits = 0
    for idx, sub_id in enumerate(df["subject"].astype(str).tolist()):
        v = X[idx]
        gt = gt_by_sub[sub_id]
        r = float(np.corrcoef(v, gt)[0, 1]) if np.std(v) > 1e-8 else 0.0
        corrs.append(r if np.isfinite(r) else 0.0)
        maes.append(float(np.mean(np.abs(v - gt))))
        vc = v - np.mean(v)
        vn = vc / (np.linalg.norm(vc) + 1e-12)
        sims = gt_unit @ vn
        pred_sub = subs[int(np.argmax(sims))]
        if pred_sub == sub_id:
            id_hits += 1

    return {
        "n_scans": int(len(df)),
        "mean_fc_r": round(float(np.mean(corrs)), 4),
        "median_fc_r": round(float(np.median(corrs)), 4),
        "mean_fc_mae_z": round(float(np.mean(maes)), 4),
        "subject_identifiability_acc": round(float(id_hits / max(1, len(df))), 4),
    }


def run_part_c_seeded_rsfc_benchmark(
    on_harmony_dir: Path,
    sites_catalog: Path,
    out_dir: Path,
    n_subjects: int = 6,
    workers: int = 6,
) -> dict[str, Any]:
    """Run seeded resting-state FC multi-site Gaussianity & QC-gated harmonization benchmark."""
    cache_tsv = out_dir / "seeded_rsfc_sim.tsv"
    gt_json = out_dir / "seeded_rsfc_gt.json"

    all_bold = discover_bids_scans(on_harmony_dir, modalities=["bold"])
    oxf_bold = [
        s for s in all_bold
        if s.session and s.session.startswith("OXF1PRI") and s.nifti_path.exists() and s.nifti_path.stat().st_size > 1024
    ]
    # One clean reference BOLD scan per unique subject
    seen: set[str] = set()
    ref_scans: list[BIDSScan] = []
    for s in sorted(oxf_bold, key=lambda x: (x.subject, x.session or "")):
        if s.subject not in seen:
            seen.add(s.subject)
            ref_scans.append(s)
        if len(ref_scans) >= n_subjects:
            break

    sites = load_sites_catalog(sites_catalog)

    if cache_tsv.exists() and gt_json.exists():
        print(f"[Part C] Reusing cached seeded rs-FC simulation: {cache_tsv}", flush=True)
        sim_df = pd.read_csv(cache_tsv, sep="\t", dtype={"subject": str})
        raw_gt = json.loads(gt_json.read_text(encoding="utf-8"))
        gt_by_sub = {str(k): np.asarray(v, dtype=np.float64) for k, v in raw_gt.items()}
    else:
        print(
            f"[Part C] Simulating {len(ref_scans)} real OXF1PRI BOLD subjects x {len(sites)} sites "
            f"x 3 conditions (clean, mild_mix, severe_mix) = {len(ref_scans) * len(sites) * 3} runs...",
            flush=True,
        )
        gt_by_sub = {}
        roi_by_sub: dict[str, np.ndarray] = {}
        for scan in ref_scans:
            loaded = load_bids_scan(scan)
            arr, _, _ = canonicalize_to_ras(loaded.img)
            mean_vol = np.mean(arr, axis=3)
            priors = compute_anatomical_priors(mean_vol)
            brain = _compute_epi_automask(mean_vol, priors.brain_mask)
            roi_labels = _build_16_roi_labels(brain)
            roi_by_sub[scan.subject] = roi_labels
            gt_by_sub[scan.subject] = _extract_rsfc_vector(arr, roi_labels)

        gt_json.write_text(
            json.dumps({k: [round(float(x), 6) for x in v] for k, v in gt_by_sub.items()}),
            encoding="utf-8",
        )

        conditions: list[tuple[str, list[PlannedArtifact]]] = [
            ("clean", []),
            (
                "mild_mix",
                [
                    PlannedArtifact("motion_4d", 0.30),
                    PlannedArtifact("nyquist_n2_ghost", 0.25),
                    PlannedArtifact("temporal_drift", 0.30),
                ],
            ),
            (
                "severe_mix",
                [
                    PlannedArtifact("motion_4d", 0.80),
                    PlannedArtifact("nyquist_n2_ghost", 0.70),
                    PlannedArtifact("temporal_drift", 0.75),
                    PlannedArtifact("rician_noise", 0.55),
                ],
            ),
        ]

        tasks = []
        for scan in ref_scans:
            for site in sites:
                s_seed = derive_seed(2026, f"rsfc_site:{scan.subject}:{site.site_id}")
                for cond_name, arts in conditions:
                    r_seed = derive_seed(2026, f"rsfc_run:{scan.subject}:{site.site_id}:{cond_name}")
                    tasks.append((scan, site, cond_name, arts, r_seed, s_seed, roi_by_sub[scan.subject]))

        t0 = time.perf_counter()
        rows = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_simulate_one_rsfc_case)(*t) for t in tasks
        )
        print(f"  [Part C] Completed {len(rows)} seeded 4D BOLD runs in {time.perf_counter() - t0:.1f}s", flush=True)
        sim_df = pd.DataFrame(rows)
        sim_df.to_csv(cache_tsv, sep="\t", index=False)

    iqm_cols = [
        c for c in [
            "iqm_snr", "iqm_efc", "iqm_fber", "iqm_fwhm_avg", "iqm_fwhm_avg_vox",
            "iqm_gsr_x", "iqm_gsr_y", "iqm_tsnr", "iqm_dvars_nstd", "iqm_dvars_std",
            "iqm_fd_mean", "iqm_aqi", "iqm_aor", "iqm_global_signal_cv",
            "iqm_temporal_drift_slope",
        ] if c in sim_df.columns
    ]
    fc_cols = sorted([c for c in sim_df.columns if c.startswith("fc_")])

    # 1. Controlled Gaussianity & Harmonization Audit on Clean Multi-Site (n=36)
    clean_df = sim_df[sim_df["condition"] == "clean"].reset_index(drop=True)
    # Pick top-20 variance rs-FC edges for matched-dimensionality harmonization audit vs. 15 BOLD IQMs
    fc_top20 = list(clean_df[fc_cols].var().sort_values(ascending=False).index[:20])

    iqm_clean_audit = run_harmonization_audit(
        clean_df[["scan_id", "subject", "modality", "site_id", *iqm_cols]],
        out_dir=out_dir / "audit_sim_clean_bold_iqms",
        modality="bold",
    ).report
    fc_audit_df = clean_df[["scan_id", "subject", "modality", "site_id", *fc_top20]].rename(
        columns={c: f"iqm_{c}" for c in fc_top20}
    )
    fc_clean_audit = run_harmonization_audit(
        fc_audit_df,
        out_dir=out_dir / "audit_sim_clean_rsfc_top20",
        modality="bold",
    ).report

    # 2. Downstream rs-FC Fidelity & Fingerprinting on Clean Multi-Site (Raw vs ComBat vs CovBat)
    clean_combat = harmonize_combat(clean_df, feature_cols=fc_cols, site_col="site_id")
    clean_covbat = harmonize_covbat(clean_df, feature_cols=fc_cols, site_col="site_id")

    # 3. QC-Gated vs. Un-Gated Harmonization on Full Corrupted Multi-Site Cohort (n=108)
    # Blind BOLD QC composite score (strictly unsupervised within-site robust z on motion/ghost/noise IQMs)
    qc_markers = ["iqm_fd_mean", "iqm_dvars_nstd", "iqm_aqi", "iqm_gsr_y", "iqm_global_signal_cv", "iqm_tsnr"]
    qc_sign = {"iqm_fd_mean": 1.0, "iqm_dvars_nstd": 1.0, "iqm_aqi": 1.0, "iqm_gsr_y": 1.0, "iqm_global_signal_cv": 1.0, "iqm_tsnr": -1.0}
    z_bad = np.zeros(len(sim_df), dtype=np.float64)
    for col in qc_markers:
        v = sim_df[col].to_numpy(dtype=np.float64)
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med))) + 1e-6
        z_bad += np.maximum(0.0, qc_sign[col] * (v - med) / (1.4826 * mad))
    sim_df["blind_qc_risk"] = z_bad / len(qc_markers)
    # QC gate keeps the cleanest 2/3 of scans (rejects severe failures strictly from blind IQMs)
    gate_thresh = float(np.quantile(sim_df["blind_qc_risk"], 2.0 / 3.0))
    sim_df["qc_pass"] = sim_df["blind_qc_risk"] <= gate_thresh
    severe_recall = float(np.mean(~sim_df.loc[sim_df["condition"] == "severe_mix", "qc_pass"]))
    clean_pass_rate = float(np.mean(sim_df.loc[sim_df["condition"] == "clean", "qc_pass"]))

    # Ungated ComBat/CovBat on all 108 scans -> evaluate on all scans AND on passing subset
    ungated_combat = harmonize_combat(sim_df, feature_cols=fc_cols, site_col="site_id")
    ungated_covbat = harmonize_covbat(sim_df, feature_cols=fc_cols, site_col="site_id")

    # Blind QC-Gated ComBat/CovBat (exclude blind QC-failed scans BEFORE harmonizing!)
    gated_raw = sim_df[sim_df["qc_pass"]].reset_index(drop=True)
    gated_combat = harmonize_combat(gated_raw, feature_cols=fc_cols, site_col="site_id")
    gated_covbat = harmonize_covbat(gated_raw, feature_cols=fc_cols, site_col="site_id")

    return {
        "n_subjects": int(len(ref_scans)),
        "n_sites": int(len(sites)),
        "n_total_runs": int(len(sim_df)),
        "n_fc_edges": int(len(fc_cols)),
        "clean_multisite_gaussianity_and_harmonization": {
            "bold_iqms": {
                **_distribution_profile(clean_df[iqm_cols].to_numpy(dtype=np.float64)),
                "raw": iqm_clean_audit["raw"],
                "combat": iqm_clean_audit["combat"],
                "covbat": iqm_clean_audit["covbat"],
            },
            "seeded_rsfc_top20": {
                **_distribution_profile(clean_df[fc_top20].to_numpy(dtype=np.float64)),
                "raw": fc_clean_audit["raw"],
                "combat": fc_clean_audit["combat"],
                "covbat": fc_clean_audit["covbat"],
            },
            "seeded_rsfc_all120_dist": _distribution_profile(clean_df[fc_cols].to_numpy(dtype=np.float64)),
        },
        "clean_multisite_rsfc_fidelity": {
            "raw": _eval_rsfc_fidelity(clean_df, fc_cols, gt_by_sub),
            "combat": _eval_rsfc_fidelity(clean_combat, fc_cols, gt_by_sub),
            "covbat": _eval_rsfc_fidelity(clean_covbat, fc_cols, gt_by_sub),
        },
        "corrupted_cohort_qc_gating": {
            "blind_qc_severe_rejection_recall": round(severe_recall, 4),
            "blind_qc_clean_retention_rate": round(clean_pass_rate, 4),
            "all_scans_raw": _eval_rsfc_fidelity(sim_df, fc_cols, gt_by_sub),
            "all_scans_ungated_combat": _eval_rsfc_fidelity(ungated_combat, fc_cols, gt_by_sub),
            "all_scans_ungated_covbat": _eval_rsfc_fidelity(ungated_covbat, fc_cols, gt_by_sub),
            "passing_subset_raw": _eval_rsfc_fidelity(gated_raw, fc_cols, gt_by_sub),
            "passing_subset_after_ungated_combat": _eval_rsfc_fidelity(
                ungated_combat[sim_df["qc_pass"].to_numpy()].reset_index(drop=True), fc_cols, gt_by_sub
            ),
            "passing_subset_qc_gated_combat": _eval_rsfc_fidelity(gated_combat, fc_cols, gt_by_sub),
            "passing_subset_qc_gated_covbat": _eval_rsfc_fidelity(gated_covbat, fc_cols, gt_by_sub),
            "by_condition_raw": {
                cond: _eval_rsfc_fidelity(sim_df[sim_df["condition"] == cond].reset_index(drop=True), fc_cols, gt_by_sub)
                for cond in ("clean", "mild_mix", "severe_mix")
            },
        },
    }


def _plot_figures(summary: dict[str, Any], fig_dir: Path) -> dict[str, str]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, str] = {}

    # Figure 1: ON-Harmony External QA Cross-Check (DWI eddy_qc & T2w MRIQC)
    qa = summary["part_a_external_qa"]
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.8))

    # Panel A: T2w vs MRIQC (Pooled + Cohort A / Cohort B MRIQC polarity split)
    t2_sec = qa.get("T2w_vs_mriqc", {})
    t2p = t2_sec.get("pairs", {})
    t2_coh = t2_sec.get("cohort_stratified", {})
    if t2p:
        labels = [k.split("__vs__")[0].removeprefix("iqm_") for k in t2p]
        s_rhos = [t2p[k]["scan_rho"] or 0.0 for k in t2p]
        y = np.arange(len(labels))
        if "A" in t2_coh and "B" in t2_coh:
            a_rhos = [t2_coh["A"]["pairs"].get(k, {}).get("scan_rho") or 0.0 for k in t2p]
            b_rhos = [t2_coh["B"]["pairs"].get(k, {}).get("scan_rho") or 0.0 for k in t2p]
            axes[0].barh(y - 0.25, s_rhos, 0.24, label="Pooled ρ (n=165)", color="#1f77b4")
            axes[0].barh(y, a_rhos, 0.24, label="Cohort A ρ (n=80, dark=WM)", color="#2ca02c")
            axes[0].barh(y + 0.25, b_rhos, 0.24, label="Cohort B ρ (n=85, dark=CSF)", color="#9467bd")
        else:
            m_rhos = [t2p[k]["site_median_rho"] or 0.0 for k in t2p]
            axes[0].barh(y - 0.18, s_rhos, 0.36, label="Scan-Level ρ (n=165)", color="#1f77b4")
            axes[0].barh(y + 0.18, m_rhos, 0.36, label="Site-Median ρ (8 Scanners)", color="#2ca02c")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=8.5)
        axes[0].set_xlim(-0.30, 1.05)
        axes[0].axvline(0.0, color="black", lw=0.8)
        axes[0].axvline(0.75, color="gray", ls="--", lw=0.9)
        axes[0].set_xlabel("Spearman ρ vs. Official MRIQC T2w")
        axes[0].set_title("A. ON-Harmony T2w (EVAC+) vs. Official MRIQC (n=165)", fontweight="bold")
        axes[0].legend(fontsize=7.5, loc="lower right")
        axes[0].grid(axis="x", alpha=0.25)

    # Panel B: DWI vs FSL eddy_qc (QUAD)
    dp = qa.get("dwi_vs_eddy_qc", {}).get("pairs", {})
    if dp:
        labels = [k.replace("iqm_", "").replace("__vs__", "\nvs ") for k in dp]
        s_rhos = [dp[k]["scan_rho"] or 0.0 for k in dp]
        m_rhos = [dp[k]["site_median_rho"] or 0.0 for k in dp]
        y = np.arange(len(labels))
        axes[1].barh(y - 0.18, s_rhos, 0.36, label="Scan-Level ρ (n=165)", color="#ff7f0e")
        axes[1].barh(y + 0.18, m_rhos, 0.36, label="Site-Median ρ (8 Scanners)", color="#9467bd")
        axes[1].set_yticks(y)
        axes[1].set_yticklabels(labels, fontsize=7.5)
        axes[1].set_xlim(-1.05, 1.05)
        axes[1].axvline(0.0, color="black", lw=0.8)
        axes[1].set_xlabel("Spearman ρ vs. Official FSL eddy_qc (QUAD)")
        axes[1].set_title("B. ON-Harmony DWI vs. Official FSL eddy_qc (n=165)", fontweight="bold")
        axes[1].legend(fontsize=8, loc="lower right")
        axes[1].grid(axis="x", alpha=0.25)

    fig.suptitle("Stage 2D Part A: External QA Cross-Check on ON-Harmony (Zero New Preprocessing)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    p1 = fig_dir / "fig1_onharmony_dwi_t2w_qa_alignment.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    paths["fig1"] = str(p1)

    # Figure 2: Non-Gaussianity (Real IQMs vs Biological Biomarkers) + Seeded rs-FC QC-Gated Harmonization
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.9))
    g_res = summary["part_b_gaussianity_audit"]
    g_keys = list(g_res.keys())
    g_lbls = [k.replace("_", "\n") for k in g_keys]
    colors = ["#d62728" if "IQMs" in k else "#1f77b4" for k in g_keys]
    xg = np.arange(len(g_keys))
    axes[0].bar(xg, [g_res[k]["mean_abs_skewness"] for k in g_keys], color=colors, alpha=0.88)
    axes[0].set_xticks(xg)
    axes[0].set_xticklabels(g_lbls, fontsize=7)
    axes[0].set_ylabel("Mean |Skewness|")
    axes[0].set_title("A. Non-Gaussianity: IQMs (Red) vs. Biomarkers (Blue)", fontweight="bold")
    axes[0].grid(axis="y", alpha=0.25)

    # Panel B: Shapiro-Wilk % Non-Gaussian features
    axes[1].bar(xg, [g_res[k]["shapiro_non_gaussian_pct"] for k in g_keys], color=colors, alpha=0.88)
    axes[1].set_xticks(xg)
    axes[1].set_xticklabels(g_lbls, fontsize=7)
    axes[1].set_ylim(0, 108)
    axes[1].set_ylabel("% Features Rejecting Gaussianity (Shapiro p<0.01)")
    axes[1].set_title("B. Departure from ComBat Gaussian Assumption", fontweight="bold")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Seeded rs-FC Downstream Fidelity & Identifiability (Part C)
    qc_c = summary["part_c_seeded_rsfc"]["corrupted_cohort_qc_gating"]
    c_stages = [
        ("all_scans_raw", "All Scans\nRaw"),
        ("all_scans_ungated_combat", "All Scans\nUngated\nComBat"),
        ("passing_subset_raw", "QC-Pass\nRaw"),
        ("passing_subset_qc_gated_combat", "QC-Gated\nComBat"),
        ("passing_subset_qc_gated_covbat", "QC-Gated\nCovBat"),
    ]
    xc = np.arange(len(c_stages))
    w = 0.34
    axes[2].bar(xc - w / 2, [qc_c[k]["mean_fc_r"] for k, _ in c_stages], w, label="FC Corr r vs GT (↑)", color="#1f77b4")
    axes[2].bar(xc + w / 2, [qc_c[k]["subject_identifiability_acc"] for k, _ in c_stages], w, label="Subject Fingerprint Acc (↑)", color="#2ca02c")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels([lbl for _, lbl in c_stages], fontsize=7.5)
    axes[2].set_ylim(0, 1.08)
    axes[2].set_ylabel("Fidelity / Identifiability")
    axes[2].set_title("C. Seeded rs-FC: QC-Gated vs. Ungated Harmonization", fontweight="bold")
    axes[2].legend(fontsize=7.5, loc="lower right")
    axes[2].grid(axis="y", alpha=0.25)

    fig.suptitle("Stage 2D Parts B & C: IQM Non-Gaussianity vs. Biological Biomarkers & Seeded rs-FC Preservation", fontsize=10.8, fontweight="bold")
    fig.tight_layout()
    p2 = fig_dir / "fig2_gaussianity_and_seeded_rsfc.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    paths["fig2"] = str(p2)
    return paths


def _write_report_md(summary: dict[str, Any], out_path: Path) -> None:
    lines = [
        "# Stage 2D Quick Win: ON-Harmony DWI/T2w External QA & Seeded rs-FC Benchmark",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        "",
        "## Part A: External QA Cross-Check vs. ON-Harmony `all_idps.csv` (8 Scanners)",
        "",
    ]
    for sec_name, sec in summary["part_a_external_qa"].items():
        lines += [
            f"### `{sec_name}` (n={sec['n_matched']}, {sec['n_sites']} scanners)",
            "",
            "| ghibli IQM | Reference QA Column | Scan ρ | Site-Median ρ | ghibli Med | Ref Med |",
            "| :--- | :--- | ---: | ---: | ---: | ---: |",
        ]
        for pair_key, pv in sec["pairs"].items():
            a, b = pair_key.split("__vs__")
            sr = f"{pv['scan_rho']:+.4f}" if pv["scan_rho"] is not None else "-"
            mr = f"{pv['site_median_rho']:+.4f}" if pv["site_median_rho"] is not None else "-"
            lines.append(
                f"| `{a}` | `{b}` | {sr} | {mr} | {pv.get('ghibli_median', '-')} | {pv.get('ref_median', '-')} |"
            )
        lines.append("")

    lines += [
        "## Part B: Non-Gaussianity Audit (Real ON-Harmony IQMs vs. Biological Biomarkers)",
        "",
        "| Domain | Scans | Feats | Mean |Skew| | Max |Skew| | Mean |Excess Kurt| | Shapiro Non-Gaussian % (p<0.01) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k, v in summary["part_b_gaussianity_audit"].items():
        lines.append(
            f"| `{k}` | {v['n_scans']} | {v['n_features']} | {v['mean_abs_skewness']:.3f} | "
            f"{v['max_abs_skewness']:.3f} | {v['mean_abs_excess_kurtosis']:.3f} | {v['shapiro_non_gaussian_pct']:.1f}% |"
        )

    pc = summary["part_c_seeded_rsfc"]
    g_sim = pc["clean_multisite_gaussianity_and_harmonization"]
    lines += [
        "",
        f"## Part C: Seeded Resting-State FC Multi-Site Benchmark ({pc['n_subjects']} subj × {pc['n_sites']} sites × 3 conds = {pc['n_total_runs']} runs)",
        "",
        "### Controlled Clean Multi-Site (n=36): Simulated BOLD IQMs vs. Seeded rs-FC Edges",
        "",
        "| Domain | Mean |Skew| | Shapiro Non-Gauss % | ANOVA F (Raw→CovBat) | Raw Site η² | Site RF AUC (Raw→ComBat→CovBat) |",
        "| :--- | ---: | ---: | :--- | ---: | :--- |",
    ]
    for k, lbl in [("bold_iqms", "Simulated BOLD IQMs"), ("seeded_rsfc_top20", "Seeded rs-FC (Top-20 Edges)")]:
        d = g_sim[k]
        lines.append(
            f"| {lbl} | {d['mean_abs_skewness']:.3f} | {d['shapiro_non_gaussian_pct']:.1f}% | "
            f"{d['raw']['mean_anova_f']:.2f} → {d['covbat']['mean_anova_f']:.2f} | {d['raw']['mean_site_eta2']:.3f} | "
            f"{d['raw']['site_rf_auc']:.3f} → {d['combat']['site_rf_auc']:.3f} → {d['covbat']['site_rf_auc']:.3f} |"
        )

    qc_c = pc["corrupted_cohort_qc_gating"]
    lines += [
        "",
        f"### Downstream rs-FC Fidelity & Cross-Site Subject Identifiability (Blind QC severe recall={qc_c['blind_qc_severe_rejection_recall']:.1%}, clean retention={qc_c['blind_qc_clean_retention_rate']:.1%})",
        "",
        "| Regime | Scans | Mean FC r vs GT | Median FC r | Mean MAE (Fisher-z) | Subject Fingerprinting Acc |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in (
        "all_scans_raw",
        "all_scans_ungated_combat",
        "all_scans_ungated_covbat",
        "passing_subset_raw",
        "passing_subset_after_ungated_combat",
        "passing_subset_qc_gated_combat",
        "passing_subset_qc_gated_covbat",
    ):
        v = qc_c[k]
        lines.append(
            f"| `{k}` | {v['n_scans']} | {v['mean_fc_r']:.4f} | {v['median_fc_r']:.4f} | "
            f"{v['mean_fc_mae_z']:.4f} | {v['subject_identifiability_acc']:.4f} |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2D Quick Win: DWI/T2w external QA + seeded rs-FC benchmark.")
    parser.add_argument("--on-harmony-dir", type=Path, default=DEFAULT_ON_HARMONY_DIR)
    parser.add_argument("--stage2a-dir", type=Path, default=DEFAULT_STAGE2A_DIR)
    parser.add_argument("--sites-catalog", type=Path, default=DEFAULT_SITES_CATALOG)
    parser.add_argument("--n-subjects", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--write-reference-json", type=Path, default=DEFAULT_REF_JSON)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print("[Part A] Cross-checking ON-Harmony DWI (eddy_qc), T2w/T1w/BOLD (MRIQC/UKB)...", flush=True)
    part_a = run_part_a_external_qa_crosscheck(args.on_harmony_dir, args.stage2a_dir)

    print("[Part B] Running multi-modality non-Gaussianity audit (IQMs vs. biological biomarkers)...", flush=True)
    part_b = run_part_b_gaussianity_audit(args.on_harmony_dir, args.stage2a_dir)

    part_c = run_part_c_seeded_rsfc_benchmark(
        on_harmony_dir=args.on_harmony_dir,
        sites_catalog=args.sites_catalog,
        out_dir=args.out_dir,
        n_subjects=args.n_subjects,
        workers=args.workers,
    )

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "part_a_external_qa": part_a,
        "part_b_gaussianity_audit": part_b,
        "part_c_seeded_rsfc": part_c,
    }
    figs = _plot_figures(summary, args.out_dir / "figures")
    summary["figures"] = {k: Path(v).name for k, v in figs.items()}

    out_json = args.out_dir / "stage2d_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.write_reference_json.parent.mkdir(parents=True, exist_ok=True)
    args.write_reference_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _write_report_md(summary, args.out_dir / "report.md")
    print(f"Wrote Stage 2D Quick Win -> {out_json} and {args.write_reference_json}", flush=True)


if __name__ == "__main__":
    main()
