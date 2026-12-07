"""Stage 4D (S4): Real-Data Validation of All +32 Newly Added Blind 3D & 4D IQMs.

Empirically validates the newly added cross-tool blind IQMs across all three modalities against
official NiPreps pipelines and real human ratings:
  - Part A (4D DWI — SPINS, n=30 across 6 scanners / 3 upgrades vs. QSIPrep 1.0.1 + FSL eddy):
      * Validates QSIPrep/cs_dmri (dwi_contrast_ratio, fixel_coherence, fixel_chain_length,
        gradient_table_ratio incl. real-brain flipped-bvec stress test), Veraart MP-PCA
        (mppca_sigma vs. official dwidenoise_change_mean & background-free mppca_snr across
        GE air-masked vs. Siemens 64ch SoS upgrades), fa_degenerate_ppm, b0_drift_pct, and
        interleaved_slice_ratio.
  - Part B (4D BOLD — SRPBS, n=405 across 12 scanners vs. Official MRIQC):
      * Directly validates new ghibli `gcor` vs. official MRIQC `gcor`, plus fBIRN `sfnr`/
        `pct_drift`/`pct_fluctuation`, XCP-D `fd_dvars_corr`, AFNI `outlier_vol_frac`, and
        `venetian_blind_index`.
  - Part C (3D Structural — MR-ART, n=436 across 148 subjects vs. Official MRIQC 24.0.2 & Score 1/2/3):
      * Directly validates new ghibli `rpve_wm`/`rpve_gm`/`rpve_csf` vs. official MRIQC 24.0.2
        `rpve_*` (cross-sectional + within-subject motion deltas), CAT12 `cat_ncr`/`cat_icr`,
        MRQy `laplacian_var`/`tenengrad`, `gibbs_ringing_index`, and compares 5-fold subject-grouped
        CV Score 1/2/3 Macro-F1 / QWK for `ghibli Core-19` vs. `ghibli Expanded-31`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from ghibli.io.orientation import (
    canonicalize_to_ras,
    canonicalize_to_ras_with_transform,
    reorient_bvecs_to_ras,
)
from ghibli.iqm.diffusion import extract_diffusion_iqms
from ghibli.iqm.functional import extract_functional_iqms
from ghibli.iqm.structural import extract_structural_iqms

OUT_DIR = Path("benchmark_output/09d_stage4_new_iqm_real_validation")
REF_JSON = Path("benchmarks/references/stage4_new_iqm_real_validation.json")

SPINS_MERGED = Path("benchmark_output/04e_spins_qsiprep_dwi_alignment/spins_qsiprep_merged.tsv")
SRPBS_GHIBLI = Path("benchmark_output/03a_empirical_site_variance/srpbs_bold_iqms.tsv")
SRPBS_MRIQC_BOLD = Path("/media/data/qc-studio/data/srpbs/SRPBS_TS/QC/group_bold.tsv")
MRART_MERGED = Path("benchmark_output/01_mriqc_alignment_v2/merged_alignment.tsv")
MRART_BIDS = Path("/media/data/qc-studio/data/mrart/bids")

CORE_STRUCT_19 = [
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

NEW_STRUCT_12 = [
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


def _set_single_thread() -> None:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"] = "1"
    try:
        import torch

        torch.set_num_threads(1)
    except Exception:
        pass


def _worker_spins_dwi(task: tuple[dict[str, Any], bool]) -> dict[str, Any] | None:
    _set_single_thread()
    row, test_bvec_flip = task
    p = Path(str(row["nifti_path"]))
    if not p.exists():
        return None
    bval_p = p.with_name(p.name.replace(".nii.gz", ".bval"))
    bvec_p = p.with_name(p.name.replace(".nii.gz", ".bvec"))
    try:
        img = nib.load(str(p))
        data, _affine, zooms, ornt_transform = canonicalize_to_ras_with_transform(img)
        bvals = np.loadtxt(bval_p) if bval_p.exists() else None
        bvecs = np.loadtxt(bvec_p) if bvec_p.exists() else None
        if bvecs is not None and bvecs.ndim == 2 and bvecs.shape[0] != 3 and bvecs.shape[1] == 3:
            bvecs = bvecs.T
        if bvecs is not None:
            bvecs = reorient_bvecs_to_ras(bvecs, ornt_transform)
        iqms = extract_diffusion_iqms(data, zooms=zooms, bvals=bvals, bvecs=bvecs, slice_axis=2)
        out = {
            "scan_id": row["scan_id"],
            "site_id": row["site_id"],
            "vendor": row["vendor"],
            "nifti_path": str(p),
        }
        for k, v in iqms.items():
            out[f"new_iqm_{k}"] = float(v)
        # Background-free MP-PCA SNR = mean(b0[brain]) / mppca_sigma (computed via b0_p95 proxy or direct)
        b0_mask = bvals <= 50.0 if bvals is not None else np.array([True] + [False] * (data.shape[3] - 1))
        b0_vol = np.mean(data[..., b0_mask], axis=3)
        b0_med = float(np.median(b0_vol[b0_vol > np.percentile(b0_vol, 70.0)]))
        out["new_iqm_mppca_b0_snr"] = (
            round(b0_med / max(iqms["mppca_sigma"], 1e-6), 4) if iqms["mppca_sigma"] > 1e-6 else 0.0
        )

        if test_bvec_flip and bvecs is not None and bvecs.shape[0] == 3:
            bv_flip = bvecs.copy()
            bv_flip[0, :] *= -1.0
            iqms_flip = extract_diffusion_iqms(
                data, zooms=zooms, bvals=bvals, bvecs=bv_flip, slice_axis=2
            )
            out["flip_x_gradient_table_ratio"] = float(iqms_flip["gradient_table_ratio"])
            out["flip_x_fixel_chain_length"] = float(iqms_flip["fixel_chain_length"])
            out["flip_x_fixel_coherence"] = float(iqms_flip["fixel_coherence"])
        return out
    except Exception as exc:
        print(f"[SPINS DWI WARN] Failed {p.name}: {exc}", flush=True)
        return None


def _worker_srpbs_bold(row: dict[str, Any]) -> dict[str, Any] | None:
    _set_single_thread()
    p = Path(str(row["nifti_path"]))
    if not p.exists():
        return None
    try:
        img = nib.load(str(p))
        data, _affine, zooms = canonicalize_to_ras(img)
        iqms = extract_functional_iqms(data, zooms=zooms, slice_axis=2)
        out = {
            "scan_id": row["scan_id"],
            "site_id": row["site_id"],
            "subject": row["subject"],
            "nifti_path": str(p),
        }
        for k, v in iqms.items():
            out[f"new_iqm_{k}"] = float(v)
        return out
    except Exception as exc:
        print(f"[SRPBS BOLD WARN] Failed {p.name}: {exc}", flush=True)
        return None


def _worker_mrart_t1w(row: dict[str, Any]) -> dict[str, Any] | None:
    _set_single_thread()
    bname = str(row["bids_name"])
    subj = bname.split("_")[0]
    p = MRART_BIDS / subj / "anat" / f"{bname}.nii.gz"
    if not p.exists():
        return None
    try:
        img = nib.load(str(p))
        data, affine, zooms = canonicalize_to_ras(img)
        vol = data[..., 0] if data.ndim == 4 else data
        iqms = extract_structural_iqms(vol, zooms=zooms, affine=affine, modality="T1w", device="cpu")
        out = {"bids_name": bname, "subject": subj, "score": int(row["score"])}
        for k, v in iqms.items():
            out[f"iqm_{k}"] = float(v)
        return out
    except Exception as exc:
        print(f"[MR-ART WARN] Failed {bname}: {exc}", flush=True)
        return None


def _spearman(a: pd.Series, b: pd.Series) -> float:
    df_p = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(df_p) < 5:
        return 0.0
    return round(float(stats.spearmanr(df_p["a"], df_p["b"]).statistic), 4)


def run_part_a_spins_dwi(workers: int) -> dict[str, Any]:
    cache = OUT_DIR / "spins_dwi_new_iqms.tsv"
    sp = pd.read_csv(SPINS_MERGED, sep="\t")
    if cache.exists():
        df_new = pd.read_csv(cache, sep="\t")
    else:
        print(f"[S4-A] Extracting new 32-IQM DWI suite on {len(sp)} SPINS scans...", flush=True)
        # Test flipped bvec_x on the first 12 real SPINS scans across scanners
        tasks = [(r, i < 12) for i, r in enumerate(sp.to_dict(orient="records"))]
        rows = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_worker_spins_dwi)(t) for t in tasks
        )
        df_new = pd.DataFrame([r for r in rows if r is not None])
        df_new.to_csv(cache, sep="\t", index=False)

    m = sp.merge(df_new, on="scan_id", suffixes=("", "_dup"))

    # Alignment with official QSIPrep 1.0.1 + FSL eddy
    corr_table = {
        "dwi_contrast_ratio_vs_qsiprep_t1_ndc": _spearman(
            m["new_iqm_dwi_contrast_ratio"], m["t1_neighbor_corr"]
        ),
        "fixel_coherence_vs_qsiprep_t1_ndc": _spearman(
            m["new_iqm_fixel_coherence"], m["t1_neighbor_corr"]
        ),
        "fixel_chain_length_vs_qsiprep_t1_ndc": _spearman(
            m["new_iqm_fixel_chain_length"], m["t1_neighbor_corr"]
        ),
        "fixel_chain_length_vs_eddy_cnr1": _spearman(
            m["new_iqm_fixel_chain_length"], m["CNR1_mean"]
        ),
        "mppca_sigma_vs_qsiprep_dwidenoise_change": _spearman(
            m["new_iqm_mppca_sigma"], m["dwidenoise_change_mean"]
        ),
        "mppca_b0_snr_vs_eddy_cnr0": _spearman(m["new_iqm_mppca_b0_snr"], m["CNR0_mean"]),
        "mppca_b0_snr_vs_b0_tsnr": _spearman(m["new_iqm_mppca_b0_snr"], m["new_iqm_b0_tsnr"]),
        "interleaved_slice_vs_eddy_mean_fd": _spearman(
            m["new_iqm_interleaved_slice_ratio"], m["mean_fd"]
        ),
    }

    # Real-brain flipped bvec_x validation
    flip_sub = df_new.dropna(subset=["flip_x_gradient_table_ratio"])
    bvec_flip_audit = {
        "n_real_brains_tested": int(len(flip_sub)),
        "intact_gtr_mean": round(float(flip_sub["new_iqm_gradient_table_ratio"].mean()), 4),
        "intact_gtr_max": round(float(flip_sub["new_iqm_gradient_table_ratio"].max()), 4),
        "flipped_x_gtr_mean": round(float(flip_sub["flip_x_gradient_table_ratio"].mean()), 4),
        "flipped_x_gtr_min": round(float(flip_sub["flip_x_gradient_table_ratio"].min()), 4),
        "flipped_x_detected_gt1_1_pct": round(
            100.0 * float(np.mean(flip_sub["flip_x_gradient_table_ratio"] > 1.1)), 1
        ),
        "intact_chain_length_mm_mean": round(float(flip_sub["new_iqm_fixel_chain_length"].mean()), 3),
        "flipped_x_chain_length_mm_mean": round(
            float(flip_sub["flip_x_fixel_chain_length"].mean()), 3
        ),
    }

    # Check 3 real SPINS scanner upgrades (CMH->CMP, ZHH->ZHP, MRC->MRP) for background-free mppca_b0_snr
    upgrade_pairs = [("CMH", "CMP"), ("ZHH", "ZHP"), ("MRC", "MRP")]
    site_col = m["site_id"].astype(str)
    upgrade_parity: dict[str, Any] = {}
    for pre, post in upgrade_pairs:
        a = m[site_col.str.contains(pre)]
        b = m[site_col.str.contains(post)]
        if len(a) > 0 and len(b) > 0:
            upgrade_parity[f"{pre}_to_{post}"] = {
                "mppca_b0_snr_pre": round(float(a["new_iqm_mppca_b0_snr"].mean()), 2),
                "mppca_b0_snr_post": round(float(b["new_iqm_mppca_b0_snr"].mean()), 2),
                "b0_tsnr_pre": round(float(a["new_iqm_b0_tsnr"].mean()), 2),
                "b0_tsnr_post": round(float(b["new_iqm_b0_tsnr"].mean()), 2),
                "fixel_chain_pre": round(float(a["new_iqm_fixel_chain_length"].mean()), 3),
                "fixel_chain_post": round(float(b["new_iqm_fixel_chain_length"].mean()), 3),
                "eddy_cnr0_pre": round(float(a["CNR0_mean"].mean()), 2),
                "eddy_cnr0_post": round(float(b["CNR0_mean"].mean()), 2),
            }

    return {
        "n_scans": int(len(m)),
        "qsiprep_eddy_spearman": corr_table,
        "real_brain_bvec_flip_detection": bvec_flip_audit,
        "upgrade_parity": upgrade_parity,
    }


def run_part_b_srpbs_bold(workers: int) -> dict[str, Any]:
    cache = OUT_DIR / "srpbs_bold_new_iqms.tsv"
    sr = pd.read_csv(SRPBS_GHIBLI, sep="\t")
    if cache.exists():
        df_new = pd.read_csv(cache, sep="\t")
    else:
        print(f"[S4-B] Extracting new 35-IQM BOLD suite on {len(sr)} SRPBS scans...", flush=True)
        rows = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_worker_srpbs_bold)(r) for r in sr.to_dict(orient="records")
        )
        df_new = pd.DataFrame([r for r in rows if r is not None])
        df_new.to_csv(cache, sep="\t", index=False)

    mq = pd.read_csv(SRPBS_MRIQC_BOLD, sep="\t")
    df_new["bids_key"] = df_new["nifti_path"].apply(lambda x: Path(str(x)).name.replace(".nii.gz", ""))
    m = df_new.merge(mq, left_on="bids_key", right_on="bids_name", how="inner")

    gcor_sub = m[["new_iqm_gcor", "gcor"]].dropna()
    return {
        "n_extracted": int(len(df_new)),
        "n_matched_official_mriqc": int(len(m)),
        "ghibli_gcor_vs_mriqc_gcor": {
            "spearman_rho": _spearman(m["new_iqm_gcor"], m["gcor"]),
            "pearson_r": round(float(stats.pearsonr(gcor_sub["new_iqm_gcor"], gcor_sub["gcor"]).statistic), 4),
            "ghibli_mean": round(float(gcor_sub["new_iqm_gcor"].mean()), 5),
            "mriqc_mean": round(float(gcor_sub["gcor"].mean()), 5),
        },
        "new_bold_iqms_vs_official_mriqc": {
            "sfnr_vs_mriqc_tsnr": _spearman(m["new_iqm_sfnr"], m["tsnr"]),
            "pct_fluctuation_vs_mriqc_aqi": _spearman(m["new_iqm_pct_fluctuation"], m["aqi"]),
            "pct_fluctuation_vs_mriqc_gcor": _spearman(m["new_iqm_pct_fluctuation"], m["gcor"]),
            "outlier_vol_frac_vs_mriqc_aor": _spearman(m["new_iqm_outlier_vol_frac"], m["aor"]),
            "outlier_vol_frac_vs_mriqc_aqi": _spearman(m["new_iqm_outlier_vol_frac"], m["aqi"]),
            "fd_dvars_corr_vs_mriqc_fd_mean": _spearman(m["new_iqm_fd_dvars_corr"], m["fd_mean"]),
            "venetian_blind_vs_mriqc_fd_mean": _spearman(
                m["new_iqm_venetian_blind_index"], m["fd_mean"]
            ),
        },
    }


def run_part_c_mrart_t1w(workers: int) -> dict[str, Any]:
    cache = OUT_DIR / "mrart_t1w_new_iqms.tsv"
    mr = pd.read_csv(MRART_MERGED, sep="\t")
    if cache.exists():
        df_new = pd.read_csv(cache, sep="\t")
    else:
        print(f"[S4-C] Extracting new 43-IQM T1w suite on {len(mr)} MR-ART scans...", flush=True)
        rows = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_worker_mrart_t1w)(r) for r in mr[["bids_name", "score"]].to_dict(orient="records")
        )
        df_new = pd.DataFrame([r for r in rows if r is not None])
        df_new.to_csv(cache, sep="\t", index=False)

    # Merge official MRIQC 24.0.2 rpve_* & score
    m = df_new.merge(
        mr[["bids_name", "rpve_wm", "rpve_gm", "rpve_csf"]], on="bids_name", how="inner"
    )

    # Official MRIQC 24.0.2 rPVE parity
    rpve_alignment = {
        "rpve_wm_spearman": _spearman(m["iqm_rpve_wm"], m["rpve_wm"]),
        "rpve_gm_spearman": _spearman(m["iqm_rpve_gm"], m["rpve_gm"]),
        "rpve_csf_spearman": _spearman(m["iqm_rpve_csf"], m["rpve_csf"]),
    }

    # Univariate Score 1 vs 3 motion AUC for every new structural IQM
    s13 = m[m["score"].isin([1, 3])]
    y13 = (s13["score"].to_numpy(dtype=int) == 3).astype(int)
    new_iqm_motion_auc: dict[str, float] = {}
    for col in NEW_STRUCT_12:
        if col in s13.columns:
            auc_raw = float(roc_auc_score(y13, s13[col].to_numpy(dtype=np.float64)))
            new_iqm_motion_auc[col] = round(max(auc_raw, 1.0 - auc_raw), 4)

    # Subject-grouped 5-fold CV Score 1/2/3 Macro-F1 & QWK: Core-19 vs Expanded-31
    gkf = GroupKFold(n_splits=5)
    y_all = m["score"].to_numpy(dtype=int)
    groups = m["subject"].to_numpy()
    cv_comp: dict[str, Any] = {}
    for label, cols in (
        ("ghibli_core19", CORE_STRUCT_19),
        ("ghibli_expanded31", CORE_STRUCT_19 + NEW_STRUCT_12),
    ):
        x = m[cols].to_numpy(dtype=np.float64)
        res_l: dict[str, Any] = {}
        for mname, make_clf in (
            ("rf", lambda: RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=1)),
            (
                "hgb",
                lambda: HistGradientBoostingClassifier(
                    max_iter=200, max_depth=4, learning_rate=0.05, random_state=42
                ),
            ),
        ):
            preds = np.zeros_like(y_all)
            probs = np.zeros((len(y_all), 3), dtype=np.float64)
            for tr, te in gkf.split(x, y_all, groups):
                clf = make_clf()
                clf.fit(x[tr], y_all[tr])
                preds[te] = clf.predict(x[te])
                probs[te] = clf.predict_proba(x[te])
            res_l[mname] = {
                "macro_f1": round(float(f1_score(y_all, preds, average="macro")), 4),
                "qwk": round(float(cohen_kappa_score(y_all, preds, weights="quadratic")), 4),
                "auc_1_vs_23": round(float(roc_auc_score((y_all >= 2).astype(int), 1.0 - probs[:, 0])), 4),
                "auc_3_vs_12": round(float(roc_auc_score((y_all == 3).astype(int), probs[:, 2])), 4),
            }
        cv_comp[label] = res_l

    return {
        "n_scans": int(len(m)),
        "mriqc24_rpve_alignment": rpve_alignment,
        "new_iqm_score1_vs_score3_auc": dict(
            sorted(new_iqm_motion_auc.items(), key=lambda kv: kv[1], reverse=True)
        ),
        "subject_grouped_5fold_cv": cv_comp,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4D Real-Data Validation of New Blind IQMs")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part_a = run_part_a_spins_dwi(workers=args.workers)
    part_b = run_part_b_srpbs_bold(workers=args.workers)
    part_c = run_part_c_mrart_t1w(workers=args.workers)

    report = {
        "part_a_spins_dwi_new_iqms": part_a,
        "part_b_srpbs_bold_new_iqms": part_b,
        "part_c_mrart_t1w_new_iqms": part_c,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2))
    print(f"[S4] Complete in {report['elapsed_sec']}s -> {REF_JSON}", flush=True)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
