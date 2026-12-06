#!/usr/bin/env python3
"""Stage 3A Extension: Real 5-Scanner WMH 2017 Unseen-Site Transfer & Harmonization Audit.

Extends Stage 3A across the complete MICCAI 2017 WMH Challenge cohort (n = 170 subjects,
340 intact T1w + FLAIR scans across 5 clinical scanners, including 2 completely unseen
scanner classes in test/: GE 1.5T and Philips VU PET/MR):
  - Training (n = 60, 3 scanners): Utrecht (Philips 3T), Singapore (Siemens 3T), Amsterdam_GE3T
  - Test (n = 110, 5 scanners): held-out Utrecht (30), Singapore (30), Amsterdam_GE3T (30),
    PLUS unseen Amsterdam_GE1T5 (10, 1.5T) and Amsterdam_Philips_PETMR (10, PET/MR).

Evaluates:
  1. 5-scanner pooled harmonization (`Raw`, `ComBat`, `CovBat`, `W-BLR`) on both `T1w` and `FLAIR`
  2. Strict unseen-scanner Mode B `W-BLR` transfer (`MR-ART` QC -> all 5 scanners; and 3 training
     WMH scanners -> 2 unseen clinical scanners `GE 1.5T` & `Philips PET/MR`)
  3. Clinical WMH selection-bias elimination via WMH-conditioned `W-BLR` across 1.5T, 3T, and PET/MR
  4. Cross-field-strength (1.5T vs 3T vs PET/MR) empirical multi-contrast WMH physics check.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk
from nibabel.processing import resample_from_to
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ghibli.biology.volumetrics import extract_structural_volumetrics  # noqa: E402
from ghibli.harmonization import (  # noqa: E402
    harmonize_combat,
    harmonize_covbat,
    harmonize_pcntoolkit,
    transfer_normative_zscores,
)
from ghibli.io.orientation import canonicalize_to_ras  # noqa: E402
from ghibli.iqm.structural import (  # noqa: E402
    _estimate_n4_bias_field,
    _resolve_icv_mask,
    _segment_icv_tissues,
    extract_structural_iqms,
)

warnings.filterwarnings("ignore")

DATA_ROOT = Path("/media/data/qc-studio/data")
WMH_ROOT = DATA_ROOT / "lesions" / "wmh_2017"
MRART_SCORES = DATA_ROOT / "mrart" / "derivatives" / "scores.tsv"
MRART_CACHED_IQMS = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "ghibli_iqms.tsv"
MRART_CACHED_MERGED = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "merged_alignment.tsv"
MRIQC_SIF = DATA_ROOT / "nipoppy" / "containers" / "mriqc_24.0.2.sif"

OUT_DIR = REPO_ROOT / "benchmark_output" / "08c_stage3a_wmh_5scanner"
REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage3a_wmh_5scanner_transfer.json"

QC_IQM_FEATURES = [
    "iqm_cjv",
    "iqm_cnr",
    "iqm_efc",
    "iqm_fber",
    "iqm_fwhm_avg",
    "iqm_inu_med",
    "iqm_inu_range",
    "iqm_qi1",
    "iqm_qi2",
    "iqm_snr_csf",
    "iqm_snr_gm",
    "iqm_snr_wm",
    "iqm_snr_total",
    "iqm_snrd_total",
    "iqm_wm2max",
    "iqm_summary_bg_mean",
    "iqm_summary_bg_stdv",
    "iqm_summary_fg_stdv",
    "iqm_high_freq_energy_ratio",
]


def _normalize_site_name(rel_parts: tuple[str, ...]) -> str:
    # training/Utrecht/0 -> Utrecht_Philips3T
    # test/Amsterdam/GE1T5/100 -> Amsterdam_GE1T5
    # test/Amsterdam/Philips_VU .PETMR_01./150 -> Amsterdam_PhilipsPETMR
    city = rel_parts[1]
    if city == "Utrecht":
        return "Utrecht_Philips3T"
    if city == "Singapore":
        return "Singapore_Siemens3T"
    if city == "Amsterdam" and len(rel_parts) >= 3:
        sub = rel_parts[2]
        if "1T5" in sub:
            return "Amsterdam_GE1T5"
        if "PETMR" in sub.upper() or "PHILIPS" in sub.upper():
            return "Amsterdam_PhilipsPETMR"
        return "Amsterdam_GE3T"
    return city


def _load_ras(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    img = nib.load(str(path))
    data, aff, zooms = canonicalize_to_ras(img)
    if data.ndim == 4:
        data = data[..., 0]
    return np.nan_to_num(data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), aff, zooms


def _map_wmh_mask_to_orig_t1(
    sdir: Path,
    orig_t1_path: Path,
) -> tuple[np.ndarray, str, float, float]:
    """Map `wmh.nii.gz` into RAS+-canonicalized `orig/3DT1.nii.gz` voxel grid.

    Uses world-space affine resampling first and verifies spatial alignment against `pre/T1.nii.gz`.
    Falls back to fast SimpleITK 3D rigid MI registration (`pre/T1 -> orig/3DT1`) if header
    alignment correlation drops below 0.45.
    """
    mask_p = sdir / "wmh.nii.gz"
    pre_t1_p = sdir / "pre" / "T1.nii.gz"

    orig_img = nib.as_closest_canonical(nib.load(str(orig_t1_path)))
    if orig_img.ndim == 4:
        orig_img = nib.Nifti1Image(orig_img.get_fdata()[..., 0], orig_img.affine, orig_img.header)
    orig_data = np.nan_to_num(orig_img.get_fdata().astype(np.float32), nan=0.0)
    orig_zooms = tuple(float(z) for z in orig_img.header.get_zooms()[:3])
    vox_cm3 = (orig_zooms[0] * orig_zooms[1] * orig_zooms[2]) / 1000.0

    mask_img = nib.load(str(mask_p))
    m_res = resample_from_to(mask_img, orig_img, order=0)
    wmh_t1 = np.round(m_res.get_fdata()).astype(np.int16) == 1

    align_corr = float("nan")
    method = "world_affine"
    if pre_t1_p.exists():
        pre_img = nib.load(str(pre_t1_p))
        pre_res = np.nan_to_num(resample_from_to(pre_img, orig_img, order=1).get_fdata().astype(np.float32), nan=0.0)
        pos = orig_data[orig_data > 0]
        if pos.size > 100:
            fg = (orig_data > np.percentile(pos, 20.0)) & (pre_res > 0)
            if int(fg.sum()) > 100 and float(np.std(orig_data[fg])) > 1e-6 and float(np.std(pre_res[fg])) > 1e-6:
                align_corr = float(np.corrcoef(orig_data[fg], pre_res[fg])[0, 1])

        if not np.isfinite(align_corr) or align_corr < 0.45:
            try:
                fixed = sitk.GetImageFromArray(np.transpose(orig_data, (2, 1, 0)).astype(np.float32))
                fixed.SetSpacing(orig_zooms)
                pre_c = nib.as_closest_canonical(pre_img)
                pre_arr = np.nan_to_num(pre_c.get_fdata().astype(np.float32), nan=0.0)
                pre_z = tuple(float(z) for z in pre_c.header.get_zooms()[:3])
                moving = sitk.GetImageFromArray(np.transpose(pre_arr, (2, 1, 0)).astype(np.float32))
                moving.SetSpacing(pre_z)

                m_c = nib.as_closest_canonical(mask_img)
                m_arr = (np.round(m_c.get_fdata()).astype(np.int16) == 1).astype(np.uint8)
                mov_mask = sitk.GetImageFromArray(np.transpose(m_arr, (2, 1, 0)))
                mov_mask.SetSpacing(pre_z)

                init_tx = sitk.CenteredTransformInitializer(
                    fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
                )
                reg = sitk.ImageRegistrationMethod()
                reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
                reg.SetMetricSamplingStrategy(reg.RANDOM)
                reg.SetMetricSamplingPercentage(0.05, 42)
                reg.SetInterpolator(sitk.sitkLinear)
                reg.SetOptimizerAsRegularStepGradientDescent(
                    learningRate=2.0, minStep=1e-3, numberOfIterations=120
                )
                reg.SetOptimizerScalesFromPhysicalShift()
                reg.SetShrinkFactorsPerLevel([4, 2])
                reg.SetSmoothingSigmasPerLevel([2.0, 1.0])
                reg.SetInitialTransform(init_tx, inPlace=False)
                final_tx = reg.Execute(fixed, moving)

                warped_pre = sitk.Resample(moving, fixed, final_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
                wp_arr = np.transpose(sitk.GetArrayFromImage(warped_pre), (2, 1, 0))
                fg2 = (orig_data > np.percentile(pos, 20.0)) & (wp_arr > 0)
                corr2 = (
                    float(np.corrcoef(orig_data[fg2], wp_arr[fg2])[0, 1])
                    if int(fg2.sum()) > 100
                    else float("nan")
                )
                if np.isfinite(corr2) and (not np.isfinite(align_corr) or corr2 > align_corr):
                    warped_m = sitk.Resample(mov_mask, fixed, final_tx, sitk.sitkNearestNeighbor, 0, sitk.sitkUInt8)
                    wmh_t1 = np.transpose(sitk.GetArrayFromImage(warped_m), (2, 1, 0)) > 0
                    align_corr = corr2
                    method = "sitk_rigid_fallback"
            except Exception:
                pass

    mapped_cm3 = round(float(wmh_t1.sum()) * vox_cm3, 4)
    return wmh_t1, method, (round(align_corr, 4) if np.isfinite(align_corr) else float("nan")), mapped_cm3


def _worker_wmh_subject_masked(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract lesion-masked (`exclude_mask`) structural IQMs on both orig/3DT1 and orig/FLAIR."""
    sdir = Path(job["sdir"])
    mask_p = sdir / "wmh.nii.gz"
    m_data, _, m_zooms = _load_ras(mask_p)
    wmh_flair_bool = np.round(m_data).astype(np.int16) == 1
    wmh_cm3 = round(float(wmh_flair_bool.sum()) * float(m_zooms[0] * m_zooms[1] * m_zooms[2]) / 1000.0, 4)

    rows: list[dict[str, Any]] = []
    for mod, fname in [("T1w", "3DT1.nii.gz"), ("FLAIR", "FLAIR.nii.gz")]:
        scan_p = sdir / "orig" / fname
        if not scan_p.exists():
            continue
        t0 = time.time()
        row: dict[str, Any] = {
            "split": job["split"],
            "site": job["site"],
            "is_unseen_scanner": int(job["site"] in ("Amsterdam_GE1T5", "Amsterdam_PhilipsPETMR")),
            "subject": job["subject"],
            "modality": mod,
            "wmh_vol_cm3": wmh_cm3,
            "scan_path": str(scan_p),
        }
        try:
            v, aff, zooms = _load_ras(scan_p)
            if mod == "FLAIR":
                if wmh_flair_bool.shape == v.shape:
                    excl = wmh_flair_bool
                    map_method, map_corr, mapped_cm3 = "exact_grid", 1.0, wmh_cm3
                else:
                    orig_fl = nib.as_closest_canonical(nib.load(str(scan_p)))
                    excl = np.round(resample_from_to(nib.load(str(mask_p)), orig_fl, order=0).get_fdata()).astype(np.int16) == 1
                    map_method = "world_affine"
                    map_corr = 1.0
                    mapped_cm3 = round(float(excl.sum()) * float(zooms[0] * zooms[1] * zooms[2]) / 1000.0, 4)
            else:
                excl, map_method, map_corr, mapped_cm3 = _map_wmh_mask_to_orig_t1(sdir, scan_p)

            icv, _, _ = _resolve_icv_mask(v, aff, modality=mod, icv_mask=None, device="cpu")
            iqms = extract_structural_iqms(
                v,
                zooms=zooms,
                affine=aff,
                modality=mod,
                icv_mask=icv,
                exclude_mask=excl if np.any(excl) else None,
                device="cpu",
            )
            for k, val in iqms.items():
                row[f"iqm_{k}"] = float(val)
            row["mask_map_method"] = map_method
            row["mask_align_corr"] = map_corr
            row["mask_mapped_cm3"] = mapped_cm3
            row["status"] = "ok"
        except Exception as e:
            row["status"] = f"error: {e}"
        row["elapsed_s"] = round(time.time() - t0, 2)
        rows.append(row)
    return rows


def _run_unseen_mriqc_audit(
    t1_all: pd.DataFrame,
    t1_masked: pd.DataFrame,
    nprocs: int = 6,
) -> dict[str, Any]:
    """Run official containerized MRIQC 24.0.2 on ALL 20 unseen-scanner T1w scans (GE 1.5T & PET/MR)."""
    if not MRIQC_SIF.exists():
        return {"status": "skipped", "reason": f"Missing {MRIQC_SIF}"}

    unseen_df = t1_all[t1_all["is_unseen_scanner"] == 1].sort_values(["site", "subject"]).reset_index(drop=True)
    mriqc_bids = OUT_DIR / "mriqc_unseen_bids"
    mriqc_out = OUT_DIR / "mriqc_unseen_out"
    mriqc_work = OUT_DIR / "mriqc_unseen_work"
    mriqc_bids.mkdir(parents=True, exist_ok=True)
    mriqc_out.mkdir(parents=True, exist_ok=True)
    mriqc_work.mkdir(parents=True, exist_ok=True)

    dd = mriqc_bids / "dataset_description.json"
    if not dd.exists():
        dd.write_text(json.dumps({"Name": "WMH2017_Unseen_Scanners", "BIDSVersion": "1.9.0"}, indent=2))

    sel_rows: list[dict[str, Any]] = []
    for idx, r in unseen_df.iterrows():
        sub_lbl = f"u{idx + 1:02d}"
        bids_name = f"sub-{sub_lbl}_T1w"
        anat_dir = mriqc_bids / f"sub-{sub_lbl}" / "anat"
        anat_dir.mkdir(parents=True, exist_ok=True)
        dst = anat_dir / f"{bids_name}.nii.gz"
        if not dst.exists():
            shutil.copy2(str(r["scan_path"]), str(dst))
        sel_rows.append(
            {
                "bids_name": bids_name,
                "sub_lbl": sub_lbl,
                "subject": str(r["subject"]),
                "site": str(r["site"]),
                "wmh_vol_cm3": float(r["wmh_vol_cm3"]),
                "iqm_cjv": float(r["iqm_cjv"]),
                "iqm_cnr": float(r["iqm_cnr"]),
                "iqm_efc": float(r["iqm_efc"]),
                "iqm_inu_range": float(r["iqm_inu_range"]),
                "iqm_fwhm_avg": float(r["iqm_fwhm_avg"]),
                "iqm_snrd_total": float(r["iqm_snrd_total"]),
                "iqm_wm2max": float(r["iqm_wm2max"]),
                "iqm_snr_wm": float(r["iqm_snr_wm"]),
            }
        )
    sel_df = pd.DataFrame(sel_rows)
    sel_df.to_csv(OUT_DIR / "mriqc_unseen_selection.tsv", sep="\t", index=False)

    tf_cache = Path.home() / ".cache" / "templateflow"
    tf_cache.mkdir(parents=True, exist_ok=True)
    binds = [
        "-B", f"{mriqc_bids.resolve()}:/data:ro",
        "-B", f"{mriqc_out.resolve()}:/out",
        "-B", f"{mriqc_work.resolve()}:/work",
        "-B", f"{tf_cache.resolve()}:/templateflow",
    ]
    failed_subs: list[str] = []
    for _, sr in sel_df.iterrows():
        sub_lbl = str(sr["sub_lbl"])
        bn = str(sr["bids_name"])
        json_out = mriqc_out / f"sub-{sub_lbl}" / "anat" / f"{bn}.json"
        if json_out.exists():
            continue
        cmd = [
            "apptainer", "run", "--cleanenv",
            "--env", "TEMPLATEFLOW_HOME=/templateflow",
            *binds, str(MRIQC_SIF), "/data", "/out", "participant",
            "--participant-label", sub_lbl,
            "--no-sub", "--nprocs", str(nprocs), "--omp-nthreads", "2", "--mem-gb", "16",
            "-w", "/work", "--modalities", "T1w",
        ]
        print(f"  [MRIQC 24.0.2] Running {bn} ({sr['site']})...", flush=True)
        t0 = time.time()
        res_p = subprocess.run(cmd, check=False)
        if res_p.returncode != 0 or not json_out.exists():
            print(f"    FAILED {bn} (rc={res_p.returncode}) after {time.time()-t0:.1f}s", flush=True)
            failed_subs.append(bn)
        else:
            print(f"    OK {bn} in {time.time()-t0:.1f}s", flush=True)

    group_tsv = mriqc_out / "group_T1w.tsv"
    if not group_tsv.exists() or len(failed_subs) < len(sel_df):
        cmd_g = [
            "apptainer", "run", "--cleanenv",
            "--env", "TEMPLATEFLOW_HOME=/templateflow",
            *binds, str(MRIQC_SIF), "/data", "/out", "group",
            "--no-sub", "--nprocs", str(nprocs), "-w", "/work",
        ]
        subprocess.run(cmd_g, check=False)

    if not group_tsv.exists():
        return {"status": "error", "n_attempted": int(len(sel_df)), "n_completed": 0, "failed": failed_subs}

    mdf = pd.read_csv(group_tsv, sep="\t")
    merged = sel_df.merge(mdf, on="bids_name", how="inner")
    merged = merged.merge(
        t1_masked[["subject", "iqm_cjv"]].rename(columns={"iqm_cjv": "masked_iqm_cjv"}),
        on="subject",
        how="left",
    )
    merged.to_csv(OUT_DIR / "mriqc_unseen_audit_merged.tsv", sep="\t", index=False)

    parity: dict[str, Any] = {}
    for gcol, mcol in [
        ("iqm_cjv", "cjv"),
        ("iqm_cnr", "cnr"),
        ("iqm_efc", "efc"),
        ("iqm_inu_range", "inu_range"),
        ("iqm_fwhm_avg", "fwhm_avg"),
        ("iqm_snrd_total", "snrd_total"),
        ("iqm_wm2max", "wm2max"),
        ("iqm_snr_wm", "snr_wm"),
    ]:
        if gcol in merged.columns and mcol in merged.columns and len(merged) >= 5:
            x = pd.to_numeric(merged[gcol], errors="coerce").to_numpy()
            y = pd.to_numeric(merged[mcol], errors="coerce").to_numpy()
            ok = np.isfinite(x) & np.isfinite(y)
            if int(ok.sum()) >= 5:
                rho, _ = stats.spearmanr(x[ok], y[ok])
                parity[mcol] = round(float(rho), 4) if np.isfinite(rho) else None

    # Disjoint official-MRIQC MR-ART classifiers (Raw + Mode B W-BLR)
    mriqc_qc_by_scanner: dict[str, Any] = {}
    if MRART_CACHED_MERGED.exists() and len(merged) >= 6:
        mr_m = pd.read_csv(MRART_CACHED_MERGED, sep="\t")
        m_feats = [
            c for c in [
                "cjv", "cnr", "efc", "fber", "fwhm_avg", "inu_med", "inu_range",
                "snr_csf", "snr_gm", "snr_wm", "snr_total", "snrd_total", "wm2max",
                "summary_bg_mean", "summary_bg_stdv", "summary_fg_stdv",
            ]
            if c in mr_m.columns and c in merged.columns
        ]
        if len(m_feats) >= 6:
            mr_med = mr_m[m_feats].replace([np.inf, -np.inf], np.nan).median()
            X_mr_m = mr_m[m_feats].replace([np.inf, -np.inf], np.nan).fillna(mr_med)
            y_mr_m = (mr_m["score"].astype(int) >= 2).astype(int).to_numpy()
            clean_mr_m = (mr_m["score"].astype(int) == 1).to_numpy()

            lr_m_raw = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))]).fit(X_mr_m.to_numpy(), y_mr_m)
            hgb_m_raw = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42).fit(X_mr_m.to_numpy(), y_mr_m)

            X_u = merged[m_feats].replace([np.inf, -np.inf], np.nan).fillna(mr_med)
            merged["mriqc_raw_pred_LR"] = lr_m_raw.predict(X_u.to_numpy())
            merged["mriqc_raw_pred_HGB"] = hgb_m_raw.predict(X_u.to_numpy())

            mr_src = X_mr_m.copy()
            mr_src["site"] = "MRART_Prisma"
            u_tgt = X_u.copy()
            u_tgt["site"] = merged["site"].astype(str).to_numpy()
            cal_u = np.zeros(len(merged), dtype=bool)
            for _st, idxs in merged.groupby("site").groups.items():
                k = min(5, max(3, len(idxs) // 2))
                cal_u[merged.loc[list(idxs), "wmh_vol_cm3"].nsmallest(k).index] = True

            tr_mz, te_mz = transfer_normative_zscores(
                source_df=mr_src, target_df=u_tgt, feature_cols=m_feats, site_col="site",
                source_fit_mask=clean_mr_m, target_cal_mask=cal_u, min_scale_n=5,
            )
            Z_tr_m = np.nan_to_num(tr_mz[m_feats].to_numpy(dtype=np.float64), nan=0.0)
            Z_te_m = np.nan_to_num(te_mz[m_feats].to_numpy(dtype=np.float64), nan=0.0)
            lr_mz = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))]).fit(Z_tr_m, y_mr_m)
            hgb_mz = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42).fit(Z_tr_m, y_mr_m)
            merged["mriqc_wblr_pred_LR"] = lr_mz.predict(Z_te_m)
            merged["mriqc_wblr_pred_HGB"] = hgb_mz.predict(Z_te_m)
            merged["mriqc_wblr_prob_LR"] = lr_mz.predict_proba(Z_te_m)[:, 1]
            merged.to_csv(OUT_DIR / "mriqc_unseen_audit_merged.tsv", sep="\t", index=False)

            for st, g in merged.groupby("site"):
                cjv_rho, _ = stats.spearmanr(g["wmh_vol_cm3"], g["cjv"])
                p_rho, _ = stats.spearmanr(g["wmh_vol_cm3"], g["mriqc_wblr_prob_LR"])
                mriqc_qc_by_scanner[str(st)] = {
                    "n_completed": int(len(g)),
                    "mriqc_mean_cjv": round(float(g["cjv"].mean()), 4),
                    "mriqc_mean_fwhm_avg": round(float(g["fwhm_avg"].mean()), 4),
                    "mriqc_cjv_vs_wmh_rho": round(float(cjv_rho), 4) if np.isfinite(cjv_rho) else None,
                    "mriqc_raw_fpr_LR": round(float(g["mriqc_raw_pred_LR"].mean()), 4),
                    "mriqc_raw_fpr_HGB": round(float(g["mriqc_raw_pred_HGB"].mean()), 4),
                    "mriqc_wblr_fpr_LR": round(float(g["mriqc_wblr_pred_LR"].mean()), 4),
                    "mriqc_wblr_fpr_HGB": round(float(g["mriqc_wblr_pred_HGB"].mean()), 4),
                    "mriqc_wblr_prob_vs_wmh_rho": round(float(p_rho), 4) if np.isfinite(p_rho) else None,
                }

    return {
        "status": "ok",
        "n_attempted": int(len(sel_df)),
        "n_completed": int(len(merged)),
        "failed_scans": failed_subs,
        "ghibli_vs_mriqc_spearman": parity,
        "by_scanner": mriqc_qc_by_scanner,
    }


def _worker_wmh_subject(job: dict[str, Any]) -> list[dict[str, Any]]:
    sdir = Path(job["sdir"])
    mask_p = sdir / "wmh.nii.gz"
    m_data, _, m_zooms = _load_ras(mask_p)
    wmh_bool = np.round(m_data).astype(np.int16) == 1
    wmh_cm3 = round(float(wmh_bool.sum()) * float(m_zooms[0] * m_zooms[1] * m_zooms[2]) / 1000.0, 4)

    # Also measure multi-contrast physics on pre/T1 + pre/FLAIR (exact aligned voxel grid)
    phys_t1_ratio = np.nan
    phys_fl_ratio = np.nan
    pre_t1 = sdir / "pre" / "T1.nii.gz"
    pre_fl = sdir / "pre" / "FLAIR.nii.gz"
    if int(wmh_bool.sum()) >= 5 and pre_t1.exists() and pre_fl.exists():
        for mod, pth in [("T1w", pre_t1), ("FLAIR", pre_fl)]:
            try:
                v, aff, _ = _load_ras(pth)
                if v.shape == wmh_bool.shape:
                    icv, _, _ = _resolve_icv_mask(v, aff, modality=mod, icv_mask=None, device="cpu")
                    healthy = icv & (~wmh_bool)
                    bias, _, _ = _estimate_n4_bias_field(v, healthy)
                    vc = (v.astype(np.float64) / np.maximum(bias, 1e-3)).astype(np.float32)
                    _, _, wm_v = _segment_icv_tissues(vc, healthy, modality=mod)
                    wm_m = max(float(np.median(wm_v)), 1e-5) if wm_v.size > 0 else 1.0
                    ratio = round(float(np.median(vc[wmh_bool]) / wm_m), 4)
                    if mod == "T1w":
                        phys_t1_ratio = ratio
                    else:
                        phys_fl_ratio = ratio
            except Exception:
                pass

    rows: list[dict[str, Any]] = []
    for mod, fname in [("T1w", "3DT1.nii.gz"), ("FLAIR", "FLAIR.nii.gz")]:
        scan_p = sdir / "orig" / fname
        if not scan_p.exists():
            continue
        t0 = time.time()
        row: dict[str, Any] = {
            "split": job["split"],
            "site": job["site"],
            "is_unseen_scanner": int(job["site"] in ("Amsterdam_GE1T5", "Amsterdam_PhilipsPETMR")),
            "subject": job["subject"],
            "modality": mod,
            "wmh_vol_cm3": wmh_cm3,
            "phys_t1_ratio_wm": phys_t1_ratio,
            "phys_flair_ratio_wm": phys_fl_ratio,
            "scan_path": str(scan_p),
        }
        try:
            v, aff, zooms = _load_ras(scan_p)
            icv, _, _ = _resolve_icv_mask(v, aff, modality=mod, icv_mask=None, device="cpu")
            iqms = extract_structural_iqms(v, zooms=zooms, affine=aff, modality=mod, icv_mask=icv, device="cpu")
            for k, val in iqms.items():
                row[f"iqm_{k}"] = float(val)
            if mod == "T1w":
                vols = extract_structural_volumetrics(v, zooms=zooms, affine=aff, modality="T1w", icv_mask=icv, device="cpu")
                for k, val in vols.items():
                    row[f"vol_{k}"] = float(val)
            row["status"] = "ok"
        except Exception as e:
            row["status"] = f"error: {e}"
        row["elapsed_s"] = round(time.time() - t0, 2)
        rows.append(row)
    return rows


def _eta2(vals: np.ndarray, sites: np.ndarray) -> float:
    y = np.asarray(vals, dtype=np.float64)
    s = np.asarray(sites, dtype=str)
    m = np.isfinite(y)
    y, s = y[m], s[m]
    if len(y) < 4 or len(np.unique(s)) < 2:
        return 0.0
    grand = float(np.mean(y))
    ss_tot = float(np.sum((y - grand) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_b = sum(float(np.sum(s == k)) * (float(np.mean(y[s == k])) - grand) ** 2 for k in np.unique(s))
    return float(ss_b / ss_tot)


def _site_rf_auc(X: np.ndarray, sites: np.ndarray) -> float:
    y = pd.Categorical(sites).codes
    min_cnt = int(pd.Series(y).value_counts().min())
    n_splits = min(5, max(2, min_cnt))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    rf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42, n_jobs=4)
    return float(np.mean(cross_val_score(rf, X, y, cv=cv, scoring="roc_auc_ovr")))


def main() -> None:
    ap = argparse.ArgumentParser(description="5-Scanner WMH 2017 unseen-site transfer audit.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--run-mriqc", action="store_true", help="Run official MRIQC 24.0.2 on all 20 unseen-scanner T1w scans.")
    ap.add_argument("--mriqc-nprocs", type=int, default=6)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_tsv = OUT_DIR / "wmh_5scanner_all_iqms.tsv"
    masked_cache_tsv = OUT_DIR / "wmh_5scanner_masked_iqms.tsv"

    # Discover all training + test subjects
    jobs: list[dict[str, Any]] = []
    for split in ("training", "test"):
        sp_dir = WMH_ROOT / split
        if not sp_dir.exists():
            continue
        for mask_p in sorted(sp_dir.rglob("wmh.nii.gz")):
            sdir = mask_p.parent
            rel_parts = sdir.relative_to(WMH_ROOT).parts
            site = _normalize_site_name(rel_parts)
            sub_id = f"{split}_{site}_{sdir.name}"
            jobs.append({"split": split, "site": site, "subject": sub_id, "sdir": str(sdir)})

    print(f"Discovered {len(jobs)} total WMH 2017 subjects across splits/sites.", flush=True)
    if cache_tsv.exists() and len(pd.read_csv(cache_tsv, sep="\t")) >= len(jobs) * 2 - 4:
        print(f"Reusing cached {cache_tsv}", flush=True)
        df = pd.read_csv(cache_tsv, sep="\t")
    else:
        t0 = time.time()
        rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_wmh_subject, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                rows.extend(fut.result())
                if idx % 20 == 0 or idx == len(jobs):
                    print(f"  Processed {idx}/{len(jobs)} subjects ({len(rows)} scans, {time.time()-t0:.0f}s)", flush=True)
        df = pd.DataFrame(rows)
        df.to_csv(cache_tsv, sep="\t", index=False)

    df_ok = df[df["status"] == "ok"].copy()
    df_ok["log_wmh_vol"] = np.log1p(df_ok["wmh_vol_cm3"].fillna(0.0).to_numpy(dtype=np.float64))

    # Extract (or reuse) lesion-masked (`exclude_mask`) IQMs across all 170 subjects (340 scans)
    if masked_cache_tsv.exists() and len(pd.read_csv(masked_cache_tsv, sep="\t")) >= len(jobs) * 2 - 4:
        print(f"Reusing cached lesion-masked IQMs: {masked_cache_tsv}", flush=True)
        df_m = pd.read_csv(masked_cache_tsv, sep="\t")
    else:
        print(f"Extracting lesion-masked (`exclude_mask`) IQMs for {len(jobs)} WMH subjects...", flush=True)
        t0_m = time.time()
        m_rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_wmh_subject_masked, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                m_rows.extend(fut.result())
                if idx % 20 == 0 or idx == len(jobs):
                    print(
                        f"  Masked {idx}/{len(jobs)} subjects ({len(m_rows)} scans, {time.time()-t0_m:.0f}s)",
                        flush=True,
                    )
        df_m = pd.DataFrame(m_rows)
        df_m.to_csv(masked_cache_tsv, sep="\t", index=False)

    df_m_ok = df_m[df_m["status"] == "ok"].copy()
    df_m_ok["log_wmh_vol"] = np.log1p(df_m_ok["wmh_vol_cm3"].fillna(0.0).to_numpy(dtype=np.float64))

    # 1. Cross-field-strength physics summary (1.5T vs 3T vs PET/MR)
    t1_all = df_ok[df_ok["modality"] == "T1w"].copy().reset_index(drop=True)
    physics_by_scanner: dict[str, Any] = {}
    for site, g in t1_all.groupby("site"):
        physics_by_scanner[str(site)] = {
            "n_total": int(len(g)),
            "n_train": int((g["split"] == "training").sum()),
            "n_test": int((g["split"] == "test").sum()),
            "is_unseen_scanner": bool(g["is_unseen_scanner"].iloc[0]),
            "wmh_vol_median_cm3": round(float(g["wmh_vol_cm3"].median()), 2),
            "phys_t1_ratio_wm_median": round(float(g["phys_t1_ratio_wm"].dropna().median()), 4),
            "phys_flair_ratio_wm_median": round(float(g["phys_flair_ratio_wm"].dropna().median()), 4),
            "mean_cjv": round(float(g["iqm_cjv"].mean()), 4),
            "mean_inu_range": round(float(g["iqm_inu_range"].mean()), 4),
            "mean_fwhm_avg": round(float(g["iqm_fwhm_avg"].mean()), 4),
        }

    # 2. 5-Scanner Pooled Harmonization (T1w & FLAIR, n = 170)
    pooled_harm: dict[str, Any] = {}
    for mod in ("T1w", "FLAIR"):
        sub = df_ok[df_ok["modality"] == mod].copy().reset_index(drop=True)
        feats = [c for c in QC_IQM_FEATURES if c in sub.columns and sub[c].std() > 1e-8]
        X_raw = sub[feats].replace([np.inf, -np.inf], np.nan)
        X_raw = X_raw.fillna(X_raw.median())
        sites = sub["site"].astype(str).to_numpy()
        df_in = pd.concat([X_raw, sub[["site", "log_wmh_vol"]]], axis=1)

        methods = {
            "Raw": X_raw,
            "ComBat_NoCov": harmonize_combat(df_in, feats, site_col="site")[feats],
            "ComBat_WMH": harmonize_combat(df_in, feats, site_col="site", covar_cols=["log_wmh_vol"])[feats],
            "CovBat_WMH": harmonize_covbat(df_in, feats, site_col="site", covar_cols=["log_wmh_vol"])[feats],
            "WBLR_WMH": harmonize_pcntoolkit(
                df_in, feats, site_col="site", covar_cols=["log_wmh_vol"], return_zscores=True
            )[feats],
        }
        m_res = {}
        for mname, mdf in methods.items():
            Xm = np.nan_to_num(mdf.to_numpy(dtype=np.float64), nan=0.0)
            eta2s = [_eta2(Xm[:, j], sites) for j in range(Xm.shape[1])]
            auc = _site_rf_auc(Xm, sites)
            cjv_rho, _ = stats.spearmanr(mdf["iqm_cjv"].to_numpy(), sub["log_wmh_vol"].to_numpy())
            inu_rho, _ = stats.spearmanr(mdf["iqm_inu_range"].to_numpy(), sub["log_wmh_vol"].to_numpy())
            m_res[mname] = {
                "mean_site_eta2": round(float(np.mean(eta2s)), 4),
                "max_site_eta2": round(float(np.max(eta2s)), 4),
                "site_rf_auc_ovr": round(auc, 4),
                "cjv_wmh_rho": round(float(cjv_rho), 4) if np.isfinite(cjv_rho) else None,
                "inu_wmh_rho": round(float(inu_rho), 4) if np.isfinite(inu_rho) else None,
            }
        pooled_harm[mod] = {"n": int(len(sub)), "n_scanners": int(sub["site"].nunique()), "methods": m_res}

    # 3. Strict 3-Training-Scanner -> 5-Test-Scanner (incl. 2 Unseen Scanners: GE 1.5T & Philips PET/MR)
    #    Mode B W-BLR Transfer: Unconditioned vs WMH-Conditioned
    transfer_3to5: dict[str, Any] = {}
    for mod in ("T1w", "FLAIR"):
        sub = df_ok[df_ok["modality"] == mod].copy().reset_index(drop=True)
        feats = [c for c in QC_IQM_FEATURES if c in sub.columns and sub[c].std() > 1e-8]
        tr = sub[sub["split"] == "training"].copy().reset_index(drop=True)
        te = sub[sub["split"] == "test"].copy().reset_index(drop=True)
        meds = tr[feats].replace([np.inf, -np.inf], np.nan).median()
        tr_in = tr[feats].replace([np.inf, -np.inf], np.nan).fillna(meds).copy()
        tr_in["site"] = tr["site"].astype(str).to_numpy()
        tr_in["log_wmh_vol"] = tr["log_wmh_vol"].to_numpy()

        te_in = te[feats].replace([np.inf, -np.inf], np.nan).fillna(meds).copy()
        te_in["site"] = te["site"].astype(str).to_numpy()
        te_in["log_wmh_vol"] = te["log_wmh_vol"].to_numpy()

        # Calibrate Mode B transfer on 5 lowest-WMH scans per test scanner (strictly held-out remaining evaluated)
        cal_mask = np.zeros(len(te_in), dtype=bool)
        for _st, idxs in te_in.groupby("site").groups.items():
            s_idx = list(idxs)
            k = min(5, max(4, len(s_idx) // 2))
            low_i = te_in.loc[s_idx, "log_wmh_vol"].nsmallest(k).index
            cal_mask[low_i] = True

        _, te_z_nocov = transfer_normative_zscores(
            source_df=tr_in, target_df=te_in, feature_cols=feats, site_col="site",
            target_cal_mask=cal_mask, min_scale_n=5,
        )
        _, te_z_wmh = transfer_normative_zscores(
            source_df=tr_in, target_df=te_in, feature_cols=feats, site_col="site",
            covar_cols=["log_wmh_vol"], target_cal_mask=cal_mask, min_scale_n=5,
        )

        # Evaluate strictly on NON-calibration held-out test scans across all 5 scanners AND unseen 2 scanners!
        eval_m = ~cal_mask
        unseen_m = eval_m & (te["is_unseen_scanner"].to_numpy() == 1)
        eval_res = {}
        for tag, mat in [
            ("Raw_Test", te_in[feats].to_numpy(dtype=np.float64)),
            ("ModeB_WBLR_NoCov", np.nan_to_num(te_z_nocov[feats].to_numpy(dtype=np.float64), nan=0.0)),
            ("ModeB_WBLR_WMH", np.nan_to_num(te_z_wmh[feats].to_numpy(dtype=np.float64), nan=0.0)),
        ]:
            sites_ev = te["site"].to_numpy()[eval_m]
            eta2_5 = float(np.mean([_eta2(mat[eval_m, j], sites_ev) for j in range(mat.shape[1])]))
            auc_5 = _site_rf_auc(mat[eval_m], sites_ev)
            cjv_idx = feats.index("iqm_cjv")
            rho_all, _ = stats.spearmanr(mat[eval_m, cjv_idx], te["log_wmh_vol"].to_numpy()[eval_m])
            rho_unseen, _ = stats.spearmanr(mat[unseen_m, cjv_idx], te["log_wmh_vol"].to_numpy()[unseen_m])
            # Mean absolute Z-deviation on unseen scanners (GE 1.5T & Philips PET/MR)
            eval_res[tag] = {
                "n_heldout_eval": int(eval_m.sum()),
                "n_unseen_eval": int(unseen_m.sum()),
                "mean_site_eta2_5scanners": round(eta2_5, 4),
                "site_rf_auc_5scanners": round(auc_5, 4),
                "heldout_cjv_wmh_rho": round(float(rho_all), 4) if np.isfinite(rho_all) else None,
                "unseen_1p5T_PETMR_cjv_wmh_rho": round(float(rho_unseen), 4) if np.isfinite(rho_unseen) else None,
            }
        transfer_3to5[mod] = eval_res

    # 4. Frozen MR-ART QC Transfer onto ALL 5 WMH 2017 Scanners (Raw vs Mode B W-BLR)
    mrart_iqms = pd.read_csv(MRART_CACHED_IQMS, sep="\t")
    mrart_sc = pd.read_csv(MRART_SCORES, sep="\t")
    id_c = "scan_id" if "scan_id" in mrart_iqms.columns else "bids_name"
    mr = mrart_iqms.merge(mrart_sc, left_on=id_c, right_on="bids_name", how="inner")
    ren = {c: f"iqm_{c}" for c in mr.columns if not c.startswith("iqm_") and f"iqm_{c}" in QC_IQM_FEATURES}
    if ren:
        mr = mr.rename(columns=ren)
    mr_meds = mr[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).median()
    X_mr = mr[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(mr_meds)
    y_mr = (mr["score"].astype(int) >= 2).astype(int).to_numpy()
    clean_mr = (mr["score"].astype(int) == 1).to_numpy()

    lr_raw = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))]).fit(X_mr.to_numpy(), y_mr)
    hgb_raw = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42).fit(X_mr.to_numpy(), y_mr)

    X_t1 = t1_all[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(mr_meds)
    t1_all["raw_pred_LR"] = lr_raw.predict(X_t1.to_numpy())
    t1_all["raw_pred_HGB"] = hgb_raw.predict(X_t1.to_numpy())

    mr_src = X_mr.copy()
    mr_src["site"] = "MRART_Prisma"
    tgt_t1 = X_t1.copy()
    tgt_t1["site"] = t1_all["site"].astype(str).to_numpy()
    cal_t1 = np.zeros(len(t1_all), dtype=bool)
    for _st, idxs in t1_all.groupby("site").groups.items():
        k = min(6, max(4, len(idxs) // 2))
        cal_t1[t1_all.loc[list(idxs), "wmh_vol_cm3"].nsmallest(k).index] = True

    tr_z, te_z = transfer_normative_zscores(
        source_df=mr_src, target_df=tgt_t1, feature_cols=QC_IQM_FEATURES, site_col="site",
        source_fit_mask=clean_mr, target_cal_mask=cal_t1, min_scale_n=5,
    )
    Z_tr = np.nan_to_num(tr_z[QC_IQM_FEATURES].to_numpy(dtype=np.float64), nan=0.0)
    Z_te = np.nan_to_num(te_z[QC_IQM_FEATURES].to_numpy(dtype=np.float64), nan=0.0)
    lr_z = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))]).fit(Z_tr, y_mr)
    hgb_z = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42).fit(Z_tr, y_mr)
    t1_all["wblr_pred_LR"] = lr_z.predict(Z_te)
    t1_all["wblr_pred_HGB"] = hgb_z.predict(Z_te)
    t1_all["wblr_prob_LR"] = lr_z.predict_proba(Z_te)[:, 1]

    qc_by_scanner = {}
    for site, g in t1_all.groupby("site"):
        rho_p, _ = stats.spearmanr(g["wmh_vol_cm3"], g["wblr_prob_LR"])
        qc_by_scanner[str(site)] = {
            "n": int(len(g)),
            "is_unseen_scanner": bool(g["is_unseen_scanner"].iloc[0]),
            "raw_fpr_LR": round(float(g["raw_pred_LR"].mean()), 4),
            "raw_fpr_HGB": round(float(g["raw_pred_HGB"].mean()), 4),
            "wblr_fpr_LR": round(float(g["wblr_pred_LR"].mean()), 4),
            "wblr_fpr_HGB": round(float(g["wblr_pred_HGB"].mean()), 4),
            "wmh_vol_vs_wblr_prob_rho": round(float(rho_p), 4) if np.isfinite(rho_p) else None,
        }

    # 5. Lesion-Masked (`exclude_mask`) Real 5-Scanner Comparison (Pooled + 3->5 Transfer + MR-ART QC)
    t1_masked = df_m_ok[df_m_ok["modality"] == "T1w"].copy().reset_index(drop=True)
    # Align subject order with t1_all
    t1_pair = t1_all[["subject", "site", "split", "is_unseen_scanner", "wmh_vol_cm3", "log_wmh_vol", "iqm_cjv", "iqm_inu_range", "wblr_pred_LR", "wblr_pred_HGB", "wblr_prob_LR"]].merge(
        t1_masked[["subject", "mask_map_method", "mask_align_corr", "mask_mapped_cm3", *QC_IQM_FEATURES]],
        on="subject",
        how="inner",
        suffixes=("_unmasked", ""),
    )

    X_t1_m = t1_pair[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(mr_meds)
    tgt_t1_m = X_t1_m.copy()
    tgt_t1_m["site"] = t1_pair["site"].astype(str).to_numpy()
    cal_t1_m = np.zeros(len(t1_pair), dtype=bool)
    for _st, idxs in t1_pair.groupby("site").groups.items():
        k = min(6, max(4, len(idxs) // 2))
        cal_t1_m[t1_pair.loc[list(idxs), "wmh_vol_cm3"].nsmallest(k).index] = True

    tr_zm, te_zm = transfer_normative_zscores(
        source_df=mr_src, target_df=tgt_t1_m, feature_cols=QC_IQM_FEATURES, site_col="site",
        source_fit_mask=clean_mr, target_cal_mask=cal_t1_m, min_scale_n=5,
    )
    Z_tr_m = np.nan_to_num(tr_zm[QC_IQM_FEATURES].to_numpy(dtype=np.float64), nan=0.0)
    Z_te_m = np.nan_to_num(te_zm[QC_IQM_FEATURES].to_numpy(dtype=np.float64), nan=0.0)
    lr_zm = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))]).fit(Z_tr_m, y_mr)
    hgb_zm = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42).fit(Z_tr_m, y_mr)
    t1_pair["masked_wblr_pred_LR"] = lr_zm.predict(Z_te_m)
    t1_pair["masked_wblr_pred_HGB"] = hgb_zm.predict(Z_te_m)
    t1_pair["masked_wblr_prob_LR"] = lr_zm.predict_proba(Z_te_m)[:, 1]

    # Pooled & per-scanner Unmasked vs Lesion-Masked comparison
    rho_cjv_u, _ = stats.spearmanr(t1_pair["wmh_vol_cm3"], t1_pair["iqm_cjv_unmasked"])
    rho_cjv_m, _ = stats.spearmanr(t1_pair["wmh_vol_cm3"], t1_pair["iqm_cjv"])
    rho_prob_u, _ = stats.spearmanr(t1_pair["wmh_vol_cm3"], t1_pair["wblr_prob_LR"])
    rho_prob_m, _ = stats.spearmanr(t1_pair["wmh_vol_cm3"], t1_pair["masked_wblr_prob_LR"])

    # Also evaluate strict 3->5 unseen-scanner transfer on lesion-masked T1w & FLAIR
    masked_transfer_3to5: dict[str, Any] = {}
    for mod in ("T1w", "FLAIR"):
        sub_m = df_m_ok[df_m_ok["modality"] == mod].copy().reset_index(drop=True)
        feats_m = [c for c in QC_IQM_FEATURES if c in sub_m.columns and sub_m[c].std() > 1e-8]
        tr_m = sub_m[sub_m["split"] == "training"].copy().reset_index(drop=True)
        te_m = sub_m[sub_m["split"] == "test"].copy().reset_index(drop=True)
        meds_m = tr_m[feats_m].replace([np.inf, -np.inf], np.nan).median()
        tr_in_m = tr_m[feats_m].replace([np.inf, -np.inf], np.nan).fillna(meds_m).copy()
        tr_in_m["site"] = tr_m["site"].astype(str).to_numpy()
        te_in_m = te_m[feats_m].replace([np.inf, -np.inf], np.nan).fillna(meds_m).copy()
        te_in_m["site"] = te_m["site"].astype(str).to_numpy()
        te_in_m["log_wmh_vol"] = te_m["log_wmh_vol"].to_numpy()

        cal_m = np.zeros(len(te_in_m), dtype=bool)
        for _st, idxs in te_in_m.groupby("site").groups.items():
            k = min(5, max(4, len(idxs) // 2))
            cal_m[te_in_m.loc[list(idxs), "log_wmh_vol"].nsmallest(k).index] = True

        _, te_z_masked_nocov = transfer_normative_zscores(
            source_df=tr_in_m, target_df=te_in_m, feature_cols=feats_m, site_col="site",
            target_cal_mask=cal_m, min_scale_n=5,
        )
        eval_mm = ~cal_m
        unseen_mm = eval_mm & (te_m["is_unseen_scanner"].to_numpy() == 1)
        mat_m = np.nan_to_num(te_z_masked_nocov[feats_m].to_numpy(dtype=np.float64), nan=0.0)
        sites_evm = te_m["site"].to_numpy()[eval_mm]
        cjv_idx_m = feats_m.index("iqm_cjv")
        rho_all_m, _ = stats.spearmanr(mat_m[eval_mm, cjv_idx_m], te_m["log_wmh_vol"].to_numpy()[eval_mm])
        rho_uns_m, _ = stats.spearmanr(mat_m[unseen_mm, cjv_idx_m], te_m["log_wmh_vol"].to_numpy()[unseen_mm])
        masked_transfer_3to5[mod] = {
            "n_heldout_eval": int(eval_mm.sum()),
            "n_unseen_eval": int(unseen_mm.sum()),
            "mean_site_eta2_5scanners": round(
                float(np.mean([_eta2(mat_m[eval_mm, j], sites_evm) for j in range(mat_m.shape[1])])), 4
            ),
            "site_rf_auc_5scanners": round(_site_rf_auc(mat_m[eval_mm], sites_evm), 4),
            "heldout_cjv_wmh_rho": round(float(rho_all_m), 4) if np.isfinite(rho_all_m) else None,
            "unseen_1p5T_PETMR_cjv_wmh_rho": round(float(rho_uns_m), 4) if np.isfinite(rho_uns_m) else None,
        }

    masked_qc_by_scanner: dict[str, Any] = {}
    for site, g in t1_pair.groupby("site"):
        r_u, _ = stats.spearmanr(g["wmh_vol_cm3"], g["wblr_prob_LR"])
        r_m, _ = stats.spearmanr(g["wmh_vol_cm3"], g["masked_wblr_prob_LR"])
        rc_u, _ = stats.spearmanr(g["wmh_vol_cm3"], g["iqm_cjv_unmasked"])
        rc_m, _ = stats.spearmanr(g["wmh_vol_cm3"], g["iqm_cjv"])
        masked_qc_by_scanner[str(site)] = {
            "n": int(len(g)),
            "is_unseen_scanner": bool(g["is_unseen_scanner"].iloc[0]),
            "unmasked_cjv_wmh_rho": round(float(rc_u), 4) if np.isfinite(rc_u) else None,
            "masked_cjv_wmh_rho": round(float(rc_m), 4) if np.isfinite(rc_m) else None,
            "unmasked_wblr_fpr_LR": round(float(g["wblr_pred_LR"].mean()), 4),
            "masked_wblr_fpr_LR": round(float(g["masked_wblr_pred_LR"].mean()), 4),
            "unmasked_wblr_fpr_HGB": round(float(g["wblr_pred_HGB"].mean()), 4),
            "masked_wblr_fpr_HGB": round(float(g["masked_wblr_pred_HGB"].mean()), 4),
            "unmasked_prob_wmh_rho": round(float(r_u), 4) if np.isfinite(r_u) else None,
            "masked_prob_wmh_rho": round(float(r_m), 4) if np.isfinite(r_m) else None,
        }

    vol_ratio = (t1_pair["mask_mapped_cm3"] / np.maximum(t1_pair["wmh_vol_cm3"], 1e-4)).to_numpy()
    lesion_masking_audit: dict[str, Any] = {
        "n_paired_t1w": int(len(t1_pair)),
        "mask_mapping_summary": {
            "method_counts": {str(k): int(v) for k, v in t1_pair["mask_map_method"].value_counts().items()},
            "median_pre_t1_align_corr": round(float(t1_pair["mask_align_corr"].dropna().median()), 4),
            "median_volume_retention_ratio": round(float(np.nanmedian(vol_ratio)), 4),
        },
        "pooled_t1w": {
            "unmasked_cjv_wmh_rho": round(float(rho_cjv_u), 4),
            "masked_cjv_wmh_rho": round(float(rho_cjv_m), 4),
            "unmasked_wblr_prob_wmh_rho": round(float(rho_prob_u), 4),
            "masked_wblr_prob_wmh_rho": round(float(rho_prob_m), 4),
            "unmasked_wblr_fpr_LR": round(float(t1_pair["wblr_pred_LR"].mean()), 4),
            "masked_wblr_fpr_LR": round(float(t1_pair["masked_wblr_pred_LR"].mean()), 4),
            "unmasked_wblr_fpr_HGB": round(float(t1_pair["wblr_pred_HGB"].mean()), 4),
            "masked_wblr_fpr_HGB": round(float(t1_pair["masked_wblr_pred_HGB"].mean()), 4),
        },
        "modeb_3to5_transfer_masked_nocov": masked_transfer_3to5,
        "by_scanner": masked_qc_by_scanner,
    }

    # 6. Official Containerized MRIQC 24.0.2 Audit on ALL 20 Unseen-Scanner T1w Scans
    mriqc_unseen_audit: dict[str, Any] = {"status": "not_requested"}
    if args.run_mriqc or (OUT_DIR / "mriqc_unseen_out" / "group_T1w.tsv").exists():
        print("[MRIQC 24.0.2] Auditing all 20 unseen-scanner WMH 2017 T1w scans (GE 1.5T & Philips PET/MR)...", flush=True)
        mriqc_unseen_audit = _run_unseen_mriqc_audit(t1_all, t1_masked, nprocs=args.mriqc_nprocs)

    # Plot 4-panel figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10.5), constrained_layout=True)

    # Panel A: Cross-field-strength WMH contrast physics (1.5T vs 3T vs PET/MR)
    ax = axes[0, 0]
    sc_order = ["Utrecht_Philips3T", "Singapore_Siemens3T", "Amsterdam_GE3T", "Amsterdam_GE1T5", "Amsterdam_PhilipsPETMR"]
    sc_present = [s for s in sc_order if s in physics_by_scanner]
    x = np.arange(len(sc_present))
    w = 0.34
    ax.bar(x - w / 2, [physics_by_scanner[s]["phys_t1_ratio_wm_median"] for s in sc_present], width=w, color="#2563eb", label="T1w / NAWM")
    ax.bar(x + w / 2, [physics_by_scanner[s]["phys_flair_ratio_wm_median"] for s in sc_present], width=w, color="#dc2626", label="FLAIR / NAWM")
    ax.axhline(1.0, color="#111827", linestyle="--", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in sc_present], fontsize=8)
    ax.set_ylabel("Median WMH / NAWM Intensity Ratio")
    ax.set_title("A. WMH Non-Monotone Contrast Physics Across 1.5T, 3T & PET/MR")
    ax.legend(fontsize=8.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: 5-Scanner Pooled Harmonization (T1w & FLAIR Site RF AUC)
    ax = axes[0, 1]
    mnames = list(pooled_harm["T1w"]["methods"].keys())
    xm = np.arange(len(mnames))
    ax.bar(xm - 0.18, [pooled_harm["T1w"]["methods"][m]["site_rf_auc_ovr"] for m in mnames], width=0.35, color="#2563eb", label="T1w (n=170, 5 scanners)")
    ax.bar(xm + 0.18, [pooled_harm["FLAIR"]["methods"][m]["site_rf_auc_ovr"] for m in mnames], width=0.35, color="#dc2626", label="FLAIR (n=170, 5 scanners)")
    ax.axhline(0.5, color="#111827", linestyle="--", linewidth=1.0)
    ax.set_xticks(xm)
    ax.set_xticklabels(mnames, rotation=20, ha="right", fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("5-Scanner Site RF AUC (OvR)")
    ax.set_title("B. Pooled 5-Scanner Harmonization (Incl. 1.5T & PET/MR)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Strict 3-Training -> 5-Test (2 Unseen Scanners) Mode B Transfer
    ax = axes[1, 0]
    tags = ["Raw_Test", "ModeB_WBLR_NoCov", "ModeB_WBLR_WMH"]
    xt = np.arange(len(tags))
    ax.bar(xt - 0.18, [transfer_3to5["T1w"][t]["site_rf_auc_5scanners"] for t in tags], width=0.35, color="#1d4ed8", label="T1w Held-Out Site AUC")
    ax.bar(xt + 0.18, [transfer_3to5["FLAIR"][t]["site_rf_auc_5scanners"] for t in tags], width=0.35, color="#b91c1c", label="FLAIR Held-Out Site AUC")
    ax.axhline(0.5, color="#111827", linestyle="--", linewidth=1.0)
    ax.set_xticks(xt)
    ax.set_xticklabels(tags, fontsize=8.5)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Held-Out Test Site RF AUC (5 Scanners)")
    ax.set_title("C. Strict 3-Scanner -> 5-Scanner (2 Unseen) Mode B W-BLR Transfer")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: MR-ART QC Transfer FPR across all 5 real scanners (incl. unseen 1.5T & PET/MR)
    ax = axes[1, 1]
    ax.bar(x - 0.18, [qc_by_scanner[s]["raw_fpr_HGB"] * 100.0 for s in sc_present], width=0.35, color="#f97316", label="Raw MR-ART HGB FPR (%)")
    ax.bar(x + 0.18, [qc_by_scanner[s]["wblr_fpr_HGB"] * 100.0 for s in sc_present], width=0.35, color="#059669", label="Mode B W-BLR HGB FPR (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([s.replace("_", "\n") for s in sc_present], fontsize=8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Artifact Flag Rate (% Pred >= 2)")
    ax.set_title("D. Zero-Shot MR-ART QC Transfer Across 5 Clinical WMH Scanners")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig_path = OUT_DIR / "fig1_wmh_5scanner_transfer.png"
    fig.savefig(fig_path, dpi=180)
    plt.close(fig)

    # Plot Figure 2: Real 5-Scanner Unmasked vs Lesion-Masked QC & Unseen-Scanner MRIQC 24.0.2
    fig2, axes2 = plt.subplots(1, 3, figsize=(16.5, 5.0), constrained_layout=True)

    # Panel A: Per-scanner WMH vol <-> CJV Spearman rho (Unmasked vs Lesion-Masked)
    ax2 = axes2[0]
    ax2.bar(x - 0.18, [masked_qc_by_scanner[s]["unmasked_cjv_wmh_rho"] or 0.0 for s in sc_present], width=0.35, color="#dc2626", label="Unmasked T1w CJV")
    ax2.bar(x + 0.18, [masked_qc_by_scanner[s]["masked_cjv_wmh_rho"] or 0.0 for s in sc_present], width=0.35, color="#059669", label="Lesion-Masked (`exclude_mask`)")
    ax2.axhline(0.0, color="#111827", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace("_", "\n") for s in sc_present], fontsize=7.8)
    ax2.set_ylabel("Spearman ρ (WMH Vol vs. T1w CJV)")
    ax2.set_title("A. Real 5-Scanner CJV Selection Bias")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    # Panel B: Per-scanner Mode B W-BLR LR Prob <-> WMH Vol rho (Unmasked vs Lesion-Masked)
    ax2 = axes2[1]
    ax2.bar(x - 0.18, [masked_qc_by_scanner[s]["unmasked_prob_wmh_rho"] or 0.0 for s in sc_present], width=0.35, color="#f97316", label="Unmasked Mode B W-BLR")
    ax2.bar(x + 0.18, [masked_qc_by_scanner[s]["masked_prob_wmh_rho"] or 0.0 for s in sc_present], width=0.35, color="#2563eb", label="Lesion-Masked Mode B W-BLR")
    ax2.axhline(0.0, color="#111827", linestyle="--", linewidth=0.9)
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace("_", "\n") for s in sc_present], fontsize=7.8)
    ax2.set_ylabel("Spearman ρ (WMH Vol vs. P(Artifact))")
    ax2.set_title("B. Real 5-Scanner QC Probability Bias")
    ax2.legend(fontsize=8)
    ax2.grid(axis="y", alpha=0.25)

    # Panel C: Per-scanner Mode B W-BLR FPR (LR & HGB, Unmasked vs Lesion-Masked)
    ax2 = axes2[2]
    ax2.bar(x - 0.27, [masked_qc_by_scanner[s]["unmasked_wblr_fpr_LR"] * 100.0 for s in sc_present], width=0.18, color="#fca5a5", label="Unmasked LR FPR")
    ax2.bar(x - 0.09, [masked_qc_by_scanner[s]["masked_wblr_fpr_LR"] * 100.0 for s in sc_present], width=0.18, color="#1d4ed8", label="Masked LR FPR")
    ax2.bar(x + 0.09, [masked_qc_by_scanner[s]["unmasked_wblr_fpr_HGB"] * 100.0 for s in sc_present], width=0.18, color="#fdba74", label="Unmasked HGB FPR")
    ax2.bar(x + 0.27, [masked_qc_by_scanner[s]["masked_wblr_fpr_HGB"] * 100.0 for s in sc_present], width=0.18, color="#059669", label="Masked HGB FPR")
    ax2.set_xticks(x)
    ax2.set_xticklabels([s.replace("_", "\n") for s in sc_present], fontsize=7.8)
    ax2.set_ylim(0, 60)
    ax2.set_ylabel("Mode B W-BLR Flag Rate (%)")
    ax2.set_title("C. Unmasked vs. Lesion-Masked FPR (n=170)")
    ax2.legend(fontsize=7.2, ncol=2)
    ax2.grid(axis="y", alpha=0.25)

    fig2_path = OUT_DIR / "fig2_wmh_5scanner_lesion_masking_and_mriqc.png"
    fig2.savefig(fig2_path, dpi=180)
    plt.close(fig2)

    report = {
        "stage": "3A-wmh-5scanner-transfer",
        "n_subjects_total": int(len(t1_all)),
        "n_scans_total": int(len(df_ok)),
        "physics_and_iqms_by_scanner": physics_by_scanner,
        "pooled_5scanner_harmonization": pooled_harm,
        "strict_3to5_unseen_scanner_transfer": transfer_3to5,
        "mrart_qc_transfer_by_scanner": qc_by_scanner,
        "lesion_masked_5scanner_audit": lesion_masking_audit,
        "mriqc_24_unseen_scanner_audit": mriqc_unseen_audit,
        "figure": str(fig_path.relative_to(REPO_ROOT)),
        "figure_lesion_masking": str(fig2_path.relative_to(REPO_ROOT)),
    }
    REF_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved 5-scanner WMH reference JSON: {REF_JSON}", flush=True)
    print(f"Saved figures: {fig_path}, {fig2_path}", flush=True)


if __name__ == "__main__":
    main()
