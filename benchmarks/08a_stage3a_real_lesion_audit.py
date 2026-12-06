#!/usr/bin/env python3
"""Stage 3A Empirical Grounding: Real Multi-Pathology Lesion Physics, QC FPR & Harmonization Audit.

Audits all curated real lesion cohorts staged under `/media/data/qc-studio/data/lesions/`:
  1. ds001226_btc_preop   (Intact pre-op glioma + meningioma + matched controls; T1w + masks + MRIQC)
  2. ds002080_btc_postop  (Intact paired post-op resection + controls; T1w + MRIQC)
  3. ds007045_gbm         (Multi-vendor GBM prior bank: T1/T1ce/T2/FLAIR + BraTS multi-label masks)
  4. episurg              (Intact pre/post-op epilepsy resection + manual cavity masks)
  5. wmh_2017             (Multi-vendor Utrecht/Singapore/Amsterdam intact 3DT1 + FLAIR + manual WMH)
  6. mslesseg             (MSLesSeg RAW intact + MNI152 T1/T2/FLAIR + expert MS masks)
  7. ds004884_arc_stroke  (Intact chronic stroke T1w + T2w + FLAIR + manual lesion masks)
  8. ds004199_bonn_fcd    (Intact 3T Siemens FCD Type II + matched controls; T1w + FLAIR + masks)

Analyses:
  - Part A: Real multi-contrast lesion intensity physics (`ratio_to_wm`, `ratio_to_gm`, `z_vs_wm`,
            non-monotone `T1w` vs `FLAIR`/`T2w` contrast inversion, volume distributions)
  - Part B: Real intact-head blind `ghibli` IQM + volumetric extraction & frozen `MR-ART` QC FPR audit
            (`Raw` vs. Stage 2G Mode B `W-BLR` transfer) + lesion-volume correlations + precomputed
            `ds001226`/`ds002080` MRIQC parity check
  - Part C: Multi-vendor `WMH 2017` harmonization audit (Philips 3T / Siemens 3T / GE 3T)
  - Part D: Optional targeted official containerized `MRIQC 24.0.2` audit (`--run-mriqc`) on 24
            stratified real intact scans across all pathology categories.
"""

from __future__ import annotations

import argparse
import json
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
from scipy import ndimage, stats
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
LESIONS_ROOT = DATA_ROOT / "lesions"
MRART_SCORES = DATA_ROOT / "mrart" / "derivatives" / "scores.tsv"
MRART_CACHED_IQMS = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "ghibli_iqms.tsv"
MRART_CACHED_MERGED = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "merged_alignment.tsv"
MRIQC_SIF = DATA_ROOT / "nipoppy" / "containers" / "mriqc_24.0.2.sif"

OUT_DIR = REPO_ROOT / "benchmark_output" / "08a_stage3a_real_lesion_audit"
REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage3a_real_lesion_audit.json"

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

OFFICIAL_MRIQC_QC_FEATURES = [
    "cjv",
    "cnr",
    "efc",
    "fber",
    "fwhm_avg",
    "inu_med",
    "inu_range",
    "qi_1",
    "qi_2",
    "snr_csf",
    "snr_gm",
    "snr_wm",
    "snr_total",
    "snrd_total",
    "wm2max",
    "summary_bg_mean",
    "summary_bg_stdv",
    "summary_gm_stdv",
    "summary_wm_stdv",
]


def _load_ras(path: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    img = nib.load(str(path))
    data, aff, zooms = canonicalize_to_ras(img)
    if data.ndim == 4:
        data = data[..., 0]
    return np.nan_to_num(data.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), aff, zooms


def _resample_mask_to_target(
    mask_data: np.ndarray,
    mask_aff: np.ndarray,
    target_shape: tuple[int, int, int],
    target_aff: np.ndarray,
) -> np.ndarray:
    """Map integer label mask from mask_aff space onto target_aff grid (nearest neighbor)."""
    if mask_data.shape == target_shape and np.allclose(mask_aff, target_aff, atol=1e-2):
        return np.round(mask_data).astype(np.int16)
    # Map target voxel coordinates -> world -> mask voxel coordinates
    xform = np.linalg.inv(mask_aff) @ target_aff
    res = ndimage.affine_transform(
        mask_data.astype(np.float32),
        matrix=xform[:3, :3],
        offset=xform[:3, 3],
        output_shape=target_shape,
        order=0,
        mode="constant",
        cval=0.0,
    )
    return np.round(res).astype(np.int16)


def _compute_tissue_anchors(
    vol: np.ndarray,
    aff: np.ndarray,
    modality: str,
    lesion_bool: np.ndarray,
    is_skull_stripped: bool = False,
) -> tuple[np.ndarray, dict[str, float], np.ndarray]:
    """Return N4-corrected volume, normal-appearing CSF/GM/WM medians & WM std, and brain mask."""
    if is_skull_stripped:
        brain = vol > float(np.percentile(vol[vol > 0], 1.0)) if np.any(vol > 0) else (vol > 0)
    else:
        brain, _, _ = _resolve_icv_mask(vol, aff, modality=modality, icv_mask=None, device="cpu")

    # Exclude dilated lesion from N4 & tissue segmentation so pathology never biases NAWM/NAGM
    les_excl = ndimage.binary_dilation(lesion_bool, iterations=2) if np.any(lesion_bool) else lesion_bool
    healthy_brain = brain & (~les_excl)
    if int(healthy_brain.sum()) < 200:
        healthy_brain = brain

    bias_arr, _, _ = _estimate_n4_bias_field(vol, healthy_brain)
    v_corr = (vol.astype(np.float64) / np.maximum(bias_arr, 1e-3)).astype(np.float32)

    mod_for_seg = "T1w" if modality == "T1ce" else modality
    csf_vals, gm_vals, wm_vals = _segment_icv_tissues(v_corr, healthy_brain, modality=mod_for_seg)

    anchors = {
        "csf_med": float(np.median(csf_vals)) if csf_vals.size > 0 else 0.0,
        "gm_med": float(np.median(gm_vals)) if gm_vals.size > 0 else 1.0,
        "wm_med": float(np.median(wm_vals)) if wm_vals.size > 0 else 1.0,
        "wm_std": float(np.std(wm_vals)) if wm_vals.size > 10 else 1.0,
        "gm_std": float(np.std(gm_vals)) if gm_vals.size > 10 else 1.0,
    }
    return v_corr, anchors, brain


def _measure_compartment_physics(
    v_corr: np.ndarray,
    anchors: dict[str, float],
    comp_mask: np.ndarray,
    zooms: tuple[float, float, float],
) -> dict[str, float] | None:
    n_vox = int(comp_mask.sum())
    if n_vox < 5:
        return None
    vox_vol_cm3 = float(zooms[0] * zooms[1] * zooms[2]) / 1000.0
    vals = v_corr[comp_mask].astype(np.float64)
    vals = vals[np.isfinite(vals)]
    if vals.size < 5:
        return None
    med = float(np.median(vals))
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    p10 = float(np.percentile(vals, 10.0))
    p90 = float(np.percentile(vals, 90.0))
    wm_med = max(anchors["wm_med"], 1e-5)
    gm_med = max(anchors["gm_med"], 1e-5)
    csf_med = max(anchors["csf_med"], 1e-5)
    wm_std = max(anchors["wm_std"], 1e-5)
    return {
        "n_vox": n_vox,
        "vol_cm3": round(n_vox * vox_vol_cm3, 4),
        "ratio_to_wm": round(med / wm_med, 4),
        "ratio_to_gm": round(med / gm_med, 4),
        "ratio_to_csf": round(med / csf_med, 4),
        "z_vs_wm": round((med - wm_med) / wm_std, 4),
        "p10_to_wm": round(p10 / wm_med, 4),
        "p90_to_wm": round(p90 / wm_med, 4),
        "lesion_cv": round(std / max(abs(mean), 1e-5), 4),
        "gm_to_wm_anchor": round(gm_med / wm_med, 4),
        "csf_to_wm_anchor": round(csf_med / wm_med, 4),
    }


def _worker_physics_job(job: dict[str, Any]) -> list[dict[str, Any]]:
    """Compute multi-contrast intensity physics for one subject/session."""
    rows: list[dict[str, Any]] = []
    try:
        mask_data, mask_aff, _ = _load_ras(Path(job["mask_path"]))
    except Exception as e:
        return [{"cohort": job["cohort"], "subject": job["subject"], "error": f"mask_load: {e}"}]

    label_map: dict[str, list[int]] = job["label_map"]
    is_ss = bool(job.get("is_skull_stripped", False))

    for mod, img_path_str in job["modalities"].items():
        img_path = Path(img_path_str)
        if not img_path.exists():
            continue
        try:
            vol, aff, zooms = _load_ras(img_path)
            res_mask = _resample_mask_to_target(mask_data, mask_aff, vol.shape, aff)
            any_lesion = res_mask > 0
            if int(any_lesion.sum()) < 5:
                continue
            v_corr, anchors, _ = _compute_tissue_anchors(vol, aff, mod, any_lesion, is_skull_stripped=is_ss)

            for comp_name, label_vals in label_map.items():
                if comp_name == "stroke_rim":
                    core = np.isin(res_mask, label_vals)
                    # 2-voxel perilesional gliosis rim around chronic stroke core
                    rim = ndimage.binary_dilation(core, iterations=2) & (~core)
                    comp_mask = rim
                else:
                    comp_mask = np.isin(res_mask, label_vals)
                stats_d = _measure_compartment_physics(v_corr, anchors, comp_mask, zooms)
                if stats_d is None:
                    continue
                rows.append(
                    {
                        "cohort": job["cohort"],
                        "pathology": job["pathology"],
                        "subject": job["subject"],
                        "site": job.get("site", job["cohort"]),
                        "modality": mod,
                        "compartment": comp_name,
                        **stats_d,
                    }
                )
        except Exception as e:
            rows.append(
                {
                    "cohort": job["cohort"],
                    "pathology": job["pathology"],
                    "subject": job["subject"],
                    "modality": mod,
                    "error": str(e),
                }
            )
    return rows


def _worker_iqm_job(job: dict[str, Any]) -> dict[str, Any]:
    """Extract blind ghibli IQMs + volumetrics (+ lesion volume if mask exists) on one intact scan."""
    t0 = time.time()
    out: dict[str, Any] = {
        "cohort": job["cohort"],
        "pathology": job["pathology"],
        "group": job["group"],
        "subject": job["subject"],
        "site": job.get("site", job["cohort"]),
        "modality": job["modality"],
        "scan_path": job["scan_path"],
        "lesion_vol_cm3": float(job.get("lesion_vol_cm3", np.nan)),
    }
    try:
        vol, aff, zooms = _load_ras(Path(job["scan_path"]))
        icv, _, _ = _resolve_icv_mask(vol, aff, modality=job["modality"], icv_mask=None, device="cpu")
        iqms = extract_structural_iqms(
            vol, zooms=zooms, affine=aff, modality=job["modality"], icv_mask=icv, device="cpu"
        )
        for k, v in iqms.items():
            out[f"iqm_{k}"] = float(v)

        if job["modality"] == "T1w":
            vols = extract_structural_volumetrics(
                vol, zooms=zooms, affine=aff, modality="T1w", icv_mask=icv, device="cpu"
            )
            for k, v in vols.items():
                out[f"vol_{k}"] = float(v)

        # Compute lesion volume directly from mask if provided and not pre-set
        if job.get("mask_path") and np.isnan(out["lesion_vol_cm3"]):
            m_data, _, m_zooms = _load_ras(Path(job["mask_path"]))
            m_vals = job.get("mask_label_vals", [1])
            n_vox = int(np.isin(np.round(m_data).astype(np.int16), m_vals).sum())
            out["lesion_vol_cm3"] = round(n_vox * float(m_zooms[0] * m_zooms[1] * m_zooms[2]) / 1000.0, 4)

        out["elapsed_s"] = round(time.time() - t0, 2)
        out["status"] = "ok"
    except Exception as e:
        out["status"] = f"error: {e}"
        out["elapsed_s"] = round(time.time() - t0, 2)
    return out


def _worker_iqm_masked_job(job: dict[str, Any]) -> dict[str, Any]:
    """Extract lesion-masked (`exclude_mask`) blind ghibli IQMs on one mask-bearing real T1w scan."""
    t0 = time.time()
    out: dict[str, Any] = {
        "cohort": job["cohort"],
        "pathology": job["pathology"],
        "group": job["group"],
        "subject": job["subject"],
        "site": job.get("site", job["cohort"]),
        "modality": job["modality"],
        "scan_path": job["scan_path"],
        "mask_path": job.get("mask_path", ""),
    }
    try:
        vol, aff, zooms = _load_ras(Path(job["scan_path"]))
        m_data, m_aff, _ = _load_ras(Path(job["mask_path"]))
        m_vals = job.get("mask_label_vals", [1])
        res_mask = _resample_mask_to_target(m_data, m_aff, vol.shape, aff)
        excl = np.isin(res_mask, m_vals)
        icv, _, _ = _resolve_icv_mask(vol, aff, modality=job["modality"], icv_mask=None, device="cpu")
        iqms = extract_structural_iqms(
            vol,
            zooms=zooms,
            affine=aff,
            modality=job["modality"],
            icv_mask=icv,
            exclude_mask=excl if np.any(excl) else None,
            device="cpu",
        )
        for k, v in iqms.items():
            out[f"iqm_{k}"] = float(v)
        out["masked_voxels"] = int(excl.sum())
        out["elapsed_s"] = round(time.time() - t0, 2)
        out["status"] = "ok"
    except Exception as e:
        out["status"] = f"error: {e}"
        out["elapsed_s"] = round(time.time() - t0, 2)
    return out


# ---------------------------------------------------------------------------
# Cohort Discovery Builders
# ---------------------------------------------------------------------------
def build_cohort_jobs() -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    """Return `(physics_jobs_by_cohort, iqm_jobs_by_cohort)` for all currently staged cohorts."""
    phys_jobs: dict[str, list[dict]] = {}
    iqm_jobs: dict[str, list[dict]] = {}

    # 1. ds001226_btc_preop (Intact pre-op glioma + meningioma + matched controls)
    d1 = LESIONS_ROOT / "ds001226_btc_preop"
    if (d1 / "participants.tsv").exists():
        pt = pd.read_csv(d1 / "participants.tsv", sep="\t")
        pt.columns = [c.strip() for c in pt.columns]
        tmap = dict(zip(pt["participant_id"].str.strip(), pt["tumor type & grade"].astype(str).str.strip(), strict=False))
        p_list, q_list = [], []
        for t1 in sorted(d1.glob("sub-*/ses-preop/anat/*_T1w.nii.gz")):
            sub = t1.parts[-4]
            ttype = tmap.get(sub, "unknown").lower()
            is_ctrl = sub.startswith("sub-CON") or ttype == "none"
            group = "control" if is_ctrl else ("meningioma" if "meningioma" in ttype else "glioma")
            mask = d1 / "derivatives" / "tumor_masks" / sub / "anat" / f"{sub}_space_T1_label-tumor.nii"
            mask_str = str(mask) if mask.exists() else None
            q_list.append(
                {
                    "cohort": "ds001226_btc_preop",
                    "pathology": "control" if is_ctrl else "tumor",
                    "group": group,
                    "subject": sub,
                    "site": "Ghent_Siemens3T",
                    "modality": "T1w",
                    "scan_path": str(t1),
                    "mask_path": mask_str,
                    "mask_label_vals": [1],
                    "lesion_vol_cm3": 0.0 if is_ctrl else np.nan,
                }
            )
            if mask_str and not is_ctrl:
                p_list.append(
                    {
                        "cohort": "ds001226_btc_preop",
                        "pathology": f"tumor_{group}",
                        "subject": sub,
                        "site": "Ghent_Siemens3T",
                        "mask_path": mask_str,
                        "modalities": {"T1w": str(t1)},
                        "label_map": {"whole_tumor": [1]},
                        "is_skull_stripped": False,
                    }
                )
        phys_jobs["ds001226_btc_preop"] = p_list
        iqm_jobs["ds001226_btc_preop"] = q_list

    # 2. ds002080_btc_postop (Intact paired post-op resection + controls)
    d2 = LESIONS_ROOT / "ds002080_btc_postop"
    if (d2 / "participants.tsv").exists():
        pt = pd.read_csv(d2 / "participants.tsv", sep="\t")
        pt.columns = [c.strip() for c in pt.columns]
        tmap = dict(zip(pt["participant_id"].str.strip(), pt["tumor type & grade"].astype(str).str.strip(), strict=False))
        q_list = []
        for t1 in sorted(d2.glob("sub-*/ses-postop/anat/*_T1w.nii.gz")):
            sub = t1.parts[-4]
            ttype = tmap.get(sub, "unknown").lower()
            is_ctrl = sub.startswith("sub-CON") or ttype == "none"
            group = "control" if is_ctrl else ("postop_meningioma" if "meningioma" in ttype else "postop_glioma")
            q_list.append(
                {
                    "cohort": "ds002080_btc_postop",
                    "pathology": "control" if is_ctrl else "resection_cavity",
                    "group": group,
                    "subject": sub,
                    "site": "Ghent_Siemens3T",
                    "modality": "T1w",
                    "scan_path": str(t1),
                    "mask_path": None,
                    "lesion_vol_cm3": 0.0 if is_ctrl else np.nan,
                }
            )
        iqm_jobs["ds002080_btc_postop"] = q_list

    # 3. ds007045_gbm (Skull-stripped MNI152 4-contrast GBM + BraTS multi-label masks)
    d3 = LESIONS_ROOT / "ds007045_gbm"
    if (d3 / "derivatives" / "segmentation").exists():
        pt = pd.read_csv(d3 / "participants.tsv", sep="\t") if (d3 / "participants.tsv").exists() else pd.DataFrame()
        smap = dict(zip(pt["participant_id"], pt["scanner_model"], strict=False)) if "scanner_model" in pt.columns else {}
        p_list = []
        for mask in sorted((d3 / "derivatives" / "segmentation").glob("sub-*/*_tumor-mask.nii.gz")):
            sub = mask.parent.name
            pdir = d3 / "derivatives" / "processing" / sub
            mods = {
                "T1w": str(pdir / f"{sub}_t1_MNI152_brain.nii.gz"),
                "T1ce": str(pdir / f"{sub}_t1ce_MNI152_brain.nii.gz"),
                "T2w": str(pdir / f"{sub}_t2_MNI152_brain.nii.gz"),
                "FLAIR": str(pdir / f"{sub}_flair_MNI152_brain.nii.gz"),
            }
            p_list.append(
                {
                    "cohort": "ds007045_gbm",
                    "pathology": "tumor_gbm",
                    "subject": sub,
                    "site": str(smap.get(sub, "MultiCenter")),
                    "mask_path": str(mask),
                    "modalities": mods,
                    "label_map": {
                        "necrotic_core": [1],
                        "edema": [2],
                        "enhancing_rim": [3, 4],
                        "whole_tumor": [1, 2, 3, 4],
                    },
                    "is_skull_stripped": True,
                }
            )
        phys_jobs["ds007045_gbm"] = p_list

    # 4. ds004884_arc_stroke (Intact chronic stroke T1w + T2w + FLAIR + manual masks)
    d4 = LESIONS_ROOT / "ds004884_arc_stroke"
    if (d4 / "derivatives" / "lesion_masks").exists():
        p_list, q_list = [], []
        for mask in sorted((d4 / "derivatives" / "lesion_masks").glob("sub-*/ses-*/anat/*_desc-lesion_mask.nii.gz")):
            sub = mask.parts[-4]
            ses = mask.parts[-3]
            anat = d4 / sub / ses / "anat"
            # Prefer same session; fallback to first available session for T1w
            t1s = sorted(anat.glob("*_T1w.nii.gz")) or sorted((d4 / sub).glob("ses-*/anat/*_T1w.nii.gz"))
            t2s = sorted(anat.glob("*_T2w.nii.gz"))
            fls = sorted(anat.glob("*_FLAIR.nii.gz"))
            mods = {}
            if t1s and t1s[0].parts[-3] == ses:
                mods["T1w"] = str(t1s[0])
            if t2s:
                mods["T2w"] = str(t2s[0])
            if fls:
                mods["FLAIR"] = str(fls[0])
            if mods:
                p_list.append(
                    {
                        "cohort": "ds004884_arc_stroke",
                        "pathology": "stroke",
                        "subject": sub,
                        "site": "USC_Siemens3T",
                        "mask_path": str(mask),
                        "modalities": mods,
                        "label_map": {"stroke_core": [1], "stroke_rim": [1]},
                        "is_skull_stripped": False,
                    }
                )
            if t1s:
                q_list.append(
                    {
                        "cohort": "ds004884_arc_stroke",
                        "pathology": "stroke",
                        "group": "stroke",
                        "subject": sub,
                        "site": "USC_Siemens3T",
                        "modality": "T1w",
                        "scan_path": str(t1s[0]),
                        "mask_path": str(mask),
                        "mask_label_vals": [1],
                    }
                )
        phys_jobs["ds004884_arc_stroke"] = p_list
        iqm_jobs["ds004884_arc_stroke"] = q_list

    # 5. ds004199_bonn_fcd (Intact 3T Siemens FCD Type II + matched controls)
    d5 = LESIONS_ROOT / "ds004199_bonn_fcd"
    if (d5 / "participants.tsv").exists():
        pt = pd.read_csv(d5 / "participants.tsv", sep="\t", encoding="utf-8-sig")
        gmap = dict(zip(pt["participant_id"].str.strip(), pt["group"].astype(str).str.strip().str.lower(), strict=False))
        p_list, q_list = [], []
        for sub_dir in sorted(d5.glob("sub-*")):
            if not sub_dir.is_dir():
                continue
            sub = sub_dir.name
            grp = gmap.get(sub, "unknown")
            t1s = sorted((sub_dir / "anat").glob("*_T1w.nii.gz"))
            fls = sorted((sub_dir / "anat").glob("*_FLAIR.nii.gz"))
            rois = sorted((sub_dir / "anat").glob("*_roi.nii.gz"))
            if not t1s:
                continue
            is_ctrl = grp != "fcd"
            q_list.append(
                {
                    "cohort": "ds004199_bonn_fcd",
                    "pathology": "control" if is_ctrl else "fcd",
                    "group": "control" if is_ctrl else "fcd",
                    "subject": sub,
                    "site": "Bonn_Siemens3T",
                    "modality": "T1w",
                    "scan_path": str(t1s[0]),
                    "mask_path": str(rois[0]) if rois else None,
                    "mask_label_vals": [1],
                    "lesion_vol_cm3": 0.0 if is_ctrl else np.nan,
                }
            )
            if rois and not is_ctrl:
                mods = {"T1w": str(t1s[0])}
                if fls:
                    mods["FLAIR"] = str(fls[0])
                p_list.append(
                    {
                        "cohort": "ds004199_bonn_fcd",
                        "pathology": "fcd",
                        "subject": sub,
                        "site": "Bonn_Siemens3T",
                        "mask_path": str(rois[0]),
                        "modalities": mods,
                        "label_map": {"fcd_lesion": [1]},
                        "is_skull_stripped": False,
                    }
                )
        phys_jobs["ds004199_bonn_fcd"] = p_list
        iqm_jobs["ds004199_bonn_fcd"] = q_list

    # 6. wmh_2017 (Multi-vendor 3 scanners: Utrecht Philips 3T, Singapore Siemens 3T, Amsterdam GE 3T)
    d6 = LESIONS_ROOT / "wmh_2017" / "training"
    if d6.exists():
        p_list, q_list = [], []
        for mask in sorted(d6.rglob("wmh.nii.gz")):
            sdir = mask.parent
            rel = sdir.relative_to(d6)
            site = rel.parts[0]  # Amsterdam / Singapore / Utrecht
            sub = f"{site}_{sdir.name}"
            pre_t1 = sdir / "pre" / "T1.nii.gz"
            pre_fl = sdir / "pre" / "FLAIR.nii.gz"
            orig_t1 = sdir / "orig" / "3DT1.nii.gz"
            orig_fl = sdir / "orig" / "FLAIR.nii.gz"
            if pre_t1.exists() and pre_fl.exists():
                p_list.append(
                    {
                        "cohort": "wmh_2017",
                        "pathology": "wmh",
                        "subject": sub,
                        "site": f"WMH_{site}",
                        "mask_path": str(mask),
                        "modalities": {"T1w": str(pre_t1), "FLAIR": str(pre_fl)},
                        "label_map": {"wmh": [1]},
                        "is_skull_stripped": False,
                    }
                )
            if orig_t1.exists():
                q_list.append(
                    {
                        "cohort": "wmh_2017",
                        "pathology": "wmh",
                        "group": f"wmh_{site}",
                        "subject": sub,
                        "site": f"WMH_{site}",
                        "modality": "T1w",
                        "scan_path": str(orig_t1),
                        "mask_path": str(mask),
                        "mask_label_vals": [1],
                    }
                )
            if orig_fl.exists():
                q_list.append(
                    {
                        "cohort": "wmh_2017",
                        "pathology": "wmh",
                        "group": f"wmh_{site}",
                        "subject": sub,
                        "site": f"WMH_{site}",
                        "modality": "FLAIR",
                        "scan_path": str(orig_fl),
                        "mask_path": str(mask),
                        "mask_label_vals": [1],
                    }
                )
        phys_jobs["wmh_2017"] = p_list
        iqm_jobs["wmh_2017"] = q_list

    # 7. mslesseg (MSLesSeg Dataset + MSLesSeg_RAW, once unpacked)
    d7 = LESIONS_ROOT / "mslesseg"
    if (d7 / ".unpacked_MSLesSeg Dataset.zip.ok").exists():
        p_list, q_list = [], []
        # Discover preprocessed MNI152 masks dynamically
        ds_dir = d7 / "MSLesSeg_Dataset"
        masks = sorted(p for p in ds_dir.rglob("*.nii.gz") if "mask" in p.name.lower())
        # Cap to 40 baseline timepoints (T1) for balanced speed & zero within-subject duplication
        seen_pat: set[str] = set()
        for m in masks:
            tdir = m.parent
            # Infer patient ID (e.g. P1 / P1_T1)
            pat_id = tdir.parent.name if tdir.name.startswith("T") else tdir.name
            if pat_id in seen_pat:
                continue
            seen_pat.add(pat_id)
            if len(seen_pat) > 40:
                break
            t1s = [p for p in tdir.glob("*.nii.gz") if "t1" in p.name.lower() and "mask" not in p.name.lower()]
            t2s = [p for p in tdir.glob("*.nii.gz") if "t2" in p.name.lower() and "mask" not in p.name.lower()]
            fls = [p for p in tdir.glob("*.nii.gz") if "flair" in p.name.lower() and "mask" not in p.name.lower()]
            mods = {}
            if t1s:
                mods["T1w"] = str(t1s[0])
            if t2s:
                mods["T2w"] = str(t2s[0])
            if fls:
                mods["FLAIR"] = str(fls[0])
            if mods:
                p_list.append(
                    {
                        "cohort": "mslesseg",
                        "pathology": "ms_plaque",
                        "subject": f"{pat_id}_{tdir.name}",
                        "site": "MSLesSeg",
                        "mask_path": str(m),
                        "modalities": mods,
                        "label_map": {"ms_plaque": [1]},
                        "is_skull_stripped": True,
                    }
                )
        phys_jobs["mslesseg"] = p_list

        # Raw intact scans if unpacked
        raw_dir = d7 / "MSLesSeg_RAW"
        if (d7 / ".unpacked_MSLesSeg_RAW.zip.ok").exists() and raw_dir.exists():
            raw_t1s = sorted(p for p in raw_dir.rglob("*.nii*") if "t1" in p.name.lower() and "mask" not in p.name.lower())
            seen_r: set[str] = set()
            for r_t1 in raw_t1s:
                pat_id = r_t1.parent.parent.name if r_t1.parent.name.startswith("T") else r_t1.parent.name
                if pat_id in seen_r:
                    continue
                seen_r.add(pat_id)
                if len(seen_r) > 35:
                    break
                # Match mask from preprocessed by pat_id if available for volume bookkeeping
                m_match = [m for m in masks if pat_id in str(m)]
                q_list.append(
                    {
                        "cohort": "mslesseg",
                        "pathology": "ms_plaque",
                        "group": "ms_raw",
                        "subject": f"{pat_id}_{r_t1.parent.name}",
                        "site": "MSLesSeg_Raw",
                        "modality": "T1w",
                        "scan_path": str(r_t1),
                        "mask_path": str(m_match[0]) if m_match else None,
                        "mask_label_vals": [1],
                    }
                )
            iqm_jobs["mslesseg"] = q_list

    # 8. episurg (Intact pre/post-op epilepsy resection + manual cavity masks)
    d8 = LESIONS_ROOT / "episurg"
    ep_subjs_root = d8 / "EPISURG" / "subjects"
    if not ep_subjs_root.exists():
        ep_subjs_root = d8 / "subjects"
    if (d8 / ".unpacked_EPISURG.zip.ok").exists() and ep_subjs_root.exists():
        p_list, q_list = [], []
        paired_subs: list[tuple[str, Path, Path, Path | None]] = []
        for sdir in sorted(ep_subjs_root.glob("sub-*")):
            if not sdir.is_dir():
                continue
            segs = sorted((sdir / "postop").glob("*seg*.nii*"))
            posts = sorted((sdir / "postop").glob("*t1mri*.nii*"))
            pres = sorted((sdir / "preop").glob("*t1mri*.nii*"))
            if segs and posts:
                paired_subs.append((sdir.name, posts[0], segs[0], pres[0] if pres else None))
        # Prioritize subjects that have BOTH paired pre-op T1w AND post-op T1w + manual cavity mask
        paired_subs.sort(key=lambda x: (x[3] is None, x[0]))
        for sub, post_p, seg_p, pre_p in paired_subs[:40]:
            p_list.append(
                {
                    "cohort": "episurg",
                    "pathology": "resection_cavity",
                    "subject": sub,
                    "site": "UCL_EPISURG",
                    "mask_path": str(seg_p),
                    "modalities": {"T1w": str(post_p)},
                    "label_map": {"resection_cavity": [1]},
                    "is_skull_stripped": False,
                }
            )
            q_list.append(
                {
                    "cohort": "episurg",
                    "pathology": "resection_cavity",
                    "group": "postop_cavity",
                    "subject": f"{sub}_postop",
                    "site": "UCL_EPISURG",
                    "modality": "T1w",
                    "scan_path": str(post_p),
                    "mask_path": str(seg_p),
                    "mask_label_vals": [1],
                }
            )
            if pre_p is not None:
                q_list.append(
                    {
                        "cohort": "episurg",
                        "pathology": "control",
                        "group": "preop_control",
                        "subject": f"{sub}_preop",
                        "site": "UCL_EPISURG",
                        "modality": "T1w",
                        "scan_path": str(pre_p),
                        "mask_path": None,
                        "lesion_vol_cm3": 0.0,
                    }
                )
        phys_jobs["episurg"] = p_list
        iqm_jobs["episurg"] = q_list

    return phys_jobs, iqm_jobs


# ---------------------------------------------------------------------------
# Frozen MR-ART QC Classifiers + Mode B W-BLR Transfer
# ---------------------------------------------------------------------------
def fit_mrart_qc_models() -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Fit frozen MR-ART LR, HGB, RF classifiers (Score >= 2 artifact vs Score 1 clean)."""
    iqm_df = pd.read_csv(MRART_CACHED_IQMS, sep="\t")
    scores = pd.read_csv(MRART_SCORES, sep="\t")
    id_col = "scan_id" if "scan_id" in iqm_df.columns else "bids_name"
    df = iqm_df.merge(scores, left_on=id_col, right_on="bids_name", how="inner")
    # Ensure iqm_ prefix matches QC_IQM_FEATURES
    rename = {c: f"iqm_{c}" for c in df.columns if not c.startswith("iqm_") and f"iqm_{c}" in QC_IQM_FEATURES}
    if rename:
        df = df.rename(columns=rename)

    X = df[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan)
    meds = X.median()
    X = X.fillna(meds)
    y_bin = (df["score"].astype(int) >= 2).astype(int).to_numpy()

    models = {
        "LR": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000, C=1.0))]),
        "HGB": HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42),
        "RF": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=4),
    }
    for m in models.values():
        m.fit(X.to_numpy(dtype=np.float64), y_bin)

    clean_ref = df.loc[df["score"].astype(int) == 1].copy()
    return models, df, clean_ref


def evaluate_cohort_qc_fpr(
    iqm_df: pd.DataFrame,
    mrart_models: dict[str, Any],
    mrart_full: pd.DataFrame,
    mrart_clean: pd.DataFrame,
) -> dict[str, Any]:
    """Evaluate Raw MR-ART QC FPR + Mode B W-BLR Transfer FPR across intact T1w cohorts."""
    t1_df = iqm_df[(iqm_df["modality"] == "T1w") & (iqm_df["status"] == "ok")].copy()
    if t1_df.empty:
        return {}

    ref_meds = mrart_full[QC_IQM_FEATURES].median()
    X_all = t1_df[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(ref_meds).to_numpy(dtype=np.float64)
    for mname, model in mrart_models.items():
        t1_df[f"raw_pred_{mname}"] = model.predict(X_all)
        t1_df[f"raw_prob_{mname}"] = model.predict_proba(X_all)[:, 1]

    # Mode B W-BLR transfer per site: calibrate on healthy controls if >= 6, else lowest-lesion quartile
    mrart_train_df = mrart_full[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(ref_meds).copy()
    mrart_train_df["site"] = "MRART_Prisma"
    mrart_clean_f = mrart_clean[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(ref_meds).copy()
    mrart_clean_f["site"] = "MRART_Prisma"
    y_mrart = (mrart_full["score"].astype(int) >= 2).astype(int).to_numpy()

    # Fit normative reference + Z-space classifiers once using clean MR-ART as reference
    wblr_summary: dict[str, Any] = {}
    cohort_results: dict[str, Any] = {}

    for cohort, cdf in t1_df.groupby("cohort"):
        cdf = cdf.copy().reset_index(drop=True)
        # Pick calibration subset per site inside cohort
        cal_mask = np.zeros(len(cdf), dtype=bool)
        cal_strategy = "controls"
        if (cdf["pathology"] == "control").sum() >= 6:
            cal_mask = (cdf["pathology"] == "control").to_numpy()
        else:
            cal_strategy = "low_lesion_quartile"
            for _site_val, idxs in cdf.groupby("site").groups.items():
                sub_s = cdf.loc[list(idxs)]
                lv = sub_s["lesion_vol_cm3"].fillna(sub_s["lesion_vol_cm3"].median())
                k_cal = max(5, min(10, len(sub_s) // 3))
                low_idx = lv.nsmallest(k_cal).index
                cal_mask[low_idx] = True

        # Run Mode B W-BLR transfer
        try:
            tgt_f = cdf[QC_IQM_FEATURES].replace([np.inf, -np.inf], np.nan).fillna(ref_meds).copy()
            tgt_f["site"] = cdf["site"].astype(str).to_numpy()
            src_clean_mask = (mrart_full["score"].astype(int) == 1).to_numpy()
            train_z_df, tgt_z_df = transfer_normative_zscores(
                source_df=mrart_train_df,
                target_df=tgt_f,
                feature_cols=QC_IQM_FEATURES,
                site_col="site",
                source_fit_mask=src_clean_mask,
                target_cal_mask=cal_mask,
                min_scale_n=8,
            )
            Z_train = np.nan_to_num(train_z_df[QC_IQM_FEATURES].to_numpy(dtype=np.float64), nan=0.0)
            Z_tgt = np.nan_to_num(tgt_z_df[QC_IQM_FEATURES].to_numpy(dtype=np.float64), nan=0.0)
            for mname, clf in [
                ("LR", Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))])),
                ("HGB", HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42)),
            ]:
                clf.fit(Z_train, y_mrart)
                cdf[f"wblr_pred_{mname}"] = clf.predict(Z_tgt)
                cdf[f"wblr_prob_{mname}"] = clf.predict_proba(Z_tgt)[:, 1]
            wblr_ok = True
        except Exception as e:
            wblr_ok = False
            wblr_summary[cohort] = f"skipped: {e}"

        # Group breakdown
        groups_out: dict[str, Any] = {}
        for grp, gdf in cdf.groupby("group"):
            entry: dict[str, Any] = {
                "n": int(len(gdf)),
                "pathology": str(gdf["pathology"].iloc[0]),
                "median_lesion_cm3": round(float(gdf["lesion_vol_cm3"].median()), 3)
                if gdf["lesion_vol_cm3"].notna().any()
                else None,
                "raw_fpr_LR": round(float(gdf["raw_pred_LR"].mean()), 4),
                "raw_fpr_HGB": round(float(gdf["raw_pred_HGB"].mean()), 4),
                "raw_fpr_RF": round(float(gdf["raw_pred_RF"].mean()), 4),
                "mean_cjv": round(float(gdf["iqm_cjv"].mean()), 4),
                "mean_inu_range": round(float(gdf["iqm_inu_range"].mean()), 4),
                "mean_efc": round(float(gdf["iqm_efc"].mean()), 4),
                "mean_fwhm_avg": round(float(gdf["iqm_fwhm_avg"].mean()), 4),
                "mean_bpf": round(float(gdf["vol_bpf"].mean()), 4) if "vol_bpf" in gdf.columns else None,
            }
            if wblr_ok:
                entry["wblr_fpr_LR"] = round(float(gdf["wblr_pred_LR"].mean()), 4)
                entry["wblr_fpr_HGB"] = round(float(gdf["wblr_pred_HGB"].mean()), 4)
                entry["wblr_prob_LR"] = round(float(gdf["wblr_prob_LR"].mean()), 4)
            groups_out[str(grp)] = entry

        # Lesion-volume Spearman correlations inside lesion patients
        les_only = cdf[(cdf["pathology"] != "control") & (cdf["lesion_vol_cm3"].notna()) & (cdf["lesion_vol_cm3"] > 0)]
        vol_corrs: dict[str, float] = {}
        if len(les_only) >= 8:
            lv = les_only["lesion_vol_cm3"].to_numpy(dtype=np.float64)
            for col in [
                "iqm_cjv",
                "iqm_cnr",
                "iqm_inu_range",
                "iqm_efc",
                "iqm_fwhm_avg",
                "iqm_wm2max",
                "iqm_snrd_total",
                "vol_bpf",
                "raw_prob_LR",
            ]:
                if col in les_only.columns:
                    v = les_only[col].to_numpy(dtype=np.float64)
                    if np.std(v) > 1e-9 and np.std(lv) > 1e-9:
                        r, _ = stats.spearmanr(lv, v)
                        if np.isfinite(r):
                            vol_corrs[col] = round(float(r), 4)
            if wblr_ok and "wblr_prob_LR" in les_only.columns:
                r, _ = stats.spearmanr(lv, les_only["wblr_prob_LR"].to_numpy(dtype=np.float64))
                if np.isfinite(r):
                    vol_corrs["wblr_prob_LR"] = round(float(r), 4)

        cohort_results[str(cohort)] = {
            "n_total": int(len(cdf)),
            "cal_strategy": cal_strategy,
            "wblr_ok": wblr_ok,
            "groups": groups_out,
            "lesion_vol_spearman": vol_corrs,
        }

    # Precomputed MRIQC v21 cross-check on ds001226 & ds002080
    btc_mriqc_check: dict[str, Any] = {}
    for cname in ("ds001226_btc_preop", "ds002080_btc_postop"):
        mpath = LESIONS_ROOT / cname / "derivatives" / "mriqc" / "group_T1w.tsv"
        sub_df = t1_df[t1_df["cohort"] == cname]
        if mpath.exists() and not sub_df.empty:
            mdf = pd.read_csv(mpath, sep="\t")
            mdf["subject"] = mdf["bids_name"].str.extract(r"(sub-[A-Za-z0-9]+)")[0]
            merged = sub_df.merge(mdf, on="subject", how="inner")
            corrs = {}
            for gcol, mcol in [
                ("iqm_cjv", "cjv"),
                ("iqm_cnr", "cnr"),
                ("iqm_efc", "efc"),
                ("iqm_inu_range", "inu_range"),
                ("iqm_fwhm_avg", "fwhm_avg"),
                ("iqm_snrd_total", "snrd_total"),
                ("iqm_wm2max", "wm2max"),
            ]:
                if gcol in merged.columns and mcol in merged.columns and len(merged) >= 8:
                    r, _ = stats.spearmanr(merged[gcol], merged[mcol])
                    if np.isfinite(r):
                        corrs[mcol] = round(float(r), 4)
            btc_mriqc_check[cname] = {"n_matched": int(len(merged)), "spearman_vs_mriqc_v21": corrs}

    return {"cohorts": cohort_results, "btc_precomputed_mriqc_parity": btc_mriqc_check, "wblr_notes": wblr_summary}


# ---------------------------------------------------------------------------
# Part C: Multi-Vendor WMH 2017 Harmonization Audit
# ---------------------------------------------------------------------------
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


def run_wmh_multivendor_harmonization(iqm_df: pd.DataFrame) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for mod in ("T1w", "FLAIR"):
        sub = iqm_df[(iqm_df["cohort"] == "wmh_2017") & (iqm_df["modality"] == mod) & (iqm_df["status"] == "ok")].copy()
        if len(sub) < 20 or sub["site"].nunique() < 2:
            continue
        sub = sub.reset_index(drop=True)
        sub["log_wmh_vol"] = np.log1p(sub["lesion_vol_cm3"].fillna(0.0).to_numpy(dtype=np.float64))
        feats = [c for c in QC_IQM_FEATURES if c in sub.columns and sub[c].std() > 1e-8]
        X_df = sub[feats].replace([np.inf, -np.inf], np.nan)
        X_df = X_df.fillna(X_df.median())
        sites = sub["site"].astype(str).to_numpy()
        sub[["log_wmh_vol"]].copy()

        methods: dict[str, pd.DataFrame] = {"Raw": X_df}
        try:
            df_in = pd.concat([X_df, sub[["site", "log_wmh_vol"]]], axis=1)
            methods["ComBat_NoCov"] = harmonize_combat(df_in, feats, site_col="site")[feats]
            methods["ComBat_WMH"] = harmonize_combat(
                df_in, feats, site_col="site", covar_cols=["log_wmh_vol"]
            )[feats]
            methods["CovBat_WMH"] = harmonize_covbat(
                df_in, feats, site_col="site", covar_cols=["log_wmh_vol"]
            )[feats]
            methods["WBLR_WMH"] = harmonize_pcntoolkit(
                df_in, feats, site_col="site", covar_cols=["log_wmh_vol"], return_zscores=True
            )[feats]
        except Exception as e:
            out[f"{mod}_error"] = str(e)

        mod_res: dict[str, Any] = {"n": int(len(sub)), "n_sites": int(sub["site"].nunique()), "methods": {}}
        y_site = pd.Categorical(sites).codes
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for mname, mdf in methods.items():
            Xm = np.nan_to_num(mdf.to_numpy(dtype=np.float64), nan=0.0)
            eta2_vals = [_eta2(Xm[:, j], sites) for j in range(Xm.shape[1])]
            rf = RandomForestClassifier(n_estimators=150, max_depth=6, random_state=42, n_jobs=4)
            auc_site = float(np.mean(cross_val_score(rf, Xm, y_site, cv=cv, scoring="roc_auc_ovr")))
            # Check preservation of correlation with log(WMH vol) on cjv / inu_range / fwhm_avg
            wmh_corrs = {}
            for cname in ("iqm_cjv", "iqm_inu_range", "iqm_fwhm_avg", "iqm_efc"):
                if cname in mdf.columns:
                    r, _ = stats.spearmanr(mdf[cname].to_numpy(dtype=np.float64), sub["log_wmh_vol"].to_numpy())
                    if np.isfinite(r):
                        wmh_corrs[cname] = round(float(r), 4)
            mod_res["methods"][mname] = {
                "mean_site_eta2": round(float(np.mean(eta2_vals)), 4),
                "max_site_eta2": round(float(np.max(eta2_vals)), 4),
                "site_rf_auc_ovr": round(auc_site, 4),
                "wmh_vol_spearman": wmh_corrs,
            }
        out[mod] = mod_res
    return out


# ---------------------------------------------------------------------------
# Part D: Optional Targeted Official MRIQC 24.0.2 Audit (24 Stratified Real Scans)
# ---------------------------------------------------------------------------
def run_targeted_mriqc_real_audit(iqm_df: pd.DataFrame, nprocs: int = 6) -> dict[str, Any]:
    """Run official containerized MRIQC 24.0.2 on up to 24 stratified intact real T1w scans."""
    t1_df = iqm_df[(iqm_df["modality"] == "T1w") & (iqm_df["status"] == "ok")].copy()
    if t1_df.empty or not MRIQC_SIF.exists():
        return {"skipped": True, "reason": "No T1w rows or MRIQC SIF missing"}

    mriqc_bids = OUT_DIR / "mriqc_real_bids"
    mriqc_out = OUT_DIR / "mriqc_real_out"
    mriqc_work = OUT_DIR / "mriqc_real_work"
    meta_tsv = OUT_DIR / "mriqc_real_selection.tsv"
    group_tsv = mriqc_out / "group_T1w.tsv"

    if not meta_tsv.exists() or not (mriqc_bids / "dataset_description.json").exists():
        mriqc_bids.mkdir(parents=True, exist_ok=True)
        (mriqc_bids / "dataset_description.json").write_text(
            json.dumps(
                {
                    "Name": "ghibli Stage 3A Real Lesion MRIQC 24.0.2 Stratified Audit",
                    "BIDSVersion": "1.9.0",
                    "DatasetType": "raw",
                },
                indent=2,
            )
            + "\n"
        )
        picks: list[pd.Series] = []
        # Pick 4 scans per intact cohort (2 high lesion burden + 2 low/control) -> 24 scans total across 6 intact cohorts
        cohort_order = [
            "ds001226_btc_preop",
            "ds002080_btc_postop",
            "episurg",
            "wmh_2017",
            "mslesseg",
            "ds004884_arc_stroke",
            "ds004199_bonn_fcd",
        ]
        for coh in cohort_order:
            sub = t1_df[t1_df["cohort"] == coh].copy()
            if sub.empty:
                continue
            ctrls = sub[sub["pathology"] == "control"]
            pats = sub[sub["pathology"] != "control"]
            if len(ctrls) >= 2 and len(pats) >= 2:
                picks.extend([ctrls.iloc[0], ctrls.iloc[min(1, len(ctrls) - 1)]])
                pats_s = pats.sort_values("lesion_vol_cm3", ascending=False, na_position="last")
                picks.extend([pats_s.iloc[0], pats_s.iloc[min(len(pats_s) // 2, len(pats_s) - 1)]])
            else:
                s = sub.sort_values("lesion_vol_cm3", ascending=False, na_position="last")
                idx_picks = sorted({0, min(1, len(s) - 1), max(0, len(s) - 2), len(s) - 1})
                for idx in idx_picks[:4]:
                    picks.append(s.iloc[idx])

        sel_rows = []
        for i, row in enumerate(picks[:24], 1):
            sub_lbl = f"sub-les{i:02d}"
            anat = mriqc_bids / sub_lbl / "anat"
            anat.mkdir(parents=True, exist_ok=True)
            stem = f"{sub_lbl}_T1w"
            # Save RAS-canonicalized NIfTI so MRIQC handles all non-BIDS datasets (WMH/MSLesSeg/EPISURG) uniformly
            vol, aff, _ = _load_ras(Path(row["scan_path"]))
            nib.save(nib.Nifti1Image(vol.astype(np.float32), aff), str(anat / f"{stem}.nii.gz"))
            (anat / f"{stem}.json").write_text(json.dumps({"Modality": "MR", "MagneticFieldStrength": 3.0}, indent=2) + "\n")
            sel_rows.append(
                {
                    "bids_name": stem,
                    "cohort": row["cohort"],
                    "pathology": row["pathology"],
                    "group": row["group"],
                    "subject": row["subject"],
                    "lesion_vol_cm3": row["lesion_vol_cm3"],
                    **{c: row[c] for c in QC_IQM_FEATURES if c in row.index},
                }
            )
        pd.DataFrame(sel_rows).to_csv(meta_tsv, sep="\t", index=False)

    sel_df = pd.read_csv(meta_tsv, sep="\t")
    failed_subs: list[str] = []
    if not group_tsv.exists():
        mriqc_out.mkdir(parents=True, exist_ok=True)
        mriqc_work.mkdir(parents=True, exist_ok=True)
        tf_cache = REPO_ROOT / "benchmark_output" / "external_qa" / "cache" / "templateflow"
        tf_cache.mkdir(parents=True, exist_ok=True)
        binds = [
            "-B", f"{mriqc_bids.resolve()}:/data:ro",
            "-B", f"{mriqc_out.resolve()}:/out",
            "-B", f"{mriqc_work.resolve()}:/work",
            "-B", f"{tf_cache.resolve()}:/templateflow",
        ]
        # Run unfinished participant labels in small resilient batches so one vendor-masked
        # scan (e.g. MAD=0.0 ComputeQI2 crash) never aborts the rest of the cohort.
        for bn in sel_df["bids_name"].tolist():
            sub_lbl = bn.split("_")[0].replace("sub-", "")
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
            print(f"[Part D] Running official MRIQC 24.0.2 (sub-{sub_lbl})...", flush=True)
            t0 = time.time()
            res_p = subprocess.run(cmd, check=False)
            if res_p.returncode != 0 or not json_out.exists():
                print(f"  [Part D] sub-{sub_lbl} failed in MRIQC (rc={res_p.returncode}) after {time.time()-t0:.1f}s", flush=True)
                failed_subs.append(bn)
            else:
                print(f"  [Part D] sub-{sub_lbl} ok in {time.time()-t0:.1f}s", flush=True)

        cmd_g = [
            "apptainer", "run", "--cleanenv",
            "--env", "TEMPLATEFLOW_HOME=/templateflow",
            *binds, str(MRIQC_SIF), "/data", "/out", "group",
            "--no-sub", "--nprocs", str(nprocs), "-w", "/work",
        ]
        print("[Part D] Running official MRIQC 24.0.2 (group)...", flush=True)
        subprocess.run(cmd_g, check=True)

    mdf = pd.read_csv(group_tsv, sep="\t")
    merged = sel_df.merge(mdf, on="bids_name", how="inner")
    # Compare ghibli vs official MRIQC 24.0.2 across real lesion scans
    parity = {}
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
            r, _ = stats.spearmanr(merged[gcol], merged[mcol])
            if np.isfinite(r):
                parity[mcol] = round(float(r), 4)

    # Train official MRIQC 24.0.2 LR & HGB classifier on real MR-ART official MRIQC TSV and score these 24 real scans!
    official_fpr: dict[str, Any] = {}
    if MRART_CACHED_MERGED.exists():
        mr = pd.read_csv(MRART_CACHED_MERGED, sep="\t")
        m_cols = [c for c in OFFICIAL_MRIQC_QC_FEATURES if c in mr.columns and c in merged.columns]
        if len(m_cols) >= 12:
            X_tr = mr[m_cols].replace([np.inf, -np.inf], np.nan)
            meds = X_tr.median()
            X_tr = X_tr.fillna(meds).to_numpy(dtype=np.float64)
            y_tr = (mr["score"].astype(int) >= 2).astype(int).to_numpy()
            X_te = merged[m_cols].replace([np.inf, -np.inf], np.nan).fillna(meds).to_numpy(dtype=np.float64)
            lr = Pipeline([("s", StandardScaler()), ("c", LogisticRegression(max_iter=1000))]).fit(X_tr, y_tr)
            hgb = HistGradientBoostingClassifier(max_depth=4, max_iter=150, learning_rate=0.05, random_state=42).fit(X_tr, y_tr)
            merged["mriqc24_pred_LR"] = lr.predict(X_te)
            merged["mriqc24_pred_HGB"] = hgb.predict(X_te)
            merged["mriqc24_prob_LR"] = lr.predict_proba(X_te)[:, 1]
            for pat, pdf in merged.groupby("pathology"):
                official_fpr[str(pat)] = {
                    "n": int(len(pdf)),
                    "mriqc24_raw_fpr_LR": round(float(pdf["mriqc24_pred_LR"].mean()), 4),
                    "mriqc24_raw_fpr_HGB": round(float(pdf["mriqc24_pred_HGB"].mean()), 4),
                    "mriqc24_mean_cjv": round(float(pdf["cjv"].mean()), 4),
                    "mriqc24_mean_inu_range": round(float(pdf["inu_range"].mean()), 4),
                }

    merged.to_csv(OUT_DIR / "mriqc_real_audit_merged.tsv", sep="\t", index=False)
    return {
        "n_scans": int(len(merged)),
        "n_failed_mriqc": int(len(failed_subs)),
        "failed_scans": failed_subs,
        "ghibli_vs_mriqc24_spearman": parity,
        "official_mriqc24_fpr_by_pathology": official_fpr,
    }


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------
def plot_real_audit_figure(phys_df: pd.DataFrame, qc_res: dict[str, Any], wmh_res: dict[str, Any]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(15, 11), constrained_layout=True)

    # Panel A: Non-monotone cross-contrast intensity ratios (Lesion / NAWM) across T1w, T2w, FLAIR
    ax = axes[0, 0]
    if not phys_df.empty and "ratio_to_wm" in phys_df.columns:
        valid = phys_df[phys_df["ratio_to_wm"].notna() & phys_df["modality"].isin(["T1w", "T2w", "FLAIR"])].copy()
        valid["label"] = valid["pathology"] + ":" + valid["compartment"]
        piv = valid.groupby(["label", "modality"])["ratio_to_wm"].median().unstack()
        piv = piv.reindex(columns=[c for c in ["T1w", "T2w", "FLAIR"] if c in piv.columns]).dropna(how="all")
        if not piv.empty:
            y_pos = np.arange(len(piv))
            bar_h = 0.25
            colors = {"T1w": "#3b82f6", "T2w": "#10b981", "FLAIR": "#ef4444"}
            for j, mod in enumerate(piv.columns):
                vals = piv[mod].fillna(0.0).to_numpy()
                ax.barh(y_pos + (j - 1) * bar_h, vals, height=bar_h, label=mod, color=colors.get(mod, "#64748b"), alpha=0.88)
            ax.axvline(1.0, color="#111827", linestyle="--", linewidth=1.1, label="NAWM = 1.0")
            ax.set_yticks(y_pos)
            ax.set_yticklabels(piv.index, fontsize=8)
            ax.set_xlabel("Median Lesion / NAWM Intensity Ratio")
            ax.set_title("A. Real Multi-Contrast Lesion Physics (Non-Monotone T1w vs FLAIR/T2w)")
            ax.legend(fontsize=8, loc="lower right")
            ax.grid(axis="x", alpha=0.25)

    # Panel B: Raw vs Mode B W-BLR QC FPR across real intact cohorts (controls vs lesions)
    ax = axes[0, 1]
    cohorts_d = qc_res.get("cohorts", {})
    labels_b, raw_fprs, wblr_fprs = [], [], []
    for coh, cdata in cohorts_d.items():
        for grp, gdata in cdata.get("groups", {}).items():
            labels_b.append(f"{coh.split('_')[0]}:{grp} (n={gdata['n']})")
            raw_fprs.append(gdata.get("raw_fpr_LR", 0.0) * 100.0)
            wblr_fprs.append(gdata.get("wblr_fpr_LR", np.nan) * 100.0)
    if labels_b:
        y_pos = np.arange(len(labels_b))
        ax.barh(y_pos - 0.18, raw_fprs, height=0.35, color="#f97316", alpha=0.85, label="Raw MR-ART LR FPR (%)")
        ax.barh(y_pos + 0.18, np.nan_to_num(wblr_fprs, nan=0.0), height=0.35, color="#2563eb", alpha=0.88, label="Mode B W-BLR LR FPR (%)")
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels_b, fontsize=7.5)
        ax.set_xlabel("Artifact Flag Rate (% Pred >= 2)")
        ax.set_title("B. Real Lesion Cohorts: Raw vs. Mode B W-BLR QC FPR")
        ax.set_xlim(0, 108)
        ax.legend(fontsize=8)
        ax.grid(axis="x", alpha=0.25)

    # Panel C: Lesion volume vs IQM Spearman correlations across cohorts
    ax = axes[1, 0]
    corr_rows = {}
    for coh, cdata in cohorts_d.items():
        vc = cdata.get("lesion_vol_spearman", {})
        if vc:
            corr_rows[coh.split("_")[0]] = vc
    if corr_rows:
        cdf_p = pd.DataFrame(corr_rows).T
        cols_keep = [c for c in ["iqm_cjv", "iqm_inu_range", "iqm_efc", "iqm_fwhm_avg", "vol_bpf", "raw_prob_LR", "wblr_prob_LR"] if c in cdf_p.columns]
        cdf_p = cdf_p[cols_keep]
        im = ax.imshow(cdf_p.to_numpy(dtype=np.float64), cmap="coolwarm", vmin=-1.0, vmax=1.0, aspect="auto")
        ax.set_xticks(range(len(cols_keep)))
        ax.set_xticklabels([c.replace("iqm_", "") for c in cols_keep], rotation=30, ha="right", fontsize=8)
        ax.set_yticks(range(len(cdf_p)))
        ax.set_yticklabels(cdf_p.index, fontsize=9)
        for i in range(cdf_p.shape[0]):
            for j in range(cdf_p.shape[1]):
                val = cdf_p.iloc[i, j]
                if np.isfinite(val):
                    ax.text(j, i, f"{val:+.2f}", ha="center", va="center", fontsize=8, color="black")
        plt.colorbar(im, ax=ax, shrink=0.85, label="Spearman rho with Lesion Vol")
        ax.set_title("C. Real Lesion Volume vs. Blind IQMs & QC Probability")

    # Panel D: Multi-vendor WMH 2017 Harmonization (Site eta2 & Site RF AUC)
    ax = axes[1, 1]
    t1_wmh = wmh_res.get("T1w", {}).get("methods", {})
    fl_wmh = wmh_res.get("FLAIR", {}).get("methods", {})
    m_names = list(t1_wmh.keys())
    if m_names:
        x = np.arange(len(m_names))
        w = 0.28
        ax.bar(x - w / 2, [t1_wmh[m]["site_rf_auc_ovr"] for m in m_names], width=w, color="#2563eb", label="T1w Site RF AUC")
        if fl_wmh:
            ax.bar(x + w / 2, [fl_wmh.get(m, {}).get("site_rf_auc_ovr", 0.0) for m in m_names], width=w, color="#dc2626", label="FLAIR Site RF AUC")
        ax.axhline(0.5, color="#111827", linestyle="--", linewidth=1.0, label="Chance (0.50)")
        ax.set_xticks(x)
        ax.set_xticklabels(m_names, rotation=20, ha="right", fontsize=8.5)
        ax.set_ylabel("5-Fold Site Classification AUC (OvR)")
        ax.set_ylim(0, 1.08)
        ax.set_title("D. Multi-Vendor WMH 2017 Harmonization (3 Vendors)")
        ax.legend(fontsize=8)
        ax.grid(axis="y", alpha=0.25)

    out_fig = OUT_DIR / "fig1_stage3a_real_lesion_audit.png"
    fig.savefig(out_fig, dpi=180)
    plt.close(fig)
    return out_fig


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 3A real lesion empirical audit.")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--cohorts", nargs="*", default=None, help="Optional subset of cohorts to process")
    ap.add_argument("--run-mriqc", action="store_true", help="Run targeted 24-scan official MRIQC 24.0.2 audit")
    ap.add_argument("--mriqc-nprocs", type=int, default=6)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    phys_jobs, iqm_jobs = build_cohort_jobs()
    only = set(args.cohorts) if args.cohorts else None

    print(f"Discovered physics cohorts: { {k: len(v) for k, v in phys_jobs.items()} }", flush=True)
    print(f"Discovered intact IQM cohorts: { {k: len(v) for k, v in iqm_jobs.items()} }", flush=True)

    # Part A: Multi-contrast physics (per-cohort cached TSVs)
    all_phys: list[pd.DataFrame] = []
    for coh, jobs in sorted(phys_jobs.items()):
        cache = OUT_DIR / f"physics_{coh}.tsv"
        if only and coh not in only:
            if cache.exists():
                all_phys.append(pd.read_csv(cache, sep="\t"))
            continue
        if cache.exists() and len(pd.read_csv(cache, sep="\t")) > 0:
            print(f"[Part A] Reusing cached physics for {coh} ({cache.name})", flush=True)
            all_phys.append(pd.read_csv(cache, sep="\t"))
            continue
        if not jobs:
            continue
        t0 = time.time()
        print(f"[Part A] Extracting multi-contrast lesion physics for {coh} ({len(jobs)} subjects)...", flush=True)
        rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_physics_job, j) for j in jobs]
            for fut in as_completed(futs):
                rows.extend(fut.result())
        df_c = pd.DataFrame(rows)
        df_c.to_csv(cache, sep="\t", index=False)
        all_phys.append(df_c)
        print(f"  [{coh}] Done: {len(df_c)} rows in {time.time() - t0:.1f}s", flush=True)

    phys_df = pd.concat(all_phys, ignore_index=True) if all_phys else pd.DataFrame()
    if not phys_df.empty:
        phys_df.to_csv(OUT_DIR / "all_real_lesion_physics.tsv", sep="\t", index=False)

    # Part B: Blind IQMs + volumetrics on all intact scans (per-cohort cached TSVs)
    all_iqm: list[pd.DataFrame] = []
    for coh, jobs in sorted(iqm_jobs.items()):
        cache = OUT_DIR / f"iqms_{coh}.tsv"
        if only and coh not in only:
            if cache.exists():
                all_iqm.append(pd.read_csv(cache, sep="\t"))
            continue
        if cache.exists() and len(pd.read_csv(cache, sep="\t")) >= len(jobs) and len(jobs) > 0:
            print(f"[Part B] Reusing cached IQMs for {coh} ({cache.name})", flush=True)
            all_iqm.append(pd.read_csv(cache, sep="\t"))
            continue
        if not jobs:
            continue
        t0 = time.time()
        print(f"[Part B] Extracting blind IQMs + volumetrics for {coh} ({len(jobs)} intact scans)...", flush=True)
        rows_q: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_iqm_job, j) for j in jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                rows_q.append(fut.result())
                if idx % 20 == 0 or idx == len(jobs):
                    print(f"  [{coh}] {idx}/{len(jobs)} scans ({time.time() - t0:.0f}s)", flush=True)
        df_q = pd.DataFrame(rows_q)
        df_q.to_csv(cache, sep="\t", index=False)
        all_iqm.append(df_q)

    iqm_df = pd.concat(all_iqm, ignore_index=True) if all_iqm else pd.DataFrame()
    if not iqm_df.empty:
        iqm_df.to_csv(OUT_DIR / "all_real_lesion_iqms.tsv", sep="\t", index=False)

    # Aggregate empirical multi-contrast physics priors
    physics_summary: dict[str, Any] = {}
    if not phys_df.empty and "ratio_to_wm" in phys_df.columns:
        valid_p = phys_df[phys_df["ratio_to_wm"].notna()].copy()
        for (pat, comp, mod), g in valid_p.groupby(["pathology", "compartment", "modality"]):
            key = f"{pat}__{comp}__{mod}"
            physics_summary[key] = {
                "n": int(len(g)),
                "vol_cm3_median": round(float(g["vol_cm3"].median()), 3),
                "vol_cm3_iqr": [
                    round(float(g["vol_cm3"].quantile(0.25)), 3),
                    round(float(g["vol_cm3"].quantile(0.75)), 3),
                ],
                "ratio_to_wm_median": round(float(g["ratio_to_wm"].median()), 4),
                "ratio_to_wm_iqr": [
                    round(float(g["ratio_to_wm"].quantile(0.25)), 4),
                    round(float(g["ratio_to_wm"].quantile(0.75)), 4),
                ],
                "ratio_to_gm_median": round(float(g["ratio_to_gm"].median()), 4),
                "z_vs_wm_median": round(float(g["z_vs_wm"].median()), 3),
                "lesion_cv_median": round(float(g["lesion_cv"].median()), 4),
            }

    print("\n[Part B/C] Running frozen MR-ART QC FPR audit & WMH 2017 multi-vendor harmonization...", flush=True)
    mrart_models, mrart_full, mrart_clean = fit_mrart_qc_models()
    qc_res = evaluate_cohort_qc_fpr(iqm_df, mrart_models, mrart_full, mrart_clean)

    # Part B2: Real focal-pathology lesion-masked (`exclude_mask`) QC audit on non-aging cohorts
    focal_cohorts = ("ds001226_btc_preop", "episurg", "ds004884_arc_stroke", "ds004199_bonn_fcd")
    masked_jobs = [
        j
        for coh in focal_cohorts
        for j in iqm_jobs.get(coh, [])
        if j.get("modality") == "T1w" and j.get("pathology") != "control" and j.get("mask_path")
    ]
    masked_cache = OUT_DIR / "masked_focal_iqms.tsv"
    if masked_cache.exists() and len(pd.read_csv(masked_cache, sep="\t")) >= len(masked_jobs) - 2 and masked_jobs:
        print(f"[Part B2] Reusing cached lesion-masked focal IQMs ({masked_cache.name})", flush=True)
        masked_focal_df = pd.read_csv(masked_cache, sep="\t")
    elif masked_jobs:
        t0_m = time.time()
        print(f"[Part B2] Extracting lesion-masked (`exclude_mask`) IQMs on {len(masked_jobs)} real focal-lesion scans...", flush=True)
        m_rows: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_worker_iqm_masked_job, j) for j in masked_jobs]
            for idx, fut in enumerate(as_completed(futs), 1):
                m_rows.append(fut.result())
                if idx % 20 == 0 or idx == len(masked_jobs):
                    print(f"  [Part B2] {idx}/{len(masked_jobs)} focal scans ({time.time() - t0_m:.0f}s)", flush=True)
        masked_focal_df = pd.DataFrame(m_rows)
        masked_focal_df.to_csv(masked_cache, sep="\t", index=False)
    else:
        masked_focal_df = pd.DataFrame()

    focal_masked_audit: dict[str, Any] = {}
    if not masked_focal_df.empty:
        mf_ok = masked_focal_df[masked_focal_df["status"] == "ok"].copy()
        # Build paired table for focal cohorts where controls stay unmasked and lesion scans use masked IQMs
        iqm_masked_combined = iqm_df[iqm_df["cohort"].isin(focal_cohorts)].copy().reset_index(drop=True)
        iqm_cols_m = [c for c in mf_ok.columns if c.startswith("iqm_") and c in iqm_masked_combined.columns]
        key_map = mf_ok.set_index(["cohort", "group", "subject"])[iqm_cols_m].to_dict(orient="index")
        n_replaced = 0
        for row_i, r in iqm_masked_combined.iterrows():
            k = (r["cohort"], r["group"], r["subject"])
            if k in key_map:
                for col_m, val_m in key_map[k].items():
                    iqm_masked_combined.at[row_i, col_m] = val_m
                n_replaced += 1
        qc_masked_res = evaluate_cohort_qc_fpr(iqm_masked_combined, mrart_models, mrart_full, mrart_clean)
        comp_by_cohort: dict[str, Any] = {}
        for coh in focal_cohorts:
            if coh not in qc_res["cohorts"] or coh not in qc_masked_res["cohorts"]:
                continue
            u_c = qc_res["cohorts"][coh]
            m_c = qc_masked_res["cohorts"][coh]
            grp_comp: dict[str, Any] = {}
            for grp, u_g in u_c["groups"].items():
                if grp not in m_c["groups"]:
                    continue
                m_g = m_c["groups"][grp]
                grp_comp[grp] = {
                    "n": u_g["n"],
                    "pathology": u_g["pathology"],
                    "median_lesion_cm3": u_g["median_lesion_cm3"],
                    "unmasked_cjv": u_g["mean_cjv"],
                    "masked_cjv": m_g["mean_cjv"],
                    "unmasked_inu_range": u_g["mean_inu_range"],
                    "masked_inu_range": m_g["mean_inu_range"],
                    "unmasked_wblr_fpr_LR": u_g.get("wblr_fpr_LR"),
                    "masked_wblr_fpr_LR": m_g.get("wblr_fpr_LR"),
                    "unmasked_wblr_fpr_HGB": u_g.get("wblr_fpr_HGB"),
                    "masked_wblr_fpr_HGB": m_g.get("wblr_fpr_HGB"),
                    "unmasked_wblr_prob_LR": u_g.get("wblr_prob_LR"),
                    "masked_wblr_prob_LR": m_g.get("wblr_prob_LR"),
                }
            comp_by_cohort[coh] = {
                "groups": grp_comp,
                "unmasked_lesion_vol_spearman": u_c.get("lesion_vol_spearman", {}),
                "masked_lesion_vol_spearman": m_c.get("lesion_vol_spearman", {}),
            }
        focal_masked_audit = {
            "n_focal_scans_masked": int(n_replaced),
            "cohorts": comp_by_cohort,
        }

    wmh_res = run_wmh_multivendor_harmonization(iqm_df)

    mriqc_res: dict[str, Any] = {"skipped": True}
    if args.run_mriqc or (OUT_DIR / "mriqc_real_out" / "group_T1w.tsv").exists():
        mriqc_res = run_targeted_mriqc_real_audit(iqm_df, nprocs=args.mriqc_nprocs)

    fig_path = plot_real_audit_figure(phys_df, qc_res, wmh_res)

    report = {
        "stage": "3A-real-audit",
        "cohorts_processed_physics": sorted(phys_df["cohort"].dropna().unique().tolist()) if not phys_df.empty else [],
        "cohorts_processed_iqms": sorted(iqm_df["cohort"].dropna().unique().tolist()) if not iqm_df.empty else [],
        "n_physics_rows": int(len(phys_df)),
        "n_iqm_scans": int(len(iqm_df)),
        "empirical_lesion_physics": physics_summary,
        "real_qc_fpr_audit": qc_res,
        "focal_lesion_masked_qc_audit": focal_masked_audit,
        "wmh_multivendor_harmonization": wmh_res,
        "official_mriqc24_real_audit": mriqc_res,
        "figure": str(fig_path.relative_to(REPO_ROOT)),
    }
    REF_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved reference JSON: {REF_JSON}", flush=True)
    print(f"Saved figure: {fig_path}", flush=True)


if __name__ == "__main__":
    main()
