"""Fast High-ROI Derivative (2.3): Full-43 IQM Re-Extraction & V1.4 Clinical Lesion Audit (n=315).

Re-extracts the full 43-metric structural IQM suite (both unmasked and `exclude_mask`, sharing the
resolved ICV brain mask per scan for 2x throughput) across all:
  - 145 real focal clinical T1w scans (Stage 3A: ARC stroke, EPISURG cavity, Bonn FCD, BTC pre-op tumor)
  - 170 real 5-scanner WMH 2017 clinical T1w scans (including unseen GE 1.5T & Philips VU PET/MR)

Evaluates:
  1. Standard physics-signed `cloglog` `Q_abs` (`DEFAULT_T1W_Q_ABS_PRESET`): unmasked vs. `exclude_mask`
  2. Mask-free clinical `Q_abs` (`DEFAULT_T1W_CLINICAL_Q_ABS_PRESET`): unmasked vs. `exclude_mask`
  3. Per-cohort & 5-scanner WMH lesion-volume confounding (`Spearman rho`, `<50` rate, median shift)

Outputs:
  - `benchmark_output/13c_stage3a_wmh_full43_lesion_audit/full43_lesion_unmasked.tsv`
  - `benchmark_output/13c_stage3a_wmh_full43_lesion_audit/full43_lesion_masked.tsv`
  - `benchmarks/references/validation_v1_stage3a_wmh_full43_lesions.json`
  - `benchmark_output/13c_stage3a_wmh_full43_lesion_audit/fig1_full43_lesion_audit.png`
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_from_to
from scipy.stats import spearmanr

from ghibli.iqm.quality_index import load_default_t1w_q_abs_model
from ghibli.iqm.structural import _resolve_icv_mask, extract_structural_iqms

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "benchmark_output" / "13c_stage3a_wmh_full43_lesion_audit"
REF_JSON = REPO / "benchmarks" / "references" / "validation_v1_stage3a_wmh_full43_lesions.json"


def _resolve_wmh_mask_path(scan_path: Path) -> Path | None:
    # WMH layout: .../<site>/<subj>/orig/3DT1.nii.gz -> .../<site>/<subj>/wmh.nii.gz
    cand = scan_path.parent.parent / "wmh.nii.gz"
    return cand if cand.exists() else None


def _process_one(job: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    t0 = time.perf_counter()
    scan_p = Path(job["scan_path"])
    mask_p = Path(job["mask_path"]) if job.get("mask_path") else None

    img = nib.as_closest_canonical(nib.load(str(scan_p)))
    vol = np.nan_to_num(np.asarray(img.dataobj, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if vol.ndim == 4:
        vol = vol[..., 0]
        img = nib.Nifti1Image(vol, img.affine, img.header)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    aff = np.asarray(img.affine, dtype=np.float64)

    # Resolve ICV brain mask once and share across unmasked & masked extraction
    brain, _, _ = _resolve_icv_mask(vol, aff, modality="T1w", icv_mask=None, device="cpu")
    iqm_unm = extract_structural_iqms(vol, zooms=zooms, affine=aff, modality="T1w", icv_mask=brain, device="cpu")

    excl: np.ndarray | None = None
    mask_voxels = 0
    if mask_p is not None and mask_p.exists():
        m_img = nib.as_closest_canonical(nib.load(str(mask_p)))
        m_data = np.asarray(m_img.dataobj)
        if m_data.ndim == 4:
            m_data = m_data[..., 0]
            m_img = nib.Nifti1Image(m_data, m_img.affine, m_img.header)
        if m_data.shape == vol.shape and np.allclose(m_img.affine, aff, atol=1e-2):
            raw_m = m_data
        else:
            raw_m = np.asarray(resample_from_to(m_img, img, order=0).dataobj)
        if job["cohort"] == "wmh_2017":
            excl = np.round(raw_m).astype(np.int16) == 1
        else:
            excl = raw_m > 0.5
        mask_voxels = int((excl & brain).sum())

    if excl is not None and mask_voxels > 0:
        iqm_msk = extract_structural_iqms(
            vol, zooms=zooms, affine=aff, modality="T1w", icv_mask=brain, exclude_mask=excl, device="cpu"
        )
    else:
        iqm_msk = dict(iqm_unm)

    elapsed = round(time.perf_counter() - t0, 2)
    meta = {
        "cohort": job["cohort"],
        "pathology": job["pathology"],
        "site": job["site"],
        "subject": job["subject"],
        "lesion_vol_cm3": float(job["lesion_vol_cm3"]),
        "scan_path": str(scan_p),
        "mask_voxels_in_brain": mask_voxels,
        "elapsed_s": elapsed,
    }
    row_u = {**meta, **{f"iqm_{k}": v for k, v in iqm_unm.items()}}
    row_m = {**meta, **{f"iqm_{k}": v for k, v in iqm_msk.items()}}
    return row_u, row_m


def _build_jobs() -> list[dict[str, Any]]:
    lm = pd.read_csv(REPO / "benchmark_output/08a_stage3a_real_lesion_audit/masked_focal_iqms.tsv", sep="\t")
    la = pd.read_csv(REPO / "benchmark_output/08a_stage3a_real_lesion_audit/all_real_lesion_iqms.tsv", sep="\t")
    lm_t1 = lm[lm["modality"] == "T1w"].merge(
        la[la["modality"] == "T1w"][["scan_path", "lesion_vol_cm3"]].drop_duplicates("scan_path"),
        on="scan_path",
        how="left",
    )

    jobs: list[dict[str, Any]] = []
    for _, r in lm_t1.iterrows():
        jobs.append(
            {
                "cohort": str(r["cohort"]),
                "pathology": str(r["pathology"]),
                "site": str(r["site"]),
                "subject": str(r["subject"]),
                "lesion_vol_cm3": float(r["lesion_vol_cm3"]) if pd.notna(r["lesion_vol_cm3"]) else 0.0,
                "scan_path": str(r["scan_path"]),
                "mask_path": str(r["mask_path"]) if pd.notna(r["mask_path"]) else "",
            }
        )

    wm = pd.read_csv(REPO / "benchmark_output/08c_stage3a_wmh_5scanner/wmh_5scanner_all_iqms.tsv", sep="\t")
    wm_t1 = wm[wm["modality"] == "T1w"].copy()
    for _, r in wm_t1.iterrows():
        sp = Path(str(r["scan_path"]))
        mp = _resolve_wmh_mask_path(sp)
        jobs.append(
            {
                "cohort": "wmh_2017",
                "pathology": "wmh",
                "site": str(r["site"]),
                "subject": str(r["subject"]),
                "lesion_vol_cm3": float(r["wmh_vol_cm3"]) if pd.notna(r["wmh_vol_cm3"]) else 0.0,
                "scan_path": str(sp),
                "mask_path": str(mp) if mp is not None else "",
            }
        )
    return jobs


def _summarize_group(df_u: pd.DataFrame, df_m: pd.DataFrame) -> dict[str, Any]:
    vol = df_u["lesion_vol_cm3"].to_numpy(dtype=float)

    def _stats(arr: np.ndarray) -> dict[str, Any]:
        rho = float(spearmanr(arr, vol).statistic) if len(arr) >= 4 and np.std(vol) > 1e-9 else float("nan")
        return {
            "median": round(float(np.median(arr)), 2),
            "pct_lt_50": round(float(np.mean(arr < 50.0) * 100.0), 1),
            "rho_vs_vol": round(rho, 4) if np.isfinite(rho) else None,
        }

    return {
        "n": int(len(df_u)),
        "median_vol_cm3": round(float(np.median(vol)), 2),
        "std_unmasked": _stats(df_u["q_abs_std"].to_numpy()),
        "std_exclude_mask": _stats(df_m["q_abs_std"].to_numpy()),
        "clinical_maskfree": _stats(df_u["q_abs_clin"].to_numpy()),
        "clinical_exclude_mask": _stats(df_m["q_abs_clin"].to_numpy()),
    }


def _make_figure(summary: dict[str, Any], out_png: Path) -> None:
    cohorts = list(summary["by_cohort"].keys())
    labels = [c.replace("ds004884_", "").replace("ds004199_", "").replace("ds001226_", "") for c in cohorts]
    r_std_u = [abs(summary["by_cohort"][c]["std_unmasked"]["rho_vs_vol"] or 0.0) for c in cohorts]
    r_std_m = [abs(summary["by_cohort"][c]["std_exclude_mask"]["rho_vs_vol"] or 0.0) for c in cohorts]
    r_cln_u = [abs(summary["by_cohort"][c]["clinical_maskfree"]["rho_vs_vol"] or 0.0) for c in cohorts]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)
    x = np.arange(len(cohorts))
    w = 0.26
    ax1.bar(x - w, r_std_u, w, color="#d62728", alpha=0.85, label="Standard Q_abs (unmasked)")
    ax1.bar(x, r_std_m, w, color="#257de0", alpha=0.88, label="Standard Q_abs (exclude_mask)")
    ax1.bar(x + w, r_cln_u, w, color="#00b894", alpha=0.90, label="Clinical Q_abs (mask-free)")
    ax1.set_xticks(x, labels, rotation=18, ha="right")
    ax1.set_ylim(0, 0.85)
    ax1.set_ylabel("|Spearman ρ(Q_abs, Lesion Volume)| (↓ better)")
    ax1.set_title("A. Full-43 Lesion Confounding Across 5 Real Cohorts (n=315)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8.2)
    ax1.grid(axis="y", alpha=0.25)

    # Panel B: Median Q_abs shift under exclude_mask vs unmasked
    m_std_u = [summary["by_cohort"][c]["std_unmasked"]["median"] for c in cohorts]
    m_std_m = [summary["by_cohort"][c]["std_exclude_mask"]["median"] for c in cohorts]
    m_cln_u = [summary["by_cohort"][c]["clinical_maskfree"]["median"] for c in cohorts]
    ax2.bar(x - w, m_std_u, w, color="#d62728", alpha=0.85, label="Standard Q_abs (unmasked)")
    ax2.bar(x, m_std_m, w, color="#257de0", alpha=0.88, label="Standard Q_abs (exclude_mask)")
    ax2.bar(x + w, m_cln_u, w, color="#00b894", alpha=0.90, label="Clinical Q_abs (mask-free)")
    ax2.axhline(50.0, color="#444", ls="--", lw=1.0)
    ax2.set_xticks(x, labels, rotation=18, ha="right")
    ax2.set_ylim(0, 85)
    ax2.set_ylabel("Median Zero-Shot Q_abs (0–100)")
    ax2.set_title("B. Median Usability Recovery (n=315 Clinical T1w)", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=8.2)
    ax2.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    unm_tsv = OUT_DIR / "full43_lesion_unmasked.tsv"
    msk_tsv = OUT_DIR / "full43_lesion_masked.tsv"

    t0 = time.perf_counter()
    jobs = _build_jobs()
    print(f"Extracting full-43 structural IQMs (unmasked + exclude_mask) for {len(jobs)} real clinical T1w scans on {args.workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        results = list(ex.map(_process_one, jobs))

    df_u = pd.DataFrame([r[0] for r in results])
    df_m = pd.DataFrame([r[1] for r in results])

    mod_std = load_default_t1w_q_abs_model(link="cloglog", clinical_lesion_robust=False)
    mod_clin = load_default_t1w_q_abs_model(link="cloglog", clinical_lesion_robust=True)
    for df in (df_u, df_m):
        df["q_abs_std"] = np.round(mod_std.predict_q_abs(df), 2)
        df["q_abs_clin"] = np.round(mod_clin.predict_q_abs(df), 2)

    df_u.to_csv(unm_tsv, sep="\t", index=False)
    df_m.to_csv(msk_tsv, sep="\t", index=False)

    summary: dict[str, Any] = {
        "benchmark": "13c_stage3a_wmh_full43_lesion_audit",
        "n_total_scans": int(len(df_u)),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "workers": int(args.workers),
        "overall": _summarize_group(df_u, df_m),
        "by_cohort": {
            str(coh): _summarize_group(df_u[df_u["cohort"] == coh], df_m[df_m["cohort"] == coh])
            for coh in sorted(df_u["cohort"].unique())
        },
        "wmh_by_scanner": {
            str(s): _summarize_group(
                df_u[(df_u["cohort"] == "wmh_2017") & (df_u["site"] == s)],
                df_m[(df_m["cohort"] == "wmh_2017") & (df_m["site"] == s)],
            )
            for s in sorted(df_u.loc[df_u["cohort"] == "wmh_2017", "site"].unique())
        },
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(summary, indent=2) + "\n")
    fig_path = OUT_DIR / "fig1_full43_lesion_audit.png"
    _make_figure(summary, fig_path)
    print(json.dumps(summary, indent=2))
    print(f"Saved: {REF_JSON} & {fig_path}", flush=True)


if __name__ == "__main__":
    main()
