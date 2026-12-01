"""Stage 2 (Phase 2.1): Empirical Multi-Site, Scanner-Upgrade & Scan-Rescan Variance Extraction.

Extracts blind `ghibli` IQMs (resumable/cached per dataset & modality) across real traveling-subject
datasets to empirically ground `SiteProfileConfig` (`configs/sites_catalog.yaml`) and Stage 2
harmonization benchmarks without circularity:

- ON-Harmony (`ds004712`): 20 subjects x 6-8 3T scanners (Siemens, GE, Philips) + 9 subjects with
  6 within-scanner repeats -> separates between-scanner variance from scan-rescan session variance.
- SPINS (`ds003011`): 4 traveling human phantoms across 3 sites with mid-study scanner upgrades
  (Siemens Tim Trio -> Prisma_fit; GE MR750 -> Prisma; GE Signa HDxt -> Prisma).
- SRPBS Traveling Subject: 9 subjects x 12 3T scanners + optional cross-check against precomputed
  MRIQC `group_T1w.tsv` / `group_bold.tsv`.

Writes lightweight aggregate targets (zero subject-level rows) to
`benchmarks/references/stage2_empirical_site_targets.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from ghibli.harmonization.audit import run_harmonization_audit
from ghibli.io.bids import BIDSScan, discover_bids_scans, load_bids_scan
from ghibli.io.orientation import (
    canonicalize_to_ras_with_transform,
    reorient_bvecs_to_ras,
    resolve_encoding_axes,
)
from ghibli.iqm.extractor import extract_iqms

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_ROOT = REPO_ROOT.parent / "data"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance"
DEFAULT_REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2_empirical_site_targets.json"

CORE_IQMS_BY_MODALITY: dict[str, list[str]] = {
    "T1w": [
        "iqm_cjv",
        "iqm_cnr",
        "iqm_efc",
        "iqm_fber",
        "iqm_fwhm_avg",
        "iqm_fwhm_x",
        "iqm_fwhm_y",
        "iqm_fwhm_z",
        "iqm_inu_med",
        "iqm_inu_range",
        "iqm_snr_wm",
        "iqm_snr_gm",
        "iqm_snr_total",
        "iqm_snrd_total",
        "iqm_wm2max",
        "iqm_summary_bg_mean",
        "iqm_summary_bg_stdv",
        "iqm_qi1",
        "iqm_qi2",
    ],
    "T2w": [
        "iqm_cjv",
        "iqm_cnr",
        "iqm_efc",
        "iqm_fber",
        "iqm_fwhm_avg",
        "iqm_fwhm_x",
        "iqm_fwhm_y",
        "iqm_fwhm_z",
        "iqm_inu_med",
        "iqm_inu_range",
        "iqm_snr_wm",
        "iqm_snr_gm",
        "iqm_snr_total",
        "iqm_snrd_total",
        "iqm_wm2max",
        "iqm_summary_bg_mean",
        "iqm_summary_bg_stdv",
        "iqm_qi1",
        "iqm_qi2",
    ],
    "bold": [
        "iqm_snr",
        "iqm_efc",
        "iqm_fber",
        "iqm_fwhm_avg",
        "iqm_gsr_x",
        "iqm_gsr_y",
        "iqm_tsnr",
        "iqm_tsnr_iqr",
        "iqm_dvars_nstd",
        "iqm_dvars_std",
        "iqm_dvars_vstd",
        "iqm_fd_mean",
        "iqm_aqi",
        "iqm_aor",
        "iqm_global_signal_cv",
        "iqm_temporal_drift_slope",
    ],
    "dwi": [
        "iqm_raw_neighbor_corr",
        "iqm_raw_num_bad_slices",
        "iqm_raw_coherence_index",
        "iqm_raw_b0_snr",
        "iqm_snr_shell_high",
        "iqm_piesno_sigma",
        "iqm_efc_b0",
        "iqm_gsr_x_b0",
        "iqm_gsr_y_b0",
        "iqm_fwhm_avg_b0",
        "iqm_mean_fd",
    ],
}

ON_HARMONY_SCANNER_LABELS: dict[str, tuple[str, str, int]] = {
    "NOT1ACH": ("Philips", "Achieva", 32),
    "NOT2ING": ("Philips", "Ingenia", 32),
    "NOT3GEM": ("GE", "Discovery_MR750", 32),
    "NOT4GEP": ("GE", "SIGNA_Premier_48ch", 48),
    "OXF4GEP": ("GE", "SIGNA_Premier_21ch", 21),
    "OXF1PRI": ("Siemens", "Prisma_32ch", 32),
    "OXF2PRI": ("Siemens", "Prisma_64ch", 64),
    "OXF3TRI": ("Siemens", "TrioTim_32ch", 32),
}

SPINS_SCANNER_LABELS: dict[str, tuple[str, str, int]] = {
    "CMH": ("GE", "Discovery_MR750", 8),
    "CMP": ("Siemens", "Prisma_64ch", 64),
    "MRC": ("Siemens", "TrioTim_32ch", 32),
    "MRP": ("Siemens", "Prisma_fit_64ch", 64),
    "ZHH": ("GE", "Signa_HDxt", 8),
    "ZHP": ("Siemens", "Prisma_64ch", 64),
}

SPINS_UPGRADE_PAIRS: list[tuple[str, str, str]] = [
    ("MRC_to_MRP_Trio_to_Prisma", "MRC", "MRP"),
    ("CMH_to_CMP_GE750_to_Prisma", "CMH", "CMP"),
    ("ZHH_to_ZHP_GESigna_to_Prisma", "ZHH", "ZHP"),
]


def _is_materialized(path: Path) -> bool:
    """Return True if a (possibly git-annex symlinked) NIfTI file is actually present on disk."""
    try:
        return path.exists() and path.stat().st_size > 1024
    except OSError:
        return False


def _parse_site_and_repeat(dataset: str, scan: BIDSScan, sidecar: dict[str, Any]) -> dict[str, Any]:
    """Derive canonical scanner/site_id, vendor, model, coil, and repeat_index from BIDS metadata."""
    ses = scan.session or ""
    if dataset == "on_harmony":
        m = re.match(r"^([A-Z0-9]+?)(\d{3})$", ses)
        scanner = m.group(1) if m else ses
        repeat_idx = int(m.group(2)) if m else 1
        vendor, model, coils = ON_HARMONY_SCANNER_LABELS.get(
            scanner,
            (
                str(sidecar.get("Manufacturer", "Unknown")),
                str(sidecar.get("ManufacturersModelName", "Unknown")),
                0,
            ),
        )
        return {
            "site_id": scanner,
            "repeat_idx": repeat_idx,
            "vendor": vendor,
            "model": model,
            "coil_count_nominal": coils,
        }

    if dataset == "spins":
        m = re.match(r"^Y(\d+)([A-Z]+)$", ses)
        year = int(m.group(1)) if m else 1
        scanner = m.group(2) if m else ses
        vendor, model, coils = SPINS_SCANNER_LABELS.get(
            scanner,
            (
                str(sidecar.get("Manufacturer", "Unknown")),
                str(sidecar.get("ManufacturersModelName", "Unknown")),
                0,
            ),
        )
        return {
            "site_id": scanner,
            "repeat_idx": year,
            "vendor": vendor,
            "model": model,
            "coil_count_nominal": coils,
        }

    # SRPBS or generic multi-site BIDS: parse site token from session/participant/sidecar
    manuf = str(sidecar.get("Manufacturer", "Unknown")).strip()
    model = str(sidecar.get("ManufacturersModelName", "Unknown")).strip()
    if dataset == "srpbs":
        m = re.match(r"^site([A-Za-z0-9]+?)(?:d(\d+))?$", ses)
        site_id = m.group(1) if m else ses.replace("site", "")
        day_idx = int(m.group(2)) if (m and m.group(2)) else 1
        run_num = int(scan.entities.get("run", "1") or "1") if str(scan.entities.get("run", "")).isdigit() else 1
        repeat_idx = (day_idx - 1) * 10 + run_num
        return {
            "site_id": site_id,
            "repeat_idx": repeat_idx,
            "vendor": manuf or "Unknown",
            "model": model or "Unknown",
            "coil_count_nominal": 0,
        }

    station = str(sidecar.get("StationName", "") or sidecar.get("InstitutionName", "")).strip()
    if ses:
        site_id = re.sub(r"[^A-Za-z0-9_-]+", "_", ses)
    elif station:
        site_id = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{manuf}_{model}_{station}")[:40]
    else:
        site_id = re.sub(r"[^A-Za-z0-9_-]+", "_", f"{manuf}_{model}")[:40]
    return {
        "site_id": site_id,
        "repeat_idx": int(scan.entities.get("run", "1") or "1")
        if str(scan.entities.get("run", "")).isdigit()
        else 1,
        "vendor": manuf or "Unknown",
        "model": model or "Unknown",
        "coil_count_nominal": 0,
    }


def _dwi_num_volumes(scan: BIDSScan) -> int:
    """Fast check of DWI volume count without loading full 4D array."""
    if scan.bval_path is not None and _is_materialized(scan.bval_path):
        try:
            vals = np.loadtxt(str(scan.bval_path))
            return int(np.atleast_1d(vals).size)
        except Exception:
            pass
    try:
        img = nib.load(str(scan.nifti_path))
        return int(img.shape[3]) if len(img.shape) >= 4 else 1
    except Exception:
        return 0


def _extract_one_scan(dataset: str, scan: BIDSScan, device: str = "cpu") -> dict[str, Any]:
    """Compute blind ghibli IQMs for one BIDS scan (strictly single-threaded per worker)."""
    import SimpleITK as sitk
    import torch

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(1)

    loaded = load_bids_scan(scan)
    data, affine, zooms, ornt = canonicalize_to_ras_with_transform(loaded.img)
    _, _, sl_axis = resolve_encoding_axes(loaded.sidecar, scan.modality, ornt_transform=ornt)
    bvecs_ras = reorient_bvecs_to_ras(loaded.bvecs, ornt) if loaded.bvecs is not None else None

    iqms = extract_iqms(
        data,
        modality=scan.modality,
        zooms=zooms,
        affine=affine,
        bvals=loaded.bvals,
        bvecs=bvecs_ras,
        slice_axis=sl_axis,
        device=device,
    )
    meta = _parse_site_and_repeat(dataset, scan, loaded.sidecar)
    row: dict[str, Any] = {
        "dataset": dataset,
        "scan_id": scan.base_id,
        "subject": scan.subject,
        "session": scan.session or "",
        "modality": scan.modality,
        "site_id": meta["site_id"],
        "repeat_idx": meta["repeat_idx"],
        "vendor": meta["vendor"],
        "model": meta["model"],
        "coil_count_nominal": meta["coil_count_nominal"],
        "manufacturer_raw": str(loaded.sidecar.get("Manufacturer", "")),
        "model_raw": str(loaded.sidecar.get("ManufacturersModelName", "")),
        "field_strength": float(loaded.sidecar.get("MagneticFieldStrength", np.nan) or np.nan),
        "pe_dir": str(loaded.sidecar.get("PhaseEncodingDirection", "")),
        "ees_ms": round(float(loaded.sidecar.get("EffectiveEchoSpacing", np.nan) or np.nan) * 1000.0, 4)
        if loaded.sidecar.get("EffectiveEchoSpacing") is not None
        else np.nan,
        "zoom_x": round(float(zooms[0]), 4),
        "zoom_y": round(float(zooms[1]), 4),
        "zoom_z": round(float(zooms[2]), 4),
        "n_vols": int(data.shape[3]) if data.ndim == 4 else 1,
        "nifti_path": str(scan.nifti_path),
    }
    for k, v in iqms.items():
        row[f"iqm_{k}"] = float(v)
    return row


def _extract_or_resume(
    dataset: str,
    bids_dir: Path,
    modality: str,
    cache_tsv: Path,
    workers: int,
    min_dwi_vols: int = 15,
    min_bold_vols: int = 20,
) -> pd.DataFrame:
    """Discover materialized BIDS scans for a dataset+modality and extract/resume IQMs."""
    all_scans = discover_bids_scans(bids_dir, modalities=[modality])  # type: ignore[list-item]
    scans = [s for s in all_scans if _is_materialized(s.nifti_path)]

    # Filter out reverse-PE b=0 blip scans (e.g., ON-Harmony dir-PA 6-vol DWI) or duplicated SRPBS T1w copies
    filtered: list[BIDSScan] = []
    for s in scans:
        if dataset == "srpbs" and modality == "T1w" and re.search(r"d([2-9]|\d{2,})$", s.session or ""):
            # SRPBS ATTd2..d5 reuse the exact bit-identical ATTd1 T1w NIfTI volume
            continue
        if modality == "dwi":
            if _dwi_num_volumes(s) < min_dwi_vols:
                continue
        elif modality == "bold":
            try:
                shp = nib.load(str(s.nifti_path)).shape
                if len(shp) < 4 or int(shp[3]) < min_bold_vols:
                    continue
            except Exception:
                continue
        filtered.append(s)
    scans = filtered

    cached_df = pd.DataFrame()
    done_ids: set[str] = set()
    if cache_tsv.exists():
        cached_df = pd.read_csv(cache_tsv, sep="\t")
        if "scan_id" in cached_df.columns:
            done_ids = set(cached_df["scan_id"].astype(str))

    todo = [s for s in scans if s.base_id not in done_ids]
    print(
        f"[{dataset} / {modality}] materialized={len(scans)} | cached={len(done_ids)} | todo={len(todo)}",
        flush=True,
    )

    if todo:
        t0 = time.perf_counter()
        new_rows: list[dict[str, Any]] = []
        chunk_size = max(workers * 4, 8)
        for start in range(0, len(todo), chunk_size):
            batch = todo[start : start + chunk_size]
            if workers <= 1 or len(batch) <= 1:
                batch_rows = [_extract_one_scan(dataset, s, device="cpu") for s in batch]
            else:
                batch_rows = Parallel(n_jobs=workers, prefer="processes")(
                    delayed(_extract_one_scan)(dataset, s, "cpu") for s in batch
                )
            new_rows.extend(batch_rows)
            merged = (
                pd.concat([cached_df, pd.DataFrame(new_rows)], ignore_index=True)
                if not cached_df.empty
                else pd.DataFrame(new_rows)
            )
            merged = merged.drop_duplicates(subset=["scan_id"], keep="last").sort_values("scan_id")
            cache_tsv.parent.mkdir(parents=True, exist_ok=True)
            merged.to_csv(cache_tsv, sep="\t", index=False)
            elapsed = time.perf_counter() - t0
            done_so_far = min(start + len(batch), len(todo))
            print(
                f"  [{dataset}/{modality}] {done_so_far}/{len(todo)} done "
                f"({elapsed:.1f}s, {elapsed / max(done_so_far, 1):.2f}s/scan)",
                flush=True,
            )
        cached_df = pd.read_csv(cache_tsv, sep="\t")

    return cached_df


def _variance_decomposition(df: pd.DataFrame, iqm_cols: list[str], ref_site: str | None) -> dict[str, Any]:
    """Compute site summaries, paired cross-site shifts, and within-scanner scan-rescan repeatability."""
    sites = sorted(df["site_id"].astype(str).unique().tolist())
    per_site: dict[str, dict[str, Any]] = {}
    for s in sites:
        sub = df[df["site_id"].astype(str) == s]
        site_stats: dict[str, Any] = {
            "n_scans": int(len(sub)),
            "n_subjects": int(sub["subject"].nunique()),
            "vendor": str(sub["vendor"].mode().iloc[0]) if "vendor" in sub.columns else "",
            "model": str(sub["model"].mode().iloc[0]) if "model" in sub.columns else "",
            "iqm_medians": {},
            "iqm_iqrs": {},
            "iqm_stds": {},
        }
        for col in iqm_cols:
            vals = pd.to_numeric(sub[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
            if vals.size == 0:
                continue
            q25, q50, q75 = np.percentile(vals, [25.0, 50.0, 75.0])
            site_stats["iqm_medians"][col] = round(float(q50), 5)
            site_stats["iqm_iqrs"][col] = round(float(q75 - q25), 5)
            site_stats["iqm_stds"][col] = round(float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0, 5)
        per_site[s] = site_stats

    # Between-site vs. within-scanner scan-rescan variance decomposition
    # Use first visit per (subject, site) for between-site ANOVA / variance components
    first_visit = (
        df.sort_values(["subject", "site_id", "repeat_idx"])
        .groupby(["subject", "site_id"], as_index=False)
        .first()
    )

    # Identify within-scanner repeat groups: (subject, site_id) with >= 2 scans
    rep_counts = df.groupby(["subject", "site_id"]).size()
    rep_keys = set(rep_counts[rep_counts >= 2].index.tolist())

    metric_decomposition: dict[str, dict[str, Any]] = {}
    for col in iqm_cols:
        fv_vals = pd.to_numeric(first_visit[col], errors="coerce")
        valid = first_visit[fv_vals.notna()].copy()
        valid[col] = fv_vals[fv_vals.notna()]
        if len(valid) < 4:
            continue

        grand_med = float(np.median(valid[col]))
        grand_sd = float(np.std(valid[col], ddof=1))
        site_means = valid.groupby("site_id")[col].mean()
        subj_means = valid.groupby("subject")[col].mean()
        sd_between_sites = float(np.std(site_means, ddof=1)) if len(site_means) > 1 else 0.0
        sd_between_subjects = float(np.std(subj_means, ddof=1)) if len(subj_means) > 1 else 0.0

        # Pooled within-scanner scan-rescan SD across all repeat (subject, site) cells
        within_ss = 0.0
        within_df = 0
        within_cvs: list[float] = []
        for sub_id, site_id in rep_keys:
            cell = df[(df["subject"] == sub_id) & (df["site_id"] == site_id)][col]
            cell_v = pd.to_numeric(cell, errors="coerce").dropna().to_numpy(dtype=np.float64)
            if cell_v.size >= 2:
                within_ss += float(np.sum((cell_v - np.mean(cell_v)) ** 2))
                within_df += int(cell_v.size - 1)
                denom = max(abs(float(np.median(cell_v))), 1e-6)
                within_cvs.append(float(np.std(cell_v, ddof=1) / denom))
        sd_session_retest = float(np.sqrt(within_ss / within_df)) if within_df > 0 else float("nan")
        cv_session_retest = float(np.median(within_cvs)) if within_cvs else float("nan")

        # One-way site eta^2 on subject-centered values (isolates pure site variance from biology)
        valid["subj_centered"] = valid[col] - valid.groupby("subject")[col].transform("mean")
        groups = [
            g["subj_centered"].to_numpy(dtype=np.float64)
            for _, g in valid.groupby("site_id")
            if len(g) >= 2
        ]
        if len(groups) >= 2:
            f_stat, p_val = stats.f_oneway(*groups)
            grand_c = float(np.mean(valid["subj_centered"]))
            ss_b = sum(len(g) * (float(np.mean(g)) - grand_c) ** 2 for g in groups)
            ss_t = float(np.sum((valid["subj_centered"] - grand_c) ** 2)) + 1e-12
            site_eta2 = float(ss_b / ss_t)
        else:
            f_stat, p_val, site_eta2 = 0.0, 1.0, 0.0

        metric_decomposition[col] = {
            "grand_median": round(grand_med, 5),
            "grand_sd": round(grand_sd, 5),
            "sd_between_sites": round(sd_between_sites, 5),
            "sd_between_subjects": round(sd_between_subjects, 5),
            "sd_session_retest": round(sd_session_retest, 5) if np.isfinite(sd_session_retest) else None,
            "cv_session_retest_pct": round(100.0 * cv_session_retest, 3) if np.isfinite(cv_session_retest) else None,
            "site_to_session_sd_ratio": round(sd_between_sites / max(sd_session_retest, 1e-8), 3)
            if np.isfinite(sd_session_retest) and sd_session_retest > 0
            else None,
            "subject_centered_site_eta2": round(site_eta2, 4),
            "subject_centered_site_f": round(float(f_stat), 3) if np.isfinite(f_stat) else None,
            "subject_centered_site_p": float(f"{p_val:.3e}") if np.isfinite(p_val) else None,
            "n_repeat_cells": len(rep_keys),
            "repeat_dof": within_df,
        }

    # Paired relative shifts vs reference scanner (same subject scanned on both)
    paired_vs_ref: dict[str, dict[str, Any]] = {}
    if ref_site is not None and ref_site in sites:
        ref_df = first_visit[first_visit["site_id"] == ref_site].set_index("subject")
        for s in sites:
            if s == ref_site:
                continue
            cur_df = first_visit[first_visit["site_id"] == s].set_index("subject")
            common = sorted(set(ref_df.index) & set(cur_df.index))
            if not common:
                continue
            deltas: dict[str, Any] = {"n_paired_subjects": len(common), "rel_delta_pct": {}}
            for col in iqm_cols:
                r_vals = pd.to_numeric(ref_df.loc[common, col], errors="coerce").to_numpy(dtype=np.float64)
                c_vals = pd.to_numeric(cur_df.loc[common, col], errors="coerce").to_numpy(dtype=np.float64)
                ok = np.isfinite(r_vals) & np.isfinite(c_vals) & (np.abs(r_vals) > 1e-8)
                if int(np.sum(ok)) < 2:
                    continue
                rel = 100.0 * (c_vals[ok] - r_vals[ok]) / np.abs(r_vals[ok])
                q25, q50, q75 = np.percentile(rel, [25.0, 50.0, 75.0])
                deltas["rel_delta_pct"][col] = {
                    "median": round(float(q50), 2),
                    "q25": round(float(q25), 2),
                    "q75": round(float(q75), 2),
                }
            paired_vs_ref[s] = deltas

    return {
        "n_scans": int(len(df)),
        "n_subjects": int(df["subject"].nunique()),
        "n_sites": len(sites),
        "ref_site": ref_site,
        "per_site": per_site,
        "variance_decomposition": metric_decomposition,
        "paired_vs_ref": paired_vs_ref,
    }


def _compute_spins_upgrades(df: pd.DataFrame, iqm_cols: list[str]) -> dict[str, Any]:
    """Compute paired within-subject hardware upgrade deltas on SPINS (Trio->Prisma, GE->Prisma)."""
    # Average across years if a subject was scanned >1 year on the same pre-upgrade scanner
    by_sub_site = df.groupby(["subject", "site_id"], as_index=False)[iqm_cols].median(numeric_only=True)
    out: dict[str, Any] = {}
    for label, pre_site, post_site in SPINS_UPGRADE_PAIRS:
        pre = by_sub_site[by_sub_site["site_id"] == pre_site].set_index("subject")
        post = by_sub_site[by_sub_site["site_id"] == post_site].set_index("subject")
        common = sorted(set(pre.index) & set(post.index))
        if not common:
            continue
        pair_res: dict[str, Any] = {
            "pre_site": pre_site,
            "post_site": post_site,
            "n_paired_subjects": len(common),
            "rel_delta_pct": {},
        }
        for col in iqm_cols:
            v0 = pd.to_numeric(pre.loc[common, col], errors="coerce").to_numpy(dtype=np.float64)
            v1 = pd.to_numeric(post.loc[common, col], errors="coerce").to_numpy(dtype=np.float64)
            ok = np.isfinite(v0) & np.isfinite(v1) & (np.abs(v0) > 1e-8)
            if int(np.sum(ok)) < 2:
                continue
            rel = 100.0 * (v1[ok] - v0[ok]) / np.abs(v0[ok])
            q25, q50, q75 = np.percentile(rel, [25.0, 50.0, 75.0])
            pair_res["rel_delta_pct"][col] = {
                "median": round(float(q50), 2),
                "q25": round(float(q25), 2),
                "q75": round(float(q75), 2),
            }
        out[label] = pair_res
    return out


def _run_real_harmonization_audit(
    df: pd.DataFrame,
    iqm_cols: list[str],
    out_dir: Path,
    modality: str,
) -> dict[str, Any] | None:
    """Run ComBat & CovBat harmonization audit on real traveling-subject IQMs."""
    # Restrict to scanners with >= 4 scans so stratified CV and per-site covariance are stable
    counts = df["site_id"].value_counts()
    keep_sites = counts[counts >= 4].index.tolist()
    sub = df[df["site_id"].isin(keep_sites)].reset_index(drop=True)
    if len(keep_sites) < 2 or len(sub) < 12:
        return None
    cols = ["scan_id", "subject", "modality", "site_id"] + [c for c in iqm_cols if c in sub.columns]
    try:
        audit = run_harmonization_audit(
            sub[cols],
            out_dir=out_dir,
            modality=modality,
            site_col="site_id",
            protect_covars=[],
        )
        return audit.report
    except Exception as exc:
        print(f"  [warn] Harmonization audit skipped ({out_dir.name}): {exc}", flush=True)
        return None


def _cross_check_srpbs_mriqc(
    ghibli_df: pd.DataFrame,
    srpbs_root: Path,
    modality: str,
    out_dir: Path,
) -> dict[str, Any] | None:
    """Cross-validate ghibli multi-site IQMs against SRPBS precomputed MRIQC group TSVs."""
    mriqc_tsv = srpbs_root / "SRPBS_TS" / "QC" / f"group_{modality}.tsv"
    if not mriqc_tsv.exists():
        cands = list(srpbs_root.rglob(f"group_{modality}.tsv"))
        if not cands:
            return None
        mriqc_tsv = cands[0]

    mdf = pd.read_csv(mriqc_tsv, sep="\t")
    if "bids_name" not in mdf.columns:
        return None
    mdf["scan_id"] = mdf["bids_name"].astype(str)
    joined = ghibli_df.merge(mdf, on="scan_id", how="inner", suffixes=("", "_mriqc"))
    if len(joined) < 10:
        return None

    # Map ghibli iqm_* columns to MRIQC column names
    shared_pairs: list[tuple[str, str]] = []
    for col in CORE_IQMS_BY_MODALITY.get(modality, []):
        if col not in joined.columns:
            continue
        raw_name = col.removeprefix("iqm_")
        mriqc_col = {"qi1": "qi_1", "qi2": "qi_2"}.get(raw_name, raw_name)
        if mriqc_col in joined.columns:
            shared_pairs.append((col, mriqc_col))

    per_metric: dict[str, dict[str, float]] = {}
    for g_col, m_col in shared_pairs:
        gv = pd.to_numeric(joined[g_col], errors="coerce").to_numpy(dtype=np.float64)
        mv = pd.to_numeric(joined[m_col], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(gv) & np.isfinite(mv)
        if int(np.sum(ok)) < 10 or float(np.std(gv[ok])) < 1e-10 or float(np.std(mv[ok])) < 1e-10:
            continue
        rho, _ = stats.spearmanr(gv[ok], mv[ok])
        # Also correlate per-site medians (directly tests cross-site shift agreement!)
        site_g = joined.loc[ok].groupby("site_id")[g_col].median()
        site_m = joined.loc[ok].groupby("site_id")[m_col].median()
        site_rho = (
            float(stats.spearmanr(site_g.to_numpy(), site_m.to_numpy())[0])
            if len(site_g) >= 4
            else float("nan")
        )
        per_metric[m_col] = {
            "scan_spearman_rho": round(float(rho), 4),
            "site_median_spearman_rho": round(site_rho, 4) if np.isfinite(site_rho) else float("nan"),
        }

    # Also run harmonization audit directly on official MRIQC columns for direct ComBat/CovBat parity check
    mriqc_audit_df = joined[["scan_id", "subject", "modality", "site_id"]].copy()
    mriqc_iqm_cols: list[str] = []
    for _, m_col in shared_pairs:
        cname = f"iqm_{m_col}"
        mriqc_audit_df[cname] = pd.to_numeric(joined[m_col], errors="coerce")
        mriqc_iqm_cols.append(cname)
    mriqc_ha = _run_real_harmonization_audit(
        mriqc_audit_df,
        iqm_cols=mriqc_iqm_cols,
        out_dir=out_dir / f"audit_srpbs_mriqc_{modality}",
        modality=modality,
    )

    return {
        "n_matched_scans": int(len(joined)),
        "mriqc_tsv": str(mriqc_tsv.name),
        "per_metric_alignment": per_metric,
        "mriqc_harmonization_audit": mriqc_ha,
    }


def _write_markdown_report(summary: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = [
        "# Stage 2 (Phase 2.1): Empirical Multi-Site, Upgrade & Scan-Rescan Variance Report",
        "",
        f"Generated: `{summary['generated_at']}`",
        "",
    ]
    for ds_name, ds_block in summary.get("datasets", {}).items():
        lines.append(f"## Dataset: `{ds_name}`")
        lines.append("")
        for mod, mblock in ds_block.items():
            lines.append(
                f"### Modality: `{mod}` (n={mblock['n_scans']} scans, "
                f"{mblock['n_subjects']} subjects, {mblock['n_sites']} scanners)"
            )
            lines.append("")
            lines.append("| IQM | Grand Med | Site SD | Subj SD | Retest SD | Retest CV% | Site/Retest SD | Site η² (subj-centered) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for col, d in mblock.get("variance_decomposition", {}).items():
                retest_sd = f"{d['sd_session_retest']:.4f}" if d["sd_session_retest"] is not None else "n/a"
                retest_cv = f"{d['cv_session_retest_pct']:.2f}%" if d["cv_session_retest_pct"] is not None else "n/a"
                ratio = f"{d['site_to_session_sd_ratio']:.2f}×" if d["site_to_session_sd_ratio"] is not None else "n/a"
                lines.append(
                    f"| `{col.removeprefix('iqm_')}` | {d['grand_median']:.4f} | {d['sd_between_sites']:.4f} "
                    f"| {d['sd_between_subjects']:.4f} | {retest_sd} | {retest_cv} | {ratio} | {d['subject_centered_site_eta2']:.3f} |"
                )
            lines.append("")

            if mblock.get("harmonization_audit"):
                ha = mblock["harmonization_audit"]
                lines.append("#### Real-Data Harmonization Audit (Raw vs. ComBat vs. CovBat)")
                lines.append("")
                lines.append("| Stage | Mean ANOVA F | Site η² | Cov Frobenius | Corr Frobenius | Site LR AUC | Site RF AUC |")
                lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
                for st in ("raw", "combat", "covbat"):
                    s = ha[st]
                    lines.append(
                        f"| `{st}` | {s['mean_anova_f']:.3f} | {s['mean_site_eta2']:.4f} "
                        f"| {s['covariance_frobenius_dist']:.3f} | {s['correlation_frobenius_dist']:.3f} "
                        f"| {s['site_linear_auc']:.4f} | {s['site_rf_auc']:.4f} |"
                    )
                lines.append("")

            if mblock.get("scanner_upgrades"):
                lines.append("#### Paired Within-Subject Scanner Upgrade Shifts (Median Rel Δ%)")
                lines.append("")
                for up_name, udata in mblock["scanner_upgrades"].items():
                    lines.append(f"- **`{up_name}`** (`{udata['pre_site']} → {udata['post_site']}`, n={udata['n_paired_subjects']}):")
                    top_items = []
                    for col, vals in udata["rel_delta_pct"].items():
                        top_items.append(f"`{col.removeprefix('iqm_')}`: {vals['median']:+.1f}%")
                    lines.append("  - " + ", ".join(top_items))
                lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 Phase 2.1 empirical multi-site variance extraction.")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["on_harmony", "spins", "srpbs"],
        choices=["on_harmony", "spins", "srpbs"],
    )
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=["T1w", "T2w", "bold", "dwi"],
        choices=["T1w", "T2w", "bold", "dwi"],
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--write-reference-json", type=Path, default=DEFAULT_REF_JSON)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_dirs = {
        "on_harmony": args.data_root / "on_harmony",
        "spins": args.data_root / "spins",
        "srpbs": args.data_root / "srpbs",
    }
    ref_sites = {
        "on_harmony": "OXF1PRI",
        "spins": "MRP",
        "srpbs": None,
    }

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "datasets": {},
    }

    for ds_name in args.datasets:
        bids_dir = ds_dirs[ds_name]
        if not bids_dir.exists():
            print(f"[skip] {ds_name}: directory not found ({bids_dir})", flush=True)
            continue

        # Handle nested BIDS root inside SRPBS archive if unpacked under a subfolder
        if ds_name == "srpbs" and not any(bids_dir.glob("sub-*")):
            cands = [p for p in bids_dir.rglob("dataset_description.json") if "derivatives" not in p.parts]
            if cands:
                bids_dir = cands[0].parent

        ds_summary: dict[str, Any] = {}
        for mod in args.modalities:
            cache_tsv = args.out_dir / f"{ds_name}_{mod}_iqms.tsv"
            df = _extract_or_resume(
                dataset=ds_name,
                bids_dir=bids_dir,
                modality=mod,
                cache_tsv=cache_tsv,
                workers=args.workers,
            )
            if df.empty or len(df) < 3:
                continue

            iqm_cols = [c for c in CORE_IQMS_BY_MODALITY[mod] if c in df.columns]
            ref_site = ref_sites[ds_name]
            if ref_site is None:
                # Pick scanner with the most scans as reference
                ref_site = str(df["site_id"].value_counts().index[0])

            vdecomp = _variance_decomposition(df, iqm_cols=iqm_cols, ref_site=ref_site)
            ha = _run_real_harmonization_audit(
                df,
                iqm_cols=iqm_cols,
                out_dir=args.out_dir / f"audit_{ds_name}_{mod}",
                modality=mod,
            )
            vdecomp["harmonization_audit"] = ha

            if ds_name == "spins":
                vdecomp["scanner_upgrades"] = _compute_spins_upgrades(df, iqm_cols=iqm_cols)
            if ds_name == "srpbs":
                vdecomp["mriqc_cross_check"] = _cross_check_srpbs_mriqc(
                    df, srpbs_root=ds_dirs["srpbs"], modality=mod, out_dir=args.out_dir
                )

            ds_summary[mod] = vdecomp

        if ds_summary:
            summary["datasets"][ds_name] = ds_summary

    out_json = args.out_dir / "empirical_site_targets.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.write_reference_json is not None:
        args.write_reference_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_reference_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    _write_markdown_report(summary, args.out_dir / "report.md")
    print(f"Wrote empirical site targets -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
