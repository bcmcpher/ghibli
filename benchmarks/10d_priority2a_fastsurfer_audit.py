"""Priority 2 / Track 2A-3: Official FastSurfer GPU Cortical Thickness & Surface Euler Number Audit.

Runs containerized FastSurfer (`deepmi/fastsurfer:latest`, CUDA 13.2 on RTX 5080) with
full FreeSurfer surface reconstruction (`recon-surf`) strictly sequentially across 30 scans
from 6 matched MR-ART subjects (5 conditions each):
  - 18 real clinical MR-ART scans: Score 1 (clean), Score 2 (moderate), Score 3 (severe)
  - 12 matched ghibli PE-aligned `Motion3D` synthetic twins (s = 0.46, s = 0.75) generated
    from each subject's clean Score-1 scan

Extracts native FreeSurfer `lh/rh.aparc.DKTatlas.mapped.stats` cortical thickness (62 ROIs),
`aseg.stats` subcortical volumes, and Rosen et al. (2018) topological surface `Euler number`
(`mris_euler_number` on `lh/rh.orig.nofix`). Directly verifies:
  1. Reuter et al. (2015) motion-induced cortical thinning parity (Real MR-ART vs. ghibli Motion3D).
  2. Correlation between blind `ghibli` IQMs (`cat_ncr`, `cjv`, `rpve_wm`, `gibbs_ringing_index`)
     and FreeSurfer surface `Euler number` vs. `SynthSeg --qc`.
  3. Head-to-head motion classification accuracy (`Euler number` vs. `ghibli` vs. `SynthSeg --qc`)
     and surface-vs-volumetric motion vulnerability (`FastSurfer` vs. `SynthSeg 2.0`).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score

from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.structural import extract_structural_iqms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FASTSURFER_SIF = Path("/media/data/qc-studio/data/nipoppy/containers/fastsurfer_latest.sif")
FS_LICENSE = Path("/media/data/qc-studio/data/license.txt")
DERIV_ROOT = Path("/media/data/qc-studio/data/external_derivatives/fastsurfer")
SUBJECTS_DIR = DERIV_ROOT / "subjects"
INPUTS_DIR = DERIV_ROOT / "inputs"

MRART_BIDS = Path("/media/data/qc-studio/data/mrart/bids")
MRART_SCORES = Path("/media/data/qc-studio/data/mrart/derivatives/scores.tsv")
TWINS_DIR = Path("/media/data/qc-studio/data/external_derivatives/synthseg/mrart_twins/generated")
SYNTHSEG_MRART = Path("benchmark_output/10c_priority2a_synthseg_audit/mrart_synthseg_merged.tsv")
SYNTHSEG_TWINS = Path("benchmark_output/10c_priority2a_synthseg_audit/mrart_twins_synthseg_merged.tsv")

OUT_DIR = Path("benchmark_output/10d_priority2a_fastsurfer_audit")
REF_JSON = Path("benchmarks/references/priority2a_fastsurfer_audit.json")

_EULER_RE = re.compile(r"euler\s*#.*=\s*(-?\d+)\s*-->\s*(\d+)\s*holes", re.IGNORECASE)
_DEFECT_RE = re.compile(r"total defect index\s*=\s*(\d+)", re.IGNORECASE)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 5 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return {"rho": None, "p": None, "n": n}
    r, p = stats.spearmanr(x[mask], y[mask])
    return {"rho": round(float(r), 4), "p": float(p), "n": n}


def _select_panel(n_subjects: int = 6) -> pd.DataFrame:
    """Build deterministic 30-scan panel (6 subjects x [Real S1, S2, S3, ghibli s046, s075])."""
    scores = pd.read_csv(MRART_SCORES, sep="\t")
    scores["subject"] = scores["bids_name"].str.extract(r"(sub-\d+)")

    valid_subs: list[str] = []
    for sub, gdf in scores.groupby("subject"):
        sc_set = set(gdf["score"].astype(int).tolist())
        if {1, 2, 3}.issubset(sc_set):
            ok = True
            for sc in [1, 2, 3]:
                bn = str(gdf[gdf["score"] == sc].iloc[0]["bids_name"])
                if not (MRART_BIDS / str(sub) / "anat" / f"{bn}.nii.gz").exists():
                    ok = False
            t046 = TWINS_DIR / f"{sub}_motion3d_s046.nii.gz"
            t075 = TWINS_DIR / f"{sub}_motion3d_s075.nii.gz"
            if ok and t046.exists() and t075.exists():
                valid_subs.append(str(sub))

    chosen = sorted(valid_subs)[:n_subjects]
    rows: list[dict[str, Any]] = []
    for sub in chosen:
        gdf = scores[scores["subject"] == sub]
        for sc in [1, 2, 3]:
            bn = str(gdf[gdf["score"] == sc].iloc[0]["bids_name"])
            p = MRART_BIDS / sub / "anat" / f"{bn}.nii.gz"
            rows.append(
                {
                    "fs_sid": f"{sub}_real_s{sc}",
                    "ss_id": bn,
                    "subject": sub,
                    "domain": "real_mrart",
                    "condition": f"score_{sc}",
                    "severity_level": float(sc),
                    "scan_path": str(p),
                }
            )
        for tag, sev in [("s046", 0.46), ("s075", 0.75)]:
            tid = f"{sub}_motion3d_{tag}"
            rows.append(
                {
                    "fs_sid": f"{sub}_ghibli_{tag}",
                    "ss_id": tid,
                    "subject": sub,
                    "domain": "ghibli_motion3d",
                    "condition": f"motion3d_{tag}",
                    "severity_level": float(sev),
                    "scan_path": str(TWINS_DIR / f"{tid}.nii.gz"),
                }
            )
    return pd.DataFrame(rows)


def _extract_ghibli_iqms_for_panel(panel: pd.DataFrame) -> pd.DataFrame:
    cache = OUT_DIR / "fastsurfer_panel_ghibli_iqms.tsv"
    if cache.exists():
        df = pd.read_csv(cache, sep="\t")
        if len(df) == len(panel):
            return df
    rows: list[dict[str, Any]] = []
    for _, r in panel.iterrows():
        img = nib.load(str(r["scan_path"]))
        data, _, zooms = canonicalize_to_ras(img)
        if data.ndim == 4:
            data = data[..., 0]
        iqms = extract_structural_iqms(data, zooms)
        row = {"fs_sid": str(r["fs_sid"])}
        for k, v in iqms.items():
            row[f"ghibli_{k}"] = float(v)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cache, sep="\t", index=False)
    return df


def _parse_aparc_stats(path: Path) -> dict[str, float]:
    """Parse FreeSurfer lh/rh.aparc.DKTatlas.mapped.stats for global & regional cortical thickness."""
    out: dict[str, float] = {}
    if not path.exists():
        return out
    areas: list[float] = []
    thicks: list[float] = []
    gvols: list[float] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith("# Measure Cortex,"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                out["cortex_vol_mm3"] = float(parts[3])
        elif line.startswith("# Measure EstimatedTotalIntraCranialVol,"):
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4:
                out["etiv_mm3"] = float(parts[3])
        elif not line.startswith("#"):
            cols = line.split()
            if len(cols) >= 10:
                roi = cols[0]
                area = float(cols[2])
                gvol = float(cols[3])
                thick = float(cols[4])
                areas.append(area)
                thicks.append(thick)
                gvols.append(gvol)
                out[f"thick_{roi}"] = thick
                out[f"area_{roi}"] = area
                out[f"vol_{roi}"] = gvol
    if areas and sum(areas) > 0:
        out["area_weighted_thickness_mm"] = float(np.average(thicks, weights=areas))
        out["unweighted_thickness_mm"] = float(np.mean(thicks))
        out["total_area_mm2"] = float(np.sum(areas))
        out["total_aparc_gm_mm3"] = float(np.sum(gvols))
    return out


def _parse_aseg_stats(path: Path) -> dict[str, float]:
    """Parse aseg.stats for key subcortical volumes."""
    out: dict[str, float] = {}
    if not path.exists():
        return out
    keep = {
        "Left-Hippocampus": "lh_hipp_mm3",
        "Right-Hippocampus": "rh_hipp_mm3",
        "Left-Lateral-Ventricle": "lh_latvent_mm3",
        "Right-Lateral-Ventricle": "rh_latvent_mm3",
        "Left-Amygdala": "lh_amyg_mm3",
        "Right-Amygdala": "rh_amyg_mm3",
    }
    for line in path.read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        cols = s.split()
        if len(cols) >= 5 and cols[4] in keep:
            out[keep[cols[4]]] = float(cols[3])
    if "lh_hipp_mm3" in out and "rh_hipp_mm3" in out:
        out["fs_hipp_ml"] = (out["lh_hipp_mm3"] + out["rh_hipp_mm3"]) / 1000.0
    if "lh_latvent_mm3" in out and "rh_latvent_mm3" in out:
        out["fs_latvent_ml"] = (out["lh_latvent_mm3"] + out["rh_latvent_mm3"]) / 1000.0
    return out


def _compute_euler(sid: str, hemi: str) -> dict[str, float | None]:
    """Compute FreeSurfer Euler number, holes, and defect index via mris_euler_number."""
    surf_path = SUBJECTS_DIR / sid / "surf" / f"{hemi}.orig.nofix"
    if not surf_path.exists():
        return {"euler": None, "holes": None, "defect_index": None}
    cmd = [
        "apptainer", "exec", "--cleanenv",
        "-B", f"{FS_LICENSE.resolve()}:/opt/freesurfer/.license:ro",
        "-B", f"{SUBJECTS_DIR.resolve()}:/output:ro",
        str(FASTSURFER_SIF),
        "mris_euler_number",
        f"/output/{sid}/surf/{hemi}.orig.nofix",
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    txt = res.stdout or ""
    m_e = _EULER_RE.search(txt)
    m_d = _DEFECT_RE.search(txt)
    return {
        "euler": float(m_e.group(1)) if m_e else None,
        "holes": float(m_e.group(2)) if m_e else None,
        "defect_index": float(m_d.group(1)) if m_d else None,
    }


def _run_fastsurfer_sequential(panel: pd.DataFrame, threads: int = 8) -> pd.DataFrame:
    """Run FastSurfer GPU + recon-surf strictly sequentially with caching."""
    SUBJECTS_DIR.mkdir(parents=True, exist_ok=True)
    INPUTS_DIR.mkdir(parents=True, exist_ok=True)

    timing_path = OUT_DIR / "fastsurfer_timings.tsv"
    timings: dict[str, dict[str, Any]] = {}
    if timing_path.exists():
        for _, tr in pd.read_csv(timing_path, sep="\t").iterrows():
            timings[str(tr["fs_sid"])] = dict(tr)

    total = len(panel)
    for i, (_, r) in enumerate(panel.iterrows(), start=1):
        sid = str(r["fs_sid"])
        sub_dir = SUBJECTS_DIR / sid
        lh_stat = sub_dir / "stats" / "lh.aparc.DKTatlas.mapped.stats"
        rh_stat = sub_dir / "stats" / "rh.aparc.DKTatlas.mapped.stats"
        lh_nofix = sub_dir / "surf" / "lh.orig.nofix"
        rh_nofix = sub_dir / "surf" / "rh.orig.nofix"

        if lh_stat.exists() and rh_stat.exists() and lh_nofix.exists() and rh_nofix.exists():
            if sid not in timings:
                timings[sid] = {"fs_sid": sid, "status": "cached_ok", "elapsed_s": np.nan}
            continue

        # Copy/symlink scan into INPUTS_DIR so container mount is clean
        src = Path(str(r["scan_path"])).resolve()
        staged_in = INPUTS_DIR / f"{sid}.nii.gz"
        if not staged_in.exists():
            staged_in.symlink_to(src)

        cmd = [
            "apptainer", "exec", "--nv", "--cleanenv",
            "-B", f"{INPUTS_DIR.resolve()}:/data:ro",
            "-B", "/media/data/qc-studio/data:/media/data/qc-studio/data:ro",
            "-B", f"{SUBJECTS_DIR.resolve()}:/output",
            "-B", f"{FS_LICENSE.resolve()}:/fs_license/license.txt:ro",
            str(FASTSURFER_SIF),
            "/fastsurfer/run_fastsurfer.sh",
            "--fs_license", "/fs_license/license.txt",
            "--t1", f"/data/{sid}.nii.gz",
            "--sid", sid,
            "--sd", "/output",
            "--threads", str(threads),
            "--3T",
            "--no_surfreg",
            "--no_fs_T1",
            "--no_cereb",
            "--no_hypothal",
            "--no_biasfield",
        ]
        print(f"  [{i:02d}/{total:02d}] FastSurfer GPU+surf {sid} ({r['domain']} / {r['condition']})...", flush=True)
        t0 = time.perf_counter()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        elapsed = time.perf_counter() - t0
        ok = res.returncode == 0 and lh_stat.exists() and rh_stat.exists() and lh_nofix.exists() and rh_nofix.exists()
        status = "ok" if ok else f"failed_rc_{res.returncode}"
        print(f"      -> {status} in {elapsed:.1f}s ({elapsed/60.0:.1f} min)", flush=True)
        if not ok:
            (OUT_DIR / f"err_{sid}.log").write_text(res.stdout[-12000:] if res.stdout else "")

        timings[sid] = {"fs_sid": sid, "status": status, "elapsed_s": round(elapsed, 1)}
        pd.DataFrame(list(timings.values())).to_csv(timing_path, sep="\t", index=False)

    # Parse all outputs + Euler numbers
    parsed_rows: list[dict[str, Any]] = []
    for _, r in panel.iterrows():
        sid = str(r["fs_sid"])
        sub_dir = SUBJECTS_DIR / sid
        lh_ap = _parse_aparc_stats(sub_dir / "stats" / "lh.aparc.DKTatlas.mapped.stats")
        rh_ap = _parse_aparc_stats(sub_dir / "stats" / "rh.aparc.DKTatlas.mapped.stats")
        aseg = _parse_aseg_stats(sub_dir / "stats" / "aseg.stats")
        lh_eu = _compute_euler(sid, "lh")
        rh_eu = _compute_euler(sid, "rh")

        ok = bool(lh_ap and rh_ap and lh_eu["euler"] is not None and rh_eu["euler"] is not None)
        row: dict[str, Any] = {
            "fs_sid": sid,
            "fs_ok": ok,
            "fs_elapsed_s": timings.get(sid, {}).get("elapsed_s", np.nan),
            "lh_euler": lh_eu["euler"],
            "rh_euler": rh_eu["euler"],
            "mean_euler": 0.5 * (lh_eu["euler"] + rh_eu["euler"]) if ok else np.nan,
            "total_holes": (lh_eu["holes"] + rh_eu["holes"]) if ok else np.nan,
            "total_defect_index": (
                (lh_eu["defect_index"] + rh_eu["defect_index"])
                if (lh_eu["defect_index"] is not None and rh_eu["defect_index"] is not None)
                else np.nan
            ),
        }
        if ok:
            lh_a = lh_ap["total_area_mm2"]
            rh_a = rh_ap["total_area_mm2"]
            row["lh_thickness_mm"] = lh_ap["area_weighted_thickness_mm"]
            row["rh_thickness_mm"] = rh_ap["area_weighted_thickness_mm"]
            row["mean_thickness_mm"] = (
                lh_ap["area_weighted_thickness_mm"] * lh_a + rh_ap["area_weighted_thickness_mm"] * rh_a
            ) / (lh_a + rh_a)
            row["total_surface_area_cm2"] = (lh_a + rh_a) / 100.0
            row["fs_cortex_ml"] = (lh_ap.get("total_aparc_gm_mm3", 0.0) + rh_ap.get("total_aparc_gm_mm3", 0.0)) / 1000.0
            row["fs_etiv_ml"] = lh_ap.get("etiv_mm3", np.nan) / 1000.0
            # Key regional bilateral average thicknesses (frontal, temporal, parietal, occipital, entorhinal)
            lobe_rois = {
                "frontal_thickness_mm": ["superiorfrontal", "rostralmiddlefrontal", "caudalmiddlefrontal", "precentral", "lateralorbitofrontal"],
                "temporal_thickness_mm": ["superiortemporal", "middletemporal", "inferiortemporal", "fusiform", "entorhinal"],
                "parietal_thickness_mm": ["superiorparietal", "inferiorparietal", "precuneus", "postcentral", "supramarginal"],
                "occipital_thickness_mm": ["lateraloccipital", "lingual", "cuneus", "pericalcarine"],
                "entorhinal_thickness_mm": ["entorhinal"],
            }
            for lname, rois in lobe_rois.items():
                vals = []
                for roi in rois:
                    if f"thick_{roi}" in lh_ap:
                        vals.append(lh_ap[f"thick_{roi}"])
                    if f"thick_{roi}" in rh_ap:
                        vals.append(rh_ap[f"thick_{roi}"])
                row[lname] = float(np.mean(vals)) if vals else np.nan
            row.update(aseg)
        parsed_rows.append(row)

    df = pd.DataFrame(parsed_rows)
    df.to_csv(OUT_DIR / "fastsurfer_metrics.tsv", sep="\t", index=False)
    return df


def _analyze_and_plot(panel: pd.DataFrame, ghibli_df: pd.DataFrame, fs_df: pd.DataFrame) -> dict[str, Any]:
    """Compute Reuter thinning parity, Euler correlations, SynthSeg comparison, and publication figure."""
    df = panel.merge(ghibli_df, on="fs_sid", how="left").merge(fs_df, on="fs_sid", how="left")

    # Merge cached SynthSeg 2.0 volumes & QC on the exact same 30 scans
    ss_frames = []
    if SYNTHSEG_MRART.exists():
        s1 = pd.read_csv(SYNTHSEG_MRART, sep="\t")
        ss_frames.append(s1[["ss_id", "ss_cortex_ml", "ss_hipp_ml", "ss_qc_mean", "general grey matter"]])
    if SYNTHSEG_TWINS.exists():
        s2 = pd.read_csv(SYNTHSEG_TWINS, sep="\t")
        ss_frames.append(s2[["ss_id", "ss_cortex_ml", "ss_hipp_ml", "ss_qc_mean", "general grey matter"]])
    if ss_frames:
        ss_all = pd.concat(ss_frames, ignore_index=True).drop_duplicates("ss_id")
        df = df.merge(ss_all, on="ss_id", how="left")

    df.to_csv(OUT_DIR / "fastsurfer_full_merged.tsv", sep="\t", index=False)
    ok_df = df[df["fs_ok"] == True].copy()  # noqa: E712

    # 1. Paired Motion-Induced Cortical Thinning & Euler Degradation (Real MR-ART vs ghibli Motion3D)
    base = ok_df[ok_df["condition"] == "score_1"]

    def _paired_summary(cond: str) -> dict[str, Any]:
        pert = ok_df[ok_df["condition"] == cond]
        joined = base.merge(pert, on="subject", suffixes=("_base", "_pert"))
        out: dict[str, Any] = {"n_pairs": int(len(joined))}
        for key, col, is_pct in [
            ("mean_thickness_mm_delta", "mean_thickness_mm", False),
            ("mean_thickness_pct", "mean_thickness_mm", True),
            ("frontal_thickness_pct", "frontal_thickness_mm", True),
            ("temporal_thickness_pct", "temporal_thickness_mm", True),
            ("parietal_thickness_pct", "parietal_thickness_mm", True),
            ("occipital_thickness_pct", "occipital_thickness_mm", True),
            ("fs_cortex_vol_pct", "fs_cortex_ml", True),
            ("ss_cortex_vol_pct", "ss_cortex_ml", True),
            ("surface_area_pct", "total_surface_area_cm2", True),
            ("euler_delta", "mean_euler", False),
            ("holes_delta", "total_holes", False),
        ]:
            if f"{col}_base" not in joined.columns or f"{col}_pert" not in joined.columns:
                continue
            b = pd.to_numeric(joined[f"{col}_base"], errors="coerce").to_numpy()
            p = pd.to_numeric(joined[f"{col}_pert"], errors="coerce").to_numpy()
            m = np.isfinite(b) & np.isfinite(p)
            if not m.any():
                continue
            diff = 100.0 * (p[m] - b[m]) / (b[m] + 1e-9) if is_pct else (p[m] - b[m])
            out[key] = {
                "mean": round(float(np.mean(diff)), 3),
                "sd": round(float(np.std(diff, ddof=1)), 3) if len(diff) > 1 else 0.0,
                "median": round(float(np.median(diff)), 3),
            }
        return out

    thinning_parity = {
        "real_mrart_score1_to_2": _paired_summary("score_2"),
        "real_mrart_score1_to_3": _paired_summary("score_3"),
        "ghibli_motion3d_s046": _paired_summary("motion3d_s046"),
        "ghibli_motion3d_s075": _paired_summary("motion3d_s075"),
    }

    # 2. Blind ghibli IQMs vs FreeSurfer Euler Number & Mean Cortical Thickness
    euler_corr: dict[str, Any] = {}
    real_only = ok_df[ok_df["domain"] == "real_mrart"]
    sim_only = ok_df[(ok_df["condition"] == "score_1") | (ok_df["domain"] == "ghibli_motion3d")]
    iqm_cols = [
        ("ghibli_cat_ncr", "ghibli_cat_ncr"),
        ("ghibli_cjv", "ghibli_cjv"),
        ("ghibli_cnr", "ghibli_cnr"),
        ("ghibli_rpve_wm", "ghibli_rpve_wm"),
        ("ghibli_gibbs_ringing_index", "ghibli_gibbs_ringing_index"),
        ("ghibli_laplacian_var", "ghibli_laplacian_var"),
        ("ghibli_fwhm_avg", "ghibli_fwhm_avg"),
        ("synthseg_qc_mean", "ss_qc_mean"),
        ("synthseg_qc_gm", "general grey matter"),
    ]
    for subset_name, sub_df in [("all_30", ok_df), ("real_mrart_18", real_only), ("ghibli_twins_18", sim_only)]:
        sub_res: dict[str, Any] = {"n": int(len(sub_df))}
        for lbl, col in iqm_cols:
            if col in sub_df.columns:
                sub_res[lbl] = _safe_spearman(
                    pd.to_numeric(sub_df[col], errors="coerce").to_numpy(),
                    pd.to_numeric(sub_df["mean_euler"], errors="coerce").to_numpy(),
                )
        euler_corr[subset_name] = sub_res

    # 3. Real MR-ART Motion Detection: FreeSurfer Euler vs ghibli blind IQMs vs SynthSeg --qc
    motion_det: dict[str, Any] = {}
    y_sc = real_only["severity_level"].to_numpy(dtype=float)
    y_any = (y_sc >= 2).astype(int)
    m13 = (y_sc == 1) | (y_sc == 3)
    y_13 = (y_sc[m13] == 3).astype(int)
    for lbl, col in [
        ("freesurfer_mean_euler", "mean_euler"),
        ("freesurfer_total_holes", "total_holes"),
        ("freesurfer_mean_thickness_mm", "mean_thickness_mm"),
        ("ghibli_cat_ncr", "ghibli_cat_ncr"),
        ("ghibli_cjv", "ghibli_cjv"),
        ("ghibli_gibbs_ringing", "ghibli_gibbs_ringing_index"),
        ("synthseg_qc_mean", "ss_qc_mean"),
    ]:
        if col not in real_only.columns:
            continue
        arr = pd.to_numeric(real_only[col], errors="coerce").to_numpy()
        if not np.isfinite(arr).all():
            continue
        r, p = stats.spearmanr(arr, y_sc)
        a_any = float(roc_auc_score(y_any, arr))
        a_13 = float(roc_auc_score(y_13, arr[m13]))
        motion_det[lbl] = {
            "spearman_rho_vs_score": round(float(r), 4),
            "p": float(p),
            "auc_score1_vs_23": round(max(a_any, 1.0 - a_any), 4),
            "auc_score1_vs_3": round(max(a_13, 1.0 - a_13), 4),
        }

    # ---------------- 3-PANEL PUBLICATION FIGURE ----------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=180)

    # Panel A: Reuter (2015) Cortical Thinning Parity (FastSurfer Thickness vs FastSurfer Vol vs SynthSeg Vol)
    ax = axes[0]
    cats = ["real_mrart_score1_to_2", "ghibli_motion3d_s046", "real_mrart_score1_to_3", "ghibli_motion3d_s075"]
    lbls = ["Real Score 2\n(n=6)", "ghibli s=0.46\n(n=6)", "Real Score 3\n(n=6)", "ghibli s=0.75\n(n=6)"]
    x = np.arange(len(cats))
    th_vals = [thinning_parity[c].get("mean_thickness_pct", {}).get("mean", 0.0) for c in cats]
    fs_vals = [thinning_parity[c].get("fs_cortex_vol_pct", {}).get("mean", 0.0) for c in cats]
    ss_vals = [thinning_parity[c].get("ss_cortex_vol_pct", {}).get("mean", 0.0) for c in cats]
    ax.bar(x - 0.25, th_vals, width=0.24, label="FastSurfer Thickness (%)", color="#e45756")
    ax.bar(x, fs_vals, width=0.24, label="FastSurfer Cortex Vol (%)", color="#f58518")
    ax.bar(x + 0.25, ss_vals, width=0.24, label="SynthSeg Cortex Vol (%)", color="#4c78a8")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(lbls, fontsize=8.5)
    ax.set_ylabel("Mean Paired Shift vs. Score 1 (%)")
    ax.set_title("A. Reuter (2015) Cortical Thinning Parity", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Blind ghibli cat_ncr vs FreeSurfer Surface Euler Number
    ax = axes[1]
    for dom, col, mk, lbl in [
        ("real_mrart", "#4c78a8", "o", "Real MR-ART (n=18)"),
        ("ghibli_motion3d", "#e45756", "^", "ghibli Motion3D (n=12)"),
    ]:
        sub_d = ok_df[ok_df["domain"] == dom]
        ax.scatter(
            sub_d["ghibli_cat_ncr"],
            sub_d["mean_euler"],
            color=col,
            marker=mk,
            s=58,
            alpha=0.88,
            edgecolors="black",
            linewidths=0.5,
            label=lbl,
        )
    r_eu = euler_corr["all_30"].get("ghibli_cat_ncr", {}).get("rho")
    ax.set_xlabel("ghibli Blind Noise-to-Contrast (cat_ncr)")
    ax.set_ylabel("FreeSurfer Surface Mean Euler Number (↑ cleaner)")
    ax.set_title(f"B. Blind ghibli IQM vs. Surface Euler (ρ = {r_eu})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Real MR-ART Motion Detection AUC (Euler vs ghibli vs SynthSeg QC)
    ax = axes[2]
    det_keys = [
        ("ghibli_cat_ncr", "ghibli cat_ncr"),
        ("freesurfer_mean_euler", "FreeSurfer Euler"),
        ("ghibli_gibbs_ringing", "ghibli Gibbs"),
        ("ghibli_cjv", "ghibli CJV"),
        ("synthseg_qc_mean", "SynthSeg --qc"),
    ]
    det_keys = [(k, n) for k, n in det_keys if k in motion_det]
    y_pos = np.arange(len(det_keys))
    a123 = [motion_det[k]["auc_score1_vs_23"] for k, _ in det_keys]
    a13 = [motion_det[k]["auc_score1_vs_3"] for k, _ in det_keys]
    ax.barh(y_pos - 0.17, a123, height=0.32, label="Score 1 vs 2+3 AUC", color="#4c78a8")
    ax.barh(y_pos + 0.17, a13, height=0.32, label="Score 1 vs 3 AUC", color="#54a24b")
    ax.axvline(0.5, color="gray", ls="--", lw=0.8)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([n for _, n in det_keys], fontsize=8.5)
    ax.set_xlim(0.35, 1.06)
    ax.set_xlabel("ROC-AUC (Real MR-ART, n=18)")
    ax.set_title("C. Motion QC: Blind ghibli vs. Euler vs. SynthSeg", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8, loc="lower right")
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig1_fastsurfer_audit.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    times = pd.to_numeric(ok_df["fs_elapsed_s"], errors="coerce").dropna()
    summary = {
        "benchmark": "priority2a_fastsurfer_audit",
        "container": str(FASTSURFER_SIF),
        "n_attempted": int(len(panel)),
        "n_completed": int(len(ok_df)),
        "median_runtime_s": round(float(times.median()), 1) if len(times) else None,
        "thinning_and_euler_parity": thinning_parity,
        "euler_number_correlations": euler_corr,
        "real_mrart_motion_detection": motion_det,
        "figure": str(fig_path),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {REF_JSON} and {fig_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2A-3: FastSurfer GPU cortical thickness & Euler audit.")
    parser.add_argument("--n-subjects", type=int, default=6)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    panel = _select_panel(n_subjects=args.n_subjects)
    panel.to_csv(OUT_DIR / "fastsurfer_panel.tsv", sep="\t", index=False)
    print(
        f"Prepared FastSurfer panel: {len(panel)} scans "
        f"({panel.groupby(['domain', 'condition']).size().to_dict()})",
        flush=True,
    )

    ghibli_df = _extract_ghibli_iqms_for_panel(panel)
    if args.analyze_only:
        fs_df = pd.read_csv(OUT_DIR / "fastsurfer_metrics.tsv", sep="\t")
    else:
        fs_df = _run_fastsurfer_sequential(panel, threads=args.threads)

    summary = _analyze_and_plot(panel, ghibli_df, fs_df)
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)
    print(
        json.dumps(
            {
                "n_completed": summary["n_completed"],
                "median_runtime_s": summary["median_runtime_s"],
                "thinning_and_euler_parity": summary["thinning_and_euler_parity"],
                "real_mrart_motion_detection": summary["real_mrart_motion_detection"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
