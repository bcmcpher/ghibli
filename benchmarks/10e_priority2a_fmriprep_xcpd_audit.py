"""Priority 2 / Track 2A-4: Official fMRIPrep 24.1.1 + XCP-D 0.10.0 Resting-State FC Audit.

Runs containerized `fmriprep_24.1.1.sif` (`--fs-no-reconall`, `MNI152NLin2009cAsym:res-2`)
followed by `xcp_d_0.10.0.sif` (`36P`, despike, bandpass 0.01-0.08 Hz, `4S156Parcels`
[Schaefer-100 cortical + 56 subcortical], `ALFF`, `ReHo`, `linc-qc`) strictly sequentially
across 4 traveling subjects from ON-Harmony (5 BOLD sessions each = 20 BOLD runs total):

  - 3 real multi-vendor sessions per subject:
      * `ses-NOT1ACH` (Philips Achieva 3T)
      * `ses-NOT3GEM` (GE Discovery MR750 3T)
      * `ses-OXF1PRI` (Siemens Prisma 3T)
  - 2 ghibli 4D-corrupted synthetic twins from each subject's clean `OXF1PRI` BOLD:
      * `ses-Motion4D` (`motion_4d`, s = 0.65)
      * `ses-GhostDrift` (`nyquist_n2_ghost` + `temporal_drift`, s = 0.65)

Validates:
  1. ghibli blind 4D BOLD IQMs vs. official fMRIPrep confounds & XCP-D linc-qc (`n = 20`).
  2. Downstream resting-state functional connectome (Schaefer-100 / 4S156), QC-FC edge bias,
     and ALFF/ReHo shifts induced by Motion4D and NyquistN2Ghost+TemporalDrift vs. real
     cross-vendor variance.
  3. Traveling-subject functional fingerprinting (1-NN subject re-identification & within- vs.
     between-subject connectome similarity) and blind ghibli QC-gated harmonization
     (`ComBat` / `BW-OT`).
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from ghibli.config import SiteProfileConfig
from ghibli.harmonization.combat import harmonize_combat
from ghibli.harmonization.distributional import harmonize_bures_wasserstein_ot
from ghibli.io.bids import BIDSScan
from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.functional import extract_functional_iqms
from ghibli.pipeline.engine import execute_recipe
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe, derive_seed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FMRIPREP_SIF = Path("/media/data/qc-studio/data/nipoppy/containers/fmriprep_24.1.1.sif")
XCPD_SIF = Path("/media/data/qc-studio/data/nipoppy/containers/xcp_d_0.10.0.sif")
FS_LICENSE = Path("/media/data/qc-studio/data/license.txt")
ONH_ROOT = Path("/media/data/qc-studio/data/on_harmony")

DERIV_ROOT = Path("/media/data/qc-studio/data/external_derivatives/fmriprep_xcpd")
BIDS_DIR = DERIV_ROOT / "bids"
FMRIPREP_OUT = DERIV_ROOT / "fmriprep_out"
XCPD_OUT = DERIV_ROOT / "xcpd_out"
WORK_DIR = DERIV_ROOT / "work"

OUT_DIR = Path("benchmark_output/10e_priority2a_fmriprep_xcpd_audit")
REF_JSON = Path("benchmarks/references/priority2a_fmriprep_xcpd_audit.json")

SUBJECTS_DEFAULT = ["sub-13192", "sub-14229", "sub-14230", "sub-14482"]
VENDORS = [
    ("NOT1ACH", "Philips_Achieva"),
    ("NOT3GEM", "GE_MR750"),
    ("OXF1PRI", "Siemens_Prisma"),
]


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 5 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return {"rho": None, "p": None, "n": n}
    r, p = stats.spearmanr(x[mask], y[mask])
    return {"rho": round(float(r), 4), "p": float(p), "n": n}


def _stage_bids_and_twins(subjects: list[str]) -> pd.DataFrame:
    """Stage clean 3-vendor ON-Harmony T1w+BOLD + 2 ghibli 4D corrupted twins per subject."""
    BIDS_DIR.mkdir(parents=True, exist_ok=True)
    FMRIPREP_OUT.mkdir(parents=True, exist_ok=True)
    XCPD_OUT.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    dd = BIDS_DIR / "dataset_description.json"
    if not dd.exists():
        dd.write_text(json.dumps({"Name": "GHIBLI_ONH_fMRIPrep_XCPD_Audit", "BIDSVersion": "1.9.0"}, indent=2))

    passthrough = SiteProfileConfig(site_id="Native", passthrough=True)
    rows: list[dict[str, Any]] = []

    for sub in subjects:
        sub_num = sub.replace("sub-", "")
        oxf_ses = sorted((ONH_ROOT / sub).glob("ses-OXF1PRI*"))[0]
        oxf_t1 = [p for p in sorted((oxf_ses / "anat").glob("*T1w.nii.gz")) if p.exists()][0]
        oxf_t1_json = oxf_t1.with_suffix("").with_suffix(".json")
        oxf_bold = [p for p in sorted((oxf_ses / "func").glob("*bold.nii.gz")) if p.exists()][0]
        oxf_bold_json = oxf_bold.with_suffix("").with_suffix(".json")

        # Stage clean anatomical T1w once under ses-OXF1PRI/anat/
        anat_dst_dir = BIDS_DIR / sub / "ses-OXF1PRI" / "anat"
        anat_dst_dir.mkdir(parents=True, exist_ok=True)
        t1_dst = anat_dst_dir / f"{sub}_ses-OXF1PRI_T1w.nii.gz"
        if not t1_dst.exists():
            shutil.copy2(str(oxf_t1), str(t1_dst))
        if oxf_t1_json.exists() and not (anat_dst_dir / f"{sub}_ses-OXF1PRI_T1w.json").exists():
            shutil.copy2(str(oxf_t1_json), str(anat_dst_dir / f"{sub}_ses-OXF1PRI_T1w.json"))

        # Stage 3 real vendor BOLD sessions
        for tag, vendor_name in VENDORS:
            ses_src = sorted((ONH_ROOT / sub).glob(f"ses-{tag}*"))[0]
            bold_src = [p for p in sorted((ses_src / "func").glob("*bold.nii.gz")) if p.exists()][0]
            json_src = bold_src.with_suffix("").with_suffix(".json")

            func_dir = BIDS_DIR / sub / f"ses-{tag}" / "func"
            func_dir.mkdir(parents=True, exist_ok=True)
            b_dst = func_dir / f"{sub}_ses-{tag}_task-rest_bold.nii.gz"
            j_dst = func_dir / f"{sub}_ses-{tag}_task-rest_bold.json"
            if not b_dst.exists():
                shutil.copy2(str(bold_src), str(b_dst))
            if not j_dst.exists():
                meta = json.loads(json_src.read_text()) if json_src.exists() else {}
                meta["TaskName"] = "rest"
                if "RepetitionTime" not in meta:
                    z = nib.load(str(b_dst)).header.get_zooms()
                    meta["RepetitionTime"] = float(z[3]) if len(z) > 3 and z[3] > 0 else 0.735
                # Strip any SliceTiming or PhaseEncodingDirection inconsistencies if needed; keep TR + TaskName clean
                clean_meta = {
                    "TaskName": "rest",
                    "RepetitionTime": float(meta["RepetitionTime"]),
                }
                if "EchoTime" in meta:
                    clean_meta["EchoTime"] = float(meta["EchoTime"])
                j_dst.write_text(json.dumps(clean_meta, indent=2))

            rows.append(
                {
                    "run_id": f"{sub}_ses-{tag}",
                    "subject": sub,
                    "sub_label": sub_num,
                    "session": tag,
                    "vendor": vendor_name,
                    "condition": "real_clean",
                    "is_corrupted": 0,
                    "bold_path": str(b_dst),
                }
            )

        # Generate 2 ghibli 4D corrupted twins from clean OXF1PRI BOLD
        oxf_clean_meta = json.loads((BIDS_DIR / sub / "ses-OXF1PRI" / "func" / f"{sub}_ses-OXF1PRI_task-rest_bold.json").read_text())
        oxf_tr = float(oxf_clean_meta["RepetitionTime"])
        scan_in = BIDSScan(
            subject=sub_num,
            session="OXF1PRI",
            modality="bold",
            datatype="func",
            nifti_path=oxf_bold,
            json_path=oxf_bold_json if oxf_bold_json.exists() else None,
        )
        twin_specs = [
            ("Motion4D", "ghibli_motion4d", [PlannedArtifact("motion_4d", 0.65)]),
            (
                "GhostDrift",
                "ghibli_ghost_drift",
                [PlannedArtifact("nyquist_n2_ghost", 0.65), PlannedArtifact("temporal_drift", 0.65)],
            ),
        ]
        for ses_tag, cond_name, arts in twin_specs:
            func_dir = BIDS_DIR / sub / f"ses-{ses_tag}" / "func"
            func_dir.mkdir(parents=True, exist_ok=True)
            b_dst = func_dir / f"{sub}_ses-{ses_tag}_task-rest_bold.nii.gz"
            j_dst = func_dir / f"{sub}_ses-{ses_tag}_task-rest_bold.json"
            if not b_dst.exists():
                print(f"  [ghibli 4D] Generating {sub} ses-{ses_tag}...", flush=True)
                rec = ScanRecipe(
                    recipe_id=f"{sub}_{ses_tag}",
                    scan=scan_in,
                    site=passthrough,
                    artifacts=arts,
                    seed=derive_seed(20261207, f"fmriprep_twin_{sub}_{ses_tag}"),
                )
                ctx = execute_recipe(rec, noise_calibration="excess_variance", device="cpu").ctx
                out_img = nib.Nifti1Image(ctx.data.astype(np.float32), ctx.affine)
                # Preserve TR in NIfTI header pixdim[4]
                zooms = list(out_img.header.get_zooms())
                if len(zooms) >= 4:
                    zooms[3] = oxf_tr
                    out_img.header.set_zooms(tuple(zooms))
                nib.save(out_img, str(b_dst))
            if not j_dst.exists():
                j_dst.write_text(json.dumps(oxf_clean_meta, indent=2))
            rows.append(
                {
                    "run_id": f"{sub}_ses-{ses_tag}",
                    "subject": sub,
                    "sub_label": sub_num,
                    "session": ses_tag,
                    "vendor": "Siemens_Prisma",
                    "condition": cond_name,
                    "is_corrupted": 1,
                    "bold_path": str(b_dst),
                }
            )

    return pd.DataFrame(rows)


def _extract_ghibli_bold_iqms(panel: pd.DataFrame) -> pd.DataFrame:
    cache = OUT_DIR / "ghibli_bold_iqms.tsv"
    if cache.exists():
        df = pd.read_csv(cache, sep="\t")
        if len(df) == len(panel) and set(df["run_id"]) == set(panel["run_id"]):
            print("Loaded cached ghibli 4D BOLD IQMs.", flush=True)
            return df
    rows: list[dict[str, Any]] = []
    for _, r in panel.iterrows():
        t0 = time.perf_counter()
        img = nib.load(str(r["bold_path"]))
        data, _, zooms = canonicalize_to_ras(img)
        iqms = extract_functional_iqms(data, zooms)
        row: dict[str, Any] = {"run_id": str(r["run_id"]), "ghibli_elapsed_s": round(time.perf_counter() - t0, 3)}
        for k, v in iqms.items():
            row[f"ghibli_{k}"] = float(v)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cache, sep="\t", index=False)
    print(f"Extracted ghibli 4D BOLD IQMs ({len(df)} runs, median {df['ghibli_elapsed_s'].median():.2f}s/run)", flush=True)
    return df


def _run_fmriprep_and_xcpd_sequential(
    panel: pd.DataFrame,
    nprocs: int = 8,
    omp_threads: int = 4,
    mem_mb: int = 24000,
) -> dict[str, Any]:
    """Run fMRIPrep 24.1.1 then XCP-D 0.10.0 strictly sequentially, one participant at a time."""
    tf_cache = Path.home() / ".cache" / "templateflow"
    tf_cache.mkdir(parents=True, exist_ok=True)
    timing_path = OUT_DIR / "pipeline_timings.tsv"
    timings: dict[str, dict[str, Any]] = {}
    if timing_path.exists():
        for _, tr in pd.read_csv(timing_path, sep="\t").iterrows():
            timings[str(tr["subject"])] = dict(tr)

    subjects = sorted(panel["subject"].unique().tolist())
    for i, sub in enumerate(subjects, start=1):
        sub_lbl = sub.replace("sub-", "")
        sub_sessions = panel[panel["subject"] == sub]["session"].tolist()

        # Check if all 5 fMRIPrep outputs exist
        fp_done = all(
            (
                FMRIPREP_OUT
                / sub
                / f"ses-{ses}"
                / "func"
                / f"{sub}_ses-{ses}_task-rest_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz"
            ).exists()
            for ses in sub_sessions
        )
        fp_elapsed = timings.get(sub, {}).get("fmriprep_elapsed_s", np.nan)
        if not fp_done:
            sub_work = WORK_DIR / f"fp_{sub}"
            sub_work.mkdir(parents=True, exist_ok=True)
            cmd_fp = [
                "apptainer", "run", "--cleanenv",
                "--env", "TEMPLATEFLOW_HOME=/templateflow",
                "-B", f"{BIDS_DIR.resolve()}:/data:ro",
                "-B", f"{FMRIPREP_OUT.resolve()}:/out",
                "-B", f"{sub_work.resolve()}:/work",
                "-B", f"{tf_cache.resolve()}:/templateflow",
                "-B", f"{FS_LICENSE.resolve()}:/fs_license/license.txt:ro",
                str(FMRIPREP_SIF),
                "/data", "/out", "participant",
                "--participant-label", sub_lbl,
                "--fs-license-file", "/fs_license/license.txt",
                "--fs-no-reconall",
                "--output-spaces", "MNI152NLin2009cAsym:res-2",
                "--ignore", "fieldmaps", "slicetiming",
                "--skip-bids-validation",
                "--nprocs", str(nprocs),
                "--omp-nthreads", str(omp_threads),
                "--mem-mb", str(mem_mb),
                "-w", "/work",
                "--notrack",
            ]
            print(f"  [{i}/{len(subjects)}] fMRIPrep 24.1.1 {sub} ({len(sub_sessions)} BOLD sessions)...", flush=True)
            t0 = time.perf_counter()
            res = subprocess.run(cmd_fp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            fp_elapsed = round(time.perf_counter() - t0, 1)
            fp_done = all(
                (
                    FMRIPREP_OUT
                    / sub
                    / f"ses-{ses}"
                    / "func"
                    / f"{sub}_ses-{ses}_task-rest_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz"
                ).exists()
                for ses in sub_sessions
            )
            print(f"      -> fMRIPrep {'ok' if fp_done else f'FAILED rc={res.returncode}'} in {fp_elapsed:.1f}s", flush=True)
            if not fp_done:
                (OUT_DIR / f"err_fmriprep_{sub}.log").write_text(res.stdout[-15000:] if res.stdout else "")
                raise RuntimeError(f"fMRIPrep failed on {sub} (rc={res.returncode})")
            shutil.rmtree(sub_work, ignore_errors=True)
        else:
            print(f"  [{i}/{len(subjects)}] fMRIPrep cached OK for {sub}.", flush=True)

        # Check if all 5 XCP-D timeseries/relmat outputs exist
        def _xcp_relmat_exists(ses_tag: str, sub_id: str = sub) -> bool:
            fdir = XCPD_OUT / sub_id / f"ses-{ses_tag}" / "func"
            return bool(list(fdir.glob("*4S156Parcels*stat-mean_timeseries.tsv"))) if fdir.exists() else False

        xcp_done = all(_xcp_relmat_exists(ses) for ses in sub_sessions)
        xcp_elapsed = timings.get(sub, {}).get("xcpd_elapsed_s", np.nan)
        if not xcp_done:
            sub_work = WORK_DIR / f"xcp_{sub}"
            sub_work.mkdir(parents=True, exist_ok=True)
            cmd_xcp = [
                "apptainer", "run", "--cleanenv",
                "--env", "TEMPLATEFLOW_HOME=/templateflow",
                "-B", f"{FMRIPREP_OUT.resolve()}:/fmriprep:ro",
                "-B", f"{XCPD_OUT.resolve()}:/out",
                "-B", f"{sub_work.resolve()}:/work",
                "-B", f"{tf_cache.resolve()}:/templateflow",
                str(XCPD_SIF),
                "/fmriprep", "/out", "participant",
                "--participant-label", sub_lbl,
                "--mode", "none",
                "--input-type", "fmriprep",
                "--file-format", "nifti",
                "--nuisance-regressors", "36P",
                "--despike", "y",
                "--smoothing", "6",
                "--fd-thresh", "0",
                "--min-time", "0",
                "--motion-filter-type", "none",
                "--lower-bpf", "0.01",
                "--upper-bpf", "0.08",
                "--atlases", "4S156Parcels",
                "--min-coverage", "0.5",
                "--create-matrices", "all",
                "--linc-qc", "y",
                "--abcc-qc", "n",
                "--output-type", "interpolated",
                "--warp-surfaces-native2std", "n",
                "--combine-runs", "n",
                "--nprocs", str(nprocs),
                "--omp-nthreads", str(omp_threads),
                "--mem-gb", str(max(16, mem_mb // 1000)),
                "-w", "/work",
                "--notrack",
            ]
            print(f"  [{i}/{len(subjects)}] XCP-D 0.10.0 {sub} (36P + 4S156Parcels + ALFF/ReHo)...", flush=True)
            t0 = time.perf_counter()
            res = subprocess.run(cmd_xcp, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
            xcp_elapsed = round(time.perf_counter() - t0, 1)
            xcp_done = all(_xcp_relmat_exists(ses) for ses in sub_sessions)
            print(f"      -> XCP-D {'ok' if xcp_done else f'FAILED rc={res.returncode}'} in {xcp_elapsed:.1f}s", flush=True)
            if not xcp_done:
                (OUT_DIR / f"err_xcpd_{sub}.log").write_text(res.stdout[-15000:] if res.stdout else "")
                raise RuntimeError(f"XCP-D failed on {sub} (rc={res.returncode})")
            shutil.rmtree(sub_work, ignore_errors=True)
        else:
            print(f"  [{i}/{len(subjects)}] XCP-D cached OK for {sub}.", flush=True)

        timings[sub] = {
            "subject": sub,
            "fmriprep_elapsed_s": fp_elapsed,
            "xcpd_elapsed_s": xcp_elapsed,
        }
        pd.DataFrame(list(timings.values())).to_csv(timing_path, sep="\t", index=False)

    return timings


def _parse_fmriprep_xcpd(panel: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Parse fMRIPrep confounds, XCP-D linc-qc, ALFF, ReHo, and 4S156Parcels FC matrices."""
    rows: list[dict[str, Any]] = []
    fc_mats: dict[str, np.ndarray] = {}

    for _, r in panel.iterrows():
        sub = str(r["subject"])
        ses = str(r["session"])
        run_id = str(r["run_id"])
        fp_func = FMRIPREP_OUT / sub / f"ses-{ses}" / "func"
        xcp_func = XCPD_OUT / sub / f"ses-{ses}" / "func"

        row: dict[str, Any] = {"run_id": run_id}

        # 1. fMRIPrep confounds
        conf_files = sorted(fp_func.glob("*desc-confounds_timeseries.tsv"))
        if conf_files:
            cdf = pd.read_csv(conf_files[0], sep="\t")
            for col, out_k in [
                ("framewise_displacement", "fp_fd_mean"),
                ("std_dvars", "fp_std_dvars_mean"),
                ("dvars", "fp_dvars_mean"),
                ("rmsd", "fp_rmsd_mean"),
            ]:
                if col in cdf.columns:
                    v = pd.to_numeric(cdf[col], errors="coerce").dropna()
                    row[out_k] = float(v.mean()) if len(v) else np.nan
            if "framewise_displacement" in cdf.columns:
                fd = pd.to_numeric(cdf["framewise_displacement"], errors="coerce").dropna()
                row["fp_fd_perc_gt03"] = float((fd > 0.3).mean()) if len(fd) else np.nan
            if "global_signal" in cdf.columns:
                gs = pd.to_numeric(cdf["global_signal"], errors="coerce").dropna()
                if len(gs) > 5:
                    row["fp_gs_cv"] = float(gs.std() / (abs(gs.mean()) + 1e-9))
                    t_idx = np.arange(len(gs), dtype=float)
                    row["fp_gs_drift_slope"] = float(abs(np.polyfit(t_idx, gs.to_numpy(), 1)[0]) / (abs(gs.mean()) + 1e-9))

        # 2. XCP-D linc-qc
        qc_files = sorted(xcp_func.glob("*desc-linc_qc.tsv"))
        if qc_files:
            qdf = pd.read_csv(qc_files[0], sep="\t")
            if len(qdf) > 0:
                q0 = qdf.iloc[0]
                for col in qdf.columns:
                    val = pd.to_numeric(pd.Series([q0[col]]), errors="coerce").iloc[0]
                    if np.isfinite(val):
                        row[f"xcp_{col}"] = float(val)

        # 3. XCP-D ALFF and ReHo parcellated stats (4S156Parcels)
        for stat_name, pat in [("alff", "*4S156Parcels*alff.tsv"), ("reho", "*4S156Parcels*reho.tsv")]:
            sfiles = sorted(xcp_func.glob(pat))
            if sfiles:
                sdf = pd.read_csv(sfiles[0], sep="\t")
                num_vals = sdf.select_dtypes(include=[np.number]).to_numpy().ravel()
                num_vals = num_vals[np.isfinite(num_vals)]
                if len(num_vals):
                    row[f"xcp_{stat_name}_mean"] = float(np.mean(num_vals))
                    row[f"xcp_{stat_name}_std"] = float(np.std(num_vals))

        # 4. XCP-D 4S156Parcels correlation matrix (first 100 parcels = Schaefer-100 cortical!)
        rel_files = sorted(xcp_func.glob("*4S156Parcels*relmat.tsv"))
        ts_files = sorted(xcp_func.glob("*4S156Parcels*stat-mean_timeseries.tsv"))
        mat: np.ndarray | None = None
        if rel_files:
            rdf = pd.read_csv(rel_files[0], sep="\t")
            mat = rdf.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
        elif ts_files:
            tdf = pd.read_csv(ts_files[0], sep="\t")
            ts_mat = tdf.select_dtypes(include=[np.number]).to_numpy(dtype=np.float64)
            ts_mat = np.nan_to_num(ts_mat, nan=0.0, posinf=0.0, neginf=0.0)
            mat = np.corrcoef(ts_mat, rowvar=False)
        if mat is not None:
            mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
            np.fill_diagonal(mat, 0.0)
            fc_mats[run_id] = np.clip(mat, -0.999, 0.999)
            s100 = fc_mats[run_id][:100, :100]
            triu = s100[np.triu_indices(100, k=1)]
            row["xcp_s100_fc_mean"] = float(np.mean(triu))
            row["xcp_s100_fc_abs_mean"] = float(np.mean(np.abs(triu)))
            row["xcp_s100_fc_std"] = float(np.std(triu))
            row["xcp_n_parcels"] = int(mat.shape[0])

        rows.append(row)

    return pd.DataFrame(rows), fc_mats


def _fingerprint_eval(vecs: np.ndarray, subjects: np.ndarray, sites: np.ndarray) -> dict[str, Any]:
    """Evaluate 1-NN subject connectome fingerprinting, within- vs between-subject r, and vendor separation."""
    # Cosine / Pearson correlation similarity matrix across runs
    V = vecs - vecs.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(V, axis=1, keepdims=True) + 1e-12
    Vn = V / norms
    sim = Vn @ Vn.T
    n = len(vecs)
    correct = 0
    within_r: list[float] = []
    between_r: list[float] = []
    for i in range(n):
        # Cross-vendor / different-run nearest neighbor
        order = np.argsort(-sim[i])
        nn = next(j for j in order if j != i)
        if subjects[nn] == subjects[i]:
            correct += 1
        for j in range(i + 1, n):
            if subjects[i] == subjects[j]:
                within_r.append(float(sim[i, j]))
            else:
                between_r.append(float(sim[i, j]))
    # Also compute within-vendor vs cross-vendor similarity gap (site effect)
    same_site_diff_sub = [
        float(sim[i, j]) for i in range(n) for j in range(i + 1, n) if sites[i] == sites[j] and subjects[i] != subjects[j]
    ]
    diff_site_diff_sub = [
        float(sim[i, j]) for i in range(n) for j in range(i + 1, n) if sites[i] != sites[j] and subjects[i] != subjects[j]
    ]
    return {
        "n_runs": int(n),
        "id_1nn_acc": round(float(correct / max(n, 1)), 4),
        "within_sub_r_mean": round(float(np.mean(within_r)), 4) if within_r else None,
        "between_sub_r_mean": round(float(np.mean(between_r)), 4) if between_r else None,
        "identifiability_gap_r": round(float(np.mean(within_r) - np.mean(between_r)), 4) if within_r and between_r else None,
        "vendor_bias_gap_r": round(float(np.mean(same_site_diff_sub) - np.mean(diff_site_diff_sub)), 4)
        if same_site_diff_sub and diff_site_diff_sub
        else None,
    }


def _analyze_and_plot(
    panel: pd.DataFrame,
    ghibli_df: pd.DataFrame,
    xcp_df: pd.DataFrame,
    fc_mats: dict[str, np.ndarray],
    timings: dict[str, Any],
) -> dict[str, Any]:
    """Run Analyses 1-3 and generate 3-panel publication figure."""
    df = panel.merge(ghibli_df, on="run_id", how="left").merge(xcp_df, on="run_id", how="left")
    df.to_csv(OUT_DIR / "fmriprep_xcpd_merged.tsv", sep="\t", index=False)

    # ---- Analysis 1: ghibli 4D BOLD IQMs vs fMRIPrep & XCP-D Confounds/QC ----
    align_pairs = [
        ("fd_mean_vs_fp_fd", "ghibli_fd_mean", "fp_fd_mean"),
        ("fd_mean_vs_xcp_fd", "ghibli_fd_mean", "xcp_fd_mean"),
        ("dvars_std_vs_fp_std_dvars", "ghibli_dvars_std", "fp_std_dvars_mean"),
        ("dvars_nstd_vs_fp_dvars", "ghibli_dvars_nstd", "fp_dvars_mean"),
        ("global_signal_cv_vs_fp_gs_cv", "ghibli_global_signal_cv", "fp_gs_cv"),
        ("drift_slope_vs_fp_gs_drift", "ghibli_temporal_drift_slope", "fp_gs_drift_slope"),
        ("tsnr_vs_fp_fd", "ghibli_tsnr", "fp_fd_mean"),
        ("gcor_vs_s100_fc_mean", "ghibli_gcor", "xcp_s100_fc_mean"),
        ("fd_dvars_corr_vs_fp_fd", "ghibli_fd_dvars_corr", "fp_fd_mean"),
    ]
    iqm_alignment: dict[str, Any] = {}
    for name, c1, c2 in align_pairs:
        if c1 in df.columns and c2 in df.columns:
            iqm_alignment[name] = _safe_spearman(
                pd.to_numeric(df[c1], errors="coerce").to_numpy(),
                pd.to_numeric(df[c2], errors="coerce").to_numpy(),
            )

    # Check blind ghibli detection of the 8 corrupted BOLD runs (Motion4D + GhostDrift) vs 12 clean real runs
    y_corrupt = df["is_corrupted"].to_numpy(dtype=int)
    corrupt_det: dict[str, float] = {}
    for col in [
        "ghibli_fd_mean",
        "ghibli_dvars_std",
        "ghibli_gsr_y",
        "ghibli_temporal_drift_slope",
        "ghibli_tsnr",
        "fp_fd_mean",
        "fp_std_dvars_mean",
    ]:
        if col in df.columns:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy()
            if np.isfinite(vals).all() and len(np.unique(y_corrupt)) == 2:
                auc = float(roc_auc_score(y_corrupt, vals))
                corrupt_det[col] = round(max(auc, 1.0 - auc), 4)

    # ---- Analysis 2: Schaefer-100 Connectome Distortion & QC-FC Bias ----
    iu = np.triu_indices(100, k=1)
    run_ids = df["run_id"].tolist()
    valid_ids = [rid for rid in run_ids if rid in fc_mats]
    df_fc = df[df["run_id"].isin(valid_ids)].reset_index(drop=True)
    # Fisher-z edge matrix (n_runs x 4950 edges)
    Z_edges = np.vstack([np.arctanh(fc_mats[rid][:100, :100][iu]) for rid in df_fc["run_id"]])

    # Paired connectome similarity & edgewise |Delta z| relative to clean OXF1PRI per subject
    pair_shifts: dict[str, list[dict[str, float]]] = {"NOT1ACH": [], "NOT3GEM": [], "Motion4D": [], "GhostDrift": []}
    for sub in sorted(df_fc["subject"].unique()):
        base_id = f"{sub}_ses-OXF1PRI"
        if base_id not in fc_mats:
            continue
        z_base = np.arctanh(fc_mats[base_id][:100, :100][iu])
        for target_ses in pair_shifts:
            tid = f"{sub}_ses-{target_ses}"
            if tid not in fc_mats:
                continue
            z_tgt = np.arctanh(fc_mats[tid][:100, :100][iu])
            r_sim = float(np.corrcoef(z_base, z_tgt)[0, 1])
            mae_z = float(np.mean(np.abs(z_tgt - z_base)))
            pair_shifts[target_ses].append({"fc_corr_vs_oxf_clean": r_sim, "edge_mae_z": mae_z})

    connectome_distortion = {
        k: {
            "n_pairs": len(v),
            "mean_fc_corr_vs_oxf_clean": round(float(np.mean([x["fc_corr_vs_oxf_clean"] for x in v])), 4) if v else None,
            "mean_edge_mae_z": round(float(np.mean([x["edge_mae_z"] for x in v])), 4) if v else None,
        }
        for k, v in pair_shifts.items()
    }

    # QC-FC edgewise correlation (across all runs vs clean-only runs)
    fd_all = pd.to_numeric(df_fc["fp_fd_mean"], errors="coerce").to_numpy()
    clean_mask = (df_fc["is_corrupted"] == 0).to_numpy()

    def _qcfc_stats(Z: np.ndarray, fd: np.ndarray) -> dict[str, Any]:
        # Vectorized Pearson correlation between each edge and FD
        f = fd - fd.mean()
        Zc = Z - Z.mean(axis=0, keepdims=True)
        r = (f @ Zc) / (np.linalg.norm(f) * np.linalg.norm(Zc, axis=0) + 1e-12)
        n = len(fd)
        t_stat = r * np.sqrt((n - 2) / np.maximum(1.0 - r**2, 1e-12))
        p_vals = 2.0 * stats.t.sf(np.abs(t_stat), df=n - 2)
        return {
            "n_runs": int(n),
            "median_abs_qcfc_r": round(float(np.median(np.abs(r))), 4),
            "pct_edges_p_lt_005": round(float(100.0 * np.mean(p_vals < 0.05)), 2),
        }

    qcfc_audit = {
        "all_20_contaminated": _qcfc_stats(Z_edges, fd_all),
        "clean_12_only": _qcfc_stats(Z_edges[clean_mask], fd_all[clean_mask]),
    }

    # ---- Analysis 3: Traveling-Subject Fingerprinting & Blind QC-Gated Harmonization ----
    # Build blind ghibli composite anomaly z-score (unsupervised across pool, using fd_mean + gsr_y + drift_slope)
    z_fd = stats.zscore(pd.to_numeric(df_fc["ghibli_fd_mean"], errors="coerce").fillna(0).to_numpy())
    z_gsr = stats.zscore(pd.to_numeric(df_fc["ghibli_gsr_y"], errors="coerce").fillna(0).to_numpy())
    z_dr = stats.zscore(pd.to_numeric(df_fc["ghibli_temporal_drift_slope"], errors="coerce").fillna(0).to_numpy())
    df_fc["ghibli_bold_qc_score"] = np.maximum.reduce([z_fd, z_gsr, z_dr])
    # Gate out top-8 flagged (or z > 0.75) purely blindly using ghibli IQMs!
    gate_thresh = 0.75
    gated_mask = (df_fc["ghibli_bold_qc_score"] <= gate_thresh).to_numpy()
    gate_recall = float((~gated_mask[df_fc["is_corrupted"] == 1]).mean()) if (df_fc["is_corrupted"] == 1).any() else 0.0
    gate_fpr = float((~gated_mask[df_fc["is_corrupted"] == 0]).mean()) if (df_fc["is_corrupted"] == 0).any() else 0.0

    # Evaluate fingerprinting on (a) Clean 12 Raw/ComBat/BW-OT, (b) Contaminated 20 Raw/ComBat/BW-OT, (c) Blind QC-Gated ComBat/BW-OT
    def _harm_and_fp(sub_df: pd.DataFrame, Z_sub: np.ndarray) -> dict[str, Any]:
        if len(sub_df) < 4 or sub_df["vendor"].nunique() < 2:
            return {"Raw": _fingerprint_eval(Z_sub, sub_df["subject"].astype(str).to_numpy(), sub_df["vendor"].astype(str).to_numpy())}
        k_pc = min(8, len(sub_df) - 2)
        p_mod = PCA(n_components=k_pc, random_state=42)
        P_sub = p_mod.fit_transform(Z_sub)
        cols = [f"pc_{j}" for j in range(k_pc)]
        hdf = pd.DataFrame(P_sub, columns=cols)
        hdf["vendor"] = sub_df["vendor"].astype(str).to_numpy()
        subs = sub_df["subject"].astype(str).to_numpy()
        vends = sub_df["vendor"].astype(str).to_numpy()

        out: dict[str, Any] = {}
        out["Raw"] = _fingerprint_eval(Z_sub, subs, vends)
        if sub_df["vendor"].value_counts().min() >= 2:
            cb_df = harmonize_combat(hdf, cols, site_col="vendor")
            Z_cb = p_mod.inverse_transform(cb_df[cols].to_numpy())
            out["ComBat"] = _fingerprint_eval(Z_cb, subs, vends)

            bw_df = harmonize_bures_wasserstein_ot(hdf, cols, site_col="vendor", quantile_pre=False)
            Z_bw = p_mod.inverse_transform(bw_df[cols].to_numpy())
            out["BW-OT"] = _fingerprint_eval(Z_bw, subs, vends)
        return out

    fingerprinting = {
        "clean_12_3vendor": _harm_and_fp(df_fc[clean_mask].reset_index(drop=True), Z_edges[clean_mask]),
        "contaminated_20_ungated": _harm_and_fp(df_fc, Z_edges),
        "blind_ghibli_qc_gated": {
            "n_retained": int(gated_mask.sum()),
            "corrupted_recall": round(gate_recall, 4),
            "clean_fpr": round(gate_fpr, 4),
            "metrics": _harm_and_fp(df_fc[gated_mask].reset_index(drop=True), Z_edges[gated_mask])
            if gated_mask.sum() >= 6
            else {},
        },
    }

    # ---------------- 3-PANEL PUBLICATION FIGURE ----------------
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.1), dpi=180)

    # Panel A: ghibli 4D FD vs fMRIPrep FD (real + Motion4D + GhostDrift)
    ax = axes[0]
    cond_styles = [
        ("real_clean", "#4c78a8", "o", "Real 3-Vendor Clean (n=12)"),
        ("ghibli_motion4d", "#e45756", "^", "ghibli Motion4D (n=4)"),
        ("ghibli_ghost_drift", "#f58518", "s", "ghibli Ghost+Drift (n=4)"),
    ]
    for cond, col, mk, lbl in cond_styles:
        sub_d = df_fc[df_fc["condition"] == cond]
        ax.scatter(
            sub_d["ghibli_fd_mean"],
            sub_d["fp_fd_mean"],
            color=col,
            marker=mk,
            s=65,
            alpha=0.9,
            edgecolors="black",
            linewidths=0.5,
            label=lbl,
        )
    r_fd = iqm_alignment.get("fd_mean_vs_fp_fd", {}).get("rho")
    ax.set_xlabel("ghibli Blind 4D FD Mean (mm)")
    ax.set_ylabel("Official fMRIPrep Mean FD (mm)")
    ax.set_title(f"A. ghibli vs. fMRIPrep 24.1.1 FD (ρ = {r_fd})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel B: Schaefer-100 Connectome Stability vs Clean OXF1PRI
    ax = axes[1]
    sess_plot = ["NOT1ACH", "NOT3GEM", "Motion4D", "GhostDrift"]
    sess_lbls = ["Real Philips\n(Cross-Vendor)", "Real GE\n(Cross-Vendor)", "ghibli\nMotion4D", "ghibli\nGhost+Drift"]
    fc_rs = [connectome_distortion[s]["mean_fc_corr_vs_oxf_clean"] or 0.0 for s in sess_plot]
    colors_b = ["#4c78a8", "#54a24b", "#e45756", "#f58518"]
    xb = np.arange(len(sess_plot))
    ax.bar(xb, fc_rs, color=colors_b, alpha=0.88, width=0.55)
    for i_b, val in enumerate(fc_rs):
        ax.text(i_b, val + 0.015, f"{val:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(sess_lbls, fontsize=8.3)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Schaefer-100 FC Correlation vs. Clean Siemens")
    ax.set_title("B. Downstream XCP-D Schaefer-100 Connectome Stability", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Traveling-Subject Identifiability Gap (Within - Between r) across Regimes
    ax = axes[2]
    regimes = [
        ("Clean 3-Vendor\nRaw", fingerprinting["clean_12_3vendor"].get("Raw", {}).get("identifiability_gap_r")),
        ("Clean 3-Vendor\nComBat", fingerprinting["clean_12_3vendor"].get("ComBat", {}).get("identifiability_gap_r")),
        ("Clean 3-Vendor\nBW-OT", fingerprinting["clean_12_3vendor"].get("BW-OT", {}).get("identifiability_gap_r")),
        ("Contam. 20\nNaive Raw", fingerprinting["contaminated_20_ungated"].get("Raw", {}).get("identifiability_gap_r")),
        ("Contam. 20\nNaive ComBat", fingerprinting["contaminated_20_ungated"].get("ComBat", {}).get("identifiability_gap_r")),
        (
            "Blind QC-Gated\nComBat",
            fingerprinting["blind_ghibli_qc_gated"]["metrics"].get("ComBat", {}).get("identifiability_gap_r", 0.0),
        ),
    ]
    xc = np.arange(len(regimes))
    vals_c = [v or 0.0 for _, v in regimes]
    cols_c = ["#7f7f7f", "#4c78a8", "#54a24b", "#e45756", "#f58518", "#2ca02c"]
    ax.bar(xc, vals_c, color=cols_c, alpha=0.88, width=0.58)
    ax.set_xticks(xc)
    ax.set_xticklabels([k for k, _ in regimes], fontsize=7.6)
    ax.set_ylabel("Identifiability Gap (Within − Between Sub r)")
    ax.set_title("C. Functional Fingerprinting & Blind QC-Gated Harm.", fontsize=10, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig1_fmriprep_xcpd_audit.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "benchmark": "priority2a_fmriprep_xcpd_audit",
        "containers": {"fmriprep": str(FMRIPREP_SIF), "xcp_d": str(XCPD_SIF)},
        "n_subjects": int(df_fc["subject"].nunique()),
        "n_bold_runs_completed": int(len(df_fc)),
        "pipeline_timings_s": timings,
        "ghibli_vs_fmriprep_xcpd_alignment": iqm_alignment,
        "corrupted_run_detection_auc": corrupt_det,
        "schaefer100_connectome_distortion": connectome_distortion,
        "qcfc_audit": qcfc_audit,
        "fingerprinting_and_harmonization": fingerprinting,
        "figure": str(fig_path),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {REF_JSON} and {fig_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2A-4: fMRIPrep 24.1.1 + XCP-D 0.10.0 audit.")
    parser.add_argument("--limit-subjects", type=int, default=4, help="Number of ON-Harmony traveling subjects (1-4).")
    parser.add_argument("--nprocs", type=int, default=8)
    parser.add_argument("--omp-nthreads", type=int, default=4)
    parser.add_argument("--mem-mb", type=int, default=24000)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    subs = SUBJECTS_DEFAULT[: args.limit_subjects]
    panel = _stage_bids_and_twins(subs)
    panel.to_csv(OUT_DIR / "panel_manifest.tsv", sep="\t", index=False)
    print(
        f"Staged fMRIPrep+XCP-D panel: {len(subs)} subjects, {len(panel)} BOLD runs "
        f"({panel['condition'].value_counts().to_dict()})",
        flush=True,
    )

    ghibli_df = _extract_ghibli_bold_iqms(panel)
    if args.analyze_only:
        tdf = pd.read_csv(OUT_DIR / "pipeline_timings.tsv", sep="\t") if (OUT_DIR / "pipeline_timings.tsv").exists() else pd.DataFrame()
        timings = {str(r["subject"]): dict(r) for _, r in tdf.iterrows()} if len(tdf) else {}
    else:
        timings = _run_fmriprep_and_xcpd_sequential(
            panel, nprocs=args.nprocs, omp_threads=args.omp_nthreads, mem_mb=args.mem_mb
        )

    xcp_df, fc_mats = _parse_fmriprep_xcpd(panel)
    summary = _analyze_and_plot(panel, ghibli_df, xcp_df, fc_mats, timings)
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)
    print(
        json.dumps(
            {
                "n_completed": summary["n_bold_runs_completed"],
                "alignment": summary["ghibli_vs_fmriprep_xcpd_alignment"],
                "connectome_distortion": summary["schaefer100_connectome_distortion"],
                "qcfc_audit": summary["qcfc_audit"],
                "fingerprinting": summary["fingerprinting_and_harmonization"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
