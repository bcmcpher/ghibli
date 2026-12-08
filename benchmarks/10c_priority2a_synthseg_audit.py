"""Priority 2 / Track 2A-2: Official SynthSeg 2.0 Downstream Volumetric & QC Audit.

Runs containerized FreeSurfer 7.4.1 `mri_synthseg --robust --parc --vol --qc --cpu --threads 6`
strictly sequentially in per-cohort batch mode across 4 clinical/multi-site cohorts (~233 scans):

  - Part A (IXI, n = 60, 20/vendor across ages 20-86):
      1. Validates ghibli lightweight volumetrics against SynthSeg 2.0 gold-standard eTIV,
         cortical GM, cerebral WM, ventricles, hippocampus, and BPF.
      2. Benchmarks strict 5-fold OOS harmonization (Raw, ComBat, CovBat, W-BLR, BW-OT,
         Quantile+BW-OT) directly on SynthSeg 2.0 99 anatomical ROI volumes.
  - Part B (OASIS-2, n = 80 longitudinal scans across 30 CN/AD subjects):
      1. Validates longitudinal atrophy slopes (Delta hippocampus/yr, cortex/yr, ventricles/yr,
         BPF/yr) separating Demented vs. Nondemented and correlates against clinical nWBV
         and ghibli longitudinal volumetric slopes.
  - Part C (MR-ART real motion n = 45 + ghibli Motion3D synthetic twins n = 12 new / 18 total):
      1. Compares SynthSeg 2.0 automated `--qc` Dice scores vs. human MR-ART ratings (1/2/3)
         and ghibli blind IQMs (`cjv`, `cat_ncr`, `rpve_wm`, `laplacian_var`).
      2. Quantifies motion-induced pseudo-atrophy (%Delta cortex, hippocampus, ventricles) in
         real MR-ART motion vs. ghibli PE-aligned `Motion3D` twins.
  - Part D (Stage 3A Real Lesions, n = 36 across WMH 2017, BTC tumors, ARC stroke, EPISURG):
      1. Audits SynthSeg `--qc` correlation with `lesion_vol_cm3` (pathology-QC confounding)
         compared against ghibli lesion-masked IQMs.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from ghibli.config import SiteProfileConfig
from ghibli.harmonization.combat import fit_transform_combat_split, fit_transform_covbat_split
from ghibli.harmonization.distributional import fit_transform_bures_wasserstein_ot_split
from ghibli.harmonization.normative import fit_predict_normative_zscores
from ghibli.io.bids import BIDSScan
from ghibli.pipeline.engine import execute_recipe
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe, derive_seed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FS_SIF = Path("/media/data/qc-studio/data/nipoppy/containers/freesurfer_7.4.1.sif")
FS_LICENSE = Path("/media/data/qc-studio/data/license.txt")
DERIV_ROOT = Path("/media/data/qc-studio/data/external_derivatives/synthseg")

IXI_MANIFEST = Path("/media/data/qc-studio/data/external_cohorts/ixi/ixi_manifest.tsv")
IXI_GHIBLI = Path("benchmark_output/09a_stage4_ixi_lifespan_covariates/ixi_features.tsv")

OASIS_MANIFEST = Path("/media/data/qc-studio/data/external_cohorts/oasis2/oasis2_manifest.tsv")
OASIS_GHIBLI = Path("benchmark_output/09b_stage4_oasis2_longitudinal_atrophy/oasis2_features.tsv")

MRART_BIDS = Path("/media/data/qc-studio/data/mrart/bids")
MRART_SCORES = Path("/media/data/qc-studio/data/mrart/derivatives/scores.tsv")
MRART_GHIBLI_NEW = Path("benchmark_output/09d_stage4_new_iqm_real_validation/mrart_t1w_new_iqms.tsv")
MRART_GHIBLI_OLD = Path("benchmark_output/01_mriqc_alignment_v2/merged_alignment.tsv")

LESION_IQMS = Path("benchmark_output/08a_stage3a_real_lesion_audit/all_real_lesion_iqms.tsv")
LESION_MASKED = Path("benchmark_output/08a_stage3a_real_lesion_audit/masked_focal_iqms.tsv")

OUT_DIR = Path("benchmark_output/10c_priority2a_synthseg_audit")
REF_JSON = Path("benchmarks/references/priority2a_synthseg_audit.json")


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 5 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return {"rho": None, "p": None, "n": n}
    r, p = stats.spearmanr(x[mask], y[mask])
    return {"rho": round(float(r), 4), "p": float(p), "n": n}


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    s_pool = np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / (len(a) + len(b) - 2))
    return float((np.mean(a) - np.mean(b)) / (s_pool + 1e-12))


def _derive_synthseg_summary(vol_df: pd.DataFrame, qc_df: pd.DataFrame) -> pd.DataFrame:
    """Merge SynthSeg vol.csv and qc.csv and compute key normalized anatomical summary metrics."""
    df = vol_df.merge(qc_df, on="subject", how="inner")
    etiv = pd.to_numeric(df["total intracranial"], errors="coerce")
    cortex = pd.to_numeric(df["left cerebral cortex"], errors="coerce") + pd.to_numeric(
        df["right cerebral cortex"], errors="coerce"
    )
    wm = pd.to_numeric(df["left cerebral white matter"], errors="coerce") + pd.to_numeric(
        df["right cerebral white matter"], errors="coerce"
    )
    hipp = pd.to_numeric(df["left hippocampus"], errors="coerce") + pd.to_numeric(
        df["right hippocampus"], errors="coerce"
    )
    amyg = pd.to_numeric(df["left amygdala"], errors="coerce") + pd.to_numeric(
        df["right amygdala"], errors="coerce"
    )
    thal = pd.to_numeric(df["left thalamus"], errors="coerce") + pd.to_numeric(
        df["right thalamus"], errors="coerce"
    )
    vent = (
        pd.to_numeric(df["left lateral ventricle"], errors="coerce")
        + pd.to_numeric(df["right lateral ventricle"], errors="coerce")
        + pd.to_numeric(df["left inferior lateral ventricle"], errors="coerce")
        + pd.to_numeric(df["right inferior lateral ventricle"], errors="coerce")
        + pd.to_numeric(df["3rd ventricle"], errors="coerce")
        + pd.to_numeric(df["4th ventricle"], errors="coerce")
    )
    cb_gm = pd.to_numeric(df["left cerebellum cortex"], errors="coerce") + pd.to_numeric(
        df["right cerebellum cortex"], errors="coerce"
    )
    cb_wm = pd.to_numeric(df["left cerebellum white matter"], errors="coerce") + pd.to_numeric(
        df["right cerebellum white matter"], errors="coerce"
    )
    bs = pd.to_numeric(df["brain-stem"], errors="coerce")
    subcort = (
        hipp
        + amyg
        + thal
        + pd.to_numeric(df["left caudate"], errors="coerce")
        + pd.to_numeric(df["right caudate"], errors="coerce")
        + pd.to_numeric(df["left putamen"], errors="coerce")
        + pd.to_numeric(df["right putamen"], errors="coerce")
        + pd.to_numeric(df["left pallidum"], errors="coerce")
        + pd.to_numeric(df["right pallidum"], errors="coerce")
        + pd.to_numeric(df["left accumbens area"], errors="coerce")
        + pd.to_numeric(df["right accumbens area"], errors="coerce")
        + pd.to_numeric(df["left ventral DC"], errors="coerce")
        + pd.to_numeric(df["right ventral DC"], errors="coerce")
    )
    parenchyma = cortex + wm + subcort + cb_gm + cb_wm + bs

    qc_cols = [c for c in qc_df.columns if c != "subject"]
    extra = pd.DataFrame(
        {
            "ss_etiv_ml": etiv / 1000.0,
            "ss_cortex_ml": cortex / 1000.0,
            "ss_wm_ml": wm / 1000.0,
            "ss_hipp_ml": hipp / 1000.0,
            "ss_amyg_ml": amyg / 1000.0,
            "ss_vent_ml": vent / 1000.0,
            "ss_bpf": parenchyma / (etiv + 1e-9),
            "ss_cortex_frac": cortex / (etiv + 1e-9),
            "ss_wm_frac": wm / (etiv + 1e-9),
            "ss_hipp_frac": hipp / (etiv + 1e-9),
            "ss_vent_frac": vent / (etiv + 1e-9),
            "ss_qc_mean": df[qc_cols].apply(pd.to_numeric, errors="coerce").mean(axis=1),
            "ss_qc_min": df[qc_cols].apply(pd.to_numeric, errors="coerce").min(axis=1),
        },
        index=df.index,
    )
    return pd.concat([df, extra], axis=1)


def _run_synthseg_batch(
    cohort_name: str,
    scan_records: list[dict[str, Any]],
    threads: int = 6,
) -> tuple[pd.DataFrame, float]:
    """Run mri_synthseg --robust --parc --vol --qc --cpu in batch mode on a cohort."""
    cdir = DERIV_ROOT / cohort_name
    in_dir = cdir / "inputs"
    seg_dir = cdir / "segs"
    in_dir.mkdir(parents=True, exist_ok=True)
    seg_dir.mkdir(parents=True, exist_ok=True)
    vol_csv = cdir / "vol.csv"
    qc_csv = cdir / "qc.csv"
    timing_json = cdir / "timing.json"

    # Check if already complete for all expected subjects
    expected_ids = {str(r["ss_id"]) for r in scan_records}
    if vol_csv.exists() and qc_csv.exists():
        vdf = pd.read_csv(vol_csv)
        qdf = pd.read_csv(qc_csv)
        if expected_ids.issubset(set(vdf["subject"].astype(str))) and expected_ids.issubset(
            set(qdf["subject"].astype(str))
        ):
            elapsed = json.loads(timing_json.read_text()).get("elapsed_s", 0.0) if timing_json.exists() else 0.0
            print(f"  [SynthSeg] Loaded cached {cohort_name} ({len(vdf)} scans).", flush=True)
            return _derive_synthseg_summary(vdf, qdf), float(elapsed)

    # Stage clean .nii.gz symlinks or converted files into in_dir so every scan lives under one mount
    in_lines: list[str] = []
    out_lines: list[str] = []
    for r in scan_records:
        ss_id = str(r["ss_id"])
        src = Path(str(r["scan_path"]))
        dst_in = in_dir / f"{ss_id}.nii.gz"
        if not dst_in.exists():
            if src.suffix == ".hdr" or src.name.endswith(".nifti.hdr"):
                img = nib.load(str(src))
                data = np.asarray(img.get_fdata(), dtype=np.float32)
                if data.ndim == 4 and data.shape[-1] == 1:
                    data = data[..., 0]
                nib.save(nib.Nifti1Image(data, img.affine), str(dst_in))
            else:
                dst_in.symlink_to(src.resolve())
        in_lines.append(f"/work/inputs/{ss_id}.nii.gz")
        out_lines.append(f"/work/segs/{ss_id}_seg.nii.gz")

    (cdir / "inputs.txt").write_text("\n".join(in_lines) + "\n")
    (cdir / "outputs.txt").write_text("\n".join(out_lines) + "\n")

    cmd = [
        "apptainer", "exec", "--cleanenv",
        "-B", f"{FS_LICENSE.resolve()}:/usr/local/freesurfer/.license:ro",
        "-B", f"{cdir.resolve()}:/work",
        "-B", "/media/data/qc-studio/data:/media/data/qc-studio/data:ro",
        str(FS_SIF),
        "mri_synthseg",
        "--i", "/work/inputs",
        "--o", "/work/segs",
        "--robust", "--parc",
        "--vol", "/work/vol.csv",
        "--qc", "/work/qc.csv",
        "--cpu",
        "--threads", str(threads),
    ]
    print(f"  [SynthSeg 2.0] Running batch '{cohort_name}' ({len(scan_records)} scans, {threads} CPU threads)...", flush=True)
    t0 = time.perf_counter()
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
    elapsed = time.perf_counter() - t0
    if res.returncode != 0 or not vol_csv.exists() or not qc_csv.exists():
        (OUT_DIR / f"err_synthseg_{cohort_name}.log").write_text(res.stdout[-12000:] if res.stdout else "")
        raise RuntimeError(f"SynthSeg batch '{cohort_name}' failed (rc={res.returncode}) after {elapsed:.1f}s")

    timing_json.write_text(
        json.dumps(
            {"cohort": cohort_name, "n_scans": len(scan_records), "elapsed_s": round(elapsed, 2), "sec_per_scan": round(elapsed / max(len(scan_records), 1), 2)},
            indent=2,
        )
    )
    print(f"      -> OK '{cohort_name}' ({len(scan_records)} scans) in {elapsed:.1f}s ({elapsed/len(scan_records):.1f}s/scan)", flush=True)
    return _derive_synthseg_summary(pd.read_csv(vol_csv), pd.read_csv(qc_csv)), elapsed


def _build_cohorts() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Select deterministic stratified panels for IXI, OASIS-2, MR-ART, MR-ART Motion3D twins, and Lesions."""
    # 1. IXI (n = 60: 20 per vendor across age distribution)
    ixi = pd.read_csv(IXI_MANIFEST, sep="\t")
    ixi = ixi[ixi["nifti_path"].apply(lambda p: Path(str(p)).exists())].dropna(subset=["age", "sex"]).copy()
    ixi_sel: list[dict[str, Any]] = []
    for site in sorted(ixi["site"].unique()):
        sdf = ixi[ixi["site"] == site].sort_values("age").reset_index(drop=True)
        q_idx = np.linspace(0, len(sdf) - 1, 20, dtype=int)
        for qi in q_idx:
            r = sdf.iloc[int(qi)]
            ixi_sel.append(
                {
                    "ss_id": str(r["scan_id"]),
                    "scan_id": str(r["scan_id"]),
                    "subject": str(r["subject"]),
                    "site": str(r["site"]),
                    "vendor": str(r["vendor"]),
                    "age": float(r["age"]),
                    "sex": str(r["sex"]),
                    "scan_path": str(r["nifti_path"]),
                }
            )
    ixi_df = pd.DataFrame(ixi_sel)

    # 2. OASIS-2 (n = 80 longitudinal scans across 30 subjects: 15 Nondemented + 15 Demented, >=2 visits)
    oasis = pd.read_csv(OASIS_MANIFEST, sep="\t")
    oasis = oasis[oasis["nifti_path"].apply(lambda p: Path(str(p)).exists())].copy()
    visit_counts = oasis.groupby("subject")["visit"].nunique()
    multi_subs = set(visit_counts[visit_counts >= 2].index)
    oasis_m = oasis[oasis["subject"].isin(multi_subs)].copy()
    oasis_sel: list[dict[str, Any]] = []
    for grp in ["Nondemented", "Demented"]:
        g_subs = (
            oasis_m[oasis_m["group"] == grp]
            .groupby("subject")
            .agg(n_visits=("visit", "count"), max_delay=("mr_delay_days", "max"), age0=("age", "min"))
            .sort_values(["n_visits", "max_delay"], ascending=[False, False])
            .head(15)
            .index.tolist()
        )
        sub_rows = oasis_m[oasis_m["subject"].isin(g_subs)].sort_values(["subject", "visit"])
        for _, r in sub_rows.iterrows():
            oasis_sel.append(
                {
                    "ss_id": str(r["scan_id"]),
                    "scan_id": str(r["scan_id"]),
                    "subject": str(r["subject"]),
                    "group": str(r["group"]),
                    "visit": int(r["visit"]),
                    "mr_delay_days": float(r["mr_delay_days"]),
                    "age": float(r["age"]),
                    "sex": str(r["sex"]),
                    "cdr": float(r["cdr"]) if pd.notna(r["cdr"]) else np.nan,
                    "etiv_oasis": float(r["etiv"]) if pd.notna(r["etiv"]) else np.nan,
                    "nwbv_oasis": float(r["nwbv"]) if pd.notna(r["nwbv"]) else np.nan,
                    "scan_path": str(r["nifti_path"]),
                }
            )
    oasis_df = pd.DataFrame(oasis_sel)

    # 3. MR-ART (n = 45: 15 subjects with all 3 scans Score 1, 2, 3)
    scores = pd.read_csv(MRART_SCORES, sep="\t")
    scores["subject"] = scores["bids_name"].str.extract(r"(sub-\d+)")
    mrart_rows: list[dict[str, Any]] = []
    valid_subs: list[str] = []
    for sub, gdf in scores.groupby("subject"):
        sc_set = set(gdf["score"].astype(int).tolist())
        if {1, 2, 3}.issubset(sc_set):
            # verify all 3 files exist
            ok = True
            for sc in [1, 2, 3]:
                bn = str(gdf[gdf["score"] == sc].iloc[0]["bids_name"])
                if not (MRART_BIDS / str(sub) / "anat" / f"{bn}.nii.gz").exists():
                    ok = False
            if ok:
                valid_subs.append(str(sub))
    valid_subs = sorted(valid_subs)[:15]
    for sub in valid_subs:
        gdf = scores[scores["subject"] == sub]
        for sc in [1, 2, 3]:
            bn = str(gdf[gdf["score"] == sc].iloc[0]["bids_name"])
            p = MRART_BIDS / sub / "anat" / f"{bn}.nii.gz"
            mrart_rows.append(
                {
                    "ss_id": bn,
                    "bids_name": bn,
                    "subject": sub,
                    "mrart_score": int(sc),
                    "scan_path": str(p),
                }
            )
    mrart_df = pd.DataFrame(mrart_rows)

    # 4. ghibli PE-aligned Motion3D synthetic twins from first 6 clean MR-ART Score-1 subjects
    twins_dir = DERIV_ROOT / "mrart_twins" / "generated"
    twins_dir.mkdir(parents=True, exist_ok=True)
    passthrough = SiteProfileConfig(site_id="Native", passthrough=True)
    twin_rows: list[dict[str, Any]] = []
    for sub in valid_subs[:6]:
        base_row = mrart_df[(mrart_df["subject"] == sub) & (mrart_df["mrart_score"] == 1)].iloc[0]
        base_path = Path(str(base_row["scan_path"]))
        base_json = base_path.with_suffix("").with_suffix(".json")
        scan_in = BIDSScan(
            subject=sub.replace("sub-", ""),
            session=None,
            modality="T1w",
            datatype="anat",
            nifti_path=base_path,
            json_path=base_json if base_json.exists() else None,
        )
        for sev, tag in [(0.46, "s046"), (0.75, "s075")]:
            tid = f"{sub}_motion3d_{tag}"
            out_nii = twins_dir / f"{tid}.nii.gz"
            if not out_nii.exists():
                rec = ScanRecipe(
                    recipe_id=tid,
                    scan=scan_in,
                    site=passthrough,
                    artifacts=[PlannedArtifact("motion_3d", sev)],
                    seed=derive_seed(20261206, f"synthseg_twin_{sub}_{tag}"),
                )
                ctx = execute_recipe(rec, noise_calibration="excess_variance", device="cpu").ctx
                nib.save(nib.Nifti1Image(ctx.data.astype(np.float32), ctx.affine), str(out_nii))
            twin_rows.append(
                {
                    "ss_id": tid,
                    "subject": sub,
                    "severity": float(sev),
                    "base_bids_name": str(base_row["bids_name"]),
                    "scan_path": str(out_nii),
                }
            )
    twins_df = pd.DataFrame(twin_rows)

    # 5. Stage 3A Real Lesions (n = 36: 9 each across WMH 2017, BTC preop, ARC stroke, EPISURG)
    les_all = pd.read_csv(LESION_IQMS, sep="\t")
    les_all = les_all[(les_all["modality"] == "T1w") & (les_all["status"] == "ok")].copy()
    les_all = les_all[les_all["scan_path"].apply(lambda p: Path(str(p)).exists())].copy()
    les_sel: list[dict[str, Any]] = []
    for coh in ["wmh_2017", "ds001226_btc_preop", "ds004884_arc_stroke", "episurg"]:
        cdf = les_all[(les_all["cohort"] == coh) & (les_all["lesion_vol_cm3"] > 0)].sort_values("lesion_vol_cm3").reset_index(drop=True)
        q_idx = np.linspace(0, len(cdf) - 1, min(9, len(cdf)), dtype=int)
        for j, qi in enumerate(q_idx):
            r = cdf.iloc[int(qi)]
            les_sel.append(
                {
                    "ss_id": f"{coh}_{j+1:02d}_{r['subject']}",
                    "cohort": coh,
                    "pathology": str(r["pathology"]),
                    "subject": str(r["subject"]),
                    "site": str(r["site"]),
                    "lesion_vol_cm3": float(r["lesion_vol_cm3"]),
                    "iqm_cjv": float(r["iqm_cjv"]),
                    "iqm_cnr": float(r["iqm_cnr"]),
                    "iqm_efc": float(r["iqm_efc"]),
                    "scan_path": str(r["scan_path"]),
                }
            )
    les_df = pd.DataFrame(les_sel)
    return ixi_df, oasis_df, mrart_df, twins_df, les_df


def _eval_ixi_harmonization(df: pd.DataFrame, roi_cols: list[str]) -> dict[str, Any]:
    """Strict 5-fold OOS harmonization on SynthSeg 2.0 99 anatomical ROI volumes (IXI n=60)."""
    work = df.dropna(subset=roi_cols + ["site", "age", "sex"]).reset_index(drop=True).copy()
    work["sex_num"] = (work["sex"].astype(str).str.upper() == "M").astype(float)
    sites = work["site"].astype(str).to_numpy()
    uniq_sites = sorted(np.unique(sites).tolist())
    site_idx = np.array([uniq_sites.index(s) for s in sites])
    age = work["age"].to_numpy(dtype=float)
    sex = work["sex_num"].to_numpy(dtype=float)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    methods = ["Raw", "ComBat", "CovBat", "W-BLR", "BW-OT", "Quantile+BW-OT"]
    oof: dict[str, np.ndarray] = {m: np.zeros((len(work), len(roi_cols)), dtype=float) for m in methods}

    for tr_idx, te_idx in skf.split(work, site_idx):
        tr_df = work.iloc[tr_idx].copy()
        te_df = work.iloc[te_idx].copy()

        oof["Raw"][te_idx] = te_df[roi_cols].to_numpy(dtype=float)

        _, te_cb = fit_transform_combat_split(tr_df, te_df, roi_cols, site_col="site", covar_cols=["age", "sex_num"])
        oof["ComBat"][te_idx] = te_cb[roi_cols].to_numpy(dtype=float)

        _, te_cov = fit_transform_covbat_split(
            tr_df, te_df, roi_cols, site_col="site", covar_cols=["age", "sex_num"], pca_var_threshold=0.80
        )
        oof["CovBat"][te_idx] = te_cov[roi_cols].to_numpy(dtype=float)

        _, te_wblr = fit_predict_normative_zscores(
            tr_df, te_df, roi_cols, site_col="site", covar_cols=["age", "sex_num"], n_iter=60
        )
        oof["W-BLR"][te_idx] = te_wblr[roi_cols].to_numpy(dtype=float)

        _, te_bw = fit_transform_bures_wasserstein_ot_split(
            tr_df, te_df, roi_cols, site_col="site", covar_cols=["age", "sex_num"], quantile_pre=False
        )
        oof["BW-OT"][te_idx] = te_bw[roi_cols].to_numpy(dtype=float)

        _, te_qbw = fit_transform_bures_wasserstein_ot_split(
            tr_df, te_df, roi_cols, site_col="site", covar_cols=["age", "sex_num"], quantile_pre=True
        )
        oof["Quantile+BW-OT"][te_idx] = te_qbw[roi_cols].to_numpy(dtype=float)

    results: dict[str, Any] = {}
    for m in methods:
        X = np.nan_to_num(oof[m], nan=0.0, posinf=0.0, neginf=0.0)
        # Evaluate Site AUC, Age R2, Sex AUC using nested 5-fold CV on OOF harmonized matrix
        site_probs = np.zeros((len(X), len(uniq_sites)))
        age_pred = np.zeros(len(X))
        sex_prob = np.zeros(len(X))
        for tr_i, te_i in skf.split(X, site_idx):
            sc = StandardScaler()
            Xtr = sc.fit_transform(X[tr_i])
            Xte = sc.transform(X[te_i])
            rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
            rf.fit(Xtr, site_idx[tr_i])
            site_probs[te_i] = rf.predict_proba(Xte)

            reg = RidgeCV(alphas=np.logspace(-2, 4, 25))
            reg.fit(Xtr, age[tr_i])
            age_pred[te_i] = reg.predict(Xte)

            clf = LogisticRegression(C=0.5, max_iter=1000)
            clf.fit(Xtr, sex[tr_i])
            sex_prob[te_i] = clf.predict_proba(Xte)[:, 1]

        site_auc = float(roc_auc_score(site_idx, site_probs, multi_class="ovr", average="macro"))
        age_r2 = float(r2_score(age, age_pred))
        sex_auc = float(roc_auc_score(sex, sex_prob))

        # Covariance Frobenius distance across sites (standardized)
        Xz = StandardScaler().fit_transform(X)
        covs = [np.cov(Xz[site_idx == si], rowvar=False) for si in range(len(uniq_sites))]
        mean_cov = np.mean(covs, axis=0)
        cov_frob = float(np.mean([np.linalg.norm(c - mean_cov, "fro") for c in covs]))

        results[m] = {
            "oos_rf_site_auc": round(site_auc, 4),
            "oos_age_r2": round(age_r2, 4),
            "oos_sex_auc": round(sex_auc, 4),
            "oos_cov_frob": round(cov_frob, 3),
        }
    return results


def _analyze_all(
    ixi_df: pd.DataFrame,
    ixi_ss: pd.DataFrame,
    oasis_df: pd.DataFrame,
    oasis_ss: pd.DataFrame,
    mrart_df: pd.DataFrame,
    mrart_ss: pd.DataFrame,
    twins_df: pd.DataFrame,
    twins_ss: pd.DataFrame,
    les_df: pd.DataFrame,
    les_ss: pd.DataFrame,
    timings: dict[str, float],
) -> dict[str, Any]:
    """Run Parts A-D and generate 4-panel publication figure."""
    # ---------------- PART A: IXI ----------------
    ixi_m = ixi_df.merge(ixi_ss, left_on="ss_id", right_on="subject", how="inner", suffixes=("", "_ss"))
    if IXI_GHIBLI.exists():
        ig = pd.read_csv(IXI_GHIBLI, sep="\t")
        vol_cols_g = [c for c in ig.columns if c.startswith("vol_") or c.startswith("iqm_")]
        ixi_m = ixi_m.merge(ig[["scan_id"] + vol_cols_g], on="scan_id", how="left")
    ixi_m.to_csv(OUT_DIR / "ixi_synthseg_merged.tsv", sep="\t", index=False)

    ixi_vol_corr: dict[str, Any] = {}
    pairs_a = [
        ("icv_ml", "vol_icv_ml", "ss_etiv_ml"),
        ("gm_cortex_frac", "vol_gm_frac", "ss_cortex_frac"),
        ("wm_frac", "vol_wm_frac", "ss_wm_frac"),
        ("ventricle_frac", "vol_ventricle_frac", "ss_vent_frac"),
        ("mtl_vs_hipp_frac", "vol_mtl_gm_frac", "ss_hipp_frac"),
        ("bpf", "vol_bpf", "ss_bpf"),
    ]
    for name, gc, sc in pairs_a:
        if gc in ixi_m.columns and sc in ixi_m.columns:
            ixi_vol_corr[name] = _safe_spearman(
                pd.to_numeric(ixi_m[gc], errors="coerce").to_numpy(),
                pd.to_numeric(ixi_m[sc], errors="coerce").to_numpy(),
            )
    # Age correlation of SynthSeg vs ghibli key morphometrics
    ixi_age_corr = {
        "ss_cortex_frac_vs_age": _safe_spearman(ixi_m["ss_cortex_frac"].to_numpy(), ixi_m["age"].to_numpy()),
        "ss_hipp_frac_vs_age": _safe_spearman(ixi_m["ss_hipp_frac"].to_numpy(), ixi_m["age"].to_numpy()),
        "ss_vent_frac_vs_age": _safe_spearman(ixi_m["ss_vent_frac"].to_numpy(), ixi_m["age"].to_numpy()),
        "ss_bpf_vs_age": _safe_spearman(ixi_m["ss_bpf"].to_numpy(), ixi_m["age"].to_numpy()),
        "ghibli_bpf_vs_age": _safe_spearman(ixi_m["vol_bpf"].to_numpy(), ixi_m["age"].to_numpy())
        if "vol_bpf" in ixi_m.columns
        else None,
    }
    # Harmonization on SynthSeg 99 anatomical ROI volumes (normalize by eTIV first, or include raw ROIs)
    ss_roi_cols = [
        c
        for c in ixi_ss.columns
        if c not in {"subject"}
        and not c.startswith("ss_")
        and c not in {"general white matter", "general grey matter", "general csf", "cerebellum", "brainstem", "thalamus", "putamen+pallidum", "hippocampus+amygdala"}
    ]
    ixi_harm = _eval_ixi_harmonization(ixi_m, ss_roi_cols)

    # ---------------- PART B: OASIS-2 ----------------
    oas_m = oasis_df.merge(oasis_ss, left_on="ss_id", right_on="subject", how="inner", suffixes=("", "_ss"))
    if OASIS_GHIBLI.exists():
        og = pd.read_csv(OASIS_GHIBLI, sep="\t")
        g_cols = [c for c in og.columns if c.startswith("vol_")]
        oas_m = oas_m.merge(og[["scan_id"] + g_cols], on="scan_id", how="left")
    oas_m.to_csv(OUT_DIR / "oasis2_synthseg_merged.tsv", sep="\t", index=False)

    # Cross-sectional correlation with clinical OASIS-2 eTIV & nWBV
    oas_xsec = {
        "ss_etiv_vs_oasis_etiv": _safe_spearman(oas_m["ss_etiv_ml"].to_numpy(), oas_m["etiv_oasis"].to_numpy()),
        "ss_bpf_vs_oasis_nwbv": _safe_spearman(oas_m["ss_bpf"].to_numpy(), oas_m["nwbv_oasis"].to_numpy()),
        "ss_hipp_frac_vs_oasis_nwbv": _safe_spearman(oas_m["ss_hipp_frac"].to_numpy(), oas_m["nwbv_oasis"].to_numpy()),
        "ss_vent_frac_vs_oasis_nwbv": _safe_spearman(oas_m["ss_vent_frac"].to_numpy(), oas_m["nwbv_oasis"].to_numpy()),
    }

    # Per-subject annualized longitudinal slopes (OLS slope over mr_delay_days / 365.25)
    slope_rows: list[dict[str, Any]] = []
    slope_metrics = ["ss_hipp_frac", "ss_cortex_frac", "ss_vent_frac", "ss_bpf", "nwbv_oasis"]
    if "vol_bpf" in oas_m.columns:
        slope_metrics += ["vol_bpf", "vol_ventricle_frac", "vol_mtl_gm_frac"]
    for sub, gdf in oas_m.groupby("subject"):
        if len(gdf) < 2:
            continue
        t_yr = gdf["mr_delay_days"].to_numpy(dtype=float) / 365.25
        if np.ptp(t_yr) < 0.25:
            continue
        srow: dict[str, Any] = {"subject": sub, "group": str(gdf["group"].iloc[0]), "n_visits": int(len(gdf)), "span_yr": round(float(np.ptp(t_yr)), 2)}
        for col in slope_metrics:
            y = pd.to_numeric(gdf[col], errors="coerce").to_numpy()
            if np.isfinite(y).all():
                srow[f"slope_{col}"] = float(np.polyfit(t_yr, y, 1)[0])
        slope_rows.append(srow)
    slopes_df = pd.DataFrame(slope_rows)
    slopes_df.to_csv(OUT_DIR / "oasis2_longitudinal_slopes.tsv", sep="\t", index=False)

    oas_slopes_summary: dict[str, Any] = {}
    is_ad = (slopes_df["group"] == "Demented").astype(int).to_numpy()
    for col in slope_metrics:
        scol = f"slope_{col}"
        if scol not in slopes_df.columns:
            continue
        cn_vals = slopes_df[slopes_df["group"] == "Nondemented"][scol].dropna().to_numpy()
        ad_vals = slopes_df[slopes_df["group"] == "Demented"][scol].dropna().to_numpy()
        d_val = _cohens_d(ad_vals, cn_vals)
        raw_auc = float(roc_auc_score(is_ad, slopes_df[scol].to_numpy()))
        _, p_mw = stats.mannwhitneyu(ad_vals, cn_vals)
        oas_slopes_summary[col] = {
            "cn_mean_per_yr": round(float(np.mean(cn_vals)), 6),
            "ad_mean_per_yr": round(float(np.mean(ad_vals)), 6),
            "cohens_d_ad_vs_cn": round(d_val, 4),
            "ad_vs_cn_auc": round(max(raw_auc, 1.0 - raw_auc), 4),
            "p_mannwhitney": float(p_mw),
        }
    oas_slope_corr = {
        "ss_bpf_vs_oasis_nwbv_slope": _safe_spearman(
            slopes_df["slope_ss_bpf"].to_numpy(), slopes_df["slope_nwbv_oasis"].to_numpy()
        ),
        "ss_hipp_vs_oasis_nwbv_slope": _safe_spearman(
            slopes_df["slope_ss_hipp_frac"].to_numpy(), slopes_df["slope_nwbv_oasis"].to_numpy()
        ),
        "ss_vent_vs_ghibli_vent_slope": _safe_spearman(
            slopes_df["slope_ss_vent_frac"].to_numpy(), slopes_df["slope_vol_ventricle_frac"].to_numpy()
        )
        if "slope_vol_ventricle_frac" in slopes_df.columns
        else None,
        "ss_bpf_vs_ghibli_bpf_slope": _safe_spearman(
            slopes_df["slope_ss_bpf"].to_numpy(), slopes_df["slope_vol_bpf"].to_numpy()
        )
        if "slope_vol_bpf" in slopes_df.columns
        else None,
    }

    # ---------------- PART C: MR-ART Real Motion + ghibli Motion3D Twins ----------------
    mr_m = mrart_df.merge(mrart_ss, left_on="ss_id", right_on="subject", how="inner", suffixes=("", "_ss"))
    if MRART_GHIBLI_NEW.exists():
        mn = pd.read_csv(MRART_GHIBLI_NEW, sep="\t")
        g_keep = [c for c in mn.columns if c.startswith("iqm_")]
        mr_m = mr_m.merge(mn[["bids_name"] + g_keep], on="bids_name", how="left")
    if MRART_GHIBLI_OLD.exists():
        mo = pd.read_csv(MRART_GHIBLI_OLD, sep="\t")
        extra = [c for c in ["ghibli_cjv", "ghibli_cnr", "ghibli_efc", "mriqc_cjv"] if c in mo.columns]
        mr_m = mr_m.merge(mo[["bids_name"] + extra], on="bids_name", how="left")
    mr_m.to_csv(OUT_DIR / "mrart_synthseg_merged.tsv", sep="\t", index=False)

    # QC comparison vs human MR-ART ratings (Score 1/2/3)
    mr_qc_comp: dict[str, Any] = {}
    y_sc = mr_m["mrart_score"].to_numpy(dtype=float)
    y_any = (y_sc >= 2).astype(int)
    m_13 = (y_sc == 1) | (y_sc == 3)
    y_13 = (y_sc[m_13] == 3).astype(int)
    candidates = [
        ("synthseg_qc_mean", "ss_qc_mean"),
        ("synthseg_qc_gm", "general grey matter"),
        ("synthseg_qc_wm", "general white matter"),
        ("synthseg_qc_hipp_amyg", "hippocampus+amygdala"),
        ("ghibli_cjv", "ghibli_cjv"),
        ("ghibli_cat_ncr", "iqm_cat_ncr"),
        ("ghibli_rpve_wm", "iqm_rpve_wm"),
        ("ghibli_laplacian_var", "iqm_laplacian_var"),
        ("ghibli_gibbs_ringing", "iqm_gibbs_ringing_index"),
    ]
    for lbl, col in candidates:
        if col not in mr_m.columns:
            continue
        vals = pd.to_numeric(mr_m[col], errors="coerce").to_numpy()
        if not np.isfinite(vals).all():
            continue
        r, p = stats.spearmanr(vals, y_sc)
        a_any = float(roc_auc_score(y_any, vals))
        a_13 = float(roc_auc_score(y_13, vals[m_13]))
        mr_qc_comp[lbl] = {
            "spearman_rho_vs_score": round(float(r), 4),
            "p": float(p),
            "auc_score1_vs_23": round(max(a_any, 1.0 - a_any), 4),
            "auc_score1_vs_3": round(max(a_13, 1.0 - a_13), 4),
        }

    # Paired motion-induced pseudo-atrophy: Real MR-ART (Score 1->2, 1->3) vs ghibli Motion3D twins (0->0.46, 0->0.75)
    tw_m = twins_df.merge(twins_ss, left_on="ss_id", right_on="subject", how="inner", suffixes=("", "_ss"))
    tw_m.to_csv(OUT_DIR / "mrart_twins_synthseg_merged.tsv", sep="\t", index=False)

    def _paired_pct_deltas(base_df: pd.DataFrame, pert_df: pd.DataFrame, key_col: str) -> dict[str, Any]:
        joined = base_df.merge(pert_df, on=key_col, suffixes=("_base", "_pert"))
        out: dict[str, Any] = {"n_pairs": int(len(joined))}
        for mk, col in [
            ("cortex_pct", "ss_cortex_ml"),
            ("wm_pct", "ss_wm_ml"),
            ("hipp_pct", "ss_hipp_ml"),
            ("vent_pct", "ss_vent_ml"),
            ("qc_mean_delta", "ss_qc_mean"),
            ("qc_gm_delta", "general grey matter"),
        ]:
            b = joined[f"{col}_base"].to_numpy(dtype=float)
            p = joined[f"{col}_pert"].to_numpy(dtype=float)
            diff = (p - b) if "delta" in mk else 100.0 * (p - b) / (b + 1e-9)
            out[mk] = {
                "mean": round(float(np.mean(diff)), 3),
                "sd": round(float(np.std(diff, ddof=1)), 3) if len(diff) > 1 else 0.0,
                "median": round(float(np.median(diff)), 3),
            }
        return out

    base_all = mr_m[mr_m["mrart_score"] == 1]
    pseudo_atrophy = {
        "real_mrart_score1_to_2_n15": _paired_pct_deltas(base_all, mr_m[mr_m["mrart_score"] == 2], "subject"),
        "real_mrart_score1_to_3_n15": _paired_pct_deltas(base_all, mr_m[mr_m["mrart_score"] == 3], "subject"),
        "ghibli_motion3d_s046_n6": _paired_pct_deltas(base_all, tw_m[tw_m["severity"] == 0.46], "subject"),
        "ghibli_motion3d_s075_n6": _paired_pct_deltas(base_all, tw_m[tw_m["severity"] == 0.75], "subject"),
    }

    # ---------------- PART D: Stage 3A Real Lesions ----------------
    les_m = les_df.merge(les_ss, left_on="ss_id", right_on="subject", how="inner", suffixes=("", "_ss"))
    if LESION_MASKED.exists():
        lm = pd.read_csv(LESION_MASKED, sep="\t")
        if "subject" in lm.columns and "cohort" in lm.columns:
            keep_m = [c for c in lm.columns if c.startswith("masked_")]
            if keep_m:
                les_m = les_m.merge(lm[["cohort", "subject"] + keep_m].drop_duplicates(["cohort", "subject"]), on=["cohort", "subject"], how="left")
    les_m.to_csv(OUT_DIR / "lesions_synthseg_merged.tsv", sep="\t", index=False)

    les_audit: dict[str, Any] = {
        "pooled_n": int(len(les_m)),
        "pooled_corr_vs_lesion_vol_cm3": {
            "ss_qc_mean": _safe_spearman(les_m["ss_qc_mean"].to_numpy(), les_m["lesion_vol_cm3"].to_numpy()),
            "ss_qc_min": _safe_spearman(les_m["ss_qc_min"].to_numpy(), les_m["lesion_vol_cm3"].to_numpy()),
            "ss_qc_gm": _safe_spearman(les_m["general grey matter"].to_numpy(), les_m["lesion_vol_cm3"].to_numpy()),
            "ss_qc_wm": _safe_spearman(les_m["general white matter"].to_numpy(), les_m["lesion_vol_cm3"].to_numpy()),
            "ghibli_cjv": _safe_spearman(les_m["iqm_cjv"].to_numpy(), les_m["lesion_vol_cm3"].to_numpy()),
            "ghibli_cnr": _safe_spearman(les_m["iqm_cnr"].to_numpy(), les_m["lesion_vol_cm3"].to_numpy()),
        },
        "by_cohort": {},
    }
    for coh, cdf in les_m.groupby("cohort"):
        les_audit["by_cohort"][str(coh)] = {
            "n": int(len(cdf)),
            "median_lesion_cm3": round(float(cdf["lesion_vol_cm3"].median()), 2),
            "ss_qc_mean_median": round(float(cdf["ss_qc_mean"].median()), 4),
            "ss_qc_min_median": round(float(cdf["ss_qc_min"].median()), 4),
            "rho_ss_qc_mean_vs_lesion_vol": _safe_spearman(
                cdf["ss_qc_mean"].to_numpy(), cdf["lesion_vol_cm3"].to_numpy()
            )["rho"],
            "frac_ss_qc_min_below_065": round(float((cdf["ss_qc_min"] < 0.65).mean()), 3),
        }

    # ---------------- 4-PANEL PUBLICATION FIGURE ----------------
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.2), dpi=180)

    # Panel A: IXI SynthSeg 99-ROI OOS Harmonization (RF Site AUC vs Age R2)
    ax = axes[0, 0]
    m_order = ["Raw", "ComBat", "CovBat", "W-BLR", "BW-OT", "Quantile+BW-OT"]
    s_aucs = [ixi_harm[m]["oos_rf_site_auc"] for m in m_order]
    a_r2s = [ixi_harm[m]["oos_age_r2"] for m in m_order]
    x = np.arange(len(m_order))
    w = 0.36
    ax.bar(x - w / 2, s_aucs, width=w, label="OOS RF Site AUC (↓ better)", color="#e45756")
    ax.bar(x + w / 2, a_r2s, width=w, label="OOS Age R² (↑ better)", color="#4c78a8")
    ax.axhline(0.5, color="gray", ls="--", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(m_order, rotation=22, ha="right", fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("A. IXI SynthSeg 2.0 (99 ROIs) Strict OOS Harmonization", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: OASIS-2 Longitudinal Annualized Atrophy (CN vs AD)
    ax = axes[0, 1]
    sl_cols = [("Hipp/ICV", "slope_ss_hipp_frac", 1e4), ("Cortex/ICV", "slope_ss_cortex_frac", 1e3), ("Vent/ICV", "slope_ss_vent_frac", 1e3), ("BPF", "slope_ss_bpf", 1e3)]
    cn_means, ad_means, lbls = [], [], []
    for lbl, col, scale in sl_cols:
        if col in slopes_df.columns:
            lbls.append(f"{lbl}\n(×{int(1/scale) if scale < 1 else int(scale)})")
            cn_means.append(float(slopes_df[slopes_df["group"] == "Nondemented"][col].mean()) * scale)
            ad_means.append(float(slopes_df[slopes_df["group"] == "Demented"][col].mean()) * scale)
    xb = np.arange(len(lbls))
    ax.bar(xb - 0.18, cn_means, width=0.35, label="Nondemented (n=15)", color="#54a24b")
    ax.bar(xb + 0.18, ad_means, width=0.35, label="Demented / AD (n=15)", color="#f58518")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xb)
    ax.set_xticklabels([x[0] for x in sl_cols[: len(lbls)]], fontsize=8.8)
    ax.set_ylabel("Scaled Annualized Slope (/yr)")
    ax.set_title("B. OASIS-2 SynthSeg Longitudinal Atrophy (CN vs. AD)", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: MR-ART Real Motion vs ghibli Motion3D Pseudo-Atrophy (%Delta)
    ax = axes[1, 0]
    cats = ["real_mrart_score1_to_2_n15", "ghibli_motion3d_s046_n6", "real_mrart_score1_to_3_n15", "ghibli_motion3d_s075_n6"]
    cat_lbls = ["Real Score 2\n(n=15)", "ghibli s=0.46\n(n=6)", "Real Score 3\n(n=15)", "ghibli s=0.75\n(n=6)"]
    xc = np.arange(len(cats))
    c_ctx = [pseudo_atrophy[k]["cortex_pct"]["mean"] for k in cats]
    c_hip = [pseudo_atrophy[k]["hipp_pct"]["mean"] for k in cats]
    c_vnt = [pseudo_atrophy[k]["vent_pct"]["mean"] for k in cats]
    ax.bar(xc - 0.25, c_ctx, width=0.24, label="%Δ Cortex", color="#4c78a8")
    ax.bar(xc, c_hip, width=0.24, label="%Δ Hippocampus", color="#f58518")
    ax.bar(xc + 0.25, c_vnt, width=0.24, label="%Δ Ventricles", color="#e45756")
    ax.axhline(0.0, color="black", lw=0.8)
    ax.set_xticks(xc)
    ax.set_xticklabels(cat_lbls, fontsize=8.5)
    ax.set_ylabel("Mean Paired Volume Shift (%)")
    ax.set_title("C. Motion Pseudo-Atrophy: Real MR-ART vs. ghibli Motion3D", fontsize=10, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Stage 3A Lesions — SynthSeg QC vs Lesion Volume
    ax = axes[1, 1]
    coh_colors = {"wmh_2017": "#4c78a8", "ds001226_btc_preop": "#f58518", "ds004884_arc_stroke": "#e45756", "episurg": "#54a24b"}
    for coh, cdf in les_m.groupby("cohort"):
        ax.scatter(
            np.log10(cdf["lesion_vol_cm3"].to_numpy() + 0.1),
            cdf["ss_qc_min"].to_numpy(),
            label=str(coh),
            color=coh_colors.get(str(coh), "gray"),
            s=48,
            alpha=0.85,
            edgecolors="black",
            linewidths=0.4,
        )
    ax.axhline(0.65, color="red", ls="--", lw=1.0, label="SynthSeg QC 0.65 fail cutoff")
    ax.set_xlabel("log10(Lesion Volume cm³ + 0.1)")
    ax.set_ylabel("SynthSeg 2.0 Min Regional QC Score")
    rho_l = les_audit["pooled_corr_vs_lesion_vol_cm3"]["ss_qc_min"]["rho"]
    ax.set_title(f"D. Pathology-QC Confounding in SynthSeg (ρ = {rho_l})", fontsize=10, fontweight="bold")
    ax.legend(fontsize=7.5, loc="lower left")
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig1_synthseg_audit.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "benchmark": "priority2a_synthseg_audit",
        "container": str(FS_SIF),
        "n_total_scans": int(len(ixi_m) + len(oas_m) + len(mr_m) + len(tw_m) + len(les_m)),
        "batch_timings_s": {k: round(v, 1) for k, v in timings.items()},
        "part_a_ixi": {
            "n_scans": int(len(ixi_m)),
            "ghibli_vs_synthseg_volumetrics": ixi_vol_corr,
            "lifespan_age_correlations": ixi_age_corr,
            "oos_harmonization_99_rois": ixi_harm,
        },
        "part_b_oasis2": {
            "n_scans": int(len(oas_m)),
            "n_longitudinal_subjects": int(len(slopes_df)),
            "cross_sectional_vs_clinical": oas_xsec,
            "longitudinal_slopes_ad_vs_cn": oas_slopes_summary,
            "longitudinal_slope_correlations": oas_slope_corr,
        },
        "part_c_mrart_and_twins": {
            "n_real_mrart": int(len(mr_m)),
            "n_ghibli_twins": int(len(tw_m)),
            "qc_vs_human_ratings": mr_qc_comp,
            "motion_pseudo_atrophy_parity": pseudo_atrophy,
        },
        "part_d_stage3a_lesions": les_audit,
        "figure": str(fig_path),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {REF_JSON} and {fig_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2A-2: Official SynthSeg 2.0 downstream audit.")
    parser.add_argument("--threads", type=int, default=6)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    ixi_df, oasis_df, mrart_df, twins_df, les_df = _build_cohorts()
    print(
        f"Prepared SynthSeg 2.0 cohorts: IXI={len(ixi_df)}, OASIS-2={len(oasis_df)}, "
        f"MR-ART={len(mrart_df)}, Motion3D twins={len(twins_df)}, Lesions={len(les_df)} "
        f"(total={len(ixi_df)+len(oasis_df)+len(mrart_df)+len(twins_df)+len(les_df)} scans)",
        flush=True,
    )

    timings: dict[str, float] = {}
    ixi_ss, timings["ixi"] = _run_synthseg_batch("ixi", ixi_df.to_dict("records"), threads=args.threads)
    oasis_ss, timings["oasis2"] = _run_synthseg_batch("oasis2", oasis_df.to_dict("records"), threads=args.threads)
    mrart_ss, timings["mrart"] = _run_synthseg_batch("mrart", mrart_df.to_dict("records"), threads=args.threads)
    twins_ss, timings["mrart_twins"] = _run_synthseg_batch("mrart_twins", twins_df.to_dict("records"), threads=args.threads)
    les_ss, timings["lesions"] = _run_synthseg_batch("lesions", les_df.to_dict("records"), threads=args.threads)

    summary = _analyze_all(
        ixi_df, ixi_ss, oasis_df, oasis_ss, mrart_df, mrart_ss, twins_df, twins_ss, les_df, les_ss, timings
    )
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)
    print(
        json.dumps(
            {
                "n_total_scans": summary["n_total_scans"],
                "ixi_harm": summary["part_a_ixi"]["oos_harmonization_99_rois"],
                "mrart_qc": summary["part_c_mrart_and_twins"]["qc_vs_human_ratings"],
                "lesion_qc_rho": summary["part_d_stage3a_lesions"]["pooled_corr_vs_lesion_vol_cm3"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
