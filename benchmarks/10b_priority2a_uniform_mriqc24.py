"""Priority 2 / Track 2A-1: Uniform Official MRIQC 24.0.2 Cross-Cohort Audit.

Eliminates cross-cohort MRIQC version confounds (Esteban 2017 MRIQC 0.9.x on ABIDE-I,
legacy MRIQC on SRPBS/MR-ART, and zero MRIQC coverage on IXI, OASIS-2, and SPINS) by
running the EXACT same containerized official MRIQC 24.0.2 (`mriqc_24.0.2.sif`) strictly
sequentially across a stratified 68-scan multi-cohort panel:

  - ABIDE-I (n = 34 T1w): 1 human-pass + 1 human-fail from each of all 17 sites
      -> Directly quantifies MRIQC 0.9.x (2017) -> MRIQC 24.0.2 metric drift (`efc`,
         `qi_1`, `cjv`, `cnr`, `fwhm_avg`, `inu_range`, `snrd_total`, `wm2max`, `rpve_*`)
         and verifies ghibli <-> MRIQC 24.0.2 alignment & human-fail AUC parity.
  - IXI (n = 12 T1w): 4 scans per vendor (Guys Philips 1.5T, HH Philips 3T, IOP GE 1.5T)
      across lifespan ages.
  - OASIS-2 (n = 10 T1w): 5 Nondemented + 5 Demented clinical scans (converted to .nii.gz).
  - SPINS (n = 6 T1w + n = 6 BOLD): 1 traveling-subject scan per scanner across all 6
      scanners / 3 vendor-upgrade platforms (CMH, CMP, MRC, MRP, ZHH, ZHP).

All Apptainer runs execute strictly sequentially with bounded resources
(`--nprocs 6 --omp-nthreads 2 --mem-gb 16`), caching outputs under
`/media/data/qc-studio/data/external_derivatives/mriqc24/`.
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
from sklearn.metrics import roc_auc_score

from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.functional import extract_functional_iqms
from ghibli.iqm.structural import extract_structural_iqms

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MRIQC_SIF = Path("/media/data/qc-studio/data/nipoppy/containers/mriqc_24.0.2.sif")
DERIV_ROOT = Path("/media/data/qc-studio/data/external_derivatives/mriqc24")
BIDS_DIR = DERIV_ROOT / "bids"
OUT_MRIQC = DERIV_ROOT / "out"
WORK_MRIQC = DERIV_ROOT / "work"

ABIDE_MANIFEST = Path("/media/data/qc-studio/data/external_cohorts/abide1/abide1_manifest.tsv")
ABIDE_MRIQC09 = Path("/media/data/qc-studio/data/external_cohorts/abide1/abide_mriqc_ratings.tsv")
IXI_MANIFEST = Path("/media/data/qc-studio/data/external_cohorts/ixi/ixi_manifest.tsv")
OASIS_MANIFEST = Path("/media/data/qc-studio/data/external_cohorts/oasis2/oasis2_manifest.tsv")
SPINS_ROOT = Path("/media/data/qc-studio/data/spins")

OUT_DIR = Path("benchmark_output/10b_priority2a_uniform_mriqc24")
REF_JSON = Path("benchmarks/references/priority2a_uniform_mriqc24.json")

# (ghibli_key, mriqc24_key, mriqc09_key)
T1W_METRIC_MAP: list[tuple[str, str, str]] = [
    ("cjv", "cjv", "cjv"),
    ("cnr", "cnr", "cnr"),
    ("efc", "efc", "efc"),
    ("fber", "fber", "fber"),
    ("fwhm_avg", "fwhm_avg", "fwhm_avg"),
    ("fwhm_x", "fwhm_x", "fwhm_x"),
    ("fwhm_y", "fwhm_y", "fwhm_y"),
    ("fwhm_z", "fwhm_z", "fwhm_z"),
    ("inu_med", "inu_med", "inu_med"),
    ("inu_range", "inu_range", "inu_range"),
    ("qi1", "qi_1", "qi_1"),
    ("qi2", "qi_2", "qi_2"),
    ("snr_csf", "snr_csf", "snr_csf"),
    ("snr_gm", "snr_gm", "snr_gm"),
    ("snr_wm", "snr_wm", "snr_wm"),
    ("snr_total", "snr_total", "snr_total"),
    ("snrd_total", "snrd_total", "snrd_total"),
    ("wm2max", "wm2max", "wm2max"),
    ("rpve_wm", "rpve_wm", "rpve_wm"),
    ("rpve_gm", "rpve_gm", "rpve_gm"),
    ("rpve_csf", "rpve_csf", "rpve_csf"),
]

# (ghibli_key, mriqc24_bold_key)
BOLD_METRIC_MAP: list[tuple[str, str]] = [
    ("snr", "snr"),
    ("efc", "efc"),
    ("fber", "fber"),
    ("fwhm_avg", "fwhm_avg"),
    ("gsr_x", "gsr_x"),
    ("gsr_y", "gsr_y"),
    ("tsnr", "tsnr"),
    ("dvars_nstd", "dvars_nstd"),
    ("dvars_std", "dvars_std"),
    ("dvars_vstd", "dvars_vstd"),
    ("fd_mean", "fd_mean"),
    ("fd_num", "fd_num"),
    ("fd_perc", "fd_perc"),
    ("gcor", "gcor"),
    ("aqi", "aqi"),
    ("aor", "aor"),
    ("dummy_trs", "dummy_trs"),
]

SPINS_SCANNERS = [
    ("sub-03", "ses-Y1CMH", "CMH"),
    ("sub-03", "ses-Y4CMP", "CMP"),
    ("sub-03", "ses-Y1MRC", "MRC"),
    ("sub-03", "ses-Y3MRP", "MRP"),
    ("sub-03", "ses-Y1ZHH", "ZHH"),
    ("sub-03", "ses-Y3ZHP", "ZHP"),
]


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 4 or np.std(x[mask]) < 1e-12 or np.std(y[mask]) < 1e-12:
        return {"rho": None, "p": None, "n": n}
    r, p = stats.spearmanr(x[mask], y[mask])
    return {"rho": round(float(r), 4), "p": float(p), "n": n}


def _select_panel() -> pd.DataFrame:
    """Build deterministic stratified 68-scan panel across ABIDE-I, IXI, OASIS-2, SPINS."""
    rows: list[dict[str, Any]] = []
    idx = 0

    # 1. ABIDE-I: 1 pass + 1 fail per 17 sites (= 34 T1w)
    abide = pd.read_csv(ABIDE_MANIFEST, sep="\t")
    abide = abide[abide["nifti_path"].apply(lambda p: Path(str(p)).exists())].copy()
    for site in sorted(abide["site"].unique()):
        sdf = abide[abide["site"] == site].sort_values("subject_id")
        pass_df = sdf[sdf["human_fail"] == 0]
        fail_df = sdf[sdf["human_fail"] == 1]
        picked: list[pd.Series] = []
        if len(pass_df) > 0:
            picked.append(pass_df.iloc[len(pass_df) // 2])
        if len(fail_df) > 0:
            picked.append(fail_df.iloc[len(fail_df) // 2])
        elif len(pass_df) > 1:
            picked.append(pass_df.iloc[0])
        for r in picked:
            idx += 1
            rows.append(
                {
                    "sub_lbl": f"abide{idx:02d}",
                    "cohort": "ABIDE-I",
                    "modality": "T1w",
                    "orig_id": str(r["scan_id"]),
                    "subject_id": str(r["subject_id"]),
                    "site": str(r["site"]),
                    "label_group": "fail" if int(r["human_fail"]) == 1 else "pass",
                    "human_fail": int(r["human_fail"]),
                    "age": float(r["age"]) if pd.notna(r["age"]) else np.nan,
                    "src_path": str(r["nifti_path"]),
                    "src_json": "",
                }
            )

    # 2. IXI: 4 per vendor (= 12 T1w) spanning age quartiles
    ixi = pd.read_csv(IXI_MANIFEST, sep="\t")
    ixi = ixi[ixi["nifti_path"].apply(lambda p: Path(str(p)).exists())].copy()
    ixi_idx = 0
    for site in sorted(ixi["site"].unique()):
        sdf = ixi[ixi["site"] == site].dropna(subset=["age"]).sort_values("age").reset_index(drop=True)
        q_indices = np.linspace(0, len(sdf) - 1, 4, dtype=int)
        for qi in q_indices:
            r = sdf.iloc[int(qi)]
            ixi_idx += 1
            rows.append(
                {
                    "sub_lbl": f"ixi{ixi_idx:02d}",
                    "cohort": "IXI",
                    "modality": "T1w",
                    "orig_id": str(r["scan_id"]),
                    "subject_id": str(r["subject"]),
                    "site": str(r["site"]),
                    "label_group": str(r["vendor"]),
                    "human_fail": np.nan,
                    "age": float(r["age"]),
                    "src_path": str(r["nifti_path"]),
                    "src_json": "",
                }
            )

    # 3. OASIS-2: 5 Nondemented + 5 Demented (= 10 T1w), visit 1
    oasis = pd.read_csv(OASIS_MANIFEST, sep="\t")
    oasis = oasis[(oasis["visit"] == 1) & oasis["nifti_path"].apply(lambda p: Path(str(p)).exists())].copy()
    oas_idx = 0
    for grp in ["Nondemented", "Demented"]:
        gdf = oasis[oasis["group"] == grp].sort_values("age").reset_index(drop=True)
        q_indices = np.linspace(0, len(gdf) - 1, 5, dtype=int)
        for qi in q_indices:
            r = gdf.iloc[int(qi)]
            oas_idx += 1
            rows.append(
                {
                    "sub_lbl": f"oasis{oas_idx:02d}",
                    "cohort": "OASIS-2",
                    "modality": "T1w",
                    "orig_id": str(r["scan_id"]),
                    "subject_id": str(r["subject"]),
                    "site": "OASIS2_Siemens_1.5T",
                    "label_group": grp,
                    "human_fail": np.nan,
                    "age": float(r["age"]),
                    "src_path": str(r["nifti_path"]),
                    "src_json": "",
                }
            )

    # 4. SPINS: 6 T1w + 6 BOLD across all 6 scanners (traveling subject sub-03)
    for sp_idx, (sub, ses, site) in enumerate(SPINS_SCANNERS, start=1):
        t1_src = SPINS_ROOT / sub / ses / "anat" / f"{sub}_{ses}_run-1_T1w.nii.gz"
        bold_src = SPINS_ROOT / sub / ses / "func" / f"{sub}_{ses}_task-rest_run-1_bold.nii.gz"
        bold_json = SPINS_ROOT / sub / ses / "func" / f"{sub}_{ses}_task-rest_run-1_bold.json"
        if t1_src.exists():
            rows.append(
                {
                    "sub_lbl": f"spinst1{sp_idx:02d}",
                    "cohort": "SPINS",
                    "modality": "T1w",
                    "orig_id": f"{sub}_{ses}_run-1_T1w",
                    "subject_id": f"{sub}_{ses}",
                    "site": site,
                    "label_group": site,
                    "human_fail": np.nan,
                    "age": np.nan,
                    "src_path": str(t1_src),
                    "src_json": "",
                }
            )
        if bold_src.exists():
            rows.append(
                {
                    "sub_lbl": f"spinsbold{sp_idx:02d}",
                    "cohort": "SPINS",
                    "modality": "bold",
                    "orig_id": f"{sub}_{ses}_task-rest_run-1_bold",
                    "subject_id": f"{sub}_{ses}",
                    "site": site,
                    "label_group": site,
                    "human_fail": np.nan,
                    "age": np.nan,
                    "src_path": str(bold_src),
                    "src_json": str(bold_json) if bold_json.exists() else "",
                }
            )

    return pd.DataFrame(rows)


def _stage_bids(panel: pd.DataFrame) -> pd.DataFrame:
    """Stage selected scans into a clean BIDS directory for MRIQC 24.0.2."""
    BIDS_DIR.mkdir(parents=True, exist_ok=True)
    OUT_MRIQC.mkdir(parents=True, exist_ok=True)
    WORK_MRIQC.mkdir(parents=True, exist_ok=True)

    dd = BIDS_DIR / "dataset_description.json"
    if not dd.exists():
        dd.write_text(json.dumps({"Name": "GHIBLI_Uniform_MRIQC24_Audit", "BIDSVersion": "1.9.0"}, indent=2))

    bids_names: list[str] = []
    staged_paths: list[str] = []
    for _, r in panel.iterrows():
        sub_lbl = str(r["sub_lbl"])
        mod = str(r["modality"])
        src = Path(str(r["src_path"]))
        if mod == "T1w":
            sub_dir = BIDS_DIR / f"sub-{sub_lbl}" / "anat"
            sub_dir.mkdir(parents=True, exist_ok=True)
            bname = f"sub-{sub_lbl}_T1w"
            dst = sub_dir / f"{bname}.nii.gz"
            if not dst.exists():
                if src.suffix == ".hdr" or src.name.endswith(".nifti.hdr"):
                    # Convert Analyze/NIfTI-pair to clean .nii.gz for MRIQC
                    img = nib.load(str(src))
                    data = np.asarray(img.get_fdata(), dtype=np.float32)
                    if data.ndim == 4 and data.shape[-1] == 1:
                        data = data[..., 0]
                    nib.save(nib.Nifti1Image(data, img.affine), str(dst))
                else:
                    shutil.copy2(str(src), str(dst))
        else:
            sub_dir = BIDS_DIR / f"sub-{sub_lbl}" / "func"
            sub_dir.mkdir(parents=True, exist_ok=True)
            bname = f"sub-{sub_lbl}_task-rest_bold"
            dst = sub_dir / f"{bname}.nii.gz"
            dst_json = sub_dir / f"{bname}.json"
            if not dst.exists():
                shutil.copy2(str(src), str(dst))
            if not dst_json.exists():
                meta: dict[str, Any] = {}
                if r["src_json"] and Path(str(r["src_json"])).exists():
                    meta = json.loads(Path(str(r["src_json"])).read_text())
                meta.setdefault("TaskName", "rest")
                if "RepetitionTime" not in meta:
                    img_hdr = nib.load(str(dst)).header
                    zooms = img_hdr.get_zooms()
                    meta["RepetitionTime"] = float(zooms[3]) if len(zooms) > 3 and zooms[3] > 0 else 2.0
                dst_json.write_text(json.dumps(meta, indent=2))
        bids_names.append(bname)
        staged_paths.append(str(dst))

    panel = panel.copy()
    panel["bids_name"] = bids_names
    panel["staged_path"] = staged_paths
    return panel


def _extract_ghibli_panel(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract current comprehensive ghibli IQMs on the staged panel (with per-scan timing)."""
    t1_cache = OUT_DIR / "ghibli_t1w_iqms.tsv"
    bold_cache = OUT_DIR / "ghibli_bold_iqms.tsv"

    if t1_cache.exists() and bold_cache.exists():
        t1_df = pd.read_csv(t1_cache, sep="\t")
        bold_df = pd.read_csv(bold_cache, sep="\t")
        if len(t1_df) == int((panel["modality"] == "T1w").sum()) and len(bold_df) == int(
            (panel["modality"] == "bold").sum()
        ):
            print("Loaded cached ghibli panel IQMs.", flush=True)
            return t1_df, bold_df

    t1_rows: list[dict[str, Any]] = []
    bold_rows: list[dict[str, Any]] = []
    for _, r in panel.iterrows():
        t0 = time.perf_counter()
        img = nib.load(str(r["staged_path"]))
        if str(r["modality"]) == "T1w":
            data, _, zooms = canonicalize_to_ras(img)
            if data.ndim == 4:
                data = data[..., 0]
            iqms = extract_structural_iqms(data, zooms)
            elapsed = time.perf_counter() - t0
            row = dict(r)
            row["ghibli_elapsed_s"] = round(elapsed, 3)
            for k, v in iqms.items():
                row[f"ghibli_{k}"] = float(v)
            t1_rows.append(row)
        else:
            data, _, zooms = canonicalize_to_ras(img)
            iqms = extract_functional_iqms(data, zooms)
            elapsed = time.perf_counter() - t0
            row = dict(r)
            row["ghibli_elapsed_s"] = round(elapsed, 3)
            for k, v in iqms.items():
                row[f"ghibli_{k}"] = float(v)
            bold_rows.append(row)

    t1_df = pd.DataFrame(t1_rows)
    bold_df = pd.DataFrame(bold_rows)
    t1_df.to_csv(t1_cache, sep="\t", index=False)
    bold_df.to_csv(bold_cache, sep="\t", index=False)
    print(
        f"Extracted ghibli IQMs: {len(t1_df)} T1w (median {t1_df['ghibli_elapsed_s'].median():.2f}s), "
        f"{len(bold_df)} BOLD (median {bold_df['ghibli_elapsed_s'].median():.2f}s)",
        flush=True,
    )
    return t1_df, bold_df


def _run_mriqc24_sequential(
    panel: pd.DataFrame,
    nprocs: int = 6,
    omp_threads: int = 2,
    mem_gb: int = 16,
    limit: int | None = None,
) -> pd.DataFrame:
    """Run official MRIQC 24.0.2 strictly sequentially, caching every subject JSON & timing."""
    if not MRIQC_SIF.exists():
        raise FileNotFoundError(f"Missing {MRIQC_SIF}")

    timing_path = OUT_DIR / "mriqc24_timings.tsv"
    timings: dict[str, dict[str, Any]] = {}
    if timing_path.exists():
        tdf = pd.read_csv(timing_path, sep="\t")
        for _, tr in tdf.iterrows():
            timings[str(tr["bids_name"])] = dict(tr)

    tf_cache = Path.home() / ".cache" / "templateflow"
    tf_cache.mkdir(parents=True, exist_ok=True)
    binds = [
        "-B", f"{BIDS_DIR.resolve()}:/data:ro",
        "-B", f"{OUT_MRIQC.resolve()}:/out",
        "-B", f"{WORK_MRIQC.resolve()}:/work",
        "-B", f"{tf_cache.resolve()}:/templateflow",
    ]

    run_panel = panel.iloc[:limit] if limit is not None else panel
    total = len(run_panel)
    for i, (_, r) in enumerate(run_panel.iterrows(), start=1):
        sub_lbl = str(r["sub_lbl"])
        mod = str(r["modality"])
        bname = str(r["bids_name"])
        subdir = "anat" if mod == "T1w" else "func"
        json_out = OUT_MRIQC / f"sub-{sub_lbl}" / subdir / f"{bname}.json"

        if json_out.exists():
            if bname not in timings:
                timings[bname] = {
                    "bids_name": bname,
                    "sub_lbl": sub_lbl,
                    "cohort": r["cohort"],
                    "modality": mod,
                    "status": "cached_ok",
                    "returncode": 0,
                    "mriqc_elapsed_s": np.nan,
                }
            continue

        sub_work = WORK_MRIQC / f"sub-{sub_lbl}"
        sub_work.mkdir(parents=True, exist_ok=True)
        cmd = [
            "apptainer", "run", "--cleanenv",
            "--env", "TEMPLATEFLOW_HOME=/templateflow",
            *binds, str(MRIQC_SIF), "/data", "/out", "participant",
            "--participant-label", sub_lbl,
            "--no-sub",
            "--nprocs", str(nprocs),
            "--omp-nthreads", str(omp_threads),
            "--mem-gb", str(mem_gb),
            "-w", f"/work/sub-{sub_lbl}",
            "--modalities", mod,
            "--no-datalad-get",
        ]
        print(
            f"  [{i:02d}/{total:02d}] MRIQC 24.0.2 {bname} ({r['cohort']} / {r['site']} / {mod})...",
            flush=True,
        )
        t0 = time.perf_counter()
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=False)
        elapsed = time.perf_counter() - t0
        ok = res.returncode == 0 and json_out.exists()
        status = "ok" if ok else f"failed_rc_{res.returncode}"
        print(f"      -> {status} in {elapsed:.1f}s", flush=True)
        if not ok:
            log_file = OUT_DIR / f"err_{bname}.log"
            log_file.write_text(res.stdout[-8000:] if res.stdout else "")
        # Clean per-subject work dir to keep disk lean
        shutil.rmtree(sub_work, ignore_errors=True)

        timings[bname] = {
            "bids_name": bname,
            "sub_lbl": sub_lbl,
            "cohort": r["cohort"],
            "modality": mod,
            "status": status,
            "returncode": int(res.returncode),
            "mriqc_elapsed_s": round(elapsed, 2),
        }
        pd.DataFrame(list(timings.values())).to_csv(timing_path, sep="\t", index=False)

    # Parse all completed MRIQC 24.0.2 JSON sidecars directly (robust even if group step skipped)
    parsed_rows: list[dict[str, Any]] = []
    for _, r in run_panel.iterrows():
        sub_lbl = str(r["sub_lbl"])
        mod = str(r["modality"])
        bname = str(r["bids_name"])
        subdir = "anat" if mod == "T1w" else "func"
        json_out = OUT_MRIQC / f"sub-{sub_lbl}" / subdir / f"{bname}.json"
        tinfo = timings.get(bname, {})
        row: dict[str, Any] = {
            "bids_name": bname,
            "sub_lbl": sub_lbl,
            "cohort": r["cohort"],
            "modality": mod,
            "mriqc_ok": bool(json_out.exists()),
            "mriqc_status": tinfo.get("status", "missing"),
            "mriqc_elapsed_s": tinfo.get("mriqc_elapsed_s", np.nan),
        }
        if json_out.exists():
            jdata = json.loads(json_out.read_text())
            for k, v in jdata.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    row[f"mriqc24_{k}"] = float(v)
        parsed_rows.append(row)

    mriqc_df = pd.DataFrame(parsed_rows)
    mriqc_df.to_csv(OUT_DIR / "mriqc24_parsed.tsv", sep="\t", index=False)
    return mriqc_df


def _analyze_and_plot(
    t1_ghibli: pd.DataFrame,
    bold_ghibli: pd.DataFrame,
    mriqc_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute cross-cohort correlations, ABIDE 0.9->24.0.2 drift, human-fail AUC, and figure."""
    m_t1 = t1_ghibli.merge(
        mriqc_df[mriqc_df["modality"] == "T1w"],
        on=["bids_name", "sub_lbl", "cohort", "modality"],
        how="left",
    )
    m_bold = bold_ghibli.merge(
        mriqc_df[mriqc_df["modality"] == "bold"],
        on=["bids_name", "sub_lbl", "cohort", "modality"],
        how="left",
    )
    m_t1.to_csv(OUT_DIR / "merged_t1w.tsv", sep="\t", index=False)
    m_bold.to_csv(OUT_DIR / "merged_bold.tsv", sep="\t", index=False)

    # Completion & runtime summary
    t1_ok = m_t1[m_t1["mriqc_ok"] == True]  # noqa: E712
    bold_ok = m_bold[m_bold["mriqc_ok"] == True]  # noqa: E712
    t1_times = pd.to_numeric(t1_ok["mriqc_elapsed_s"], errors="coerce").dropna()
    bold_times = pd.to_numeric(bold_ok["mriqc_elapsed_s"], errors="coerce").dropna()
    g_t1_times = pd.to_numeric(m_t1["ghibli_elapsed_s"], errors="coerce").dropna()
    g_bold_times = pd.to_numeric(m_bold["ghibli_elapsed_s"], errors="coerce").dropna()

    runtime_audit = {
        "T1w": {
            "n_attempted": int(len(m_t1)),
            "n_completed": int(len(t1_ok)),
            "completion_rate": round(float(len(t1_ok) / max(len(m_t1), 1)), 4),
            "ghibli_median_s": round(float(g_t1_times.median()), 3) if len(g_t1_times) else None,
            "mriqc24_median_s": round(float(t1_times.median()), 2) if len(t1_times) else None,
            "speedup_x": round(float(t1_times.median() / g_t1_times.median()), 1)
            if len(t1_times) and len(g_t1_times) and g_t1_times.median() > 0
            else None,
            "failed_scans": m_t1[m_t1["mriqc_ok"] != True]["bids_name"].tolist(),  # noqa: E712
        },
        "bold": {
            "n_attempted": int(len(m_bold)),
            "n_completed": int(len(bold_ok)),
            "completion_rate": round(float(len(bold_ok) / max(len(m_bold), 1)), 4),
            "ghibli_median_s": round(float(g_bold_times.median()), 3) if len(g_bold_times) else None,
            "mriqc24_median_s": round(float(bold_times.median()), 2) if len(bold_times) else None,
            "speedup_x": round(float(bold_times.median() / g_bold_times.median()), 1)
            if len(bold_times) and len(g_bold_times) and g_bold_times.median() > 0
            else None,
            "failed_scans": m_bold[m_bold["mriqc_ok"] != True]["bids_name"].tolist(),  # noqa: E712
        },
    }

    # 1. Cross-cohort T1w ghibli <-> MRIQC 24.0.2 alignment
    t1_alignment: dict[str, dict[str, Any]] = {}
    for cohort_label, sub_df in [("ALL_T1w", t1_ok)] + [
        (c, t1_ok[t1_ok["cohort"] == c]) for c in ["ABIDE-I", "IXI", "OASIS-2", "SPINS"]
    ]:
        per_metric: dict[str, Any] = {}
        rhos: list[float] = []
        for gk, mk24, _ in T1W_METRIC_MAP:
            gc = f"ghibli_{gk}"
            mc = f"mriqc24_{mk24}"
            if gc in sub_df.columns and mc in sub_df.columns:
                res = _safe_spearman(
                    pd.to_numeric(sub_df[gc], errors="coerce").to_numpy(),
                    pd.to_numeric(sub_df[mc], errors="coerce").to_numpy(),
                )
                per_metric[gk] = res
                if res["rho"] is not None:
                    rhos.append(abs(res["rho"]))
        t1_alignment[cohort_label] = {
            "n_scans": int(len(sub_df)),
            "median_abs_rho": round(float(np.median(rhos)), 4) if rhos else None,
            "metrics": per_metric,
        }

    # 2. SPINS BOLD ghibli <-> MRIQC 24.0.2 alignment
    bold_per_metric: dict[str, Any] = {}
    bold_rhos: list[float] = []
    for gk, mk24 in BOLD_METRIC_MAP:
        gc = f"ghibli_{gk}"
        mc = f"mriqc24_{mk24}"
        if gc in bold_ok.columns and mc in bold_ok.columns:
            res = _safe_spearman(
                pd.to_numeric(bold_ok[gc], errors="coerce").to_numpy(),
                pd.to_numeric(bold_ok[mc], errors="coerce").to_numpy(),
            )
            bold_per_metric[gk] = res
            if res["rho"] is not None:
                bold_rhos.append(abs(res["rho"]))
    bold_alignment = {
        "n_scans": int(len(bold_ok)),
        "median_abs_rho": round(float(np.median(bold_rhos)), 4) if bold_rhos else None,
        "metrics": bold_per_metric,
    }

    # 3. ABIDE-I Version Drift: MRIQC 0.9.x (Esteban 2017) vs. MRIQC 24.0.2 vs. ghibli
    abide09 = pd.read_csv(ABIDE_MRIQC09, sep="\t")
    abide09["subject_id"] = abide09["subject_id"].astype(str)
    ab_df = t1_ok[t1_ok["cohort"] == "ABIDE-I"].copy()
    ab_df["subject_id"] = ab_df["subject_id"].astype(str)
    ab_merged = ab_df.merge(
        abide09.rename(columns={c: f"mriqc09_{c}" for c in abide09.columns if c != "subject_id"}),
        on="subject_id",
        how="left",
    )
    ab_merged.to_csv(OUT_DIR / "abide_version_drift.tsv", sep="\t", index=False)

    version_drift: dict[str, Any] = {}
    y_fail = pd.to_numeric(ab_merged["human_fail"], errors="coerce").to_numpy()
    valid_y = (
        bool(np.isfinite(y_fail).any()) and len(np.unique(y_fail[np.isfinite(y_fail)])) == 2
        if len(y_fail)
        else False
    )
    for gk, mk24, mk09 in T1W_METRIC_MAP:
        gc = f"ghibli_{gk}"
        c24 = f"mriqc24_{mk24}"
        c09 = f"mriqc09_{mk09}"
        if gc not in ab_merged.columns or c24 not in ab_merged.columns or c09 not in ab_merged.columns:
            continue
        vg = pd.to_numeric(ab_merged[gc], errors="coerce").to_numpy()
        v24 = pd.to_numeric(ab_merged[c24], errors="coerce").to_numpy()
        v09 = pd.to_numeric(ab_merged[c09], errors="coerce").to_numpy()
        entry: dict[str, Any] = {
            "rho_mriqc09_vs_mriqc24": _safe_spearman(v09, v24)["rho"],
            "rho_ghibli_vs_mriqc09": _safe_spearman(vg, v09)["rho"],
            "rho_ghibli_vs_mriqc24": _safe_spearman(vg, v24)["rho"],
            "median_mriqc09": round(float(np.nanmedian(v09)), 4) if np.isfinite(v09).any() else None,
            "median_mriqc24": round(float(np.nanmedian(v24)), 4) if np.isfinite(v24).any() else None,
            "median_ghibli": round(float(np.nanmedian(vg)), 4) if np.isfinite(vg).any() else None,
        }
        if valid_y:
            for tag, arr in [("auc_mriqc09", v09), ("auc_mriqc24", v24), ("auc_ghibli", vg)]:
                m = np.isfinite(arr) & np.isfinite(y_fail)
                if m.sum() >= 10 and len(np.unique(y_fail[m])) == 2:
                    raw_auc = float(roc_auc_score(y_fail[m], arr[m]))
                    entry[tag] = round(max(raw_auc, 1.0 - raw_auc), 4)
        version_drift[gk] = entry

    # Also add new ghibli-only IQMs human-fail AUC on this exact 34-scan ABIDE-I stratified panel
    ghibli_extra_aucs: dict[str, float] = {}
    if valid_y:
        for extra in ["cat_ncr", "cat_icr", "cat_iqr", "laplacian_var", "gibbs_ringing_index", "gsr_x", "gsr_y"]:
            col = f"ghibli_{extra}"
            if col in ab_merged.columns:
                arr = pd.to_numeric(ab_merged[col], errors="coerce").to_numpy()
                m = np.isfinite(arr) & np.isfinite(y_fail)
                if m.sum() >= 10 and len(np.unique(y_fail[m])) == 2:
                    raw_auc = float(roc_auc_score(y_fail[m], arr[m]))
                    ghibli_extra_aucs[extra] = round(max(raw_auc, 1.0 - raw_auc), 4)

    # Generate 3-panel publication figure
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=180)

    # Panel A: Cross-cohort T1w Spearman |rho| heatmap (metrics x cohorts)
    key_t1 = [
        "cjv", "cnr", "efc", "fber", "fwhm_avg", "inu_range",
        "qi1", "snr_wm", "snr_total", "snrd_total", "wm2max", "rpve_wm",
    ]
    cohorts_plot = ["ALL_T1w", "ABIDE-I", "IXI", "OASIS-2", "SPINS"]
    mat = np.full((len(key_t1), len(cohorts_plot)), np.nan)
    for r_i, mk in enumerate(key_t1):
        for c_i, coh in enumerate(cohorts_plot):
            val = t1_alignment.get(coh, {}).get("metrics", {}).get(mk, {}).get("rho")
            if val is not None:
                mat[r_i, c_i] = val
    im = axes[0].imshow(mat, vmin=-1.0, vmax=1.0, cmap="RdBu_r", aspect="auto")
    axes[0].set_xticks(range(len(cohorts_plot)))
    axes[0].set_xticklabels(cohorts_plot, rotation=25, ha="right", fontsize=8.5)
    axes[0].set_yticks(range(len(key_t1)))
    axes[0].set_yticklabels(key_t1, fontsize=8.5)
    axes[0].set_title("A. ghibli vs. MRIQC 24.0.2 (Spearman ρ)", fontsize=10, fontweight="bold")
    for r_i in range(len(key_t1)):
        for c_i in range(len(cohorts_plot)):
            if np.isfinite(mat[r_i, c_i]):
                txt_c = "white" if abs(mat[r_i, c_i]) > 0.55 else "black"
                axes[0].text(c_i, r_i, f"{mat[r_i, c_i]:.2f}", ha="center", va="center", fontsize=7.2, color=txt_c)
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    # Panel B: ABIDE-I MRIQC 0.9.x vs. MRIQC 24.0.2 version drift vs. ghibli
    drift_keys = [k for k in ["cjv", "cnr", "efc", "fwhm_avg", "inu_range", "qi1", "snr_wm", "snrd_total", "wm2max", "rpve_wm"] if k in version_drift]
    x_pos = np.arange(len(drift_keys))
    r_09_24 = [version_drift[k]["rho_mriqc09_vs_mriqc24"] or 0.0 for k in drift_keys]
    r_g_09 = [version_drift[k]["rho_ghibli_vs_mriqc09"] or 0.0 for k in drift_keys]
    r_g_24 = [version_drift[k]["rho_ghibli_vs_mriqc24"] or 0.0 for k in drift_keys]
    w = 0.26
    axes[1].bar(x_pos - w, r_09_24, width=w, label="MRIQC 0.9 vs 24.0.2", color="#4c78a8")
    axes[1].bar(x_pos, r_g_09, width=w, label="ghibli vs MRIQC 0.9", color="#f58518")
    axes[1].bar(x_pos + w, r_g_24, width=w, label="ghibli vs MRIQC 24.0.2", color="#54a24b")
    axes[1].axhline(0.0, color="black", lw=0.7)
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(drift_keys, rotation=35, ha="right", fontsize=8)
    axes[1].set_ylim(-0.35, 1.08)
    axes[1].set_ylabel("Spearman ρ (n=34, 17 ABIDE sites)")
    axes[1].set_title("B. ABIDE-I Version Drift (0.9.x → 24.0.2)", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].grid(axis="y", alpha=0.25)

    # Panel C: Runtime & SPINS BOLD parity summary
    bold_keys_plot = [k for k in ["tsnr", "fd_mean", "dvars_std", "efc", "fber", "fwhm_avg", "gcor", "gsr_x", "gsr_y", "snr"] if k in bold_per_metric and bold_per_metric[k]["rho"] is not None]
    b_rhos = [bold_per_metric[k]["rho"] for k in bold_keys_plot]
    y_pos = np.arange(len(bold_keys_plot))
    colors = ["#2ca02c" if r >= 0.7 else ("#ff7f0e" if r >= 0.4 else "#d62728") for r in b_rhos]
    axes[2].barh(y_pos, b_rhos, color=colors, alpha=0.88)
    axes[2].set_yticks(y_pos)
    axes[2].set_yticklabels(bold_keys_plot, fontsize=8.5)
    axes[2].set_xlim(-0.2, 1.08)
    axes[2].axvline(0.0, color="black", lw=0.7)
    axes[2].set_xlabel("Spearman ρ (SPINS 6-scanner BOLD)")
    spd = runtime_audit["T1w"]["speedup_x"]
    axes[2].set_title(f"C. SPINS BOLD Parity (T1w speedup: {spd}×)", fontsize=10, fontweight="bold")
    for yi, rv in enumerate(b_rhos):
        axes[2].text(rv + 0.02 if rv >= 0 else 0.02, yi, f"{rv:.2f}", va="center", fontsize=8)
    axes[2].grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig_path = OUT_DIR / "fig1_uniform_mriqc24_audit.png"
    fig.savefig(fig_path, bbox_inches="tight")
    plt.close(fig)

    summary = {
        "benchmark": "priority2a_uniform_mriqc24",
        "container": str(MRIQC_SIF),
        "runtime_and_completion": runtime_audit,
        "t1w_alignment_vs_mriqc24": t1_alignment,
        "bold_alignment_vs_mriqc24": bold_alignment,
        "abide1_version_drift_09_vs_24": version_drift,
        "abide1_ghibli_extra_human_fail_auc": ghibli_extra_aucs,
        "figure": str(fig_path),
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved {REF_JSON} and {fig_path}", flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Uniform official MRIQC 24.0.2 cross-cohort audit.")
    parser.add_argument("--nprocs", type=int, default=6)
    parser.add_argument("--omp-nthreads", type=int, default=2)
    parser.add_argument("--mem-gb", type=int, default=16)
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on number of scans for smoke testing.")
    parser.add_argument("--analyze-only", action="store_true", help="Skip container runs and aggregate cached JSONs.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    panel = _select_panel()
    panel = _stage_bids(panel)
    panel.to_csv(OUT_DIR / "panel_manifest.tsv", sep="\t", index=False)
    print(
        f"Staged uniform MRIQC 24.0.2 panel: {len(panel)} scans "
        f"({panel.groupby(['cohort', 'modality']).size().to_dict()})",
        flush=True,
    )

    t1_ghibli, bold_ghibli = _extract_ghibli_panel(panel)

    if args.analyze_only:
        mriqc_df = pd.read_csv(OUT_DIR / "mriqc24_parsed.tsv", sep="\t")
    else:
        mriqc_df = _run_mriqc24_sequential(
            panel,
            nprocs=args.nprocs,
            omp_threads=args.omp_nthreads,
            mem_gb=args.mem_gb,
            limit=args.limit,
        )

    summary = _analyze_and_plot(t1_ghibli, bold_ghibli, mriqc_df)
    print(f"Total elapsed: {time.perf_counter() - t_start:.1f}s", flush=True)
    print(
        json.dumps(
            {
                "runtime_and_completion": summary["runtime_and_completion"],
                "t1w_median_abs_rho": {
                    k: v["median_abs_rho"] for k, v in summary["t1w_alignment_vs_mriqc24"].items()
                },
                "bold_median_abs_rho": summary["bold_alignment_vs_mriqc24"]["median_abs_rho"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
