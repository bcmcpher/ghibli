"""Track V6 (Initial Pass) Validation: Realistic 4D BOLD/DWI Effect Recovery, Population API & QC Gating.

Validates:
  1. Real-scan `BIOLOGICAL_PRE` dose-recovery & QC invariance:
       - Real resting-state BOLD (`ds000245` sub-CTL01, 198 TRs):
           * Variance-preserving RSFC sweep (`pd_striato_cortical` Delta-r in {0, -0.15, -0.30, +0.20})
           * Double-gamma HRF task sweep (`motor_task` beta in {0%, 0.5%, 1.5%, 2.5%})
       - Real multi-shell DWI (`ON-Harmony` sub-03286, 107 vols, b=0/1000/2000):
           * Bi-tensor free-water sweep (`pd_substantia_nigra_fw` Delta-f_FW in {0, +0.05, +0.10, +0.15})
           * Tract FA sweep (`cc_degeneration` Delta-FA in {0, -0.05, -0.10, -0.15})
       - Verifies near-unit recovery slope AND `BOLD Q_abs` / `DWI Q_abs` invariance to true biology.
  2. Single real reference T1w -> N=20 unique subjects (`control` n=10 vs `pd` n=10):
       - Sex-conditioned global volume scaling + affine/diffeomorphic warps
       - Per-subject random perturbations around group averages (BOLD FC + DWI FW/FA/MD)
       - Synthetic vs. real BOLD/DWI IQM & `Q_abs` realism comparison
       - Per-subject blind recovery Pearson r & RMSE vs. ground truth
       - Bit-exact `replay_synthesized_subject()` verification across T1w, BOLD, and DWI
  3. Closed-loop group comparison under artifacts & `ghibli` Dual-Index QC gating:
       - Compares Clean vs. Artifact-Contaminated (30% high-motion/ghost/dropout outliers)
         vs. `ghibli` `Q_abs`-Gated group effect recovery (Delta-mean, Cohen's d, Welch p).

Outputs:
  - `benchmarks/references/validation_v6_4d_effect_recovery.json`
  - `benchmark_output/14a_v6_4d_effect_recovery/fig1_v6_4d_effect_recovery.png`
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, ttest_ind

from ghibli.artifacts.base import ScanContext
from ghibli.artifacts.dynamic4d import DWISliceDropout, Motion4D
from ghibli.artifacts.kspace import NyquistN2Ghost
from ghibli.artifacts.physics import EddyCurrentsDWI
from ghibli.biology.bold_signal import apply_bold_signal
from ghibli.biology.dwi_signal import apply_dwi_signal
from ghibli.biology.recovery import extract_bold_effects, extract_dwi_effects
from ghibli.config import (
    BoldSignalConfig,
    BoldSynthesisConfig,
    CohortSynthesisConfig,
    DiffeomorphicWarpConfig,
    DwiSignalConfig,
    DwiSynthesisConfig,
    PopulationConfig,
    StructuralSynthesisConfig,
)
from ghibli.io.orientation import canonicalize_to_ras, compute_anatomical_priors
from ghibli.iqm.diffusion import extract_diffusion_iqms
from ghibli.iqm.functional import _compute_epi_automask, extract_functional_iqms
from ghibli.iqm.quality_index import load_default_q_abs_model
from ghibli.synthesis.cohort import replay_synthesized_subject, synthesize_cohort

REPO = Path(__file__).resolve().parent.parent
OUT_DIR = REPO / "benchmark_output" / "14a_v6_4d_effect_recovery"
REF_JSON = REPO / "benchmarks" / "references" / "validation_v6_4d_effect_recovery.json"

REAL_T1_REF = Path(
    "/home/bcmcpher/Projects/qc-studio/data/on_harmony/sub-03286/ses-OXF1PRI001/anat/sub-03286_ses-OXF1PRI001_T1w.nii.gz"
)
REAL_BOLD = Path(
    "/media/data/qc-studio/data/external_cohorts/pd_openneuro/ds000245/sub-CTL01/func/sub-CTL01_task-rest_bold.nii.gz"
)
REAL_DWI = Path(
    "/home/bcmcpher/Projects/qc-studio/data/on_harmony/sub-03286/ses-NOT1ACH001/dwi/sub-03286_ses-NOT1ACH001_dir-AP_dwi.nii.gz"
)


def _score_single_q_abs(iqm_dict: dict[str, float], modality: str) -> float:
    model = load_default_q_abs_model(modality=modality)
    df = pd.DataFrame([iqm_dict])
    return float(model.predict_q_abs(df)[0])


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        return 0.0
    va, vb = float(np.var(a, ddof=1)), float(np.var(b, ddof=1))
    sp = float(np.sqrt(max(((na - 1) * va + (nb - 1) * vb) / max(na + nb - 2, 1), 1e-12)))
    return float((np.mean(a) - np.mean(b)) / sp)


def _group_stats(ctrl: list[float], pd_vals: list[float]) -> dict[str, float]:
    a = np.asarray(ctrl, dtype=np.float64)
    b = np.asarray(pd_vals, dtype=np.float64)
    _, pval = ttest_ind(b, a, equal_var=False)
    return {
        "n_control": int(len(a)),
        "n_pd": int(len(b)),
        "mean_control": round(float(np.mean(a)), 4),
        "mean_pd": round(float(np.mean(b)), 4),
        "delta_pd_minus_ctrl": round(float(np.mean(b) - np.mean(a)), 4),
        "cohens_d_pd_vs_ctrl": round(_cohens_d(b, a), 3),
        "welch_p": float(pval) if np.isfinite(pval) else 1.0,
    }


def run_part1_real_scan_dose_recovery() -> dict[str, Any]:
    """Audit real-scan BIOLOGICAL_PRE dose-recovery linearity and Q_abs invariance."""
    print("[Part 1] Real-scan BIOLOGICAL_PRE BOLD & DWI dose-recovery...")

    # --- 1A. Real BOLD (ds000245 sub-CTL01) ---
    b_img = nib.load(str(REAL_BOLD))
    b_data, b_aff, b_zooms = canonicalize_to_ras(b_img)
    tr_sec = 2.5
    b_priors = compute_anatomical_priors(b_data)
    b_mask = _compute_epi_automask(np.asarray(np.mean(b_data, axis=3), dtype=np.float32), b_priors.brain_mask)

    base_b_iqm = extract_functional_iqms(b_data, zooms=b_zooms)
    base_b_qabs = _score_single_q_abs(base_b_iqm, "bold")
    base_b_rec = extract_bold_effects(b_data, b_aff, tr_sec=tr_sec, brain_mask=b_mask)
    base_put_m1 = base_b_rec.get_edge("L_Putamen", "L_M1")
    base_dmn = base_b_rec.get_edge("mPFC", "PCC")

    rsfc_rows: list[dict[str, float]] = []
    for dr in (0.0, -0.15, -0.30, 0.20):
        if dr == 0.0:
            dat = b_data
            tgt = base_put_m1
        else:
            res = apply_bold_signal(
                b_data,
                b_aff,
                b_mask,
                BoldSignalConfig(mode="rsfc", preset="pd_striato_cortical", delta_r=dr, seed=42),
                tr_sec=tr_sec,
                seed=42,
            )
            dat = res.data
            tgt = res.target_edge_r["L_Putamen__L_M1"]
        rec = extract_bold_effects(dat, b_aff, tr_sec=tr_sec, brain_mask=b_mask)
        iqm = extract_functional_iqms(dat, zooms=b_zooms)
        qabs = _score_single_q_abs(iqm, "bold")
        rsfc_rows.append(
            {
                "commanded_delta_r": dr,
                "target_r": round(tgt, 4),
                "recovered_r": round(rec.get_edge("L_Putamen", "L_M1"), 4),
                "recovered_delta_r": round(rec.get_edge("L_Putamen", "L_M1") - base_put_m1, 4),
                "unmodified_dmn_drift": round(abs(rec.get_edge("mPFC", "PCC") - base_dmn), 5),
                "q_abs": round(qabs, 2),
                "delta_q_abs": round(qabs - base_b_qabs, 3),
                "tsnr": round(float(iqm["tsnr"]), 2),
            }
        )

    task_rows: list[dict[str, float]] = []
    for beta in (0.0, 0.005, 0.015, 0.025):
        if beta == 0.0:
            dat = b_data
        else:
            res = apply_bold_signal(
                b_data,
                b_aff,
                b_mask,
                BoldSignalConfig(
                    mode="task_hrf",
                    preset="motor_task",
                    beta_pct=beta,
                    task_design="block",
                    block_period_sec=40.0,
                    seed=42,
                ),
                tr_sec=tr_sec,
                seed=42,
            )
            dat = res.data
        rec = extract_bold_effects(
            dat,
            b_aff,
            tr_sec=tr_sec,
            brain_mask=b_mask,
            task_design="block",
            block_period_sec=40.0,
            task_seed=42,
        )
        iqm = extract_functional_iqms(dat, zooms=b_zooms)
        qabs = _score_single_q_abs(iqm, "bold")
        task_rows.append(
            {
                "commanded_beta_pct": round(beta * 100.0, 2),
                "recovered_m1_beta_pct": round(rec.task_betas["L_M1"] * 100.0, 3),
                "recovered_m1_tstat": round(rec.task_tstats["L_M1"], 2),
                "null_visual_beta_pct": round(rec.task_betas["L_Visual"] * 100.0, 3),
                "q_abs": round(qabs, 2),
                "delta_q_abs": round(qabs - base_b_qabs, 3),
            }
        )

    # --- 1B. Real Multi-Shell DWI (ON-Harmony sub-03286, b=0/1000/2000) ---
    d_img = nib.load(str(REAL_DWI))
    d_data, d_aff, d_zooms = canonicalize_to_ras(d_img)
    bvals = np.loadtxt(REAL_DWI.with_name(REAL_DWI.name.replace(".nii.gz", ".bval")), dtype=np.float32)
    bvecs_raw = np.loadtxt(REAL_DWI.with_name(REAL_DWI.name.replace(".nii.gz", ".bvec")), dtype=np.float32)
    bvecs = bvecs_raw if bvecs_raw.shape[0] == 3 else bvecs_raw.T
    d_priors = compute_anatomical_priors(d_data, bvals=bvals)
    d_mask = d_priors.brain_mask

    base_d_iqm = extract_diffusion_iqms(d_data, zooms=d_zooms, bvals=bvals, bvecs=bvecs)
    base_d_qabs = _score_single_q_abs(base_d_iqm, "dwi")
    base_d_rec = extract_dwi_effects(
        d_data,
        d_aff,
        bvals,
        bvecs,
        brain_mask=d_mask,
        rois=["substantia_nigra_left", "corpus_callosum"],
        fit_fwdti=True,
    )
    base_sn_fw = base_d_rec.roi_metrics["substantia_nigra_left"]["fw"]
    base_cc_fa = base_d_rec.roi_metrics["corpus_callosum"]["fa_tissue"]

    fw_rows: list[dict[str, float]] = []
    for dfw in (0.0, 0.05, 0.10, 0.15):
        if dfw == 0.0:
            dat = d_data
        else:
            res = apply_dwi_signal(
                d_data,
                d_aff,
                d_mask,
                bvals,
                bvecs,
                DwiSignalConfig(preset="pd_substantia_nigra_fw", delta_fw=dfw),
            )
            dat = res.data
        rec = extract_dwi_effects(
            dat, d_aff, bvals, bvecs, brain_mask=d_mask, rois=["substantia_nigra_left"], fit_fwdti=True
        )
        iqm = extract_diffusion_iqms(dat, zooms=d_zooms, bvals=bvals, bvecs=bvecs)
        qabs = _score_single_q_abs(iqm, "dwi")
        fw_now = rec.roi_metrics["substantia_nigra_left"]["fw"]
        fw_rows.append(
            {
                "commanded_delta_fw": dfw,
                "recovered_fw": round(fw_now, 4),
                "recovered_delta_fw": round(fw_now - base_sn_fw, 4),
                "q_abs": round(qabs, 2),
                "delta_q_abs": round(qabs - base_d_qabs, 3),
            }
        )

    fa_rows: list[dict[str, float]] = []
    for dfa in (0.0, -0.05, -0.10, -0.15):
        if dfa == 0.0:
            dat = d_data
        else:
            res = apply_dwi_signal(
                d_data,
                d_aff,
                d_mask,
                bvals,
                bvecs,
                DwiSignalConfig(preset="cc_degeneration", delta_fa=dfa, preserve_md_on_fa_shift=True),
            )
            dat = res.data
        rec = extract_dwi_effects(
            dat, d_aff, bvals, bvecs, brain_mask=d_mask, rois=["corpus_callosum"], fit_fwdti=True
        )
        iqm = extract_diffusion_iqms(dat, zooms=d_zooms, bvals=bvals, bvecs=bvecs)
        qabs = _score_single_q_abs(iqm, "dwi")
        fa_now = rec.roi_metrics["corpus_callosum"]["fa_tissue"]
        fa_rows.append(
            {
                "commanded_delta_fa": dfa,
                "recovered_fa_tissue": round(fa_now, 4),
                "recovered_delta_fa": round(fa_now - base_cc_fa, 4),
                "q_abs": round(qabs, 2),
                "delta_q_abs": round(qabs - base_d_qabs, 3),
            }
        )

    return {
        "real_bold_anchor": {
            "scan": REAL_BOLD.name,
            "baseline_q_abs": round(base_b_qabs, 2),
            "baseline_tsnr": round(float(base_b_iqm["tsnr"]), 2),
            "baseline_dvars_std": round(float(base_b_iqm["dvars_std"]), 3),
            "baseline_putamen_m1_r": round(base_put_m1, 4),
        },
        "real_dwi_anchor": {
            "scan": REAL_DWI.name,
            "baseline_q_abs": round(base_d_qabs, 2),
            "baseline_ndc": round(float(base_d_iqm["raw_neighbor_corr"]), 4),
            "baseline_sn_fw": round(base_sn_fw, 4),
            "baseline_cc_fa_tissue": round(base_cc_fa, 4),
        },
        "bold_rsfc_sweep": rsfc_rows,
        "bold_task_hrf_sweep": task_rows,
        "dwi_fw_sweep": fw_rows,
        "dwi_fa_sweep": fa_rows,
    }


def _corrupt_bold_scan(data: np.ndarray, affine: np.ndarray, zooms: tuple[float, float, float], seed: int) -> np.ndarray:
    priors = compute_anatomical_priors(data)
    ctx = ScanContext(
        data=data.copy(),
        affine=affine.copy(),
        zooms=zooms,
        modality="bold",
        pe_axis=1,
        readout_axis=0,
        slice_axis=2,
        priors=priors,
        rng=np.random.default_rng(seed),
        seed=seed,
        device="cpu",
    )
    Motion4D(severity=0.88).apply(ctx)
    NyquistN2Ghost(severity=0.72).apply(ctx)
    return ctx.data


def _corrupt_dwi_scan(
    data: np.ndarray,
    affine: np.ndarray,
    zooms: tuple[float, float, float],
    bvals: np.ndarray,
    bvecs: np.ndarray,
    seed: int,
) -> np.ndarray:
    priors = compute_anatomical_priors(data, bvals=bvals)
    ctx = ScanContext(
        data=data.copy(),
        affine=affine.copy(),
        zooms=zooms,
        modality="dwi",
        pe_axis=1,
        readout_axis=0,
        slice_axis=2,
        priors=priors,
        rng=np.random.default_rng(seed),
        seed=seed,
        device="cpu",
        bvals=bvals.copy(),
        bvecs=bvecs.copy(),
    )
    Motion4D(severity=0.85).apply(ctx)
    DWISliceDropout(severity=0.82).apply(ctx)
    EddyCurrentsDWI(severity=0.75).apply(ctx)
    return ctx.data


def run_part2_and_3_population_and_qc_gating() -> dict[str, Any]:
    """Generate N=20 PD vs Control cohort from 1 real T1w, audit recovery, replay, and QC gating."""
    print("[Part 2 & 3] Single real T1w -> N=20 PD vs Control cohort + replay + QC gating...")
    cohort_dir = OUT_DIR / "synth_pd_cohort_n20"

    cfg = CohortSynthesisConfig(
        global_seed=2026,
        n_subjects=20,
        modalities=["T1w", "bold", "dwi"],
        warp=DiffeomorphicWarpConfig(
            strength=0.35,
            smooth_sigma_mm=16.0,
            affine_scale_range=(0.97, 1.03),
            flip_lr_prob=0.0,
        ),
        structural=StructuralSynthesisConfig(baseline_snr=85.0),
        bold=BoldSynthesisConfig(
            voxel_size_mm=(3.5, 3.5, 3.5),
            n_trs=100,
            tr_sec=2.0,
            baseline_snr=70.0,
            realism_mode="structured",
        ),
        dwi=DwiSynthesisConfig(
            voxel_size_mm=(3.0, 3.0, 3.0),
            n_b0=3,
            shells=[(1000.0, 18), (2000.0, 18)],
            baseline_snr=65.0,
            realism_mode="fw_tracts",
        ),
        population=PopulationConfig(preset="pd_case_control"),
    )

    t0 = time.time()
    synth_res = synthesize_cohort(
        seed_bids_dir=REAL_T1_REF,
        config=cfg,
        out_dir=cohort_dir,
        workers=4,
        device="cpu",
    )
    synth_sec = time.time() - t0
    print(f"  Synthesized N=20 multimodal subjects in {synth_sec:.1f} s")

    # Bit-exact replay check on 2 subjects (one control, one PD)
    replay_checks: dict[str, dict[str, Any]] = {}
    for pid in ("sub-001", "sub-012"):
        rep = replay_synthesized_subject(synth_res.manifest_path, participant_id=pid, device="cpu")
        t1_o = np.asarray(nib.load(str(cohort_dir / pid / "anat" / f"{pid}_T1w.nii.gz")).get_fdata(dtype=np.float32))
        b_o = np.asarray(
            nib.load(str(cohort_dir / pid / "func" / f"{pid}_task-rest_bold.nii.gz")).get_fdata(dtype=np.float32)
        )
        d_o = np.asarray(nib.load(str(cohort_dir / pid / "dwi" / f"{pid}_dwi.nii.gz")).get_fdata(dtype=np.float32))
        replay_checks[pid] = {
            "t1w_bit_exact": bool(np.array_equal(t1_o, rep.arrays["T1w"])),
            "bold_bit_exact": bool(np.array_equal(b_o, rep.arrays["bold"])),
            "dwi_bit_exact": bool(np.array_equal(d_o, rep.arrays["dwi"])),
        }

    man_df = pd.read_csv(synth_res.manifest_path, sep="\t")

    # Sex-conditioned brain volume scaling check
    m_vols = man_df[man_df["sex"] == "M"]["brain_volume_ratio"].to_numpy(dtype=float)
    f_vols = man_df[man_df["sex"] == "F"]["brain_volume_ratio"].to_numpy(dtype=float)
    vol_r, _ = pearsonr(
        man_df["global_volume_scale"].to_numpy(dtype=float),
        man_df["brain_volume_ratio"].to_numpy(dtype=float),
    )

    # Evaluate clean recovery + simulated 30% severe artifact contamination (3 ctrl + 3 pd)
    corrupt_pids = {"sub-002", "sub-005", "sub-008", "sub-012", "sub-015", "sub-018"}
    subj_rows: list[dict[str, Any]] = []

    for idx, row in man_df.iterrows():
        pid = str(row["participant_id"])
        grp = str(row["group"])
        true_fc_edges = json.loads(str(row["true_fc_edges_json"]))
        true_dwi = json.loads(str(row["true_dwi_targets_json"]))
        true_put_m1 = float(true_fc_edges["L_Putamen__L_M1"])
        true_sn_fw = float(true_dwi["substantia_nigra_left"]["fw"])
        true_slf_fa = float(true_dwi["slf_left"]["fa"])

        # Clean BOLD recovery + IQM + Q_abs
        b_img = nib.load(str(cohort_dir / pid / "func" / f"{pid}_task-rest_bold.nii.gz"))
        b_arr = np.asarray(b_img.get_fdata(dtype=np.float32), dtype=np.float32)
        b_zooms = tuple(float(z) for z in b_img.header.get_zooms()[:3])
        b_rec_clean = extract_bold_effects(b_arr, b_img.affine, tr_sec=2.0)
        b_iqm_clean = extract_functional_iqms(b_arr, zooms=(b_zooms[0], b_zooms[1], b_zooms[2]))
        b_qabs_clean = _score_single_q_abs(b_iqm_clean, "bold")

        # Clean DWI recovery + IQM + Q_abs
        d_img = nib.load(str(cohort_dir / pid / "dwi" / f"{pid}_dwi.nii.gz"))
        d_arr = np.asarray(d_img.get_fdata(dtype=np.float32), dtype=np.float32)
        d_zooms = tuple(float(z) for z in d_img.header.get_zooms()[:3])
        bvals = np.loadtxt(cohort_dir / pid / "dwi" / f"{pid}_dwi.bval", dtype=np.float32)
        bvecs = np.loadtxt(cohort_dir / pid / "dwi" / f"{pid}_dwi.bvec", dtype=np.float32)
        d_rec_clean = extract_dwi_effects(
            d_arr,
            d_img.affine,
            bvals,
            bvecs,
            rois=["substantia_nigra_left", "slf_left", "corpus_callosum"],
            fit_fwdti=True,
        )
        d_iqm_clean = extract_diffusion_iqms(
            d_arr, zooms=(d_zooms[0], d_zooms[1], d_zooms[2]), bvals=bvals, bvecs=bvecs
        )
        d_qabs_clean = _score_single_q_abs(d_iqm_clean, "dwi")

        is_corrupt = pid in corrupt_pids
        if is_corrupt:
            b_arr_obs = _corrupt_bold_scan(b_arr, b_img.affine, (b_zooms[0], b_zooms[1], b_zooms[2]), seed=5000 + int(idx))
            b_rec_obs = extract_bold_effects(b_arr_obs, b_img.affine, tr_sec=2.0)
            b_iqm_obs = extract_functional_iqms(b_arr_obs, zooms=(b_zooms[0], b_zooms[1], b_zooms[2]))
            b_qabs_obs = _score_single_q_abs(b_iqm_obs, "bold")

            d_arr_obs = _corrupt_dwi_scan(
                d_arr, d_img.affine, (d_zooms[0], d_zooms[1], d_zooms[2]), bvals, bvecs, seed=6000 + int(idx)
            )
            d_rec_obs = extract_dwi_effects(
                d_arr_obs,
                d_img.affine,
                bvals,
                bvecs,
                rois=["substantia_nigra_left", "slf_left", "corpus_callosum"],
                fit_fwdti=True,
            )
            d_iqm_obs = extract_diffusion_iqms(
                d_arr_obs, zooms=(d_zooms[0], d_zooms[1], d_zooms[2]), bvals=bvals, bvecs=bvecs
            )
            d_qabs_obs = _score_single_q_abs(d_iqm_obs, "dwi")
        else:
            b_rec_obs, b_qabs_obs = b_rec_clean, b_qabs_clean
            d_rec_obs, d_qabs_obs = d_rec_clean, d_qabs_clean

        subj_rows.append(
            {
                "participant_id": pid,
                "group": grp,
                "sex": str(row["sex"]),
                "age": float(row["age"]),
                "is_corrupt": is_corrupt,
                "true_put_m1_fc": true_put_m1,
                "clean_put_m1_fc": b_rec_clean.get_edge("L_Putamen", "L_M1"),
                "obs_put_m1_fc": b_rec_obs.get_edge("L_Putamen", "L_M1"),
                "clean_bold_qabs": b_qabs_clean,
                "obs_bold_qabs": b_qabs_obs,
                "clean_bold_tsnr": float(b_iqm_clean["tsnr"]),
                "clean_bold_dvars_std": float(b_iqm_clean["dvars_std"]),
                "true_sn_fw": true_sn_fw,
                "clean_sn_fw": d_rec_clean.roi_metrics["substantia_nigra_left"]["fw"],
                "obs_sn_fw": d_rec_obs.roi_metrics["substantia_nigra_left"]["fw"],
                "true_slf_fa": true_slf_fa,
                "clean_slf_fa": d_rec_clean.roi_metrics["slf_left"]["fa_tissue"],
                "obs_slf_fa": d_rec_obs.roi_metrics["slf_left"]["fa_tissue"],
                "clean_dwi_qabs": d_qabs_clean,
                "obs_dwi_qabs": d_qabs_obs,
                "clean_dwi_ndc": float(d_iqm_clean["raw_neighbor_corr"]),
            }
        )

    sdf = pd.DataFrame(subj_rows)
    sdf.to_csv(OUT_DIR / "population_n20_subject_recovery.tsv", sep="\t", index=False)

    # Subject-level ground-truth recovery correlations & RMSE
    fc_r, _ = pearsonr(sdf["true_put_m1_fc"], sdf["clean_put_m1_fc"])
    fw_r, _ = pearsonr(sdf["true_sn_fw"], sdf["clean_sn_fw"])
    fa_r, _ = pearsonr(sdf["true_slf_fa"], sdf["clean_slf_fa"])

    fc_rmse = float(np.sqrt(np.mean((sdf["clean_put_m1_fc"] - sdf["true_put_m1_fc"]) ** 2)))
    fw_rmse = float(np.sqrt(np.mean((sdf["clean_sn_fw"] - sdf["true_sn_fw"]) ** 2)))
    fa_rmse = float(np.sqrt(np.mean((sdf["clean_slf_fa"] - sdf["true_slf_fa"]) ** 2)))

    # QC-gated subsets (standard Q_abs >= 50 gate)
    bold_gated = sdf[sdf["obs_bold_qabs"] >= 50.0]
    dwi_gated = sdf[sdf["obs_dwi_qabs"] >= 50.0]

    return {
        "synthesis_runtime_sec": round(synth_sec, 1),
        "n_subjects": len(sdf),
        "replay_checks": replay_checks,
        "sex_volume_scaling": {
            "male_mean_vol_ratio": round(float(np.mean(m_vols)), 4) if len(m_vols) else None,
            "female_mean_vol_ratio": round(float(np.mean(f_vols)), 4) if len(f_vols) else None,
            "pearson_r_target_vs_realized": round(float(vol_r), 4),
        },
        "synthetic_realism_summary": {
            "bold_tsnr_median": round(float(sdf["clean_bold_tsnr"].median()), 2),
            "bold_dvars_std_median": round(float(sdf["clean_bold_dvars_std"].median()), 3),
            "bold_clean_qabs_median": round(float(sdf["clean_bold_qabs"].median()), 2),
            "bold_corrupt_qabs_median": round(float(sdf[sdf["is_corrupt"]]["obs_bold_qabs"].median()), 2),
            "dwi_ndc_median": round(float(sdf["clean_dwi_ndc"].median()), 4),
            "dwi_clean_qabs_median": round(float(sdf["clean_dwi_qabs"].median()), 2),
            "dwi_corrupt_qabs_median": round(float(sdf[sdf["is_corrupt"]]["obs_dwi_qabs"].median()), 2),
        },
        "subject_level_clean_recovery": {
            "bold_put_m1_fc": {"pearson_r": round(float(fc_r), 4), "rmse": round(fc_rmse, 4)},
            "dwi_sn_fw": {"pearson_r": round(float(fw_r), 4), "rmse": round(fw_rmse, 4)},
            "dwi_slf_fa": {"pearson_r": round(float(fa_r), 4), "rmse": round(fa_rmse, 4)},
        },
        "group_comparison_bold_fc": {
            "ground_truth": _group_stats(
                sdf[sdf["group"] == "control"]["true_put_m1_fc"].tolist(),
                sdf[sdf["group"] == "pd"]["true_put_m1_fc"].tolist(),
            ),
            "clean_recovered": _group_stats(
                sdf[sdf["group"] == "control"]["clean_put_m1_fc"].tolist(),
                sdf[sdf["group"] == "pd"]["clean_put_m1_fc"].tolist(),
            ),
            "unfiltered_contaminated": _group_stats(
                sdf[sdf["group"] == "control"]["obs_put_m1_fc"].tolist(),
                sdf[sdf["group"] == "pd"]["obs_put_m1_fc"].tolist(),
            ),
            "qc_gated_qabs_ge_50": _group_stats(
                bold_gated[bold_gated["group"] == "control"]["obs_put_m1_fc"].tolist(),
                bold_gated[bold_gated["group"] == "pd"]["obs_put_m1_fc"].tolist(),
            ),
        },
        "group_comparison_dwi_fw": {
            "ground_truth": _group_stats(
                sdf[sdf["group"] == "control"]["true_sn_fw"].tolist(),
                sdf[sdf["group"] == "pd"]["true_sn_fw"].tolist(),
            ),
            "clean_recovered": _group_stats(
                sdf[sdf["group"] == "control"]["clean_sn_fw"].tolist(),
                sdf[sdf["group"] == "pd"]["clean_sn_fw"].tolist(),
            ),
            "unfiltered_contaminated": _group_stats(
                sdf[sdf["group"] == "control"]["obs_sn_fw"].tolist(),
                sdf[sdf["group"] == "pd"]["obs_sn_fw"].tolist(),
            ),
            "qc_gated_qabs_ge_50": _group_stats(
                dwi_gated[dwi_gated["group"] == "control"]["obs_sn_fw"].tolist(),
                dwi_gated[dwi_gated["group"] == "pd"]["obs_sn_fw"].tolist(),
            ),
        },
        "_subject_df": sdf,
    }


def make_summary_figure(part1: dict[str, Any], part23: dict[str, Any]) -> None:
    sdf: pd.DataFrame = part23["_subject_df"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.5), dpi=160)

    # Panel A: Real-scan BOLD RSFC & Task HRF dose recovery
    ax = axes[0, 0]
    rs = part1["bold_rsfc_sweep"]
    x_rs = [r["commanded_delta_r"] for r in rs]
    y_rs = [r["recovered_delta_r"] for r in rs]
    ax.plot([-0.35, 0.25], [-0.35, 0.25], "--", color="gray", lw=1.2, label="Identity")
    ax.plot(x_rs, y_rs, "o-", color="#1f77b4", lw=2.2, ms=7, label="Real BOLD RSFC Δr")
    tk = part1["bold_task_hrf_sweep"]
    ax2 = ax.twinx()
    ax2.plot(
        [r["commanded_beta_pct"] for r in tk],
        [r["recovered_m1_beta_pct"] for r in tk],
        "s-",
        color="#ff7f0e",
        lw=2.0,
        ms=6,
        label="Task HRF β (%)",
    )
    ax.set_title("A. Real BOLD (ds000245): RSFC & Task HRF Recovery", fontweight="bold")
    ax.set_xlabel("Commanded RSFC Δr (blue) / Task β% (orange)")
    ax.set_ylabel("Recovered RSFC Δr", color="#1f77b4")
    ax2.set_ylabel("Recovered GLM β (%)", color="#ff7f0e")
    ax.grid(alpha=0.25)

    # Panel B: Real Multi-Shell DWI Free-Water & FA recovery
    ax = axes[0, 1]
    fw = part1["dwi_fw_sweep"]
    fa = part1["dwi_fa_sweep"]
    ax.plot([-0.18, 0.18], [-0.18, 0.18], "--", color="gray", lw=1.2, label="Identity")
    ax.plot(
        [r["commanded_delta_fw"] for r in fw],
        [r["recovered_delta_fw"] for r in fw],
        "o-",
        color="#2ca02c",
        lw=2.2,
        ms=7,
        label="Real Multi-Shell SN Δf_FW",
    )
    ax.plot(
        [r["commanded_delta_fa"] for r in fa],
        [r["recovered_delta_fa"] for r in fa],
        "D-",
        color="#d62728",
        lw=2.2,
        ms=6,
        label="Real Multi-Shell CC ΔFA_t",
    )
    ax.set_title("B. Real Multi-Shell DWI (ON-Harmony): fwDTI Recovery", fontweight="bold")
    ax.set_xlabel("Commanded Microstructural Shift (Δf_FW / ΔFA)")
    ax.set_ylabel("Blindly Recovered Shift")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)

    # Panel C: Single-Ref N=20 Subject-Level Ground Truth vs Recovered (BOLD FC & DWI FW)
    ax = axes[1, 0]
    for grp, col in (("control", "#1f77b4"), ("pd", "#d62728")):
        sub = sdf[sdf["group"] == grp]
        ax.scatter(
            sub["true_sn_fw"],
            sub["clean_sn_fw"],
            color=col,
            s=55,
            alpha=0.85,
            label=f"{grp.upper()} SN f_FW",
        )
    lo = min(sdf["true_sn_fw"].min(), sdf["clean_sn_fw"].min()) - 0.02
    hi = max(sdf["true_sn_fw"].max(), sdf["clean_sn_fw"].max()) + 0.02
    ax.plot([lo, hi], [lo, hi], "--", color="gray", lw=1.2)
    fw_r = part23["subject_level_clean_recovery"]["dwi_sn_fw"]["pearson_r"]
    fc_r = part23["subject_level_clean_recovery"]["bold_put_m1_fc"]["pearson_r"]
    ax.set_title(
        f"C. Single-Ref T1w -> N=20 Subject Recovery (FW r={fw_r:.2f}, FC r={fc_r:.2f})",
        fontweight="bold",
    )
    ax.set_xlabel("True Subject Substantia Nigra f_FW")
    ax.set_ylabel("Blindly Recovered SN f_FW")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(alpha=0.25)

    # Panel D: Closed-Loop Group Cohen's |d| (Clean vs Contaminated vs QC-Gated)
    ax = axes[1, 1]
    labels = ["Ground Truth", "Clean Synth", "Contaminated\n(30% Artifacts)", "ghibli Q_abs\nGated (>=50)"]
    keys = ["ground_truth", "clean_recovered", "unfiltered_contaminated", "qc_gated_qabs_ge_50"]
    d_bold = [abs(part23["group_comparison_bold_fc"][k]["cohens_d_pd_vs_ctrl"]) for k in keys]
    d_dwi = [abs(part23["group_comparison_dwi_fw"][k]["cohens_d_pd_vs_ctrl"]) for k in keys]
    x = np.arange(len(labels))
    w = 0.35
    ax.bar(x - w / 2, d_bold, width=w, color="#1f77b4", label="BOLD Striato-Cortical FC |d|")
    ax.bar(x + w / 2, d_dwi, width=w, color="#2ca02c", label="DWI Substantia Nigra f_FW |d|")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Recovered Group Effect Size (|Cohen's d|)")
    ax.set_title("D. Closed-Loop PD vs Control Recovery Under Artifacts", fontweight="bold")
    ax.legend(frameon=False, fontsize=9)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_v6_4d_effect_recovery.png")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    part1 = run_part1_real_scan_dose_recovery()
    part23 = run_part2_and_3_population_and_qc_gating()
    make_summary_figure(part1, part23)

    payload = {
        "benchmark": "14a_v6_4d_effect_recovery",
        "part1_real_scan_dose_recovery": part1,
        "part2_and_3_population_and_qc_gating": {
            k: v for k, v in part23.items() if k != "_subject_df"
        },
    }
    REF_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved reference JSON -> {REF_JSON}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
