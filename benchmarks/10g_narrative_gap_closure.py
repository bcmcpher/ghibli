#!/usr/bin/env python3
"""Priority 2 Narrative Gap-Closure & Zero-Disk Replay Benchmark (10g).

Closes all 6 empirical comparisons highlighted in the 4-Act manuscript & slide audit
using real multi-modal cohorts and cached downstream derivatives already on disk:

  Part 1 (Act 1): Paired Real-vs-Synthesized Modality Fidelity (T1w -> T2w/FLAIR/BOLD/DWI)
      Compares ghibli-synthesized modalities generated from as little as a single clean
      T1w against the *exact same subjects'* real acquired T2w/BOLD/DWI (ON-Harmony) and
      FLAIR (WMH 2017) — evaluating tissue contrast ratios, blind IQM distributions, and
      matched artifact dose-response sensitivity on real vs. synthesized modalities.

  Part 2 (Act 1 / Supplement): Bit-Exact Zero-Disk Replay & Storage Footprint Benchmark
      Runs `run_simulation_plan` (save_nifti=True vs. save_nifti=False) + `replay_scan`
      across all 5 real modalities (T1w, T2w, FLAIR, 4D BOLD, 4D DWI), proving 100%
      SHA-256 bit-exact voxel reconstruction, exact wall-clock replay latency, and
      exact NIfTI-vs-provenance storage compression ratios.

  Part 3 (Act 4): Q_rel_pct Empirical Small-N Stability & Contamination Robustness Curve
      Bootstraps `SiteRelativeQualityCalibrator` across n_site in {5, 8, 10, 12, 15, 20,
      30, 50, 100} and unsupervised artifact contamination in {0%, 10%, 20%, 30%} on real
      IXI (with age+sex covariates) and real ABIDE-I sites.

  Part 4 (Act 4): Multimodal (BOLD & DWI) Dual-Index (Q_abs, Q_rel_pct) Proof-of-Concept
      Demonstrates Dual-Index QC natively on 405 real SRPBS BOLD runs (12 scanners,
      external MRIQC FD/DVARS ground truth) and 30 real SPINS + 165 ON-Harmony DWI runs
      (QSIPrep/eddy ground truth + real .bvec flip & slice-dropout stress tests).

  Part 5 (Act 4): Q_abs Minimum-N_sites Learning Curve & Real 17-Site Quality Ranking
      Subsamples ABIDE-I training sites N_sites in {2, 3, 4, 6, 8, 10, 12, 16} to prove
      the empirical generalization elbow, and correlates strictly out-of-fold LOSO site
      mean Q_abs vs. real human site fail rates across all 17 ABIDE-I sites (real-data
      whole-site sensitivity vs. ComBat/Q_rel).

  Part 6 (Act 4 -> Downstream Closure): Dual-Index Triage vs. SynthSeg --qc & ComBat-IQMs
      Uses cached SynthSeg 2.0 (n=258) and FastSurfer (n=30) derivatives to compare
      downstream morphometric bias (MR-ART cortical thinning/Euler & pseudo-atrophy),
      IXI Age R^2, OASIS-2 AD-vs-CN separation, and Stage 3A lesion false-exclusion rate.

Usage:
    uv run --no-sync python benchmarks/10g_narrative_gap_closure.py --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ghibli.config import (  # noqa: E402
    ArtifactSpec,
    BoldSynthesisConfig,
    ContrastConversionConfig,
    DiffeomorphicWarpConfig,
    DwiSynthesisConfig,
    Modality,
    OutputConfig,
    SamplingPlanConfig,
    SimulationConfig,
    SiteProfileConfig,
    StructuralSynthesisConfig,
)
from ghibli.harmonization.combat import harmonize_combat  # noqa: E402
from ghibli.io.bids import BIDSScan  # noqa: E402
from ghibli.io.orientation import (  # noqa: E402
    canonicalize_to_ras,
    canonicalize_to_ras_with_transform,
    reorient_bvecs_to_ras,
)
from ghibli.iqm import (  # noqa: E402
    BOLD_TIER1_SELF_NORMALIZED,
    DWI_TIER1_SELF_NORMALIZED,
    ScannerInvariantQualityModel,
    SiteRelativeQualityCalibrator,
    extract_diffusion_iqms,
    extract_functional_iqms,
    extract_structural_iqms,
    load_default_t1w_q_abs_model,
)
from ghibli.pipeline.engine import execute_recipe, run_simulation_plan  # noqa: E402
from ghibli.pipeline.replay import replay_scan  # noqa: E402
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe  # noqa: E402
from ghibli.sites import load_sites_catalog  # noqa: E402
from ghibli.synthesis.brain_mask import extract_brain_mask  # noqa: E402
from ghibli.synthesis.modalities import (  # noqa: E402
    synthesize_bold_4d,
    synthesize_dwi_4d,
    synthesize_structural_modality,
)
from ghibli.synthesis.tissue import estimate_tissue_pve, sample_tissue_mri_params  # noqa: E402
from ghibli.synthesis.warp import sample_diffeomorphic_field  # noqa: E402

DATA_ROOT = Path("/media/data/qc-studio/data")
BENCH_OUT = Path("benchmark_output")
REF_OUT = Path("benchmarks/references/priority2_narrative_gap_closure.json")


def _strip_prefix(df: pd.DataFrame, prefixes: tuple[str, ...] = ("iqm_", "new_iqm_", "ghibli_")) -> pd.DataFrame:
    out = df.copy()
    rename: dict[str, str] = {}
    for c in out.columns:
        for p in prefixes:
            if c.startswith(p):
                base = c[len(p) :]
                if base not in out.columns and base not in rename.values():
                    rename[c] = base
                break
    return out.rename(columns=rename)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    mask = np.isfinite(y_true) & np.isfinite(y_score)
    yt = y_true[mask]
    ys = y_score[mask]
    if len(np.unique(yt)) < 2:
        return float("nan")
    return float(roc_auc_score(yt, ys))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 4:
        return float("nan")
    r, _ = spearmanr(x[mask], y[mask])
    return float(r)


def _eta2(vals: np.ndarray, groups: np.ndarray) -> float:
    mask = np.isfinite(vals)
    v = vals[mask]
    g = groups[mask]
    if len(v) < 4 or len(np.unique(g)) < 2:
        return float("nan")
    grand = float(np.mean(v))
    ss_tot = float(np.sum((v - grand) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_bet = sum(float(np.sum(g == u)) * (float(np.mean(v[g == u])) - grand) ** 2 for u in np.unique(g))
    return float(np.clip(ss_bet / ss_tot, 0.0, 1.0))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    va = float(np.var(a, ddof=1))
    vb = float(np.var(b, ddof=1))
    sp = float(np.sqrt(((len(a) - 1) * va + (len(b) - 1) * vb) / max(len(a) + len(b) - 2, 1)))
    if sp <= 1e-12:
        return 0.0
    return float((np.mean(a) - np.mean(b)) / sp)


def _zooms(affine: np.ndarray) -> tuple[float, float, float]:
    z = np.linalg.norm(affine[:3, :3], axis=0)
    return (float(z[0]), float(z[1]), float(z[2]))


def _sha256_array(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()


# =============================================================================
# PART 1: Paired Real-vs-Synthesized Modality Fidelity (from as little as T1w)
# =============================================================================
def run_part1_paired_modality_fidelity(out_dir: Path) -> dict[str, Any]:
    print("\n=== Part 1: Paired Real-vs-Synthesized Modality Fidelity (T1w -> T2w/FLAIR/BOLD/DWI) ===")
    t0 = time.perf_counter()
    p1_dir = out_dir / "part1_modality_fidelity"
    p1_dir.mkdir(parents=True, exist_ok=True)
    cache_tsv = p1_dir / "paired_modality_fidelity.tsv"
    if cache_tsv.exists():
        print(f"  [Part 1] Reusing cached {cache_tsv}")
        df = pd.read_csv(cache_tsv, sep="\t")
        summary: dict[str, Any] = {"elapsed_s": round(time.perf_counter() - t0, 2), "by_modality": {}}
        for mod in ("T2w", "FLAIR", "bold", "dwi"):
            sub_df = df[df["modality"] == mod]
            mod_sum: dict[str, Any] = {"n_paired_subjects": int(sub_df["subject"].nunique())}
            num_cols = [c for c in sub_df.columns if c not in ("modality", "subject", "domain") and sub_df[c].notna().any()]
            for dom in ("real", "synth_from_t1w"):
                d_df = sub_df[sub_df["domain"] == dom]
                mod_sum[dom] = {c: round(float(d_df[c].mean()), 4) for c in num_cols}
            delta_cols = [c for c in num_cols if c.startswith("delta_")]
            mod_sum["artifact_direction_agreement"] = {
                c: bool(
                    np.sign(mod_sum["real"][c]) == np.sign(mod_sum["synth_from_t1w"][c])
                    or (abs(mod_sum["real"][c]) < 1e-4 and abs(mod_sum["synth_from_t1w"][c]) < 1e-4)
                )
                for c in delta_cols
            }
            summary["by_modality"][mod] = mod_sum
        return summary

    # 1A: ON-Harmony paired subjects (T1w -> T2w, BOLD, DWI) on OXF1PRI
    onh_subs = ["sub-13192", "sub-14229", "sub-14230", "sub-14482"]
    records: list[dict[str, Any]] = []

    zero_warp_cfg = DiffeomorphicWarpConfig(
        enabled=False,
        max_rotation_deg=0.0,
        max_scale_delta=0.0,
        max_disp_mm=0.0,
        flip_lr_prob=0.0,
    )
    struct_cfg = StructuralSynthesisConfig(baseline_snr=45.0)
    contrast_cfg = ContrastConversionConfig()
    bold_cfg = BoldSynthesisConfig(voxel_size_mm=(2.4, 2.4, 2.4), n_trs=48, tr_sec=1.5, baseline_snr=55.0)
    dwi_cfg = DwiSynthesisConfig(voxel_size_mm=(2.2, 2.2, 2.2), n_b0=4, shells=[(1000.0, 20)], baseline_snr=32.0)

    def _apply_artifact_data(
        data: np.ndarray,
        affine: np.ndarray,
        modality: Modality,
        artifacts: dict[str, float],
        seed: int,
        bvals: np.ndarray | None = None,
        bvecs: np.ndarray | None = None,
    ) -> np.ndarray:
        tmp_path = p1_dir / f"_tmp_{modality}_{seed}.nii.gz"
        nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), str(tmp_path))
        bval_p: Path | None = None
        bvec_p: Path | None = None
        if bvals is not None and bvecs is not None:
            bval_p = tmp_path.with_suffix("").with_suffix(".bval")
            bvec_p = tmp_path.with_suffix("").with_suffix(".bvec")
            bval_p.write_text(" ".join(f"{float(v):.1f}" for v in bvals.reshape(-1)) + "\n")
            bv = bvecs if bvecs.shape[0] == 3 else bvecs.T
            bvec_p.write_text("\n".join(" ".join(f"{float(x):.6f}" for x in row) for row in bv) + "\n")
        scan = BIDSScan(
            subject="sub-01",
            session=None,
            modality=modality,
            datatype="anat" if modality in ("T1w", "T2w", "FLAIR") else ("func" if modality == "bold" else "dwi"),
            nifti_path=tmp_path,
            json_path=None,
            bval_path=bval_p,
            bvec_path=bvec_p,
            entities={"sub": "01"},
        )
        recipe = ScanRecipe(
            recipe_id=f"p1_{modality}_{seed}",
            scan=scan,
            site=SiteProfileConfig(site_id="NativeSite", passthrough=True),
            artifacts=[PlannedArtifact(name=k, severity=float(v)) for k, v in artifacts.items()],
            seed=seed,
            site_seed=seed,
            target_artifact=next(iter(artifacts.keys())) if artifacts else "baseline",
            dose_step=1 if artifacts else 0,
            dose_level=max(artifacts.values()) if artifacts else 0.0,
        )
        res = execute_recipe(recipe, noise_calibration="excess_variance", device="cpu")
        for fp in (tmp_path, bval_p, bvec_p):
            if fp is not None and fp.exists():
                fp.unlink()
        return np.asarray(res.ctx.data, dtype=np.float32)

    for idx, sub in enumerate(onh_subs):
        rng = np.random.default_rng(1000 + idx)
        base = DATA_ROOT / "on_harmony" / sub / "ses-OXF1PRI001"
        t1_p = base / "anat" / f"{sub}_ses-OXF1PRI001_T1w.nii.gz"
        t2_p = base / "anat" / f"{sub}_ses-OXF1PRI001_T2w.nii.gz"
        bold_p = base / "func" / f"{sub}_ses-OXF1PRI001_task-rest_bold.nii.gz"
        dwi_p = base / "dwi" / f"{sub}_ses-OXF1PRI001_dir-AP_dwi.nii.gz"
        dwi_bval_p = base / "dwi" / f"{sub}_ses-OXF1PRI001_dir-AP_dwi.bval"
        dwi_bvec_p = base / "dwi" / f"{sub}_ses-OXF1PRI001_dir-AP_dwi.bvec"

        t1_data, t1_aff, t1_zooms = canonicalize_to_ras(nib.load(str(t1_p)))
        bm = extract_brain_mask(t1_data, t1_aff, method="auto", device="cpu")
        pve = estimate_tissue_pve(t1_data, t1_aff, brain_mask_array=bm.icv_mask)
        params = sample_tissue_mri_params(rng)
        warp_id = sample_diffeomorphic_field(t1_data.shape[:3], t1_zooms, zero_warp_cfg, rng)

        # --- T2w: real vs synthesized from T1w ---
        t2_real, t2_aff, t2_zooms = canonicalize_to_ras(nib.load(str(t2_p)))
        t2_syn, _ = synthesize_structural_modality(
            pve=pve,
            warped_t1=t1_data,
            warped_t2=None,
            modality="T2w",
            params=params,
            cfg=struct_cfg,
            rng=rng,
            device="cpu",
            affine=t1_aff,
            contrast_cfg=contrast_cfg,
            brain_mask_array=bm.icv_mask,
        )
        t2_real_iqm = extract_structural_iqms(t2_real, t2_zooms)
        t2_syn_iqm = extract_structural_iqms(t2_syn, t1_zooms)

        # Dose-response check: Motion3D s=0.60 on both Real T2w and Synth T2w
        t2_real_mot = _apply_artifact_data(t2_real, t2_aff, "T2w", {"motion_3d": 0.60}, seed=2000 + idx)
        t2_syn_mot = _apply_artifact_data(t2_syn, t1_aff, "T2w", {"motion_3d": 0.60}, seed=2000 + idx)
        t2_real_mot_iqm = extract_structural_iqms(t2_real_mot, t2_zooms)
        t2_syn_mot_iqm = extract_structural_iqms(t2_syn_mot, t1_zooms)

        for dom, clean_i, mot_i in [
            ("real", t2_real_iqm, t2_real_mot_iqm),
            ("synth_from_t1w", t2_syn_iqm, t2_syn_mot_iqm),
        ]:
            records.append(
                {
                    "modality": "T2w",
                    "subject": sub,
                    "domain": dom,
                    "cjv": clean_i.get("cjv", np.nan),
                    "cnr": clean_i.get("cnr", np.nan),
                    "snr_total": clean_i.get("snr_total", np.nan),
                    "snrd_total": clean_i.get("snrd_total", np.nan),
                    "efc": clean_i.get("efc", np.nan),
                    "cat_ncr": clean_i.get("cat_ncr", np.nan),
                    "delta_cjv_art": mot_i.get("cjv", np.nan) - clean_i.get("cjv", np.nan),
                    "delta_efc_art": mot_i.get("efc", np.nan) - clean_i.get("efc", np.nan),
                    "delta_snrd_rel_art": (mot_i.get("snrd_total", np.nan) - clean_i.get("snrd_total", np.nan))
                    / max(abs(clean_i.get("snrd_total", 1.0)), 1e-6),
                }
            )

        # --- BOLD: real (first 48 TRs to match length) vs synthesized from T1w ---
        bold_real_full, bold_aff, bold_zooms = canonicalize_to_ras(nib.load(str(bold_p)))
        bold_real = np.asarray(bold_real_full[..., :48], dtype=np.float32)
        bold_syn, bold_syn_aff = synthesize_bold_4d(
            pve=pve,
            src_affine=t1_aff,
            src_zooms=t1_zooms,
            params=params,
            cfg=bold_cfg,
            warp_field=warp_id,
            rsn_template_path=None,
            rng=rng,
            device="cpu",
            t2_base_vol=t2_syn,
        )
        bold_real_iqm = extract_functional_iqms(bold_real, bold_zooms)
        bold_syn_iqm = extract_functional_iqms(bold_syn, _zooms(bold_syn_aff))
        bold_real_mot = _apply_artifact_data(bold_real, bold_aff, "bold", {"motion_4d": 0.65}, seed=3000 + idx)
        bold_syn_mot = _apply_artifact_data(bold_syn, bold_syn_aff, "bold", {"motion_4d": 0.65}, seed=3000 + idx)
        bold_real_mot_iqm = extract_functional_iqms(bold_real_mot, bold_zooms)
        bold_syn_mot_iqm = extract_functional_iqms(bold_syn_mot, _zooms(bold_syn_aff))

        for dom, clean_i, mot_i in [
            ("real", bold_real_iqm, bold_real_mot_iqm),
            ("synth_from_t1w", bold_syn_iqm, bold_syn_mot_iqm),
        ]:
            records.append(
                {
                    "modality": "bold",
                    "subject": sub,
                    "domain": dom,
                    "tsnr": clean_i.get("tsnr", np.nan),
                    "snr": clean_i.get("snr", np.nan),
                    "dvars_std": clean_i.get("dvars_std", np.nan),
                    "fd_mean": clean_i.get("fd_mean", np.nan),
                    "gcor": clean_i.get("gcor", np.nan),
                    "delta_fd_mean_art": mot_i.get("fd_mean", np.nan) - clean_i.get("fd_mean", np.nan),
                    "delta_dvars_std_art": mot_i.get("dvars_std", np.nan) - clean_i.get("dvars_std", np.nan),
                    "delta_tsnr_rel_art": (mot_i.get("tsnr", np.nan) - clean_i.get("tsnr", np.nan))
                    / max(abs(clean_i.get("tsnr", 1.0)), 1e-6),
                }
            )

        # --- DWI: real (subset 4 b0 + 20 b1000 for matched shell comparison) vs synthesized from T1w ---
        dwi_real_full, dwi_aff, dwi_zooms = canonicalize_to_ras(nib.load(str(dwi_p)))
        bvals_real = np.loadtxt(str(dwi_bval_p)).reshape(-1)
        bvecs_real = np.loadtxt(str(dwi_bvec_p))
        if bvecs_real.shape[0] != 3:
            bvecs_real = bvecs_real.T
        b0_idx = np.where(bvals_real < 100)[0][:4]
        b1k_idx = np.where((bvals_real >= 700) & (bvals_real <= 1300))[0][:20]
        sel_idx = np.concatenate([b0_idx, b1k_idx])
        dwi_real = np.asarray(dwi_real_full[..., sel_idx], dtype=np.float32)
        bv_real_sel = bvals_real[sel_idx]
        bg_real_sel = bvecs_real[:, sel_idx]

        dwi_syn, dwi_syn_aff, bv_syn, bg_syn = synthesize_dwi_4d(
            pve=pve,
            src_affine=t1_aff,
            src_zooms=t1_zooms,
            params=params,
            cfg=dwi_cfg,
            warp_field=warp_id,
            dti_template_path=None,
            rng=rng,
            device="cpu",
            t2_base_vol=t2_syn,
        )
        dwi_real_iqm = extract_diffusion_iqms(dwi_real, dwi_zooms, bvals=bv_real_sel, bvecs=bg_real_sel)
        dwi_syn_iqm = extract_diffusion_iqms(dwi_syn, _zooms(dwi_syn_aff), bvals=bv_syn, bvecs=bg_syn)
        dwi_real_drop = _apply_artifact_data(
            dwi_real, dwi_aff, "dwi", {"dwi_slice_dropout": 0.65}, seed=4000 + idx, bvals=bv_real_sel, bvecs=bg_real_sel
        )
        dwi_syn_drop = _apply_artifact_data(
            dwi_syn, dwi_syn_aff, "dwi", {"dwi_slice_dropout": 0.65}, seed=4000 + idx, bvals=bv_syn, bvecs=bg_syn
        )
        dwi_real_drop_iqm = extract_diffusion_iqms(dwi_real_drop, dwi_zooms, bvals=bv_real_sel, bvecs=bg_real_sel)
        dwi_syn_drop_iqm = extract_diffusion_iqms(dwi_syn_drop, _zooms(dwi_syn_aff), bvals=bv_syn, bvecs=bg_syn)

        for dom, clean_i, drop_i in [
            ("real", dwi_real_iqm, dwi_real_drop_iqm),
            ("synth_from_t1w", dwi_syn_iqm, dwi_syn_drop_iqm),
        ]:
            records.append(
                {
                    "modality": "dwi",
                    "subject": sub,
                    "domain": dom,
                    "raw_neighbor_corr": clean_i.get("raw_neighbor_corr", np.nan),
                    "b0_tsnr": clean_i.get("b0_tsnr", np.nan),
                    "dwi_contrast_ratio": clean_i.get("dwi_contrast_ratio", np.nan),
                    "gradient_table_ratio": clean_i.get("gradient_table_ratio", np.nan),
                    "raw_num_bad_slices": clean_i.get("raw_num_bad_slices", np.nan),
                    "delta_bad_slices_art": drop_i.get("raw_num_bad_slices", np.nan)
                    - clean_i.get("raw_num_bad_slices", np.nan),
                    "delta_neighbor_corr_art": drop_i.get("raw_neighbor_corr", np.nan)
                    - clean_i.get("raw_neighbor_corr", np.nan),
                }
            )
        print(f"  [ON-Harmony {idx + 1}/4] {sub} T2w + BOLD + DWI paired comparison complete.")

    # 1B: WMH 2017 paired T1w -> FLAIR (4 Utrecht subjects)
    wmh_utrecht = sorted((DATA_ROOT / "lesions" / "wmh_2017" / "training" / "Utrecht").iterdir())[:4]
    for idx, sub_dir in enumerate(wmh_utrecht):
        t1_p = sub_dir / "pre" / "T1.nii.gz"
        fl_p = sub_dir / "pre" / "FLAIR.nii.gz"
        if not (t1_p.exists() and fl_p.exists()):
            continue
        rng = np.random.default_rng(5000 + idx)
        t1_data, t1_aff, t1_zooms = canonicalize_to_ras(nib.load(str(t1_p)))
        fl_real, fl_aff, fl_zooms = canonicalize_to_ras(nib.load(str(fl_p)))
        bm = extract_brain_mask(t1_data, t1_aff, method="auto", device="cpu")
        pve = estimate_tissue_pve(t1_data, t1_aff, brain_mask_array=bm.icv_mask)
        params = sample_tissue_mri_params(rng)
        fl_syn, _ = synthesize_structural_modality(
            pve=pve,
            warped_t1=t1_data,
            warped_t2=None,
            modality="FLAIR",
            params=params,
            cfg=struct_cfg,
            rng=rng,
            device="cpu",
            affine=t1_aff,
            contrast_cfg=contrast_cfg,
            brain_mask_array=bm.icv_mask,
        )
        fl_real_iqm = extract_structural_iqms(fl_real, fl_zooms)
        fl_syn_iqm = extract_structural_iqms(fl_syn, t1_zooms)
        fl_real_mot = _apply_artifact_data(fl_real, fl_aff, "FLAIR", {"motion_3d": 0.60}, seed=6000 + idx)
        fl_syn_mot = _apply_artifact_data(fl_syn, t1_aff, "FLAIR", {"motion_3d": 0.60}, seed=6000 + idx)
        fl_real_mot_iqm = extract_structural_iqms(fl_real_mot, fl_zooms)
        fl_syn_mot_iqm = extract_structural_iqms(fl_syn_mot, t1_zooms)

        for dom, clean_i, mot_i in [
            ("real", fl_real_iqm, fl_real_mot_iqm),
            ("synth_from_t1w", fl_syn_iqm, fl_syn_mot_iqm),
        ]:
            records.append(
                {
                    "modality": "FLAIR",
                    "subject": f"Utrecht_{sub_dir.name}",
                    "domain": dom,
                    "cjv": clean_i.get("cjv", np.nan),
                    "cnr": clean_i.get("cnr", np.nan),
                    "snr_total": clean_i.get("snr_total", np.nan),
                    "snrd_total": clean_i.get("snrd_total", np.nan),
                    "efc": clean_i.get("efc", np.nan),
                    "cat_ncr": clean_i.get("cat_ncr", np.nan),
                    "delta_cjv_art": mot_i.get("cjv", np.nan) - clean_i.get("cjv", np.nan),
                    "delta_efc_art": mot_i.get("efc", np.nan) - clean_i.get("efc", np.nan),
                    "delta_snrd_rel_art": (mot_i.get("snrd_total", np.nan) - clean_i.get("snrd_total", np.nan))
                    / max(abs(clean_i.get("snrd_total", 1.0)), 1e-6),
                }
            )
    print(f"  [WMH 2017] {len(wmh_utrecht)} paired T1w -> FLAIR subjects complete.")

    df = pd.DataFrame(records)
    df.to_csv(p1_dir / "paired_modality_fidelity.tsv", sep="\t", index=False)

    summary: dict[str, Any] = {"elapsed_s": round(time.perf_counter() - t0, 2), "by_modality": {}}
    for mod in ("T2w", "FLAIR", "bold", "dwi"):
        sub_df = df[df["modality"] == mod]
        mod_sum: dict[str, Any] = {"n_paired_subjects": int(sub_df["subject"].nunique())}
        num_cols = [c for c in sub_df.columns if c not in ("modality", "subject", "domain") and sub_df[c].notna().any()]
        for dom in ("real", "synth_from_t1w"):
            d_df = sub_df[sub_df["domain"] == dom]
            mod_sum[dom] = {c: round(float(d_df[c].mean()), 4) for c in num_cols}
        # Same-sign artifact response check
        delta_cols = [c for c in num_cols if c.startswith("delta_")]
        mod_sum["artifact_direction_agreement"] = {
            c: bool(
                np.sign(mod_sum["real"][c]) == np.sign(mod_sum["synth_from_t1w"][c])
                or (abs(mod_sum["real"][c]) < 1e-4 and abs(mod_sum["synth_from_t1w"][c]) < 1e-4)
            )
            for c in delta_cols
        }
        summary["by_modality"][mod] = mod_sum
    return summary


# =============================================================================
# PART 2: Bit-Exact Zero-Disk Replay & Storage Footprint Benchmark
# =============================================================================
def run_part2_zero_disk_replay(out_dir: Path) -> dict[str, Any]:
    print("\n=== Part 2: Bit-Exact Zero-Disk Replay & Storage Footprint Benchmark (5 Modalities) ===")
    t0 = time.perf_counter()
    p2_dir = out_dir / "part2_zero_disk_replay"
    p2_cache = p2_dir / "part2_summary.json"
    if p2_cache.exists():
        print(f"  [Part 2] Reusing cached {p2_cache}")
        return dict(json.loads(p2_cache.read_text(encoding="utf-8")))
    if p2_dir.exists():
        shutil.rmtree(p2_dir)
    p2_dir.mkdir(parents=True, exist_ok=True)
    seed_bids = p2_dir / "seed_bids"

    # Stage 1 compact real multimodal subject (T1w, T2w, BOLD, DWI from ON-Harmony sub-13192; FLAIR from WMH)
    sub = "sub-13192"
    onh_base = DATA_ROOT / "on_harmony" / sub / "ses-OXF1PRI001"
    staged_specs: list[tuple[Modality, str, Path, Path | None, Path | None]] = [
        ("T1w", "anat", onh_base / "anat" / f"{sub}_ses-OXF1PRI001_T1w.nii.gz", None, None),
        ("T2w", "anat", onh_base / "anat" / f"{sub}_ses-OXF1PRI001_T2w.nii.gz", None, None),
        (
            "FLAIR",
            "anat",
            DATA_ROOT / "lesions" / "wmh_2017" / "training" / "Utrecht" / "0" / "pre" / "FLAIR.nii.gz",
            None,
            None,
        ),
        ("bold", "func", onh_base / "func" / f"{sub}_ses-OXF1PRI001_task-rest_bold.nii.gz", None, None),
        (
            "dwi",
            "dwi",
            onh_base / "dwi" / f"{sub}_ses-OXF1PRI001_dir-AP_dwi.nii.gz",
            onh_base / "dwi" / f"{sub}_ses-OXF1PRI001_dir-AP_dwi.bval",
            onh_base / "dwi" / f"{sub}_ses-OXF1PRI001_dir-AP_dwi.bvec",
        ),
    ]

    full_source_bytes: dict[str, int] = {}
    staged_scans: list[BIDSScan] = []
    for mod, dtype, src_nii, src_bval, src_bvec in staged_specs:
        full_source_bytes[mod] = int(src_nii.stat().st_size)
        dst_dir = seed_bids / "sub-01" / dtype
        dst_dir.mkdir(parents=True, exist_ok=True)
        fname = f"sub-01_task-rest_{mod}.nii.gz" if mod == "bold" else f"sub-01_{mod}.nii.gz"
        dst_nii = dst_dir / fname
        dst_bval: Path | None = None
        dst_bvec: Path | None = None
        if mod == "bold":
            img = nib.load(str(src_nii))
            data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)[..., :30]
            nib.save(nib.Nifti1Image(data, img.affine, img.header), str(dst_nii))
        elif mod == "dwi" and src_bval is not None and src_bvec is not None:
            img = nib.load(str(src_nii))
            bvals = np.loadtxt(str(src_bval)).reshape(-1)
            bvecs = np.loadtxt(str(src_bvec))
            if bvecs.shape[0] != 3:
                bvecs = bvecs.T
            b0_i = np.where(bvals < 100)[0][:2]
            b1_i = np.where((bvals >= 700) & (bvals <= 1300))[0][:14]
            sel = np.concatenate([b0_i, b1_i])
            data = np.asarray(img.get_fdata(dtype=np.float32), dtype=np.float32)[..., sel]
            nib.save(nib.Nifti1Image(data, img.affine, img.header), str(dst_nii))
            dst_bval = dst_dir / "sub-01_dwi.bval"
            dst_bvec = dst_dir / "sub-01_dwi.bvec"
            dst_bval.write_text(" ".join(f"{float(v):.1f}" for v in bvals[sel]) + "\n")
            dst_bvec.write_text("\n".join(" ".join(f"{float(x):.6f}" for x in row) for row in bvecs[:, sel]) + "\n")
        else:
            shutil.copy2(src_nii, dst_nii)

        staged_scans.append(
            BIDSScan(
                subject="sub-01",
                session=None,
                modality=mod,
                datatype=dtype,
                nifti_path=dst_nii,
                json_path=None,
                bval_path=dst_bval,
                bvec_path=dst_bvec,
                entities={"sub": "01"},
            )
        )

    catalog = load_sites_catalog("configs/sites_catalog.yaml")
    sites: list[SiteProfileConfig] = catalog[:2]

    per_mod_results: dict[str, Any] = {}
    total_nifti_bytes = 0
    total_prov_bytes = 0
    total_scans = 0
    exact_matches = 0
    max_abs_diff_global = 0.0

    for scan in staged_scans:
        mod = scan.modality
        if mod in ("T1w", "T2w", "FLAIR"):
            pool = ["motion_3d", "bias_field", "rician_noise"]
        elif mod == "bold":
            pool = ["motion_4d", "temporal_drift"]
        else:
            pool = ["eddy_currents_dwi", "dwi_slice_dropout"]

        out_disk = p2_dir / f"run_disk_{mod}"
        out_zero = p2_dir / f"run_zero_{mod}"
        cfg_disk = SimulationConfig(
            global_seed=42,
            modalities=[mod],
            sites=sites,
            sampling=SamplingPlanConfig(
                mode="combinatorial",
                include_clean_baseline=False,
                samples_per_scan_per_site=2,
                artifacts=[ArtifactSpec(name=a) for a in pool],
                min_artifacts=1,
                max_artifacts=2,
                severity_range=(0.35, 0.70),
                noise_calibration="excess_variance",
            ),
            output=OutputConfig(
                save_nifti=True,
                write_bids_metadata=True,
                extract_iqms=False,
            ),
        )
        cfg_zero = cfg_disk.model_copy(
            update={"output": OutputConfig(save_nifti=False, write_bids_metadata=False, extract_iqms=False)}
        )

        t_gen = time.perf_counter()
        res_disk = run_simulation_plan(
            bids_dir=seed_bids,
            config=cfg_disk,
            out_dir=out_disk,
            workers=1,
            device="cpu",
            scans_override=[scan],
        )
        gen_s = time.perf_counter() - t_gen

        res_zero = run_simulation_plan(
            bids_dir=seed_bids,
            config=cfg_zero,
            out_dir=out_zero,
            workers=1,
            device="cpu",
            scans_override=[scan],
        )

        # Measure bytes on disk vs zero-disk provenance bytes
        disk_niftis = sorted(out_disk.rglob("*.nii.gz"))
        nifti_bytes = sum(int(p.stat().st_size) for p in disk_niftis)
        prov_bytes = int(res_zero.manifest_path.stat().st_size) + int(
            (out_zero / "simulation_config_resolved.yaml").stat().st_size
        )
        total_nifti_bytes += nifti_bytes
        total_prov_bytes += prov_bytes

        df_disk = pd.read_csv(res_disk.manifest_path, sep="\t", dtype={"scan_id": str})
        replay_times: list[float] = []
        mod_matches = 0
        mod_max_diff = 0.0
        for _, row in df_disk.iterrows():
            sid = str(row["scan_id"])
            disk_nii = out_disk / str(row["nifti_path"])
            orig_arr = np.asarray(nib.load(str(disk_nii)).get_fdata(dtype=np.float32), dtype=np.float32)
            orig_hash = _sha256_array(orig_arr)

            tr0 = time.perf_counter()
            rep = replay_scan(
                manifest_path=res_zero.manifest_path,
                scan_id=sid,
                config_path=out_zero / "simulation_config_resolved.yaml",
                device="cpu",
            )
            replay_times.append(time.perf_counter() - tr0)
            rep_arr = np.asarray(rep.data, dtype=np.float32)
            rep_hash = _sha256_array(rep_arr)
            diff = float(np.max(np.abs(orig_arr - rep_arr)))
            mod_max_diff = max(mod_max_diff, diff)
            max_abs_diff_global = max(max_abs_diff_global, diff)
            total_scans += 1
            if orig_hash == rep_hash and diff == 0.0:
                mod_matches += 1
                exact_matches += 1

        n_m = len(df_disk)
        per_mod_results[mod] = {
            "n_scans": n_m,
            "bit_exact_matches": mod_matches,
            "bit_exact_rate": round(mod_matches / max(n_m, 1), 4),
            "max_abs_voxel_diff": mod_max_diff,
            "nifti_bytes_total": nifti_bytes,
            "nifti_mb_per_scan": round(nifti_bytes / max(n_m, 1) / (1024**2), 3),
            "full_untrimmed_source_mb": round(full_source_bytes[mod] / (1024**2), 2),
            "provenance_bytes_total": prov_bytes,
            "provenance_bytes_per_scan": round(prov_bytes / max(n_m, 1), 1),
            "storage_compression_ratio": round(nifti_bytes / max(prov_bytes, 1), 1),
            "median_replay_s": round(float(np.median(replay_times)), 3),
            "generate_s_total": round(gen_s, 3),
        }
        print(
            f"  [{mod:5s}] {mod_matches}/{n_m} SHA-256 bit-exact | "
            f"max_diff={mod_max_diff:.1e} | compression={per_mod_results[mod]['storage_compression_ratio']:.0f}x | "
            f"replay={per_mod_results[mod]['median_replay_s']:.2f}s/scan"
        )

    # Extrapolate 1,000-scan multimodal cohort (using real full-size ON-Harmony/WMH scans)
    avg_full_mb = float(np.mean([full_source_bytes[m] for m in full_source_bytes])) / (1024**2)
    extrap_1000_nifti_gb = round(1000.0 * avg_full_mb / 1024.0, 2)
    # 1,000 rows in manifest (~1.2 KB/row) + 1 resolved YAML (~6 KB)
    avg_row_bytes = float(total_prov_bytes) / max(total_scans, 1)
    extrap_1000_prov_mb = round((1000.0 * min(avg_row_bytes, 1500.0) + 6000.0) / (1024**2), 3)

    out_p2 = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "total_scans_verified": total_scans,
        "total_bit_exact_matches": exact_matches,
        "global_bit_exact_rate": round(exact_matches / max(total_scans, 1), 4),
        "global_max_abs_voxel_diff": max_abs_diff_global,
        "total_nifti_mb": round(total_nifti_bytes / (1024**2), 2),
        "total_provenance_kb": round(total_prov_bytes / 1024.0, 2),
        "overall_compression_ratio": round(total_nifti_bytes / max(total_prov_bytes, 1), 1),
        "extrapolated_1000_scan_multimodal_cohort": {
            "nifti_gb": extrap_1000_nifti_gb,
            "provenance_mb": extrap_1000_prov_mb,
            "compression_ratio": round((extrap_1000_nifti_gb * 1024.0) / max(extrap_1000_prov_mb, 1e-6), 1),
        },
        "by_modality": per_mod_results,
    }
    p2_cache.write_text(json.dumps(out_p2, indent=2), encoding="utf-8")
    return out_p2


# =============================================================================
# PART 3: Q_rel_pct Small-N Stability & Unsupervised Contamination Curve
# =============================================================================
def run_part3_qrel_small_n_and_contamination(out_dir: Path) -> dict[str, Any]:
    print("\n=== Part 3: Q_rel_pct Small-N Stability & Contamination Robustness Curve ===")
    t0 = time.perf_counter()
    ixi = _strip_prefix(pd.read_csv(BENCH_OUT / "09a_stage4_ixi_lifespan_covariates/ixi_features.tsv", sep="\t"))
    ramps = _strip_prefix(pd.read_csv(BENCH_OUT / "10f_scanner_invariant_quality_index/part_e_injected_ramps.tsv", sep="\t"))

    # Use Guys & HH (largest IXI sites, n~319 & n~185) + severe/moderate injected artifacts on those sites
    ixi["sex_num"] = (ixi["sex"].astype(str).str.upper().str.startswith("F")).astype(float)
    ramps_art = ramps[ramps["severity"] >= 0.60].copy()
    if "sex_num" not in ramps_art.columns:
        ramps_art["sex_num"] = 0.5
    if "age" not in ramps_art.columns:
        ramps_art["age"] = float(ixi["age"].median())

    feat_cols = [
        c
        for c in (
            "cjv",
            "cnr",
            "cat_ncr",
            "cat_icr",
            "rpve_wm",
            "rpve_gm",
            "rpve_csf",
            "wm2max",
            "gibbs_ringing_index",
            "laplacian_var",
            "tenengrad",
            "high_freq_energy_ratio",
            "kspace_spike_ratio",
            "gsr_x",
            "gsr_y",
            "snr_total",
            "snr_wm",
            "snrd_total",
            "efc",
            "fber",
            "qi1",
            "qi2",
            "inu_med",
            "inu_range",
            "fwhm_avg",
        )
        if c in ixi.columns and c in ramps_art.columns
    ]

    # Focus on Guys_Philips_1.5T (n=319) so n_site up to 100 leaves >200 held-out clean scans
    guys_clean = ixi[ixi["site"] == "Guys_Philips_1.5T"].dropna(subset=feat_cols + ["age", "sex_num"]).reset_index(drop=True)
    guys_art = ramps_art[ramps_art["site"] == "Guys_Philips_1.5T"].dropna(subset=feat_cols).reset_index(drop=True)

    rng = np.random.default_rng(2026)
    n_grid = [5, 8, 10, 12, 15, 20, 30, 50, 100]
    n_boot = 25
    small_n_curve: dict[str, Any] = {}

    for n_s in n_grid:
        aucs_pct: list[float] = []
        aucs_z: list[float] = []
        fpr10s: list[float] = []
        fpr05s: list[float] = []
        for _ in range(n_boot):
            idx_tr = rng.choice(len(guys_clean), size=n_s, replace=False)
            mask_te = np.ones(len(guys_clean), dtype=bool)
            mask_te[idx_tr] = False
            tr_df = guys_clean.iloc[idx_tr].copy()
            te_clean = guys_clean.iloc[mask_te].copy()

            cal = SiteRelativeQualityCalibrator(min_site_n=5).fit(
                tr_df, feature_cols=feat_cols, site_col="site", covar_cols=["age", "sex_num"]
            )
            sc_clean = cal.transform(te_clean, site_col="site")
            sc_art = cal.transform(guys_art, site_col="site")

            y = np.concatenate([np.zeros(len(sc_clean)), np.ones(len(sc_art))])
            pct_scores = np.concatenate([sc_clean["q_rel_pct"].to_numpy(), sc_art["q_rel_pct"].to_numpy()])
            z_scores = np.concatenate([sc_clean["z_rel"].to_numpy(), sc_art["z_rel"].to_numpy()])
            aucs_pct.append(_safe_auc(y, -pct_scores))
            aucs_z.append(_safe_auc(y, -z_scores))
            fpr10s.append(float(np.mean(sc_clean["q_rel_pct"].to_numpy() < 10.0)))
            fpr05s.append(float(np.mean(sc_clean["q_rel_pct"].to_numpy() < 5.0)))

        small_n_curve[str(n_s)] = {
            "n_site": n_s,
            "q_rel_pct_auc_mean": round(float(np.nanmean(aucs_pct)), 4),
            "q_rel_pct_auc_sd": round(float(np.nanstd(aucs_pct)), 4),
            "z_rel_auc_mean": round(float(np.nanmean(aucs_z)), 4),
            "clean_fpr_at_p10_mean": round(float(np.nanmean(fpr10s)), 4),
            "clean_fpr_at_p10_sd": round(float(np.nanstd(fpr10s)), 4),
            "clean_fpr_at_p05_mean": round(float(np.nanmean(fpr05s)), 4),
        }
        print(
            f"  [IXI Guys n={n_s:3d}] Q_rel_pct AUC={small_n_curve[str(n_s)]['q_rel_pct_auc_mean']:.3f} "
            f"(±{small_n_curve[str(n_s)]['q_rel_pct_auc_sd']:.3f}) | "
            f"FPR@10%={small_n_curve[str(n_s)]['clean_fpr_at_p10_mean']:.3f}"
        )

    # 3B: Unsupervised Contamination Robustness on real ABIDE-I large sites (real human fail scans!)
    abide = _strip_prefix(pd.read_csv(BENCH_OUT / "09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv", sep="\t"))
    ab_feats = [c for c in feat_cols if c in abide.columns]
    # Pick NYU (n=184, 34 fails) & UM_1 (n=110) — large real sites with plenty of real pass + real fail scans
    contam_rates = [0.0, 0.10, 0.20, 0.30]
    contam_results: dict[str, Any] = {}
    for n_fit in (15, 30):
        contam_results[f"n_site_{n_fit}"] = {}
        for cr in contam_rates:
            aucs_ixi: list[float] = []
            fpr_ixi: list[float] = []
            aucs_abide: list[float] = []
            n_bad = int(round(n_fit * cr))
            n_good = n_fit - n_bad
            for _ in range(n_boot):
                # IXI Guys + injected artifacts
                g_idx = rng.choice(len(guys_clean), size=n_good, replace=False)
                g_te_mask = np.ones(len(guys_clean), dtype=bool)
                g_te_mask[g_idx] = False
                if n_bad > 0:
                    b_idx = rng.choice(len(guys_art), size=min(n_bad, len(guys_art) // 2), replace=False)
                    b_te_mask = np.ones(len(guys_art), dtype=bool)
                    b_te_mask[b_idx] = False
                    tr_df = pd.concat([guys_clean.iloc[g_idx], guys_art.iloc[b_idx]], ignore_index=True)
                    te_art = guys_art.iloc[b_te_mask]
                else:
                    tr_df = guys_clean.iloc[g_idx].copy()
                    te_art = guys_art
                te_clean = guys_clean.iloc[g_te_mask]
                cal = SiteRelativeQualityCalibrator(min_site_n=5).fit(tr_df, feature_cols=feat_cols, site_col="site")
                sc_c = cal.transform(te_clean, site_col="site")
                sc_a = cal.transform(te_art, site_col="site")
                y = np.concatenate([np.zeros(len(sc_c)), np.ones(len(sc_a))])
                s = np.concatenate([sc_c["q_rel_pct"].to_numpy(), sc_a["q_rel_pct"].to_numpy()])
                aucs_ixi.append(_safe_auc(y, -s))
                fpr_ixi.append(float(np.mean(sc_c["q_rel_pct"].to_numpy() < 10.0)))

                # Real ABIDE NYU human-rated pass vs fail
                nyu = abide[abide["site"] == "NYU"].dropna(subset=ab_feats + ["human_fail"])
                nyu_pass = nyu[nyu["human_fail"] == 0].reset_index(drop=True)
                nyu_fail = nyu[nyu["human_fail"] == 1].reset_index(drop=True)
                if len(nyu_pass) > n_good + 10 and len(nyu_fail) > n_bad + 5:
                    p_tr = rng.choice(len(nyu_pass), size=n_good, replace=False)
                    p_te = np.setdiff1d(np.arange(len(nyu_pass)), p_tr)
                    if n_bad > 0:
                        f_tr = rng.choice(len(nyu_fail), size=n_bad, replace=False)
                        f_te = np.setdiff1d(np.arange(len(nyu_fail)), f_tr)
                        tr_ab = pd.concat([nyu_pass.iloc[p_tr], nyu_fail.iloc[f_tr]], ignore_index=True)
                        te_ab_f = nyu_fail.iloc[f_te]
                    else:
                        tr_ab = nyu_pass.iloc[p_tr].copy()
                        te_ab_f = nyu_fail
                    te_ab_p = nyu_pass.iloc[p_te]
                    cal_ab = SiteRelativeQualityCalibrator(min_site_n=5).fit(tr_ab, feature_cols=ab_feats, site_col="site")
                    sp = cal_ab.transform(te_ab_p, site_col="site")
                    sf = cal_ab.transform(te_ab_f, site_col="site")
                    yab = np.concatenate([np.zeros(len(sp)), np.ones(len(sf))])
                    sab = np.concatenate([sp["q_rel_pct"].to_numpy(), sf["q_rel_pct"].to_numpy()])
                    aucs_abide.append(_safe_auc(yab, -sab))

            key = f"contam_{int(cr * 100)}pct"
            contam_results[f"n_site_{n_fit}"][key] = {
                "contamination_rate": cr,
                "ixi_injected_auc_mean": round(float(np.nanmean(aucs_ixi)), 4),
                "ixi_clean_fpr_at_p10": round(float(np.nanmean(fpr_ixi)), 4),
                "abide_nyu_real_fail_auc_mean": round(float(np.nanmean(aucs_abide)), 4),
            }
            print(
                f"  [Contam n={n_fit} rate={int(cr * 100):2d}%] IXI AUC={contam_results[f'n_site_{n_fit}'][key]['ixi_injected_auc_mean']:.3f} | "
                f"ABIDE NYU real-fail AUC={contam_results[f'n_site_{n_fit}'][key]['abide_nyu_real_fail_auc_mean']:.3f}"
            )

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_features_used": len(feat_cols),
        "small_n_curve_ixi_guys": small_n_curve,
        "contamination_robustness": contam_results,
    }


# =============================================================================
# PART 4: Multimodal (BOLD & DWI) Dual-Index (Q_abs, Q_rel_pct) Proof-of-Concept
# =============================================================================
def run_part4_multimodal_dual_index(out_dir: Path) -> dict[str, Any]:
    print("\n=== Part 4: Multimodal (BOLD & DWI) Dual-Index (Q_abs, Q_rel_pct) Proof-of-Concept ===")
    t0 = time.perf_counter()

    # 4A: BOLD on SRPBS (n=405 real runs across 12 scanners) anchored to external MRIQC group_bold.tsv
    srpbs_g = _strip_prefix(pd.read_csv(BENCH_OUT / "09d_stage4_new_iqm_real_validation/srpbs_bold_new_iqms.tsv", sep="\t"))
    srpbs_m = pd.read_csv(DATA_ROOT / "srpbs/SRPBS_TS/QC/group_bold.tsv", sep="\t")
    bold_df = srpbs_g.merge(
        srpbs_m[["bids_name", "fd_mean", "dvars_std", "tsnr"]].rename(
            columns={"fd_mean": "mriqc_fd_mean", "dvars_std": "mriqc_dvars_std", "tsnr": "mriqc_tsnr"}
        ),
        left_on="scan_id",
        right_on="bids_name",
        how="inner",
    )
    # External MRIQC-defined high-motion / degraded target (top 20% external FD or DVARS > 1.25)
    fd_cut = float(np.nanpercentile(bold_df["mriqc_fd_mean"], 80.0))
    bold_df["ext_fail"] = ((bold_df["mriqc_fd_mean"] >= fd_cut) | (bold_df["mriqc_dvars_std"] >= 1.25)).astype(int)

    bold_t1 = [c for c in BOLD_TIER1_SELF_NORMALIZED if c in bold_df.columns]
    bold_all = [
        c
        for c in (
            *bold_t1,
            "snr",
            "efc",
            "fber",
            "fwhm_avg",
            "tsnr",
            "sfnr",
            "pct_fluctuation",
            "pct_drift",
        )
        if c in bold_df.columns
    ]
    bold_df = bold_df.dropna(subset=bold_all + ["ext_fail", "site_id"]).reset_index(drop=True)

    # Strictly unseen-site LOSO across 12 SRPBS scanners
    sites_bold = sorted(bold_df["site_id"].unique())
    oof_qabs = np.full(len(bold_df), np.nan)
    oof_raw_all = np.full(len(bold_df), np.nan)
    for hold_site in sites_bold:
        tr = bold_df[bold_df["site_id"] != hold_site]
        te_mask = (bold_df["site_id"] == hold_site).to_numpy()
        te = bold_df.loc[te_mask]
        if tr["ext_fail"].nunique() < 2:
            continue
        m_qabs = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0).fit(
            df=tr,
            feature_cols=bold_t1,
            y_fail=tr["ext_fail"].to_numpy(),
            clean_ref_df=tr[tr["ext_fail"] == 0],
            clean_site_col="site_id",
        )
        oof_qabs[te_mask] = m_qabs.predict_q_abs(te)

        m_raw = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0).fit(
            df=tr,
            feature_cols=bold_all,
            y_fail=tr["ext_fail"].to_numpy(),
            clean_ref_df=tr[tr["ext_fail"] == 0],
            clean_site_col="site_id",
        )
        oof_raw_all[te_mask] = m_raw.predict_q_abs(te)

    # Unsupervised Q_rel per SRPBS scanner (all 12 scanners have >=18 runs)
    cal_bold = SiteRelativeQualityCalibrator(min_site_n=8).fit(bold_df, feature_cols=bold_all, site_col="site_id")
    bold_rel = cal_bold.transform(bold_df, site_col="site_id")

    # Oracle ComBat on BOLD IQMs
    bold_cb_df = harmonize_combat(bold_df, feature_cols=bold_all, site_col="site_id")
    oof_cb = np.full(len(bold_df), np.nan)
    for hold_site in sites_bold:
        tr = bold_cb_df[bold_cb_df["site_id"] != hold_site]
        te_mask = (bold_cb_df["site_id"] == hold_site).to_numpy()
        if tr["ext_fail"].nunique() < 2:
            continue
        sc = StandardScaler().fit(tr[bold_all].to_numpy(dtype=float))
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(
            sc.transform(tr[bold_all].to_numpy(dtype=float)), tr["ext_fail"].to_numpy()
        )
        oof_cb[te_mask] = clf.predict_proba(sc.transform(bold_cb_df.loc[te_mask, bold_all].to_numpy(dtype=float)))[:, 1]

    # Whole-site BOLD degradation stress test: degrade one entire scanner's motion/DVARS (+2.5 SD)
    bold_stress = bold_df.copy()
    target_site = sites_bold[0]
    is_deg_site = (bold_stress["site_id"] == target_site).to_numpy()
    for col, sign in [("fd_mean", +1.0), ("dvars_std", +1.0), ("dvars_vstd", +1.0), ("tsnr", -1.0), ("gsr_y", +1.0)]:
        if col in bold_stress.columns:
            sd = float(np.nanstd(bold_stress[col]))
            bold_stress.loc[is_deg_site, col] = bold_stress.loc[is_deg_site, col] + sign * 2.5 * sd
    m_bold_full = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0).fit(
        df=bold_df[bold_df["site_id"] != target_site],
        feature_cols=bold_t1,
        y_fail=bold_df.loc[bold_df["site_id"] != target_site, "ext_fail"].to_numpy(),
        clean_ref_df=bold_df[(bold_df["site_id"] != target_site) & (bold_df["ext_fail"] == 0)],
        clean_site_col="site_id",
    )
    qabs_stress = m_bold_full.predict_q_abs(bold_stress)
    qrel_stress = (
        SiteRelativeQualityCalibrator(min_site_n=8)
        .fit(bold_stress, feature_cols=bold_all, site_col="site_id")
        .transform(bold_stress, site_col="site_id")
    )
    cb_stress_df = harmonize_combat(bold_stress, feature_cols=bold_all, site_col="site_id")
    X_cb_stress = cb_stress_df[bold_all].to_numpy(dtype=float)
    # Score whole-site detection via simple mean directional z on ComBat IQMs
    cb_score = np.mean((X_cb_stress - np.mean(X_cb_stress, axis=0)) / (np.std(X_cb_stress, axis=0) + 1e-6), axis=1)

    top_fail_idx = int(np.nanargmax(bold_df["mriqc_fd_mean"].to_numpy()))
    bold_summary = {
        "n_runs": int(len(bold_df)),
        "n_scanners": len(sites_bold),
        "n_tier1_features": len(bold_t1),
        "n_all_features": len(bold_all),
        "external_fail_count": int(bold_df["ext_fail"].sum()),
        "loso_unseen_site_auc": {
            "raw_all_bold": round(_safe_auc(bold_df["ext_fail"].to_numpy(), -oof_raw_all), 4),
            "combat_bold_oracle": round(_safe_auc(bold_df["ext_fail"].to_numpy(), oof_cb), 4),
            "q_abs_bold_tier1": round(_safe_auc(bold_df["ext_fail"].to_numpy(), -oof_qabs), 4),
            "q_rel_pct_unsupervised": round(_safe_auc(bold_df["ext_fail"].to_numpy(), -bold_rel["q_rel_pct"].to_numpy()), 4),
            "q_rel_dir_z_unsupervised": round(_safe_auc(bold_df["ext_fail"].to_numpy(), -bold_rel["z_rel"].to_numpy()), 4),
        },
        "clean_site_eta2": {
            "raw_all_bold": round(_eta2(oof_raw_all[bold_df["ext_fail"] == 0], bold_df.loc[bold_df["ext_fail"] == 0, "site_id"].to_numpy()), 4),
            "q_abs_bold_tier1": round(_eta2(oof_qabs[bold_df["ext_fail"] == 0], bold_df.loc[bold_df["ext_fail"] == 0, "site_id"].to_numpy()), 4),
        },
        "whole_site_degradation_auc": {
            "q_abs_bold_tier1": round(_safe_auc(is_deg_site.astype(int), -qabs_stress), 4),
            "q_rel_pct": round(_safe_auc(is_deg_site.astype(int), -qrel_stress["q_rel_pct"].to_numpy()), 4),
            "combat_iqms": round(_safe_auc(is_deg_site.astype(int), cb_score), 4),
        },
        "example_high_motion_run": {
            "scan_id": str(bold_df.loc[top_fail_idx, "scan_id"]),
            "mriqc_fd_mean": round(float(bold_df.loc[top_fail_idx, "mriqc_fd_mean"]), 4),
            "q_abs": round(float(oof_qabs[top_fail_idx]), 2),
            "q_rel_pct": round(float(bold_rel.loc[top_fail_idx, "q_rel_pct"]), 3),
            "top3_culprits": str(bold_rel.loc[top_fail_idx, "top3_culprits"]),
        },
    }
    print(
        f"  [BOLD SRPBS n={len(bold_df)}] LOSO Q_abs AUC={bold_summary['loso_unseen_site_auc']['q_abs_bold_tier1']:.3f} "
        f"(Raw={bold_summary['loso_unseen_site_auc']['raw_all_bold']:.3f}) | "
        f"Whole-site Q_abs={bold_summary['whole_site_degradation_auc']['q_abs_bold_tier1']:.3f} vs "
        f"Q_rel={bold_summary['whole_site_degradation_auc']['q_rel_pct']:.3f}"
    )

    # 4B: DWI on SPINS (n=30, 6 scanners, QSIPrep + FSL eddy ground truth) + ON-Harmony (n=165, 8 scanners)
    spins_new = _strip_prefix(pd.read_csv(BENCH_OUT / "09d_stage4_new_iqm_real_validation/spins_dwi_new_iqms.tsv", sep="\t"))
    spins_qsi = pd.read_csv(BENCH_OUT / "04e_spins_qsiprep_dwi_alignment/spins_qsiprep_merged.tsv", sep="\t")
    qsi_cols = [c for c in ("scan_id", "qsi_raw_neighbor_corr", "eddy_qc_snr_b0", "eddy_qc_cnr_avg", "eddy_qc_mot_rel_rms") if c in spins_qsi.columns]
    spins_df = spins_new.merge(spins_qsi[qsi_cols], on="scan_id", how="left")
    onh_dwi = _strip_prefix(pd.read_csv(BENCH_OUT / "03a_empirical_site_variance/on_harmony_dwi_iqms.tsv", sep="\t"))

    dwi_t1_spins = [c for c in DWI_TIER1_SELF_NORMALIZED if c in spins_df.columns]
    dwi_all_spins = [
        c
        for c in (
            *dwi_t1_spins,
            "b0_tsnr",
            "snr_shell_high_wb",
            "dwi_contrast_ratio",
            "raw_b0_snr",
            "efc_b0",
            "gsr_x_b0",
            "gsr_y_b0",
            "mean_fd",
        )
        if c in spins_df.columns
    ]

    # Fit unsupervised Q_rel on clean SPINS (pool by vendor so each group has n>=10) + ON-Harmony (n=165, 8 scanners)
    cal_spins = SiteRelativeQualityCalibrator(min_site_n=6).fit(spins_df, feature_cols=dwi_all_spins, site_col="vendor")
    sc_spins_clean = cal_spins.transform(spins_df, site_col="vendor")

    # Stress-test 1: Real .bvec axis flip on 6 SPINS scans (real physical gradient_table_ratio jump 1.0 -> 1.85)
    # Plus Stress-test 2: Real DWI slice dropout (s=0.65) on 6 SPINS scans for multivariate Q_rel_pct
    flipped_rows: list[dict[str, Any]] = []
    dropout_rows: list[dict[str, Any]] = []
    tmp_dwi_dir = out_dir / "part4_dwi_tmp"
    tmp_dwi_dir.mkdir(parents=True, exist_ok=True)
    for idx_sp, (_, row) in enumerate(spins_df.head(6).iterrows()):
        nii_p = Path(str(row["nifti_path"]))
        bval_p = nii_p.with_suffix("").with_suffix(".bval")
        bvec_p = nii_p.with_suffix("").with_suffix(".bvec")
        if not (nii_p.exists() and bval_p.exists() and bvec_p.exists()):
            continue
        data, aff, zooms, ornt_tf = canonicalize_to_ras_with_transform(nib.load(str(nii_p)))
        bv = np.loadtxt(str(bval_p)).reshape(-1)
        bg = np.loadtxt(str(bvec_p))
        if bg.shape[0] != 3:
            bg = bg.T
        bg_ras = reorient_bvecs_to_ras(bg, ornt_tf)
        bg_flip = bg_ras.copy()
        bg_flip[0, :] *= -1.0
        iqm_f = extract_diffusion_iqms(data, zooms, bvals=bv, bvecs=bg_flip)
        iqm_f["scan_id"] = str(row["scan_id"]) + "_bvecFlipX"
        iqm_f["vendor"] = str(row["vendor"])
        flipped_rows.append(iqm_f)

        scan_d = BIDSScan(
            subject="sub-01",
            session=None,
            modality="dwi",
            datatype="dwi",
            nifti_path=nii_p,
            json_path=None,
            bval_path=bval_p,
            bvec_path=bvec_p,
            entities={"sub": "01"},
        )
        rec_d = ScanRecipe(
            recipe_id=f"p4_dwi_drop_{idx_sp}",
            scan=scan_d,
            site=SiteProfileConfig(site_id="NativeSite", passthrough=True),
            artifacts=[PlannedArtifact(name="dwi_slice_dropout", severity=0.65)],
            seed=8100 + idx_sp,
            site_seed=8100 + idx_sp,
            target_artifact="dwi_slice_dropout",
            dose_step=1,
            dose_level=0.65,
        )
        ex_d = execute_recipe(rec_d, noise_calibration="excess_variance", device="cpu")
        iqm_drop = extract_diffusion_iqms(np.asarray(ex_d.ctx.data, dtype=np.float32), zooms, bvals=bv, bvecs=bg_ras)
        iqm_drop["scan_id"] = str(row["scan_id"]) + "_sliceDrop"
        iqm_drop["vendor"] = str(row["vendor"])
        dropout_rows.append(iqm_drop)
    flipped_df = pd.DataFrame(flipped_rows)
    dropout_df = pd.DataFrame(dropout_rows)
    sc_spins_flip = cal_spins.transform(flipped_df, site_col="vendor")
    sc_spins_drop = cal_spins.transform(dropout_df, site_col="vendor")

    # Stress-test 2: Real ON-Harmony DWI (n=165 across 8 scanners) + real slice-dropout / coherence drop
    onh_dwi_feats = [
        c
        for c in (
            "raw_neighbor_corr",
            "raw_num_bad_slices",
            "raw_coherence_index",
            "dwi_contrast_ratio",
            "fixel_coherence",
            "gradient_table_ratio",
            "b0_tsnr",
            "snr_shell_high_wb",
            "mppca_sigma",
            "raw_b0_snr",
            "snr_shell_high",
            "piesno_sigma",
            "spikes_ppm",
            "efc_b0",
            "gsr_x_b0",
            "gsr_y_b0",
        )
        if c in onh_dwi.columns
    ]
    onh_dwi_clean = onh_dwi.dropna(subset=onh_dwi_feats + ["site_id"]).reset_index(drop=True)
    cal_onh_dwi = SiteRelativeQualityCalibrator(min_site_n=8).fit(onh_dwi_clean, feature_cols=onh_dwi_feats, site_col="site_id")
    sc_onh_clean = cal_onh_dwi.transform(onh_dwi_clean, site_col="site_id")
    # Real slice-dropout outliers on ON-Harmony: scans with raw_num_bad_slices > 0 vs 0
    has_bad = (onh_dwi_clean["raw_num_bad_slices"].to_numpy() > 0).astype(int)
    onh_bad_auc = _safe_auc(has_bad, -sc_onh_clean["q_rel_pct"].to_numpy()) if len(np.unique(has_bad)) == 2 else float("nan")

    y_flip = np.concatenate([np.zeros(len(sc_spins_clean)), np.ones(len(sc_spins_flip))])
    s_flip = np.concatenate([sc_spins_clean["q_rel_pct"].to_numpy(), sc_spins_flip["q_rel_pct"].to_numpy()])
    gtr_flip = np.concatenate([spins_df["gradient_table_ratio"].to_numpy(), flipped_df["gradient_table_ratio"].to_numpy()])
    y_drop = np.concatenate([np.zeros(len(sc_spins_clean)), np.ones(len(sc_spins_drop))])
    s_drop = np.concatenate([sc_spins_clean["q_rel_pct"].to_numpy(), sc_spins_drop["q_rel_pct"].to_numpy()])
    dwi_summary = {
        "spins_n_clean": int(len(spins_df)),
        "spins_n_bvec_flipped_real": int(len(flipped_df)),
        "spins_n_slice_dropout": int(len(dropout_df)),
        "spins_dwi_features": dwi_all_spins,
        "bvec_flip_detection_auc_tier1_gtr": round(_safe_auc(y_flip, gtr_flip), 4),
        "bvec_flip_detection_auc_q_rel_pct": round(_safe_auc(y_flip, -s_flip), 4),
        "bvec_flip_clean_gtr_median": round(float(np.nanmedian(spins_df["gradient_table_ratio"])), 4),
        "bvec_flip_corrupted_gtr_median": round(float(np.nanmedian(flipped_df["gradient_table_ratio"])), 4),
        "slice_dropout_detection_auc_q_rel_pct": round(_safe_auc(y_drop, -s_drop), 4),
        "slice_dropout_clean_q_rel_pct_median": round(float(np.nanmedian(sc_spins_clean["q_rel_pct"])), 2),
        "slice_dropout_corrupted_q_rel_pct_median": round(float(np.nanmedian(sc_spins_drop["q_rel_pct"])), 4),
        "slice_dropout_example_culprits": str(sc_spins_drop.iloc[0]["top3_culprits"]) if len(sc_spins_drop) > 0 else "",
        "bvec_flip_example_culprits": str(sc_spins_flip.iloc[0]["top3_culprits"]) if len(sc_spins_flip) > 0 else "",
        "spins_b0_tsnr_vs_qsiprep_eddy_snr_rho": round(
            _safe_spearman(spins_df["b0_tsnr"].to_numpy(), spins_df["eddy_qc_snr_b0"].to_numpy()), 4
        )
        if "eddy_qc_snr_b0" in spins_df.columns
        else None,
        "on_harmony_dwi_n_scans": int(len(onh_dwi_clean)),
        "on_harmony_dwi_n_scanners": int(onh_dwi_clean["site_id"].nunique()),
        "on_harmony_clean_q_rel_pct_median": round(float(np.nanmedian(sc_onh_clean["q_rel_pct"])), 2),
        "on_harmony_real_bad_slice_auc": round(onh_bad_auc, 4) if np.isfinite(onh_bad_auc) else None,
    }
    print(
        f"  [DWI SPINS n={len(spins_df)}] bvec-flip Tier-1 GTR AUC={dwi_summary['bvec_flip_detection_auc_tier1_gtr']:.3f} | "
        f"slice-dropout Q_rel_pct AUC={dwi_summary['slice_dropout_detection_auc_q_rel_pct']:.3f} | "
        f"culprits={dwi_summary['slice_dropout_example_culprits']}"
    )

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "bold_srpbs": bold_summary,
        "dwi_spins_and_on_harmony": dwi_summary,
    }


# =============================================================================
# PART 5: Q_abs Minimum-N_sites Learning Curve & Real 17-Site Quality Ranking
# =============================================================================
def run_part5_qabs_nsites_and_real_site_ranking(out_dir: Path) -> dict[str, Any]:
    print("\n=== Part 5: Q_abs Minimum-N_sites Learning Curve & Real 17-Site ABIDE Ranking ===")
    t0 = time.perf_counter()
    abide = _strip_prefix(pd.read_csv(BENCH_OUT / "09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv", sep="\t"))
    ixi = _strip_prefix(pd.read_csv(BENCH_OUT / "09a_stage4_ixi_lifespan_covariates/ixi_features.tsv", sep="\t"))
    mrart = _strip_prefix(pd.read_csv(BENCH_OUT / "09d_stage4_new_iqm_real_validation/mrart_t1w_new_iqms.tsv", sep="\t"))
    mrart_scores = pd.read_csv(DATA_ROOT / "mrart/derivatives/scores.tsv", sep="\t")
    if "score" in mrart.columns and "mrart_score" not in mrart.columns:
        mrart = mrart.rename(columns={"score": "mrart_score"})
    elif "mrart_score" not in mrart.columns and "bids_name" in mrart_scores.columns:
        key = "scan_id" if "scan_id" in mrart.columns else "bids_name"
        mrart = mrart.merge(mrart_scores[["bids_name", "score"]], left_on=key, right_on="bids_name", how="left")
        mrart = mrart.rename(columns={"score": "mrart_score"})

    model_def = load_default_t1w_q_abs_model()
    t1_feats = [c for c in model_def.feature_cols if c in abide.columns and c in ixi.columns and c in mrart.columns]
    abide = abide.dropna(subset=t1_feats + ["human_fail", "site"]).reset_index(drop=True)
    ixi = ixi.dropna(subset=t1_feats + ["site"]).reset_index(drop=True)
    mrart = mrart.dropna(subset=t1_feats + ["mrart_score"]).reset_index(drop=True)
    mrart_y13 = (mrart["mrart_score"] == 3).astype(int).to_numpy()
    mrart_m13 = mrart["mrart_score"].isin([1, 3]).to_numpy()

    all_sites = sorted(abide["site"].unique())
    rng = np.random.default_rng(777)
    nsite_grid = [2, 3, 4, 6, 8, 10, 12, 16]
    nsite_curve: dict[str, Any] = {}

    for ns in nsite_grid:
        ab_aucs: list[float] = []
        ixi_etas: list[float] = []
        mrart_aucs: list[float] = []
        n_draws = 17 if ns == 16 else 20
        for d_i in range(n_draws):
            if ns == 16:
                hold = [all_sites[d_i]]
                tr_sites = [s for s in all_sites if s != hold[0]]
            else:
                tr_sites = list(rng.choice(all_sites, size=ns, replace=False))
                hold = [s for s in all_sites if s not in tr_sites]
            tr_df = abide[abide["site"].isin(tr_sites)]
            te_df = abide[abide["site"].isin(hold)]
            if tr_df["human_fail"].nunique() < 2 or te_df["human_fail"].nunique() < 2:
                continue
            m = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0).fit(
                df=tr_df,
                feature_cols=t1_feats,
                y_fail=tr_df["human_fail"].to_numpy(),
                clean_ref_df=tr_df[tr_df["human_fail"] == 0],
                clean_site_col="site",
            )
            ab_aucs.append(_safe_auc(te_df["human_fail"].to_numpy(), -m.predict_q_abs(te_df)))
            ixi_etas.append(_eta2(m.predict_q_abs(ixi), ixi["site"].to_numpy()))
            mrart_aucs.append(_safe_auc(mrart_y13[mrart_m13], -m.predict_q_abs(mrart.loc[mrart_m13])))

        nsite_curve[str(ns)] = {
            "n_train_sites": ns,
            "abide_unseen_site_auc_mean": round(float(np.nanmean(ab_aucs)), 4),
            "abide_unseen_site_auc_sd": round(float(np.nanstd(ab_aucs)), 4),
            "ixi_unseen_3vendor_eta2_mean": round(float(np.nanmean(ixi_etas)), 4),
            "ixi_unseen_3vendor_eta2_sd": round(float(np.nanstd(ixi_etas)), 4),
            "mrart_zeroshot_1vs3_auc_mean": round(float(np.nanmean(mrart_aucs)), 4),
        }
        print(
            f"  [N_sites={ns:2d}] ABIDE unseen AUC={nsite_curve[str(ns)]['abide_unseen_site_auc_mean']:.3f} | "
            f"IXI vendor eta2={nsite_curve[str(ns)]['ixi_unseen_3vendor_eta2_mean']:.3f} | "
            f"MR-ART 1v3={nsite_curve[str(ns)]['mrart_zeroshot_1vs3_auc_mean']:.3f}"
        )

    # 5B: Real-Data 17-Site Quality Ranking (Strictly OOF LOSO Q_abs vs Real Human Site Fail Rate)
    oof_qabs = np.full(len(abide), np.nan)
    oof_raw = np.full(len(abide), np.nan)
    oof_cb = np.full(len(abide), np.nan)
    abide_cb = harmonize_combat(abide, feature_cols=t1_feats, site_col="site")

    for hold_site in all_sites:
        tr = abide[abide["site"] != hold_site]
        te_mask = (abide["site"] == hold_site).to_numpy()
        m_inv = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0).fit(
            df=tr, feature_cols=t1_feats, y_fail=tr["human_fail"].to_numpy(), clean_ref_df=tr[tr["human_fail"] == 0], clean_site_col="site"
        )
        oof_qabs[te_mask] = m_inv.predict_q_abs(abide.loc[te_mask])

        m_raw = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=0.0).fit(
            df=tr, feature_cols=t1_feats, y_fail=tr["human_fail"].to_numpy(), clean_ref_df=tr[tr["human_fail"] == 0], clean_site_col="site"
        )
        oof_raw[te_mask] = m_raw.predict_q_abs(abide.loc[te_mask])

        tr_cb = abide_cb[abide_cb["site"] != hold_site]
        sc = StandardScaler().fit(tr_cb[t1_feats].to_numpy(dtype=float))
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500).fit(
            sc.transform(tr_cb[t1_feats].to_numpy(dtype=float)), tr_cb["human_fail"].to_numpy()
        )
        oof_cb[te_mask] = 100.0 * (1.0 - clf.predict_proba(sc.transform(abide_cb.loc[te_mask, t1_feats].to_numpy(dtype=float)))[:, 1])

    cal_ab = SiteRelativeQualityCalibrator(min_site_n=8).fit(abide, feature_cols=t1_feats, site_col="site")
    qrel_ab = cal_ab.transform(abide, site_col="site")["q_rel_pct"].to_numpy()

    site_rows: list[dict[str, Any]] = []
    for s in all_sites:
        m_s = (abide["site"] == s).to_numpy()
        site_rows.append(
            {
                "site": s,
                "n_scans": int(m_s.sum()),
                "human_fail_rate": round(float(np.mean(abide.loc[m_s, "human_fail"])), 4),
                "oof_q_abs_median": round(float(np.nanmedian(oof_qabs[m_s])), 2),
                "oof_raw_median": round(float(np.nanmedian(oof_raw[m_s])), 2),
                "oof_combat_median": round(float(np.nanmedian(oof_cb[m_s])), 2),
                "q_rel_pct_median": round(float(np.nanmedian(qrel_ab[m_s])), 2),
            }
        )
    site_df = pd.DataFrame(site_rows).sort_values("human_fail_rate", ascending=False).reset_index(drop=True)
    ranking_corrs = {
        "oof_q_abs_vs_human_site_fail_rate_rho": round(
            _safe_spearman(site_df["oof_q_abs_median"].to_numpy(), site_df["human_fail_rate"].to_numpy()), 4
        ),
        "oof_raw_vs_human_site_fail_rate_rho": round(
            _safe_spearman(site_df["oof_raw_median"].to_numpy(), site_df["human_fail_rate"].to_numpy()), 4
        ),
        "oof_combat_vs_human_site_fail_rate_rho": round(
            _safe_spearman(site_df["oof_combat_median"].to_numpy(), site_df["human_fail_rate"].to_numpy()), 4
        ),
        "q_rel_pct_vs_human_site_fail_rate_rho": round(
            _safe_spearman(site_df["q_rel_pct_median"].to_numpy(), site_df["human_fail_rate"].to_numpy()), 4
        ),
    }
    print(f"  [Real 17-Site ABIDE Ranking vs Human Fail Rate] {ranking_corrs}")

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_sites_learning_curve": nsite_curve,
        "real_17site_abide_ranking": {
            "spearman_vs_human_site_fail_rate": ranking_corrs,
            "per_site_table": site_df.to_dict(orient="records"),
        },
    }


# =============================================================================
# PART 6: Downstream Morphometry Closure (Cached SynthSeg 2.0 & FastSurfer)
# =============================================================================
def run_part6_downstream_triage_closure(out_dir: Path) -> dict[str, Any]:
    print("\n=== Part 6: Downstream Morphometry Closure (Cached SynthSeg 2.0 & FastSurfer) ===")
    t0 = time.perf_counter()
    q_model = load_default_t1w_q_abs_model()

    # 6A: MR-ART FastSurfer (n=30) & SynthSeg (n=45) — Residual motion thinning / pseudo-atrophy after QC gating
    fs_df = _strip_prefix(pd.read_csv(BENCH_OUT / "10d_priority2a_fastsurfer_audit/fastsurfer_full_merged.tsv", sep="\t"))
    fs_df["q_abs"] = q_model.predict_q_abs(fs_df)
    # Compute paired baseline deltas per subject (relative to Real Score 1)
    base_fs = fs_df[fs_df["condition"] == "score_1"].set_index("subject")
    fs_df["delta_thick_pct"] = [
        100.0 * (r["mean_thickness_mm"] - base_fs.loc[r["subject"], "mean_thickness_mm"]) / base_fs.loc[r["subject"], "mean_thickness_mm"]
        for _, r in fs_df.iterrows()
    ]
    fs_df["delta_euler"] = [r["mean_euler"] - base_fs.loc[r["subject"], "mean_euler"] for _, r in fs_df.iterrows()]

    def _eval_fs_gate(score_col: str, keep_frac: float = 0.50) -> dict[str, Any]:
        vals = fs_df[score_col].to_numpy(dtype=float)
        cutoff = float(np.nanpercentile(vals, 100.0 * (1.0 - keep_frac)))
        kept = fs_df[vals >= cutoff]
        return {
            "n_kept": int(len(kept)),
            "mean_abs_thick_bias_pct": round(float(np.mean(np.abs(kept["delta_thick_pct"]))), 3),
            "mean_thick_bias_pct": round(float(np.mean(kept["delta_thick_pct"])), 3),
            "mean_abs_delta_euler": round(float(np.mean(np.abs(kept["delta_euler"]))), 2),
            "severe_motion_leaked_frac": round(float(np.mean(kept["severity_level"] >= 2)), 3),
        }

    # Raw IQM baseline on FastSurfer: negative cjv (higher = cleaner)
    fs_df["neg_cjv"] = -fs_df["cjv"].to_numpy(dtype=float)
    fs_gating = {
        "ungated_all30": {
            "n_kept": int(len(fs_df)),
            "mean_abs_thick_bias_pct": round(float(np.mean(np.abs(fs_df["delta_thick_pct"]))), 3),
            "mean_thick_bias_pct": round(float(np.mean(fs_df["delta_thick_pct"])), 3),
            "mean_abs_delta_euler": round(float(np.mean(np.abs(fs_df["delta_euler"]))), 2),
            "severe_motion_leaked_frac": round(float(np.mean(fs_df["severity_level"] >= 2)), 3),
        },
        "gated_by_synthseg_qc_top50pct": _eval_fs_gate("ss_qc_mean", 0.50),
        "gated_by_raw_cjv_top50pct": _eval_fs_gate("neg_cjv", 0.50),
        "gated_by_q_abs_top50pct": _eval_fs_gate("q_abs", 0.50),
        "spearman_with_delta_thick_pct": {
            "q_abs": round(_safe_spearman(fs_df["q_abs"].to_numpy(), fs_df["delta_thick_pct"].to_numpy()), 4),
            "synthseg_qc_mean": round(_safe_spearman(fs_df["ss_qc_mean"].to_numpy(), fs_df["delta_thick_pct"].to_numpy()), 4),
        },
    }

    # 6B: MR-ART SynthSeg (n=45, 15 subjects x Score 1/2/3)
    mr_ss = _strip_prefix(pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/mrart_synthseg_merged.tsv", sep="\t"))
    mr_ss["q_abs"] = q_model.predict_q_abs(mr_ss)
    base_mr = mr_ss[mr_ss["mrart_score"] == 1].set_index("subject")
    mr_ss["delta_cortex_pct"] = [
        100.0 * (r["ss_cortex_ml"] - base_mr.loc[r["subject"], "ss_cortex_ml"]) / base_mr.loc[r["subject"], "ss_cortex_ml"]
        if r["subject"] in base_mr.index
        else np.nan
        for _, r in mr_ss.iterrows()
    ]
    mr_ss_gating: dict[str, Any] = {
        "n_scans": int(len(mr_ss)),
        "score3_detection_auc": {
            "q_abs": round(_safe_auc((mr_ss["mrart_score"] == 3).astype(int).to_numpy(), -mr_ss["q_abs"].to_numpy()), 4),
            "synthseg_qc_mean": round(_safe_auc((mr_ss["mrart_score"] == 3).astype(int).to_numpy(), -mr_ss["ss_qc_mean"].to_numpy()), 4),
        },
    }
    for name, col in [("ungated_all45", None), ("gated_synthseg_qc_top50pct", "ss_qc_mean"), ("gated_q_abs_top50pct", "q_abs")]:
        sub_m = mr_ss if col is None else mr_ss[mr_ss[col] >= np.nanpercentile(mr_ss[col], 50.0)]
        mr_ss_gating[name] = {
            "n_kept": int(len(sub_m)),
            "mean_abs_cortex_bias_pct": round(float(np.nanmean(np.abs(sub_m["delta_cortex_pct"]))), 3),
            "score3_leaked_frac": round(float(np.mean(sub_m["mrart_score"] == 3)), 3),
        }

    # 6C: Stage 3A Real Lesions (SynthSeg n=36) — False-exclusion bias of SynthSeg --qc vs Q_abs
    les_ss = pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/lesions_synthseg_merged.tsv", sep="\t")
    # Compute exact 43-IQM Q_abs on these 36 artifact-free clinical lesion scans (cached TSV if already extracted)
    les_iqm_cache = out_dir / "part6_lesions_qabs.tsv"
    if les_iqm_cache.exists():
        les_iqms = pd.read_csv(les_iqm_cache, sep="\t")
    else:
        rows_l: list[dict[str, Any]] = []
        for _, r in les_ss.iterrows():
            sp = Path(str(r["scan_path"]))
            data, _aff, zooms = canonicalize_to_ras(nib.load(str(sp)))
            iqm = extract_structural_iqms(data, zooms)
            iqm["ss_id"] = str(r["ss_id"])
            rows_l.append(iqm)
        les_iqms = pd.DataFrame(rows_l)
        les_iqms.to_csv(les_iqm_cache, sep="\t", index=False)
    les_merged = les_ss.merge(les_iqms, on="ss_id", how="inner")
    les_merged["q_abs"] = q_model.predict_q_abs(les_merged)

    # Compare standard cutoffs: SynthSeg --qc < 0.65 (official Billot et al. threshold) vs Q_abs < 35 / < 50
    lesion_summary = {
        "n_scans": int(len(les_merged)),
        "spearman_vs_lesion_vol_cm3": {
            "synthseg_qc_mean": round(_safe_spearman(les_merged["ss_qc_mean"].to_numpy(), les_merged["lesion_vol_cm3"].to_numpy()), 4),
            "q_abs": round(_safe_spearman(les_merged["q_abs"].to_numpy(), les_merged["lesion_vol_cm3"].to_numpy()), 4),
        },
        "false_exclusion_rate_artifact_free_lesions": {
            "synthseg_qc_lt_0_65": round(float(np.mean(les_merged["ss_qc_mean"] < 0.65)), 4),
            "synthseg_qc_min_lt_0_65": round(float(np.mean(les_merged["ss_qc_min"] < 0.65)), 4),
            "q_abs_lt_35": round(float(np.mean(les_merged["q_abs"] < 35.0)), 4),
            "q_abs_lt_50": round(float(np.mean(les_merged["q_abs"] < 50.0)), 4),
        },
        "by_pathology": {},
    }
    for patho, grp in les_merged.groupby("pathology"):
        lesion_summary["by_pathology"][str(patho)] = {
            "n": int(len(grp)),
            "synthseg_qc_mean_median": round(float(np.nanmedian(grp["ss_qc_mean"])), 3),
            "synthseg_qc_lt_0_65_rate": round(float(np.mean(grp["ss_qc_mean"] < 0.65)), 3),
            "q_abs_median": round(float(np.nanmedian(grp["q_abs"])), 2),
            "q_abs_lt_35_rate": round(float(np.mean(grp["q_abs"] < 35.0)), 3),
            "rho_ss_qc_vs_vol": round(_safe_spearman(grp["ss_qc_mean"].to_numpy(), grp["lesion_vol_cm3"].to_numpy()), 3),
            "rho_q_abs_vs_vol": round(_safe_spearman(grp["q_abs"].to_numpy(), grp["lesion_vol_cm3"].to_numpy()), 3),
        }

    # 6D: IXI SynthSeg (n=60) Age R^2 & OASIS-2 SynthSeg (n=105) AD-vs-CN effect size under gating
    ixi_ss = _strip_prefix(pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/ixi_synthseg_merged.tsv", sep="\t"))
    ixi_ss["q_abs"] = q_model.predict_q_abs(ixi_ss)
    roi_cols = [c for c in ixi_ss.columns if c.startswith(("left ", "right ", "ctx-", "3rd ", "4th ", "brain-stem", "csf")) and ixi_ss[c].notna().all()]

    def _age_r2(df_in: pd.DataFrame) -> float:
        X = df_in[roi_cols].to_numpy(dtype=float)
        y = df_in["age"].to_numpy(dtype=float)
        kf = KFold(n_splits=5, shuffle=True, random_state=42)
        preds = np.zeros(len(df_in))
        for tr_i, te_i in kf.split(X):
            sc = StandardScaler().fit(X[tr_i])
            reg = Ridge(alpha=50.0).fit(sc.transform(X[tr_i]), y[tr_i])
            preds[te_i] = reg.predict(sc.transform(X[te_i]))
        return round(float(r2_score(y, preds)), 4)

    ixi_gating = {
        "n_scans": int(len(ixi_ss)),
        "ungated_age_r2": _age_r2(ixi_ss),
        "gated_q_abs_top85pct_age_r2": _age_r2(ixi_ss[ixi_ss["q_abs"] >= np.nanpercentile(ixi_ss["q_abs"], 15.0)]),
        "gated_synthseg_qc_top85pct_age_r2": _age_r2(ixi_ss[ixi_ss["ss_qc_mean"] >= np.nanpercentile(ixi_ss["ss_qc_mean"], 15.0)]),
    }

    oas_ss = pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/oasis2_synthseg_merged.tsv", sep="\t")
    oas_feat = _strip_prefix(pd.read_csv(BENCH_OUT / "09b_stage4_oasis2_longitudinal_atrophy/oasis2_features.tsv", sep="\t"))
    t1_needed = [c for c in q_model.feature_cols if c in oas_feat.columns]
    oas_m = oas_ss.merge(oas_feat[["scan_id", *t1_needed]], on="scan_id", how="inner")
    oas_m["q_abs"] = q_model.predict_q_abs(oas_m)

    def _ad_d(df_in: pd.DataFrame) -> float:
        ad = df_in[df_in["group"] == "Demented"]["ss_hipp_frac"].to_numpy(dtype=float)
        cn = df_in[df_in["group"] == "Nondemented"]["ss_hipp_frac"].to_numpy(dtype=float)
        return round(_cohens_d(ad, cn), 4)

    oasis_gating = {
        "n_scans": int(len(oas_m)),
        "ungated_hipp_ad_vs_cn_d": _ad_d(oas_m),
        "gated_q_abs_top85pct_hipp_d": _ad_d(oas_m[oas_m["q_abs"] >= np.nanpercentile(oas_m["q_abs"], 15.0)]),
        "gated_synthseg_qc_top85pct_hipp_d": _ad_d(oas_m[oas_m["ss_qc_mean"] >= np.nanpercentile(oas_m["ss_qc_mean"], 15.0)]),
    }
    print(
        f"  [FastSurfer n=30] Abs thinning bias: ungated={fs_gating['ungated_all30']['mean_abs_thick_bias_pct']:.2f}% -> "
        f"Q_abs={fs_gating['gated_by_q_abs_top50pct']['mean_abs_thick_bias_pct']:.2f}% vs "
        f"SynthSeg--qc={fs_gating['gated_by_synthseg_qc_top50pct']['mean_abs_thick_bias_pct']:.2f}%"
    )
    print(
        f"  [Lesions n=36] False-excl: SynthSeg--qc(<0.65)={lesion_summary['false_exclusion_rate_artifact_free_lesions']['synthseg_qc_lt_0_65']:.1%} "
        f"(min<0.65: {lesion_summary['false_exclusion_rate_artifact_free_lesions']['synthseg_qc_min_lt_0_65']:.1%}) "
        f"vs Q_abs(<35)={lesion_summary['false_exclusion_rate_artifact_free_lesions']['q_abs_lt_35']:.1%}"
    )

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "fastsurfer_mrart_gating": fs_gating,
        "synthseg_mrart_gating": mr_ss_gating,
        "synthseg_lesions_false_exclusion": lesion_summary,
        "synthseg_ixi_age_gating": ixi_gating,
        "synthseg_oasis2_ad_gating": oasis_gating,
    }


# =============================================================================
# 6-Panel Summary Figure
# =============================================================================
def plot_6panel_summary(results: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.5), dpi=180)
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel A: Part 1 — Real vs Synthesized-from-T1w artifact dose-response parity
    ax = axes[0, 0]
    p1 = results["part1_paired_modality_fidelity"]["by_modality"]
    mods = ["T2w\n(ΔCJV)", "FLAIR\n(ΔCJV)", "BOLD\n(ΔFD×10)", "DWI\n(ΔBadSl/10)"]
    real_v = [
        p1["T2w"]["real"]["delta_cjv_art"],
        p1["FLAIR"]["real"]["delta_cjv_art"],
        p1["bold"]["real"]["delta_fd_mean_art"] * 10.0,
        p1["dwi"]["real"]["delta_bad_slices_art"] / 10.0,
    ]
    syn_v = [
        p1["T2w"]["synth_from_t1w"]["delta_cjv_art"],
        p1["FLAIR"]["synth_from_t1w"]["delta_cjv_art"],
        p1["bold"]["synth_from_t1w"]["delta_fd_mean_art"] * 10.0,
        p1["dwi"]["synth_from_t1w"]["delta_bad_slices_art"] / 10.0,
    ]
    x = np.arange(len(mods))
    ax.bar(x - 0.18, real_v, width=0.35, label="Real Acquired Modality", color="#2563eb")
    ax.bar(x + 0.18, syn_v, width=0.35, label="Synthesized from T1w", color="#f97316")
    ax.set_xticks(x)
    ax.set_xticklabels(mods, fontsize=9)
    ax.set_ylabel("Matched Artifact Response Shift")
    ax.set_title("A. Act 1: Real vs. Synthesized-from-T1w\nArtifact Sensitivity Parity", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Part 2 — Bit-Exact Zero-Disk Replay Storage Compression
    ax = axes[0, 1]
    p2 = results["part2_zero_disk_replay"]["by_modality"]
    m2 = ["T1w", "T2w", "FLAIR", "bold", "dwi"]
    comp = [p2[m]["storage_compression_ratio"] for m in m2]
    rep_s = [p2[m]["median_replay_s"] for m in m2]
    bars = ax.bar(m2, comp, color="#0d9488", alpha=0.88)
    ax.set_yscale("log")
    ax.set_ylabel("Storage Compression Ratio (×, log scale)")
    ax.set_title(
        f"B. Zero-Disk Replay ({results['part2_zero_disk_replay']['total_bit_exact_matches']}/"
        f"{results['part2_zero_disk_replay']['total_scans_verified']} SHA-256 Bit-Exact)",
        fontsize=10.5,
        fontweight="bold",
    )
    for b, c_val, rs in zip(bars, comp, rep_s, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, c_val * 1.15, f"{c_val:,.0f}×\n({rs:.1f}s)", ha="center", va="bottom", fontsize=7.5)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Part 3 — Q_rel_pct Small-N Stability & Contamination Curve
    ax = axes[0, 2]
    p3 = results["part3_qrel_small_n_and_contamination"]["small_n_curve_ixi_guys"]
    ns = [int(k) for k in p3]
    aucs = [p3[str(n)]["q_rel_pct_auc_mean"] for n in ns]
    auc_sd = [p3[str(n)]["q_rel_pct_auc_sd"] for n in ns]
    fprs = [p3[str(n)]["clean_fpr_at_p10_mean"] for n in ns]
    ax.errorbar(ns, aucs, yerr=auc_sd, marker="o", color="#2563eb", lw=2, label="Transient Artifact AUC")
    ax.plot(ns, fprs, marker="s", color="#dc2626", lw=2, ls="--", label="Clean FPR @ Q_rel_pct < 10")
    ax.axvspan(8, 15, color="#fef08a", alpha=0.35, label="Recommended n = 8–15 floor")
    ax.set_xscale("log")
    ax.set_xticks(ns)
    ax.set_xticklabels([str(n) for n in ns], fontsize=8)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("Single-Site Sample Size (n_site)")
    ax.set_ylabel("AUC / False-Positive Rate")
    ax.set_title("C. Act 4: Q_rel_pct Small-N Stability Curve\n(IXI Guys + Age/Sex Covariates)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="center right")
    ax.grid(alpha=0.25)

    # Panel D: Part 4 — Multimodal (BOLD & DWI) Dual-Index Validation
    ax = axes[1, 0]
    p4b = results["part4_multimodal_dual_index"]["bold_srpbs"]
    p4d = results["part4_multimodal_dual_index"]["dwi_spins_and_on_harmony"]
    labels = ["BOLD LOSO\n(Raw)", "BOLD LOSO\n(Q_abs)", "BOLD Whole-Site\n(Q_rel_pct)", "BOLD Whole-Site\n(Q_abs)", "DWI Dropout\n(Q_rel_pct)", "DWI .bvec\n(Tier-1 GTR)"]
    vals = [
        p4b["loso_unseen_site_auc"]["raw_all_bold"],
        p4b["loso_unseen_site_auc"]["q_abs_bold_tier1"],
        p4b["whole_site_degradation_auc"]["q_rel_pct"],
        p4b["whole_site_degradation_auc"]["q_abs_bold_tier1"],
        p4d["slice_dropout_detection_auc_q_rel_pct"],
        p4d["bvec_flip_detection_auc_tier1_gtr"],
    ]
    colors = ["#94a3b8", "#2563eb", "#dc2626", "#16a34a", "#7c3aed", "#0d9488"]
    b4 = ax.bar(range(len(labels)), vals, color=colors, alpha=0.9)
    ax.axhline(0.5, color="black", ls=":", lw=1)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.set_ylim(0.35, 1.08)
    ax.set_ylabel("ROC-AUC")
    ax.set_title("D. Act 4: Multimodal BOLD (n=405) &\nDWI (SPINS/ON-H) Dual-Index Proof", fontsize=10.5, fontweight="bold")
    for b, v in zip(b4, vals, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel E: Part 5 — Q_abs Minimum-N_sites Curve + Real 17-Site ABIDE Ranking
    ax = axes[1, 1]
    p5 = results["part5_qabs_nsites_and_real_site_ranking"]["n_sites_learning_curve"]
    nss = [int(k) for k in p5]
    ab_a = [p5[str(k)]["abide_unseen_site_auc_mean"] for k in nss]
    ixi_e = [p5[str(k)]["ixi_unseen_3vendor_eta2_mean"] for k in nss]
    ax.plot(nss, ab_a, marker="o", color="#2563eb", lw=2, label="ABIDE Unseen-Site AUC (↑)")
    ax.plot(nss, ixi_e, marker="^", color="#ea580c", lw=2, ls="--", label="Unseen IXI 3-Vendor η² (↓)")
    rho_real = results["part5_qabs_nsites_and_real_site_ranking"]["real_17site_abide_ranking"]["spearman_vs_human_site_fail_rate"]
    ax.text(
        0.04,
        0.48,
        f"Real 17-Site Fail-Rate ρ:\n  OOF Q_abs: {rho_real['oof_q_abs_vs_human_site_fail_rate_rho']:+.2f}\n"
        f"  ComBat:    {rho_real['oof_combat_vs_human_site_fail_rate_rho']:+.2f}\n"
        f"  Q_rel_pct: {rho_real['q_rel_pct_vs_human_site_fail_rate_rho']:+.2f}",
        transform=ax.transAxes,
        fontsize=8,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#f8fafc", "edgecolor": "#cbd5e1"},
    )
    ax.set_xlabel("Number of Training Sites (N_sites)")
    ax.set_ylabel("AUC / Site η²")
    ax.set_ylim(0.0, 0.90)
    ax.set_title("E. Act 4: Q_abs N_sites Elbow & Real\n17-Site Quality Ranking", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel F: Part 6 — Downstream Closure (FastSurfer Thinning Bias & Lesion False-Exclusion)
    ax = axes[1, 2]
    p6_fs = results["part6_downstream_triage_closure"]["fastsurfer_mrart_gating"]
    p6_les = results["part6_downstream_triage_closure"]["synthseg_lesions_false_exclusion"]["false_exclusion_rate_artifact_free_lesions"]
    cats = ["Ungated\n(All 30)", "SynthSeg --qc\n(Top 50%)", "Raw CJV\n(Top 50%)", "Q_abs\n(Top 50%)"]
    thin_bias = [
        p6_fs["ungated_all30"]["mean_abs_thick_bias_pct"],
        p6_fs["gated_by_synthseg_qc_top50pct"]["mean_abs_thick_bias_pct"],
        p6_fs["gated_by_raw_cjv_top50pct"]["mean_abs_thick_bias_pct"],
        p6_fs["gated_by_q_abs_top50pct"]["mean_abs_thick_bias_pct"],
    ]
    bf = ax.bar(range(len(cats)), thin_bias, color=["#94a3b8", "#dc2626", "#f59e0b", "#16a34a"], alpha=0.9)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Residual |ΔCortical Thickness| (%) (↓)")
    ax.set_title(
        f"F. Downstream Closure: FastSurfer Bias &\nLesion False-Excl (SS-QC {p6_les['synthseg_qc_lt_0_65']:.0%} vs Q_abs {p6_les['q_abs_lt_35']:.0%})",
        fontsize=10.0,
        fontweight="bold",
    )
    for b, v in zip(bf, thin_bias, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("GHIBLI 4-Act Narrative Gap-Closure & Zero-Disk Replay Audit (10g)", fontsize=13, fontweight="bold", y=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Priority 2 Narrative Gap-Closure & Zero-Disk Replay Benchmark")
    parser.add_argument("--out-dir", type=Path, default=BENCH_OUT / "10g_narrative_gap_closure")
    parser.add_argument("--ref-out", type=Path, default=REF_OUT)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(max(1, min(args.workers, 4)))
    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {
        "benchmark": "priority2_narrative_gap_closure",
        "part1_paired_modality_fidelity": run_part1_paired_modality_fidelity(args.out_dir),
        "part2_zero_disk_replay": run_part2_zero_disk_replay(args.out_dir),
        "part3_qrel_small_n_and_contamination": run_part3_qrel_small_n_and_contamination(args.out_dir),
        "part4_multimodal_dual_index": run_part4_multimodal_dual_index(args.out_dir),
        "part5_qabs_nsites_and_real_site_ranking": run_part5_qabs_nsites_and_real_site_ranking(args.out_dir),
        "part6_downstream_triage_closure": run_part6_downstream_triage_closure(args.out_dir),
    }
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)

    fig_path = args.out_dir / "fig1_narrative_gap_closure.png"
    plot_6panel_summary(results, fig_path)
    results["figure"] = str(fig_path)

    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    args.ref_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved benchmark reference JSON -> {args.ref_out} ({results['total_elapsed_s']:.1f}s total)")
    print(f"Saved 6-panel summary figure   -> {fig_path}")


if __name__ == "__main__":
    main()
