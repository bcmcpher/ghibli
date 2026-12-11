"""End-to-end V6 example: synthesize a clean multi-group cohort, then inject targeted site/session defects.

Demonstrates the two-stage `ghibli` experimental workflow:
  Stage 1 — Synthesize "perfect" clean raw data (`T1w`, `bold`, `dwi`) from a single
            reference T1w (or BIDS directory) with sex-conditioned volume scaling and
            group-average + per-subject random variability in BOLD FC and DWI FA/MD/FW.
  Stage 2 — Layer combinations of scanner site profiles and targeted OR cohort-wide
            session defects (including V6.3 Parkinson's 4-6 Hz resting tremor, Nyquist
            ghosting, DWI slice dropout, eddy currents, and bias field) using `DefectRule`s.
  Stage 3 — Score the study with Dual-Index QC (`Q_abs` + `Q_rel_pct`), recover effects,
            and verify bit-exact deterministic replay at both stages.

Run with a built-in phantom (fast demo):
    python tutorials/v6_custom_cohort_and_targeted_defects.py --out tutorial_output/v6_demo

Or anchor on a real reference T1w NIfTI:
    python tutorials/v6_custom_cohort_and_targeted_defects.py \
        --ref-t1w /path/to/reference_T1w.nii.gz --n-subjects 20 --workers 4
"""

from __future__ import annotations

import argparse
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from ghibli.biology.recovery import extract_bold_effects, extract_dwi_effects
from ghibli.config import (
    ArtifactSpec,
    BoldSynthesisConfig,
    CohortSynthesisConfig,
    DiffeomorphicWarpConfig,
    DwiSynthesisConfig,
    GroupPhenotypeConfig,
    PopulationConfig,
    SiteProfileConfig,
    StructuralSynthesisConfig,
)
from ghibli.iqm import score_quality_table
from ghibli.phantoms.synthetic import generate_synthetic_bids_cohort
from ghibli.pipeline import DefectRule, apply_targeted_defects, replay_scan
from ghibli.synthesis import (
    replay_synthesized_subject,
    sample_population_specs,
    synthesize_cohort,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="GHIBLI V6 cohort synthesis + targeted defects demo.")
    parser.add_argument("--ref-t1w", type=Path, default=None, help="Optional real reference T1w NIfTI.")
    parser.add_argument("--out", type=Path, default=Path("tutorial_output/v6_demo"))
    parser.add_argument("--n-subjects", type=int, default=8)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--device", type=str, default="cpu")
    args = parser.parse_args()

    out_root: Path = args.out
    out_root.mkdir(parents=True, exist_ok=True)

    # 0. Use user's real reference T1w OR generate a quick built-in synthetic reference T1w
    if args.ref_t1w is not None:
        ref_t1w = args.ref_t1w
    else:
        ph_dir = generate_synthetic_bids_cohort(
            out_root / "reference_phantom",
            n_subjects=1,
            anat_shape=(48, 56, 48),
            epi_shape=(28, 32, 24),
            seed=101,
        )
        ref_t1w = ph_dir / "sub-01" / "anat" / "sub-01_T1w.nii.gz"

    # =========================================================================
    # STAGE 1: Synthesize "Perfect" Clean Raw Cohort (with Known Ground Truth)
    # =========================================================================
    # Option A: Use a built-in preset like `PopulationConfig(preset="pd_case_control")`.
    # Option B (shown here): Define custom group averages + subject-level variability!
    pop_cfg = PopulationConfig(
        groups=[
            GroupPhenotypeConfig(
                name="control",
                proportion=0.5,
                age_mean=65.0,
                age_sd=6.0,
                male_volume_scale=1.06,
                female_volume_scale=0.94,
                bold_fc_edge_sd=0.06,
                dwi_fa_sd=0.02,
                dwi_fw_sd=0.02,
            ),
            GroupPhenotypeConfig(
                name="pd",
                proportion=0.5,
                age_mean=66.0,
                age_sd=6.0,
                male_volume_scale=1.06,
                female_volume_scale=0.94,
                bold_fc_edge_mean={
                    "L_Putamen__L_M1": -0.28,
                    "R_Putamen__R_M1": -0.28,
                },
                bold_fc_edge_sd=0.06,
                dwi_roi_delta_fw_mean={
                    "substantia_nigra_left": 0.12,
                    "substantia_nigra_right": 0.12,
                },
                dwi_roi_fa_mean={"corpus_callosum": 0.64},
                dwi_fa_sd=0.02,
                dwi_fw_sd=0.02,
            ),
        ]
    )

    # Sample replayable SubjectSpecs (and optionally customize any individual in Python)
    specs = sample_population_specs(pop_cfg, n_subjects=args.n_subjects, global_seed=2026)
    specs[0].extra_metadata["study_arm"] = "baseline_pilot"

    synth_cfg = CohortSynthesisConfig(
        global_seed=2026,
        n_subjects=len(specs),
        modalities=["T1w", "bold", "dwi"],
        warp=DiffeomorphicWarpConfig(strength=0.35, smooth_sigma_mm=16.0, flip_lr_prob=0.0),
        structural=StructuralSynthesisConfig(baseline_snr=85.0),
        bold=BoldSynthesisConfig(voxel_size_mm=(3.0, 3.0, 3.0), n_trs=80, tr_sec=2.0),
        dwi=DwiSynthesisConfig(
            voxel_size_mm=(2.5, 2.5, 2.5), n_b0=3, shells=[(1000.0, 14), (2000.0, 14)]
        ),
    )

    clean_dir = out_root / "01_clean_cohort"
    synth_res = synthesize_cohort(
        seed_bids_dir=ref_t1w,
        config=synth_cfg,
        out_dir=clean_dir,
        workers=args.workers,
        device=args.device,
        subject_specs=specs,
    )
    print(f"[Stage 1] Synthesized {synth_res.n_subjects} clean subjects -> {clean_dir}")

    # =========================================================================
    # STAGE 2: Layer Site Profiles + Cohort-Wide & Targeted Session Defects
    # =========================================================================
    sites = [
        SiteProfileConfig(
            site_id="SiteA_3T",
            description="Clean modern 3T scanner",
            coil_count=32,
            noise_sigma_rel=0.015,
            psf_sigma_vox=(0.15, 0.15, 0.15),
        ),
        SiteProfileConfig(
            site_id="SiteB_15T",
            description="Older 1.5T scanner with higher noise & gentle bias",
            coil_count=8,
            noise_sigma_rel=0.032,
            psf_sigma_vox=(0.35, 0.35, 0.35),
            bias_coeffs=(0.12, -0.08, 0.06),
        ),
    ]

    defect_rules = [
        # 1) Cohort-wide defect across EVERYONE's T1w (mild RF inhomogeneity)
        DefectRule(
            name="cohort_mild_bias",
            modalities=["T1w"],
            artifacts=[ArtifactSpec(name="bias_field", fixed_severity=0.25)],
        ),
        # 2) Group-targeted PD resting tremor (4-6 Hz) on 50% of PD subjects across T1w + BOLD + DWI
        DefectRule(
            name="pd_resting_tremor",
            groups=["pd"],
            fraction=0.5,
            artifacts=[
                ArtifactSpec(
                    name="motion_3d",
                    fixed_severity=0.65,
                    params={"motion_profile": "tremor", "tremor_hz": 5.0},
                ),
                ArtifactSpec(
                    name="motion_4d",
                    fixed_severity=0.60,
                    params={"motion_profile": "tremor", "tremor_hz": 5.0},
                ),
            ],
        ),
        # 3) Scan-specific severe BOLD ghosting + drift on sub-002 only
        DefectRule(
            name="sub002_bold_ghost_drift",
            subjects=["sub-002"],
            modalities=["bold"],
            artifacts=[
                ArtifactSpec(name="nyquist_n2_ghost", fixed_severity=0.75),
                ArtifactSpec(name="temporal_drift", fixed_severity=0.60),
            ],
        ),
        # 4) Scan-specific severe DWI slice dropout + eddy currents on sub-003 only
        DefectRule(
            name="sub003_dwi_dropout_eddy",
            subjects=["sub-003"],
            modalities=["dwi"],
            artifacts=[
                ArtifactSpec(name="dwi_slice_dropout", fixed_severity=0.80),
                ArtifactSpec(name="eddy_currents_dwi", fixed_severity=0.65),
            ],
        ),
    ]

    study_dir = out_root / "02_defective_study"
    sim_res = apply_targeted_defects(
        bids_dir=clean_dir,
        out_dir=study_dir,
        rules=defect_rules,
        sites=sites,
        site_assignment="round_robin",
        modalities=["T1w", "bold", "dwi"],
        global_seed=2026,
        extract_iqms=True,
        workers=args.workers,
        device=args.device,
    )
    print(f"[Stage 2] Applied targeted + cohort-wide defects ({sim_res.n_scans_generated} scans) -> {study_dir}")

    # =========================================================================
    # STAGE 3: Dual-Index QC Scoring, Effect Recovery & Bit-Exact Replay Check
    # =========================================================================
    man = pd.read_csv(sim_res.manifest_path, sep="\t", dtype={"scan_id": str, "subject": str})
    scored, _components = score_quality_table(
        man,
        participants_tsv=study_dir / "participants.tsv",
        site_col="site_id",
        min_site_n=2,
    )
    print("\nDual-Index QC summary by modality & trajectory:")
    print(
        scored[["scan_id", "modality", "site_id", "trajectory_id", "q_abs", "q_rel_pct"]]
        .head(12)
        .to_string(index=False)
    )

    # Quick blind effect check on sub-001 BOLD & DWI
    b_row = man[(man["subject"] == "001") & (man["modality"] == "bold")].iloc[0]
    b_img = nib.load(str(study_dir / str(b_row["nifti_path"])))
    b_rec = extract_bold_effects(np.asarray(b_img.get_fdata(dtype=np.float32)), b_img.affine, tr_sec=2.0)
    d_row = man[(man["subject"] == "001") & (man["modality"] == "dwi")].iloc[0]
    d_p = study_dir / str(d_row["nifti_path"])
    d_img = nib.load(str(d_p))
    d_rec = extract_dwi_effects(
        np.asarray(d_img.get_fdata(dtype=np.float32)),
        d_img.affine,
        np.loadtxt(d_p.with_name(d_p.name.replace(".nii.gz", ".bval"))),
        np.loadtxt(d_p.with_name(d_p.name.replace(".nii.gz", ".bvec"))),
        rois=["substantia_nigra_left", "corpus_callosum"],
    )
    print(
        f"\nsub-001 blind recovery: Putamen-M1 FC={b_rec.get_edge('L_Putamen', 'L_M1'):.3f}, "
        f"SN f_FW={d_rec.roi_metrics['substantia_nigra_left']['fw']:.3f}, "
        f"CC FA={d_rec.roi_metrics['corpus_callosum']['fa_tissue']:.3f}"
    )

    # Verify bit-exact replay of BOTH stages!
    rep_clean = replay_synthesized_subject(synth_res.manifest_path, participant_id="sub-001", device=args.device)
    orig_clean_t1 = np.asarray(
        nib.load(str(clean_dir / "sub-001/anat/sub-001_T1w.nii.gz")).get_fdata(dtype=np.float32)
    )
    assert np.array_equal(orig_clean_t1, rep_clean.arrays["T1w"])

    first_scan_id = str(man.iloc[0]["scan_id"])
    orig_def = np.asarray(nib.load(str(study_dir / str(man.iloc[0]["nifti_path"]))).get_fdata(dtype=np.float32))
    rep_def = replay_scan(sim_res.manifest_path, scan_id=first_scan_id, device=args.device)
    assert np.array_equal(orig_def, rep_def.data)
    print("[Stage 3] Bit-exact replay verified for BOTH clean synthesis and targeted defects!")


if __name__ == "__main__":
    main()
