"""Tests for Track V6: realistic 4D BOLD/DWI synthesis, recoverable effects, population API & replay."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from ghibli.biology.bold_signal import (
    apply_bold_signal,
    default_bold_baseline_fc_matrix,
    generate_correlated_pink_bold_timecourses,
)
from ghibli.biology.dwi_signal import (
    D_ISO_FREE_WATER,
    apply_dwi_signal,
    build_dwi_microstructure_fields,
    fa_md_to_cylindrical_evals,
)
from ghibli.biology.recovery import extract_bold_effects, extract_dwi_effects
from ghibli.config import (
    ArtifactSpec,
    BiologicalTransformConfig,
    BoldSignalConfig,
    BoldSynthesisConfig,
    CohortSynthesisConfig,
    DiffeomorphicWarpConfig,
    DwiSignalConfig,
    DwiSynthesisConfig,
    GroupPhenotypeConfig,
    OutputConfig,
    PopulationConfig,
    SamplingPlanConfig,
    SimulationConfig,
    SiteProfileConfig,
    StructuralSynthesisConfig,
)
from ghibli.io.bids import sample_electrostatic_directions
from ghibli.iqm.functional import extract_functional_iqms
from ghibli.phantoms.synthetic import generate_synthetic_bids_cohort
from ghibli.pipeline.engine import run_simulation_plan
from ghibli.pipeline.replay import replay_scan
from ghibli.synthesis.cohort import replay_synthesized_subject, synthesize_cohort
from ghibli.synthesis.population import (
    load_subject_specs,
    sample_population_specs,
    save_subject_specs,
    subject_specs_to_dataframe,
)


def _make_clean_bold_phantom(
    shape: tuple[int, int, int] = (28, 32, 24),
    n_trs: int = 120,
    tr_sec: float = 2.0,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    gx, gy, gz = np.meshgrid(
        np.linspace(-1.0, 1.0, shape[0]),
        np.linspace(-1.0, 1.0, shape[1]),
        np.linspace(-1.0, 1.0, shape[2]),
        indexing="ij",
    )
    brain = ((gx / 0.72) ** 2 + (gy / 0.78) ** 2 + (gz / 0.72) ** 2) <= 1.0
    s0 = np.where(brain, 900.0, 0.0).astype(np.float32)

    # Spatially smooth realistic baseline fluctuations + mild thermal noise
    base_fc = default_bold_baseline_fc_matrix()
    tcs = generate_correlated_pink_bold_timecourses(base_fc, n_trs=n_trs, tr_sec=tr_sec, rng=rng)
    from ghibli.biology.bold_signal import build_bold_roi_masks

    roi_names, roi_maps = build_bold_roi_masks(brain)
    mod = rng.normal(0.0, 0.008, size=(*shape, n_trs)).astype(np.float32)
    for idx, rname in enumerate(roi_names):
        w = roi_maps[rname]
        mod += (0.025 * w[..., None] * tcs[idx][None, None, None, :]).astype(np.float32)
    data = np.maximum(s0[..., None] * (1.0 + mod), 0.0).astype(np.float32)
    affine = np.diag([3.0, 3.0, 3.0, 1.0])
    return data, affine, brain


def _make_clean_multishell_dwi_phantom(
    shape: tuple[int, int, int] = (28, 32, 24),
    n_b0: int = 4,
    shells: tuple[tuple[float, int], ...] = ((1000.0, 18), (2000.0, 18)),
    seed: int = 321,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    gx, gy, gz = np.meshgrid(
        np.linspace(-1.0, 1.0, shape[0]),
        np.linspace(-1.0, 1.0, shape[1]),
        np.linspace(-1.0, 1.0, shape[2]),
        indexing="ij",
    )
    r2 = (gx / 0.72) ** 2 + (gy / 0.78) ** 2 + (gz / 0.72) ** 2
    brain = r2 <= 1.0
    wm = np.where(r2 <= 0.72, 0.9, 0.1).astype(np.float32) * brain.astype(np.float32)
    gm = np.where((r2 > 0.72) & brain, 0.85, 0.1).astype(np.float32) * brain.astype(np.float32)
    csf = np.zeros(shape, dtype=np.float32)

    fa_map, md_map, fw_map, v1, _v2, _wc = build_dwi_microstructure_fields(
        brain_mask=brain, wm_pve=wm, gm_pve=gm, csf_pve=csf, rng=rng
    )
    l1, lp = fa_md_to_cylindrical_evals(fa_map, md_map)

    bval_parts = [np.zeros(n_b0, dtype=np.float32)]
    bvec_parts = [np.zeros((3, n_b0), dtype=np.float32)]
    for bval, ndir in shells:
        bval_parts.append(np.full(ndir, float(bval), dtype=np.float32))
        bvec_parts.append(sample_electrostatic_directions(ndir, rng))
    bvals = np.concatenate(bval_parts)
    bvecs = np.hstack(bvec_parts).astype(np.float32)

    cos2 = np.einsum("xyzi,it->xyzt", v1, bvecs) ** 2
    adc = lp[..., None] + (l1 - lp)[..., None] * cos2
    b_bc = bvals[None, None, None, :]
    att = fw_map[..., None] * np.exp(-b_bc * D_ISO_FREE_WATER) + (1.0 - fw_map[..., None]) * np.exp(
        -b_bc * adc
    )
    s0 = np.where(brain, 900.0, 0.0).astype(np.float32)
    noise = rng.normal(0.0, 6.0, size=(*shape, len(bvals))).astype(np.float32)
    data = np.maximum(s0[..., None] * att.astype(np.float32) + noise, 0.0).astype(np.float32)
    affine = np.diag([2.5, 2.5, 2.5, 1.0])
    return data, affine, brain, bvals, bvecs


def test_bold_rsfc_and_task_hrf_exact_recovery_and_qc_invariance() -> None:
    """RSFC transport hits target Delta-r while conserving tSNR/DVARS; task GLM recovers beta."""
    data, affine, brain = _make_clean_bold_phantom(n_trs=120, tr_sec=2.0, seed=77)
    base_rec = extract_bold_effects(data, affine, tr_sec=2.0, brain_mask=brain)
    base_iqm = extract_functional_iqms(data, zooms=(3.0, 3.0, 3.0))

    # 1. Negative & positive RSFC edge shifts
    cfg_rsfc = BoldSignalConfig(
        mode="rsfc",
        preset="pd_striato_cortical",
        delta_r=-0.30,
        target_edges={"L_Visual__dACC": 0.25},
        seed=99,
    )
    res_rsfc = apply_bold_signal(data, affine, brain, cfg_rsfc, tr_sec=2.0, seed=99)
    assert res_rsfc.applied

    rec_rsfc = extract_bold_effects(res_rsfc.data, affine, tr_sec=2.0, brain_mask=brain)
    for ek, tgt_r in res_rsfc.target_edge_r.items():
        a, b = ek.split("__")
        got = rec_rsfc.get_edge(a, b)
        assert abs(got - tgt_r) < 0.02, f"Edge {ek}: expected {tgt_r:.3f}, got {got:.3f}"

    # Verify unmodified ROI edge stays identical
    assert abs(rec_rsfc.get_edge("mPFC", "PCC") - base_rec.get_edge("mPFC", "PCC")) < 1e-4

    # Verify variance-preserving transport keeps tSNR & DVARS invariant
    new_iqm = extract_functional_iqms(res_rsfc.data, zooms=(3.0, 3.0, 3.0))
    assert abs(new_iqm["tsnr"] - base_iqm["tsnr"]) / max(base_iqm["tsnr"], 1.0) < 0.05
    assert abs(new_iqm["dvars_std"] - base_iqm["dvars_std"]) < 0.08

    # 2. Additive double-gamma HRF task activation (block design)
    cfg_task = BoldSignalConfig(
        mode="task_hrf",
        preset="motor_task",
        beta_pct=0.025,
        task_design="block",
        block_period_sec=32.0,
        seed=99,
    )
    res_task = apply_bold_signal(data, affine, brain, cfg_task, tr_sec=2.0, seed=99)
    assert res_task.applied
    rec_task = extract_bold_effects(
        res_task.data,
        affine,
        tr_sec=2.0,
        brain_mask=brain,
        task_design="block",
        block_period_sec=32.0,
        task_seed=99,
    )
    for active_roi in ("L_M1", "R_M1", "SMA"):
        assert abs(rec_task.task_betas[active_roi] - 0.025) < 0.008
        assert rec_task.task_tstats[active_roi] > 3.0
    # Non-task ROI should remain near zero
    assert abs(rec_task.task_betas["L_Visual"]) < 0.008


def test_dwi_bi_tensor_ratio_perturbation_and_single_shell_guardrail() -> None:
    """Analytical signal-ratio perturbation recovers Delta-FW & Delta-FA and leaves b=0 untouched."""
    data, affine, brain, bvals, bvecs = _make_clean_multishell_dwi_phantom(seed=55)
    base_rec = extract_dwi_effects(
        data,
        affine,
        bvals,
        bvecs,
        brain_mask=brain,
        rois=["substantia_nigra_left", "corpus_callosum", "cst_right"],
        fit_fwdti=True,
    )
    assert base_rec.has_fwdti

    cfg_dwi = DwiSignalConfig(
        roi_deltas={
            "substantia_nigra_left": {"delta_fw": 0.14},
            "corpus_callosum": {"delta_fa": -0.12},
        },
        preserve_md_on_fa_shift=True,
    )
    res = apply_dwi_signal(data, affine, brain, bvals, bvecs, cfg_dwi)
    assert res.applied
    assert res.used_fwdti_fit
    assert not res.single_shell_fw_caveat

    # b=0 volumes must remain bit-for-bit untouched
    b0_idx = bvals <= 50.0
    assert np.array_equal(data[..., b0_idx], res.data[..., b0_idx])

    new_rec = extract_dwi_effects(
        res.data,
        affine,
        bvals,
        bvecs,
        brain_mask=brain,
        rois=["substantia_nigra_left", "corpus_callosum", "cst_right"],
        fit_fwdti=True,
    )
    # Free-water elevation recovered in substantia nigra
    d_fw = new_rec.roi_metrics["substantia_nigra_left"]["fw"] - base_rec.roi_metrics["substantia_nigra_left"]["fw"]
    assert abs(d_fw - 0.14) < 0.035, f"Expected delta_fw ~ +0.14, got {d_fw:+.4f}"

    # FA drop recovered in corpus callosum (while MD stays close)
    d_fa = new_rec.roi_metrics["corpus_callosum"]["fa_tissue"] - base_rec.roi_metrics["corpus_callosum"]["fa_tissue"]
    assert abs(d_fa - (-0.12)) < 0.035, f"Expected delta_fa ~ -0.12, got {d_fa:+.4f}"

    # Single-shell caveat check
    ss_mask = bvals <= 1100.0
    res_ss = apply_dwi_signal(
        data[..., ss_mask],
        affine,
        brain,
        bvals[ss_mask],
        bvecs[:, ss_mask],
        DwiSignalConfig(preset="pd_substantia_nigra_fw", delta_fw=0.10),
    )
    assert res_ss.applied
    assert res_ss.single_shell_fw_caveat
    assert not res_ss.used_fwdti_fit


def test_biological_pre_4d_pipeline_bit_exact_replay(tmp_path: Path) -> None:
    """4D BOLD & DWI BIOLOGICAL_PRE effects serialize into manifest.tsv and replay bit-for-bit."""
    bids_dir = generate_synthetic_bids_cohort(
        tmp_path / "bids", n_subjects=1, n_bold_trs=32, n_dwi_dirs=12, seed=404
    )
    sim_cfg = SimulationConfig(
        global_seed=2026,
        modalities=["bold", "dwi"],
        sites=[SiteProfileConfig(site_id="Native", passthrough=True)],
        biology=BiologicalTransformConfig(
            bold_signal=BoldSignalConfig(
                mode="both",
                preset="pd_striato_cortical",
                delta_r=-0.25,
                task_betas={"L_M1": 0.02},
                seed=77,
            ),
            dwi_signal=DwiSignalConfig(
                preset="cc_degeneration",
                delta_fa=-0.10,
                delta_md=0.08e-3,
            ),
        ),
        sampling=SamplingPlanConfig(
            mode="dose_response",
            dose_severities=[0.0, 0.35],
            artifacts=[ArtifactSpec(name="rician_noise")],
        ),
        output=OutputConfig(save_nifti=True, extract_iqms=False),
    )

    out_dir = tmp_path / "sim_out"
    res = run_simulation_plan(bids_dir=bids_dir, config=sim_cfg, out_dir=out_dir, device="cpu")
    df = pd.read_csv(res.manifest_path, sep="\t", dtype={"scan_id": str})

    for mod in ("bold", "dwi"):
        row = df[df["modality"] == mod].iloc[0]
        scan_id = str(row["scan_id"])
        saved = np.asarray(nib.load(str(out_dir / str(row["nifti_path"]))).get_fdata(dtype=np.float32))
        rep = replay_scan(res.manifest_path, scan_id=scan_id, device="cpu")
        assert np.array_equal(saved, rep.data), f"Bit-exact replay mismatch for {mod}"


def test_single_reference_t1w_population_synthesis_variability_and_replay(tmp_path: Path) -> None:
    """Single reference T1w -> N unique subjects with sex volume scaling, group effects & bit-exact replay."""
    seed_bids = generate_synthetic_bids_cohort(
        tmp_path / "ref_bids",
        n_subjects=1,
        anat_shape=(44, 52, 44),
        epi_shape=(28, 32, 24),
        n_bold_trs=12,
        n_dwi_dirs=6,
        seed=808,
    )
    ref_t1w = seed_bids / "sub-01" / "anat" / "sub-01_T1w.nii.gz"
    assert ref_t1w.is_file()

    # Build customizable population specs (2 groups: control vs custom high-contrast case)
    pop = PopulationConfig(
        groups=[
            GroupPhenotypeConfig(
                name="control",
                n_subjects=3,
                sex_male_prob=0.0,  # All F (lower global volume scale ~0.95)
                female_volume_scale=0.92,
                volume_scale_sd=0.01,
                bold_fc_edge_sd=0.03,
                dwi_fa_sd=0.01,
                dwi_fw_sd=0.01,
            ),
            GroupPhenotypeConfig(
                name="case",
                n_subjects=3,
                sex_male_prob=1.0,  # All M (higher global volume scale ~1.08)
                male_volume_scale=1.08,
                volume_scale_sd=0.01,
                bold_fc_edge_mean={"L_Putamen__L_M1": -0.35},
                bold_fc_edge_sd=0.03,
                dwi_roi_delta_fw_mean={"substantia_nigra_left": 0.16},
                dwi_roi_fa_mean={"corpus_callosum": 0.58},
                dwi_fa_sd=0.01,
                dwi_fw_sd=0.01,
            ),
        ]
    )
    specs = sample_population_specs(
        population=pop,
        n_subjects=6,
        global_seed=2026,
        n_seeds=1,
    )
    # Demonstrate Python script customization + JSON roundtrip
    specs[0].extra_metadata["cohort_tag"] = "pilot_a"
    specs_df = subject_specs_to_dataframe(specs)
    assert len(specs_df) == 6
    saved_sp = save_subject_specs(specs, tmp_path / "custom_specs.json")
    reloaded = load_subject_specs(saved_sp)
    assert len(reloaded) == 6
    assert reloaded[0].extra_metadata["cohort_tag"] == "pilot_a"

    cfg = CohortSynthesisConfig(
        global_seed=2026,
        n_subjects=6,
        modalities=["T1w", "bold", "dwi"],
        warp=DiffeomorphicWarpConfig(
            strength=0.30,
            smooth_sigma_mm=14.0,
            affine_scale_range=(0.98, 1.02),
            flip_lr_prob=0.0,
        ),
        structural=StructuralSynthesisConfig(baseline_snr=85.0),
        bold=BoldSynthesisConfig(
            voxel_size_mm=(3.0, 3.0, 3.0),
            n_trs=90,
            tr_sec=2.0,
            baseline_snr=75.0,
            realism_mode="structured",
        ),
        dwi=DwiSynthesisConfig(
            voxel_size_mm=(2.0, 2.0, 2.0),
            n_b0=3,
            shells=[(1000.0, 12), (2000.0, 12)],
            baseline_snr=70.0,
            realism_mode="fw_tracts",
        ),
    )

    out_dir = tmp_path / "pop_cohort"
    # Pass single reference T1w file directly (no BIDS dir required!)
    res = synthesize_cohort(
        seed_bids_dir=ref_t1w,
        config=cfg,
        out_dir=out_dir,
        workers=1,
        device="cpu",
        subject_specs=reloaded,
    )
    assert res.n_subjects == 6
    assert res.n_seed_subjects == 1
    assert res.specs_path is not None and res.specs_path.exists()

    part_df = pd.read_csv(out_dir / "participants.tsv", sep="\t")
    assert set(["participant_id", "group", "sex", "age", "cohort_tag"]).issubset(part_df.columns)
    man_df = pd.read_csv(res.manifest_path, sep="\t")

    # 1. Verify sex-conditioned global volume scaling shifts realized brain volume ratio
    ctrl_vol = float(man_df[man_df["group"] == "control"]["brain_volume_ratio"].mean())
    case_vol = float(man_df[man_df["group"] == "case"]["brain_volume_ratio"].mean())
    assert case_vol > ctrl_vol + 0.06, f"Expected M > F volume ratio, got {case_vol:.3f} vs {ctrl_vol:.3f}"

    # 2. Verify blind recovery separates group BOLD FC & DWI FW/FA
    ctrl_fc, case_fc = [], []
    ctrl_fw, case_fw = [], []
    ctrl_fa, case_fa = [], []
    for _, row in man_df.iterrows():
        pid = str(row["participant_id"])
        b_img = nib.load(str(out_dir / pid / "func" / f"{pid}_task-rest_bold.nii.gz"))
        b_rec = extract_bold_effects(
            np.asarray(b_img.get_fdata(dtype=np.float32)), b_img.affine, tr_sec=2.0
        )
        d_img = nib.load(str(out_dir / pid / "dwi" / f"{pid}_dwi.nii.gz"))
        bvals = np.loadtxt(out_dir / pid / "dwi" / f"{pid}_dwi.bval")
        bvecs = np.loadtxt(out_dir / pid / "dwi" / f"{pid}_dwi.bvec")
        d_rec = extract_dwi_effects(
            np.asarray(d_img.get_fdata(dtype=np.float32)),
            d_img.affine,
            bvals,
            bvecs,
            rois=["substantia_nigra_left", "corpus_callosum"],
            fit_fwdti=True,
        )
        if row["group"] == "control":
            ctrl_fc.append(b_rec.get_edge("L_Putamen", "L_M1"))
            ctrl_fw.append(d_rec.roi_metrics["substantia_nigra_left"]["fw"])
            ctrl_fa.append(d_rec.roi_metrics["corpus_callosum"]["fa_tissue"])
        else:
            case_fc.append(b_rec.get_edge("L_Putamen", "L_M1"))
            case_fw.append(d_rec.roi_metrics["substantia_nigra_left"]["fw"])
            case_fa.append(d_rec.roi_metrics["corpus_callosum"]["fa_tissue"])

    assert float(np.mean(case_fc)) < float(np.mean(ctrl_fc)) - 0.15
    assert float(np.mean(case_fw)) > float(np.mean(ctrl_fw)) + 0.08
    assert float(np.mean(case_fa)) < float(np.mean(ctrl_fa)) - 0.08

    # 3. Verify bit-exact deterministic replay of an individual synthesized subject
    rep = replay_synthesized_subject(res.manifest_path, participant_id="sub-004", device="cpu")
    orig_t1 = np.asarray(nib.load(str(out_dir / "sub-004/anat/sub-004_T1w.nii.gz")).get_fdata(dtype=np.float32))
    orig_bold = np.asarray(
        nib.load(str(out_dir / "sub-004/func/sub-004_task-rest_bold.nii.gz")).get_fdata(dtype=np.float32)
    )
    orig_dwi = np.asarray(nib.load(str(out_dir / "sub-004/dwi/sub-004_dwi.nii.gz")).get_fdata(dtype=np.float32))
    assert np.array_equal(orig_t1, rep.arrays["T1w"])
    assert np.array_equal(orig_bold, rep.arrays["bold"])
    assert np.array_equal(orig_dwi, rep.arrays["dwi"])


def test_v63_tremor_motion3d_and_motion4d_monotonicity_and_replay(tmp_path: Path) -> None:
    """PD 4-6 Hz resting tremor works on T1w, BOLD, and DWI with CRN monotonicity & bit-exact replay."""
    from ghibli.artifacts.base import ScanContext
    from ghibli.artifacts.dynamic4d import Motion4D
    from ghibli.artifacts.torchio_wrappers import Motion3D
    from ghibli.io.orientation import compute_anatomical_priors

    bids_dir = generate_synthetic_bids_cohort(
        tmp_path / "bids", n_subjects=1, anat_shape=(44, 52, 44), epi_shape=(24, 28, 20), n_bold_trs=36, n_dwi_dirs=12, seed=505
    )

    # 1. Motion3D tremor CRN monotonicity
    t1_img = nib.load(str(bids_dir / "sub-01/anat/sub-01_T1w.nii.gz"))
    t1 = np.asarray(t1_img.get_fdata(dtype=np.float32), dtype=np.float32)
    t1_priors = compute_anatomical_priors(t1)
    diffs_3d: list[float] = []
    for sev in (0.25, 0.55, 0.85):
        ctx = ScanContext(
            data=t1.copy(),
            affine=np.asarray(t1_img.affine, dtype=np.float64),
            zooms=(1.0, 1.0, 1.0),
            modality="T1w",
            pe_axis=1,
            readout_axis=0,
            slice_axis=2,
            priors=t1_priors,
            rng=np.random.default_rng(777),
            seed=777,
            device="cpu",
        )
        rec = Motion3D(severity=sev, params={"motion_profile": "tremor", "tremor_hz": 5.0}).apply(ctx)
        assert rec.params["motion_profile"] == "tremor"
        assert rec.params["tremor_hz"] == 5.0
        diffs_3d.append(float(np.mean(np.abs(ctx.data - t1))))
    assert diffs_3d[0] < diffs_3d[1] < diffs_3d[2]

    # 2. Motion4D tremor CRN monotonicity on BOLD
    b_img = nib.load(str(bids_dir / "sub-01/func/sub-01_task-rest_bold.nii.gz"))
    b_arr = np.asarray(b_img.get_fdata(dtype=np.float32), dtype=np.float32)
    b_priors = compute_anatomical_priors(b_arr)
    fds_4d: list[float] = []
    for sev in (0.20, 0.55, 0.85):
        ctx = ScanContext(
            data=b_arr.copy(),
            affine=np.asarray(b_img.affine, dtype=np.float64),
            zooms=(3.0, 3.0, 3.0),
            modality="bold",
            pe_axis=1,
            readout_axis=0,
            slice_axis=2,
            priors=b_priors,
            rng=np.random.default_rng(888),
            seed=888,
            device="cpu",
            metadata={"tr_sec": 2.0},
        )
        rec = Motion4D(severity=sev, params={"motion_profile": "tremor", "tremor_hz": 4.8}).apply(ctx)
        assert rec.params["motion_profile"] == "tremor"
        fds_4d.append(float(rec.params["fd_mean_mm"]))
    assert fds_4d[0] < fds_4d[1] < fds_4d[2]

    # 3. End-to-end pipeline + bit-exact replay for tremor across T1w, BOLD, DWI
    sim_cfg = SimulationConfig(
        global_seed=2026,
        modalities=["T1w", "bold", "dwi"],
        sites=[SiteProfileConfig(site_id="Native", passthrough=True)],
        sampling=SamplingPlanConfig(
            mode="dose_response",
            dose_severities=[0.60],
            include_clean_baseline=False,
            artifacts=[
                ArtifactSpec(name="motion_3d", params={"motion_profile": "tremor", "tremor_hz": 5.2}),
                ArtifactSpec(name="motion_4d", params={"motion_profile": "tremor", "tremor_hz": 5.2}),
            ],
        ),
        output=OutputConfig(save_nifti=True, extract_iqms=False),
    )
    out_dir = tmp_path / "tremor_sim"
    res = run_simulation_plan(bids_dir=bids_dir, config=sim_cfg, out_dir=out_dir, device="cpu")
    df = pd.read_csv(res.manifest_path, sep="\t", dtype={"scan_id": str})
    for mod in ("T1w", "bold", "dwi"):
        row = df[df["modality"] == mod].iloc[0]
        saved = np.asarray(nib.load(str(out_dir / str(row["nifti_path"]))).get_fdata(dtype=np.float32))
        rep = replay_scan(res.manifest_path, scan_id=str(row["scan_id"]), device="cpu")
        assert np.array_equal(saved, rep.data), f"Tremor bit-exact replay failed for {mod}"


def test_targeted_and_cohort_wide_defect_rules_with_replay(tmp_path: Path) -> None:
    """Synthesize clean cohort, then apply site profiles + cohort-wide/group/scan-specific defects."""
    from ghibli.pipeline import DefectRule, apply_targeted_defects

    seed_bids = generate_synthetic_bids_cohort(
        tmp_path / "ref_bids",
        n_subjects=1,
        anat_shape=(40, 48, 40),
        epi_shape=(24, 28, 20),
        n_bold_trs=16,
        n_dwi_dirs=8,
        seed=919,
    )
    ref_t1w = seed_bids / "sub-01/anat/sub-01_T1w.nii.gz"

    clean_dir = tmp_path / "clean_cohort"
    synth_cfg = CohortSynthesisConfig(
        global_seed=2026,
        n_subjects=4,
        modalities=["T1w", "bold", "dwi"],
        warp=DiffeomorphicWarpConfig(strength=0.25, smooth_sigma_mm=14.0, flip_lr_prob=0.0),
        bold=BoldSynthesisConfig(voxel_size_mm=(3.5, 3.5, 3.5), n_trs=24, tr_sec=2.0),
        dwi=DwiSynthesisConfig(voxel_size_mm=(3.5, 3.5, 3.5), n_b0=2, shells=[(1000.0, 8)]),
        population=PopulationConfig(preset="pd_case_control"),
    )
    synthesize_cohort(ref_t1w, synth_cfg, out_dir=clean_dir, workers=1, device="cpu")

    sites = [
        SiteProfileConfig(site_id="SiteA_3T", coil_count=32, noise_sigma_rel=0.015),
        SiteProfileConfig(site_id="SiteB_15T", coil_count=8, noise_sigma_rel=0.035),
    ]
    rules = [
        # Cohort-wide mild bias on EVERY T1w
        DefectRule(
            name="all_t1_bias",
            modalities=["T1w"],
            artifacts=[ArtifactSpec(name="bias_field", fixed_severity=0.30)],
        ),
        # Group-targeted PD tremor on 50% of PD subjects (1 of 2 PD subjects)
        DefectRule(
            name="pd_tremor",
            groups=["pd"],
            fraction=0.5,
            artifacts=[
                ArtifactSpec(
                    name="motion_3d",
                    fixed_severity=0.60,
                    params={"motion_profile": "tremor", "tremor_hz": 5.0},
                ),
                ArtifactSpec(
                    name="motion_4d",
                    fixed_severity=0.55,
                    params={"motion_profile": "tremor", "tremor_hz": 5.0},
                ),
            ],
        ),
        # Scan-specific BOLD ghosting on sub-001 only + explicit site override to SiteB_15T
        DefectRule(
            name="sub001_bold_ghost",
            subjects=["sub-001"],
            modalities=["bold"],
            site="SiteB_15T",
            artifacts=[ArtifactSpec(name="nyquist_n2_ghost", fixed_severity=0.75)],
        ),
    ]

    study_dir = tmp_path / "study_out"
    sim_res = apply_targeted_defects(
        bids_dir=clean_dir,
        out_dir=study_dir,
        rules=rules,
        sites=sites,
        site_assignment="round_robin",
        modalities=["T1w", "bold", "dwi"],
        global_seed=2026,
        extract_iqms=False,
        workers=1,
        device="cpu",
    )
    assert sim_res.n_scans_generated == 12

    man = pd.read_csv(sim_res.manifest_path, sep="\t", dtype={"scan_id": str, "subject": str})
    part = pd.read_csv(study_dir / "participants.tsv", sep="\t", dtype={"participant_id": str})
    assert set(["participant_id", "site_id", "group", "sex", "age"]).issubset(part.columns)

    # Every T1w received cohort-wide bias_field=0.30
    t1_rows = man[man["modality"] == "T1w"]
    assert (t1_rows["sev_bias_field"] == 0.30).all()

    # Exactly 1 of the 2 PD subjects got tremor, and 0 controls got tremor
    pd_subs = set(part[part["group"] == "pd"]["participant_id"].str.removeprefix("sub-"))
    ctrl_subs = set(part[part["group"] == "control"]["participant_id"].str.removeprefix("sub-"))
    tremor_t1_subs = set(t1_rows[t1_rows["sev_motion_3d"] > 0]["subject"])
    assert len(tremor_t1_subs) == 1
    assert tremor_t1_subs.issubset(pd_subs)
    assert not (tremor_t1_subs & ctrl_subs)

    # sub-001 bold received SiteB_15T override + nyquist_n2_ghost=0.75; no other BOLD got ghosting
    b_rows = man[man["modality"] == "bold"]
    b001 = b_rows[b_rows["subject"] == "001"].iloc[0]
    assert b001["site_id"] == "SiteB_15T"
    assert float(b001["sev_nyquist_n2_ghost"]) == 0.75
    assert (b_rows[b_rows["subject"] != "001"]["sev_nyquist_n2_ghost"] == 0.0).all()

    # Bit-exact replay of both a scan-specific ghosted BOLD and a PD tremor T1w
    for check_row in (b001, t1_rows[t1_rows["sev_motion_3d"] > 0].iloc[0]):
        saved = np.asarray(
            nib.load(str(study_dir / str(check_row["nifti_path"]))).get_fdata(dtype=np.float32)
        )
        rep = replay_scan(sim_res.manifest_path, scan_id=str(check_row["scan_id"]), device="cpu")
        assert np.array_equal(saved, rep.data)
