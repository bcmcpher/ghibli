"""Multi-site ComBat vs. CovBat image-domain harmonization verification tests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from ghibli.config import (
    ArtifactSpec,
    OutputConfig,
    SamplingPlanConfig,
    SimulationConfig,
    SiteProfileConfig,
)
from ghibli.harmonization.audit import run_harmonization_audit
from ghibli.iqm.extractor import extract_iqms_for_bids_dir
from ghibli.phantoms.synthetic import generate_synthetic_bids_cohort
from ghibli.pipeline.engine import run_simulation_plan


def test_multisite_image_profiles_harmonized_by_combat_and_covbat(tmp_path: Path) -> None:
    bids_dir = generate_synthetic_bids_cohort(
        out_dir=tmp_path / "bids_ms",
        n_subjects=6,
        anat_shape=(36, 40, 36),
        epi_shape=(32, 32, 24),
        n_bold_trs=8,
        n_dwi_dirs=6,
        seed=555,
    )

    sites = [
        SiteProfileConfig(
            site_id="Siemens_3T_32ch",
            contrast_gamma=0.90,
            intensity_gain=1.10,
            psf_sigma_vox=(0.15, 0.15, 0.20),
            bias_coeffs=(0.08, -0.05, 0.06),
            coil_count=32,
            noise_sigma_rel=0.010,
            g_factor_strength=0.10,
            jitter_scale=0.08,
        ),
        SiteProfileConfig(
            site_id="GE_15T_8ch",
            contrast_gamma=1.22,
            intensity_gain=0.84,
            intensity_offset=0.02,
            psf_sigma_vox=(0.75, 0.75, 1.00),
            bias_coeffs=(-0.18, 0.16, -0.12),
            coil_count=8,
            noise_sigma_rel=0.036,
            g_factor_strength=0.25,
            jitter_scale=0.10,
        ),
        SiteProfileConfig(
            site_id="Philips_3T_16ch",
            contrast_gamma=1.05,
            intensity_gain=1.30,
            psf_sigma_vox=(0.45, 0.45, 0.80),
            bias_coeffs=(0.16, 0.14, -0.14),
            coil_count=16,
            noise_sigma_rel=0.022,
            g_factor_strength=0.35,
            jitter_scale=0.09,
        ),
    ]

    cfg = SimulationConfig(
        global_seed=808,
        modalities=["T1w"],
        sampling=SamplingPlanConfig(
            mode="multisite_factorial",
            include_clean_baseline=True,
            shuffle_run_order=True,
            samples_per_scan_per_site=2,
            min_artifacts=1,
            max_artifacts=2,
            severity_range=(0.30, 0.85),
            artifacts=[
                ArtifactSpec(name="rician_noise"),
                ArtifactSpec(name="bias_field"),
                ArtifactSpec(name="gibbs_ringing"),
                ArtifactSpec(name="anisotropy"),
            ],
        ),
        sites=sites,
        output=OutputConfig(
            save_nifti=True,
            write_bids_metadata=True,
            site_naming="desc",
            extract_iqms=False,
            render_views=False,
            write_packets=False,
            include_proxy_qc_labels=False,
        ),
    )

    out_dir = tmp_path / "sim_ms_out"
    res = run_simulation_plan(bids_dir=bids_dir, config=cfg, out_dir=out_dir, workers=2, device="cpu")
    df = pd.read_csv(res.manifest_path, sep="\t")
    assert len(df) == 6 * 3 * 3  # 54 blinded BIDS scans across 3 sites

    # Extract blind IQMs strictly from the generated NIfTI files on disk
    iqm_df = extract_iqms_for_bids_dir(out_dir, out_tsv=tmp_path / "ms_iqms.tsv", workers=2)
    audit = run_harmonization_audit(df, out_dir=out_dir / "audit", iqms_df=iqm_df, modality="T1w")
    rep = audit.report

    assert audit.report_path.exists()
    assert (out_dir / "audit" / "iqms_combat.tsv").exists()
    assert (out_dir / "audit" / "iqms_covbat.tsv").exists()
    assert audit.plot_path is not None and audit.plot_path.exists()

    # 1. Raw image-domain site profiles induce strong detectable site effects
    assert rep["raw"]["site_linear_auc"] > 0.78
    assert rep["raw"]["site_rf_auc"] > 0.80
    assert rep["raw"]["mean_anova_f"] > 2.0

    # 2. ComBat sharply collapses marginal site location differences (ANOVA F) and linear site AUC
    assert rep["combat"]["mean_anova_f"] < rep["raw"]["mean_anova_f"] * 0.25
    assert rep["combat"]["site_linear_auc"] < rep["raw"]["site_linear_auc"] - 0.15

    # 3. Both ComBat & CovBat reduce within-site residual covariance divergence, and
    # CovBat specifically reduces off-diagonal inter-site correlation divergence beyond ComBat
    assert rep["combat"]["covariance_frobenius_dist"] < rep["raw"]["covariance_frobenius_dist"]
    assert rep["covbat"]["covariance_frobenius_dist"] < rep["combat"]["covariance_frobenius_dist"]
    assert rep["covbat"]["correlation_frobenius_dist"] < rep["combat"]["correlation_frobenius_dist"]

    # 4. Linear site detectability collapses to near chance after CovBat, and RF does not degrade vs ComBat
    assert rep["covbat"]["site_linear_auc"] < 0.62
    assert rep["covbat"]["site_rf_auc"] <= rep["combat"]["site_rf_auc"] + 0.02

    # 5. Continuous defect_burden signal remains well-preserved after CovBat
    assert rep["covbat"]["defect_burden_r2"] >= 0.45


def test_site_vs_session_decomposition_and_4d_site_baselines(tmp_path: Path) -> None:
    """Verify Stage 2 site-vs-session bias/noise composition and optional 4D EPI/DWI site baselines."""
    import json

    import numpy as np

    bids_dir = generate_synthetic_bids_cohort(
        out_dir=tmp_path / "bids_decomp",
        n_subjects=1,
        anat_shape=(36, 40, 36),
        epi_shape=(32, 32, 24),
        n_bold_trs=12,
        n_dwi_dirs=8,
        seed=707,
    )

    site_rich = SiteProfileConfig(
        site_id="Prisma_3T_32ch_4D",
        contrast_gamma=0.95,
        intensity_gain=1.05,
        psf_sigma_vox=(0.20, 0.20, 0.25),
        bias_order=2,
        bias_coeffs=(0.14, -0.10, 0.12),
        coil_count=32,
        noise_sigma_rel=0.030,
        g_factor_strength=0.22,
        jitter_scale=0.05,
        epi_pe_direction="AP",
        epi_susceptibility_baseline=0.35,
        nyquist_ghost_baseline=0.25,
        drift_rate_baseline=0.30,
        eddy_baseline_scale=0.30,
    )
    site_pass = SiteProfileConfig(site_id="Native_Passthrough", passthrough=True)

    cfg = SimulationConfig(
        global_seed=909,
        modalities=["T1w", "bold", "dwi"],
        sampling=SamplingPlanConfig(
            mode="dose_response",
            include_clean_baseline=True,
            coupled_trajectories=True,
            dose_severities=[0.0, 0.40],
            artifacts=[
                ArtifactSpec(name="bias_field"),
                ArtifactSpec(name="rician_noise"),
            ],
        ),
        sites=[site_rich, site_pass],
        output=OutputConfig(
            save_nifti=False,
            write_bids_metadata=False,
            extract_iqms=True,
        ),
    )

    res = run_simulation_plan(
        bids_dir=bids_dir, config=cfg, out_dir=tmp_path / "sim_decomp", workers=1, device="cpu"
    )
    df = pd.read_csv(res.manifest_path, sep="\t")

    # 1. T1w bias_field under rich site uses site_perturbed mode and logs explicit variance split
    t1_bias = df[
        (df["modality"] == "T1w")
        & (df["site_id"] == "Prisma_3T_32ch_4D")
        & (df["target_artifact"] == "bias_field")
        & (df["dose_level"] > 0)
    ].iloc[0]
    assert t1_bias["bias_composition_mode"] == "site_perturbed"
    assert float(t1_bias["site_inu_span"]) > 0.05
    assert float(t1_bias["session_inu_span"]) > 0.05
    assert float(t1_bias["total_inu_span"]) > float(t1_bias["site_inu_span"])
    # 4D site baselines must be strict no-ops on 3D T1w
    assert float(t1_bias["site_epi_susceptibility"]) == 0.0
    assert float(t1_bias["site_nyquist_ghost"]) == 0.0
    assert float(t1_bias["site_drift_rate"]) == 0.0
    assert float(t1_bias["site_eddy_scale"]) == 0.0

    # 2. T1w rician_noise inherits site coil_count=32 & g_factor_strength and logs 3-tier noise split
    t1_noise = df[
        (df["modality"] == "T1w")
        & (df["site_id"] == "Prisma_3T_32ch_4D")
        & (df["target_artifact"] == "rician_noise")
        & (df["dose_level"] > 0)
    ].iloc[0]
    arts = json.loads(str(t1_noise["artifacts_json"]))
    noise_rec = [a for a in arts if a["name"] == "rician_noise"][0]
    assert noise_rec["params"]["inherited_site_coil"] is True
    assert noise_rec["params"]["coil_count"] == 32
    assert noise_rec["params"]["g_factor_strength"] > 0.10
    assert float(t1_noise["site_noise_sigma_abs"]) > 0.0
    assert float(t1_noise["session_noise_sigma_abs"]) > 0.0
    assert float(t1_noise["total_noise_sigma_est"]) >= float(t1_noise["site_noise_sigma_abs"])

    # 3. BOLD & DWI baselines under rich site activate 4D scanner hardware defaults and shift IQMs vs passthrough
    bold_rich = df[
        (df["modality"] == "bold")
        & (df["site_id"] == "Prisma_3T_32ch_4D")
        & (df["target_artifact"] == "baseline")
    ].iloc[0]
    bold_pass = df[
        (df["modality"] == "bold")
        & (df["site_id"] == "Native_Passthrough")
        & (df["target_artifact"] == "baseline")
    ].iloc[0]
    assert bold_rich["site_epi_pe_direction"] == "AP"
    assert float(bold_rich["site_epi_susceptibility"]) > 0.1
    assert float(bold_rich["site_nyquist_ghost"]) > 0.1
    assert float(bold_rich["site_drift_rate"]) > 0.1
    assert float(bold_rich["site_eddy_scale"]) == 0.0  # eddy is DWI-only
    assert float(bold_pass["site_epi_susceptibility"]) == 0.0
    assert float(bold_rich["iqm_gsr_y"]) != float(bold_pass["iqm_gsr_y"])

    dwi_rich = df[
        (df["modality"] == "dwi")
        & (df["site_id"] == "Prisma_3T_32ch_4D")
        & (df["target_artifact"] == "baseline")
    ].iloc[0]
    assert dwi_rich["site_epi_pe_direction"] == "AP"
    assert float(dwi_rich["site_eddy_scale"]) > 0.1
    assert float(dwi_rich["site_drift_rate"]) == 0.0  # drift is BOLD-only
    assert np.isfinite(float(dwi_rich["iqm_raw_neighbor_corr"]))


def test_wave1_zero_intercept_and_amplitude_scale_overrides(bids_phantom_dir: Path) -> None:
    """Verify Wave 1 artifacts scale smoothly from low s and honor amplitude_scale overrides."""
    import numpy as np

    from ghibli.artifacts.base import ScanContext
    from ghibli.artifacts.registry import create_artifact
    from ghibli.io.bids import discover_bids_scans, load_bids_scan
    from ghibli.io.orientation import (
        canonicalize_to_ras,
        compute_anatomical_priors,
        resolve_encoding_axes,
    )

    def _ctx(modality: str, seed: int = 123) -> ScanContext:
        scan = discover_bids_scans(bids_phantom_dir, modalities=[modality])[0]  # type: ignore[list-item]
        loaded = load_bids_scan(scan)
        data, aff, zooms = canonicalize_to_ras(loaded.img)
        pe, ro, sl = resolve_encoding_axes(loaded.sidecar, modality)
        priors = compute_anatomical_priors(data, bvals=loaded.bvals)
        return ScanContext(
            data=data.copy(),
            affine=aff.copy(),
            zooms=zooms,
            modality=modality,  # type: ignore[arg-type]
            pe_axis=pe,
            readout_axis=ro,
            slice_axis=sl,
            priors=priors,
            rng=np.random.default_rng(seed),
            seed=seed,
            device="cpu",
            bvals=loaded.bvals.copy() if loaded.bvals is not None else None,
            bvecs=loaded.bvecs.copy() if loaded.bvecs is not None else None,
        )

    # Check (artifact, modality, primary_param_key, low_max_bound)
    checks = [
        ("bias_field", "T1w", "target_log_span", 0.15),
        ("rician_noise", "T1w", "sigma_rel", 0.025),
        ("nyquist_n2_ghost", "bold", "phase_error_rad", 0.08),
        ("temporal_drift", "bold", "sin_amp", 0.005),
        ("eddy_currents_dwi", "dwi", "max_shear", 0.008),
    ]
    for name, mod, key, low_cap in checks:
        r_lo = create_artifact(name, severity=0.15).apply(_ctx(mod, seed=401))
        r_hi = create_artifact(name, severity=0.70).apply(_ctx(mod, seed=401))
        r_sc = create_artifact(name, severity=0.50, params={"amplitude_scale": 2.0}).apply(
            _ctx(mod, seed=401)
        )
        r_base = create_artifact(name, severity=0.50).apply(_ctx(mod, seed=401))
        assert 0.0 < abs(float(r_lo.params[key])) < low_cap
        assert abs(float(r_hi.params[key])) > abs(float(r_lo.params[key])) * 3.0
        assert abs(float(r_sc.params[key])) > abs(float(r_base.params[key])) * 1.8

    # RFSpike lowered floor + amplitude_scale
    r_sp_lo = create_artifact("rf_spike", severity=0.10).apply(_ctx("T1w", seed=402))
    r_sp_hi = create_artifact("rf_spike", severity=0.80).apply(_ctx("T1w", seed=402))
    r_sp_sc = create_artifact("rf_spike", severity=0.50, params={"amplitude_scale": 2.0}).apply(
        _ctx("T1w", seed=402)
    )
    r_sp_base = create_artifact("rf_spike", severity=0.50).apply(_ctx("T1w", seed=402))
    assert float(r_sp_hi.params["k_intensity_ln"]) > float(r_sp_lo.params["k_intensity_ln"]) + 2.0
    assert float(r_sp_sc.params["k_intensity_ln"]) > float(r_sp_base.params["k_intensity_ln"]) + 0.6


def test_site_background_air_masking_reproduces_vendor_snr_inversion(tmp_path: Path) -> None:
    """GE-style background_air_masking inflates bg-air raw_b0_snr while b0_tsnr stays truthful."""
    import numpy as np

    from ghibli.io.bids import discover_bids_scans, load_bids_scan
    from ghibli.iqm.diffusion import extract_diffusion_iqms
    from ghibli.pipeline.engine import execute_recipe
    from ghibli.pipeline.sampler import ScanRecipe

    bids_dir = generate_synthetic_bids_cohort(
        out_dir=tmp_path / "bids_bgmask",
        n_subjects=1,
        anat_shape=(32, 32, 24),
        epi_shape=(32, 32, 24),
        n_bold_trs=8,
        n_dwi_dirs=10,
        seed=808,
    )
    scan = discover_bids_scans(bids_dir, modalities=["dwi"])[0]
    loaded = load_bids_scan(scan)
    # Give synthetic DWI 5 b=0 volumes so within-brain b0_tsnr is active
    arr0 = loaded.img.get_fdata(dtype=np.float32)
    b0_rep = np.repeat(arr0[..., :1], 5, axis=3)
    arr_multi = np.concatenate([b0_rep, arr0[..., 1:]], axis=3)
    bvals_multi = np.concatenate([np.zeros(5), loaded.bvals[1:]])  # type: ignore[index]
    bvecs_multi = np.concatenate([np.zeros((3, 5)), loaded.bvecs[:, 1:]], axis=1)  # type: ignore[index]

    import nibabel as nib

    dwi_path = scan.nifti_path
    nib.save(nib.Nifti1Image(arr_multi, loaded.img.affine), dwi_path)
    np.savetxt(dwi_path.with_suffix("").with_suffix(".bval"), bvals_multi[None, :], fmt="%.1f")
    np.savetxt(dwi_path.with_suffix("").with_suffix(".bvec"), bvecs_multi, fmt="%.5f")

    site_ge = SiteProfileConfig(
        site_id="GE_8ch_Masked",
        coil_count=8,
        noise_sigma_rel=0.14,
        background_air_masking=True,
        jitter_scale=0.0,
    )
    site_siemens_sos = SiteProfileConfig(
        site_id="Siemens_64ch_SoS",
        coil_count=64,
        noise_sigma_rel=0.10,
        background_air_masking=False,
        jitter_scale=0.0,
    )

    rec_ge = ScanRecipe(
        recipe_id="ge",
        scan=scan,
        site=site_ge,
        artifacts=[],
        seed=901,
    )
    rec_sie = ScanRecipe(
        recipe_id="sie",
        scan=scan,
        site=site_siemens_sos,
        artifacts=[],
        seed=902,
    )
    ctx_ge = execute_recipe(rec_ge, device="cpu", noise_calibration="additive").ctx
    ctx_sie = execute_recipe(rec_sie, device="cpu", noise_calibration="additive").ctx

    # GE air corners are zeroed, while Siemens 64ch SoS has a strong non-central chi air floor
    assert float(np.median(ctx_ge.data[:6, :6, :6, 0])) == 0.0
    assert float(np.median(ctx_sie.data[:6, :6, :6, 0])) > 10.0

    iqm_ge = extract_diffusion_iqms(
        ctx_ge.data, ctx_ge.zooms, bvals=ctx_ge.bvals, bvecs=ctx_ge.bvecs
    )
    iqm_sie = extract_diffusion_iqms(
        ctx_sie.data, ctx_sie.zooms, bvals=ctx_sie.bvals, bvecs=ctx_sie.bvecs
    )
    # Within-brain b0_tsnr & snr_shell_high_wb truthfully rank cleaner Siemens 64ch higher
    assert iqm_sie["b0_tsnr"] > iqm_ge["b0_tsnr"] * 1.4
    assert iqm_sie["snr_shell_high_wb"] > iqm_ge["snr_shell_high_wb"] * 1.4
    # Meanwhile background-air snr_shell_high inverts wildly under GE air masking vs. Siemens SoS
    assert iqm_ge["snr_shell_high"] > iqm_sie["snr_shell_high"] * 5.0


def test_fit_transform_combat_and_covbat_split_leakage_free(tmp_path: Path) -> None:
    """Verify strict in-fold ComBat/CovBat fit/transform has zero test-to-train leakage."""
    import numpy as np
    import pandas as pd
    import pytest

    from ghibli.harmonization import (
        fit_transform_combat_split,
        fit_transform_covbat_split,
        run_harmonization_audit,
    )

    rng = np.random.default_rng(77)
    rows = []
    sites = ["SiteA", "SiteB", "SiteC"]
    offsets = {"SiteA": 0.0, "SiteB": 4.0, "SiteC": -3.5}
    scales = {"SiteA": 1.0, "SiteB": 1.6, "SiteC": 0.7}
    for idx in range(90):
        s = sites[idx % 3]
        burden = float(rng.uniform(0.0, 1.0))
        base = rng.normal(scale=0.35, size=5) + burden * np.array([2.0, -1.5, 1.2, 0.8, -1.0])
        vals = base * scales[s] + offsets[s] * np.array([1.0, -0.7, 0.9, 0.5, -0.8])
        rows.append(
            {
                "scan_id": f"s{idx:03d}",
                "site_id": s,
                "modality": "T1w",
                "defect_burden": burden,
                "qc_label": "fail" if burden > 0.5 else "pass",
                **{f"iqm_f{j}": float(vals[j]) for j in range(5)},
            }
        )
    df = pd.DataFrame(rows)
    cols = [f"iqm_f{j}" for j in range(5)]
    tr_df = df.iloc[:66].reset_index(drop=True)
    te_df = df.iloc[66:].reset_index(drop=True)
    te_perturbed = te_df.copy()
    te_perturbed[cols] = te_perturbed[cols] * 50.0 + 999.0

    for split_fn in (fit_transform_combat_split, fit_transform_covbat_split):
        tr1, te1 = split_fn(tr_df, te_df, cols, site_col="site_id", covar_cols=["defect_burden"])
        tr2, _ = split_fn(tr_df, te_perturbed, cols, site_col="site_id", covar_cols=["defect_burden"])
        # Training outputs must be bit-identical regardless of held-out test perturbations
        assert np.allclose(tr1[cols].to_numpy(), tr2[cols].to_numpy(), atol=1e-12)
        assert np.all(np.isfinite(te1[cols].to_numpy()))

        # Unseen test site must raise a clear ValueError
        bad_te = te_df.copy()
        bad_te.loc[0, "site_id"] = "UnseenSiteX"
        with pytest.raises(ValueError, match="unseen site"):
            split_fn(tr_df, bad_te, cols, site_col="site_id")

    res = run_harmonization_audit(df, out_dir=tmp_path / "oos_audit", modality="T1w", out_of_sample=True)
    assert "out_of_sample_cv" in res.report
    oos = res.report["out_of_sample_cv"]
    assert oos["combat"]["mean_site_eta2"] < oos["raw"]["mean_site_eta2"] * 0.15
    assert oos["covbat"]["mean_site_eta2"] < oos["raw"]["mean_site_eta2"] * 0.15
    assert oos["covbat"]["defect_burden_r2"] > oos["raw"]["defect_burden_r2"] + 0.10
