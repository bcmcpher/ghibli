"""Tests for bit-exact deterministic replay from manifest.tsv + clean source NIfTIs."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import torch
from typer.testing import CliRunner

from ghibli.artifacts.noise import apply_noncentral_chi_noise
from ghibli.cli import app
from ghibli.config import (
    ArtifactSpec,
    OutputConfig,
    SamplingPlanConfig,
    SimulationConfig,
    SiteProfileConfig,
)
from ghibli.phantoms.synthetic import generate_synthetic_bids_cohort
from ghibli.pipeline.engine import run_simulation_plan
from ghibli.pipeline.replay import replay_scan


def _build_test_sites() -> list[SiteProfileConfig]:
    return [
        SiteProfileConfig(
            site_id="SiteA_3T",
            coil_count=32,
            g_factor_strength=0.12,
            bias_field_coeff=0.22,
            psf_sigma=(0.25, 0.25, 0.20),
            noise_sigma_rel=0.025,
            intensity_gamma=1.02,
            epi_pe_direction="AP",
            epi_susceptibility_baseline=0.10,
            nyquist_ghost_baseline=0.12,
            drift_rate_baseline=0.08,
            eddy_baseline_scale=0.12,
        ),
        SiteProfileConfig(
            site_id="SiteB_15T",
            coil_count=8,
            g_factor_strength=0.04,
            bias_field_coeff=0.15,
            psf_sigma=(0.40, 0.40, 0.35),
            noise_sigma_rel=0.040,
            intensity_gamma=0.96,
            epi_pe_direction="PA",
            epi_susceptibility_baseline=0.06,
            nyquist_ghost_baseline=0.08,
            drift_rate_baseline=0.05,
            eddy_baseline_scale=0.08,
        ),
    ]


def test_replay_bit_exact_multimodal_multisite_and_custom_params(tmp_path: Path) -> None:
    """Replaying any manifest row reproduces the saved NIfTI bit-for-bit across T1w, BOLD, and DWI."""
    bids_dir = generate_synthetic_bids_cohort(tmp_path / "bids", n_subjects=1, seed=101)
    out_dir = tmp_path / "sim_out"

    cfg = SimulationConfig(
        global_seed=2026,
        modalities=["T1w", "bold", "dwi"],
        sites=_build_test_sites(),
        sampling=SamplingPlanConfig(
            mode="dose_response",
            sweep_all_sites=True,
            coupled_trajectories=True,
            dose_severities=[0.0, 0.45],
            replicates_per_artifact=1,
            artifacts=[
                ArtifactSpec(name="motion_3d", params={"amplitude_scale": 1.15}),
                ArtifactSpec(name="bias_field", params={"amplitude_scale": 0.9}),
                ArtifactSpec(name="rician_noise"),
                ArtifactSpec(name="motion_4d"),
                ArtifactSpec(name="temporal_drift"),
                ArtifactSpec(name="eddy_currents_dwi"),
            ],
            rotate_dwi_bvecs_prob=1.0,
        ),
        output=OutputConfig(
            save_nifti=True,
            render_views=False,
            write_packets=False,
            extract_iqms=True,
        ),
    )

    sim_res = run_simulation_plan(bids_dir=bids_dir, config=cfg, out_dir=out_dir, device="cpu")
    df = pd.read_csv(sim_res.manifest_path, sep="\t", dtype={"scan_id": str})

    # Verify new provenance columns are populated
    for col in (
        "site_seed",
        "coupled_trajectory",
        "rotate_dwi_bvecs",
        "noise_calibration",
        "planned_artifacts_json",
        "resolved_device",
        "ghibli_version",
    ):
        assert col in df.columns

    # Replay one baseline and one artifact scan per modality across both sites
    selected_rows = []
    for mod in ("T1w", "bold", "dwi"):
        sub = df[df["modality"] == mod]
        assert not sub.empty
        selected_rows.append(sub[sub["num_artifacts"] == 0].iloc[0])
        selected_rows.append(sub[sub["num_artifacts"] > 0].iloc[-1])

    for row in selected_rows:
        scan_id = str(row["scan_id"])
        saved_nifti = out_dir / str(row["nifti_path"])
        saved_img = nib.load(str(saved_nifti))
        saved_data = np.asarray(saved_img.get_fdata(dtype=np.float32), dtype=np.float32)

        replayed = replay_scan(
            manifest_path=sim_res.manifest_path,
            scan_id=scan_id,
            device="cpu",
        )
        assert np.array_equal(replayed.data, saved_data), f"Voxel mismatch on replay for {scan_id}"
        assert np.allclose(replayed.affine, saved_img.affine, atol=1e-6)


def test_replay_zero_disk_mode_and_cli(tmp_path: Path) -> None:
    """save_nifti=False runs can still be replayed bit-exact via Python API and `ghibli replay` CLI."""
    bids_dir = generate_synthetic_bids_cohort(tmp_path / "bids", n_subjects=1, seed=77)
    sites = [_build_test_sites()[0]]

    base_sampling = SamplingPlanConfig(
        mode="combinatorial",
        scans_per_input=2,
        min_artifacts=1,
        max_artifacts=2,
        artifacts=[
            ArtifactSpec(name="bias_field"),
            ArtifactSpec(name="rician_noise"),
            ArtifactSpec(name="rf_spike"),
        ],
    )

    # Reference run saving NIfTIs to disk
    ref_dir = tmp_path / "ref_saved"
    ref_res = run_simulation_plan(
        bids_dir=bids_dir,
        config=SimulationConfig(
            global_seed=555,
            modalities=["T1w"],
            sites=sites,
            sampling=base_sampling,
            output=OutputConfig(
                save_nifti=True, render_views=False, write_packets=False, extract_iqms=False
            ),
        ),
        out_dir=ref_dir,
        device="cpu",
    )

    # Identical run with save_nifti=False (zero NIfTI storage)
    nodisk_dir = tmp_path / "nodisk"
    nodisk_res = run_simulation_plan(
        bids_dir=bids_dir,
        config=SimulationConfig(
            global_seed=555,
            modalities=["T1w"],
            sites=sites,
            sampling=base_sampling,
            output=OutputConfig(
                save_nifti=False, render_views=False, write_packets=False, extract_iqms=False
            ),
        ),
        out_dir=nodisk_dir,
        device="cpu",
    )

    ref_df = pd.read_csv(ref_res.manifest_path, sep="\t", dtype={"scan_id": str})
    nodisk_df = pd.read_csv(nodisk_res.manifest_path, sep="\t", dtype={"scan_id": str})
    scan_id = str(nodisk_df.iloc[0]["scan_id"])
    assert pd.isna(nodisk_df.iloc[0]["nifti_path"]) or str(nodisk_df.iloc[0]["nifti_path"]) == ""

    # Replay through CLI
    cli_out = tmp_path / "replayed" / f"{scan_id}.nii.gz"
    runner = CliRunner()
    cli_res = runner.invoke(
        app,
        [
            "replay",
            "--manifest",
            str(nodisk_res.manifest_path),
            "--scan-id",
            scan_id,
            "--out",
            str(cli_out),
            "--device",
            "cpu",
        ],
    )
    assert cli_res.exit_code == 0, cli_res.output
    assert cli_out.exists()
    assert cli_out.with_name(f"{scan_id}.json").exists()

    ref_row = ref_df.loc[ref_df["scan_id"] == scan_id].iloc[0]
    ref_data = np.asarray(
        nib.load(str(ref_dir / str(ref_row["nifti_path"]))).get_fdata(dtype=np.float32),
        dtype=np.float32,
    )
    cli_data = np.asarray(nib.load(str(cli_out)).get_fdata(dtype=np.float32), dtype=np.float32)
    assert np.array_equal(cli_data, ref_data)


def test_noncentral_chi_noise_cpu_generator_reproducible() -> None:
    """CPU-anchored generator produces identical noise across repeated calls and matches CUDA."""
    rng = np.random.default_rng(12)
    vol = rng.uniform(50.0, 200.0, size=(16, 16, 12)).astype(np.float32)

    out_cpu_1 = apply_noncentral_chi_noise(
        vol, sigma=8.5, coil_count=12, g_factor_strength=0.15, seed=4242, device=torch.device("cpu")
    )
    out_cpu_2 = apply_noncentral_chi_noise(
        vol, sigma=8.5, coil_count=12, g_factor_strength=0.15, seed=4242, device=torch.device("cpu")
    )
    assert np.array_equal(out_cpu_1, out_cpu_2)

    if torch.cuda.is_available():
        out_cuda = apply_noncentral_chi_noise(
            vol,
            sigma=8.5,
            coil_count=12,
            g_factor_strength=0.15,
            seed=4242,
            device=torch.device("cuda"),
        )
        assert np.allclose(out_cpu_1, out_cuda, atol=1e-4, rtol=1e-5)
