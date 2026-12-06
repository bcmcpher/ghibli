"""Unit & blind NiPreps IQM tests for 4D BOLD (fMRIPrep/MRIQC) and 4D DWI (QSIPrep/MRIQC)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from ghibli.artifacts.base import ScanContext
from ghibli.artifacts.registry import create_artifact
from ghibli.io.bids import discover_bids_scans, load_bids_scan
from ghibli.io.orientation import (
    canonicalize_to_ras,
    compute_anatomical_priors,
    resolve_encoding_axes,
)
from ghibli.iqm.diffusion import extract_diffusion_iqms
from ghibli.iqm.functional import extract_functional_iqms


def _make_4d_context(
    bids_phantom_dir: Path,
    modality: str,
    seed: int = 111,
    rotate_bvecs: bool = False,
) -> ScanContext:
    scans = discover_bids_scans(bids_phantom_dir, modalities=[modality])  # type: ignore[list-item]
    loaded = load_bids_scan(scans[0])
    data, affine, zooms = canonicalize_to_ras(loaded.img)
    pe, ro, sl = resolve_encoding_axes(loaded.sidecar, modality)
    priors = compute_anatomical_priors(data, bvals=loaded.bvals)
    return ScanContext(
        data=data.copy(),
        affine=affine.copy(),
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
        rotate_dwi_bvecs=rotate_bvecs,
    )


def test_bold_motion_4d_increases_blind_fd_dvars_and_aqi(bids_phantom_dir: Path) -> None:
    ctx_clean = _make_4d_context(bids_phantom_dir, "bold", seed=10)
    iqm_clean = extract_functional_iqms(ctx_clean.data, ctx_clean.zooms)

    ctx_mod = _make_4d_context(bids_phantom_dir, "bold", seed=10)
    create_artifact("motion_4d", severity=0.35).apply(ctx_mod)
    iqm_mod = extract_functional_iqms(ctx_mod.data, ctx_mod.zooms)

    ctx_sev = _make_4d_context(bids_phantom_dir, "bold", seed=10)
    create_artifact("motion_4d", severity=0.85).apply(ctx_sev)
    iqm_sev = extract_functional_iqms(ctx_sev.data, ctx_sev.zooms)

    assert iqm_clean["fd_mean"] < iqm_mod["fd_mean"] < iqm_sev["fd_mean"]
    assert iqm_sev["dvars_nstd"] > iqm_clean["dvars_nstd"]
    assert iqm_sev["aqi"] > iqm_clean["aqi"]
    assert iqm_sev["tsnr"] < iqm_clean["tsnr"]


def test_bold_nyquist_n2_ghost_elevates_gsr_y(bids_phantom_dir: Path) -> None:
    ctx_clean = _make_4d_context(bids_phantom_dir, "bold", seed=20)
    iqm_clean = extract_functional_iqms(ctx_clean.data, ctx_clean.zooms)

    ctx_ghost = _make_4d_context(bids_phantom_dir, "bold", seed=20)
    create_artifact("nyquist_n2_ghost", severity=0.80).apply(ctx_ghost)
    iqm_ghost = extract_functional_iqms(ctx_ghost.data, ctx_ghost.zooms)

    assert iqm_ghost["gsr_y"] > iqm_clean["gsr_y"] + 0.03


def test_bold_epi_susceptibility_and_drift(bids_phantom_dir: Path) -> None:
    ctx = _make_4d_context(bids_phantom_dir, "bold", seed=30)
    clean_shape = ctx.data.shape
    create_artifact("epi_susceptibility", severity=0.75).apply(ctx)
    create_artifact("temporal_drift", severity=0.80).apply(ctx)
    assert ctx.data.shape == clean_shape
    assert np.all(np.isfinite(ctx.data))
    iqm = extract_functional_iqms(ctx.data, ctx.zooms)
    assert abs(iqm["temporal_drift_slope"]) > 0.02


def test_dwi_slice_dropout_drives_qsiprep_bad_slices_and_ndc(bids_phantom_dir: Path) -> None:
    ctx_clean = _make_4d_context(bids_phantom_dir, "dwi", seed=40)
    iqm_clean = extract_diffusion_iqms(
        ctx_clean.data, ctx_clean.zooms, bvals=ctx_clean.bvals, bvecs=ctx_clean.bvecs
    )

    ctx_drop = _make_4d_context(bids_phantom_dir, "dwi", seed=40)
    rec = create_artifact("dwi_slice_dropout", severity=0.85).apply(ctx_drop)
    iqm_drop = extract_diffusion_iqms(
        ctx_drop.data, ctx_drop.zooms, bvals=ctx_drop.bvals, bvecs=ctx_drop.bvecs
    )

    assert rec.params["n_dropped_slices"] > 0
    assert iqm_drop["raw_num_bad_slices"] > iqm_clean["raw_num_bad_slices"]
    assert iqm_drop["raw_neighbor_corr"] < iqm_clean["raw_neighbor_corr"]


def test_dwi_motion_preserves_unrotated_bvecs_by_default_and_rotates_on_flag(
    bids_phantom_dir: Path,
) -> None:
    ctx_raw = _make_4d_context(bids_phantom_dir, "dwi", seed=50, rotate_bvecs=False)
    orig_bvecs = ctx_raw.bvecs.copy()
    create_artifact("motion_4d", severity=0.80).apply(ctx_raw)
    assert np.allclose(ctx_raw.bvecs, orig_bvecs, atol=1e-6)

    ctx_prep = _make_4d_context(bids_phantom_dir, "dwi", seed=50, rotate_bvecs=True)
    create_artifact("motion_4d", severity=0.80).apply(ctx_prep)
    assert not np.allclose(ctx_prep.bvecs, orig_bvecs, atol=1e-4)
    high_b = ctx_prep.bvals > 150.0
    norms = np.linalg.norm(ctx_prep.bvecs[:, high_b], axis=0)
    assert np.allclose(norms, 1.0, atol=1e-4)


def test_dwi_eddy_currents_runs_cleanly(bids_phantom_dir: Path) -> None:
    ctx = _make_4d_context(bids_phantom_dir, "dwi", seed=60)
    orig = ctx.data.copy()
    rec = create_artifact("eddy_currents_dwi", severity=0.75).apply(ctx)
    assert rec.params["affected_volumes"] > 0
    assert ctx.data.shape == orig.shape
    assert float(np.mean(np.abs(ctx.data - orig))) > 0.5


def test_dwi_shell_aware_fd_is_low_when_stationary_and_rises_with_motion_4d(
    bids_phantom_dir: Path,
) -> None:
    ctx_clean = _make_4d_context(bids_phantom_dir, "dwi", seed=70)
    iqm_clean = extract_diffusion_iqms(
        ctx_clean.data, ctx_clean.zooms, bvals=ctx_clean.bvals, bvecs=ctx_clean.bvecs
    )
    assert iqm_clean["mean_fd"] < 0.15

    ctx_mot = _make_4d_context(bids_phantom_dir, "dwi", seed=70)
    create_artifact("motion_4d", severity=0.80).apply(ctx_mot)
    iqm_mot = extract_diffusion_iqms(
        ctx_mot.data, ctx_mot.zooms, bvals=ctx_mot.bvals, bvecs=ctx_mot.bvecs
    )
    assert iqm_mot["mean_fd"] > iqm_clean["mean_fd"] + 0.25


def test_bold_motion_4d_trajectory_is_temporally_continuous(bids_phantom_dir: Path) -> None:
    """Motion4D must follow a smooth cumulative head-pose trajectory rather than IID per-frame jumps."""
    ctx = _make_4d_context(bids_phantom_dir, "bold", seed=88)
    # Expand to 24 TRs so temporal continuity & FD statistics are meaningful
    ctx.data = np.repeat(ctx.data, 2, axis=3)
    rec = create_artifact("motion_4d", severity=0.55).apply(ctx)
    assert rec.params["fd_mean_mm"] > 0.15
    assert rec.params["fd_mean_mm"] < 2.0
    # Frame-to-frame center-of-mass trajectory should be strongly positively autocorrelated (lag-1)
    mask = ctx.priors.brain_mask
    coords = np.argwhere(mask).astype(np.float64)
    vals = np.maximum(ctx.data[mask], 0.0).astype(np.float64)
    com = (coords.T @ vals) / (np.sum(vals, axis=0, keepdims=True) + 1e-6)  # (3, T)
    # Check lag-1 correlation along the axis with largest motion variance
    axis_vars = np.var(com, axis=1)
    best_ax = int(np.argmax(axis_vars))
    series = com[best_ax]
    corr = float(np.corrcoef(series[:-1], series[1:])[0, 1])
    assert corr > 0.55


def test_bold_iqm_v2_gain_invariant_dvars_and_dummy_tr_handling(bids_phantom_dir: Path) -> None:
    """BOLD IQM v2 DVARS must be scanner-gain invariant, catch leading dummy TRs, and ignore smooth drift."""
    ctx = _make_4d_context(bids_phantom_dir, "bold", seed=91)
    # 1. Scanner-gain invariance (e.g. Philips 500x intensity scaling) & voxel-unit FWHM parity
    iqm_base = extract_functional_iqms(ctx.data, ctx.zooms)
    iqm_scaled = extract_functional_iqms(ctx.data * 500.0, ctx.zooms)
    for key in ("dvars_nstd", "dvars_std", "dvars_vstd", "snr", "tsnr", "fwhm_avg_vox"):
        assert np.isclose(iqm_base[key], iqm_scaled[key], rtol=1e-3, atol=1e-3), key
    expected_avg_vox = (iqm_base["fwhm_x_vox"] + iqm_base["fwhm_y_vox"] + iqm_base["fwhm_z_vox"]) / 3.0
    assert np.isclose(iqm_base["fwhm_avg_vox"], expected_avg_vox, atol=1e-4)
    assert np.isclose(iqm_base["fwhm_x"], iqm_base["fwhm_x_vox"] * ctx.zooms[0], rtol=1e-3, atol=1e-3)

    # 2. Leading T1 non-steady-state dummy TRs are detected and excluded from tSNR / DVARS
    arr_dum = ctx.data.copy()
    arr_dum[..., 0] *= 1.45
    arr_dum[..., 1] *= 1.20
    iqm_dum = extract_functional_iqms(arr_dum, ctx.zooms)
    assert iqm_dum["dummy_trs"] >= 2.0
    assert abs(iqm_dum["tsnr"] - iqm_base["tsnr"]) / max(iqm_base["tsnr"], 1.0) < 0.15

    # 3. Smooth linear temporal drift does not trigger false dummy_trs
    ctx_drift = _make_4d_context(bids_phantom_dir, "bold", seed=92)
    create_artifact("temporal_drift", severity=0.55).apply(ctx_drift)
    iqm_drift = extract_functional_iqms(ctx_drift.data, ctx_drift.zooms)
    assert iqm_drift["dummy_trs"] == 0.0


def test_dwi_within_brain_b0_tsnr_is_vendor_bg_and_gain_invariant(bids_phantom_dir: Path) -> None:
    """Within-brain b0_tsnr & snr_shell_high_wb must resist GE air-masking, Siemens SoS air, and drift."""
    ctx = _make_4d_context(bids_phantom_dir, "dwi", seed=1234)
    rng = np.random.default_rng(1234)
    # Build a realistic 5-b0 + 10-DW 4D DWI with known within-brain thermal noise (sigma=25)
    b0_ref = ctx.data[..., 0].astype(np.float32)
    dw_ref = ctx.data[..., 1:].astype(np.float32)
    brain = ctx.priors.brain_mask
    bg_ext = ~ndimage.binary_dilation(brain, iterations=2)

    n_b0 = 5
    n_dw = dw_ref.shape[3]
    bvals = np.concatenate([np.zeros(n_b0), np.full(n_dw, 1000.0)])
    base = np.zeros((*b0_ref.shape, n_b0 + n_dw), dtype=np.float32)
    for k in range(n_b0):
        base[..., k] = np.clip(b0_ref + rng.normal(0.0, 25.0, size=b0_ref.shape), 0.0, None)
    for k in range(n_dw):
        base[..., n_b0 + k] = np.clip(
            dw_ref[..., k] + rng.normal(0.0, 25.0, size=b0_ref.shape), 0.0, None
        )

    iqm_base = extract_diffusion_iqms(base, ctx.zooms, bvals=bvals)
    assert np.isfinite(iqm_base["b0_tsnr"]) and iqm_base["b0_tsnr"] > 5.0
    assert np.isfinite(iqm_base["snr_shell_high_wb"]) and iqm_base["snr_shell_high_wb"] > 1.0

    # 1. GE-style background-air zero masking vs. Siemens 64ch Sum-of-Squares high air floor
    ge_masked = base.copy()
    ge_masked[bg_ext] = 0.0
    siemens_sos = base.copy()
    air_floor = float(np.median(b0_ref[brain])) * 0.14
    siemens_sos[bg_ext] = air_floor + rng.normal(
        0.0, air_floor * 0.15, size=(int(bg_ext.sum()), n_b0 + n_dw)
    )

    iqm_ge = extract_diffusion_iqms(ge_masked, ctx.zooms, bvals=bvals)
    iqm_sos = extract_diffusion_iqms(siemens_sos, ctx.zooms, bvals=bvals)

    # Background-air raw_b0_snr diverges across vendor reconstructions, while b0_tsnr stays invariant
    assert iqm_ge["raw_b0_snr"] > 2.0 * iqm_sos["raw_b0_snr"]
    assert np.isclose(iqm_ge["b0_tsnr"], iqm_base["b0_tsnr"], rtol=0.08)
    assert np.isclose(iqm_sos["b0_tsnr"], iqm_base["b0_tsnr"], rtol=0.08)
    assert np.isclose(iqm_ge["snr_shell_high_wb"], iqm_base["snr_shell_high_wb"], rtol=0.08)
    assert np.isclose(iqm_sos["snr_shell_high_wb"], iqm_base["snr_shell_high_wb"], rtol=0.08)

    # 1b. Slow inter-b0 translational drift (1 voxel on later b0s) is absorbed by unitary Fourier shift
    drifted = base.copy()
    for k in range(2, n_b0):
        drifted[..., k] = np.roll(drifted[..., k], shift=1, axis=0)
    iqm_drifted = extract_diffusion_iqms(drifted, ctx.zooms, bvals=bvals)
    assert np.isclose(iqm_drifted["b0_tsnr"], iqm_base["b0_tsnr"], rtol=0.10)

    # 2. Scanner-gain invariance (500x Philips intensity scaling)
    iqm_scaled = extract_diffusion_iqms(base * 500.0, ctx.zooms, bvals=bvals)
    assert np.isclose(iqm_scaled["b0_tsnr"], iqm_base["b0_tsnr"], rtol=1e-3)
    assert np.isclose(iqm_scaled["snr_shell_high_wb"], iqm_base["snr_shell_high_wb"], rtol=1e-3)

    # 3. Monotonic thermal-noise sensitivity inside brain
    noisy = base.copy()
    noisy[brain] = np.clip(
        noisy[brain] + rng.normal(0.0, 90.0, size=(int(brain.sum()), n_b0 + n_dw)), 0.0, None
    )
    iqm_noisy = extract_diffusion_iqms(noisy, ctx.zooms, bvals=bvals)
    assert iqm_noisy["b0_tsnr"] < iqm_base["b0_tsnr"] * 0.55
    assert iqm_noisy["snr_shell_high_wb"] < iqm_base["snr_shell_high_wb"] * 0.55

    # 4. Single-b0 fallback produces finite positive values
    single_b0 = base[..., [0, *range(n_b0, n_b0 + n_dw)]]
    single_bvals = bvals[[0, *range(n_b0, n_b0 + n_dw)]]
    iqm_single = extract_diffusion_iqms(single_b0, ctx.zooms, bvals=single_bvals)
    assert np.isfinite(iqm_single["b0_tsnr"]) and iqm_single["b0_tsnr"] > 0.0
    assert np.isfinite(iqm_single["snr_shell_high_wb"]) and iqm_single["snr_shell_high_wb"] > 0.0


def test_motion4d_spin_history_and_eddy_respect_encoding_axes(bids_phantom_dir: Path) -> None:
    """Verify Motion4D BOLD spin-history uses `ctx.slice_axis` and EddyCurrentsDWI indexes `g[ro/pe/sl]`."""
    # 1. BOLD spin-history interleaving along non-default slice_axis=1 (coronal)
    ctx_b = _make_4d_context(bids_phantom_dir, "bold", seed=505)
    ctx_b.data[:] = 100.0  # uniform intensity isolates pure even/odd slice spin-history striping
    ctx_b.slice_axis = 1
    ctx_b.pe_axis = 2
    ctx_b.readout_axis = 0
    create_artifact("motion_4d", severity=0.95, params={"spike_prob": 0.5}).apply(ctx_b)
    # Find a spike frame with FD > 0.45
    fds = np.asarray(ctx_b.metadata["gt_fd_timeseries"], dtype=np.float64)
    t_hi = int(np.argmax(fds))
    assert fds[t_hi] > 0.45
    vol = ctx_b.data[6:-6, 6:-6, 6:-6, t_hi]
    diff_ax1 = float(np.abs(vol[:, ::2, :].mean() - vol[:, 1::2, :].mean()))
    diff_ax2 = float(np.abs(vol[:, :, ::2].mean() - vol[:, :, 1::2].mean()))
    assert diff_ax1 > diff_ax2 * 5.0 + 0.5

    # 2. DWI EddyCurrentsDWI with LR PE axis (pe=0, ro=1, sl=2) responds to g[0] (g[pe])
    ctx_d = _make_4d_context(bids_phantom_dir, "dwi", seed=506)
    n_vols = ctx_d.data.shape[3]
    ctx_d.pe_axis = 0
    ctx_d.readout_axis = 1
    ctx_d.slice_axis = 2
    ctx_d.bvals = np.full(n_vols, 1000.0, dtype=np.float32)
    # Pure x-axis (axis 0 = PE) gradient: must produce PE scaling/shift along axis 0
    bvecs_pe = np.zeros((3, n_vols), dtype=np.float32)
    bvecs_pe[0, :] = 1.0
    ctx_d.bvecs = bvecs_pe
    orig_d = ctx_d.data.copy()
    create_artifact("eddy_currents_dwi", severity=0.9, params={"max_shear": 0.0}).apply(ctx_d)
    assert float(np.mean(np.abs(ctx_d.data - orig_d))) > 1e-2
