"""Comprehensive tests for blind structural, functional, and diffusion IQM additions.

Covers QSIPrep (cs_dmri PR #1183 & PR #1203), MRIQC 24-26, CAT12, MRQy, AFNI, fBIRN,
XCP-D, and DTIPrep/PreQual aligned single-scan blind IQMs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy import ndimage

from ghibli.artifacts.base import ScanContext
from ghibli.artifacts.monai_wrappers import BiasField, GibbsRinging, RicianNoiseArtifact
from ghibli.artifacts.torchio_wrappers import Ghosting3D
from ghibli.io.bids import discover_bids_scans, load_bids_scan
from ghibli.io.orientation import (
    canonicalize_to_ras,
    compute_anatomical_priors,
    resolve_encoding_axes,
)
from ghibli.iqm.diffusion import extract_diffusion_iqms
from ghibli.iqm.functional import extract_functional_iqms
from ghibli.iqm.structural import extract_structural_iqms


def _load_ctx(bids_phantom_dir: Path, modality: str) -> ScanContext:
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
        rng=np.random.default_rng(42),
        seed=42,
        device="cpu",
        bvals=loaded.bvals.copy() if loaded.bvals is not None else None,
        bvecs=loaded.bvecs.copy() if loaded.bvecs is not None else None,
    )


def _make_curved_tract_dwi(
    shape: tuple[int, int, int] = (28, 28, 20),
    n_b0: int = 3,
    n_dirs: int = 24,
    b_val: float = 1000.0,
    noise_sigma: float = 0.5,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a 4D DWI phantom containing a curved C-shaped WM tract in the x-y plane.

    Because the tract curves through oblique 45-degree tangents in x-y, flipping either
    bvec_x or bvec_y rotates v1 perpendicular to the arc and breaks lattice coherence,
    making it a crisp ground-truth test for cs_dmri fixel_coherence, fixel_chain_length,
    and gradient_table_ratio.
    """
    rng = np.random.default_rng(seed)
    sx, sy, sz = shape
    x, y, z = np.meshgrid(
        np.arange(sx, dtype=np.float64),
        np.arange(sy, dtype=np.float64),
        np.arange(sz, dtype=np.float64),
        indexing="ij",
    )
    cx, cy, cz = (sx - 1) / 2.0, (sy - 1) / 2.0, (sz - 1) / 2.0
    rx, ry, rz = sx * 0.42, sy * 0.42, sz * 0.40
    brain = ((x - cx) / rx) ** 2 + ((y - cy) / ry) ** 2 + ((z - cz) / rz) ** 2 <= 1.0

    # Circular arc centered at (cx, cy - 2) with radius 7.5 voxels, thickness 2.2 voxels,
    # spanning upper semicircle (y >= cy - 2) across central z slices
    arc_cy = cy - 2.0
    dx = x - cx
    dy = y - arc_cy
    rad = np.sqrt(dx * dx + dy * dy) + 1e-8
    tract = brain & (np.abs(rad - 7.5) <= 2.2) & (dy >= 0.0) & (np.abs(z - cz) <= 4.0)

    # Tangent vector to the arc in the x-y plane: (-dy/r, dx/r, 0)
    tx = -dy / rad
    ty = dx / rad

    # Fibonacci sphere directions for uniform q-space coverage
    indices = np.arange(n_dirs, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * indices / n_dirs)
    theta = np.pi * (1.0 + 5.0**0.5) * indices
    g_dirs = np.vstack([np.sin(phi) * np.cos(theta), np.sin(phi) * np.sin(theta), np.cos(phi)])

    bvals = np.concatenate([np.zeros(n_b0), np.full(n_dirs, b_val)])
    bvecs = np.hstack([np.zeros((3, n_b0)), g_dirs])

    n_vols = n_b0 + n_dirs
    data = np.zeros((*shape, n_vols), dtype=np.float32)
    s0 = np.where(brain, 100.0, 0.0)

    # Isotropic brain GM/background tissue (D = 0.9e-3 mm^2/s) vs anisotropic WM tract
    # (lambda_1 = 1.8e-3, lambda_2 = lambda_3 = 0.25e-3 => FA ~ 0.84)
    lam1, lam_perp, lam_iso = 1.8e-3, 0.25e-3, 0.9e-3
    for v in range(n_vols):
        if bvals[v] <= 50.0:
            sig = s0.copy()
        else:
            gx, gy, gz = g_dirs[:, v - n_b0]
            # Along tract: g^T D g = lam_perp + (lam1 - lam_perp) * (g . t)^2
            g_dot_t = gx * tx + gy * ty
            adc_tract = lam_perp + (lam1 - lam_perp) * (g_dot_t * g_dot_t)
            adc = np.where(tract, adc_tract, lam_iso)
            sig = s0 * np.exp(-bvals[v] * adc)
        if noise_sigma > 0.0:
            re = sig + rng.normal(0.0, noise_sigma, size=shape)
            im = rng.normal(0.0, noise_sigma, size=shape)
            sig = np.sqrt(re * re + im * im)
        data[..., v] = sig.astype(np.float32)

    return data, bvals, bvecs


def test_structural_new_iqms_cat12_mrqy_rpve_clip_gibbs(bids_phantom_dir: Path) -> None:
    base = _load_ctx(bids_phantom_dir, "T1w")
    zooms_aniso = (1.0, 1.0, 2.0)
    iqm_clean = extract_structural_iqms(base.data, zooms=zooms_aniso, affine=base.affine)

    # 1. CAT12 resolution matches exact RMS spacing
    expected_res = float(np.sqrt((1.0**2 + 1.0**2 + 2.0**2) / 3.0))
    assert abs(iqm_clean["cat_res"] - expected_res) < 1e-4

    # 2. Scale invariance of sharpness & CAT12 contrast ratios
    iqm_scaled = extract_structural_iqms(base.data * 500.0, zooms=zooms_aniso, affine=base.affine)
    assert abs(iqm_clean["laplacian_var"] - iqm_scaled["laplacian_var"]) < 1e-4
    assert abs(iqm_clean["tenengrad"] - iqm_scaled["tenengrad"]) < 1e-4
    assert abs(iqm_clean["cat_ncr"] - iqm_scaled["cat_ncr"]) < 1e-3

    # 3. CAT12 NCR rises under Rician noise even when air background is zero-masked
    noisy = _load_ctx(bids_phantom_dir, "T1w")
    RicianNoiseArtifact(severity=0.8).apply(noisy)
    iqm_noisy = extract_structural_iqms(noisy.data, zooms=zooms_aniso, affine=noisy.affine)
    assert iqm_noisy["cat_ncr"] > iqm_clean["cat_ncr"]

    # 4. CAT12 ICR rises under BiasField
    biased = _load_ctx(bids_phantom_dir, "T1w")
    BiasField(severity=0.9).apply(biased)
    iqm_bias = extract_structural_iqms(biased.data, zooms=zooms_aniso, affine=biased.affine)
    assert iqm_bias["cat_icr"] > iqm_clean["cat_icr"]

    # 5. GSR rises under Ghosting3D
    ghosted = _load_ctx(bids_phantom_dir, "T1w")
    Ghosting3D(severity=0.9).apply(ghosted)
    iqm_ghost = extract_structural_iqms(ghosted.data, zooms=zooms_aniso, affine=ghosted.affine)
    assert max(abs(iqm_ghost["gsr_x"]), abs(iqm_ghost["gsr_y"])) > max(
        abs(iqm_clean["gsr_x"]), abs(iqm_clean["gsr_y"])
    )

    # 6. Sharpness (laplacian_var, tenengrad) drops under smoothing; rPVE is finite
    blurred = ndimage.gaussian_filter(base.data, sigma=1.4)
    iqm_blur = extract_structural_iqms(blurred, zooms=zooms_aniso, affine=base.affine)
    assert iqm_blur["laplacian_var"] < iqm_clean["laplacian_var"]
    assert iqm_blur["tenengrad"] < iqm_clean["tenengrad"]
    assert iqm_blur["rpve_wm"] >= 0.0 and iqm_blur["rpve_gm"] >= 0.0 and iqm_blur["rpve_csf"] >= 0.0

    # 7. Intensity clipping fraction jumps on saturated volume
    p90 = float(np.percentile(base.data[base.data > 0], 90.0))
    clipped = np.clip(base.data, 0.0, p90)
    iqm_clip = extract_structural_iqms(clipped, zooms=zooms_aniso, affine=base.affine)
    assert iqm_clip["intensity_clip_fraction"] > iqm_clean["intensity_clip_fraction"] + 0.03

    # 8. Gibbs ringing index increases under GibbsRinging
    gibbs = _load_ctx(bids_phantom_dir, "T1w")
    GibbsRinging(severity=0.95).apply(gibbs)
    iqm_gibbs = extract_structural_iqms(gibbs.data, zooms=zooms_aniso, affine=gibbs.affine)
    assert iqm_gibbs["gibbs_ringing_index"] > iqm_clean["gibbs_ringing_index"]


def test_functional_new_iqms_gcor_fbirn_xcpd_venetian_and_outliers(bids_phantom_dir: Path) -> None:
    ctx = _load_ctx(bids_phantom_dir, "bold")
    iqm_clean = extract_functional_iqms(ctx.data, ctx.zooms)

    # 1. GCOR jumps sharply when all brain voxels share a coherent global oscillation
    arr_glob = ctx.data.copy()
    t = np.linspace(0.0, 4.0 * np.pi, arr_glob.shape[3], dtype=np.float32)
    arr_glob *= 1.0 + 0.08 * np.sin(t)[None, None, None, :]
    iqm_glob = extract_functional_iqms(arr_glob, ctx.zooms)
    assert iqm_glob["gcor"] > iqm_clean["gcor"] + 0.15
    assert 0.0 <= iqm_glob["gcor"] <= 1.0

    # 2. fBIRN pct_drift jumps on strong slow drift while detrended SFNR beats raw tSNR
    arr_drift = ctx.data.copy()
    ramp = np.linspace(1.0, 1.20, arr_drift.shape[3], dtype=np.float32)
    arr_drift *= ramp[None, None, None, :]
    iqm_drift = extract_functional_iqms(arr_drift, ctx.zooms)
    assert iqm_drift["pct_drift"] > iqm_clean["pct_drift"] + 10.0
    assert iqm_drift["sfnr"] > iqm_drift["tsnr"]

    # 3. AFNI outlier_vol_frac + XCP-D fd_dvars_corr respond to discrete burst motion TRs
    arr_burst = ctx.data.copy()
    for burst_t in (4, 9, 14):
        arr_burst[..., burst_t] = ndimage.shift(
            arr_burst[..., burst_t], shift=(1.8, -1.5, 0.5), order=1
        )
    iqm_burst = extract_functional_iqms(arr_burst, ctx.zooms)
    assert iqm_burst["outlier_vol_frac"] > iqm_clean["outlier_vol_frac"]
    assert iqm_burst["fd_dvars_corr"] > 0.3

    # 4. Venetian blind odd/even slice alternation
    arr_vb = ctx.data.copy()
    arr_vb[:, :, 0::2, 1::2] *= 1.15
    arr_vb[:, :, 1::2, 1::2] *= 0.85
    iqm_vb = extract_functional_iqms(arr_vb, ctx.zooms, slice_axis=2)
    assert iqm_vb["venetian_blind_index"] > iqm_clean["venetian_blind_index"] + 0.05

    # 5. FOV edge clipping rises when brain is cropped tightly
    cropped = ctx.data[12:-12, 12:-12, 6:-6, :]
    iqm_crop = extract_functional_iqms(cropped, ctx.zooms)
    assert iqm_crop["edge_clip_fraction"] > iqm_clean["edge_clip_fraction"]


def test_diffusion_new_iqms_cs_dmri_mppca_drift_and_venetian() -> None:
    data_clean, bvals, bvecs = _make_curved_tract_dwi(noise_sigma=0.8, seed=11)
    zooms = (2.0, 2.0, 2.0)
    iqm_clean = extract_diffusion_iqms(data_clean, zooms=zooms, bvals=bvals, bvecs=bvecs)

    # 1. Bookkeeping & MRIQC-dMRI parity
    assert iqm_clean["n_b0_volumes"] == 3.0
    assert iqm_clean["n_shells"] == 1.0
    assert iqm_clean["fber_b0"] > 10.0

    # 2. cs_dmri dwi_contrast_ratio, fixel_coherence, fixel_chain_length
    assert iqm_clean["dwi_contrast_ratio"] > 1.02
    assert iqm_clean["fixel_coherence"] > 0.55
    assert iqm_clean["fixel_chain_length"] > 4.0
    assert iqm_clean["gradient_table_ratio"] == 1.0

    # 3. cs_dmri gradient_table_ratio detects flipped bvec_x on curved tract!
    bvecs_flipped = bvecs.copy()
    bvecs_flipped[0, :] *= -1.0
    iqm_flip = extract_diffusion_iqms(data_clean, zooms=zooms, bvals=bvals, bvecs=bvecs_flipped)
    assert iqm_flip["gradient_table_ratio"] > 1.25
    assert iqm_flip["fixel_coherence"] < iqm_clean["fixel_coherence"]

    # 4. MP-PCA background-free thermal noise scales with noise sigma (even with zero air)
    data_hi_noise, _, _ = _make_curved_tract_dwi(noise_sigma=6.0, seed=12)
    iqm_noisy = extract_diffusion_iqms(data_hi_noise, zooms=zooms, bvals=bvals, bvecs=bvecs)
    assert iqm_noisy["mppca_sigma"] > iqm_clean["mppca_sigma"] * 3.0
    assert 0.0 <= iqm_noisy["mppca_rank_ratio"] <= 1.0
    assert iqm_noisy["fixel_coherence"] < iqm_clean["fixel_coherence"]

    # 5. MRIQC-dMRI fa_degenerate_ppm jumps when negative/corrupted voxels appear
    data_deg = data_clean.copy()
    data_deg[10:18, 10:18, 8:12, 3:] = 0.0
    iqm_deg = extract_diffusion_iqms(data_deg, zooms=zooms, bvals=bvals, bvecs=bvecs)
    assert iqm_deg["fa_degenerate_ppm"] > iqm_clean["fa_degenerate_ppm"] + 1000.0

    # 6. PreQual/fBIRN b0_drift_pct detects repeated b0 signal drift
    data_drift = data_clean.copy()
    data_drift[..., 1] *= 1.06
    data_drift[..., 2] *= 1.12
    iqm_drift = extract_diffusion_iqms(data_drift, zooms=zooms, bvals=bvals, bvecs=bvecs)
    assert iqm_drift["b0_drift_pct"] > 10.0

    # 7. DTIPrep/PreQual interleaved_slice_ratio detects Venetian blind odd/even alternation
    data_vb = data_clean.copy()
    data_vb[:, :, 0::2, 3:] *= 1.15
    data_vb[:, :, 1::2, 3:] *= 0.85
    iqm_vb = extract_diffusion_iqms(data_vb, zooms=zooms, bvals=bvals, bvecs=bvecs, slice_axis=2)
    assert iqm_vb["interleaved_slice_ratio"] > iqm_clean["interleaved_slice_ratio"] + 0.10
