"""Image-domain scanner/site physics profiles inducing location, scale, and covariance effects.

Split cleanly into two physical stages:
1. Pre-acquisition scanner profile (Stage SITE_PRE):
   - Tissue contrast transfer function (MONAI AdjustContrast gamma + gain + offset)
   - Anisotropic scanner reconstruction PSF (Gaussian smoothing kernel)
   - Static receive-coil B1 sensitivity profile (deterministic low-order polynomial + small jitter)
   - Subtle gradient nonlinearity / isotropic-anisotropic voxel scaling
2. Reconstruction noise floor (Stage NOISE_DRIFT):
   - Multi-coil Non-Central Chi (L coils) + spatial parallel-imaging g-factor noise floor

Supports `site.passthrough=True` for untouched native real-scanner baselines (bit-for-bit identity at s=0).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.transforms import AdjustContrast
from scipy import ndimage

from ghibli.artifacts.base import ScanContext
from ghibli.artifacts.noise import apply_noncentral_chi_noise
from ghibli.config import SiteProfileConfig


def _build_polynomial_bias(
    spatial_shape: tuple[int, int, int],
    coeffs: tuple[float, float, float],
    order: int,
    jitter: np.ndarray,
) -> np.ndarray:
    """Construct a reproducible low-order 3D coil sensitivity field centered at 1.0."""
    xs = np.linspace(-1.0, 1.0, spatial_shape[0], dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, spatial_shape[1], dtype=np.float32)
    zs = np.linspace(-1.0, 1.0, spatial_shape[2], dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")

    cx = float(coeffs[0] + jitter[0])
    cy = float(coeffs[1] + jitter[1])
    cz = float(coeffs[2] + jitter[2])

    log_field = cx * gx + cy * gy + cz * gz
    if order >= 2:
        log_field = log_field + 0.45 * (
            cx * (gx**2 - 0.33) + cy * (gy**2 - 0.33) + cz * (gz**2 - 0.33)
        )
    if order >= 3:
        log_field = log_field + 0.25 * (cx * gx * gy + cy * gy * gz + cz * gx * gz)

    field = np.exp(np.clip(log_field, -0.75, 0.75)).astype(np.float32)
    return field


def _run_with_site_rng(
    ctx: ScanContext,
    site_rng: np.random.Generator,
    transform: Any,
) -> dict[str, Any]:
    """Run a physical transform using `site_rng` without advancing session `ctx.rng`."""
    orig_rng = ctx.rng
    ctx.rng = site_rng
    try:
        rec = transform.apply(ctx)
        return dict(rec.params)
    finally:
        ctx.rng = orig_rng


def apply_site_pre_profile(
    ctx: ScanContext,
    site: SiteProfileConfig,
) -> dict[str, Any]:
    """Apply Stage SITE_PRE intrinsic scanner physics (or exact no-op if `site.passthrough`)."""
    if site.passthrough:
        return {
            "site_id": site.site_id,
            "passthrough": True,
            "realized_gamma": 1.0,
            "realized_gain": 1.0,
            "realized_offset": 0.0,
            "realized_psf_sigma": [0.0, 0.0, 0.0],
            "realized_voxel_scale": [1.0, 1.0, 1.0],
            "coil_count": site.coil_count,
            "site_inu_span": 0.0,
            "site_epi_pe_direction": "",
            "site_epi_susceptibility": 0.0,
            "site_nyquist_ghost": 0.0,
            "site_eddy_scale": 0.0,
        }

    # In coupled trajectory mode, draw site jitter from dedicated site_seed so site physics stay fixed
    site_rng = np.random.default_rng(ctx.site_seed) if ctx.site_seed is not None else ctx.rng

    j = site.jitter_scale
    gamma = float(np.clip(site.contrast_gamma * (1.0 + site_rng.normal(0.0, 0.25 * j)), 0.45, 2.2))
    gain = float(np.clip(site.intensity_gain * (1.0 + site_rng.normal(0.0, 0.35 * j)), 0.4, 3.0))
    offset = float(site.intensity_offset + site_rng.normal(0.0, 0.05 * j))
    psf = tuple(
        max(0.0, float(s * (1.0 + site_rng.normal(0.0, 0.25 * j)))) for s in site.psf_sigma_vox
    )
    vox_scale = tuple(
        float(np.clip(vs * (1.0 + site_rng.normal(0.0, 0.03 * j)), 0.96, 1.04))
        for vs in site.voxel_scale
    )

    # Record active scanner hardware properties on ctx for site-vs-session artifact composition
    ctx.site_coil_count = int(site.coil_count)
    ctx.site_g_factor_strength = float(site.g_factor_strength)
    ctx.site_gain = gain

    arr = ctx.data.astype(np.float32, copy=True)
    ref_scale = max(ctx.priors.fg_p95, 1e-6)

    if abs(gamma - 1.0) > 1e-3:
        normed = np.clip(arr / ref_scale, 0.0, 2.5)
        t = torch.from_numpy(normed).to(ctx.torch_device)
        adj = AdjustContrast(gamma=gamma)
        out_t = adj(t)
        if isinstance(out_t, torch.Tensor):
            arr = out_t.detach().cpu().numpy().astype(np.float32) * ref_scale
        else:
            arr = np.asarray(out_t, dtype=np.float32) * ref_scale

    if abs(offset) > 1e-5:
        # Apply intensity offset smoothly inside the full head foreground so background air stays
        # free of a flat DC pedestal while extracranial scalp does not get an artificial dark ring.
        offset_support = (
            ctx.priors.head_mask if ctx.priors.head_mask is not None else ctx.priors.brain_mask
        )
        fg_soft = ndimage.gaussian_filter(
            ndimage.binary_dilation(offset_support, iterations=2).astype(np.float32),
            sigma=2.0,
        )
        fg_soft = np.clip(fg_soft, 0.0, 1.0)
        if arr.ndim == 4:
            arr = np.maximum(arr * gain + (offset * ref_scale) * fg_soft[..., None], 0.0)
        else:
            arr = np.maximum(arr * gain + (offset * ref_scale) * fg_soft, 0.0)
    else:
        arr = np.maximum(arr * gain, 0.0)

    if any(s > 0.05 for s in psf):
        if arr.ndim == 4:
            for t_idx in range(arr.shape[3]):
                arr[..., t_idx] = ndimage.gaussian_filter(
                    arr[..., t_idx], sigma=psf, mode="nearest"
                )
        else:
            arr = ndimage.gaussian_filter(arr, sigma=psf, mode="nearest")

    site_inu_span = 0.0
    if any(abs(c) > 1e-4 for c in site.bias_coeffs):
        bias_jitter = site_rng.normal(0.0, 0.15 * j, size=3)
        b1_field = _build_polynomial_bias(
            ctx.spatial_shape, site.bias_coeffs, site.bias_order, bias_jitter
        )
        brain_med = float(np.median(b1_field[ctx.priors.brain_mask]))
        if brain_med > 1e-4:
            b1_field = b1_field / brain_med
        brain_b1 = b1_field[ctx.priors.brain_mask]
        site_inu_span = float(np.percentile(brain_b1, 95) - np.percentile(brain_b1, 5))
        log_b1 = np.log(np.clip(b1_field, 1e-4, 1e4)).astype(np.float32)
        ctx.site_bias_log_field = (
            log_b1 - float(np.median(log_b1[ctx.priors.brain_mask]))
        ).astype(np.float32)
        ctx.site_inu_span = site_inu_span
        if arr.ndim == 4:
            arr = arr * b1_field[..., None]
        else:
            arr = arr * b1_field
    else:
        ctx.site_bias_log_field = None
        ctx.site_inu_span = 0.0

    if any(abs(vs - 1.0) > 2e-3 for vs in vox_scale):
        center = np.array(ctx.spatial_shape, dtype=np.float64) / 2.0
        inv_mat = np.diag([1.0 / vox_scale[0], 1.0 / vox_scale[1], 1.0 / vox_scale[2]])
        shift = center - inv_mat @ center
        if arr.ndim == 4:
            for t_idx in range(arr.shape[3]):
                arr[..., t_idx] = ndimage.affine_transform(
                    arr[..., t_idx], matrix=inv_mat, offset=shift, order=1, mode="nearest"
                )
        else:
            arr = ndimage.affine_transform(
                arr, matrix=inv_mat, offset=shift, order=1, mode="nearest"
            )

    ctx.data = np.maximum(arr.astype(np.float32), 0.0)

    # Optional scanner-level 4D EPI/DWI hardware baselines (strictly no-op on 3D structural scans or 0.0)
    realized_epi_susc = 0.0
    realized_eddy = 0.0
    realized_nyquist = 0.0
    realized_pe_dir = ""

    if ctx.modality in ("bold", "dwi"):
        if site.epi_pe_direction is not None:
            realized_pe_dir = str(site.epi_pe_direction)
            pe_map = {
                "AP": (1, 0, -1.0),
                "PA": (1, 0, 1.0),
                "LR": (0, 1, -1.0),
                "RL": (0, 1, 1.0),
            }
            pe_ax, ro_ax, pe_sign = pe_map[realized_pe_dir]
            ctx.pe_axis = pe_ax
            ctx.readout_axis = ro_ax
            ctx.metadata["site_epi_pe_direction"] = realized_pe_dir
            ctx.metadata["site_epi_pe_sign"] = pe_sign

        if site.epi_susceptibility_baseline > 0.0:
            from ghibli.artifacts.physics import EPISusceptibilityDistortion

            susc_eff = float(
                np.clip(
                    site.epi_susceptibility_baseline * (1.0 + site_rng.normal(0.0, 0.15 * j)),
                    0.0,
                    1.0,
                )
            )
            if susc_eff > 1e-4:
                realized_epi_susc = susc_eff
                susc_params: dict[str, Any] = {
                    "max_shift_vox": 3.6 * susc_eff,
                    "dropout_strength": 0.55 * susc_eff,
                }
                if "site_epi_pe_sign" in ctx.metadata:
                    susc_params["pe_sign"] = float(ctx.metadata["site_epi_pe_sign"])
                _run_with_site_rng(
                    ctx, site_rng, EPISusceptibilityDistortion(severity=susc_eff, params=susc_params)
                )

        if ctx.modality == "dwi" and ctx.is_4d and site.eddy_baseline_scale > 0.0:
            from ghibli.artifacts.physics import EddyCurrentsDWI

            eddy_eff = float(
                np.clip(
                    site.eddy_baseline_scale * (1.0 + site_rng.normal(0.0, 0.15 * j)),
                    0.0,
                    1.0,
                )
            )
            if eddy_eff > 1e-4:
                realized_eddy = eddy_eff
                _run_with_site_rng(
                    ctx,
                    site_rng,
                    EddyCurrentsDWI(
                        severity=eddy_eff,
                        params={
                            "max_shear": 0.040 * eddy_eff,
                            "max_scale": 0.035 * eddy_eff,
                            "max_shift_vox": 1.6 * eddy_eff,
                        },
                    ),
                )

        if site.nyquist_ghost_baseline > 0.0:
            from ghibli.artifacts.kspace import NyquistN2Ghost

            nyq_eff = float(
                np.clip(
                    site.nyquist_ghost_baseline * (1.0 + site_rng.normal(0.0, 0.15 * j)),
                    0.0,
                    1.0,
                )
            )
            if nyq_eff > 1e-4:
                realized_nyquist = nyq_eff
                _run_with_site_rng(
                    ctx,
                    site_rng,
                    NyquistN2Ghost(
                        severity=nyq_eff,
                        params={
                            "phase_error_rad": 0.25 * nyq_eff,
                            "amp_error": 0.06 * nyq_eff,
                        },
                    ),
                )

    return {
        "site_id": site.site_id,
        "passthrough": False,
        "realized_gamma": round(gamma, 4),
        "realized_gain": round(gain, 4),
        "realized_offset": round(offset, 4),
        "realized_psf_sigma": [round(s, 4) for s in psf],
        "realized_voxel_scale": [round(v, 4) for v in vox_scale],
        "coil_count": site.coil_count,
        "site_inu_span": round(site_inu_span, 4),
        "site_epi_pe_direction": realized_pe_dir,
        "site_epi_susceptibility": round(realized_epi_susc, 4),
        "site_nyquist_ghost": round(realized_nyquist, 4),
        "site_eddy_scale": round(realized_eddy, 4),
    }


def apply_site_noise_floor(
    ctx: ScanContext,
    site: SiteProfileConfig,
) -> dict[str, Any]:
    """Apply Stage NOISE_DRIFT site-specific coil noise floor & optional BOLD drift baseline."""
    if site.passthrough:
        return {
            "site_noise_sigma_rel": 0.0,
            "site_noise_sigma_abs": 0.0,
            "site_g_factor": 0.0,
            "site_drift_rate": 0.0,
            "coil_count": site.coil_count,
            "background_air_masking": False,
            "passthrough": True,
        }

    site_rng = (
        np.random.default_rng((ctx.site_seed + 17) % (2**31 - 1))
        if ctx.site_seed is not None
        else ctx.rng
    )

    j = site.jitter_scale
    sigma_rel = 0.0
    sigma_abs = 0.0
    g_strength = float(site.g_factor_strength)

    if site.noise_sigma_rel > 0.0:
        sigma_rel = max(0.001, float(site.noise_sigma_rel * (1.0 + site_rng.normal(0.0, 0.20 * j))))
        g_strength = max(
            0.0, float(site.g_factor_strength * (1.0 + site_rng.normal(0.0, 0.15 * j)))
        )
        sigma_target = sigma_rel * ctx.priors.fg_median * ctx.site_gain
        # Respect excess_variance calibration so site coil noise accounts for native scanner noise sigma_0
        if ctx.noise_calibration == "excess_variance" and ctx.baseline_noise_sigma > 0.0:
            native_scaled = ctx.baseline_noise_sigma * ctx.site_gain
            sigma_abs = float(np.sqrt(max(sigma_target**2 - native_scaled**2, 0.0)))
        else:
            sigma_abs = float(sigma_target)
        noise_seed = int(site_rng.integers(0, 2**31 - 1))

        if sigma_abs > 1e-6:
            ctx.data = apply_noncentral_chi_noise(
                ctx.data,
                sigma=sigma_abs,
                coil_count=site.coil_count,
                g_factor_strength=g_strength,
                seed=noise_seed,
                device=ctx.torch_device,
            )

    # Record realized site noise state for session RicianNoiseArtifact inheritance & quadrature accounting
    ctx.site_coil_count = int(site.coil_count)
    ctx.site_g_factor_strength = g_strength
    ctx.site_noise_sigma_abs = sigma_abs

    realized_drift = 0.0
    if ctx.modality == "bold" and ctx.is_4d and site.drift_rate_baseline > 0.0:
        from ghibli.artifacts.noise import TemporalDrift

        drift_eff = float(
            np.clip(
                site.drift_rate_baseline * (1.0 + site_rng.normal(0.0, 0.20 * j)),
                0.0,
                1.0,
            )
        )
        if drift_eff > 1e-4:
            realized_drift = drift_eff
            sign_lin = float(site_rng.choice([-1.0, 1.0]))
            sign_quad = float(site_rng.choice([-1.0, 1.0]))
            _run_with_site_rng(
                ctx,
                site_rng,
                TemporalDrift(
                    severity=drift_eff,
                    params={
                        "linear_amp": 0.030 * drift_eff * sign_lin,
                        "quad_amp": 0.012 * drift_eff * sign_quad,
                        "sin_amp": 0.008 * drift_eff,
                    },
                ),
            )

    if site.background_air_masking:
        head_support = (
            ctx.priors.head_mask if ctx.priors.head_mask is not None else ctx.priors.brain_mask
        )
        air_mask = ~ndimage.binary_dilation(head_support, iterations=3)
        if np.any(air_mask):
            if ctx.data.ndim == 4:
                ctx.data[air_mask, :] = 0.0
            else:
                ctx.data[air_mask] = 0.0

    return {
        "site_noise_sigma_rel": round(sigma_rel, 5),
        "site_noise_sigma_abs": round(sigma_abs, 5),
        "site_g_factor": round(g_strength, 4),
        "site_drift_rate": round(realized_drift, 4),
        "coil_count": site.coil_count,
        "background_air_masking": bool(site.background_air_masking),
        "passthrough": False,
    }
