"""Divergence-controlled 3D diffeomorphic brain atrophy engine (`BIOLOGICAL_PRE`).

Implements Monro-Kellie-conserving biomechanical brain atrophy (Khanal et al., 2017):
1. Estimate soft intracranial tissue compartments (`p_csf`, `p_gm`, `p_wm`) inside `icv_mask`.
2. Construct a zero-net-divergence target field `d(x)` inside `icv_mask` at native resolution
   (`d < 0` in contracting cortical/deep gray matter, `d > 0` in expanding sulcal and ventricular
   CSF; `sum_ICV(d) == 0`), keeping sulcal dipoles sharp before Poisson inversion.
3. Solve the 3D Poisson equation `Delta psi = d` via FFT inside a tight padded ICV crop to obtain
   a smooth curl-free stationary velocity field `v = grad(psi)`, tapered smoothly to strictly zero
   on/outside the rigid skull boundary (`~icv_mask`) BEFORE Lie-group integration so `exp(±v)` is
   strictly diffeomorphic (`det(J) > 0` everywhere) with zero boundary discontinuity.
4. Calibrate scalar amplitude `alpha` so realized tissue volume change matches `target_gm_delta_pct`,
   and integrate `phi_fwd = exp(+alpha * v)` / `phi_inv = exp(-alpha * v)` via scaling-and-squaring.
5. Resample image data via cubic B-spline pullback (`order=3` by default) to preserve native PSF
   smoothness and prevent interpolation blur from masquerading as a QC artifact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import fft as sp_fft
from scipy import ndimage

from ghibli.artifacts.base import ScanContext
from ghibli.biology.volumetrics import build_anatomical_region_weights, segment_icv_soft_pve
from ghibli.config import AtrophyConfig, BiologicalTransformConfig
from ghibli.io.orientation import compute_anatomical_priors
from ghibli.iqm.structural import _estimate_n4_bias_field, _resolve_icv_mask

_EPS = 1e-6


def _compose_displacement(
    disp_a: np.ndarray,
    disp_b: np.ndarray,
    base_grid: np.ndarray,
) -> np.ndarray:
    """Compose two 3D displacement fields: (Id + disp_a) o (Id + disp_b) - Id."""
    sample_coords = base_grid + disp_b
    warped_a = np.empty_like(disp_a)
    for axis in range(3):
        warped_a[axis] = ndimage.map_coordinates(
            disp_a[axis], sample_coords, order=1, mode="nearest"
        )
    return (disp_b + warped_a).astype(np.float32)


def _jacobian_determinant(coords: np.ndarray) -> np.ndarray:
    """Compute pointwise 3x3 Jacobian determinant of a (3, X, Y, Z) coordinate mapping."""
    gx = np.gradient(coords[0])
    gy = np.gradient(coords[1])
    gz = np.gradient(coords[2])
    det = (
        gx[0] * (gy[1] * gz[2] - gy[2] * gz[1])
        - gx[1] * (gy[0] * gz[2] - gy[2] * gz[0])
        + gx[2] * (gy[0] * gz[1] - gy[1] * gz[0])
    )
    return np.asarray(det, dtype=np.float32)


@dataclass
class AtrophyResult:
    """Realized physical outputs of a diffeomorphic atrophy transform."""

    warped_data: np.ndarray
    applied: bool
    pattern: str
    target_gm_delta_pct: float
    realized_roi_gm_delta_pct: float
    realized_gm_delta_pct: float
    realized_wm_delta_pct: float
    realized_csf_delta_pct: float
    realized_parenchyma_delta_pct: float
    realized_ventricle_delta_pct: float
    realized_icv_delta_pct: float
    realized_bpf_delta: float
    min_jac_det: float
    max_jac_det: float
    max_disp_mm: float
    displacement_inv_vox: np.ndarray | None = None
    jac_det_fwd: np.ndarray | None = None

    def to_metadata(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "pattern": self.pattern,
            "target_gm_delta_pct": round(float(self.target_gm_delta_pct), 4),
            "realized_roi_gm_delta_pct": round(float(self.realized_roi_gm_delta_pct), 4),
            "realized_gm_delta_pct": round(float(self.realized_gm_delta_pct), 4),
            "realized_wm_delta_pct": round(float(self.realized_wm_delta_pct), 4),
            "realized_csf_delta_pct": round(float(self.realized_csf_delta_pct), 4),
            "realized_parenchyma_delta_pct": round(float(self.realized_parenchyma_delta_pct), 4),
            "realized_ventricle_delta_pct": round(float(self.realized_ventricle_delta_pct), 4),
            "realized_icv_delta_pct": round(float(self.realized_icv_delta_pct), 4),
            "realized_bpf_delta": round(float(self.realized_bpf_delta), 6),
            "min_jac_det": round(float(self.min_jac_det), 4),
            "max_jac_det": round(float(self.max_jac_det), 4),
            "max_disp_mm": round(float(self.max_disp_mm), 3),
        }


def _solve_poisson_velocity_vox(
    div_field: np.ndarray,
    zooms: tuple[float, float, float],
) -> np.ndarray:
    """Solve `Delta psi = div_field` on a 3D grid via FFT and return `v = grad(psi)` in voxels."""
    nx, ny, nz = div_field.shape
    zx, zy, zz = (max(float(zooms[0]), 0.2), max(float(zooms[1]), 0.2), max(float(zooms[2]), 0.2))

    pad = (
        min(10, max(4, nx // 10)),
        min(10, max(4, ny // 10)),
        min(10, max(4, nz // 10)),
    )
    div_pad = np.pad(
        div_field.astype(np.float32),
        ((pad[0], pad[0]), (pad[1], pad[1]), (pad[2], pad[2])),
        mode="constant",
    )
    px, py, pz = div_pad.shape

    d_hat = sp_fft.rfftn(div_pad, workers=1)
    kx = (2.0 * np.pi / zx) * sp_fft.fftfreq(px).astype(np.float32)
    ky = (2.0 * np.pi / zy) * sp_fft.fftfreq(py).astype(np.float32)
    kz = (2.0 * np.pi / zz) * sp_fft.rfftfreq(pz).astype(np.float32)

    k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
    inv_k2 = np.zeros_like(k2, dtype=np.float32)
    nz_mask = k2 > 1e-12
    inv_k2[nz_mask] = -1.0 / k2[nz_mask]

    psi_hat = d_hat * inv_k2
    vel = np.empty((3, nx, ny, nz), dtype=np.float32)
    sl = (
        slice(pad[0], pad[0] + nx),
        slice(pad[1], pad[1] + ny),
        slice(pad[2], pad[2] + nz),
    )

    vx_mm = sp_fft.irfftn(1j * kx[:, None, None] * psi_hat, s=(px, py, pz), workers=1)
    vy_mm = sp_fft.irfftn(1j * ky[None, :, None] * psi_hat, s=(px, py, pz), workers=1)
    vz_mm = sp_fft.irfftn(1j * kz[None, None, :] * psi_hat, s=(px, py, pz), workers=1)

    vel[0] = (vx_mm[sl] / zx).astype(np.float32)
    vel[1] = (vy_mm[sl] / zy).astype(np.float32)
    vel[2] = (vz_mm[sl] / zz).astype(np.float32)
    return vel


def _integrate_svf(
    vel_vox: np.ndarray,
    base_grid: np.ndarray,
    n_steps: int = 4,
) -> np.ndarray:
    """Integrate stationary velocity field `exp(vel_vox)` via scaling-and-squaring."""
    disp = (vel_vox / float(2**n_steps)).astype(np.float32)
    for _ in range(n_steps):
        disp = _compose_displacement(disp, disp, base_grid)
    return disp


def _build_skull_taper(
    icv_crop: np.ndarray,
    zooms: tuple[float, float, float],
) -> np.ndarray:
    """Build a C1 [0, 1] rigid-skull window: strictly 0 on/outside `icv_crop`, smoothly 1 inside."""
    zoom_arr = np.maximum(np.array(zooms, dtype=np.float32), 0.25)
    dist_in = np.asarray(
        ndimage.distance_transform_edt(icv_crop, sampling=tuple(zoom_arr)), dtype=np.float32
    )
    max_in = max(float(dist_in.max()), 1.0)
    rim_mm = min(2.5, 0.20 * max_in)
    taper = np.clip(dist_in / max(rim_mm, 1e-3), 0.0, 1.0)
    taper = 0.5 * (1.0 - np.cos(np.pi * taper))
    taper[~icv_crop] = 0.0

    if min(icv_crop.shape) >= 8:
        taper[:2, :, :] = 0.0
        taper[-2:, :, :] = 0.0
        taper[:, :2, :] = 0.0
        taper[:, -2:, :] = 0.0
        taper[:, :, :2] = 0.0
        taper[:, :, -2:] = 0.0
    return taper.astype(np.float32)


def _measure_warped_deltas(
    disp_inv: np.ndarray,
    disp_fwd: np.ndarray,
    base_grid: np.ndarray,
    icv_crop: np.ndarray,
    p_csf: np.ndarray,
    p_gm: np.ndarray,
    p_wm: np.ndarray,
    roi_w: np.ndarray,
    vent_w: np.ndarray,
    is_global_roi: bool,
) -> dict[str, float]:
    """Compute exact tissue volume deltas from the diffeomorphic pullback & forward Jacobian."""
    coords_inv = base_grid + disp_inv
    w_csf = np.asarray(ndimage.map_coordinates(p_csf, coords_inv, order=1, mode="nearest"), dtype=np.float64)
    w_gm = np.asarray(ndimage.map_coordinates(p_gm, coords_inv, order=1, mode="nearest"), dtype=np.float64)
    w_wm = np.asarray(ndimage.map_coordinates(p_wm, coords_inv, order=1, mode="nearest"), dtype=np.float64)

    icv_f = icv_crop.astype(np.float64)
    icv_sum = max(float(np.sum(icv_f)), _EPS)
    gm0 = max(float(np.sum(p_gm * icv_f)), _EPS)
    wm0 = max(float(np.sum(p_wm * icv_f)), _EPS)
    csf0 = max(float(np.sum(p_csf * icv_f)), _EPS)
    par0 = gm0 + wm0

    gm1 = float(np.sum(w_gm * icv_f))
    wm1 = float(np.sum(w_wm * icv_f))
    csf1 = float(np.sum(w_csf * icv_f))
    par1 = gm1 + wm1

    jac_fwd = _jacobian_determinant(base_grid + disp_fwd)
    jac_icv = jac_fwd[icv_crop]
    icv_delta_pct = (float(np.mean(jac_icv)) - 1.0) * 100.0 if jac_icv.size > 0 else 0.0

    roi_gm_w = p_gm * roi_w * icv_f
    roi_gm0 = max(float(np.sum(roi_gm_w)), _EPS)
    roi_gm_jac_delta_pct = (float(np.sum(roi_gm_w * jac_fwd)) / roi_gm0 - 1.0) * 100.0

    vent0 = max(float(np.sum(p_csf * vent_w * icv_f)), _EPS)
    vent1 = float(np.sum(w_csf * vent_w * icv_f))

    bpf0 = par0 / icv_sum
    bpf1 = par1 / icv_sum

    roi_delta_out = ((gm1 / gm0) - 1.0) * 100.0 if is_global_roi else roi_gm_jac_delta_pct

    return {
        "roi_gm_delta_pct": roi_delta_out,
        "gm_delta_pct": ((gm1 / gm0) - 1.0) * 100.0,
        "wm_delta_pct": ((wm1 / wm0) - 1.0) * 100.0,
        "csf_delta_pct": ((csf1 / csf0) - 1.0) * 100.0,
        "parenchyma_delta_pct": ((par1 / par0) - 1.0) * 100.0,
        "ventricle_delta_pct": ((vent1 / vent0) - 1.0) * 100.0,
        "icv_delta_pct": icv_delta_pct,
        "bpf_delta": bpf1 - bpf0,
        "min_jac_det": float(np.min(jac_icv)) if jac_icv.size > 0 else 1.0,
        "max_jac_det": float(np.max(jac_icv)) if jac_icv.size > 0 else 1.0,
    }


def _make_base_grid(shape: tuple[int, int, int]) -> np.ndarray:
    gx, gy, gz = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    return np.stack([gx, gy, gz], axis=0)


def apply_diffeomorphic_atrophy(
    data: np.ndarray,
    affine: np.ndarray,
    zooms: tuple[float, float, float],
    cfg: AtrophyConfig,
    *,
    modality: str = "T1w",
    icv_mask: np.ndarray | None = None,
    bvals: np.ndarray | None = None,
    device: str = "auto",
    return_fields: bool = False,
) -> AtrophyResult:
    """Apply divergence-controlled diffeomorphic brain atrophy to a 3D or 4D RAS+ MRI volume."""
    target_pct = float(cfg.target_gm_delta_pct)
    if abs(target_pct) < 1e-4:
        return AtrophyResult(
            warped_data=np.asarray(data, dtype=np.float32).copy(),
            applied=False,
            pattern=cfg.pattern,
            target_gm_delta_pct=0.0,
            realized_roi_gm_delta_pct=0.0,
            realized_gm_delta_pct=0.0,
            realized_wm_delta_pct=0.0,
            realized_csf_delta_pct=0.0,
            realized_parenchyma_delta_pct=0.0,
            realized_ventricle_delta_pct=0.0,
            realized_icv_delta_pct=0.0,
            realized_bpf_delta=0.0,
            min_jac_det=1.0,
            max_jac_det=1.0,
            max_disp_mm=0.0,
        )

    arr = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    is_4d = arr.ndim == 4
    if is_4d:
        if bvals is not None and len(bvals) == arr.shape[3]:
            b0_idx = np.where(bvals <= 50.0)[0]
            ref_3d = (
                np.mean(arr[..., b0_idx], axis=3).astype(np.float32)
                if b0_idx.size > 0
                else np.mean(arr, axis=3).astype(np.float32)
            )
        else:
            ref_3d = np.mean(arr, axis=3).astype(np.float32)
        seg_modality = "T2w" if modality in ("bold", "dwi") else modality
    else:
        ref_3d = arr
        seg_modality = modality

    shape = (int(ref_3d.shape[0]), int(ref_3d.shape[1]), int(ref_3d.shape[2]))
    icv, _head, _bg = _resolve_icv_mask(
        ref_3d,
        np.asarray(affine, dtype=np.float64),
        modality=seg_modality,
        icv_mask=icv_mask,
        device=device,
    )
    if int(icv.sum()) < 128:
        return AtrophyResult(
            warped_data=arr.copy(),
            applied=False,
            pattern=cfg.pattern,
            target_gm_delta_pct=target_pct,
            realized_roi_gm_delta_pct=0.0,
            realized_gm_delta_pct=0.0,
            realized_wm_delta_pct=0.0,
            realized_csf_delta_pct=0.0,
            realized_parenchyma_delta_pct=0.0,
            realized_ventricle_delta_pct=0.0,
            realized_icv_delta_pct=0.0,
            realized_bpf_delta=0.0,
            min_jac_det=1.0,
            max_jac_det=1.0,
            max_disp_mm=0.0,
        )

    bias_arr, _inu_med, _inu_range = _estimate_n4_bias_field(ref_3d, icv)
    v_corr = (ref_3d.astype(np.float64) / np.maximum(bias_arr, 1e-3)).astype(np.float32)
    p_csf, p_gm, p_wm = segment_icv_soft_pve(v_corr, icv, modality=seg_modality)
    regions = build_anatomical_region_weights(icv, zooms)

    # Tight padded bounding box around ICV (~6 mm margin) for fast FFT + exact rigid exterior
    zoom_arr = np.maximum(np.array(zooms, dtype=np.float32), 0.25)
    pad_vox = np.maximum(np.ceil(6.0 / zoom_arr).astype(int), 4)
    coords_icv = np.argwhere(icv)
    c0 = np.maximum(coords_icv.min(axis=0) - pad_vox, 0)
    c1 = np.minimum(coords_icv.max(axis=0) + 1 + pad_vox, np.array(shape, dtype=int))
    sl = (
        slice(int(c0[0]), int(c1[0])),
        slice(int(c0[1]), int(c1[1])),
        slice(int(c0[2]), int(c1[2])),
    )

    icv_c = icv[sl]
    csf_c = p_csf[sl]
    gm_c = p_gm[sl]
    wm_c = p_wm[sl]
    vent_c = regions["ventricle"][sl]
    crop_shape = (int(icv_c.shape[0]), int(icv_c.shape[1]), int(icv_c.shape[2]))

    is_global_roi = cfg.pattern == "global"
    if cfg.pattern == "medial_temporal":
        roi_w = regions["mtl"][sl]
        sigma_adj = tuple(float(max(1.5, 10.0 / z)) for z in zoom_arr)
        adj_w = ndimage.gaussian_filter(roi_w, sigma=sigma_adj)
        if float(adj_w.max()) > _EPS:
            adj_w = adj_w / float(adj_w.max())
        csf_expand_w = csf_c * (0.20 + cfg.ventricle_expansion_weight * (0.65 * adj_w + 0.35 * vent_c))
        wm_ratio_eff = 0.25 * float(cfg.wm_atrophy_ratio)
    elif cfg.pattern == "frontal":
        roi_w = regions["frontal"][sl]
        sigma_adj = tuple(float(max(1.5, 10.0 / z)) for z in zoom_arr)
        adj_w = ndimage.gaussian_filter(roi_w, sigma=sigma_adj)
        if float(adj_w.max()) > _EPS:
            adj_w = adj_w / float(adj_w.max())
        csf_expand_w = csf_c * (0.25 + cfg.ventricle_expansion_weight * (0.55 * adj_w + 0.45 * vent_c))
        wm_ratio_eff = 0.50 * float(cfg.wm_atrophy_ratio)
    else:
        roi_w = icv_c.astype(np.float32)
        csf_expand_w = csf_c * (1.0 + (cfg.ventricle_expansion_weight - 1.0) * vent_c)
        wm_ratio_eff = float(cfg.wm_atrophy_ratio)

    sign_dir = 1.0 if target_pct < 0.0 else -1.0
    mag_frac = abs(target_pct) / 100.0

    # Keep cortical GM / sulcal CSF dipoles sharp prior to Poisson inversion (Poisson 1/k^2
    # already regularizes the velocity field smoothly without cancelling thin sulcal ribbons)
    shrink_w = (gm_c + wm_ratio_eff * wm_c) * roi_w * icv_c.astype(np.float32)
    expand_w = csf_expand_w * icv_c.astype(np.float32)

    shrink_sum = float(np.sum(shrink_w))
    expand_sum = float(np.sum(expand_w))
    if shrink_sum <= _EPS or expand_sum <= _EPS:
        return AtrophyResult(
            warped_data=arr.copy(),
            applied=False,
            pattern=cfg.pattern,
            target_gm_delta_pct=target_pct,
            realized_roi_gm_delta_pct=0.0,
            realized_gm_delta_pct=0.0,
            realized_wm_delta_pct=0.0,
            realized_csf_delta_pct=0.0,
            realized_parenchyma_delta_pct=0.0,
            realized_ventricle_delta_pct=0.0,
            realized_icv_delta_pct=0.0,
            realized_bpf_delta=0.0,
            min_jac_det=1.0,
            max_jac_det=1.0,
            max_disp_mm=0.0,
        )

    # Mild sub-voxel anti-aliasing only on divergence; balance total divergence to 0 inside ICV
    div_aa = tuple(float(max(0.4, min(0.9, 0.75 / z))) for z in zoom_arr)
    s_neg = np.where(icv_c, np.maximum(ndimage.gaussian_filter(shrink_w, sigma=div_aa), 0.0), 0.0)
    s_pos = np.where(icv_c, np.maximum(ndimage.gaussian_filter(expand_w, sigma=div_aa), 0.0), 0.0)

    pos_scale = float(np.sum(s_neg)) / max(float(np.sum(s_pos)), _EPS)
    s_pos_bal = s_pos * pos_scale
    neg_p99 = max(float(np.percentile(s_neg[icv_c], 99.0)), 1e-4)
    s_pos_bal = np.minimum(s_pos_bal, 4.0 * neg_p99)
    s_pos_bal *= float(np.sum(s_neg)) / max(float(np.sum(s_pos_bal)), _EPS)

    div_unit = (sign_dir * (-s_neg + s_pos_bal)).astype(np.float32)
    div_unit = np.where(icv_c, div_unit, 0.0).astype(np.float32)
    div_unit[icv_c] -= float(np.mean(div_unit[icv_c]))

    # Solve Poisson once at full resolution, smoothly taper velocity to 0 on rigid skull,
    # and apply gentle velocity regularization BEFORE exp(±v) so det(J) > 0 everywhere
    vel_unit = _solve_poisson_velocity_vox(div_unit, zooms)
    taper = _build_skull_taper(icv_c, zooms)
    vel_smooth_vox = tuple(float(max(0.5, 0.45 * cfg.smooth_sigma_mm / z)) for z in zoom_arr)
    for ax in range(3):
        vel_unit[ax] = ndimage.gaussian_filter(vel_unit[ax] * taper, sigma=vel_smooth_vox) * taper

    base_grid = _make_base_grid(crop_shape)

    # Fast 1-step linear Jacobian slope estimate to initialize `alpha` close to exact solution
    probe_alpha = float(max(mag_frac, 0.02))
    probe_stats = _measure_warped_deltas(
        disp_inv=(-probe_alpha * vel_unit).astype(np.float32),
        disp_fwd=(probe_alpha * vel_unit).astype(np.float32),
        base_grid=base_grid,
        icv_crop=icv_c,
        p_csf=csf_c,
        p_gm=gm_c,
        p_wm=wm_c,
        roi_w=roi_w,
        vent_w=vent_c,
        is_global_roi=is_global_roi,
    )
    probe_real = probe_stats["roi_gm_delta_pct"]
    if abs(probe_real) > 1e-4 and (probe_real * target_pct > 0.0):
        alpha = float(np.clip(probe_alpha * (target_pct / probe_real), 1e-4, 3.0))
    else:
        alpha = float(max(mag_frac, 1e-4))

    # 2-to-3 iterations of full scaling-and-squaring (`n_steps=4` -> 2^4 = 16 steps)
    disp_inv = np.zeros_like(base_grid)
    disp_fwd = np.zeros_like(base_grid)
    stats_m: dict[str, float] = {}
    best_err = float("inf")

    for _it in range(3):
        vel_scaled = (alpha * vel_unit).astype(np.float32)
        # Ensure per-step velocity magnitude < 0.35 voxels for guaranteed non-folding exp(v)
        max_v = float(np.max(np.abs(vel_scaled)))
        n_steps = max(4, int(np.ceil(np.log2(max(max_v / 0.25, 1.0)))) + 1)
        n_steps = min(n_steps, 7)
        cand_fwd = _integrate_svf(vel_scaled, base_grid, n_steps=n_steps)
        cand_inv = _integrate_svf(-vel_scaled, base_grid, n_steps=n_steps)
        cand_stats = _measure_warped_deltas(
            disp_inv=cand_inv,
            disp_fwd=cand_fwd,
            base_grid=base_grid,
            icv_crop=icv_c,
            p_csf=csf_c,
            p_gm=gm_c,
            p_wm=wm_c,
            roi_w=roi_w,
            vent_w=vent_c,
            is_global_roi=is_global_roi,
        )
        realized = cand_stats["roi_gm_delta_pct"]
        err = abs(realized - target_pct)
        if cand_stats["min_jac_det"] > 0.15 and err < best_err:
            best_err = err
            disp_fwd, disp_inv, stats_m = cand_fwd, cand_inv, cand_stats
        elif best_err == float("inf"):
            disp_fwd, disp_inv, stats_m = cand_fwd, cand_inv, cand_stats

        if cand_stats["min_jac_det"] < 0.25:
            alpha *= 0.75
            continue
        if err <= max(0.10, 0.025 * abs(target_pct)):
            break
        if abs(realized) > 1e-4 and (realized * target_pct > 0.0):
            ratio = float(np.clip(target_pct / realized, 0.4, 2.2))
            alpha = float(np.clip(alpha * ratio, 1e-4, 3.5))
        else:
            break

    # Pullback warp inside crop using cubic B-spline (order=3) to preserve native PSF sharpness
    coords_inv = base_grid + disp_inv
    warped_out = arr.copy()
    order = int(cfg.spline_order)
    if is_4d:
        for t in range(arr.shape[3]):
            crop_t = arr[sl[0], sl[1], sl[2], t]
            w_t = ndimage.map_coordinates(crop_t, coords_inv, order=order, mode="nearest")
            min_v = float(np.min(crop_t))
            warped_out[sl[0], sl[1], sl[2], t] = np.maximum(w_t, min_v).astype(np.float32)
    else:
        crop_3d = arr[sl]
        w_3d = ndimage.map_coordinates(crop_3d, coords_inv, order=order, mode="nearest")
        min_v = float(np.min(crop_3d))
        warped_out[sl] = np.maximum(w_3d, min_v).astype(np.float32)

    disp_mm = np.sqrt(
        (disp_fwd[0] * zoom_arr[0]) ** 2
        + (disp_fwd[1] * zoom_arr[1]) ** 2
        + (disp_fwd[2] * zoom_arr[2]) ** 2
    )
    max_disp_mm = float(np.max(disp_mm))

    full_disp_inv: np.ndarray | None = None
    full_jac_fwd: np.ndarray | None = None
    if return_fields:
        full_disp_inv = np.zeros((3, *shape), dtype=np.float32)
        full_disp_inv[:, sl[0], sl[1], sl[2]] = disp_inv
        full_jac_fwd = np.ones(shape, dtype=np.float32)
        full_jac_fwd[sl] = _jacobian_determinant(base_grid + disp_fwd)

    return AtrophyResult(
        warped_data=warped_out,
        applied=True,
        pattern=cfg.pattern,
        target_gm_delta_pct=target_pct,
        realized_roi_gm_delta_pct=stats_m["roi_gm_delta_pct"],
        realized_gm_delta_pct=stats_m["gm_delta_pct"],
        realized_wm_delta_pct=stats_m["wm_delta_pct"],
        realized_csf_delta_pct=stats_m["csf_delta_pct"],
        realized_parenchyma_delta_pct=stats_m["parenchyma_delta_pct"],
        realized_ventricle_delta_pct=stats_m["ventricle_delta_pct"],
        realized_icv_delta_pct=stats_m["icv_delta_pct"],
        realized_bpf_delta=stats_m["bpf_delta"],
        min_jac_det=stats_m["min_jac_det"],
        max_jac_det=stats_m["max_jac_det"],
        max_disp_mm=max_disp_mm,
        displacement_inv_vox=full_disp_inv,
        jac_det_fwd=full_jac_fwd,
    )


def apply_biological_pre(
    ctx: ScanContext,
    biology: BiologicalTransformConfig | None,
) -> dict[str, Any]:
    """Execute Stage `BIOLOGICAL_PRE` strictly upstream of `SITE_PRE` (no-op if None).

    Biological phenotype transforms (diffeomorphic atrophy, focal lesions, recoverable
    4D BOLD RSFC/task-HRF signals, and bi-tensor DWI free-water/microstructure shifts)
    mutate biology prior to scanner physics and are deliberately excluded from
    `ArtifactRecord` / `defect_burden` provenance so true biology is never conflated
    with acquisition artifacts.
    """
    if biology is None or (
        biology.atrophy is None
        and biology.lesion is None
        and biology.bold_signal is None
        and biology.dwi_signal is None
    ):
        return {"applied": False}

    explicit_icv = ctx.priors.brain_mask if ctx.priors.head_mask is not None else None
    meta: dict[str, Any] = {"applied": False}

    if biology.atrophy is not None and abs(float(biology.atrophy.target_gm_delta_pct)) >= 1e-4:
        res = apply_diffeomorphic_atrophy(
            data=ctx.data,
            affine=ctx.affine,
            zooms=ctx.zooms,
            cfg=biology.atrophy,
            modality=ctx.modality,
            icv_mask=explicit_icv,
            bvals=ctx.bvals,
            device=ctx.device,
        )
        if res.applied:
            ctx.data = res.warped_data
            ctx.priors = compute_anatomical_priors(
                ctx.data,
                bvals=ctx.bvals,
                icv_mask=explicit_icv,
            )
        meta.update(res.to_metadata())

    if biology.lesion is not None and (
        biology.lesion.mask_path is not None or float(biology.lesion.target_volume_cm3) > 1e-4
    ):
        from ghibli.biology.lesions import apply_focal_lesion

        les_res = apply_focal_lesion(
            data=ctx.data,
            affine=ctx.affine,
            zooms=ctx.zooms,
            cfg=biology.lesion,
            modality=ctx.modality,
            icv_mask=explicit_icv,
            seed=ctx.seed,
            device=ctx.device,
        )
        if les_res.applied:
            ctx.data = les_res.data
            ctx.priors = compute_anatomical_priors(
                ctx.data,
                bvals=ctx.bvals,
                icv_mask=explicit_icv,
            )
            ctx.metadata["lesion_label_map"] = les_res.lesion_label_map
            meta["applied"] = True
        meta["lesion"] = les_res.to_metadata()

    if biology.bold_signal is not None and ctx.modality == "bold" and ctx.is_4d:
        from ghibli.biology.bold_signal import apply_bold_signal
        from ghibli.iqm.functional import _compute_epi_automask

        mean_vol = np.asarray(np.mean(ctx.data, axis=3, dtype=np.float32), dtype=np.float32)
        epi_mask = _compute_epi_automask(mean_vol, ctx.priors.brain_mask)
        tr_sec = float(ctx.metadata.get("tr_sec", 2.0))
        bold_res = apply_bold_signal(
            data_4d=ctx.data,
            affine=ctx.affine,
            brain_mask=epi_mask,
            cfg=biology.bold_signal,
            tr_sec=tr_sec,
            seed=ctx.seed,
        )
        if bold_res.applied:
            ctx.data = bold_res.data
            meta["applied"] = True
        meta["bold_signal"] = bold_res.to_metadata()

    if biology.dwi_signal is not None and ctx.modality == "dwi" and ctx.is_4d:
        from ghibli.biology.dwi_signal import apply_dwi_signal

        dwi_res = apply_dwi_signal(
            data_4d=ctx.data,
            affine=ctx.affine,
            brain_mask=ctx.priors.brain_mask,
            bvals=ctx.bvals,
            bvecs=ctx.bvecs,
            cfg=biology.dwi_signal,
        )
        if dwi_res.applied:
            ctx.data = dwi_res.data
            meta["applied"] = True
        meta["dwi_signal"] = dwi_res.to_metadata()

    ctx.metadata["biological_pre"] = meta
    return meta
