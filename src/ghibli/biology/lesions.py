"""Empirically grounded 3D focal/multifocal lesion synthesis engine (`BIOLOGICAL_PRE`).

Injects realistic structural pathology (`wmh`, `ms_plaque`, `tumor`, `resection_cavity`,
`stroke`, `fcd`) strictly upstream of `SITE_PRE`, excluded from `defect_burden`, and
100% deterministic under `ghibli replay`.

Intensity ratios (`ratio_to_wm`, intra-lesion texture `cv`) are directly anchored to
the Stage 3A empirical multi-cohort audit (`n = 275` mask-annotated patients across
`WMH 2017`, `MSLesSeg`, `ds007045` GBM, `ds001226` BTC, `EPISURG`, `ds004884` ARC
stroke, and `ds004199` Bonn FCD; `benchmarks/references/stage3a_real_lesion_audit.json`),
explicitly capturing non-monotone cross-contrast physics (e.g., `T1w` isointense/hypointense
vs. `FLAIR`/`T2w` strongly hyperintense).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
from scipy import ndimage

from ghibli.biology.atrophy import (
    _build_skull_taper,
    _integrate_svf,
    _jacobian_determinant,
    _make_base_grid,
    _solve_poisson_velocity_vox,
)
from ghibli.biology.volumetrics import build_anatomical_region_weights, segment_icv_soft_pve
from ghibli.config import LesionConfig, LesionType
from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.structural import _estimate_n4_bias_field, _resolve_icv_mask, _segment_icv_tissues

_EPS = 1e-6

# Empirically grounded compartment intensity targets (ratio to NAWM median) & spatial CV
# Anchored to Stage 3A 8-cohort real audit (`stage3a_real_lesion_audit.json`).
EMPIRICAL_LESION_PRIORS: dict[str, dict[str, Any]] = {
    "wmh": {
        "feather_mm": 0.9,
        "compartments": {
            1: {"name": "wmh", "T1w": 0.84, "T2w": 1.55, "FLAIR": 1.83, "cv": 0.13},
        },
    },
    "ms_plaque": {
        "feather_mm": 0.7,
        "compartments": {
            1: {"name": "ms_plaque", "T1w": 0.96, "T2w": 1.41, "FLAIR": 1.61, "cv": 0.11},
        },
    },
    "tumor": {
        "feather_mm": 1.2,
        "compartments": {
            1: {"name": "necrotic_core", "T1w": 0.71, "T2w": 2.12, "FLAIR": 1.61, "cv": 0.15},
            2: {"name": "edema", "T1w": 0.85, "T2w": 1.56, "FLAIR": 1.72, "cv": 0.13},
            3: {"name": "enhancing_rim", "T1w": 0.82, "T2w": 1.64, "FLAIR": 1.66, "cv": 0.12},
        },
    },
    "resection_cavity": {
        "feather_mm": 0.5,
        "compartments": {
            1: {"name": "cavity_core", "T1w": 0.24, "T2w": 2.35, "FLAIR": 0.12, "cv": 0.35},
            2: {"name": "gliosis_margin", "T1w": 0.72, "T2w": 1.25, "FLAIR": 1.25, "cv": 0.20},
        },
    },
    "stroke": {
        "feather_mm": 0.9,
        "compartments": {
            1: {"name": "stroke_core", "T1w": 0.48, "T2w": 2.34, "FLAIR": 1.22, "cv": 0.41},
            2: {"name": "gliosis_rim", "T1w": 0.76, "T2w": 1.18, "FLAIR": 1.32, "cv": 0.28},
        },
    },
    "fcd": {
        "feather_mm": 1.1,
        "compartments": {
            1: {"name": "fcd_lesion", "T1w": 0.85, "T2w": 1.18, "FLAIR": 1.27, "cv": 0.11},
        },
    },
}


@dataclass
class LesionResult:
    """Realized physical outputs of a focal/multifocal lesion injection (`BIOLOGICAL_PRE`)."""

    data: np.ndarray
    lesion_label_map: np.ndarray  # int16 (X, Y, Z)
    applied: bool
    lesion_type: str
    mask_source: str  # "parametric" | "transplanted"
    target_volume_cm3: float
    realized_volume_cm3: float
    n_lesion_voxels: int
    realized_ratio_to_wm: float
    mass_effect_mm: float
    min_jac_det: float = 1.0
    max_disp_mm: float = 0.0

    def to_metadata(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "lesion_type": self.lesion_type,
            "mask_source": self.mask_source,
            "target_volume_cm3": round(float(self.target_volume_cm3), 3),
            "realized_volume_cm3": round(float(self.realized_volume_cm3), 3),
            "n_lesion_voxels": int(self.n_lesion_voxels),
            "realized_ratio_to_wm": round(float(self.realized_ratio_to_wm), 4),
            "mass_effect_mm": round(float(self.mass_effect_mm), 3),
            "min_jac_det": round(float(self.min_jac_det), 4),
            "max_disp_mm": round(float(self.max_disp_mm), 3),
        }


def _select_by_volume(
    score: np.ndarray,
    eligible: np.ndarray,
    target_vox: int,
) -> np.ndarray:
    """Select the top `target_vox` voxels from `score` inside `eligible`."""
    idx = np.flatnonzero(eligible)
    if idx.size == 0 or target_vox <= 0:
        return np.zeros(score.shape, dtype=bool)
    k = min(int(target_vox), int(idx.size))
    vals = score.ravel()[idx]
    if k >= idx.size:
        return eligible.copy()
    thresh = float(np.partition(vals, idx.size - k)[idx.size - k])
    out = np.zeros(score.shape, dtype=bool)
    sel = eligible & (score >= thresh)
    if int(sel.sum()) > k:
        # Break ties deterministically via flat index
        sel_idx = np.flatnonzero(sel)[:k]
        out.ravel()[sel_idx] = True
        return out
    return np.asarray(sel, dtype=bool)


def _smooth_noise_field(
    shape: tuple[int, int, int],
    zooms: tuple[float, float, float],
    rng: np.random.Generator,
    sigma_mm: float = 4.0,
) -> np.ndarray:
    raw = rng.standard_normal(shape, dtype=np.float32)
    sig_vox = tuple(max(0.6, sigma_mm / max(float(z), 0.3)) for z in zooms)
    field = ndimage.gaussian_filter(raw, sigma=sig_vox).astype(np.float32)
    std = float(np.std(field))
    return np.asarray(field / max(std, _EPS), dtype=np.float32)


def _hemisphere_mask(
    icv: np.ndarray,
    hemisphere: str,
    rng: np.random.Generator,
) -> np.ndarray:
    xs = np.where(icv)[0]
    if xs.size == 0 or hemisphere == "bilateral":
        return icv.copy()
    mid_x = 0.5 * (float(xs.min()) + float(xs.max()))
    choice = hemisphere
    if choice == "auto":
        choice = "left" if float(rng.random()) < 0.5 else "right"
    grid_x = np.arange(icv.shape[0], dtype=np.float32)[:, None, None]
    if choice == "left":
        return icv & (grid_x <= mid_x)
    return icv & (grid_x >= mid_x)


def _generate_parametric_lesion_map(
    vol_corr: np.ndarray,
    icv: np.ndarray,
    zooms: tuple[float, float, float],
    cfg: LesionConfig,
    modality: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize anatomically grounded 3D lesion label map strictly inside `icv`."""
    shape = vol_corr.shape
    vox_vol_cm3 = float(zooms[0] * zooms[1] * zooms[2]) / 1000.0
    target_vox = max(8, int(round(float(cfg.target_volume_cm3) / max(vox_vol_cm3, 1e-6))))
    label_map = np.zeros(shape, dtype=np.int16)

    p_csf, p_gm, p_wm = segment_icv_soft_pve(vol_corr, icv, modality=modality)
    reg = build_anatomical_region_weights(icv, zooms)
    vent_w = reg["ventricle"]
    icv_coords = np.argwhere(icv)
    if icv_coords.shape[0] < 32:
        return label_map

    bb_min = icv_coords.min(axis=0).astype(np.float32)
    bb_max = icv_coords.max(axis=0).astype(np.float32)
    bb_span = np.maximum(bb_max - bb_min, 1.0)
    gx, gy, gz = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    zoom_arr = np.maximum(np.array(zooms, dtype=np.float32), 0.25)

    ltype = cfg.lesion_type
    if ltype in ("wmh", "ms_plaque"):
        hemi = _hemisphere_mask(icv, "bilateral" if cfg.hemisphere == "auto" else cfg.hemisphere, rng)
        wm_elig = hemi & ((p_wm > 0.30) | (vent_w > 0.25))
        if int(wm_elig.sum()) < max(32, target_vox):
            wm_elig = hemi
        # Periventricular + deep WM multifocal seeds
        n_foci = cfg.n_foci or (
            max(4, min(28, int(round(3.0 + 1.2 * np.sqrt(max(cfg.target_volume_cm3, 0.5))))))
        )
        # Candidate anchor coordinates biased toward periventricular/deep WM
        anchor_prob = np.where(wm_elig, (0.65 * vent_w + 0.35 * p_wm + 0.05), 0.0)
        cand_idx = np.flatnonzero(anchor_prob > 0.25)
        if cand_idx.size < n_foci:
            cand_idx = np.flatnonzero(wm_elig)
        chosen_flat = rng.choice(cand_idx, size=min(n_foci, cand_idx.size), replace=False)
        centers = np.column_stack(np.unravel_index(chosen_flat, shape)).astype(np.float32)

        score = np.zeros(shape, dtype=np.float32)
        base_rad_mm = max(2.5, float(((cfg.target_volume_cm3 * 1000.0 / max(n_foci, 1)) * 0.75 / np.pi) ** (1.0 / 3.0)))
        for c in centers:
            # Slightly anisotropic ovoids for MS plaques (Dawson-finger-like), rounder confluent caps for WMH
            aniso = rng.uniform(0.65, 1.45, size=3).astype(np.float32) if ltype == "ms_plaque" else rng.uniform(0.8, 1.25, size=3).astype(np.float32)
            rad = base_rad_mm * float(rng.uniform(0.7, 1.4)) * aniso
            d2 = (
                ((gx - c[0]) * zoom_arr[0] / max(rad[0], 1.5)) ** 2
                + ((gy - c[1]) * zoom_arr[1] / max(rad[1], 1.5)) ** 2
                + ((gz - c[2]) * zoom_arr[2] / max(rad[2], 1.5)) ** 2
            )
            score = np.maximum(score, np.exp(-0.75 * d2).astype(np.float32))

        noise = _smooth_noise_field(shape, zooms, rng, sigma_mm=3.5 if ltype == "wmh" else 2.2)
        # Add mild periventricular cap boost for WMH
        pv_boost = 0.25 * vent_w if ltype == "wmh" else 0.12 * vent_w
        combined = score + 0.22 * noise + pv_boost
        mask = _select_by_volume(combined, wm_elig, target_vox)
        label_map[mask] = 1
        return label_map

    if ltype == "tumor":
        hemi = _hemisphere_mask(icv, cfg.hemisphere, rng)
        # Place tumor centroid in deep supratentorial parenchyma (frontal/parietal/temporal WM)
        ny = (gy - bb_min[1]) / bb_span[1]
        nz = (gz - bb_min[2]) / bb_span[2]
        cand = hemi & (p_wm > 0.35) & (ny > 0.25) & (ny < 0.78) & (nz > 0.35) & (nz < 0.75)
        cand_idx = np.flatnonzero(cand)
        if cand_idx.size == 0:
            cand_idx = np.flatnonzero(hemi)
        c_flat = int(rng.choice(cand_idx))
        c = np.array(np.unravel_index(c_flat, shape), dtype=np.float32)

        dist_mm = np.sqrt(
            ((gx - c[0]) * zoom_arr[0]) ** 2
            + ((gy - c[1]) * zoom_arr[1]) ** 2
            + ((gz - c[2]) * zoom_arr[2]) ** 2
        )
        r_eq = max(4.0, float(((cfg.target_volume_cm3 * 1000.0) * 0.75 / np.pi) ** (1.0 / 3.0)))
        noise = _smooth_noise_field(shape, zooms, rng, sigma_mm=max(3.5, 0.25 * r_eq))
        # Whole-tumor edema halo follows WM tracts slightly
        score_whole = -(dist_mm / max(r_eq, 3.0)) + 0.26 * noise + 0.20 * p_wm
        whole_mask = _select_by_volume(score_whole, icv, target_vox)
        # Core (~18%) + enhancing rim (~22%) + surrounding edema (~60%) matching ds007045 medians
        core_vox = max(4, int(round(0.18 * target_vox)))
        core_rim_vox = max(core_vox + 4, int(round(0.40 * target_vox)))
        score_core = -(dist_mm / max(r_eq, 3.0)) + 0.16 * noise
        core_mask = _select_by_volume(score_core, whole_mask, core_vox)
        core_and_rim = _select_by_volume(score_core, whole_mask, core_rim_vox)
        rim_mask = core_and_rim & (~core_mask)
        edema_mask = whole_mask & (~core_and_rim)

        label_map[edema_mask] = 2
        label_map[rim_mask] = 3
        label_map[core_mask] = 1
        return label_map

    if ltype == "resection_cavity":
        hemi = _hemisphere_mask(icv, cfg.hemisphere, rng)
        # Cortical-reaching temporal/frontal surgical cavity (reaches pial surface!)
        dist_pial = ndimage.distance_transform_edt(icv, sampling=tuple(zoom_arr)).astype(np.float32)
        ny = (gy - bb_min[1]) / bb_span[1]
        nz = (gz - bb_min[2]) / bb_span[2]
        # Anterior temporal / inferior frontal lobe surgical target (typical EPISURG resection)
        surf_cand = hemi & (dist_pial <= 5.0) & (ny > 0.35) & (ny < 0.78) & (nz > 0.22) & (nz < 0.62)
        cand_idx = np.flatnonzero(surf_cand)
        if cand_idx.size == 0:
            cand_idx = np.flatnonzero(hemi & (dist_pial <= 6.0))
        if cand_idx.size == 0:
            cand_idx = np.flatnonzero(hemi)
        c = np.array(np.unravel_index(int(rng.choice(cand_idx)), shape), dtype=np.float32)

        dist_mm = np.sqrt(
            ((gx - c[0]) * zoom_arr[0]) ** 2
            + ((gy - c[1]) * zoom_arr[1]) ** 2
            + ((gz - c[2]) * zoom_arr[2]) ** 2
        )
        r_eq = max(4.0, float(((cfg.target_volume_cm3 * 1000.0) * 0.75 / np.pi) ** (1.0 / 3.0)))
        noise = _smooth_noise_field(shape, zooms, rng, sigma_mm=4.0)
        score = -(dist_mm / max(r_eq, 3.0)) + 0.18 * noise
        cavity = _select_by_volume(score, hemi, target_vox)
        # Thin 1-2 voxel parenchymal gliosis margin around surgical resection wall
        rim = ndimage.binary_dilation(cavity, iterations=1) & (~cavity) & icv & (p_csf < 0.6)
        label_map[rim] = 2
        label_map[cavity] = 1
        return label_map

    if ltype == "stroke":
        hemi = _hemisphere_mask(icv, cfg.hemisphere, rng)
        # MCA territory lateral cortical + subcortical chronic infarct
        ny = (gy - bb_min[1]) / bb_span[1]
        nz = (gz - bb_min[2]) / bb_span[2]
        dist_pial = ndimage.distance_transform_edt(icv, sampling=tuple(zoom_arr)).astype(np.float32)
        cand = hemi & (dist_pial <= 14.0) & (ny > 0.32) & (ny < 0.74) & (nz > 0.35) & (nz < 0.72)
        cand_idx = np.flatnonzero(cand)
        if cand_idx.size == 0:
            cand_idx = np.flatnonzero(hemi)
        c = np.array(np.unravel_index(int(rng.choice(cand_idx)), shape), dtype=np.float32)

        dist_mm = np.sqrt(
            ((gx - c[0]) * zoom_arr[0]) ** 2
            + ((gy - c[1]) * zoom_arr[1]) ** 2
            + ((gz - c[2]) * zoom_arr[2]) ** 2
        )
        r_eq = max(5.0, float(((cfg.target_volume_cm3 * 1000.0) * 0.75 / np.pi) ** (1.0 / 3.0)))
        noise = _smooth_noise_field(shape, zooms, rng, sigma_mm=max(4.5, 0.22 * r_eq))
        score = -(dist_mm / max(r_eq, 4.0)) + 0.30 * noise
        core = _select_by_volume(score, hemi, target_vox)
        rim = ndimage.binary_dilation(core, iterations=2) & (~core) & icv & (p_csf < 0.7)
        label_map[rim] = 2
        label_map[core] = 1
        return label_map

    # Default: "fcd" (subtle focal cortical dysplasia at GM-WM junction)
    hemi = _hemisphere_mask(icv, cfg.hemisphere, rng)
    junction = hemi & (p_gm > 0.25) & (p_wm > 0.12)
    cand_idx = np.flatnonzero(junction)
    if cand_idx.size == 0:
        cand_idx = np.flatnonzero(hemi)
    c = np.array(np.unravel_index(int(rng.choice(cand_idx)), shape), dtype=np.float32)
    dist_mm = np.sqrt(
        ((gx - c[0]) * zoom_arr[0]) ** 2
        + ((gy - c[1]) * zoom_arr[1]) ** 2
        + ((gz - c[2]) * zoom_arr[2]) ** 2
    )
    r_eq = max(3.0, float(((cfg.target_volume_cm3 * 1000.0) * 0.75 / np.pi) ** (1.0 / 3.0)))
    noise = _smooth_noise_field(shape, zooms, rng, sigma_mm=2.5)
    score = -(dist_mm / max(r_eq, 2.5)) + 0.20 * noise + 0.25 * p_gm
    fcd_mask = _select_by_volume(score, hemi, target_vox)
    label_map[fcd_mask] = 1
    return label_map


def _transplant_real_lesion_mask(
    mask_path: str | Path,
    icv: np.ndarray,
    zooms: tuple[float, float, float],
    cfg: LesionConfig,
) -> np.ndarray:
    """Transplant a real NIfTI lesion mask into the target scan's ICV bounding box."""
    loaded_img = nib.load(str(mask_path))
    if not isinstance(loaded_img, nib.Nifti1Image):
        if isinstance(loaded_img, nib.spatialimages.SpatialImage):
            loaded_img = nib.Nifti1Image(
                np.asarray(loaded_img.get_fdata(), dtype=np.float32), loaded_img.affine
            )
        else:
            raise TypeError(f"Unsupported lesion mask image type: {type(loaded_img)}")
    m_raw, _, m_zooms = canonicalize_to_ras(loaded_img)
    if m_raw.ndim == 4:
        m_raw = m_raw[..., 0]
    m_int = np.round(np.nan_to_num(m_raw, nan=0.0)).astype(np.int16)
    # Handle WMH 2017 convention (label 2 = other pathology) vs BraTS multi-label tumor (1/2/3/4)
    if cfg.lesion_type == "wmh":
        m_int = (m_int == 1).astype(np.int16)
    elif cfg.lesion_type == "tumor":
        m_int = np.where(m_int == 4, 3, m_int).astype(np.int16)
    else:
        m_int = (m_int > 0).astype(np.int16)

    nz = np.argwhere(m_int > 0)
    icv_nz = np.argwhere(icv)
    out = np.zeros(icv.shape, dtype=np.int16)
    if nz.shape[0] == 0 or icv_nz.shape[0] < 32:
        return out

    # Source mask tight crop in physical mm
    s_min, s_max = nz.min(axis=0), nz.max(axis=0) + 1
    crop = m_int[s_min[0] : s_max[0], s_min[1] : s_max[1], s_min[2] : s_max[2]]
    src_vox_cm3 = float(m_zooms[0] * m_zooms[1] * m_zooms[2]) / 1000.0
    src_vol_cm3 = float(np.sum(crop > 0)) * src_vox_cm3

    # Optional isotropic volume scaling if target_volume_cm3 > 0
    vol_scale = 1.0
    if cfg.target_volume_cm3 > 0.0 and src_vol_cm3 > 1e-4:
        vol_scale = float(np.clip((cfg.target_volume_cm3 / src_vol_cm3) ** (1.0 / 3.0), 0.35, 2.5))

    zoom_factors = tuple(
        max(0.15, (float(m_zooms[ax]) / max(float(zooms[ax]), 0.25)) * vol_scale) for ax in range(3)
    )
    resized = ndimage.zoom(crop, zoom=zoom_factors, order=0).astype(np.int16)

    # Relative placement inside target ICV using relative centroid of source mask inside source volume
    src_rel_center = (nz.mean(axis=0) / np.maximum(np.array(m_int.shape, dtype=np.float32), 1.0))
    if cfg.hemisphere == "left" and src_rel_center[0] > 0.5:
        resized = resized[::-1, :, :]
        src_rel_center[0] = 1.0 - src_rel_center[0]
    elif cfg.hemisphere == "right" and src_rel_center[0] < 0.5:
        resized = resized[::-1, :, :]
        src_rel_center[0] = 1.0 - src_rel_center[0]

    icv_min, icv_max = icv_nz.min(axis=0).astype(np.float32), icv_nz.max(axis=0).astype(np.float32)
    # Keep relative position gently inside ICV (0.15..0.85) so mask lands cleanly in parenchyma
    rel_clamped = np.clip(src_rel_center, 0.18, 0.82)
    tgt_center = icv_min + rel_clamped * (icv_max - icv_min)
    start = np.round(tgt_center - np.array(resized.shape, dtype=np.float32) * 0.5).astype(int)

    # Clip insertion slices cleanly into target volume bounds
    src_sl, dst_sl = [], []
    for ax in range(3):
        d0 = max(0, int(start[ax]))
        d1 = min(int(icv.shape[ax]), int(start[ax] + resized.shape[ax]))
        if d1 <= d0:
            return out
        s0 = d0 - int(start[ax])
        s1 = s0 + (d1 - d0)
        src_sl.append(slice(s0, s1))
        dst_sl.append(slice(d0, d1))

    out[tuple(dst_sl)] = resized[tuple(src_sl)]
    out[~icv] = 0

    # Add thin gliosis rim (label 2) for binary transplanted stroke / resection cavities
    if cfg.lesion_type in ("stroke", "resection_cavity") and not np.any(out == 2) and np.any(out == 1):
        iters = 2 if cfg.lesion_type == "stroke" else 1
        rim = ndimage.binary_dilation(out == 1, iterations=iters) & (out == 0) & icv
        out[rim] = 2
    return out


def _apply_mass_effect_warp(
    vol: np.ndarray,
    icv: np.ndarray,
    core_mask: np.ndarray,
    zooms: tuple[float, float, float],
    mass_effect_mm: float,
) -> tuple[np.ndarray, float, float]:
    """Apply smooth diffeomorphic outward radial mass-effect push strictly inside `icv`."""
    if mass_effect_mm <= 1e-3 or int(core_mask.sum()) < 8:
        return vol, 1.0, 0.0

    coords = np.argwhere(icv)
    pad = 4
    lo = np.maximum(coords.min(axis=0) - pad, 0)
    hi = np.minimum(coords.max(axis=0) + pad + 1, np.array(vol.shape))
    sl = tuple(slice(int(lo[a]), int(hi[a])) for a in range(3))

    icv_c = icv[sl]
    core_c = core_mask[sl]
    vol_c = vol[sl]
    if int(core_c.sum()) < 8:
        return vol, 1.0, 0.0

    # Zero-net-divergence field: positive expansion inside tumor core balanced by gentle surrounding compression
    div = ndimage.gaussian_filter(core_c.astype(np.float32), sigma=2.0)
    div[~icv_c] = 0.0
    bg_icv = icv_c & (div < 0.05 * float(div.max()))
    if int(bg_icv.sum()) > 16:
        pos_sum = float(div[icv_c].sum())
        div[bg_icv] -= pos_sum / float(bg_icv.sum())
    div[~icv_c] = 0.0

    vel_unit = _solve_poisson_velocity_vox(div, zooms)
    taper = _build_skull_taper(icv_c, zooms)
    vel_unit = (vel_unit * taper[None, ...]).astype(np.float32)

    zoom_arr = np.maximum(np.array(zooms, dtype=np.float32), 0.25)
    vel_mm = np.sqrt(
        (vel_unit[0] * zoom_arr[0]) ** 2
        + (vel_unit[1] * zoom_arr[1]) ** 2
        + (vel_unit[2] * zoom_arr[2]) ** 2
    )
    peak_mm = float(np.max(vel_mm))
    if peak_mm <= 1e-6:
        return vol, 1.0, 0.0

    alpha = float(mass_effect_mm) / peak_mm
    base_grid = _make_base_grid((int(icv_c.shape[0]), int(icv_c.shape[1]), int(icv_c.shape[2])))
    disp_inv = _integrate_svf((-alpha * vel_unit).astype(np.float32), base_grid, n_steps=4)
    disp_fwd = _integrate_svf((+alpha * vel_unit).astype(np.float32), base_grid, n_steps=4)

    jac_fwd = _jacobian_determinant(base_grid + disp_fwd)
    min_jac = float(np.min(jac_fwd[icv_c])) if np.any(icv_c) else 1.0
    # Guarantee strict diffeomorphism (det(J) > 0.15) by halving alpha if needed
    while min_jac < 0.15 and alpha > 1e-3:
        alpha *= 0.5
        disp_inv = _integrate_svf((-alpha * vel_unit).astype(np.float32), base_grid, n_steps=4)
        disp_fwd = _integrate_svf((+alpha * vel_unit).astype(np.float32), base_grid, n_steps=4)
        jac_fwd = _jacobian_determinant(base_grid + disp_fwd)
        min_jac = float(np.min(jac_fwd[icv_c])) if np.any(icv_c) else 1.0

    disp_mm = np.sqrt(
        (disp_fwd[0] * zoom_arr[0]) ** 2
        + (disp_fwd[1] * zoom_arr[1]) ** 2
        + (disp_fwd[2] * zoom_arr[2]) ** 2
    )
    max_disp = float(np.max(disp_mm))

    warped_c = np.maximum(
        ndimage.map_coordinates(vol_c, base_grid + disp_inv, order=3, mode="nearest"),
        0.0,
    ).astype(np.float32)
    out = vol.copy()
    out[sl] = np.where(icv_c, warped_c, vol_c)
    return out, min_jac, max_disp


def render_lesion_on_contrast(
    vol_corr: np.ndarray,
    lesion_label_map: np.ndarray,
    lesion_type: LesionType | str,
    modality: str,
    zooms: tuple[float, float, float],
    *,
    wm_med: float,
    contrast_scale: float = 1.0,
    texture_cv_override: float | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    """Paint empirically calibrated non-monotone lesion intensities onto an N4-corrected volume.

    Shared by both `apply_focal_lesion` (`BIOLOGICAL_PRE`) and `invert_t1w_to_t2w`
    (`src/ghibli/synthesis/contrast.py`) so `T1w`, `T2w`, and `FLAIR` maintain physically
    consistent cross-contrast lesion appearances even where pathology violates healthy
    monotone Bloch intensity curves.
    """
    prior = EMPIRICAL_LESION_PRIORS.get(str(lesion_type), EMPIRICAL_LESION_PRIORS["wmh"])
    comps: dict[int, dict[str, Any]] = prior["compartments"]
    feather_mm = float(prior["feather_mm"])
    mod_key = modality if modality in ("T1w", "T2w", "FLAIR") else "T2w"

    rng = np.random.default_rng(int(seed) + 7919)
    out = vol_corr.astype(np.float32).copy()
    sig_vox = tuple(max(0.35, feather_mm / max(float(z), 0.3)) for z in zooms)
    tex_field = _smooth_noise_field(vol_corr.shape, zooms, rng, sigma_mm=2.2)

    # Paint outer compartments first (2=edema/rim -> 3=enhancing -> 1=core) so core dominates borders
    paint_order = [k for k in (2, 3, 1) if k in comps]
    for lbl in paint_order:
        mask = lesion_label_map == lbl
        if not np.any(mask):
            continue
        spec = comps[lbl]
        base_ratio = float(spec[mod_key])
        # Apply contrast_scale around NAWM (1.0)
        target_ratio = max(0.04, 1.0 + (base_ratio - 1.0) * float(contrast_scale))
        cv = float(texture_cv_override) if texture_cv_override is not None else float(spec["cv"])
        target_field = wm_med * target_ratio * np.clip(1.0 + cv * 0.65 * tex_field, 0.20, 2.20)
        # Smooth partial-volume boundary feathering
        alpha = ndimage.gaussian_filter(mask.astype(np.float32), sigma=sig_vox)
        alpha = np.where(mask, np.maximum(alpha, 0.72), alpha * 0.45)
        alpha = np.clip(alpha, 0.0, 1.0)
        out = (1.0 - alpha) * out + alpha * target_field.astype(np.float32)

    any_les = lesion_label_map > 0
    realized_ratio = float(np.median(out[any_les]) / max(wm_med, _EPS)) if np.any(any_les) else 1.0
    return np.maximum(out, 0.0).astype(np.float32), realized_ratio


def apply_focal_lesion(
    data: np.ndarray,
    affine: np.ndarray,
    zooms: tuple[float, float, float],
    cfg: LesionConfig,
    *,
    modality: str = "T1w",
    icv_mask: np.ndarray | None = None,
    seed: int = 42,
    device: str = "auto",
) -> LesionResult:
    """Inject a focal or multifocal lesion into a 3D structural volume (`BIOLOGICAL_PRE`)."""
    vol = np.nan_to_num(np.asarray(data, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if vol.ndim != 3 or (cfg.mask_path is None and float(cfg.target_volume_cm3) <= 1e-4):
        return LesionResult(
            data=vol.copy(),
            lesion_label_map=np.zeros(vol.shape[:3], dtype=np.int16),
            applied=False,
            lesion_type=cfg.lesion_type,
            mask_source="transplanted" if cfg.mask_path else "parametric",
            target_volume_cm3=float(cfg.target_volume_cm3),
            realized_volume_cm3=0.0,
            n_lesion_voxels=0,
            realized_ratio_to_wm=1.0,
            mass_effect_mm=float(cfg.mass_effect_mm),
        )

    eff_seed = int(cfg.seed) if cfg.seed is not None else int(seed)
    rng = np.random.default_rng(eff_seed)

    icv, _, _ = _resolve_icv_mask(vol, affine, modality=modality, icv_mask=icv_mask, device=device)
    bias_arr, _, _ = _estimate_n4_bias_field(vol, icv)
    v_corr = (vol.astype(np.float64) / np.maximum(bias_arr, 1e-3)).astype(np.float32)
    _, _, wm_vals = _segment_icv_tissues(v_corr, icv, modality=modality)
    wm_med = float(np.median(wm_vals)) if wm_vals.size > 0 else max(float(np.percentile(v_corr[icv], 75.0)), 1.0)

    if cfg.mask_path is not None:
        label_map = _transplant_real_lesion_mask(cfg.mask_path, icv, zooms, cfg)
        mask_source = "transplanted"
    else:
        label_map = _generate_parametric_lesion_map(v_corr, icv, zooms, cfg, modality, rng)
        mask_source = "parametric"

    n_vox = int(np.sum(label_map > 0))
    if n_vox == 0:
        return LesionResult(
            data=vol.copy(),
            lesion_label_map=label_map,
            applied=False,
            lesion_type=cfg.lesion_type,
            mask_source=mask_source,
            target_volume_cm3=float(cfg.target_volume_cm3),
            realized_volume_cm3=0.0,
            n_lesion_voxels=0,
            realized_ratio_to_wm=1.0,
            mass_effect_mm=float(cfg.mass_effect_mm),
        )

    # Optional diffeomorphic outward mass-effect push (e.g. tumors) before painting lesion intensities
    min_jac, max_disp = 1.0, 0.0
    if float(cfg.mass_effect_mm) > 1e-3:
        push_core = (label_map == 1) | (label_map == 3) if np.any(label_map == 1) else (label_map > 0)
        v_corr, min_jac, max_disp = _apply_mass_effect_warp(
            v_corr, icv, push_core, zooms, float(cfg.mass_effect_mm)
        )

    # Paint non-monotone empirically calibrated lesion intensities in N4-corrected space
    lesioned_corr, realized_ratio = render_lesion_on_contrast(
        v_corr,
        label_map,
        cfg.lesion_type,
        modality=modality,
        zooms=zooms,
        wm_med=wm_med,
        contrast_scale=float(cfg.contrast_scale),
        texture_cv_override=cfg.texture_cv,
        seed=eff_seed,
    )

    # Re-apply native B1 bias field so the lesion obeys the scan's physical coil shading
    lesioned = np.where(
        icv,
        np.maximum(lesioned_corr.astype(np.float64) * bias_arr, 0.0),
        vol.astype(np.float64),
    ).astype(np.float32)

    vox_vol_cm3 = float(zooms[0] * zooms[1] * zooms[2]) / 1000.0
    return LesionResult(
        data=lesioned,
        lesion_label_map=label_map,
        applied=True,
        lesion_type=cfg.lesion_type,
        mask_source=mask_source,
        target_volume_cm3=float(cfg.target_volume_cm3),
        realized_volume_cm3=float(n_vox * vox_vol_cm3),
        n_lesion_voxels=n_vox,
        realized_ratio_to_wm=realized_ratio,
        mass_effect_mm=float(cfg.mass_effect_mm),
        min_jac_det=min_jac,
        max_disp_mm=max_disp,
    )
