"""Realistic bi-tensor free-water DWI synthesis & recoverable `BIOLOGICAL_PRE` perturbation.

Implements:
1. Canonical template-free RAS+ white-matter tract & deep-GM ROI masks (`corpus_callosum`,
   `cst_left/right`, `slf_left/right`, `substantia_nigra_left/right`, `striatum`) plus
   optional external binary/integer NIfTI mask support.
2. Exact analytical mapping between `(FA, MD)` / triaxial eigenvalues and cylindrically
   symmetric or triaxial tissue diffusion tensors, plus two-compartment free-water (`fwDTI`)
   forward attenuation:
       A(b, g) = f_FW * exp(-b * D_iso) + (1 - f_FW) * exp(-b * g^T D_tissue g)
3. Real-scan analytical signal-ratio perturbation (`apply_dwi_signal`) that preserves native
   scanner noise texture and leaves `b=0` and non-ROI voxels strictly untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import nibabel.processing as nib_proc
import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.dti import TensorModel
from dipy.reconst.fwdti import FreeWaterTensorModel
from scipy import ndimage

from ghibli.config import DwiSignalConfig
from ghibli.io.orientation import canonicalize_to_ras

_EPS = 1e-8
D_ISO_FREE_WATER: float = 3.0e-3  # mm^2/s at 37 C

# Canonical tract & deep-GM definitions in normalized RAS+ brain-bbox coordinates [-1, 1]^3:
# (name, center, radii, primary_dir_ras, base_fa, base_md_mm2_s, base_fw, tissue_class)
CANONICAL_DWI_ROIS: tuple[
    tuple[
        str,
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
        float,
        float,
        float,
        str,
    ],
    ...,
] = (
    (
        "corpus_callosum",
        (0.00, 0.02, 0.28),
        (0.30, 0.44, 0.12),
        (1.0, 0.0, 0.0),
        0.74,
        0.76e-3,
        0.04,
        "wm",
    ),
    (
        "cst_left",
        (-0.24, -0.10, -0.04),
        (0.16, 0.18, 0.56),
        (0.15, 0.0, 0.99),
        0.66,
        0.73e-3,
        0.05,
        "wm",
    ),
    (
        "cst_right",
        (0.24, -0.10, -0.04),
        (0.16, 0.18, 0.56),
        (-0.15, 0.0, 0.99),
        0.66,
        0.73e-3,
        0.05,
        "wm",
    ),
    (
        "slf_left",
        (-0.46, 0.00, 0.24),
        (0.18, 0.50, 0.20),
        (0.0, 1.0, 0.0),
        0.54,
        0.75e-3,
        0.06,
        "wm",
    ),
    (
        "slf_right",
        (0.46, 0.00, 0.24),
        (0.18, 0.50, 0.20),
        (0.0, 1.0, 0.0),
        0.54,
        0.75e-3,
        0.06,
        "wm",
    ),
    (
        "substantia_nigra_left",
        (-0.14, -0.14, -0.34),
        (0.12, 0.14, 0.13),
        (0.20, 0.40, 0.89),
        0.36,
        0.76e-3,
        0.15,
        "deep_gm",
    ),
    (
        "substantia_nigra_right",
        (0.14, -0.14, -0.34),
        (0.12, 0.14, 0.13),
        (-0.20, 0.40, 0.89),
        0.36,
        0.76e-3,
        0.15,
        "deep_gm",
    ),
    (
        "striatum",
        (0.00, 0.14, -0.02),
        (0.36, 0.22, 0.18),
        (0.50, 0.70, 0.51),
        0.26,
        0.78e-3,
        0.14,
        "deep_gm",
    ),
)

CANONICAL_DWI_ROI_NAMES: tuple[str, ...] = tuple(r[0] for r in CANONICAL_DWI_ROIS)
CANONICAL_DWI_BASELINES: dict[str, dict[str, float]] = {
    r[0]: {"fa": r[4], "md": r[5], "fw": r[6]} for r in CANONICAL_DWI_ROIS
}

DWI_PRESET_ROIS: dict[str, tuple[str, ...]] = {
    "pd_substantia_nigra_fw": ("substantia_nigra_left", "substantia_nigra_right"),
    "wm_demyelination": ("corpus_callosum", "slf_left", "slf_right"),
    "cc_degeneration": ("corpus_callosum",),
}


def fa_md_to_cylindrical_evals(fa: np.ndarray | float, md: np.ndarray | float) -> tuple[np.ndarray, np.ndarray]:
    """Exact closed-form conversion from `(FA, MD)` to cylindrical `(lambda_1, lambda_perp)`."""
    fa_c = np.clip(np.asarray(fa, dtype=np.float64), 0.0, 0.96)
    md_c = np.clip(np.asarray(md, dtype=np.float64), 0.15e-3, 2.8e-3)
    delta = md_c * fa_c / np.sqrt(np.maximum(3.0 - 2.0 * (fa_c**2), 1e-6))
    l1 = np.clip(md_c + 2.0 * delta, 0.10e-3, 3.2e-3)
    l_perp = np.clip(md_c - delta, 0.05e-3, 2.8e-3)
    return l1, l_perp


def compute_fa_from_evals(evals: np.ndarray) -> np.ndarray:
    """Compute fractional anisotropy from eigenvalues `(..., 3)`."""
    ev = np.maximum(np.asarray(evals, dtype=np.float64), 0.0)
    md = np.mean(ev, axis=-1, keepdims=True)
    num = np.sum((ev - md) ** 2, axis=-1)
    den = np.sum(ev**2, axis=-1) + _EPS
    return np.asarray(np.sqrt(np.clip(1.5 * num / den, 0.0, 1.0)), dtype=np.float64)


def perturb_triaxial_evals(
    evals: np.ndarray,
    delta_fa: np.ndarray | float = 0.0,
    delta_md: np.ndarray | float = 0.0,
    preserve_md_on_fa_shift: bool = True,
) -> np.ndarray:
    """Perturb voxelwise eigenvalues `(N, 3)` by exact `(delta_fa, delta_md)`."""
    ev = np.clip(np.asarray(evals, dtype=np.float64), 0.05e-3, 3.2e-3)
    ev = np.sort(ev, axis=-1)[..., ::-1]  # l1 >= l2 >= l3
    n = ev.shape[0]
    d_fa = np.broadcast_to(np.asarray(delta_fa, dtype=np.float64), (n,))
    d_md = np.broadcast_to(np.asarray(delta_md, dtype=np.float64), (n,))

    fa0 = compute_fa_from_evals(ev)
    md0 = np.mean(ev, axis=-1)
    fa_t = np.clip(fa0 + d_fa, 0.03, 0.94)
    md_t = np.clip(md0 + d_md, 0.20e-3, 2.5e-3)

    out = ev.copy()
    if preserve_md_on_fa_shift:
        dev = ev - md0[:, None]
        dev_norm = np.linalg.norm(dev, axis=-1)
        target_dev_norm = md_t * np.sqrt(6.0) * fa_t / np.sqrt(np.maximum(3.0 - 2.0 * (fa_t**2), 1e-6))

        # Preserve triaxial deviatoric direction when non-degenerate; cylindrical fallback if isotropic
        has_dev = dev_norm > 1e-7
        scale = np.where(has_dev, target_dev_norm / np.maximum(dev_norm, 1e-9), 0.0)
        cand = md_t[:, None] + dev * scale[:, None]

        # Handle near-isotropic voxels or negative eigenvalue clamp with exact cylindrical eigenvalues
        l1_cyl, lp_cyl = fa_md_to_cylindrical_evals(fa_t, md_t)
        cyl = np.stack([l1_cyl, lp_cyl, lp_cyl], axis=-1)
        bad = (~has_dev) | (np.min(cand, axis=-1) < 0.05e-3)
        out = np.where(bad[:, None], cyl, cand)
    else:
        # Demyelination-like shift: keep axial diffusivity l1 anchored (scaled by MD shift if any),
        # adjust radial (l2, l3) to match target FA.
        for i in range(n):
            l1 = float(ev[i, 0])
            l2, l3 = float(ev[i, 1]), float(ev[i, 2])
            if abs(float(d_md[i])) > 1e-9 and md0[i] > 1e-6:
                sc = float(md_t[i] / md0[i])
                l1, l2, l3 = l1 * sc, l2 * sc, l3 * sc
            if abs(float(d_fa[i])) > 1e-6:
                tgt = float(fa_t[i])
                # Bisect radial offset s so FA(l1, l2+s, l3+s) == tgt
                lo, hi = -min(l2, l3) + 0.05e-3, max(l1 - min(l2, l3), 0.5e-3)
                for _ in range(22):
                    mid = 0.5 * (lo + hi)
                    f_mid = float(
                        compute_fa_from_evals(np.array([l1, max(0.05e-3, l2 + mid), max(0.05e-3, l3 + mid)]))
                    )
                    if f_mid > tgt:
                        lo = mid
                    else:
                        hi = mid
                s_opt = 0.5 * (lo + hi)
                l2 = max(0.05e-3, l2 + s_opt)
                l3 = max(0.05e-3, l3 + s_opt)
            out[i] = np.sort([l1, l2, l3])[::-1]

    return np.clip(out, 0.05e-3, 3.2e-3)


def count_nonzero_b_shells(bvals: np.ndarray | None, bin_width: float = 250.0) -> int:
    """Count distinct non-zero diffusion b-shells using `bin_width` s/mm^2 clustering."""
    if bvals is None or len(bvals) == 0:
        return 0
    nz = np.asarray(bvals, dtype=np.float64)
    nz = nz[nz > 50.0]
    if nz.size == 0:
        return 0
    bins = np.rint(nz / float(bin_width)).astype(int)
    return int(len(np.unique(bins)))


def build_dwi_roi_masks(
    brain_mask: np.ndarray,
    affine: np.ndarray | None = None,
    wm_pve: np.ndarray | None = None,
    csf_pve: np.ndarray | None = None,
    roi_mask_nifti: str | Path | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Build soft/binary 3D DWI tract & deep-GM ROI weight maps `(X, Y, Z)`."""
    mask = np.asarray(brain_mask, dtype=bool)
    shape = (int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2]))

    if roi_mask_nifti is not None:
        p = Path(roi_mask_nifti)
        if not p.exists():
            raise FileNotFoundError(f"roi_mask_nifti not found: {p}")
        img = nib.load(str(p))
        if not isinstance(img, nib.Nifti1Image):
            if not isinstance(img, nib.spatialimages.SpatialImage):
                raise ValueError(f"Unsupported NIfTI image type for {p}: {type(img).__name__}")
            img = nib.Nifti1Image(np.asarray(img.get_fdata(), dtype=np.float32), img.affine)
        m_data, m_aff, _ = canonicalize_to_ras(img)
        if m_data.ndim == 4:
            m_data = m_data[..., 0]
        eff_aff = affine if affine is not None else np.eye(4, dtype=np.float64)
        if m_data.shape != shape or not np.allclose(m_aff, eff_aff, atol=1e-2):
            res = nib_proc.resample_from_to(
                nib.Nifti1Image(m_data.astype(np.float32), m_aff),
                (shape, eff_aff),
                order=0,
            )
            m_data = np.asarray(res.get_fdata(dtype=np.float32), dtype=np.float32)
        labels = np.rint(m_data).astype(np.int32)
        uids = [int(u) for u in np.unique(labels) if u > 0]
        names: list[str] = []
        roi_maps: dict[str, np.ndarray] = {}
        for uid in uids:
            reg = (labels == uid) & mask
            if int(reg.sum()) < 4:
                continue
            rname = "custom_roi" if len(uids) == 1 else f"ROI_{uid:03d}"
            names.append(rname)
            roi_maps[rname] = reg.astype(np.float32)
        if names:
            return names, roi_maps

    coords = np.argwhere(mask)
    if coords.size == 0:
        empty = np.zeros(shape, dtype=np.float32)
        return list(CANONICAL_DWI_ROI_NAMES), {n: empty.copy() for n in CANONICAL_DWI_ROI_NAMES}

    cmin = coords.min(axis=0).astype(np.float32)
    cmax = np.maximum(coords.max(axis=0).astype(np.float32), cmin + 1.0)
    gx, gy, gz = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    nx = 2.0 * (gx - cmin[0]) / (cmax[0] - cmin[0]) - 1.0
    ny = 2.0 * (gy - cmin[1]) / (cmax[1] - cmin[1]) - 1.0
    nz = 2.0 * (gz - cmin[2]) / (cmax[2] - cmin[2]) - 1.0

    names_out: list[str] = []
    maps_out: dict[str, np.ndarray] = {}
    for rname, (cx, cy, cz), (rx, ry, rz), _dir, _fa, _md, _fw, t_cls in CANONICAL_DWI_ROIS:
        d2 = ((nx - cx) / rx) ** 2 + ((ny - cy) / ry) ** 2 + ((nz - cz) / rz) ** 2
        in_roi = mask & (d2 <= 1.0)
        if csf_pve is not None and t_cls == "wm":
            paren_in = in_roi & (csf_pve < 0.45)
            if int(paren_in.sum()) >= 8:
                in_roi = paren_in
        elif wm_pve is not None and t_cls == "wm":
            wm_in = in_roi & (wm_pve > 0.25)
            if int(wm_in.sum()) >= 8:
                in_roi = wm_in
        if int(in_roi.sum()) < 4:
            in_d = np.where(mask, d2, np.inf)
            order = np.argsort(in_d.ravel())
            k_pick = min(12, int(mask.sum()))
            in_roi = np.zeros(shape, dtype=bool)
            in_roi.ravel()[order[:k_pick]] = True

        # Crisp core weight with smooth rim taper
        w = np.where(in_roi, np.clip(1.0 - 0.25 * np.minimum(d2, 1.0), 0.5, 1.0), 0.0).astype(np.float32)
        names_out.append(rname)
        maps_out[rname] = w

    return names_out, maps_out


def build_dwi_microstructure_fields(
    brain_mask: np.ndarray,
    wm_pve: np.ndarray,
    gm_pve: np.ndarray,
    csf_pve: np.ndarray,
    rng: np.random.Generator,
    baseline_fw_wm: float = 0.04,
    baseline_fw_gm: float = 0.14,
    roi_targets: dict[str, dict[str, float]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build realistic spatially varying 3D `(fa, md, f_fw, v1, v2, w_cross)` fields for DWI synthesis.

    Returns:
        fa_map: (X, Y, Z) tissue FA
        md_map: (X, Y, Z) tissue MD in mm^2/s
        fw_map: (X, Y, Z) free-water volume fraction in [0, 0.9]
        v1_map: (X, Y, Z, 3) primary fiber orientation
        v2_map: (X, Y, Z, 3) secondary crossing fiber orientation
        w_cross_map: (X, Y, Z) crossing-fiber weight (anchored at CC/CST/SLF intersections)
    """
    shape = brain_mask.shape
    roi_names, roi_maps = build_dwi_roi_masks(brain_mask=brain_mask, csf_pve=csf_pve)
    targets = roi_targets or {}

    # Smooth baseline parenchyma maps
    smooth_var = ndimage.gaussian_filter(rng.normal(0.0, 1.0, size=shape).astype(np.float32), sigma=2.5)
    smooth_var /= float(np.std(smooth_var[brain_mask])) + 1e-5 if np.any(brain_mask) else 1.0

    fa_map = np.clip(
        wm_pve * (0.48 + 0.04 * smooth_var) + gm_pve * 0.16 + csf_pve * 0.03,
        0.02,
        0.88,
    ).astype(np.float32)
    md_map = np.clip(
        wm_pve * (0.76e-3 + 0.03e-3 * smooth_var) + gm_pve * 0.82e-3 + csf_pve * 2.8e-3,
        0.35e-3,
        3.0e-3,
    ).astype(np.float32)
    # Free-water fraction elevates naturally near CSF/ventricular borders
    csf_border = ndimage.gaussian_filter(csf_pve.astype(np.float32), sigma=1.1)
    fw_map = np.clip(
        wm_pve * float(baseline_fw_wm)
        + gm_pve * float(baseline_fw_gm)
        + csf_pve * 0.85
        + 0.18 * csf_border * (wm_pve + gm_pve),
        0.0,
        0.92,
    ).astype(np.float32)

    # Blend canonical tracts & deep-GM targets (and user/population overrides) smoothly into fields
    v1_accum = np.zeros((*shape, 3), dtype=np.float32)
    v2_accum = np.zeros((*shape, 3), dtype=np.float32)
    w_tract_total = np.zeros(shape, dtype=np.float32)

    # Track per-tract membership to locate realistic crossing zones (centrum semiovale).
    # Apply default tracts first, then explicitly overridden `roi_targets` last so user targets win any overlap.
    ordered_rois = sorted(CANONICAL_DWI_ROIS, key=lambda item: (item[0] in targets))
    tract_weights: dict[str, np.ndarray] = {}
    for rname, _ctr, _rad, pdir, base_fa, base_md, base_fw, _tcls in ordered_rois:
        w = roi_maps[rname]
        tract_weights[rname] = w
        ov = targets.get(rname, {})
        t_fa = float(np.clip(ov.get("fa", base_fa), 0.05, 0.92))
        t_md = float(np.clip(ov.get("md", base_md), 0.25e-3, 2.5e-3))
        t_fw = float(np.clip(ov.get("fw", base_fw), 0.0, 0.85))

        # Apply exact target inside ROI core (w >= 0.5) so ROI mean recovery matches target closely
        blend = np.clip((w - 0.25) / 0.50, 0.0, 1.0).astype(np.float32)
        fa_map = (1.0 - blend) * fa_map + blend * t_fa
        md_map = (1.0 - blend) * md_map + blend * t_md
        fw_map = (1.0 - blend) * fw_map + blend * t_fw

        d_vec = np.array(pdir, dtype=np.float32)
        d_vec /= float(np.linalg.norm(d_vec)) + 1e-6
        v1_accum += w[..., None] * d_vec[None, None, None, :]
        w_tract_total += w

    # Fill background WM orientation smoothly outside canonical tracts
    px = ndimage.gaussian_filter(rng.normal(0.0, 0.35, size=shape).astype(np.float32), sigma=3.5)
    py = ndimage.gaussian_filter(rng.normal(0.0, 0.35, size=shape).astype(np.float32), sigma=3.5)
    pz = ndimage.gaussian_filter(rng.normal(0.0, 0.35, size=shape).astype(np.float32), sigma=3.5)
    bg_vec = np.stack([0.35 + px, 0.55 + py, 0.25 + pz], axis=-1).astype(np.float32)
    v1_raw = v1_accum + np.clip(1.0 - w_tract_total, 0.0, 1.0)[..., None] * bg_vec
    v1_map = (v1_raw / (np.linalg.norm(v1_raw, axis=-1, keepdims=True) + 1e-6)).astype(np.float32)

    # Realistic crossing fibers where SLF intersects CST or CC (centrum semiovale)
    cc_w = tract_weights["corpus_callosum"]
    cst_w = np.maximum(tract_weights["cst_left"], tract_weights["cst_right"])
    slf_w = np.maximum(tract_weights["slf_left"], tract_weights["slf_right"])
    overlap = np.clip(
        np.minimum(slf_w, cst_w) + np.minimum(slf_w, cc_w) + 0.7 * np.minimum(cc_w, cst_w),
        0.0,
        1.0,
    )
    w_cross_map = (0.42 * (overlap > 0.15).astype(np.float32) * (wm_pve > 0.25).astype(np.float32)).astype(
        np.float32
    )
    # Keep target-overridden ROIs single-fiber-clean if user explicitly requested exact FA target there
    for rname in targets:
        if rname in tract_weights:
            w_cross_map = np.where(tract_weights[rname] > 0.3, 0.0, w_cross_map).astype(np.float32)

    # Orthogonal secondary direction v2
    ref_ax = np.zeros_like(v1_map)
    ref_ax[..., 2] = 1.0
    nearly_z = np.abs(v1_map[..., 2]) > 0.9
    ref_ax[nearly_z, 2] = 0.0
    ref_ax[nearly_z, 0] = 1.0
    v2_accum = np.cross(v1_map, ref_ax)
    v2_map = (v2_accum / (np.linalg.norm(v2_accum, axis=-1, keepdims=True) + 1e-6)).astype(np.float32)

    return fa_map, md_map, fw_map, v1_map, v2_map, w_cross_map


def _eval_bi_tensor_attenuation(
    evals: np.ndarray,  # (N, 3)
    evecs: np.ndarray,  # (N, 3, 3) columns are eigenvectors
    fw: np.ndarray,  # (N,)
    bvals: np.ndarray,  # (T,)
    bvecs_n3: np.ndarray,  # (T, 3)
) -> np.ndarray:
    """Evaluate analytical bi-tensor free-water attenuation `(N, T)`."""
    # DIPY evecs[..., i, k] is i-th spatial component of k-th eigenvector:
    # dot(evec_k, g_t) = sum_i evecs[n, i, k] * bvecs_n3[t, i]
    proj_k = np.einsum("nik,ti->nkt", evecs, bvecs_n3)  # (N, 3, T)
    adc_tissue = np.einsum("nk,nkt->nt", evals, proj_k**2)  # (N, T)
    adc_tissue = np.clip(adc_tissue, 0.05e-3, 3.5e-3)
    b_row = bvals[None, :]  # (1, T)
    fw_col = np.clip(fw[:, None], 0.0, 0.92)
    att = fw_col * np.exp(-b_row * D_ISO_FREE_WATER) + (1.0 - fw_col) * np.exp(-b_row * adc_tissue)
    return np.asarray(np.clip(att, 1e-5, 1.0), dtype=np.float64)


def resolve_dwi_signal_deltas(
    cfg: DwiSignalConfig,
    roi_names: list[str],
) -> dict[str, dict[str, float]]:
    """Resolve preset + scalar deltas + per-ROI overrides into `{roi: {delta_fw, delta_fa, delta_md}}`."""
    valid = set(roi_names)
    out: dict[str, dict[str, float]] = {}

    rois_from_preset: list[str] = []
    if cfg.preset in DWI_PRESET_ROIS:
        rois_from_preset.extend([r for r in DWI_PRESET_ROIS[cfg.preset] if r in valid])
    if cfg.target_rois:
        rois_from_preset.extend([r for r in cfg.target_rois if r in valid])
    elif cfg.roi_mask_nifti is not None and not rois_from_preset and not cfg.roi_deltas:
        rois_from_preset.extend(roi_names)

    has_scalar = (
        abs(float(cfg.delta_fw)) > 1e-6
        or abs(float(cfg.delta_fa)) > 1e-6
        or abs(float(cfg.delta_md)) > 1e-9
    )
    if has_scalar:
        for r in dict.fromkeys(rois_from_preset):
            out[r] = {
                "delta_fw": float(cfg.delta_fw),
                "delta_fa": float(cfg.delta_fa),
                "delta_md": float(cfg.delta_md),
            }

    for r, spec in cfg.roi_deltas.items():
        if r not in valid:
            continue
        cur = out.get(r, {"delta_fw": 0.0, "delta_fa": 0.0, "delta_md": 0.0})
        cur["delta_fw"] = float(spec.get("delta_fw", cur["delta_fw"]))
        cur["delta_fa"] = float(spec.get("delta_fa", cur["delta_fa"]))
        cur["delta_md"] = float(spec.get("delta_md", cur["delta_md"]))
        if (
            abs(cur["delta_fw"]) > 1e-6
            or abs(cur["delta_fa"]) > 1e-6
            or abs(cur["delta_md"]) > 1e-9
        ):
            out[r] = cur

    return out


@dataclass
class DwiSignalResult:
    """Realized outputs & ground-truth provenance for a `BIOLOGICAL_PRE` DWI perturbation."""

    data: np.ndarray
    applied: bool
    preset: str
    n_shells: int
    used_fwdti_fit: bool
    single_shell_fw_caveat: bool
    roi_summary: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "preset": self.preset,
            "n_shells": self.n_shells,
            "used_fwdti_fit": self.used_fwdti_fit,
            "single_shell_fw_caveat": self.single_shell_fw_caveat,
            "roi_summary": {
                r: {k: round(float(v), 6) for k, v in vals.items()}
                for r, vals in self.roi_summary.items()
            },
        }


def apply_dwi_signal(
    data_4d: np.ndarray,
    affine: np.ndarray,
    brain_mask: np.ndarray,
    bvals: np.ndarray | None,
    bvecs: np.ndarray | None,
    cfg: DwiSignalConfig,
) -> DwiSignalResult:
    """Apply exact analytical bi-tensor / DTI signal-ratio perturbation to a 4D DWI scan."""
    n_shells = count_nonzero_b_shells(bvals)
    if (
        data_4d.ndim != 4
        or bvals is None
        or bvecs is None
        or len(bvals) != data_4d.shape[3]
        or bvecs.shape != (3, data_4d.shape[3])
        or n_shells == 0
    ):
        return DwiSignalResult(
            data=data_4d.astype(np.float32, copy=True),
            applied=False,
            preset=cfg.preset,
            n_shells=n_shells,
            used_fwdti_fit=False,
            single_shell_fw_caveat=False,
        )

    roi_names, roi_maps = build_dwi_roi_masks(
        brain_mask=brain_mask,
        affine=affine,
        roi_mask_nifti=cfg.roi_mask_nifti,
    )
    resolved = resolve_dwi_signal_deltas(cfg, roi_names)
    if not resolved:
        return DwiSignalResult(
            data=data_4d.astype(np.float32, copy=True),
            applied=False,
            preset=cfg.preset,
            n_shells=n_shells,
            used_fwdti_fit=False,
            single_shell_fw_caveat=False,
        )

    # Combine per-voxel target shifts across active ROIs (disjoint or weighted average)
    shape = (int(data_4d.shape[0]), int(data_4d.shape[1]), int(data_4d.shape[2]))
    w_sum = np.zeros(shape, dtype=np.float32)
    dfw_vol = np.zeros(shape, dtype=np.float32)
    dfa_vol = np.zeros(shape, dtype=np.float32)
    dmd_vol = np.zeros(shape, dtype=np.float32)

    any_fw = False
    for rname, dspec in resolved.items():
        w = roi_maps[rname]
        w_sum += w
        dfw_vol += w * float(dspec["delta_fw"])
        dfa_vol += w * float(dspec["delta_fa"])
        dmd_vol += w * float(dspec["delta_md"])
        if abs(float(dspec["delta_fw"])) > 1e-6:
            any_fw = True

    active_mask = w_sum > 0.05
    if int(active_mask.sum()) < 4:
        return DwiSignalResult(
            data=data_4d.astype(np.float32, copy=True),
            applied=False,
            preset=cfg.preset,
            n_shells=n_shells,
            used_fwdti_fit=False,
            single_shell_fw_caveat=False,
        )

    # Normalize overlapping weights while keeping smooth rim weighting in [0, 1]
    eff_scale = np.minimum(w_sum, 1.0)
    norm_den = np.maximum(w_sum, 1e-6)
    dfw_eff = (dfw_vol / norm_den) * eff_scale
    dfa_eff = (dfa_vol / norm_den) * eff_scale
    dmd_eff = (dmd_vol / norm_den) * eff_scale

    # Fit baseline model strictly inside active_mask
    bvals_f = np.asarray(bvals, dtype=np.float64)
    bvecs_n3 = np.asarray(bvecs.T, dtype=np.float64)
    norms = np.linalg.norm(bvecs_n3, axis=1, keepdims=True)
    bvecs_unit = np.where(norms > 1e-6, bvecs_n3 / np.maximum(norms, 1e-6), 0.0)
    bvecs_unit[bvals_f <= 50.0] = 0.0
    gtab = gradient_table(bvals_f, bvecs=bvecs_unit, b0_threshold=50.0)

    use_fwdti = bool(n_shells >= 2 and any_fw)
    single_shell_fw_caveat = bool(n_shells < 2 and any_fw)

    data_pos = np.maximum(data_4d.astype(np.float64, copy=False), 1e-3)
    if use_fwdti:
        fit = FreeWaterTensorModel(gtab).fit(data_pos, mask=active_mask)
        evals_base = np.nan_to_num(fit.evals[active_mask], nan=0.75e-3, posinf=2.5e-3, neginf=0.05e-3)
        evecs_base = np.nan_to_num(fit.evecs[active_mask], nan=0.0, posinf=0.0, neginf=0.0)
        fw_base = np.clip(np.nan_to_num(fit.f[active_mask], nan=0.08), 0.0, 0.85)
    else:
        fit = TensorModel(gtab, fit_method="WLS").fit(data_pos, mask=active_mask)
        evals_base = np.nan_to_num(fit.evals[active_mask], nan=0.75e-3, posinf=2.5e-3, neginf=0.05e-3)
        evecs_base = np.nan_to_num(fit.evecs[active_mask], nan=0.0, posinf=0.0, neginf=0.0)
        fw_base = np.full(evals_base.shape[0], 0.05 if single_shell_fw_caveat else 0.0, dtype=np.float64)

    # Ensure valid orthonormal eigenvectors
    evec_norms = np.linalg.norm(evecs_base, axis=1, keepdims=True)
    bad_ev = np.any(evec_norms < 0.5, axis=(1, 2))
    if np.any(bad_ev):
        evecs_base[bad_ev] = np.eye(3, dtype=np.float64)[None, :, :]

    evals_target = perturb_triaxial_evals(
        evals_base,
        delta_fa=dfa_eff[active_mask],
        delta_md=dmd_eff[active_mask],
        preserve_md_on_fa_shift=cfg.preserve_md_on_fa_shift,
    )
    fw_target = np.clip(fw_base + dfw_eff[active_mask], 0.0, 0.88)

    att_base = _eval_bi_tensor_attenuation(evals_base, evecs_base, fw_base, bvals_f, bvecs_unit)
    att_target = _eval_bi_tensor_attenuation(evals_target, evecs_base, fw_target, bvals_f, bvecs_unit)

    ratios = np.clip(att_target / np.maximum(att_base, 1e-5), 0.12, 4.5)
    ratios[:, bvals_f <= 50.0] = 1.0  # Strictly preserve all b=0 volumes!

    out = data_4d.astype(np.float32, copy=True)
    out[active_mask] = np.maximum(out[active_mask] * ratios.astype(np.float32), 0.0)

    # Record per-ROI baseline & target summaries inside core voxels (w >= 0.5)
    fa_base_v = compute_fa_from_evals(evals_base)
    md_base_v = np.mean(evals_base, axis=-1)
    fa_tgt_v = compute_fa_from_evals(evals_target)
    md_tgt_v = np.mean(evals_target, axis=-1)

    # Map back to 3D for clean ROI summary aggregation
    fa_b_3d = np.zeros(shape, dtype=np.float64)
    md_b_3d = np.zeros(shape, dtype=np.float64)
    fw_b_3d = np.zeros(shape, dtype=np.float64)
    fa_t_3d = np.zeros(shape, dtype=np.float64)
    md_t_3d = np.zeros(shape, dtype=np.float64)
    fw_t_3d = np.zeros(shape, dtype=np.float64)
    fa_b_3d[active_mask] = fa_base_v
    md_b_3d[active_mask] = md_base_v
    fw_b_3d[active_mask] = fw_base
    fa_t_3d[active_mask] = fa_tgt_v
    md_t_3d[active_mask] = md_tgt_v
    fw_t_3d[active_mask] = fw_target

    roi_summary: dict[str, dict[str, float]] = {}
    for rname in resolved:
        core = roi_maps[rname] >= 0.5
        if not np.any(core):
            core = roi_maps[rname] > 0.05
        if not np.any(core):
            continue
        roi_summary[rname] = {
            "n_voxels": float(int(core.sum())),
            "baseline_fa": float(np.mean(fa_b_3d[core])),
            "target_fa": float(np.mean(fa_t_3d[core])),
            "commanded_delta_fa": float(resolved[rname]["delta_fa"]),
            "baseline_md": float(np.mean(md_b_3d[core])),
            "target_md": float(np.mean(md_t_3d[core])),
            "commanded_delta_md": float(resolved[rname]["delta_md"]),
            "baseline_fw": float(np.mean(fw_b_3d[core])),
            "target_fw": float(np.mean(fw_t_3d[core])),
            "commanded_delta_fw": float(resolved[rname]["delta_fw"]),
        }

    return DwiSignalResult(
        data=out,
        applied=True,
        preset=cfg.preset,
        n_shells=n_shells,
        used_fwdti_fit=use_fwdti,
        single_shell_fw_caveat=single_shell_fw_caveat,
        roi_summary=roi_summary,
    )
