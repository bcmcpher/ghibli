"""Strictly blind MRIQC-aligned structural IQMs (T1w, T2w, FLAIR) + supplemental metrics.

Every metric is quantified solely from the modified 3D NIfTI volume with zero access
to clean baselines or simulation metadata.

Structural IQM v2 pipeline:
1. Intracranial brain extraction (EVAC+ on human-scale T1w -> morphological ICV fallback)
   plus fast full-head envelope & MRIQC-style superior airmask (`bg_mask`).
2. 4-level SimpleITK N4ITK bias field estimation inside the ICV (`FWHM=0.15`, `shrink<=4`),
   yielding raw `inu_med`, `inu_range`, and N4-corrected volume `v_corr`.
3. Spatial-MRF 3-class tied-covariance GMM segmentation (CSF, GM, WM) on `v_corr[icv]` with
   MRIQC-style intensity harmonization (`p95(v_corr[icv]) -> 1000`) and exact MRIQC formulas
   for `cjv`, `cnr`, `snr_{wm,gm,csf,total}`, `snrd_total`, `wm2max`, and `summary_*`.
4. AFNI `3dFWHMx`-aligned spatial smoothness (`-4 ln(2)`) inside `icv` on `v_corr`.
"""

from __future__ import annotations

import numpy as np
import SimpleITK as sitk
from scipy import ndimage, stats
from skimage.filters import threshold_otsu
from sklearn.mixture import GaussianMixture

_EPS = 1e-6
_DIETRICH_CONST = float(np.sqrt(2.0 / (4.0 - np.pi)))


def _largest_component(mask: np.ndarray) -> np.ndarray:
    labeled, num = ndimage.label(mask)
    if num <= 1:
        return np.asarray(mask, dtype=bool)
    counts = np.bincount(labeled.ravel())
    counts[0] = 0
    return np.asarray(labeled == int(np.argmax(counts)), dtype=bool)


def compute_efc(vol: np.ndarray) -> float:
    """Entropy-Focus Criterion (Atkinson et al., 1997 / MRIQC): lower is sharper."""
    v = np.asarray(vol, dtype=np.float64)
    energy = float(np.sum(v * v))
    if energy <= _EPS:
        return 0.0
    bmax = np.sqrt(energy)
    normed = np.abs(v) / (bmax + _EPS)
    nonzero = normed[normed > 1e-12]
    if nonzero.size == 0:
        return 0.0
    n_vox = float(v.size)
    entropy = -float(np.sum(nonzero * np.log(nonzero)))
    max_entropy = float(np.sqrt(n_vox) * np.log(np.sqrt(n_vox))) if n_vox > 1 else 1.0
    return float(entropy / max(max_entropy, _EPS))


def compute_fwhm(
    vol: np.ndarray,
    mask: np.ndarray,
    zooms: tuple[float, float, float],
) -> tuple[float, float, float, float]:
    """Forman/AFNI 3dFWHMx spatial smoothness FWHM (in mm) along x, y, z and average."""
    v = np.asarray(vol, dtype=np.float64)
    fg = v[mask]
    var_fg = float(np.var(fg))
    if var_fg <= _EPS:
        return (0.0, 0.0, 0.0, 0.0)

    fwhms: list[float] = []
    for axis in range(3):
        if v.shape[axis] < 3:
            fwhms.append(0.0)
            continue
        diff = np.diff(v, axis=axis)
        sl_a: list[slice] = [slice(None), slice(None), slice(None)]
        sl_b: list[slice] = [slice(None), slice(None), slice(None)]
        sl_a[axis] = slice(0, -1)
        sl_b[axis] = slice(1, None)
        pair_mask = mask[tuple(sl_a)] & mask[tuple(sl_b)]
        if int(pair_mask.sum()) < 16:
            fwhms.append(0.0)
            continue
        var_diff = float(np.var(diff[pair_mask]))
        ratio = np.clip(1.0 - var_diff / (2.0 * var_fg + _EPS), 1e-4, 0.9999)
        fwhm_vox = float(np.sqrt(-4.0 * np.log(2.0) / np.log(ratio)))
        fwhms.append(float(np.clip(fwhm_vox * zooms[axis], 0.0, 40.0)))

    avg = float(np.mean(fwhms))
    return (fwhms[0], fwhms[1], fwhms[2], avg)


def compute_qi1_qi2(bg_vals: np.ndarray) -> tuple[float, float]:
    """Mortamet QI1 (artifactual background fraction) and QI2 (chi-fit residual proxy)."""
    if bg_vals.size < 32:
        return (0.0, 0.0)
    bg = np.abs(bg_vals.astype(np.float64))
    pos = bg[bg > 0]
    if pos.size < 16:
        return (0.0, 0.0)

    p95 = float(np.percentile(pos, 95.0))
    if p95 <= _EPS:
        return (0.0, 0.0)
    hist, edges = np.histogram(pos[pos <= p95], bins=64)
    mode_idx = int(np.argmax(hist))
    mode_val = 0.5 * (edges[mode_idx] + edges[mode_idx + 1])

    mad = float(np.median(np.abs(pos - mode_val))) + _EPS
    thresh = mode_val + 4.5 * 1.4826 * mad
    qi1 = float(np.mean(bg > thresh))

    clean = pos[pos <= thresh]
    if clean.size < 32 or float(np.std(clean)) <= _EPS:
        return (qi1, 0.0)
    emp_hist, bin_edges = np.histogram(clean, bins=32, density=True)
    centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    scale = max(float(np.sqrt(np.mean(clean**2) / 2.0)), _EPS)
    rayleigh_pdf = stats.rayleigh.pdf(centers, loc=0.0, scale=scale)
    bin_w = float(bin_edges[1] - bin_edges[0])
    qi2 = float(np.clip(np.sum(np.abs(emp_hist - rayleigh_pdf)) * bin_w * 0.5, 0.0, 1.0))
    return (qi1, qi2)


def _estimate_n4_bias_field(
    vol: np.ndarray,
    brain_mask: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Estimate MRIQC/ANTs-aligned N4ITK bias field inside `brain_mask`.

    Returns `(bias_arr, inu_med, inu_range)` where `bias_arr` has the same shape as `vol`,
    `inu_med = median(bias_arr[brain_mask])`, and `inu_range = p95 - p5` on the raw bias field.
    """
    fg = vol[brain_mask]
    med = float(np.median(fg)) if fg.size > 0 else 0.0
    if med <= _EPS or int(brain_mask.sum()) < 64:
        return (np.ones(vol.shape, dtype=np.float64), 1.0, 0.0)

    try:
        v_pos = np.maximum(vol.astype(np.float32), 1e-3)
        sitk_img = sitk.GetImageFromArray(v_pos)
        sitk_mask = sitk.GetImageFromArray(brain_mask.astype(np.uint8))

        min_dim = min(vol.shape)
        if min_dim >= 96:
            shrink_factor = max(1, min(4, min_dim // 32))
            max_iters = [50, 50, 30, 20]
        else:
            shrink_factor = 2 if min_dim >= 48 else 1
            max_iters = [40, 30, 20, 15]
        if shrink_factor > 1:
            img_small = sitk.Shrink(sitk_img, [shrink_factor] * 3)
            mask_small = sitk.Shrink(sitk_mask, [shrink_factor] * 3)
        else:
            img_small = sitk_img
            mask_small = sitk_mask

        n4 = sitk.N4BiasFieldCorrectionImageFilter()
        n4.SetMaximumNumberOfIterations(max_iters)
        n4.SetBiasFieldFullWidthAtHalfMaximum(0.15)
        n4.SetConvergenceThreshold(1e-6)
        n4.Execute(img_small, mask_small)

        log_bias = n4.GetLogBiasFieldAsImage(sitk_img)
        bias_arr = np.exp(sitk.GetArrayFromImage(log_bias).astype(np.float64))
        vals = bias_arr[brain_mask]
        inu_med = float(np.median(vals))
        inu_range = float(np.percentile(vals, 95.0) - np.percentile(vals, 5.0))
        if np.isfinite(inu_med) and np.isfinite(inu_range) and inu_med > _EPS:
            return (bias_arr, inu_med, inu_range)
    except Exception:
        pass

    # Fallback smooth convolution proxy on degenerate arrays
    sigma = tuple(max(3.0, s / 8.0) for s in vol.shape)
    num = ndimage.gaussian_filter(
        vol * brain_mask.astype(np.float32), sigma=sigma, mode="constant"
    )
    den = ndimage.gaussian_filter(brain_mask.astype(np.float32), sigma=sigma, mode="constant")
    smooth = np.where(den > 0.15, num / np.maximum(den, _EPS), med)
    bias_fb = np.maximum(smooth.astype(np.float64) / med, 1e-3)
    vals_fb = bias_fb[brain_mask]
    return (
        bias_fb,
        float(np.median(vals_fb)),
        float(np.percentile(vals_fb, 95.0) - np.percentile(vals_fb, 5.0)),
    )


def compute_inu_n4(vol: np.ndarray, brain_mask: np.ndarray) -> tuple[float, float]:
    """MRIQC-aligned N4ITK bias field estimate (inu_med, inu_range) via SimpleITK."""
    _, inu_med, inu_range = _estimate_n4_bias_field(vol, brain_mask)
    return (inu_med, inu_range)


def compute_gsr(vol: np.ndarray, brain_mask: np.ndarray, axis: int) -> float:
    """MRIQC Ghost-to-Signal Ratio along a given axis: (mu_G - mu_NG) / mu_S."""
    n = vol.shape[axis]
    shifted = np.roll(brain_mask, shift=n // 2, axis=axis)
    ghost_mask = shifted & (~brain_mask)
    non_ghost_mask = (~shifted) & (~brain_mask)
    mu_s = float(np.mean(vol[brain_mask])) if int(brain_mask.sum()) > 0 else 0.0
    if mu_s <= _EPS or int(ghost_mask.sum()) < 8 or int(non_ghost_mask.sum()) < 8:
        return 0.0
    mu_g = float(np.mean(vol[ghost_mask]))
    mu_ng = float(np.mean(vol[non_ghost_mask]))
    return float((mu_g - mu_ng) / (mu_s + _EPS))


def _compute_head_and_bg_masks(
    vol: np.ndarray,
    icv_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast full-head envelope (`head_mask`) and air background (`bg_mask`).

    Uses 2x downsampling on full-head scans (`min_dim >= 96`) for ~30x speedup over full-res
    3D morphological filtering, and restricts `bg_mask` to superior air above the inferior
    intracranial edge (MRIQC 'hat' airmask) when sufficient superior air exists.
    """
    shape = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    min_dim = min(shape)

    head: np.ndarray
    dil: np.ndarray
    if min_dim >= 96:
        ds = vol[::2, ::2, ::2]
        pos = ds[ds > 0]
        if pos.size < 32:
            return np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)
        p99 = float(np.percentile(pos, 99.5))
        clipped = np.clip(ds, 0.0, p99)
        try:
            thresh = float(threshold_otsu(clipped[clipped > 0])) * 0.40
        except Exception:
            thresh = float(np.percentile(pos, 25.0))
        raw: np.ndarray = ds > max(thresh, float(np.percentile(pos, 10.0)))
        raw = ndimage.binary_closing(raw, iterations=2)
        raw = ndimage.binary_fill_holes(raw)
        raw = _largest_component(raw)
        dil_ds = ndimage.binary_dilation(raw, iterations=2)
        head = np.repeat(np.repeat(np.repeat(raw, 2, axis=0), 2, axis=1), 2, axis=2)[
            : shape[0], : shape[1], : shape[2]
        ]
        dil = np.repeat(np.repeat(np.repeat(dil_ds, 2, axis=0), 2, axis=1), 2, axis=2)[
            : shape[0], : shape[1], : shape[2]
        ]
    else:
        pos = vol[vol > 0]
        if pos.size < 32:
            return np.ones(shape, dtype=bool), np.zeros(shape, dtype=bool)
        p99 = float(np.percentile(pos, 99.5))
        clipped = np.clip(vol, 0.0, p99)
        try:
            thresh = float(threshold_otsu(clipped[clipped > 0])) * 0.45
        except Exception:
            thresh = float(np.percentile(pos, 25.0))
        raw = vol > max(thresh, float(np.percentile(pos, 10.0)))
        raw = ndimage.binary_closing(raw, iterations=2)
        raw = ndimage.binary_fill_holes(raw)
        head = _largest_component(raw)
        if int(head.sum()) < 64:
            head = vol > float(np.percentile(pos, 30.0))
        dil = ndimage.binary_dilation(head, iterations=4)

    if icv_mask is not None and icv_mask.shape == shape and int(icv_mask.sum()) >= 64:
        head = head | icv_mask
        bg_full = ~(dil | icv_mask)
        if int(bg_full.sum()) < 32:
            bg_full = ~head
        # MRIQC 'hat' airmask: exclude inferior air below intracranial cavity when abundant
        icv_z = np.where(icv_mask)[2]
        icv_z_min = int(icv_z.min()) if icv_z.size > 0 else 0
        if icv_z_min > 0:
            bg_hat = bg_full.copy()
            bg_hat[:, :, :icv_z_min] = False
            if int(bg_hat.sum()) >= 1024:
                return np.asarray(head, dtype=bool), np.asarray(bg_hat, dtype=bool)
        return np.asarray(head, dtype=bool), np.asarray(bg_full, dtype=bool)

    bg_mask = ~dil
    if int(bg_mask.sum()) < 32:
        bg_mask = ~head
    return np.asarray(head, dtype=bool), np.asarray(bg_mask, dtype=bool)


def _resolve_icv_mask(
    vol: np.ndarray,
    affine: np.ndarray,
    modality: str,
    icv_mask: np.ndarray | None,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resolve `(icv_mask, head_mask, bg_mask)` for structural IQM extraction.

    Uses external `icv_mask` if supplied, else DIPY EVAC+ on human-scale structural scans
    (`T1w`, `T2w`, `FLAIR`), falling back seamlessly to offline morphological ICV on compact
    phantoms or implausible non-T1w mask volumes.
    """
    from ghibli.synthesis.brain_mask import (
        _is_human_scale_volume,
        _morphological_icv_fallback,
        _run_dipy_evac,
    )

    shape = (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    resolved_icv: np.ndarray | None = None

    if icv_mask is not None and icv_mask.shape == shape:
        cand = np.asarray(icv_mask > 0.5, dtype=bool)
        if int(cand.sum()) >= 64:
            resolved_icv = cand

    if (
        resolved_icv is None
        and modality in ("T1w", "T2w", "FLAIR")
        and _is_human_scale_volume(shape, affine)
    ):
        evac_mask = _run_dipy_evac(vol, affine, device=device)
        if evac_mask is not None and int(evac_mask.sum()) >= 128:
            if modality == "T1w":
                resolved_icv = evac_mask
            else:
                vox_mm3 = float(np.prod(np.linalg.norm(affine[:3, :3], axis=0)))
                vol_ml = float(evac_mask.sum()) * vox_mm3 / 1000.0
                if 250.0 <= vol_ml <= 2600.0:
                    resolved_icv = evac_mask

    if resolved_icv is not None:
        head_mask, bg_mask = _compute_head_and_bg_masks(vol, icv_mask=resolved_icv)
        return resolved_icv, head_mask, bg_mask

    head_mask, bg_mask = _compute_head_and_bg_masks(vol, icv_mask=None)
    morph_icv, _, _ = _morphological_icv_fallback(vol, head_mask)
    if int(morph_icv.sum()) < 64:
        morph_icv = head_mask.copy()
    return morph_icv, head_mask, bg_mask


def _segment_icv_tissues_full(
    v_corr: np.ndarray,
    icv_mask: np.ndarray,
    modality: str = "T1w",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, float]:
    """3-class GMM + spatial MRF smoothing inside `icv_mask` with WM mask & MRIQC rPVE.

    Returns `(csf_vals, gm_vals, wm_vals, wm_mask_3d, rpve_csf, rpve_gm, rpve_wm)`.
    """
    icv_vals = np.asarray(v_corr[icv_mask], dtype=np.float64)
    empty_wm = np.zeros(icv_mask.shape, dtype=bool)
    if icv_vals.size < 64 or float(np.std(icv_vals)) <= _EPS:
        return (icv_vals, icv_vals, icv_vals, empty_wm, 0.0, 0.0, 0.0)

    p05, p995 = np.percentile(icv_vals, [0.5, 99.5])
    fit_pool = icv_vals[(icv_vals >= p05) & (icv_vals <= p995)]
    if fit_pool.size < 64 or float(np.std(fit_pool)) <= _EPS:
        fit_pool = icv_vals

    rng = np.random.default_rng(42)
    if fit_pool.size > 30_000:
        fit_samp = fit_pool[rng.choice(fit_pool.size, size=30_000, replace=False)]
    else:
        fit_samp = fit_pool

    def _compute_rpve(prob_vec: np.ndarray) -> float:
        mid = (prob_vec > 0.02) & (prob_vec < 0.98)
        if not np.any(mid):
            return 0.0
        pv_err = float(np.sum(np.minimum(prob_vec[mid], 1.0 - prob_vec[mid])))
        denom = max(float(np.sum(prob_vec >= 0.5)), 1.0)
        return float(pv_err / denom)

    try:
        cov_type = "full" if modality in ("T2w", "FLAIR") else "tied"
        gmm = GaussianMixture(
            n_components=3,
            covariance_type=cov_type,
            reg_covar=1e-4 if cov_type == "full" else 1e-6,
            random_state=42,
            max_iter=100,
        )
        gmm.fit(fit_samp[:, None])
        order = np.argsort(gmm.means_.ravel())
        probs_raw = gmm.predict_proba(icv_vals[:, None])[:, order]

        # Spatial MRF posterior smoothing inside tight ICV bounding box (FSL FAST style)
        coords = np.argwhere(icv_mask)
        c0 = coords.min(axis=0)
        c1 = coords.max(axis=0) + 1
        sl = (
            slice(int(c0[0]), int(c1[0])),
            slice(int(c0[1]), int(c1[1])),
            slice(int(c0[2]), int(c1[2])),
        )
        icv_crop = icv_mask[sl]
        mrf_sigma = 1.0 if min(icv_crop.shape) >= 24 else 0.5

        p_maps = np.zeros((3, *icv_crop.shape), dtype=np.float32)
        for k in range(3):
            p_maps[k][icv_crop] = probs_raw[:, k].astype(np.float32)
            p_maps[k] = ndimage.gaussian_filter(p_maps[k], sigma=mrf_sigma)
        labels = np.argmax(p_maps, axis=0)[icv_crop]

        c_low = icv_vals[labels == 0]
        c_mid = icv_vals[labels == 1]
        c_high = icv_vals[labels == 2]
        if c_low.size >= 8 and c_mid.size >= 8 and c_high.size >= 8:
            p_icv = p_maps[:, icv_crop].astype(np.float64)
            p_sum = np.maximum(np.sum(p_icv, axis=0, keepdims=True), _EPS)
            p_norm = p_icv / p_sum

            if modality == "T2w":
                csf_idx, gm_idx, wm_idx = 2, 1, 0
            elif modality == "FLAIR":
                csf_idx, gm_idx, wm_idx = 0, 2, 1
            else:
                csf_idx, gm_idx, wm_idx = 0, 1, 2

            wm_mask_3d = np.zeros(icv_mask.shape, dtype=bool)
            wm_crop = np.zeros(icv_crop.shape, dtype=bool)
            wm_crop[icv_crop] = labels == wm_idx
            wm_mask_3d[sl] = wm_crop

            vals_by_idx = (c_low, c_mid, c_high)
            return (
                vals_by_idx[csf_idx],
                vals_by_idx[gm_idx],
                vals_by_idx[wm_idx],
                wm_mask_3d,
                _compute_rpve(p_norm[csf_idx]),
                _compute_rpve(p_norm[gm_idx]),
                _compute_rpve(p_norm[wm_idx]),
            )
    except Exception:
        pass

    # Deterministic quantile fallback on degenerate / tiny phantoms
    q33, q67 = np.percentile(icv_vals, [33.3, 66.7])
    c_low = icv_vals[icv_vals < q33]
    c_mid = icv_vals[(icv_vals >= q33) & (icv_vals < q67)]
    c_high = icv_vals[icv_vals >= q67]
    if c_low.size < 4 or c_mid.size < 4 or c_high.size < 4:
        return (icv_vals, icv_vals, icv_vals, empty_wm, 0.0, 0.0, 0.0)
    wm_mask_3d = np.zeros(icv_mask.shape, dtype=bool)
    if modality == "T2w":
        wm_mask_3d[icv_mask] = icv_vals < q33
        return (c_high, c_mid, c_low, wm_mask_3d, 0.0, 0.0, 0.0)
    if modality == "FLAIR":
        wm_mask_3d[icv_mask] = (icv_vals >= q33) & (icv_vals < q67)
        return (c_low, c_high, c_mid, wm_mask_3d, 0.0, 0.0, 0.0)
    wm_mask_3d[icv_mask] = icv_vals >= q67
    return (c_low, c_mid, c_high, wm_mask_3d, 0.0, 0.0, 0.0)


def _segment_icv_tissues(
    v_corr: np.ndarray,
    icv_mask: np.ndarray,
    modality: str = "T1w",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """3-class GMM + spatial MRF smoothing inside `icv_mask`.

    Uses tied covariance on `T1w` (matching validated MR-ART alignment) and full covariance
    on `T2w`/`FLAIR` where CSF and parenchymal classes have strongly unequal intensity spreads.
    Returns 1D voxel arrays `(csf_vals, gm_vals, wm_vals)` extracted from `v_corr[icv_mask]`.
    """
    csf_vals, gm_vals, wm_vals, _, _, _, _ = _segment_icv_tissues_full(
        v_corr, icv_mask, modality=modality
    )
    return (csf_vals, gm_vals, wm_vals)


def _robust_tissue_stats(vals: np.ndarray) -> tuple[float, float, float, float, int]:
    """Return `(median, mean, std, normal_scaled_mad, count)` for a 1D tissue voxel array."""
    if vals.size == 0:
        return (0.0, 0.0, 0.0, 0.0, 0)
    med = float(np.median(vals))
    mean = float(np.mean(vals))
    std = float(np.std(vals))
    mad = float(stats.median_abs_deviation(vals, scale="normal"))
    return (med, mean, std, mad, int(vals.size))


def extract_structural_iqms(
    vol: np.ndarray,
    zooms: tuple[float, float, float],
    *,
    affine: np.ndarray | None = None,
    modality: str = "T1w",
    icv_mask: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
    device: str = "auto",
) -> dict[str, float]:
    """Extract MRIQC-aligned structural IQMs strictly from a single 3D volume.

    When `exclude_mask` is provided (e.g., clinical lesion mask for pathology-robust QC),
    voxels inside `exclude_mask` are excluded from N4 bias fitting, 3-class tissue GMM
    statistics (`cjv`, `cnr`, `snr_*`, `wm2max`), and spatial smoothness (`fwhm_*`), while
    preserving full-head background air and `efc`.
    """
    v = np.nan_to_num(np.asarray(vol, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    aff = (
        np.asarray(affine, dtype=np.float64)
        if affine is not None
        else np.diag([float(zooms[0]), float(zooms[1]), float(zooms[2]), 1.0])
    )

    brain, head_mask, bg = _resolve_icv_mask(
        v, aff, modality=modality, icv_mask=icv_mask, device=device
    )

    eval_brain = brain
    if exclude_mask is not None and exclude_mask.shape == brain.shape:
        cand_eval = brain & (~np.asarray(exclude_mask, dtype=bool))
        if int(cand_eval.sum()) >= 128:
            eval_brain = cand_eval

    # 1. N4ITK bias field estimation inside intracranial brain mask (excluding optional lesion mask)
    bias_arr, inu_med, inu_range = _estimate_n4_bias_field(v, eval_brain)
    v_corr = (v.astype(np.float64) / np.maximum(bias_arr, 1e-3)).astype(np.float32)

    # 2. 3-class spatial-MRF tissue segmentation on N4-corrected ICV
    csf_raw, gm_raw, wm_raw, wm_mask_3d, rpve_csf, rpve_gm, rpve_wm = _segment_icv_tissues_full(
        v_corr, eval_brain, modality=modality
    )

    # 3. MRIQC-style intensity harmonization: scale p95(v_corr[icv]) -> 1000.0
    #    Scale raw air background by scale_h / inu_med to match brain scale without
    #    amplifying out-of-mask N4 B-spline extrapolation artifacts.
    fg_corr = v_corr[eval_brain].astype(np.float64)
    icv_p95 = max(float(np.percentile(fg_corr, 95.0)), _EPS) if fg_corr.size > 0 else 1.0
    scale_h = 1000.0 / icv_p95
    bg_scale = scale_h / max(inu_med, _EPS)

    fg_h = fg_corr * scale_h
    csf_h = csf_raw * scale_h
    gm_h = gm_raw * scale_h
    wm_h = wm_raw * scale_h
    bg_raw = v[bg].astype(np.float64) if int(bg.sum()) > 0 else np.array([0.0], dtype=np.float64)
    bg_h = bg_raw * bg_scale

    fg_mean = float(np.mean(fg_h))
    fg_std = float(np.std(fg_h))
    fg_p95 = float(np.percentile(fg_h, 95.0))
    bg_mean = float(np.mean(bg_h))
    bg_std = float(np.std(bg_h))
    bg_p95 = float(np.percentile(bg_h, 95.0))

    wm_med, wm_mean, wm_std, wm_mad, n_wm = _robust_tissue_stats(wm_h)
    gm_med, gm_mean, gm_std, gm_mad, n_gm = _robust_tissue_stats(gm_h)
    csf_med, csf_mean, csf_std, _csf_mad, n_csf = _robust_tissue_stats(csf_h)

    # 4. Exact MRIQC 24.0.2 anatomical IQM formulas
    def _tissue_snr(med: float, std: float, n: int) -> float:
        bessel = float(np.sqrt(n / max(n - 1, 1))) if n > 1 else 1.0
        return float(med / max(std * bessel, _EPS))

    snr_wm = _tissue_snr(wm_med, wm_std, n_wm)
    snr_gm = _tissue_snr(gm_med, gm_std, n_gm)
    snr_csf = _tissue_snr(csf_med, csf_std, n_csf)
    snr_total = float((snr_csf + snr_gm + snr_wm) / 3.0)

    bg_sigma_dietrich = max(bg_std * _DIETRICH_CONST, bg_mean * 0.7979, _EPS)
    snrd_total = float(((csf_med + gm_med + wm_med) / 3.0) / bg_sigma_dietrich)

    tissue_diff = abs(wm_med - gm_med)
    cnr = float(tissue_diff / np.sqrt(wm_std**2 + gm_std**2 + bg_std**2 + _EPS))
    cjv = float((wm_mad + gm_mad) / max(tissue_diff, _EPS))

    # wm2max on full N4-corrected volume (p99.95 matches MRIQC 24.0.2)
    pos_corr = v_corr[v_corr > 0]
    p9995 = float(np.percentile(pos_corr, 99.95)) if pos_corr.size > 0 else 1.0
    wm_med_corr = float(np.median(wm_raw)) if wm_raw.size > 0 else 0.0
    wm2max = float(wm_med_corr / max(p9995, _EPS))

    # 5. Global & background artifact IQMs
    efc = compute_efc(v)
    fg_energy = float(np.mean(fg_h**2))
    bg_energy = float(np.mean(bg_h**2))
    fber = float(min(fg_energy / (bg_energy + 1e-4), 1e5))

    qi1, qi2 = compute_qi1_qi2(bg_h)
    fwhm_x, fwhm_y, fwhm_z, fwhm_avg = compute_fwhm(v_corr, eval_brain, zooms)
    gsr_x = compute_gsr(v, brain, axis=0)
    gsr_y = compute_gsr(v, brain, axis=1)

    # 6. CAT12, MRQy/CV sharpness, and physics-specific blind supplemental metrics:
    #    a. CAT12 resolution, background-free local WM Noise Contrast Ratio (NCR),
    #       and Inhomogeneity Contrast Ratio (ICR)
    cat_res = float(np.sqrt((zooms[0] ** 2 + zooms[1] ** 2 + zooms[2] ** 2) / 3.0))
    v_norm = (v_corr.astype(np.float64) * scale_h) / 1000.0
    lap_v = ndimage.laplace(v_norm)
    wm_eroded = ndimage.binary_erosion(wm_mask_3d, iterations=1)
    wm_local_mask = wm_eroded if int(wm_eroded.sum()) >= 32 else wm_mask_3d
    if int(wm_local_mask.sum()) >= 16:
        # 3D 6-neighbor Laplacian divides by sqrt(42) for i.i.d. noise normalization:
        # L = sum_6(nbr) - 6*x => Var(L) = (36 + 6) * sigma^2 = 42 * sigma^2
        wm_lap_mad = float(
            stats.median_abs_deviation(lap_v[wm_local_mask], scale="normal")
        )
        sigma_local_h = (wm_lap_mad / float(np.sqrt(42.0))) * 1000.0
        cat_ncr = float(min(sigma_local_h / max(tissue_diff, _EPS), 50.0))
        wm_bias_rel = (bias_arr[wm_mask_3d] / max(inu_med, _EPS)) * wm_med
        cat_icr = float(min(float(np.std(wm_bias_rel)) / max(tissue_diff, _EPS), 50.0))
    else:
        cat_ncr = 0.0
        cat_icr = 0.0

    #    b. Reference-free sharpness: scale-normalized Laplacian variance (MRQy CPP focus)
    #       and 3D Sobel Tenengrad gradient energy inside eval_brain
    lap_brain = lap_v[eval_brain]
    laplacian_var = float(np.var(lap_brain)) if lap_brain.size > 0 else 0.0
    gx = ndimage.sobel(v_norm, axis=0) / 32.0
    gy = ndimage.sobel(v_norm, axis=1) / 32.0
    gz = ndimage.sobel(v_norm, axis=2) / 32.0
    grad_sq = gx * gx + gy * gy + gz * gz
    tenengrad = float(np.mean(grad_sq[eval_brain])) if int(eval_brain.sum()) > 0 else 0.0

    #    c. Intensity clipping / saturation fraction inside brain
    fg_raw = v[eval_brain]
    v_max = float(np.max(v)) if v.size > 0 else 0.0
    if fg_raw.size > 0 and v_max > _EPS:
        clip_tol = 1e-5 * max(v_max, 1.0)
        intensity_clip_fraction = float(np.mean(fg_raw >= (v_max - clip_tol)))
    else:
        intensity_clip_fraction = 0.0

    #    d. Blind Gibbs ringing oscillation index (edge-adjacent halo vs. deep interior)
    grad_mag = np.sqrt(grad_sq)
    gm_brain = grad_mag[eval_brain]
    if gm_brain.size >= 64:
        edge_thresh = float(np.percentile(gm_brain, 95.0))
        edge_mask = (grad_mag >= max(edge_thresh, _EPS)) & ndimage.binary_dilation(
            eval_brain, iterations=1
        )
        near_1 = ndimage.binary_dilation(edge_mask, iterations=1)
        near_3 = ndimage.binary_dilation(edge_mask, iterations=3)
        near_4 = ndimage.binary_dilation(edge_mask, iterations=4)
        halo_mask = near_3 & (~near_1) & eval_brain
        interior_mask = eval_brain & (~near_4)
        if int(halo_mask.sum()) >= 32 and int(interior_mask.sum()) >= 32:
            halo_osc = float(np.mean(np.abs(lap_v[halo_mask])))
            int_osc = float(np.mean(np.abs(lap_v[interior_mask])))
            gibbs_ringing_index = float(min(halo_osc / max(int_osc, 1e-4), 50.0))
        else:
            gibbs_ringing_index = 1.0
    else:
        gibbs_ringing_index = 1.0

    #    e. Edge clipping fraction (head/brain touching FOV faces)
    clip_ref = brain if int(brain.sum()) > 0 else head_mask
    border = np.zeros_like(clip_ref, dtype=bool)
    border[0, :, :] = border[-1, :, :] = True
    border[:, 0, :] = border[:, -1, :] = True
    border[:, :, 0] = border[:, :, -1] = True
    edge_touch = float(np.sum(clip_ref & border) / max(1, int(np.sum(clip_ref))))

    #    f. Exact-zero voxel fraction in anterior-inferior quadrant (post-noise defacing detector)
    y_start = int(v.shape[1] * 0.55)
    z_end = int(v.shape[2] * 0.60)
    ant_inf_slab = v[:, y_start:, :z_end]
    ant_inf_zero = float(np.mean(ant_inf_slab <= 1e-6)) if ant_inf_slab.size > 0 else 0.0

    #    g. High-frequency energy ratio & k-space spike ratio
    k_mag = np.abs(np.fft.fftshift(np.fft.fftn(v.astype(np.float32))))
    kx, ky, kz = np.meshgrid(
        np.linspace(-1.0, 1.0, v.shape[0], dtype=np.float32),
        np.linspace(-1.0, 1.0, v.shape[1], dtype=np.float32),
        np.linspace(-1.0, 1.0, v.shape[2], dtype=np.float32),
        indexing="ij",
    )
    kr = np.sqrt(kx**2 + ky**2 + kz**2)
    outer = k_mag[kr > 0.55]
    total_k = float(np.sum(k_mag**2)) + _EPS
    hf_ratio = float(np.sum(outer**2) / total_k) if outer.size > 0 else 0.0

    mid_band = k_mag[(kr >= 0.12) & (kr <= 0.75)]
    if mid_band.size > 32:
        med_k = float(np.median(mid_band)) + _EPS
        kspace_spike_ratio = float(np.max(mid_band) / med_k)
    else:
        kspace_spike_ratio = 1.0

    return {
        "snr_total": round(snr_total, 5),
        "snr_wm": round(snr_wm, 5),
        "snr_gm": round(snr_gm, 5),
        "snr_csf": round(snr_csf, 5),
        "snrd_total": round(snrd_total, 5),
        "cnr": round(cnr, 5),
        "cjv": round(min(cjv, 50.0), 5),
        "wm2max": round(wm2max, 5),
        "efc": round(efc, 5),
        "fber": round(fber, 5),
        "qi1": round(qi1, 5),
        "qi2": round(qi2, 5),
        "inu_med": round(inu_med, 5),
        "inu_range": round(inu_range, 5),
        "fwhm_x": round(fwhm_x, 5),
        "fwhm_y": round(fwhm_y, 5),
        "fwhm_z": round(fwhm_z, 5),
        "fwhm_avg": round(fwhm_avg, 5),
        "gsr_x": round(gsr_x, 5),
        "gsr_y": round(gsr_y, 5),
        "rpve_wm": round(rpve_wm, 5),
        "rpve_gm": round(rpve_gm, 5),
        "rpve_csf": round(rpve_csf, 5),
        "cat_ncr": round(cat_ncr, 5),
        "cat_icr": round(cat_icr, 5),
        "cat_res": round(cat_res, 5),
        "laplacian_var": round(laplacian_var, 6),
        "tenengrad": round(tenengrad, 6),
        "intensity_clip_fraction": round(intensity_clip_fraction, 6),
        "gibbs_ringing_index": round(gibbs_ringing_index, 5),
        "summary_fg_mean": round(fg_mean, 5),
        "summary_fg_stdv": round(fg_std, 5),
        "summary_fg_p95": round(fg_p95, 5),
        "summary_bg_mean": round(bg_mean, 5),
        "summary_bg_stdv": round(bg_std, 5),
        "summary_bg_p95": round(bg_p95, 5),
        "summary_wm_mean": round(wm_mean, 5),
        "summary_gm_mean": round(gm_mean, 5),
        "summary_csf_mean": round(csf_mean, 5),
        "edge_clip_fraction": round(edge_touch, 5),
        "anterior_inferior_zero_ratio": round(ant_inf_zero, 5),
        "high_freq_energy_ratio": round(hf_ratio, 6),
        "kspace_spike_ratio": round(min(kspace_spike_ratio, 1e4), 4),
    }
