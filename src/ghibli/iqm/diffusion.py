"""Strictly blind QSIPrep ImageQC + MRIQC-dMRI aligned diffusion (4D DWI) IQMs.

All metrics are quantified solely from the modified 4D DWI NIfTI and .bval/.bvec files
with zero access to simulation metadata.
"""

from __future__ import annotations

import itertools

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.denoise.noise_estimate import estimate_sigma, piesno
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from ghibli.io.orientation import compute_anatomical_priors
from ghibli.iqm.structural import compute_efc, compute_fwhm, compute_gsr

_EPS = 1e-6


def estimate_dwi_fd_proxy(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    zooms: tuple[float, float, float],
    bvals: np.ndarray | None = None,
) -> np.ndarray:
    """Shell-aware blind framewise motion proxy (mm) for multi-shell 4D DWI.

    Prevents cross-shell contrast jumps (b=0 -> b=1000 -> b=2000) and anisotropic WM
    fiber-direction attenuation from masquerading as head motion by:
    1. Converting each volume into a direction-invariant outer brain silhouette (clamped
       smoothly between background air p99 and low foreground p15 so GM and both parallel
       and perpendicular WM saturate cleanly to 1.0 regardless of gradient orientation).
    2. Registering consecutive volumes within the same b-shell (250 s/mm^2 bins) via
       3D sub-voxel phase cross-correlation across left/right hemispheres (capturing both
       rigid translation and rotation while reporting ~0.0 mm on stationary multi-shell DWI).
    """
    n_vols = data_4d.shape[3]
    fd = np.zeros(n_vols, dtype=np.float32)
    if n_vols < 2 or int(brain_mask.sum()) < 32:
        return fd

    bg = ~ndimage.binary_dilation(brain_mask, iterations=5)
    raw_all = np.maximum(data_4d, 0.0).astype(np.float32)
    sils = np.zeros_like(raw_all, dtype=np.float32)

    for v in range(n_vols):
        vol = raw_all[..., v]
        bg_v = vol[bg] if int(bg.sum()) >= 32 else np.array([0.0], dtype=np.float32)
        bg_hi = float(np.percentile(bg_v, 99.0))
        fg_lo = max(bg_hi * 1.5 + 1e-4, float(np.percentile(vol[brain_mask], 15.0)))
        sils[..., v] = np.clip((vol - bg_hi) / max(fg_lo - bg_hi, _EPS), 0.0, 1.0)

    if bvals is not None and len(bvals) == n_vols:
        shells = np.where(bvals <= 50.0, 0, np.rint(bvals / 250.0).astype(int) * 250)
    else:
        shells = np.zeros(n_vols, dtype=int)

    zoom_arr = np.array(zooms, dtype=np.float64)
    coords = np.argwhere(brain_mask)
    cx = int(round(float(np.mean(coords[:, 0]))))
    use_hemis = cx >= 8 and (sils.shape[0] - cx) >= 8

    last_idx_by_shell: dict[int, int] = {}
    for v in range(n_vols):
        sh = int(shells[v])
        if sh in last_idx_by_shell:
            prev_v = last_idx_by_shell[sh]
            if use_hemis:
                shift_l, _, _ = phase_cross_correlation(
                    sils[:cx, :, :, prev_v],
                    sils[:cx, :, :, v],
                    upsample_factor=10,
                    normalization=None,
                )
                shift_r, _, _ = phase_cross_correlation(
                    sils[cx:, :, :, prev_v],
                    sils[cx:, :, :, v],
                    upsample_factor=10,
                    normalization=None,
                )
                disp_l = float(np.sum(np.abs(shift_l) * zoom_arr))
                disp_r = float(np.sum(np.abs(shift_r) * zoom_arr))
                fd[v] = float(0.5 * (disp_l + disp_r))
            else:
                shift, _, _ = phase_cross_correlation(
                    sils[..., prev_v],
                    sils[..., v],
                    upsample_factor=10,
                    normalization=None,
                )
                fd[v] = float(np.sum(np.abs(shift) * zoom_arr))
        last_idx_by_shell[sh] = v

    return fd


def compute_neighbor_dwi_corr_and_contrast(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    bvals: np.ndarray | None = None,
    bvecs: np.ndarray | None = None,
) -> tuple[float, float]:
    """Compute QSIPrep / cs_dmri `(raw_neighbor_corr, dwi_contrast_ratio)` within brain.

    `raw_neighbor_corr` (NDC) is the mean correlation of each DW volume with its nearest
    same-shell q-space neighbor. `dwi_contrast_ratio` (cs_dmri PR #1183) is the ratio of
    nearest-neighbor correlation to most-nearly-perpendicular same-shell correlation.
    """
    n_vols = data_4d.shape[3]
    if n_vols < 2:
        return (1.0, 1.0)
    if bvals is not None and len(bvals) == n_vols:
        dw_idx = np.where(bvals > 150.0)[0]
    else:
        dw_idx = np.arange(n_vols)
    if dw_idx.size < 2:
        dw_idx = np.arange(n_vols)

    vecs = data_4d[brain_mask][:, dw_idx].astype(np.float64)  # (V, M)
    m = vecs.shape[1]
    centered = vecs - np.mean(vecs, axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=0, keepdims=True) + _EPS
    unit = centered / norms

    corrs_par: list[float] = []
    corrs_perp: list[float] = []
    if bvecs is not None and bvecs.shape == (3, n_vols):
        g = bvecs[:, dw_idx].astype(np.float64)
        g_norm = g / (np.linalg.norm(g, axis=0, keepdims=True) + _EPS)
        ang_sim = np.abs(g_norm.T @ g_norm)
        np.fill_diagonal(ang_sim, -1.0)
        # Match multi-shell QSIPrep NDC: restrict nearest neighbor search to the same b-shell
        dw_bvals = bvals[dw_idx] if (bvals is not None and len(bvals) == n_vols) else None
        for i in range(m):
            sims_par = ang_sim[i].copy()
            sims_perp = ang_sim[i].copy()
            sims_perp[i] = 2.0
            if dw_bvals is not None:
                same_shell = np.abs(dw_bvals - dw_bvals[i]) < 150.0
                same_shell[i] = False
                if np.any(same_shell):
                    sims_par[~same_shell] = -2.0
                    sims_perp[~same_shell] = 2.0
            j_par = int(np.argmax(sims_par))
            corrs_par.append(float(np.dot(unit[:, i], unit[:, j_par])))
            if m >= 3:
                j_perp = int(np.argmin(sims_perp))
                corrs_perp.append(float(np.dot(unit[:, i], unit[:, j_perp])))
    else:
        for i in range(m - 1):
            corrs_par.append(float(np.dot(unit[:, i], unit[:, i + 1])))

    ndc = float(np.clip(np.mean(corrs_par) if corrs_par else 0.0, -1.0, 1.0))
    if corrs_perp:
        mean_par = float(np.mean(corrs_par))
        mean_perp = float(np.mean(corrs_perp))
        contrast_ratio = float(np.clip(mean_par / max(mean_perp, 0.05), 0.0, 20.0))
    else:
        contrast_ratio = 1.0
    return (ndc, contrast_ratio)


def compute_neighbor_dwi_corr(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    bvals: np.ndarray | None = None,
    bvecs: np.ndarray | None = None,
) -> float:
    """Compute QSIPrep / DSI Studio raw_neighbor_corr (Neighboring DWI Correlation / NDC)."""
    ndc, _ = compute_neighbor_dwi_corr_and_contrast(
        data_4d, brain_mask, bvals=bvals, bvecs=bvecs
    )
    return ndc


def _eval_fixel_coherence_score(
    v1_wm: np.ndarray,
    wm_coords: np.ndarray,
    wm_fa: np.ndarray,
    v1_grid: np.ndarray,
    fa_grid: np.ndarray,
    zooms_arr: np.ndarray,
    fa_thresh: float,
    cos_thresh: float = 0.75,
) -> float:
    """FA-weighted fraction of WM voxels aligned with +/-1 lattice step along principal vector."""
    if wm_coords.shape[0] == 0:
        return 0.0
    v_vox = v1_wm / zooms_arr[None, :]
    v_max = np.max(np.abs(v_vox), axis=1, keepdims=True) + _EPS
    steps = np.rint(v_vox / v_max).astype(np.int64)  # (N_wm, 3), each component in {-1, 0, 1}

    shape = fa_grid.shape
    fa_sum = float(np.sum(wm_fa))
    if fa_sum <= _EPS:
        return 0.0

    agree_both = np.zeros(wm_coords.shape[0], dtype=np.float64)
    for sign in (1, -1):
        nbr = wm_coords + sign * steps
        in_bounds = (
            (nbr[:, 0] >= 0)
            & (nbr[:, 0] < shape[0])
            & (nbr[:, 1] >= 0)
            & (nbr[:, 1] < shape[1])
            & (nbr[:, 2] >= 0)
            & (nbr[:, 2] < shape[2])
        )
        ok = np.zeros(wm_coords.shape[0], dtype=np.float64)
        if np.any(in_bounds):
            nb_valid = nbr[in_bounds]
            fa_nb = fa_grid[nb_valid[:, 0], nb_valid[:, 1], nb_valid[:, 2]]
            v1_nb = v1_grid[nb_valid[:, 0], nb_valid[:, 1], nb_valid[:, 2]]
            dots = np.abs(np.sum(v1_wm[in_bounds] * v1_nb, axis=1))
            ok[in_bounds] = ((fa_nb > fa_thresh) & (dots >= cos_thresh)).astype(np.float64)
        agree_both += 0.5 * ok
    return float(np.sum(wm_fa * agree_both) / fa_sum)


def _eval_fixel_chain_length(
    v1_wm: np.ndarray,
    wm_coords: np.ndarray,
    wm_fa: np.ndarray,
    v1_grid: np.ndarray,
    fa_grid: np.ndarray,
    zooms_arr: np.ndarray,
    fa_thresh: float,
    cos_thresh: float = 0.75,
    max_steps: int = 15,
) -> float:
    """FA-weighted mean continuous directional lattice chain length (mm) in WM."""
    n_wm = wm_coords.shape[0]
    if n_wm == 0:
        return 0.0
    fa_sum = float(np.sum(wm_fa))
    if fa_sum <= _EPS:
        return 0.0
    shape = fa_grid.shape
    total_len = np.zeros(n_wm, dtype=np.float64)

    for init_sign in (1.0, -1.0):
        pos = wm_coords.copy()
        curr_dir = init_sign * v1_wm.copy()
        active = np.ones(n_wm, dtype=bool)
        for _ in range(max_steps):
            if not np.any(active):
                break
            idx = np.where(active)[0]
            d_act = curr_dir[idx]
            v_vox = d_act / zooms_arr[None, :]
            v_max = np.max(np.abs(v_vox), axis=1, keepdims=True) + _EPS
            step = np.rint(v_vox / v_max).astype(np.int64)
            nxt = pos[idx] + step
            in_bounds = (
                (nxt[:, 0] >= 0)
                & (nxt[:, 0] < shape[0])
                & (nxt[:, 1] >= 0)
                & (nxt[:, 1] < shape[1])
                & (nxt[:, 2] >= 0)
                & (nxt[:, 2] < shape[2])
            )
            still = np.zeros(idx.size, dtype=bool)
            if np.any(in_bounds):
                nb_v = nxt[in_bounds]
                fa_nb = fa_grid[nb_v[:, 0], nb_v[:, 1], nb_v[:, 2]]
                v1_nb = v1_grid[nb_v[:, 0], nb_v[:, 1], nb_v[:, 2]]
                signed_dots = np.sum(d_act[in_bounds] * v1_nb, axis=1)
                abs_dots = np.abs(signed_dots)
                good_sub = (fa_nb > fa_thresh) & (abs_dots >= cos_thresh)
                if np.any(good_sub):
                    good_in_idx = np.where(in_bounds)[0][good_sub]
                    good_global = idx[good_in_idx]
                    step_mm = np.linalg.norm(step[good_in_idx] * zooms_arr[None, :], axis=1)
                    total_len[good_global] += step_mm
                    pos[good_global] = nxt[good_in_idx]
                    signs = np.where(signed_dots[good_sub] >= 0.0, 1.0, -1.0)[:, None]
                    curr_dir[good_global] = signs * v1_nb[good_sub]
                    still[good_in_idx] = True
            active[idx[~still]] = False

    return float(np.sum(wm_fa * total_len) / fa_sum)


def compute_cs_dmri_fixel_and_dti_metrics(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    zooms: tuple[float, float, float],
    bvals: np.ndarray | None = None,
    bvecs: np.ndarray | None = None,
    fa_thresh: float = 0.25,
) -> tuple[float, float, float, float]:
    """Compute `(fixel_coherence, fixel_chain_length, gradient_table_ratio, fa_degenerate_ppm)`.

    Fast vectorized OLS log-linear DTI fit inside `brain_mask` implementing QSIPrep/cs_dmri
    PR #1183 tract-coherence & gradient-table orientation checks plus MRIQC-dMRI FA degeneracy.
    """
    n_vols = data_4d.shape[3]
    if (
        bvals is None
        or bvecs is None
        or len(bvals) != n_vols
        or bvecs.shape != (3, n_vols)
        or int(brain_mask.sum()) < 32
    ):
        return (0.0, 0.0, 1.0, 0.0)

    bvals_arr = np.asarray(bvals, dtype=np.float64)
    b0_idx = np.where(bvals_arr <= 50.0)[0]
    dw_idx = np.where(bvals_arr > 150.0)[0]
    if b0_idx.size == 0 or dw_idx.size < 6:
        return (0.0, 0.0, 1.0, 0.0)

    # Prefer the lowest non-zero shell (<= 1600 s/mm^2) when multi-shell for clean DTI fit
    low_shell = dw_idx[bvals_arr[dw_idx] <= 1600.0]
    fit_idx = low_shell if low_shell.size >= 6 else dw_idx

    g = np.asarray(bvecs[:, fit_idx], dtype=np.float64)
    g_norms = np.linalg.norm(g, axis=0, keepdims=True)
    valid_g = g_norms[0] > 1e-4
    if int(np.sum(valid_g)) < 6:
        return (0.0, 0.0, 1.0, 0.0)
    fit_idx = fit_idx[valid_g]
    g = g[:, valid_g] / g_norms[:, valid_g]
    b_fit = bvals_arr[fit_idx] / 1000.0  # scale b to ms/um^2 for numerical conditioning

    # Design matrix B: (M, 6) for [Dxx, Dyy, Dzz, Dxy, Dxz, Dyz]
    design = np.column_stack(
        [
            b_fit * g[0] * g[0],
            b_fit * g[1] * g[1],
            b_fit * g[2] * g[2],
            2.0 * b_fit * g[0] * g[1],
            2.0 * b_fit * g[0] * g[2],
            2.0 * b_fit * g[1] * g[2],
        ]
    )
    if np.linalg.matrix_rank(design) < 6:
        return (0.0, 0.0, 1.0, 0.0)

    b0_mean = np.mean(data_4d[..., b0_idx].astype(np.float64, copy=False), axis=3)
    # Tighten brain mask to tissue parenchyma (exclude dim scalp/air-rim voxels with pure noise)
    b0_fg = b0_mean[brain_mask]
    b0_pos = b0_fg[b0_fg > _EPS]
    if b0_pos.size < 32:
        return (0.0, 0.0, 1.0, 0.0)
    clip = 0.5 * float(np.median(b0_pos))
    for _ in range(6):
        above = b0_pos[b0_pos >= clip]
        if above.size < 32:
            break
        clip = 0.5 * float(np.median(above))
    dti_mask = brain_mask & (b0_mean >= clip)
    if int(dti_mask.sum()) < 32:
        dti_mask = brain_mask

    s0 = b0_mean[dti_mask]
    sdw = data_4d[dti_mask][:, fit_idx].astype(np.float64)  # (V, M)
    ratio = sdw / np.maximum(s0[:, None], _EPS)
    nonpos_mask = (s0 <= _EPS) | np.any(sdw <= 0.0, axis=1)
    y = -np.log(np.clip(ratio, 1e-6, 1e6))  # (V, M)

    pinv_b = np.linalg.pinv(design)  # (6, M)
    d_vec = y @ pinv_b.T  # (V, 6)
    n_vox = d_vec.shape[0]
    tensors = np.empty((n_vox, 3, 3), dtype=np.float64)
    tensors[:, 0, 0] = d_vec[:, 0]
    tensors[:, 1, 1] = d_vec[:, 1]
    tensors[:, 2, 2] = d_vec[:, 2]
    tensors[:, 0, 1] = tensors[:, 1, 0] = d_vec[:, 3]
    tensors[:, 0, 2] = tensors[:, 2, 0] = d_vec[:, 4]
    tensors[:, 1, 2] = tensors[:, 2, 1] = d_vec[:, 5]

    evals, evecs = np.linalg.eigh(tensors)  # ascending order: evals[:, 2] is largest
    nonfinite = ~np.all(np.isfinite(evals), axis=1)
    neg_ev = evals[:, 0] < -1e-4

    ev_pos = np.maximum(np.nan_to_num(evals, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    ev_mean = np.mean(ev_pos, axis=1, keepdims=True)
    num = np.sum((ev_pos - ev_mean) ** 2, axis=1)
    den = np.sum(ev_pos * ev_pos, axis=1)
    fa = np.where(den > _EPS, np.sqrt(1.5 * num / np.maximum(den, _EPS)), 0.0)
    fa_oob = (fa < 0.0) | (fa > 1.0 + 1e-6)
    fa_degenerate_ppm = float(np.mean(nonpos_mask | nonfinite | neg_ev | fa_oob) * 1e6)

    fa = np.clip(fa, 0.0, 1.0)
    v1 = evecs[:, :, 2]  # (V, 3)

    fa_grid = np.zeros(brain_mask.shape, dtype=np.float64)
    v1_grid = np.zeros((*brain_mask.shape, 3), dtype=np.float64)
    fa_grid[dti_mask] = fa
    v1_grid[dti_mask] = v1

    wm_mask = dti_mask & (fa_grid > fa_thresh)
    wm_coords = np.argwhere(wm_mask)
    if wm_coords.shape[0] < 16:
        return (0.0, 0.0, 1.0, fa_degenerate_ppm)

    wm_fa = fa_grid[wm_coords[:, 0], wm_coords[:, 1], wm_coords[:, 2]]
    v1_wm = v1_grid[wm_coords[:, 0], wm_coords[:, 1], wm_coords[:, 2]]
    zooms_arr = np.array(zooms, dtype=np.float64)

    fixel_coherence = _eval_fixel_coherence_score(
        v1_wm, wm_coords, wm_fa, v1_grid, fa_grid, zooms_arr, fa_thresh
    )
    fixel_chain_length = _eval_fixel_chain_length(
        v1_wm, wm_coords, wm_fa, v1_grid, fa_grid, zooms_arr, fa_thresh
    )

    # Check all 24 antipodally distinct signed-permutation bvec orientations using chain length
    # (multi-step chain continuity is far more sensitive to bvec flips/permutations than 1-step).
    # Applying orthogonal signed permutation P to bvecs rotates v1 -> P @ v1 with identical FA.
    sign_choices = ((1.0, 1.0, 1.0), (-1.0, 1.0, 1.0), (1.0, -1.0, 1.0), (1.0, 1.0, -1.0))
    best_chain = fixel_chain_length
    for perm in itertools.permutations((0, 1, 2)):
        for signs in sign_choices:
            if perm == (0, 1, 2) and signs == (1.0, 1.0, 1.0):
                continue
            s_arr = np.array(signs, dtype=np.float64)
            v1_wm_alt = v1_wm[:, perm] * s_arr[None, :]
            v1_grid_alt = v1_grid[..., perm] * s_arr[None, None, None, :]
            alt_chain = _eval_fixel_chain_length(
                v1_wm_alt, wm_coords, wm_fa, v1_grid_alt, fa_grid, zooms_arr, fa_thresh
            )
            if alt_chain > best_chain:
                best_chain = alt_chain

    if fixel_chain_length > 1e-4:
        gradient_table_ratio = float(min(max(1.0, best_chain / fixel_chain_length), 20.0))
    else:
        gradient_table_ratio = 1.0

    return (fixel_coherence, fixel_chain_length, gradient_table_ratio, fa_degenerate_ppm)


def compute_mppca_noise_summary(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    patch_radius: int = 2,
    max_patches: int = 64,
) -> tuple[float, float]:
    """Veraart et al. (2016) Marchenko-Pastur PCA `(mppca_sigma, mppca_rank_ratio)` inside brain.

    Provides a background-air-free thermal noise estimate and signal-rank fraction (mirroring
    QSIPrep PR #1203 denoiser noise/rank summaries) even when only a single b=0 volume exists.
    """
    n_vols = data_4d.shape[3]
    if n_vols < 6:
        return (0.0, 0.0)
    r = patch_radius
    inner = ndimage.binary_erosion(brain_mask, iterations=r)
    coords = np.argwhere(inner)
    if coords.shape[0] < 8:
        # Respect patch bounds even if brain is compact
        sx, sy, sz = brain_mask.shape
        if sx < 2 * r + 1 or sy < 2 * r + 1 or sz < 2 * r + 1:
            return (0.0, 0.0)
        valid = np.zeros_like(brain_mask, dtype=bool)
        valid[r : sx - r, r : sy - r, r : sz - r] = brain_mask[
            r : sx - r, r : sy - r, r : sz - r
        ]
        coords = np.argwhere(valid)
        if coords.shape[0] < 4:
            return (0.0, 0.0)

    if coords.shape[0] > max_patches:
        step_idx = np.linspace(0, coords.shape[0] - 1, max_patches, dtype=int)
        coords = coords[step_idx]

    m_patch = (2 * r + 1) ** 3
    sigmas: list[float] = []
    rank_ratios: list[float] = []
    for cx, cy, cz in coords:
        patch = data_4d[
            cx - r : cx + r + 1, cy - r : cy + r + 1, cz - r : cz + r + 1, :
        ].reshape(m_patch, n_vols).astype(np.float64)
        patch = patch - np.mean(patch, axis=0, keepdims=True)
        svals = np.linalg.svd(patch, compute_uv=False)
        k_len = svals.size
        if k_len < 3:
            continue
        eigvals = (svals * svals) / float(m_patch)
        # Veraart (2016): find smallest signal rank p where tail eigenvalues fit MP bulk
        chosen_p = k_len - 1
        chosen_sigma2 = float(eigvals[-1])
        for p in range(k_len - 1):
            n_noise = k_len - p
            gamma = float(n_noise) / float(m_patch)
            mean_tail = float(np.mean(eigvals[p:]))
            mp_sigma2 = float((eigvals[p] - eigvals[-1]) / (4.0 * np.sqrt(gamma) + _EPS))
            if mean_tail >= mp_sigma2:
                chosen_p = p
                chosen_sigma2 = max(mean_tail, 0.0)
                break
        sigmas.append(float(np.sqrt(max(chosen_sigma2, 0.0))))
        rank_ratios.append(float(chosen_p) / float(k_len))

    if not sigmas:
        return (0.0, 0.0)
    return (float(np.median(sigmas)), float(np.median(rank_ratios)))


def compute_interleaved_slice_ratio_dwi(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    b0_idx: np.ndarray,
    high_b_idx: np.ndarray,
    slice_axis: int = 2,
) -> float:
    """Anatomy-invariant odd-vs-even slice alternation (Venetian blind index) for 4D DWI."""
    if high_b_idx.size == 0 or data_4d.shape[slice_axis] < 4:
        return 0.0
    moved = np.moveaxis(data_4d, slice_axis, 0)
    mask_m = np.moveaxis(brain_mask, slice_axis, 0)
    valid_z = [z for z in range(moved.shape[0]) if int(mask_m[z].sum()) >= 16]
    if len(valid_z) < 4:
        return 0.0

    b0_ref = np.mean(moved[..., b0_idx].astype(np.float64), axis=3) if b0_idx.size > 0 else np.mean(moved.astype(np.float64), axis=3)
    b0_prof = np.array([float(np.mean(b0_ref[z][mask_m[z]])) for z in valid_z], dtype=np.float64)
    keep_z = b0_prof > _EPS
    if int(np.sum(keep_z)) < 4:
        return 0.0
    kept_slices = [z for z, ok in zip(valid_z, keep_z, strict=True) if ok]
    b0_prof = b0_prof[keep_z]

    dw_prof = np.zeros((len(kept_slices), high_b_idx.size), dtype=np.float64)
    for i, z in enumerate(kept_slices):
        dw_prof[i] = np.mean(moved[z][mask_m[z]][:, high_b_idx], axis=0)

    rel = dw_prof / b0_prof[:, None]
    rel = rel / np.maximum(np.median(rel, axis=0, keepdims=True), _EPS)
    even_m = np.mean(rel[0::2], axis=0)
    odd_m = np.mean(rel[1::2], axis=0)
    return float(np.mean(np.abs(even_m - odd_m)))


def compute_bad_slices_qsiprep(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    slice_axis: int = 2,
    bvals: np.ndarray | None = None,
) -> tuple[int, np.ndarray]:
    """Count corrupted/dropped slices using QSIPrep/DSI Studio neighbor-slice difference heuristic."""
    n_vols = data_4d.shape[3]
    n_slices = data_4d.shape[slice_axis]
    moved = np.moveaxis(data_4d, slice_axis, 0)
    mask_m = np.moveaxis(brain_mask, slice_axis, 0)

    slice_means = np.zeros((n_vols, n_slices), dtype=np.float64)
    valid_z = np.zeros(n_slices, dtype=bool)
    for z in range(n_slices):
        m_z = mask_m[z]
        if int(m_z.sum()) >= 12:
            valid_z[z] = True
            slice_means[:, z] = np.mean(moved[z][m_z], axis=0)

    if bvals is not None and len(bvals) == n_vols:
        dw_mask = bvals > 150.0
        if not np.any(dw_mask):
            dw_mask = np.ones(n_vols, dtype=bool)
    else:
        dw_mask = np.ones(n_vols, dtype=bool)

    ratio_map = np.ones((n_vols, n_slices), dtype=np.float32)
    bad_count = 0
    valid_indices = np.where(valid_z)[0]

    for v in range(n_vols):
        if not dw_mask[v]:
            continue
        for idx_pos in range(1, len(valid_indices) - 1):
            z_prev = valid_indices[idx_pos - 1]
            z_curr = valid_indices[idx_pos]
            z_next = valid_indices[idx_pos + 1]
            s_prev = slice_means[v, z_prev]
            s_curr = slice_means[v, z_curr]
            s_next = slice_means[v, z_next]
            neighbor_avg = 0.5 * (s_prev + s_next) + _EPS
            ratio = s_curr / neighbor_avg
            ratio_map[v, z_curr] = float(ratio)

            diff_curr = abs(s_curr - s_prev) + abs(s_curr - s_next)
            diff_neigh = abs(s_next - s_prev)
            if diff_curr > 2.2 * diff_neigh and ratio < 0.78:
                bad_count += 1

    return bad_count, ratio_map


def compute_within_brain_b0_tsnr(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    b0_idx: np.ndarray,
    high_b_idx: np.ndarray | None = None,
    *,
    erosion_iters: int = 2,
) -> tuple[float, float] | None:
    """Compute vendor-reconstruction-invariant within-brain b=0 tSNR & high-b SNR.

    Immune to scanner background-air processing differences (e.g., GE air zero-masking
    vs. Siemens 64ch Sum-of-Squares non-central chi air floors vs. Adaptive Combine):
    1. Restricts estimation strictly to a 2-voxel eroded interior brain mask (excluding
       background air and CSF/skull boundary partial-volume motion).
    2. Aligns every b=0 volume k >= 1 to b0[0] via 3D sub-voxel phase cross-correlation
       and unitary Fourier phase shifting (`scipy.ndimage.fourier_shift`), which removes
       slow inter-b0 head/scanner drift while preserving thermal white-noise variance
       exactly (Parseval's theorem, zero interpolation-smoothing inflation).
    3. Estimates drift-immune voxelwise thermal noise via the unbiased successive-
       difference (von Neumann) estimator:
       `sigma_v = sqrt(mean((S_{v,k+1} - S_{v,k})^2) / 2)`.
    4. Returns `(b0_tsnr, snr_shell_high_wb)` as interior-brain voxelwise medians, or
       `None` when fewer than 2 b=0 volumes are available.
    """
    if b0_idx.size < 2 or int(brain_mask.sum()) < 16:
        return None

    inner = ndimage.binary_erosion(brain_mask, iterations=erosion_iters)
    if int(inner.sum()) < 64:
        inner = brain_mask

    b0_4d = data_4d[..., b0_idx].astype(np.float64, copy=False)
    mask_f = brain_mask.astype(np.float64)
    ref_masked = b0_4d[..., 0] * mask_f
    aligned = np.empty_like(b0_4d)
    aligned[..., 0] = b0_4d[..., 0]
    for k in range(1, b0_4d.shape[3]):
        shift, _, _ = phase_cross_correlation(
            ref_masked,
            b0_4d[..., k] * mask_f,
            upsample_factor=10,
            normalization=None,
        )
        if float(np.linalg.norm(shift)) >= 0.15:
            aligned[..., k] = np.fft.ifftn(
                ndimage.fourier_shift(np.fft.fftn(b0_4d[..., k]), shift)
            ).real
        else:
            aligned[..., k] = b0_4d[..., k]

    b0_in = aligned[inner]  # (V, K)
    mu_b0 = np.mean(b0_in, axis=1)
    diffs = np.diff(b0_in, axis=1)
    sigma_wb = np.sqrt(np.mean(diffs * diffs, axis=1) / 2.0)

    valid = (mu_b0 > 0.0) & (sigma_wb > _EPS)
    if not np.any(valid):
        return None

    b0_tsnr = float(np.median(mu_b0[valid] / sigma_wb[valid]))
    if high_b_idx is not None and high_b_idx.size > 0:
        hi_mu = np.mean(data_4d[..., high_b_idx].astype(np.float64, copy=False)[inner], axis=1)
        snr_shell_high_wb = float(np.median(np.maximum(hi_mu[valid], 0.0) / sigma_wb[valid]))
    else:
        snr_shell_high_wb = b0_tsnr

    return b0_tsnr, snr_shell_high_wb


def extract_diffusion_iqms(
    data_4d: np.ndarray,
    zooms: tuple[float, float, float],
    bvals: np.ndarray | None = None,
    bvecs: np.ndarray | None = None,
    slice_axis: int = 2,
) -> dict[str, float]:
    """Extract QSIPrep desc-ImageQC_dwi + MRIQC-dMRI aligned IQMs strictly from the 4D DWI volume."""
    arr = np.nan_to_num(np.asarray(data_4d, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 3:
        arr = arr[..., None]
    n_vols = arr.shape[3]

    if bvals is not None and len(bvals) == n_vols:
        bvals_arr = np.asarray(bvals, dtype=np.float64)
        if bvecs is not None and bvecs.shape == (3, n_vols):
            gtab = gradient_table(bvals_arr, bvecs=bvecs.T, b0_threshold=50.0)
            b0_idx = np.where(gtab.b0s_mask)[0]
            high_b_idx = np.where(~gtab.b0s_mask)[0]
        else:
            b0_idx = np.where(bvals_arr <= 50.0)[0]
            high_b_idx = np.where(bvals_arr > 50.0)[0]
        raw_max_b = float(np.max(bvals_arr))
    else:
        b0_idx = np.array([0], dtype=int)
        high_b_idx = np.arange(1, n_vols) if n_vols > 1 else np.array([0], dtype=int)
        raw_max_b = 1000.0

    b0_vol = np.mean(arr[..., b0_idx], axis=3) if b0_idx.size > 0 else np.mean(arr, axis=3)
    priors = compute_anatomical_priors(b0_vol)
    brain = priors.brain_mask
    bg = priors.bg_mask

    # Genuine Koay et al. (2009) PIESNO noise estimation via DIPY (with estimate_sigma & Rayleigh fallback)
    piesno_sigma = 0.0
    try:
        p_sig = np.asarray(piesno(arr, N=1, return_mask=False), dtype=np.float64)
        pos_sig = p_sig[np.isfinite(p_sig) & (p_sig > 1e-4)]
        if pos_sig.size > 0:
            piesno_sigma = float(np.median(pos_sig))
    except Exception:
        piesno_sigma = 0.0

    if piesno_sigma <= 1e-4:
        try:
            est = np.asarray(estimate_sigma(arr, N=1), dtype=np.float64)
            pos_est = est[np.isfinite(est) & (est > 1e-4)]
            if pos_est.size > 0:
                piesno_sigma = float(np.median(pos_est))
        except Exception:
            piesno_sigma = 0.0

    bg_vals_b0 = b0_vol[bg] if int(bg.sum()) > 0 else np.array([0.0], dtype=np.float32)
    if piesno_sigma <= 1e-4:
        piesno_sigma = float(max(np.std(bg_vals_b0) * 1.5264, np.mean(bg_vals_b0) * 0.7979, _EPS))
    raw_b0_snr = float(np.mean(b0_vol[brain]) / max(piesno_sigma, _EPS))

    efc_b0 = compute_efc(b0_vol)
    fg_b0_e = float(np.mean(b0_vol[brain].astype(np.float64) ** 2)) if int(brain.sum()) > 0 else 0.0
    bg_b0_e = float(np.mean(bg_vals_b0.astype(np.float64) ** 2)) if bg_vals_b0.size > 0 else 0.0
    fber_b0 = float(min(fg_b0_e / (bg_b0_e + 1e-4), 1e5))
    gsr_x_b0 = compute_gsr(b0_vol, brain, axis=0)
    gsr_y_b0 = compute_gsr(b0_vol, brain, axis=1)
    _, _, _, fwhm_avg_b0 = compute_fwhm(b0_vol, brain, zooms)

    if high_b_idx.size > 0:
        high_b_mean_vol = np.mean(arr[..., high_b_idx], axis=3)
        bg_high = high_b_mean_vol[bg] if int(bg.sum()) > 0 else bg_vals_b0
        sigma_high = float(max(np.std(bg_high) * 1.5264, np.mean(bg_high) * 0.7979, _EPS))
        snr_shell_high = float(np.mean(high_b_mean_vol[brain]) / sigma_high)
    else:
        snr_shell_high = raw_b0_snr

    wb_snr = compute_within_brain_b0_tsnr(arr, brain, b0_idx, high_b_idx)
    if wb_snr is not None:
        b0_tsnr, snr_shell_high_wb = wb_snr
    else:
        b0_tsnr, snr_shell_high_wb = raw_b0_snr, snr_shell_high

    if b0_idx.size >= 2 and int(brain.sum()) > 0:
        b0_means = np.array(
            [float(np.mean(arr[..., int(k)][brain])) for k in b0_idx], dtype=np.float64
        )
        b0_avg = float(np.mean(b0_means))
        b0_drift_pct = (
            float(100.0 * (np.max(b0_means) - np.min(b0_means)) / abs(b0_avg))
            if abs(b0_avg) > _EPS
            else 0.0
        )
    else:
        b0_drift_pct = 0.0

    if bvals is not None and len(bvals) == n_vols:
        bvals_num = np.asarray(bvals, dtype=np.float64)
        nz_b = bvals_num[bvals_num > 50.0]
        n_shells = int(np.unique(np.rint(nz_b / 250.0).astype(int)).size) if nz_b.size > 0 else 0
    else:
        n_shells = 1 if high_b_idx.size > 0 else 0

    raw_neighbor_corr, dwi_contrast_ratio = compute_neighbor_dwi_corr_and_contrast(
        arr, brain, bvals=bvals, bvecs=bvecs
    )
    raw_num_bad_slices, _ = compute_bad_slices_qsiprep(
        arr, brain, slice_axis=slice_axis, bvals=bvals
    )
    (
        fixel_coherence,
        fixel_chain_length,
        gradient_table_ratio,
        fa_degenerate_ppm,
    ) = compute_cs_dmri_fixel_and_dti_metrics(
        arr, brain, zooms=zooms, bvals=bvals, bvecs=bvecs
    )
    mppca_sigma, mppca_rank_ratio = compute_mppca_noise_summary(arr, brain)
    interleaved_slice_ratio = compute_interleaved_slice_ratio_dwi(
        arr, brain, b0_idx=b0_idx, high_b_idx=high_b_idx, slice_axis=slice_axis
    )

    if high_b_idx.size >= 3:
        shell_ts = arr[brain][:, high_b_idx].astype(np.float64)
        mean_dw = np.mean(shell_ts, axis=1, keepdims=True) + _EPS
        cv_dw = float(np.median(np.std(shell_ts, axis=1) / mean_dw[:, 0]))
        raw_coherence_index = float(np.clip(1.0 / (1.0 + cv_dw), 0.0, 1.0))
    else:
        raw_coherence_index = 1.0

    if high_b_idx.size >= 3:
        dw_ts = arr[brain][:, high_b_idx].astype(np.float64)
        med = np.median(dw_ts, axis=1, keepdims=True)
        mad = np.median(np.abs(dw_ts - med), axis=1, keepdims=True) + _EPS
        spike_mask = np.abs(dw_ts - med) > 4.5 * 1.4826 * mad
        spikes_ppm = float(np.mean(spike_mask) * 1e6)
    else:
        spikes_ppm = 0.0

    # Strictly image-derived shell-aware motion proxy (never reads simulation metadata)
    fd_series = estimate_dwi_fd_proxy(arr, brain, zooms, bvals=bvals)
    mean_fd = float(np.mean(fd_series))
    max_fd = float(np.max(fd_series))

    return {
        "raw_neighbor_corr": round(raw_neighbor_corr, 5),
        "dwi_contrast_ratio": round(dwi_contrast_ratio, 5),
        "fixel_coherence": round(fixel_coherence, 5),
        "fixel_chain_length": round(fixel_chain_length, 5),
        "gradient_table_ratio": round(gradient_table_ratio, 5),
        "fa_degenerate_ppm": round(fa_degenerate_ppm, 2),
        "raw_num_bad_slices": float(raw_num_bad_slices),
        "interleaved_slice_ratio": round(interleaved_slice_ratio, 6),
        "raw_coherence_index": round(raw_coherence_index, 5),
        "raw_b0_snr": round(raw_b0_snr, 5),
        "snr_shell_high": round(snr_shell_high, 5),
        "b0_tsnr": round(b0_tsnr, 5),
        "snr_shell_high_wb": round(snr_shell_high_wb, 5),
        "b0_drift_pct": round(b0_drift_pct, 5),
        "piesno_sigma": round(piesno_sigma, 5),
        "mppca_sigma": round(mppca_sigma, 5),
        "mppca_rank_ratio": round(mppca_rank_ratio, 5),
        "spikes_ppm": round(spikes_ppm, 2),
        "efc_b0": round(efc_b0, 5),
        "fber_b0": round(fber_b0, 5),
        "gsr_x_b0": round(gsr_x_b0, 5),
        "gsr_y_b0": round(gsr_y_b0, 5),
        "fwhm_avg_b0": round(fwhm_avg_b0, 5),
        "mean_fd": round(mean_fd, 5),
        "max_fd": round(max_fd, 5),
        "raw_dimension_x": float(arr.shape[0]),
        "raw_dimension_y": float(arr.shape[1]),
        "raw_dimension_z": float(arr.shape[2]),
        "raw_num_directions": float(high_b_idx.size),
        "n_b0_volumes": float(b0_idx.size),
        "n_shells": float(n_shells),
        "raw_max_b": round(raw_max_b, 1),
    }
