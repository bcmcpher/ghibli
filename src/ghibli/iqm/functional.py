"""Strictly blind MRIQC + fMRIPrep aligned functional (4D BOLD) IQMs.

All metrics—including framewise motion estimates—are quantified solely from the
4D BOLD volume with zero access to simulation metadata.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, stats

from ghibli.io.orientation import compute_anatomical_priors
from ghibli.iqm.structural import compute_efc, compute_fwhm, compute_gsr

_EPS = 1e-6


def _compute_epi_automask(mean_vol: np.ndarray, fallback_mask: np.ndarray) -> np.ndarray:
    """AFNI 3dClipLevel/3dAutomask-style tight EPI brain mask for MRIQC-aligned BOLD IQMs.

    Seeds the iterative half-median clip level from ``fallback_mask`` (Otsu foreground) so
    elevated Rician background floors never capture air voxels, then applies morphological
    opening, largest connected component extraction, and hole filling to exclude dim EPI
    rim, scalp, and susceptibility-border voxels.
    """
    fg_vals = mean_vol[fallback_mask]
    fg_pos = fg_vals[fg_vals > 0.0]
    if fg_pos.size < 64:
        return fallback_mask

    clip = 0.5 * float(np.median(fg_pos))
    for _ in range(10):
        above = fg_pos[fg_pos >= clip]
        if above.size < 32:
            break
        new_clip = 0.5 * float(np.median(above))
        if abs(new_clip - clip) <= 1e-4 * max(clip, 1.0):
            clip = new_clip
            break
        clip = new_clip

    mask = (mean_vol >= clip) & fallback_mask
    opened = ndimage.binary_opening(mask, iterations=1)
    if int(opened.sum()) >= 64:
        mask = opened
    lbl, n_comp = ndimage.label(mask)
    if n_comp > 0:
        counts = np.bincount(lbl.ravel())
        counts[0] = 0
        mask = lbl == int(np.argmax(counts))
    mask = ndimage.binary_fill_holes(mask)
    return mask if int(mask.sum()) >= 64 else fallback_mask


def _detect_dummy_trs(global_sig: np.ndarray) -> int:
    """Detect initial non-steady-state T1 saturation TRs without triggering on smooth drift."""
    n_t = int(global_sig.shape[0])
    if n_t < 12:
        return 0
    steady_start = min(10, n_t // 4)
    steady = global_sig[steady_start:]
    gs_med = float(np.median(steady))
    gs_mad = float(np.median(np.abs(steady - gs_med))) + _EPS
    diffs = np.abs(np.diff(steady))
    diff_med = float(np.median(diffs))
    diff_mad = float(np.median(np.abs(diffs - diff_med))) + _EPS
    step_thresh = max(diff_med + 3.0 * 1.4826 * diff_mad, 3.0 * diff_med, 0.02 * abs(gs_med))

    max_check = min(10, n_t - 5)
    dummy_trs = 0
    for t in range(max_check):
        # True T1 non-steady-state saturation starts elevated above steady state and decays downward
        elevated = (float(global_sig[t]) - gs_med) > max(3.5 * 1.4826 * gs_mad, 0.03 * abs(gs_med))
        steep_drop = (float(global_sig[t]) - float(global_sig[t + 1])) > step_thresh
        if elevated and steep_drop:
            dummy_trs = t + 1
        else:
            break
    return dummy_trs


def compute_dvars_series(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    intensity_normalization: float = 1000.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute MRIQC/Nipype-aligned DVARS (dvars_nstd, dvars_std, dvars_vstd; Nichols 2017).

    Normalizes brain median intensity to ``intensity_normalization`` (default 1000.0) so
    ``dvars_nstd`` is invariant to scanner gain/scaling (e.g. Philips floating-point scale),
    uses robust IQR temporal SD (``IQR / 1.349``) with unclipped lag-1 autocorrelation
    (``ar1``) to compute per-voxel expected temporal-difference SD ``sd_d``, and normalizes
    ``dvars_std = dvars_nstd / mean(sd_d)``.
    """
    ts = data_4d[brain_mask].astype(np.float64)  # (V, T)
    n_t = ts.shape[1]
    if n_t < 2 or ts.shape[0] < 8:
        z = np.zeros(max(1, n_t), dtype=np.float32)
        return z, z, z

    if intensity_normalization > 0.0:
        med_fg = float(np.median(ts))
        if med_fg > _EPS:
            ts = ts * (float(intensity_normalization) / med_fg)

    q75, q25 = np.percentile(ts, [75.0, 25.0], axis=1)
    iqr_sd = (q75 - q25) / 1.349
    keep = iqr_sd > 1e-3
    if int(np.sum(keep)) >= 8:
        ts_k = ts[keep]
        vox_sd = iqr_sd[keep]
    else:
        raw_sd = np.std(ts, axis=1)
        keep_raw = raw_sd > _EPS
        if int(np.sum(keep_raw)) < 8:
            z = np.zeros(n_t, dtype=np.float32)
            return z, z, z
        ts_k = ts[keep_raw]
        vox_sd = raw_sd[keep_raw]

    diff = np.diff(ts_k, axis=1)
    dvars_nstd = np.sqrt(np.mean(diff**2, axis=0))

    v0 = ts_k[:, :-1] - np.mean(ts_k[:, :-1], axis=1, keepdims=True)
    v1 = ts_k[:, 1:] - np.mean(ts_k[:, 1:], axis=1, keepdims=True)
    ar1 = np.sum(v0 * v1, axis=1) / (
        np.sqrt(np.sum(v0**2, axis=1) * np.sum(v1**2, axis=1)) + 1e-12
    )
    ar1 = np.clip(ar1, -0.9999, 0.9999)

    expected_diff_sd_vox = np.sqrt(np.maximum(2.0 * (1.0 - ar1), 0.0)) * vox_sd
    expected_sd_mean = float(np.mean(expected_diff_sd_vox))
    dvars_std = dvars_nstd / (expected_sd_mean + _EPS)

    vox_norm = diff / (expected_diff_sd_vox[:, None] + _EPS)
    dvars_vstd = np.sqrt(np.mean(vox_norm**2, axis=0))

    pad = np.array([0.0], dtype=np.float64)
    return (
        np.concatenate([pad, dvars_nstd]).astype(np.float32),
        np.concatenate([pad, dvars_std]).astype(np.float32),
        np.concatenate([pad, dvars_vstd]).astype(np.float32),
    )


def estimate_fd_proxy(
    data_4d: np.ndarray,
    brain_mask: np.ndarray,
    zooms: tuple[float, float, float],
) -> np.ndarray:
    """Blind image-only framewise motion proxy (mm) sensitive to both translation and rotation.

    Computes frame-to-frame L1 center-of-mass shifts across 6 directional brain half-spaces
    (left/right, anterior/posterior, inferior/superior) within a dilated foreground envelope,
    capturing both bulk translations and rotations around the head center.
    """
    n_t = data_4d.shape[3]
    fd = np.zeros(n_t, dtype=np.float32)
    if n_t < 2:
        return fd

    # Use full-volume positive coordinates inside a mild dilated envelope so shifted edges stay in view
    coords = np.argwhere(brain_mask).astype(np.float64)
    if coords.shape[0] < 32:
        return fd

    zoom_arr = np.array(zooms, dtype=np.float64)[:, None]
    centroid = np.mean(coords, axis=0)
    weights = np.maximum(data_4d[brain_mask], 0.0).astype(np.float64)  # (V, T)

    half_displacements: list[np.ndarray] = []
    for axis in range(3):
        for side_mask in (coords[:, axis] >= centroid[axis], coords[:, axis] < centroid[axis]):
            if int(np.sum(side_mask)) < 16:
                continue
            c_sub = coords[side_mask]  # (V_sub, 3)
            w_sub = weights[side_mask]  # (V_sub, T)
            w_sum = np.sum(w_sub, axis=0) + _EPS
            com_mm = ((c_sub.T @ w_sub) / w_sum[None, :]) * zoom_arr  # (3, T)
            half_displacements.append(np.sum(np.abs(np.diff(com_mm, axis=1)), axis=0))

    if half_displacements:
        # Mean L1 displacement across half-brain regions (in mm)
        fd[1:] = np.mean(np.vstack(half_displacements), axis=0).astype(np.float32)
    return fd


def compute_gcor(ts: np.ndarray) -> float:
    """Exact MRIQC / AFNI @compute_gcor Global Correlation (Saad et al., 2013).

    Computes ``||mean_v(unit(x_v - mean(x_v)))||_2^2`` over brain voxels ``ts`` of shape ``(V, T)``.
    """
    if ts.ndim != 2 or ts.shape[0] < 4 or ts.shape[1] < 3:
        return 0.0
    xc = ts - np.mean(ts, axis=1, keepdims=True)
    norms = np.linalg.norm(xc, axis=1)
    keep = norms > _EPS
    if int(np.sum(keep)) < 4:
        return 0.0
    xu = xc[keep] / norms[keep, None]
    g_mean = np.mean(xu, axis=0)
    return float(np.clip(np.dot(g_mean, g_mean), 0.0, 1.0))


def compute_fbirn_metrics(ts: np.ndarray) -> tuple[float, float, float]:
    """Compute fBIRN QA metrics `(sfnr, pct_fluctuation, pct_drift)` with 2nd-order detrending."""
    if ts.ndim != 2 or ts.shape[0] < 4 or ts.shape[1] < 4:
        return (0.0, 0.0, 0.0)
    n_t = ts.shape[1]
    t = np.linspace(-1.0, 1.0, n_t, dtype=np.float64)
    design = np.column_stack([np.ones(n_t, dtype=np.float64), t, t * t])
    q_basis, _ = np.linalg.qr(design)  # (T, 3) orthonormal polynomial basis

    trend = (ts @ q_basis) @ q_basis.T
    resid = ts - trend
    vox_mean = np.mean(ts, axis=1)
    vox_sd = np.std(resid, axis=1) + _EPS
    sfnr = float(np.median(vox_mean / vox_sd))

    gs = np.mean(ts, axis=0)
    gs_mean = float(np.mean(gs))
    if abs(gs_mean) <= _EPS:
        return (sfnr, 0.0, 0.0)
    gs_trend = (gs @ q_basis) @ q_basis.T
    gs_resid = gs - gs_trend
    pct_fluctuation = float(100.0 * np.std(gs_resid) / abs(gs_mean))
    pct_drift = float(100.0 * (np.max(gs_trend) - np.min(gs_trend)) / abs(gs_mean))
    return (sfnr, pct_fluctuation, pct_drift)


def compute_venetian_blind_bold(
    steady_arr: np.ndarray,
    brain_mask: np.ndarray,
    slice_axis: int = 2,
) -> float:
    """Anatomy-invariant interleaved odd/even slice alternation index for 4D BOLD."""
    n_t = steady_arr.shape[3]
    if n_t < 2 or steady_arr.shape[slice_axis] < 4:
        return 0.0
    moved = np.moveaxis(steady_arr, slice_axis, 0)  # (Z, A, B, T)
    mask_m = np.moveaxis(brain_mask, slice_axis, 0)  # (Z, A, B)
    valid_z = [z for z in range(moved.shape[0]) if int(mask_m[z].sum()) >= 16]
    if len(valid_z) < 4:
        return 0.0

    slice_ts = np.zeros((len(valid_z), n_t), dtype=np.float64)
    for idx, z in enumerate(valid_z):
        slice_ts[idx] = np.mean(moved[z][mask_m[z]], axis=0)

    med_profile = np.median(slice_ts, axis=1, keepdims=True)
    valid_rows = med_profile[:, 0] > _EPS
    if int(np.sum(valid_rows)) < 4:
        return 0.0
    rel = slice_ts[valid_rows] / med_profile[valid_rows]
    # Normalize each TR to unit median so global drift/scaling cancels out
    rel = rel / np.maximum(np.median(rel, axis=0, keepdims=True), _EPS)
    even_mean = np.mean(rel[0::2], axis=0)
    odd_mean = np.mean(rel[1::2], axis=0)
    return float(np.mean(np.abs(even_mean - odd_mean)))


def extract_functional_iqms(
    data_4d: np.ndarray,
    zooms: tuple[float, float, float],
    slice_axis: int = 2,
) -> dict[str, float]:
    """Extract MRIQC + fMRIPrep + AFNI + fBIRN + XCP-D aligned IQMs strictly from 4D BOLD."""
    arr = np.nan_to_num(np.asarray(data_4d, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    if arr.ndim == 3:
        arr = arr[..., None]
    n_t = arr.shape[3]

    mean_vol = np.mean(arr, axis=3)
    priors = compute_anatomical_priors(mean_vol)
    brain = _compute_epi_automask(mean_vol, priors.brain_mask)
    bg = priors.bg_mask

    fg_mean = float(np.mean(mean_vol[brain]))
    fg_std = float(np.std(mean_vol[brain], ddof=1)) if int(brain.sum()) > 1 else 0.0
    snr = float(fg_mean / (fg_std + _EPS))
    efc = compute_efc(mean_vol)
    fg_e = float(np.mean(mean_vol[brain].astype(np.float64) ** 2))
    bg_e = float(np.mean(mean_vol[bg].astype(np.float64) ** 2)) if int(bg.sum()) > 0 else 0.0
    fber = float(min(fg_e / (bg_e + 1e-4), 1e5))

    fwhm_x, fwhm_y, fwhm_z, fwhm_avg = compute_fwhm(mean_vol, brain, zooms)
    fwhm_x_vox, fwhm_y_vox, fwhm_z_vox, fwhm_avg_vox = compute_fwhm(
        mean_vol, brain, (1.0, 1.0, 1.0)
    )
    gsr_x = compute_gsr(mean_vol, brain, axis=0)
    gsr_y = compute_gsr(mean_vol, brain, axis=1)

    ts_all = arr[brain].astype(np.float64)  # (V, T)
    global_sig_all = np.mean(ts_all, axis=0)
    dummy_trs = _detect_dummy_trs(global_sig_all)
    steady_arr = arr[..., dummy_trs:] if 0 < dummy_trs < n_t - 4 else arr
    ts = steady_arr[brain].astype(np.float64)
    n_steady = ts.shape[1]

    if n_steady > 1:
        t_mean = np.mean(ts, axis=1)
        t_std = np.std(ts, axis=1) + _EPS
        tsnr_vox = t_mean / t_std
        tsnr = float(np.median(tsnr_vox))
        tsnr_iqr = float(np.percentile(tsnr_vox, 75) - np.percentile(tsnr_vox, 25))
    else:
        tsnr, tsnr_iqr = 0.0, 0.0

    dvars_nstd_s, dvars_std_s, dvars_vstd_s = compute_dvars_series(steady_arr, brain)
    dvars_nstd = float(np.mean(dvars_nstd_s[1:])) if n_steady > 1 else 0.0
    dvars_std = float(np.mean(dvars_std_s[1:])) if n_steady > 1 else 0.0
    dvars_vstd = float(np.mean(dvars_vstd_s[1:])) if n_steady > 1 else 0.0

    # Strictly image-derived FD proxy (never reads simulation metadata)
    fd_series = estimate_fd_proxy(steady_arr, brain, zooms)
    fd_mean = float(np.mean(fd_series))
    fd_max = float(np.max(fd_series))
    fd_num = int(np.sum(fd_series > 0.2))
    fd_perc = float(100.0 * fd_num / max(1, n_steady))

    med_ts = np.median(ts, axis=1)
    aqi_vals: list[float] = []
    for t in range(n_steady):
        r, _ = stats.spearmanr(ts[:, t], med_ts)
        if np.isfinite(r):
            aqi_vals.append(float(1.0 - r))
    aqi = float(np.mean(aqi_vals)) if aqi_vals else 0.0

    mad = np.median(np.abs(ts - med_ts[:, None]), axis=1) + _EPS
    z_mad = np.abs(ts - med_ts[:, None]) / (1.4826 * mad[:, None])
    aor = float(np.mean(z_mad > 3.5))
    outlier_vol_frac = float(np.mean(np.mean(z_mad > 3.5, axis=0) > 0.05))

    # AFNI/MRIQC GCOR, XCP-D FD-DVARS coupling, fBIRN SFNR/fluctuation/drift, Venetian blind, FOV edge
    gcor = compute_gcor(ts)
    if (
        n_steady > 3
        and float(np.std(fd_series[1:])) > _EPS
        and float(np.std(dvars_std_s[1:])) > _EPS
    ):
        r_fd_dv = float(np.corrcoef(fd_series[1:], dvars_std_s[1:])[0, 1])
        fd_dvars_corr = r_fd_dv if np.isfinite(r_fd_dv) else 0.0
    else:
        fd_dvars_corr = 0.0

    sfnr, pct_fluctuation, pct_drift = compute_fbirn_metrics(ts)
    venetian_blind_index = compute_venetian_blind_bold(
        steady_arr, brain, slice_axis=slice_axis
    )

    border = np.zeros_like(brain, dtype=bool)
    border[0, :, :] = border[-1, :, :] = True
    border[:, 0, :] = border[:, -1, :] = True
    border[:, :, 0] = border[:, :, -1] = True
    med_fg = float(np.median(mean_vol[brain])) if int(brain.sum()) > 0 else 0.0
    tissue_border = (mean_vol >= 0.5 * med_fg) & border if med_fg > _EPS else (brain & border)
    edge_clip_fraction = float(np.sum(tissue_border) / max(1, int(np.sum(brain))))

    global_sig = np.mean(ts, axis=0)
    gs_mean = float(np.mean(global_sig)) + _EPS
    global_signal_cv = float(np.std(global_sig) / gs_mean)
    if n_steady > 2:
        t_norm = np.linspace(0.0, 1.0, n_steady)
        slope = float(np.polyfit(t_norm, global_sig / gs_mean, 1)[0])
    else:
        slope = 0.0

    return {
        "snr": round(snr, 5),
        "efc": round(efc, 5),
        "fber": round(fber, 5),
        "fwhm_x": round(fwhm_x, 5),
        "fwhm_y": round(fwhm_y, 5),
        "fwhm_z": round(fwhm_z, 5),
        "fwhm_avg": round(fwhm_avg, 5),
        "fwhm_x_vox": round(fwhm_x_vox, 5),
        "fwhm_y_vox": round(fwhm_y_vox, 5),
        "fwhm_z_vox": round(fwhm_z_vox, 5),
        "fwhm_avg_vox": round(fwhm_avg_vox, 5),
        "gsr_x": round(gsr_x, 5),
        "gsr_y": round(gsr_y, 5),
        "tsnr": round(tsnr, 5),
        "tsnr_iqr": round(tsnr_iqr, 5),
        "sfnr": round(sfnr, 5),
        "pct_fluctuation": round(pct_fluctuation, 5),
        "pct_drift": round(pct_drift, 5),
        "gcor": round(gcor, 6),
        "dvars_nstd": round(dvars_nstd, 5),
        "dvars_std": round(dvars_std, 5),
        "dvars_vstd": round(dvars_vstd, 5),
        "fd_mean": round(fd_mean, 5),
        "fd_max": round(fd_max, 5),
        "fd_num": float(fd_num),
        "fd_perc": round(fd_perc, 4),
        "fd_dvars_corr": round(fd_dvars_corr, 5),
        "aqi": round(aqi, 6),
        "aor": round(aor, 6),
        "outlier_vol_frac": round(outlier_vol_frac, 5),
        "venetian_blind_index": round(venetian_blind_index, 6),
        "edge_clip_fraction": round(edge_clip_fraction, 5),
        "dummy_trs": float(dummy_trs),
        "global_signal_cv": round(global_signal_cv, 6),
        "temporal_drift_slope": round(slope, 6),
    }
