"""Tier-1/Tier-2 IQM definitions, physical directions, and robust standardization helpers."""

from __future__ import annotations

from typing import Literal

import numpy as np

_LOG_LN2: float = float(np.log(np.log(2.0)))

# Physics-informed Tier-1 self-normalized / dimensionless IQMs per modality
T1W_TIER1_SELF_NORMALIZED: tuple[str, ...] = (
    "cjv",
    "cnr",
    "cat_ncr",
    "cat_icr",
    "rpve_wm",
    "rpve_gm",
    "rpve_csf",
    "wm2max",
    "gibbs_ringing_index",
    "laplacian_var",
    "tenengrad",
    "high_freq_energy_ratio",
    "edge_clip_fraction",
    "intensity_clip_fraction",
    "kspace_spike_ratio",
    "gsr_x",
    "gsr_y",
)

T1W_TIER2_SCANNER_COUPLED: tuple[str, ...] = (
    "snr_total",
    "snr_wm",
    "snr_gm",
    "snr_csf",
    "snrd_total",
    "efc",
    "fber",
    "qi1",
    "qi2",
    "inu_med",
    "inu_range",
    "fwhm_avg",
    "fwhm_x",
    "fwhm_y",
    "fwhm_z",
    "cat_res",
    "anterior_inferior_zero_ratio",
    "summary_fg_mean",
    "summary_fg_stdv",
    "summary_fg_p95",
    "summary_bg_mean",
    "summary_bg_stdv",
    "summary_bg_p95",
    "summary_wm_mean",
    "summary_gm_mean",
    "summary_csf_mean",
)

BOLD_TIER1_SELF_NORMALIZED: tuple[str, ...] = (
    "fd_mean",
    "fd_max",
    "fd_perc",
    "dvars_std",
    "dvars_vstd",
    "gcor",
    "fd_dvars_corr",
    "gsr_x",
    "gsr_y",
    "temporal_drift_slope",
    "global_signal_cv",
    "aqi",
    "aor",
    "edge_clip_fraction",
)

DWI_TIER1_SELF_NORMALIZED: tuple[str, ...] = (
    "raw_neighbor_corr",
    "raw_coherence_index",
    "raw_num_bad_slices",
    "interleaved_slice_ratio",
    "gradient_table_ratio",
    "fixel_coherence",
    "fa_degenerate_ppm",
    "b0_drift_pct",
    "mppca_rank_ratio",
    "spikes_ppm",
    "gsr_x_b0",
    "gsr_y_b0",
    "mean_fd",
    "max_fd",
    # Legacy aliases preserved for backward compatibility
    "signal_dropout_fraction",
    "b0_drift_slope",
    "ndc_shell_consistency",
    "edge_clip_fraction",
)

# Directional sign for raw IQMs (+1 = higher means WORSE quality / more artifact, -1 = higher means BETTER)
ARTIFACT_DIRECTION: dict[str, int] = {
    # Structural T1w/T2w/FLAIR
    "cjv": +1,
    "cnr": -1,
    "cat_ncr": +1,
    "cat_icr": +1,
    "rpve_wm": +1,
    "rpve_gm": +1,
    "rpve_csf": +1,
    "wm2max": -1,
    "gibbs_ringing_index": +1,
    "laplacian_var": -1,
    "tenengrad": -1,
    "high_freq_energy_ratio": +1,
    "edge_clip_fraction": +1,
    "intensity_clip_fraction": +1,
    "kspace_spike_ratio": +1,
    "gsr_x": +1,
    "gsr_y": +1,
    "snr_total": -1,
    "snr_wm": -1,
    "snr_gm": -1,
    "snr_csf": -1,
    "snrd_total": -1,
    "efc": +1,
    "fber": -1,
    "qi1": +1,
    "qi2": +1,
    "inu_range": +1,
    "fwhm_avg": +1,
    # Functional BOLD
    "fd_mean": +1,
    "fd_max": +1,
    "fd_perc": +1,
    "dvars_std": +1,
    "dvars_nstd": +1,
    "dvars_vstd": +1,
    "tsnr": -1,
    "sfnr": -1,
    "gcor": +1,
    "fd_dvars_corr": +1,
    "temporal_drift_slope": +1,
    "global_signal_cv": +1,
    "aqi": +1,
    "aor": +1,
    # Diffusion DWI
    "gradient_table_ratio": +1,
    "raw_neighbor_corr": -1,
    "raw_coherence_index": -1,
    "raw_num_bad_slices": +1,
    "interleaved_slice_ratio": +1,
    "signal_dropout_fraction": +1,
    "fixel_coherence": -1,
    "fa_degenerate_ppm": +1,
    "b0_drift_pct": +1,
    "b0_drift_slope": +1,
    "mppca_rank_ratio": +1,
    "spikes_ppm": +1,
    "gsr_x_b0": +1,
    "gsr_y_b0": +1,
    "mean_fd": +1,
    "max_fd": +1,
    "raw_b0_snr": -1,
    "snr_shell_high": -1,
}

# Backward-compatible alias
T1W_ARTIFACT_DIRECTION = ARTIFACT_DIRECTION


def strip_iqm_prefix(col: str) -> str:
    """Remove standard `iqm_` or `ghibli_` prefix from a feature column name."""
    if col.startswith("iqm_"):
        return col[4:]
    if col.startswith("ghibli_"):
        return col[7:]
    return col


def select_tier1_columns(
    columns: list[str],
    modality: Literal["T1w", "T2w", "FLAIR", "bold", "dwi"] = "T1w",
) -> list[str]:
    """Filter a list of dataframe columns to Tier-1 self-normalized IQMs for a modality."""
    if modality == "bold":
        tier1_set = set(BOLD_TIER1_SELF_NORMALIZED)
    elif modality == "dwi":
        tier1_set = set(DWI_TIER1_SELF_NORMALIZED)
    else:
        tier1_set = set(T1W_TIER1_SELF_NORMALIZED)
    return [c for c in columns if strip_iqm_prefix(c) in tier1_set]


def _robust_standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit median and MAD-based robust scale (falling back to SD if MAD == 0)."""
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0) * 1.4826
    sd = np.nanstd(X, axis=0)
    scale = np.where(mad > 1e-8, mad, np.where(sd > 1e-8, sd, 1.0))
    return med, scale


def _robust_standardize_transform(
    X: np.ndarray,
    med: np.ndarray,
    scale: np.ndarray,
    clip_z: float = 6.0,
) -> np.ndarray:
    """Apply robust standardization with median imputation and outlier winsorization."""
    Xc = np.array(X, dtype=np.float64, copy=True)
    bad = ~np.isfinite(Xc)
    if bad.any():
        row_idx, col_idx = np.where(bad)
        Xc[row_idx, col_idx] = med[col_idx]
    Z = (Xc - med) / scale
    return np.asarray(np.clip(Z, -clip_z, clip_z), dtype=np.float64)


def compute_between_site_covariance(Z: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Compute sample-weighted between-site covariance matrix across clean multi-site scans."""
    p = Z.shape[1]
    sigma_b = np.zeros((p, p), dtype=np.float64)
    if len(Z) < 2:
        return sigma_b
    grand_mean = np.mean(Z, axis=0)
    total_n = float(len(Z))
    for s in np.unique(sites):
        m = sites == s
        n_s = int(m.sum())
        if n_s < 2:
            continue
        diff = np.mean(Z[m], axis=0) - grand_mean
        sigma_b += (n_s / total_n) * np.outer(diff, diff)
    return sigma_b


def compute_covariate_covariance(Z: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """Compute covariance of the component of Z linearly explained by biological covariates."""
    p = Z.shape[1]
    if covars.ndim == 1:
        covars = covars[:, None]
    mask = np.all(np.isfinite(covars), axis=1)
    if mask.sum() < max(10, covars.shape[1] + 2):
        return np.zeros((p, p), dtype=np.float64)
    C = covars[mask].astype(np.float64)
    C = (C - C.mean(axis=0)) / (C.std(axis=0) + 1e-8)
    Zm = Z[mask] - Z[mask].mean(axis=0)
    coef, _, _, _ = np.linalg.lstsq(C, Zm, rcond=None)
    Z_bio = C @ coef
    return np.asarray((Z_bio.T @ Z_bio) / float(len(Zm)), dtype=np.float64)


