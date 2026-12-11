"""Strictly blind 4D BOLD (`RSFC` / GLM) and DWI (`DTI` / `fwDTI`) effect recovery estimators.

Used to close the validation loop: compare known ground-truth biological effects injected
into synthesized or real 4D scans against blindly recovered estimates across clean,
artifact-degraded, and QC-gated / harmonized cohorts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from dipy.core.gradients import gradient_table
from dipy.reconst.dti import TensorModel
from dipy.reconst.fwdti import FreeWaterTensorModel

from ghibli.biology.bold_signal import (
    _extract_weighted_roi_timeseries,
    build_bold_roi_masks,
    build_task_hrf_regressor,
    format_edge_key,
)
from ghibli.biology.dwi_signal import (
    CANONICAL_DWI_ROIS,
    build_dwi_roi_masks,
    count_nonzero_b_shells,
)
from ghibli.config import BoldTaskDesign
from ghibli.io.orientation import compute_anatomical_priors
from ghibli.iqm.functional import _compute_epi_automask

_EPS = 1e-8


@dataclass
class BoldRecoveryResult:
    """Blindly recovered BOLD RSFC and optional task-GLM estimates."""

    roi_names: list[str]
    fc_matrix: np.ndarray  # (K, K) Pearson correlation
    fisher_z_matrix: np.ndarray  # (K, K) Fisher-z transformed correlation
    edges: dict[str, float] = field(default_factory=dict)
    task_betas: dict[str, float] = field(default_factory=dict)
    task_tstats: dict[str, float] = field(default_factory=dict)

    def get_edge(self, roi_a: str, roi_b: str) -> float:
        k1 = format_edge_key(roi_a, roi_b)
        if k1 in self.edges:
            return self.edges[k1]
        k2 = format_edge_key(roi_b, roi_a)
        if k2 in self.edges:
            return self.edges[k2]
        raise KeyError(f"Edge ({roi_a}, {roi_b}) not found in recovered BOLD edges.")


@dataclass
class DwiRecoveryResult:
    """Blindly recovered DWI DTI and (on multi-shell scans) fwDTI ROI metrics."""

    n_shells: int
    has_fwdti: bool
    roi_metrics: dict[str, dict[str, float]] = field(default_factory=dict)

    def to_flat_dict(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for rname, vals in self.roi_metrics.items():
            for k, v in vals.items():
                out[f"{rname}__{k}"] = float(v)
        return out


def _build_cosine_drift_basis(n_trs: int, tr_sec: float, high_pass_hz: float = 0.008) -> np.ndarray:
    """Construct low-frequency discrete cosine transform (DCT) drift regressors."""
    duration = float(n_trs) * float(tr_sec)
    n_cos = max(0, int(np.floor(2.0 * duration * float(high_pass_hz))))
    n_cos = min(n_cos, max(0, n_trs // 6))
    if n_cos == 0:
        return np.empty((n_trs, 0), dtype=np.float64)
    n = np.arange(n_trs, dtype=np.float64)[:, None]
    k = np.arange(1, n_cos + 1, dtype=np.float64)[None, :]
    basis = np.cos(np.pi * (n + 0.5) * k / float(n_trs))
    return np.asarray(basis, dtype=np.float64)


def extract_bold_effects(
    data_4d: np.ndarray,
    affine: np.ndarray,
    tr_sec: float = 2.0,
    brain_mask: np.ndarray | None = None,
    parcellation_nifti: str | Path | None = None,
    task_design: BoldTaskDesign | None = None,
    block_period_sec: float = 30.0,
    task_seed: int = 42,
    high_pass_hz: float = 0.008,
) -> BoldRecoveryResult:
    """Blindly recover ROI RSFC matrix and (optional) OLS task-GLM beta (% signal change)."""
    if data_4d.ndim != 4 or data_4d.shape[3] < 4:
        raise ValueError(f"Expected 4D BOLD array with T >= 4, got {data_4d.shape}")

    if brain_mask is None:
        priors = compute_anatomical_priors(data_4d)
        mean_vol = np.asarray(np.mean(data_4d, axis=3, dtype=np.float32), dtype=np.float32)
        eff_mask = _compute_epi_automask(mean_vol, priors.brain_mask)
    else:
        eff_mask = np.asarray(brain_mask, dtype=bool)

    roi_names, roi_maps = build_bold_roi_masks(
        brain_mask=eff_mask,
        affine=affine,
        parcellation_nifti=parcellation_nifti,
    )
    ts, s0_means = _extract_weighted_roi_timeseries(data_4d, roi_maps, roi_names)
    k, n_t = ts.shape

    # Pearson RSFC matrix across demeaned ROI timeseries
    centered = ts - np.mean(ts, axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    safe_norms = np.where(norms > _EPS, norms, 1.0)
    unit = centered / safe_norms
    fc = np.clip(unit @ unit.T, -0.9999, 0.9999)
    np.fill_diagonal(fc, 1.0)
    fz = np.arctanh(np.clip(fc, -0.999, 0.999))

    edges: dict[str, float] = {}
    for i in range(k):
        for j in range(i + 1, k):
            edges[format_edge_key(roi_names[i], roi_names[j])] = float(fc[i, j])

    task_betas: dict[str, float] = {}
    task_tstats: dict[str, float] = {}
    if task_design is not None:
        reg = build_task_hrf_regressor(
            n_trs=n_t,
            tr_sec=tr_sec,
            design=task_design,
            block_period_sec=block_period_sec,
            seed=task_seed,
        )
        # Design matrix: [task_hrf, intercept, low_freq_cosines]
        cols: list[np.ndarray] = [reg[:, None], np.ones((n_t, 1), dtype=np.float64)]
        dct = _build_cosine_drift_basis(n_t, tr_sec, high_pass_hz=high_pass_hz)
        if dct.shape[1] > 0:
            cols.append(dct)
        x_mat = np.hstack(cols)
        p = int(x_mat.shape[1])
        dof = max(1, n_t - p)
        xtx_inv = np.linalg.pinv(x_mat.T @ x_mat)
        c_var = max(float(xtx_inv[0, 0]), _EPS)

        for i, rname in enumerate(roi_names):
            # Express signal as fractional change relative to ROI baseline S0
            y = (ts[i] - s0_means[i]) / max(s0_means[i], _EPS)
            coef = xtx_inv @ (x_mat.T @ y)
            resid = y - x_mat @ coef
            s2 = float(np.sum(resid**2)) / float(dof)
            se = float(np.sqrt(max(s2 * c_var, 1e-12)))
            task_betas[rname] = float(coef[0])
            task_tstats[rname] = float(coef[0] / se)

    return BoldRecoveryResult(
        roi_names=roi_names,
        fc_matrix=np.asarray(fc, dtype=np.float64),
        fisher_z_matrix=np.asarray(fz, dtype=np.float64),
        edges=edges,
        task_betas=task_betas,
        task_tstats=task_tstats,
    )


def extract_dwi_effects(
    data_4d: np.ndarray,
    affine: np.ndarray,
    bvals: np.ndarray,
    bvecs: np.ndarray,
    brain_mask: np.ndarray | None = None,
    rois: list[str] | None = None,
    roi_mask_nifti: str | Path | None = None,
    fit_fwdti: bool = True,
) -> DwiRecoveryResult:
    """Blindly recover per-ROI DTI (`FA`, `MD`, `AD`, `RD`) and multi-shell `fwDTI` (`f_FW`, `FA_t`, `MD_t`)."""
    if data_4d.ndim != 4:
        raise ValueError(f"Expected 4D DWI array, got {data_4d.shape}")

    n_vols = int(data_4d.shape[3])
    bvals_f = np.asarray(bvals, dtype=np.float64)
    bvecs_arr = np.asarray(bvecs, dtype=np.float64)
    if bvecs_arr.shape == (3, n_vols):
        bvecs_n3 = bvecs_arr.T
    elif bvecs_arr.shape == (n_vols, 3):
        bvecs_n3 = bvecs_arr
    else:
        raise ValueError(f"bvecs shape {bvecs_arr.shape} incompatible with {n_vols} volumes.")

    n_shells = count_nonzero_b_shells(bvals_f)
    if n_shells == 0:
        raise ValueError("No non-zero diffusion b-values found.")

    if brain_mask is None:
        eff_mask = compute_anatomical_priors(data_4d, bvals=bvals_f).brain_mask
    else:
        eff_mask = np.asarray(brain_mask, dtype=bool)

    roi_names, roi_maps = build_dwi_roi_masks(
        brain_mask=eff_mask,
        affine=affine,
        roi_mask_nifti=roi_mask_nifti,
    )
    selected_rois = [r for r in (rois or roi_names) if r in roi_maps]
    if not selected_rois:
        selected_rois = roi_names

    core_masks: dict[str, np.ndarray] = {}
    union_mask = np.zeros(eff_mask.shape, dtype=bool)
    for rname in selected_rois:
        core = roi_maps[rname] >= 0.5
        if not np.any(core):
            core = roi_maps[rname] > 0.05
        core_masks[rname] = core
        union_mask |= core

    norms = np.linalg.norm(bvecs_n3, axis=1, keepdims=True)
    bvecs_unit = np.where(norms > 1e-6, bvecs_n3 / np.maximum(norms, 1e-6), 0.0)
    bvecs_unit[bvals_f <= 50.0] = 0.0
    gtab = gradient_table(bvals_f, bvecs=bvecs_unit, b0_threshold=50.0)

    data_pos = np.maximum(data_4d.astype(np.float64, copy=False), 1e-3)
    dti_fit = TensorModel(gtab, fit_method="WLS").fit(data_pos, mask=union_mask)
    fa_vol = np.nan_to_num(dti_fit.fa, nan=0.0, posinf=0.0, neginf=0.0)
    md_vol = np.nan_to_num(dti_fit.md, nan=0.0, posinf=0.0, neginf=0.0)
    ad_vol = np.nan_to_num(dti_fit.ad, nan=0.0, posinf=0.0, neginf=0.0)
    rd_vol = np.nan_to_num(dti_fit.rd, nan=0.0, posinf=0.0, neginf=0.0)

    has_fwdti = bool(fit_fwdti and n_shells >= 2)
    fw_vol: np.ndarray | None = None
    fa_t_vol: np.ndarray | None = None
    md_t_vol: np.ndarray | None = None
    if has_fwdti:
        fw_fit = FreeWaterTensorModel(gtab).fit(data_pos, mask=union_mask)
        fw_vol = np.clip(np.nan_to_num(fw_fit.f, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        fa_t_vol = np.clip(np.nan_to_num(fw_fit.fa, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
        md_t_vol = np.nan_to_num(fw_fit.md, nan=0.0, posinf=0.0, neginf=0.0)

    wm_roi_names = {r[0] for r in CANONICAL_DWI_ROIS if r[7] == "wm"}
    roi_metrics: dict[str, dict[str, float]] = {}
    for rname in selected_rois:
        cm = core_masks[rname]
        if int(cm.sum()) == 0:
            continue
        # Exclude pure ventricular/sulcal CSF (MD >= 1.6e-3 mm^2/s) from WM tract averages
        if rname in wm_roi_names:
            cm_paren = cm & (md_vol > 1e-5) & (md_vol < 1.6e-3)
            if int(cm_paren.sum()) >= 4:
                cm = cm_paren
        entry: dict[str, Any] = {
            "n_voxels": float(int(cm.sum())),
            "fa": float(np.mean(fa_vol[cm])),
            "fa_median": float(np.median(fa_vol[cm])),
            "md": float(np.mean(md_vol[cm])),
            "md_median": float(np.median(md_vol[cm])),
            "ad": float(np.mean(ad_vol[cm])),
            "rd": float(np.mean(rd_vol[cm])),
        }
        if has_fwdti and fw_vol is not None and fa_t_vol is not None and md_t_vol is not None:
            entry["fw"] = float(np.mean(fw_vol[cm]))
            entry["fw_median"] = float(np.median(fw_vol[cm]))
            entry["fa_tissue"] = float(np.mean(fa_t_vol[cm]))
            entry["md_tissue"] = float(np.mean(md_t_vol[cm]))
        roi_metrics[rname] = entry

    return DwiRecoveryResult(
        n_shells=n_shells,
        has_fwdti=has_fwdti,
        roi_metrics=roi_metrics,
    )
