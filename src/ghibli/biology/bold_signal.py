"""Realistic 4D BOLD spatiotemporal synthesis & recoverable `BIOLOGICAL_PRE` signal injection.

Provides:
1. Canonical template-free 12-ROI RAS+ functional parcellation (Motor/Striatal, DMN,
   Visual/Salience) plus optional external NIfTI atlas support.
2. Scale-free `1/f^alpha` pink + smooth bandpass correlated neural timecourse generator
   with PSD nearest-correlation projection (`nearest_correlation_matrix`).
3. Canonical SPM double-gamma HRF + deterministic block/event task design builder.
4. Exact variance-preserving RSFC correlation-transport injection (`R_target^{1/2} R_0^{-1/2}`)
   and additive task-HRF injection for real or synthesized 4D BOLD scans (`BIOLOGICAL_PRE`),
   preserving baseline tSNR/DVARS so true biology never masquerades as a QC artifact.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import nibabel as nib
import nibabel.processing as nib_proc
import numpy as np
from scipy import ndimage, special

from ghibli.config import BoldSignalConfig, BoldTaskDesign
from ghibli.io.orientation import canonicalize_to_ras

_EPS = 1e-6

# Canonical 12-ROI functional systems in normalized RAS+ brain-bbox coordinates [-1, 1]^3:
# (name, (cx, cy, cz), (rx, ry, rz), network_name)
CANONICAL_BOLD_ROIS: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float], str], ...] = (
    # Motor / Striato-Cortical System (PD-relevant)
    ("L_M1", (-0.42, -0.10, 0.56), (0.18, 0.16, 0.16), "motor"),
    ("R_M1", (0.42, -0.10, 0.56), (0.18, 0.16, 0.16), "motor"),
    ("SMA", (0.00, 0.02, 0.66), (0.16, 0.16, 0.14), "motor"),
    ("L_Putamen", (-0.28, 0.04, 0.02), (0.13, 0.15, 0.14), "striatal"),
    ("R_Putamen", (0.28, 0.04, 0.02), (0.13, 0.15, 0.14), "striatal"),
    # Default Mode Network (Aging / AD-relevant)
    ("mPFC", (0.00, 0.62, 0.14), (0.18, 0.16, 0.16), "dmn"),
    ("PCC", (0.00, -0.44, 0.24), (0.17, 0.16, 0.15), "dmn"),
    ("L_IPL", (-0.54, -0.48, 0.34), (0.16, 0.16, 0.16), "dmn"),
    ("R_IPL", (0.54, -0.48, 0.34), (0.16, 0.16, 0.16), "dmn"),
    # Sensory / Control Anchors
    ("L_Visual", (-0.24, -0.74, -0.04), (0.17, 0.15, 0.15), "visual"),
    ("R_Visual", (0.24, -0.74, -0.04), (0.17, 0.15, 0.15), "visual"),
    ("dACC", (0.00, 0.28, 0.34), (0.16, 0.15, 0.14), "salience"),
)

CANONICAL_BOLD_ROI_NAMES: tuple[str, ...] = tuple(r[0] for r in CANONICAL_BOLD_ROIS)

# Named clinical / scientific edge presets
BOLD_EDGE_PRESETS: dict[str, tuple[tuple[str, str], ...]] = {
    "pd_striato_cortical": (
        ("L_Putamen", "L_M1"),
        ("R_Putamen", "R_M1"),
        ("L_Putamen", "SMA"),
        ("R_Putamen", "SMA"),
    ),
    "aging_dmn": (
        ("mPFC", "PCC"),
        ("mPFC", "L_IPL"),
        ("mPFC", "R_IPL"),
        ("PCC", "L_IPL"),
        ("PCC", "R_IPL"),
    ),
}

BOLD_TASK_ROI_PRESETS: dict[str, tuple[str, ...]] = {
    "motor_task": ("L_M1", "R_M1", "SMA"),
}


def default_bold_baseline_fc_matrix() -> np.ndarray:
    """Return a realistic 12x12 resting-state correlation matrix across canonical systems."""
    n = len(CANONICAL_BOLD_ROIS)
    nets = [r[3] for r in CANONICAL_BOLD_ROIS]
    mat = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            ni, nj = nets[i], nets[j]
            if ni == nj:
                r = 0.68 if ni in ("visual", "motor", "striatal") else 0.60
            elif {ni, nj} == {"motor", "striatal"}:
                r = 0.48
            elif {ni, nj} == {"dmn", "salience"}:
                r = -0.18
            elif {ni, nj} == {"dmn", "motor"}:
                r = -0.10
            elif {ni, nj} == {"motor", "salience"}:
                r = 0.22
            else:
                r = 0.10
            mat[i, j] = r
            mat[j, i] = r
    return nearest_correlation_matrix(mat, min_eig=0.05)


def nearest_correlation_matrix(mat: np.ndarray, min_eig: float = 1e-3) -> np.ndarray:
    """Project a symmetric matrix onto the positive-definite correlation cone."""
    sym = 0.5 * (np.asarray(mat, dtype=np.float64) + np.asarray(mat, dtype=np.float64).T)
    np.fill_diagonal(sym, 1.0)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, float(min_eig))
    psd = (eigvecs * eigvals) @ eigvecs.T
    d = np.sqrt(np.maximum(np.diag(psd), _EPS))
    corr = psd / np.outer(d, d)
    corr = 0.5 * (corr + corr.T)
    corr = np.clip(corr, -0.98, 0.98)
    np.fill_diagonal(corr, 1.0)
    # Final safety eigenvalue nudge if clipping disturbed PSD
    ev2, evec2 = np.linalg.eigh(corr)
    if float(np.min(ev2)) < min_eig * 0.5:
        ev2 = np.maximum(ev2, float(min_eig))
        corr = (evec2 * ev2) @ evec2.T
        d2 = np.sqrt(np.maximum(np.diag(corr), _EPS))
        corr = corr / np.outer(d2, d2)
        corr = 0.5 * (corr + corr.T)
        np.fill_diagonal(corr, 1.0)
    return np.asarray(corr, dtype=np.float64)


def parse_edge_key(edge_key: str) -> tuple[str, str]:
    """Parse an edge identifier like `'L_Putamen__L_M1'` or `'L_Putamen:L_M1'`."""
    for sep in ("__", ":", "<->", "->"):
        if sep in edge_key:
            left, right = edge_key.split(sep, 1)
            return left.strip(), right.strip()
    raise ValueError(
        f"Invalid BOLD edge key '{edge_key}'. Use '<ROI_A>__<ROI_B>' (e.g. 'L_Putamen__L_M1')."
    )


def format_edge_key(roi_a: str, roi_b: str) -> str:
    return f"{roi_a}__{roi_b}"


def build_bold_roi_masks(
    brain_mask: np.ndarray,
    affine: np.ndarray | None = None,
    gm_pve: np.ndarray | None = None,
    parcellation_nifti: str | Path | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """Build disjoint soft/binary 3D ROI weight maps `(X, Y, Z)` in native scan space.

    When `parcellation_nifti` is None, creates the 12 canonical RAS+ functional ROIs anchored
    to the brain mask bounding box (optionally weighted by GM PVE).
    """
    mask = np.asarray(brain_mask, dtype=bool)
    shape = (int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2]))

    if parcellation_nifti is not None:
        p_path = Path(parcellation_nifti)
        if not p_path.exists():
            raise FileNotFoundError(f"parcellation_nifti not found: {p_path}")
        img = nib.load(str(p_path))
        if not isinstance(img, nib.Nifti1Image):
            if not isinstance(img, nib.spatialimages.SpatialImage):
                raise ValueError(f"Unsupported NIfTI image type for {p_path}: {type(img).__name__}")
            img = nib.Nifti1Image(np.asarray(img.get_fdata(), dtype=np.float32), img.affine)
        p_data, p_aff, _ = canonicalize_to_ras(img)
        if p_data.ndim == 4:
            p_data = p_data[..., 0]
        eff_aff = affine if affine is not None else np.eye(4, dtype=np.float64)
        if p_data.shape != shape or not np.allclose(p_aff, eff_aff, atol=1e-2):
            res = nib_proc.resample_from_to(
                nib.Nifti1Image(p_data.astype(np.float32), p_aff),
                (shape, eff_aff),
                order=0,
            )
            p_data = np.asarray(res.get_fdata(dtype=np.float32), dtype=np.float32)
        labels = np.rint(p_data).astype(np.int32)
        uids = [int(u) for u in np.unique(labels) if u > 0]
        names: list[str] = []
        roi_maps: dict[str, np.ndarray] = {}
        for uid in uids:
            m = (labels == uid) & mask
            if int(m.sum()) < 4:
                continue
            w = m.astype(np.float32)
            if gm_pve is not None and float(np.sum(w * gm_pve)) > 2.0:
                w = (w * np.clip(gm_pve, 0.25, 1.0)).astype(np.float32)
            rname = f"ROI_{uid:03d}"
            names.append(rname)
            roi_maps[rname] = w
        if names:
            return names, roi_maps

    coords = np.argwhere(mask)
    if coords.size == 0:
        empty = np.zeros(shape, dtype=np.float32)
        return list(CANONICAL_BOLD_ROI_NAMES), {n: empty.copy() for n in CANONICAL_BOLD_ROI_NAMES}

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

    # Assign each voxel to at most one canonical ROI (nearest normalized ellipsoid distance <= 1.0)
    n_rois = len(CANONICAL_BOLD_ROIS)
    dist2 = np.full((n_rois, *shape), np.inf, dtype=np.float32)
    for idx, (_name, (cx, cy, cz), (rx, ry, rz), _net) in enumerate(CANONICAL_BOLD_ROIS):
        d2 = ((nx - cx) / rx) ** 2 + ((ny - cy) / ry) ** 2 + ((nz - cz) / rz) ** 2
        dist2[idx] = d2

    best_idx = np.argmin(dist2, axis=0)
    best_d2 = np.min(dist2, axis=0)

    names_out: list[str] = []
    maps_out: dict[str, np.ndarray] = {}
    for idx, (rname, _ctr, _rad, _net) in enumerate(CANONICAL_BOLD_ROIS):
        in_roi = mask & (best_idx == idx) & (best_d2 <= 1.0)
        if int(in_roi.sum()) < 4:
            # Fallback to tightest 12 brain voxels around centroid so tiny phantoms always work
            in_roi_d = np.where(mask, dist2[idx], np.inf)
            flat_order = np.argsort(in_roi_d.ravel())
            k_pick = min(12, int(mask.sum()))
            in_roi = np.zeros(shape, dtype=bool)
            in_roi.ravel()[flat_order[:k_pick]] = True

        # Crisp core with gentle cosine taper near ellipsoid boundary (strictly disjoint across ROIs)
        radial = np.sqrt(np.minimum(dist2[idx], 1.0))
        taper = np.where(in_roi, np.clip(1.0 - 0.35 * (radial**2), 0.35, 1.0), 0.0).astype(np.float32)
        if gm_pve is not None and float(np.sum(taper * gm_pve)) > 1.5:
            taper = (taper * (0.65 + 0.35 * np.clip(gm_pve, 0.0, 1.0))).astype(np.float32)
        names_out.append(rname)
        maps_out[rname] = taper

    return names_out, maps_out


def generate_correlated_pink_bold_timecourses(
    corr_matrix: np.ndarray,
    n_trs: int,
    tr_sec: float,
    rng: np.random.Generator,
    pink_alpha: float = 0.8,
    lo_hz: float = 0.01,
    hi_hz: float = 0.10,
    hrf_lag_jitter_sec: float = 0.35,
    exact_sample_corr: bool = True,
) -> np.ndarray:
    """Generate `(K, T)` zero-mean unit-SD `1/f^alpha` smooth-bandpass timecourses with target correlation.

    When `exact_sample_corr=True` and `n_trs > K + 4`, applies symmetric ZCA whitening to the
    bandpass basis before Cholesky mixing so finite-length sample correlations match `corr_matrix`
    cleanly without extra finite-sample drift on top of subject-level population variability.
    """
    corr = nearest_correlation_matrix(corr_matrix, min_eig=1e-3)
    k = int(corr.shape[0])
    white = rng.normal(0.0, 1.0, size=(k, n_trs)).astype(np.float64)
    freqs = np.fft.rfftfreq(n_trs, d=float(tr_sec))
    spec = np.fft.rfft(white, axis=1)

    # Smooth 1/f^(alpha/2) amplitude spectrum + soft super-Gaussian bandpass (no brick-wall ringing)
    f_safe = np.maximum(freqs, max(lo_hz * 0.5, 1e-4))
    pink_weight = np.power(f_safe / max(lo_hz, 1e-3), -0.5 * float(pink_alpha))
    lo_roll = 1.0 / (1.0 + np.power(max(lo_hz, 1e-4) / f_safe, 4.0))
    hi_roll = 1.0 / (1.0 + np.power(f_safe / max(hi_hz, lo_hz + 0.02), 4.0))
    envelope = pink_weight * lo_roll * hi_roll
    envelope[0] = 0.0
    if float(np.sum(envelope**2)) < 1e-10:
        envelope[min(1, len(envelope) - 1)] = 1.0

    spec *= envelope[None, :]
    base_ts = np.fft.irfft(spec, n=n_trs, axis=1)
    base_ts -= np.mean(base_ts, axis=1, keepdims=True)
    base_ts /= np.std(base_ts, axis=1, keepdims=True) + _EPS

    if exact_sample_corr and k > 1 and n_trs > k + 4:
        emp_cov = (base_ts @ base_ts.T) / float(n_trs)
        base_ts = _matrix_sym_sqrt(emp_cov, inv=True, min_eig=1e-4) @ base_ts

    # Mix with Cholesky factor of target correlation
    chol = np.linalg.cholesky(corr)
    mixed = chol @ base_ts

    # Optional subtle regional hemodynamic phase lag (small enough to preserve zero-lag FC)
    if hrf_lag_jitter_sec > 0.0 and n_trs >= 16:
        lags_sec = rng.uniform(-hrf_lag_jitter_sec, hrf_lag_jitter_sec, size=k)
        mixed_spec = np.fft.rfft(mixed, axis=1)
        phase_shift = np.exp(-2j * np.pi * lags_sec[:, None] * freqs[None, :])
        mixed = np.fft.irfft(mixed_spec * phase_shift, n=n_trs, axis=1)

    mixed -= np.mean(mixed, axis=1, keepdims=True)
    mixed /= np.std(mixed, axis=1, keepdims=True) + _EPS
    return np.asarray(mixed, dtype=np.float32)


def canonical_double_gamma_hrf(tr_sec: float, duration_sec: float = 32.0) -> np.ndarray:
    """Canonical SPM double-gamma HRF sampled at `tr_sec` (unit L1 positive area)."""
    n_pts = max(4, int(np.ceil(duration_sec / max(float(tr_sec), 0.1))) + 1)
    t = np.arange(n_pts, dtype=np.float64) * float(tr_sec)
    # SPM parameters: peak1=6s, peak2=16s, dispersion=1s, ratio=6
    a1, a2, c = 6.0, 16.0, 6.0
    g1 = np.where(t > 0, (t ** (a1 - 1.0)) * np.exp(-t) / special.gamma(a1), 0.0)
    g2 = np.where(t > 0, (t ** (a2 - 1.0)) * np.exp(-t) / special.gamma(a2), 0.0)
    hrf = g1 - g2 / c
    # Normalize so sustained step response plateaus near 1.0
    pos_sum = float(np.sum(np.maximum(hrf, 0.0)))
    if pos_sum > _EPS:
        hrf = hrf / pos_sum
    return np.asarray(hrf, dtype=np.float64)


def build_task_hrf_regressor(
    n_trs: int,
    tr_sec: float,
    design: BoldTaskDesign = "block",
    block_period_sec: float = 30.0,
    seed: int = 42,
) -> np.ndarray:
    """Construct a deterministic HRF-convolved task regressor `(T,)` normalized to peak 1.0."""
    t_sec = np.arange(n_trs, dtype=np.float64) * float(tr_sec)
    stimulus: np.ndarray = np.zeros(n_trs, dtype=np.float64)
    if design == "event":
        rng = np.random.default_rng(int(seed) + 7919)
        isi_trs = max(2, int(round(12.0 / max(float(tr_sec), 0.1))))
        idx = max(1, isi_trs // 2)
        while idx < n_trs - 2:
            stimulus[idx] = 1.0
            jitter = int(rng.integers(-max(1, isi_trs // 4), max(2, isi_trs // 3 + 1)))
            idx += max(2, isi_trs + jitter)
        if float(np.sum(stimulus)) < 1.0:
            stimulus[min(2, n_trs - 1)] = 1.0
    else:
        half_period = max(float(tr_sec) * 2.0, 0.5 * float(block_period_sec))
        phase = np.mod(t_sec, 2.0 * half_period)
        stimulus = np.asarray(phase >= half_period, dtype=np.float64)
        # Ensure at least one active TR even on very short test phantoms
        if float(np.sum(stimulus)) < 1.0:
            stimulus[n_trs // 2 :] = 1.0

    hrf = canonical_double_gamma_hrf(tr_sec)
    conv = np.convolve(stimulus, hrf, mode="full")[:n_trs]
    peak = float(np.max(np.abs(conv)))
    if peak > _EPS:
        conv = conv / peak
    return np.asarray(conv, dtype=np.float64)


def _matrix_sym_sqrt(mat: np.ndarray, inv: bool = False, min_eig: float = 1e-4) -> np.ndarray:
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals = np.maximum(eigvals, float(min_eig))
    p = -0.5 if inv else 0.5
    return np.asarray((eigvecs * np.power(eigvals, p)) @ eigvecs.T, dtype=np.float64)


def resolve_bold_signal_targets(
    cfg: BoldSignalConfig,
    roi_names: list[str],
) -> tuple[dict[tuple[str, str], float], dict[str, float]]:
    """Resolve preset + explicit edge deltas and task ROI betas into canonical dicts."""
    valid = set(roi_names)
    edge_deltas: dict[tuple[str, str], float] = {}

    if cfg.preset in BOLD_EDGE_PRESETS and abs(float(cfg.delta_r)) > 1e-6:
        for a, b in BOLD_EDGE_PRESETS[cfg.preset]:
            if a in valid and b in valid:
                edge_deltas[(a, b)] = float(cfg.delta_r)

    for key, val in cfg.target_edges.items():
        if abs(float(val)) <= 1e-6:
            continue
        a, b = parse_edge_key(key)
        if a in valid and b in valid and a != b:
            edge_deltas[(a, b)] = float(val)

    task_betas: dict[str, float] = {}
    if cfg.preset in BOLD_TASK_ROI_PRESETS and abs(float(cfg.beta_pct)) > 1e-6:
        for r in BOLD_TASK_ROI_PRESETS[cfg.preset]:
            if r in valid:
                task_betas[r] = float(cfg.beta_pct)

    for r in cfg.task_rois:
        if r in valid and abs(float(cfg.beta_pct)) > 1e-6:
            task_betas[r] = float(cfg.beta_pct)

    for r, bval in cfg.task_betas.items():
        if r in valid and abs(float(bval)) > 1e-6:
            task_betas[r] = float(bval)

    return edge_deltas, task_betas


@dataclass
class BoldSignalResult:
    """Realized outputs and ground-truth metadata for a `BIOLOGICAL_PRE` BOLD injection."""

    data: np.ndarray
    applied: bool
    mode: str
    preset: str
    tr_sec: float
    roi_names: list[str]
    baseline_edge_r: dict[str, float] = field(default_factory=dict)
    target_edge_r: dict[str, float] = field(default_factory=dict)
    realized_edge_r: dict[str, float] = field(default_factory=dict)
    realized_delta_r: dict[str, float] = field(default_factory=dict)
    target_task_betas: dict[str, float] = field(default_factory=dict)
    task_design: str = "block"
    block_period_sec: float = 30.0

    def to_metadata(self) -> dict[str, Any]:
        return {
            "applied": self.applied,
            "mode": self.mode,
            "preset": self.preset,
            "tr_sec": round(float(self.tr_sec), 4),
            "n_rois": len(self.roi_names),
            "baseline_edge_r": {k: round(float(v), 4) for k, v in self.baseline_edge_r.items()},
            "target_edge_r": {k: round(float(v), 4) for k, v in self.target_edge_r.items()},
            "realized_edge_r": {k: round(float(v), 4) for k, v in self.realized_edge_r.items()},
            "realized_delta_r": {k: round(float(v), 4) for k, v in self.realized_delta_r.items()},
            "target_task_betas": {k: round(float(v), 5) for k, v in self.target_task_betas.items()},
            "task_design": self.task_design,
            "block_period_sec": round(float(self.block_period_sec), 2),
        }


def _extract_weighted_roi_timeseries(
    data_4d: np.ndarray,
    roi_maps: dict[str, np.ndarray],
    roi_names: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    """Return `(K, T)` weighted ROI mean timeseries and `(K,)` ROI mean baseline S0."""
    n_t = int(data_4d.shape[3])
    ts = np.zeros((len(roi_names), n_t), dtype=np.float64)
    s0_means = np.ones(len(roi_names), dtype=np.float64)
    mean_vol = np.asarray(np.mean(data_4d, axis=3, dtype=np.float64), dtype=np.float64)
    for idx, name in enumerate(roi_names):
        w = roi_maps[name]
        w_sum = float(np.sum(w))
        if w_sum <= _EPS:
            continue
        sel = w > 0.0
        wv = w[sel].astype(np.float64)
        vox_ts = data_4d[sel].astype(np.float64)  # (V, T)
        ts[idx] = (wv @ vox_ts) / w_sum
        s0_means[idx] = max(float((wv @ mean_vol[sel]) / w_sum), _EPS)
    return ts, s0_means


def apply_bold_signal(
    data_4d: np.ndarray,
    affine: np.ndarray,
    brain_mask: np.ndarray,
    cfg: BoldSignalConfig,
    tr_sec: float = 2.0,
    seed: int = 42,
) -> BoldSignalResult:
    """Inject recoverable RSFC and/or task-HRF ground-truth effects into a 4D BOLD scan."""
    eff_tr = float(cfg.tr_sec) if cfg.tr_sec is not None else float(tr_sec)
    eff_seed = int(cfg.seed) if cfg.seed is not None else int(seed)

    if data_4d.ndim != 4 or data_4d.shape[3] < 6:
        return BoldSignalResult(
            data=data_4d.astype(np.float32, copy=True),
            applied=False,
            mode=cfg.mode,
            preset=cfg.preset,
            tr_sec=eff_tr,
            roi_names=[],
        )

    roi_names, roi_maps = build_bold_roi_masks(
        brain_mask=brain_mask,
        affine=affine,
        parcellation_nifti=cfg.parcellation_nifti,
    )
    edge_deltas, task_betas = resolve_bold_signal_targets(cfg, roi_names)
    has_full_mat = cfg.target_fc_matrix is not None

    do_rsfc = cfg.mode in ("rsfc", "both") and (bool(edge_deltas) or has_full_mat)
    do_task = cfg.mode in ("task_hrf", "both") and bool(task_betas)
    if not do_rsfc and not do_task:
        return BoldSignalResult(
            data=data_4d.astype(np.float32, copy=True),
            applied=False,
            mode=cfg.mode,
            preset=cfg.preset,
            tr_sec=eff_tr,
            roi_names=roi_names,
        )

    out = data_4d.astype(np.float32, copy=True)
    n_t = int(out.shape[3])
    s0_vol = np.maximum(np.mean(out, axis=3, dtype=np.float64), 0.0)
    roi_idx_map = {name: i for i, name in enumerate(roi_names)}

    baseline_edge_r: dict[str, float] = {}
    target_edge_r: dict[str, float] = {}
    realized_edge_r: dict[str, float] = {}
    realized_delta_r: dict[str, float] = {}

    # 1. Exact variance-preserving RSFC correlation transport on active ROIs
    if do_rsfc:
        ts_all, s0_means = _extract_weighted_roi_timeseries(out, roi_maps, roi_names)
        if has_full_mat:
            assert cfg.target_fc_matrix is not None
            mat_full = np.asarray(cfg.target_fc_matrix, dtype=np.float64)
            if mat_full.shape != (len(roi_names), len(roi_names)):
                raise ValueError(
                    f"target_fc_matrix shape {mat_full.shape} does not match {len(roi_names)} ROIs."
                )
            active_indices = list(range(len(roi_names)))
        else:
            active_set: set[int] = set()
            for a, b in edge_deltas:
                active_set.add(roi_idx_map[a])
                active_set.add(roi_idx_map[b])
            active_indices = sorted(active_set)

        k_act = len(active_indices)
        ts_act = ts_all[active_indices]  # (K_act, T)
        means = np.asarray(np.mean(ts_act, axis=1, keepdims=True), dtype=np.float64)
        centered = ts_act - means
        stds = np.asarray(np.std(centered, axis=1, keepdims=True), dtype=np.float64)
        # Ensure non-zero variance if any ROI is near-constant
        rng = np.random.default_rng(eff_seed + 131)
        zero_sd = stds[:, 0] < 1e-5
        if np.any(zero_sd):
            fallback_noise = generate_correlated_pink_bold_timecourses(
                np.eye(int(np.sum(zero_sd))), n_trs=n_t, tr_sec=eff_tr, rng=rng, pink_alpha=cfg.pink_alpha
            )
            scale_fb = 0.015 * s0_means[np.array(active_indices)[zero_sd]][:, None]
            centered[zero_sd] = fallback_noise * scale_fb
            stds = np.asarray(np.std(centered, axis=1, keepdims=True), dtype=np.float64)
        stds = np.maximum(stds, _EPS)
        z_act = centered / stds  # (K_act, T), zero mean, unit std

        r0 = (z_act @ z_act.T) / float(n_t)
        r0 = nearest_correlation_matrix(r0, min_eig=1e-3)

        if has_full_mat:
            assert cfg.target_fc_matrix is not None
            r_target = nearest_correlation_matrix(np.asarray(cfg.target_fc_matrix, dtype=np.float64), min_eig=1e-3)
        else:
            r_target = r0.copy()
            local_pos = {g_idx: pos for pos, g_idx in enumerate(active_indices)}
            for (a, b), dr in edge_deltas.items():
                ia, ib = local_pos[roi_idx_map[a]], local_pos[roi_idx_map[b]]
                ek = format_edge_key(a, b)
                baseline_edge_r[ek] = float(r0[ia, ib])
                tgt = float(np.clip(r0[ia, ib] + dr, -0.92, 0.92))
                r_target[ia, ib] = tgt
                r_target[ib, ia] = tgt
            r_target = nearest_correlation_matrix(r_target, min_eig=1e-3)

        # Record post-projection targets
        local_pos = {g_idx: pos for pos, g_idx in enumerate(active_indices)}
        for (a, b) in edge_deltas:
            ia, ib = local_pos[roi_idx_map[a]], local_pos[roi_idx_map[b]]
            ek = format_edge_key(a, b)
            target_edge_r[ek] = float(r_target[ia, ib])

        # Exact correlation-transport operator: Z' = R_target^{1/2} R_0^{-1/2} Z
        if n_t > k_act + 1:
            transport = _matrix_sym_sqrt(r_target, inv=False, min_eig=1e-3) @ _matrix_sym_sqrt(
                r0, inv=True, min_eig=1e-3
            )
            z_new = transport @ z_act
        else:
            # Tiny-T fallback: blend Cholesky-sampled pink noise
            z_new = generate_correlated_pink_bold_timecourses(
                r_target, n_trs=n_t, tr_sec=eff_tr, rng=rng, pink_alpha=cfg.pink_alpha
            ).astype(np.float64)

        delta_ts = (z_new - z_act) * stds  # (K_act, T)

        # Project ROI timecourse deltas back onto voxels with exact weighted-mean calibration
        for pos, g_idx in enumerate(active_indices):
            rname = roi_names[g_idx]
            w = roi_maps[rname]
            sel = w > 0.0
            if not np.any(sel):
                continue
            wv = w[sel].astype(np.float64)
            s0_rel = s0_vol[sel] / max(s0_means[g_idx], _EPS)
            # Calibration factor so weighted ROI mean receives exact delta_ts[pos]
            alpha = float(np.sum((wv**2) * s0_rel) / max(float(np.sum(wv)), _EPS))
            if alpha <= _EPS:
                continue
            vox_delta = ((wv * s0_rel) / alpha)[:, None] * delta_ts[pos][None, :]
            out[sel] = np.maximum(out[sel] + vox_delta.astype(np.float32), 0.0)

        # Measure realized post-injection ROI edge correlations
        ts_after, _ = _extract_weighted_roi_timeseries(out, roi_maps, roi_names)
        for (a, b) in edge_deltas:
            ia, ib = roi_idx_map[a], roi_idx_map[b]
            xa = ts_after[ia] - float(np.mean(ts_after[ia]))
            xb = ts_after[ib] - float(np.mean(ts_after[ib]))
            r_now = float(np.dot(xa, xb) / (float(np.linalg.norm(xa) * np.linalg.norm(xb)) + _EPS))
            ek = format_edge_key(a, b)
            realized_edge_r[ek] = r_now
            realized_delta_r[ek] = r_now - baseline_edge_r.get(ek, 0.0)

    # 2. Additive double-gamma HRF task activation (exact % signal change)
    if do_task:
        reg = build_task_hrf_regressor(
            n_trs=n_t,
            tr_sec=eff_tr,
            design=cfg.task_design,
            block_period_sec=cfg.block_period_sec,
            seed=eff_seed,
        )
        # Re-read baseline S0 after RSFC (RSFC is zero-mean so S0 is unchanged)
        s0_cur = np.maximum(np.mean(out, axis=3, dtype=np.float64), 0.0)
        for rname, beta in task_betas.items():
            w = roi_maps[rname]
            sel = w > 0.0
            if not np.any(sel):
                continue
            wv = w[sel].astype(np.float64)
            # Normalize spatial weighting so the ROI weighted mean exhibits exact `beta * reg`
            w_eff = float(np.sum(wv**2) / max(float(np.sum(wv)), _EPS))
            spatial_gain = (wv / max(w_eff, _EPS)) * s0_cur[sel]
            add_sig = (spatial_gain[:, None] * float(beta) * reg[None, :]).astype(np.float32)
            out[sel] = np.maximum(out[sel] + add_sig, 0.0)

    return BoldSignalResult(
        data=out,
        applied=True,
        mode=cfg.mode,
        preset=cfg.preset,
        tr_sec=eff_tr,
        roi_names=roi_names,
        baseline_edge_r=baseline_edge_r,
        target_edge_r=target_edge_r,
        realized_edge_r=realized_edge_r,
        realized_delta_r=realized_delta_r,
        target_task_betas=task_betas,
        task_design=cfg.task_design,
        block_period_sec=float(cfg.block_period_sec),
    )


def build_ventral_susceptibility_field(
    brain_mask: np.ndarray,
    strength: float = 0.08,
) -> np.ndarray:
    """Gentle anatomically placed T2* orbitofrontal/ventral-temporal dropout field in [1-s, 1]."""
    shape = brain_mask.shape
    if strength <= 0.0 or not np.any(brain_mask):
        return np.ones(shape, dtype=np.float32)
    coords = np.argwhere(brain_mask)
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

    # Orbitofrontal sinus + bilateral inferior temporal ear-canal zones
    ofc = np.exp(-((nx / 0.35) ** 2 + ((ny - 0.58) / 0.28) ** 2 + ((nz + 0.48) / 0.28) ** 2))
    lt = np.exp(-(((nx + 0.58) / 0.26) ** 2 + ((ny + 0.08) / 0.32) ** 2 + ((nz + 0.55) / 0.28) ** 2))
    rt = np.exp(-(((nx - 0.58) / 0.26) ** 2 + ((ny + 0.08) / 0.32) ** 2 + ((nz + 0.55) / 0.28) ** 2))
    drop = np.clip(ofc + 0.8 * (lt + rt), 0.0, 1.0)
    field = np.clip(1.0 - float(strength) * drop, 0.35, 1.0).astype(np.float32)
    return np.asarray(ndimage.gaussian_filter(field, sigma=0.8), dtype=np.float32)
