"""Strictly blind intracranial soft-PVE tissue volumetrics for structural MRI.

Used both to initialize pre-warp tissue compartments in `BIOLOGICAL_PRE` and as a
fast, self-contained downstream morphometry proxy (BPF, GM/WM/CSF volumes, ventricular
expansion, and regional MTL/frontal GM) for longitudinal atrophy & covariate benchmarks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage
from sklearn.mixture import GaussianMixture

from ghibli.config import Modality
from ghibli.io.bids import BIDSScan, discover_bids_scans, load_bids_scan
from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.structural import _estimate_n4_bias_field, _resolve_icv_mask

_EPS = 1e-6


def segment_icv_soft_pve(
    v_corr: np.ndarray,
    icv_mask: np.ndarray,
    modality: str = "T1w",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute smooth 3-class soft PVE maps `(p_csf, p_gm, p_wm)` inside `icv_mask`.

    Uses a 3-class Gaussian Mixture Model with mild spatial-MRF posterior regularization,
    guaranteeing `p_csf + p_gm + p_wm == 1.0` inside `icv_mask` and `0.0` outside.
    """
    shape = (int(v_corr.shape[0]), int(v_corr.shape[1]), int(v_corr.shape[2]))
    p_csf = np.zeros(shape, dtype=np.float32)
    p_gm = np.zeros(shape, dtype=np.float32)
    p_wm = np.zeros(shape, dtype=np.float32)

    icv_vals = np.asarray(v_corr[icv_mask], dtype=np.float64)
    if icv_vals.size < 64 or float(np.std(icv_vals)) <= _EPS:
        p_gm[icv_mask] = 1.0
        return (p_csf, p_gm, p_wm)

    p05, p995 = np.percentile(icv_vals, [0.5, 99.5])
    fit_pool = icv_vals[(icv_vals >= p05) & (icv_vals <= p995)]
    if fit_pool.size < 64 or float(np.std(fit_pool)) <= _EPS:
        fit_pool = icv_vals

    rng = np.random.default_rng(42)
    if fit_pool.size > 30_000:
        fit_samp = fit_pool[rng.choice(fit_pool.size, size=30_000, replace=False)]
    else:
        fit_samp = fit_pool

    coords = np.argwhere(icv_mask)
    c0 = coords.min(axis=0)
    c1 = coords.max(axis=0) + 1
    sl = (
        slice(int(c0[0]), int(c1[0])),
        slice(int(c0[1]), int(c1[1])),
        slice(int(c0[2]), int(c1[2])),
    )
    icv_crop = icv_mask[sl]
    mrf_sigma = 0.75 if min(icv_crop.shape) >= 24 else 0.40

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

        p_maps = np.zeros((3, *icv_crop.shape), dtype=np.float32)
        for k in range(3):
            p_maps[k][icv_crop] = probs_raw[:, k].astype(np.float32)
            p_maps[k] = ndimage.gaussian_filter(p_maps[k], sigma=mrf_sigma)
            p_maps[k][~icv_crop] = 0.0

        tot = np.maximum(p_maps[0] + p_maps[1] + p_maps[2], _EPS)
        p_low = np.where(icv_crop, p_maps[0] / tot, 0.0).astype(np.float32)
        p_mid = np.where(icv_crop, p_maps[1] / tot, 0.0).astype(np.float32)
        p_high = np.where(icv_crop, p_maps[2] / tot, 0.0).astype(np.float32)

        if modality == "T2w":
            p_csf[sl], p_gm[sl], p_wm[sl] = p_high, p_mid, p_low
        elif modality == "FLAIR":
            p_csf[sl], p_gm[sl], p_wm[sl] = p_low, p_high, p_mid
        else:
            p_csf[sl], p_gm[sl], p_wm[sl] = p_low, p_mid, p_high
        return (p_csf, p_gm, p_wm)
    except Exception:
        pass

    # Deterministic soft-quantile fallback on degenerate synthetic volumes
    q33, q67 = np.percentile(icv_vals, [33.3, 66.7])
    c_low = (icv_vals < q33).astype(np.float32)
    c_mid = ((icv_vals >= q33) & (icv_vals < q67)).astype(np.float32)
    c_high = (icv_vals >= q67).astype(np.float32)
    if modality == "T2w":
        p_csf[icv_mask], p_gm[icv_mask], p_wm[icv_mask] = c_high, c_mid, c_low
    elif modality == "FLAIR":
        p_csf[icv_mask], p_gm[icv_mask], p_wm[icv_mask] = c_low, c_high, c_mid
    else:
        p_csf[icv_mask], p_gm[icv_mask], p_wm[icv_mask] = c_low, c_mid, c_high
    return (p_csf, p_gm, p_wm)


def build_anatomical_region_weights(
    icv_mask: np.ndarray,
    zooms: tuple[float, float, float],
) -> dict[str, np.ndarray]:
    """Construct smooth RAS+ anatomical spatial priors inside `icv_mask` without external atlases.

    Returns float32 `[0, 1]` spatial weight maps for:
    - `ventricle`: central ventricular core (lateral + third ventricles)
    - `mtl`: bilateral medial-temporal / hippocampal region
    - `frontal`: anterior prefrontal cortex region
    """
    shape = (int(icv_mask.shape[0]), int(icv_mask.shape[1]), int(icv_mask.shape[2]))
    zeros = np.zeros(shape, dtype=np.float32)
    if int(icv_mask.sum()) < 64:
        return {"ventricle": zeros, "mtl": zeros.copy(), "frontal": zeros.copy()}

    coords = np.argwhere(icv_mask)
    c0 = coords.min(axis=0).astype(np.float32)
    c1 = coords.max(axis=0).astype(np.float32)
    span = np.maximum(c1 - c0, 1.0)

    # Normalized RAS+ coordinates inside ICV bounding box: u_x (L->R), u_y (P->A), u_z (I->S)
    ux = (np.arange(shape[0], dtype=np.float32) - c0[0]) / span[0]
    uy = (np.arange(shape[1], dtype=np.float32) - c0[1]) / span[1]
    uz = (np.arange(shape[2], dtype=np.float32) - c0[2]) / span[2]
    gx, gy, gz = np.meshgrid(ux, uy, uz, indexing="ij")

    zoom_arr = np.maximum(np.array(zooms, dtype=np.float32), 0.25)

    # 1. Central ventricular core: deep interior of ICV (away from pial surface) in central box
    edt = np.asarray(ndimage.distance_transform_edt(icv_mask, sampling=tuple(zoom_arr)), dtype=np.float32)
    max_edt = max(float(edt.max()), 1.0)
    deep_core = edt >= (0.28 * max_edt)
    central_box = (
        (gx >= 0.26) & (gx <= 0.74) & (gy >= 0.24) & (gy <= 0.76) & (gz >= 0.28) & (gz <= 0.76)
    )
    vent_raw = (icv_mask & deep_core & central_box).astype(np.float32)
    sigma_vent = tuple(float(max(0.8, 2.5 / z)) for z in zoom_arr)
    vent_w = ndimage.gaussian_filter(vent_raw, sigma=sigma_vent)
    vent_w = np.where(icv_mask, vent_w, 0.0).astype(np.float32)
    if float(vent_w.max()) > _EPS:
        vent_w = np.clip(vent_w / float(vent_w.max()), 0.0, 1.0)

    # 2. Bilateral medial-temporal lobe (hippocampus + parahippocampal gyrus in RAS+)
    # Centers at ~32% and ~68% L-R, ~44% P-A, ~34% I-S of ICV span
    mtl_l = np.exp(
        -(
            ((gx - 0.32) / 0.12) ** 2
            + ((gy - 0.44) / 0.14) ** 2
            + ((gz - 0.34) / 0.13) ** 2
        )
    )
    mtl_r = np.exp(
        -(
            ((gx - 0.68) / 0.12) ** 2
            + ((gy - 0.44) / 0.14) ** 2
            + ((gz - 0.34) / 0.13) ** 2
        )
    )
    mtl_w = np.where(icv_mask, np.maximum(mtl_l, mtl_r), 0.0).astype(np.float32)

    # 3. Frontal / prefrontal lobe (anterior superior-middle ICV)
    frontal_sig = 1.0 / (1.0 + np.exp(-16.0 * (gy - 0.58)))
    frontal_z = 1.0 / (1.0 + np.exp(-12.0 * (gz - 0.32)))
    frontal_w = np.where(icv_mask, frontal_sig * frontal_z, 0.0).astype(np.float32)

    return {"ventricle": vent_w, "mtl": mtl_w, "frontal": frontal_w}


def extract_structural_volumetrics(
    vol: np.ndarray,
    zooms: tuple[float, float, float],
    *,
    affine: np.ndarray | None = None,
    modality: str = "T1w",
    icv_mask: np.ndarray | None = None,
    device: str = "auto",
) -> dict[str, float]:
    """Extract strictly blind intracranial soft-PVE tissue volumetrics from a 3D structural scan."""
    v = np.nan_to_num(np.asarray(vol, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    aff = (
        np.asarray(affine, dtype=np.float64)
        if affine is not None
        else np.diag([float(zooms[0]), float(zooms[1]), float(zooms[2]), 1.0])
    )
    vox_ml = float(zooms[0] * zooms[1] * zooms[2]) / 1000.0

    icv, _head, _bg = _resolve_icv_mask(v, aff, modality=modality, icv_mask=icv_mask, device=device)
    bias_arr, _inu_med, _inu_range = _estimate_n4_bias_field(v, icv)
    v_corr = (v.astype(np.float64) / np.maximum(bias_arr, 1e-3)).astype(np.float32)

    p_csf, p_gm, p_wm = segment_icv_soft_pve(v_corr, icv, modality=modality)
    regions = build_anatomical_region_weights(icv, zooms)

    icv_ml = max(float(icv.sum()) * vox_ml, _EPS)
    gm_ml = float(np.sum(p_gm[icv])) * vox_ml
    wm_ml = float(np.sum(p_wm[icv])) * vox_ml
    csf_ml = float(np.sum(p_csf[icv])) * vox_ml
    parenchyma_ml = gm_ml + wm_ml

    vent_csf_ml = float(np.sum(p_csf[icv] * regions["ventricle"][icv])) * vox_ml
    mtl_gm_ml = float(np.sum(p_gm[icv] * regions["mtl"][icv])) * vox_ml
    frontal_gm_ml = float(np.sum(p_gm[icv] * regions["frontal"][icv])) * vox_ml

    return {
        "icv_ml": round(icv_ml, 4),
        "gm_vol_ml": round(gm_ml, 4),
        "wm_vol_ml": round(wm_ml, 4),
        "csf_vol_ml": round(csf_ml, 4),
        "parenchyma_vol_ml": round(parenchyma_ml, 4),
        "gm_frac": round(gm_ml / icv_ml, 6),
        "wm_frac": round(wm_ml / icv_ml, 6),
        "csf_frac": round(csf_ml / icv_ml, 6),
        "bpf": round(parenchyma_ml / icv_ml, 6),
        "ventricle_csf_ml": round(vent_csf_ml, 4),
        "ventricle_frac": round(vent_csf_ml / icv_ml, 6),
        "mtl_gm_ml": round(mtl_gm_ml, 4),
        "mtl_gm_frac": round(mtl_gm_ml / icv_ml, 6),
        "frontal_gm_ml": round(frontal_gm_ml, 4),
        "frontal_gm_frac": round(frontal_gm_ml / icv_ml, 6),
        "gm_wm_ratio": round(gm_ml / max(wm_ml, _EPS), 5),
    }


def _extract_single_volumetrics(
    scan: BIDSScan,
    bids_root: Path,
    device: str = "auto",
) -> dict[str, Any]:
    loaded = load_bids_scan(scan)
    data, affine, zooms = canonicalize_to_ras(loaded.img)
    vol = data[..., 0] if data.ndim == 4 else data
    vols = extract_structural_volumetrics(
        vol,
        zooms=zooms,
        affine=affine,
        modality=scan.modality,
        device=device,
    )
    row: dict[str, Any] = {
        "scan_id": scan.base_id,
        "nifti_path": str(scan.nifti_path.relative_to(bids_root)),
        "subject": scan.subject,
        "session": scan.session or "",
        "modality": scan.modality,
    }
    for k, v in vols.items():
        row[f"vol_{k}"] = v
    return row


def extract_volumetrics_for_bids_dir(
    bids_dir: str | Path,
    out_tsv: str | Path,
    modalities: list[Modality] | None = None,
    workers: int = 1,
    device: str = "auto",
) -> pd.DataFrame:
    """Independently extract blind structural soft-PVE volumetrics for BIDS scans and save as TSV."""
    root = Path(bids_dir)
    target_mods: list[Modality] = (
        modalities if modalities is not None else ["T1w", "T2w", "FLAIR"]
    )
    scans = discover_bids_scans(root, modalities=target_mods)
    if not scans:
        raise ValueError(
            f"No matching structural BIDS scans found under {root} for {target_mods}"
        )

    if workers <= 1 or len(scans) <= 1:
        rows = [_extract_single_volumetrics(s, root, device=device) for s in scans]
    else:
        worker_device = "cpu" if device == "auto" else device
        rows = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_extract_single_volumetrics)(s, root, device=worker_device)
            for s in scans
        )

    df = pd.DataFrame(rows)
    out_path = Path(out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)
    return df
