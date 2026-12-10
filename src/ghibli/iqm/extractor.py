"""Unified strictly-blind modality-aware NiPreps IQM extractor and BIDS batch runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from nibabel.processing import resample_from_to

from ghibli.config import Modality
from ghibli.io.bids import BIDSScan, discover_bids_scans, load_bids_scan
from ghibli.io.orientation import (
    canonicalize_to_ras_with_transform,
    reorient_bvecs_to_ras,
    resolve_encoding_axes,
)
from ghibli.iqm.diffusion import extract_diffusion_iqms
from ghibli.iqm.functional import extract_functional_iqms
from ghibli.iqm.structural import extract_structural_iqms


def iqm_schema_name(modality: Modality) -> str:
    if modality in ("T1w", "T2w", "FLAIR"):
        return "nipreps_mriqc_structural_v2"
    if modality == "bold":
        return "nipreps_mriqc_fmriprep_bold_v1"
    return "nipreps_qsiprep_mriqc_dwi_v1"


def extract_iqms(
    data: np.ndarray,
    modality: Modality,
    zooms: tuple[float, float, float],
    bvals: np.ndarray | None = None,
    bvecs: np.ndarray | None = None,
    slice_axis: int = 2,
    affine: np.ndarray | None = None,
    exclude_mask: np.ndarray | None = None,
    device: str = "auto",
) -> dict[str, float]:
    """Dispatch to the strictly-blind modality-appropriate NiPreps-aligned IQM extractor."""
    if modality in ("T1w", "T2w", "FLAIR"):
        vol = data[..., 0] if data.ndim == 4 else data
        return extract_structural_iqms(
            vol,
            zooms=zooms,
            affine=affine,
            modality=modality,
            exclude_mask=exclude_mask,
            device=device,
        )
    if modality == "bold":
        return extract_functional_iqms(data, zooms=zooms, slice_axis=slice_axis)
    if modality == "dwi":
        return extract_diffusion_iqms(
            data,
            zooms=zooms,
            bvals=bvals,
            bvecs=bvecs,
            slice_axis=slice_axis,
        )
    raise ValueError(f"Unsupported modality for IQM extraction: {modality}")


def _resolve_exclude_mask_path(scan: BIDSScan, exclude_mask_dir: Path | None) -> Path | None:
    """Locate an optional lesion/exclusion NIfTI mask matching `scan`."""
    # Check sibling BIDS mask conventions first (only when exclude_mask_dir is explicitly provided)
    if exclude_mask_dir is None:
        return None
    sub_dir = exclude_mask_dir / f"sub-{scan.subject}"
    if scan.session:
        sub_dir = sub_dir / f"ses-{scan.session}"
    anat_dir = sub_dir / "anat"
    candidates: list[Path] = []
    stem = scan.base_id
    stem_no_mod = stem.rsplit("_", 1)[0] if "_" in stem else stem
    for base_dir in (anat_dir, sub_dir, exclude_mask_dir):
        if not base_dir.exists():
            continue
        for suffix in (
            f"{stem_no_mod}_label-lesion_mask.nii.gz",
            f"{stem_no_mod}_desc-lesion_mask.nii.gz",
            f"{stem_no_mod}_roi-lesion_mask.nii.gz",
            f"{stem}_mask.nii.gz",
            f"{stem}.nii.gz",
            f"{stem_no_mod}_label-lesion_mask.nii",
            f"{stem_no_mod}_desc-lesion_mask.nii",
        ):
            candidates.append(base_dir / suffix)
    for cand in candidates:
        if cand.exists():
            return cand
    return None


def _extract_single_bids_scan(
    scan: BIDSScan,
    bids_root: Path,
    exclude_mask_dir: Path | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    loaded = load_bids_scan(scan)
    data, affine, zooms, ornt_transform = canonicalize_to_ras_with_transform(loaded.img)
    _pe, _ro, sl_axis = resolve_encoding_axes(loaded.sidecar, scan.modality)
    bvecs_ras = (
        reorient_bvecs_to_ras(loaded.bvecs, ornt_transform)
        if loaded.bvecs is not None
        else None
    )
    excl_arr: np.ndarray | None = None
    if scan.modality in ("T1w", "T2w", "FLAIR"):
        mask_p = _resolve_exclude_mask_path(scan, exclude_mask_dir)
        if mask_p is not None:
            m_img = nib.as_closest_canonical(nib.load(str(mask_p)))
            m_data = np.asarray(m_img.dataobj)
            if m_data.ndim == 4:
                m_data = m_data[..., 0]
                m_img = nib.Nifti1Image(m_data, m_img.affine, m_img.header)
            vol3d = data[..., 0] if data.ndim == 4 else data
            if m_data.shape == vol3d.shape and np.allclose(m_img.affine, affine, atol=1e-2):
                excl_arr = m_data > 0.5
            else:
                ref_img = nib.Nifti1Image(vol3d, affine)
                excl_arr = np.asarray(resample_from_to(m_img, ref_img, order=0).dataobj) > 0.5
    iqms = extract_iqms(
        data,
        modality=scan.modality,
        zooms=zooms,
        bvals=loaded.bvals,
        bvecs=bvecs_ras,
        slice_axis=sl_axis,
        affine=affine,
        exclude_mask=excl_arr,
        device=device,
    )
    row: dict[str, Any] = {
        "scan_id": scan.base_id,
        "nifti_path": str(scan.nifti_path.relative_to(bids_root)),
        "subject": scan.subject,
        "session": scan.session or "",
        "modality": scan.modality,
    }
    for k, v in iqms.items():
        row[f"iqm_{k}"] = v
    return row


def extract_iqms_for_bids_dir(
    bids_dir: str | Path,
    out_tsv: str | Path,
    modalities: list[Modality] | None = None,
    exclude_mask_dir: str | Path | None = None,
    workers: int = 1,
    device: str = "auto",
) -> pd.DataFrame:
    """Independently extract blind NiPreps IQMs from all BIDS scans on disk and save as TSV."""
    root = Path(bids_dir)
    mask_root = Path(exclude_mask_dir) if exclude_mask_dir is not None else None
    scans = discover_bids_scans(root, modalities=modalities)
    if not scans:
        raise ValueError(f"No matching BIDS scans found under {root}")

    if workers <= 1 or len(scans) <= 1:
        rows = [_extract_single_bids_scan(s, root, exclude_mask_dir=mask_root, device=device) for s in scans]
    else:
        # Avoid CUDA context fork/contention across multiple worker processes under device="auto"
        worker_device = "cpu" if device == "auto" else device
        rows = Parallel(n_jobs=workers, prefer="processes")(
            delayed(_extract_single_bids_scan)(s, root, exclude_mask_dir=mask_root, device=worker_device)
            for s in scans
        )

    df = pd.DataFrame(rows)
    out_path = Path(out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, sep="\t", index=False)
    return df
