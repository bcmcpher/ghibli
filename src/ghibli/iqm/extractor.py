"""Unified strictly-blind modality-aware NiPreps IQM extractor and BIDS batch runner."""

from __future__ import annotations

from collections.abc import Sequence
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


def _clean_sidecar_token(val: Any) -> str:
    s = str(val).strip() if val is not None else ""
    if s.lower() in {"", "n/a", "na", "none", "null", "unknown", "nan"}:
        return ""
    return s.replace(" ", "")


def _sidecar_hardware_fingerprint(sidecar: dict[str, Any] | None) -> str:
    """Build a compact hardware site fingerprint from an already-loaded BIDS JSON sidecar."""
    if not sidecar:
        return ""
    fs_raw = _clean_sidecar_token(sidecar.get("MagneticFieldStrength"))
    parts = [
        _clean_sidecar_token(sidecar.get("Manufacturer")),
        _clean_sidecar_token(sidecar.get("ManufacturersModelName")),
        f"{fs_raw}T" if fs_raw else "",
        _clean_sidecar_token(sidecar.get("DeviceSerialNumber")),
    ]
    return "_".join(p for p in parts if p)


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
        "sidecar_site": _sidecar_hardware_fingerprint(loaded.sidecar),
    }
    for k, v in iqms.items():
        row[f"iqm_{k}"] = v
    return row


def extract_iqms_for_bids_dir(
    bids_dir: str | Path,
    out_tsv: str | Path,
    modalities: list[Modality] | None = None,
    exclude_mask_dir: str | Path | None = None,
    subjects: list[str] | None = None,
    shard_index: int | None = None,
    num_shards: int | None = None,
    workers: int = 1,
    device: str = "auto",
) -> pd.DataFrame:
    """Independently extract blind NiPreps IQMs from BIDS scans on disk and save as TSV.

    Supports HPC SLURM array sharding via `shard_index` (0-based) and `num_shards`:
    partitions deterministically by unique sorted subject ID so all sessions and modalities
    of a subject stay together across array tasks.
    """
    if (shard_index is None) != (num_shards is None):
        raise ValueError("Provide both `shard_index` and `num_shards`, or neither.")
    if shard_index is not None and num_shards is not None:
        if num_shards < 1 or not (0 <= shard_index < num_shards):
            raise ValueError(f"Expected 0 <= shard_index < num_shards; got {shard_index}/{num_shards}.")

    root = Path(bids_dir)
    mask_root = Path(exclude_mask_dir) if exclude_mask_dir is not None else None
    scans = discover_bids_scans(root, modalities=modalities)
    if not scans:
        raise ValueError(f"No matching BIDS scans found under {root}")

    if subjects:
        wanted = {s.strip().removeprefix("sub-") for s in subjects if s.strip()}
        scans = [s for s in scans if s.subject in wanted]

    if shard_index is not None and num_shards is not None:
        uniq_subs = sorted({s.subject for s in scans})
        shard_subs = {sub for i, sub in enumerate(uniq_subs) if i % num_shards == shard_index}
        scans = [s for s in scans if s.subject in shard_subs]

    out_path = Path(out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not scans:
        empty = pd.DataFrame(columns=["scan_id", "nifti_path", "subject", "session", "modality", "sidecar_site"])
        empty.to_csv(out_path, sep="\t", index=False)
        return empty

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
    df.to_csv(out_path, sep="\t", index=False)
    return df


def merge_iqm_shards(
    shard_paths: Sequence[str | Path],
    out_tsv: str | Path,
    *,
    deduplicate: bool = True,
) -> pd.DataFrame:
    """Merge sharded `extract-iqms` TSV files into a single deterministically ordered TSV."""
    frames: list[pd.DataFrame] = []
    for p in sorted(Path(x) for x in shard_paths):
        if not p.exists() or p.stat().st_size == 0:
            continue
        part = pd.read_csv(
            p,
            sep="\t",
            dtype={"subject": str, "session": str, "scan_id": str, "sidecar_site": str},
        )
        if len(part) > 0:
            frames.append(part)
    if not frames:
        raise ValueError("No non-empty shard TSVs found to merge.")
    merged = pd.concat(frames, ignore_index=True)
    key_cols = [c for c in ["subject", "session", "modality", "scan_id"] if c in merged.columns]
    if deduplicate and key_cols:
        merged = merged.drop_duplicates(subset=key_cols, keep="last")
    if key_cols:
        merged = merged.sort_values(key_cols, kind="mergesort").reset_index(drop=True)
    out_path = Path(out_tsv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out_path, sep="\t", index=False)
    return merged
