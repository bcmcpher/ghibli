"""Deterministic single-scan replay directly from manifest.tsv + source NIfTI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import nibabel as nib
import numpy as np
import pandas as pd

from ghibli.artifacts.base import ArtifactRecord
from ghibli.artifacts.registry import ARTIFACT_REGISTRY
from ghibli.config import (
    BiologicalTransformConfig,
    Modality,
    NoiseCalibrationMode,
    SimulationConfig,
    SiteProfileConfig,
)
from ghibli.io.bids import (
    _ENTITY_RE,
    _MODALITY_FOLDERS,
    BIDSScan,
    _strip_nifti_suffix,
)
from ghibli.pipeline.engine import execute_recipe
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe
from ghibli.sites.generator import load_sites_catalog


@dataclass
class ReplayResult:
    """In-memory (and optionally written) output of a deterministic scan replay."""

    scan_id: str
    data: np.ndarray
    affine: np.ndarray
    zooms: tuple[float, float, float]
    modality: Modality
    sidecar: dict[str, Any]
    bvals: np.ndarray | None
    bvecs: np.ndarray | None
    records: list[ArtifactRecord]
    site_id: str
    seed: int
    site_seed: int | None
    output_nifti: Path | None = None
    written_files: dict[str, Path] | None = None


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and np.isnan(val):
        return True
    return isinstance(val, str) and val.strip() == ""


def _parse_bool(val: Any, default: bool = False) -> bool:
    if _is_missing(val):
        return default
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    s = str(val).strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    return default


def _parse_optional_int(val: Any) -> int | None:
    if _is_missing(val):
        return None
    return int(float(val))


def _resolve_site_profile(
    row: pd.Series,
    manifest_path: Path,
    config_path: Path | None = None,
    sites_catalog_path: Path | None = None,
    site_profile: SiteProfileConfig | None = None,
) -> SiteProfileConfig:
    if site_profile is not None:
        return site_profile

    site_id = str(row["site_id"])
    passthrough = _parse_bool(row.get("site_passthrough"), default=False)

    # 1. Explicit --config or sibling simulation_config_resolved.yaml
    cfg_candidates: list[Path] = []
    if config_path is not None:
        cfg_candidates.append(config_path)
    else:
        sibling_cfg = manifest_path.parent / "simulation_config_resolved.yaml"
        if sibling_cfg.exists():
            cfg_candidates.append(sibling_cfg)

    for cand in cfg_candidates:
        cfg = SimulationConfig.from_yaml(cand)
        for s in cfg.sites:
            if s.site_id == site_id:
                return s

    # 2. Optional explicit sites catalog YAML
    if sites_catalog_path is not None:
        for s in load_sites_catalog(sites_catalog_path):
            if s.site_id == site_id:
                return s

    # 3. Passthrough or default site fallback
    if passthrough:
        return SiteProfileConfig(site_id=site_id, passthrough=True)
    if site_id == "DefaultSite":
        return SiteProfileConfig(site_id="DefaultSite")

    raise ValueError(
        f"Could not resolve SiteProfileConfig for site_id={site_id!r}. "
        f"Pass --config <simulation_config_resolved.yaml> or --sites-catalog <sites_catalog.yaml>."
    )


def _parse_planned_artifacts(row: pd.Series) -> list[PlannedArtifact]:
    raw_planned = row.get("planned_artifacts_json")
    if not _is_missing(raw_planned):
        parsed = json.loads(str(raw_planned))
        return [
            PlannedArtifact(
                name=str(item["name"]),
                severity=float(item["severity"]),
                params=dict(item.get("params") or {}),
            )
            for item in parsed
        ]

    # Backward-compatible fallback for pre-replay manifests without planned_artifacts_json
    planned: list[PlannedArtifact] = []
    for art_name in sorted(ARTIFACT_REGISTRY):
        col = f"sev_{art_name}"
        if col in row.index and not _is_missing(row[col]):
            sev = float(row[col])
            if sev > 0.0:
                planned.append(PlannedArtifact(name=art_name, severity=sev, params={}))
    return planned


def _build_bids_scan_from_path(
    nifti_path: Path,
    modality: Modality,
    subject_fallback: str,
    session_fallback: str | None,
) -> BIDSScan:
    if not nifti_path.exists():
        raise FileNotFoundError(f"Source NIfTI not found for replay: {nifti_path}")
    entities = dict(_ENTITY_RE.findall(nifti_path.name))
    subject = entities.get("sub", subject_fallback)
    session = entities.get("ses", session_fallback)
    prefix = _strip_nifti_suffix(nifti_path)
    json_p = prefix.with_suffix(".json")
    bval_p = prefix.with_suffix(".bval")
    bvec_p = prefix.with_suffix(".bvec")
    return BIDSScan(
        subject=subject,
        session=session,
        modality=modality,
        datatype=_MODALITY_FOLDERS[modality],
        nifti_path=nifti_path,
        json_path=json_p if json_p.exists() else None,
        bval_path=bval_p if bval_p.exists() else None,
        bvec_path=bvec_p if bvec_p.exists() else None,
        entities=entities,
    )


def _write_replayed_outputs(
    out_nifti: Path,
    data: np.ndarray,
    affine: np.ndarray,
    sidecar: dict[str, Any],
    bvals: np.ndarray | None,
    bvecs: np.ndarray | None,
) -> dict[str, Path]:
    out_nifti.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(data, dtype=np.float32), affine), str(out_nifti))
    written: dict[str, Path] = {"nifti": out_nifti}

    prefix = _strip_nifti_suffix(out_nifti)
    clean_sidecar = {k: v for k, v in sidecar.items() if k != "SimulationProvenance"}
    json_out = prefix.with_suffix(".json")
    json_out.write_text(json.dumps(clean_sidecar, indent=2), encoding="utf-8")
    written["json"] = json_out

    if bvals is not None:
        bval_out = prefix.with_suffix(".bval")
        bval_out.write_text(
            " ".join(f"{float(v):.1f}" for v in bvals.reshape(-1)) + "\n",
            encoding="utf-8",
        )
        written["bval"] = bval_out

    if bvecs is not None:
        bvec_out = prefix.with_suffix(".bvec")
        arr = np.asarray(bvecs, dtype=np.float64)
        if arr.shape[0] != 3 and arr.shape[1] == 3:
            arr = arr.T
        lines = [" ".join(f"{float(v):.6f}" for v in row) for row in arr]
        bvec_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["bvec"] = bvec_out

    return written


def replay_scan(
    manifest_path: str | Path,
    scan_id: str,
    config_path: str | Path | None = None,
    sites_catalog_path: str | Path | None = None,
    site_profile: SiteProfileConfig | None = None,
    source_nifti_override: str | Path | None = None,
    brain_mask_override: str | Path | None = None,
    out_nifti: str | Path | None = None,
    device: str = "auto",
) -> ReplayResult:
    """Deterministically recreate one simulated scan from manifest.tsv + source NIfTI.

    When ``save_nifti=False`` was used during simulation, ``replay_scan`` reconstructs
    the exact voxel array (and rotated DWI bvecs, if enabled) on demand from the
    recorded provenance (``seed``, ``site_seed``, ``planned_artifacts_json``,
    ``noise_calibration``, ``coupled_trajectory``, ``rotate_dwi_bvecs``, and site
    profile in ``simulation_config_resolved.yaml``).
    """
    mpath = Path(manifest_path)
    if not mpath.exists():
        raise FileNotFoundError(f"Manifest not found: {mpath}")

    sep = "," if mpath.suffix == ".csv" else "\t"
    df = pd.read_csv(
        mpath,
        sep=sep,
        dtype={"scan_id": str, "subject": str, "session": str},
        keep_default_na=True,
    )
    matches = df.loc[df["scan_id"] == str(scan_id)]
    if matches.empty:
        raise KeyError(f"scan_id={scan_id!r} not found in manifest {mpath}")
    row = matches.iloc[0]

    modality_str = str(row["modality"])
    if modality_str not in _MODALITY_FOLDERS:
        raise ValueError(f"Unsupported modality {modality_str!r} in manifest row {scan_id!r}")
    modality = cast(Modality, modality_str)

    source_path = (
        Path(source_nifti_override)
        if source_nifti_override is not None
        else Path(str(row["source_nifti"]))
    )
    subject_fallback = str(row.get("subject", "unknown"))
    raw_ses = row.get("session")
    session_fallback = None if _is_missing(raw_ses) else str(raw_ses)
    scan = _build_bids_scan_from_path(source_path, modality, subject_fallback, session_fallback)

    site = _resolve_site_profile(
        row=row,
        manifest_path=mpath,
        config_path=Path(config_path) if config_path is not None else None,
        sites_catalog_path=Path(sites_catalog_path) if sites_catalog_path is not None else None,
        site_profile=site_profile,
    )
    planned_artifacts = _parse_planned_artifacts(row)

    seed = int(float(row["seed"]))
    site_seed = _parse_optional_int(row.get("site_seed"))
    coupled_trajectory = _parse_bool(row.get("coupled_trajectory"), default=False)
    rotate_dwi_bvecs = _parse_bool(row.get("rotate_dwi_bvecs"), default=False)

    raw_ncal = row.get("noise_calibration")
    noise_cal_str = "excess_variance" if _is_missing(raw_ncal) else str(raw_ncal).strip()
    if noise_cal_str not in ("excess_variance", "additive"):
        noise_cal_str = "excess_variance"
    noise_calibration = cast(NoiseCalibrationMode, noise_cal_str)

    brain_mask_path: Path | None = None
    if brain_mask_override is not None:
        brain_mask_path = Path(brain_mask_override)
    else:
        raw_mask = row.get("brain_mask_path")
        if not _is_missing(raw_mask):
            cand = Path(str(raw_mask))
            if cand.exists():
                brain_mask_path = cand

    raw_bio = row.get("biology_json")
    biology_cfg: BiologicalTransformConfig | None = None
    if not _is_missing(raw_bio):
        biology_cfg = BiologicalTransformConfig.model_validate(json.loads(str(raw_bio)))

    recipe = ScanRecipe(
        recipe_id=str(scan_id),
        scan=scan,
        site=site,
        artifacts=planned_artifacts,
        seed=seed,
        rotate_dwi_bvecs=rotate_dwi_bvecs,
        coupled_trajectory=coupled_trajectory,
        site_seed=site_seed,
        biology=biology_cfg,
    )

    executed = execute_recipe(
        recipe=recipe,
        noise_calibration=noise_calibration,
        device=device,
        brain_mask_path=brain_mask_path,
    )

    out_path: Path | None = None
    written_files: dict[str, Path] | None = None
    if out_nifti is not None:
        out_path = Path(out_nifti)
        written_files = _write_replayed_outputs(
            out_nifti=out_path,
            data=executed.ctx.data,
            affine=executed.ctx.affine,
            sidecar=executed.loaded.sidecar,
            bvals=executed.ctx.bvals,
            bvecs=executed.ctx.bvecs,
        )

    return ReplayResult(
        scan_id=str(scan_id),
        data=executed.ctx.data,
        affine=executed.ctx.affine,
        zooms=executed.ctx.zooms,
        modality=modality,
        sidecar=executed.loaded.sidecar,
        bvals=executed.ctx.bvals,
        bvecs=executed.ctx.bvecs,
        records=executed.records,
        site_id=site.site_id,
        seed=seed,
        site_seed=site_seed,
        output_nifti=out_path,
        written_files=written_files,
    )
