"""Physics-ordered 7-stage MRI simulation execution engine with zero-leakage BIDS export."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import nibabel as nib
import nibabel.processing as nib_proc
import numpy as np
from joblib import Parallel, delayed

from ghibli import __version__
from ghibli.artifacts.base import ArtifactRecord, PipelineStage, ScanContext
from ghibli.artifacts.registry import ARTIFACT_REGISTRY, create_artifact
from ghibli.biology.atrophy import apply_biological_pre
from ghibli.config import NoiseCalibrationMode, SimulationConfig
from ghibli.io.bids import (
    BIDSScan,
    LoadedBIDSScan,
    build_output_bids_stem,
    discover_bids_scans,
    discover_subject_brain_mask,
    load_bids_scan,
    write_bids_root_files,
    write_bids_scan,
)
from ghibli.io.orientation import (
    AnatomicalPriors,
    canonicalize_to_ras,
    canonicalize_to_ras_with_transform,
    compute_anatomical_priors,
    estimate_background_noise_sigma,
    reorient_bvecs_to_ras,
    resolve_encoding_axes,
)
from ghibli.iqm.extractor import extract_iqms
from ghibli.pipeline.labels import (
    compute_defect_summary,
    compute_fidelity_metrics,
    write_manifest_tsv,
)
from ghibli.pipeline.sampler import ScanRecipe, build_recipes
from ghibli.sites.profiles import apply_site_noise_floor, apply_site_pre_profile
from ghibli.views.mosaic import render_scan_views
from ghibli.views.packet import assemble_qc_packet, write_qc_packet


@dataclass
class SimulationResult:
    """Summary returned after running a complete simulation plan."""

    out_dir: Path
    n_scans_generated: int
    manifest_path: Path
    bids_root_files: dict[str, Path]
    rows: list[dict[str, Any]]


def _load_aligned_icv_mask(
    mask_path: Path | None,
    target_shape: tuple[int, int, int],
    target_affine: np.ndarray,
) -> np.ndarray | None:
    """Load and RAS-align an optional external/cached intracranial brain mask."""
    if mask_path is None or not mask_path.exists():
        return None
    try:
        m_img = nib.load(str(mask_path))
        if not isinstance(m_img, nib.Nifti1Image):
            if isinstance(m_img, nib.spatialimages.SpatialImage):
                m_img = nib.Nifti1Image(np.asarray(m_img.get_fdata(), dtype=np.float32), m_img.affine)
            else:
                return None
        m_data, m_aff, _ = canonicalize_to_ras(m_img)
        if m_data.ndim == 4:
            m_data = m_data[..., 0]
        if m_data.shape != target_shape or not np.allclose(m_aff, target_affine, atol=1e-2):
            res = nib_proc.resample_from_to(
                nib.Nifti1Image(m_data.astype(np.float32), m_aff),
                (target_shape, target_affine),
                order=0,
            )
            m_data = np.asarray(res.get_fdata(dtype=np.float32), dtype=np.float32)
        mask = np.asarray(m_data > 0.5, dtype=bool)
        return mask if int(mask.sum()) >= 64 else None
    except Exception:
        return None


@dataclass
class ExecutedRecipe:
    """In-memory output of executing the physical pipeline on one ScanRecipe."""

    ctx: ScanContext
    loaded: LoadedBIDSScan
    clean_data: np.ndarray
    clean_priors: AnatomicalPriors
    baseline_sigma: float
    records: list[ArtifactRecord]
    site_pre_meta: dict[str, Any]
    site_noise_meta: dict[str, Any]
    bio_meta: dict[str, Any] | None = None


def execute_recipe(
    recipe: ScanRecipe,
    noise_calibration: NoiseCalibrationMode = "excess_variance",
    device: str = "auto",
    brain_mask_path: Path | None = None,
) -> ExecutedRecipe:
    """Run the deterministic 7-stage physical causal pipeline for one ScanRecipe in memory.

    Shared by both ``simulate_single_recipe`` and ``replay_scan`` so replayed images are
    guaranteed to traverse the exact same stages, RNG streams, and site baselines.
    """
    loaded = load_bids_scan(recipe.scan)
    clean_data, affine, zooms, ornt_transform = canonicalize_to_ras_with_transform(loaded.img)
    pe_axis, ro_axis, sl_axis = resolve_encoding_axes(
        loaded.sidecar, recipe.scan.modality, ornt_transform=ornt_transform
    )
    bvecs_ras = (
        reorient_bvecs_to_ras(loaded.bvecs, ornt_transform) if loaded.bvecs is not None else None
    )
    icv_mask: np.ndarray | None = None
    if brain_mask_path is not None and recipe.scan.modality in ("T1w", "T2w", "FLAIR"):
        spatial_shape = (int(clean_data.shape[0]), int(clean_data.shape[1]), int(clean_data.shape[2]))
        icv_mask = _load_aligned_icv_mask(brain_mask_path, spatial_shape, affine)
    clean_priors = compute_anatomical_priors(clean_data, bvals=loaded.bvals, icv_mask=icv_mask)
    baseline_sigma = estimate_background_noise_sigma(
        clean_data, clean_priors.bg_mask, modality=recipe.scan.modality, bvals=loaded.bvals
    )

    rng = np.random.default_rng(recipe.seed)
    sidecar_tr = loaded.sidecar.get("RepetitionTime")
    tr_sec = 2.0
    if isinstance(sidecar_tr, (int, float)) and float(sidecar_tr) > 0.1:
        tr_sec = float(sidecar_tr)
    elif len(loaded.img.header.get_zooms()) >= 4:
        z4 = float(loaded.img.header.get_zooms()[3])
        if 0.1 < z4 < 30.0:
            tr_sec = z4

    ctx = ScanContext(
        data=clean_data.copy(),
        affine=affine.copy(),
        zooms=zooms,
        modality=recipe.scan.modality,
        pe_axis=pe_axis,
        readout_axis=ro_axis,
        slice_axis=sl_axis,
        priors=clean_priors,
        rng=rng,
        seed=recipe.seed,
        device=device,
        bvals=loaded.bvals.copy() if loaded.bvals is not None else None,
        bvecs=bvecs_ras.copy() if bvecs_ras is not None else None,
        rotate_dwi_bvecs=recipe.rotate_dwi_bvecs,
        coupled_trajectory=recipe.coupled_trajectory,
        baseline_noise_sigma=baseline_sigma,
        noise_calibration=noise_calibration,
        site_seed=recipe.site_seed,
        metadata={"tr_sec": tr_sec},
    )

    transforms = [create_artifact(a.name, a.severity, a.params) for a in recipe.artifacts]
    transforms.sort(key=lambda t: int(t.stage))

    pre_noise_transforms = [t for t in transforms if t.stage < PipelineStage.NOISE_DRIFT]
    noise_transforms = [t for t in transforms if t.stage == PipelineStage.NOISE_DRIFT]
    post_recon_transforms = [t for t in transforms if t.stage >= PipelineStage.POST_RECON]

    records: list[ArtifactRecord] = []

    # Stage 1 (BIOLOGICAL_PRE): Pre-acquisition biological phenotype evolution (strict no-op if None)
    bio_meta = apply_biological_pre(ctx, recipe.biology)

    # Stage 2: Intrinsic site physics (no-op if site.passthrough=True)
    site_pre_meta = apply_site_pre_profile(ctx, recipe.site)

    # Stages 3, 4, 5: Spatial/Field/4D -> K-Space -> Artifact Bias Field
    for tfm in pre_noise_transforms:
        records.append(tfm.apply(ctx))

    # Stage 6: Site coil noise floor + artifact Rician/Non-Central Chi noise & drift
    site_noise_meta = apply_site_noise_floor(ctx, recipe.site)
    for tfm in noise_transforms:
        records.append(tfm.apply(ctx))

    # Stage 7: Post-reconstruction anonymization & export defects (Cropping, Defacing Damage)
    for tfm in post_recon_transforms:
        records.append(tfm.apply(ctx))

    return ExecutedRecipe(
        ctx=ctx,
        loaded=loaded,
        clean_data=clean_data,
        clean_priors=clean_priors,
        baseline_sigma=baseline_sigma,
        records=records,
        site_pre_meta=site_pre_meta,
        site_noise_meta=site_noise_meta,
        bio_meta=bio_meta,
    )


def simulate_single_recipe(
    recipe: ScanRecipe,
    config: SimulationConfig,
    out_dir: str | Path,
    device: str = "auto",
    brain_mask_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the strict 7-stage physical causal pipeline for one ScanRecipe."""
    out_root = Path(out_dir)
    executed = execute_recipe(
        recipe=recipe,
        noise_calibration=config.sampling.noise_calibration,
        device=device,
        brain_mask_path=brain_mask_path,
    )
    ctx = executed.ctx
    loaded = executed.loaded
    clean_data = executed.clean_data
    clean_priors = executed.clean_priors
    baseline_sigma = executed.baseline_sigma
    records = executed.records
    site_pre_meta = executed.site_pre_meta
    site_noise_meta = executed.site_noise_meta
    bio_meta = executed.bio_meta or {"applied": False}

    defect_summary = compute_defect_summary(
        records,
        thresholds=config.output.qc_thresholds,
        include_proxy_labels=config.output.include_proxy_qc_labels,
    )
    fidelity = compute_fidelity_metrics(clean_data, ctx.data, clean_priors=clean_priors)

    iqms: dict[str, float] = {}
    if config.output.extract_iqms:
        iqms = extract_iqms(
            ctx.data,
            modality=recipe.scan.modality,
            zooms=ctx.zooms,
            bvals=ctx.bvals,
            bvecs=ctx.bvecs,
            slice_axis=ctx.slice_axis,
        )

    site_for_name = recipe.site.site_id if config.sites else None
    _rel_dir, stem = build_output_bids_stem(
        recipe.scan,
        run_index=recipe.run_index,
        site_id=site_for_name,
        site_naming=config.output.site_naming,
        naming_scheme=config.output.naming_scheme,
        acq_label=recipe.acq_label,
    )
    scan_id = stem

    nifti_rel_path: str | None = None
    if config.output.save_nifti:
        written = write_bids_scan(
            out_dir=out_root,
            scan=recipe.scan,
            run_index=recipe.run_index,
            site_id=site_for_name,
            site_naming=config.output.site_naming,
            data=ctx.data,
            affine=ctx.affine,
            sidecar=loaded.sidecar,
            bvals=ctx.bvals,
            bvecs=ctx.bvecs,
            naming_scheme=config.output.naming_scheme,
            acq_label=recipe.acq_label,
        )
        nifti_rel_path = str(written["nifti"].relative_to(out_root))

    views: dict[str, dict[str, str]] = {"midline": {}, "enhanced": {}}
    if config.output.render_views:
        views = render_scan_views(
            data=ctx.data,
            modality=recipe.scan.modality,
            zooms=ctx.zooms,
            out_dir=out_root,
            scan_id=scan_id,
            image_format=config.output.image_format,
            render_midline=config.output.render_midline,
            render_enhanced=config.output.render_enhanced,
            bvals=ctx.bvals,
            slice_axis=ctx.slice_axis,
        )

    packet_rel_path: str | None = None
    if config.output.write_packets:
        gt_block = {
            **defect_summary,
            "fidelity": fidelity,
            "site_id": recipe.site.site_id,
            "trajectory_id": recipe.trajectory_id,
            "dose_level": recipe.dose_level,
            "rotate_dwi_bvecs": recipe.rotate_dwi_bvecs,
            "artifacts": [
                {"name": r.name, "severity": r.severity, "params": r.params}
                for r in records
                if r.severity > 0.0
            ],
        }
        packet = assemble_qc_packet(
            scan_id=scan_id,
            modality=recipe.scan.modality,
            site_id=recipe.site.site_id,
            iqms=iqms,
            views=views,
            ground_truth=gt_block,
            nifti_rel_path=nifti_rel_path,
        )
        pkt_path = write_qc_packet(packet, out_root)
        packet_rel_path = str(pkt_path.relative_to(out_root))

    psf_real = site_pre_meta.get("realized_psf_sigma", [0.0, 0.0, 0.0])
    row: dict[str, Any] = {
        "scan_id": scan_id,
        "subject": recipe.scan.subject,
        "session": recipe.scan.session or "",
        "acq_label": recipe.acq_label or "",
        "run": f"{recipe.run_index:02d}" if recipe.run_index > 0 else "",
        "modality": recipe.scan.modality,
        "site_id": recipe.site.site_id,
        "site_passthrough": bool(recipe.site.passthrough),
        "trajectory_id": recipe.trajectory_id,
        "target_artifact": recipe.target_artifact,
        "replicate": recipe.replicate,
        "dose_step": recipe.dose_step,
        "dose_level": round(float(recipe.dose_level), 4),
        "_baseline_recipe_key": recipe.baseline_recipe_key,
        "baseline_scan_id": "",
        "baseline_noise_sigma": round(float(baseline_sigma), 5),
        "seed": recipe.seed,
        "site_seed": "" if recipe.site_seed is None else int(recipe.site_seed),
        "coupled_trajectory": bool(recipe.coupled_trajectory),
        "rotate_dwi_bvecs": bool(recipe.rotate_dwi_bvecs),
        "noise_calibration": str(config.sampling.noise_calibration),
        "brain_mask_path": str(brain_mask_path) if brain_mask_path is not None else "",
        "resolved_device": str(ctx.torch_device),
        "ghibli_version": __version__,
        "source_nifti": str(recipe.scan.nifti_path),
        "nifti_path": nifti_rel_path or "",
        "packet_path": packet_rel_path or "",
        "defect_burden": defect_summary["defect_burden"],
        "max_artifact_severity": defect_summary["max_artifact_severity"],
        "num_artifacts": defect_summary["num_artifacts"],
        "primary_artifact": defect_summary["primary_artifact"],
        "site_gamma": site_pre_meta.get("realized_gamma", 1.0),
        "site_gain": site_pre_meta.get("realized_gain", 1.0),
        "site_offset": site_pre_meta.get("realized_offset", 0.0),
        "site_psf_x": psf_real[0],
        "site_psf_y": psf_real[1],
        "site_psf_z": psf_real[2],
        "site_coil_count": site_pre_meta.get("coil_count", recipe.site.coil_count),
        "site_inu_span": site_pre_meta.get("site_inu_span", 0.0),
        "session_inu_span": float(ctx.metadata.get("session_inu_span", 0.0)),
        "total_inu_span": float(
            ctx.metadata.get("total_inu_span", site_pre_meta.get("site_inu_span", 0.0))
        ),
        "bias_composition_mode": str(ctx.metadata.get("bias_composition_mode", "")),
        "site_noise_sigma_rel": site_noise_meta.get("site_noise_sigma_rel", 0.0),
        "site_noise_sigma_abs": site_noise_meta.get("site_noise_sigma_abs", 0.0),
        "session_noise_sigma_abs": float(ctx.metadata.get("session_noise_sigma_abs", 0.0)),
        "total_noise_sigma_est": float(
            ctx.metadata.get(
                "total_noise_sigma_est",
                round(
                    float(
                        np.sqrt(
                            (baseline_sigma * ctx.site_gain) ** 2
                            + float(site_noise_meta.get("site_noise_sigma_abs", 0.0)) ** 2
                        )
                    ),
                    5,
                ),
            )
        ),
        "site_g_factor": site_noise_meta.get("site_g_factor", 0.0),
        "site_epi_pe_direction": site_pre_meta.get("site_epi_pe_direction", ""),
        "site_epi_susceptibility": site_pre_meta.get("site_epi_susceptibility", 0.0),
        "site_nyquist_ghost": site_pre_meta.get("site_nyquist_ghost", 0.0),
        "site_eddy_scale": site_pre_meta.get("site_eddy_scale", 0.0),
        "site_drift_rate": site_noise_meta.get("site_drift_rate", 0.0),
        "bio_applied": bool(bio_meta.get("applied", False)),
        "bio_atrophy_pattern": str(bio_meta.get("pattern", "")) if bio_meta.get("applied") else "",
        "bio_target_gm_delta_pct": float(bio_meta.get("target_gm_delta_pct", 0.0)),
        "bio_realized_gm_delta_pct": float(bio_meta.get("realized_gm_delta_pct", 0.0)),
        "bio_realized_wm_delta_pct": float(bio_meta.get("realized_wm_delta_pct", 0.0)),
        "bio_realized_csf_delta_pct": float(bio_meta.get("realized_csf_delta_pct", 0.0)),
        "bio_realized_ventricle_delta_pct": float(bio_meta.get("realized_ventricle_delta_pct", 0.0)),
        "bio_realized_icv_delta_pct": float(bio_meta.get("realized_icv_delta_pct", 0.0)),
        "bio_realized_bpf_delta": float(bio_meta.get("realized_bpf_delta", 0.0)),
        "bio_min_jac_det": float(bio_meta.get("min_jac_det", 1.0)),
        "bio_lesion_type": str((bio_meta.get("lesion") or {}).get("lesion_type", "")),
        "bio_lesion_mask_source": str((bio_meta.get("lesion") or {}).get("mask_source", "")),
        "bio_lesion_target_cm3": float((bio_meta.get("lesion") or {}).get("target_volume_cm3", 0.0)),
        "bio_lesion_realized_cm3": float(
            (bio_meta.get("lesion") or {}).get("realized_volume_cm3", 0.0)
        ),
        "biology_json": (
            json.dumps(recipe.biology.model_dump(mode="json"))
            if recipe.biology is not None
            else ""
        ),
        "planned_artifacts_json": json.dumps(
            [
                {"name": a.name, "severity": float(a.severity), "params": a.params}
                for a in recipe.artifacts
            ]
        ),
        "artifacts_json": json.dumps(
            [{"name": r.name, "severity": r.severity, "params": r.params} for r in records]
        ),
    }

    if config.output.include_proxy_qc_labels:
        row["proxy_qc_label"] = defect_summary["proxy_qc_label"]
        row["proxy_qc_rating_int"] = defect_summary["proxy_qc_rating_int"]

    sev_by_name = {r.name: r.severity for r in records}
    for art_name in sorted(ARTIFACT_REGISTRY):
        row[f"sev_{art_name}"] = float(sev_by_name.get(art_name, 0.0))

    for k, v in fidelity.items():
        row[k] = v

    for k, v in iqms.items():
        row[f"iqm_{k}"] = v

    return row


def run_simulation_plan(
    bids_dir: str | Path,
    config: SimulationConfig,
    out_dir: str | Path,
    workers: int = 1,
    device: str = "auto",
    manifest_out: str | Path | None = None,
    scans_override: list[BIDSScan] | None = None,
    recipes_override: list[ScanRecipe] | None = None,
) -> SimulationResult:
    """Discover BIDS scans, expand recipes, simulate in parallel, and write manifest.tsv."""
    if recipes_override is not None:
        recipes = list(recipes_override)
        if not recipes:
            raise ValueError("recipes_override must contain at least one ScanRecipe.")
        scans = [r.scan for r in recipes]
    else:
        scans = (
            scans_override
            if scans_override is not None
            else discover_bids_scans(bids_dir, modalities=config.modalities, acq=config.acq)
        )
        if not scans:
            raise ValueError(f"No matching BIDS scans found under {bids_dir} for {config.modalities}")
        recipes = build_recipes(scans, config)

    # Auto-discover optional per-subject brain/ICV masks once so structural priors & landmarks
    # anchor to the cranium instead of full head+neck without re-running extraction per recipe.
    mask_by_sub_ses: dict[tuple[str, str | None], Path | None] = {}
    for s in scans:
        key = (s.subject, s.session)
        if key not in mask_by_sub_ses:
            mask_by_sub_ses[key] = discover_subject_brain_mask(
                bids_dir, subject=s.subject, session=s.session
            )

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    config.to_yaml(out_root / "simulation_config_resolved.yaml")

    if workers <= 1 or len(recipes) <= 1:
        rows = [
            simulate_single_recipe(
                r,
                config=config,
                out_dir=out_root,
                device=device,
                brain_mask_path=mask_by_sub_ses.get((r.scan.subject, r.scan.session)),
            )
            for r in recipes
        ]
    else:
        # Avoid CUDA context fork/contention across multiple worker processes under device="auto"
        worker_device = "cpu" if device == "auto" else device
        rows = Parallel(n_jobs=workers, prefer="processes")(
            delayed(simulate_single_recipe)(
                r,
                config,
                out_root,
                worker_device,
                mask_by_sub_ses.get((r.scan.subject, r.scan.session)),
            )
            for r in recipes
        )

    # Link every trajectory step to its shared s=0 baseline scan_id
    baseline_map: dict[str, str] = {}
    for row in rows:
        bkey = str(row.get("_baseline_recipe_key", ""))
        if bkey and row.get("target_artifact") == "baseline":
            baseline_map[bkey] = str(row["scan_id"])
    for row in rows:
        bkey = str(row.pop("_baseline_recipe_key", ""))
        row["baseline_scan_id"] = baseline_map.get(bkey, "")

    bids_root_files: dict[str, Path] = {}
    if config.output.write_bids_metadata:
        bids_root_files = write_bids_root_files(
            out_root,
            rows=rows,
            site_naming=config.output.site_naming,
            naming_scheme=config.output.naming_scheme,
        )

    manifest_target = Path(manifest_out) if manifest_out is not None else out_root / "manifest.tsv"
    manifest_path = write_manifest_tsv(rows, manifest_path=manifest_target)

    return SimulationResult(
        out_dir=out_root,
        n_scans_generated=len(rows),
        manifest_path=manifest_path,
        bids_root_files=bids_root_files,
        rows=rows,
    )
