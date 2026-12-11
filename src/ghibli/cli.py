"""Typer CLI for ghibli: init-phantom, convert-contrast, synthesize-cohort, generate, replay, extract-iqms, extract-volumetrics, qc-index, analyze-sensitivity, verify-harmonization, benchmark-deterministic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal, Optional, cast

import nibabel as nib
import numpy as np
import pandas as pd
import typer
from rich.console import Console
from rich.table import Table

from ghibli.biology.volumetrics import extract_volumetrics_for_bids_dir
from ghibli.config import (
    CohortSynthesisConfig,
    ContrastConversionConfig,
    Modality,
    PopulationConfig,
    PopulationPreset,
    SimulationConfig,
)
from ghibli.eval.deterministic_qc import evaluate_deterministic_qc
from ghibli.eval.sensitivity import run_sensitivity_analysis
from ghibli.harmonization.audit import run_harmonization_audit
from ghibli.io.orientation import canonicalize_to_ras
from ghibli.iqm.extractor import extract_iqms_for_bids_dir, merge_iqm_shards
from ghibli.iqm.quality_index import (
    Q_ABS_PRESET_REGISTRY,
    ScannerInvariantQualityModel,
    list_q_abs_presets,
    plot_dual_quality_quadrants,
    score_bids_quality,
    score_quality_table,
)
from ghibli.phantoms.synthetic import generate_synthetic_bids_cohort
from ghibli.pipeline.engine import run_simulation_plan
from ghibli.pipeline.replay import replay_scan
from ghibli.synthesis.cohort import replay_synthesized_subject, synthesize_cohort
from ghibli.synthesis.contrast import ContrastTarget, invert_t1w_to_t2w
from ghibli.synthesis.population import load_subject_specs

app = typer.Typer(
    name="ghibli",
    help="GHIBLI: Generative Harmonization & Imaging Benchmark Library for IQMs.",
    no_args_is_help=True,
)
console = Console()


_STR_ID_DTYPES: dict[str, Any] = {
    "subject": str,
    "session": str,
    "participant_id": str,
    "scan_id": str,
    "sidecar_site": str,
}


def _load_tsv(path: Path) -> pd.DataFrame:
    if path.suffix == ".csv":
        return pd.read_csv(path, dtype=_STR_ID_DTYPES)
    return pd.read_csv(path, sep="\t", dtype=_STR_ID_DTYPES)


@app.command("init-phantom")
def init_phantom(
    out: Path = typer.Option(..., "--out", help="Output BIDS directory for synthetic phantom cohort."),
    n_subjects: int = typer.Option(4, "--n-subjects", min=1, help="Number of synthetic subjects."),
    seed: int = typer.Option(123, "--seed", help="Random seed."),
) -> None:
    """Create an offline synthetic multimodal BIDS dataset (T1w, T2w, FLAIR, bold, dwi)."""
    root = generate_synthetic_bids_cohort(out_dir=out, n_subjects=n_subjects, seed=seed)
    console.print(f"[green]Created synthetic BIDS cohort ({n_subjects} subjects) at:[/green] {root}")


_VALID_CONTRAST_TARGETS: set[str] = {"T2w", "FLAIR", "bold_s0", "dwi_b0"}


@app.command("convert-contrast")
def convert_contrast_cmd(
    t1w: Path = typer.Option(..., "--t1w", exists=True, help="Input clean 3D T1w NIfTI file."),
    out: Path = typer.Option(..., "--out", help="Output NIfTI file path for converted contrast."),
    target: str = typer.Option(
        "T2w", "--target", help="Target contrast polarity: T2w, FLAIR, bold_s0, or dwi_b0."
    ),
    brain_mask: Optional[Path] = typer.Option(
        None, "--brain-mask", exists=True, help="Optional external brain/ICV mask NIfTI (Option 2)."
    ),
    no_n4: bool = typer.Option(
        False, "--no-n4", help="Skip SimpleITK N4ITK bias correction before contrast conversion."
    ),
    seed: int = typer.Option(42, "--seed", help="Random seed for GMM tissue anchoring."),
) -> None:
    """Convert a clean T1w NIfTI into continuous T2w, BOLD S0, or DWI b=0 contrast."""
    if target not in _VALID_CONTRAST_TARGETS:
        raise typer.BadParameter(
            f"Unknown target '{target}'. Expected one of {sorted(_VALID_CONTRAST_TARGETS)}"
        )

    img = nib.load(str(t1w))
    if not isinstance(img, nib.Nifti1Image):
        if isinstance(img, nib.spatialimages.SpatialImage):
            img = nib.Nifti1Image(np.asarray(img.get_fdata(), dtype=np.float32), img.affine)
        else:
            raise typer.BadParameter(f"Unsupported image type: {type(img).__name__}")

    t1_data, affine, _zooms = canonicalize_to_ras(img)
    cfg = ContrastConversionConfig(n4_bias_correct=not no_n4)
    res = invert_t1w_to_t2w(
        t1_data=t1_data,
        affine=affine,
        target=cast(ContrastTarget, target),
        cfg=cfg,
        brain_mask_path=brain_mask,
        seed=seed,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(res.data, affine), str(out))
    console.print(
        f"[green]Converted T1w -> {target} ({res.backend}, external_mask={res.used_external_mask}) ->[/green] {out}"
    )
    console.print(f"  T1 anchors (CSF/GM/WM): {res.tissue_anchors_t1}")


@app.command("synthesize-cohort")
def synthesize_cohort_cmd(
    seed_bids: Path = typer.Option(
        ...,
        "--seed-bids",
        exists=True,
        help="Clean real BIDS directory OR a single reference T1w NIfTI file.",
    ),
    out: Path = typer.Option(..., "--out", help="Output clean synthesized multimodal BIDS directory."),
    config: Optional[Path] = typer.Option(
        None, "--config", exists=True, help="Optional YAML synthesis config (defaults to CohortSynthesisConfig)."
    ),
    n_subjects: Optional[int] = typer.Option(
        None, "--n-subjects", min=1, help="Override number of synthetic subjects to generate."
    ),
    population_preset: Optional[str] = typer.Option(
        None,
        "--population-preset",
        help="Optional population phenotype preset: default, pd_case_control, aging_lifespan.",
    ),
    subject_specs: Optional[Path] = typer.Option(
        None,
        "--subject-specs",
        exists=True,
        help="Optional serialized subject_specs.json for fully customized replayable individuals.",
    ),
    warp_strength: Optional[float] = typer.Option(
        None, "--warp-strength", min=0.0, max=1.0, help="Override diffeomorphic warp strength [0..1]."
    ),
    allow_few_seeds: bool = typer.Option(
        False, "--allow-few-seeds", help="Allow running with fewer than min_seed_subjects (default 3)."
    ),
    preserve_real: bool = typer.Option(
        False,
        "--preserve-real",
        help="Keep real subjects' existing modalities untouched (zero warp) and synthesize only missing modalities.",
    ),
    acq: Optional[str] = typer.Option(
        None,
        "--acq",
        help="Optional BIDS acq-<label> filter (exact or glob, e.g. 'standard' for MR-ART).",
    ),
    glob: Optional[str] = typer.Option(
        None,
        "--glob",
        help="Optional filename glob filter for seed BIDS scans (e.g. '*acq-standard*').",
    ),
    brain_mask: Optional[Path] = typer.Option(
        None, "--brain-mask", exists=True, help="Optional external brain/ICV mask NIfTI (Option 2)."
    ),
    tissue_pve: Optional[Path] = typer.Option(
        None, "--tissue-pve", exists=True, help="Optional 4D CSF/GM/WM[/Scalp] PVE template NIfTI."
    ),
    rsn_template: Optional[Path] = typer.Option(
        None, "--rsn-template", exists=True, help="Optional 3D/4D RSN parcellation NIfTI for BOLD."
    ),
    dti_template: Optional[Path] = typer.Option(
        None, "--dti-template", exists=True, help="Optional 4D eigenvector/tensor NIfTI for DWI."
    ),
    workers: int = typer.Option(1, "--workers", min=1, help="Parallel worker processes."),
    device: str = typer.Option("auto", "--device", help="PyTorch compute device: auto, cpu, or cuda."),
) -> None:
    """Expand structural BIDS seeds into N multimodal subjects or complete missing modalities (--preserve-real)."""
    cfg = CohortSynthesisConfig.from_yaml(config) if config is not None else CohortSynthesisConfig()
    if n_subjects is not None:
        cfg.n_subjects = n_subjects
    if population_preset is not None:
        valid_presets = ("default", "pd_case_control", "aging_lifespan", "custom")
        if population_preset not in valid_presets:
            raise typer.BadParameter(
                f"Unknown population preset '{population_preset}'. Choose from {', '.join(valid_presets)}."
            )
        cfg.population = PopulationConfig(preset=cast(PopulationPreset, population_preset))
    if warp_strength is not None:
        cfg.warp.strength = warp_strength
    if allow_few_seeds:
        cfg.allow_few_seeds = True
    if preserve_real:
        cfg.preserve_real_modalities = True
    if acq is not None:
        cfg.seed_acq = acq
    if glob is not None:
        cfg.seed_glob = glob
    if brain_mask is not None:
        cfg.templates.brain_mask_nifti = brain_mask
    if tissue_pve is not None:
        cfg.templates.tissue_pve_nifti = tissue_pve
    if rsn_template is not None:
        cfg.templates.rsn_parcellation_nifti = rsn_template
    if dti_template is not None:
        cfg.templates.dti_eigenvector_nifti = dti_template

    loaded_specs = load_subject_specs(subject_specs) if subject_specs is not None else None
    res = synthesize_cohort(
        seed_bids_dir=seed_bids,
        config=cfg,
        out_dir=out,
        workers=workers,
        device=device,
        subject_specs=loaded_specs,
    )
    mode_lbl = "Completed native real" if cfg.preserve_real_modalities else "Synthesized"
    console.print(
        f"[green]{mode_lbl} {res.n_subjects} multimodal subject(s) from {res.n_seed_subjects} seed(s) in:[/green] {res.out_dir}"
    )
    console.print(f"  synthesis manifest: {res.manifest_path}")
    if res.specs_path is not None:
        console.print(f"  subject specs: {res.specs_path}")


@app.command("replay-subject")
def replay_subject_cmd(
    manifest: Path = typer.Option(
        ..., "--manifest", exists=True, help="Path to synthesis_manifest.tsv."
    ),
    participant_id: str = typer.Option(
        ..., "--participant-id", help="Synthesized participant ID (e.g. sub-001)."
    ),
    out_dir: Path = typer.Option(
        ..., "--out-dir", help="Output directory to write replayed subject BIDS tree."
    ),
    seed_input: Optional[Path] = typer.Option(
        None, "--seed-input", exists=True, help="Optional override path to source seed BIDS dir or T1w NIfTI."
    ),
    device: Optional[str] = typer.Option(
        None, "--device", help="Optional PyTorch device override (defaults to manifest resolved_device)."
    ),
) -> None:
    """Deterministically replay one synthesized cohort subject bit-for-bit."""
    res = replay_synthesized_subject(
        manifest_path=manifest,
        participant_id=participant_id,
        seed_input=seed_input,
        out_dir=out_dir,
        device=device,
    )
    console.print(
        f"[green]Replayed {res.participant_id} ({', '.join(sorted(res.written_files))}) ->[/green] {out_dir}"
    )


@app.command("generate")
def generate(
    bids_dir: Path = typer.Option(..., "--bids-dir", exists=True, help="Clean input BIDS directory."),
    config: Path = typer.Option(..., "--config", exists=True, help="YAML simulation configuration."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output simulated BIDS directory."),
    manifest_out: Optional[Path] = typer.Option(
        None,
        "--manifest-out",
        help="Optional path for manifest.tsv (defaults to <out-dir>/manifest.tsv, ignored by .bidsignore).",
    ),
    acq: Optional[str] = typer.Option(
        None,
        "--acq",
        help="Optional BIDS acq-<label> filter (exact or glob, e.g. 'standard').",
    ),
    workers: int = typer.Option(1, "--workers", min=1, help="Parallel worker processes."),
    device: str = typer.Option("auto", "--device", help="PyTorch compute device: auto, cpu, or cuda."),
) -> None:
    """Generate a simulated BIDS dataset and official ground-truth manifest.tsv."""
    cfg = SimulationConfig.from_yaml(config)
    if acq is not None:
        cfg.acq = acq
    if cfg.output.naming_scheme == "unblinded_validation":
        console.print(
            "[yellow]WARNING: output.naming_scheme='unblinded_validation' embeds artifact/dose labels "
            "in filenames. Use ONLY for internal validation/debugging—never for blinded human or AI QC evaluation.[/yellow]"
        )
    res = run_simulation_plan(
        bids_dir=bids_dir,
        config=cfg,
        out_dir=out_dir,
        workers=workers,
        device=device,
        manifest_out=manifest_out,
    )
    console.print(
        f"[green]Generated {res.n_scans_generated} BIDS scans (naming={cfg.output.naming_scheme}) in:[/green] {res.out_dir}"
    )
    console.print(f"  manifest (tsv): {res.manifest_path}")


@app.command("replay")
def replay_cmd(
    manifest: Path = typer.Option(..., "--manifest", exists=True, help="Path to ground-truth manifest.tsv."),
    scan_id: str = typer.Option(..., "--scan-id", help="Exact scan_id from manifest.tsv to deterministically recreate."),
    out: Path = typer.Option(..., "--out", help="Output NIfTI file path (.nii.gz or .nii) for the replayed volume."),
    config: Optional[Path] = typer.Option(
        None,
        "--config",
        exists=True,
        help="Optional simulation_config_resolved.yaml (auto-detected next to manifest.tsv if omitted).",
    ),
    sites_catalog: Optional[Path] = typer.Option(
        None,
        "--sites-catalog",
        exists=True,
        help="Optional sites catalog YAML fallback when resolving site_id.",
    ),
    source_nifti: Optional[Path] = typer.Option(
        None,
        "--source-nifti",
        exists=True,
        help="Optional override path to the clean source NIfTI if datasets were relocated.",
    ),
    brain_mask: Optional[Path] = typer.Option(
        None,
        "--brain-mask",
        exists=True,
        help="Optional override path to the subject brain/ICV mask NIfTI.",
    ),
    device: str = typer.Option("auto", "--device", help="PyTorch compute device: auto, cpu, or cuda."),
) -> None:
    """Deterministically recreate a simulated scan on demand from manifest.tsv + clean source NIfTI."""
    res = replay_scan(
        manifest_path=manifest,
        scan_id=scan_id,
        config_path=config,
        sites_catalog_path=sites_catalog,
        source_nifti_override=source_nifti,
        brain_mask_override=brain_mask,
        out_nifti=out,
        device=device,
    )
    console.print(
        f"[green]Replayed {res.scan_id} ({res.modality}, site={res.site_id}, seed={res.seed}) ->[/green] {res.output_nifti}"
    )


_VALID_MODALITIES: set[str] = {"T1w", "T2w", "FLAIR", "bold", "dwi"}


@app.command("extract-iqms")
def extract_iqms_cmd(
    bids_dir: Path = typer.Option(..., "--bids-dir", exists=True, help="BIDS directory to evaluate blindly."),
    out: Path = typer.Option(..., "--out", help="Output TSV file path for extracted NiPreps IQMs."),
    modality: Optional[list[str]] = typer.Option(
        None, "--modality", help="Optional modality filter (repeatable: T1w, T2w, FLAIR, bold, dwi)."
    ),
    exclude_mask_dir: Optional[Path] = typer.Option(
        None,
        "--exclude-mask-dir",
        exists=True,
        help="Optional BIDS/derivatives directory containing lesion exclusion masks (*_label-lesion_mask.nii.gz).",
    ),
    subject: Optional[list[str]] = typer.Option(
        None, "--subject", help="Optional subject ID filter (repeatable, with or without 'sub-' prefix)."
    ),
    shard_index: Optional[int] = typer.Option(
        None, "--shard-index", min=0, help="0-based HPC array shard index (e.g. $SLURM_ARRAY_TASK_ID)."
    ),
    num_shards: Optional[int] = typer.Option(
        None, "--num-shards", min=1, help="Total number of HPC array shards (partitions deterministically by subject)."
    ),
    workers: int = typer.Option(1, "--workers", min=1, help="Parallel worker processes."),
    device: str = typer.Option("auto", "--device", help="Device for neural brain extraction: auto | cpu | cuda."),
) -> None:
    """Independently compute blind NiPreps-aligned IQMs purely from NIfTI files in a BIDS directory."""
    mods: list[Modality] | None = None
    if modality:
        invalid = [m for m in modality if m not in _VALID_MODALITIES]
        if invalid:
            raise typer.BadParameter(
                f"Unknown modality: {invalid}. Expected subset of {sorted(_VALID_MODALITIES)}"
            )
        mods = [cast(Modality, m) for m in modality]

    df = extract_iqms_for_bids_dir(
        bids_dir=bids_dir,
        out_tsv=out,
        modalities=mods,
        exclude_mask_dir=exclude_mask_dir,
        subjects=subject,
        shard_index=shard_index,
        num_shards=num_shards,
        workers=workers,
        device=device,
    )
    console.print(f"[green]Extracted blind IQMs for {len(df)} scans ->[/green] {out}")


@app.command("merge-iqms")
def merge_iqms_cmd(
    inputs: list[str] = typer.Option(
        ...,
        "--inputs",
        help="Shard TSV paths or glob patterns (repeatable, e.g. --inputs 'shards/iqms_*.tsv').",
    ),
    out: Path = typer.Option(..., "--out", help="Output merged TSV path."),
    no_dedup: bool = typer.Option(False, "--no-dedup", help="Disable deduplication on (subject, session, modality, scan_id)."),
) -> None:
    """Merge sharded HPC `ghibli extract-iqms` TSV outputs into a single cohort IQM table."""
    import glob as glob_mod

    paths: list[Path] = []
    for item in inputs:
        matched = sorted(glob_mod.glob(item))
        if matched:
            paths.extend(Path(m) for m in matched)
        elif Path(item).exists():
            paths.append(Path(item))
    if not paths:
        raise typer.BadParameter(f"No existing shard TSV files matched: {inputs}")

    merged = merge_iqm_shards(paths, out_tsv=out, deduplicate=not no_dedup)
    console.print(f"[green]Merged {len(paths)} shards ({len(merged)} unique scans) ->[/green] {out}")


@app.command("qc-index")
def qc_index_cmd(
    out: Path = typer.Option(..., "--out", help="Output TSV path for dual-index (Q_abs, Q_rel) quality scores."),
    bids_dir: Optional[Path] = typer.Option(
        None, "--bids-dir", exists=True, help="Input BIDS directory (extracts blind IQMs + reads JSON sidecars & participants.tsv)."
    ),
    iqms_tsv: Optional[Path] = typer.Option(
        None, "--iqms-tsv", exists=True, help="Pre-extracted ghibli IQMs TSV/CSV (skips NIfTI re-extraction)."
    ),
    participants_tsv: Optional[Path] = typer.Option(
        None, "--participants-tsv", exists=True, help="Optional participants.tsv for joining arbitrary covariates or site labels."
    ),
    modality: Optional[list[str]] = typer.Option(
        None, "--modality", help="Optional modality filter when using --bids-dir (T1w, T2w, FLAIR, bold, dwi)."
    ),
    site_col: Optional[str] = typer.Option(
        None, "--site-col", help="Explicit scanner/site column name (otherwise auto-inferred from BIDS JSON sidecars or single-site)."
    ),
    covar_cols: Optional[str] = typer.Option(
        None, "--covar-cols", help="Comma-separated arbitrary covariate columns for Q_rel adjustment (e.g. 'age,sex')."
    ),
    subject_col: Optional[str] = typer.Option(
        None, "--subject-col", help="Optional subject ID column enabling subject-clustered Q_rel and longitudinal ΔQ_abs / q_rel_delta_pct."
    ),
    time_col: Optional[str] = typer.Option(
        None, "--time-col", help="Optional visit/session ordering column for longitudinal QC deltas."
    ),
    preset: Optional[str] = typer.Option(
        None,
        "--preset",
        help="Optional built-in Q_abs preset name (run `ghibli list-presets` to inspect options and build cohorts).",
    ),
    preset_json: Optional[Path] = typer.Option(
        None, "--preset-json", exists=True, help="Optional custom Q_abs preset JSON (overrides built-in presets)."
    ),
    clinical_lesion_robust: bool = typer.Option(
        False,
        "--clinical-lesion-robust",
        help="Use mask-free clinical & aging-invariant T1w Q_abs preset (`t1w_clinical`; excludes tissue-PVE/CJV features).",
    ),
    link: str = typer.Option(
        "cloglog", "--link", help="Q_abs link function for built-in T1w preset: cloglog (default, anti-ceiling) | logit (legacy)."
    ),
    calibration_mode: str = typer.Option(
        "loo_log_t", "--calibration-mode", help="Q_rel_pct null calibration: loo_log_t (default) | chi2 (legacy)."
    ),
    exclude_mask_dir: Optional[Path] = typer.Option(
        None, "--exclude-mask-dir", exists=True, help="Optional BIDS/derivatives directory containing lesion exclusion masks when using --bids-dir."
    ),
    min_site_n: int = typer.Option(8, "--min-site-n", min=3, help="Minimum scans per site required to calibrate Q_rel."),
    q_abs_thresh: float = typer.Option(50.0, "--q-abs-thresh", help="Q_abs pass cutoff in [0, 100] (Option A default: 50.0)."),
    q_rel_pct_thresh: float = typer.Option(
        10.0, "--q-rel-pct-thresh", help="Q_rel survival percentile cutoff in [0, 100] (Option A default: 10.0)."
    ),
    longitudinal_drop_thresh: float = typer.Option(
        -10.0, "--longitudinal-drop-thresh", help="ΔQ_abs cutoff flagging longitudinal QC drops (default: -10.0 pts)."
    ),
    out_components: Optional[Path] = typer.Option(
        None, "--out-components", help="Optional TSV path for per-IQM site-residualized Z-scores."
    ),
    plot_out: Optional[Path] = typer.Option(
        None, "--plot-out", help="Optional PNG path for Option A (Q_abs vs. Q_rel_pct) 4-quadrant scatter plot."
    ),
    workers: int = typer.Option(1, "--workers", min=1, help="Parallel worker processes when extracting from --bids-dir."),
    device: str = typer.Option("auto", "--device", help="Device for neural brain extraction: auto | cpu | cuda."),
) -> None:
    """Compute dual-index scanner-invariant quality scores (Q_abs, Q_rel_pct, z_abs, z_rel) and 4-quadrant triage."""
    if (bids_dir is None) == (iqms_tsv is None):
        raise typer.BadParameter("Provide exactly one of --bids-dir or --iqms-tsv.")

    if link not in ("cloglog", "logit"):
        raise typer.BadParameter("Expected --link to be 'cloglog' or 'logit'.")
    if calibration_mode not in ("loo_log_t", "chi2"):
        raise typer.BadParameter("Expected --calibration-mode to be 'loo_log_t' or 'chi2'.")
    if preset is not None and preset.strip().lower() not in Q_ABS_PRESET_REGISTRY:
        valid_p = ", ".join(sorted(Q_ABS_PRESET_REGISTRY))
        raise typer.BadParameter(f"Unknown --preset '{preset}'. Valid presets: {valid_p}")
    link_lit = cast(Literal["cloglog", "logit"], link)
    cal_lit = cast(Literal["loo_log_t", "chi2"], calibration_mode)

    cov_list = [c.strip() for c in covar_cols.split(",") if c.strip()] if covar_cols else None

    if bids_dir is not None:
        mods: list[Modality] | None = None
        if modality:
            invalid = [m for m in modality if m not in _VALID_MODALITIES]
            if invalid:
                raise typer.BadParameter(
                    f"Unknown modality: {invalid}. Expected subset of {sorted(_VALID_MODALITIES)}"
                )
            mods = [cast(Modality, m) for m in modality]
        scored = score_bids_quality(
            bids_dir=bids_dir,
            out_tsv=out,
            modalities=mods,
            site_col=site_col,
            covar_cols=cov_list,
            subject_col=subject_col,
            time_col=time_col,
            preset_json=preset_json,
            preset_name=preset,
            clinical_lesion_robust=clinical_lesion_robust,
            link=link_lit,
            calibration_mode=cal_lit,
            exclude_mask_dir=exclude_mask_dir,
            min_site_n=min_site_n,
            q_abs_thresh=q_abs_thresh,
            q_rel_pct_thresh=q_rel_pct_thresh,
            longitudinal_drop_thresh=longitudinal_drop_thresh,
            out_components_tsv=out_components,
            plot_out=plot_out,
            workers=workers,
            device=device,
        )
    else:
        assert iqms_tsv is not None
        raw_df = _load_tsv(iqms_tsv)
        custom_mod = (
            ScannerInvariantQualityModel.from_preset_dict(json.loads(preset_json.read_text()))
            if preset_json is not None
            else None
        )
        scored, z_comp = score_quality_table(
            raw_df,
            bids_dir=None,
            participants_tsv=participants_tsv,
            site_col=site_col,
            covar_cols=cov_list,
            subject_col=subject_col,
            time_col=time_col,
            q_abs_model=custom_mod,
            preset_name=preset,
            clinical_lesion_robust=clinical_lesion_robust,
            link=link_lit,
            calibration_mode=cal_lit,
            min_site_n=min_site_n,
            q_abs_thresh=q_abs_thresh,
            q_rel_pct_thresh=q_rel_pct_thresh,
            longitudinal_drop_thresh=longitudinal_drop_thresh,
        )
        out.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(out, sep="\t", index=False)
        if out_components is not None and len(z_comp) > 0:
            out_components.parent.mkdir(parents=True, exist_ok=True)
            z_comp.to_csv(out_components, sep="\t", index=False)
        if plot_out is not None:
            plot_dual_quality_quadrants(
                scored,
                plot_out,
                mode="pct",
                x_thresh=q_abs_thresh,
                y_thresh=q_rel_pct_thresh,
            )

    counts = scored["quadrant"].value_counts().to_dict()
    console.print(f"[green]Computed dual-index quality scores for {len(scored)} scans ->[/green] {out}")
    console.print(f"Quadrant counts: {counts}")


@app.command("list-presets")
def list_presets_cmd(
    json_out: bool = typer.Option(False, "--json", help="Print preset catalog as JSON."),
) -> None:
    """List built-in `Q_abs` presets with training/reference cohort provenance and target use cases."""
    rows = list_q_abs_presets()
    if json_out:
        console.print_json(json.dumps(rows))
        return
    tbl = Table(title="GHIBLI Built-in Q_abs Presets")
    tbl.add_column("Preset", style="cyan", no_wrap=True)
    tbl.add_column("Modality", no_wrap=True)
    tbl.add_column("Feats", justify="right")
    tbl.add_column("λ_site/bio", justify="right", no_wrap=True)
    tbl.add_column("Build & Bio-Ref Cohorts")
    tbl.add_column("Target Use Case")
    for r in rows:
        cohorts = r["training_cohorts"]
        if r["bio_ref_cohorts"] and not r["bio_ref_cohorts"].startswith("None"):
            cohorts = f"{cohorts} + {r['bio_ref_cohorts']}"
        tbl.add_row(
            r["name"],
            r["modality"],
            str(r["n_features"]),
            f"{r['lambda_site']:.0f} / {r['lambda_bio']:.0f}",
            cohorts,
            r["target"],
        )
    console.print(tbl)


@app.command("extract-volumetrics")
def extract_volumetrics_cmd(
    bids_dir: Path = typer.Option(..., "--bids-dir", exists=True, help="BIDS directory to evaluate blindly."),
    out: Path = typer.Option(..., "--out", help="Output TSV file path for extracted blind structural volumetrics."),
    modality: Optional[list[str]] = typer.Option(
        None, "--modality", help="Optional structural modality filter (repeatable: T1w, T2w, FLAIR)."
    ),
    workers: int = typer.Option(1, "--workers", min=1, help="Parallel worker processes."),
    device: str = typer.Option("auto", "--device", help="Device for neural brain extraction: auto | cpu | cuda."),
) -> None:
    """Independently compute blind intracranial soft-PVE volumetrics (ICV, GM/WM/CSF, BPF, ventricles, MTL)."""
    valid_struct = {"T1w", "T2w", "FLAIR"}
    mods: list[Modality] | None = None
    if modality:
        invalid = [m for m in modality if m not in valid_struct]
        if invalid:
            raise typer.BadParameter(
                f"Unsupported structural modality for volumetrics: {invalid}. Expected subset of {sorted(valid_struct)}"
            )
        mods = [cast(Modality, m) for m in modality]

    df = extract_volumetrics_for_bids_dir(
        bids_dir=bids_dir,
        out_tsv=out,
        modalities=mods,
        workers=workers,
        device=device,
    )
    console.print(f"[green]Extracted blind structural volumetrics for {len(df)} scans ->[/green] {out}")


@app.command("analyze-sensitivity")
def analyze_sensitivity_cmd(
    manifest: Path = typer.Option(..., "--manifest", exists=True, help="Path to ground-truth manifest.tsv."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for sensitivity summary, matrix & plots."),
    iqms: Optional[Path] = typer.Option(
        None,
        "--iqms",
        exists=True,
        help="Optional external IQMs TSV (from `ghibli extract-iqms` or MRIQC/fMRIPrep/QSIPrep).",
    ),
    modality: Optional[str] = typer.Option(None, "--modality", help="Modality subset to analyze."),
) -> None:
    """Rank IQM sensitivity, monotonicity (Spearman ρ), MDS/LoD, and specificity across dose trajectories."""
    df = _load_tsv(manifest)
    iqms_df = _load_tsv(iqms) if iqms is not None else None
    res = run_sensitivity_analysis(df, out_dir=out_dir, iqms_df=iqms_df, modality=modality)

    table = Table(
        title=f"Top Sensitive IQMs ({res.report['modality']}, trajectories={res.report['n_trajectories']})"
    )
    table.add_column("Artifact")
    table.add_column("Top IQM")
    table.add_column("Spearman ρ", justify="right")
    table.add_column("Max Cohen's d", justify="right")
    table.add_column("MDS / LoD", justify="right")
    table.add_column("Specificity", justify="right")
    for art, top_list in res.report["top_iqms_per_artifact"].items():
        if not top_list:
            continue
        best = top_list[0]
        table.add_row(
            art,
            str(best["iqm"]),
            f"{best['mean_spearman_rho']:+.3f}",
            f"{best['max_effect_cohens_d']:+.2f}",
            str(best["min_detectable_severity"]) if best["min_detectable_severity"] is not None else "-",
            f"{best['specificity_ratio']:.2f}",
        )
    console.print(table)
    console.print(f"Sensitivity summary saved to: {res.summary_path}")


@app.command("verify-harmonization")
def verify_harmonization(
    manifest: Path = typer.Option(..., "--manifest", exists=True, help="Path to ground-truth manifest.tsv."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for harmonization audit report & plots."),
    iqms: Optional[Path] = typer.Option(
        None,
        "--iqms",
        exists=True,
        help="Optional external IQMs TSV (from `ghibli extract-iqms` or MRIQC/QSIPrep).",
    ),
    modality: Optional[str] = typer.Option(None, "--modality", help="Modality subset to audit."),
    backend: str = typer.Option("auto", "--backend", help="Harmonization backend: auto or combatlearn."),
    include_normative: bool = typer.Option(
        False,
        "--include-normative",
        help="Also audit PCNtoolkit Sinh-Arcsinh Warped BLR (Z) and W-BLR + CovBat Hybrid.",
    ),
    out_of_sample: bool = typer.Option(
        False,
        "--out-of-sample",
        help="Also run strict in-fold out-of-sample CV fitting each harmonizer strictly on training folds.",
    ),
) -> None:
    """Run ComBat vs. CovBat (and optional PCNtoolkit W-BLR / Hybrid) multi-site audit on blind IQMs."""
    df = _load_tsv(manifest)
    iqms_df = _load_tsv(iqms) if iqms is not None else None
    res = run_harmonization_audit(
        df,
        out_dir=out_dir,
        iqms_df=iqms_df,
        modality=modality,
        backend=backend,
        include_normative=include_normative,
        out_of_sample=out_of_sample,
    )

    title_str = (
        f"ComBat / CovBat / W-BLR Audit ({res.report['modality']}, n={res.report['n_scans']})"
        if include_normative
        else f"ComBat vs. CovBat Audit ({res.report['modality']}, n={res.report['n_scans']})"
    )
    table = Table(title=title_str)
    table.add_column("Metric")
    table.add_column("Raw", justify="right")
    table.add_column("ComBat", justify="right")
    table.add_column("CovBat", justify="right")
    if include_normative:
        table.add_column("W-BLR (Z)", justify="right")
        table.add_column("W-BLR+CovBat", justify="right")
    for key in [
        "mean_anova_f",
        "mean_site_eta2",
        "mean_levene_stat",
        "covariance_frobenius_dist",
        "correlation_frobenius_dist",
        "site_linear_auc",
        "site_rf_auc",
        "defect_burden_r2",
    ]:
        if key in res.report["raw"]:
            row_vals = [
                key,
                str(res.report["raw"].get(key, "-")),
                str(res.report["combat"].get(key, "-")),
                str(res.report["covbat"].get(key, "-")),
            ]
            if include_normative:
                row_vals.append(str(res.report.get("wblr_z", {}).get(key, "-")))
                row_vals.append(str(res.report.get("wblr_covbat_hybrid", {}).get(key, "-")))
            table.add_row(*row_vals)
    console.print(table)
    if out_of_sample and "out_of_sample_cv" in res.report:
        oos = res.report["out_of_sample_cv"]
        oos_table = Table(title=f"Strict In-Fold Out-of-Sample CV ({res.report['modality']}, n={res.report['n_scans']})")
        oos_table.add_column("Metric")
        oos_table.add_column("Raw", justify="right")
        oos_table.add_column("ComBat", justify="right")
        oos_table.add_column("CovBat", justify="right")
        if include_normative:
            oos_table.add_column("W-BLR (Z)", justify="right")
            oos_table.add_column("W-BLR+CovBat", justify="right")
        for key in [
            "mean_site_eta2",
            "covariance_frobenius_dist",
            "site_linear_auc",
            "site_rf_auc",
            "defect_burden_r2",
            "qc_macro_f1",
        ]:
            if key in oos["raw"]:
                rvals = [
                    key,
                    str(oos["raw"].get(key, "-")),
                    str(oos["combat"].get(key, "-")),
                    str(oos["covbat"].get(key, "-")),
                ]
                if include_normative:
                    rvals.append(str(oos.get("wblr_z", {}).get(key, "-")))
                    rvals.append(str(oos.get("wblr_covbat_hybrid", {}).get(key, "-")))
                oos_table.add_row(*rvals)
        console.print(oos_table)
    console.print(f"Report saved to: {res.report_path}")


@app.command("benchmark-deterministic")
def benchmark_deterministic(
    manifest: Path = typer.Option(..., "--manifest", exists=True, help="Path to ground-truth manifest.tsv."),
    out_dir: Path = typer.Option(..., "--out-dir", help="Output directory for deterministic QC report."),
    iqms: Optional[Path] = typer.Option(
        None,
        "--iqms",
        exists=True,
        help="Optional external IQMs TSV (from `ghibli extract-iqms` or MRIQC/QSIPrep).",
    ),
    modality: Optional[str] = typer.Option(None, "--modality", help="Modality subset to benchmark."),
    label_col: Optional[str] = typer.Option(
        None, "--label-col", help="Optional rating column name (defaults to qc_label/proxy_qc_label or binned defect_burden)."
    ),
    update_packets: Optional[Path] = typer.Option(
        None,
        "--update-packets",
        help="Optional simulation output root whose packet.json files will be enriched with deterministic_priors.",
    ),
) -> None:
    """Benchmark cross-validated Logistic Regression on blind NiPreps IQMs."""
    df = _load_tsv(manifest)
    iqms_df = _load_tsv(iqms) if iqms is not None else None
    res = evaluate_deterministic_qc(
        df,
        out_dir=out_dir,
        iqms_df=iqms_df,
        modality=modality,
        label_col=label_col,
        update_packets_root=update_packets,
    )
    console.print(
        f"[green]Deterministic CV Logistic Regression ({res.report['modality']}, n={res.report['n_scans']}):[/green] "
        f"Macro-F1={res.report['macro_f1']}, Kappa={res.report['cohen_kappa']}, QWK={res.report['quadratic_weighted_kappa']}"
    )
    console.print(f"Report saved to: {res.report_path}")


if __name__ == "__main__":
    app()
