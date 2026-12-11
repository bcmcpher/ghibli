"""Pydantic configuration schemas for ghibli."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator

Modality = Literal["T1w", "T2w", "FLAIR", "bold", "dwi"]
SamplingMode = Literal["dose_response", "combinatorial", "multisite_factorial"]
SiteNaming = Literal["desc", "none"]
NamingScheme = Literal["blinded", "acq_blinded", "unblinded_validation"]
NoiseCalibrationMode = Literal["excess_variance", "additive"]
ContrastBackend = Literal["pchip_bloch"]
BrainExtractionMode = Literal["auto", "evac", "morphological", "none"]
AtrophyPattern = Literal["global", "medial_temporal", "frontal"]
LesionType = Literal["wmh", "ms_plaque", "tumor", "resection_cavity", "stroke", "fcd"]
LesionHemisphere = Literal["left", "right", "bilateral", "auto"]
BoldSignalMode = Literal["rsfc", "task_hrf", "both"]
BoldSignalPreset = Literal["none", "pd_striato_cortical", "aging_dmn", "motor_task", "custom"]
BoldTaskDesign = Literal["block", "event"]
DwiSignalPreset = Literal["none", "pd_substantia_nigra_fw", "wm_demyelination", "cc_degeneration", "custom"]
BoldRealismMode = Literal["structured", "legacy"]
DwiRealismMode = Literal["fw_tracts", "legacy"]
PopulationPreset = Literal["default", "pd_case_control", "aging_lifespan", "custom"]
BiologicalSex = Literal["F", "M"]


def _default_modalities() -> list[Modality]:
    return ["T1w", "T2w", "FLAIR", "bold", "dwi"]


def _default_dwi_shells() -> list[tuple[float, int]]:
    return [(1000.0, 20), (2000.0, 20)]


class ArtifactSpec(BaseModel):
    """Specification for an artifact eligible for simulation."""

    name: str
    weight: float = Field(default=1.0, gt=0.0)
    severity_range: tuple[float, float] | None = None
    fixed_severity: float | None = Field(default=None, ge=0.0, le=1.0)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("severity_range")
    @classmethod
    def _validate_severity_range(
        cls, value: tuple[float, float] | None
    ) -> tuple[float, float] | None:
        if value is not None:
            lo, hi = value
            if not (0.0 <= lo <= hi <= 1.0):
                raise ValueError(f"severity_range must satisfy 0 <= lo <= hi <= 1, got {value}")
        return value


class CompoundTrajectorySpec(BaseModel):
    """Multi-artifact coupled trajectory swept along a shared dose curve.

    Each member ArtifactSpec scales as `clip(dose * weight, 0, 1)` unless
    `fixed_severity` is set (which holds that artifact constant as a background
    nuisance confounder across the trajectory).
    """

    name: str
    artifacts: list[ArtifactSpec] = Field(default_factory=list)


class SiteProfileConfig(BaseModel):
    """Image-domain scanner physics profile inducing location, scale, and covariance effects.

    Set `passthrough=True` for native real-scanner baselines where `severity=0.0` must
    remain bit-for-bit identical to the input QC-passing scan.
    """

    site_id: str
    description: str = ""
    passthrough: bool = False
    contrast_gamma: float = Field(default=1.0, gt=0.2, lt=3.0)
    intensity_gain: float = Field(default=1.0, gt=0.2, lt=5.0)
    intensity_offset: float = Field(default=0.0, ge=-0.25, le=0.25)
    psf_sigma_vox: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bias_order: int = Field(default=2, ge=1, le=4)
    bias_coeffs: tuple[float, float, float] = (0.0, 0.0, 0.0)
    coil_count: int = Field(default=16, ge=1, le=128)
    noise_sigma_rel: float = Field(default=0.0, ge=0.0, le=0.2)
    g_factor_strength: float = Field(default=0.0, ge=0.0, le=1.5)
    background_air_masking: bool = False
    voxel_scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
    jitter_scale: float = Field(default=0.05, ge=0.0, le=0.5)
    # Optional scanner-level 4D EPI/DWI hardware baselines (default None/0.0 = no-op)
    epi_pe_direction: Literal["AP", "PA", "LR", "RL"] | None = None
    epi_susceptibility_baseline: float = Field(default=0.0, ge=0.0, le=1.0)
    nyquist_ghost_baseline: float = Field(default=0.0, ge=0.0, le=1.0)
    drift_rate_baseline: float = Field(default=0.0, ge=0.0, le=1.0)
    eddy_baseline_scale: float = Field(default=0.0, ge=0.0, le=1.0)


class QCThresholdConfig(BaseModel):
    """Optional thresholds mapping defect_burden into 3-tier proxy labels (when opted in)."""

    pass_max_severity: float = Field(default=0.22, ge=0.0, le=1.0)
    borderline_max_severity: float = Field(default=0.56, ge=0.0, le=1.0)

    @field_validator("borderline_max_severity")
    @classmethod
    def _check_order(cls, v: float, info: Any) -> float:
        pass_max = info.data.get("pass_max_severity", 0.22)
        if v <= pass_max:
            raise ValueError("borderline_max_severity must exceed pass_max_severity")
        return v


class SamplingPlanConfig(BaseModel):
    """Controls how clean scans, sites, and artifacts are combined into recipes."""

    mode: SamplingMode = "combinatorial"
    include_clean_baseline: bool = True
    shuffle_run_order: bool = True
    dose_severities: list[float] = Field(default_factory=lambda: [0.0, 0.25, 0.55, 0.85])
    coupled_trajectories: bool = True
    replicates_per_artifact: int = Field(default=1, ge=1)
    sweep_all_sites: bool = True
    noise_calibration: NoiseCalibrationMode = "excess_variance"
    compound_trajectories: list[CompoundTrajectorySpec] = Field(default_factory=list)
    samples_per_scan: int = Field(default=4, ge=1)
    samples_per_scan_per_site: int = Field(default=2, ge=1)
    min_artifacts: int = Field(default=1, ge=0)
    max_artifacts: int = Field(default=3, ge=1)
    severity_range: tuple[float, float] = (0.20, 0.90)
    rotate_dwi_bvecs: bool = False
    artifacts: list[ArtifactSpec] = Field(default_factory=list)


class OutputConfig(BaseModel):
    """Controls BIDS outputs, blinding scheme, and optional downstream diagnostics.

    Naming schemes:
    - `blinded` (default): Shuffled sequential `run-01..run-N` (+ optional `desc-<Site>`).
      Zero artifact or severity leakage in filenames, JSON sidecars, or `*_scans.tsv`.
    - `acq_blinded`: Raw-BIDS compliant (`DatasetType: "raw"`, no `desc-`) with shuffled
      opaque `acq-v01..acq-vNN` labels. Zero artifact or severity leakage anywhere in the
      BIDS tree; only `manifest.tsv` maps `acq-vXX` to trajectory and severity.
    - `unblinded_validation` (explicit opt-in ONLY): Readable `acq-<Artifact>` and monotonic
      `run-<Step>` labels strictly for internal debugging/validation where blinding is not
      needed. NEVER use for human or AI QC rating studies because filenames leak severity.
    """

    save_nifti: bool = True
    write_bids_metadata: bool = True
    site_naming: SiteNaming = "desc"
    naming_scheme: NamingScheme = "blinded"
    include_severity_in_acq: bool = False
    extract_iqms: bool = False
    render_views: bool = False
    render_midline: bool = True
    render_enhanced: bool = True
    image_format: Literal["png", "webp"] = "png"
    write_packets: bool = False
    include_proxy_qc_labels: bool = False
    qc_thresholds: QCThresholdConfig = Field(default_factory=QCThresholdConfig)

    @model_validator(mode="after")
    def _validate_blinding_guardrails(self) -> OutputConfig:
        if self.include_severity_in_acq and self.naming_scheme != "unblinded_validation":
            raise ValueError(
                "include_severity_in_acq=True is only allowed when "
                "naming_scheme='unblinded_validation'. Severity must never appear in "
                "filenames under blinded or acq_blinded modes."
            )
        return self


class AtrophyConfig(BaseModel):
    """Pre-acquisition divergence-controlled diffeomorphic brain atrophy specification.

    `target_gm_delta_pct` specifies the commanded gray-matter volume change in percent
    (negative values = tissue contraction / atrophy, e.g. `-4.0` for 4% GM loss; `0.0` =
    exact no-op). Executed in `BIOLOGICAL_PRE` strictly upstream of `SITE_PRE` and never
    counted toward `defect_burden`.
    """

    target_gm_delta_pct: float = Field(default=0.0, ge=-25.0, le=5.0)
    pattern: AtrophyPattern = "global"
    wm_atrophy_ratio: float = Field(default=0.15, ge=0.0, le=1.0)
    ventricle_expansion_weight: float = Field(default=1.2, ge=0.5, le=4.0)
    smooth_sigma_mm: float = Field(default=2.5, ge=0.5, le=8.0)
    spline_order: int = Field(default=3, ge=1, le=3)


class LesionConfig(BaseModel):
    """Pre-acquisition focal/multifocal structural pathology specification (`BIOLOGICAL_PRE`).

    Injects empirically grounded structural lesions (`wmh`, `ms_plaque`, `tumor`,
    `resection_cavity`, `stroke`, `fcd`) strictly upstream of `SITE_PRE`, excluded from
    `defect_burden`, and deterministically replayable via `ghibli replay`.

    Supports both transplanted real NIfTI lesion masks (`mask_path`) and zero-external-data
    parametric anatomically constrained masks (`mask_path=None`). Setting
    `target_volume_cm3=0.0` (with `mask_path=None`) is an exact no-op.
    """

    lesion_type: LesionType = "wmh"
    target_volume_cm3: float = Field(default=10.0, ge=0.0, le=250.0)
    mask_path: str | None = None
    hemisphere: LesionHemisphere = "auto"
    n_foci: int | None = Field(default=None, ge=1, le=60)
    mass_effect_mm: float = Field(default=0.0, ge=0.0, le=12.0)
    contrast_scale: float = Field(default=1.0, ge=0.25, le=2.5)
    texture_cv: float | None = Field(default=None, ge=0.0, le=1.0)
    seed: int | None = None


class BoldSignalConfig(BaseModel):
    """Pre-acquisition recoverable 4D BOLD functional signal specification (`BIOLOGICAL_PRE`).

    Supports exact variance-preserving RSFC edge shifts (`mode="rsfc"`), additive double-gamma
    HRF task activation (`mode="task_hrf"`), or both (`mode="both"`), operating on either real
    or synthesized 4D BOLD scans strictly upstream of `SITE_PRE` and artifacts.
    """

    mode: BoldSignalMode = "rsfc"
    preset: BoldSignalPreset = "none"
    delta_r: float = Field(default=0.0, ge=-0.85, le=0.85)
    target_edges: dict[str, float] = Field(default_factory=dict)
    target_fc_matrix: list[list[float]] | None = None
    beta_pct: float = Field(default=0.0, ge=-0.15, le=0.15)
    task_betas: dict[str, float] = Field(default_factory=dict)
    task_rois: list[str] = Field(default_factory=list)
    task_design: BoldTaskDesign = "block"
    block_period_sec: float = Field(default=30.0, gt=4.0, le=180.0)
    parcellation_nifti: str | None = None
    pink_alpha: float = Field(default=0.8, ge=0.0, le=2.0)
    tr_sec: float | None = Field(default=None, gt=0.1, le=10.0)
    seed: int | None = None


class DwiSignalConfig(BaseModel):
    """Pre-acquisition recoverable 4D DWI microstructural perturbation (`BIOLOGICAL_PRE`).

    Uses analytical bi-tensor free-water (`fwDTI`) / DTI attenuation ratio scaling on real
    DWI scans (leaving `b=0` and non-ROI voxels untouched) or exact tract-level targets during
    synthesis. `delta_fw` is well-posed on multi-shell DWI (`>= 2` non-zero shells); `delta_fa`
    and `delta_md` work on both single-shell and multi-shell DWI.
    """

    preset: DwiSignalPreset = "none"
    target_rois: list[str] = Field(default_factory=list)
    delta_fw: float = Field(default=0.0, ge=-0.50, le=0.60)
    delta_fa: float = Field(default=0.0, ge=-0.60, le=0.50)
    delta_md: float = Field(default=0.0, ge=-0.0015, le=0.0020)
    preserve_md_on_fa_shift: bool = True
    roi_deltas: dict[str, dict[str, float]] = Field(default_factory=dict)
    roi_mask_nifti: str | None = None
    seed: int | None = None


class BiologicalTransformConfig(BaseModel):
    """Optional pre-acquisition biological phenotype transforms (`BIOLOGICAL_PRE`)."""

    atrophy: AtrophyConfig | None = None
    lesion: LesionConfig | None = None
    bold_signal: BoldSignalConfig | None = None
    dwi_signal: DwiSignalConfig | None = None


class SimulationConfig(BaseModel):
    """Top-level configuration for a ghibli run."""

    global_seed: int = 42
    modalities: list[Modality] = Field(default_factory=_default_modalities)
    acq: str | None = None
    sampling: SamplingPlanConfig = Field(default_factory=SamplingPlanConfig)
    sites: list[SiteProfileConfig] = Field(default_factory=list)
    biology: BiologicalTransformConfig | None = None
    output: OutputConfig = Field(default_factory=OutputConfig)

    @classmethod
    def from_yaml(cls, path: str | Path) -> SimulationConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw or {})

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )


class DiffeomorphicWarpConfig(BaseModel):
    """Per-subject coherent 3D diffeomorphic deformation parameters."""

    strength: float = Field(default=0.5, ge=0.0, le=1.0)
    smooth_sigma_mm: float = Field(default=16.0, gt=2.0, le=60.0)
    affine_scale_range: tuple[float, float] = (0.94, 1.06)
    global_volume_scale: float = Field(default=1.0, gt=0.5, lt=2.0)
    affine_rot_deg: float = Field(default=6.0, ge=0.0, le=25.0)
    affine_shear: float = Field(default=0.03, ge=0.0, le=0.15)
    flip_lr_prob: float = Field(default=0.5, ge=0.0, le=1.0)


class OptionalTemplateConfig(BaseModel):
    """Optional external NIfTI templates/masks (all None by default for template-free mode)."""

    brain_mask_nifti: Path | None = None
    tissue_pve_nifti: Path | None = None
    rsn_parcellation_nifti: Path | None = None
    dti_eigenvector_nifti: Path | None = None


class ContrastConversionConfig(BaseModel):
    """Tissue-aware continuous T1w -> T2w / FLAIR / EPI contrast conversion parameters.

    `backend="pchip_bloch"` implements Options 1 + 2 (N4ITK + internal EVAC+/external brain
    mask + PCHIP transfer anchored to Bloch tissue signals).
    Reserved extension hook for a future pretrained neural backend (Option 3).
    """

    backend: ContrastBackend = "pchip_bloch"
    brain_extraction: BrainExtractionMode = "auto"
    n4_bias_correct: bool = True
    preserve_micro_texture: bool = True
    fat_retention_t2w: float = Field(default=0.65, ge=0.0, le=1.2)
    fat_retention_flair: float = Field(default=0.35, ge=0.0, le=1.0)
    fat_retention_epi: float = Field(default=0.0, ge=0.0, le=1.0)
    epi_skull_strip: bool = True
    epi_crop_to_brain: bool = True
    epi_crop_pad_mm: float = Field(default=16.0, ge=0.0, le=60.0)
    brain_mask_suffix: str = "desc-brain_mask"


class StructuralSynthesisConfig(BaseModel):
    """Forward Bloch / contrast-converted structural synthesis parameters."""

    preserve_seed_texture_weight: float = Field(default=0.65, ge=0.0, le=1.0)
    tissue_param_jitter: float = Field(default=0.06, ge=0.0, le=0.25)
    baseline_snr: float = Field(default=80.0, ge=10.0, le=300.0)


class BoldSynthesisConfig(BaseModel):
    """4D BOLD EPI spatiotemporal synthesis parameters."""

    voxel_size_mm: tuple[float, float, float] = (3.0, 3.0, 3.0)
    n_trs: int = Field(default=60, ge=6, le=2000)
    tr_sec: float = Field(default=2.0, gt=0.1, le=10.0)
    te_sec: float = Field(default=0.030, gt=0.005, le=0.15)
    gm_bold_pct: float = Field(default=0.025, ge=0.0, le=0.15)
    physio_pct: float = Field(default=0.015, ge=0.0, le=0.15)
    ar1_phi: float = Field(default=0.35, ge=0.0, le=0.9)
    baseline_snr: float = Field(default=65.0, ge=10.0, le=300.0)
    realism_mode: BoldRealismMode = "structured"
    pink_alpha: float = Field(default=0.8, ge=0.0, le=2.0)
    global_signal_pct: float = Field(default=0.002, ge=0.0, le=0.05)
    susceptibility_dropout_strength: float = Field(default=0.08, ge=0.0, le=0.5)


class DwiSynthesisConfig(BaseModel):
    """4D multi-shell multi-tensor DWI synthesis parameters."""

    voxel_size_mm: tuple[float, float, float] = (2.5, 2.5, 2.5)
    n_b0: int = Field(default=3, ge=1, le=20)
    shells: list[tuple[float, int]] = Field(default_factory=_default_dwi_shells)
    crossing_fiber_fraction: float = Field(default=0.30, ge=0.0, le=1.0)
    tr_sec: float = Field(default=4.2, gt=0.5, le=20.0)
    te_sec: float = Field(default=0.089, gt=0.01, le=0.25)
    baseline_snr: float = Field(default=55.0, ge=10.0, le=300.0)
    realism_mode: DwiRealismMode = "fw_tracts"
    baseline_fw_wm: float = Field(default=0.04, ge=0.0, le=0.40)
    baseline_fw_gm: float = Field(default=0.14, ge=0.0, le=0.50)


class GroupPhenotypeConfig(BaseModel):
    """Population group-level mean + subject-level variability specification.

    Controls demographic sampling (`age`, `sex`, sex-conditioned global brain volume scale),
    group-average BOLD functional connectivity (`bold_fc_base_matrix` / `bold_fc_edge_mean` +
    Fisher-z `bold_fc_edge_sd`), BOLD task activation (`bold_task_beta_mean` / `sd`),
    and tract/ROI DWI microstructure (`dwi_roi_fa_mean`, `dwi_roi_md_mean`, `dwi_roi_fw_mean`
    or deltas + per-subject SDs).
    """

    name: str = "control"
    proportion: float = Field(default=1.0, gt=0.0)
    n_subjects: int | None = Field(default=None, ge=1)
    age_mean: float = Field(default=62.0, ge=5.0, le=100.0)
    age_sd: float = Field(default=7.0, ge=0.0, le=30.0)
    age_range: tuple[float, float] = (18.0, 92.0)
    sex_male_prob: float = Field(default=0.5, ge=0.0, le=1.0)
    male_volume_scale: float = Field(default=1.05, gt=0.6, lt=1.5)
    female_volume_scale: float = Field(default=0.95, gt=0.6, lt=1.5)
    volume_scale_sd: float = Field(default=0.03, ge=0.0, le=0.15)

    # BOLD FC group mean & subject-level random variability
    bold_fc_base_matrix: list[list[float]] | None = None
    bold_fc_edge_mean: dict[str, float] = Field(default_factory=dict)
    bold_fc_edge_sd: float = Field(default=0.08, ge=0.0, le=0.6)
    bold_fc_edge_sd_overrides: dict[str, float] = Field(default_factory=dict)
    bold_task_beta_mean: dict[str, float] = Field(default_factory=dict)
    bold_task_beta_sd: float = Field(default=0.003, ge=0.0, le=0.05)
    bold_task_design: BoldTaskDesign = "block"
    bold_block_period_sec: float = Field(default=30.0, gt=4.0, le=180.0)

    # DWI tract/ROI absolute means (optional overrides) or deltas + subject-level SDs
    dwi_roi_fa_mean: dict[str, float] = Field(default_factory=dict)
    dwi_roi_md_mean: dict[str, float] = Field(default_factory=dict)
    dwi_roi_fw_mean: dict[str, float] = Field(default_factory=dict)
    dwi_roi_delta_fa_mean: dict[str, float] = Field(default_factory=dict)
    dwi_roi_delta_md_mean: dict[str, float] = Field(default_factory=dict)
    dwi_roi_delta_fw_mean: dict[str, float] = Field(default_factory=dict)
    dwi_fa_sd: float = Field(default=0.025, ge=0.0, le=0.20)
    dwi_md_sd: float = Field(default=0.04e-3, ge=0.0, le=0.5e-3)
    dwi_fw_sd: float = Field(default=0.02, ge=0.0, le=0.20)

    # Optional covariate slopes (per decade above age_mean)
    age_fc_slope_per_decade: float = Field(default=0.0, ge=-0.25, le=0.25)
    age_fa_slope_per_decade: float = Field(default=0.0, ge=-0.15, le=0.15)
    age_fw_slope_per_decade: float = Field(default=0.0, ge=-0.15, le=0.15)

    # Optional structural biology conditioning
    atrophy_gm_delta_pct_mean: float = Field(default=0.0, ge=-20.0, le=5.0)
    atrophy_gm_delta_pct_sd: float = Field(default=0.0, ge=0.0, le=10.0)
    atrophy_pattern: AtrophyPattern = "global"


class PopulationConfig(BaseModel):
    """Multi-group generative population model for conditioned synthetic cohorts."""

    preset: PopulationPreset = "default"
    groups: list[GroupPhenotypeConfig] = Field(default_factory=list)
    reference_sex_volume_scaling: bool = True


class SubjectSpec(BaseModel):
    """Complete, frozen, JSON-serializable specification for one synthesized individual.

    Can be auto-sampled via `sample_population_specs(...)`, customized directly in Python
    scripts, passed to `synthesize_cohort(..., subject_specs=specs)`, and replayed bit-for-bit
    via `replay_synthesized_subject(...)`.
    """

    participant_id: str
    seed: int
    source_seed_index: int = 0
    source_seed_path: str | None = None
    group: str = "control"
    sex: BiologicalSex = "F"
    age: float = 62.0
    global_volume_scale: float = Field(default=1.0, gt=0.5, lt=2.0)
    warp: DiffeomorphicWarpConfig | None = None
    bold_fc_matrix: list[list[float]] | None = None
    bold_fc_edges: dict[str, float] = Field(default_factory=dict)
    bold_task_betas: dict[str, float] = Field(default_factory=dict)
    bold_task_design: BoldTaskDesign = "block"
    bold_block_period_sec: float = Field(default=30.0, gt=4.0, le=180.0)
    dwi_roi_targets: dict[str, dict[str, float]] = Field(default_factory=dict)
    atrophy: AtrophyConfig | None = None
    lesion: LesionConfig | None = None
    extra_metadata: dict[str, Any] = Field(default_factory=dict)


class CohortSynthesisConfig(BaseModel):
    """Top-level configuration for `ghibli synthesize-cohort`."""

    global_seed: int = 1024
    n_subjects: int = Field(default=12, ge=1)
    min_seed_subjects: int = Field(default=3, ge=1)
    allow_few_seeds: bool = False
    preserve_real_modalities: bool = False
    seed_acq: str | None = None
    seed_glob: str | None = None
    modalities: list[Modality] = Field(default_factory=_default_modalities)
    warp: DiffeomorphicWarpConfig = Field(default_factory=DiffeomorphicWarpConfig)
    templates: OptionalTemplateConfig = Field(default_factory=OptionalTemplateConfig)
    contrast: ContrastConversionConfig = Field(default_factory=ContrastConversionConfig)
    structural: StructuralSynthesisConfig = Field(default_factory=StructuralSynthesisConfig)
    bold: BoldSynthesisConfig = Field(default_factory=BoldSynthesisConfig)
    dwi: DwiSynthesisConfig = Field(default_factory=DwiSynthesisConfig)
    population: PopulationConfig | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> CohortSynthesisConfig:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(raw or {})

    def to_yaml(self, path: str | Path) -> None:
        Path(path).write_text(
            yaml.safe_dump(self.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
