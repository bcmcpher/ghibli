"""Hierarchical population & subject-level phenotype sampling for replayable synthetic cohorts.

Generates deterministic, JSON-serializable `SubjectSpec` records conditioned on group-level
averages and subject-level random variability across:
  - Demographics (`group`, `sex`, `age`) and sex-conditioned global brain volume scaling
  - 4D BOLD functional connectivity (`fc_matrix` + Fisher-z edge perturbations) & task HRF betas
  - 4D DWI tract/deep-GM microstructure (`FA`, `MD`, `f_FW`) drawn from default or custom
    group averages plus per-subject random variability
  - Optional pre-acquisition structural atrophy

Users can either rely on built-in presets (`PopulationConfig(preset="pd_case_control")`) or
call `sample_population_specs(...)`, customize individual `SubjectSpec` entries in Python,
and pass them directly into `synthesize_cohort(..., subject_specs=specs)` with bit-exact
replayability.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ghibli.biology.bold_signal import (
    CANONICAL_BOLD_ROI_NAMES,
    default_bold_baseline_fc_matrix,
    format_edge_key,
    nearest_correlation_matrix,
    parse_edge_key,
)
from ghibli.biology.dwi_signal import (
    CANONICAL_DWI_BASELINES,
    CANONICAL_DWI_ROI_NAMES,
)
from ghibli.config import (
    AtrophyConfig,
    BiologicalSex,
    DiffeomorphicWarpConfig,
    GroupPhenotypeConfig,
    PopulationConfig,
    SubjectSpec,
)
from ghibli.pipeline.sampler import derive_seed


def resolve_population_groups(pop_cfg: PopulationConfig) -> list[GroupPhenotypeConfig]:
    """Expand a `PopulationConfig` preset (or custom group list) into concrete group specs."""
    if pop_cfg.groups:
        return list(pop_cfg.groups)

    if pop_cfg.preset == "pd_case_control":
        return [
            GroupPhenotypeConfig(
                name="control",
                proportion=0.5,
                age_mean=65.0,
                age_sd=6.5,
                sex_male_prob=0.5,
                bold_fc_edge_sd=0.07,
                dwi_fa_sd=0.022,
                dwi_md_sd=0.035e-3,
                dwi_fw_sd=0.020,
            ),
            GroupPhenotypeConfig(
                name="pd",
                proportion=0.5,
                age_mean=66.0,
                age_sd=6.5,
                sex_male_prob=0.6,
                bold_fc_edge_mean={
                    "L_Putamen__L_M1": -0.25,
                    "R_Putamen__R_M1": -0.25,
                    "L_Putamen__SMA": -0.22,
                    "R_Putamen__SMA": -0.22,
                },
                bold_fc_edge_sd=0.07,
                dwi_roi_delta_fw_mean={
                    "substantia_nigra_left": 0.11,
                    "substantia_nigra_right": 0.11,
                    "striatum": 0.04,
                },
                dwi_roi_delta_fa_mean={
                    "slf_left": -0.04,
                    "slf_right": -0.04,
                },
                dwi_fa_sd=0.022,
                dwi_md_sd=0.035e-3,
                dwi_fw_sd=0.020,
            ),
        ]

    if pop_cfg.preset == "aging_lifespan":
        return [
            GroupPhenotypeConfig(
                name="young_adult",
                proportion=0.5,
                age_mean=28.0,
                age_sd=5.0,
                age_range=(18.0, 42.0),
                sex_male_prob=0.5,
                bold_fc_edge_sd=0.07,
                dwi_fa_sd=0.022,
                dwi_md_sd=0.035e-3,
                dwi_fw_sd=0.018,
            ),
            GroupPhenotypeConfig(
                name="older_adult",
                proportion=0.5,
                age_mean=74.0,
                age_sd=6.0,
                age_range=(60.0, 90.0),
                sex_male_prob=0.5,
                bold_fc_edge_mean={
                    "mPFC__PCC": -0.24,
                    "mPFC__L_IPL": -0.20,
                    "mPFC__R_IPL": -0.20,
                    "PCC__L_IPL": -0.15,
                    "PCC__R_IPL": -0.15,
                },
                bold_fc_edge_sd=0.07,
                dwi_roi_delta_fa_mean={
                    "corpus_callosum": -0.08,
                    "slf_left": -0.06,
                    "slf_right": -0.06,
                },
                dwi_roi_delta_md_mean={
                    "corpus_callosum": 0.06e-3,
                    "slf_left": 0.05e-3,
                    "slf_right": 0.05e-3,
                },
                dwi_roi_delta_fw_mean={
                    "corpus_callosum": 0.05,
                    "slf_left": 0.05,
                    "slf_right": 0.05,
                    "striatum": 0.06,
                },
                dwi_fa_sd=0.022,
                dwi_md_sd=0.035e-3,
                dwi_fw_sd=0.020,
            ),
        ]

    # "default" (or empty "custom"): single healthy control population with natural variability
    return [GroupPhenotypeConfig(name="control", proportion=1.0)]


def _allocate_group_counts(groups: list[GroupPhenotypeConfig], n_subjects: int) -> list[int]:
    if not groups:
        return []
    if all(g.n_subjects is not None for g in groups):
        return [int(g.n_subjects or 0) for g in groups]

    props = np.array([float(g.proportion) for g in groups], dtype=np.float64)
    props = props / max(float(np.sum(props)), 1e-9)
    raw = props * float(n_subjects)
    counts = np.floor(raw).astype(int)
    rem = int(n_subjects - int(np.sum(counts)))
    if rem > 0:
        frac = raw - counts
        order = np.argsort(-frac)
        for idx in order[:rem]:
            counts[int(idx)] += 1
    return [int(c) for c in counts.tolist()]


def sample_population_specs(
    population: PopulationConfig | None = None,
    n_subjects: int = 12,
    global_seed: int = 1024,
    n_seeds: int = 1,
    warp_config: DiffeomorphicWarpConfig | None = None,
) -> list[SubjectSpec]:
    """Deterministically sample `N` replayable `SubjectSpec`s from a `PopulationConfig`.

    Each subject receives:
      - A unique deterministic `seed`, `group`, `sex`, `age`, and sex-conditioned `global_volume_scale`
      - A PSD BOLD correlation matrix drawn around the group average with Fisher-z edge variability
      - Per-ROI DWI `(fa, md, fw)` targets drawn around default or custom group averages
      - Optional BOLD task betas and structural atrophy

    The returned list can be inspected or mutated in Python before calling
    `synthesize_cohort(..., subject_specs=specs)`.
    """
    pop_cfg = population if population is not None else PopulationConfig(preset="default")
    groups = resolve_population_groups(pop_cfg)
    counts = _allocate_group_counts(groups, n_subjects=n_subjects)
    roi_idx = {name: i for i, name in enumerate(CANONICAL_BOLD_ROI_NAMES)}
    n_bold_rois = len(CANONICAL_BOLD_ROI_NAMES)
    default_fc = default_bold_baseline_fc_matrix()

    specs: list[SubjectSpec] = []
    subj_counter = 0
    for grp, grp_n in zip(groups, counts, strict=True):
        # Build group-mean BOLD FC matrix
        if grp.bold_fc_base_matrix is not None:
            grp_fc = np.asarray(grp.bold_fc_base_matrix, dtype=np.float64)
            if grp_fc.shape != (n_bold_rois, n_bold_rois):
                raise ValueError(
                    f"Group '{grp.name}' bold_fc_base_matrix has shape {grp_fc.shape}, "
                    f"expected ({n_bold_rois}, {n_bold_rois})."
                )
        else:
            grp_fc = default_fc.copy()

        tracked_edges: list[tuple[str, str]] = []
        for ek, delta_r in grp.bold_fc_edge_mean.items():
            a, b = parse_edge_key(ek)
            if a in roi_idx and b in roi_idx and a != b:
                ia, ib = roi_idx[a], roi_idx[b]
                grp_fc[ia, ib] = float(np.clip(grp_fc[ia, ib] + float(delta_r), -0.90, 0.90))
                grp_fc[ib, ia] = grp_fc[ia, ib]
                tracked_edges.append((a, b))
        grp_fc = nearest_correlation_matrix(grp_fc, min_eig=0.04)

        # Always track key representative edges for convenient manifest inspection
        for rep_a, rep_b in (("L_Putamen", "L_M1"), ("R_Putamen", "R_M1"), ("mPFC", "PCC")):
            if (rep_a, rep_b) not in tracked_edges:
                tracked_edges.append((rep_a, rep_b))

        for _ in range(grp_n):
            subj_counter += 1
            sub_id = f"sub-{subj_counter:03d}"
            seed = derive_seed(global_seed, f"pop_spec:{sub_id}:{grp.name}")
            rng = np.random.default_rng(seed)

            # Demographics & sex-conditioned global brain volume scale
            sex: BiologicalSex = "M" if float(rng.random()) < float(grp.sex_male_prob) else "F"
            age_raw = float(rng.normal(grp.age_mean, grp.age_sd)) if grp.age_sd > 0.0 else float(grp.age_mean)
            age = float(np.clip(age_raw, grp.age_range[0], grp.age_range[1]))
            age_decades = (age - float(grp.age_mean)) / 10.0

            if pop_cfg.reference_sex_volume_scaling:
                base_vol = float(grp.male_volume_scale if sex == "M" else grp.female_volume_scale)
            else:
                base_vol = 1.0
            vol_scale = float(
                np.clip(
                    base_vol + (float(rng.normal(0.0, grp.volume_scale_sd)) if grp.volume_scale_sd > 0 else 0.0),
                    0.70,
                    1.35,
                )
            )

            # Subject-level BOLD FC matrix (Fisher-z perturbation around group average)
            z_mat = np.arctanh(np.clip(grp_fc, -0.95, 0.95))
            if grp.bold_fc_edge_sd > 0.0 or grp.bold_fc_edge_sd_overrides or abs(grp.age_fc_slope_per_decade) > 1e-6:
                for i in range(n_bold_rois):
                    for j in range(i + 1, n_bold_rois):
                        ek1 = format_edge_key(CANONICAL_BOLD_ROI_NAMES[i], CANONICAL_BOLD_ROI_NAMES[j])
                        ek2 = format_edge_key(CANONICAL_BOLD_ROI_NAMES[j], CANONICAL_BOLD_ROI_NAMES[i])
                        sd_e = float(
                            grp.bold_fc_edge_sd_overrides.get(
                                ek1, grp.bold_fc_edge_sd_overrides.get(ek2, grp.bold_fc_edge_sd)
                            )
                        )
                        dz = float(rng.normal(0.0, sd_e)) if sd_e > 0.0 else 0.0
                        if abs(grp.age_fc_slope_per_decade) > 1e-6:
                            dz += float(grp.age_fc_slope_per_decade) * age_decades
                        z_mat[i, j] += dz
                        z_mat[j, i] = z_mat[i, j]
            subj_fc = nearest_correlation_matrix(np.tanh(z_mat), min_eig=0.03)

            edge_summary: dict[str, float] = {}
            for a, b in tracked_edges:
                edge_summary[format_edge_key(a, b)] = round(float(subj_fc[roi_idx[a], roi_idx[b]]), 4)

            # Subject-level BOLD task betas
            task_betas: dict[str, float] = {}
            for rname, b_mean in grp.bold_task_beta_mean.items():
                if rname not in roi_idx:
                    continue
                b_val = float(b_mean) + (
                    float(rng.normal(0.0, grp.bold_task_beta_sd)) if grp.bold_task_beta_sd > 0.0 else 0.0
                )
                task_betas[rname] = round(float(np.clip(b_val, -0.15, 0.15)), 5)

            # Subject-level DWI tract/deep-GM targets (absolute mean override or baseline + delta + SD)
            dwi_targets: dict[str, dict[str, float]] = {}
            for rname in CANONICAL_DWI_ROI_NAMES:
                base = CANONICAL_DWI_BASELINES[rname]
                fa_mu = float(grp.dwi_roi_fa_mean.get(rname, base["fa"])) + float(
                    grp.dwi_roi_delta_fa_mean.get(rname, 0.0)
                )
                md_mu = float(grp.dwi_roi_md_mean.get(rname, base["md"])) + float(
                    grp.dwi_roi_delta_md_mean.get(rname, 0.0)
                )
                fw_mu = float(grp.dwi_roi_fw_mean.get(rname, base["fw"])) + float(
                    grp.dwi_roi_delta_fw_mean.get(rname, 0.0)
                )
                fa_mu += float(grp.age_fa_slope_per_decade) * age_decades
                fw_mu += float(grp.age_fw_slope_per_decade) * age_decades

                fa_s = fa_mu + (float(rng.normal(0.0, grp.dwi_fa_sd)) if grp.dwi_fa_sd > 0.0 else 0.0)
                md_s = md_mu + (float(rng.normal(0.0, grp.dwi_md_sd)) if grp.dwi_md_sd > 0.0 else 0.0)
                fw_s = fw_mu + (float(rng.normal(0.0, grp.dwi_fw_sd)) if grp.dwi_fw_sd > 0.0 else 0.0)

                dwi_targets[rname] = {
                    "fa": round(float(np.clip(fa_s, 0.05, 0.92)), 4),
                    "md": round(float(np.clip(md_s, 0.25e-3, 2.5e-3)), 7),
                    "fw": round(float(np.clip(fw_s, 0.0, 0.85)), 4),
                }

            # Optional structural atrophy
            atrophy_cfg: AtrophyConfig | None = None
            if abs(grp.atrophy_gm_delta_pct_mean) > 1e-4 or grp.atrophy_gm_delta_pct_sd > 1e-4:
                gm_d = float(grp.atrophy_gm_delta_pct_mean) + (
                    float(rng.normal(0.0, grp.atrophy_gm_delta_pct_sd))
                    if grp.atrophy_gm_delta_pct_sd > 0.0
                    else 0.0
                )
                gm_d = float(np.clip(gm_d, -25.0, 5.0))
                if abs(gm_d) > 1e-3:
                    atrophy_cfg = AtrophyConfig(
                        target_gm_delta_pct=round(gm_d, 3),
                        pattern=grp.atrophy_pattern,
                    )

            subj_warp = (
                warp_config.model_copy(update={"global_volume_scale": round(vol_scale, 4)})
                if warp_config is not None
                else None
            )

            specs.append(
                SubjectSpec(
                    participant_id=sub_id,
                    seed=seed,
                    source_seed_index=(subj_counter - 1) % max(1, int(n_seeds)),
                    group=grp.name,
                    sex=sex,
                    age=round(age, 2),
                    global_volume_scale=round(vol_scale, 4),
                    warp=subj_warp,
                    bold_fc_matrix=[[round(float(x), 5) for x in row] for row in subj_fc.tolist()],
                    bold_fc_edges=edge_summary,
                    bold_task_betas=task_betas,
                    bold_task_design=grp.bold_task_design,
                    bold_block_period_sec=float(grp.bold_block_period_sec),
                    dwi_roi_targets=dwi_targets,
                    atrophy=atrophy_cfg,
                )
            )

    return specs


def save_subject_specs(specs: list[SubjectSpec], path: str | Path) -> Path:
    """Serialize a list of `SubjectSpec` records to JSON for deterministic replay."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = [s.model_dump(mode="json") for s in specs]
    out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out


def load_subject_specs(path: str | Path) -> list[SubjectSpec]:
    """Load serialized `SubjectSpec` records from JSON."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return [SubjectSpec.model_validate(item) for item in raw]


def subject_specs_to_dataframe(specs: list[SubjectSpec]) -> pd.DataFrame:
    """Convert `SubjectSpec` list into a flat summary DataFrame for inspection & analysis."""
    rows: list[dict[str, Any]] = []
    for s in specs:
        row: dict[str, Any] = {
            "participant_id": s.participant_id,
            "group": s.group,
            "sex": s.sex,
            "age": s.age,
            "global_volume_scale": s.global_volume_scale,
            "seed": s.seed,
        }
        for ek, val in s.bold_fc_edges.items():
            row[f"true_fc_{ek}"] = val
        for rname, bval in s.bold_task_betas.items():
            row[f"true_beta_{rname}"] = bval
        for rname, metrics in s.dwi_roi_targets.items():
            for mk, mv in metrics.items():
                row[f"true_dwi_{rname}_{mk}"] = mv
        for k, v in s.extra_metadata.items():
            row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)
