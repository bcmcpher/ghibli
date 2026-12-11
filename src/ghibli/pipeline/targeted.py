"""Targeted & cohort-wide site + session defect assignment over clean BIDS cohorts.

Designed for the two-stage workflow:
  1. Synthesize (or stage) a clean multimodal BIDS cohort (`synthesize_cohort(...)`).
  2. Apply combinations of scanner site profiles and targeted or cohort-wide session
     defects (`DefectRule`s filtered by subject, group, modality, site, and/or deterministic
     random fraction), emitting a standard BIDS study + `manifest.tsv` that preserves
     `participants.tsv` covariates and 100% bit-exact `replay_scan()` reproducibility.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from ghibli.artifacts.registry import compatible_artifacts
from ghibli.config import (
    ArtifactSpec,
    BiologicalTransformConfig,
    Modality,
    NamingScheme,
    OutputConfig,
    SamplingPlanConfig,
    SimulationConfig,
    SiteNaming,
    SiteProfileConfig,
)
from ghibli.io.bids import BIDSScan, discover_bids_scans
from ghibli.pipeline.engine import SimulationResult, run_simulation_plan
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe, _assign_runs_and_acq, derive_seed

SiteAssignmentMode = Literal["round_robin", "first"]


def _norm_sub(sub: str) -> str:
    s = str(sub).strip()
    return s[4:] if s.startswith("sub-") else s


class DefectRule(BaseModel):
    """Declarative rule applying site overrides, session artifacts, or biology to matching scans.

    Any omitted (`None`) filter matches all scans—leaving all filters as `None` applies the
    rule across every scan in the cohort (filtered only by modality compatibility of each
    artifact). Multiple matching rules compose cleanly on the same scan.
    """

    name: str = "defect_rule"
    subjects: list[str] | None = None
    groups: list[str] | None = None
    modalities: list[Modality] | None = None
    sites: list[str] | None = None
    sessions: list[str] | None = None
    fraction: float = Field(default=1.0, gt=0.0, le=1.0)
    site: str | None = None
    artifacts: list[ArtifactSpec] = Field(default_factory=list)
    biology: BiologicalTransformConfig | None = None
    rotate_dwi_bvecs: bool = False


def _load_subject_groups(bids_dir: Path) -> dict[str, str]:
    part_path = bids_dir / "participants.tsv"
    if not part_path.exists():
        return {}
    df = pd.read_csv(part_path, sep="\t", dtype=str)
    if "participant_id" not in df.columns or "group" not in df.columns:
        return {}
    out: dict[str, str] = {}
    for _, row in df.iterrows():
        pid = row.get("participant_id")
        grp = row.get("group")
        if pd.notna(pid) and pd.notna(grp):
            out[_norm_sub(str(pid))] = str(grp).strip()
    return out


def _resolve_artifact_severity(spec: ArtifactSpec, rng: np.random.Generator) -> float:
    if spec.fixed_severity is not None:
        return round(float(spec.fixed_severity), 4)
    if spec.severity_range is not None:
        lo, hi = spec.severity_range
        return round(float(rng.uniform(lo, hi)), 4)
    return 0.50


def build_targeted_recipes(
    scans: list[BIDSScan],
    rules: list[DefectRule],
    sites: list[SiteProfileConfig] | None = None,
    site_assignment: SiteAssignmentMode | Mapping[str, str] = "round_robin",
    subject_groups: Mapping[str, str] | None = None,
    global_seed: int = 42,
    naming_scheme: NamingScheme = "blinded",
    site_naming: SiteNaming = "none",
    shuffle_run_order: bool = False,
) -> tuple[list[ScanRecipe], list[SiteProfileConfig]]:
    """Expand declarative `DefectRule`s into deterministic `ScanRecipe`s (1 per input scan)."""
    site_list = list(sites) if sites else [SiteProfileConfig(site_id="NativeSite", passthrough=True)]
    site_by_id: dict[str, SiteProfileConfig] = {s.site_id: s for s in site_list}

    # Normalize explicit per-subject site map if provided
    explicit_site_map: dict[str, str] | None = None
    if isinstance(site_assignment, Mapping):
        explicit_site_map = {_norm_sub(k): str(v) for k, v in site_assignment.items()}

    groups_map = {_norm_sub(k): str(v) for k, v in (subject_groups or {}).items()}
    unique_subjects = sorted({_norm_sub(s.subject) for s in scans})
    sub_idx_map = {sub: idx for idx, sub in enumerate(unique_subjects)}

    # Step 1: Initial subject-level site assignment
    scan_site_ids: list[str] = []
    for scan in scans:
        sub = _norm_sub(scan.subject)
        if explicit_site_map is not None and sub in explicit_site_map:
            sid = explicit_site_map[sub]
        elif site_assignment == "first":
            sid = site_list[0].site_id
        else:
            sid = site_list[sub_idx_map[sub] % len(site_list)].site_id
        if sid not in site_by_id:
            raise KeyError(f"Unknown site_id {sid!r}. Available: {sorted(site_by_id)}")
        scan_site_ids.append(sid)

    # Pre-select deterministic subject subsets for rules with `fraction < 1.0`
    rule_selected_subs: list[set[str] | None] = []
    for r_idx, rule in enumerate(rules):
        if rule.fraction >= 1.0:
            rule_selected_subs.append(None)
            continue
        # Candidate subjects matching the rule's subject/group/site filters
        sub_filter = {_norm_sub(s) for s in rule.subjects} if rule.subjects is not None else None
        grp_filter = set(rule.groups) if rule.groups is not None else None
        site_filter = set(rule.sites) if rule.sites is not None else None

        cand_subs: list[str] = []
        for sub in unique_subjects:
            if sub_filter is not None and sub not in sub_filter:
                continue
            if grp_filter is not None and groups_map.get(sub) not in grp_filter:
                continue
            if site_filter is not None:
                sub_sites = {
                    scan_site_ids[i]
                    for i, sc in enumerate(scans)
                    if _norm_sub(sc.subject) == sub
                }
                if not (sub_sites & site_filter):
                    continue
            cand_subs.append(sub)

        if not cand_subs:
            rule_selected_subs.append(set())
            continue
        k_pick = max(1, min(len(cand_subs), int(round(len(cand_subs) * float(rule.fraction)))))
        r_rng = np.random.default_rng(derive_seed(global_seed, f"targeted_frac:{r_idx}:{rule.name}"))
        chosen = r_rng.choice(len(cand_subs), size=k_pick, replace=False)
        rule_selected_subs.append({cand_subs[int(i)] for i in chosen})

    # Step 2: Compose matching rules onto every scan
    recipes: list[ScanRecipe] = []
    for s_idx, scan in enumerate(scans):
        sub = _norm_sub(scan.subject)
        ses = scan.session or ""
        grp = groups_map.get(sub, "")
        cur_site_id = scan_site_ids[s_idx]
        valid_arts = set(compatible_artifacts(scan.modality))

        # Keep composed artifacts keyed by artifact name (later rules override same artifact)
        art_map: dict[str, PlannedArtifact] = {}
        matched_rule_names: list[str] = []
        bio_cfg: BiologicalTransformConfig | None = None
        rot_bvecs = False

        for r_idx, rule in enumerate(rules):
            if rule.subjects is not None and sub not in {_norm_sub(x) for x in rule.subjects}:
                continue
            if rule.groups is not None and grp not in set(rule.groups):
                continue
            if rule.modalities is not None and scan.modality not in set(rule.modalities):
                continue
            if rule.sessions is not None and ses not in set(rule.sessions):
                continue
            if rule.sites is not None and cur_site_id not in set(rule.sites):
                continue
            sel_subs = rule_selected_subs[r_idx]
            if sel_subs is not None and sub not in sel_subs:
                continue

            matched = False
            if rule.site is not None:
                if rule.site not in site_by_id:
                    raise KeyError(
                        f"Rule '{rule.name}' references unknown site {rule.site!r}. "
                        f"Available: {sorted(site_by_id)}"
                    )
                cur_site_id = rule.site
                matched = True

            if rule.biology is not None:
                bio_cfg = rule.biology
                matched = True

            if rule.rotate_dwi_bvecs:
                rot_bvecs = True

            for a_idx, spec in enumerate(rule.artifacts):
                if spec.name not in valid_arts:
                    continue
                sev_rng = np.random.default_rng(
                    derive_seed(
                        global_seed,
                        f"targeted_sev:{r_idx}:{rule.name}:{sub}:{ses}:{scan.modality}:{a_idx}:{spec.name}",
                    )
                )
                sev = _resolve_artifact_severity(spec, sev_rng)
                art_map[spec.name] = PlannedArtifact(
                    name=spec.name,
                    severity=sev,
                    params=dict(spec.params),
                )
                matched = True

            if matched:
                matched_rule_names.append(rule.name)

        site_obj = site_by_id[cur_site_id]
        planned = list(art_map.values())
        scan_seed = derive_seed(
            global_seed,
            f"targeted_scan:{sub}:{ses}:{scan.modality}:{cur_site_id}:{','.join(matched_rule_names)}",
        )
        site_seed = derive_seed(global_seed, f"site:{cur_site_id}:{sub}:{ses}:{scan.modality}")
        max_sev = max((a.severity for a in planned), default=0.0)
        target_art = (
            "baseline"
            if not planned
            else (planned[0].name if len(planned) == 1 else "+".join(a.name for a in planned))
        )
        recipes.append(
            ScanRecipe(
                recipe_id=f"{sub}_{scan.modality}_{cur_site_id}",
                scan=scan,
                site=site_obj,
                artifacts=planned,
                seed=scan_seed,
                run_index=1,
                rotate_dwi_bvecs=rot_bvecs,
                trajectory_id="+".join(matched_rule_names) if matched_rule_names else "clean",
                target_artifact=target_art,
                replicate=1,
                dose_step=1 if planned else 0,
                dose_level=round(float(max_sev), 4),
                coupled_trajectory=False,
                site_seed=site_seed,
                biology=bio_cfg,
            )
        )

    tmp_cfg = SimulationConfig(
        global_seed=global_seed,
        sites=site_list,
        sampling=SamplingPlanConfig(shuffle_run_order=shuffle_run_order),
        output=OutputConfig(naming_scheme=naming_scheme, site_naming=site_naming),
    )
    ordered = _assign_runs_and_acq(recipes, tmp_cfg)
    return ordered, site_list


def apply_targeted_defects(
    bids_dir: str | Path,
    out_dir: str | Path,
    rules: list[DefectRule] | None = None,
    sites: list[SiteProfileConfig] | None = None,
    site_assignment: SiteAssignmentMode | Mapping[str, str] = "round_robin",
    modalities: list[Modality] | None = None,
    global_seed: int = 42,
    naming_scheme: NamingScheme = "blinded",
    site_naming: SiteNaming = "none",
    save_nifti: bool = True,
    extract_iqms: bool = False,
    workers: int = 1,
    device: str = "auto",
    preserve_participants_columns: bool = True,
) -> SimulationResult:
    """Apply targeted and/or cohort-wide site + session defect rules to a clean BIDS cohort.

    Executes through the standard 7-stage `run_simulation_plan()` engine so every scan is
    logged in `manifest.tsv` and bit-exact replayable via `replay_scan()`. Preserves input
    `participants.tsv` covariates (`group`, `sex`, `age`, etc.) alongside assigned `site_id`.
    """
    in_root = Path(bids_dir)
    eff_mods: list[Modality] = (
        list(modalities) if modalities is not None else ["T1w", "T2w", "FLAIR", "bold", "dwi"]
    )
    scans = discover_bids_scans(in_root, modalities=eff_mods)
    if not scans:
        raise ValueError(f"No matching BIDS scans found under {in_root} for {eff_mods}")

    subj_groups = _load_subject_groups(in_root)
    recipes, resolved_sites = build_targeted_recipes(
        scans=scans,
        rules=list(rules or []),
        sites=sites,
        site_assignment=site_assignment,
        subject_groups=subj_groups,
        global_seed=global_seed,
        naming_scheme=naming_scheme,
        site_naming=site_naming,
        shuffle_run_order=False,
    )

    sim_cfg = SimulationConfig(
        global_seed=global_seed,
        modalities=eff_mods,
        sites=resolved_sites,
        sampling=SamplingPlanConfig(shuffle_run_order=False),
        output=OutputConfig(
            save_nifti=save_nifti,
            extract_iqms=extract_iqms,
            naming_scheme=naming_scheme,
            site_naming=site_naming,
        ),
    )

    result = run_simulation_plan(
        bids_dir=in_root,
        config=sim_cfg,
        out_dir=out_dir,
        workers=workers,
        device=device,
        recipes_override=recipes,
    )

    # Preserve input participants.tsv covariates (group, sex, age, etc.) merged with site_id
    in_part = in_root / "participants.tsv"
    out_part = Path(out_dir) / "participants.tsv"
    if preserve_participants_columns and in_part.exists() and out_part.exists():
        df_in = pd.read_csv(in_part, sep="\t", dtype={"participant_id": str})
        df_out = pd.read_csv(out_part, sep="\t", dtype={"participant_id": str})
        extra_cols = [c for c in df_in.columns if c not in df_out.columns]
        if extra_cols:
            merged = df_out.merge(df_in[["participant_id", *extra_cols]], on="participant_id", how="left")
            merged.to_csv(out_part, sep="\t", index=False)

    return result
