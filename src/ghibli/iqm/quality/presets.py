"""Pre-fitted multimodal, lifespan, and clinical `Q_abs` presets, provenance, and loaders.

All built-in presets are registered in `Q_ABS_PRESET_REGISTRY` with explicit
training/reference-cohort provenance and intended target use cases so that
candidates can be compared transparently and refined before final release.
"""

from __future__ import annotations

from typing import Any, Literal

from ghibli.iqm.quality.q_abs import ScannerInvariantQualityModel

# ---------------------------------------------------------------------------
# T1w Presets (17-IQM standard family & 13-IQM mask-free clinical family)
# ---------------------------------------------------------------------------

# Promoted Default T1w Q_abs preset (`t1w_default`):
#   - Built on: 17-site ABIDE-I (n = 1,101, Esteban et al. 2017 expert QC ratings;
#     lambda_ridge=1.0, lambda_site=5.0) + unlabeled healthy lifespan IXI (n = 563,
#     ages 20–86, quadratic [age, age^2] biological-invariance penalty lambda_bio=25.0).
#   - Target: General-purpose cross-scanner & lifespan-balanced T1w usability QC.
#   - Benchmarks (13e): ABIDE 17-site LOSO AUC 0.7782, DS030 external E/A 0.7028,
#     MR-ART 1v3 0.9213, FastSurfer Euler r 0.9373, IXI 20–86 rho -0.033 (IXI >59 -0.073),
#     OASIS-2 CN -4.8 pts/dec, ds004392 PD -6.5 pts/dec, Stage 3A+WMH (n=315) rho -0.147.
DEFAULT_T1W_Q_ABS_PRESET: dict[str, Any] = {
    "name": "t1w_default",
    "modality": "T1w",
    "training_cohorts": "ABIDE-I (17 sites, n=1,101, expert human QC labels + Sigma_site)",
    "bio_ref_cohorts": "IXI healthy lifespan (3 sites, n=563, ages 20-86, unlabeled [age, age^2] Sigma_bio)",
    "target": "General-purpose cross-scanner & lifespan-balanced T1w usability QC (recommended default).",
    "benchmarks": {
        "abide_17site_loso_auc": 0.7782,
        "ds030_ext_auc_ea": 0.7028,
        "mrart_1v3_auc": 0.9213,
        "fastsurfer_euler_r": 0.9373,
        "ixi_20_86_age_rho": -0.0332,
        "oasis2_cn_pts_per_decade": -4.77,
        "ds004392_pd_pts_per_decade": -6.53,
        "stage3a_wmh_n315_vol_rho": -0.1470,
    },
    "feature_names": [
        "cnr",
        "cjv",
        "wm2max",
        "gsr_x",
        "gsr_y",
        "rpve_wm",
        "rpve_gm",
        "rpve_csf",
        "cat_ncr",
        "cat_icr",
        "laplacian_var",
        "tenengrad",
        "intensity_clip_fraction",
        "gibbs_ringing_index",
        "edge_clip_fraction",
        "high_freq_energy_ratio",
        "kspace_spike_ratio",
    ],
    "med": [
        2.21967,
        0.54013,
        0.5042,
        0.17727,
        0.06603,
        0.39551,
        0.40105,
        0.99599,
        0.08964,
        0.24728,
        0.118146,
        0.013567,
        0.0,
        1.2186,
        0.0,
        0.022429,
        79.6062,
    ],
    "scale": [
        0.304274,
        0.065056,
        0.089935,
        0.10519,
        0.052736,
        0.055064,
        0.085383,
        0.278165,
        0.028125,
        0.113271,
        0.05206,
        0.00411,
        2e-06,
        0.168275,
        1.0,
        0.008366,
        25.377812,
    ],
    "weights": [
        0.0,
        0.046127,
        -0.187828,
        0.0,
        0.005342,
        0.414671,
        0.090675,
        0.140753,
        0.0,
        0.0,
        -0.175492,
        -0.063875,
        0.208661,
        0.204563,
        0.0,
        0.0,
        0.059197,
    ],
    "bias": -1.055716,
    "link": "cloglog",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 5.0,
    "lambda_bio": 25.0,
}

# Lifespan-linear T1w Q_abs preset (`t1w_lifespan_linear`):
#   - Built on: 17-site ABIDE-I (n = 1,101) + unlabeled IXI (n = 563, linear [age], lambda_bio=25.0).
#   - Target: High-motion-sensitivity lifespan compromise (retains MR-ART 1v3 > 0.95 while
#     flattening linear healthy-adult age drift across ages 20–86).
T1W_LIFESPAN_LINEAR_Q_ABS_PRESET: dict[str, Any] = {
    "name": "t1w_lifespan_linear",
    "modality": "T1w",
    "training_cohorts": "ABIDE-I (17 sites, n=1,101, expert human QC labels + Sigma_site)",
    "bio_ref_cohorts": "IXI healthy lifespan (3 sites, n=563, ages 20-86, unlabeled linear [age] Sigma_bio)",
    "target": "High-motion-sensitivity lifespan T1w QC retaining MR-ART 1v3 > 0.95 with flat linear age drift.",
    "benchmarks": {
        "abide_17site_loso_auc": 0.7763,
        "ds030_ext_auc_ea": 0.7058,
        "mrart_1v3_auc": 0.9512,
        "fastsurfer_euler_r": 0.9392,
        "ixi_20_86_age_rho": -0.0504,
        "oasis2_cn_pts_per_decade": -6.00,
        "ds004392_pd_pts_per_decade": -8.10,
        "stage3a_wmh_n315_vol_rho": -0.2010,
    },
    "feature_names": DEFAULT_T1W_Q_ABS_PRESET["feature_names"],
    "med": DEFAULT_T1W_Q_ABS_PRESET["med"],
    "scale": DEFAULT_T1W_Q_ABS_PRESET["scale"],
    "weights": [
        0.0,
        0.115227,
        -0.188569,
        0.0,
        0.042748,
        0.420731,
        0.043301,
        0.087033,
        0.0,
        0.0,
        -0.194653,
        -0.056833,
        0.204644,
        0.141459,
        0.0,
        0.0,
        0.045267,
    ],
    "bias": -1.045137,
    "link": "cloglog",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 5.0,
    "lambda_bio": 25.0,
}

# Motion-sensitive ABIDE-only T1w Q_abs preset (`t1w_motion_sensitive`):
#   - Built on: 17-site ABIDE-I (n = 1,101, lambda_site=5.0, lambda_bio=0.0, signed cloglog).
#   - Target: Maximum T1w head-motion & pediatric/young-adult sensitivity (MR-ART 1v3 = 0.960)
#     when cohort age span is narrow and late-life aging invariance is not required.
T1W_MOTION_SENSITIVE_Q_ABS_PRESET: dict[str, Any] = {
    "name": "t1w_motion_sensitive",
    "modality": "T1w",
    "training_cohorts": "ABIDE-I (17 sites, n=1,101, expert human QC labels + Sigma_site)",
    "bio_ref_cohorts": "None (lambda_bio=0.0)",
    "target": "Maximum T1w head-motion sensitivity for narrow-age / pediatric / young-adult cohorts.",
    "benchmarks": {
        "abide_17site_loso_auc": 0.7715,
        "ds030_ext_auc_ea": 0.7120,
        "mrart_1v3_auc": 0.9603,
        "fastsurfer_euler_r": 0.9125,
        "ixi_20_86_age_rho": -0.2180,
        "oasis2_cn_pts_per_decade": -7.50,
        "ds004392_pd_pts_per_decade": -11.00,
        "stage3a_wmh_n315_vol_rho": -0.2520,
    },
    "feature_names": DEFAULT_T1W_Q_ABS_PRESET["feature_names"],
    "med": DEFAULT_T1W_Q_ABS_PRESET["med"],
    "scale": DEFAULT_T1W_Q_ABS_PRESET["scale"],
    "weights": [
        0.0,
        0.145935,
        -0.196282,
        0.0,
        0.035261,
        0.409178,
        0.063255,
        0.079472,
        0.0,
        0.0,
        -0.187093,
        -0.018338,
        0.20522,
        0.093898,
        0.0,
        0.0,
        0.065553,
    ],
    "bias": -1.089848,
    "link": "cloglog",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 5.0,
    "lambda_bio": 0.0,
}

# Promoted Mask-Free Clinical & Aging-Invariant T1w Q_abs preset (`t1w_clinical`):
#   - Built on: 17-site ABIDE-I (n = 1,101; zero lesion scans seen during training; excludes
#     tissue-PVE/CJV features confounded by stroke, WMH, tumors, and resections) + unlabeled
#     IXI healthy lifespan (n = 563, ages 20–86, [age, age^2] lambda_bio=25.0).
#   - Target: Mask-free clinical, neurodegenerative, Parkinson's Disease, and aging cohorts
#     (ADNI, PPMI, stroke, WMH, tumor, surgical resection). Strictly Pareto-dominates the
#     prior ABIDE-only clinical preset on ABIDE, DS030, FastSurfer, OASIS-2 CN, PD, and WMH.
DEFAULT_T1W_CLINICAL_Q_ABS_PRESET: dict[str, Any] = {
    "name": "t1w_clinical",
    "modality": "T1w",
    "training_cohorts": "ABIDE-I (17 sites, n=1,101, 13 mask-free features excluding rpve_*/cjv; zero lesions seen)",
    "bio_ref_cohorts": "IXI healthy lifespan (3 sites, n=563, ages 20-86, unlabeled [age, age^2] Sigma_bio)",
    "target": "Mask-free clinical, aging, Parkinson's/Alzheimer's (PPMI/ADNI), and focal/WMH lesion T1w QC.",
    "benchmarks": {
        "abide_17site_loso_auc": 0.7242,
        "ds030_ext_auc_ea": 0.7001,
        "mrart_1v3_auc": 0.8752,
        "fastsurfer_euler_r": 0.6760,
        "ixi_20_86_age_rho": -0.1740,
        "oasis2_cn_pts_per_decade": -1.10,
        "ds004392_pd_pts_per_decade": -3.80,
        "wmh_170_vol_rho": -0.0700,
        "stage3a_wmh_n315_vol_rho": 0.0410,
    },
    "feature_names": [
        "cnr",
        "wm2max",
        "gsr_x",
        "gsr_y",
        "cat_ncr",
        "cat_icr",
        "laplacian_var",
        "tenengrad",
        "intensity_clip_fraction",
        "gibbs_ringing_index",
        "edge_clip_fraction",
        "high_freq_energy_ratio",
        "kspace_spike_ratio",
    ],
    "med": [
        2.21967,
        0.5042,
        0.17727,
        0.06603,
        0.08964,
        0.24728,
        0.118146,
        0.013567,
        0.0,
        1.2186,
        0.0,
        0.022429,
        79.6062,
    ],
    "scale": [
        0.304274,
        0.089935,
        0.10519,
        0.052736,
        0.028125,
        0.113271,
        0.05206,
        0.00411,
        2e-06,
        0.168275,
        1.0,
        0.008366,
        25.377812,
    ],
    "weights": [
        -0.230792,
        -0.420659,
        0.006704,
        0.0,
        0.0,
        0.010668,
        -0.064617,
        -0.114763,
        0.314784,
        0.142809,
        0.0,
        0.092282,
        0.0,
    ],
    "bias": -0.84365,
    "link": "cloglog",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 5.0,
    "lambda_bio": 25.0,
}

# ABIDE-only mask-free clinical comparator (`t1w_clinical_abide_only`):
#   - Built on: 17-site ABIDE-I (n = 1,101, 13 mask-free features, lambda_bio=0.0).
#   - Target: Pre-IXI baseline mask-free clinical lesion comparator (13b / 13c reference).
T1W_CLINICAL_ABIDE_ONLY_Q_ABS_PRESET: dict[str, Any] = {
    "name": "t1w_clinical_abide_only",
    "modality": "T1w",
    "training_cohorts": "ABIDE-I (17 sites, n=1,101, 13 mask-free features excluding rpve_*/cjv; zero lesions seen)",
    "bio_ref_cohorts": "None (lambda_bio=0.0)",
    "target": "Baseline mask-free clinical lesion-robust comparator prior to IXI aging-invariance penalty.",
    "benchmarks": {
        "abide_17site_loso_auc": 0.7167,
        "ds030_ext_auc_ea": 0.6942,
        "mrart_1v3_auc": 0.8874,
        "fastsurfer_euler_r": 0.6060,
        "oasis2_cn_pts_per_decade": -2.70,
        "wmh_170_vol_rho": -0.1120,
        "stage3a_wmh_n315_vol_rho": 0.0070,
    },
    "feature_names": DEFAULT_T1W_CLINICAL_Q_ABS_PRESET["feature_names"],
    "med": DEFAULT_T1W_CLINICAL_Q_ABS_PRESET["med"],
    "scale": DEFAULT_T1W_CLINICAL_Q_ABS_PRESET["scale"],
    "weights": [
        -0.28362,
        -0.42656,
        0.027299,
        0.0,
        0.0,
        0.0,
        -0.113671,
        -0.01155,
        0.27352,
        0.08713,
        0.0,
        0.062989,
        0.0,
    ],
    "bias": -0.845038,
    "link": "cloglog",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 5.0,
    "lambda_bio": 0.0,
}

# ---------------------------------------------------------------------------
# Multimodal Presets (BOLD fMRI & DWI)
# ---------------------------------------------------------------------------

# Built-in BOLD Q_abs preset (`bold_default`):
#   - Built on: 12-scanner SRPBS (n = 405, multi-axis external MRIQC QA targets,
#     physics-sign-constrained cloglog, lambda_site = 15.0).
#   - Target: Zero-shot cross-scanner BOLD fMRI motion, ghosting, and spike/drift QC.
DEFAULT_BOLD_Q_ABS_PRESET: dict[str, Any] = {
    "name": "bold_default",
    "modality": "bold",
    "training_cohorts": "SRPBS (12 scanners, n=405, multi-axis external MRIQC QA targets + Sigma_site)",
    "bio_ref_cohorts": "None (BOLD Q_abs empirically age-invariant: ds004392 rho=-0.083, ds000245 rho=-0.002)",
    "target": "Zero-shot cross-scanner resting/task BOLD fMRI motion, ghosting, and temporal artifact QC.",
    "benchmarks": {
        "srpbs_12site_loso_auc": 0.8677,
        "fmriprep_all_corrupted_auc": 0.8646,
        "fmriprep_motion4d_auc": 1.0,
        "on_harmony_site_eta2": 0.304,
    },
    "feature_names": [
        "fd_mean",
        "fd_max",
        "fd_perc",
        "dvars_std",
        "gcor",
        "fd_dvars_corr",
        "gsr_x",
        "gsr_y",
        "global_signal_cv",
        "aqi",
        "aor",
        "edge_clip_fraction",
    ],
    "med": [
        0.06515,
        0.19555,
        0.0,
        1.09378,
        0.037911,
        0.65191,
        -0.00565,
        0.02945,
        0.004429,
        0.00633,
        0.001358,
        0.00181,
    ],
    "scale": [
        0.01573,
        0.066495,
        0.783029,
        0.04264,
        0.02061,
        0.100491,
        0.004907,
        0.008718,
        0.001354,
        0.002448,
        0.000679,
        0.000667,
    ],
    "weights": [
        0.075001,
        0.111012,
        0.353092,
        0.196795,
        0.101165,
        0.0,
        0.011429,
        0.125411,
        0.0,
        0.112361,
        0.123453,
        0.031242,
    ],
    "bias": -1.550178,
    "link": "cloglog",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 15.0,
    "lambda_bio": 0.0,
}

# Built-in DWI Q_abs preset (`dwi_default`):
#   - Built on: 8-scanner ON-Harmony (n = 165, independent FSL eddy_qc QUAD targets,
#     physics-sign-constrained cloglog, lambda_site = 1.0) + deterministic `.bvec` flip
#     physical invariant (`gradient_table_ratio` med=1.0, scale=0.10).
#   - Target: Zero-shot cross-scanner DWI motion, slice-dropout, and `.bvec` axis-flip QC.
DEFAULT_DWI_Q_ABS_PRESET: dict[str, Any] = {
    "name": "dwi_default",
    "modality": "dwi",
    "training_cohorts": "ON-Harmony (8 scanners, n=165, FSL eddy_qc QUAD targets + Sigma_site) + .bvec invariant",
    "bio_ref_cohorts": "None",
    "target": "Zero-shot cross-scanner DWI motion, slice-dropout, eddy, and .bvec axis-flip QC.",
    "benchmarks": {
        "on_harmony_8site_loso_auc": 0.6585,
        "spins_qsiprep_fd_rho": -0.798,
        "spins_bvec_flip_auc": 1.0,
    },
    "feature_names": [
        "raw_neighbor_corr",
        "raw_coherence_index",
        "raw_num_bad_slices",
        "interleaved_slice_ratio",
        "gradient_table_ratio",
        "fixel_coherence",
        "fa_degenerate_ppm",
        "b0_drift_pct",
        "mppca_rank_ratio",
        "spikes_ppm",
        "gsr_x_b0",
        "gsr_y_b0",
        "mean_fd",
        "max_fd",
    ],
    "med": [
        0.89171,
        0.73528,
        0.0,
        0.009571,
        1.0,
        0.74645,
        3701.12,
        0.65539,
        0.42453,
        400.7,
        -0.02184,
        0.01325,
        0.30921,
        1.00769,
    ],
    "scale": [
        0.045219,
        0.007695,
        4.763658,
        0.004798,
        0.1,
        0.031579,
        2669.984688,
        0.425714,
        0.325831,
        349.196778,
        0.006998,
        0.012617,
        0.123367,
        0.446203,
    ],
    "weights": [
        -0.008205,
        0.0,
        0.072355,
        0.0,
        0.5,
        0.0,
        0.006667,
        0.053398,
        0.0,
        0.011696,
        0.009809,
        0.112677,
        0.08904,
        0.137341,
    ],
    "bias": -0.854409,
    "link": "cloglog",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 1.0,
    "lambda_bio": 0.0,
}

# Legacy symmetric logistic (`logit`) ABIDE-I preset preserved for exact reproducibility.
LEGACY_T1W_Q_ABS_PRESET_LOGIT: dict[str, Any] = {
    "name": "t1w_legacy_logit",
    "modality": "T1w",
    "training_cohorts": "ABIDE-I (17 sites, n=1,101, unconstrained symmetric logit link + Sigma_site)",
    "bio_ref_cohorts": "None (lambda_bio=0.0)",
    "target": "Legacy pre-V1.1 symmetric logistic T1w comparator preserved for backward reproducibility.",
    "feature_names": DEFAULT_T1W_Q_ABS_PRESET["feature_names"],
    "med": DEFAULT_T1W_Q_ABS_PRESET["med"],
    "scale": DEFAULT_T1W_Q_ABS_PRESET["scale"],
    "weights": [
        0.047183,
        0.372265,
        -0.316464,
        0.034046,
        0.059674,
        0.726039,
        0.109756,
        0.093879,
        -0.262585,
        -0.072148,
        -0.135954,
        -0.144068,
        0.289995,
        0.090265,
        0.0,
        -0.022675,
        0.085419,
    ],
    "bias": -0.989856,
    "link": "logit",
    "clip_z": 6.0,
    "lambda_ridge": 1.0,
    "lambda_site": 5.0,
    "lambda_bio": 0.0,
}

# Canonical registry of all built-in Q_abs presets (refined prior to release).
Q_ABS_PRESET_REGISTRY: dict[str, dict[str, Any]] = {
    "t1w_default": DEFAULT_T1W_Q_ABS_PRESET,
    "t1w_lifespan_linear": T1W_LIFESPAN_LINEAR_Q_ABS_PRESET,
    "t1w_motion_sensitive": T1W_MOTION_SENSITIVE_Q_ABS_PRESET,
    "t1w_clinical": DEFAULT_T1W_CLINICAL_Q_ABS_PRESET,
    "t1w_clinical_abide_only": T1W_CLINICAL_ABIDE_ONLY_Q_ABS_PRESET,
    "t1w_legacy_logit": LEGACY_T1W_Q_ABS_PRESET_LOGIT,
    "bold_default": DEFAULT_BOLD_Q_ABS_PRESET,
    "dwi_default": DEFAULT_DWI_Q_ABS_PRESET,
}


def list_q_abs_presets() -> list[dict[str, Any]]:
    """Return structured provenance summaries for all built-in `Q_abs` presets."""
    rows: list[dict[str, Any]] = []
    for name, p in Q_ABS_PRESET_REGISTRY.items():
        rows.append(
            {
                "name": name,
                "modality": str(p.get("modality", "T1w")),
                "n_features": len(p["feature_names"]),
                "link": str(p.get("link", "cloglog")),
                "lambda_site": float(p.get("lambda_site", 0.0)),
                "lambda_bio": float(p.get("lambda_bio", 0.0)),
                "training_cohorts": str(p.get("training_cohorts", "")),
                "bio_ref_cohorts": str(p.get("bio_ref_cohorts", "")),
                "target": str(p.get("target", "")),
            }
        )
    return rows


def load_q_abs_preset(name: str) -> ScannerInvariantQualityModel:
    """Load any registered built-in `Q_abs` preset by name (see `list_q_abs_presets()`)."""
    key = name.strip().lower()
    if key not in Q_ABS_PRESET_REGISTRY:
        valid = ", ".join(sorted(Q_ABS_PRESET_REGISTRY))
        raise ValueError(f"Unknown Q_abs preset '{name}'. Available presets: {valid}")
    return ScannerInvariantQualityModel.from_preset_dict(Q_ABS_PRESET_REGISTRY[key])


def load_default_t1w_q_abs_model(
    link: Literal["cloglog", "logit"] = "cloglog",
    *,
    clinical_lesion_robust: bool = False,
    preset_name: str | None = None,
) -> ScannerInvariantQualityModel:
    """Return a built-in pre-fitted T1w `Q_abs` model for single-scan inference."""
    if preset_name is not None:
        return load_q_abs_preset(preset_name)
    if clinical_lesion_robust:
        return ScannerInvariantQualityModel.from_preset_dict(DEFAULT_T1W_CLINICAL_Q_ABS_PRESET)
    preset = DEFAULT_T1W_Q_ABS_PRESET if link == "cloglog" else LEGACY_T1W_Q_ABS_PRESET_LOGIT
    return ScannerInvariantQualityModel.from_preset_dict(preset)


def load_default_bold_q_abs_model() -> ScannerInvariantQualityModel:
    """Return the built-in SRPBS 12-scanner pre-fitted BOLD `Q_abs` model."""
    return ScannerInvariantQualityModel.from_preset_dict(DEFAULT_BOLD_Q_ABS_PRESET)


def load_default_dwi_q_abs_model() -> ScannerInvariantQualityModel:
    """Return the built-in ON-Harmony 8-scanner pre-fitted DWI `Q_abs` model."""
    return ScannerInvariantQualityModel.from_preset_dict(DEFAULT_DWI_Q_ABS_PRESET)


def load_default_q_abs_model(
    modality: str = "T1w",
    *,
    clinical_lesion_robust: bool = False,
    link: Literal["cloglog", "logit"] = "cloglog",
    preset_name: str | None = None,
) -> ScannerInvariantQualityModel:
    """Dispatch the built-in `Q_abs` preset for `T1w`/`T2w`/`FLAIR`, `bold`, or `dwi`."""
    m = modality.strip().lower()
    if preset_name is not None:
        p = Q_ABS_PRESET_REGISTRY.get(preset_name.strip().lower())
        if p is None:
            return load_q_abs_preset(preset_name)
        p_mod = str(p.get("modality", "T1w")).strip().lower()
        # Apply named preset to its matching modality (allowing T1w presets on T2w/FLAIR),
        # while still auto-dispatching other modalities in mixed tables cleanly.
        if p_mod == m or (p_mod == "t1w" and m in {"t1w", "t2w", "flair"}):
            return ScannerInvariantQualityModel.from_preset_dict(p)
    if m == "bold":
        return load_default_bold_q_abs_model()
    if m == "dwi":
        return load_default_dwi_q_abs_model()
    return load_default_t1w_q_abs_model(link=link, clinical_lesion_robust=clinical_lesion_robust)
