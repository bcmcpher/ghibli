"""Pre-fitted multimodal and clinical `Q_abs` presets and loaders."""

from __future__ import annotations

from typing import Any, Literal

from ghibli.iqm.quality.q_abs import ScannerInvariantQualityModel

# Pre-fitted T1w site-invariant Q_abs presets trained on 17-site ABIDE-I (n = 1,101,
# Esteban et al. 2017 expert human QC ratings, lambda_ridge=1.0, lambda_site=5.0).
# Default uses the physics-sign-constrained complementary log-log link (`cloglog`),
# eliminating upper-tail ceiling compression on modern 3T cohorts and collinearity sign flips.
DEFAULT_T1W_Q_ABS_PRESET: dict[str, Any] = {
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

# Mask-free clinical pathology-tolerant T1w Q_abs preset (excludes tissue-PVE/CJV
# features confounded by stroke cavities, WMH, and surgical resections; trained
# strictly on 17-site ABIDE-I with zero lesion scans seen during training).
DEFAULT_T1W_CLINICAL_Q_ABS_PRESET: dict[str, Any] = {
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

# Built-in BOLD Q_abs preset trained on 12-scanner SRPBS (n = 405, multi-axis external
# MRIQC QA targets, physics-sign-constrained cloglog, lambda_site = 15.0).
DEFAULT_BOLD_Q_ABS_PRESET: dict[str, Any] = {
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

# Built-in DWI Q_abs preset trained on 8-scanner ON-Harmony (n = 165, independent FSL
# eddy_qc QUAD targets, physics-sign-constrained cloglog, lambda_site = 1.0) paired with
# the deterministic physical `.bvec` flip invariant (`gradient_table_ratio` med=1.0, scale=0.10).
DEFAULT_DWI_Q_ABS_PRESET: dict[str, Any] = {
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


def load_default_t1w_q_abs_model(
    link: Literal["cloglog", "logit"] = "cloglog",
    *,
    clinical_lesion_robust: bool = False,
) -> ScannerInvariantQualityModel:
    """Return the built-in ABIDE-I 17-site pre-fitted T1w `Q_abs` model for single-scan inference."""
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
) -> ScannerInvariantQualityModel:
    """Dispatch the built-in `Q_abs` preset for `T1w`/`T2w`/`FLAIR`, `bold`, or `dwi`."""
    m = modality.strip().lower()
    if m == "bold":
        return load_default_bold_q_abs_model()
    if m == "dwi":
        return load_default_dwi_q_abs_model()
    return load_default_t1w_q_abs_model(link=link, clinical_lesion_robust=clinical_lesion_robust)


