"""Dual-index scanner-invariant quality estimation (Q_abs + Q_rel).

Decouples MRI scan quality into two complementary, mathematically orthogonal indices:

1. `Q_abs` in [0, 100] (`ScannerInvariantQualityModel`, single-scan inference):
   Absolute scanner-agnostic usability score built strictly from self-normalized /
   dimensionless Tier-1 IQMs and trained with a convex between-site variance penalty
   `w^T Sigma_between_site w` (plus optional biological-covariate invariance penalty
   `w^T Sigma_bio w`) computed on clean multi-site reference scans. Also exposes
   signed usability log-odds `z_abs` (positive = cleaner, 0 = 50% boundary).

2. `Q_rel` (`SiteRelativeQualityCalibrator`, requires n >= 8-15 scans per site):
   Site- and arbitrary-covariate-calibrated anomaly estimator (`covar_cols` may be
   any user-supplied numeric covariates such as age, sex, eTIV, lesion volume, etc.).
   Returns statistically native scales with zero ad-hoc warping:
     - `q_rel_pct` in [0, 100] (Option A default): exact chi-squared survival
       percentile `100 * (1 - F_{chi2_p}(D^2))` of the Ledoit-Wolf Mahalanobis
       distance (higher = more typical of the site; `< 5` = 95th-percentile outlier).
     - `z_rel` (Option B): signed directional within-site quality Z-score (`0` = site
       median, negative = degraded relative to site norm, positive = cleaner).
     - `q_rel_mag`: normalized radial Mahalanobis distance `sqrt(D^2 / p)`.
     - `top3_culprits`: top-3 IQMs driving each scan's within-site anomaly score, plus
       full per-IQM residualized Z-scores and exact Mahalanobis contributions when
       `return_components=True`.

Together `(Q_abs, Q_rel_pct)` (default Option A) or `(z_abs, z_rel)` (Option B) divide
the 2D quality plane into 4 interpretable clinical quadrants with top-right = clean pass:
  - `pass_clean`: high absolute usability, typical for the scanner
  - `transient_artifact`: low absolute usability AND anomalous for the scanner
  - `whole_site_degradation`: low absolute usability YET typical for the scanner
    (systemic bad coil/protocol — invisible to within-site scaling or harmonized IQMs!)
  - `subtle_site_outlier`: acceptable absolute usability but anomalous for a high-end scanner
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import chi2
from scipy.stats import t as t_dist
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

_LOG_LN2: float = float(np.log(np.log(2.0)))

# Physics-informed Tier-1 self-normalized / dimensionless IQMs per modality
T1W_TIER1_SELF_NORMALIZED: tuple[str, ...] = (
    "cjv",
    "cnr",
    "cat_ncr",
    "cat_icr",
    "rpve_wm",
    "rpve_gm",
    "rpve_csf",
    "wm2max",
    "gibbs_ringing_index",
    "laplacian_var",
    "tenengrad",
    "high_freq_energy_ratio",
    "edge_clip_fraction",
    "intensity_clip_fraction",
    "kspace_spike_ratio",
    "gsr_x",
    "gsr_y",
)

T1W_TIER2_SCANNER_COUPLED: tuple[str, ...] = (
    "snr_total",
    "snr_wm",
    "snr_gm",
    "snr_csf",
    "snrd_total",
    "efc",
    "fber",
    "qi1",
    "qi2",
    "inu_med",
    "inu_range",
    "fwhm_avg",
    "fwhm_x",
    "fwhm_y",
    "fwhm_z",
    "cat_res",
    "anterior_inferior_zero_ratio",
    "summary_fg_mean",
    "summary_fg_stdv",
    "summary_fg_p95",
    "summary_bg_mean",
    "summary_bg_stdv",
    "summary_bg_p95",
    "summary_wm_mean",
    "summary_gm_mean",
    "summary_csf_mean",
)

BOLD_TIER1_SELF_NORMALIZED: tuple[str, ...] = (
    "fd_mean",
    "fd_max",
    "fd_perc",
    "dvars_std",
    "dvars_vstd",
    "gcor",
    "fd_dvars_corr",
    "gsr_x",
    "gsr_y",
    "temporal_drift_slope",
    "global_signal_cv",
    "aqi",
    "aor",
    "edge_clip_fraction",
)

DWI_TIER1_SELF_NORMALIZED: tuple[str, ...] = (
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
    # Legacy aliases preserved for backward compatibility
    "signal_dropout_fraction",
    "b0_drift_slope",
    "ndc_shell_consistency",
    "edge_clip_fraction",
)

# Directional sign for raw IQMs (+1 = higher means WORSE quality / more artifact, -1 = higher means BETTER)
ARTIFACT_DIRECTION: dict[str, int] = {
    # Structural T1w/T2w/FLAIR
    "cjv": +1,
    "cnr": -1,
    "cat_ncr": +1,
    "cat_icr": +1,
    "rpve_wm": +1,
    "rpve_gm": +1,
    "rpve_csf": +1,
    "wm2max": -1,
    "gibbs_ringing_index": +1,
    "laplacian_var": -1,
    "tenengrad": -1,
    "high_freq_energy_ratio": +1,
    "edge_clip_fraction": +1,
    "intensity_clip_fraction": +1,
    "kspace_spike_ratio": +1,
    "gsr_x": +1,
    "gsr_y": +1,
    "snr_total": -1,
    "snr_wm": -1,
    "snr_gm": -1,
    "snr_csf": -1,
    "snrd_total": -1,
    "efc": +1,
    "fber": -1,
    "qi1": +1,
    "qi2": +1,
    "inu_range": +1,
    "fwhm_avg": +1,
    # Functional BOLD
    "fd_mean": +1,
    "fd_max": +1,
    "fd_perc": +1,
    "dvars_std": +1,
    "dvars_nstd": +1,
    "dvars_vstd": +1,
    "tsnr": -1,
    "sfnr": -1,
    "gcor": +1,
    "fd_dvars_corr": +1,
    "temporal_drift_slope": +1,
    "global_signal_cv": +1,
    "aqi": +1,
    "aor": +1,
    # Diffusion DWI
    "gradient_table_ratio": +1,
    "raw_neighbor_corr": -1,
    "raw_coherence_index": -1,
    "raw_num_bad_slices": +1,
    "interleaved_slice_ratio": +1,
    "signal_dropout_fraction": +1,
    "fixel_coherence": -1,
    "fa_degenerate_ppm": +1,
    "b0_drift_pct": +1,
    "b0_drift_slope": +1,
    "mppca_rank_ratio": +1,
    "spikes_ppm": +1,
    "gsr_x_b0": +1,
    "gsr_y_b0": +1,
    "mean_fd": +1,
    "max_fd": +1,
    "raw_b0_snr": -1,
    "snr_shell_high": -1,
}

# Backward-compatible alias
T1W_ARTIFACT_DIRECTION = ARTIFACT_DIRECTION


def strip_iqm_prefix(col: str) -> str:
    """Remove standard `iqm_` or `ghibli_` prefix from a feature column name."""
    if col.startswith("iqm_"):
        return col[4:]
    if col.startswith("ghibli_"):
        return col[7:]
    return col


def select_tier1_columns(
    columns: list[str],
    modality: Literal["T1w", "T2w", "FLAIR", "bold", "dwi"] = "T1w",
) -> list[str]:
    """Filter a list of dataframe columns to Tier-1 self-normalized IQMs for a modality."""
    if modality == "bold":
        tier1_set = set(BOLD_TIER1_SELF_NORMALIZED)
    elif modality == "dwi":
        tier1_set = set(DWI_TIER1_SELF_NORMALIZED)
    else:
        tier1_set = set(T1W_TIER1_SELF_NORMALIZED)
    return [c for c in columns if strip_iqm_prefix(c) in tier1_set]


def _robust_standardize_fit(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit median and MAD-based robust scale (falling back to SD if MAD == 0)."""
    med = np.nanmedian(X, axis=0)
    mad = np.nanmedian(np.abs(X - med), axis=0) * 1.4826
    sd = np.nanstd(X, axis=0)
    scale = np.where(mad > 1e-8, mad, np.where(sd > 1e-8, sd, 1.0))
    return med, scale


def _robust_standardize_transform(
    X: np.ndarray,
    med: np.ndarray,
    scale: np.ndarray,
    clip_z: float = 6.0,
) -> np.ndarray:
    """Apply robust standardization with median imputation and outlier winsorization."""
    Xc = np.array(X, dtype=np.float64, copy=True)
    bad = ~np.isfinite(Xc)
    if bad.any():
        row_idx, col_idx = np.where(bad)
        Xc[row_idx, col_idx] = med[col_idx]
    Z = (Xc - med) / scale
    return np.asarray(np.clip(Z, -clip_z, clip_z), dtype=np.float64)


def compute_between_site_covariance(Z: np.ndarray, sites: np.ndarray) -> np.ndarray:
    """Compute sample-weighted between-site covariance matrix across clean multi-site scans."""
    p = Z.shape[1]
    sigma_b = np.zeros((p, p), dtype=np.float64)
    if len(Z) < 2:
        return sigma_b
    grand_mean = np.mean(Z, axis=0)
    total_n = float(len(Z))
    for s in np.unique(sites):
        m = sites == s
        n_s = int(m.sum())
        if n_s < 2:
            continue
        diff = np.mean(Z[m], axis=0) - grand_mean
        sigma_b += (n_s / total_n) * np.outer(diff, diff)
    return sigma_b


def compute_covariate_covariance(Z: np.ndarray, covars: np.ndarray) -> np.ndarray:
    """Compute covariance of the component of Z linearly explained by biological covariates."""
    p = Z.shape[1]
    if covars.ndim == 1:
        covars = covars[:, None]
    mask = np.all(np.isfinite(covars), axis=1)
    if mask.sum() < max(10, covars.shape[1] + 2):
        return np.zeros((p, p), dtype=np.float64)
    C = covars[mask].astype(np.float64)
    C = (C - C.mean(axis=0)) / (C.std(axis=0) + 1e-8)
    Zm = Z[mask] - Z[mask].mean(axis=0)
    coef, _, _, _ = np.linalg.lstsq(C, Zm, rcond=None)
    Z_bio = C @ coef
    return np.asarray((Z_bio.T @ Z_bio) / float(len(Zm)), dtype=np.float64)


@dataclass
class ScannerInvariantQualityModel:
    """Convex site-invariant absolute usability index `Q_abs` in [0, 100] (and signed `z_abs`).

    Minimizes class-balanced negative log-likelihood predicting scan failure (`y = 1`) plus:
      - L2 ridge regularization: `0.5 * lambda_ridge * ||w||^2`
      - Clean between-site variance penalty: `0.5 * lambda_site * w^T Sigma_site w`
      - Optional biological covariate penalty: `0.5 * lambda_bio * w^T Sigma_bio w`

    Supports two convex link functions:
      - `link="cloglog"` *(default)*: Complementary log-log link on failure risk
        `P(fail) = 1 - exp(-exp(eta))`, `Q_abs = 100 * exp(-exp(eta))`. Explicitly models
        console-screened left-skewed MRI quality distributions (most scans pass, rare
        artifacts fail), reducing upper-tail ceiling compression on modern 3T cohorts and
        improving linearity against downstream cortical quality while remaining strictly convex.
      - `link="logit"`: Symmetric logistic link `Q_abs = 100 * expit(-eta)`.

    In both modes, `z_abs` is anchored so `z_abs == 0.0` corresponds to `Q_abs == 50.0`
    (higher `Q_abs` and more positive `z_abs` indicate cleaner, more usable scans).
    """

    lambda_ridge: float = 1.0
    lambda_site: float = 5.0
    lambda_bio: float = 0.0
    link: Literal["cloglog", "logit"] = "cloglog"
    sign_constrained: bool = False
    class_balanced: bool = True
    recalibrate_logits: bool = True
    clip_z: float = 6.0
    feature_cols: list[str] = field(default_factory=list)
    med_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    weights_: np.ndarray | None = None
    bias_: float = 0.0
    sigma_site_: np.ndarray | None = None

    @staticmethod
    def _nll_and_grad(eta: np.ndarray, y: np.ndarray, link: str) -> tuple[np.ndarray, np.ndarray]:
        if link == "cloglog":
            eta_c = np.clip(eta, -15.0, 5.0)
            e_eta = np.exp(eta_c)
            p_pass = np.exp(-e_eta)
            p_fail = np.maximum(1.0 - p_pass, 1e-12)
            nll = np.where(y > 0.5, -np.log(p_fail), e_eta)
            dnll = np.where(y > 0.5, -e_eta * p_pass / p_fail, e_eta)
            return nll, dnll
        eta_c = np.clip(eta, -30.0, 30.0)
        probs = expit(eta_c)
        nll = np.logaddexp(0.0, eta_c) - y * eta_c
        dnll = probs - y
        return nll, dnll

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        y_fail: np.ndarray,
        *,
        clean_ref_df: pd.DataFrame | None = None,
        clean_site_col: str | None = None,
        bio_covar_cols: list[str] | None = None,
    ) -> ScannerInvariantQualityModel:
        """Fit `Q_abs` on labeled pass/fail scans with optional multi-site invariance penalty."""
        if self.link not in {"cloglog", "logit"}:
            raise ValueError(f"Unsupported link '{self.link}'; expected 'cloglog' or 'logit'.")
        self.feature_cols = list(feature_cols)
        X = df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        y = np.asarray(y_fail, dtype=np.float64).ravel()
        if len(X) != len(y):
            raise ValueError("df and y_fail must have matching lengths.")

        if clean_ref_df is not None and len(clean_ref_df) >= 10:
            X_ref = clean_ref_df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            self.med_, self.scale_ = _robust_standardize_fit(X_ref)
        else:
            self.med_, self.scale_ = _robust_standardize_fit(X)

        Z = _robust_standardize_transform(X, self.med_, self.scale_, clip_z=self.clip_z)
        n, p = Z.shape

        if self.class_balanced:
            n_pos = max(float(np.sum(y > 0.5)), 1.0)
            n_neg = max(float(np.sum(y <= 0.5)), 1.0)
            sw = np.where(y > 0.5, 0.5 * n / n_pos, 0.5 * n / n_neg)
        else:
            sw = np.ones(n, dtype=np.float64)

        sigma_site = np.zeros((p, p), dtype=np.float64)
        if self.lambda_site > 0.0 and clean_site_col is not None:
            ref = clean_ref_df if clean_ref_df is not None else df.loc[y <= 0.5]
            if len(ref) >= 4 and clean_site_col in ref.columns:
                X_c = ref[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                Z_c = _robust_standardize_transform(X_c, self.med_, self.scale_, clip_z=self.clip_z)
                sites_c = ref[clean_site_col].astype(str).to_numpy()
                sigma_site = compute_between_site_covariance(Z_c, sites_c)
        self.sigma_site_ = sigma_site

        sigma_bio = np.zeros((p, p), dtype=np.float64)
        if self.lambda_bio > 0.0 and bio_covar_cols:
            ref_bio = clean_ref_df if clean_ref_df is not None else df.loc[y <= 0.5]
            present_bio = [c for c in bio_covar_cols if c in ref_bio.columns]
            if present_bio and len(ref_bio) >= 10:
                X_b = ref_bio[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                Z_b = _robust_standardize_transform(X_b, self.med_, self.scale_, clip_z=self.clip_z)
                C_b = ref_bio[present_bio].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                sigma_bio = compute_covariate_covariance(Z_b, C_b)

        P_reg = (
            self.lambda_ridge * np.eye(p, dtype=np.float64)
            + self.lambda_site * sigma_site
            + self.lambda_bio * sigma_bio
        )

        def _obj_and_grad(theta: np.ndarray) -> tuple[float, np.ndarray]:
            w = theta[:p]
            b = theta[p]
            eta = Z @ w + b
            nll, dnll = self._nll_and_grad(eta, y, self.link)
            loss = float(np.mean(sw * nll) + 0.5 * (w @ P_reg @ w))

            diff = sw * dnll / float(n)
            grad_w = Z.T @ diff + P_reg @ w
            grad_b = float(np.sum(diff))
            return loss, np.concatenate([grad_w, [grad_b]])

        theta0 = np.zeros(p + 1, dtype=np.float64)
        bounds: list[tuple[float | None, float | None]] | None = None
        if self.sign_constrained:
            bounds = []
            for fc in self.feature_cols:
                d = ARTIFACT_DIRECTION.get(strip_iqm_prefix(fc), 0)
                if d > 0:
                    bounds.append((0.0, None))
                elif d < 0:
                    bounds.append((None, 0.0))
                else:
                    bounds.append((None, None))
            bounds.append((None, None))
        res = minimize(
            _obj_and_grad,
            theta0,
            method="L-BFGS-B",
            jac=True,
            bounds=bounds,
            options={"maxiter": 500, "ftol": 1e-12},
        )
        w_raw = res.x[:p].copy()
        b_raw = float(res.x[p])

        if self.recalibrate_logits and np.linalg.norm(w_raw) > 1e-10:
            s_lin = Z @ w_raw
            s_std = float(np.std(s_lin)) + 1e-12
            s_norm = s_lin / s_std

            def _platt_obj(ab: np.ndarray) -> tuple[float, np.ndarray]:
                a, b = float(ab[0]), float(ab[1])
                eta = a * s_norm + b
                nll, dnll = self._nll_and_grad(eta, y, self.link)
                loss = float(np.mean(sw * nll) + 1e-3 * a * a)
                diff = sw * dnll / float(n)
                ga = float(np.dot(diff, s_norm) + 2e-3 * a)
                gb = float(np.sum(diff))
                return loss, np.array([ga, gb], dtype=np.float64)

            p_res = minimize(_platt_obj, np.array([1.0, 0.0]), method="L-BFGS-B", jac=True)
            a_opt = max(float(p_res.x[0]), 0.0)
            self.weights_ = w_raw * (a_opt / s_std)
            self.bias_ = float(p_res.x[1])
        else:
            self.weights_ = w_raw
            self.bias_ = b_raw
        return self

    def _resolve_matrix(self, df: pd.DataFrame) -> np.ndarray:
        """Extract feature matrix matching either prefixed (`iqm_`/`ghibli_`) or bare IQM names."""
        col_lookup = {strip_iqm_prefix(c): c for c in df.columns}
        cols_resolved: list[np.ndarray] = []
        for fc in self.feature_cols:
            if fc in df.columns:
                cols_resolved.append(pd.to_numeric(df[fc], errors="coerce").to_numpy(dtype=np.float64))
            elif strip_iqm_prefix(fc) in col_lookup:
                cols_resolved.append(
                    pd.to_numeric(df[col_lookup[strip_iqm_prefix(fc)]], errors="coerce").to_numpy(dtype=np.float64)
                )
            else:
                cols_resolved.append(np.full(len(df), np.nan, dtype=np.float64))
        return np.column_stack(cols_resolved)

    def _predict_eta(self, df: pd.DataFrame) -> np.ndarray:
        if self.weights_ is None or self.med_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fitted before prediction.")
        X = self._resolve_matrix(df)
        Z = _robust_standardize_transform(X, self.med_, self.scale_, clip_z=self.clip_z)
        return np.asarray(Z @ self.weights_ + self.bias_, dtype=np.float64)

    def predict_z_abs(self, df: pd.DataFrame) -> np.ndarray:
        """Predict signed usability score `z_abs` (Option B: positive = cleaner, 0 = 50% boundary)."""
        eta = self._predict_eta(df)
        if self.link == "cloglog":
            return np.asarray(-(np.clip(eta, -15.0, 15.0) - _LOG_LN2), dtype=np.float64)
        return np.asarray(-np.clip(eta, -30.0, 30.0), dtype=np.float64)

    def predict_fail_prob(self, df: pd.DataFrame) -> np.ndarray:
        """Predict calibrated failure probability in [0, 1]."""
        eta = self._predict_eta(df)
        if self.link == "cloglog":
            return np.asarray(1.0 - np.exp(-np.exp(np.clip(eta, -15.0, 5.0))), dtype=np.float64)
        return np.asarray(expit(np.clip(eta, -30.0, 30.0)), dtype=np.float64)

    def predict_q_abs(self, df: pd.DataFrame) -> np.ndarray:
        """Predict scanner-invariant usability score `Q_abs` in [0, 100] (Option A default, higher = cleaner)."""
        eta = self._predict_eta(df)
        if self.link == "cloglog":
            return np.asarray(100.0 * np.exp(-np.exp(np.clip(eta, -15.0, 5.0))), dtype=np.float64)
        return np.asarray(100.0 * expit(-np.clip(eta, -30.0, 30.0)), dtype=np.float64)

    def feature_weights(self) -> dict[str, float]:
        """Return learned feature weights (positive weight increases fail risk / lowers Q_abs)."""
        if self.weights_ is None:
            return {}
        return {strip_iqm_prefix(c): round(float(w), 5) for c, w in zip(self.feature_cols, self.weights_, strict=True)}

    def to_preset_dict(self) -> dict[str, Any]:
        """Serialize fitted parameters into a portable JSON-compatible preset dictionary."""
        if self.weights_ is None or self.med_ is None or self.scale_ is None:
            raise RuntimeError("Model must be fitted before serialization.")
        return {
            "feature_names": [strip_iqm_prefix(c) for c in self.feature_cols],
            "med": [round(float(v), 6) for v in self.med_],
            "scale": [round(float(v), 6) for v in self.scale_],
            "weights": [round(float(v), 6) for v in self.weights_],
            "bias": round(float(self.bias_), 6),
            "link": str(self.link),
            "clip_z": float(self.clip_z),
            "lambda_ridge": float(self.lambda_ridge),
            "lambda_site": float(self.lambda_site),
            "lambda_bio": float(self.lambda_bio),
        }

    @classmethod
    def from_preset_dict(cls, preset: dict[str, Any]) -> ScannerInvariantQualityModel:
        """Reconstruct a ready-to-predict `ScannerInvariantQualityModel` from a preset dict.

        Legacy preset dicts omitting `"link"` default to `"logit"` for exact backward compatibility.
        """
        link_val = str(preset.get("link", "logit"))
        link_typed: Literal["cloglog", "logit"] = "cloglog" if link_val == "cloglog" else "logit"
        mod = cls(
            lambda_ridge=float(preset.get("lambda_ridge", 1.0)),
            lambda_site=float(preset.get("lambda_site", 5.0)),
            lambda_bio=float(preset.get("lambda_bio", 0.0)),
            link=link_typed,
            clip_z=float(preset.get("clip_z", 6.0)),
        )
        mod.feature_cols = list(preset["feature_names"])
        mod.med_ = np.asarray(preset["med"], dtype=np.float64)
        mod.scale_ = np.asarray(preset["scale"], dtype=np.float64)
        mod.weights_ = np.asarray(preset["weights"], dtype=np.float64)
        mod.bias_ = float(preset["bias"])
        return mod


def _fit_log_t_null(d2_ref: np.ndarray, n_ref: int) -> tuple[float, float, float, int]:
    """Fit a robust predictive log-Student-t null on LOO/CV Mahalanobis D^2 values."""
    log_ref = np.log(np.maximum(d2_ref[np.isfinite(d2_ref)], 1e-9))
    if len(log_ref) < 3:
        return 0.0, 1.0, 3.0, max(n_ref, 3)
    loc = float(np.median(log_ref))
    mad = float(np.median(np.abs(log_ref - loc))) * 1.4826
    iqr = float(np.percentile(log_ref, 75) - np.percentile(log_ref, 25)) / 1.3489795
    std = float(np.std(log_ref, ddof=1)) if len(log_ref) > 1 else 1.0
    scale = max(0.5 * (mad + iqr), 0.5 * std, 1e-6)
    df = float(max(n_ref - 1, 3))
    return loc, scale, df, max(n_ref, 2)


def _score_log_t_survival(d2: np.ndarray, log_loc: float, log_scale: float, df: float, n_ref: int) -> np.ndarray:
    """Compute finite-sample predictive survival percentile in [0, 100] from log-t null."""
    pred_scale = log_scale * float(np.sqrt(1.0 + 1.0 / max(n_ref, 2)))
    z_log = (np.log(np.maximum(d2, 1e-9)) - log_loc) / max(pred_scale, 1e-9)
    return np.asarray(100.0 * t_dist.sf(z_log, df=df), dtype=np.float64)


@dataclass
class SiteRelativeQualityCalibrator:
    """Within-site & arbitrary-covariate-calibrated anomaly index `Q_rel`.

    For each site with >= `min_site_n` reference scans:
      1. Optionally removes linear trends of any user-supplied `covar_cols` via Ridge.
      2. Computes site- & covariate-residualized per-IQM Z-scores `Zr`.
      3. Computes Ledoit-Wolf Mahalanobis distance `D^2` and statistically calibrated outputs:
           - `q_rel_pct` in [0, 100] (Option A default):
               * `calibration_mode="loo_log_t"` *(default)*: predictive Student-t survival
                 percentile on `log(D^2)` calibrated from exact LOO (`n <= 60`) or deterministic
                 10-fold CV (`n > 60`) reference distances. Eliminates both large-N ceiling
                 pile-up caused by heavy-tailed IQMs / Ledoit-Wolf shrinkage and small-N
                 (`n = 8..20`) chi-squared FPR inflation while preserving exact linear
                 `top3_culprits` decomposition.
               * `calibration_mode="chi2"`: legacy unadjusted `100 * chi2.sf(D^2, df=p)`.
           - `z_rel` (Option B): signed directional within-site quality Z-score
             (`0` = site median, negative = degraded relative to site norm, positive = cleaner).
           - `q_rel_mag`: normalized radial distance `sqrt(D^2 / p)`.
           - `q_rel_dir_z`: `-z_rel` (positive = worse than site median).
           - `top3_culprits`: human-readable top-3 IQMs driving the anomaly score.
    """

    min_site_n: int = 8
    clip_z: float = 6.0
    calibration_mode: Literal["loo_log_t", "chi2"] = "loo_log_t"
    feature_cols: list[str] = field(default_factory=list)
    covar_cols: list[str] = field(default_factory=list)
    site_params_: dict[str, dict[str, Any]] = field(default_factory=dict)
    global_params_: dict[str, Any] = field(default_factory=dict)

    def _fit_core(self, X: np.ndarray, C: np.ndarray | None) -> dict[str, Any]:
        med, scale = _robust_standardize_fit(X)
        Z = _robust_standardize_transform(X, med, scale, clip_z=self.clip_z)
        reg = None
        c_med = None
        c_scale = None
        if C is not None and C.shape[1] > 0 and len(Z) >= max(12, C.shape[1] + 5):
            c_med, c_scale = _robust_standardize_fit(C)
            Cz = _robust_standardize_transform(C, c_med, c_scale, clip_z=self.clip_z)
            reg = Ridge(alpha=10.0)
            reg.fit(Cz, Z)
            Z = Z - reg.predict(Cz)
        res_med, res_scale = _robust_standardize_fit(Z)
        Zr = _robust_standardize_transform(Z, res_med, res_scale, clip_z=self.clip_z)
        if self.calibration_mode == "loo_log_t":
            mu = np.mean(Zr, axis=0)
            lw = LedoitWolf(assume_centered=True).fit(Zr - mu)
        else:
            mu = np.zeros(Zr.shape[1], dtype=np.float64)
            lw = LedoitWolf().fit(Zr)
        return {
            "med": med,
            "scale": scale,
            "reg": reg,
            "c_med": c_med,
            "c_scale": c_scale,
            "res_med": res_med,
            "res_scale": res_scale,
            "mu": mu,
            "prec": lw.precision_,
        }

    def _eval_core(
        self, X: np.ndarray, C: np.ndarray | None, params: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        Z = _robust_standardize_transform(X, params["med"], params["scale"], clip_z=self.clip_z)
        if params["reg"] is not None and C is not None:
            Cz = _robust_standardize_transform(C, params["c_med"], params["c_scale"], clip_z=self.clip_z)
            Z = Z - params["reg"].predict(Cz)
        Zr = _robust_standardize_transform(Z, params["res_med"], params["res_scale"], clip_z=self.clip_z)
        diff = Zr - params["mu"]
        prec_z = diff @ params["prec"]
        maha_contrib = diff * prec_z
        d2 = np.maximum(np.sum(maha_contrib, axis=1), 0.0)
        return d2, Zr, maha_contrib

    def _fit_group(self, X: np.ndarray, C: np.ndarray | None) -> dict[str, Any]:
        params = self._fit_core(X, C)
        n = len(X)
        if self.calibration_mode == "loo_log_t" and n >= 4:
            d2_loo = np.zeros(n, dtype=np.float64)
            if n <= 60:
                for i in range(n):
                    m = np.ones(n, dtype=bool)
                    m[i] = False
                    Ci = C[m] if C is not None else None
                    Cev = C[i : i + 1] if C is not None else None
                    d2_i, _, _ = self._eval_core(X[i : i + 1], Cev, self._fit_core(X[m], Ci))
                    d2_loo[i] = float(d2_i[0])
            else:
                n_folds = 10
                fold_ids = np.arange(n) % n_folds
                for k in range(n_folds):
                    m = fold_ids != k
                    te = ~m
                    Ci = C[m] if C is not None else None
                    Cev = C[te] if C is not None else None
                    d2_k, _, _ = self._eval_core(X[te], Cev, self._fit_core(X[m], Ci))
                    d2_loo[te] = d2_k
            log_loc, log_scale, df, n_ref = _fit_log_t_null(d2_loo, n)
            params["log_loc"] = log_loc
            params["log_scale"] = log_scale
            params["log_df"] = df
            params["n_ref"] = n_ref
            params["_d2_loo"] = d2_loo
        return params

    def _summarize_from_d2(
        self,
        d2: np.ndarray,
        Zr: np.ndarray,
        maha_contrib: np.ndarray,
        params: dict[str, Any],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = max(Zr.shape[1], 1)
        q_rel_mag = np.sqrt(d2 / float(p))
        if self.calibration_mode == "loo_log_t" and "log_loc" in params:
            q_rel_pct = _score_log_t_survival(
                d2,
                float(params["log_loc"]),
                float(params["log_scale"]),
                float(params["log_df"]),
                int(params["n_ref"]),
            )
        else:
            q_rel_pct = np.asarray(100.0 * chi2.sf(d2, df=p), dtype=np.float64)

        dirs = np.array([ARTIFACT_DIRECTION.get(strip_iqm_prefix(c), 0) for c in self.feature_cols], dtype=np.float64)
        active = dirs != 0
        if active.any():
            q_rel_dir = np.mean(Zr[:, active] * dirs[active], axis=1)
        else:
            q_rel_dir = np.mean(np.abs(Zr), axis=1)
        return q_rel_pct, q_rel_mag, q_rel_dir, Zr, maha_contrib

    def _score_group(
        self, X: np.ndarray, C: np.ndarray | None, params: dict[str, Any]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        d2, Zr, maha_contrib = self._eval_core(X, C, params)
        return self._summarize_from_d2(d2, Zr, maha_contrib, params)

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        site_col: str,
        covar_cols: list[str] | None = None,
        *,
        subject_col: str | None = None,
        time_col: str | None = None,
    ) -> SiteRelativeQualityCalibrator:
        """Fit per-site robust normative calibration models with arbitrary covariates.

        When `subject_col` is provided on longitudinal / repeated-measures cohorts, fits
        each site's cross-sectional normative covariance using one baseline observation
        per unique subject (ordered by `time_col` when supplied) so repeated visits do not
        artificially shrink between-subject variance and inflate false-positive rates on
        new subjects.
        """
        if self.calibration_mode not in {"loo_log_t", "chi2"}:
            raise ValueError(f"Unsupported calibration_mode '{self.calibration_mode}'; expected 'loo_log_t' or 'chi2'.")
        self.feature_cols = list(feature_cols)
        self.covar_cols = [c for c in (covar_cols or []) if c in df.columns]

        fit_df = df
        if subject_col is not None and subject_col in df.columns:
            if time_col is not None and time_col in df.columns:
                fit_df = df.sort_values([site_col, subject_col, time_col], kind="mergesort")
            fit_df = fit_df.drop_duplicates(subset=[site_col, subject_col], keep="first")

        X_all = fit_df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        C_all = (
            fit_df[self.covar_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if self.covar_cols
            else None
        )
        self.global_params_ = self._fit_group(X_all, C_all)
        self.site_params_ = {}

        sites = fit_df[site_col].astype(str).to_numpy()
        for s in np.unique(sites):
            m = sites == s
            if int(m.sum()) >= self.min_site_n:
                Cs = C_all[m] if C_all is not None else None
                self.site_params_[str(s)] = self._fit_group(X_all[m], Cs)
        return self

    def _pack_outputs(
        self,
        df: pd.DataFrame,
        q_pct: np.ndarray,
        q_mag: np.ndarray,
        q_dir: np.ndarray,
        z_mat: np.ndarray,
        c_mat: np.ndarray,
        return_components: bool,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        n = len(df)
        p = len(self.feature_cols)
        bare_names = [strip_iqm_prefix(c) for c in self.feature_cols]
        top3_list: list[str] = []
        k_top = min(3, p)
        for i in range(n):
            idx_top = np.argsort(-c_mat[i])[:k_top]
            parts = [f"{bare_names[j]}({z_mat[i, j]:+.1f}σ)" for j in idx_top]
            top3_list.append(", ".join(parts))

        summary = pd.DataFrame(
            {
                "q_rel_pct": q_pct,
                "z_rel": -q_dir,
                "q_rel_mag": q_mag,
                "q_rel_dir_z": q_dir,
                "top3_culprits": top3_list,
            },
            index=df.index,
        )
        if not return_components:
            return summary

        z_df = pd.DataFrame(z_mat, columns=[f"z_{b}" for b in bare_names], index=df.index)
        c_df = pd.DataFrame(c_mat, columns=[f"maha_{b}" for b in bare_names], index=df.index)
        return summary, z_df, c_df

    def transform(
        self,
        df: pd.DataFrame,
        site_col: str,
        *,
        return_components: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Compute site-relative quality indices (and optional per-IQM Z-scores & contributions)."""
        n = len(df)
        p = len(self.feature_cols)
        q_pct = np.zeros(n, dtype=np.float64)
        q_mag = np.zeros(n, dtype=np.float64)
        q_dir = np.zeros(n, dtype=np.float64)
        z_mat = np.zeros((n, p), dtype=np.float64)
        c_mat = np.zeros((n, p), dtype=np.float64)

        X_all = df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        C_all = (
            df[self.covar_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if self.covar_cols
            else None
        )
        sites = df[site_col].astype(str).to_numpy()
        for s in np.unique(sites):
            m = sites == s
            params = self.site_params_.get(str(s), self.global_params_)
            Cs = C_all[m] if C_all is not None else None
            q_pct[m], q_mag[m], q_dir[m], z_mat[m], c_mat[m] = self._score_group(X_all[m], Cs, params)

        return self._pack_outputs(df, q_pct, q_mag, q_dir, z_mat, c_mat, return_components)

    def fit_transform(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        site_col: str,
        covar_cols: list[str] | None = None,
        *,
        subject_col: str | None = None,
        time_col: str | None = None,
        return_components: bool = False,
    ) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Fit on `df` and score it using cross-fitted LOO/CV distances (zero self-leverage).

        When `calibration_mode="loo_log_t"` and `df` is cross-sectional (no subject deduplication),
        uses the cross-fitted LOO/CV `D^2` computed during `fit()` so clean in-sample scans follow
        a uniform `[0, 100]` distribution and outliers cannot mask themselves in their own site
        covariance. Falls back to `transform()` when subject deduplication or `chi2` mode is active.
        """
        self.fit(
            df,
            feature_cols,
            site_col=site_col,
            covar_cols=covar_cols,
            subject_col=subject_col,
            time_col=time_col,
        )
        deduped = subject_col is not None and subject_col in df.columns and bool(df[subject_col].duplicated().any())
        if self.calibration_mode != "loo_log_t" or deduped:
            return self.transform(df, site_col=site_col, return_components=return_components)

        n = len(df)
        p = len(self.feature_cols)
        q_pct = np.zeros(n, dtype=np.float64)
        q_mag = np.zeros(n, dtype=np.float64)
        q_dir = np.zeros(n, dtype=np.float64)
        z_mat = np.zeros((n, p), dtype=np.float64)
        c_mat = np.zeros((n, p), dtype=np.float64)

        X_all = df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        C_all = (
            df[self.covar_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
            if self.covar_cols
            else None
        )
        sites = df[site_col].astype(str).to_numpy()
        for s in np.unique(sites):
            m = sites == s
            params = self.site_params_.get(str(s), self.global_params_)
            Cs = C_all[m] if C_all is not None else None
            d2_in, Zr, maha_contrib = self._eval_core(X_all[m], Cs, params)
            d2_use = params["_d2_loo"] if (str(s) in self.site_params_ and len(params.get("_d2_loo", ())) == int(m.sum())) else d2_in
            q_pct[m], q_mag[m], q_dir[m], z_mat[m], c_mat[m] = self._summarize_from_d2(d2_use, Zr, maha_contrib, params)

        return self._pack_outputs(df, q_pct, q_mag, q_dir, z_mat, c_mat, return_components)


def classify_dual_quality(
    x_abs: np.ndarray,
    y_rel: np.ndarray,
    *,
    mode: Literal["pct", "z", "mag"] = "pct",
    x_thresh: float | None = None,
    y_thresh: float | None = None,
) -> np.ndarray:
    """Assign each scan to one of 4 clinical QC quadrants.

    Modes:
      - `mode="pct"` (Option A default): `x_abs = Q_abs in [0, 100]` (higher = better,
        default cutoff `50.0`), `y_rel = q_rel_pct in [0, 100]` (higher = more typical,
        default cutoff `10.0`). Top-right (`x >= x_thresh` & `y >= y_thresh`) = `pass_clean`.
      - `mode="z"` (Option B): `x_abs = z_abs` (default `0.0`), `y_rel = z_rel` (default `-1.0`).
        Top-right (`x >= x_thresh` & `y >= y_thresh`) = `pass_clean`.
      - `mode="mag"`: legacy `x_abs = Q_abs` (`50.0`), `y_rel = q_rel_mag` (lower = typical, `1.6`).
    """
    x_arr = np.asarray(x_abs, dtype=np.float64)
    y_arr = np.asarray(y_rel, dtype=np.float64)
    labels = np.full(len(x_arr), "pass_clean", dtype=object)

    if mode == "pct":
        xt = 50.0 if x_thresh is None else x_thresh
        yt = 10.0 if y_thresh is None else y_thresh
        abs_bad = x_arr < xt
        rel_bad = y_arr < yt
    elif mode == "z":
        xt = 0.0 if x_thresh is None else x_thresh
        yt = -1.0 if y_thresh is None else y_thresh
        abs_bad = x_arr < xt
        rel_bad = y_arr < yt
    else:
        xt = 50.0 if x_thresh is None else x_thresh
        yt = 1.6 if y_thresh is None else y_thresh
        abs_bad = x_arr < xt
        rel_bad = y_arr >= yt

    labels[abs_bad & rel_bad] = "transient_artifact"
    labels[abs_bad & (~rel_bad)] = "whole_site_degradation"
    labels[(~abs_bad) & rel_bad] = "subtle_site_outlier"
    return labels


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


def infer_bids_site_labels(
    df: pd.DataFrame,
    bids_dir: str | Path | None = None,
    site_col: str | None = None,
) -> pd.Series:
    """Resolve scanner/site labels from an explicit column, BIDS JSON sidecars, or fallback.

    Priority order:
      1. Explicit `site_col` present in `df` (non-empty values).
      2. BIDS JSON sidecar hardware fingerprint (`Manufacturer_Model_FieldStrengthT[_Serial]`)
         when `bids_dir` and `nifti_path` are available.
      3. `"single_site"` fallback (treats all scans as a single acquisition site).
    """
    if site_col and site_col in df.columns:
        vals = df[site_col].fillna("").astype(str).str.strip()
        if (vals != "").any():
            return vals.replace("", "unknown_site")

    if bids_dir is not None and "nifti_path" in df.columns:
        root = Path(bids_dir)
        inferred: list[str] = []
        found_any = False
        for rel in df["nifti_path"].astype(str):
            nii_p = root / rel
            base = nii_p.name
            if base.endswith(".nii.gz"):
                json_p = nii_p.with_name(base[:-7] + ".json")
            elif base.endswith(".nii"):
                json_p = nii_p.with_name(base[:-4] + ".json")
            else:
                json_p = nii_p.with_suffix(".json")
            if json_p.exists():
                try:
                    meta = json.loads(json_p.read_text())
                    parts = [
                        str(meta.get("Manufacturer", "")).strip(),
                        str(meta.get("ManufacturersModelName", "")).strip(),
                        f"{meta['MagneticFieldStrength']}T" if "MagneticFieldStrength" in meta else "",
                        str(meta.get("DeviceSerialNumber", "")).strip(),
                    ]
                    fp = "_".join(p.replace(" ", "") for p in parts if p)
                    if fp:
                        found_any = True
                        inferred.append(fp)
                        continue
                except Exception:
                    pass
            inferred.append("unknown_site")
        if found_any:
            return pd.Series(inferred, index=df.index, dtype=str)

    return pd.Series(["single_site"] * len(df), index=df.index, dtype=str)


def plot_dual_quality_quadrants(
    scored_df: pd.DataFrame,
    out_png: str | Path,
    *,
    mode: Literal["pct", "z"] = "pct",
    x_thresh: float | None = None,
    y_thresh: float | None = None,
    site_col: str = "site",
    title: str = "GHIBLI Dual-Index Quality Triage",
) -> Path:
    """Save a 4-quadrant scatter plot (Option A default: Q_abs vs exact chi2 Q_rel_pct)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x_col = "q_abs" if mode == "pct" else "z_abs"
    y_col = "q_rel_pct" if mode == "pct" else "z_rel"
    xt = (50.0 if mode == "pct" else 0.0) if x_thresh is None else x_thresh
    yt = (10.0 if mode == "pct" else -1.0) if y_thresh is None else y_thresh

    valid = scored_df.dropna(subset=[x_col, y_col]).copy()
    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=160)
    quad_colors = {
        "pass_clean": "#2ca02c",
        "transient_artifact": "#e45756",
        "whole_site_degradation": "#d62728",
        "subtle_site_outlier": "#f58518",
    }
    quad_markers = {
        "pass_clean": "o",
        "transient_artifact": "^",
        "whole_site_degradation": "s",
        "subtle_site_outlier": "D",
    }
    for q_name in ["pass_clean", "subtle_site_outlier", "whole_site_degradation", "transient_artifact"]:
        sub = valid[valid["quadrant"] == q_name] if "quadrant" in valid.columns else valid
        if len(sub) == 0:
            continue
        ax.scatter(
            sub[x_col],
            sub[y_col],
            c=quad_colors.get(q_name, "#4c78a8"),
            marker=quad_markers.get(q_name, "o"),
            s=42,
            alpha=0.82,
            edgecolors="black",
            linewidths=0.35,
            label=f"{q_name} (n={len(sub)})",
        )
    ax.axvline(xt, color="black", ls="--", lw=1.0)
    ax.axhline(yt, color="black", ls="--", lw=1.0)
    if mode == "pct":
        ax.set_xlim(-2, 102)
        ax.set_ylim(-3, 103)
        ax.set_xlabel("Absolute Usability Q_abs (0–100, ↑ cleaner)")
        ax.set_ylabel("Site-Relative Survival Percentile Q_rel_pct (0–100, ↑ typical)")
    else:
        ax.set_xlabel("Absolute Usability Log-Odds z_abs (↑ cleaner)")
        ax.set_ylabel("Site-Relative Directional Quality z_rel (↑ cleaner)")
    n_sites = int(valid[site_col].nunique()) if site_col in valid.columns else 1
    ax.set_title(f"{title} (n={len(valid)} scans, {n_sites} site(s))", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8.2, loc="best")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    out_p = Path(out_png)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_p, bbox_inches="tight")
    plt.close(fig)
    return out_p


def score_quality_table(
    iqm_df: pd.DataFrame,
    *,
    bids_dir: str | Path | None = None,
    participants_tsv: str | Path | None = None,
    site_col: str | None = None,
    covar_cols: list[str] | None = None,
    subject_col: str | None = None,
    time_col: str | None = None,
    q_abs_model: ScannerInvariantQualityModel | None = None,
    clinical_lesion_robust: bool = False,
    min_site_n: int = 8,
    q_abs_thresh: float = 50.0,
    q_rel_pct_thresh: float = 10.0,
    longitudinal_drop_thresh: float = -10.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute dual-index `(Q_abs, Q_rel)` scores & per-IQM Z-scores on an extracted IQM table.

    Works on a single scan (`Q_abs` only, setting `q_rel_status="insufficient_site_n"`) or
    multi-scan/multi-site BIDS tables (`Q_abs` + `Q_rel_pct` + `z_rel` + `top3_culprits` +
    4-quadrant classification). Returns `(scored_df, z_components_df)`.
    """
    df = iqm_df.copy().reset_index(drop=True)

    # Optionally join participants.tsv covariates (e.g., age, sex, diagnosis)
    if participants_tsv is not None and Path(participants_tsv).exists() and "subject" in df.columns:
        pdf = pd.read_csv(participants_tsv, sep="\t")
        if "participant_id" in pdf.columns:
            pdf = pdf.copy()
            pdf["_sub_key"] = pdf["participant_id"].astype(str).str.replace(r"^sub-", "", regex=True)
            df["_sub_key"] = df["subject"].astype(str).str.replace(r"^sub-", "", regex=True)
            new_cols = [c for c in pdf.columns if c not in df.columns and c != "participant_id"]
            if new_cols:
                df = df.merge(pdf[["_sub_key"] + new_cols].drop_duplicates("_sub_key"), on="_sub_key", how="left")
            df = df.drop(columns=["_sub_key"])

    resolved_sites = infer_bids_site_labels(df, bids_dir=bids_dir, site_col=site_col)
    df["site"] = resolved_sites.to_numpy()

    # Encode any categorical covariate columns (e.g., sex: M/F) numerically for Ridge
    eff_covars: list[str] = []
    for c in covar_cols or []:
        if c in df.columns:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().sum() >= max(2, int(0.5 * len(df))):
                df[f"_cov_{c}"] = num
                eff_covars.append(f"_cov_{c}")
            else:
                codes = pd.Categorical(df[c].astype(str)).codes.astype(np.float64)
                df[f"_cov_{c}"] = np.where(codes < 0, np.nan, codes)
                eff_covars.append(f"_cov_{c}")

    iqm_cols = [c for c in df.columns if c.startswith("iqm_")]
    if not iqm_cols:
        raise ValueError("No `iqm_*` columns found in input table.")

    # Compute Q_abs with automatic modality dispatch (T1w/T2w/FLAIR, bold, dwi) unless custom model supplied
    q_abs_arr = np.full(len(df), np.nan, dtype=np.float64)
    z_abs_arr = np.full(len(df), np.nan, dtype=np.float64)
    mod_series_all = (
        df["modality"].astype(str) if "modality" in df.columns else pd.Series(["T1w"] * len(df), index=df.index)
    )
    if q_abs_model is not None:
        q_abs_arr = q_abs_model.predict_q_abs(df)
        z_abs_arr = q_abs_model.predict_z_abs(df)
    else:
        for mod_name in mod_series_all.unique():
            m_mask = (mod_series_all == mod_name).to_numpy()
            if not m_mask.any():
                continue
            mod_norm = str(mod_name).strip().lower()
            if mod_norm in {"t1w", "t2w", "flair", "bold", "dwi"}:
                mod_abs = load_default_q_abs_model(
                    modality=mod_name, clinical_lesion_robust=clinical_lesion_robust
                )
                q_abs_arr[m_mask] = mod_abs.predict_q_abs(df.loc[m_mask])
                z_abs_arr[m_mask] = mod_abs.predict_z_abs(df.loc[m_mask])

    df["q_abs"] = np.round(q_abs_arr, 2)
    df["z_abs"] = np.round(z_abs_arr, 4)

    # Compute Q_rel per modality (so BOLD/DWI/T1w never mix feature spaces!)
    df["q_rel_pct"] = np.nan
    df["z_rel"] = np.nan
    df["q_rel_mag"] = np.nan
    df["q_rel_dir_z"] = np.nan
    df["q_rel_status"] = "insufficient_site_n"
    df["top3_culprits"] = ""

    z_comp_frames: list[pd.DataFrame] = []
    mod_series = df["modality"].astype(str) if "modality" in df.columns else pd.Series(["T1w"] * len(df), index=df.index)
    for mod_name in mod_series.unique():
        m_idx = df.index[mod_series == mod_name]
        sub_df = df.loc[m_idx]
        # Keep IQM columns that are populated for this modality
        mod_iqms = [c for c in iqm_cols if sub_df[c].notna().mean() > 0.5]
        if not mod_iqms:
            continue
        site_counts = sub_df["site"].value_counts()
        eligible_sites = set(site_counts[site_counts >= min_site_n].index.tolist())
        if not eligible_sites:
            continue
        elig_mask = sub_df["site"].isin(eligible_sites)
        elig_df = sub_df.loc[elig_mask]
        cal = SiteRelativeQualityCalibrator(min_site_n=min_site_n)
        rel_out = cal.fit_transform(
            elig_df,
            mod_iqms,
            site_col="site",
            covar_cols=eff_covars or None,
            subject_col=subject_col,
            time_col=time_col,
            return_components=True,
        )
        assert isinstance(rel_out, tuple)
        sum_df, z_df, _ = rel_out
        e_idx = elig_df.index
        df.loc[e_idx, "q_rel_pct"] = np.round(sum_df["q_rel_pct"].to_numpy(), 2)
        df.loc[e_idx, "z_rel"] = np.round(sum_df["z_rel"].to_numpy(), 4)
        df.loc[e_idx, "q_rel_mag"] = np.round(sum_df["q_rel_mag"].to_numpy(), 4)
        df.loc[e_idx, "q_rel_dir_z"] = np.round(sum_df["q_rel_dir_z"].to_numpy(), 4)
        df.loc[e_idx, "q_rel_status"] = "calibrated"
        df.loc[e_idx, "top3_culprits"] = sum_df["top3_culprits"].to_numpy()
        z_comp_frames.append(z_df)

    # Quadrant assignment (Option A default when both Q_abs and Q_rel_pct are available; Q_abs-only fallback otherwise)
    quads = np.full(len(df), "unscored", dtype=object)
    both_ok = df["q_abs"].notna().to_numpy() & df["q_rel_pct"].notna().to_numpy()
    if both_ok.any():
        quads[both_ok] = classify_dual_quality(
            df.loc[both_ok, "q_abs"].to_numpy(),
            df.loc[both_ok, "q_rel_pct"].to_numpy(),
            mode="pct",
            x_thresh=q_abs_thresh,
            y_thresh=q_rel_pct_thresh,
        )
    abs_only = df["q_abs"].notna().to_numpy() & (~both_ok)
    if abs_only.any():
        quads[abs_only] = np.where(df.loc[abs_only, "q_abs"].to_numpy() >= q_abs_thresh, "pass_abs_only", "fail_abs_only")
    rel_only = (~df["q_abs"].notna().to_numpy()) & df["q_rel_pct"].notna().to_numpy()
    if rel_only.any():
        quads[rel_only] = np.where(
            df.loc[rel_only, "q_rel_pct"].to_numpy() >= q_rel_pct_thresh, "pass_rel_only", "outlier_rel_only"
        )
    df["quadrant"] = quads

    # Optional longitudinal within-subject deltas (when repeated visits exist for subject_col)
    if subject_col is not None and subject_col in df.columns and df[subject_col].duplicated().any():
        long_deltas = compute_longitudinal_qc_deltas(
            df,
            subject_col=subject_col,
            time_col=time_col,
            feature_cols=iqm_cols,
            q_abs_col="q_abs",
            drop_thresh=longitudinal_drop_thresh,
        )
        for col_name in long_deltas.columns:
            df[col_name] = long_deltas[col_name].to_numpy()

    # Drop temporary encoded covariate helper cols
    tmp_covs = [c for c in df.columns if c.startswith("_cov_")]
    if tmp_covs:
        df = df.drop(columns=tmp_covs)

    if z_comp_frames:
        z_all = pd.concat(z_comp_frames, axis=0).reindex(df.index)
        meta_cols = [c for c in ["scan_id", "subject", "session", "modality", "site", "quadrant"] if c in df.columns]
        z_components = pd.concat([df[meta_cols], z_all], axis=1)
    else:
        z_components = pd.DataFrame(index=df.index)
    return df, z_components


def score_bids_quality(
    bids_dir: str | Path,
    out_tsv: str | Path,
    *,
    modalities: list[Any] | None = None,
    site_col: str | None = None,
    covar_cols: list[str] | None = None,
    preset_json: str | Path | None = None,
    clinical_lesion_robust: bool = False,
    min_site_n: int = 8,
    q_abs_thresh: float = 50.0,
    q_rel_pct_thresh: float = 10.0,
    out_components_tsv: str | Path | None = None,
    plot_out: str | Path | None = None,
    workers: int = 1,
    device: str = "auto",
) -> pd.DataFrame:
    """End-to-end BIDS dual-index quality scoring (`Q_abs`, `Q_rel_pct`, `z_rel`, quadrants)."""
    from ghibli.iqm.extractor import extract_iqms_for_bids_dir

    root = Path(bids_dir)
    out_path = Path(out_tsv)
    raw_iqms_path = out_path.with_name(out_path.stem + "_raw_iqms.tsv")
    iqm_df = extract_iqms_for_bids_dir(
        bids_dir=root,
        out_tsv=raw_iqms_path,
        modalities=modalities,
        workers=workers,
        device=device,
    )
    part_tsv = root / "participants.tsv"
    custom_mod = (
        ScannerInvariantQualityModel.from_preset_dict(json.loads(Path(preset_json).read_text()))
        if preset_json is not None
        else None
    )
    scored_df, z_comp_df = score_quality_table(
        iqm_df,
        bids_dir=root,
        participants_tsv=part_tsv if part_tsv.exists() else None,
        site_col=site_col,
        covar_cols=covar_cols,
        q_abs_model=custom_mod,
        clinical_lesion_robust=clinical_lesion_robust,
        min_site_n=min_site_n,
        q_abs_thresh=q_abs_thresh,
        q_rel_pct_thresh=q_rel_pct_thresh,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    scored_df.to_csv(out_path, sep="\t", index=False)
    if out_components_tsv is not None and len(z_comp_df) > 0:
        cp = Path(out_components_tsv)
        cp.parent.mkdir(parents=True, exist_ok=True)
        z_comp_df.to_csv(cp, sep="\t", index=False)
    if plot_out is not None:
        plot_dual_quality_quadrants(
            scored_df,
            plot_out,
            mode="pct",
            x_thresh=q_abs_thresh,
            y_thresh=q_rel_pct_thresh,
        )
    return scored_df


# ---------------------------------------------------------------------------
# Continuous-Target Generalization (B_abs) & Federated Sufficient Statistics
# ---------------------------------------------------------------------------
# Designed for future FedBioMed / Nipoppy / QC-Studio integration:
# - `ScannerInvariantRegressor` generalizes `Q_abs` to continuous IDP targets
#   (e.g., Brain-Age) via closed-form site-invariant Ridge regression with
#   target-residualized between-site covariance `Sigma_site`.
# - `compute_site_moments` / `aggregate_federated_moments` / `fit_federated_b_abs`
#   allow nodes to keep all subject-level data strictly local and share only
#   low-dimensional aggregate site moments (`n_s, sum_x, sum_x2, X^T X, X^T y`).


@dataclass
class ScannerInvariantRegressor:
    """Closed-form scanner-invariant linear regressor (`B_abs`, e.g., Brain-Age).

    Solves the strictly convex objective:
        min_{w, b} (1/N) ||y - (Z w + b)||_2^2
                   + lambda_ridge ||w||_2^2
                   + lambda_site  w^T Sigma_site_resid w

    When `residualize_target=True` (recommended when sites differ in mean target,
    such as pediatric vs. geriatric sites in Brain-Age), `Sigma_site` is computed
    after globally residualizing the linear target trend so true biological signal
    is not suppressed alongside scanner offsets.
    """

    lambda_ridge: float = 1.0
    lambda_site: float = 5.0
    clip_z: float = 6.0
    residualize_target: bool = True
    feature_cols: list[str] = field(default_factory=list)
    center_: np.ndarray | None = None
    scale_: np.ndarray | None = None
    weights_: np.ndarray | None = None
    bias_: float = 0.0
    sigma_site_: np.ndarray | None = None

    def fit(
        self,
        df: pd.DataFrame,
        feature_cols: list[str],
        y: np.ndarray,
        *,
        site_col: str | None = None,
        ref_df: pd.DataFrame | None = None,
        ref_y: np.ndarray | None = None,
        ref_site_col: str | None = None,
    ) -> ScannerInvariantRegressor:
        """Fit `B_abs` on pooled multi-site IDP features with site-invariance penalty."""
        self.feature_cols = list(feature_cols)
        X = df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64).ravel()
        if len(X) != len(yv):
            raise ValueError("df and y must have matching lengths.")

        # Mean/SD standardization (matches federated sufficient statistics identically)
        col_means = np.nanmean(X, axis=0)
        col_means = np.where(np.isfinite(col_means), col_means, 0.0)
        X_imp = np.where(np.isfinite(X), X, col_means[None, :])
        col_stds = np.std(X_imp, axis=0)
        col_stds = np.where(col_stds > 1e-8, col_stds, 1.0)
        self.center_ = col_means
        self.scale_ = col_stds

        Z = np.clip((X_imp - self.center_[None, :]) / self.scale_[None, :], -self.clip_z, self.clip_z)
        n, p = Z.shape
        y_mean = float(np.mean(yv))
        yc = yv - y_mean

        sigma_site = np.zeros((p, p), dtype=np.float64)
        eff_site_col = ref_site_col or site_col
        if self.lambda_site > 0.0 and eff_site_col is not None:
            r_df = ref_df if ref_df is not None else df
            if eff_site_col in r_df.columns and len(r_df) >= 4:
                Xr = r_df[self.feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
                Xr = np.where(np.isfinite(Xr), Xr, self.center_[None, :])
                Zr = np.clip((Xr - self.center_[None, :]) / self.scale_[None, :], -self.clip_z, self.clip_z)
                if self.residualize_target:
                    ry = np.asarray(ref_y, dtype=np.float64).ravel() if ref_y is not None else yv
                    if len(ry) == len(Zr):
                        ryc = ry - float(np.mean(ry))
                        denom = float(np.dot(ryc, ryc)) + 1e-8
                        slopes = (ryc @ Zr) / denom
                        Zr = Zr - np.outer(ryc, slopes)
                sites_r = r_df[eff_site_col].astype(str).to_numpy()
                sigma_site = compute_between_site_covariance(Zr, sites_r)
        self.sigma_site_ = sigma_site

        gram = (Z.T @ Z) / float(n)
        rhs = (Z.T @ yc) / float(n)
        lhs = gram + self.lambda_ridge * np.eye(p, dtype=np.float64) + self.lambda_site * sigma_site
        self.weights_ = np.linalg.solve(lhs, rhs)
        self.bias_ = y_mean - float(np.mean(Z @ self.weights_))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict scanner-invariant continuous target (`B_abs`) on single or batched scans."""
        if self.center_ is None or self.scale_ is None or self.weights_ is None:
            raise RuntimeError("ScannerInvariantRegressor must be fitted before prediction.")
        X = np.empty((len(df), len(self.feature_cols)), dtype=np.float64)
        col_lookup = {strip_iqm_prefix(c): c for c in df.columns}
        for j, feat in enumerate(self.feature_cols):
            if feat in df.columns:
                X[:, j] = pd.to_numeric(df[feat], errors="coerce").to_numpy(dtype=np.float64)
            elif strip_iqm_prefix(feat) in col_lookup:
                X[:, j] = pd.to_numeric(df[col_lookup[strip_iqm_prefix(feat)]], errors="coerce").to_numpy(
                    dtype=np.float64
                )
            else:
                X[:, j] = self.center_[j]
        X_imp = np.asarray(np.where(np.isfinite(X), X, self.center_[None, :]), dtype=np.float64)
        Z = np.clip((X_imp - self.center_[None, :]) / self.scale_[None, :], -self.clip_z, self.clip_z)
        return np.asarray(Z @ self.weights_ + self.bias_, dtype=np.float64)

    def predict_gap(self, df: pd.DataFrame, y_true: np.ndarray) -> np.ndarray:
        """Return signed gap `B_abs - y_true` (e.g., Brain-Age Gap in years)."""
        return self.predict(df) - np.asarray(y_true, dtype=np.float64).ravel()

    def predict_velocity(
        self,
        df: pd.DataFrame,
        *,
        subject_col: str = "subject",
        time_col: str = "time",
    ) -> pd.DataFrame:
        """Compute cross-sectional `b_abs` plus longitudinal within-subject `b_abs_velocity` (ΔB_abs / Δt)."""
        preds = self.predict(df)
        out = pd.DataFrame(
            {
                "b_abs": preds,
                "b_abs_delta_base": np.nan,
                "b_abs_velocity": np.nan,
            },
            index=df.index,
        )
        if subject_col not in df.columns or time_col not in df.columns:
            return out

        times = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        subjs = df[subject_col].astype(str).to_numpy()
        for s in np.unique(subjs):
            idx = np.where(subjs == s)[0]
            if len(idx) < 2:
                continue
            order = idx[np.argsort(times[idx], kind="mergesort")]
            t0 = times[order[0]]
            p0 = preds[order[0]]
            for pos in order:
                dt = times[pos] - t0
                dp = preds[pos] - p0
                out.iloc[pos, out.columns.get_loc("b_abs_delta_base")] = dp
                if np.isfinite(dt) and abs(dt) > 1e-6:
                    out.iloc[pos, out.columns.get_loc("b_abs_velocity")] = dp / dt
        return out

    def to_preset_dict(self) -> dict[str, Any]:
        """Serialize compact model parameters (~2 KB JSON) for federated / CLI deployment."""
        if self.center_ is None or self.scale_ is None or self.weights_ is None:
            raise RuntimeError("Model is not fitted.")
        return {
            "model_type": "scanner_invariant_regressor",
            "feature_names": [strip_iqm_prefix(c) for c in self.feature_cols],
            "center": [round(float(v), 6) for v in self.center_],
            "scale": [round(float(v), 6) for v in self.scale_],
            "weights": [round(float(v), 6) for v in self.weights_],
            "bias": round(float(self.bias_), 6),
            "clip_z": float(self.clip_z),
            "lambda_ridge": float(self.lambda_ridge),
            "lambda_site": float(self.lambda_site),
            "residualize_target": bool(self.residualize_target),
        }

    @classmethod
    def from_preset_dict(cls, preset: dict[str, Any]) -> ScannerInvariantRegressor:
        """Load a pre-fitted `ScannerInvariantRegressor` from a serialized JSON dict."""
        m = cls(
            lambda_ridge=float(preset.get("lambda_ridge", 1.0)),
            lambda_site=float(preset.get("lambda_site", 5.0)),
            clip_z=float(preset.get("clip_z", 6.0)),
            residualize_target=bool(preset.get("residualize_target", True)),
            feature_cols=list(preset["feature_names"]),
        )
        m.center_ = np.asarray(preset["center"], dtype=np.float64)
        m.scale_ = np.asarray(preset["scale"], dtype=np.float64)
        m.weights_ = np.asarray(preset["weights"], dtype=np.float64)
        m.bias_ = float(preset["bias"])
        return m


def compute_site_moments(
    df: pd.DataFrame,
    feature_cols: list[str],
    *,
    site_id: str,
    target_col: str | None = None,
) -> dict[str, Any]:
    """Compute privacy-preserving local site sufficient statistics for federated training.

    Runs 100% locally on a single site/node (e.g., FedBioMed / Nipoppy node). Never
    exposes subject-level rows; returns only aggregate counts, feature sums, and
    cross-product matrices (`sum_x`, `sum_x2`, `xtx`, and optional `sum_y`, `sum_y2`, `xty`).
    """
    X = df[feature_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    col_means = np.nanmean(X, axis=0)
    col_means = np.where(np.isfinite(col_means), col_means, 0.0)
    X_imp = np.where(np.isfinite(X), X, col_means[None, :])
    n = int(len(X_imp))
    if n == 0:
        raise ValueError(f"Empty dataframe for site_id={site_id!r}.")

    payload: dict[str, Any] = {
        "site_id": str(site_id),
        "n": n,
        "feature_names": [strip_iqm_prefix(c) for c in feature_cols],
        "sum_x": np.sum(X_imp, axis=0).tolist(),
        "sum_x2": np.sum(X_imp * X_imp, axis=0).tolist(),
        "xtx": (X_imp.T @ X_imp).tolist(),
    }
    if target_col is not None and target_col in df.columns:
        yv = pd.to_numeric(df[target_col], errors="coerce").to_numpy(dtype=np.float64)
        yv = np.where(np.isfinite(yv), yv, float(np.nanmean(yv)))
        payload["sum_y"] = float(np.sum(yv))
        payload["sum_y2"] = float(np.sum(yv * yv))
        payload["xty"] = (X_imp.T @ yv).tolist()
    return payload


def aggregate_federated_moments(
    site_payloads: list[dict[str, Any]],
    *,
    residualize_target: bool = True,
) -> dict[str, Any]:
    """Aggregate local site moments into exact global standardization and `Sigma_site`.

    Runs on the central researcher/aggregator with zero access to subject-level rows.
    Produces exact pooled `(center, scale)`, exact standardized Gram statistics, and
    the exact between-site covariance matrix `sigma_site` (optionally target-residualized
    when `sum_y` / `xty` are supplied, e.g., for federated Brain-Age).
    """
    if not site_payloads:
        raise ValueError("site_payloads must contain at least one site.")
    feature_names = list(site_payloads[0]["feature_names"])
    p = len(feature_names)
    n_tot = sum(int(s["n"]) for s in site_payloads)
    if n_tot < 2:
        raise ValueError("Total sample count across sites must be >= 2.")

    sum_x = np.sum([np.asarray(s["sum_x"], dtype=np.float64) for s in site_payloads], axis=0)
    sum_x2 = np.sum([np.asarray(s["sum_x2"], dtype=np.float64) for s in site_payloads], axis=0)
    xtx = np.sum([np.asarray(s["xtx"], dtype=np.float64) for s in site_payloads], axis=0)

    center = sum_x / float(n_tot)
    var = np.maximum(sum_x2 / float(n_tot) - center * center, 0.0)
    scale = np.where(np.sqrt(var) > 1e-8, np.sqrt(var), 1.0)

    # Exact standardized Gram matrix: (1/N) sum_i ((x_i - mu)/sd) ((x_i - mu)/sd)^T
    cov_raw = xtx / float(n_tot) - np.outer(center, center)
    z_gram = cov_raw / np.outer(scale, scale)

    has_y = all("sum_y" in s and "xty" in s and "sum_y2" in s for s in site_payloads)
    y_mean = 0.0
    z_rhs = np.zeros(p, dtype=np.float64)
    slopes_y_to_z = np.zeros(p, dtype=np.float64)
    if has_y:
        sum_y = sum(float(s["sum_y"]) for s in site_payloads)
        sum_y2 = sum(float(s["sum_y2"]) for s in site_payloads)
        xty = np.sum([np.asarray(s["xty"], dtype=np.float64) for s in site_payloads], axis=0)
        y_mean = sum_y / float(n_tot)
        y_var = max(sum_y2 / float(n_tot) - y_mean * y_mean, 1e-12)
        z_rhs = (xty / float(n_tot) - center * y_mean) / scale
        if residualize_target:
            # Slope of each standardized feature Z_j on centered target (y - y_mean)
            slopes_y_to_z = z_rhs / y_var

    # Exact between-site covariance matrix from site means alone (zero subject rows!)
    site_means_z: list[np.ndarray] = []
    site_weights: list[float] = []
    for s in site_payloads:
        ns = float(s["n"])
        mx_s = np.asarray(s["sum_x"], dtype=np.float64) / ns
        mz_s = (mx_s - center) / scale
        if has_y and residualize_target:
            my_s = float(s["sum_y"]) / ns
            mz_s = mz_s - (my_s - y_mean) * slopes_y_to_z
        site_means_z.append(mz_s)
        site_weights.append(ns / float(n_tot))

    grand_z = np.sum([w * m for w, m in zip(site_weights, site_means_z, strict=False)], axis=0)
    sigma_site = np.zeros((p, p), dtype=np.float64)
    for w, m in zip(site_weights, site_means_z, strict=False):
        diff = m - grand_z
        sigma_site += w * np.outer(diff, diff)

    return {
        "n_total": n_tot,
        "n_sites": len(site_payloads),
        "feature_names": feature_names,
        "center": center,
        "scale": scale,
        "z_gram": z_gram,
        "z_rhs": z_rhs,
        "y_mean": y_mean,
        "has_target": has_y,
        "sigma_site": sigma_site,
    }


def fit_federated_b_abs(
    site_payloads: list[dict[str, Any]],
    *,
    lambda_ridge: float = 1.0,
    lambda_site: float = 5.0,
    residualize_target: bool = True,
    clip_z: float = 6.0,
) -> ScannerInvariantRegressor:
    """Fit exact `ScannerInvariantRegressor` (`B_abs`) in 1 round from federated site payloads."""
    agg = aggregate_federated_moments(site_payloads, residualize_target=residualize_target)
    if not agg["has_target"]:
        raise ValueError("All site_payloads must include target moments (`target_col`) to fit B_abs.")

    feature_names: list[str] = agg["feature_names"]
    p = len(feature_names)
    lhs = (
        agg["z_gram"]
        + float(lambda_ridge) * np.eye(p, dtype=np.float64)
        + float(lambda_site) * agg["sigma_site"]
    )
    weights = np.linalg.solve(lhs, agg["z_rhs"])

    model = ScannerInvariantRegressor(
        lambda_ridge=lambda_ridge,
        lambda_site=lambda_site,
        clip_z=clip_z,
        residualize_target=residualize_target,
        feature_cols=feature_names,
    )
    model.center_ = agg["center"]
    model.scale_ = agg["scale"]
    model.weights_ = weights
    model.bias_ = float(agg["y_mean"])
    model.sigma_site_ = agg["sigma_site"]
    return model


def compute_longitudinal_qc_deltas(
    df: pd.DataFrame,
    *,
    subject_col: str = "subject",
    time_col: str | None = None,
    feature_cols: list[str] | None = None,
    q_abs_col: str = "q_abs",
    drop_thresh: float = -10.0,
    calibration_mode: Literal["loo_log_t", "chi2"] = "loo_log_t",
) -> pd.DataFrame:
    """Compute within-subject longitudinal QC deltas (`delta_q_abs_base`, `delta_q_abs_prev`, `q_rel_delta_pct`).

    Anchors `longitudinal_qc_drop` by default at `ΔQ_abs <= -10.0` pts (~1.48% artificial
    FastSurfer cortical thinning and ~37 surface Euler defects in Track 2D calibration).
    When `feature_cols` are present and >= 8 longitudinal follow-up transitions exist,
    also computes exact chi-squared survival percentiles (`q_rel_delta_pct`) on the
    within-subject `ΔIQM` vectors using Ledoit-Wolf shrinkage covariance.
    """
    n = len(df)
    out = pd.DataFrame(
        {
            "delta_q_abs_base": np.full(n, np.nan, dtype=np.float64),
            "delta_q_abs_prev": np.full(n, np.nan, dtype=np.float64),
            "q_rel_delta_pct": np.full(n, np.nan, dtype=np.float64),
            "longitudinal_qc_drop": np.zeros(n, dtype=bool),
        },
        index=df.index,
    )
    if subject_col not in df.columns or n < 2:
        return out

    subjs = df[subject_col].astype(str).to_numpy()
    if time_col is not None and time_col in df.columns:
        t_num = pd.to_numeric(df[time_col], errors="coerce").to_numpy(dtype=np.float64)
        use_num_t = bool(np.isfinite(t_num).all())
    else:
        t_num = np.arange(n, dtype=np.float64)
        use_num_t = True

    q_vals = (
        pd.to_numeric(df[q_abs_col], errors="coerce").to_numpy(dtype=np.float64)
        if q_abs_col in df.columns
        else np.full(n, np.nan, dtype=np.float64)
    )

    feats = [c for c in (feature_cols or []) if c in df.columns]
    X_mat = (
        df[feats].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
        if feats
        else None
    )

    followup_positions: list[int] = []
    delta_rows: list[np.ndarray] = []

    for s in np.unique(subjs):
        pos = np.where(subjs == s)[0]
        if len(pos) < 2:
            continue
        if use_num_t:
            order = pos[np.argsort(t_num[pos], kind="mergesort")]
        else:
            assert time_col is not None
            order = pos[np.argsort(df[time_col].astype(str).to_numpy()[pos], kind="mergesort")]
        base_pos = int(order[0])
        out.iloc[base_pos, out.columns.get_loc("delta_q_abs_base")] = 0.0
        out.iloc[base_pos, out.columns.get_loc("delta_q_abs_prev")] = 0.0
        for k in range(1, len(order)):
            cur = int(order[k])
            prv = int(order[k - 1])
            d_base = float(q_vals[cur] - q_vals[base_pos]) if np.isfinite(q_vals[cur]) and np.isfinite(q_vals[base_pos]) else np.nan
            d_prev = float(q_vals[cur] - q_vals[prv]) if np.isfinite(q_vals[cur]) and np.isfinite(q_vals[prv]) else np.nan
            out.iloc[cur, out.columns.get_loc("delta_q_abs_base")] = round(d_base, 2) if np.isfinite(d_base) else np.nan
            out.iloc[cur, out.columns.get_loc("delta_q_abs_prev")] = round(d_prev, 2) if np.isfinite(d_prev) else np.nan
            is_drop = bool(
                (np.isfinite(d_base) and d_base <= drop_thresh)
                or (np.isfinite(d_prev) and d_prev <= drop_thresh)
            )
            out.iloc[cur, out.columns.get_loc("longitudinal_qc_drop")] = is_drop
            if X_mat is not None:
                dx = X_mat[cur] - X_mat[base_pos]
                if np.all(np.isfinite(dx)):
                    followup_positions.append(cur)
                    delta_rows.append(dx)

    if len(delta_rows) >= 8 and feats:
        D = np.vstack(delta_rows)
        n_d = len(D)
        if calibration_mode == "loo_log_t":
            d2_loo = np.zeros(n_d, dtype=np.float64)
            if n_d <= 60:
                for i in range(n_d):
                    m = np.ones(n_d, dtype=bool)
                    m[i] = False
                    med_i, sc_i = _robust_standardize_fit(D[m])
                    Z_tr = _robust_standardize_transform(D[m], med_i, sc_i, clip_z=6.0)
                    z_ev = _robust_standardize_transform(D[i : i + 1], med_i, sc_i, clip_z=6.0)
                    mu_i = np.mean(Z_tr, axis=0)
                    lw_i = LedoitWolf(assume_centered=True).fit(Z_tr - mu_i)
                    diff_i = z_ev - mu_i
                    d2_loo[i] = float(max(np.sum((diff_i @ lw_i.precision_) * diff_i), 0.0))
            else:
                fold_ids = np.arange(n_d) % 10
                for k in range(10):
                    m = fold_ids != k
                    te = ~m
                    med_k, sc_k = _robust_standardize_fit(D[m])
                    Z_tr = _robust_standardize_transform(D[m], med_k, sc_k, clip_z=6.0)
                    Z_ev = _robust_standardize_transform(D[te], med_k, sc_k, clip_z=6.0)
                    mu_k = np.mean(Z_tr, axis=0)
                    lw_k = LedoitWolf(assume_centered=True).fit(Z_tr - mu_k)
                    diff_k = Z_ev - mu_k
                    d2_loo[te] = np.maximum(np.sum((diff_k @ lw_k.precision_) * diff_k, axis=1), 0.0)
            log_loc, log_scale, df_t, n_ref = _fit_log_t_null(d2_loo, n_d)
            pcts = _score_log_t_survival(d2_loo, log_loc, log_scale, df_t, n_ref)
        else:
            med, scale = _robust_standardize_fit(D)
            Zd = _robust_standardize_transform(D, med, scale, clip_z=6.0)
            lw = LedoitWolf().fit(Zd)
            d2 = np.maximum(np.sum(Zd * (Zd @ lw.precision_), axis=1), 0.0)
            pcts = 100.0 * chi2.sf(d2, df=max(Zd.shape[1], 1))
        col_i = out.columns.get_loc("q_rel_delta_pct")
        for p_idx, pct in zip(followup_positions, pcts, strict=False):
            out.iloc[p_idx, col_i] = round(float(pct), 2)

    return out
