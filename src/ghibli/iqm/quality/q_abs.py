"""Scanner-invariant absolute usability index (`Q_abs`, single-scan inference)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from ghibli.iqm.quality.constants import (
    _LOG_LN2,
    ARTIFACT_DIRECTION,
    _robust_standardize_fit,
    _robust_standardize_transform,
    compute_between_site_covariance,
    compute_covariate_covariance,
    strip_iqm_prefix,
)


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
        bio_ref_df: pd.DataFrame | None = None,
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
            ref_bio = (
                bio_ref_df
                if bio_ref_df is not None
                else (clean_ref_df if clean_ref_df is not None else df.loc[y <= 0.5])
            )
            present_bio = [c for c in bio_covar_cols if c in ref_bio.columns]
            if present_bio and len(ref_bio) >= 10:
                X_b = self._resolve_matrix(ref_bio)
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


