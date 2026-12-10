"""Continuous-target scanner-invariant regression (`B_abs`) and federated sufficient statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ghibli.iqm.quality.constants import (
    compute_between_site_covariance,
    strip_iqm_prefix,
)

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


