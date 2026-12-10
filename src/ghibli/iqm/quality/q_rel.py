"""Site- and covariate-calibrated relative anomaly index (`Q_rel`) and longitudinal QC deltas."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy.stats import chi2
from scipy.stats import t as t_dist
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import Ridge

from ghibli.iqm.quality.constants import (
    ARTIFACT_DIRECTION,
    _robust_standardize_fit,
    _robust_standardize_transform,
    strip_iqm_prefix,
)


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
        fit_idx_all = fit_df.index.to_numpy()
        for s in np.unique(sites):
            m = sites == s
            if int(m.sum()) >= self.min_site_n:
                Cs = C_all[m] if C_all is not None else None
                sp = self._fit_group(X_all[m], Cs)
                sp["_fit_index"] = fit_idx_all[m]
                self.site_params_[str(s)] = sp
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
        if self.calibration_mode != "loo_log_t":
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
        df_idx = df.index.to_numpy()
        for s in np.unique(sites):
            m = sites == s
            params = self.site_params_.get(str(s), self.global_params_)
            Cs = C_all[m] if C_all is not None else None
            d2_use, Zr, maha_contrib = self._eval_core(X_all[m], Cs, params)
            if str(s) in self.site_params_ and "_d2_loo" in params and "_fit_index" in params:
                # Substitute cross-fitted LOO/CV D^2 on exact rows that participated in fit()
                # (zero self-leverage on baseline rows; non-baseline follow-ups keep OOS d2_use).
                loo_map = dict(zip(params["_fit_index"], params["_d2_loo"], strict=True))
                site_row_ids = df_idx[m]
                d2_use = np.array(
                    [float(loo_map[rid]) if rid in loo_map else float(d2_use[k]) for k, rid in enumerate(site_row_ids)],
                    dtype=np.float64,
                )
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
