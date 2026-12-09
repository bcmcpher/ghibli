"""Distributional, longitudinal, optimal-transport, and GPU adversarial harmonization methods.

All harmonizers provide both pooled (`harmonize_*`) and strict train/test leakage-free
(`fit_transform_*_split`) APIs compatible with `ghibli.harmonization`:
  1. `ComBat-GAM` (Pomponio et al., 2020): B-spline nonlinear biological covariates + ComBat/CovBat.
  2. `Longitudinal ComBat` (Beer et al., 2020): Subject-random-intercept EB harmonization.
  3. `Quantile Barycenter`: Marginal empirical-CDF Wasserstein-1 barycenter alignment (non-Gaussian).
  4. `Bures-Wasserstein OT` & `Quantile + BW-OT`: Ledoit-Wolf shrinkage multivariate Optimal
     Transport onto the Fréchet/Wasserstein covariance barycenter (small-N OOS stable).
  5. `Adversarial cVAE` (Moyer et al., 2020 style): PyTorch GPU site-adversarial conditional VAE
     with Gradient Reversal Layer (GRL) and biological covariate conditioning.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import linalg
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import SplineTransformer, StandardScaler

from ghibli.harmonization.combat import (
    fit_transform_combat_split,
    fit_transform_covbat_split,
)

_EPS = 1e-8


def _extract_covariate_matrix(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    covar_cols: list[str] | None,
    spline_cols: list[str] | None = None,
    n_knots: int = 4,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Build strictly train-fitted standardized design matrix (with optional B-splines)."""
    lin_cols = [c for c in (covar_cols or []) if c in train_df.columns and c not in (spline_cols or [])]
    sp_cols = [c for c in (spline_cols or []) if c in train_df.columns]
    if not lin_cols and not sp_cols:
        return (None, None)

    tr_parts: list[np.ndarray] = []
    te_parts: list[np.ndarray] = []

    if lin_cols:
        tr_lin = train_df[lin_cols].to_numpy(dtype=np.float64)
        te_lin = test_df[lin_cols].to_numpy(dtype=np.float64)
        sc = StandardScaler()
        tr_parts.append(sc.fit_transform(tr_lin))
        te_parts.append(sc.transform(te_lin))

    if sp_cols:
        tr_sp_raw = train_df[sp_cols].to_numpy(dtype=np.float64)
        te_sp_raw = test_df[sp_cols].to_numpy(dtype=np.float64)
        st = SplineTransformer(
            n_knots=max(3, int(n_knots)),
            degree=3,
            include_bias=False,
            extrapolation="linear",
        )
        tr_sp = st.fit_transform(tr_sp_raw)
        te_sp = st.transform(te_sp_raw)
        sc_sp = StandardScaler()
        tr_parts.append(sc_sp.fit_transform(tr_sp))
        te_parts.append(sc_sp.transform(te_sp))

    return (np.hstack(tr_parts), np.hstack(te_parts))


def _fit_covariate_effects(
    x_tr: np.ndarray,
    sites_tr: np.ndarray,
    c_tr: np.ndarray | None,
    ridge_alpha: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Estimate biological covariate slopes `beta` jointly with site fixed effects on train_df."""
    if c_tr is None or c_tr.shape[1] == 0:
        return (x_tr.copy(), None)
    uniq_sites = np.unique(sites_tr)
    s_oh = np.column_stack([(sites_tr == s).astype(np.float64) for s in uniq_sites])
    design = np.hstack([s_oh, c_tr])
    n_s = s_oh.shape[1]
    n_c = c_tr.shape[1]
    reg = np.zeros((n_s + n_c, n_s + n_c), dtype=np.float64)
    reg[n_s:, n_s:] = ridge_alpha * np.eye(n_c, dtype=np.float64)
    theta = np.linalg.solve(design.T @ design + reg, design.T @ x_tr)
    beta = theta[n_s:, :]  # (n_c, P)
    resid_tr = x_tr - c_tr @ beta
    return (resid_tr, beta)


# ---------------------------------------------------------------------------
# 1. ComBat-GAM (Pomponio et al., 2020)
# ---------------------------------------------------------------------------


def fit_transform_combat_gam_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    n_knots: int = 4,
    use_covbat: bool = False,
    pca_var_threshold: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit ComBat-GAM (nonlinear B-spline biological covariates + ComBat/CovBat) strictly on train."""
    sp_cols = list(spline_cols) if spline_cols is not None else list(covar_cols or [])
    lin_cols = [c for c in (covar_cols or []) if c not in sp_cols]

    tr_aug = train_df.copy()
    te_aug = test_df.copy()
    gam_cols: list[str] = list(lin_cols)

    valid_sp = [c for c in sp_cols if c in train_df.columns]
    if valid_sp:
        st = SplineTransformer(
            n_knots=max(3, int(n_knots)),
            degree=3,
            include_bias=False,
            extrapolation="linear",
        )
        tr_basis = st.fit_transform(train_df[valid_sp].to_numpy(dtype=np.float64))
        te_basis = st.transform(test_df[valid_sp].to_numpy(dtype=np.float64))
        for j in range(tr_basis.shape[1]):
            cname = f"__gam_sp_{j}"
            tr_aug[cname] = tr_basis[:, j]
            te_aug[cname] = te_basis[:, j]
            gam_cols.append(cname)

    if use_covbat:
        tr_out, te_out = fit_transform_covbat_split(
            tr_aug,
            te_aug,
            feature_cols,
            site_col=site_col,
            covar_cols=gam_cols or None,
            pca_var_threshold=pca_var_threshold,
        )
    else:
        tr_out, te_out = fit_transform_combat_split(
            tr_aug,
            te_aug,
            feature_cols,
            site_col=site_col,
            covar_cols=gam_cols or None,
        )

    drop_tmp = [c for c in gam_cols if c.startswith("__gam_sp_")]
    return (tr_out.drop(columns=drop_tmp, errors="ignore"), te_out.drop(columns=drop_tmp, errors="ignore"))


def harmonize_combat_gam(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    n_knots: int = 4,
    use_covbat: bool = False,
) -> pd.DataFrame:
    """Pooled ComBat-GAM harmonization with B-spline nonlinear biological covariates."""
    tr_out, _ = fit_transform_combat_gam_split(
        df,
        df,
        feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        n_knots=n_knots,
        use_covbat=use_covbat,
    )
    return tr_out


# ---------------------------------------------------------------------------
# 2. Longitudinal ComBat (Beer et al., 2020 — subject random intercept EB)
# ---------------------------------------------------------------------------


def fit_transform_longitudinal_combat_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    subject_col: str = "subject",
    covar_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit subject-random-intercept Longitudinal ComBat (Beer et al., 2020) strictly on train.

    Jointly estimates site fixed effects, biological covariate slopes, and ridge-shrunk
    subject random intercepts (`u_i`) on `train_df`, applies Empirical Bayes location/scale
    harmonization to within-subject site residuals, and restores covariates + `u_i` (with
    `u_i = 0` for unseen held-out test subjects so there is zero leakage).
    """
    x_tr = train_df[feature_cols].to_numpy(dtype=np.float64)
    x_te = test_df[feature_cols].to_numpy(dtype=np.float64)
    sites_tr = train_df[site_col].astype(str).to_numpy()
    sites_te = test_df[site_col].astype(str).to_numpy()
    subjs_tr = train_df[subject_col].astype(str).to_numpy()
    subjs_te = test_df[subject_col].astype(str).to_numpy()

    c_tr, c_te = _extract_covariate_matrix(train_df, test_df, covar_cols)

    # Standardize features strictly on train_df
    mu_g = np.mean(x_tr, axis=0)
    sd_g = np.std(x_tr, axis=0)
    sd_g = np.where(sd_g > _EPS, sd_g, 1.0)
    z_tr = (x_tr - mu_g) / sd_g
    z_te = (x_te - mu_g) / sd_g

    uniq_sites = sorted(np.unique(sites_tr).tolist())
    uniq_subjs = sorted(np.unique(subjs_tr).tolist())
    site_to_idx = {s: i for i, s in enumerate(uniq_sites)}
    subj_to_idx = {u: i for i, u in enumerate(uniq_subjs)}

    # Build mixed-effect design: [site indicators | covariates | subject random intercepts]
    s_mat = np.zeros((len(train_df), len(uniq_sites)), dtype=np.float64)
    for i, s in enumerate(sites_tr):
        s_mat[i, site_to_idx[s]] = 1.0

    u_mat = np.zeros((len(train_df), len(uniq_subjs)), dtype=np.float64)
    for i, u in enumerate(subjs_tr):
        u_mat[i, subj_to_idx[u]] = 1.0

    n_s = s_mat.shape[1]
    n_c = c_tr.shape[1] if c_tr is not None else 0
    n_u = u_mat.shape[1]
    design = np.hstack([s_mat, c_tr, u_mat]) if c_tr is not None else np.hstack([s_mat, u_mat])

    # Alternating ridge-BLUP estimate (2 passes to adapt subject variance shrinkage ratio)
    lambda_u = np.full(z_tr.shape[1], 1.0, dtype=np.float64)
    n_p = z_tr.shape[1]
    gamma_hat = np.zeros((n_s, n_p), dtype=np.float64)
    beta_hat = np.zeros((n_c, n_p), dtype=np.float64)
    u_hat = np.zeros((n_u, n_p), dtype=np.float64)

    xtx = design.T @ design
    xty = design.T @ z_tr
    for _ in range(2):
        for j in range(n_p):
            reg = np.zeros(n_s + n_c + n_u, dtype=np.float64)
            reg[:n_s] = 1e-4
            if n_c > 0:
                reg[n_s : n_s + n_c] = 1e-3
            reg[n_s + n_c :] = float(np.clip(lambda_u[j], 0.1, 50.0))
            sol = np.linalg.solve(xtx + np.diag(reg), xty[:, j])
            gamma_hat[:, j] = sol[:n_s]
            if n_c > 0:
                beta_hat[:, j] = sol[n_s : n_s + n_c]
            u_hat[:, j] = sol[n_s + n_c :]
        # Center gamma_hat across sites weighted by sample counts; update variance ratio sigma_e^2 / sigma_u^2
        counts_s = np.sum(s_mat, axis=0)[:, None]
        g_mean = np.sum(gamma_hat * counts_s, axis=0, keepdims=True) / max(float(len(train_df)), 1.0)
        gamma_hat = gamma_hat - g_mean
        resid_tr = z_tr - s_mat @ gamma_hat - u_mat @ u_hat - (c_tr @ beta_hat if c_tr is not None else 0.0)
        var_e = np.var(resid_tr, axis=0) + 1e-4
        var_u = np.var(u_hat, axis=0) + 1e-4
        lambda_u = var_e / var_u

    # Empirical Bayes pooling of site location (gamma*) and scale (delta*) on within-subject residuals
    u_tr_eff = u_mat @ u_hat
    cov_tr_eff = c_tr @ beta_hat if c_tr is not None else np.zeros_like(z_tr)
    site_resid_tr = z_tr - u_tr_eff - cov_tr_eff  # contains site_mean + site_scale * eps

    site_means = np.zeros((n_s, n_p), dtype=np.float64)
    site_vars = np.ones((n_s, n_p), dtype=np.float64)
    site_ns = np.zeros(n_s, dtype=np.float64)
    for idx, s in enumerate(uniq_sites):
        m = sites_tr == s
        site_ns[idx] = float(m.sum())
        if int(m.sum()) >= 2:
            site_means[idx] = np.mean(site_resid_tr[m], axis=0)
            site_vars[idx] = np.var(site_resid_tr[m], axis=0, ddof=1) + 1e-4
        elif int(m.sum()) == 1:
            site_means[idx] = site_resid_tr[m][0]
            site_vars[idx] = 1.0

    # Exact Johnson (2007) / Beer (2020) EB pooling of site location (toward site gamma_bar) and scale
    gamma_star = np.zeros_like(site_means)
    delta_star = np.ones_like(site_vars)
    gamma_bar = np.mean(site_means, axis=1, keepdims=True)
    tau2 = np.var(site_means, axis=1, keepdims=True) + 1e-4
    pooled_var = np.mean(site_vars, axis=0, keepdims=True)
    for idx in range(n_s):
        n_i = max(site_ns[idx], 1.0)
        w_loc = (n_i * tau2[idx]) / (n_i * tau2[idx] + pooled_var[0] + _EPS)
        gamma_star[idx] = w_loc * site_means[idx] + (1.0 - w_loc) * gamma_bar[idx, 0]
        # Shrink variance ratio toward 1.0 with prior df = 4
        var_ratio = site_vars[idx] / np.maximum(pooled_var[0], 1e-4)
        delta_star[idx] = (n_i * var_ratio + 4.0 * 1.0) / (n_i + 4.0)
        delta_star[idx] = np.clip(delta_star[idx], 0.15, 10.0)

    def _apply_long(
        z_arr: np.ndarray,
        s_arr: np.ndarray,
        u_arr: np.ndarray,
        c_arr: np.ndarray | None,
    ) -> np.ndarray:
        cov_eff = c_arr @ beta_hat if (c_arr is not None and n_c > 0) else np.zeros_like(z_arr)
        u_eff = np.zeros_like(z_arr)
        for i, u in enumerate(u_arr):
            if u in subj_to_idx:
                u_eff[i] = u_hat[subj_to_idx[u]]
        out_z = np.empty_like(z_arr)
        for i, s in enumerate(s_arr):
            if s in site_to_idx:
                si = site_to_idx[s]
                r_i = z_arr[i] - cov_eff[i] - u_eff[i]
                out_z[i] = (r_i - gamma_star[si]) / np.sqrt(delta_star[si]) + cov_eff[i] + u_eff[i]
            else:
                out_z[i] = z_arr[i]
        return np.asarray(out_z * sd_g + mu_g, dtype=np.float64)

    tr_harm = _apply_long(z_tr, sites_tr, subjs_tr, c_tr)
    te_harm = _apply_long(z_te, sites_te, subjs_te, c_te)

    tr_out = train_df.copy()
    te_out = test_df.copy()
    tr_out[feature_cols] = tr_harm
    te_out[feature_cols] = te_harm
    return (tr_out, te_out)


def harmonize_longitudinal_combat(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    subject_col: str = "subject",
    covar_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Pooled Longitudinal ComBat preserving subject random intercepts and biological covariates."""
    tr_out, _ = fit_transform_longitudinal_combat_split(
        df,
        df,
        feature_cols,
        site_col=site_col,
        subject_col=subject_col,
        covar_cols=covar_cols,
    )
    return tr_out


# ---------------------------------------------------------------------------
# 3. Marginal Quantile / Wasserstein-1 Barycenter Harmonization
# ---------------------------------------------------------------------------


def _fit_quantile_maps(
    resid_tr: np.ndarray,
    sites_tr: np.ndarray,
    n_quantiles: int = 101,
    shrinkage_n0: float = 0.0,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Learn per-site sorted quantile knots and the pooled Wasserstein-1 quantile barycenter.

    When `shrinkage_n0 > 0`, shrinks each site's *standardized* nonlinear quantile shape toward
    the pooled barycenter shape by `w_s = n_s / (n_s + shrinkage_n0)` while retaining site
    location and scale. As `n_s << shrinkage_n0` the marginal map reduces smoothly to a pure
    affine shift (eliminating small-N quantile overfitting), while as `n_s >> shrinkage_n0`
    it converges to full empirical Wasserstein-1 quantile transport.
    """
    q_grid = np.linspace(0.01, 0.99, n_quantiles, dtype=np.float64)
    uniq_sites = sorted(np.unique(sites_tr).tolist())
    site_knots: dict[str, np.ndarray] = {}
    site_counts: dict[str, float] = {}
    site_loc: dict[str, np.ndarray] = {}
    site_scale: dict[str, np.ndarray] = {}
    weights: list[float] = []
    knot_stack: list[np.ndarray] = []

    for s in uniq_sites:
        xs = resid_tr[sites_tr == s]
        n_s = float(xs.shape[0])
        site_counts[s] = n_s
        if xs.shape[0] < 3:
            kn = np.quantile(resid_tr, q_grid, axis=0)
            mu_s = np.mean(xs, axis=0) if xs.shape[0] >= 1 else np.mean(resid_tr, axis=0)
            sd_s = np.std(resid_tr, axis=0)
        else:
            kn = np.quantile(xs, q_grid, axis=0)  # (Q, P)
            mu_s = np.mean(xs, axis=0)
            sd_s = np.std(xs, axis=0)
        sd_s = np.where(sd_s > _EPS, sd_s, 1.0)
        site_loc[s] = mu_s
        site_scale[s] = sd_s
        # Ensure strictly increasing knots for clean monotone interpolation
        for j in range(kn.shape[1]):
            col = kn[:, j]
            span = max(float(col[-1] - col[0]), 1e-6)
            kn[:, j] = col + np.linspace(0.0, 1e-6 * span, n_quantiles)
        site_knots[s] = kn
        knot_stack.append(kn)
        weights.append(n_s)

    w_arr = np.array(weights, dtype=np.float64)
    w_arr /= np.sum(w_arr)
    bary_knots = np.tensordot(w_arr, np.stack(knot_stack, axis=0), axes=(0, 0))  # (Q, P)

    if shrinkage_n0 > 0.0:
        # Standardized barycenter shape (mean 0, unit SD over quantile grid)
        b_mu = np.mean(bary_knots, axis=0, keepdims=True)
        b_sd = np.std(bary_knots, axis=0, keepdims=True)
        b_sd = np.where(b_sd > _EPS, b_sd, 1.0)
        b_shape = (bary_knots - b_mu) / b_sd
        for s in uniq_sites:
            n_s = site_counts[s]
            w_s = n_s / (n_s + float(shrinkage_n0))
            kn = site_knots[s]
            k_mu = np.mean(kn, axis=0, keepdims=True)
            k_sd = np.std(kn, axis=0, keepdims=True)
            k_sd = np.where(k_sd > _EPS, k_sd, 1.0)
            s_shape = (kn - k_mu) / k_sd
            # Convex combination of two monotone standardized quantile curves is strictly monotone
            shrunk_shape = w_s * s_shape + (1.0 - w_s) * b_shape
            kn_new = site_loc[s][None, :] + site_scale[s][None, :] * shrunk_shape
            for j in range(kn_new.shape[1]):
                col = kn_new[:, j]
                span = max(float(col[-1] - col[0]), 1e-6)
                kn_new[:, j] = col + np.linspace(0.0, 1e-6 * span, n_quantiles)
            site_knots[s] = kn_new

    return (bary_knots, site_knots)


def _apply_quantile_maps(
    resid: np.ndarray,
    sites: np.ndarray,
    bary_knots: np.ndarray,
    site_knots: dict[str, np.ndarray],
) -> np.ndarray:
    """Apply per-site monotone piecewise-linear quantile transport (with linear tail extrapolation)."""
    out = resid.copy()
    n_p = resid.shape[1]
    for s, src_kn in site_knots.items():
        mask = sites == s
        if not np.any(mask):
            continue
        xs = resid[mask]
        mapped = np.empty_like(xs)
        for j in range(n_p):
            xk = src_kn[:, j]
            yk = bary_knots[:, j]
            vals = xs[:, j]
            # Interior piecewise linear interpolation
            m_j = np.interp(vals, xk, yk)
            # Robust IQR-ratio tail extrapolation (avoids noisy finite-difference tail blowup OOS)
            iqr_src = max(float(xk[75] - xk[25]), 1e-6)
            iqr_dst = max(float(yk[75] - yk[25]), 1e-6)
            tail_slope = float(np.clip(iqr_dst / iqr_src, 0.25, 4.0))
            lo_m = vals < xk[0]
            hi_m = vals > xk[-1]
            if np.any(lo_m):
                m_j[lo_m] = yk[0] + tail_slope * (vals[lo_m] - xk[0])
            if np.any(hi_m):
                m_j[hi_m] = yk[-1] + tail_slope * (vals[hi_m] - xk[-1])
            mapped[:, j] = m_j
        out[mask] = mapped
    return out


def fit_transform_quantile_barycenter_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    n_quantiles: int = 101,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit marginal Wasserstein-1 quantile barycenter harmonization strictly on train_df."""
    x_tr = train_df[feature_cols].to_numpy(dtype=np.float64)
    x_te = test_df[feature_cols].to_numpy(dtype=np.float64)
    sites_tr = train_df[site_col].astype(str).to_numpy()
    sites_te = test_df[site_col].astype(str).to_numpy()

    c_tr, c_te = _extract_covariate_matrix(train_df, test_df, covar_cols, spline_cols=spline_cols)
    resid_tr, beta = _fit_covariate_effects(x_tr, sites_tr, c_tr)
    resid_te = x_te - (c_te @ beta if (c_te is not None and beta is not None) else 0.0)

    bary_kn, site_kn = _fit_quantile_maps(resid_tr, sites_tr, n_quantiles=n_quantiles)
    harm_tr = _apply_quantile_maps(resid_tr, sites_tr, bary_kn, site_kn)
    harm_te = _apply_quantile_maps(resid_te, sites_te, bary_kn, site_kn)

    if c_tr is not None and beta is not None:
        harm_tr = harm_tr + c_tr @ beta
    if c_te is not None and beta is not None:
        harm_te = harm_te + c_te @ beta

    tr_out = train_df.copy()
    te_out = test_df.copy()
    tr_out[feature_cols] = harm_tr
    te_out[feature_cols] = harm_te
    return (tr_out, te_out)


def harmonize_quantile_barycenter(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    n_quantiles: int = 101,
) -> pd.DataFrame:
    """Pooled marginal quantile barycenter harmonization."""
    tr_out, _ = fit_transform_quantile_barycenter_split(
        df,
        df,
        feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        n_quantiles=n_quantiles,
    )
    return tr_out


# ---------------------------------------------------------------------------
# 4. Multivariate Bures-Wasserstein Optimal Transport (+ Optional Quantile Copula)
# ---------------------------------------------------------------------------


def _sym_psd_sqrt(mat: np.ndarray, floor: float = 1e-5) -> tuple[np.ndarray, np.ndarray]:
    """Return `(mat^{1/2}, mat^{-1/2})` for a symmetric PSD matrix with eigenvalue floor."""
    sym = 0.5 * (mat + mat.T)
    evals, evecs = linalg.eigh(sym)
    evals = np.maximum(evals, floor)
    sq = (evecs * np.sqrt(evals)[None, :]) @ evecs.T
    inv_sq = (evecs * (1.0 / np.sqrt(evals))[None, :]) @ evecs.T
    return (0.5 * (sq + sq.T), 0.5 * (inv_sq + inv_sq.T))


def _fit_bures_wasserstein_maps(
    z_tr: np.ndarray,
    sites_tr: np.ndarray,
    n_iter: int = 12,
    cov_shrinkage: str = "double",
) -> tuple[np.ndarray, dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Compute Ledoit-Wolf shrinkage Bures-Wasserstein barycenter and per-site OT linear maps.

    `cov_shrinkage` controls site covariance regularization:
      - `"double"` (default): Ledoit-Wolf per-site shrinkage blended toward global LW covariance
        when `n_site < max(2 * P, 12)`.
      - `"lw"`: Ledoit-Wolf per-site shrinkage only (no global blending).
      - `"none"`: Empirical sample covariance (+ tiny ridge `1e-4 I` for PSD inversion).

    Returns `(bary_mean, {site: (site_mean, A_s)})` where `T_s(z) = bary_mean + (z - site_mean) @ A_s.T`.
    """
    uniq_sites = sorted(np.unique(sites_tr).tolist())
    n_p = z_tr.shape[1]
    site_means: dict[str, np.ndarray] = {}
    site_covs: dict[str, np.ndarray] = {}
    weights: dict[str, float] = {}

    # Global Ledoit-Wolf fallback covariance for tiny sites
    lw_glob = LedoitWolf().fit(z_tr)
    cov_glob = np.asarray(lw_glob.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)

    for s in uniq_sites:
        xs = z_tr[sites_tr == s]
        weights[s] = float(xs.shape[0]) / float(z_tr.shape[0])
        site_means[s] = np.mean(xs, axis=0)
        if xs.shape[0] >= 5:
            if cov_shrinkage == "none":
                cov_s = np.atleast_2d(np.cov(xs, rowvar=False)) + 1e-4 * np.eye(n_p)
                site_covs[s] = cov_s
            else:
                lw = LedoitWolf().fit(xs)
                cov_s = np.asarray(lw.covariance_, dtype=np.float64) + 1e-4 * np.eye(n_p)
                if cov_shrinkage == "lw":
                    site_covs[s] = cov_s
                else:
                    # Small-sample shrinkage toward global covariance when n_site < 2 * P
                    alpha = min(1.0, float(xs.shape[0]) / float(max(2 * n_p, 12)))
                    site_covs[s] = alpha * cov_s + (1.0 - alpha) * cov_glob
        else:
            site_covs[s] = cov_glob.copy()

    bary_mean = np.zeros(n_p, dtype=np.float64)
    bary_cov = np.zeros((n_p, n_p), dtype=np.float64)
    for s in uniq_sites:
        bary_mean += weights[s] * site_means[s]
        bary_cov += weights[s] * site_covs[s]

    # Fixed-point Bures-Wasserstein barycenter iteration (Alvarez-Esteban et al., 2016)
    for _ in range(n_iter):
        b_sq, b_inv = _sym_psd_sqrt(bary_cov)
        inner_sum = np.zeros((n_p, n_p), dtype=np.float64)
        for s in uniq_sites:
            prod = b_sq @ site_covs[s] @ b_sq
            p_sq, _ = _sym_psd_sqrt(prod)
            inner_sum += weights[s] * p_sq
        bary_cov = b_inv @ (inner_sum @ inner_sum) @ b_inv
        bary_cov = 0.5 * (bary_cov + bary_cov.T)

    # Exact Monge-Brenier linear OT pushforward map: A_s = Sigma_s^{-1/2} (Sigma_s^{1/2} B Sigma_s^{1/2})^{1/2} Sigma_s^{-1/2}
    maps: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for s in uniq_sites:
        s_sq, s_inv = _sym_psd_sqrt(site_covs[s])
        mid, _ = _sym_psd_sqrt(s_sq @ bary_cov @ s_sq)
        a_s = s_inv @ mid @ s_inv
        maps[s] = (site_means[s], 0.5 * (a_s + a_s.T))

    return (np.asarray(bary_mean, dtype=np.float64), maps)


def _fit_longitudinal_lme_effects(
    z_tr: np.ndarray,
    sites_tr: np.ndarray,
    subjs_tr: np.ndarray,
    c_tr: np.ndarray | None,
) -> tuple[np.ndarray, dict[str, int], np.ndarray]:
    """Fit leakage-free adaptive ridge-BLUP subject random intercepts and covariate slopes on train_df."""
    uniq_sites = sorted(np.unique(sites_tr).tolist())
    site_to_idx = {s: i for i, s in enumerate(uniq_sites)}
    uniq_subjs = sorted(np.unique(subjs_tr).tolist())
    subj_to_idx = {u: i for i, u in enumerate(uniq_subjs)}

    n_tr, n_p = z_tr.shape
    s_mat = np.zeros((n_tr, len(uniq_sites)), dtype=np.float64)
    for i, s in enumerate(sites_tr):
        s_mat[i, site_to_idx[s]] = 1.0

    u_mat = np.zeros((n_tr, len(uniq_subjs)), dtype=np.float64)
    for i, u in enumerate(subjs_tr):
        u_mat[i, subj_to_idx[u]] = 1.0

    n_s = s_mat.shape[1]
    n_c = c_tr.shape[1] if c_tr is not None else 0
    n_u = u_mat.shape[1]
    design = np.hstack([s_mat, c_tr, u_mat]) if c_tr is not None else np.hstack([s_mat, u_mat])

    lambda_u = np.full(n_p, 1.0, dtype=np.float64)
    gamma_hat = np.zeros((n_s, n_p), dtype=np.float64)
    beta_hat = np.zeros((n_c, n_p), dtype=np.float64)
    u_hat = np.zeros((n_u, n_p), dtype=np.float64)

    xtx = design.T @ design
    xty = design.T @ z_tr
    for _ in range(2):
        for j in range(n_p):
            reg = np.zeros(n_s + n_c + n_u, dtype=np.float64)
            reg[:n_s] = 1e-4
            if n_c > 0:
                reg[n_s : n_s + n_c] = 1e-3
            reg[n_s + n_c :] = float(np.clip(lambda_u[j], 0.1, 50.0))
            sol = np.linalg.solve(xtx + np.diag(reg), xty[:, j])
            gamma_hat[:, j] = sol[:n_s]
            if n_c > 0:
                beta_hat[:, j] = sol[n_s : n_s + n_c]
            u_hat[:, j] = sol[n_s + n_c :]
        counts_s = np.sum(s_mat, axis=0)[:, None]
        g_mean = np.sum(gamma_hat * counts_s, axis=0, keepdims=True) / max(float(n_tr), 1.0)
        gamma_hat = gamma_hat - g_mean
        resid_tr = z_tr - s_mat @ gamma_hat - u_mat @ u_hat - (c_tr @ beta_hat if c_tr is not None else 0.0)
        var_e = np.var(resid_tr, axis=0) + 1e-4
        var_u = np.var(u_hat, axis=0) + 1e-4
        lambda_u = var_e / var_u

    return (beta_hat, subj_to_idx, u_hat)


def fit_transform_bures_wasserstein_ot_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    subject_col: str | None = None,
    quantile_pre: bool = False,
    n_quantiles: int = 101,
    quantile_shrinkage_n0: float = 0.0,
    cov_shrinkage: str = "double",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit Ledoit-Wolf Bures-Wasserstein Optimal Transport harmonization strictly on train_df.

    When `quantile_pre=True`, first aligns marginal non-Gaussian site CDFs onto the 1D
    Wasserstein quantile barycenter and then aligns full multivariate covariance via
    Bures-Wasserstein OT (Gaussian-copula OT).

    When `subject_col` is provided (Longitudinal BW-OT / Longitudinal Quantile + BW-OT),
    estimates Empirical-Bayes shrunk subject random intercepts strictly on `train_df`,
    transports only the visit-level site residuals, and adds each returning subject's
    intercept back (unseen test subjects receive zero intercept for strict OOS isolation).
    """
    x_tr = train_df[feature_cols].to_numpy(dtype=np.float64)
    x_te = test_df[feature_cols].to_numpy(dtype=np.float64)
    sites_tr = train_df[site_col].astype(str).to_numpy()
    sites_te = test_df[site_col].astype(str).to_numpy()

    c_tr, c_te = _extract_covariate_matrix(train_df, test_df, covar_cols, spline_cols=spline_cols)

    use_long = subject_col is not None and subject_col in train_df.columns and subject_col in test_df.columns
    if use_long:
        assert subject_col is not None
        subjs_tr = train_df[subject_col].astype(str).to_numpy()
        subjs_te = test_df[subject_col].astype(str).to_numpy()
        mu_g = np.mean(x_tr, axis=0)
        sd_g = np.std(x_tr, axis=0)
        sd_g = np.where(sd_g > _EPS, sd_g, 1.0)
        z0_tr = (x_tr - mu_g) / sd_g
        z0_te = (x_te - mu_g) / sd_g

        beta_lme, subj_to_idx, u_hat = _fit_longitudinal_lme_effects(z0_tr, sites_tr, subjs_tr, c_tr)
        cov_tr_eff = c_tr @ beta_lme if (c_tr is not None and beta_lme.shape[0] > 0) else np.zeros_like(z0_tr)
        cov_te_eff = c_te @ beta_lme if (c_te is not None and beta_lme.shape[0] > 0) else np.zeros_like(z0_te)
        u_tr_eff = np.zeros_like(z0_tr)
        for i, u in enumerate(subjs_tr):
            u_tr_eff[i] = u_hat[subj_to_idx[u]]
        u_te_eff = np.zeros_like(z0_te)
        for i, u in enumerate(subjs_te):
            if u in subj_to_idx:
                u_te_eff[i] = u_hat[subj_to_idx[u]]

        resid_tr = z0_tr - cov_tr_eff - u_tr_eff
        resid_te = z0_te - cov_te_eff - u_te_eff
    else:
        resid_tr, beta = _fit_covariate_effects(x_tr, sites_tr, c_tr)
        resid_te = x_te - (c_te @ beta if (c_te is not None and beta is not None) else 0.0)

    if quantile_pre:
        bary_kn, site_kn = _fit_quantile_maps(
            resid_tr,
            sites_tr,
            n_quantiles=n_quantiles,
            shrinkage_n0=quantile_shrinkage_n0,
        )
        resid_tr = _apply_quantile_maps(resid_tr, sites_tr, bary_kn, site_kn)
        resid_te = _apply_quantile_maps(resid_te, sites_te, bary_kn, site_kn)

    sc = StandardScaler()
    z_tr = sc.fit_transform(resid_tr)
    z_te = sc.transform(resid_te)

    bary_mu, maps = _fit_bures_wasserstein_maps(z_tr, sites_tr, cov_shrinkage=cov_shrinkage)

    def _apply_ot(z_arr: np.ndarray, s_arr: np.ndarray) -> np.ndarray:
        out = z_arr.copy()
        for s, (mu_s, a_s) in maps.items():
            m = s_arr == s
            if np.any(m):
                out[m] = bary_mu + (z_arr[m] - mu_s) @ a_s.T
        return np.asarray(sc.inverse_transform(out), dtype=np.float64)

    harm_tr = _apply_ot(z_tr, sites_tr)
    harm_te = _apply_ot(z_te, sites_te)

    if use_long:
        harm_tr = (harm_tr + cov_tr_eff + u_tr_eff) * sd_g + mu_g
        harm_te = (harm_te + cov_te_eff + u_te_eff) * sd_g + mu_g
    else:
        if c_tr is not None and beta is not None:
            harm_tr = harm_tr + c_tr @ beta
        if c_te is not None and beta is not None:
            harm_te = harm_te + c_te @ beta

    tr_out = train_df.copy()
    te_out = test_df.copy()
    tr_out[feature_cols] = harm_tr
    te_out[feature_cols] = harm_te
    return (tr_out, te_out)


def harmonize_bures_wasserstein_ot(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    subject_col: str | None = None,
    quantile_pre: bool = False,
) -> pd.DataFrame:
    """Pooled Bures-Wasserstein Optimal Transport harmonization (optional longitudinal + quantile pre-step)."""
    tr_out, _ = fit_transform_bures_wasserstein_ot_split(
        df,
        df,
        feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        subject_col=subject_col,
        quantile_pre=quantile_pre,
    )
    return tr_out


def fit_transform_longitudinal_bw_ot_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    subject_col: str = "subject",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    quantile_pre: bool = False,
    n_quantiles: int = 101,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Convenience wrapper for Longitudinal Ledoit-Wolf BW-OT (or Longitudinal Quantile + BW-OT)."""
    return fit_transform_bures_wasserstein_ot_split(
        train_df,
        test_df,
        feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        subject_col=subject_col,
        quantile_pre=quantile_pre,
        n_quantiles=n_quantiles,
    )


def harmonize_longitudinal_bw_ot(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    subject_col: str = "subject",
    covar_cols: list[str] | None = None,
    spline_cols: list[str] | None = None,
    *,
    quantile_pre: bool = False,
) -> pd.DataFrame:
    """Pooled Longitudinal Ledoit-Wolf BW-OT (or Longitudinal Quantile + BW-OT)."""
    return harmonize_bures_wasserstein_ot(
        df,
        feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        spline_cols=spline_cols,
        subject_col=subject_col,
        quantile_pre=quantile_pre,
    )


# ---------------------------------------------------------------------------
# 5. GPU PyTorch Site-Adversarial Conditional VAE (Moyer et al., 2020 style)
# ---------------------------------------------------------------------------


def fit_transform_adversarial_cvae_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    *,
    latent_dim: int | None = None,
    hidden_dim: int = 64,
    epochs: int = 160,
    batch_size: int = 64,
    adv_weight: float = 0.6,
    kl_weight: float = 0.05,
    lr: float = 2e-3,
    device: str = "auto",
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit a site-adversarial conditional VAE strictly on `train_df` and harmonize `train`/`test`.

    Uses a Gradient Reversal Layer (GRL) site discriminator on the encoder latent `z` to strip
    scanner information while preserving biological covariates (`covar_cols`), then decodes every
    scan conditioned on the pooled neutral site embedding (`mean` site one-hot vector).
    """
    import torch
    import torch.nn as nn

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    torch.manual_seed(seed)
    np.random.seed(seed)

    x_tr = train_df[feature_cols].to_numpy(dtype=np.float64)
    x_te = test_df[feature_cols].to_numpy(dtype=np.float64)
    sites_tr = train_df[site_col].astype(str).to_numpy()
    sites_te = test_df[site_col].astype(str).to_numpy()

    c_tr_raw, c_te_raw = _extract_covariate_matrix(train_df, test_df, covar_cols)
    resid_tr, beta = _fit_covariate_effects(x_tr, sites_tr, c_tr_raw)
    resid_te = x_te - (c_te_raw @ beta if (c_te_raw is not None and beta is not None) else 0.0)

    sc = StandardScaler()
    z_tr_np = sc.fit_transform(resid_tr).astype(np.float32)
    z_te_np = sc.transform(resid_te).astype(np.float32)

    uniq_sites = sorted(np.unique(sites_tr).tolist())
    site_to_idx = {s: i for i, s in enumerate(uniq_sites)}
    n_sites = len(uniq_sites)
    if n_sites < 2:
        return (train_df.copy(), test_df.copy())

    y_site_tr = np.array([site_to_idx[s] for s in sites_tr], dtype=np.int64)
    s_oh_tr = np.eye(n_sites, dtype=np.float32)[y_site_tr]
    # Neutral site embedding weighted by training site proportions
    s_neutral = np.mean(s_oh_tr, axis=0, keepdims=True).astype(np.float32)

    n_p = z_tr_np.shape[1]
    z_dim = int(latent_dim) if latent_dim is not None else max(4, min(12, n_p // 2))

    class _GradReverse(torch.autograd.Function):
        @staticmethod
        def forward(ctx: Any, x: torch.Tensor, lambd: float) -> torch.Tensor:
            ctx.lambd = lambd
            return x.view_as(x)

        @staticmethod
        def backward(ctx: Any, *grad_outputs: Any) -> tuple[torch.Tensor, None]:
            return (-ctx.lambd * grad_outputs[0], None)

    class _AdvCVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Condition both encoder & decoder on site one-hot (Moyer 2020 / Zuo 2021)
            self.enc = nn.Sequential(
                nn.Linear(n_p + n_sites, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
            )
            self.fc_mu = nn.Linear(hidden_dim, z_dim)
            self.fc_logvar = nn.Linear(hidden_dim, z_dim)
            self.dec = nn.Sequential(
                nn.Linear(z_dim + n_sites, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, n_p),
            )
            self.disc = nn.Sequential(
                nn.Linear(z_dim, hidden_dim // 2),
                nn.SiLU(),
                nn.Linear(hidden_dim // 2, n_sites),
            )

        def encode(self, x: torch.Tensor, s_oh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            h = self.enc(torch.cat([x, s_oh], dim=1))
            return self.fc_mu(h), torch.clamp(self.fc_logvar(h), -6.0, 2.0)

        def decode(self, z: torch.Tensor, s_oh: torch.Tensor) -> torch.Tensor:
            out_t: torch.Tensor = self.dec(torch.cat([z, s_oh], dim=1))
            return out_t

    model = _AdvCVAE().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    ce_loss = nn.CrossEntropyLoss()

    x_t = torch.from_numpy(z_tr_np).to(dev)
    s_oh_t = torch.from_numpy(s_oh_tr).to(dev)
    y_s_t = torch.from_numpy(y_site_tr).to(dev)
    n_train = x_t.shape[0]
    bs = min(batch_size, max(16, n_train))

    model.train()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        perm = torch.randperm(n_train, generator=gen)
        # Smooth ramp on GRL weight so reconstruction stabilizes before adversarial pressure peaks
        p_frac = min(1.0, float(ep + 1) / max(float(epochs) * 0.35, 1.0))
        grl_lam = float(adv_weight * p_frac)
        for start in range(0, n_train, bs):
            idx = perm[start : start + bs]
            xb = x_t[idx]
            sb = s_oh_t[idx]
            yb = y_s_t[idx]

            mu, logvar = model.encode(xb, sb)
            std = torch.exp(0.5 * logvar)
            z = mu + std * torch.randn_like(std)
            x_hat = model.decode(z, sb)

            recon = torch.mean((x_hat - xb) ** 2)
            kl = -0.5 * torch.mean(1.0 + logvar - mu.pow(2) - logvar.exp())
            z_rev = _GradReverse.apply(mu, grl_lam)
            logits = model.disc(z_rev)
            adv = ce_loss(logits, yb)

            # Explicit per-site latent moment alignment penalty (stabilizes GRL on small batches)
            mu_glob = torch.mean(mu, dim=0)
            mmd_pen = torch.tensor(0.0, device=dev)
            n_active_s = 0
            for s_idx in range(n_sites):
                ms = yb == s_idx
                if int(ms.sum().item()) >= 2:
                    mmd_pen = mmd_pen + torch.mean((torch.mean(mu[ms], dim=0) - mu_glob) ** 2)
                    n_active_s += 1
            if n_active_s > 0:
                mmd_pen = mmd_pen / float(n_active_s)

            loss = recon + kl_weight * kl + adv + (1.5 * p_frac) * mmd_pen
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

    model.eval()
    with torch.no_grad():
        s_oh_te = np.zeros((len(z_te_np), n_sites), dtype=np.float32)
        for i, s in enumerate(sites_te):
            if s in site_to_idx:
                s_oh_te[i, site_to_idx[s]] = 1.0
            else:
                s_oh_te[i] = s_neutral[0]
        s_oh_te_t = torch.from_numpy(s_oh_te).to(dev)
        s_neut_tr = torch.from_numpy(np.repeat(s_neutral, len(z_tr_np), axis=0)).to(dev)
        s_neut_te = torch.from_numpy(np.repeat(s_neutral, len(z_te_np), axis=0)).to(dev)
        mu_tr, _ = model.encode(x_t, s_oh_t)
        mu_te, _ = model.encode(torch.from_numpy(z_te_np).to(dev), s_oh_te_t)
        h_tr_z = model.decode(mu_tr, s_neut_tr).cpu().numpy().astype(np.float64)
        h_te_z = model.decode(mu_te, s_neut_te).cpu().numpy().astype(np.float64)

    harm_tr = sc.inverse_transform(h_tr_z)
    harm_te = sc.inverse_transform(h_te_z)

    if c_tr_raw is not None and beta is not None:
        harm_tr = harm_tr + c_tr_raw @ beta
    if c_te_raw is not None and beta is not None:
        harm_te = harm_te + c_te_raw @ beta

    tr_out = train_df.copy()
    te_out = test_df.copy()
    tr_out[feature_cols] = harm_tr
    te_out[feature_cols] = harm_te
    return (tr_out, te_out)


def harmonize_adversarial_cvae(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    *,
    epochs: int = 160,
    device: str = "auto",
    seed: int = 42,
) -> pd.DataFrame:
    """Pooled GPU/CPU site-adversarial conditional VAE harmonization."""
    tr_out, _ = fit_transform_adversarial_cvae_split(
        df,
        df,
        feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        epochs=epochs,
        device=device,
        seed=seed,
    )
    return tr_out
