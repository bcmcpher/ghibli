"""ComBat & CovBat (Chen et al., 2022) harmonization backed by `combatlearn`.

Delegates location/scale Empirical-Bayes ComBat (`method="fortin"`) and covariance
harmonization CovBat (`method="chen"`) directly to `combatlearn.sklearn_api.ComBat`.
Standardizes heterogeneous-unit IQM features (e.g., EFC in [0,1] vs FBER in [1,1e4])
before CovBat PCA and inverse-transforms back to original IQM units afterward.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def _resolve_covbat_thresh(
    X_act_std: np.ndarray,
    batches: np.ndarray,
    method: str,
    covbat_cov_thresh: float | int,
) -> float | int:
    eff_thresh: float | int = covbat_cov_thresh
    if method == "chen":
        min_batch_n = int(min(np.sum(batches == b) for b in pd.unique(batches)))
        max_safe_pcs = max(2, min(X_act_std.shape[1], max(2, min_batch_n // 3)))
        if isinstance(covbat_cov_thresh, float) and 0.0 < covbat_cov_thresh < 1.0:
            # Estimate PC count on site-centered residuals so we cap only if it exceeds max_safe_pcs
            resid = X_act_std.copy()
            for b in pd.unique(batches):
                m_b = batches == b
                resid[m_b] -= np.mean(resid[m_b], axis=0, keepdims=True)
            s_vals = np.linalg.svd(resid, full_matrices=False, compute_uv=False)
            var = s_vals**2
            tot_var = float(np.sum(var))
            if tot_var > 0.0:
                k_var = int(np.searchsorted(np.cumsum(var) / tot_var, covbat_cov_thresh) + 1)
                if k_var > max_safe_pcs:
                    eff_thresh = max_safe_pcs
                else:
                    eff_thresh = covbat_cov_thresh
            else:
                eff_thresh = min(2, max_safe_pcs)
        elif isinstance(covbat_cov_thresh, int):
            eff_thresh = max(1, min(covbat_cov_thresh, max_safe_pcs))
    return eff_thresh


def _run_combatlearn(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str,
    covar_cols: list[str] | None,
    method: str,
    covbat_cov_thresh: float = 0.80,
) -> pd.DataFrame:
    try:
        from combatlearn.sklearn_api import ComBat
    except ImportError as exc:
        raise ImportError(
            "Harmonization requires `combatlearn`. Install with: "
            "`uv sync --extra cpu --extra harmonization`"
        ) from exc

    X = df[feature_cols].to_numpy(dtype=np.float64)
    batches = df[site_col].astype(str).to_numpy()
    if len(pd.unique(batches)) < 2:
        return df.copy()

    feat_std = np.std(X, axis=0)
    active = feat_std > 1e-10
    if not np.any(active):
        return df.copy()

    # Scale heterogeneous-unit IQMs to unit variance so CovBat PCA weights all IQMs equally
    scaler = StandardScaler()
    X_act_std = scaler.fit_transform(X[:, active])
    covars = (
        df[covar_cols].to_numpy(dtype=np.float64)
        if (covar_cols is not None and len(covar_cols) > 0)
        else None
    )

    eff_thresh = _resolve_covbat_thresh(X_act_std, batches, method, covbat_cov_thresh)

    est = ComBat(
        batch=batches,
        continuous_covariates=covars,
        method=method,
        parametric=True,
        covbat_cov_thresh=eff_thresh,
    )
    X_harm_std = np.asarray(est.fit_transform(X_act_std), dtype=np.float64)
    X_harm_act = scaler.inverse_transform(X_harm_std)

    X_out = X.copy()
    X_out[:, active] = X_harm_act
    out = df.copy()
    out[feature_cols] = X_out
    return out


def _fit_transform_combatlearn_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str,
    covar_cols: list[str] | None,
    method: str,
    covbat_cov_thresh: float = 0.80,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit ComBat/CovBat strictly on `train_df` and transform both `train_df` and `test_df`."""
    try:
        from combatlearn.core import ComBatModel
    except ImportError as exc:
        raise ImportError(
            "Harmonization requires `combatlearn`. Install with: "
            "`uv sync --extra cpu --extra harmonization`"
        ) from exc

    X_tr = train_df[feature_cols].to_numpy(dtype=np.float64)
    X_te = test_df[feature_cols].to_numpy(dtype=np.float64)
    b_tr = train_df[site_col].astype(str).to_numpy()
    b_te = test_df[site_col].astype(str).to_numpy()

    uniq_tr = set(pd.unique(b_tr).tolist())
    if len(uniq_tr) < 2:
        return train_df.copy(), test_df.copy()

    unseen = sorted(set(pd.unique(b_te).tolist()) - uniq_tr)
    if unseen:
        raise ValueError(
            f"ComBat/CovBat out-of-sample transform encountered unseen site(s) in test_df: {unseen}. "
            "Use `transfer_normative_zscores` for unseen-site adaptation."
        )

    feat_std = np.std(X_tr, axis=0)
    active = feat_std > 1e-10
    if not np.any(active):
        return train_df.copy(), test_df.copy()

    scaler = StandardScaler()
    X_tr_std = scaler.fit_transform(X_tr[:, active])
    X_te_std = scaler.transform(X_te[:, active])

    c_tr = (
        train_df[covar_cols].to_numpy(dtype=np.float64)
        if (covar_cols is not None and len(covar_cols) > 0)
        else None
    )
    c_te = (
        test_df[covar_cols].to_numpy(dtype=np.float64)
        if (covar_cols is not None and len(covar_cols) > 0)
        else None
    )

    eff_thresh = _resolve_covbat_thresh(X_tr_std, b_tr, method, covbat_cov_thresh)

    model = ComBatModel(
        method=method,  # type: ignore[arg-type]
        parametric=True,
        covbat_cov_thresh=eff_thresh,
    )
    model.fit(X_tr_std, batch=b_tr, continuous_covariates=c_tr)
    X_tr_harm_std = np.asarray(
        model.transform(X_tr_std, batch=b_tr, continuous_covariates=c_tr), dtype=np.float64
    )
    X_te_harm_std = np.asarray(
        model.transform(X_te_std, batch=b_te, continuous_covariates=c_te), dtype=np.float64
    )

    X_tr_out = X_tr.copy()
    X_te_out = X_te.copy()
    X_tr_out[:, active] = scaler.inverse_transform(X_tr_harm_std)
    X_te_out[:, active] = scaler.inverse_transform(X_te_harm_std)

    out_tr = train_df.copy()
    out_te = test_df.copy()
    out_tr[feature_cols] = X_tr_out
    out_te[feature_cols] = X_te_out
    return out_tr, out_te


def fit_transform_combat_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    backend: str = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit ComBat strictly on `train_df` and apply learned parameters to `train_df` and `test_df`."""
    _ = backend
    return _fit_transform_combatlearn_split(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        method="fortin",
    )


def fit_transform_covbat_split(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    pca_var_threshold: float = 0.80,
    backend: str = "auto",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit CovBat strictly on `train_df` and apply learned parameters to `train_df` and `test_df`."""
    _ = backend
    return _fit_transform_combatlearn_split(
        train_df=train_df,
        test_df=test_df,
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        method="chen",
        covbat_cov_thresh=pca_var_threshold,
    )


def harmonize_combat(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    backend: str = "auto",
) -> pd.DataFrame:
    """Harmonize marginal site location and scale effects via `combatlearn` (`method='fortin'`)."""
    _ = backend
    return _run_combatlearn(
        df=df,
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        method="fortin",
    )


def harmonize_covbat(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    pca_var_threshold: float = 0.80,
    backend: str = "auto",
) -> pd.DataFrame:
    """Harmonize location, scale, and covariance site effects via `combatlearn` CovBat (`method='chen'`)."""
    _ = backend
    return _run_combatlearn(
        df=df,
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        method="chen",
        covbat_cov_thresh=pca_var_threshold,
    )
