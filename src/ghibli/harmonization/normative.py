"""Non-Gaussian normative harmonization via PCNtoolkit (Warped BLR & W-BLR + CovBat Hybrid).

Implements the two complementary evaluation modes described in
`discussions/harmonization-addendum-pcntoolkit.md` backed by `pcntoolkit>=1.0.0`
(Fraza et al., 2021; Bayer et al., 2022; Rutherford et al., 2022):

- **Mode A (`harmonize_pcntoolkit`, `return_zscores=False`):** Fits heteroskedastic
  Sinh-Arcsinh Warped Bayesian Linear Regression (`BLR`, `warp_name="WarpSinhArcsinh"`)
  per IQM and maps all sites onto a reference scanner via `model.harmonize()`.
- **Mode B (`harmonize_pcntoolkit`, `return_zscores=True` / `fit_predict_normative_zscores`):**
  Computes site-adjusted, non-Gaussianity-corrected normative deviation $Z$-scores (with
  strict out-of-sample `fit` / `predict` support for fold-safe QC and unseen-site transfer).
- **Hybrid (`harmonize_wblr_covbat`):** Applies marginal Sinh-Arcsinh Warped BLR
  Gaussianization first, followed by CovBat PC-space covariance alignment (`harmonize_covbat`).
"""

from __future__ import annotations

import contextlib
import io
import warnings
from typing import Any

import numpy as np
import pandas as pd

from ghibli.harmonization.combat import harmonize_covbat

_DUMMY_COVAR_COL = "__ghibli_const_covar__"
_DUMMY_SUBJ_COL = "__ghibli_row_id__"


def _import_pcntoolkit() -> tuple[Any, Any, Any]:
    try:
        from pcntoolkit import BLR, NormativeModel, NormData
    except ImportError as exc:
        raise ImportError(
            "Normative harmonization requires `pcntoolkit>=1.0.0`. Install with: "
            "`uv sync --extra cpu --extra harmonization --extra normative`"
        ) from exc
    return BLR, NormData, NormativeModel


def _prepare_work_df(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str,
    covar_cols: list[str] | None,
) -> tuple[pd.DataFrame, list[str]]:
    work = pd.DataFrame(index=np.arange(len(df)))
    work[_DUMMY_SUBJ_COL] = [f"obs_{i}" for i in range(len(df))]
    work[site_col] = df[site_col].astype(str).to_numpy()
    if covar_cols is not None and len(covar_cols) > 0:
        eff_covars = list(covar_cols)
        for col in eff_covars:
            work[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
    else:
        eff_covars = [_DUMMY_COVAR_COL]
        work[_DUMMY_COVAR_COL] = np.ones(len(df), dtype=np.float64)
    for col in feature_cols:
        work[col] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64)
    return work, eff_covars


def _default_reference_site(sites: np.ndarray) -> str:
    vals, counts = np.unique(sites.astype(str), return_counts=True)
    # Largest site, breaking ties alphabetically
    order = sorted(range(len(vals)), key=lambda i: (-int(counts[i]), str(vals[i])))
    return str(vals[order[0]])


def _fit_single_feature_blr(
    work: pd.DataFrame,
    col: str,
    site_col: str,
    eff_covars: list[str],
    *,
    warp_name: str | None,
    heteroskedastic: bool,
    n_iter: int,
    reference_site: str,
    return_zscores: bool,
) -> np.ndarray:
    BLR, NormData, NormativeModel = _import_pcntoolkit()

    nd = NormData.from_dataframe(
        name=f"ghibli_{col}",
        dataframe=work[[_DUMMY_SUBJ_COL, site_col, *eff_covars, col]],
        covariates=eff_covars,
        batch_effects=[site_col],
        response_vars=[col],
        subject_ids=_DUMMY_SUBJ_COL,
    )
    inscaler = "standardize" if eff_covars != [_DUMMY_COVAR_COL] else "none"
    attempts: list[tuple[str | None, bool]] = [(warp_name, heteroskedastic)]
    if warp_name is not None:
        attempts.append((None, heteroskedastic))
    if heteroskedastic:
        attempts.append((None, False))

    for cur_warp, cur_het in attempts:
        try:
            template = BLR(
                fixed_effect=True,
                heteroskedastic=cur_het,
                fixed_effect_var=cur_het,
                warp_name=cur_warp,
                warp_reparam=cur_warp is not None,
                n_iter=n_iter,
            )
            model = NormativeModel(
                template_regression_model=template,
                savemodel=False,
                evaluate_model=False,
                saveresults=False,
                saveplots=False,
                inscaler=inscaler,
                outscaler="standardize",
            )
            model.fit(nd)
            nd_out = model.harmonize(nd, reference_batch_effect={site_col: reference_site})
            key = "Z" if return_zscores else "Y_harmonized"
            arr = np.asarray(nd_out[key].to_numpy(), dtype=np.float64).reshape(-1)
            if arr.shape == (len(work),) and np.all(np.isfinite(arr)):
                return arr
        except Exception:
            continue

    raw = np.asarray(work[col].to_numpy(dtype=np.float64), dtype=np.float64)
    if return_zscores:
        std = float(np.std(raw))
        return np.asarray((raw - float(np.mean(raw))) / (std if std > 1e-10 else 1.0), dtype=np.float64)
    return raw


def harmonize_pcntoolkit(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    *,
    reference_site: str | None = None,
    warp_name: str | None = "WarpSinhArcsinh",
    heteroskedastic: bool = True,
    return_zscores: bool = False,
    n_iter: int = 120,
    quiet: bool = True,
) -> pd.DataFrame:
    """Harmonize IQMs using PCNtoolkit Warped Bayesian Linear Regression (`BLR`).

    Fits one heteroskedastic Sinh-Arcsinh Warped BLR model per active IQM feature with
    `site_col` as a batch effect. When `return_zscores=False` (Mode A), maps all scans to
    `reference_site` in original IQM units via `NormativeModel.harmonize()`. When
    `return_zscores=True` (Mode B), returns Gaussianized, site-adjusted normative $Z$-scores.
    """
    _import_pcntoolkit()

    sites = df[site_col].astype(str).to_numpy()
    if len(pd.unique(sites)) < 2 or len(feature_cols) == 0:
        return df.copy()

    ref_site = reference_site if reference_site is not None else _default_reference_site(sites)
    work, eff_covars = _prepare_work_df(df, feature_cols, site_col, covar_cols)

    X_out = df[feature_cols].to_numpy(dtype=np.float64).copy()

    def _run_all() -> None:
        for idx, col in enumerate(feature_cols):
            vals = work[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals)) or float(np.std(vals)) <= 1e-10:
                continue
            X_out[:, idx] = _fit_single_feature_blr(
                work,
                col,
                site_col,
                eff_covars,
                warp_name=warp_name,
                heteroskedastic=heteroskedastic,
                n_iter=n_iter,
                reference_site=ref_site,
                return_zscores=return_zscores,
            )

    if quiet:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            _run_all()
    else:
        _run_all()

    out = df.copy()
    out[feature_cols] = X_out
    return out


def harmonize_wblr_covbat(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    *,
    reference_site: str | None = None,
    warp_name: str | None = "WarpSinhArcsinh",
    heteroskedastic: bool = True,
    pca_var_threshold: float = 0.80,
    n_iter: int = 120,
    quiet: bool = True,
) -> pd.DataFrame:
    """Two-stage hybrid: PCNtoolkit Warped-BLR Gaussianized $Z$-scores + CovBat covariance alignment.

    Addresses both failure modes identified in Stage 2C/2D:
    1. Marginal non-Gaussianity, skewness, and site heteroskedasticity are removed per IQM via
       Sinh-Arcsinh Warped BLR (`return_zscores=True`).
    2. Residual cross-IQM covariance differences are aligned in Gaussianized $Z$-space via CovBat.
    """
    z_df = harmonize_pcntoolkit(
        df=df,
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        reference_site=reference_site,
        warp_name=warp_name,
        heteroskedastic=heteroskedastic,
        return_zscores=True,
        n_iter=n_iter,
        quiet=quiet,
    )
    return harmonize_covbat(
        df=z_df,
        feature_cols=feature_cols,
        site_col=site_col,
        covar_cols=covar_cols,
        pca_var_threshold=pca_var_threshold,
    )


def fit_predict_normative_zscores(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    *,
    warp_name: str | None = "WarpSinhArcsinh",
    heteroskedastic: bool = True,
    n_iter: int = 120,
    quiet: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit Warped BLR strictly on `train_df` and compute out-of-sample $Z$-scores on `test_df`.

    For sites seen in `train_df`, uses `NormativeModel.predict()` directly with zero test leakage.
    Returns `(train_z_df, test_z_df)` preserving original rows and columns.
    """
    BLR, NormData, NormativeModel = _import_pcntoolkit()

    work_tr, eff_covars = _prepare_work_df(train_df, feature_cols, site_col, covar_cols)
    work_te, _ = _prepare_work_df(test_df, feature_cols, site_col, covar_cols)
    inscaler = "standardize" if eff_covars != [_DUMMY_COVAR_COL] else "none"

    Z_tr = train_df[feature_cols].to_numpy(dtype=np.float64).copy()
    Z_te = test_df[feature_cols].to_numpy(dtype=np.float64).copy()

    def _run_all() -> None:
        for idx, col in enumerate(feature_cols):
            vals_tr = work_tr[col].to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(vals_tr)) or float(np.std(vals_tr)) <= 1e-10:
                continue
            nd_tr = NormData.from_dataframe(
                name=f"tr_{col}",
                dataframe=work_tr[[_DUMMY_SUBJ_COL, site_col, *eff_covars, col]],
                covariates=eff_covars,
                batch_effects=[site_col],
                response_vars=[col],
                subject_ids=_DUMMY_SUBJ_COL,
            )
            nd_te = NormData.from_dataframe(
                name=f"te_{col}",
                dataframe=work_te[[_DUMMY_SUBJ_COL, site_col, *eff_covars, col]],
                covariates=eff_covars,
                batch_effects=[site_col],
                response_vars=[col],
                subject_ids=_DUMMY_SUBJ_COL,
            )
            attempts: list[tuple[str | None, bool]] = [(warp_name, heteroskedastic)]
            if warp_name is not None:
                attempts.append((None, heteroskedastic))
            if heteroskedastic:
                attempts.append((None, False))

            succeeded = False
            for cur_warp, cur_het in attempts:
                try:
                    template = BLR(
                        fixed_effect=True,
                        heteroskedastic=cur_het,
                        fixed_effect_var=cur_het,
                        warp_name=cur_warp,
                        warp_reparam=cur_warp is not None,
                        n_iter=n_iter,
                    )
                    model = NormativeModel(
                        template_regression_model=template,
                        savemodel=False,
                        evaluate_model=False,
                        saveresults=False,
                        saveplots=False,
                        inscaler=inscaler,
                        outscaler="standardize",
                    )
                    model.fit(nd_tr)
                    p_tr = np.asarray(model.predict(nd_tr)["Z"].to_numpy(), dtype=np.float64).reshape(-1)
                    p_te = np.asarray(model.predict(nd_te)["Z"].to_numpy(), dtype=np.float64).reshape(-1)
                    if np.all(np.isfinite(p_tr)) and np.all(np.isfinite(p_te)):
                        Z_tr[:, idx] = p_tr
                        Z_te[:, idx] = p_te
                        succeeded = True
                        break
                except Exception:
                    continue
            if not succeeded:
                mu = float(np.mean(vals_tr))
                sd = max(float(np.std(vals_tr)), 1e-10)
                Z_tr[:, idx] = (vals_tr - mu) / sd
                Z_te[:, idx] = (work_te[col].to_numpy(dtype=np.float64) - mu) / sd

    if quiet:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            _run_all()
    else:
        _run_all()

    out_tr = train_df.copy()
    out_te = test_df.copy()
    out_tr[feature_cols] = Z_tr
    out_te[feature_cols] = Z_te
    return out_tr, out_te
