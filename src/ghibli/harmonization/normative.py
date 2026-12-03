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
import copy
import io
import tempfile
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


def transfer_normative_zscores(
    source_df: pd.DataFrame,
    target_df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str = "site_id",
    covar_cols: list[str] | None = None,
    *,
    source_fit_mask: np.ndarray | None = None,
    target_cal_mask: np.ndarray | None = None,
    warp_name: str | None = "WarpSinhArcsinh",
    heteroskedastic: bool = True,
    n_iter: int = 120,
    min_scale_n: int = 12,
    quiet: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Mode B unseen-site transfer: fit Warped BLR on source reference & adapt to unseen target sites.

    1. Fits one heteroskedastic Sinh-Arcsinh Warped BLR per feature strictly on
       `source_df[source_fit_mask]` (e.g., clean reference scans on the source scanner), learning
       the non-Gaussianity warp and baseline normative distribution.
    2. Maps ALL rows of `source_df` into warped normative $Z$-scores via `model.predict()`.
    3. Adapts each unseen target scanner in `target_df` using ONLY `target_df[target_cal_mask]`
       via PCNtoolkit's `BLR.transfer()` (estimating per-site warped-space location offset and
       variance scale with small-sample shrinkage toward 1.0 when `n_cal < min_scale_n`), and
       predicts site-adapted normative $Z$-scores for ALL rows of `target_df` with zero leakage.
    """
    BLR, NormData, NormativeModel = _import_pcntoolkit()

    src_mask = (
        np.ones(len(source_df), dtype=bool)
        if source_fit_mask is None
        else np.asarray(source_fit_mask, dtype=bool)
    )
    tgt_mask = (
        np.ones(len(target_df), dtype=bool)
        if target_cal_mask is None
        else np.asarray(target_cal_mask, dtype=bool)
    )
    if len(src_mask) != len(source_df) or int(src_mask.sum()) < 5:
        raise ValueError("source_fit_mask must match source_df length and select >= 5 rows.")
    if len(tgt_mask) != len(target_df) or int(tgt_mask.sum()) < 2:
        raise ValueError("target_cal_mask must match target_df length and select >= 2 rows.")

    # Ensure every target site has at least 2 calibration rows (fall back to all rows of tiny sites)
    tgt_cal_eff = tgt_mask.copy()
    tgt_sites_all = target_df[site_col].astype(str).to_numpy()
    site_cal_counts: dict[str, int] = {}
    for sid in pd.unique(tgt_sites_all):
        sid_s = str(sid)
        m_site = tgt_sites_all == sid_s
        n_sel = int(np.sum(m_site & tgt_cal_eff))
        if n_sel < 2:
            tgt_cal_eff |= m_site
            n_sel = int(np.sum(m_site))
        site_cal_counts[sid_s] = n_sel

    work_src_all, eff_covars = _prepare_work_df(source_df, feature_cols, site_col, covar_cols)
    work_src_fit = work_src_all.loc[src_mask].reset_index(drop=True)
    work_tgt_all, _ = _prepare_work_df(target_df, feature_cols, site_col, covar_cols)
    work_tgt_cal = work_tgt_all.loc[tgt_cal_eff].reset_index(drop=True)
    inscaler = "standardize" if eff_covars != [_DUMMY_COVAR_COL] else "none"

    Z_src = source_df[feature_cols].to_numpy(dtype=np.float64).copy()
    Z_tgt = target_df[feature_cols].to_numpy(dtype=np.float64).copy()

    def _run_all() -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            for idx, col in enumerate(feature_cols):
                vals_fit = work_src_fit[col].to_numpy(dtype=np.float64)
                if not np.all(np.isfinite(vals_fit)) or float(np.std(vals_fit)) <= 1e-10:
                    continue

                cols_req = [_DUMMY_SUBJ_COL, site_col, *eff_covars, col]
                nd_fit = NormData.from_dataframe(
                    name=f"fit_{col}",
                    dataframe=work_src_fit[cols_req],
                    covariates=eff_covars,
                    batch_effects=[site_col],
                    response_vars=[col],
                    subject_ids=_DUMMY_SUBJ_COL,
                )
                nd_src_all = NormData.from_dataframe(
                    name=f"src_{col}",
                    dataframe=work_src_all[cols_req],
                    covariates=eff_covars,
                    batch_effects=[site_col],
                    response_vars=[col],
                    subject_ids=_DUMMY_SUBJ_COL,
                )
                nd_cal = NormData.from_dataframe(
                    name=f"cal_{col}",
                    dataframe=work_tgt_cal[cols_req],
                    covariates=eff_covars,
                    batch_effects=[site_col],
                    response_vars=[col],
                    subject_ids=_DUMMY_SUBJ_COL,
                )
                nd_tgt_all = NormData.from_dataframe(
                    name=f"tgt_{col}",
                    dataframe=work_tgt_all[cols_req],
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
                            save_dir=tmp_dir,
                        )
                        model.fit(nd_fit)
                        p_src = np.asarray(
                            model.predict(nd_src_all)["Z"].to_numpy(), dtype=np.float64
                        ).reshape(-1)

                        # In-memory unseen-site transfer (avoids NormativeModel.transfer's disk IO)
                        tx_model = NormativeModel(
                            template_regression_model=copy.deepcopy(model.template_regression_model),
                            savemodel=False,
                            evaluate_model=False,
                            saveresults=False,
                            saveplots=False,
                            inscaler=model.inscaler,
                            outscaler=model.outscaler,
                            y_transform=model.y_transform,
                            save_dir=tmp_dir,
                        )
                        tx_model.covariates = copy.deepcopy(model.covariates)
                        tx_model.inscalers = copy.deepcopy(model.inscalers)
                        tx_model.outscalers = copy.deepcopy(model.outscalers)
                        tx_model.response_vars = [col]
                        tx_model.preprocess(nd_cal)
                        tx_model.register_batch_effects(nd_cal)
                        X_c, be_c, be_maps_c, Y_c, _ = tx_model.extract_data(
                            nd_cal.sel({"response_vars": col})
                        )
                        tx_reg = model[col].transfer(X_c, be_c, be_maps_c, Y_c)

                        # Stabilize small-sample site scale factors toward 1.0
                        be_inv = {
                            int(code): str(name)
                            for name, code in be_maps_c.get(site_col, {}).items()
                        }
                        for key, (res_mean, corr_fac) in list(tx_reg.correction_coefficients.items()):
                            # key is e.g. '(0,)'
                            site_code_str = key.strip("(),").split(",")[0].strip()
                            site_name = be_inv.get(int(site_code_str), "") if site_code_str.isdigit() else ""
                            n_cal = site_cal_counts.get(site_name, min_scale_n)
                            if not np.isfinite(corr_fac) or corr_fac <= 1e-4:
                                safe_fac = 1.0
                            else:
                                clipped = float(np.clip(corr_fac, 0.4, 2.5))
                                w = (
                                    1.0
                                    if min_scale_n <= 2
                                    else float(np.clip((n_cal - 2.0) / (min_scale_n - 2.0), 0.0, 1.0))
                                )
                                safe_fac = 1.0 + w * (clipped - 1.0)
                            tx_reg.correction_coefficients[key] = (float(res_mean), float(safe_fac))

                        tx_model[col] = tx_reg
                        tx_model.is_fitted = True
                        p_tgt = np.asarray(
                            tx_model.predict(nd_tgt_all)["Z"].to_numpy(), dtype=np.float64
                        ).reshape(-1)
                        if np.all(np.isfinite(p_src)) and np.all(np.isfinite(p_tgt)):
                            Z_src[:, idx] = p_src
                            Z_tgt[:, idx] = p_tgt
                            succeeded = True
                            break
                    except Exception:
                        continue

                if not succeeded:
                    mu_s = float(np.mean(vals_fit))
                    sd_s = max(float(np.std(vals_fit)), 1e-10)
                    Z_src[:, idx] = (work_src_all[col].to_numpy(dtype=np.float64) - mu_s) / sd_s
                    vals_t = work_tgt_all[col].to_numpy(dtype=np.float64)
                    out_t = np.empty_like(vals_t)
                    for sid in pd.unique(tgt_sites_all):
                        m_s = tgt_sites_all == str(sid)
                        m_c = m_s & tgt_cal_eff
                        mu_t = float(np.mean(vals_t[m_c]))
                        sd_t = max(float(np.std(vals_t[m_c])), 1e-10)
                        out_t[m_s] = (vals_t[m_s] - mu_t) / sd_t
                    Z_tgt[:, idx] = out_t

    if quiet:
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            _run_all()
    else:
        _run_all()

    out_src = source_df.copy()
    out_tgt = target_df.copy()
    out_src[feature_cols] = Z_src
    out_tgt[feature_cols] = Z_tgt
    return out_src, out_tgt
