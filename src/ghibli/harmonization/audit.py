"""Statistical & ML verification audit comparing Raw vs. ComBat vs. CovBat IQMs."""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import cohen_kappa_score, f1_score, r2_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ghibli.harmonization.combat import (
    fit_transform_combat_split,
    fit_transform_covbat_split,
    harmonize_combat,
    harmonize_covbat,
)
from ghibli.harmonization.normative import (
    fit_predict_normative_zscores,
    fit_transform_wblr_covbat_split,
    harmonize_pcntoolkit,
    harmonize_wblr_covbat,
)


@dataclass
class HarmonizationAuditResult:
    report: dict[str, Any]
    report_path: Path
    plot_path: Path | None
    combat_df: pd.DataFrame
    covbat_df: pd.DataFrame
    wblr_df: pd.DataFrame | None = None
    hybrid_df: pd.DataFrame | None = None


def merge_manifest_and_iqms(
    manifest_df: pd.DataFrame,
    iqms_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Optionally join an external blind IQM TSV (ghibli extract-iqms or MRIQC/QSIPrep) onto manifest."""
    if iqms_df is None:
        return manifest_df.copy()

    ext = iqms_df.copy()
    # Support both `scan_id` (ghibli) and `bids_name` (MRIQC group TSVs)
    if "scan_id" not in ext.columns and "bids_name" in ext.columns:
        ext["scan_id"] = ext["bids_name"].astype(str)

    if "scan_id" not in ext.columns:
        raise ValueError("External IQMs table must contain a 'scan_id' or 'bids_name' column")

    meta_skip = {"scan_id", "bids_name", "nifti_path", "subject", "session", "modality"}
    rename_map: dict[str, str] = {}
    iqm_keep = ["scan_id"]
    for col in ext.columns:
        if col in meta_skip:
            continue
        if col.startswith("iqm_"):
            iqm_keep.append(col)
        elif pd.api.types.is_numeric_dtype(ext[col]):
            new_name = f"iqm_{col}"
            rename_map[col] = new_name
            iqm_keep.append(new_name)

    ext = ext.rename(columns=rename_map)
    ext = ext[[c for c in iqm_keep if c in ext.columns]]
    # Drop any overlapping iqm_* columns from manifest before joining fresh external IQMs
    base = manifest_df.drop(
        columns=[c for c in manifest_df.columns if c in ext.columns and c != "scan_id"],
        errors="ignore",
    )
    return base.merge(ext, on="scan_id", how="inner")


def _select_iqm_columns(df: pd.DataFrame) -> list[str]:
    iqm_cols = [c for c in df.columns if c.startswith("iqm_")]
    usable: list[str] = []
    for col in iqm_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        if vals.isna().mean() < 0.1 and float(vals.std(skipna=True)) > 1e-8:
            usable.append(col)
    return usable


def _site_location_scale_stats(
    X_std: np.ndarray,
    sites: np.ndarray,
) -> dict[str, float]:
    unique_sites = sorted(pd.unique(sites).tolist())
    n_feat = X_std.shape[1]
    f_stats: list[float] = []
    eta2_list: list[float] = []
    levene_stats: list[float] = []

    for j in range(n_feat):
        groups = [X_std[sites == s, j] for s in unique_sites if np.sum(sites == s) >= 2]
        if len(groups) < 2:
            continue
        f_val, _ = stats.f_oneway(*groups)
        if np.isfinite(f_val):
            f_stats.append(float(f_val))
        grand = float(np.mean(X_std[:, j]))
        ss_between = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups)
        ss_total = float(np.sum((X_std[:, j] - grand) ** 2)) + 1e-10
        eta2_list.append(float(ss_between / ss_total))

        lev_val, _ = stats.levene(*groups)
        if np.isfinite(lev_val):
            levene_stats.append(float(lev_val))

    return {
        "mean_anova_f": round(float(np.mean(f_stats)) if f_stats else 0.0, 4),
        "max_anova_f": round(float(np.max(f_stats)) if f_stats else 0.0, 4),
        "mean_site_eta2": round(float(np.mean(eta2_list)) if eta2_list else 0.0, 5),
        "mean_levene_stat": round(float(np.mean(levene_stats)) if levene_stats else 0.0, 4),
    }


def _covariance_and_correlation_divergence(
    X: np.ndarray,
    sites: np.ndarray,
    covars: np.ndarray | None = None,
) -> tuple[float, float]:
    """Mean pairwise Frobenius distance between per-site residual covariance & correlation matrices."""
    unique_sites = sorted(pd.unique(sites).tolist())
    n_samples = X.shape[0]
    if covars is not None and covars.size > 0:
        cov = np.asarray(covars, dtype=np.float64)
        if cov.ndim == 1:
            cov = cov[:, None]
        X_des = np.hstack([np.ones((n_samples, 1), dtype=np.float64), cov - cov.mean(axis=0)])
        B, _, _, _ = np.linalg.lstsq(X_des, X, rcond=None)
        E = X - X_des @ B
    else:
        E = X - np.mean(X, axis=0, keepdims=True)

    E_centered = np.empty_like(E)
    for s in unique_sites:
        m = sites == s
        E_centered[m] = E[m] - np.mean(E[m], axis=0, keepdims=True)
    within_sd = np.std(E_centered, axis=0, keepdims=True) + 1e-8
    E_std = E / within_sd

    covs: list[np.ndarray] = []
    corrs: list[np.ndarray] = []
    for s in unique_sites:
        sub = E_std[sites == s]
        if sub.shape[0] >= 3:
            covs.append(np.cov(sub, rowvar=False))
            corrs.append(np.nan_to_num(np.corrcoef(sub, rowvar=False), nan=0.0))

    if len(covs) < 2:
        return (0.0, 0.0)

    cov_dists: list[float] = []
    corr_dists: list[float] = []
    for i in range(len(covs)):
        for j in range(i + 1, len(covs)):
            cov_dists.append(float(np.linalg.norm(covs[i] - covs[j], ord="fro")))
            corr_dists.append(float(np.linalg.norm(corrs[i] - corrs[j], ord="fro")))
    return (round(float(np.mean(cov_dists)), 4), round(float(np.mean(corr_dists)), 4))


def _cv_site_predictability(X: np.ndarray, sites: np.ndarray, seed: int = 42) -> tuple[float, float]:
    """Cross-validated multi-class OVR AUC predicting site_id via Linear (LR) and Nonlinear (RF)."""
    y = pd.Categorical(sites).codes
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or int(counts.min()) < 3:
        return (0.5, 0.5)
    n_splits = min(5, int(counts.min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    def _eval_model(model: Pipeline) -> float:
        probs = np.zeros((len(y), len(classes)), dtype=np.float64)
        for tr, te in skf.split(X, y):
            model.fit(X[tr], y[tr])
            probs[te] = model.predict_proba(X[te])
        if len(classes) == 2:
            return round(float(roc_auc_score(y, probs[:, 1])), 4)
        return round(float(roc_auc_score(y, probs, multi_class="ovr", average="macro")), 4)

    lr_auc = _eval_model(
        Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, C=1.0))])
    )
    rf_auc = _eval_model(
        Pipeline(
            [
                ("scaler", StandardScaler()),
                ("rf", RandomForestClassifier(n_estimators=120, max_depth=6, random_state=seed)),
            ]
        )
    )
    return (lr_auc, rf_auc)


def _cv_burden_preservation(X: np.ndarray, burden: np.ndarray, seed: int = 42) -> float:
    """Cross-validated Ridge R^2 predicting continuous defect_burden from IQMs."""
    if len(burden) < 6 or float(np.std(burden)) <= 1e-8:
        return 0.0
    kf = KFold(n_splits=min(5, len(burden)), shuffle=True, random_state=seed)
    preds = np.zeros_like(burden, dtype=np.float64)
    reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
    for tr, te in kf.split(X):
        reg.fit(X[tr], burden[tr])
        preds[te] = reg.predict(X[te])
    return round(float(r2_score(burden, preds)), 4)


def _cv_qc_preservation(X: np.ndarray, qc_labels: np.ndarray, seed: int = 42) -> dict[str, float]:
    """Cross-validated LogisticRegression predicting categorical ratings if provided."""
    y = pd.Categorical(qc_labels).codes
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or int(counts.min()) < 2:
        return {"qc_macro_f1": 0.0, "qc_cohen_kappa": 0.0}
    n_splits = min(5, int(counts.min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.zeros_like(y)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, C=1.0)),
        ]
    )
    for tr, te in skf.split(X, y):
        clf.fit(X[tr], y[tr])
        preds[te] = clf.predict(X[te])

    return {
        "qc_macro_f1": round(float(f1_score(y, preds, average="macro")), 4),
        "qc_cohen_kappa": round(float(cohen_kappa_score(y, preds)), 4),
    }


def _evaluate_stage(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str,
    qc_col: str | None,
    covar_cols: list[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    X = df[feature_cols].to_numpy(dtype=np.float64)
    sites = df[site_col].astype(str).to_numpy()
    covars = df[covar_cols].to_numpy(dtype=np.float64) if covar_cols else None

    X_std = StandardScaler().fit_transform(X)
    loc_scale = _site_location_scale_stats(X_std, sites)
    cov_fro, corr_fro = _covariance_and_correlation_divergence(X, sites, covars=covars)
    site_linear_auc, site_rf_auc = _cv_site_predictability(X, sites, seed=seed)

    result: dict[str, Any] = {
        **loc_scale,
        "covariance_frobenius_dist": cov_fro,
        "correlation_frobenius_dist": corr_fro,
        "site_linear_auc": site_linear_auc,
        "site_rf_auc": site_rf_auc,
    }
    if "defect_burden" in df.columns:
        burden = pd.to_numeric(df["defect_burden"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        result["defect_burden_r2"] = _cv_burden_preservation(X, burden, seed=seed)
    if qc_col and qc_col in df.columns:
        qc = df[qc_col].astype(str).to_numpy()
        result.update(_cv_qc_preservation(X, qc, seed=seed))
    return result


def _evaluate_stage_oos(
    df: pd.DataFrame,
    feature_cols: list[str],
    site_col: str,
    qc_col: str | None,
    covar_cols: list[str] | None = None,
    transform_split_fn: Callable[[pd.DataFrame, pd.DataFrame], tuple[pd.DataFrame, pd.DataFrame]]
    | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Strict leakage-free out-of-sample CV fitting harmonizer & models inside each training fold."""
    sites = df[site_col].astype(str).to_numpy()
    y_site = pd.Categorical(sites).codes
    site_classes, site_counts = np.unique(y_site, return_counts=True)
    if len(site_classes) < 2 or int(site_counts.min()) < 3:
        return _evaluate_stage(df, feature_cols, site_col, qc_col, covar_cols=covar_cols, seed=seed)

    n_splits = min(5, int(site_counts.min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    n_samples = len(df)
    n_feat = len(feature_cols)
    X_oof = np.zeros((n_samples, n_feat), dtype=np.float64)
    lr_probs = np.zeros((n_samples, len(site_classes)), dtype=np.float64)
    rf_probs = np.zeros((n_samples, len(site_classes)), dtype=np.float64)

    has_burden = "defect_burden" in df.columns
    burden = (
        pd.to_numeric(df["defect_burden"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)
        if has_burden
        else np.zeros(n_samples, dtype=np.float64)
    )
    eval_burden = has_burden and len(burden) >= 6 and float(np.std(burden)) > 1e-8
    burden_preds = np.zeros(n_samples, dtype=np.float64)

    has_qc = bool(qc_col and qc_col in df.columns)
    y_qc = pd.Categorical(df[qc_col].astype(str)).codes if has_qc and qc_col is not None else np.zeros(n_samples, dtype=int)
    qc_classes, qc_counts = np.unique(y_qc, return_counts=True) if has_qc else (np.array([]), np.array([]))
    eval_qc = has_qc and len(qc_classes) >= 2 and int(qc_counts.min()) >= 2
    qc_preds = np.zeros(n_samples, dtype=int)
    qc_scored = np.zeros(n_samples, dtype=bool)

    for tr, te in skf.split(np.zeros((n_samples, 1)), y_site):
        tr_df = df.iloc[tr].reset_index(drop=True)
        te_df = df.iloc[te].reset_index(drop=True)
        if transform_split_fn is not None:
            tr_h, te_h = transform_split_fn(tr_df, te_df)
        else:
            tr_h, te_h = tr_df, te_df

        X_tr = tr_h[feature_cols].to_numpy(dtype=np.float64)
        X_te = te_h[feature_cols].to_numpy(dtype=np.float64)
        X_oof[te] = X_te

        lr = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, C=1.0))])
        lr.fit(X_tr, y_site[tr])
        lr_probs[te] = lr.predict_proba(X_te)

        rf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("rf", RandomForestClassifier(n_estimators=120, max_depth=6, random_state=seed)),
            ]
        )
        rf.fit(X_tr, y_site[tr])
        rf_probs[te] = rf.predict_proba(X_te)

        if eval_burden:
            reg = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=5.0))])
            reg.fit(X_tr, burden[tr])
            burden_preds[te] = reg.predict(X_te)

        if eval_qc and len(np.unique(y_qc[tr])) >= 2:
            clf = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(max_iter=1000, C=1.0))])
            clf.fit(X_tr, y_qc[tr])
            qc_preds[te] = clf.predict(X_te)
            qc_scored[te] = True

    covars = df[covar_cols].to_numpy(dtype=np.float64) if covar_cols else None
    X_oof_std = StandardScaler().fit_transform(X_oof)
    loc_scale = _site_location_scale_stats(X_oof_std, sites)
    cov_fro, corr_fro = _covariance_and_correlation_divergence(X_oof, sites, covars=covars)

    if len(site_classes) == 2:
        site_lr_auc = round(float(roc_auc_score(y_site, lr_probs[:, 1])), 4)
        site_rf_auc = round(float(roc_auc_score(y_site, rf_probs[:, 1])), 4)
    else:
        site_lr_auc = round(float(roc_auc_score(y_site, lr_probs, multi_class="ovr", average="macro")), 4)
        site_rf_auc = round(float(roc_auc_score(y_site, rf_probs, multi_class="ovr", average="macro")), 4)

    result: dict[str, Any] = {
        **loc_scale,
        "covariance_frobenius_dist": cov_fro,
        "correlation_frobenius_dist": corr_fro,
        "site_linear_auc": site_lr_auc,
        "site_rf_auc": site_rf_auc,
    }
    if has_burden:
        result["defect_burden_r2"] = (
            round(float(r2_score(burden, burden_preds)), 4) if eval_burden else 0.0
        )
    if has_qc:
        if eval_qc and np.all(qc_scored):
            result["qc_macro_f1"] = round(float(f1_score(y_qc, qc_preds, average="macro")), 4)
            result["qc_cohen_kappa"] = round(float(cohen_kappa_score(y_qc, qc_preds)), 4)
        else:
            result["qc_macro_f1"] = 0.0
            result["qc_cohen_kappa"] = 0.0
    return result


def _plot_pca_comparison(
    stages: list[tuple[str, pd.DataFrame]],
    feature_cols: list[str],
    site_col: str,
    out_path: Path,
) -> None:
    n_panels = len(stages)
    fig, axes = plt.subplots(1, n_panels, figsize=(4.5 * n_panels, 4.2), dpi=120)
    if n_panels == 1:
        axes = [axes]
    unique_sites = sorted(stages[0][1][site_col].astype(str).unique().tolist())

    for ax, (title, frame) in zip(axes, stages, strict=True):
        X = StandardScaler().fit_transform(frame[feature_cols].to_numpy(dtype=np.float64))
        pcs = PCA(n_components=min(2, X.shape[1])).fit_transform(X)
        for s in unique_sites:
            mask = frame[site_col].astype(str).to_numpy() == s
            ax.scatter(
                pcs[mask, 0],
                pcs[mask, 1] if pcs.shape[1] > 1 else np.zeros(mask.sum()),
                label=s,
                alpha=0.75,
                s=26,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("PC1", fontsize=8)
        ax.set_ylabel("PC2", fontsize=8)
        ax.tick_params(labelsize=7)
    axes[-1].legend(fontsize=7, loc="best")
    fig.suptitle("Multi-Site IQM Space Harmonization Comparison", fontsize=11)
    fig.tight_layout()
    fig.savefig(str(out_path), bbox_inches="tight")
    plt.close(fig)


def run_harmonization_audit(
    manifest_df: pd.DataFrame,
    out_dir: str | Path,
    iqms_df: pd.DataFrame | None = None,
    modality: str | None = None,
    site_col: str = "site_id",
    qc_col: str | None = None,
    protect_covars: list[str] | None = None,
    backend: str = "auto",
    include_normative: bool = False,
    out_of_sample: bool = False,
    seed: int = 42,
) -> HarmonizationAuditResult:
    """Run ComBat & CovBat (and optional PCNtoolkit W-BLR / Hybrid) audit on blind IQMs."""
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    df = merge_manifest_and_iqms(manifest_df, iqms_df)
    if modality is not None and "modality" in df.columns:
        df = df[df["modality"] == modality].reset_index(drop=True)
    elif "modality" in df.columns and df["modality"].nunique() > 1:
        counts = df["modality"].value_counts()
        modality = str(counts.index[0])
        df = df[df["modality"] == modality].reset_index(drop=True)

    feature_cols = _select_iqm_columns(df)
    if len(feature_cols) < 2:
        raise ValueError(
            "Need at least 2 varying iqm_* columns for harmonization. "
            "Pass an external --iqms TSV (from `ghibli extract-iqms` or MRIQC/QSIPrep)."
        )

    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    if qc_col is None:
        for cand in ("qc_label", "proxy_qc_label"):
            if cand in df.columns:
                qc_col = cand
                break

    covar_cols = protect_covars
    if covar_cols is None:
        covar_cols = [c for c in ("defect_burden",) if c in df.columns and df[c].nunique() > 1]

    combat_df = harmonize_combat(
        df, feature_cols=feature_cols, site_col=site_col, covar_cols=covar_cols, backend=backend
    )
    covbat_df = harmonize_covbat(
        df, feature_cols=feature_cols, site_col=site_col, covar_cols=covar_cols, backend=backend
    )

    raw_stats = _evaluate_stage(df, feature_cols, site_col, qc_col, covar_cols=covar_cols, seed=seed)
    combat_stats = _evaluate_stage(
        combat_df, feature_cols, site_col, qc_col, covar_cols=covar_cols, seed=seed
    )
    covbat_stats = _evaluate_stage(
        covbat_df, feature_cols, site_col, qc_col, covar_cols=covar_cols, seed=seed
    )

    wblr_df: pd.DataFrame | None = None
    hybrid_df: pd.DataFrame | None = None
    pca_stages: list[tuple[str, pd.DataFrame]] = [
        ("Raw IQMs", df),
        ("After ComBat", combat_df),
        ("After CovBat", covbat_df),
    ]

    report: dict[str, Any] = {
        "modality": modality or "all",
        "n_scans": int(len(df)),
        "sites": sorted(df[site_col].astype(str).unique().tolist()),
        "n_iqm_features": len(feature_cols),
        "iqm_features": feature_cols,
        "protected_covariates": covar_cols,
        "raw": raw_stats,
        "combat": combat_stats,
        "covbat": covbat_stats,
        "deltas": {
            "anova_f_reduction_combat_pct": round(
                100.0 * (1.0 - combat_stats["mean_anova_f"] / max(raw_stats["mean_anova_f"], 1e-6)),
                2,
            ),
            "cov_frobenius_reduction_combat_pct": round(
                100.0
                * (
                    1.0
                    - combat_stats["covariance_frobenius_dist"]
                    / max(raw_stats["covariance_frobenius_dist"], 1e-6)
                ),
                2,
            ),
            "cov_frobenius_reduction_covbat_pct": round(
                100.0
                * (
                    1.0
                    - covbat_stats["covariance_frobenius_dist"]
                    / max(raw_stats["covariance_frobenius_dist"], 1e-6)
                ),
                2,
            ),
            "site_linear_auc_drop_covbat": round(
                raw_stats["site_linear_auc"] - covbat_stats["site_linear_auc"], 4
            ),
            "site_rf_auc_drop_covbat": round(
                raw_stats["site_rf_auc"] - covbat_stats["site_rf_auc"], 4
            ),
        },
    }

    if include_normative:
        wblr_df = harmonize_pcntoolkit(
            df,
            feature_cols=feature_cols,
            site_col=site_col,
            covar_cols=covar_cols,
            return_zscores=True,
        )
        hybrid_df = harmonize_wblr_covbat(
            df,
            feature_cols=feature_cols,
            site_col=site_col,
            covar_cols=covar_cols,
        )
        wblr_stats = _evaluate_stage(
            wblr_df, feature_cols, site_col, qc_col, covar_cols=covar_cols, seed=seed
        )
        hybrid_stats = _evaluate_stage(
            hybrid_df, feature_cols, site_col, qc_col, covar_cols=covar_cols, seed=seed
        )
        report["wblr_z"] = wblr_stats
        report["wblr_covbat_hybrid"] = hybrid_stats
        report["deltas"]["site_rf_auc_drop_hybrid"] = round(
            raw_stats["site_rf_auc"] - hybrid_stats["site_rf_auc"], 4
        )
        wblr_df.to_csv(out_root / "iqms_wblr_z.tsv", sep="\t", index=False)
        hybrid_df.to_csv(out_root / "iqms_wblr_covbat_hybrid.tsv", sep="\t", index=False)
        pca_stages.append(("W-BLR (Z)", wblr_df))
        pca_stages.append(("W-BLR + CovBat", hybrid_df))

    if out_of_sample:
        oos_report: dict[str, Any] = {
            "raw": _evaluate_stage_oos(
                df, feature_cols, site_col, qc_col, covar_cols=covar_cols, transform_split_fn=None, seed=seed
            ),
            "combat": _evaluate_stage_oos(
                df,
                feature_cols,
                site_col,
                qc_col,
                covar_cols=covar_cols,
                transform_split_fn=lambda tr, te: fit_transform_combat_split(
                    tr, te, feature_cols=feature_cols, site_col=site_col, covar_cols=covar_cols, backend=backend
                ),
                seed=seed,
            ),
            "covbat": _evaluate_stage_oos(
                df,
                feature_cols,
                site_col,
                qc_col,
                covar_cols=covar_cols,
                transform_split_fn=lambda tr, te: fit_transform_covbat_split(
                    tr, te, feature_cols=feature_cols, site_col=site_col, covar_cols=covar_cols, backend=backend
                ),
                seed=seed,
            ),
        }
        if include_normative:
            oos_report["wblr_z"] = _evaluate_stage_oos(
                df,
                feature_cols,
                site_col,
                qc_col,
                covar_cols=covar_cols,
                transform_split_fn=lambda tr, te: fit_predict_normative_zscores(
                    tr, te, feature_cols=feature_cols, site_col=site_col, covar_cols=covar_cols
                ),
                seed=seed,
            )
            oos_report["wblr_covbat_hybrid"] = _evaluate_stage_oos(
                df,
                feature_cols,
                site_col,
                qc_col,
                covar_cols=covar_cols,
                transform_split_fn=lambda tr, te: fit_transform_wblr_covbat_split(
                    tr, te, feature_cols=feature_cols, site_col=site_col, covar_cols=covar_cols
                ),
                seed=seed,
            )
        report["out_of_sample_cv"] = oos_report

    report_path = out_root / "harmonization_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    combat_df.to_csv(out_root / "iqms_combat.tsv", sep="\t", index=False)
    covbat_df.to_csv(out_root / "iqms_covbat.tsv", sep="\t", index=False)

    plot_path = out_root / "site_pca_comparison.png"
    _plot_pca_comparison(pca_stages, feature_cols, site_col, plot_path)

    return HarmonizationAuditResult(
        report=report,
        report_path=report_path,
        plot_path=plot_path,
        combat_df=combat_df,
        covbat_df=covbat_df,
        wblr_df=wblr_df,
        hybrid_df=hybrid_df,
    )
