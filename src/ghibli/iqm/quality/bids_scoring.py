"""BIDS site inference, dual-index table/cohort scoring, and 4-quadrant visualization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from ghibli.iqm.quality.presets import load_default_q_abs_model
from ghibli.iqm.quality.q_abs import ScannerInvariantQualityModel
from ghibli.iqm.quality.q_rel import (
    SiteRelativeQualityCalibrator,
    classify_dual_quality,
    compute_longitudinal_qc_deltas,
)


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

    if "sidecar_site" in df.columns:
        vals = df["sidecar_site"].fillna("").astype(str).str.strip()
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
    preset_name: str | None = None,
    clinical_lesion_robust: bool = False,
    link: Literal["cloglog", "logit"] = "cloglog",
    calibration_mode: Literal["loo_log_t", "chi2"] = "loo_log_t",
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
        pdf = pd.read_csv(participants_tsv, sep="\t", dtype={"participant_id": str})
        if "participant_id" in pdf.columns:
            pdf = pdf.copy()
            pdf["_sub_key"] = pdf["participant_id"].astype(str).str.replace(r"^sub-", "", regex=True)
            df["_sub_key"] = df["subject"].astype(str).str.replace(r"^sub-", "", regex=True)
            # Fall back to stripped leading zeros when exact match finds nothing (e.g., 0202 vs 202)
            if not df["_sub_key"].isin(set(pdf["_sub_key"])).any():
                pdf["_sub_key"] = pdf["_sub_key"].str.lstrip("0")
                df["_sub_key"] = df["_sub_key"].str.lstrip("0")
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
                    modality=mod_name,
                    clinical_lesion_robust=clinical_lesion_robust,
                    link=link,
                    preset_name=preset_name,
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
        cal = SiteRelativeQualityCalibrator(min_site_n=min_site_n, calibration_mode=calibration_mode)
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
            calibration_mode=calibration_mode,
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
    subject_col: str | None = None,
    time_col: str | None = None,
    preset_json: str | Path | None = None,
    preset_name: str | None = None,
    clinical_lesion_robust: bool = False,
    link: Literal["cloglog", "logit"] = "cloglog",
    calibration_mode: Literal["loo_log_t", "chi2"] = "loo_log_t",
    exclude_mask_dir: str | Path | None = None,
    min_site_n: int = 8,
    q_abs_thresh: float = 50.0,
    q_rel_pct_thresh: float = 10.0,
    longitudinal_drop_thresh: float = -10.0,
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
        exclude_mask_dir=exclude_mask_dir,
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
        subject_col=subject_col,
        time_col=time_col,
        q_abs_model=custom_mod,
        preset_name=preset_name,
        clinical_lesion_robust=clinical_lesion_robust,
        link=link,
        calibration_mode=calibration_mode,
        min_site_n=min_site_n,
        q_abs_thresh=q_abs_thresh,
        q_rel_pct_thresh=q_rel_pct_thresh,
        longitudinal_drop_thresh=longitudinal_drop_thresh,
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


