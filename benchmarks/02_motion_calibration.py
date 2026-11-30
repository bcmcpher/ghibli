"""Stage 1B Benchmark: Empirical calibration of ghibli `motion_3d` against MR-ART.

Sweeps coupled Common Random Numbers (CRN) `motion_3d` trajectories across severities
s in [0, 1] on clean MR-ART Score 1 (`acq-standard`) T1w scans and compares:
1. Simulated within-subject IQM relative-delta dose-response curves against empirical
   MR-ART Score 2 (n=66) and Score 3 (n=158) medians & IQRs from Stage 1A v2.
2. Out-of-subject MR-ART clinical classifier transfer (Stage 1A LogisticRegression
   trained strictly on held-out MR-ART subjects, predicting P(Score 1/2/3) and E[Score]
   along the simulated severity axis).
3. Headroom verification below MR-ART Score 2 (mild motion) and above MR-ART Score 3
   (extreme motion), recognizing MR-ART is a single 3T Siemens Prisma instructed-motion study.

All intermediate TSVs, figures, and HTML/MD reports are written under `--out-dir`
(default `benchmark_output/02_motion_calibration/`, gitignored). Pass
`--write-reference-json` to export the lightweight aggregate-only summary JSON
(zero subject-level rows) to `benchmarks/references/`.
"""

from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path
from typing import Any

# Prevent ITK/N4/OpenBLAS from spawning extra threads per worker
os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ghibli.artifacts.base import ScanContext
from ghibli.artifacts.registry import create_artifact
from ghibli.io.bids import BIDSScan, discover_bids_scans, load_bids_scan
from ghibli.io.orientation import (
    canonicalize_to_ras,
    compute_anatomical_priors,
    resolve_encoding_axes,
)
from ghibli.iqm.structural import extract_structural_iqms

matplotlib.use("Agg")

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIDS_DIR = REPO_ROOT.parent / "data" / "mrart" / "bids"
DEFAULT_SCORES_TSV = REPO_ROOT.parent / "data" / "mrart" / "derivatives" / "scores.tsv"
DEFAULT_V2_IQMS_TSV = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "ghibli_iqms.tsv"
DEFAULT_REFERENCE_JSON = REPO_ROOT / "benchmarks" / "references" / "mrart_stage1a_v2_baseline.json"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "02_motion_calibration"
DEFAULT_SEVERITIES = [0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0]

# (canonical_name, ghibli_col, expected_motion_direction, is_primary_calibration_anchor)
CALIBRATION_METRICS: list[tuple[str, str, int, bool]] = [
    ("efc", "iqm_efc", +1, True),
    ("snrd_total", "iqm_snrd_total", -1, True),
    ("cjv", "iqm_cjv", +1, True),
    ("cnr", "iqm_cnr", -1, True),
    ("snr_wm", "iqm_snr_wm", -1, True),
    ("inu_range", "iqm_inu_range", +1, True),
    ("wm2max", "iqm_wm2max", -1, True),
    ("fwhm_avg", "iqm_fwhm_avg", -1, False),
    ("qi_1", "iqm_qi1", +1, False),
    ("qi_2", "iqm_qi2", +1, False),
    ("snr_total", "iqm_snr_total", -1, False),
    ("summary_bg_stdv", "iqm_summary_bg_stdv", +1, False),
]

PLOT_GRID_METRICS = [
    "efc",
    "snrd_total",
    "cjv",
    "cnr",
    "snr_wm",
    "inu_range",
    "wm2max",
    "fwhm_avg",
]

# Shared IQM columns used in Stage 1A multivariate LogisticRegression (21 features, excluding fber)
STAGE1A_SHARED_GHIBLI_COLS = [
    "iqm_cjv",
    "iqm_cnr",
    "iqm_efc",
    "iqm_fwhm_avg",
    "iqm_fwhm_x",
    "iqm_fwhm_y",
    "iqm_fwhm_z",
    "iqm_inu_med",
    "iqm_inu_range",
    "iqm_qi1",
    "iqm_qi2",
    "iqm_snr_total",
    "iqm_snr_wm",
    "iqm_snr_gm",
    "iqm_snrd_total",
    "iqm_wm2max",
    "iqm_summary_bg_mean",
    "iqm_summary_bg_stdv",
    "iqm_summary_bg_p95",
    "iqm_summary_wm_mean",
    "iqm_summary_gm_mean",
]


def _select_cohort_bids_names(
    v2_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    n_subjects: int,
    canonical_pool_size: int = 25,
) -> list[str]:
    """Deterministically select evenly spaced Score 1 acq-standard MR-ART scans.

    When `n_subjects <= canonical_pool_size`, selects evenly spaced scans from the
    canonical 25-subject pool so smaller pilots (e.g. 12 subjects) are strict subsets
    of the 25-subject calibration cohort.
    """
    merged = v2_df.merge(scores_df, on="bids_name", how="inner")
    std1 = merged[(merged["acq"] == "standard") & (merged["score"] == 1)].sort_values("bids_name")
    all_names = std1["bids_name"].astype(str).tolist()
    if not all_names:
        raise RuntimeError("No Score 1 acq-standard MR-ART scans found in cached v2 IQMs.")

    if n_subjects >= len(all_names):
        return all_names

    if n_subjects <= canonical_pool_size and len(all_names) >= canonical_pool_size:
        pool_idx = np.linspace(0, len(all_names) - 1, canonical_pool_size, dtype=int)
        pool = [all_names[int(i)] for i in pool_idx]
        if n_subjects == canonical_pool_size:
            return pool
        sub_idx = np.linspace(0, len(pool) - 1, n_subjects, dtype=int)
        return [pool[int(i)] for i in sub_idx]

    idx = np.linspace(0, len(all_names) - 1, n_subjects, dtype=int)
    return [all_names[int(i)] for i in idx]


def _simulate_subject_severities(
    scan: BIDSScan,
    severities: list[float],
    subject_seed: int,
    extra_params: dict[str, Any],
    device: str = "cpu",
) -> list[dict[str, Any]]:
    """Load one Score 1 T1w scan once, then simulate coupled CRN motion_3d at each severity."""
    import SimpleITK as sitk
    import torch

    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    torch.set_num_threads(1)

    loaded = load_bids_scan(scan)
    base_data, affine, zooms = canonicalize_to_ras(loaded.img)
    pe, ro, sl = resolve_encoding_axes(loaded.sidecar, "T1w")
    priors = compute_anatomical_priors(base_data)

    rows: list[dict[str, Any]] = []
    for sev in severities:
        t0 = time.perf_counter()
        ctx = ScanContext(
            data=base_data.copy(),
            affine=affine.copy(),
            zooms=zooms,
            modality="T1w",
            pe_axis=pe,
            readout_axis=ro,
            slice_axis=sl,
            priors=priors,
            rng=np.random.default_rng(subject_seed),
            seed=subject_seed,
            device=device,
            coupled_trajectory=True,
        )
        rec = create_artifact("motion_3d", severity=sev, params=extra_params).apply(ctx)
        t_art = time.perf_counter() - t0

        t1 = time.perf_counter()
        iqms = extract_structural_iqms(ctx.data, zooms=zooms, affine=affine, device=device)
        t_iqm = time.perf_counter() - t1

        deg_mat = np.asarray(ctx.metadata.get("gt_motion3d_degrees", [[0.0, 0.0, 0.0]]), dtype=float)
        tr_mat = np.asarray(
            ctx.metadata.get("gt_motion3d_translation_mm", [[0.0, 0.0, 0.0]]), dtype=float
        )
        rms_deg = float(np.sqrt(np.mean(deg_mat**2)))
        max_abs_deg = float(np.max(np.abs(deg_mat)))
        rms_trans = float(np.sqrt(np.mean(tr_mat**2)))
        max_abs_trans = float(np.max(np.abs(tr_mat)))

        row: dict[str, Any] = {
            "bids_name": scan.base_id,
            "subject": scan.subject,
            "severity": round(float(sev), 4),
            "subject_seed": int(subject_seed),
            "param_degrees": float(rec.params.get("degrees", 0.0)),
            "param_translation_mm": float(rec.params.get("translation_mm", 0.0)),
            "param_num_transforms": int(rec.params.get("num_transforms", 0)),
            "realized_rms_deg": round(rms_deg, 4),
            "realized_max_deg": round(max_abs_deg, 4),
            "realized_rms_trans_mm": round(rms_trans, 4),
            "realized_max_trans_mm": round(max_abs_trans, 4),
            "t_artifact_s": round(t_art, 3),
            "t_iqm_s": round(t_iqm, 3),
        }
        for k, v in iqms.items():
            row[f"iqm_{k}"] = float(v)
        rows.append(row)
    return rows


def _sanitize_json(obj: Any) -> Any:
    """Recursively replace NaN/Inf floats with None for strict RFC 8259 JSON."""
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def _quantiles_dict(vals: np.ndarray) -> dict[str, float]:
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return {"p25": float("nan"), "median": float("nan"), "p75": float("nan"), "mean": float("nan"), "std": float("nan")}
    return {
        "p25": round(float(np.percentile(vals, 25)), 5),
        "median": round(float(np.median(vals)), 5),
        "p75": round(float(np.percentile(vals, 75)), 5),
        "mean": round(float(np.mean(vals)), 5),
        "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 5),
    }


def _interpolate_crossing(
    severities: list[float],
    medians: list[float],
    target: float,
    direction: int,
) -> float | None:
    """Linearly interpolate first severity s where curve crosses `target` in `direction`."""
    if not np.isfinite(target) or len(severities) < 2:
        return None
    signed_curve = [direction * m for m in medians]
    signed_target = direction * target
    if signed_target <= 0.0:
        return None
    for i in range(len(severities) - 1):
        y0, y1 = signed_curve[i], signed_curve[i + 1]
        if not (np.isfinite(y0) and np.isfinite(y1)):
            continue
        if y0 <= signed_target <= y1 and y1 > y0:
            frac = (signed_target - y0) / (y1 - y0)
            return round(float(severities[i] + frac * (severities[i + 1] - severities[i])), 4)
    return None


def _evaluate_classifier_transfer(
    sim_df: pd.DataFrame,
    v2_df: pd.DataFrame,
    scores_df: pd.DataFrame,
    cohort_bids_names: list[str],
) -> dict[str, Any]:
    """Train Stage 1A LogisticRegression on held-out MR-ART subjects; evaluate on simulated curves."""
    mrart = v2_df.merge(scores_df, on="bids_name", how="inner")
    cohort_subjects = set(
        mrart.loc[mrart["bids_name"].isin(cohort_bids_names), "subject"].astype(str).tolist()
    )
    train_df = mrart[~mrart["subject"].astype(str).isin(cohort_subjects)].copy()
    test_real_df = mrart[mrart["subject"].astype(str).isin(cohort_subjects)].copy()

    cols = [c for c in STAGE1A_SHARED_GHIBLI_COLS if c in train_df.columns and c in sim_df.columns]
    x_tr = train_df[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
    col_meds = np.nanmedian(x_tr, axis=0)
    col_meds = np.where(np.isfinite(col_meds), col_meds, 0.0)
    inds_tr = np.where(~np.isfinite(x_tr))
    x_tr[inds_tr] = np.take(col_meds, inds_tr[1])
    y_tr = train_df["score"].to_numpy(dtype=int)

    clf = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(max_iter=1000, C=1.0, class_weight="balanced")),
        ]
    )
    clf.fit(x_tr, y_tr)
    classes = [int(c) for c in clf.classes_]
    idx_1 = classes.index(1)
    idx_2 = classes.index(2)
    idx_3 = classes.index(3)

    def _predict_block(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        x = df_in[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64, copy=True)
        inds = np.where(~np.isfinite(x))
        x[inds] = np.take(col_meds, inds[1])
        proba = clf.predict_proba(x)
        preds = clf.predict(x)
        return proba, preds

    by_severity: dict[str, dict[str, float]] = {}
    for sev, grp in sim_df.groupby("severity", sort=True):
        proba, preds = _predict_block(grp)
        p1 = proba[:, idx_1]
        p2 = proba[:, idx_2]
        p3 = proba[:, idx_3]
        exp_score = 1.0 * p1 + 2.0 * p2 + 3.0 * p3
        by_severity[f"{float(sev):.2f}"] = {
            "n_scans": int(len(grp)),
            "mean_p_score1": round(float(np.mean(p1)), 4),
            "mean_p_score2": round(float(np.mean(p2)), 4),
            "mean_p_score3": round(float(np.mean(p3)), 4),
            "mean_p_any_motion": round(float(np.mean(p2 + p3)), 4),
            "mean_expected_score": round(float(np.mean(exp_score)), 4),
            "median_expected_score": round(float(np.median(exp_score)), 4),
            "frac_pred_score1": round(float(np.mean(preds == 1)), 4),
            "frac_pred_score2": round(float(np.mean(preds == 2)), 4),
            "frac_pred_score3": round(float(np.mean(preds == 3)), 4),
        }

    # Reference predictions on the real MR-ART scans of the SAME held-out cohort subjects
    real_cohort_ref: dict[str, dict[str, float]] = {}
    for sc in (1, 2, 3):
        sub_r = test_real_df[test_real_df["score"] == sc]
        if sub_r.empty:
            continue
        proba, preds = _predict_block(sub_r)
        p1, p2, p3 = proba[:, idx_1], proba[:, idx_2], proba[:, idx_3]
        exp_score = 1.0 * p1 + 2.0 * p2 + 3.0 * p3
        real_cohort_ref[f"real_score_{sc}"] = {
            "n_scans": int(len(sub_r)),
            "mean_p_score1": round(float(np.mean(p1)), 4),
            "mean_p_score2": round(float(np.mean(p2)), 4),
            "mean_p_score3": round(float(np.mean(p3)), 4),
            "mean_expected_score": round(float(np.mean(exp_score)), 4),
            "frac_pred_score1": round(float(np.mean(preds == 1)), 4),
            "frac_pred_score2": round(float(np.mean(preds == 2)), 4),
            "frac_pred_score3": round(float(np.mean(preds == 3)), 4),
        }

    return {
        "n_train_scans": int(len(train_df)),
        "n_train_subjects": int(train_df["subject"].nunique()),
        "n_features": int(len(cols)),
        "by_severity": by_severity,
        "real_cohort_reference": real_cohort_ref,
    }


def _compute_calibration_summary(
    sim_df: pd.DataFrame,
    ref_json: dict[str, Any],
    clf_summary: dict[str, Any],
    severities: list[float],
    tag: str,
    extra_params: dict[str, Any],
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Compute within-subject delta curves, MR-ART crossings, monotonicity, and headroom."""
    base_df = sim_df[np.isclose(sim_df["severity"], 0.0)].set_index("bids_name")
    delta_rows: list[dict[str, Any]] = []
    for _, row in sim_df.iterrows():
        bname = str(row["bids_name"])
        if bname not in base_df.index:
            continue
        base = base_df.loc[bname]
        entry: dict[str, Any] = {
            "bids_name": bname,
            "severity": round(float(row["severity"]), 4),
            "param_degrees": float(row.get("param_degrees", 0.0)),
            "param_translation_mm": float(row.get("param_translation_mm", 0.0)),
            "realized_rms_deg": float(row.get("realized_rms_deg", 0.0)),
            "realized_max_deg": float(row.get("realized_max_deg", 0.0)),
            "realized_rms_trans_mm": float(row.get("realized_rms_trans_mm", 0.0)),
            "realized_max_trans_mm": float(row.get("realized_max_trans_mm", 0.0)),
        }
        for mname, col, _dir, _is_prim in CALIBRATION_METRICS:
            if col not in sim_df.columns:
                continue
            v = float(row[col])
            v0 = float(base[col])
            if np.isfinite(v) and np.isfinite(v0):
                entry[f"abs_{mname}"] = v - v0
                entry[f"rel_{mname}"] = (v - v0) / max(abs(v0), 1e-6)
            else:
                entry[f"abs_{mname}"] = float("nan")
                entry[f"rel_{mname}"] = float("nan")
        delta_rows.append(entry)
    deltas_df = pd.DataFrame(delta_rows)

    mrart_s2 = ref_json.get("delta_quantiles_by_score", {}).get("score_2_vs_1", {}).get("metrics", {})
    mrart_s3 = ref_json.get("delta_quantiles_by_score", {}).get("score_3_vs_1", {}).get("metrics", {})

    sevs_sorted = sorted(float(s) for s in severities)
    metrics_summary: dict[str, Any] = {}
    s2_crossings_primary: list[float] = []
    s3_crossings_primary: list[float] = []

    for mname, _col, direction, is_primary in CALIBRATION_METRICS:
        rel_col = f"rel_{mname}"
        abs_col = f"abs_{mname}"
        if rel_col not in deltas_df.columns:
            continue

        curve_rel: dict[str, dict[str, float]] = {}
        curve_abs: dict[str, dict[str, float]] = {}
        medians_rel: list[float] = []
        for s in sevs_sorted:
            sub = deltas_df[np.isclose(deltas_df["severity"], s)]
            q_rel = _quantiles_dict(sub[rel_col].to_numpy(dtype=np.float64))
            q_abs = _quantiles_dict(sub[abs_col].to_numpy(dtype=np.float64))
            curve_rel[f"{s:.2f}"] = q_rel
            curve_abs[f"{s:.2f}"] = q_abs
            medians_rel.append(q_rel["median"])

        # Within-subject Spearman monotonicity along severity axis (oriented so +1 = expected direction)
        subj_rhos: list[float] = []
        for _bname, grp in deltas_df.groupby("bids_name"):
            sv = grp["severity"].to_numpy(dtype=np.float64)
            yv = grp[rel_col].to_numpy(dtype=np.float64)
            ok = np.isfinite(sv) & np.isfinite(yv)
            if ok.sum() >= 3 and np.std(yv[ok]) > 1e-12:
                rho, _ = stats.spearmanr(sv[ok], direction * yv[ok])
                if np.isfinite(rho):
                    subj_rhos.append(float(rho))

        m2_ref = mrart_s2.get(mname, {}).get("ghibli_rel_delta", {})
        m3_ref = mrart_s3.get(mname, {}).get("ghibli_rel_delta", {})
        t2_med = float(m2_ref.get("median", float("nan")))
        t3_med = float(m3_ref.get("median", float("nan")))

        s_star_2 = _interpolate_crossing(sevs_sorted, medians_rel, t2_med, direction)
        s_star_3 = _interpolate_crossing(sevs_sorted, medians_rel, t3_med, direction)

        if is_primary:
            if s_star_2 is not None:
                s2_crossings_primary.append(s_star_2)
            if s_star_3 is not None:
                s3_crossings_primary.append(s_star_3)

        # Headroom checks at lowest non-zero severity and s=1.0
        min_pos_s = min(s for s in sevs_sorted if s > 0.0)
        med_low = curve_rel[f"{min_pos_s:.2f}"]["median"]
        med_max = curve_rel[f"{max(sevs_sorted):.2f}"]["median"]
        has_low_headroom = (
            bool(direction * med_low < direction * t2_med) if np.isfinite(t2_med) else None
        )
        has_high_headroom = (
            bool(direction * med_max > direction * t3_med) if np.isfinite(t3_med) else None
        )

        metrics_summary[mname] = {
            "expected_direction": direction,
            "is_primary_anchor": is_primary,
            "mrart_score2_rel_delta": m2_ref,
            "mrart_score3_rel_delta": m3_ref,
            "simulated_rel_delta_by_severity": curve_rel,
            "simulated_abs_delta_by_severity": curve_abs,
            "interpolated_s_score2": s_star_2,
            "interpolated_s_score3": s_star_3,
            "has_below_score2_headroom": has_low_headroom,
            "has_above_score3_headroom": has_high_headroom,
            "within_subject_monotonicity_rho": _quantiles_dict(np.asarray(subj_rhos, dtype=float)),
        }

    # Realized pose amplitudes per severity
    amplitudes_by_severity: dict[str, dict[str, float]] = {}
    for s in sevs_sorted:
        sub = deltas_df[np.isclose(deltas_df["severity"], s)]
        amplitudes_by_severity[f"{s:.2f}"] = {
            "param_degrees": round(float(sub["param_degrees"].median()), 3),
            "param_translation_mm": round(float(sub["param_translation_mm"].median()), 3),
            "median_rms_deg": round(float(sub["realized_rms_deg"].median()), 3),
            "median_max_deg": round(float(sub["realized_max_deg"].median()), 3),
            "median_rms_trans_mm": round(float(sub["realized_rms_trans_mm"].median()), 3),
            "median_max_trans_mm": round(float(sub["realized_max_trans_mm"].median()), 3),
        }

    summary: dict[str, Any] = {
        "benchmark": "mrart_stage1b_motion3d_calibration",
        "tag": tag,
        "iqm_schema": "nipreps_mriqc_structural_v2",
        "n_subjects": int(deltas_df["bids_name"].nunique()),
        "severities": sevs_sorted,
        "extra_params": extra_params,
        "dataset_scope_note": (
            "MR-ART (Naras et al., 2022) is a single-site 3T Siemens Prisma instructed-motion "
            "T1w cohort (148 subjects, 436 scans). Anchoring interior severities to MR-ART "
            "Score 2/3 provides an empirically grounded default while preserving headroom below "
            "Score 2 and above Score 3, plus unrestricted direct physical parameter overrides "
            "(degrees, translation, num_transforms, times, amplitude_scale)."
        ),
        "aggregate_anchor_crossings": {
            "primary_metrics_used": [m for m, _, _, p in CALIBRATION_METRICS if p],
            "score2_median_s": (
                round(float(np.median(s2_crossings_primary)), 4) if s2_crossings_primary else None
            ),
            "score2_iqr_s": (
                [
                    round(float(np.percentile(s2_crossings_primary, 25)), 4),
                    round(float(np.percentile(s2_crossings_primary, 75)), 4),
                ]
                if s2_crossings_primary
                else None
            ),
            "score3_median_s": (
                round(float(np.median(s3_crossings_primary)), 4) if s3_crossings_primary else None
            ),
            "score3_iqr_s": (
                [
                    round(float(np.percentile(s3_crossings_primary, 25)), 4),
                    round(float(np.percentile(s3_crossings_primary, 75)), 4),
                ]
                if s3_crossings_primary
                else None
            ),
            "n_primary_crossed_score2": len(s2_crossings_primary),
            "n_primary_crossed_score3": len(s3_crossings_primary),
        },
        "pose_amplitudes_by_severity": amplitudes_by_severity,
        "classifier_transfer": clf_summary,
        "metrics": metrics_summary,
    }
    return summary, deltas_df


def _render_dose_response_figure(summary: dict[str, Any], out_path: Path) -> Path:
    """2x4 dose-response grid overlaying simulated motion_3d curves on MR-ART Score 2/3 IQRs."""
    fig, axes = plt.subplots(2, 4, figsize=(16.0, 8.2), sharex=True)
    sevs = summary["severities"]
    metrics = summary["metrics"]

    for ax, mname in zip(axes.ravel(), PLOT_GRID_METRICS, strict=True):
        m = metrics.get(mname)
        if m is None:
            ax.axis("off")
            continue
        curve = m["simulated_rel_delta_by_severity"]
        med = np.array([curve[f"{s:.2f}"]["median"] * 100.0 for s in sevs], dtype=float)
        p25 = np.array([curve[f"{s:.2f}"]["p25"] * 100.0 for s in sevs], dtype=float)
        p75 = np.array([curve[f"{s:.2f}"]["p75"] * 100.0 for s in sevs], dtype=float)

        # MR-ART Score 2 and Score 3 IQR bands
        r2 = m.get("mrart_score2_rel_delta", {})
        r3 = m.get("mrart_score3_rel_delta", {})
        if "p25" in r2 and "p75" in r2:
            ax.axhspan(r2["p25"] * 100.0, r2["p75"] * 100.0, color="#ff7f0e", alpha=0.18, label="MR-ART Score 2 IQR")
            ax.axhline(r2["median"] * 100.0, color="#ff7f0e", ls="--", lw=1.3, label="MR-ART Score 2 med")
        if "p25" in r3 and "p75" in r3:
            ax.axhspan(r3["p25"] * 100.0, r3["p75"] * 100.0, color="#d62728", alpha=0.15, label="MR-ART Score 3 IQR")
            ax.axhline(r3["median"] * 100.0, color="#d62728", ls="--", lw=1.3, label="MR-ART Score 3 med")

        ax.fill_between(sevs, p25, p75, color="#1f77b4", alpha=0.25, label="Sim IQR")
        ax.plot(sevs, med, "o-", color="#1f77b4", lw=2.0, ms=4.5, label="Sim median")
        ax.axhline(0.0, color="#888888", lw=0.7, ls=":")

        s2 = m.get("interpolated_s_score2")
        s3 = m.get("interpolated_s_score3")
        rho = m["within_subject_monotonicity_rho"]["median"]
        s2_txt = f"{s2:.2f}" if s2 is not None else "n/a"
        s3_txt = f"{s3:.2f}" if s3 is not None else "n/a"
        ax.set_title(f"{mname}  (s2={s2_txt}, s3={s3_txt}, ρ={rho:.2f})", fontsize=9.5, fontweight="bold")
        ax.set_ylabel("Rel Δ vs. s=0 (%)")
        ax.grid(alpha=0.25)

    for ax in axes[1, :]:
        ax.set_xlabel("motion_3d severity (s)")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=6, frameon=False, fontsize=9.0)
    fig.suptitle(
        f"Stage 1B: Simulated motion_3d Dose-Response vs. Empirical MR-ART Score 2/3 "
        f"(tag={summary['tag']}, n={summary['n_subjects']} Score 1 subjects)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=(0.0, 0.06, 1.0, 0.94))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _render_classifier_transfer_figure(summary: dict[str, Any], out_path: Path) -> Path:
    """Plot out-of-subject MR-ART classifier class probabilities and expected score vs. severity."""
    sevs = summary["severities"]
    by_s = summary["classifier_transfer"]["by_severity"]
    real_ref = summary["classifier_transfer"]["real_cohort_reference"]

    p1 = np.array([by_s[f"{s:.2f}"]["mean_p_score1"] for s in sevs])
    p2 = np.array([by_s[f"{s:.2f}"]["mean_p_score2"] for s in sevs])
    p3 = np.array([by_s[f"{s:.2f}"]["mean_p_score3"] for s in sevs])
    exp_sc = np.array([by_s[f"{s:.2f}"]["mean_expected_score"] for s in sevs])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    ax1.stackplot(
        sevs,
        p1,
        p2,
        p3,
        labels=["P(Score 1: Clean)", "P(Score 2: Moderate)", "P(Score 3: Severe)"],
        colors=["#1f77b4", "#ff7f0e", "#d62728"],
        alpha=0.80,
    )
    ax1.set_xlim(min(sevs), max(sevs))
    ax1.set_ylim(0.0, 1.0)
    ax1.set_xlabel("motion_3d severity (s)")
    ax1.set_ylabel("Mean predicted probability")
    ax1.set_title("MR-ART Classifier Class Probabilities")
    ax1.legend(loc="center right", frameon=True, fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.plot(sevs, exp_sc, "o-", color="#222222", lw=2.2, label="Simulated E[Score]")
    for sc, col in ((1, "#1f77b4"), (2, "#ff7f0e"), (3, "#d62728")):
        r = real_ref.get(f"real_score_{sc}")
        if r:
            ax2.axhline(
                r["mean_expected_score"],
                color=col,
                ls="--",
                lw=1.4,
                label=f"Real MR-ART Score {sc} (E={r['mean_expected_score']:.2f})",
            )
    ax2.set_xlim(min(sevs), max(sevs))
    ax2.set_ylim(0.95, 3.05)
    ax2.set_xlabel("motion_3d severity (s)")
    ax2.set_ylabel("Expected MR-ART clinical grade E[Score]")
    ax2.set_title("Clinical Grade Transfer (Out-of-Subject MR-ART Classifier)")
    ax2.legend(loc="lower right", frameon=True, fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle(
        f"Stage 1B Classifier Transfer (tag={summary['tag']}, "
        f"trained on {summary['classifier_transfer']['n_train_subjects']} held-out MR-ART subjects)",
        fontsize=11.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _render_amplitudes_figure(summary: dict[str, Any], out_path: Path) -> Path:
    """Plot configured and realized RMS/max rotation (deg) and translation (mm) vs. severity."""
    sevs = summary["severities"]
    amps = summary["pose_amplitudes_by_severity"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax1.plot(sevs, [amps[f"{s:.2f}"]["param_degrees"] for s in sevs], "--", label="Configured cap (deg)")
    ax1.plot(sevs, [amps[f"{s:.2f}"]["median_max_deg"] for s in sevs], "o-", label="Realized max |deg|")
    ax1.plot(sevs, [amps[f"{s:.2f}"]["median_rms_deg"] for s in sevs], "s-", label="Realized RMS deg")
    ax1.set_xlabel("motion_3d severity (s)")
    ax1.set_ylabel("Rotation (degrees)")
    ax1.set_title("Rotation Amplitude Schedule")
    ax1.legend(frameon=True, fontsize=8.5)
    ax1.grid(alpha=0.25)

    ax2.plot(sevs, [amps[f"{s:.2f}"]["param_translation_mm"] for s in sevs], "--", label="Configured cap (mm)")
    ax2.plot(sevs, [amps[f"{s:.2f}"]["median_max_trans_mm"] for s in sevs], "o-", label="Realized max |mm|")
    ax2.plot(sevs, [amps[f"{s:.2f}"]["median_rms_trans_mm"] for s in sevs], "s-", label="Realized RMS mm")
    ax2.set_xlabel("motion_3d severity (s)")
    ax2.set_ylabel("Translation (mm)")
    ax2.set_title("Translation Amplitude Schedule")
    ax2.legend(frameon=True, fontsize=8.5)
    ax2.grid(alpha=0.25)

    fig.suptitle(f"Stage 1B Motion3D Physical Amplitudes (tag={summary['tag']})", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.93))
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    return out_path


def _write_reports(summary: dict[str, Any], out_dir: Path, fig_paths: list[Path]) -> None:
    """Write Markdown and HTML calibration summary reports."""
    agg = summary["aggregate_anchor_crossings"]
    clf = summary["classifier_transfer"]
    sevs = summary["severities"]

    lines: list[str] = [
        f"# Stage 1B `motion_3d` Calibration Report (`{summary['tag']}`)",
        "",
        f"- **Cohort:** `n = {summary['n_subjects']}` clean MR-ART Score 1 (`acq-standard`) T1w scans",
        f"- **Severities:** `{sevs}` (coupled CRN trajectories)",
        f"- **Extra params:** `{json.dumps(summary['extra_params'])}`",
        f"- **Composite primary anchor crossings:** Score 2 median `s* = {agg['score2_median_s']}` "
        f"(IQR `{agg['score2_iqr_s']}`), Score 3 median `s* = {agg['score3_median_s']}` "
        f"(IQR `{agg['score3_iqr_s']}`)",
        "",
        f"> **Dataset Scope Note:** {summary['dataset_scope_note']}",
        "",
        "## Per-Metric Calibration Crossings & Monotonicity",
        "",
        "| Metric | Primary | MR-ART Score 2 Med | MR-ART Score 3 Med | Sim s=0.15 | Sim s=0.45 | Sim s=0.75 | Sim s=1.00 | s*(Score 2) | s*(Score 3) | Mono ρ | Low / High Headroom |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]

    def _pct(val: float | None) -> str:
        if val is None or not np.isfinite(val):
            return "n/a"
        return f"{val * 100:+.2f}%"

    for mname, m in summary["metrics"].items():
        c = m["simulated_rel_delta_by_severity"]
        r2 = m.get("mrart_score2_rel_delta", {}).get("median", float("nan"))
        r3 = m.get("mrart_score3_rel_delta", {}).get("median", float("nan"))
        s015 = c.get("0.15", {}).get("median", float("nan"))
        s045 = c.get("0.45", {}).get("median", float("nan"))
        s075 = c.get("0.75", {}).get("median", float("nan"))
        s100 = c.get("1.00", {}).get("median", float("nan"))
        s2 = f"{m['interpolated_s_score2']:.2f}" if m["interpolated_s_score2"] is not None else "n/a"
        s3 = f"{m['interpolated_s_score3']:.2f}" if m["interpolated_s_score3"] is not None else "n/a"
        rho = m["within_subject_monotonicity_rho"]["median"]
        hr = f"{'Y' if m['has_below_score2_headroom'] else 'N'} / {'Y' if m['has_above_score3_headroom'] else 'N'}"
        lines.append(
            f"| `{mname}` | {'Yes' if m['is_primary_anchor'] else 'No'} | {_pct(r2)} | {_pct(r3)} | "
            f"{_pct(s015)} | {_pct(s045)} | {_pct(s075)} | {_pct(s100)} | {s2} | {s3} | {rho:.3f} | {hr} |"
        )

    lines.extend(
        [
            "",
            "## Out-of-Subject MR-ART Classifier Transfer",
            "",
            f"Trained on `{clf['n_train_scans']}` real scans from `{clf['n_train_subjects']}` held-out MR-ART subjects (`{clf['n_features']}` shared IQMs).",
            "",
            "| Severity s | Cap Deg / mm | P(Score 1) | P(Score 2) | P(Score 3) | E[Score] | Pred 1 / 2 / 3 (%) |",
            "| ---: | :---: | ---: | ---: | ---: | ---: | :---: |",
        ]
    )
    amps = summary["pose_amplitudes_by_severity"]
    for s in sevs:
        k = f"{s:.2f}"
        b = clf["by_severity"][k]
        a = amps[k]
        lines.append(
            f"| `{k}` | {a['param_degrees']:.2f}° / {a['param_translation_mm']:.2f} mm | "
            f"{b['mean_p_score1']:.3f} | {b['mean_p_score2']:.3f} | {b['mean_p_score3']:.3f} | "
            f"**{b['mean_expected_score']:.2f}** | "
            f"{b['frac_pred_score1']*100:.0f}% / {b['frac_pred_score2']*100:.0f}% / {b['frac_pred_score3']*100:.0f}% |"
        )

    md_text = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(md_text, encoding="utf-8")

    img_tags = "\n".join(
        f'<h3>{html.escape(p.stem)}</h3><img src="{html.escape(p.name)}" style="max-width:100%;height:auto;border:1px solid #ddd;"/>'
        for p in fig_paths
    )
    html_text = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Stage 1B Motion3D Calibration ({html.escape(summary['tag'])})</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1200px;margin:24px auto;padding:0 16px;}}
pre{{background:#f6f8fa;padding:12px;overflow-x:auto;}}</style></head>
<body><h1>Stage 1B Motion3D Calibration ({html.escape(summary['tag'])})</h1>
{img_tags}
<h2>Markdown Summary</h2><pre>{html.escape(md_text)}</pre>
</body></html>"""
    (out_dir / "report.html").write_text(html_text, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1B Empirical motion_3d Calibration vs. MR-ART")
    parser.add_argument("--bids-dir", type=Path, default=DEFAULT_BIDS_DIR)
    parser.add_argument("--scores-tsv", type=Path, default=DEFAULT_SCORES_TSV)
    parser.add_argument("--v2-iqms-tsv", type=Path, default=DEFAULT_V2_IQMS_TSV)
    parser.add_argument("--reference-json", type=Path, default=DEFAULT_REFERENCE_JSON)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--n-subjects", type=int, default=25)
    parser.add_argument(
        "--severities",
        type=str,
        default=",".join(str(s) for s in DEFAULT_SEVERITIES),
        help="Comma-separated severities including 0.0",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260401)
    parser.add_argument("--params-json", type=str, default="{}", help="Optional JSON dict of Motion3D params")
    parser.add_argument("--tag", type=str, default="default")
    parser.add_argument("--write-reference-json", type=Path, default=None)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    severities = sorted({round(float(x.strip()), 4) for x in args.severities.split(",") if x.strip()})
    if 0.0 not in severities:
        severities = [0.0, *severities]
    extra_params: dict[str, Any] = json.loads(args.params_json)

    v2_df = pd.read_csv(args.v2_iqms_tsv, sep="\t")
    scores_df = pd.read_csv(args.scores_tsv, sep="\t")
    ref_json = json.loads(args.reference_json.read_text(encoding="utf-8"))

    cohort_names = _select_cohort_bids_names(v2_df, scores_df, n_subjects=args.n_subjects)
    all_scans = discover_bids_scans(args.bids_dir, modalities=["T1w"])
    scan_by_name = {s.base_id: s for s in all_scans}
    missing = [n for n in cohort_names if n not in scan_by_name]
    if missing:
        raise FileNotFoundError(f"Missing BIDS NIfTIs for cohort scans: {missing[:5]}")

    cache_tsv = args.out_dir / "calibration_iqms.tsv"
    if cache_tsv.exists():
        cached_df = pd.read_csv(cache_tsv, sep="\t")
    else:
        cached_df = pd.DataFrame()

    # Seed s=0.0 baselines directly from cached Stage 1A v2 IQMs
    existing_keys: set[tuple[str, float]] = set()
    if not cached_df.empty:
        existing_keys = {
            (str(r["bids_name"]), round(float(r["severity"]), 4))
            for _, r in cached_df.iterrows()
        }

    base_rows: list[dict[str, Any]] = []
    v2_idx = v2_df.set_index("bids_name")
    for idx, bname in enumerate(cohort_names):
        if (bname, 0.0) in existing_keys:
            continue
        r0 = v2_idx.loc[bname]
        entry: dict[str, Any] = {
            "bids_name": bname,
            "subject": str(r0["subject"]),
            "severity": 0.0,
            "subject_seed": int(args.seed + idx),
            "param_degrees": 0.0,
            "param_translation_mm": 0.0,
            "param_num_transforms": 0,
            "realized_rms_deg": 0.0,
            "realized_max_deg": 0.0,
            "realized_rms_trans_mm": 0.0,
            "realized_max_trans_mm": 0.0,
            "t_artifact_s": 0.0,
            "t_iqm_s": 0.0,
        }
        for col in v2_df.columns:
            if col.startswith("iqm_"):
                entry[col] = float(r0[col])
        base_rows.append(entry)
        existing_keys.add((bname, 0.0))

    if base_rows:
        cached_df = pd.concat([cached_df, pd.DataFrame(base_rows)], ignore_index=True)
        cached_df.to_csv(cache_tsv, sep="\t", index=False)

    # Build per-subject todo list for s > 0
    todo: list[tuple[BIDSScan, list[float], int]] = []
    for idx, bname in enumerate(cohort_names):
        needed = [s for s in severities if s > 0.0 and (bname, s) not in existing_keys]
        if needed:
            todo.append((scan_by_name[bname], needed, int(args.seed + idx)))

    total_sims = sum(len(sevs) for _, sevs, _ in todo)
    print(
        f"[Stage 1B | tag={args.tag}] Cohort={len(cohort_names)} subjects, "
        f"severities={severities}, cached={len(existing_keys)}, to_run={total_sims} scans "
        f"across {len(todo)} subjects (workers={args.workers})",
        flush=True,
    )

    t_start = time.perf_counter()
    done_scans = 0
    batch_size = max(1, args.workers)
    for b_start in range(0, len(todo), batch_size):
        batch = todo[b_start : b_start + batch_size]
        batch_results: list[list[dict[str, Any]]] = Parallel(n_jobs=min(args.workers, len(batch)))(
            delayed(_simulate_subject_severities)(scan, needed, s_seed, extra_params, "cpu")
            for scan, needed, s_seed in batch
        )
        new_rows = [r for sub_rows in batch_results for r in sub_rows]
        if new_rows:
            cached_df = pd.concat([cached_df, pd.DataFrame(new_rows)], ignore_index=True)
            cached_df.to_csv(cache_tsv, sep="\t", index=False)
            done_scans += len(new_rows)
            elapsed = time.perf_counter() - t_start
            rate = elapsed / max(done_scans, 1)
            eta = rate * max(total_sims - done_scans, 0)
            print(
                f"  Completed {done_scans}/{total_sims} simulated scans "
                f"({elapsed:.1f}s elapsed, {rate:.2f} s/scan eff, ETA {eta:.0f}s)",
                flush=True,
            )

    # Filter to exact cohort & requested severities
    sim_df = cached_df[
        cached_df["bids_name"].isin(cohort_names)
        & cached_df["severity"].round(4).isin([round(s, 4) for s in severities])
    ].copy()
    sim_df = sim_df.drop_duplicates(subset=["bids_name", "severity"], keep="last")

    clf_summary = _evaluate_classifier_transfer(sim_df, v2_df, scores_df, cohort_names)
    summary, _deltas_df = _compute_calibration_summary(
        sim_df=sim_df,
        ref_json=ref_json,
        clf_summary=clf_summary,
        severities=severities,
        tag=args.tag,
        extra_params=extra_params,
    )

    summary_clean = _sanitize_json(summary)
    summary_path = args.out_dir / "calibration_summary.json"
    summary_path.write_text(
        json.dumps(summary_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    fig1 = _render_dose_response_figure(summary, args.out_dir / "fig1_dose_response_vs_mrart.png")
    fig2 = _render_classifier_transfer_figure(summary, args.out_dir / "fig2_classifier_transfer.png")
    fig3 = _render_amplitudes_figure(summary, args.out_dir / "fig3_realized_motion_amplitudes.png")
    _write_reports(summary, args.out_dir, [fig1, fig2, fig3])

    if args.write_reference_json is not None:
        args.write_reference_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_reference_json.write_text(
            json.dumps(summary_clean, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        print(f"Wrote aggregate reference JSON: {args.write_reference_json}", flush=True)

    agg = summary["aggregate_anchor_crossings"]
    print(
        f"[Done] Composite crossings: Score 2 s*={agg['score2_median_s']} (IQR {agg['score2_iqr_s']}), "
        f"Score 3 s*={agg['score3_median_s']} (IQR {agg['score3_iqr_s']})",
        flush=True,
    )
    print(f"Report written to {args.out_dir / 'report.md'}", flush=True)


if __name__ == "__main__":
    main()
