#!/usr/bin/env python
"""Stage 3B Gap-Closing Audit: Official Containerized MRIQC 24.0.2 & FWHM/HGB Diagnostic.

Addresses two complementary empirical validation checks on `BIOLOGICAL_PRE` diffeomorphic atrophy:

1. **Part A — `fwhm_avg` & `HGB` False-Positive Decomposition (Real MR-ART vs. Spline Control):**
   - Measures real `MR-ART` (`n = 119` clean scans) correlations between `age` / `csf_frac` and
     both `ghibli iqm_fwhm_avg` and official `MRIQC 24.0.2` `fwhm_avg` to quantify how real
     aging/CSF-expansion affects spatial autocorrelation.
   - Runs a zero-atrophy `+0.5 vox` cubic B-spline (`order=3`) translation control on `n = 8`
     real `MR-ART` brains to isolate pure interpolation smoothing from true CSF-expansion
     autocorrelation across `0% -> -8%` global atrophy.
   - Computes per-feature shift attributions on the disjoint `HGB` vs. `LR` QC classifiers.

2. **Part B — Independent Third-Party Official Containerized `MRIQC 24.0.2` Audit (`n = 10` scans):**
   - Generates 2 real clean `MR-ART` subjects x `{0%, -2%, -4%, -6%, -8%}` global GM atrophy in
     strict raw-BIDS format (`sub-01`, `sub-02`, `acq-atrophy00..08`).
   - Runs official Apptainer `mriqc_24.0.2.sif` (`participant` + `group` levels, zero self-grading)
     and verifies:
       a) Official `MRIQC` tissue fractions (`icvs_gm`, `icvs_csf`, `1 - icvs_csf`) track
          commanded diffeomorphic atrophy monotonically.
       b) Official `MRIQC` artifact IQMs (`cjv`, `cnr`, `snrd_total`, `inu_range`, `efc`, `qi_1`,
          `fwhm_avg`) remain orthogonal to pure biological atrophy.
       c) Official-MRIQC-trained disjoint `MR-ART` QC classifiers (`LR` & `HGB`, trained on the
          other 146 real `MR-ART` subjects' official `MRIQC` IQMs) exhibit zero false-positive
          inflation across `-8%` atrophy.

Outputs:
- `benchmark_output/07b_stage3b_mriqc_audit/` (BIDS, official MRIQC outputs, cached TSVs, figure)
- `benchmarks/references/stage3b_mriqc_and_fwhm_audit.json` (tracked aggregate reference)
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import ndimage, stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from ghibli.biology import apply_diffeomorphic_atrophy, extract_structural_volumetrics  # noqa: E402
from ghibli.config import AtrophyConfig  # noqa: E402
from ghibli.io.bids import BIDSScan, discover_bids_scans, load_bids_scan  # noqa: E402
from ghibli.io.orientation import canonicalize_to_ras  # noqa: E402
from ghibli.iqm.structural import _resolve_icv_mask, extract_structural_iqms  # noqa: E402

warnings.filterwarnings("ignore")

DATA_ROOT = Path("/media/data/qc-studio/data")
MRART_BIDS = DATA_ROOT / "mrart" / "bids"
MRART_SCORES = DATA_ROOT / "mrart" / "derivatives" / "scores.tsv"
MRART_PARTICIPANTS = MRART_BIDS / "participants.tsv"
MRIQC_SIF = DATA_ROOT / "nipoppy" / "containers" / "mriqc_24.0.2.sif"

MRART_MERGED = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "merged_alignment.tsv"
MRART_GHIBLI_IQMS = REPO_ROOT / "benchmark_output" / "01_mriqc_alignment_v2" / "ghibli_iqms.tsv"
EXP3B1_TSV = REPO_ROOT / "benchmark_output" / "07_stage3b_atrophy_covariates" / "exp3b1_atrophy_sweep.tsv"
EXP3B3_REAL_TSV = (
    REPO_ROOT / "benchmark_output" / "07_stage3b_atrophy_covariates" / "exp3b3_real_mrart_volumetrics.tsv"
)

OUT_DIR = REPO_ROOT / "benchmark_output" / "07b_stage3b_mriqc_audit"
REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage3b_mriqc_and_fwhm_audit.json"

QC_IQM_FEATURES = [
    "iqm_cjv",
    "iqm_cnr",
    "iqm_efc",
    "iqm_fber",
    "iqm_fwhm_avg",
    "iqm_inu_med",
    "iqm_inu_range",
    "iqm_qi1",
    "iqm_qi2",
    "iqm_snr_csf",
    "iqm_snr_gm",
    "iqm_snr_wm",
    "iqm_snr_total",
    "iqm_snrd_total",
    "iqm_wm2max",
    "iqm_summary_bg_mean",
    "iqm_summary_bg_stdv",
    "iqm_summary_fg_stdv",
    "iqm_high_freq_energy_ratio",
]

OFFICIAL_MRIQC_QC_FEATURES = [
    "cjv",
    "cnr",
    "efc",
    "fber",
    "fwhm_avg",
    "inu_med",
    "inu_range",
    "qi_1",
    "qi_2",
    "snr_csf",
    "snr_gm",
    "snr_wm",
    "snr_total",
    "snrd_total",
    "wm2max",
    "summary_bg_mean",
    "summary_bg_stdv",
    "summary_gm_stdv",
    "summary_wm_stdv",
]


# ---------------------------------------------------------------------------
# Part A: FWHM & HGB Diagnostic
# ---------------------------------------------------------------------------
def _worker_spline_control(bids_name: str, subject: str, scan: BIDSScan) -> list[dict[str, Any]]:
    """Measure pure sub-voxel cubic B-spline (order=3) vs linear (order=1) resampling delta."""
    loaded = load_bids_scan(scan)
    data, aff, zooms = canonicalize_to_ras(loaded.img)
    icv_base, _, _ = _resolve_icv_mask(data, aff, modality="T1w", icv_mask=None, device="cpu")

    rows: list[dict[str, Any]] = []
    # 0.0 shift (identity), +0.5 vox cubic B-spline (worst-case fractional shift), +0.5 vox linear
    for label, shift_vox, order in [
        ("identity_0vox", 0.0, 3),
        ("cubic_shift_0p5vox", 0.5, 3),
        ("linear_shift_0p5vox", 0.5, 1),
    ]:
        if shift_vox == 0.0:
            shifted = data
        else:
            shifted = np.maximum(
                ndimage.shift(data, shift=(shift_vox, shift_vox, shift_vox), order=order, mode="nearest"),
                0.0,
            ).astype(np.float32)
        iqms = extract_structural_iqms(
            shifted, zooms=zooms, affine=aff, modality="T1w", icv_mask=icv_base, device="cpu"
        )
        rows.append(
            {
                "bids_name": bids_name,
                "subject": subject,
                "condition": label,
                "shift_vox": shift_vox,
                "spline_order": order,
                **{f"iqm_{k}": v for k, v in iqms.items()},
            }
        )
    return rows


def run_part_a_fwhm_diagnostic(n_jobs: int = 4) -> tuple[pd.DataFrame, dict[str, Any]]:
    ctrl_cache = OUT_DIR / "partA_spline_control.tsv"

    # 1. Real MR-ART age & CSF-fraction vs fwhm_avg (both ghibli & official MRIQC 24.0.2)
    real_vols = pd.read_csv(EXP3B3_REAL_TSV, sep="\t", dtype={"subject": str})
    real_clean = real_vols[real_vols["score"] == 1].copy()
    real_clean["is_std"] = real_clean["bids_name"].str.contains("acq-standard").astype(int)
    real_clean = (
        real_clean.sort_values(["subject", "is_std"], ascending=[True, False])
        .drop_duplicates("subject")
        .reset_index(drop=True)
    )
    merged = pd.read_csv(MRART_MERGED, sep="\t")
    ghibli_iqms = pd.read_csv(MRART_GHIBLI_IQMS, sep="\t")
    real_m = real_clean.merge(
        merged[["bids_name", "fwhm_avg", "icvs_csf", "icvs_gm", "cjv", "cnr"]].drop_duplicates("bids_name"),
        on="bids_name",
        how="inner",
    ).merge(
        ghibli_iqms[["bids_name", "iqm_fwhm_avg", "iqm_cjv", "iqm_cnr"]].drop_duplicates("bids_name"),
        on="bids_name",
        how="inner",
    )

    real_corrs = {
        "n_clean_real": int(len(real_m)),
        "rho_age_vs_mriqc_fwhm_avg": round(float(stats.spearmanr(real_m["age"], real_m["fwhm_avg"])[0]), 4),
        "p_age_vs_mriqc_fwhm_avg": round(float(stats.spearmanr(real_m["age"], real_m["fwhm_avg"])[1]), 6),
        "rho_age_vs_ghibli_fwhm_avg": round(float(stats.spearmanr(real_m["age"], real_m["iqm_fwhm_avg"])[0]), 4),
        "p_age_vs_ghibli_fwhm_avg": round(float(stats.spearmanr(real_m["age"], real_m["iqm_fwhm_avg"])[1]), 6),
        "rho_csf_vs_mriqc_fwhm_avg": round(float(stats.spearmanr(real_m["icvs_csf"], real_m["fwhm_avg"])[0]), 4),
        "rho_csf_vs_ghibli_fwhm_avg": round(float(stats.spearmanr(real_m["vol_csf_frac"], real_m["iqm_fwhm_avg"])[0]), 4),
        "slope_ghibli_fwhm_per_0p10_csf": round(
            float(np.polyfit(real_m["vol_csf_frac"], real_m["iqm_fwhm_avg"], 1)[0] * 0.10), 4
        ),
        "slope_mriqc_fwhm_per_0p10_csf": round(
            float(np.polyfit(real_m["icvs_csf"], real_m["fwhm_avg"], 1)[0] * 0.10), 4
        ),
    }

    # 2. Sub-voxel cubic B-spline vs linear translation control on 8 subjects from 3B-1
    exp3b1 = pd.read_csv(EXP3B1_TSV, sep="\t", dtype={"subject": str})
    sub8 = (
        exp3b1[(exp3b1["pattern"] == "global") & (exp3b1["target_gm_delta_pct"] == 0.0)][
            ["bids_name", "subject"]
        ]
        .drop_duplicates("subject")
        .iloc[:8]
        .reset_index(drop=True)
    )
    if ctrl_cache.exists():
        print(f"[Part A] Loading cached spline control from {ctrl_cache}")
        ctrl_df = pd.read_csv(ctrl_cache, sep="\t", dtype={"subject": str})
    else:
        t0 = time.time()
        print(f"[Part A] Running sub-voxel B-spline control on n={len(sub8)} MR-ART subjects...")
        scans = discover_bids_scans(MRART_BIDS, modalities=["T1w"])
        scan_map = {s.base_id: s for s in scans if s.nifti_path.exists()}
        nested = Parallel(n_jobs=n_jobs, prefer="processes")(
            delayed(_worker_spline_control)(
                str(r["bids_name"]), str(r["subject"]), scan_map[str(r["bids_name"])]
            )
            for _, r in sub8.iterrows()
        )
        ctrl_df = pd.DataFrame([item for sub in nested for item in sub])
        ctrl_df.to_csv(ctrl_cache, sep="\t", index=False)
        print(f"[Part A] Completed spline control ({len(ctrl_df)} scans) in {time.time() - t0:.1f}s")

    # Fit disjoint MR-ART LR & HGB classifiers (same split as 3B-1)
    scores = pd.read_csv(MRART_SCORES, sep="\t")
    mrart_full = ghibli_iqms.merge(scores, on="bids_name", how="inner")
    mrart_full["subject"] = mrart_full["bids_name"].str.extract(r"sub-([0-9]+)")[0]
    excl = set(exp3b1["subject"].astype(str).unique())
    train = mrart_full[~mrart_full["subject"].isin(excl)].copy()
    X_tr = train[QC_IQM_FEATURES].to_numpy(dtype=np.float64)
    y_tr = (train["score"].to_numpy(dtype=int) >= 2).astype(int)

    lr = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    ).fit(X_tr, y_tr)
    hgb = HistGradientBoostingClassifier(
        max_iter=120, max_depth=4, learning_rate=0.06, random_state=42
    ).fit(X_tr, y_tr)

    X_ctrl = ctrl_df[QC_IQM_FEATURES].to_numpy(dtype=np.float64)
    ctrl_df["qc_prob_lr"] = lr.predict_proba(X_ctrl)[:, 1]
    ctrl_df["qc_pred_lr"] = lr.predict(X_ctrl)
    ctrl_df["qc_prob_hgb"] = hgb.predict_proba(X_ctrl)[:, 1]
    ctrl_df["qc_pred_hgb"] = hgb.predict(X_ctrl)

    base_c = ctrl_df[ctrl_df["condition"] == "identity_0vox"].set_index("subject")
    ctrl_df["delta_fwhm"] = ctrl_df["iqm_fwhm_avg"] - ctrl_df["subject"].map(base_c["iqm_fwhm_avg"])
    ctrl_df["delta_cjv"] = ctrl_df["iqm_cjv"] - ctrl_df["subject"].map(base_c["iqm_cjv"])
    ctrl_df["delta_hf"] = ctrl_df["iqm_high_freq_energy_ratio"] - ctrl_df["subject"].map(
        base_c["iqm_high_freq_energy_ratio"]
    )

    ctrl_summary: dict[str, Any] = {}
    for cond, grp in ctrl_df.groupby("condition"):
        ctrl_summary[str(cond)] = {
            "n": int(len(grp)),
            "fwhm_avg_mean": round(float(grp["iqm_fwhm_avg"].mean()), 4),
            "delta_fwhm_mean": round(float(grp["delta_fwhm"].mean()), 4),
            "delta_cjv_mean": round(float(grp["delta_cjv"].mean()), 4),
            "delta_hf_ratio_mean": round(float(grp["delta_hf"].mean()), 6),
            "qc_fpr_lr": round(float(grp["qc_pred_lr"].mean()), 4),
            "qc_fpr_hgb": round(float(grp["qc_pred_hgb"].mean()), 4),
            "qc_prob_hgb_mean": round(float(grp["qc_prob_hgb"].mean()), 4),
        }

    # 3. Feature-by-feature ablation of HGB prob jump from 0% -> -8% in 3B-1
    g0 = exp3b1[(exp3b1["pattern"] == "global") & (exp3b1["target_gm_delta_pct"] == 0.0)].sort_values("subject")
    g8 = exp3b1[(exp3b1["pattern"] == "global") & (exp3b1["target_gm_delta_pct"] == -8.0)].sort_values("subject")
    X0 = g0[QC_IQM_FEATURES].to_numpy(dtype=np.float64)
    X8 = g8[QC_IQM_FEATURES].to_numpy(dtype=np.float64)
    p8_base = float(hgb.predict_proba(X8)[:, 1].mean())
    p0_base = float(hgb.predict_proba(X0)[:, 1].mean())
    fpr8_base = float(hgb.predict(X8).mean())

    # Replace one feature at a time in X8 back to its 0% baseline value to isolate HGB drivers
    hgb_drivers: list[dict[str, Any]] = []
    for j, feat in enumerate(QC_IQM_FEATURES):
        X_mod = X8.copy()
        X_mod[:, j] = X0[:, j]
        p_mod = float(hgb.predict_proba(X_mod)[:, 1].mean())
        fpr_mod = float(hgb.predict(X_mod).mean())
        hgb_drivers.append(
            {
                "feature": feat,
                "mean_0pct": round(float(X0[:, j].mean()), 5),
                "mean_neg8pct": round(float(X8[:, j].mean()), 5),
                "hgb_prob_drop_if_clamped": round(p8_base - p_mod, 4),
                "hgb_fpr_if_clamped": round(fpr_mod, 4),
            }
        )
    hgb_drivers.sort(key=lambda d: abs(d["hgb_prob_drop_if_clamped"]), reverse=True)

    # Compare 3B-1 total delta_fwhm (+0.80 mm at -8%) vs pure cubic +0.5vox shift
    atrophy_delta_fwhm_2 = float(
        exp3b1[(exp3b1["pattern"] == "global") & (exp3b1["target_gm_delta_pct"] == -2.0)]["iqm_fwhm_avg"].mean()
        - g0["iqm_fwhm_avg"].mean()
    )
    atrophy_delta_fwhm_8 = float(g8["iqm_fwhm_avg"].mean() - g0["iqm_fwhm_avg"].mean())
    cubic_delta_fwhm = float(ctrl_summary["cubic_shift_0p5vox"]["delta_fwhm_mean"])
    csf_gain_at_8 = float(g8["vol_csf_frac"].mean() - g0["vol_csf_frac"].mean())
    predicted_bio_fwhm = real_corrs["slope_ghibli_fwhm_per_0p10_csf"] * (csf_gain_at_8 / 0.10)

    summary = {
        "real_mrart_fwhm_vs_age_and_csf": real_corrs,
        "spline_resampling_control": ctrl_summary,
        "fwhm_decomposition_at_neg8pct": {
            "atrophy_neg2pct_delta_fwhm_mm": round(atrophy_delta_fwhm_2, 4),
            "atrophy_neg8pct_delta_fwhm_mm": round(atrophy_delta_fwhm_8, 4),
            "pure_cubic_0p5vox_delta_fwhm_mm": round(cubic_delta_fwhm, 4),
            "pure_linear_0p5vox_delta_fwhm_mm": round(
                float(ctrl_summary["linear_shift_0p5vox"]["delta_fwhm_mean"]), 4
            ),
            "csf_frac_gain_at_neg8pct": round(csf_gain_at_8, 4),
            "real_csf_slope_predicted_bio_delta_fwhm_mm": round(predicted_bio_fwhm, 4),
        },
        "hgb_neg8pct_ablation": {
            "hgb_prob_0pct": round(p0_base, 4),
            "hgb_prob_neg8pct": round(p8_base, 4),
            "hgb_fpr_neg8pct": round(fpr8_base, 4),
            "top_drivers": hgb_drivers[:6],
        },
    }
    return ctrl_df, summary


# ---------------------------------------------------------------------------
# Part B: Official Containerized MRIQC 24.0.2 Audit on 10 Stage 3B Atrophy Scans
# ---------------------------------------------------------------------------
def prepare_stage3b_mriqc_bids() -> tuple[Path, pd.DataFrame]:
    bids_dir = OUT_DIR / "mriqc_atrophy_bids"
    meta_tsv = OUT_DIR / "mriqc_atrophy_ghibli_meta.tsv"
    if meta_tsv.exists() and (bids_dir / "dataset_description.json").exists():
        print(f"[Part B] Reusing existing Stage 3B MRIQC BIDS tree at {bids_dir}")
        return bids_dir, pd.read_csv(meta_tsv, sep="\t")

    bids_dir.mkdir(parents=True, exist_ok=True)
    (bids_dir / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "ghibli Stage 3B Diffeomorphic Atrophy MRIQC 24.0.2 Audit",
                "BIDSVersion": "1.9.0",
                "DatasetType": "raw",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Pick 2 clean MR-ART subjects (one younger adult ~24y, one middle-aged ~45y)
    part = pd.read_csv(MRART_PARTICIPANTS, sep="\t")
    part["subject"] = part["participant_id"].str.replace("sub-", "", regex=False)
    scores = pd.read_csv(MRART_SCORES, sep="\t")
    scores["subject"] = scores["bids_name"].str.extract(r"sub-([0-9]+)")[0]
    std_clean = (
        scores[(scores["score"] == 1) & (scores["bids_name"].str.contains("acq-standard"))]
        .merge(part[["subject", "age", "sex"]], on="subject", how="inner")
        .sort_values("age")
        .reset_index(drop=True)
    )
    picks = [std_clean.iloc[len(std_clean) // 4], std_clean.iloc[(3 * len(std_clean)) // 4]]

    scans = discover_bids_scans(MRART_BIDS, modalities=["T1w"])
    scan_map = {s.base_id: s for s in scans if s.nifti_path.exists()}

    rows: list[dict[str, Any]] = []
    for s_idx, rec in enumerate(picks, start=1):
        sub_label = f"sub-atrophy{s_idx:02d}"
        src_name = str(rec["bids_name"])
        src_sub = str(rec["subject"])
        scan = scan_map[src_name]
        loaded = load_bids_scan(scan)
        data, aff, zooms = canonicalize_to_ras(loaded.img)
        base_icv, _, _ = _resolve_icv_mask(data, aff, modality="T1w", icv_mask=None, device="cpu")

        anat_dir = bids_dir / sub_label / "anat"
        anat_dir.mkdir(parents=True, exist_ok=True)

        for pct in [0.0, -2.0, -4.0, -6.0, -8.0]:
            acq = f"atrophy{int(abs(pct)):02d}"
            bids_stem = f"{sub_label}_acq-{acq}_T1w"
            cfg = AtrophyConfig(target_gm_delta_pct=pct, pattern="global")
            res = apply_diffeomorphic_atrophy(
                data, aff, zooms, cfg, modality="T1w", icv_mask=base_icv, device="cpu"
            )
            nib.save(nib.Nifti1Image(res.warped_data.astype(np.float32), aff), str(anat_dir / f"{bids_stem}.nii.gz"))
            sidecar = dict(loaded.sidecar)
            sidecar.pop("SimulationProvenance", None)
            (anat_dir / f"{bids_stem}.json").write_text(json.dumps(sidecar, indent=2) + "\n", encoding="utf-8")

            # Also record blind ghibli IQMs & volumetrics for exact side-by-side comparison
            icv_b, _, _ = _resolve_icv_mask(res.warped_data, aff, modality="T1w", icv_mask=None, device="cpu")
            iqms = extract_structural_iqms(
                res.warped_data, zooms=zooms, affine=aff, modality="T1w", icv_mask=icv_b, device="cpu"
            )
            vols = extract_structural_volumetrics(
                res.warped_data, zooms=zooms, affine=aff, modality="T1w", icv_mask=icv_b, device="cpu"
            )
            rows.append(
                {
                    "bids_name": bids_stem,
                    "subject_bids": sub_label,
                    "source_mrart_subject": src_sub,
                    "source_age": float(rec["age"]),
                    "source_sex": str(rec["sex"]),
                    "target_gm_delta_pct": float(pct),
                    **res.to_metadata(),
                    **{f"vol_{k}": v for k, v in vols.items()},
                    **{f"iqm_{k}": v for k, v in iqms.items()},
                }
            )
            print(
                f"  Wrote {bids_stem}: real_gm={res.realized_gm_delta_pct:+.2f}%, "
                f"blind_bpf={vols['bpf']:.4f}, cjv={iqms['cjv']:.3f}"
            )

    df = pd.DataFrame(rows)
    df.to_csv(meta_tsv, sep="\t", index=False)
    return bids_dir, df


def run_containerized_mriqc(bids_dir: Path, nprocs: int = 6) -> Path:
    mriqc_out = OUT_DIR / "mriqc_atrophy_out"
    group_tsv = mriqc_out / "group_T1w.tsv"
    if group_tsv.exists():
        print(f"[Part B] Reusing existing official MRIQC output at {group_tsv}")
        return group_tsv

    mriqc_work = OUT_DIR / "mriqc_atrophy_work"
    tf_cache = REPO_ROOT / "benchmark_output" / "external_qa" / "cache" / "templateflow"
    mriqc_out.mkdir(parents=True, exist_ok=True)
    mriqc_work.mkdir(parents=True, exist_ok=True)
    tf_cache.mkdir(parents=True, exist_ok=True)

    base_binds = [
        f"{bids_dir.resolve()}:/data:ro",
        f"{mriqc_out.resolve()}:/out",
        f"{mriqc_work.resolve()}:/work",
        f"{tf_cache.resolve()}:/templateflow",
    ]
    bind_args: list[str] = []
    for b in base_binds:
        bind_args.extend(["-B", b])

    env_args = ["--env", "TEMPLATEFLOW_HOME=/templateflow"]
    for level in ("participant", "group"):
        cmd = [
            "apptainer",
            "run",
            "--cleanenv",
            *env_args,
            *bind_args,
            str(MRIQC_SIF),
            "/data",
            "/out",
            level,
            "--no-sub",
            "--nprocs",
            str(nprocs),
            "--omp-nthreads",
            "2",
            "--mem-gb",
            "16",
            "-w",
            "/work",
        ]
        if level == "participant":
            cmd.extend(["--modalities", "T1w"])
        print(f"[Part B] Running official MRIQC 24.0.2 ({level})...")
        t0 = time.time()
        subprocess.run(cmd, check=True)
        print(f"[Part B] MRIQC {level} finished in {time.time() - t0:.1f}s")

    # Purge heavy MRIQC work directory after clean completion
    if mriqc_work.exists():
        shutil.rmtree(mriqc_work, ignore_errors=True)
        print(f"[Part B] Purged temporary MRIQC workdir {mriqc_work}")
    return group_tsv


def analyze_part_b_mriqc(meta_df: pd.DataFrame, group_tsv: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    mq = pd.read_csv(group_tsv, sep="\t")
    df = meta_df.merge(mq, on="bids_name", how="inner")
    df["mriqc_bpf"] = 1.0 - df["icvs_csf"]

    # Within-subject deltas relative to 0% atrophy
    base = df[df["target_gm_delta_pct"] == 0.0].set_index("subject_bids")
    for col in ["icvs_gm", "icvs_wm", "icvs_csf", "mriqc_bpf", "cjv", "cnr", "snrd_total", "fwhm_avg", "inu_range", "efc"]:
        bvals = df["subject_bids"].map(base[col])
        df[f"delta_{col}"] = df[col] - bvals
        df[f"pct_{col}"] = ((df[col] - bvals) / np.maximum(bvals.abs(), 1e-6)) * 100.0

    # Train disjoint official-MRIQC QC classifiers on remaining 146 real MR-ART subjects
    mrart_m = pd.read_csv(MRART_MERGED, sep="\t")
    mrart_m["subject"] = mrart_m["bids_name"].str.extract(r"sub-([0-9]+)")[0]
    excl_subs = set(df["source_mrart_subject"].astype(str).unique())
    train = mrart_m[~mrart_m["subject"].isin(excl_subs)].dropna(subset=OFFICIAL_MRIQC_QC_FEATURES + ["score"])
    X_tr = train[OFFICIAL_MRIQC_QC_FEATURES].to_numpy(dtype=np.float64)
    y_tr = (train["score"].to_numpy(dtype=int) >= 2).astype(int)

    lr_mq = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    ).fit(X_tr, y_tr)
    hgb_mq = HistGradientBoostingClassifier(
        max_iter=120, max_depth=4, learning_rate=0.06, random_state=42
    ).fit(X_tr, y_tr)

    X_eval = df[OFFICIAL_MRIQC_QC_FEATURES].to_numpy(dtype=np.float64)
    df["mriqc_qc_prob_lr"] = lr_mq.predict_proba(X_eval)[:, 1]
    df["mriqc_qc_pred_lr"] = lr_mq.predict(X_eval)
    df["mriqc_qc_prob_hgb"] = hgb_mq.predict_proba(X_eval)[:, 1]
    df["mriqc_qc_pred_hgb"] = hgb_mq.predict(X_eval)

    # Per-subject Spearman correlations vs commanded atrophy magnitude (+0..+8%)
    mag = -df["target_gm_delta_pct"].to_numpy()
    per_sub_rhos: dict[str, list[float]] = {
        k: [] for k in ["icvs_gm", "icvs_csf", "mriqc_bpf", "cjv", "cnr", "snrd_total", "fwhm_avg", "inu_range"]
    }
    for _sid, grp in df.groupby("subject_bids"):
        gmag = -grp["target_gm_delta_pct"].to_numpy()
        for k in per_sub_rhos:
            per_sub_rhos[k].append(float(stats.spearmanr(gmag, grp[k])[0]))

    levels: list[dict[str, Any]] = []
    for pct, grp in df.groupby("target_gm_delta_pct"):
        levels.append(
            {
                "target_gm_delta_pct": float(pct),
                "n": int(len(grp)),
                "realized_gm_delta_pct_mean": round(float(grp["realized_gm_delta_pct"].mean()), 3),
                "mriqc_icvs_gm_mean": round(float(grp["icvs_gm"].mean()), 5),
                "mriqc_icvs_gm_pct_delta": round(float(grp["pct_icvs_gm"].mean()), 3),
                "mriqc_icvs_csf_mean": round(float(grp["icvs_csf"].mean()), 5),
                "mriqc_icvs_csf_pct_delta": round(float(grp["pct_icvs_csf"].mean()), 3),
                "mriqc_bpf_mean": round(float(grp["mriqc_bpf"].mean()), 5),
                "mriqc_bpf_delta": round(float(grp["delta_mriqc_bpf"].mean()), 5),
                "mriqc_cjv_mean": round(float(grp["cjv"].mean()), 4),
                "mriqc_cnr_mean": round(float(grp["cnr"].mean()), 4),
                "mriqc_snrd_mean": round(float(grp["snrd_total"].mean()), 3),
                "mriqc_fwhm_avg_mean": round(float(grp["fwhm_avg"].mean()), 4),
                "mriqc_inu_range_mean": round(float(grp["inu_range"].mean()), 4),
                "mriqc_qc_fpr_lr": round(float(grp["mriqc_qc_pred_lr"].mean()), 4),
                "mriqc_qc_fpr_hgb": round(float(grp["mriqc_qc_pred_hgb"].mean()), 4),
                "mriqc_qc_prob_lr_mean": round(float(grp["mriqc_qc_prob_lr"].mean()), 4),
                "mriqc_qc_prob_hgb_mean": round(float(grp["mriqc_qc_prob_hgb"].mean()), 4),
            }
        )

    summary = {
        "n_scans": int(len(df)),
        "n_subjects": int(df["subject_bids"].nunique()),
        "mean_within_subject_spearman_vs_atrophy": {
            k: round(float(np.mean(v)), 4) for k, v in per_sub_rhos.items()
        },
        "pooled_pearson_r_target_vs_mriqc_pct_icvs_gm": round(
            float(stats.pearsonr(mag, -df["pct_icvs_gm"])[0]), 4
        ),
        "pooled_pearson_r_target_vs_mriqc_delta_bpf": round(
            float(stats.pearsonr(mag, -df["delta_mriqc_bpf"])[0]), 4
        ),
        "pooled_pearson_r_ghibli_vs_mriqc_delta_bpf": round(
            float(stats.pearsonr(df["vol_bpf"] - df["subject_bids"].map(base["vol_bpf"]), df["delta_mriqc_bpf"])[0]),
            4,
        ),
        "official_mriqc_qc_fpr_lr_all_atrophy": round(
            float(df[df["target_gm_delta_pct"] < 0.0]["mriqc_qc_pred_lr"].mean()), 4
        ),
        "official_mriqc_qc_fpr_hgb_all_atrophy": round(
            float(df[df["target_gm_delta_pct"] < 0.0]["mriqc_qc_pred_hgb"].mean()), 4
        ),
        "levels": levels,
    }
    return df, summary


# ---------------------------------------------------------------------------
# Publication 3-Panel Figure
# ---------------------------------------------------------------------------
def plot_stage3b_audit_figure(
    s_part_a: dict[str, Any],
    mriqc_df: pd.DataFrame,
    s_part_b: dict[str, Any],
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(17.8, 5.3), dpi=180)
    plt.subplots_adjust(wspace=0.42)

    # Panel A: Official MRIQC 24.0.2 Tissue Fraction Tracking (Zero Self-Grading)
    ax = axes[0]
    lv = pd.DataFrame(s_part_b["levels"]).sort_values("target_gm_delta_pct", ascending=False)
    x_mag = -lv["target_gm_delta_pct"].to_numpy()
    ax.plot(x_mag, -lv["realized_gm_delta_pct_mean"].to_numpy(), "--o", color="#1f77b4", lw=2.0, label="Realized Jacobian GM Loss (%)")
    ax.plot(
        x_mag,
        -lv["mriqc_icvs_gm_pct_delta"].to_numpy(),
        "-s",
        color="#2ca02c",
        lw=2.3,
        label=f"Official MRIQC Δicvs_gm% (ρ={s_part_b['mean_within_subject_spearman_vs_atrophy']['icvs_gm']:+.2f})",
    )
    ax.plot(
        x_mag,
        -lv["mriqc_bpf_delta"].to_numpy() * 100.0,
        "-^",
        color="#9467bd",
        lw=2.1,
        label=f"Official MRIQC -Δ(1-icvs_csf) ×100 (ρ={s_part_b['mean_within_subject_spearman_vs_atrophy']['mriqc_bpf']:+.2f})",
    )
    ax.set_xlabel("Commanded Global GM Atrophy (%)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Measured Volume / Fraction Loss (%)", fontsize=9.8, fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.6, framealpha=0.92)
    ax.set_title(
        f"A. Official MRIQC 24.0.2 Tissue Recovery (n={s_part_b['n_scans']})\n"
        f"ghibli ↔ MRIQC ΔBPF r={s_part_b['pooled_pearson_r_ghibli_vs_mriqc_delta_bpf']:.3f}",
        fontsize=10.3,
        fontweight="bold",
    )

    # Panel B: Official MRIQC Artifact IQMs & Disjoint Official-MRIQC Classifier Stability
    ax = axes[1]
    base_cjv = float(lv.loc[lv["target_gm_delta_pct"] == 0.0, "mriqc_cjv_mean"].iloc[0])
    base_snrd = float(lv.loc[lv["target_gm_delta_pct"] == 0.0, "mriqc_snrd_mean"].iloc[0])
    base_fwhm = float(lv.loc[lv["target_gm_delta_pct"] == 0.0, "mriqc_fwhm_avg_mean"].iloc[0])

    ax.plot(x_mag, ((lv["mriqc_cjv_mean"] / base_cjv) - 1.0) * 100.0, "-o", color="#1f77b4", lw=2.0, label="MRIQC cjv (% shift)")
    ax.plot(x_mag, ((lv["mriqc_snrd_mean"] / base_snrd) - 1.0) * 100.0, "-s", color="#2ca02c", lw=2.0, label="MRIQC snrd_total (% shift)")
    ax.plot(x_mag, ((lv["mriqc_fwhm_avg_mean"] / base_fwhm) - 1.0) * 100.0, "-^", color="#ff7f0e", lw=2.0, label="MRIQC fwhm_avg (% shift)")
    ax.axhline(0.0, color="#7f8c8d", ls="--", lw=1.0)
    ax.set_xlabel("Commanded Global GM Atrophy (%)", fontsize=9.8, fontweight="bold")
    ax.set_ylabel("Official MRIQC IQM Shift vs. 0% (%)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(-10.0, 22.0)
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(
        x_mag,
        lv["mriqc_qc_prob_lr_mean"].to_numpy() * 100.0,
        ":D",
        color="#d62728",
        lw=2.0,
        label="Official-MRIQC LR P(Artifact) (%)",
    )
    ax2.plot(
        x_mag,
        lv["mriqc_qc_prob_hgb_mean"].to_numpy() * 100.0,
        "-.v",
        color="#8c564b",
        lw=1.8,
        label="Official-MRIQC HGB P(Artifact) (%)",
    )
    ax2.set_ylabel("Official-MRIQC QC P(Artifact) (%)", fontsize=9.2, color="#b22222", fontweight="bold")
    ax2.set_ylim(-5.0, 65.0)
    ax2.tick_params(axis="y", colors="#b22222")

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=7.3, framealpha=0.92)
    ax.set_title(
        f"B. Official MRIQC Orthogonality & Zero-Self-Grading QC\n"
        f"FPR on Atrophy: LR={s_part_b['official_mriqc_qc_fpr_lr_all_atrophy']*100:.0f}%, HGB={s_part_b['official_mriqc_qc_fpr_hgb_all_atrophy']*100:.0f}%",
        fontsize=10.3,
        fontweight="bold",
    )

    # Panel C: FWHM Decomposition (Real CSF Slope vs Cubic Spline vs Linear vs Atrophy)
    ax = axes[2]
    fd = s_part_a["fwhm_decomposition_at_neg8pct"]
    rc = s_part_a["real_mrart_fwhm_vs_age_and_csf"]
    cats = [
        "Cubic B-Spline\n(+0.5 vox,\n0% Atrophy)",
        "Real MR-ART\nCSF-Slope\nPredicted",
        "Atrophy -2%\n(3B-1 Obs.)",
        "Atrophy -8%\n(3B-1 Obs.)",
        "Linear Interp.\n(+0.5 vox,\n0% Atrophy)",
    ]
    vals = [
        fd["pure_cubic_0p5vox_delta_fwhm_mm"],
        fd["real_csf_slope_predicted_bio_delta_fwhm_mm"],
        fd["atrophy_neg2pct_delta_fwhm_mm"],
        fd["atrophy_neg8pct_delta_fwhm_mm"],
        fd["pure_linear_0p5vox_delta_fwhm_mm"],
    ]
    cols = ["#2ca02c", "#9467bd", "#1f77b4", "#ff7f0e", "#d62728"]
    xb = np.arange(len(cats))
    bars = ax.bar(xb, vals, width=0.58, color=cols, edgecolor="black", lw=0.6, alpha=0.88)
    for b, v in zip(bars, vals, strict=True):
        ax.text(
            b.get_x() + b.get_width() / 2.0,
            max(v, 0.0) + 0.04,
            f"{v:+.2f} mm",
            ha="center",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
        )
    ax.set_xticks(xb)
    ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylabel("Δ FWHM_avg (mm)", fontsize=9.8, fontweight="bold")
    ax.set_ylim(min(0.0, min(vals) - 0.15), max(vals) * 1.25 + 0.15)
    ax.axhline(0.0, color="#7f8c8d", ls="--", lw=1.0)
    ax.grid(axis="y", alpha=0.25)
    ax.set_title(
        f"C. FWHM_avg Decomposition (Spline vs. CSF Biology)\n"
        f"Real MR-ART CSF↔FWHM ρ={rc['rho_csf_vs_ghibli_fwhm_avg']:+.2f} (MRIQC {rc['rho_csf_vs_mriqc_fwhm_avg']:+.2f})",
        fontsize=10.3,
        fontweight="bold",
    )

    fig.suptitle(
        "Stage 3B External Audit: Official Containerized MRIQC 24.0.2 Verification & FWHM_avg Physics",
        fontsize=13.0,
        fontweight="bold",
        y=1.02,
    )
    out_fig = OUT_DIR / "fig1_stage3b_mriqc_and_fwhm_audit.png"
    fig.savefig(out_fig, bbox_inches="tight", dpi=180)
    plt.close(fig)
    return out_fig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nprocs", type=int, default=6)
    parser.add_argument("--skip-mriqc", action="store_true", help="Only run Part A + BIDS prep.")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)

    _ctrl_df, s_part_a = run_part_a_fwhm_diagnostic(n_jobs=min(args.nprocs, 4))
    print("\n=== Part A: FWHM & HGB Diagnostic ===")
    print(json.dumps(s_part_a, indent=2))

    bids_dir, meta_df = prepare_stage3b_mriqc_bids()
    if args.skip_mriqc:
        return

    group_tsv = run_containerized_mriqc(bids_dir, nprocs=args.nprocs)
    mriqc_df, s_part_b = analyze_part_b_mriqc(meta_df, group_tsv)
    fig_path = plot_stage3b_audit_figure(s_part_a, mriqc_df, s_part_b)

    payload = {
        "benchmark": "stage3b_mriqc_and_fwhm_audit",
        "part_a_fwhm_and_hgb_diagnostic": s_part_a,
        "part_b_official_mriqc_24_0_2_audit": s_part_b,
        "figure": str(fig_path.relative_to(REPO_ROOT)),
    }
    REF_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved aggregate reference -> {REF_JSON}")
    print(f"Saved audit figure        -> {fig_path}")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
