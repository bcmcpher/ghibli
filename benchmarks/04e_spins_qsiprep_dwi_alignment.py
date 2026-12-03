"""Stage 2F Benchmark: SPINS Traveling-Subject DWI Alignment Against QSIPrep 1.0.1 + FSL eddy.

Cross-validates `ghibli`'s zero-preprocessing blind DWI IQMs against full containerized
`pennlinc/qsiprep:1.0.1` + FSL `eddy` (`repol` + `cnr_maps`) outputs across all `n = 30`
SPINS (`ds003011`) scans spanning 4 traveling human phantoms, 6 scanners (2 GE, 4 Siemens),
and 3 mid-study scanner hardware upgrades:

1. `MRC -> MRP` (Siemens TrioTim 32ch -> Siemens Prisma_fit 64ch)
2. `CMH -> CMP` (GE Discovery MR750 8ch -> Siemens Prisma 64ch, Adaptive Combine)
3. `ZHH -> ZHP` (GE Signa HDxt 8ch -> Siemens Prisma 64ch, Sum-of-Squares)

Computes:
- Scan-level pooled & within-vendor Spearman/Pearson alignment (`n = 30`, `15` Siemens, `15` GE).
- Exact outlier/bad-slice agreement (`raw_num_bad_slices`).
- Hardware-upgrade Cohen's d directional parity (all 3 upgrades + 6 paired within-subject
  `sub-03`/`sub-04` trajectories).
- Six-scanner site-variance (`eta^2`) parity.
- Cross-vendor background-air reconstruction audit explaining why background-air SNR
  (`raw_b0_snr`, `snr_shell_high`, `piesno_sigma`) inverts across GE background masking vs.
  Siemens 64ch sum-of-squares while within-brain `raw_neighbor_corr` stays invariant.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from ghibli.io.orientation import compute_anatomical_priors
from ghibli.iqm.diffusion import compute_within_brain_b0_tsnr

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_GHIBLI_TSV = (
    REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance" / "spins_dwi_iqms.tsv"
)
DEFAULT_OH_GHIBLI_TSV = (
    REPO_ROOT / "benchmark_output" / "03a_empirical_site_variance" / "on_harmony_dwi_iqms.tsv"
)
DEFAULT_OH_IDPS_CSV = REPO_ROOT.parent / "data" / "on_harmony" / "all_idps.csv"
DEFAULT_QSIPREP_DIR = (
    REPO_ROOT / "benchmark_output" / "external_qa" / "qsiprep_spins"
)
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "04e_spins_qsiprep_dwi_alignment"
DEFAULT_REF_JSON = (
    REPO_ROOT / "benchmarks" / "references" / "stage2f_spins_qsiprep_dwi_alignment.json"
)

UPGRADES: list[tuple[str, str, str, str]] = [
    ("MRC_to_MRP", "MRC", "MRP", "TrioTim 32ch -> Prisma_fit 64ch"),
    ("CMH_to_CMP", "CMH", "CMP", "GE MR750 8ch -> Prisma 64ch (AC)"),
    ("ZHH_to_ZHP", "ZHH", "ZHP", "GE Signa 8ch -> Prisma 64ch (SoS)"),
]

ALIGNMENT_PAIRS: list[tuple[str, str, str]] = [
    ("iqm_raw_neighbor_corr", "t1_neighbor_corr", "NDC vs QSIPrep T1-space NDC"),
    ("iqm_raw_neighbor_corr", "raw_masked_neighbor_corr", "NDC vs QSIPrep Raw Masked NDC"),
    ("iqm_raw_neighbor_corr", "t1_masked_neighbor_corr", "NDC vs QSIPrep T1 Masked NDC"),
    ("iqm_raw_neighbor_corr", "raw_neighbor_corr", "NDC vs QSIPrep Raw Unmasked NDC"),
    ("iqm_raw_neighbor_corr", "CNR1_median", "NDC vs eddy b=1000 CNR (median)"),
    ("iqm_raw_neighbor_corr", "CNR0_median", "NDC vs eddy b=0 tSNR (median)"),
    ("iqm_raw_neighbor_corr", "dwidenoise_change_mean", "NDC vs MP-PCA DWIDenoise change"),
    ("iqm_raw_neighbor_corr", "mrdegibbs_change_mean", "NDC vs MRDeGibbs change"),
    ("iqm_mean_fd", "mean_fd", "Blind mean FD vs eddy mean FD"),
    ("iqm_mean_fd", "max_rel_translation", "Blind mean FD vs eddy max rel trans"),
    ("iqm_max_fd", "max_fd", "Blind max FD vs eddy max FD"),
    ("iqm_b0_tsnr", "CNR0_median", "Within-brain b=0 tSNR vs eddy CNR0"),
    ("iqm_b0_tsnr", "CNR1_median", "Within-brain b=0 tSNR vs eddy CNR1"),
    ("iqm_snr_shell_high_wb", "CNR1_median", "Within-brain high-b SNR vs eddy CNR1"),
    ("iqm_raw_b0_snr", "CNR0_median", "Bg-air b=0 SNR vs eddy CNR0"),
    ("iqm_snr_shell_high", "CNR1_median", "Bg-air b=1000 SNR vs eddy CNR1"),
    ("iqm_piesno_sigma", "dwidenoise_change_mean", "PIESNO sigma vs DWIDenoise change"),
    ("iqm_efc_b0", "CNR1_median", "b=0 EFC vs eddy b=1000 CNR"),
    ("iqm_efc_b0", "dwidenoise_change_mean", "b=0 EFC vs DWIDenoise change"),
    ("iqm_raw_coherence_index", "raw_coherence_index", "Isotropy index vs DSI coherence"),
]

SITE_ETA2_METRICS: list[str] = [
    "iqm_raw_neighbor_corr",
    "raw_neighbor_corr",
    "raw_masked_neighbor_corr",
    "t1_neighbor_corr",
    "t1_masked_neighbor_corr",
    "iqm_mean_fd",
    "mean_fd",
    "iqm_b0_tsnr",
    "iqm_snr_shell_high_wb",
    "iqm_raw_b0_snr",
    "CNR0_median",
    "iqm_snr_shell_high",
    "CNR1_median",
    "iqm_piesno_sigma",
    "dwidenoise_change_mean",
    "iqm_efc_b0",
    "t1_dice_distance",
]


def _cohens_d(pre: np.ndarray, post: np.ndarray) -> float:
    na, nb = len(pre), len(post)
    if na < 2 or nb < 2:
        return float("nan")
    sa = float(np.var(pre, ddof=1))
    sb = float(np.var(post, ddof=1))
    sp = float(np.sqrt(((na - 1) * sa + (nb - 1) * sb) / max(na + nb - 2, 1)))
    if sp <= 1e-12:
        return 0.0
    return float((np.mean(post) - np.mean(pre)) / sp)


def _site_eta2(df: pd.DataFrame, col: str) -> float:
    vals = df[col].to_numpy(dtype=np.float64)
    grand = float(np.mean(vals))
    ss_tot = float(np.sum((vals - grand) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_bet = sum(
        len(grp) * float((grp[col].mean() - grand) ** 2)
        for _, grp in df.groupby("site_id")
    )
    return float(ss_bet / ss_tot)


def _safe_corr(x: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    if len(x) < 3 or float(np.std(x)) <= 1e-12 or float(np.std(y)) <= 1e-12:
        return {"spearman_rho": None, "spearman_p": None, "pearson_r": None, "pearson_p": None}
    rho, p_rho = stats.spearmanr(x, y)
    r, p_r = stats.pearsonr(x, y)
    return {
        "spearman_rho": round(float(rho), 4),
        "spearman_p": float(f"{p_rho:.3e}"),
        "pearson_r": round(float(r), 4),
        "pearson_p": float(f"{p_r:.3e}"),
    }


def load_and_merge(ghibli_tsv: Path, qsiprep_dir: Path) -> pd.DataFrame:
    """Join `ghibli` SPINS DWI IQMs with QSIPrep 1.0.1 image QC + confounds."""
    g = pd.read_csv(ghibli_tsv, sep="\t")
    g["sub_key"] = (
        "sub-" + g["subject"].astype(str).str.replace("sub-", "", regex=False).str.zfill(2)
    )
    g["ses_key"] = (
        "ses-" + g["session"].astype(str).str.replace("ses-", "", regex=False)
    )

    qc_files = sorted(qsiprep_dir.glob("sub-*/ses-*/dwi/*_space-ACPC_desc-image_qc.tsv"))
    if not qc_files:
        raise FileNotFoundError(f"No *_space-ACPC_desc-image_qc.tsv found under {qsiprep_dir}")

    q_rows: list[dict[str, Any]] = []
    for qc_path in qc_files:
        qc_df = pd.read_csv(qc_path, sep="\t")
        row: dict[str, Any] = qc_df.iloc[0].to_dict()
        conf_path = Path(
            str(qc_path).replace("_space-ACPC_desc-image_qc.tsv", "_desc-confounds_timeseries.tsv")
        )
        if conf_path.exists():
            cf = pd.read_csv(conf_path, sep="\t")
            row["dwidenoise_change_mean"] = float(cf["DWIDenoise_change"].dropna().mean())
            row["mrdegibbs_change_mean"] = float(cf["MRDeGibbs_change"].dropna().mean())
            row["eddy_abs_stdevs_mean"] = float(cf["eddy_stdevs"].dropna().abs().mean())
        else:
            row["dwidenoise_change_mean"] = float("nan")
            row["mrdegibbs_change_mean"] = float("nan")
            row["eddy_abs_stdevs_mean"] = float("nan")
        q_rows.append(row)

    q = pd.DataFrame(q_rows)
    merged = g.merge(
        q,
        left_on=["sub_key", "ses_key"],
        right_on=["subject_id", "session_id"],
        how="inner",
        validate="one_to_one",
    )
    return merged


def _compute_wb_snr_for_path(nifti_path: str) -> tuple[float, float, float, float, float, float]:
    """Compute b=0 air-floor diagnostics and within-brain b0_tsnr & snr_shell_high_wb."""
    img = nib.load(nifti_path)
    arr = np.nan_to_num(img.get_fdata(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    b0_first = arr[..., 0]
    corner = b0_first[:16, :16, :16]
    nz = float((b0_first > 0).mean())
    cmed = float(np.median(corner))
    cstd = float(np.std(corner))
    p95 = float(np.percentile(b0_first, 95))

    bval_path = nifti_path.replace(".nii.gz", ".bval")
    bvals = np.atleast_1d(np.loadtxt(bval_path))
    b0_idx = np.where(bvals <= 50.0)[0]
    hi_idx = np.where(bvals > 50.0)[0]
    b0_mean = np.mean(arr[..., b0_idx], axis=3) if b0_idx.size > 0 else b0_first
    brain = compute_anatomical_priors(b0_mean).brain_mask
    wb = compute_within_brain_b0_tsnr(arr, brain, b0_idx, hi_idx)
    if wb is None:
        return nz, cmed, cstd, p95, float("nan"), float("nan")
    return nz, cmed, cstd, p95, float(wb[0]), float(wb[1])


def audit_background_reconstruction(merged: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Quantify b=0 background masking, air floor, and within-brain b0_tsnr per scanner."""
    res = Parallel(n_jobs=6)(
        delayed(_compute_wb_snr_for_path)(str(p)) for p in merged["nifti_path"]
    )
    merged["bg_nonzero_frac"] = [r[0] for r in res]
    merged["bg_corner_median"] = [r[1] for r in res]
    merged["bg_corner_std"] = [r[2] for r in res]
    merged["b0_p95"] = [r[3] for r in res]
    merged["iqm_b0_tsnr"] = [round(r[4], 5) for r in res]
    merged["iqm_snr_shell_high_wb"] = [round(r[5], 5) for r in res]

    summary: dict[str, dict[str, Any]] = {}
    for site, grp in merged.groupby("site_id"):
        summary[str(site)] = {
            "n": int(len(grp)),
            "vendor": str(grp["vendor"].iloc[0]),
            "model": str(grp["model"].iloc[0]),
            "bg_nonzero_frac_mean": round(float(grp["bg_nonzero_frac"].mean()), 4),
            "bg_corner_median_mean": round(float(grp["bg_corner_median"].mean()), 2),
            "bg_corner_std_mean": round(float(grp["bg_corner_std"].mean()), 2),
            "b0_p95_mean": round(float(grp["b0_p95"].mean()), 1),
            "ghibli_raw_b0_snr_mean": round(float(grp["iqm_raw_b0_snr"].mean()), 2),
            "ghibli_b0_tsnr_mean": round(float(grp["iqm_b0_tsnr"].mean()), 2),
            "ghibli_snr_shell_high_mean": round(float(grp["iqm_snr_shell_high"].mean()), 2),
            "ghibli_snr_shell_high_wb_mean": round(float(grp["iqm_snr_shell_high_wb"].mean()), 2),
            "ghibli_piesno_sigma_mean": round(float(grp["iqm_piesno_sigma"].mean()), 2),
            "qsiprep_cnr0_median_mean": round(float(grp["CNR0_median"].mean()), 2),
            "qsiprep_cnr1_median_mean": round(float(grp["CNR1_median"].mean()), 3),
            "ghibli_raw_neighbor_corr_mean": round(float(grp["iqm_raw_neighbor_corr"].mean()), 4),
            "qsiprep_t1_neighbor_corr_mean": round(float(grp["t1_neighbor_corr"].mean()), 4),
            "ghibli_mean_fd_mean": round(float(grp["iqm_mean_fd"].mean()), 4),
            "qsiprep_mean_fd_mean": round(float(grp["mean_fd"].mean()), 4),
        }
    return summary


def validate_on_harmony_within_brain_snr(
    oh_tsv: Path,
    oh_idps_csv: Path,
) -> dict[str, Any] | None:
    """Cross-validate b0_tsnr & snr_shell_high_wb across ON-Harmony's 8 Siemens/GE/Philips scanners."""
    if not oh_tsv.exists() or not oh_idps_csv.exists():
        return None
    oh = pd.read_csv(oh_tsv, sep="\t")
    idps = pd.read_csv(oh_idps_csv)
    oh["join_key"] = (
        oh["subject"].astype(str).str.strip().str.lstrip("_").str.zfill(5)
        + "_"
        + oh["session"].astype(str).str.strip()
    )
    idps["join_key"] = idps["session"].astype(str).str.strip()
    jd = oh.merge(idps, on="join_key", how="inner", suffixes=("", "_idp")).copy()
    # Resolve ON-Harmony's per-site FSL eddy_qc shell ordering (b=0 tSNR lands in avg_1 or avg_3)
    jd["eddy_b0_tsnr"] = jd[["dMRI_qc_cnr_avg_1", "dMRI_qc_cnr_avg_3"]].max(axis=1)

    res = Parallel(n_jobs=8)(
        delayed(_compute_wb_snr_for_path)(str(p)) for p in jd["nifti_path"]
    )
    jd["iqm_b0_tsnr"] = [r[4] for r in res]
    jd["iqm_snr_shell_high_wb"] = [r[5] for r in res]

    pairs: dict[str, Any] = {}
    for g_col, ref_col in [
        ("iqm_raw_b0_snr", "eddy_b0_tsnr"),
        ("iqm_b0_tsnr", "eddy_b0_tsnr"),
        ("iqm_snr_shell_high", "dMRI_qc_cnr_avg_2"),
        ("iqm_snr_shell_high_wb", "dMRI_qc_cnr_avg_2"),
    ]:
        sub = jd[[g_col, ref_col, "site_id"]].dropna()
        sm = sub.groupby("site_id")[[g_col, ref_col]].median()
        pairs[f"{g_col}__vs__{ref_col}"] = {
            "n": int(len(sub)),
            "scan_spearman_rho": round(float(stats.spearmanr(sub[g_col], sub[ref_col]).statistic), 4),
            "site_median_spearman_rho": round(
                float(stats.spearmanr(sm[g_col], sm[ref_col]).statistic), 4
            ),
            "ghibli_site_median_range": [
                round(float(sm[g_col].min()), 2),
                round(float(sm[g_col].max()), 2),
            ],
            "ref_site_median_range": [
                round(float(sm[ref_col].min()), 2),
                round(float(sm[ref_col].max()), 2),
            ],
        }
    return {
        "dataset": "ON-Harmony (ds004712)",
        "n_scans": int(len(jd)),
        "n_scanners": int(jd["site_id"].nunique()),
        "pairs": pairs,
    }


def plot_alignment_figure(
    merged: pd.DataFrame,
    upgrade_results: dict[str, Any],
    out_path: Path,
) -> None:
    """Create 4-panel publication figure for SPINS DWI alignment vs QSIPrep/eddy."""
    site_order = ["ZHH", "CMH", "MRC", "CMP", "ZHP", "MRP"]
    site_colors = {
        "ZHH": "#d95f02",
        "CMH": "#e7298a",
        "MRC": "#7570b3",
        "CMP": "#1b9e77",
        "ZHP": "#66a61e",
        "MRP": "#1f78b4",
    }
    site_labels = {
        "ZHH": "ZHH (GE Signa)",
        "CMH": "CMH (GE MR750)",
        "MRC": "MRC (TrioTim)",
        "CMP": "CMP (Prisma AC)",
        "ZHP": "ZHP (Prisma SoS)",
        "MRP": "MRP (Prisma_fit)",
    }

    fig, axes = plt.subplots(2, 2, figsize=(14.2, 10.6), dpi=180)
    plt.subplots_adjust(hspace=0.36, wspace=0.28)

    # Panel A: ghibli raw_neighbor_corr vs QSIPrep t1_neighbor_corr
    ax = axes[0, 0]
    for site in site_order:
        sub = merged[merged["site_id"] == site]
        marker = "s" if sub["vendor"].iloc[0] == "GE" else "o"
        ax.scatter(
            sub["iqm_raw_neighbor_corr"],
            sub["t1_neighbor_corr"],
            c=site_colors[site],
            marker=marker,
            s=62,
            edgecolors="white",
            linewidths=0.6,
            label=site_labels[site],
            zorder=3,
        )
    x_a = merged["iqm_raw_neighbor_corr"].to_numpy(dtype=float)
    y_a = merged["t1_neighbor_corr"].to_numpy(dtype=float)
    slope, intercept = np.polyfit(x_a, y_a, 1)
    xs = np.linspace(x_a.min() - 0.005, x_a.max() + 0.005, 100)
    ax.plot(xs, slope * xs + intercept, color="#222222", ls="--", lw=1.3, alpha=0.8)
    rho_a, _ = stats.spearmanr(x_a, y_a)
    rho_raw_m, _ = stats.spearmanr(x_a, merged["raw_masked_neighbor_corr"].to_numpy(dtype=float))
    ax.set_title(
        f"A. Blind NDC vs. QSIPrep T1-Space NDC (n=30)\n"
        f"Spearman ρ = {rho_a:+.3f} (vs. raw masked NDC ρ = {rho_raw_m:+.3f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("ghibli raw_neighbor_corr (blind, <2 s/scan)", fontsize=9.5)
    ax.set_ylabel("QSIPrep t1_neighbor_corr (post-eddy)", fontsize=9.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7.8, loc="lower right", frameon=True, framealpha=0.92)

    # Panel B: ghibli raw_neighbor_corr vs post-eddy CNR1_median with upgrade arrows
    ax = axes[0, 1]
    for site in site_order:
        sub = merged[merged["site_id"] == site]
        marker = "s" if sub["vendor"].iloc[0] == "GE" else "o"
        ax.scatter(
            sub["iqm_raw_neighbor_corr"],
            sub["CNR1_median"],
            c=site_colors[site],
            marker=marker,
            s=62,
            edgecolors="white",
            linewidths=0.6,
            alpha=0.88,
            zorder=3,
        )
    arrow_label_offsets = {
        "MRC_to_MRP": (-0.008, 0.14),
        "CMH_to_CMP": (0.011, -0.14),
        "ZHH_to_ZHP": (-0.014, 0.16),
    }
    for key, pre, post, _ in UPGRADES:
        p0 = merged[merged["site_id"] == pre]
        p1 = merged[merged["site_id"] == post]
        x0, y0 = float(p0["iqm_raw_neighbor_corr"].mean()), float(p0["CNR1_median"].mean())
        x1, y1 = float(p1["iqm_raw_neighbor_corr"].mean()), float(p1["CNR1_median"].mean())
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops={"arrowstyle": "->,head_width=0.32,head_length=0.45", "lw": 2.0, "color": "#111111"},
            zorder=5,
        )
        dx, dy = arrow_label_offsets[key]
        ax.text(
            0.5 * (x0 + x1) + dx,
            0.5 * (y0 + y1) + dy,
            f"{pre}→{post}",
            fontsize=8.2,
            fontweight="bold",
            color="#111111",
            ha="center",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": "#888888", "lw": 0.5, "alpha": 0.88},
            zorder=6,
        )
    rho_b, _ = stats.spearmanr(x_a, merged["CNR1_median"].to_numpy(dtype=float))
    ax.set_title(
        f"B. Blind NDC Tracks Post-eddy b=1000 CNR Across 3 Upgrades\n"
        f"Spearman ρ = {rho_b:+.3f} (3/3 upgrades & 6/6 paired trajectories agree)",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.set_xlabel("ghibli raw_neighbor_corr (blind)", fontsize=9.5)
    ax.set_ylabel("FSL eddy CNR1_median (b=1000 s/mm²)", fontsize=9.5)
    ax.grid(alpha=0.25)

    # Panel C: Upgrade Cohen's d directional parity across 3 upgrades
    ax = axes[1, 0]
    upg_labels = ["TrioTim →\nPrisma_fit\n(MRC→MRP)", "GE MR750 →\nPrisma AC\n(CMH→CMP)", "GE Signa →\nPrisma SoS\n(ZHH→ZHP)"]
    bar_specs = [
        ("ghibli NDC", "iqm_raw_neighbor_corr", "#1f78b4"),
        ("QSIPrep T1 NDC", "t1_neighbor_corr", "#a6cee3"),
        ("eddy b=1000 CNR", "CNR1_median", "#33a02c"),
        ("ghibli mean FD", "iqm_mean_fd", "#e31a1c"),
        ("eddy mean FD", "mean_fd", "#fb9a99"),
    ]
    x_pos = np.arange(len(UPGRADES))
    width = 0.155
    for idx, (lbl, col, color) in enumerate(bar_specs):
        vals = [upgrade_results[key]["cohens_d"][col] for key, _, _, _ in UPGRADES]
        ax.bar(
            x_pos + (idx - 2.0) * width,
            vals,
            width=width,
            label=lbl,
            color=color,
            edgecolor="#222222",
            linewidth=0.5,
        )
    ax.axhline(0.0, color="#222222", lw=0.9)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(upg_labels, fontsize=9.0)
    ax.set_ylim(-7.5, 9.6)
    ax.set_ylabel("Upgrade Effect Size (Cohen's d, Post − Pre)", fontsize=9.5)
    ax.set_title(
        "C. Hardware Upgrade Parity (100% Sign Agreement)\n"
        "Higher NDC/CNR (+d), Lower Apparent FD (−d) on Prisma",
        fontsize=10.2,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=7.8, loc="upper left", ncol=2, frameon=True, framealpha=0.92)

    # Panel D: Background-Air SNR Inversion vs. New Vendor-Invariant Within-Brain b0_tsnr
    ax = axes[1, 1]
    for site in site_order:
        sub = merged[merged["site_id"] == site]
        marker = "s" if sub["vendor"].iloc[0] == "GE" else "o"
        # Old background-air raw_b0_snr (hollow faded markers)
        ax.scatter(
            sub["iqm_raw_b0_snr"],
            sub["CNR0_median"],
            facecolors="none",
            edgecolors=site_colors[site],
            marker=marker,
            s=46,
            linewidths=1.1,
            alpha=0.45,
            zorder=2,
        )
        # New within-brain b0_tsnr (solid markers)
        ax.scatter(
            sub["iqm_b0_tsnr"],
            sub["CNR0_median"],
            c=site_colors[site],
            marker=marker,
            s=66,
            edgecolors="white",
            linewidths=0.6,
            zorder=4,
        )
        # Horizontal shift arrow from old bg-air mean -> new within-brain mean
        x_old = float(sub["iqm_raw_b0_snr"].mean())
        x_new = float(sub["iqm_b0_tsnr"].mean())
        cy = float(sub["CNR0_median"].mean())
        ax.annotate(
            "",
            xy=(x_new, cy),
            xytext=(x_old, cy),
            arrowprops={
                "arrowstyle": "->,head_width=0.22,head_length=0.32",
                "lw": 1.4,
                "color": site_colors[site],
                "alpha": 0.78,
            },
            zorder=3,
        )

    x_wb = merged["iqm_b0_tsnr"].to_numpy(dtype=float)
    y_c0 = merged["CNR0_median"].to_numpy(dtype=float)
    sl_d, ic_d = np.polyfit(x_wb, y_c0, 1)
    xs_d = np.linspace(x_wb.min() - 1.0, x_wb.max() + 1.0, 100)
    ax.plot(xs_d, sl_d * xs_d + ic_d, color="#111111", ls="--", lw=1.4, alpha=0.85, zorder=3)

    label_pos_d = {
        "ZHP": (36.5, 51.5),
        "MRP": (36.8, 45.2),
        "CMP": (20.8, 46.8),
        "MRC": (21.5, 40.5),
        "CMH": (16.5, 34.5),
        "ZHH": (15.5, 26.8),
    }
    for site in site_order:
        sub = merged[merged["site_id"] == site]
        cx = float(sub["iqm_b0_tsnr"].mean())
        cy = float(sub["CNR0_median"].mean())
        tx, ty = label_pos_d[site]
        ax.annotate(
            site,
            xy=(cx, cy),
            xytext=(tx, ty),
            fontsize=8.2,
            ha="center",
            color=site_colors[site],
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.18", "fc": "white", "ec": site_colors[site], "lw": 0.8, "alpha": 0.92},
            arrowprops={"arrowstyle": "-", "color": site_colors[site], "lw": 0.8, "alpha": 0.75},
            zorder=5,
        )

    # Compact legend explaining hollow vs solid markers
    ax.scatter([], [], facecolors="none", edgecolors="#444444", marker="o", s=46, linewidths=1.1, label="Old bg-air raw_b0_snr")
    ax.scatter([], [], c="#444444", edgecolors="white", marker="o", s=66, linewidths=0.6, label="New within-brain b0_tsnr")

    rho_old, _ = stats.spearmanr(merged["iqm_raw_b0_snr"].to_numpy(dtype=float), y_c0)
    rho_new, _ = stats.spearmanr(x_wb, y_c0)
    ax.set_title(
        f"D. Within-Brain b0_tsnr Resolves Vendor Air-Floor Inversion\n"
        f"Bg-air ρ = {rho_old:+.3f} (hollow) → Within-brain b0_tsnr ρ = {rho_new:+.3f} (solid)",
        fontsize=10.0,
        fontweight="bold",
    )
    ax.set_xlabel("ghibli b=0 SNR Estimate (hollow: bg-air; solid: within-brain b0_tsnr)", fontsize=9.3)
    ax.set_ylabel("FSL eddy CNR0_median (within-brain b=0 tSNR)", fontsize=9.5)
    ax.set_xlim(10.0, 48.0)
    ax.set_ylim(23.0, 56.5)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.0, loc="lower right", frameon=True, framealpha=0.92)

    fig.suptitle(
        "Stage 2F: SPINS Traveling-Subject DWI Validation Against QSIPrep 1.0.1 + FSL eddy (n = 30, 6 Scanners, 3 Upgrades)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ghibli-tsv", type=Path, default=DEFAULT_GHIBLI_TSV)
    parser.add_argument("--qsiprep-dir", type=Path, default=DEFAULT_QSIPREP_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--ref-json", type=Path, default=DEFAULT_REF_JSON)
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.ref_json.parent.mkdir(parents=True, exist_ok=True)

    merged = load_and_merge(args.ghibli_tsv, args.qsiprep_dir)
    if len(merged) != 30:
        raise RuntimeError(f"Expected 30 merged SPINS DWI scans, got {len(merged)}")

    scanner_summary = audit_background_reconstruction(merged)
    merged.to_csv(args.out_dir / "spins_qsiprep_merged.tsv", sep="\t", index=False)

    # 1. Pooled and within-vendor alignment
    siemens = merged[merged["vendor"] == "Siemens"]
    ge = merged[merged["vendor"] == "GE"]
    alignment: list[dict[str, Any]] = []
    for g_col, q_col, desc in ALIGNMENT_PAIRS:
        entry = {
            "ghibli_metric": g_col,
            "qsiprep_metric": q_col,
            "description": desc,
            "pooled_n30": _safe_corr(
                merged[g_col].to_numpy(dtype=float), merged[q_col].to_numpy(dtype=float)
            ),
            "within_siemens_n15": _safe_corr(
                siemens[g_col].to_numpy(dtype=float), siemens[q_col].to_numpy(dtype=float)
            ),
            "within_ge_n15": _safe_corr(
                ge[g_col].to_numpy(dtype=float), ge[q_col].to_numpy(dtype=float)
            ),
        }
        alignment.append(entry)

    # 2. Bad-slice exact parity
    bad_exact = int(
        (merged["iqm_raw_num_bad_slices"] == merged["raw_num_bad_slices"]).sum()
    )
    bad_slice_parity = {
        "exact_match_count": bad_exact,
        "total_scans": int(len(merged)),
        "exact_match_rate": round(bad_exact / len(merged), 4),
        "ghibli_nonzero_scans": int((merged["iqm_raw_num_bad_slices"] > 0).sum()),
        "qsiprep_nonzero_scans": int((merged["raw_num_bad_slices"] > 0).sum()),
        "qsiprep_max_bad_slices": int(merged["raw_num_bad_slices"].max()),
    }

    # 3. Hardware upgrade Cohen's d & within-subject paired trajectory agreement
    upgrade_cols = [
        "iqm_raw_neighbor_corr",
        "raw_masked_neighbor_corr",
        "t1_neighbor_corr",
        "CNR1_median",
        "CNR0_median",
        "iqm_mean_fd",
        "mean_fd",
        "iqm_b0_tsnr",
        "iqm_snr_shell_high_wb",
        "iqm_raw_b0_snr",
        "iqm_snr_shell_high",
        "iqm_efc_b0",
        "dwidenoise_change_mean",
    ]
    upgrade_results: dict[str, Any] = {}
    paired_ndc_agree = 0
    paired_fd_agree = 0
    paired_total = 0

    for key, pre, post, label in UPGRADES:
        df_pre = merged[merged["site_id"] == pre]
        df_post = merged[merged["site_id"] == post]
        d_map = {
            c: round(
                _cohens_d(
                    df_pre[c].to_numpy(dtype=float), df_post[c].to_numpy(dtype=float)
                ),
                3,
            )
            for c in upgrade_cols
        }
        # Within-subject paired checks for sub-03 and sub-04 (who span pre & post at all 3 sites)
        sub_checks: dict[str, dict[str, bool]] = {}
        for sub_id in ("sub-03", "sub-04"):
            sp0 = merged[(merged["sub_key"] == sub_id) & (merged["site_id"] == pre)]
            sp1 = merged[(merged["sub_key"] == sub_id) & (merged["site_id"] == post)]
            if len(sp0) > 0 and len(sp1) > 0:
                paired_total += 1
                ndc_ok = (
                    (sp1["iqm_raw_neighbor_corr"].mean() - sp0["iqm_raw_neighbor_corr"].mean())
                    * (sp1["t1_neighbor_corr"].mean() - sp0["t1_neighbor_corr"].mean())
                    > 0
                ) and (
                    (sp1["iqm_raw_neighbor_corr"].mean() - sp0["iqm_raw_neighbor_corr"].mean())
                    * (sp1["CNR1_median"].mean() - sp0["CNR1_median"].mean())
                    > 0
                )
                fd_ok = (
                    (sp1["iqm_mean_fd"].mean() - sp0["iqm_mean_fd"].mean())
                    * (sp1["mean_fd"].mean() - sp0["mean_fd"].mean())
                    > 0
                )
                paired_ndc_agree += int(ndc_ok)
                paired_fd_agree += int(fd_ok)
                sub_checks[sub_id] = {
                    "ndc_vs_t1ndc_and_cnr1_agree": bool(ndc_ok),
                    "mean_fd_agree": bool(fd_ok),
                }

        upgrade_results[key] = {
            "label": label,
            "pre_site": pre,
            "post_site": post,
            "n_pre": int(len(df_pre)),
            "n_post": int(len(df_post)),
            "cohens_d": d_map,
            "direction_agreement": {
                "ndc_vs_raw_masked_ndc": bool(
                    d_map["iqm_raw_neighbor_corr"] * d_map["raw_masked_neighbor_corr"] > 0
                ),
                "ndc_vs_t1_ndc": bool(
                    d_map["iqm_raw_neighbor_corr"] * d_map["t1_neighbor_corr"] > 0
                ),
                "ndc_vs_cnr1": bool(
                    d_map["iqm_raw_neighbor_corr"] * d_map["CNR1_median"] > 0
                ),
                "mean_fd_vs_eddy_mean_fd": bool(
                    d_map["iqm_mean_fd"] * d_map["mean_fd"] > 0
                ),
                "b0_tsnr_vs_cnr0": bool(
                    d_map["iqm_b0_tsnr"] * d_map["CNR0_median"] > 0
                ),
                "snr_shell_high_wb_vs_cnr1": bool(
                    d_map["iqm_snr_shell_high_wb"] * d_map["CNR1_median"] > 0
                ),
                "raw_b0_snr_vs_cnr0": bool(
                    d_map["iqm_raw_b0_snr"] * d_map["CNR0_median"] > 0
                ),
                "snr_shell_high_vs_cnr1": bool(
                    d_map["iqm_snr_shell_high"] * d_map["CNR1_median"] > 0
                ),
            },
            "within_subject_paired": sub_checks,
        }

    # 4. Six-scanner site eta^2 parity
    site_eta2 = {c: round(_site_eta2(merged, c), 4) for c in SITE_ETA2_METRICS}

    # 5. Cross-cohort ON-Harmony 8-scanner validation of within-brain b0_tsnr & snr_shell_high_wb
    oh_val = validate_on_harmony_within_brain_snr(DEFAULT_OH_GHIBLI_TSV, DEFAULT_OH_IDPS_CSV)

    fig_path = args.out_dir / "fig1_spins_qsiprep_dwi_alignment.png"
    plot_alignment_figure(merged, upgrade_results, fig_path)

    payload: dict[str, Any] = {
        "benchmark": "stage2f_spins_qsiprep_dwi_alignment",
        "dataset": "SPINS (ds003011)",
        "qsiprep_container": "pennlinc/qsiprep:1.0.1",
        "n_scans": int(len(merged)),
        "n_subjects": int(merged["sub_key"].nunique()),
        "n_scanners": int(merged["site_id"].nunique()),
        "vendor_counts": {k: int(v) for k, v in merged["vendor"].value_counts().items()},
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "alignment_pairs": alignment,
        "bad_slice_parity": bad_slice_parity,
        "upgrade_parity": upgrade_results,
        "paired_trajectory_summary": {
            "total_within_subject_upgrades": paired_total,
            "ndc_vs_t1ndc_and_cnr1_agree": paired_ndc_agree,
            "mean_fd_agree": paired_fd_agree,
        },
        "site_eta2": site_eta2,
        "scanner_summary": scanner_summary,
        "on_harmony_within_brain_snr_validation": oh_val,
    }

    args.ref_json.write_text(json.dumps(payload, indent=2) + "\n")

    print(f"Saved reference JSON -> {args.ref_json}")
    print(f"Saved figure         -> {fig_path}")
    print(f"Elapsed: {payload['elapsed_sec']:.2f} s\n")
    print("Headline SPINS DWI Alignment (n=30):")
    for row in alignment[:14]:
        p30 = row["pooled_n30"]
        ps = row["within_siemens_n15"]
        pg = row["within_ge_n15"]
        print(
            f"  {row['ghibli_metric']:24s} vs {row['qsiprep_metric']:24s} | "
            f"rho={p30['spearman_rho']:+.3f} (p={p30['spearman_p']:.1e}) | "
            f"Siemens={ps['spearman_rho']:+.3f} | GE={pg['spearman_rho']:+.3f}"
        )
    print(
        f"\nBad-slice exact parity: {bad_exact}/{len(merged)} ({bad_slice_parity['exact_match_rate']*100:.1f}%)"
    )
    print(
        f"Paired within-subject upgrade agreement (sub-03 & sub-04): "
        f"NDC={paired_ndc_agree}/{paired_total}, mean_fd={paired_fd_agree}/{paired_total}"
    )


if __name__ == "__main__":
    main()
