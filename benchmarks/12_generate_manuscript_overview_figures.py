#!/usr/bin/env python3
"""Generate camera-ready overview figures (Fig 0 schematic & Fig 1 Stage 1A/Act 2 site wall).

Reads exclusively from tracked aggregate reference JSONs under `benchmarks/references/`
and writes publication-grade PNGs into `benchmark_output/00_manuscript_figures/`.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
REF_DIR = REPO_ROOT / "benchmarks" / "references"
OUT_DIR = REPO_ROOT / "benchmark_output" / "00_manuscript_figures"


def make_fig0_architecture(out_path: Path) -> None:
    """Create clean publication schematic of ghibli's 7-stage causal forward model & Dual-Index QC."""
    fig, ax = plt.subplots(figsize=(15.5, 6.2), dpi=220)
    ax.set_xlim(0, 15.5)
    ax.set_ylim(0, 6.2)
    ax.axis("off")

    def draw_box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        fc: str,
        ec: str,
        title_color: str = "#111111",
    ) -> None:
        box = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.08,rounding_size=0.14",
            linewidth=1.5,
            edgecolor=ec,
            facecolor=fc,
        )
        ax.add_patch(box)
        ax.text(
            x + w / 2,
            y + h - 0.24,
            title,
            ha="center",
            va="top",
            fontsize=8.8,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + h - 0.56,
            body,
            ha="center",
            va="top",
            fontsize=7.3,
            color="#222222",
            linespacing=1.28,
        )

    def arrow(x0: float, y0: float, x1: float, y1: float, color: str = "#333333") -> None:
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0, y0),
            arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.32", lw=1.6, color=color),
        )

    ax.text(
        7.75,
        5.92,
        "GHIBLI Unified 7-Stage Causal Acquisition Forward Model, Zero-Disk Replay & Dual-Index QC",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#111111",
    )

    # Top Row: Input + 7 Causal Stages
    y_top, h_top = 3.55, 1.95
    stages = [
        (
            0.25,
            1.75,
            "0. Input BIDS",
            "Real T1w/T2w/\nFLAIR/BOLD/DWI\n(or synthesize\nfrom T1w only)\nRAS+ canonical",
            "#f0f4f8",
            "#486581",
        ),
        (
            2.25,
            1.80,
            "1. BIOLOGICAL_PRE",
            "ICV-conserving\ndiffeomorphic\natrophy & 6 focal\nlesions (mass eff.)\n(0 defect burden)",
            "#e6f4ea",
            "#1e7e34",
        ),
        (
            4.30,
            1.80,
            "2. SITE_PRE",
            "6 empirical site\nprofiles (1.5T/3T)\nTrio→Prisma upg.\n4D EPI/DWI hw\n+ coil B1/noise",
            "#e8f0fe",
            "#1a56db",
        ),
        (
            6.35,
            1.85,
            "3. SPATIAL / 4D",
            "motion_4d (FD)\neddy_currents\nslice_dropout\nepi_suscept.\nmetal / aniso.",
            "#fff4e5",
            "#d97706",
        ),
        (
            8.45,
            1.90,
            "4. K-SPACE",
            "PE motion_3d\n(MR-ART cal.)\nghosting / N/2\nwrap_around\ngibbs / rf_spike",
            "#fde8e8",
            "#c81e1e",
        ),
        (
            10.60,
            1.80,
            "5–6. BIAS & NOISE",
            "Site-coupled B1\nbias_field (INU)\nMulti-coil NC-χ\nrician_noise\ntemporal_drift",
            "#f3e8ff",
            "#7e22ce",
        ),
        (
            12.65,
            2.55,
            "7. POST-RECON & BLINDING",
            "fov_cropping & defacing\nShuffled opaque BIDS IDs\n(acq-vXX / run-XX)\nZero filename/JSON leakage\nmanifest.tsv + recipe.json",
            "#fef3c7",
            "#b45309",
        ),
    ]
    for x, w, title, body, fc, ec in stages:
        draw_box(x, y_top, w, h_top, title, body, fc, ec)

    for idx in range(len(stages) - 1):
        x0 = stages[idx][0] + stages[idx][1] + 0.04
        x1 = stages[idx + 1][0] - 0.04
        arrow(x0, y_top + h_top / 2, x1, y_top + h_top / 2)

    # Bottom Row: Three Decoupled Downstream Pillars
    y_bot, h_bot = 0.45, 2.25
    draw_box(
        0.35,
        y_bot,
        3.90,
        h_bot,
        "A. Zero-Disk Deterministic Replay",
        "Hierarchical SHA-256 RNG (derive_seed)\n"
        "Common Random Numbers (CRN) coupling\n"
        "20/20 (100%) SHA-256 bit-exact across 5 mod.\n"
        "max_abs_diff = 0.0 (1.75–5.12 s/scan)\n"
        "64,428× compression (90.4 GB → 1.44 MB)",
        "#f8fafc",
        "#475569",
    )
    draw_box(
        4.65,
        y_bot,
        4.65,
        h_bot,
        "B. Blind NiPreps-Aligned IQMs & Volumetrics",
        "43 T1w/T2w/FLAIR + 23 BOLD + 26 DWI blind IQMs\n"
        "22×–110× faster than MRIQC 24.0.2 / FastSurfer\n"
        "Optional lesion masking (exclude_mask) cuts pathology FPR\n"
        "Soft-PVE volumetrics (eTIV ρ=0.951, BPF ρ=0.903 vs SynthSeg)\n"
        "Directly compatible with MRIQC / fMRIPrep / QSIPrep TSVs",
        "#ecfdf5",
        "#047857",
    )
    draw_box(
        9.70,
        y_bot,
        5.50,
        h_bot,
        "C. Harmonization Audit & Dual-Index QC (ghibli qc-index)",
        "Strict leakage-free OOS CV: ComBat, CovBat, GAM, Long. ComBat,\n"
        "Quantile+BW-OT, Long. BW-OT, W-BLR, SHASH HBR, GPU Adv-cVAE\n"
        "Q_abs ∈ [0, 100]: Single-scan convex site-invariant usability\n"
        "  (catches whole-site failures AUC 0.820–0.892 where ComBat=0.50)\n"
        "Q_rel_pct ∈ [0, 100]: Local site χ²_p percentile (n≥8) + top3_culprits",
        "#eff6ff",
        "#1d4ed8",
    )

    # Vertical connector arrows from Stage 7 down to bottom pillars
    arrow(13.9, y_top - 0.05, 12.45, y_bot + h_bot + 0.06, color="#1d4ed8")
    arrow(13.2, y_top - 0.05, 7.0, y_bot + h_bot + 0.06, color="#047857")
    arrow(12.75, y_top - 0.05, 2.3, y_bot + h_bot + 0.06, color="#475569")
    # Horizontal flow B -> C
    arrow(9.34, y_bot + h_bot / 2, 9.66, y_bot + h_bot / 2, color="#1d4ed8")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_fig1_stage1a_and_site_wall(out_path: Path) -> None:
    """Plot Stage 1A v1->v2 MRIQC alignment leap + Act 2 empirical site-vs-retest hierarchy & FPR."""
    v1 = json.loads((REF_DIR / "mrart_stage1a_baseline.json").read_text())
    v2 = json.loads((REF_DIR / "mrart_stage1a_v2_baseline.json").read_text())
    s2b = json.loads((REF_DIR / "stage2b_cross_site_qc_transfer.json").read_text())

    # Panel A data: v1 vs v2 Spearman rho on MR-ART n=436
    v1_map = {
        r["metric"]: r["spearman_rho"]
        for r in v1["metric_alignment"]
        if r.get("spearman_rho") is not None
    }
    v2_rows = [
        r
        for r in v2["metric_alignment"]
        if r.get("spearman_rho") is not None and r["metric"] in v1_map
    ]
    v2_rows.sort(key=lambda r: float(r["spearman_rho"]))
    # Select 15 most informative shared structural IQMs (top + key improved)
    keep = [r for r in v2_rows if r["metric"] not in ("qi_2", "summary_gm_mean", "snr_gm")]
    metrics = [r["metric"] for r in keep]
    r_v1 = [float(v1_map[m]) for m in metrics]
    r_v2 = [float(r["spearman_rho"]) for r in keep]

    fig = plt.figure(figsize=(15.5, 5.8), dpi=220)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.15, 0.95], wspace=0.34)

    # Panel A: Stage 1A v1 -> v2 MRIQC 24.0.2 Alignment Leap
    ax_a = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(metrics))
    ax_a.hlines(y_pos, r_v1, r_v2, color="#94a3b8", linewidth=2.0, zorder=1)
    ax_a.scatter(r_v1, y_pos, color="#ef4444", s=45, label="ghibli v1 (5 STRONG)", zorder=2)
    ax_a.scatter(r_v2, y_pos, color="#0f766e", s=55, label="ghibli v2 (14 STRONG)", zorder=3)
    ax_a.axvline(0.75, color="#0f766e", linestyle="--", linewidth=1.0, alpha=0.7, label="STRONG threshold (ρ = 0.75)")
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(metrics, fontsize=8.0)
    ax_a.set_xlabel("Spearman ρ vs. Official MRIQC 24.0.2 (MR-ART n=436)", fontsize=8.8, fontweight="bold")
    ax_a.set_title("A. Act 1: Structural IQM v1 → v2 Alignment Leap", fontsize=10, fontweight="bold")
    ax_a.set_xlim(-0.05, 1.06)
    ax_a.set_ylim(-2.6, len(metrics) - 0.3)
    ax_a.legend(fontsize=7.5, loc="lower left", framealpha=0.94)
    ax_a.grid(axis="x", alpha=0.25)

    # Panel B: Empirical Site-vs-Retest SD Ratio (ON-Harmony 6-repeat traveling subjects)
    ax_b = fig.add_subplot(gs[0, 1])
    # Exact verified ON-Harmony ratios from stage2_empirical_site_targets & benchmarks/README.md
    hier_items = [
        ("T2w bg_stdv", 12.0, "Hardware-tied"),
        ("T1w bg_stdv", 9.0, "Hardware-tied"),
        ("DWI efc_b0", 8.4, "Hardware-tied"),
        ("DWI b0_snr", 8.2, "Hardware-tied"),
        ("BOLD gsr_y", 8.1, "Hardware-tied"),
        ("T1w wm2max", 6.9, "Hardware-tied"),
        ("BOLD snr", 6.6, "Hardware-tied"),
        ("T1w fwhm_avg", 6.4, "Hardware-tied"),
        ("T1w inu_range", 3.9, "Hardware-tied"),
        ("BOLD fd_mean", 1.45, "Session/Motion"),
        ("T1w efc", 0.96, "Session/Motion"),
        ("DWI bad_slices", 0.96, "Session/Motion"),
        ("BOLD dvars_std", 0.71, "Session/Motion"),
    ][::-1]
    labels_b = [x[0] for x in hier_items]
    ratios_b = [x[1] for x in hier_items]
    colors_b = ["#1d4ed8" if x[2] == "Hardware-tied" else "#d97706" for x in hier_items]
    y_b = np.arange(len(labels_b))
    bars_b = ax_b.barh(y_b, ratios_b, color=colors_b, alpha=0.88, height=0.68)
    ax_b.axvline(1.0, color="#333333", linestyle="--", linewidth=1.0, label="Site SD = Retest SD (1.0×)")
    for bar, val in zip(bars_b, ratios_b, strict=True):
        ax_b.text(val + 0.18, bar.get_y() + bar.get_height() / 2, f"{val:.1f}×", va="center", fontsize=7.5)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(labels_b, fontsize=8.0)
    ax_b.set_xlabel("Between-Scanner SD / Scan-Rescan SD (ON-Harmony)", fontsize=8.8, fontweight="bold")
    ax_b.set_title("B. Act 2: Empirical Site-vs-Session Variance Hierarchy", fontsize=10, fontweight="bold")
    ax_b.set_xlim(0, 13.8)
    # Custom legend patches
    p_hw = patches.Patch(color="#1d4ed8", alpha=0.88, label="Hardware-tied (4×–12×)")
    p_ses = patches.Patch(color="#d97706", alpha=0.88, label="Session/Motion (0.7×–1.5×)")
    ax_b.legend(handles=[p_hw, p_ses], fontsize=7.5, loc="lower right", framealpha=0.92)
    ax_b.grid(axis="x", alpha=0.25)

    # Panel C: Catastrophic Raw Unseen-Scanner Clean FPR Collapse (MR-ART -> 26 real scanners)
    ax_c = fig.add_subplot(gs[0, 2])
    exp1 = s2b["experiment1_real_false_positive_disparity"]
    cohorts = ["ON-Harmony\n(8 scanners)", "SRPBS\n(12 scanners)", "SPINS\n(6 scanners)"]
    c_keys = ["on_harmony", "srpbs", "spins"]
    raw_fpr = [100.0 * exp1[k]["stages"]["raw"]["target_overall_fpr_ge2"] for k in c_keys]
    cb_fpr = [
        100.0 * exp1[k]["stages"]["combat_clean_anchored"]["target_overall_fpr_ge2"] for k in c_keys
    ]
    x_c = np.arange(len(cohorts))
    w = 0.34
    b1 = ax_c.bar(x_c - w / 2, raw_fpr, w, color="#dc2626", alpha=0.9, label="Raw MR-ART Model")
    b2 = ax_c.bar(x_c + w / 2, cb_fpr, w, color="#0f766e", alpha=0.9, label="Clean-Anchored ComBat")
    for bars in (b1, b2):
        for bar in bars:
            h_v = bar.get_height()
            ax_c.text(
                bar.get_x() + bar.get_width() / 2,
                h_v + 1.5,
                f"{h_v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                fontweight="bold",
            )
    ax_c.set_xticks(x_c)
    ax_c.set_xticklabels(cohorts, fontsize=8.3)
    ax_c.set_ylabel("Clean Scan False-Positive Rate (%)", fontsize=8.8, fontweight="bold")
    ax_c.set_title("C. Act 2: Raw Unseen-Scanner Collapse", fontsize=10, fontweight="bold")
    ax_c.set_ylim(0, 116)
    ax_c.legend(fontsize=7.5, loc="upper left", framealpha=0.92)
    ax_c.grid(axis="y", alpha=0.25)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    make_fig0_architecture(OUT_DIR / "fig0_causal_architecture.png")
    make_fig1_stage1a_and_site_wall(OUT_DIR / "fig1_stage1a_and_stage2_site_wall.png")
    print(f"Generated overview figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
