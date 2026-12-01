"""Stage 2 (Phase 2.3): Non-Circular Multi-Site & Harmonization Benchmark.

Validates `ghibli`'s empirically grounded scanner catalog (`configs/sites_catalog.yaml`),
4D EPI/DWI scanner baselines, and site-vs-session decomposition directly against real
traveling-subject cohorts (`ON-Harmony ds004712`, `SRPBS`, `SPINS ds003011`):

1. Generates a multimodal multi-site benchmark cohort from real clean ON-Harmony `OXF1PRI`
   reference scans (`T1w`, `bold`, `dwi`) swept across all curated scanner profiles in
   `configs/sites_catalog.yaml` under two conditions:
   - Clean multi-site (`s = 0` artifacts) — directly comparable to real traveling-subject cohorts.
   - Multi-site + session artifacts (factorial defects) — tests whether ComBat & CovBat remove
     scanner effects while preserving true continuous `defect_burden` QC signal.
2. Compares simulated site effect sizes (`Site η²`, cross-site relative IQM spread, `ANOVA F`,
   `Cov/Corr Frobenius`, `Site LR/RF AUC`) directly against real empirical targets from
   `benchmarks/references/stage2_empirical_site_targets.json` (zero circularity!).
3. Quantifies simulated vs. real Trio -> Prisma hardware-upgrade IQM shifts (`Siemens_3T_Trio_32ch`
   -> `Siemens_3T_32ch` / `Siemens_3T_64ch_HighAccel` vs. real `SPINS` `MRC -> MRP` and
   `ON-Harmony` `OXF3TRI -> OXF1PRI`/`OXF2PRI`).
4. Verifies explicit site-vs-session variance split logging (`site_inu_span` vs `session_inu_span`,
   `site_noise_sigma_abs` vs `session_noise_sigma_abs`).
5. Emits publication-style PNG figures, `report.md`, `report.html`, and lightweight aggregate
   JSON (`benchmarks/references/stage2_harmonization_baseline.json`).
"""

from __future__ import annotations

import argparse
import html
import json
import os
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from ghibli.config import (
    ArtifactSpec,
    OutputConfig,
    SamplingPlanConfig,
    SimulationConfig,
)
from ghibli.harmonization.audit import run_harmonization_audit
from ghibli.io.bids import BIDSScan, discover_bids_scans
from ghibli.pipeline.engine import run_simulation_plan
from ghibli.sites.generator import load_sites_catalog

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ON_HARMONY_DIR = REPO_ROOT.parent / "data" / "on_harmony"
DEFAULT_SITES_CATALOG = REPO_ROOT / "configs" / "sites_catalog.yaml"
DEFAULT_EMPIRICAL_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2_empirical_site_targets.json"
DEFAULT_OUT_DIR = REPO_ROOT / "benchmark_output" / "03_harmonization_benchmark"
DEFAULT_REF_JSON = REPO_ROOT / "benchmarks" / "references" / "stage2_harmonization_baseline.json"

KEY_IQMS: dict[str, list[str]] = {
    "T1w": [
        "iqm_cjv",
        "iqm_cnr",
        "iqm_efc",
        "iqm_fwhm_avg",
        "iqm_inu_range",
        "iqm_snr_wm",
        "iqm_snr_total",
        "iqm_snrd_total",
        "iqm_wm2max",
        "iqm_summary_bg_mean",
        "iqm_summary_bg_stdv",
    ],
    "bold": [
        "iqm_snr",
        "iqm_efc",
        "iqm_fwhm_avg",
        "iqm_gsr_x",
        "iqm_gsr_y",
        "iqm_tsnr",
        "iqm_dvars_std",
        "iqm_fd_mean",
        "iqm_global_signal_cv",
        "iqm_temporal_drift_slope",
    ],
    "dwi": [
        "iqm_raw_neighbor_corr",
        "iqm_raw_coherence_index",
        "iqm_raw_b0_snr",
        "iqm_snr_shell_high",
        "iqm_efc_b0",
        "iqm_gsr_y_b0",
        "iqm_fwhm_avg_b0",
        "iqm_mean_fd",
    ],
}

ARTIFACTS_BY_MODALITY: dict[str, list[ArtifactSpec]] = {
    "T1w": [
        ArtifactSpec(name="motion_3d"),
        ArtifactSpec(name="bias_field"),
        ArtifactSpec(name="rician_noise"),
        ArtifactSpec(name="gibbs_ringing"),
    ],
    "bold": [
        ArtifactSpec(name="motion_4d"),
        ArtifactSpec(name="nyquist_n2_ghost"),
        ArtifactSpec(name="temporal_drift"),
        ArtifactSpec(name="rician_noise"),
    ],
    "dwi": [
        ArtifactSpec(name="motion_4d"),
        ArtifactSpec(name="eddy_currents_dwi"),
        ArtifactSpec(name="dwi_slice_dropout"),
        ArtifactSpec(name="rician_noise"),
    ],
}


def _select_clean_reference_scans(
    on_harmony_dir: Path,
    modality: str,
    n_subjects: int,
    ref_session: str = "OXF1PRI001",
) -> list[BIDSScan]:
    """Select materialized real clean ON-Harmony reference scans from OXF1PRI001."""
    scans = discover_bids_scans(on_harmony_dir, modalities=[modality])  # type: ignore[list-item]
    picked: list[BIDSScan] = []
    seen_subs: set[str] = set()
    for s in sorted(scans, key=lambda x: (x.subject, x.base_id)):
        if s.session != ref_session or s.subject in seen_subs:
            continue
        if not s.nifti_path.exists() or s.nifti_path.stat().st_size < 1024:
            continue
        if modality == "dwi":
            try:
                shp = nib.load(str(s.nifti_path)).shape
                if len(shp) < 4 or int(shp[3]) < 15:
                    continue
            except Exception:
                continue
        elif modality == "bold":
            try:
                shp = nib.load(str(s.nifti_path)).shape
                if len(shp) < 4 or int(shp[3]) < 20:
                    continue
            except Exception:
                continue
        seen_subs.add(s.subject)
        picked.append(s)
        if len(picked) >= n_subjects:
            break
    return picked


def _compute_site_eta2_and_spread(df: pd.DataFrame, iqm_cols: list[str]) -> dict[str, dict[str, float]]:
    """Compute subject-centered site eta^2 and relative cross-site spread (max-min)/median."""
    out: dict[str, dict[str, float]] = {}
    for col in iqm_cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        sub = df[vals.notna()].copy()
        sub[col] = vals[vals.notna()]
        if len(sub) < 6:
            continue
        sub["sc"] = sub[col] - sub.groupby("subject")[col].transform("mean")
        groups = [g["sc"].to_numpy(dtype=np.float64) for _, g in sub.groupby("site_id") if len(g) >= 2]
        if len(groups) < 2:
            continue
        grand = float(np.mean(sub["sc"]))
        ss_b = sum(len(g) * (float(np.mean(g)) - grand) ** 2 for g in groups)
        ss_t = float(np.sum((sub["sc"] - grand) ** 2)) + 1e-12
        eta2 = float(ss_b / ss_t)
        site_meds = sub.groupby("site_id")[col].median()
        med_all = max(abs(float(np.median(sub[col]))), 1e-6)
        rel_span_pct = float(100.0 * (site_meds.max() - site_meds.min()) / med_all)
        out[col] = {
            "subject_centered_site_eta2": round(eta2, 4),
            "site_median_rel_span_pct": round(rel_span_pct, 2),
        }
    return out


def _compute_simulated_upgrade(
    clean_df: pd.DataFrame,
    iqm_cols: list[str],
    pre_site: str = "Siemens_3T_Trio_32ch",
    post_site: str = "Siemens_3T_64ch_HighAccel",
) -> dict[str, Any]:
    """Compute paired within-subject simulated Trio -> Prisma upgrade relative deltas."""
    pre = clean_df[clean_df["site_id"] == pre_site].set_index("subject")
    post = clean_df[clean_df["site_id"] == post_site].set_index("subject")
    common = sorted(set(pre.index) & set(post.index))
    res: dict[str, Any] = {
        "pre_site": pre_site,
        "post_site": post_site,
        "n_paired_subjects": len(common),
        "rel_delta_pct": {},
    }
    for col in iqm_cols:
        if col not in pre.columns or col not in post.columns:
            continue
        v0 = pd.to_numeric(pre.loc[common, col], errors="coerce").to_numpy(dtype=np.float64)
        v1 = pd.to_numeric(post.loc[common, col], errors="coerce").to_numpy(dtype=np.float64)
        ok = np.isfinite(v0) & np.isfinite(v1) & (np.abs(v0) > 1e-8)
        if int(np.sum(ok)) < 2:
            continue
        rel = 100.0 * (v1[ok] - v0[ok]) / np.abs(v0[ok])
        q25, q50, q75 = np.percentile(rel, [25.0, 50.0, 75.0])
        res["rel_delta_pct"][col] = {
            "median": round(float(q50), 2),
            "q25": round(float(q25), 2),
            "q75": round(float(q75), 2),
        }
    return res


def _plot_figures(
    summary: dict[str, Any],
    empirical: dict[str, Any],
    clean_dfs: dict[str, pd.DataFrame],
    covbat_dfs: dict[str, pd.DataFrame],
    fig_dir: Path,
) -> dict[str, Path]:
    fig_dir.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    # Figure 1: Real Traveling-Subject vs. ghibli Simulated Site Eta^2 across T1w, BOLD, DWI
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=140)
    for ax, mod in zip(axes, ["T1w", "bold", "dwi"], strict=True):
        sim_block = summary["modalities"].get(mod, {})
        sim_eta = sim_block.get("clean_site_effects", {})
        if not sim_eta:
            ax.set_title(f"{mod} (no data)")
            continue
        metrics = list(sim_eta.keys())[:9]
        labels = [m.removeprefix("iqm_") for m in metrics]
        x = np.arange(len(metrics))
        w = 0.20

        series: list[tuple[str, list[float], str]] = [
            (
                "ghibli (sim clean)",
                [sim_eta[m]["subject_centered_site_eta2"] for m in metrics],
                "#1f77b4",
            ),
        ]
        for ds_key, ds_label, color in [
            ("on_harmony", "ON-Harmony (real)", "#2ca02c"),
            ("srpbs", "SRPBS (real)", "#ff7f0e"),
            ("spins", "SPINS (real)", "#9467bd"),
        ]:
            vd = empirical.get("datasets", {}).get(ds_key, {}).get(mod, {}).get("variance_decomposition", {})
            if vd:
                series.append(
                    (
                        ds_label,
                        [float(vd.get(m, {}).get("subject_centered_site_eta2", np.nan)) for m in metrics],
                        color,
                    )
                )

        n_s = len(series)
        for idx, (lbl, vals, col) in enumerate(series):
            offset = (idx - (n_s - 1) / 2.0) * w
            ax.bar(x + offset, vals, width=w, label=lbl, color=col, alpha=0.88)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=42, ha="right", fontsize=7.5)
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Subject-Centered Site η²", fontsize=8.5)
        ax.set_title(f"{mod}: Real vs. Simulated Site Variance", fontsize=10)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(fontsize=7.5, loc="lower right")
    fig.suptitle("Stage 2 Non-Circular Realism Check: Cross-Site Effect Size (Real Traveling Subjects vs. ghibli)", fontsize=11.5)
    fig.tight_layout()
    p1 = fig_dir / "fig1_real_vs_sim_site_eta2.png"
    fig.savefig(str(p1), bbox_inches="tight")
    plt.close(fig)
    paths["fig1"] = p1

    # Figure 2: Harmonization Parity (Raw -> ComBat -> CovBat) on Real vs. Simulated Cohorts
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=140)
    cohorts: list[tuple[str, dict[str, Any]]] = []
    for ds_key, lbl in [("on_harmony", "ON-Harmony\nReal T1w"), ("srpbs", "SRPBS\nReal T1w"), ("spins", "SPINS\nReal T1w")]:
        ha = empirical.get("datasets", {}).get(ds_key, {}).get("T1w", {}).get("harmonization_audit")
        if ha:
            cohorts.append((lbl, ha))
    for mod_key, lbl in [("T1w", "ghibli Sim\nT1w+Defects"), ("bold", "ghibli Sim\nBOLD+Defects"), ("dwi", "ghibli Sim\nDWI+Defects")]:
        ha = summary["modalities"].get(mod_key, {}).get("factorial_harmonization")
        if ha:
            cohorts.append((lbl, ha))

    if cohorts:
        c_labels = [c[0] for c in cohorts]
        x = np.arange(len(cohorts))
        w = 0.25
        for ax, metric_key, title in [
            (axes[0], "site_linear_auc", "Site Linear Decoder AUC (lower = better)"),
            (axes[1], "site_rf_auc", "Site Nonlinear RF AUC (lower = better)"),
            (axes[2], "covariance_frobenius_dist", "Within-Site Covariance Frobenius Dist"),
        ]:
            for idx, (st, col) in enumerate([("raw", "#d62728"), ("combat", "#ff7f0e"), ("covbat", "#2ca02c")]):
                vals = [float(c[1][st][metric_key]) for c in cohorts]
                ax.bar(x + (idx - 1) * w, vals, width=w, label=st.upper(), color=col, alpha=0.88)
            ax.set_xticks(x)
            ax.set_xticklabels(c_labels, fontsize=7.5)
            ax.set_title(title, fontsize=9.5)
            ax.grid(axis="y", alpha=0.25)
            if "auc" in metric_key:
                ax.axhline(0.5, ls="--", color="gray", lw=0.9)
                ax.set_ylim(0.0, 1.08)
        axes[0].legend(fontsize=8)
    fig.suptitle("Stage 2 Harmonization Parity: Raw vs. ComBat vs. CovBat (Real Cohorts & ghibli Simulations)", fontsize=11.5)
    fig.tight_layout()
    p2 = fig_dir / "fig2_harmonization_parity.png"
    fig.savefig(str(p2), bbox_inches="tight")
    plt.close(fig)
    paths["fig2"] = p2

    # Figure 3: T1w Simulated Multi-Site PCA Before vs. After CovBat + Defect Burden Preservation
    if "T1w" in clean_dfs and "T1w" in covbat_dfs:
        raw_t1 = clean_dfs["T1w"]
        cov_t1 = covbat_dfs["T1w"]
        iqms = [c for c in KEY_IQMS["T1w"] if c in raw_t1.columns and c in cov_t1.columns]
        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=140)
        sites = sorted(raw_t1["site_id"].astype(str).unique().tolist())
        for ax, (title, frame) in zip(
            axes,
            [("ghibli Simulated T1w (Raw Multi-Site)", raw_t1), ("ghibli Simulated T1w (After CovBat)", cov_t1)],
            strict=True,
        ):
            X = StandardScaler().fit_transform(frame[iqms].fillna(frame[iqms].median()).to_numpy(dtype=np.float64))
            pcs = PCA(n_components=2).fit_transform(X)
            for s in sites:
                m = frame["site_id"].astype(str).to_numpy() == s
                ax.scatter(pcs[m, 0], pcs[m, 1], label=s, alpha=0.8, s=30)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("PC1")
            ax.set_ylabel("PC2")
            ax.grid(alpha=0.2)
        axes[1].legend(fontsize=7.2, loc="best")
        fig.suptitle("Stage 2 Curated 6-Scanner Catalog (`sites_catalog.yaml`): IQM PCA Before & After CovBat", fontsize=11)
        fig.tight_layout()
        p3 = fig_dir / "fig3_t1w_multisite_pca.png"
        fig.savefig(str(p3), bbox_inches="tight")
        plt.close(fig)
        paths["fig3"] = p3

    return paths


def _write_reports(
    summary: dict[str, Any],
    empirical: dict[str, Any],
    fig_paths: dict[str, Path],
    out_dir: Path,
) -> None:
    lines: list[str] = [
        "# Stage 2 (Phase 2.3): Non-Circular Multi-Site & Harmonization Benchmark Report",
        "",
        f"- **Generated:** `{summary['generated_at']}`",
        f"- **Scanner Catalog:** `{summary['sites_catalog']}` ({len(summary['site_ids'])} profiles: `{', '.join(summary['site_ids'])}`)",
        "- **External Real Validation Cohorts:** `ON-Harmony (ds004712)`, `SRPBS Traveling Subject (+ official MRIQC)`, `SPINS (ds003011)`",
        "",
        "## 1. Non-Circular Realism Summary: Real Traveling Subjects vs. `ghibli` Simulated Multi-Site",
        "",
        "| Cohort / Modality | Scans | Sites | Mean ANOVA F (Raw→ComBat→CovBat) | Raw Site η² | Cov Frobenius (Raw→ComBat→CovBat) | Site LR AUC (Raw→CovBat) | Site RF AUC (Raw→ComBat→CovBat) | Defect Burden R² (Raw→CovBat) |",
        "| :--- | ---: | ---: | :--- | ---: | :--- | :--- | :--- | :--- |",
    ]

    def _fmt_row(label: str, ha: dict[str, Any]) -> str:
        r, cb, cv = ha["raw"], ha["combat"], ha["covbat"]
        r2_str = (
            f"{r['defect_burden_r2']:.3f} → {cv['defect_burden_r2']:.3f}"
            if "defect_burden_r2" in r
            else "n/a (clean real)"
        )
        return (
            f"| **{label}** | {ha['n_scans']} | {len(ha['sites'])} "
            f"| {r['mean_anova_f']:.1f} → {cb['mean_anova_f']:.2f} → {cv['mean_anova_f']:.2f} "
            f"| {r['mean_site_eta2']:.3f} "
            f"| {r['covariance_frobenius_dist']:.2f} → {cb['covariance_frobenius_dist']:.2f} → {cv['covariance_frobenius_dist']:.2f} "
            f"| {r['site_linear_auc']:.3f} → {cv['site_linear_auc']:.3f} "
            f"| {r['site_rf_auc']:.3f} → {cb['site_rf_auc']:.3f} → {cv['site_rf_auc']:.3f} "
            f"| {r2_str} |"
        )

    for ds_key, ds_lbl in [("on_harmony", "ON-Harmony Real"), ("srpbs", "SRPBS Real"), ("spins", "SPINS Real")]:
        for mod in ("T1w", "bold", "dwi"):
            ha = empirical.get("datasets", {}).get(ds_key, {}).get(mod, {}).get("harmonization_audit")
            if ha:
                lines.append(_fmt_row(f"{ds_lbl} {mod}", ha))
            m_ha = (
                empirical.get("datasets", {})
                .get(ds_key, {})
                .get(mod, {})
                .get("mriqc_cross_check", {})
                .get("mriqc_harmonization_audit")
                if empirical.get("datasets", {}).get(ds_key, {}).get(mod, {}).get("mriqc_cross_check")
                else None
            )
            if m_ha:
                lines.append(_fmt_row(f"{ds_lbl} {mod} (MRIQC)", m_ha))

    for mod in ("T1w", "bold", "dwi"):
        mb = summary["modalities"].get(mod, {})
        if mb.get("clean_harmonization"):
            lines.append(_fmt_row(f"ghibli Sim Clean {mod}", mb["clean_harmonization"]))
        if mb.get("factorial_harmonization"):
            lines.append(_fmt_row(f"ghibli Sim {mod} + Artifacts", mb["factorial_harmonization"]))

    lines.extend(["", "## 2. Site-vs-Session Variance Split Verification (Manifest Provenance)", ""])
    for mod, mb in summary["modalities"].items():
        sp = mb.get("site_vs_session_split", {})
        if sp:
            lines.append(
                f"- **`{mod}`:** median `site_inu_span`={sp['median_site_inu_span']:.3f}, "
                f"`session_inu_span` (when `bias_field` active)={sp['median_session_inu_span_active']:.3f}, "
                f"`site_perturbed` share={sp['bias_site_perturbed_pct']:.1f}%, "
                f"`rician_noise` inherited site coil={sp['noise_inherited_site_coil_pct']:.1f}%."
            )

    lines.extend(["", "## 3. Figures", ""])
    for k, fp in fig_paths.items():
        lines.append(f"![{k}](figures/{fp.name})")
        lines.append("")

    md_text = "\n".join(lines) + "\n"
    (out_dir / "report.md").write_text(md_text, encoding="utf-8")

    # Lightweight self-contained HTML summary
    img_tags = "\n".join(
        f'<h3>{html.escape(k)}</h3><img src="figures/{html.escape(fp.name)}" style="max-width:100%;border:1px solid #ddd;padding:6px;"/>'
        for k, fp in fig_paths.items()
    )
    html_doc = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>ghibli Stage 2 Harmonization Benchmark</title>
<style>body{{font-family:system-ui,sans-serif;max-width:1180px;margin:2rem auto;padding:0 1rem;line-height:1.5;}}
pre{{background:#f6f8fa;padding:1rem;overflow-x:auto;border-radius:6px;}}</style></head>
<body><h1>ghibli Stage 2: Non-Circular Multi-Site & Harmonization Benchmark</h1>
<pre>{html.escape(md_text)}</pre>{img_tags}</body></html>"""
    (out_dir / "report.html").write_text(html_doc, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 non-circular multi-site & harmonization benchmark.")
    parser.add_argument("--on-harmony-dir", type=Path, default=DEFAULT_ON_HARMONY_DIR)
    parser.add_argument("--sites-catalog", type=Path, default=DEFAULT_SITES_CATALOG)
    parser.add_argument("--empirical-json", type=Path, default=DEFAULT_EMPIRICAL_JSON)
    parser.add_argument("--modalities", nargs="+", default=["T1w", "bold", "dwi"], choices=["T1w", "bold", "dwi"])
    parser.add_argument("--n-t1-subjects", type=int, default=12)
    parser.add_argument("--n-4d-subjects", type=int, default=6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--write-reference-json", type=Path, default=DEFAULT_REF_JSON)
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sites = load_sites_catalog(args.sites_catalog)
    empirical = json.loads(args.empirical_json.read_text(encoding="utf-8")) if args.empirical_json.exists() else {}

    summary: dict[str, Any] = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "sites_catalog": str(args.sites_catalog.name),
        "site_ids": [s.site_id for s in sites],
        "modalities": {},
    }
    clean_dfs: dict[str, pd.DataFrame] = {}
    covbat_dfs: dict[str, pd.DataFrame] = {}

    for mod in args.modalities:
        n_sub = args.n_t1_subjects if mod == "T1w" else args.n_4d_subjects
        ref_scans = _select_clean_reference_scans(args.on_harmony_dir, modality=mod, n_subjects=n_sub)
        if len(ref_scans) < 3:
            print(f"[skip] {mod}: only {len(ref_scans)} reference OXF1PRI001 scans available", flush=True)
            continue

        mod_dir = args.out_dir / f"sim_{mod}"
        manifest_path = mod_dir / "manifest.tsv"
        if manifest_path.exists():
            print(f"[{mod}] Reusing cached simulation manifest: {manifest_path}", flush=True)
            df = pd.read_csv(manifest_path, sep="\t")
        else:
            print(
                f"[{mod}] Simulating {len(ref_scans)} real OXF1PRI subjects x {len(sites)} curated sites "
                f"(clean + 2 factorial artifact runs)...",
                flush=True,
            )
            t0 = time.perf_counter()
            cfg = SimulationConfig(
                global_seed=2026 + (0 if mod == "T1w" else (10 if mod == "bold" else 20)),
                modalities=[mod],  # type: ignore[list-item]
                sampling=SamplingPlanConfig(
                    mode="multisite_factorial",
                    include_clean_baseline=True,
                    shuffle_run_order=True,
                    samples_per_scan_per_site=2 if mod == "T1w" else 1,
                    min_artifacts=1,
                    max_artifacts=2,
                    severity_range=(0.25, 0.80),
                    artifacts=ARTIFACTS_BY_MODALITY[mod],
                ),
                sites=sites,
                output=OutputConfig(
                    save_nifti=False,
                    write_bids_metadata=False,
                    extract_iqms=True,
                    render_views=False,
                    write_packets=False,
                    include_proxy_qc_labels=False,
                ),
            )
            res = run_simulation_plan(
                bids_dir=args.on_harmony_dir,
                config=cfg,
                out_dir=mod_dir,
                workers=args.workers,
                device="cpu",
                scans_override=ref_scans,
            )
            df = pd.read_csv(res.manifest_path, sep="\t")
            print(f"  [{mod}] Generated {len(df)} scans in {time.perf_counter() - t0:.1f}s", flush=True)

        iqm_cols = [c for c in KEY_IQMS[mod] if c in df.columns]
        clean_df = df[df["num_artifacts"] == 0].reset_index(drop=True)
        clean_dfs[mod] = clean_df

        clean_site_effects = _compute_site_eta2_and_spread(clean_df, iqm_cols=iqm_cols)
        clean_audit = run_harmonization_audit(
            clean_df[["scan_id", "subject", "modality", "site_id", *iqm_cols]],
            out_dir=args.out_dir / f"audit_clean_{mod}",
            modality=mod,
            site_col="site_id",
            protect_covars=[],
        )
        covbat_dfs[mod] = clean_audit.covbat_df

        fact_audit = run_harmonization_audit(
            df[["scan_id", "subject", "modality", "site_id", "defect_burden", *iqm_cols]],
            out_dir=args.out_dir / f"audit_factorial_{mod}",
            modality=mod,
            site_col="site_id",
            protect_covars=["defect_burden"],
        )

        # Site-vs-session provenance audit from manifest columns
        bias_active = df[df.get("sev_bias_field", 0.0) > 0] if "sev_bias_field" in df.columns else pd.DataFrame()
        noise_active = df[df.get("sev_rician_noise", 0.0) > 0] if "sev_rician_noise" in df.columns else pd.DataFrame()
        inherited_cnt = 0
        for row_json in noise_active["artifacts_json"].tolist() if not noise_active.empty else []:
            try:
                recs = json.loads(str(row_json))
                for r in recs:
                    if r.get("name") == "rician_noise" and r.get("params", {}).get("inherited_site_coil"):
                        inherited_cnt += 1
            except Exception:
                pass

        split_stats = {
            "median_site_inu_span": round(float(df["site_inu_span"].median()), 4) if "site_inu_span" in df.columns else 0.0,
            "median_session_inu_span_active": round(float(bias_active["session_inu_span"].median()), 4)
            if (not bias_active.empty and "session_inu_span" in bias_active.columns)
            else 0.0,
            "bias_site_perturbed_pct": round(
                100.0 * float((bias_active["bias_composition_mode"] == "site_perturbed").mean()), 1
            )
            if (not bias_active.empty and "bias_composition_mode" in bias_active.columns)
            else 0.0,
            "noise_inherited_site_coil_pct": round(100.0 * inherited_cnt / max(len(noise_active), 1), 1)
            if not noise_active.empty
            else 0.0,
        }

        upgrade_sim = _compute_simulated_upgrade(
            clean_df,
            iqm_cols=iqm_cols,
            pre_site="Siemens_3T_Trio_32ch",
            post_site="Siemens_3T_64ch_HighAccel",
        )

        # Correlation between simulated clean site eta^2 and real ON-Harmony site eta^2 across IQMs
        onh_vd = empirical.get("datasets", {}).get("on_harmony", {}).get(mod, {}).get("variance_decomposition", {})
        shared_m = [m for m in iqm_cols if m in clean_site_effects and m in onh_vd]
        if len(shared_m) >= 4:
            sim_e = np.array([clean_site_effects[m]["subject_centered_site_eta2"] for m in shared_m])
            real_e = np.array([float(onh_vd[m]["subject_centered_site_eta2"]) for m in shared_m])
            eta2_corr = round(float(stats.spearmanr(sim_e, real_e)[0]), 4)
        else:
            eta2_corr = float("nan")

        summary["modalities"][mod] = {
            "n_subjects": len(ref_scans),
            "n_scans_total": int(len(df)),
            "n_scans_clean": int(len(clean_df)),
            "clean_site_effects": clean_site_effects,
            "eta2_profile_spearman_vs_on_harmony": eta2_corr if np.isfinite(eta2_corr) else None,
            "clean_harmonization": clean_audit.report,
            "factorial_harmonization": fact_audit.report,
            "simulated_trio_to_prisma_upgrade": upgrade_sim,
            "site_vs_session_split": split_stats,
        }

    fig_paths = _plot_figures(summary, empirical, clean_dfs, covbat_dfs, args.out_dir / "figures")
    _write_reports(summary, empirical, fig_paths, args.out_dir)

    out_json = args.out_dir / "harmonization_benchmark_summary.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.write_reference_json is not None:
        args.write_reference_json.parent.mkdir(parents=True, exist_ok=True)
        args.write_reference_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Wrote Stage 2 harmonization benchmark -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
