"""Initial Real-Data Pass: OpenNeuro Parkinson's Disease Mini-Consortium (ds001907, ds004392, ds000245).

Exercises the end-to-end HPC-ready sharded `extract_iqms_for_bids_dir` -> `merge_iqm_shards` ->
`score_quality_table` pipeline across all 3 downloaded OpenNeuro PD/aging cohorts (~367 scans:
121 T1w, 230 BOLD, 16 DWI) and audits:
  1. Real-world BIDS ingestion, `sidecar_site` hardware fingerprinting, and zero-crash robustness
  2. Multimodal Dual-Index (`Q_abs`, `Q_rel_pct`, 4-quadrant triage) across T1w (standard &
     mask-free clinical), BOLD, and DWI on real older-adult / PD scans
  3. PD vs. Control & aging specificity (`ds000245` CTL/NDP/ODP + Age/MMSE; `ds004392` Age)
  4. Real PD motion/tremor IQM signatures vs. MR-ART Score 1/2/3 baseline (for V6.3 tremor preset)

Outputs:
  - `benchmark_output/13d_openneuro_pd_initial_pass/pd_openneuro_merged_iqms.tsv`
  - `benchmark_output/13d_openneuro_pd_initial_pass/pd_openneuro_dual_qc.tsv`
  - `benchmarks/references/validation_v5_openneuro_pd_initial_pass.json`
  - `benchmark_output/13d_openneuro_pd_initial_pass/fig1_openneuro_pd_initial_pass.png`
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
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from ghibli.iqm import (
    extract_iqms_for_bids_dir,
    load_default_t1w_q_abs_model,
    merge_iqm_shards,
    score_quality_table,
)

REPO = Path(__file__).resolve().parent.parent
PD_ROOT = Path("/media/data/qc-studio/data/external_cohorts/pd_openneuro")
OUT_DIR = REPO / "benchmark_output" / "13d_openneuro_pd_initial_pass"
REF_JSON = REPO / "benchmarks" / "references" / "validation_v5_openneuro_pd_initial_pass.json"
DATASETS = ("ds001907", "ds004392", "ds000245")


def _extract_cohort_sharded(ds: str, workers: int, num_shards: int = 2) -> pd.DataFrame:
    ds_dir = PD_ROOT / ds
    shard_dir = OUT_DIR / "shards" / ds
    shard_paths: list[Path] = []
    for idx in range(num_shards):
        sp = shard_dir / f"iqms_shard_{idx:02d}.tsv"
        if not sp.exists() or sp.stat().st_size == 0:
            extract_iqms_for_bids_dir(
                bids_dir=ds_dir,
                out_tsv=sp,
                shard_index=idx,
                num_shards=num_shards,
                workers=workers,
                device="cpu",
            )
        shard_paths.append(sp)
    merged_p = OUT_DIR / f"{ds}_iqms.tsv"
    df = merge_iqm_shards(shard_paths, out_tsv=merged_p, deduplicate=True)
    # Fallback site label = cohort when OpenNeuro JSON omits Manufacturer/Model/Serial
    if "sidecar_site" in df.columns:
        sc = df["sidecar_site"].astype(object).fillna("").astype(str).str.strip()
        sc = sc.replace({"nan": "", "None": ""})
    else:
        sc = pd.Series([""] * len(df), index=df.index)
    df = pd.concat(
        [
            df,
            pd.DataFrame(
                {
                    "cohort": ds,
                    "cohort_site": np.where(sc != "", ds + "_" + sc, ds),
                },
                index=df.index,
            ),
        ],
        axis=1,
    )
    return df


def _attach_metadata(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["age"] = np.nan
    out["sex"] = ""
    out["pd_group"] = "unknown"
    out["mmse"] = np.nan

    # ds004392 metadata (age, sex) — normalize leading zeros so '0202' matches '202'
    p4392 = PD_ROOT / "ds004392" / "participants.tsv"
    if p4392.exists():
        m = pd.read_csv(p4392, sep="\t")
        m["_sub"] = m["participant_id"].astype(str).str.replace(r"^sub-", "", regex=True).str.lstrip("0")
        lut = m.set_index("_sub")
        mask = out["cohort"] == "ds004392"
        subs43 = out.loc[mask, "subject"].astype(str).str.lstrip("0")
        out.loc[mask, "age"] = subs43.map(lut["age"]).to_numpy()
        out.loc[mask, "sex"] = subs43.map(lut["sex"]).astype(str).to_numpy()
        out.loc[mask, "pd_group"] = "PD_spectrum"

    # ds000245 metadata (Age, Gender, MMSE, subject prefix CTL / NDP / ODP)
    p0245 = PD_ROOT / "ds000245" / "participants.tsv"
    if p0245.exists():
        m = pd.read_csv(p0245, sep="\t")
        m["_sub"] = m["participant_id"].astype(str).str.replace(r"^sub-", "", regex=True)
        lut = m.set_index("_sub")
        mask = out["cohort"] == "ds000245"
        subs = out.loc[mask, "subject"].astype(str)
        out.loc[mask, "age"] = subs.map(lut["Age"]).to_numpy()
        out.loc[mask, "sex"] = subs.map(lut["Gender"]).astype(str).to_numpy()
        out.loc[mask, "mmse"] = subs.map(lut["MMSE"]).to_numpy()
        grp = np.where(
            subs.str.startswith("CTL"),
            "Control",
            np.where(subs.str.startswith("ODP"), "PD_ODP", np.where(subs.str.startswith("ODN"), "PD_ODN", "PD_other")),
        )
        out.loc[mask, "pd_group"] = grp

    # ds001907 subject prefix (sub-RC* healthy aging vs sub-PD* if present)
    m1907 = out["cohort"] == "ds001907"
    if m1907.any():
        subs = out.loc[m1907, "subject"].astype(str)
        grp = np.where(subs.str.upper().str.startswith("PD"), "PD", "Aging_or_PD")
        out.loc[m1907, "pd_group"] = grp

    return out


def _make_figure(scored: pd.DataFrame, out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.7), dpi=160)
    palette = {"ds001907": "#257de0", "ds004392": "#f47230", "ds000245": "#00b894"}

    # Panel A: Dual-Index plane across all 3 PD cohorts (T1w + BOLD + DWI)
    ax = axes[0]
    markers = {"T1w": "o", "bold": "^", "dwi": "s"}
    for mod in ["T1w", "bold", "dwi"]:
        sub = scored[(scored["modality"] == mod) & scored["q_abs"].notna() & scored["q_rel_pct"].notna()]
        if len(sub) == 0:
            continue
        ax.scatter(
            sub["q_abs"],
            sub["q_rel_pct"],
            c=[palette.get(c, "#666") for c in sub["cohort"]],
            marker=markers[mod],
            s=38,
            alpha=0.80,
            edgecolors="white",
            lw=0.4,
            label=f"{mod} (n={len(sub)})",
        )
    ax.axvline(50.0, color="#444", ls="--", lw=1.0)
    ax.axhline(10.0, color="#444", ls="--", lw=1.0)
    ax.set_xlim(-2, 102)
    ax.set_ylim(-4, 104)
    ax.set_xlabel("Zero-Shot Q_abs (0–100, auto-dispatched)")
    ax.set_ylabel("Site-Relative Q_rel_pct (LOO log-t)")
    ax.set_title("A. OpenNeuro PD Mini-Consortium Dual-Index\n(3 Cohorts: T1w + BOLD + DWI)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(alpha=0.25)

    # Panel B: ds000245 PD vs Control (T1w & BOLD Q_abs)
    ax = axes[1]
    d245 = scored[scored["cohort"] == "ds000245"]
    groups = ["Control", "PD_ODN", "PD_ODP"]
    x = np.arange(len(groups))
    for offset, mod, col in [(-0.16, "T1w", "#257de0"), (+0.16, "bold", "#f47230")]:
        vals_list = [d245[(d245["pd_group"] == g) & (d245["modality"] == mod)]["q_abs"].dropna().to_numpy() for g in groups]
        meds = [float(np.median(v)) if len(v) else np.nan for v in vals_list]
        ax.bar(x + offset, meds, 0.30, color=col, alpha=0.85, label=f"{mod} median Q_abs")
        for xi, v in zip(x + offset, vals_list, strict=True):
            if len(v):
                ax.scatter(np.full(len(v), xi), v, c="#222", s=16, alpha=0.55, zorder=4)
    ax.axhline(50.0, color="#555", ls="--", lw=1.0)
    ax.set_xticks(x, ["Control\n(n=15)", "PD-ODN\n(n=15)", "PD-ODP\n(n=15)"])
    ax.set_ylim(0, 102)
    ax.set_ylabel("Zero-Shot Q_abs (0–100)")
    ax.set_title("B. ds000245 Older Controls vs. PD Subgroups\n(T1w & BOLD Usability)", fontsize=9.8, fontweight="bold")
    ax.legend(fontsize=8.2, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Per-cohort T1w & BOLD Q_abs box/median spread
    ax = axes[2]
    combos = []
    for ds in DATASETS:
        for mod in ("T1w", "bold", "dwi"):
            v = scored[(scored["cohort"] == ds) & (scored["modality"] == mod)]["q_abs"].dropna().to_numpy()
            if len(v) >= 4:
                combos.append((f"{ds}\n{mod}\n(n={len(v)})", v, palette[ds]))
    bp = ax.boxplot([c[1] for c in combos], patch_artist=True, widths=0.55)
    for patch, (_, _, col) in zip(bp["boxes"], combos, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    ax.axhline(50.0, color="#555", ls="--", lw=1.0)
    ax.set_xticks(range(1, len(combos) + 1), [c[0] for c in combos], fontsize=8.0)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Zero-Shot Q_abs (0–100)")
    ax.set_title("C. Modality-Dispatched Q_abs Across PD Sites", fontsize=9.8, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    parts = []
    for ds in DATASETS:
        t_ds = time.perf_counter()
        df_ds = _extract_cohort_sharded(ds, workers=args.workers, num_shards=2)
        print(f"[{ds}] extracted {len(df_ds)} scans in {time.perf_counter() - t_ds:.1f}s | modalities={df_ds['modality'].value_counts().to_dict()}", flush=True)
        parts.append(df_ds)

    merged = pd.concat(parts, ignore_index=True)
    merged = _attach_metadata(merged)
    merged_tsv = OUT_DIR / "pd_openneuro_merged_iqms.tsv"
    merged.to_csv(merged_tsv, sep="\t", index=False)

    # Score end-to-end with automatic modality dispatch (T1w + BOLD + DWI) & LOO log-t Q_rel_pct
    scored, _ = score_quality_table(
        merged,
        site_col="cohort_site",
        subject_col="subject",
        time_col="session",
        min_site_n=8,
    )
    # Also compute mask-free clinical T1w Q_abs for comparison on older-adult/PD T1w scans
    mod_clin = load_default_t1w_q_abs_model(clinical_lesion_robust=True)
    t1_mask = scored["modality"] == "T1w"
    scored["q_abs_clinical"] = np.nan
    if t1_mask.any():
        scored.loc[t1_mask, "q_abs_clinical"] = np.round(mod_clin.predict_q_abs(scored.loc[t1_mask]), 2)

    scored_tsv = OUT_DIR / "pd_openneuro_dual_qc.tsv"
    scored.to_csv(scored_tsv, sep="\t", index=False)

    # Summarize per cohort x modality
    by_cohort_mod: dict[str, Any] = {}
    for (ds, mod), g in scored.groupby(["cohort", "modality"]):
        qa = g["q_abs"].dropna()
        qr = g["q_rel_pct"].dropna()
        entry: dict[str, Any] = {
            "n_scans": int(len(g)),
            "n_subjects": int(g["subject"].nunique()),
            "sidecar_sites": g["sidecar_site"].fillna("").replace("", "none").value_counts().to_dict(),
            "q_abs_median": round(float(qa.median()), 2) if len(qa) else None,
            "q_abs_iqr": [round(float(qa.quantile(0.25)), 2), round(float(qa.quantile(0.75)), 2)] if len(qa) else None,
            "q_abs_pct_lt_50": round(float((qa < 50.0).mean() * 100.0), 1) if len(qa) else None,
            "q_rel_median": round(float(qr.median()), 2) if len(qr) else None,
            "q_rel_pct_lt_10": round(float((qr < 10.0).mean() * 100.0), 1) if len(qr) else None,
            "quadrants": g["quadrant"].value_counts().to_dict(),
        }
        if mod == "T1w":
            qc = g["q_abs_clinical"].dropna()
            entry["q_abs_clinical_median"] = round(float(qc.median()), 2) if len(qc) else None
            for col in ("iqm_cjv", "iqm_rpve_wm", "iqm_cat_ncr", "iqm_laplacian_var"):
                if col in g.columns:
                    entry[f"med_{col[4:]}"] = round(float(g[col].median()), 4)
        elif mod == "bold":
            for col in ("iqm_fd_mean", "iqm_dvars_std", "iqm_gsr_y", "iqm_aqi"):
                if col in g.columns:
                    entry[f"med_{col[4:]}"] = round(float(g[col].median()), 4)
        elif mod == "dwi":
            for col in ("iqm_mean_fd", "iqm_raw_neighbor_corr", "iqm_gradient_table_ratio", "iqm_raw_num_bad_slices"):
                if col in g.columns:
                    entry[f"med_{col[4:]}"] = round(float(g[col].median()), 4)
        by_cohort_mod[f"{ds}_{mod}"] = entry

    # PD vs Control & Aging specificity audits
    audits: dict[str, Any] = {}
    d245 = scored[scored["cohort"] == "ds000245"]
    for mod in ("T1w", "bold"):
        sub = d245[d245["modality"] == mod]
        ctl = sub[sub["pd_group"] == "Control"]
        pd_all = sub[sub["pd_group"].str.startswith("PD_")]
        if len(ctl) >= 5 and len(pd_all) >= 5:
            u_stat = mannwhitneyu(ctl["q_abs"].dropna(), pd_all["q_abs"].dropna(), alternative="two-sided")
            r_age = spearmanr(sub["q_abs"], sub["age"], nan_policy="omit").statistic
            r_mmse = spearmanr(sub["q_abs"], sub["mmse"], nan_policy="omit").statistic
            audits[f"ds000245_{mod}"] = {
                "control_q_abs_median": round(float(ctl["q_abs"].median()), 2),
                "pd_all_q_abs_median": round(float(pd_all["q_abs"].median()), 2),
                "pd_odn_q_abs_median": round(float(sub[sub["pd_group"] == "PD_ODN"]["q_abs"].median()), 2),
                "pd_odp_q_abs_median": round(float(sub[sub["pd_group"] == "PD_ODP"]["q_abs"].median()), 2),
                "mwu_p_ctl_vs_pd": round(float(u_stat.pvalue), 4),
                "rho_q_abs_vs_age": round(float(r_age), 4) if np.isfinite(r_age) else None,
                "rho_q_abs_vs_mmse": round(float(r_mmse), 4) if np.isfinite(r_mmse) else None,
            }

    d4392 = scored[scored["cohort"] == "ds004392"]
    for mod in ("T1w", "bold"):
        sub = d4392[d4392["modality"] == mod]
        r_age = spearmanr(sub["q_abs"], sub["age"], nan_policy="omit").statistic
        entry_4392: dict[str, Any] = {
            "n": int(len(sub)),
            "age_range": [round(float(sub["age"].min()), 1), round(float(sub["age"].max()), 1)],
            "rho_q_abs_vs_age": round(float(r_age), 4) if np.isfinite(r_age) else None,
        }
        if mod == "T1w":
            r_age_cl = spearmanr(sub["q_abs_clinical"], sub["age"], nan_policy="omit").statistic
            entry_4392["rho_q_abs_clinical_vs_age"] = round(float(r_age_cl), 4) if np.isfinite(r_age_cl) else None
        audits[f"ds004392_{mod}"] = entry_4392

    report = {
        "benchmark": "13d_openneuro_pd_initial_pass",
        "datasets": list(DATASETS),
        "n_total_scans": int(len(scored)),
        "modality_counts": scored["modality"].value_counts().to_dict(),
        "wall_seconds": round(time.perf_counter() - t0, 1),
        "by_cohort_modality": by_cohort_mod,
        "pd_and_aging_audits": audits,
    }
    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(report, indent=2) + "\n")
    fig_path = OUT_DIR / "fig1_openneuro_pd_initial_pass.png"
    _make_figure(scored, fig_path)
    print(json.dumps(report, indent=2))
    print(f"\nSaved: {REF_JSON} & {fig_path}", flush=True)


if __name__ == "__main__":
    main()
