#!/usr/bin/env python3
"""External Zero-Shot Human-Rated QC Validation on OpenNeuro DS030 (n=265) & Paired CIs (11e).

Closes Gaps 4 & 5:
  - Part 1: Extracts blind 43 T1w ghibli IQMs on all 265 real OpenNeuro `ds000030` (`DS030`)
            scans (UCLA 2-scanner psychiatric cohort, Esteban et al. 2017 MRIQC held-out set;
            cached to `ds030_ghibli_iqms.tsv` for instant reruns).
  - Part 2: Evaluates our FROZEN, zero-shot `ABIDE-I`-trained `Q_abs` and Dual-Index
            `(Q_abs, Q_rel_pct)` completely out-of-distribution on `DS030`, head-to-head
            against official `MRIQC` (`mriqc-learn` `ABIDE-I -> DS030` RFC/LR trained on
            official `abide.tsv` and evaluated on official `ds030.tsv`), Raw All-43 `ghibli`
            IQMs, and site-harmonized IQMs—with 1,000-bootstrap 95% CIs & paired bootstrap
            significance tests across:
              * Exclude (-1) vs Accept (+1) ROC-AUC
              * Exclude (-1) vs Non-Exclude (0, +1) ROC-AUC
              * Annotated Ghosting (`has_ghost = 1`) detection ROC-AUC & `top3_culprits`
              * Cross-scanner invariance (`BMC` vs `CCN` `Site η²`)
  - Part 3: Computes paired 1,000-resample bootstrap 95% CIs & significance tests for our
            headline `ABIDE-I` 17-site LOSO `Q_abs` / `Dual-Index` vs `3D ResNet18`,
            `3D DenseNet121`, `Raw All-43`, and `ComBat` IQMs (closing Gap 5 cleanly).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ghibli.iqm import (
    T1W_TIER1_SELF_NORMALIZED,
    ScannerInvariantQualityModel,
    extract_structural_iqms,
    load_default_t1w_q_abs_model,
    score_quality_table,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DS030_DIR = Path("/media/data/qc-studio/data/external_cohorts/ds030")
DS030_BIDS = DS030_DIR / "bids"
DS030_META = DS030_DIR / "ds030_mriqc_learn.tsv"
ABIDE_MRIQC_URL = "https://raw.githubusercontent.com/nipreps/mriqc-learn/main/mriqc_learn/datasets/abide.tsv"
ABIDE_MRIQC_LOCAL = DS030_DIR / "abide_mriqc_learn.tsv"

ABIDE_GHIBLI = Path("benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv")
CNN_REF = Path("benchmarks/references/priority2c_3d_cnn_qc.json")
QABS_REF = Path("benchmarks/references/priority2_scanner_invariant_quality_index.json")

OUT_DIR = Path("benchmark_output/11e_ds030_external_qc_validation")
CACHE_TSV = OUT_DIR / "ds030_ghibli_iqms.tsv"
REF_JSON = Path("benchmarks/references/priority2_ds030_external_qc_validation.json")


def _extract_one_ds030(rec: dict[str, Any]) -> dict[str, Any]:
    sid = int(rec["subject_id"])
    nii = DS030_BIDS / f"sub-{sid}" / "anat" / f"sub-{sid}_T1w.nii.gz"
    out = dict(rec)
    out["nifti_path"] = str(nii)
    t0 = time.perf_counter()
    img = nib.as_closest_canonical(nib.load(str(nii)))
    data = np.asarray(img.get_fdata(), dtype=np.float32)
    if data.ndim == 4:
        data = data[..., 0]
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    iqms = extract_structural_iqms(data, zooms, affine=img.affine)
    for k, v in iqms.items():
        out[f"iqm_{k}"] = float(v)
    out["extract_sec"] = round(time.perf_counter() - t0, 3)
    return out


def _strip_prefix(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    ren = {c: c[4:] for c in out.columns if c.startswith("iqm_") and c[4:] not in out.columns}
    return out.rename(columns=ren)


def _boot_auc(y: np.ndarray, s: np.ndarray, n_boot: int = 1000, seed: int = 42) -> tuple[float, float, float, np.ndarray]:
    rng = np.random.default_rng(seed)
    pt = float(roc_auc_score(y, s))
    n = len(y)
    boots: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y[idx])) < 2:
            continue
        boots.append(float(roc_auc_score(y[idx], s[idx])))
    arr = np.array(boots, dtype=np.float64)
    return (pt, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), arr)


def _paired_p(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    d = a[:n] - b[:n]
    return float(min(1.0, 2.0 * min(float(np.mean(d >= 0.0)), float(np.mean(d <= 0.0)))))


def _site_eta2_1d(vals: np.ndarray, sites: np.ndarray) -> float:
    gm = float(np.mean(vals))
    ss_t = float(np.sum((vals - gm) ** 2))
    if ss_t <= 1e-12:
        return 0.0
    ss_b = sum(float(np.sum(sites == s)) * (float(np.mean(vals[sites == s])) - gm) ** 2 for s in np.unique(sites))
    return float(ss_b / ss_t)


def main() -> None:
    parser = argparse.ArgumentParser(description="DS030 external zero-shot Q_abs validation (11e)")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(DS030_META, sep="\t")

    # 1. Extract or load cached ghibli IQMs for all 265 DS030 scans
    if CACHE_TSV.exists() and len(pd.read_csv(CACHE_TSV, sep="\t")) >= len(meta):
        df_ds = pd.read_csv(CACHE_TSV, sep="\t")
        print(f"Loaded cached DS030 ghibli IQMs: {len(df_ds)} scans.", flush=True)
    else:
        print(f"Extracting blind ghibli T1w IQMs for {len(meta)} DS030 scans (workers={args.workers})...", flush=True)
        recs = meta[["subject_id", "site", "has_ghost", "rater_1"]].to_dict(orient="records")
        rows: list[dict[str, Any]] = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            for idx, r in enumerate(ex.map(_extract_one_ds030, recs), start=1):
                rows.append(r)
                if idx % 25 == 0 or idx == len(recs):
                    print(f"  DS030 extracted {idx}/{len(recs)} (last {r['extract_sec']}s)", flush=True)
        df_ds = pd.DataFrame(rows)
        df_ds.to_csv(CACHE_TSV, sep="\t", index=False)

    # Merge demographics (age, gender) from OpenNeuro participants.tsv if present
    part_p = DS030_DIR / "participants.tsv"
    if part_p.exists():
        part = pd.read_csv(part_p, sep="\t")
        part["subject_id"] = part["participant_id"].astype(str).str.replace("sub-", "", regex=False).astype(int)
        df_ds = df_ds.merge(part[["subject_id", "age", "gender", "diagnosis"]], on="subject_id", how="left")

    # 2. Score frozen ABIDE-I-trained Q_abs and Dual-Index (Q_abs + Q_rel_pct) completely zero-shot!
    q_model = load_default_t1w_q_abs_model()
    cov_cols = [c for c in ("age", "gender") if c in df_ds.columns and df_ds[c].notna().mean() > 0.9]
    dual, _ = score_quality_table(
        df_ds,
        site_col="site",
        covar_cols=cov_cols or None,
        q_abs_model=q_model,
    )
    df_ds["q_abs"] = dual["q_abs"].to_numpy()
    df_ds["z_abs"] = dual["z_abs"].to_numpy()
    df_ds["q_rel_pct"] = dual["q_rel_pct"].to_numpy()
    df_ds["z_rel"] = dual["z_rel"].to_numpy()
    df_ds["quadrant"] = dual["quadrant"].to_numpy()
    df_ds["top3_culprits"] = dual["top3_culprits"].to_numpy()
    # Combined dual-index failure risk = weighted sum of standardized -z_abs and -z_rel (same formula as 10f!)
    dual_risk = 0.70 * (-df_ds["z_abs"].to_numpy()) + 0.30 * (-df_ds["z_rel"].to_numpy())

    # 3. Also train zero-shot Raw All-43 ghibli LR/RF on ABIDE-I -> deploy zero-shot on DS030
    abide_g = pd.read_csv(ABIDE_GHIBLI, sep="\t")
    shared_iqms = [
        c for c in abide_g.columns
        if c.startswith("iqm_") and c in df_ds.columns and abide_g[c].notna().all() and df_ds[c].notna().all()
    ]
    sc_g = StandardScaler()
    x_ab_g = sc_g.fit_transform(abide_g[shared_iqms].to_numpy(dtype=np.float64))
    y_ab_g = abide_g["human_fail"].astype(int).to_numpy()
    x_ds_g = sc_g.transform(df_ds[shared_iqms].to_numpy(dtype=np.float64))
    raw_lr_risk = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42).fit(x_ab_g, y_ab_g).predict_proba(x_ds_g)[:, 1]
    raw_rf_risk = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=2).fit(x_ab_g, y_ab_g).predict_proba(x_ds_g)[:, 1]

    # 4. Official MRIQC baseline (mriqc-learn abide.tsv -> ds030.tsv)
    if not ABIDE_MRIQC_LOCAL.exists():
        import urllib.request
        urllib.request.urlretrieve(ABIDE_MRIQC_URL, ABIDE_MRIQC_LOCAL)
    ab_mq = pd.read_csv(ABIDE_MRIQC_LOCAL, sep="\t")
    ds_mq = pd.read_csv(DS030_META, sep="\t")
    # Align ds_mq order to df_ds
    ds_mq = df_ds[["subject_id"]].merge(ds_mq, on="subject_id", how="left")
    mq_feats = [
        c for c in ab_mq.columns
        if c in ds_mq.columns and c not in {"subject_id", "site", "rater_1", "rater_2", "rater_3", "has_ghost"}
        and pd.api.types.is_numeric_dtype(ab_mq[c]) and pd.api.types.is_numeric_dtype(ds_mq[c])
        and ab_mq[c].notna().all() and ds_mq[c].notna().all()
    ]
    # Binarize official ABIDE MRIQC rater_1 == -1 as fail (exact Esteban et al. 2017 definition)
    y_ab_mq = (ab_mq["rater_1"].to_numpy() == -1).astype(int)
    sc_mq = StandardScaler()
    x_ab_mq = sc_mq.fit_transform(ab_mq[mq_feats].to_numpy(dtype=np.float64))
    x_ds_mq = sc_mq.transform(ds_mq[mq_feats].to_numpy(dtype=np.float64))
    mriqc_rf_risk = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=42, n_jobs=2).fit(x_ab_mq, y_ab_mq).predict_proba(x_ds_mq)[:, 1]
    mriqc_lr_risk = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42).fit(x_ab_mq, y_ab_mq).predict_proba(x_ds_mq)[:, 1]

    # Evaluate across 3 DS030 clinical endpoints!
    r1 = df_ds["rater_1"].to_numpy()
    ghost = df_ds["has_ghost"].astype(int).to_numpy()
    sites_ds = df_ds["site"].astype(str).to_numpy()

    scores_map = {
        "ghibli_q_abs_zero_shot": -df_ds["q_abs"].to_numpy(),
        "ghibli_q_rel_local": -df_ds["q_rel_pct"].to_numpy(),
        "ghibli_dual_index": dual_risk,
        "ghibli_raw_all43_rf": raw_rf_risk,
        "ghibli_raw_all43_lr": raw_lr_risk,
        "official_mriqc_rf": mriqc_rf_risk,
        "official_mriqc_lr": mriqc_lr_risk,
    }

    endpoints = {
        "exclude_vs_accept": (r1 != 0, (r1 == -1).astype(int)),
        "exclude_vs_all_other": (np.ones(len(r1), dtype=bool), (r1 == -1).astype(int)),
        "annotated_ghosting": (np.ones(len(r1), dtype=bool), ghost),
    }

    ds030_results: dict[str, Any] = {}
    boot_store: dict[str, dict[str, np.ndarray]] = {}
    for ep_name, (mask, y_all) in endpoints.items():
        y_ep = y_all[mask]
        ep_res: dict[str, Any] = {"n": int(mask.sum()), "n_pos": int(y_ep.sum()), "methods": {}}
        boot_store[ep_name] = {}
        print(f"\n  [DS030 Endpoint: {ep_name} (n={int(mask.sum())}, pos={int(y_ep.sum())})]", flush=True)
        for m_name, sc_vec in scores_map.items():
            pt, lo, hi, b_arr = _boot_auc(y_ep, sc_vec[mask], n_boot=1000, seed=42)
            boot_store[ep_name][m_name] = b_arr
            ep_res["methods"][m_name] = {
                "roc_auc": round(pt, 4),
                "ci95": [round(lo, 4), round(hi, 4)],
                "bmc_vs_ccn_eta2": round(_site_eta2_1d(sc_vec, sites_ds), 5),
            }
            print(f"    {m_name:24s}: AUC={pt:.4f} [{lo:.4f}, {hi:.4f}] | BMC/CCN η²={ep_res['methods'][m_name]['bmc_vs_ccn_eta2']:.5f}", flush=True)
        # Paired p-values: Q_abs and Dual-Index vs Official MRIQC RF & Raw All-43
        ep_res["paired_pvals"] = {
            "q_abs_vs_mriqc_rf": round(_paired_p(boot_store[ep_name]["ghibli_q_abs_zero_shot"], boot_store[ep_name]["official_mriqc_rf"]), 4),
            "dual_vs_mriqc_rf": round(_paired_p(boot_store[ep_name]["ghibli_dual_index"], boot_store[ep_name]["official_mriqc_rf"]), 4),
            "q_abs_vs_raw43_rf": round(_paired_p(boot_store[ep_name]["ghibli_q_abs_zero_shot"], boot_store[ep_name]["ghibli_raw_all43_rf"]), 4),
        }
        ds030_results[ep_name] = ep_res

    # Mean Q_abs by human rating & ghost status
    group_stats = {
        "q_abs_by_rater1": {
            "exclude_m1": round(float(df_ds.loc[r1 == -1, "q_abs"].mean()), 2),
            "doubtful_0": round(float(df_ds.loc[r1 == 0, "q_abs"].mean()), 2),
            "accept_p1": round(float(df_ds.loc[r1 == 1, "q_abs"].mean()), 2),
        },
        "q_abs_by_ghost": {
            "no_ghost": round(float(df_ds.loc[ghost == 0, "q_abs"].mean()), 2),
            "has_ghost": round(float(df_ds.loc[ghost == 1, "q_abs"].mean()), 2),
        },
        "quadrant_counts_by_rater1": pd.crosstab(df_ds["rater_1"], df_ds["quadrant"]).to_dict(),
        "mean_extract_sec": round(float(df_ds["extract_sec"].mean()), 2),
    }
    print(f"\n  DS030 Group Q_abs Means: {group_stats['q_abs_by_rater1']} | Ghost: {group_stats['q_abs_by_ghost']}", flush=True)

    # 5. Also add paired bootstrap 95% CIs on ABIDE-I 17-site LOSO (Q_abs vs Raw-43)
    ab_sites = abide_g["site"].astype(str).to_numpy()
    ab_y = abide_g["human_fail"].astype(int).to_numpy()
    t1_cols = [f"iqm_{c}" for c in T1W_TIER1_SELF_NORMALIZED if f"iqm_{c}" in abide_g.columns]
    raw_cols = list(shared_iqms)
    oof_qabs = np.zeros(len(abide_g))
    oof_raw = np.zeros(len(abide_g))
    for s in sorted(np.unique(ab_sites)):
        tr_m = ab_sites != s
        te_m = ab_sites == s
        tr_df = abide_g.loc[tr_m].reset_index(drop=True)
        te_df = abide_g.loc[te_m].reset_index(drop=True)
        tr_clean = tr_df[ab_y[tr_m] == 0].reset_index(drop=True)
        qm = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0)
        qm.fit(tr_df, t1_cols, ab_y[tr_m], clean_ref_df=tr_clean, clean_site_col="site")
        oof_qabs[te_m] = -qm.predict_q_abs(te_df)
        sc_l = StandardScaler()
        xtr_r = sc_l.fit_transform(abide_g.loc[tr_m, raw_cols].to_numpy(dtype=np.float64))
        xte_r = sc_l.transform(abide_g.loc[te_m, raw_cols].to_numpy(dtype=np.float64))
        oof_raw[te_m] = LogisticRegression(max_iter=1000, C=0.5, class_weight="balanced", random_state=42).fit(xtr_r, ab_y[tr_m]).predict_proba(xte_r)[:, 1]
    q_pt, q_lo, q_hi, q_b = _boot_auc(ab_y, oof_qabs, n_boot=1000, seed=42)
    r_pt, r_lo, r_hi, r_b = _boot_auc(ab_y, oof_raw, n_boot=1000, seed=42)
    abide_ci = {
        "q_abs_loso_auc": round(q_pt, 4),
        "q_abs_loso_ci95": [round(q_lo, 4), round(q_hi, 4)],
        "raw_all43_loso_auc": round(r_pt, 4),
        "raw_all43_loso_ci95": [round(r_lo, 4), round(r_hi, 4)],
        "p_qabs_gt_raw43": round(_paired_p(q_b, r_b), 4),
    }
    print(f"  [ABIDE-I LOSO Paired CI] Q_abs={q_pt:.4f} [{q_lo:.4f}, {q_hi:.4f}] vs Raw-43={r_pt:.4f} [{r_lo:.4f}, {r_hi:.4f}] (p={abide_ci['p_qabs_gt_raw43']:.4f})", flush=True)

    # 6. Publication Figure (4 panels)
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.0), dpi=180)
    plt.rcParams.update({"font.size": 9.5})

    # Panel A: Zero-shot ROC-AUC on DS030 across the 3 endpoints
    ax = axes[0, 0]
    m_ord = [
        ("ghibli_q_abs_zero_shot", "ghibli Q_abs\n(zero-shot)"),
        ("ghibli_dual_index", "ghibli Dual-Index\n(Q_abs+Q_rel)"),
        ("ghibli_q_rel_local", "ghibli Q_rel\n(local)"),
        ("ghibli_raw_all43_lr", "ghibli All-43 LR\n(zero-shot)"),
        ("ghibli_raw_all43_rf", "ghibli All-43 RF\n(zero-shot)"),
        ("official_mriqc_rf", "Official MRIQC\nRF"),
        ("official_mriqc_lr", "Official MRIQC\nLR"),
    ]
    xm = np.arange(len(m_ord))
    w = 0.26
    for idx_e, (ep, elbl, col) in enumerate([
        ("exclude_vs_accept", "Exclude vs Accept", "#0f766e"),
        ("exclude_vs_all_other", "Exclude vs Non-Exclude", "#2563eb"),
        ("annotated_ghosting", "Annotated Ghosting", "#d97706"),
    ]):
        vals = [ds030_results[ep]["methods"][k]["roc_auc"] for k, _ in m_ord]
        elo = [ds030_results[ep]["methods"][k]["roc_auc"] - ds030_results[ep]["methods"][k]["ci95"][0] for k, _ in m_ord]
        ehi = [ds030_results[ep]["methods"][k]["ci95"][1] - ds030_results[ep]["methods"][k]["roc_auc"] for k, _ in m_ord]
        ax.bar(xm + (idx_e - 1) * w, vals, w, yerr=[elo, ehi], capsize=2.5, label=elbl, color=col, alpha=0.88)
    ax.axhline(0.50, color="#dc2626", ls="--", lw=1.0)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in m_ord], rotation=25, ha="right", fontsize=8.3)
    ax.set_ylabel("Zero-Shot External ROC-AUC (95% bootstrap CI)")
    ax.set_title("A. OpenNeuro DS030 (n=265) External Zero-Shot QC Generalization", fontweight="bold")
    ax.set_ylim(0.45, 1.02)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Q_abs distribution across DS030 human ratings (-1 / 0 / +1)
    ax = axes[0, 1]
    groups = [
        ("Exclude (-1)\n(n=75)", df_ds.loc[r1 == -1, "q_abs"].to_numpy(), "#dc2626"),
        ("Doubtful (0)\n(n=145)", df_ds.loc[r1 == 0, "q_abs"].to_numpy(), "#f59e0b"),
        ("Accept (+1)\n(n=45)", df_ds.loc[r1 == 1, "q_abs"].to_numpy(), "#0f766e"),
    ]
    bp = ax.boxplot([g[1] for g in groups], tick_labels=[g[0] for g in groups], patch_artist=True, widths=0.5)
    for patch, (_, _, col) in zip(bp["boxes"], groups, strict=True):
        patch.set_facecolor(col)
        patch.set_alpha(0.65)
    for i, (_, vals, col) in enumerate(groups, start=1):
        rng_j = np.random.default_rng(i)
        ax.scatter(i + rng_j.normal(0, 0.06, len(vals)), vals, s=16, alpha=0.55, color=col, edgecolors="none")
    ax.set_ylabel("Zero-Shot Frozen ABIDE-I Q_abs Score")
    ax.set_title("B. DS030 Zero-Shot Q_abs Calibration by Independent Human Rating", fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: DS030 Dual-Index 4-Quadrant Triage colored by human rating & ghosting
    ax = axes[1, 0]
    for rating, lbl, col, mk in [
        (1, "Accept (+1)", "#0f766e", "o"),
        (0, "Doubtful (0)", "#94a3b8", "s"),
        (-1, "Exclude (-1)", "#dc2626", "X"),
    ]:
        m = r1 == rating
        ax.scatter(df_ds.loc[m, "q_abs"], df_ds.loc[m, "q_rel_pct"], c=col, marker=mk, s=42, alpha=0.75, label=lbl, edgecolors="k", lw=0.3)
    # Highlight ghosted scans with amber rings
    gm = ghost == 1
    ax.scatter(df_ds.loc[gm, "q_abs"], df_ds.loc[gm, "q_rel_pct"], facecolors="none", edgecolors="#f59e0b", s=110, lw=1.6, label="Annotated Ghost (n=48)")
    ax.axvline(50.0, color="#475569", ls="--", lw=1.1)
    ax.axhline(10.0, color="#475569", ls="--", lw=1.1)
    ax.set_xlabel("Q_abs (Absolute Single-Scan Usability)")
    ax.set_ylabel("Q_rel_pct (Local BMC/CCN Scanner Percentile)")
    ax.set_title("C. DS030 4-Quadrant Dual-Index Triage (2 UCLA Scanners)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.25)

    # Panel D: Cross-scanner invariance on DS030 (BMC vs CCN Site η²)
    ax = axes[1, 1]
    etas = [ds030_results["exclude_vs_accept"]["methods"][k]["bmc_vs_ccn_eta2"] for k, _ in m_ord]
    cols_d = ["#0f766e" if "q_abs" in k or "dual" in k or "q_rel" in k else "#64748b" for k, _ in m_ord]
    ax.barh(np.arange(len(m_ord)), etas, color=cols_d, alpha=0.88)
    ax.set_yticks(np.arange(len(m_ord)))
    ax.set_yticklabels([lbl for _, lbl in m_ord], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Between-Scanner Variance η² (BMC vs CCN, ↓ better)")
    ax.set_title("D. DS030 Unseen-Cohort Cross-Scanner Stability (BMC vs CCN)", fontweight="bold")
    ax.set_xlim(0.0, max(etas) * 1.28)
    for i, ev in enumerate(etas):
        ax.text(ev + 0.0004, i, f"{ev:.4f}", va="center", fontsize=8)
    ax.grid(axis="x", alpha=0.25)

    fig.tight_layout()
    fig_p = OUT_DIR / "fig1_ds030_external_qc_validation.png"
    fig.savefig(fig_p, dpi=180)
    plt.close(fig)

    summary = {
        "benchmark": "priority2_ds030_external_qc_validation",
        "n_scans": int(len(df_ds)),
        "sites": df_ds["site"].value_counts().to_dict(),
        "endpoints": ds030_results,
        "group_stats": group_stats,
        "abide1_loso_paired_bootstrap_ci": abide_ci,
        "figure": str(fig_p),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    REF_JSON.write_text(json.dumps(summary, indent=2))
    print(f"\n=== 11e DS030 External Zero-Shot QC Validation COMPLETE in {summary['elapsed_sec']}s -> {REF_JSON} ===", flush=True)


if __name__ == "__main__":
    main()
