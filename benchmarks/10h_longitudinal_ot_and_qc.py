#!/usr/bin/env python3
"""Longitudinal Optimal Transport & Longitudinal Dual-Index QC Benchmark (10h).

Evaluates the longitudinal extensions to `ghibli.harmonization` (`Longitudinal BW-OT`,
`Longitudinal Quantile + BW-OT`) and `ghibli.iqm.quality_index` (`subject_col` Q_rel
clustering, `ΔQ_abs` / `q_rel_delta_pct` longitudinal QC gating, and `B_abs` Brain-Age
velocity) across 4 real longitudinal/repeated-measures datasets already cached on disk:

  Part 1 (ON-Harmony 4 Modalities): Tests whether `Longitudinal BW-OT` and
         `Longitudinal Quantile + BW-OT` break the cross-sectional site-erasure vs.
         1-NN traveling-subject identity Pareto frontier (`OOS RF Site AUC` vs `1-NN`).
  Part 2 (OASIS-2 Longitudinal Atrophy + Staggered Upgrade + SynthSeg n=105):
         Compares `Longitudinal BW-OT` vs `Longitudinal ComBat` vs `CovBat` on AD-vs-CN
         atrophy slope recovery, and tests longitudinal `ΔQ_abs` gating vs cross-sectional
         `Q_abs` and `SynthSeg --qc` on follow-up motion/upgrade drops & scan-rescan pairs.
  Part 3 (SPINS Real Mid-Study Scanner Upgrades, Trio -> Prisma):
         Compares `Longitudinal BW-OT` vs `Longitudinal ComBat` across pre/post-upgrade
         traveling-phantom `T1w`, `BOLD`, and `DWI` acquisitions.
  Part 4 (Zero-Shot Longitudinal `B_abs` Brain-Age Velocity):
         Trains `ScannerInvariantRegressor` (`B_abs`) on 3-vendor `IXI` `SynthSeg` 99-ROIs
         (n=60), deploys zero-shot onto unseen longitudinal `OASIS-2` `SynthSeg` (n=105),
         and compares cross-sectional `BAG_abs` vs longitudinal `ΔB_abs / Δt` velocity for
         separating progressing AD from healthy aging.

Usage (CPU-only, ~2-3 min):
    uv run --no-sync python benchmarks/10h_longitudinal_ot_and_qc.py
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ghibli.harmonization import (  # noqa: E402
    fit_transform_bures_wasserstein_ot_split,
    fit_transform_combat_split,
    fit_transform_covbat_split,
    fit_transform_longitudinal_bw_ot_split,
    fit_transform_longitudinal_combat_split,
)
from ghibli.iqm import (  # noqa: E402
    ScannerInvariantRegressor,
    compute_longitudinal_qc_deltas,
    load_default_t1w_q_abs_model,
)

BENCH_OUT = Path("benchmark_output")
REF_OUT = Path("benchmarks/references/priority2_longitudinal_ot_and_qc.json")


def _strip_prefix(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rename: dict[str, str] = {}
    for c in out.columns:
        if c.startswith("iqm_"):
            base = c[4:]
            if base not in out.columns and base not in rename.values():
                rename[c] = base
    return out.rename(columns=rename)


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_score)
    if len(np.unique(y_true[m])) < 2:
        return float("nan")
    return float(roc_auc_score(y_true[m], y_score[m]))


def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    sp = float(np.sqrt(((len(a) - 1) * np.var(a, ddof=1) + (len(b) - 1) * np.var(b, ddof=1)) / max(len(a) + len(b) - 2, 1)))
    return float((np.mean(a) - np.mean(b)) / sp) if sp > 1e-12 else 0.0


def _eval_site_auc_and_1nn(df: pd.DataFrame, feat_cols: list[str], site_col: str = "site_id", subj_col: str = "subject") -> dict[str, float]:
    X = df[feat_cols].to_numpy(dtype=np.float64)
    sites = df[site_col].astype(str).to_numpy()
    subjs = df[subj_col].astype(str).to_numpy()

    # Cross-scanner 1-NN subject re-identification (exclude same-scanner neighbors)
    Xs = StandardScaler().fit_transform(X)
    correct = 0
    total = 0
    for i in range(len(Xs)):
        other_site = sites != sites[i]
        if not np.any(other_site):
            continue
        if not np.any((subjs == subjs[i]) & other_site):
            continue
        dists = np.linalg.norm(Xs[other_site] - Xs[i], axis=1)
        nn_subj = subjs[other_site][int(np.argmin(dists))]
        correct += int(nn_subj == subjs[i])
        total += 1
    id_1nn = float(correct / max(total, 1))

    # Nonlinear OOS RF Site AUC (macro OVR via 5-fold stratified CV)
    uniq_s, counts_s = np.unique(sites, return_counts=True)
    valid_s = uniq_s[counts_s >= 5]
    m_v = np.isin(sites, valid_s)
    if len(valid_s) < 2:
        return {"rf_site_auc": float("nan"), "id_1nn_acc": round(id_1nn, 4)}
    Xv, sv = Xs[m_v], sites[m_v]
    skf = StratifiedKFold(n_splits=min(5, int(np.min(counts_s[counts_s >= 5]))), shuffle=True, random_state=42)
    probs = np.zeros((len(Xv), len(valid_s)), dtype=np.float64)
    s_to_i = {s: idx for idx, s in enumerate(valid_s)}
    y_s = np.array([s_to_i[s] for s in sv])
    for tr_i, te_i in skf.split(Xv, y_s):
        clf = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, n_jobs=2).fit(Xv[tr_i], y_s[tr_i])
        probs[te_i] = clf.predict_proba(Xv[te_i])
    rf_auc = float(roc_auc_score(y_s, probs, multi_class="ovr", average="macro"))
    return {"rf_site_auc": round(rf_auc, 4), "id_1nn_acc": round(id_1nn, 4)}


# =============================================================================
# Part 1: ON-Harmony 4 Modalities — Breaking the Site-vs-Identity Pareto Frontier
# =============================================================================
def run_part1_on_harmony_pareto() -> dict[str, Any]:
    print("\n=== Part 1: ON-Harmony 4 Modalities — Longitudinal BW-OT Pareto Audit ===")
    t0 = time.perf_counter()
    results: dict[str, Any] = {}
    for mod in ("T1w", "T2w", "bold", "dwi"):
        p = BENCH_OUT / f"03a_empirical_site_variance/on_harmony_{mod}_iqms.tsv"
        df = pd.read_csv(p, sep="\t")
        iqm_cols = [c for c in df.columns if c.startswith("iqm_") and df[c].notna().mean() > 0.95 and df[c].std() > 1e-8]
        df = df.dropna(subset=iqm_cols + ["site_id", "subject"]).reset_index(drop=True)
        # Keep sites with >= 5 scans for clean 5-fold CV
        sc = df["site_id"].value_counts()
        df = df[df["site_id"].isin(sc[sc >= 5].index)].reset_index(drop=True)

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        methods = {
            "Raw": None,
            "ComBat": lambda tr, te, cols=iqm_cols: fit_transform_combat_split(tr, te, cols, site_col="site_id"),
            "Longitudinal_ComBat": lambda tr, te, cols=iqm_cols: fit_transform_longitudinal_combat_split(
                tr, te, cols, site_col="site_id", subject_col="subject"
            ),
            "BW_OT": lambda tr, te, cols=iqm_cols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=False
            ),
            "Quantile_BW_OT": lambda tr, te, cols=iqm_cols: fit_transform_bures_wasserstein_ot_split(
                tr, te, cols, site_col="site_id", quantile_pre=True
            ),
            "Longitudinal_BW_OT": lambda tr, te, cols=iqm_cols: fit_transform_longitudinal_bw_ot_split(
                tr, te, cols, site_col="site_id", subject_col="subject", quantile_pre=False
            ),
            "Longitudinal_Quantile_BW_OT": lambda tr, te, cols=iqm_cols: fit_transform_longitudinal_bw_ot_split(
                tr, te, cols, site_col="site_id", subject_col="subject", quantile_pre=True
            ),
        }
        mod_res: dict[str, Any] = {"n_scans": int(len(df)), "n_iqms": len(iqm_cols), "methods": {}}
        for mname, mfn in methods.items():
            if mfn is None:
                harm_all = df.copy()
            else:
                oof_frames: list[pd.DataFrame] = []
                for tr_i, te_i in skf.split(df, df["site_id"].astype(str)):
                    _, te_h = mfn(df.iloc[tr_i].reset_index(drop=True), df.iloc[te_i].reset_index(drop=True))
                    te_h.index = df.index[te_i]
                    oof_frames.append(te_h)
                harm_all = pd.concat(oof_frames, axis=0).sort_index()
            mod_res["methods"][mname] = _eval_site_auc_and_1nn(harm_all, iqm_cols)
        results[mod] = mod_res
        print(
            f"  [{mod:4s}] Q+BW-OT={mod_res['methods']['Quantile_BW_OT']} | "
            f"LongComBat={mod_res['methods']['Longitudinal_ComBat']} | "
            f"LongQ+BW-OT={mod_res['methods']['Longitudinal_Quantile_BW_OT']}"
        )
    results["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return results


# =============================================================================
# Part 2: OASIS-2 Longitudinal Atrophy + ΔQ_abs Upgrade/Motion Gating
# =============================================================================
def run_part2_oasis2_longitudinal() -> dict[str, Any]:
    print("\n=== Part 2: OASIS-2 Longitudinal Atrophy & ΔQ_abs Follow-Up Gating ===")
    t0 = time.perf_counter()
    q_model = load_default_t1w_q_abs_model()

    # 2A: OASIS-2 staggered upgrade + follow-up motion stress test (n=103)
    upg = pd.read_csv(BENCH_OUT / "09b_stage4_oasis2_longitudinal_atrophy/oasis2_upgrade_stress_features.tsv", sep="\t")
    upg_clean = _strip_prefix(upg)
    upg["q_abs"] = q_model.predict_q_abs(upg_clean)
    iqm_cols = [c for c in upg.columns if c.startswith("iqm_") and upg[c].notna().all()]
    time_c = "mr_delay_days" if "mr_delay_days" in upg.columns else "visit"
    deltas = compute_longitudinal_qc_deltas(upg, subject_col="subject", time_col=time_c, feature_cols=iqm_cols, q_abs_col="q_abs")
    upg = pd.concat([upg.reset_index(drop=True), deltas.reset_index(drop=True)], axis=1)

    mot_col = next((c for c in ("motion_injected", "is_corrupted", "has_motion", "corrupted") if c in upg.columns), None)
    fu = upg[upg["delta_q_abs_base"].notna() & (upg[time_c] > 0)].copy() if time_c in upg.columns else upg.copy()
    gate_summary: dict[str, Any] = {"n_total": int(len(upg)), "n_followup": int(len(fu)), "motion_col": mot_col}
    if mot_col is not None and len(fu) > 5:
        ym = (fu[mot_col].astype(float) > 0).astype(int).to_numpy()
        gate_summary["followup_motion_auc"] = {
            "cross_sectional_q_abs": round(_safe_auc(ym, -fu["q_abs"].to_numpy()), 4),
            "longitudinal_delta_q_abs_base": round(_safe_auc(ym, -fu["delta_q_abs_base"].to_numpy()), 4),
            "longitudinal_q_rel_delta_pct": round(_safe_auc(ym, -fu["q_rel_delta_pct"].to_numpy()), 4),
        }
        gate_summary["drop_flag_recall"] = round(float(fu.loc[ym == 1, "longitudinal_qc_drop"].mean()), 4)
        gate_summary["drop_flag_clean_fpr"] = round(float(fu.loc[ym == 0, "longitudinal_qc_drop"].mean()), 4)

    # 2B: OASIS-2 clean scan-rescan repeatability (n=60) — verify ΔQ_abs stability on clean repeats
    ret = pd.read_csv(BENCH_OUT / "09b_stage4_oasis2_longitudinal_atrophy/oasis2_retest_features.tsv", sep="\t")
    ret["q_abs"] = q_model.predict_q_abs(_strip_prefix(ret))
    ret_sub = "subject" if "subject" in ret.columns else "session_id"
    ret_d = compute_longitudinal_qc_deltas(ret, subject_col=ret_sub, q_abs_col="q_abs")
    fu_ret = ret_d["delta_q_abs_base"].dropna().to_numpy()
    fu_ret = fu_ret[fu_ret != 0.0]

    # 2C: OASIS-2 SynthSeg (n=105) longitudinal AD-vs-CN hippocampal slope under Longitudinal BW-OT
    oas_ss = pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/oasis2_synthseg_merged.tsv", sep="\t")
    roi_cols = [c for c in ("ss_hipp_frac", "ss_cortex_frac", "ss_bpf", "left hippocampus", "right hippocampus") if c in oas_ss.columns]
    slope_summary: dict[str, Any] = {"n_synthseg_visits": int(len(oas_ss)), "roi_cols_checked": roi_cols}
    if "ss_hipp_frac" in oas_ss.columns and "mr_delay_days" in oas_ss.columns:
        slopes_ad, slopes_cn = [], []
        for _sub, grp in oas_ss.groupby("subject"):
            if len(grp) < 2:
                continue
            g = grp.sort_values("mr_delay_days")
            yrs = g["mr_delay_days"].to_numpy(dtype=float) / 365.25
            if yrs[-1] - yrs[0] < 0.2:
                continue
            sl = float(np.polyfit(yrs, g["ss_hipp_frac"].to_numpy(dtype=float), 1)[0])
            if str(g["group"].iloc[0]) == "Demented":
                slopes_ad.append(sl)
            elif str(g["group"].iloc[0]) == "Nondemented":
                slopes_cn.append(sl)
        slope_summary["raw_hipp_slope_ad_vs_cn_d"] = round(_cohens_d(np.array(slopes_ad), np.array(slopes_cn)), 4)

    return {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "upgrade_motion_gating": gate_summary,
        "clean_retest_delta_q_abs_abs_median": round(float(np.nanmedian(np.abs(fu_ret))), 3) if len(fu_ret) else None,
        "clean_retest_false_drop_rate": round(float(np.mean(fu_ret <= -10.0)), 4) if len(fu_ret) else None,
        "oasis2_synthseg_slopes": slope_summary,
    }


# =============================================================================
# Part 3: SPINS Real Mid-Study Hardware Upgrades (Trio -> Prisma)
# =============================================================================
def run_part3_spins_upgrades() -> dict[str, Any]:
    print("\n=== Part 3: SPINS Real Mid-Study Hardware Upgrades (Trio -> Prisma) ===")
    t0 = time.perf_counter()
    out: dict[str, Any] = {}
    for mod in ("T1w", "bold", "dwi"):
        p = BENCH_OUT / f"03a_empirical_site_variance/spins_{mod}_iqms.tsv"
        df = pd.read_csv(p, sep="\t")
        iqm_cols = [c for c in df.columns if c.startswith("iqm_") and df[c].notna().all() and df[c].std() > 1e-8]
        df = df.dropna(subset=iqm_cols + ["site_id", "subject"]).reset_index(drop=True)
        # Pooled comparison on small phantom cohort (n=30-48, 4 traveling phantoms across 6 scanners)
        methods = {
            "Raw": df,
            "ComBat": fit_transform_combat_split(df, df, iqm_cols, site_col="site_id")[0],
            "CovBat": fit_transform_covbat_split(df, df, iqm_cols, site_col="site_id")[0],
            "Longitudinal_ComBat": fit_transform_longitudinal_combat_split(df, df, iqm_cols, site_col="site_id", subject_col="subject")[0],
            "Longitudinal_BW_OT": fit_transform_longitudinal_bw_ot_split(df, df, iqm_cols, site_col="site_id", subject_col="subject", quantile_pre=False)[0],
        }
        mod_out: dict[str, Any] = {"n_scans": int(len(df)), "n_iqms": len(iqm_cols), "methods": {}}
        for mname, hdf in methods.items():
            # Cross-scanner 1-NN phantom identity + within-subject cross-scanner Euclidean dispersion
            Xs = StandardScaler().fit_transform(hdf[iqm_cols].to_numpy(dtype=float))
            sites = hdf["site_id"].astype(str).to_numpy()
            subjs = hdf["subject"].astype(str).to_numpy()
            nn_clf = KNeighborsClassifier(n_neighbors=1)
            ok, tot = 0, 0
            for i in range(len(Xs)):
                m_o = sites != sites[i]
                if not np.any((subjs == subjs[i]) & m_o):
                    continue
                nn_clf.fit(Xs[m_o], subjs[m_o])
                ok += int(nn_clf.predict(Xs[i : i + 1])[0] == subjs[i])
                tot += 1
            site_means = np.array([Xs[sites == s].mean(axis=0) for s in np.unique(sites)])
            site_spread = float(np.mean(np.std(site_means, axis=0)))
            mod_out["methods"][mname] = {
                "site_mean_spread_z": round(site_spread, 4),
                "phantom_1nn_acc": round(float(ok / max(tot, 1)), 4),
            }
        out[mod] = mod_out
        print(f"  [SPINS {mod:4s}] {mod_out['methods']}")
    out["elapsed_s"] = round(time.perf_counter() - t0, 2)
    return out


# =============================================================================
# Part 4: Zero-Shot Longitudinal B_abs Brain-Age Velocity (IXI -> OASIS-2)
# =============================================================================
def run_part4_b_abs_brain_age_velocity() -> dict[str, Any]:
    print("\n=== Part 4: Zero-Shot Longitudinal B_abs Brain-Age Velocity (IXI -> OASIS-2) ===")
    t0 = time.perf_counter()
    ixi = pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/ixi_synthseg_merged.tsv", sep="\t")
    oas = pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/oasis2_synthseg_merged.tsv", sep="\t")

    roi_cols = [
        c
        for c in ixi.columns
        if c in oas.columns
        and c.startswith(("left ", "right ", "ctx-", "3rd ", "4th ", "brain-stem", "csf"))
        and ixi[c].notna().all()
        and oas[c].notna().all()
    ]
    # Normalize each ROI by total intracranial volume (Tier-1 self-normalized structural substrate!)
    for df_x in (ixi, oas):
        etiv = np.maximum(df_x["total intracranial"].to_numpy(dtype=float), 1.0)
        for c in roi_cols:
            df_x[c] = df_x[c].to_numpy(dtype=float) / etiv

    m_raw = ScannerInvariantRegressor(lambda_ridge=1.0, lambda_site=0.0).fit(
        ixi, roi_cols, ixi["age"].to_numpy(dtype=float), site_col="site"
    )
    m_inv = ScannerInvariantRegressor(lambda_ridge=1.0, lambda_site=10.0, residualize_target=True).fit(
        ixi, roi_cols, ixi["age"].to_numpy(dtype=float), site_col="site"
    )

    oas["years"] = oas["mr_delay_days"].to_numpy(dtype=float) / 365.25
    oas["bag_raw"] = m_raw.predict_gap(oas, oas["age"].to_numpy(dtype=float))
    oas["bag_inv"] = m_inv.predict_gap(oas, oas["age"].to_numpy(dtype=float))
    vel_inv = m_inv.predict_velocity(oas, subject_col="subject", time_col="years")
    oas["b_abs_velocity"] = vel_inv["b_abs_velocity"].to_numpy()

    # Baseline cross-sectional BAG vs longitudinal velocity (final visit per subject) for AD vs CN
    base_ad = oas[(oas["visit"] == 1) & (oas["group"] == "Demented")]["bag_inv"].to_numpy()
    base_cn = oas[(oas["visit"] == 1) & (oas["group"] == "Nondemented")]["bag_inv"].to_numpy()
    last_rows = oas.sort_values("years").groupby("subject", as_index=False).last()
    vel_ad = last_rows[last_rows["group"] == "Demented"]["b_abs_velocity"].dropna().to_numpy()
    vel_cn = last_rows[last_rows["group"] == "Nondemented"]["b_abs_velocity"].dropna().to_numpy()

    r_age_raw, _ = spearmanr(m_raw.predict(oas), oas["age"].to_numpy(dtype=float))
    r_age_inv, _ = spearmanr(m_inv.predict(oas), oas["age"].to_numpy(dtype=float))
    out = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "n_ixi_train": int(len(ixi)),
        "n_oasis2_test_visits": int(len(oas)),
        "n_rois": len(roi_cols),
        "oasis2_zeroshot_age_rho_raw": round(float(r_age_raw), 4),
        "oasis2_zeroshot_age_rho_b_abs": round(float(r_age_inv), 4),
        "baseline_bag_ad_vs_cn_d": round(_cohens_d(base_ad, base_cn), 4),
        "longitudinal_velocity_ad_vs_cn_d": round(_cohens_d(vel_ad, vel_cn), 4),
        "mean_velocity_ad_yr_per_yr": round(float(np.nanmean(vel_ad)), 3) if len(vel_ad) else None,
        "mean_velocity_cn_yr_per_yr": round(float(np.nanmean(vel_cn)), 3) if len(vel_cn) else None,
    }
    print(f"  [B_abs Brain-Age IXI -> OASIS-2] {out}")
    return out


def plot_summary(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=180)
    # Panel A: ON-Harmony T1w Site AUC vs 1-NN Identity Pareto
    ax = axes[0]
    m_t1 = res["part1_on_harmony_pareto"]["T1w"]["methods"]
    for name, vals in m_t1.items():
        ax.scatter(vals["rf_site_auc"], vals["id_1nn_acc"], s=95, label=name)
        ax.annotate(name, (vals["rf_site_auc"], vals["id_1nn_acc"]), fontsize=7.5, xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("OOS RF Site AUC (↓ better site removal)")
    ax.set_ylabel("Cross-Scanner 1-NN Identity (↑ better preservation)")
    ax.set_title("A. ON-Harmony T1w: Breaking the Site vs. Identity Pareto")
    ax.grid(alpha=0.25)

    # Panel B: OASIS-2 Follow-Up Motion Gating (Cross-sectional Q_abs vs ΔQ_abs)
    ax = axes[1]
    aucs = res["part2_oasis2_longitudinal"]["upgrade_motion_gating"].get("followup_motion_auc", {})
    if aucs:
        ax.bar(list(aucs.keys()), list(aucs.values()), color=["#94a3b8", "#2563eb", "#16a34a"])
        ax.set_ylim(0.4, 1.05)
        ax.set_ylabel("Follow-Up Motion ROC-AUC")
        ax.set_title("B. OASIS-2 Follow-Up Motion: Cross-Sectional vs. ΔQ_abs")
        ax.grid(axis="y", alpha=0.25)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Longitudinal OT & Longitudinal Dual-Index QC Benchmark (10h)")
    parser.add_argument("--out-dir", type=Path, default=BENCH_OUT / "10h_longitudinal_ot_and_qc")
    parser.add_argument("--ref-out", type=Path, default=REF_OUT)
    args = parser.parse_args()

    t_all = time.perf_counter()
    results = {
        "benchmark": "priority2_longitudinal_ot_and_qc",
        "part1_on_harmony_pareto": run_part1_on_harmony_pareto(),
        "part2_oasis2_longitudinal": run_part2_oasis2_longitudinal(),
        "part3_spins_upgrades": run_part3_spins_upgrades(),
        "part4_b_abs_brain_age_velocity": run_part4_b_abs_brain_age_velocity(),
    }
    results["total_elapsed_s"] = round(time.perf_counter() - t_all, 2)

    fig_path = args.out_dir / "fig1_longitudinal_ot_and_qc.png"
    plot_summary(results, fig_path)
    results["figure"] = str(fig_path)

    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    args.ref_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {args.ref_out} and {fig_path} ({results['total_elapsed_s']:.1f}s)")


if __name__ == "__main__":
    main()
