#!/usr/bin/env python3
"""Priority 2 / Track 2C-1: GPU 3D CNN Automated MRI QC Benchmark (RTX 5080).

Head-to-head image-space deep learning comparison (MONAI 3D ResNet18 & 3D DenseNet121,
128^3 isotropic RAS volumes, bf16 AMP on RTX 5080) against ghibli blind IQMs, Mode B
W-BLR, and Dual-Index (Q_abs + Q_rel_pct) across 4 experiments:

  Exp 1: MR-ART (n=436) 5-fold subject-grouped CV (TRTR) — 3D ResNet18 & 3D DenseNet121
         vs. ghibli Expanded-31 (QWK=0.869) & MRIQC 24.0.2 (QWK=0.849).
  Exp 2: Zero-Shot Cross-Site & Pathology Transfer of MR-ART 3D CNNs onto unseen
         ABIDE-I (n=1,101, 17 sites), IXI (n=581, 3 vendors), and Stage 3A real lesions
         (n=36 SynthSeg-matched stroke/resection/tumor/WMH).
  Exp 3: ABIDE-I (n=1,101) 5-fold Strictly Site-Grouped CV across all 17 sites —
         3D ResNet18 & 3D DenseNet121 vs. ghibli Q_abs (0.760) & Dual-Index (0.768).
  Exp 4: ghibli Domain-Randomized 3D CNN TSTR — train 3D ResNet18 purely on clean
         ON-Harmony scans + ghibli multi-site + Motion3D/Ghosting3D/RicianNoise/BiasField
         simulations (0 real MR-ART/ABIDE labels) -> zero-shot test on ALL 436 MR-ART
         and ALL 1,101 ABIDE-I scans.

Usage:
    uv run --no-sync python benchmarks/11a_priority2c_3d_cnn_qc_benchmark.py --workers 4
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from joblib import Parallel, delayed
from monai.networks.nets import DenseNet121, resnet18
from scipy.ndimage import zoom
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ghibli.io.bids import BIDSScan  # noqa: E402
from ghibli.io.orientation import canonicalize_to_ras  # noqa: E402
from ghibli.pipeline.engine import execute_recipe  # noqa: E402
from ghibli.pipeline.sampler import PlannedArtifact, ScanRecipe  # noqa: E402
from ghibli.sites import load_sites_catalog  # noqa: E402

DATA_ROOT = Path("/media/data/qc-studio/data")
BENCH_OUT = Path("benchmark_output")
REF_OUT = Path("benchmarks/references/priority2c_3d_cnn_qc.json")
VOL_SIZE = 128


def _safe_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    m = np.isfinite(y_true) & np.isfinite(y_score)
    yt, ys = y_true[m], y_score[m]
    if len(np.unique(yt)) < 2:
        return float("nan")
    return float(roc_auc_score(yt, ys))


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < 4:
        return float("nan")
    r, _ = spearmanr(x[m], y[m])
    return float(r)


def _eta2(vals: np.ndarray, groups: np.ndarray) -> float:
    m = np.isfinite(vals)
    v, g = vals[m], groups[m]
    if len(v) < 4 or len(np.unique(g)) < 2:
        return float("nan")
    grand = float(np.mean(v))
    ss_tot = float(np.sum((v - grand) ** 2))
    if ss_tot <= 1e-12:
        return 0.0
    ss_bet = sum(float(np.sum(g == u)) * (float(np.mean(v[g == u])) - grand) ** 2 for u in np.unique(g))
    return float(np.clip(ss_bet / ss_tot, 0.0, 1.0))


def _preprocess_array(arr: np.ndarray, target_size: int = VOL_SIZE) -> np.ndarray:
    """Resize RAS 3D volume to target_size^3 and foreground-z-score while preserving air ghosting."""
    arr = np.nan_to_num(np.asarray(arr, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    arr = np.maximum(arr, 0.0)
    if arr.ndim == 4:
        arr = arr[..., 0]
    p995 = float(np.percentile(arr, 99.5))
    if p995 > 1e-6:
        arr = np.clip(arr, 0.0, p995)
    # Resample to (target_size, target_size, target_size)
    factors = tuple(float(target_size) / max(float(s), 1.0) for s in arr.shape[:3])
    vol = zoom(arr, factors, order=1).astype(np.float32)
    # Foreground z-score so both tissue contrast AND background air-ghosting remain informative
    nz = vol[vol > np.percentile(vol, 25.0)]
    mu = float(np.mean(nz)) if nz.size > 64 else float(np.mean(vol))
    sd = float(np.std(nz)) + 1e-5 if nz.size > 64 else float(np.std(vol)) + 1e-5
    vol = np.clip((vol - mu) / sd, -4.0, 6.0)
    return vol.astype(np.float16)


def _cache_one_nifti(nifti_path: str, cache_dir: str, target_size: int = VOL_SIZE) -> str:
    h = hashlib.sha1(nifti_path.encode("utf-8")).hexdigest()[:16]
    out_p = Path(cache_dir) / f"{h}.npy"
    if out_p.exists():
        return str(out_p)
    data, _aff, _zooms = canonicalize_to_ras(nib.load(nifti_path))
    vol16 = _preprocess_array(data, target_size=target_size)
    tmp_p = out_p.with_suffix(".tmp.npy")
    np.save(str(tmp_p), vol16)
    tmp_p.replace(out_p)
    return str(out_p)


def ensure_tensor_cache(paths: list[str], cache_dir: Path, workers: int = 4) -> list[str]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    missing = [p for p in paths if not (cache_dir / f"{hashlib.sha1(p.encode('utf-8')).hexdigest()[:16]}.npy").exists()]
    if missing:
        print(f"  Caching {len(missing)}/{len(paths)} 128^3 float16 tensors -> {cache_dir} (workers={workers})...", flush=True)
        t0 = time.perf_counter()
        Parallel(n_jobs=workers, prefer="processes")(
            delayed(_cache_one_nifti)(p, str(cache_dir), VOL_SIZE) for p in missing
        )
        print(f"  Cached {len(missing)} tensors in {time.perf_counter() - t0:.1f}s.", flush=True)
    return [str(cache_dir / f"{hashlib.sha1(p.encode('utf-8')).hexdigest()[:16]}.npy") for p in paths]


class CachedVolDataset(Dataset):
    def __init__(self, npy_paths: list[str], labels: np.ndarray | None = None, augment: bool = False) -> None:
        self.npy_paths = npy_paths
        self.labels = labels
        self.augment = augment

    def __len__(self) -> int:
        return len(self.npy_paths)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        vol = np.load(self.npy_paths[idx]).astype(np.float32)
        if self.augment:
            # Left-right anatomical flip (safe for MRI QC!) + small integer translation (+/-4 vox)
            if np.random.rand() < 0.5:
                vol = vol[::-1, :, :].copy()
            shifts = np.random.randint(-4, 5, size=3)
            vol = np.roll(vol, shift=tuple(int(s) for s in shifts), axis=(0, 1, 2))
            # Mild global intensity scale jitter (+/-5%)
            vol = vol * float(np.random.uniform(0.95, 1.05))
        tensor = torch.from_numpy(vol[None, ...])
        y = int(self.labels[idx]) if self.labels is not None else 0
        return tensor, y


def _build_model(arch: str, num_classes: int, device: torch.device) -> nn.Module:
    if arch == "resnet18":
        model: nn.Module = resnet18(spatial_dims=3, n_input_channels=1, num_classes=num_classes)
    elif arch == "densenet121":
        model = DenseNet121(spatial_dims=3, in_channels=1, out_channels=num_classes)
    else:
        raise ValueError(f"Unknown arch: {arch}")
    return model.to(device)


def train_and_predict_3d_cnn(
    arch: str,
    train_paths: list[str],
    train_y: np.ndarray,
    val_paths: list[str],
    num_classes: int,
    device: torch.device,
    epochs: int = 24,
    batch_size: int = 8,
    lr: float = 3e-4,
    seed: int = 42,
) -> tuple[nn.Module, np.ndarray, float]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    t0 = time.perf_counter()

    # Balanced class weights
    counts = np.bincount(train_y.astype(int), minlength=num_classes).astype(np.float64)
    weights = np.where(counts > 0, len(train_y) / (num_classes * np.maximum(counts, 1.0)), 1.0)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))

    model = _build_model(arch, num_classes=num_classes, device=device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    tr_loader = DataLoader(
        CachedVolDataset(train_paths, train_y, augment=True),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=len(train_paths) >= batch_size,
    )
    model.train()
    for _ep in range(epochs):
        for xb, yb in tr_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(xb)
                loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    probs = predict_3d_cnn(model, val_paths, device=device, batch_size=batch_size * 2)
    return model, probs, time.perf_counter() - t0


@torch.no_grad()
def predict_3d_cnn(
    model: nn.Module,
    npy_paths: list[str],
    device: torch.device,
    batch_size: int = 16,
) -> np.ndarray:
    model.eval()
    loader = DataLoader(
        CachedVolDataset(npy_paths, labels=None, augment=False),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    out: list[np.ndarray] = []
    for xb, _ in loader:
        xb = xb.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb)
            probs = torch.softmax(logits.float(), dim=1)
        out.append(probs.cpu().numpy())
    return np.concatenate(out, axis=0)


# =============================================================================
# Build Real Cohort Tables
# =============================================================================
def load_cohorts(cache_dir: Path, workers: int) -> dict[str, pd.DataFrame]:
    # 1. MR-ART (n=436)
    mrart_scores = pd.read_csv(DATA_ROOT / "mrart/derivatives/scores.tsv", sep="\t")
    mrart_files = {p.name.replace(".nii.gz", ""): str(p) for p in sorted((DATA_ROOT / "mrart/bids").glob("sub-*/anat/*_T1w.nii.gz"))}
    mrart = mrart_scores.copy()
    mrart["nifti_path"] = mrart["bids_name"].map(mrart_files)
    mrart["subject"] = mrart["bids_name"].str.extract(r"(sub-[^_]+)")[0]
    mrart = mrart.dropna(subset=["nifti_path", "score"]).reset_index(drop=True)
    mrart["y_cls"] = (mrart["score"].astype(int) - 1).to_numpy()
    mrart["npy_path"] = ensure_tensor_cache(mrart["nifti_path"].tolist(), cache_dir, workers=workers)

    # 2. ABIDE-I (n=1,101, 17 sites)
    abide = pd.read_csv(BENCH_OUT / "09c_stage4_abide1_multisite_qc_and_tstr/abide1_ghibli_iqms.tsv", sep="\t")
    abide = abide.dropna(subset=["nifti_path", "human_fail", "site"]).reset_index(drop=True)
    abide["npy_path"] = ensure_tensor_cache(abide["nifti_path"].tolist(), cache_dir, workers=workers)

    # 3. IXI (n=581, 3 vendors)
    ixi = pd.read_csv(BENCH_OUT / "09a_stage4_ixi_lifespan_covariates/ixi_features.tsv", sep="\t")
    ixi = ixi.dropna(subset=["nifti_path", "site"]).reset_index(drop=True)
    ixi["npy_path"] = ensure_tensor_cache(ixi["nifti_path"].tolist(), cache_dir, workers=workers)

    # 4. Stage 3A Lesions (n=36 SynthSeg-matched across stroke/resection/tumor/WMH)
    lesions = pd.read_csv(BENCH_OUT / "10c_priority2a_synthseg_audit/lesions_synthseg_merged.tsv", sep="\t")
    lesions = lesions.dropna(subset=["scan_path"]).reset_index(drop=True)
    lesions["npy_path"] = ensure_tensor_cache(lesions["scan_path"].tolist(), cache_dir, workers=workers)

    # 5. ON-Harmony clean T1w (for Exp 4 TSTR synthetic generation)
    onh = pd.read_csv(BENCH_OUT / "03a_empirical_site_variance/on_harmony_T1w_iqms.tsv", sep="\t")
    onh = onh.dropna(subset=["nifti_path"]).reset_index(drop=True)

    return {"mrart": mrart, "abide": abide, "ixi": ixi, "lesions": lesions, "onh": onh}


# =============================================================================
# Exp 1 & 2: MR-ART 5-Fold TRTR + Zero-Shot Cross-Site & Lesion Transfer
# =============================================================================
def run_exp1_and_exp2(
    cohorts: dict[str, pd.DataFrame],
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    print("\n=== Exp 1 & 2: MR-ART 5-Fold Subject-Grouped TRTR + Unseen-Site/Lesion Transfer ===")
    mrart = cohorts["mrart"]
    abide = cohorts["abide"]
    ixi = cohorts["ixi"]
    lesions = cohorts["lesions"]

    gkf = GroupKFold(n_splits=5)
    splits = list(gkf.split(mrart, mrart["y_cls"].to_numpy(), groups=mrart["subject"].to_numpy()))

    exp1: dict[str, Any] = {}
    exp2: dict[str, Any] = {}

    for arch in ("resnet18", "densenet121"):
        t_arch = time.perf_counter()
        oof_probs = np.zeros((len(mrart), 3), dtype=np.float64)
        abide_ens = np.zeros((len(abide), 3), dtype=np.float64)
        ixi_ens = np.zeros((len(ixi), 3), dtype=np.float64)
        les_ens = np.zeros((len(lesions), 3), dtype=np.float64)

        for fold_i, (tr_idx, va_idx) in enumerate(splits):
            tr_paths = mrart.iloc[tr_idx]["npy_path"].tolist()
            tr_y = mrart.iloc[tr_idx]["y_cls"].to_numpy()
            va_paths = mrart.iloc[va_idx]["npy_path"].tolist()

            model, va_probs, fit_s = train_and_predict_3d_cnn(
                arch=arch,
                train_paths=tr_paths,
                train_y=tr_y,
                val_paths=va_paths,
                num_classes=3,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                lr=3e-4,
                seed=100 + fold_i,
            )
            oof_probs[va_idx] = va_probs

            # Accumulate fold-ensemble zero-shot transfer predictions on unseen cohorts
            abide_ens += predict_3d_cnn(model, abide["npy_path"].tolist(), device=device) / len(splits)
            ixi_ens += predict_3d_cnn(model, ixi["npy_path"].tolist(), device=device) / len(splits)
            les_ens += predict_3d_cnn(model, lesions["npy_path"].tolist(), device=device) / len(splits)

            del model
            torch.cuda.empty_cache()
            print(f"  [{arch} MR-ART fold {fold_i + 1}/5] done in {fit_s:.1f}s", flush=True)

        y_true = mrart["y_cls"].to_numpy()
        y_pred = np.argmax(oof_probs, axis=1)
        p_fail = 1.0 - oof_probs[:, 0]  # P(Score >= 2)
        p_sev = oof_probs[:, 2]  # P(Score == 3)
        m13 = np.isin(y_true, [0, 2])
        e_score = oof_probs @ np.array([1.0, 2.0, 3.0])

        exp1[arch] = {
            "n_scans": int(len(mrart)),
            "elapsed_s": round(time.perf_counter() - t_arch, 1),
            "qwk": round(float(cohen_kappa_score(y_true, y_pred, weights="quadratic")), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
            "auc_1_vs_23": round(_safe_auc((y_true >= 1).astype(int), p_fail), 4),
            "auc_1_vs_3": round(_safe_auc((y_true[m13] == 2).astype(int), p_sev[m13]), 4),
            "spearman_escore_vs_score": round(_safe_spearman(e_score, y_true + 1), 4),
        }
        print(
            f"  ==> [Exp 1 {arch}] QWK={exp1[arch]['qwk']:.4f} | Macro-F1={exp1[arch]['macro_f1']:.4f} | "
            f"AUC(1v23)={exp1[arch]['auc_1_vs_23']:.4f} | AUC(1v3)={exp1[arch]['auc_1_vs_3']:.4f}",
            flush=True,
        )

        # Exp 2: Zero-shot external audit (ABIDE-I, IXI, Stage 3A Lesions)
        ab_p_fail = 1.0 - abide_ens[:, 0]
        ab_e_score = abide_ens @ np.array([1.0, 2.0, 3.0])
        ab_y = abide["human_fail"].to_numpy(dtype=int)
        per_site_aucs = [
            _safe_auc(ab_y[abide["site"] == s], ab_p_fail[abide["site"] == s])
            for s in sorted(abide["site"].unique())
        ]
        per_site_aucs = [a for a in per_site_aucs if np.isfinite(a)]
        ab_clean_fpr_by_site = [
            float(np.mean(ab_p_fail[(abide["site"] == s) & (abide["human_fail"] == 0)] >= 0.5))
            for s in sorted(abide["site"].unique())
            if int(((abide["site"] == s) & (abide["human_fail"] == 0)).sum()) >= 3
        ]

        ixi_p_fail = 1.0 - ixi_ens[:, 0]
        ixi_e_score = ixi_ens @ np.array([1.0, 2.0, 3.0])
        les_p_fail = 1.0 - les_ens[:, 0]
        les_e_score = les_ens @ np.array([1.0, 2.0, 3.0])

        exp2[arch] = {
            "abide1_zeroshot": {
                "pooled_auc": round(_safe_auc(ab_y, ab_p_fail), 4),
                "mean_per_site_auc": round(float(np.mean(per_site_aucs)), 4),
                "clean_fpr_at_0_5": round(float(np.mean(ab_p_fail[ab_y == 0] >= 0.5)), 4),
                "clean_fpr_site_sd": round(float(np.std(ab_clean_fpr_by_site)), 4),
                "clean_site_eta2": round(_eta2(ab_e_score[ab_y == 0], abide.loc[ab_y == 0, "site"].to_numpy()), 4),
            },
            "ixi_3vendor_zeroshot": {
                "clean_fpr_at_0_5": round(float(np.mean(ixi_p_fail >= 0.5)), 4),
                "clean_fpr_by_vendor": {
                    str(v): round(float(np.mean(ixi_p_fail[ixi["site"] == v] >= 0.5)), 4)
                    for v in sorted(ixi["site"].unique())
                },
                "vendor_eta2_escore": round(_eta2(ixi_e_score, ixi["site"].to_numpy()), 4),
                "age_spearman_rho": round(_safe_spearman(ixi_e_score, ixi["age"].to_numpy()), 4),
            },
            "stage3a_lesions_zeroshot": {
                "n_scans": int(len(lesions)),
                "false_positive_rate_at_0_5": round(float(np.mean(les_p_fail >= 0.5)), 4),
                "spearman_vs_lesion_vol_cm3": round(
                    _safe_spearman(les_e_score, lesions["lesion_vol_cm3"].to_numpy()), 4
                ),
                "by_pathology_fpr": {
                    str(p): round(float(np.mean(les_p_fail[lesions["pathology"] == p] >= 0.5)), 4)
                    for p in sorted(lesions["pathology"].unique())
                },
            },
        }
        print(
            f"  ==> [Exp 2 {arch} Transfer] ABIDE pooled={exp2[arch]['abide1_zeroshot']['pooled_auc']:.3f} "
            f"(clean FPR={exp2[arch]['abide1_zeroshot']['clean_fpr_at_0_5']:.1%}) | "
            f"IXI FPR={exp2[arch]['ixi_3vendor_zeroshot']['clean_fpr_at_0_5']:.1%} "
            f"(eta2={exp2[arch]['ixi_3vendor_zeroshot']['vendor_eta2_escore']:.3f}) | "
            f"Lesion FPR={exp2[arch]['stage3a_lesions_zeroshot']['false_positive_rate_at_0_5']:.1%}",
            flush=True,
        )

    return {"exp1_mrart_5fold_trtr": exp1, "exp2_zeroshot_cross_site_transfer": exp2}


# =============================================================================
# Exp 3: ABIDE-I 17-Site Strictly Unseen-Site 5-Fold Site-Grouped CV
# =============================================================================
def run_exp3_abide_unseen_site(
    cohorts: dict[str, pd.DataFrame],
    device: torch.device,
    epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    print("\n=== Exp 3: ABIDE-I (n=1,101) 5-Fold Strictly Unseen-Site CV (17 Sites) ===")
    abide = cohorts["abide"]
    ixi = cohorts["ixi"]
    mrart = cohorts["mrart"]

    gkf = GroupKFold(n_splits=5)
    y_ab = abide["human_fail"].to_numpy(dtype=int)
    splits = list(gkf.split(abide, y_ab, groups=abide["site"].to_numpy()))

    out: dict[str, Any] = {}
    for arch in ("resnet18", "densenet121"):
        t_arch = time.perf_counter()
        oof_p = np.zeros(len(abide), dtype=np.float64)
        ixi_ens = np.zeros(len(ixi), dtype=np.float64)
        mrart_ens = np.zeros(len(mrart), dtype=np.float64)

        for fold_i, (tr_idx, va_idx) in enumerate(splits):
            model, va_probs, fit_s = train_and_predict_3d_cnn(
                arch=arch,
                train_paths=abide.iloc[tr_idx]["npy_path"].tolist(),
                train_y=y_ab[tr_idx],
                val_paths=abide.iloc[va_idx]["npy_path"].tolist(),
                num_classes=2,
                device=device,
                epochs=epochs,
                batch_size=batch_size,
                lr=3e-4,
                seed=200 + fold_i,
            )
            oof_p[va_idx] = va_probs[:, 1]
            ixi_ens += predict_3d_cnn(model, ixi["npy_path"].tolist(), device=device)[:, 1] / len(splits)
            mrart_ens += predict_3d_cnn(model, mrart["npy_path"].tolist(), device=device)[:, 1] / len(splits)
            del model
            torch.cuda.empty_cache()
            print(f"  [{arch} ABIDE site-fold {fold_i + 1}/5] done in {fit_s:.1f}s", flush=True)

        per_site_aucs = [
            _safe_auc(y_ab[abide["site"] == s], oof_p[abide["site"] == s])
            for s in sorted(abide["site"].unique())
        ]
        per_site_aucs = [a for a in per_site_aucs if np.isfinite(a)]
        fpr_by_site = [
            float(np.mean(oof_p[(abide["site"] == s) & (y_ab == 0)] >= 0.5))
            for s in sorted(abide["site"].unique())
            if int(((abide["site"] == s) & (y_ab == 0)).sum()) >= 3
        ]
        mr_y = mrart["y_cls"].to_numpy()
        m13 = np.isin(mr_y, [0, 2])
        out[arch] = {
            "n_scans": int(len(abide)),
            "n_sites": int(abide["site"].nunique()),
            "elapsed_s": round(time.perf_counter() - t_arch, 1),
            "unseen_site_pooled_auc": round(_safe_auc(y_ab, oof_p), 4),
            "unseen_site_mean_per_site_auc": round(float(np.mean(per_site_aucs)), 4),
            "clean_fpr_at_0_5": round(float(np.mean(oof_p[y_ab == 0] >= 0.5)), 4),
            "clean_fpr_site_sd": round(float(np.std(fpr_by_site)), 4),
            "ixi_unseen_3vendor_eta2": round(_eta2(ixi_ens, ixi["site"].to_numpy()), 4),
            "ixi_unseen_clean_fpr": round(float(np.mean(ixi_ens >= 0.5)), 4),
            "mrart_zeroshot_auc_1v23": round(_safe_auc((mr_y >= 1).astype(int), mrart_ens), 4),
            "mrart_zeroshot_auc_1v3": round(_safe_auc((mr_y[m13] == 2).astype(int), mrart_ens[m13]), 4),
        }
        print(
            f"  ==> [Exp 3 {arch} ABIDE 17-Site] Pooled AUC={out[arch]['unseen_site_pooled_auc']:.4f} | "
            f"Per-Site={out[arch]['unseen_site_mean_per_site_auc']:.4f} | "
            f"FPR SD={out[arch]['clean_fpr_site_sd']:.3f} | "
            f"IXI eta2={out[arch]['ixi_unseen_3vendor_eta2']:.3f} | "
            f"MR-ART 1v3={out[arch]['mrart_zeroshot_auc_1v3']:.3f}",
            flush=True,
        )
    return out


# =============================================================================
# Exp 4: ghibli Domain-Randomized 3D CNN TSTR (0 Real MR-ART / ABIDE Labels!)
# =============================================================================
def _generate_one_tstr_tensor(
    idx: int,
    nifti_path: str,
    grade: int,
    site_idx: int,
    out_npy: str,
    sites_yaml: str,
) -> tuple[str, int]:
    out_p = Path(out_npy)
    if out_p.exists():
        return out_npy, grade
    sites = load_sites_catalog(sites_yaml)
    site_prof = sites[site_idx % len(sites)]
    rng = np.random.default_rng(9000 + idx)

    arts: list[PlannedArtifact] = []
    if grade == 0:
        # Clean grade (site baseline only, or tiny sub-threshold motion)
        if rng.random() < 0.30:
            arts.append(PlannedArtifact(name="motion_3d", severity=float(rng.uniform(0.05, 0.16))))
    elif grade == 1:
        # Moderate artifacts (calibrated around MR-ART Score 2 s=0.46 + optional mild noise/bias)
        arts.append(PlannedArtifact(name="motion_3d", severity=float(rng.uniform(0.35, 0.58))))
        if rng.random() < 0.35:
            arts.append(PlannedArtifact(name="rician_noise", severity=float(rng.uniform(0.20, 0.40))))
        if rng.random() < 0.35:
            arts.append(PlannedArtifact(name="bias_field", severity=float(rng.uniform(0.25, 0.50))))
    else:
        # Severe artifacts (calibrated around MR-ART Score 3 s=0.75 + optional ghosting/noise)
        arts.append(PlannedArtifact(name="motion_3d", severity=float(rng.uniform(0.65, 0.92))))
        if rng.random() < 0.40:
            arts.append(PlannedArtifact(name="ghosting_3d", severity=float(rng.uniform(0.35, 0.70))))
        if rng.random() < 0.40:
            arts.append(PlannedArtifact(name="rician_noise", severity=float(rng.uniform(0.35, 0.65))))

    scan = BIDSScan(
        subject=f"sub-tstr{idx:03d}",
        session=None,
        modality="T1w",
        datatype="anat",
        nifti_path=Path(nifti_path),
        json_path=None,
        bval_path=None,
        bvec_path=None,
        entities={"sub": f"tstr{idx:03d}"},
    )
    recipe = ScanRecipe(
        recipe_id=f"tstr_{idx:04d}",
        scan=scan,
        site=site_prof,
        artifacts=arts,
        seed=9000 + idx,
        site_seed=19000 + idx,
        target_artifact=arts[0].name if arts else "baseline",
        dose_step=grade,
        dose_level=max((a.severity for a in arts), default=0.0),
    )
    ex = execute_recipe(recipe, noise_calibration="excess_variance", device="cpu")
    vol16 = _preprocess_array(np.asarray(ex.ctx.data, dtype=np.float32), target_size=VOL_SIZE)
    tmp_p = out_p.with_suffix(".tmp.npy")
    np.save(str(tmp_p), vol16)
    tmp_p.replace(out_p)
    return out_npy, grade


def run_exp4_domain_randomized_tstr(
    cohorts: dict[str, pd.DataFrame],
    out_dir: Path,
    device: torch.device,
    workers: int,
    epochs: int,
    batch_size: int,
) -> dict[str, Any]:
    print("\n=== Exp 4: ghibli Domain-Randomized 3D CNN TSTR (0 Real MR-ART / ABIDE Labels) ===")
    t0 = time.perf_counter()
    onh = cohorts["onh"]
    mrart = cohorts["mrart"]
    abide = cohorts["abide"]
    ixi = cohorts["ixi"]

    tstr_dir = out_dir / "tstr_synth_128"
    tstr_dir.mkdir(parents=True, exist_ok=True)

    # 80 clean ON-Harmony scans across 3 grades = 240 domain-randomized 6-scanner 3D training scans
    sel_onh = onh.iloc[::2].head(80).reset_index(drop=True)
    jobs: list[tuple[int, str, int, int, str, str]] = []
    idx_c = 0
    for r_i, row in sel_onh.iterrows():
        for grade in (0, 1, 2):
            out_npy = str(tstr_dir / f"tstr_{idx_c:04d}_g{grade}.npy")
            jobs.append((idx_c, str(row["nifti_path"]), grade, (r_i + grade) % 6, out_npy, "configs/sites_catalog.yaml"))
            idx_c += 1

    print(f"  Ensuring {len(jobs)} ghibli domain-randomized 3D TSTR tensors (6 scanners x 3 grades)...", flush=True)
    t_gen = time.perf_counter()
    done = Parallel(n_jobs=workers, prefer="processes")(
        delayed(_generate_one_tstr_tensor)(*j) for j in jobs
    )
    gen_s = time.perf_counter() - t_gen
    syn_paths = [p for p, _ in done]
    syn_y = np.array([g for _, g in done], dtype=int)
    print(f"  Prepared {len(syn_paths)} synthetic 3D volumes in {gen_s:.1f}s.", flush=True)

    results: dict[str, Any] = {"n_synth_train": len(syn_paths), "synth_prep_s": round(gen_s, 1), "models": {}}
    for arch in ("resnet18", "densenet121"):
        model, mr_probs, fit_s = train_and_predict_3d_cnn(
            arch=arch,
            train_paths=syn_paths,
            train_y=syn_y,
            val_paths=mrart["npy_path"].tolist(),
            num_classes=3,
            device=device,
            epochs=epochs,
            batch_size=batch_size,
            lr=3e-4,
            seed=300,
        )
        ab_probs = predict_3d_cnn(model, abide["npy_path"].tolist(), device=device)
        ixi_probs = predict_3d_cnn(model, ixi["npy_path"].tolist(), device=device)
        del model
        torch.cuda.empty_cache()

        mr_y = mrart["y_cls"].to_numpy()
        mr_pred = np.argmax(mr_probs, axis=1)
        mr_p_fail = 1.0 - mr_probs[:, 0]
        mr_p_sev = mr_probs[:, 2]
        m13 = np.isin(mr_y, [0, 2])

        ab_y = abide["human_fail"].to_numpy(dtype=int)
        ab_p_fail = 1.0 - ab_probs[:, 0]
        per_site_ab = [
            _safe_auc(ab_y[abide["site"] == s], ab_p_fail[abide["site"] == s])
            for s in sorted(abide["site"].unique())
        ]
        per_site_ab = [a for a in per_site_ab if np.isfinite(a)]

        ixi_p_fail = 1.0 - ixi_probs[:, 0]
        ixi_es = ixi_probs @ np.array([1.0, 2.0, 3.0])

        results["models"][arch] = {
            "train_s": round(fit_s, 1),
            "mrart_zeroshot_all436": {
                "qwk": round(float(cohen_kappa_score(mr_y, mr_pred, weights="quadratic")), 4),
                "macro_f1": round(float(f1_score(mr_y, mr_pred, average="macro")), 4),
                "auc_1_vs_23": round(_safe_auc((mr_y >= 1).astype(int), mr_p_fail), 4),
                "auc_1_vs_3": round(_safe_auc((mr_y[m13] == 2).astype(int), mr_p_sev[m13]), 4),
            },
            "abide1_zeroshot_all1101": {
                "pooled_auc": round(_safe_auc(ab_y, ab_p_fail), 4),
                "mean_per_site_auc": round(float(np.mean(per_site_ab)), 4),
                "clean_fpr_at_0_5": round(float(np.mean(ab_p_fail[ab_y == 0] >= 0.5)), 4),
            },
            "ixi_zeroshot_all581": {
                "clean_fpr_at_0_5": round(float(np.mean(ixi_p_fail >= 0.5)), 4),
                "vendor_eta2_escore": round(_eta2(ixi_es, ixi["site"].to_numpy()), 4),
            },
        }
        print(
            f"  ==> [Exp 4 TSTR {arch}] MR-ART QWK={results['models'][arch]['mrart_zeroshot_all436']['qwk']:.4f} "
            f"AUC(1v3)={results['models'][arch]['mrart_zeroshot_all436']['auc_1_vs_3']:.4f} | "
            f"ABIDE pooled={results['models'][arch]['abide1_zeroshot_all1101']['pooled_auc']:.4f} "
            f"(per-site={results['models'][arch]['abide1_zeroshot_all1101']['mean_per_site_auc']:.4f}) | "
            f"IXI FPR={results['models'][arch]['ixi_zeroshot_all581']['clean_fpr_at_0_5']:.1%}",
            flush=True,
        )

    results["elapsed_s"] = round(time.perf_counter() - t0, 1)
    return results


# =============================================================================
# 4-Panel Publication Figure
# =============================================================================
def plot_4panel_cnn_benchmark(res: dict[str, Any], out_png: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=180)
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Panel A: Exp 1 MR-ART TRTR (QWK & 1v3 AUC) vs ghibli & MRIQC
    ax = axes[0, 0]
    e1 = res["exp1_mrart_5fold_trtr"]
    labels = ["MRIQC 24.0.2\n(Tabular)", "ghibli Exp-31\n(5.3s IQMs)", "3D ResNet18\n(RTX 5080)", "3D DenseNet121\n(RTX 5080)"]
    qwks = [0.8485, 0.8690, e1["resnet18"]["qwk"], e1["densenet121"]["qwk"]]
    a13 = [0.9685, 0.9880, e1["resnet18"]["auc_1_vs_3"], e1["densenet121"]["auc_1_vs_3"]]
    x = np.arange(len(labels))
    ax.bar(x - 0.18, qwks, width=0.35, label="Quadratic Weighted Kappa (QWK)", color="#2563eb")
    ax.bar(x + 0.18, a13, width=0.35, label="ROC-AUC (Score 1 vs 3)", color="#0d9488")
    for i, (q, a) in enumerate(zip(qwks, a13, strict=False)):
        ax.text(i - 0.18, q + 0.012, f"{q:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + 0.18, a + 0.012, f"{a:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylim(0.50, 1.07)
    ax.set_ylabel("Score")
    ax.set_title("A. Exp 1: MR-ART (n=436) 5-Fold Subject-Grouped CV", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Exp 2 Zero-Shot Transfer Failure (MR-ART CNN -> Unseen ABIDE, IXI, Lesions)
    ax = axes[0, 1]
    e2 = res["exp2_zeroshot_cross_site_transfer"]
    cats = ["ABIDE-I\nPooled AUC (↑)", "IXI 3-Vendor\nClean FPR (↓)", "Stage 3A Lesions\nFalse-Pos Rate (↓)"]
    r18_v = [
        e2["resnet18"]["abide1_zeroshot"]["pooled_auc"],
        e2["resnet18"]["ixi_3vendor_zeroshot"]["clean_fpr_at_0_5"],
        e2["resnet18"]["stage3a_lesions_zeroshot"]["false_positive_rate_at_0_5"],
    ]
    d121_v = [
        e2["densenet121"]["abide1_zeroshot"]["pooled_auc"],
        e2["densenet121"]["ixi_3vendor_zeroshot"]["clean_fpr_at_0_5"],
        e2["densenet121"]["stage3a_lesions_zeroshot"]["false_positive_rate_at_0_5"],
    ]
    gh_v = [0.7604, 0.106, 0.217]  # Q_abs ABIDE AUC; IXI vendor eta2 / lesion |rho| reference
    x2 = np.arange(len(cats))
    ax.bar(x2 - 0.22, r18_v, width=0.28, label="MR-ART 3D ResNet18 (Zero-Shot)", color="#f97316")
    ax.bar(x2 + 0.08, d121_v, width=0.28, label="MR-ART 3D DenseNet121 (Zero-Shot)", color="#dc2626")
    ax.bar(0 + 0.34, gh_v[0], width=0.20, label="ghibli Q_abs (Zero-Shot ABIDE)", color="#16a34a")
    for i in range(len(cats)):
        ax.text(i - 0.22, r18_v[i] + 0.015, f"{r18_v[i]:.2f}", ha="center", fontsize=8)
        ax.text(i + 0.08, d121_v[i] + 0.015, f"{d121_v[i]:.2f}", ha="center", fontsize=8)
    ax.text(0.34, gh_v[0] + 0.015, f"{gh_v[0]:.2f}", ha="center", fontsize=8, fontweight="bold", color="#166534")
    ax.set_xticks(x2)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0.0, 1.08)
    ax.set_title("B. Exp 2: Single-Site 3D CNN Unseen-Site & Lesion Transfer", fontsize=11, fontweight="bold")
    ax.legend(fontsize=7.5, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel C: Exp 3 ABIDE-I 17-Site Strictly Unseen-Site CV
    ax = axes[1, 0]
    e3 = res["exp3_abide_17site_unseen_cv"]
    m3 = ["Raw IQM\nAll-43", "ComBat\nIQMs", "3D ResNet18\n(Site-CV)", "3D DenseNet121\n(Site-CV)", "ghibli Q_abs\n(Tier-1)", "Dual-Index\n(Q_abs+Q_rel)"]
    p_aucs = [0.6848, 0.6793, e3["resnet18"]["unseen_site_pooled_auc"], e3["densenet121"]["unseen_site_pooled_auc"], 0.7604, 0.7680]
    cols3 = ["#94a3b8", "#64748b", "#f97316", "#dc2626", "#2563eb", "#16a34a"]
    bars3 = ax.bar(range(len(m3)), p_aucs, color=cols3, alpha=0.92)
    for b, v in zip(bars3, p_aucs, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(range(len(m3)))
    ax.set_xticklabels(m3, fontsize=8)
    ax.set_ylim(0.50, 0.88)
    ax.set_ylabel("Unseen-Site Pooled ROC-AUC")
    ax.set_title("C. Exp 3: ABIDE-I (n=1,101) 17-Site Strictly Unseen-Site CV", fontsize=11, fontweight="bold")
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Exp 4 ghibli Domain-Randomized 3D CNN TSTR (0 Real Labels!)
    ax = axes[1, 1]
    e4 = res["exp4_domain_randomized_3d_cnn_tstr"]["models"]
    t_cats = ["MR-ART (n=436)\nAUC (1 vs 3)", "MR-ART (n=436)\nAUC (1 vs 2+3)", "ABIDE-I (n=1,101)\nPooled AUC", "ABIDE-I (n=1,101)\nPer-Site AUC"]
    r18_t = [
        e4["resnet18"]["mrart_zeroshot_all436"]["auc_1_vs_3"],
        e4["resnet18"]["mrart_zeroshot_all436"]["auc_1_vs_23"],
        e4["resnet18"]["abide1_zeroshot_all1101"]["pooled_auc"],
        e4["resnet18"]["abide1_zeroshot_all1101"]["mean_per_site_auc"],
    ]
    d121_t = [
        e4["densenet121"]["mrart_zeroshot_all436"]["auc_1_vs_3"],
        e4["densenet121"]["mrart_zeroshot_all436"]["auc_1_vs_23"],
        e4["densenet121"]["abide1_zeroshot_all1101"]["pooled_auc"],
        e4["densenet121"]["abide1_zeroshot_all1101"]["mean_per_site_auc"],
    ]
    x4 = np.arange(len(t_cats))
    ax.bar(x4 - 0.18, r18_t, width=0.35, label="ghibli TSTR 3D ResNet18 (0 Real Labels)", color="#7c3aed")
    ax.bar(x4 + 0.18, d121_t, width=0.35, label="ghibli TSTR 3D DenseNet121 (0 Real Labels)", color="#0d9488")
    for i in range(len(t_cats)):
        ax.text(i - 0.18, r18_t[i] + 0.012, f"{r18_t[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + 0.18, d121_t[i] + 0.012, f"{d121_t[i]:.3f}", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels(t_cats, fontsize=8.5)
    ax.set_ylim(0.45, 1.07)
    ax.set_ylabel("Zero-Shot Real-Data ROC-AUC")
    ax.set_title("D. Exp 4: ghibli Multi-Site Domain-Randomized 3D CNN TSTR", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Track 2C-1: GPU 3D CNN Automated MRI QC vs. ghibli Blind IQMs & Dual-Index (RTX 5080)", fontsize=13, fontweight="bold", y=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2C-1 GPU 3D CNN Automated MRI QC Benchmark")
    parser.add_argument("--out-dir", type=Path, default=BENCH_OUT / "11a_priority2c_3d_cnn_qc")
    parser.add_argument("--ref-out", type=Path, default=REF_OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(max(1, min(args.workers, 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Track 2C-1 3D CNN QC Benchmark | device={device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})", flush=True)

    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.out_dir / "tensor_cache_128"

    cohorts = load_cohorts(cache_dir, workers=args.workers)
    e12 = run_exp1_and_exp2(cohorts, device=device, epochs=args.epochs, batch_size=args.batch_size)
    e3 = run_exp3_abide_unseen_site(cohorts, device=device, epochs=args.epochs, batch_size=args.batch_size)
    e4 = run_exp4_domain_randomized_tstr(
        cohorts, out_dir=args.out_dir, device=device, workers=args.workers, epochs=args.epochs, batch_size=args.batch_size
    )

    results: dict[str, Any] = {
        "benchmark": "priority2c_3d_cnn_qc",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "volume_size": VOL_SIZE,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        **e12,
        "exp3_abide_17site_unseen_cv": e3,
        "exp4_domain_randomized_3d_cnn_tstr": e4,
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }

    fig_path = args.out_dir / "fig1_3d_cnn_qc_benchmark.png"
    plot_4panel_cnn_benchmark(results, fig_path)
    results["figure"] = str(fig_path)

    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    args.ref_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {args.ref_out} and {fig_path} ({results['total_elapsed_s']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
