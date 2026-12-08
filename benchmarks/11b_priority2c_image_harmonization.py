#!/usr/bin/env python3
"""Priority 2 / Track 2C-2: GPU 3D Image-Space Multi-Site Harmonization Audit (RTX 5080).

Trains a native-resolution 3D Residual U-Net image-space harmonizer on rigidly
co-registered paired traveling-subject ON-Harmony scans (16 train subjects x 5 source
scanners -> canonical Siemens OXF1PRI reference, 96^3 patch training + full-resolution
sliding-window inference on RTX 5080), then audits the harmonized 3D NIfTI volumes via:

  Part 1: Held-out ON-Harmony traveling subjects (4 unseen subjects x 6 scanners = 24 scans)
          - Pixel-space PSNR / SSIM / NRMSE vs. true same-subject OXF1PRI target
          - Blind ghibli 43-IQM & Q_abs multi-scanner Site eta^2 + sharpness (FWHM) audit
          - Official containerized SynthSeg 2.0 (freesurfer_7.4.1.sif) 99-ROI volume
            consistency vs. Feature-Space ComBat / BW-OT / Longitudinal BW-OT
  Part 2: Zero-shot unseen-vendor IXI (18 scans across 3 hospital vendors)
          - 3-vendor Site eta^2, Q_abs, and SynthSeg 2.0 anatomical volume drift (%)
  Part 3: Zero-shot Stage 3A real clinical lesions (12 scans: BTC tumor, WMH 2017, ARC stroke)
          - Ground-truth-mask lesion CNR retention ratio (checks for lesion erasure /
            contrast washout!) + SynthSeg 2.0 volume drift + Q_abs shift

Usage:
    uv run --no-sync python benchmarks/11b_priority2c_image_harmonization.py --workers 4 --epochs 45
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import matplotlib
import nibabel as nib
import nibabel.processing as nib_proc
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import Parallel, delayed
from monai.inferers import sliding_window_inference
from monai.networks.nets import UNet
from skimage.metrics import structural_similarity as ssim_fn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from ghibli.harmonization import (  # noqa: E402
    harmonize_bures_wasserstein_ot,
    harmonize_combat,
    harmonize_longitudinal_bw_ot,
)
from ghibli.io.orientation import canonicalize_to_ras  # noqa: E402
from ghibli.iqm import extract_structural_iqms, load_default_t1w_q_abs_model  # noqa: E402

DATA_ROOT = Path("/media/data/qc-studio/data")
BENCH_OUT = Path("benchmark_output")
REF_OUT = Path("benchmarks/references/priority2c_image_harmonization.json")
FS_SIF = DATA_ROOT / "nipoppy/containers/freesurfer_7.4.1.sif"
FS_LICENSE = DATA_ROOT / "license.txt"
REF_SITE = "OXF1PRI"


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


def _norm_p95(vol: np.ndarray) -> tuple[np.ndarray, float]:
    v = np.maximum(np.nan_to_num(vol.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    nz = v[v > 0]
    p95 = float(np.percentile(nz, 95.0)) if nz.size > 100 else 1.0
    p95 = max(p95, 1e-5)
    return np.clip(v / p95, 0.0, 2.5).astype(np.float32), p95


def _rigid_register_to_ref(moving_path: str, fixed_path: str, out_nii: str) -> str:
    """Rigidly register moving T1w -> fixed OXF1PRI T1w via SimpleITK (Mattes MI), cached."""
    out_p = Path(out_nii)
    if out_p.exists():
        return out_nii
    out_p.parent.mkdir(parents=True, exist_ok=True)
    if Path(moving_path).resolve() == Path(fixed_path).resolve():
        img = nib.load(fixed_path)
        data, aff, _ = canonicalize_to_ras(img)
        nib.save(nib.Nifti1Image(data.astype(np.float32), aff), str(out_p))
        return out_nii

    # Canonicalize both to RAS first so SITK operates in consistent orientation
    f_data, f_aff, _ = canonicalize_to_ras(nib.load(fixed_path))
    m_data, m_aff, _ = canonicalize_to_ras(nib.load(moving_path))
    tmp_f = out_p.with_name(out_p.stem.replace(".nii", "") + "_tmp_f.nii.gz")
    tmp_m = out_p.with_name(out_p.stem.replace(".nii", "") + "_tmp_m.nii.gz")
    nib.save(nib.Nifti1Image(f_data.astype(np.float32), f_aff), str(tmp_f))
    nib.save(nib.Nifti1Image(m_data.astype(np.float32), m_aff), str(tmp_m))

    fixed = sitk.ReadImage(str(tmp_f), sitk.sitkFloat32)
    moving = sitk.ReadImage(str(tmp_m), sitk.sitkFloat32)

    init_tx = sitk.CenteredTransformInitializer(
        fixed, moving, sitk.Euler3DTransform(), sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    reg = sitk.ImageRegistrationMethod()
    reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    reg.SetMetricSamplingStrategy(reg.RANDOM)
    reg.SetMetricSamplingPercentage(0.05, seed=42)
    reg.SetInterpolator(sitk.sitkLinear)
    reg.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.5, minStep=1e-3, numberOfIterations=80, relaxationFactor=0.5
    )
    reg.SetOptimizerScalesFromPhysicalShift()
    reg.SetShrinkFactorsPerLevel([4, 2])
    reg.SetSmoothingSigmasPerLevel([2.0, 1.0])
    reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
    reg.SetInitialTransform(init_tx, inPlace=False)
    try:
        final_tx = reg.Execute(fixed, moving)
    except Exception:
        final_tx = init_tx
    resampled = sitk.Resample(moving, fixed, final_tx, sitk.sitkLinear, 0.0, sitk.sitkFloat32)
    tmp_out = out_p.with_name(out_p.stem.replace(".nii", "") + "_tmp_out.nii.gz")
    sitk.WriteImage(resampled, str(tmp_out))
    tmp_out.replace(out_p)
    for fp in (tmp_f, tmp_m):
        if fp.exists():
            fp.unlink()
    return out_nii


class ResidualHarmonizerUNet3D(nn.Module):
    """3D Residual U-Net mapping source scanner appearance -> canonical OXF1PRI appearance."""

    def __init__(self) -> None:
        super().__init__()
        self.unet = UNet(
            spatial_dims=3,
            in_channels=1,
            out_channels=1,
            channels=(16, 32, 64, 128),
            strides=(2, 2, 2),
            num_res_units=2,
            norm="INSTANCE",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.clamp(x + self.unet(x), 0.0, 2.5)


def _grad3d_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    dx_p = pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]
    dx_t = target[:, :, 1:, :, :] - target[:, :, :-1, :, :]
    dy_p = pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]
    dy_t = target[:, :, :, 1:, :] - target[:, :, :, :-1, :]
    dz_p = pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]
    dz_t = target[:, :, :, :, 1:] - target[:, :, :, :, :-1]
    return (F.l1_loss(dx_p, dx_t) + F.l1_loss(dy_p, dy_t) + F.l1_loss(dz_p, dz_t)) / 3.0


def train_harmonizer(
    train_pairs: list[tuple[str, str]],
    ckpt_path: Path,
    device: torch.device,
    epochs: int = 45,
    patch_size: int = 96,
    patches_per_vol: int = 4,
    batch_size: int = 4,
) -> tuple[ResidualHarmonizerUNet3D, float]:
    model = ResidualHarmonizerUNet3D().to(device)
    if ckpt_path.exists():
        print(f"  Loading cached 3D Residual U-Net checkpoint -> {ckpt_path}", flush=True)
        model.load_state_dict(torch.load(str(ckpt_path), map_location=device, weights_only=True))
        return model, 0.0

    print(f"  Preloading {len(train_pairs)} co-registered ON-Harmony pairs into RAM (float16)...", flush=True)
    t0 = time.perf_counter()
    mem_pairs: list[tuple[np.ndarray, np.ndarray]] = []
    ref_cache: dict[str, np.ndarray] = {}
    for src_p, ref_p in train_pairs:
        if ref_p not in ref_cache:
            r_arr, _ = _norm_p95(np.asarray(nib.load(ref_p).get_fdata(dtype=np.float32), dtype=np.float32))
            ref_cache[ref_p] = r_arr.astype(np.float16)
        s_arr, _ = _norm_p95(np.asarray(nib.load(src_p).get_fdata(dtype=np.float32), dtype=np.float32))
        mem_pairs.append((s_arr.astype(np.float16), ref_cache[ref_p]))

    optimizer = torch.optim.AdamW(model.parameters(), lr=4e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    rng = np.random.default_rng(42)

    print(f"  Training 3D Residual U-Net ({epochs} epochs x {len(mem_pairs) * patches_per_vol} patches of {patch_size}^3)...", flush=True)
    model.train()
    for ep in range(1, epochs + 1):
        # Sample foreground-biased 96^3 patches per volume
        order = rng.permutation(len(mem_pairs))
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        ep_loss = 0.0
        n_steps = 0
        for idx in order:
            src_v, ref_v = mem_pairs[int(idx)]
            sx, sy, sz = src_v.shape
            for _ in range(patches_per_vol):
                # Bias toward central brain region (avoid empty air corners)
                x0 = int(rng.integers(max(0, sx // 8), max(1, sx - patch_size - sx // 8 + 1))) if sx > patch_size else 0
                y0 = int(rng.integers(max(0, sy // 8), max(1, sy - patch_size - sy // 8 + 1))) if sy > patch_size else 0
                z0 = int(rng.integers(max(0, sz // 8), max(1, sz - patch_size - sz // 8 + 1))) if sz > patch_size else 0
                px = src_v[x0 : x0 + patch_size, y0 : y0 + patch_size, z0 : z0 + patch_size].astype(np.float32)
                py = ref_v[x0 : x0 + patch_size, y0 : y0 + patch_size, z0 : z0 + patch_size].astype(np.float32)
                if px.shape != (patch_size, patch_size, patch_size):
                    pad = [(0, max(0, patch_size - px.shape[d])) for d in range(3)]
                    px = np.pad(px, pad)
                    py = np.pad(py, pad)
                if rng.random() < 0.5:
                    px = px[::-1, :, :].copy()
                    py = py[::-1, :, :].copy()
                xs.append(px[None, ...])
                ys.append(py[None, ...])
                if len(xs) == batch_size:
                    xb = torch.from_numpy(np.stack(xs, axis=0)).to(device)
                    yb = torch.from_numpy(np.stack(ys, axis=0)).to(device)
                    xs.clear()
                    ys.clear()
                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        pred = model(xb)
                        loss = F.l1_loss(pred, yb) + 0.35 * _grad3d_loss(pred, yb)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    ep_loss += float(loss.item())
                    n_steps += 1
        scheduler.step()
        if ep in (1, 15, 30, epochs):
            print(f"    [epoch {ep:2d}/{epochs}] loss={ep_loss / max(n_steps, 1):.4f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(ckpt_path))
    return model, time.perf_counter() - t0


@torch.no_grad()
def harmonize_volume_nifti(
    model: ResidualHarmonizerUNet3D,
    in_nii: Path,
    out_nii: Path,
    device: torch.device,
    patch_size: int = 96,
) -> Path:
    if out_nii.exists():
        return out_nii
    out_nii.parent.mkdir(parents=True, exist_ok=True)
    data, aff, _ = canonicalize_to_ras(nib.load(str(in_nii)))
    norm_v, p95 = _norm_p95(data)
    model.eval()
    x = torch.from_numpy(norm_v[None, None, ...]).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        pred = sliding_window_inference(
            x,
            roi_size=(patch_size, patch_size, patch_size),
            sw_batch_size=4,
            predictor=model,
            overlap=0.25,
            mode="gaussian",
        )
    out_arr = np.clip(pred.float().cpu().numpy()[0, 0], 0.0, 2.5) * 1000.0
    nib.save(nib.Nifti1Image(out_arr.astype(np.float32), aff), str(out_nii))
    return out_nii


def run_synthseg_batch(nifti_map: dict[str, Path], work_dir: Path, threads: int = 6) -> pd.DataFrame:
    """Run official containerized SynthSeg 2.0 (freesurfer_7.4.1.sif) in directory batch mode."""
    work_dir.mkdir(parents=True, exist_ok=True)
    vol_csv = work_dir / "vol.csv"
    qc_csv = work_dir / "qc.csv"
    if not (vol_csv.exists() and qc_csv.exists()):
        in_dir = work_dir / "inputs"
        seg_dir = work_dir / "segs"
        in_dir.mkdir(exist_ok=True)
        seg_dir.mkdir(exist_ok=True)
        for sid, src in nifti_map.items():
            dst = in_dir / f"{sid}.nii.gz"
            if not dst.exists():
                # Copy/canonicalize as .nii.gz inside work_dir so Apptainer sees it cleanly
                data, aff, _ = canonicalize_to_ras(nib.load(str(src)))
                nib.save(nib.Nifti1Image(data.astype(np.float32), aff), str(dst))
        cmd = [
            "apptainer",
            "exec",
            "--cleanenv",
            "-B",
            f"{work_dir.resolve()}:/work",
            "-B",
            f"{FS_LICENSE}:/usr/local/freesurfer/.license:ro",
            str(FS_SIF),
            "mri_synthseg",
            "--i",
            "/work/inputs",
            "--o",
            "/work/segs",
            "--vol",
            "/work/vol.csv",
            "--qc",
            "/work/qc.csv",
            "--robust",
            "--parc",
            "--cpu",
            "--threads",
            str(threads),
        ]
        print(f"  Running SynthSeg 2.0 on {len(nifti_map)} scans ({work_dir.name}, threads={threads})...", flush=True)
        t0 = time.perf_counter()
        subprocess.run(cmd, check=True)
        print(f"  SynthSeg 2.0 completed {len(nifti_map)} scans in {time.perf_counter() - t0:.1f}s.", flush=True)

    vdf = pd.read_csv(vol_csv)
    qdf = pd.read_csv(qc_csv)
    vdf["ss_id"] = vdf["subject"].astype(str).str.replace(".nii.gz", "", regex=False)
    qdf["ss_id"] = qdf["subject"].astype(str).str.replace(".nii.gz", "", regex=False)
    qc_num_cols = [c for c in qdf.columns if c not in ("subject", "ss_id")]
    qdf["ss_qc_mean"] = qdf[qc_num_cols].mean(axis=1)
    merged = vdf.merge(qdf[["ss_id", "ss_qc_mean"]], on="ss_id", how="left")
    merged["ss_cortex_ml"] = (merged["left cerebral cortex"] + merged["right cerebral cortex"]) / 1000.0
    merged["ss_hipp_ml"] = (merged["left hippocampus"] + merged["right hippocampus"]) / 1000.0
    merged["ss_wm_ml"] = (merged["left cerebral white matter"] + merged["right cerebral white matter"]) / 1000.0
    merged["ss_etiv_ml"] = merged["total intracranial"] / 1000.0
    return merged


def _extract_iqms_one(sid: str, nii_path: str) -> dict[str, Any]:
    data, _aff, zooms = canonicalize_to_ras(nib.load(nii_path))
    iqm = extract_structural_iqms(data, zooms)
    iqm["ss_id"] = sid
    return iqm


def _image_metrics(src_nii: Path, ref_nii: Path) -> dict[str, float]:
    a, _ = _norm_p95(np.asarray(nib.load(str(src_nii)).get_fdata(dtype=np.float32), dtype=np.float32))
    b, _ = _norm_p95(np.asarray(nib.load(str(ref_nii)).get_fdata(dtype=np.float32), dtype=np.float32))
    mask = b > 0.08
    diff = a[mask] - b[mask]
    mse = float(np.mean(diff**2))
    psnr = float(20.0 * np.log10(1.5 / max(np.sqrt(mse), 1e-6)))
    nrmse = float(np.sqrt(mse) / max(float(np.mean(b[mask])), 1e-6))
    # Central axial slice SSIM
    zc = b.shape[2] // 2
    ssim_val = float(ssim_fn(a[:, :, zc], b[:, :, zc], data_range=2.5))
    return {"psnr": round(psnr, 3), "ssim": round(ssim_val, 4), "nrmse": round(nrmse, 4)}


def _lesion_cnr(nii_path: Path, mask_path: Path) -> float:
    img = nib.load(str(nii_path))
    data, aff, _ = canonicalize_to_ras(img)
    m_img = nib.load(str(mask_path))
    m_res = nib_proc.resample_from_to(m_img, (data.shape[:3], aff), order=0)
    mask = np.asarray(m_res.get_fdata(), dtype=np.float32) > 0.5
    if int(mask.sum()) < 20:
        return float("nan")
    # Foreground non-lesion reference tissue (WM-like upper-half foreground)
    fg = (data > np.percentile(data[data > 0], 15.0)) & (~mask)
    if int(fg.sum()) < 100:
        return float("nan")
    wm_ref = fg & (data >= np.percentile(data[fg], 55.0))
    mu_les = float(np.mean(data[mask]))
    mu_wm = float(np.mean(data[wm_ref]))
    sd_wm = float(np.std(data[wm_ref])) + 1e-5
    return float(abs(mu_les - mu_wm) / sd_wm)


def _rf_site_auc(df: pd.DataFrame, cols: list[str], site_col: str) -> float:
    X = StandardScaler().fit_transform(df[cols].to_numpy(dtype=float))
    sites = df[site_col].astype(str).to_numpy()
    uniq, counts = np.unique(sites, return_counts=True)
    valid = uniq[counts >= 3]
    if len(valid) < 2:
        return float("nan")
    m = np.isin(sites, valid)
    Xv, sv = X[m], sites[m]
    s2i = {s: i for i, s in enumerate(valid)}
    y = np.array([s2i[s] for s in sv])
    n_sp = min(4, int(np.min(counts[counts >= 3])))
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=42)
    probs = np.zeros((len(Xv), len(valid)))
    for tr_i, te_i in skf.split(Xv, y):
        clf = RandomForestClassifier(n_estimators=120, max_depth=6, random_state=42).fit(Xv[tr_i], y[tr_i])
        probs[te_i] = clf.predict_proba(Xv[te_i])
    return round(float(roc_auc_score(y, probs, multi_class="ovr", average="macro")), 4)


def plot_4panel(
    res: dict[str, Any],
    vis_paths: dict[str, Path],
    out_png: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5), dpi=180)
    plt.subplots_adjust(hspace=0.35, wspace=0.25)

    # Panel A: Visual side-by-side (ON-Harmony GE -> 3D U-Net -> Target Siemens + Diff)
    ax = axes[0, 0]
    src_v, _ = _norm_p95(np.asarray(nib.load(str(vis_paths["onh_raw"])).get_fdata(dtype=np.float32)))
    hrm_v, _ = _norm_p95(np.asarray(nib.load(str(vis_paths["onh_harm"])).get_fdata(dtype=np.float32)))
    ref_v, _ = _norm_p95(np.asarray(nib.load(str(vis_paths["onh_ref"])).get_fdata(dtype=np.float32)))
    zc = ref_v.shape[2] // 2
    strip = np.concatenate(
        [np.rot90(src_v[:, :, zc]), np.rot90(hrm_v[:, :, zc]), np.rot90(ref_v[:, :, zc]), np.rot90(np.abs(hrm_v[:, :, zc] - src_v[:, :, zc]) * 3.0)],
        axis=1,
    )
    ax.imshow(strip, cmap="gray", vmin=0.0, vmax=1.5)
    ax.set_title("A. Held-Out ON-Harmony: GE Raw | 3D U-Net Harm | Siemens Target | 3×|Δ|", fontsize=10.5, fontweight="bold")
    ax.axis("off")

    # Panel B: Blind ghibli IQM & Q_abs Site eta^2 (Raw vs 3D U-Net on ON-Harmony & Unseen IXI)
    ax = axes[0, 1]
    p1 = res["part1_on_harmony_heldout"]["iqm_site_eta2"]
    p2 = res["part2_unseen_ixi_3vendor"]["iqm_site_eta2"]
    cats = ["ON-H\nCJV η²", "ON-H\nCNR η²", "ON-H\nQ_abs η²", "IXI\nCJV η²", "IXI\nQ_abs η²"]
    raw_e = [p1["raw"]["cjv"], p1["raw"]["cnr"], p1["raw"]["q_abs"], p2["raw"]["cjv"], p2["raw"]["q_abs"]]
    hrm_e = [p1["unet3d"]["cjv"], p1["unet3d"]["cnr"], p1["unet3d"]["q_abs"], p2["unet3d"]["cjv"], p2["unet3d"]["q_abs"]]
    x = np.arange(len(cats))
    ax.bar(x - 0.18, raw_e, width=0.35, label="Raw", color="#94a3b8")
    ax.bar(x + 0.18, hrm_e, width=0.35, label="3D U-Net Image-Space", color="#2563eb")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Scanner Site Variance η² (↓)")
    ax.set_title("B. Multi-Site IQM Leakage: Held-Out ON-Harmony vs. Unseen IXI", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel C: SynthSeg 2.0 99-ROI Site Removal & Cross-Scanner Volume CV (Image vs Feature Space)
    ax = axes[1, 0]
    ss_c = res["part1_on_harmony_heldout"]["synthseg_99roi_comparison"]
    m_names = ["Raw", "3D U-Net\n(Image)", "ComBat\n(Feature)", "BW-OT\n(Feature)", "Long. BW-OT\n(Feature)"]
    m_keys = ["Raw", "UNet3D_Image", "Feature_ComBat", "Feature_BW_OT", "Feature_Long_BW_OT"]
    cvs = [ss_c[k]["mean_within_subj_cv_pct"] for k in m_keys]
    aucs = [ss_c[k]["rf_site_auc"] for k in m_keys]
    x3 = np.arange(len(m_names))
    ax.bar(x3 - 0.18, [c / 5.0 for c in cvs], width=0.35, label="Within-Subj Vol CV (÷5%)", color="#0d9488")
    ax.bar(x3 + 0.18, aucs, width=0.35, label="99-ROI RF Site AUC (↓)", color="#f97316")
    for i, (cv_v, a_v) in enumerate(zip(cvs, aucs, strict=False)):
        ax.text(i - 0.18, cv_v / 5.0 + 0.02, f"{cv_v:.2f}%", ha="center", fontsize=7.5)
        ax.text(i + 0.18, a_v + 0.02, f"{a_v:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(x3)
    ax.set_xticklabels(m_names, fontsize=8)
    ax.set_ylim(0.0, 1.15)
    ax.set_title("C. Official SynthSeg 2.0: Image-Space 3D U-Net vs. Feature Harmonizers", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel D: Clinical Lesion CNR Retention & Visual Lesion Preservation
    ax = axes[1, 1]
    p3 = res["part3_unseen_lesion_preservation"]["by_pathology"]
    pathos = list(p3.keys())
    ret = [p3[k]["cnr_retention_ratio_median"] for k in pathos]
    drift = [p3[k]["synthseg_cortex_drift_pct"] for k in pathos]
    x4 = np.arange(len(pathos))
    b_r = ax.bar(x4, ret, color=["#7c3aed", "#dc2626", "#2563eb"][: len(pathos)], alpha=0.88)
    ax.axhline(1.0, color="black", ls="--", lw=1.0, label="Perfect 1.0× Lesion Contrast Preservation")
    for b, rv, dv in zip(b_r, ret, drift, strict=False):
        ax.text(b.get_x() + b.get_width() / 2, rv + 0.03, f"{rv:.2f}×\n(Cortex Δ{dv:.1f}%)", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x4)
    ax.set_xticklabels(pathos, fontsize=9)
    ax.set_ylim(0.0, max(1.4, max(ret) + 0.25))
    ax.set_ylabel("Lesion CNR Retention Ratio (Harm / Raw)")
    ax.set_title("D. Zero-Shot Clinical Lesion Preservation Audit (3D U-Net)", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    fig.suptitle("Track 2C-2: GPU 3D Image-Space Harmonization vs. Feature-Space OT & SynthSeg 2.0 (RTX 5080)", fontsize=13, fontweight="bold", y=0.98)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2C-2 GPU 3D Image-Space Multi-Site Harmonization Audit")
    parser.add_argument("--out-dir", type=Path, default=BENCH_OUT / "11b_priority2c_image_harmonization")
    parser.add_argument("--ref-out", type=Path, default=REF_OUT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--synthseg-threads", type=int, default=6)
    args = parser.parse_args()

    os.environ["OMP_NUM_THREADS"] = str(max(1, min(args.workers, 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Track 2C-2 GPU Image-Space Harmonization | device={device}", flush=True)
    t_all = time.perf_counter()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Stage rigidly co-registered ON-Harmony traveling-subject pairs (16 train / 4 held-out test)
    onh = pd.read_csv(BENCH_OUT / "03a_empirical_site_variance/on_harmony_T1w_iqms.tsv", sep="\t")
    # Pick 1 scan per (subject, site_id)
    onh_dedup = onh.sort_values("scan_id").drop_duplicates(subset=["subject", "site_id"], keep="first").reset_index(drop=True)
    all_subs = sorted(onh_dedup["subject"].unique().tolist())
    test_subs = all_subs[-4:]
    train_subs = all_subs[:-4]
    print(f"  ON-Harmony split: {len(train_subs)} train subjects, {len(test_subs)} held-out test subjects ({test_subs})", flush=True)

    reg_dir = args.out_dir / "reg_cache"
    reg_jobs: list[tuple[str, str, str]] = []
    ref_map = onh_dedup[onh_dedup["site_id"] == REF_SITE].set_index("subject")["nifti_path"].to_dict()
    reg_paths: dict[tuple[Any, str], Path] = {}
    for _, r in onh_dedup.iterrows():
        sub = r["subject"]
        site = str(r["site_id"])
        out_p = reg_dir / f"sub-{sub}_{site}_regToRef.nii.gz"
        reg_paths[(sub, site)] = out_p
        reg_jobs.append((str(r["nifti_path"]), str(ref_map[sub]), str(out_p)))

    t_reg = time.perf_counter()
    Parallel(n_jobs=args.workers, prefer="processes")(delayed(_rigid_register_to_ref)(*j) for j in reg_jobs)
    print(f"  Co-registered {len(reg_jobs)} ON-Harmony scans in {time.perf_counter() - t_reg:.1f}s.", flush=True)

    train_pairs = [
        (str(reg_paths[(sub, str(r["site_id"]))]), str(reg_paths[(sub, REF_SITE)]))
        for sub in train_subs
        for _, r in onh_dedup[(onh_dedup["subject"] == sub) & (onh_dedup["site_id"] != REF_SITE)].iterrows()
    ]
    ckpt_path = args.out_dir / "unet3d_onh_harmonizer.pt"
    model, train_s = train_harmonizer(train_pairs, ckpt_path, device=device, epochs=args.epochs)

    # 2. Harmonize held-out ON-Harmony (24 scans), unseen IXI (18 scans), and unseen Stage 3A lesions (12 scans)
    harm_dir = args.out_dir / "harmonized_niftis"
    ss_inputs: dict[str, Path] = {}
    iqm_jobs: list[tuple[str, str]] = []

    # Part 1: Held-out ON-Harmony
    onh_test = onh_dedup[onh_dedup["subject"].isin(test_subs)].reset_index(drop=True)
    onh_meta_rows: list[dict[str, Any]] = []
    pix_raw_list, pix_harm_list = [], []
    vis_paths: dict[str, Path] = {}
    for _, r in onh_test.iterrows():
        sub, site = r["subject"], str(r["site_id"])
        raw_p = reg_paths[(sub, site)]
        ref_p = reg_paths[(sub, REF_SITE)]
        h_p = harmonize_volume_nifti(model, raw_p, harm_dir / f"onh_{sub}_{site}_harm.nii.gz", device=device)
        if site != REF_SITE and ("onh_raw" not in vis_paths or site == "NOT3GEM"):
            vis_paths = {"onh_raw": raw_p, "onh_harm": h_p, "onh_ref": ref_p}
        if site != REF_SITE:
            pix_raw_list.append(_image_metrics(raw_p, ref_p))
            pix_harm_list.append(_image_metrics(h_p, ref_p))
        for dom, p_use in [("raw", raw_p), ("unet3d", h_p)]:
            sid = f"onh_{sub}_{site}_{dom}"
            ss_inputs[sid] = p_use
            iqm_jobs.append((sid, str(p_use)))
            onh_meta_rows.append({"ss_id": sid, "subject": str(sub), "site": site, "domain": dom})

    # Part 2: Unseen IXI 3-vendor (6 per vendor = 18 scans)
    ixi_all = pd.read_csv(BENCH_OUT / "09a_stage4_ixi_lifespan_covariates/ixi_features.tsv", sep="\t")
    ixi_sel = ixi_all.groupby("site", group_keys=False).head(6).reset_index(drop=True)
    ixi_meta_rows: list[dict[str, Any]] = []
    for idx_i, r in ixi_sel.iterrows():
        raw_p = Path(str(r["nifti_path"]))
        h_p = harmonize_volume_nifti(model, raw_p, harm_dir / f"ixi_{idx_i:02d}_harm.nii.gz", device=device)
        for dom, p_use in [("raw", raw_p), ("unet3d", h_p)]:
            sid = f"ixi_{idx_i:02d}_{dom}"
            ss_inputs[sid] = p_use
            iqm_jobs.append((sid, str(p_use)))
            ixi_meta_rows.append({"ss_id": sid, "scan_idx": idx_i, "site": str(r["site"]), "age": float(r["age"]), "domain": dom})

    # Part 3: Unseen Stage 3A real clinical lesions (4 BTC tumor + 4 WMH 2017 + 4 ARC stroke)
    les_specs: list[tuple[str, str, Path, Path]] = []
    btc_root = DATA_ROOT / "lesions/ds001226_btc_preop"
    for p_m in sorted((btc_root / "derivatives/tumor_masks").glob("sub-PAT*/anat/*_space_T1_label-tumor.nii"))[:4]:
        sub_s = p_m.parts[-3]
        t1_cands = list((btc_root / sub_s / "anat").glob("*_T1w.nii*"))
        if t1_cands:
            les_specs.append(("tumor", sub_s, t1_cands[0], p_m))
    wmh_root = DATA_ROOT / "lesions/wmh_2017/training/Utrecht"
    for sub_d in sorted(wmh_root.iterdir())[:4]:
        if (sub_d / "pre/T1.nii.gz").exists() and (sub_d / "wmh.nii.gz").exists():
            les_specs.append(("wmh", f"Utrecht_{sub_d.name}", sub_d / "pre/T1.nii.gz", sub_d / "wmh.nii.gz"))
    arc_root = DATA_ROOT / "lesions/ds004884_arc_stroke"
    for p_m in sorted((arc_root / "derivatives/lesion_masks").glob("sub-*/ses-*/anat/*lesion_mask.nii.gz")):
        if len([x for x in les_specs if x[0] == "stroke"]) >= 4:
            break
        sub_s, ses_s = p_m.parts[-4], p_m.parts[-3]
        t1_cands = list((arc_root / sub_s / ses_s / "anat").glob("*_T1w.nii.gz"))
        if t1_cands:
            les_specs.append(("stroke", f"{sub_s}_{ses_s}", t1_cands[0], p_m))

    les_meta_rows: list[dict[str, Any]] = []
    for idx_l, (patho, sub_s, raw_p, mask_p) in enumerate(les_specs):
        h_p = harmonize_volume_nifti(model, raw_p, harm_dir / f"les_{idx_l:02d}_{patho}_harm.nii.gz", device=device)
        cnr_raw = _lesion_cnr(raw_p, mask_p)
        cnr_harm = _lesion_cnr(h_p, mask_p)
        for dom, p_use, cnr_v in [("raw", raw_p, cnr_raw), ("unet3d", h_p, cnr_harm)]:
            sid = f"les_{idx_l:02d}_{patho}_{dom}"
            ss_inputs[sid] = p_use
            iqm_jobs.append((sid, str(p_use)))
            les_meta_rows.append({"ss_id": sid, "les_idx": idx_l, "pathology": patho, "subject": sub_s, "domain": dom, "lesion_cnr": cnr_v})

    # 3. Extract blind ghibli IQMs + Q_abs (4 CPU workers) & run Official SynthSeg 2.0
    print(f"  Extracting blind ghibli IQMs on {len(iqm_jobs)} raw + harmonized scans...", flush=True)
    iqm_cache = args.out_dir / "all_iqms.tsv"
    if iqm_cache.exists():
        iqm_df = pd.read_csv(iqm_cache, sep="\t")
    else:
        iqm_rows = Parallel(n_jobs=args.workers, prefer="processes")(delayed(_extract_iqms_one)(sid, p) for sid, p in iqm_jobs)
        iqm_df = pd.DataFrame(iqm_rows)
        iqm_df.to_csv(iqm_cache, sep="\t", index=False)

    q_model = load_default_t1w_q_abs_model()
    iqm_df["q_abs"] = q_model.predict_q_abs(iqm_df)

    ss_df = run_synthseg_batch(ss_inputs, args.out_dir / "synthseg_run", threads=args.synthseg_threads)
    ss_df = ss_df.drop(columns=["subject"], errors="ignore")
    roi_cols = [c for c in ss_df.columns if c.startswith(("left ", "right ", "ctx-", "3rd ", "4th ", "brain-stem", "csf")) and ss_df[c].notna().all()]

    # --- Aggregate Part 1: Held-Out ON-Harmony ---
    onh_m = pd.DataFrame(onh_meta_rows).merge(iqm_df, on="ss_id").merge(ss_df, on="ss_id")
    onh_iqm_eta2: dict[str, Any] = {}
    for dom in ("raw", "unet3d"):
        sub_d = onh_m[onh_m["domain"] == dom]
        onh_iqm_eta2[dom] = {
            k: round(_eta2(sub_d[k].to_numpy(dtype=float), sub_d["site"].to_numpy()), 4)
            for k in ("cjv", "cnr", "snr_total", "inu_range", "fwhm_avg", "q_abs")
        }
        onh_iqm_eta2[dom]["fwhm_avg_mean"] = round(float(sub_d["fwhm_avg"].mean()), 3)
        onh_iqm_eta2[dom]["q_abs_mean"] = round(float(sub_d["q_abs"].mean()), 2)

    # Compare SynthSeg 99-ROI consistency: Raw vs UNet3D vs Feature-Space (ComBat, BW-OT, Long BW-OT)
    onh_raw_ss = onh_m[onh_m["domain"] == "raw"].reset_index(drop=True)
    onh_unet_ss = onh_m[onh_m["domain"] == "unet3d"].reset_index(drop=True)
    ss_variants = {
        "Raw": onh_raw_ss,
        "UNet3D_Image": onh_unet_ss,
        "Feature_ComBat": harmonize_combat(onh_raw_ss, roi_cols, site_col="site"),
        "Feature_BW_OT": harmonize_bures_wasserstein_ot(onh_raw_ss, roi_cols, site_col="site", quantile_pre=False),
        "Feature_Long_BW_OT": harmonize_longitudinal_bw_ot(onh_raw_ss, roi_cols, site_col="site", subject_col="subject", quantile_pre=False),
    }
    ss_comp: dict[str, Any] = {}
    key_vols = ["left cerebral cortex", "right cerebral cortex", "left hippocampus", "right hippocampus", "left cerebral white matter", "right cerebral white matter"]
    for vname, vdf in ss_variants.items():
        cvs = []
        for _sub, g in vdf.groupby("subject"):
            for col in key_vols:
                mu = float(g[col].mean())
                sd = float(g[col].std(ddof=1))
                if mu > 1e-5:
                    cvs.append(100.0 * sd / mu)
        ss_comp[vname] = {
            "mean_within_subj_cv_pct": round(float(np.mean(cvs)), 3),
            "rf_site_auc": _rf_site_auc(vdf, roi_cols, site_col="site"),
        }

    # --- Aggregate Part 2: Unseen IXI 3-Vendor ---
    ixi_m = pd.DataFrame(ixi_meta_rows).merge(iqm_df, on="ss_id").merge(ss_df, on="ss_id")
    ixi_eta2: dict[str, Any] = {}
    for dom in ("raw", "unet3d"):
        sub_d = ixi_m[ixi_m["domain"] == dom]
        ixi_eta2[dom] = {
            k: round(_eta2(sub_d[k].to_numpy(dtype=float), sub_d["site"].to_numpy()), 4)
            for k in ("cjv", "cnr", "fwhm_avg", "q_abs")
        }
        ixi_eta2[dom]["q_abs_mean"] = round(float(sub_d["q_abs"].mean()), 2)
        ixi_eta2[dom]["fwhm_avg_mean"] = round(float(sub_d["fwhm_avg"].mean()), 3)
    ixi_r = ixi_m[ixi_m["domain"] == "raw"].set_index("scan_idx")
    ixi_h = ixi_m[ixi_m["domain"] == "unet3d"].set_index("scan_idx")
    ixi_drift = {
        col: round(float(np.mean(100.0 * np.abs(ixi_h[col] - ixi_r[col]) / np.maximum(ixi_r[col], 1e-5))), 3)
        for col in ("ss_cortex_ml", "ss_hipp_ml", "ss_wm_ml", "ss_etiv_ml")
    }

    # --- Aggregate Part 3: Unseen Clinical Lesion Preservation ---
    les_m = pd.DataFrame(les_meta_rows).merge(iqm_df, on="ss_id").merge(ss_df, on="ss_id")
    les_by_p: dict[str, Any] = {}
    for patho in sorted(les_m["pathology"].unique()):
        lr = les_m[(les_m["pathology"] == patho) & (les_m["domain"] == "raw")].set_index("les_idx")
        lh = les_m[(les_m["pathology"] == patho) & (les_m["domain"] == "unet3d")].set_index("les_idx")
        ratios = (lh["lesion_cnr"] / np.maximum(lr["lesion_cnr"], 1e-5)).to_numpy(dtype=float)
        cdrift = (100.0 * np.abs(lh["ss_cortex_ml"] - lr["ss_cortex_ml"]) / np.maximum(lr["ss_cortex_ml"], 1e-5)).to_numpy(dtype=float)
        les_by_p[str(patho)] = {
            "n_scans": int(len(lr)),
            "raw_cnr_median": round(float(np.nanmedian(lr["lesion_cnr"])), 3),
            "harm_cnr_median": round(float(np.nanmedian(lh["lesion_cnr"])), 3),
            "cnr_retention_ratio_median": round(float(np.nanmedian(ratios)), 4),
            "synthseg_cortex_drift_pct": round(float(np.nanmean(cdrift)), 3),
            "q_abs_raw_mean": round(float(lr["q_abs"].mean()), 2),
            "q_abs_harm_mean": round(float(lh["q_abs"].mean()), 2),
        }

    results: dict[str, Any] = {
        "benchmark": "priority2c_image_harmonization",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "n_train_pairs": len(train_pairs),
        "epochs": args.epochs,
        "train_elapsed_s": round(train_s, 1),
        "part1_on_harmony_heldout": {
            "n_subjects": len(test_subs),
            "n_scans": int(len(onh_test)),
            "pixel_fidelity_vs_oxf1pri": {
                "raw": {k: round(float(np.mean([d[k] for d in pix_raw_list])), 4) for k in ("psnr", "ssim", "nrmse")},
                "unet3d": {k: round(float(np.mean([d[k] for d in pix_harm_list])), 4) for k in ("psnr", "ssim", "nrmse")},
            },
            "iqm_site_eta2": onh_iqm_eta2,
            "synthseg_99roi_comparison": ss_comp,
        },
        "part2_unseen_ixi_3vendor": {
            "n_scans": int(len(ixi_sel)),
            "iqm_site_eta2": ixi_eta2,
            "synthseg_abs_vol_drift_pct": ixi_drift,
        },
        "part3_unseen_lesion_preservation": {
            "n_scans": int(len(les_specs)),
            "by_pathology": les_by_p,
        },
        "total_elapsed_s": round(time.perf_counter() - t_all, 1),
    }

    fig_path = args.out_dir / "fig1_image_harmonization_audit.png"
    plot_4panel(results, vis_paths, fig_path)
    results["figure"] = str(fig_path)

    args.ref_out.parent.mkdir(parents=True, exist_ok=True)
    args.ref_out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved {args.ref_out} and {fig_path} ({results['total_elapsed_s']:.1f}s)", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
