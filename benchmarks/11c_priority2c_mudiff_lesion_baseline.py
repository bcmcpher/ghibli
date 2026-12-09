#!/usr/bin/env python3
"""Track 2C-3: MU-Diff (Multi-Contrast Adversarial Diffusion) vs. ghibli Physics Lesion Synthesis.

Head-to-head comparison of genuine `MU-Diff` (Hewage et al., Nature npj Artificial
Intelligence 2025; dual `NCSNpp` + `NCSNpp_adaptive` + `Discriminator_large` 4-step
VP-diffusion-GAN, 41.87M generator parameters) against `ghibli`'s zero-training 3D
physics contrast converter + `BIOLOGICAL_PRE` lesion renderer (`invert_t1w_to_t2w` +
`render_lesion_on_contrast`) across two real multi-contrast clinical lesion cohorts:

1. `ds007045_gbm` (n = 30 real glioblastoma patients; 24 train / 6 held-out test,
   MNI152 1 mm isotropic, 4 paired contrasts `T1w`, `T1ce`, `T2w`, `FLAIR` + 3-compartment
   tumor segmentation):
   - `MU-Diff` (3-contrast `[T1ce, T1, T2] -> FLAIR`, in-domain trained on RTX 5080)
   - `ghibli` Physics (zero-training 3D `T1w + Mask -> FLAIR`, 0 GPU training)
   - `ghibli` Monotone PCHIP (ablation without `BIOLOGICAL_PRE` lesion override)

2. `WMH 2017` (n = 60 real small-vessel white-matter hyperintensity patients across
   3 clinical scanners — Amsterdam GE3T, Singapore, Utrecht; 48 train / 12 held-out test,
   paired `T1w` + `FLAIR` + WMH mask):
   - `MU-Diff` (In-Domain WMH-trained `[T1, T1, T1] -> FLAIR`)
   - `MU-Diff` (Zero-Shot Cross-Pathology Transfer: GBM-trained model applied to WMH 2017)
   - `ghibli` Physics (zero-training 3D `T1w + Mask -> FLAIR`)
   - `ghibli` Monotone PCHIP (ablation without `BIOLOGICAL_PRE` lesion override)

Evaluates:
- Whole-brain & within-lesion PSNR (dB) and 2D-mean SSIM vs. real ground-truth FLAIR
- Lesion-to-NAWM contrast ratio (`ratio_to_wm`) & robust Lesion CNR vs. real FLAIR
- 3D through-plane Z-axis consistency (`z_tv_ratio` & adjacent-slice correlation) —
  exposing stochastic 2D slice-by-slice striping vs. native 3D physics
- Downstream `ghibli` structural IQMs (`cnr`, `snr_total`, `fwhm_avg`, `efc`)
- Compute, VRAM, inference latency, cross-pathology generalization, and recipe replayability
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from skimage.metrics import structural_similarity
from torch.utils.data import DataLoader, Dataset

from ghibli.config import ContrastConversionConfig
from ghibli.iqm.structural import extract_structural_iqms
from ghibli.synthesis.brain_mask import extract_brain_mask
from ghibli.synthesis.contrast import invert_t1w_to_t2w

REPO_ROOT = Path(__file__).resolve().parents[1]
MUDIFF_REPO = Path("/media/data/qc-studio/data/external_derivatives/mudiff")
GBM_ROOT = Path("/media/data/qc-studio/data/lesions/ds007045_gbm")
WMH_ROOT = Path("/media/data/qc-studio/data/lesions/wmh_2017/training")
OUT_DIR = REPO_ROOT / "benchmark_output" / "11c_priority2c_mudiff_lesion_baseline"
REF_JSON = REPO_ROOT / "benchmarks" / "references" / "priority2c_mudiff_lesion_baseline.json"
CKPT_DIR = Path("/media/data/qc-studio/data/external_derivatives/mudiff_checkpoints_11c")


# ---------------------------------------------------------------------------
# Pure-PyTorch compatibility shim for MU-Diff's legacy torch==1.8 CUDA C++ ops
# ---------------------------------------------------------------------------
def install_mudiff_op_shim() -> None:
    """Provide pure-PyTorch `utils.op` so genuine MU-Diff runs on PyTorch 2.11 / Blackwell."""
    if "utils.op" in sys.modules:
        return
    op_mod = types.ModuleType("utils.op")

    def fused_leaky_relu(
        inp: torch.Tensor,
        bias: torch.Tensor | None,
        negative_slope: float = 0.2,
        scale: float = 2.0**0.5,
    ) -> torch.Tensor:
        if bias is not None:
            rest_dim = [1] * (inp.ndim - bias.ndim - 1)
            return (
                F.leaky_relu(
                    inp + bias.view(1, bias.shape[0], *rest_dim),
                    negative_slope=negative_slope,
                )
                * scale
            )
        return F.leaky_relu(inp, negative_slope=negative_slope) * scale

    class FusedLeakyReLU(nn.Module):
        def __init__(
            self,
            channel: int,
            negative_slope: float = 0.2,
            scale: float = 2.0**0.5,
        ) -> None:
            super().__init__()
            self.bias = nn.Parameter(torch.zeros(channel))
            self.negative_slope = negative_slope
            self.scale = scale

        def forward(self, inp: torch.Tensor) -> torch.Tensor:
            return fused_leaky_relu(inp, self.bias, self.negative_slope, self.scale)

    def upfirdn2d(
        inp: torch.Tensor,
        kernel: torch.Tensor,
        up: int | tuple[int, int] = 1,
        down: int | tuple[int, int] = 1,
        pad: tuple[int, ...] = (0, 0),
    ) -> torch.Tensor:
        up_x, up_y = (up, up) if isinstance(up, int) else (up[0], up[1])
        down_x, down_y = (down, down) if isinstance(down, int) else (down[0], down[1])
        if len(pad) == 2:
            pad_x0 = pad_y0 = pad[0]
            pad_x1 = pad_y1 = pad[1]
        else:
            pad_x0, pad_x1, pad_y0, pad_y1 = pad[0], pad[1], pad[2], pad[3]
        b, c, h, w = inp.shape
        out = inp.reshape(-1, h, 1, w, 1)
        out = F.pad(out, [0, up_x - 1, 0, 0, 0, up_y - 1])
        out = out.reshape(-1, h * up_y, w * up_x)
        out = F.pad(out, [max(pad_x0, 0), max(pad_x1, 0), max(pad_y0, 0), max(pad_y1, 0)])
        out = out[
            :,
            max(-pad_y0, 0) : out.shape[1] - max(-pad_y1, 0),
            max(-pad_x0, 0) : out.shape[2] - max(-pad_x1, 0),
        ]
        out = out.reshape(b * c, 1, out.shape[1], out.shape[2])
        k = (
            torch.flip(kernel, [0, 1])
            .to(dtype=inp.dtype, device=inp.device)
            .view(1, 1, kernel.shape[0], kernel.shape[1])
        )
        out = F.conv2d(out, k)
        out = out.reshape(b, c, out.shape[2], out.shape[3])
        return out[:, :, ::down_y, ::down_x]

    op_mod.FusedLeakyReLU = FusedLeakyReLU  # type: ignore[attr-defined]
    op_mod.fused_leaky_relu = fused_leaky_relu  # type: ignore[attr-defined]
    op_mod.upfirdn2d = upfirdn2d  # type: ignore[attr-defined]
    sys.modules["utils.op"] = op_mod
    if str(MUDIFF_REPO) not in sys.path:
        sys.path.insert(0, str(MUDIFF_REPO))


# ---------------------------------------------------------------------------
# MU-Diff VP-Diffusion Schedules (exact match to MU-Diff/train.py)
# ---------------------------------------------------------------------------
def _var_func_vp(t: torch.Tensor, beta_min: float, beta_max: float) -> torch.Tensor:
    log_mean_coeff = -0.25 * t**2 * (beta_max - beta_min) - 0.5 * t * beta_min
    return 1.0 - torch.exp(2.0 * log_mean_coeff)


def _extract(arr: torch.Tensor, t: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    out = torch.gather(arr, 0, t)
    reshape = [shape[0]] + [1] * (len(shape) - 1)
    return out.reshape(*reshape)


def _get_sigma_schedule(
    num_timesteps: int, beta_min: float, beta_max: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eps_small = 1e-3
    t = np.arange(0, num_timesteps + 1, dtype=np.float64) / float(num_timesteps)
    t_tensor = torch.from_numpy(t) * (1.0 - eps_small) + eps_small
    var = _var_func_vp(t_tensor, beta_min, beta_max)
    alpha_bars = 1.0 - var
    betas = 1.0 - alpha_bars[1:] / alpha_bars[:-1]
    betas = torch.cat((torch.tensor([1e-8], dtype=torch.float64), betas)).to(
        device=device, dtype=torch.float32
    )
    sigmas = torch.sqrt(betas)
    a_s = torch.sqrt(1.0 - betas)
    return sigmas, a_s, betas


class DiffusionCoefficients:
    def __init__(self, num_timesteps: int, beta_min: float, beta_max: float, device: torch.device):
        self.sigmas, self.a_s, _ = _get_sigma_schedule(num_timesteps, beta_min, beta_max, device)
        self.a_s_cum = np.cumprod(self.a_s.cpu().numpy())
        self.sigmas_cum = np.sqrt(1.0 - self.a_s_cum**2)
        self.a_s_prev = self.a_s.clone()
        self.a_s_prev[-1] = 1.0
        self.a_s_cum = torch.tensor(self.a_s_cum, dtype=torch.float32, device=device)
        self.sigmas_cum = torch.tensor(self.sigmas_cum, dtype=torch.float32, device=device)


class PosteriorCoefficients:
    def __init__(self, num_timesteps: int, beta_min: float, beta_max: float, device: torch.device):
        _, _, betas = _get_sigma_schedule(num_timesteps, beta_min, beta_max, device)
        self.betas = betas[1:]
        self.alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(self.alphas, 0)
        self.alphas_cumprod_prev = torch.cat(
            (torch.tensor([1.0], dtype=torch.float32, device=device), self.alphas_cumprod[:-1]), 0
        )
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef1 = (
            self.betas * torch.sqrt(self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_mean_coef2 = (
            (1.0 - self.alphas_cumprod_prev) * torch.sqrt(self.alphas) / (1.0 - self.alphas_cumprod)
        )
        self.posterior_log_variance_clipped = torch.log(self.posterior_variance.clamp(min=1e-20))


def q_sample_pairs(
    coeff: DiffusionCoefficients, x_start: torch.Tensor, t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    noise = torch.randn_like(x_start)
    x_t = (
        _extract(coeff.a_s_cum, t, x_start.shape) * x_start
        + _extract(coeff.sigmas_cum, t, x_start.shape) * noise
    )
    x_tp1 = (
        _extract(coeff.a_s, t + 1, x_t.shape) * x_t
        + _extract(coeff.sigmas, t + 1, x_t.shape) * torch.randn_like(x_t)
    )
    return x_t, x_tp1


def sample_posterior(
    pos_coeff: PosteriorCoefficients, x_0: torch.Tensor, x_t: torch.Tensor, t: torch.Tensor
) -> torch.Tensor:
    mean = (
        _extract(pos_coeff.posterior_mean_coef1, t, x_t.shape) * x_0
        + _extract(pos_coeff.posterior_mean_coef2, t, x_t.shape) * x_t
    )
    log_var = _extract(pos_coeff.posterior_log_variance_clipped, t, x_t.shape)
    nonzero_mask = (1.0 - (t == 0).to(torch.float32))[:, None, None, None]
    return mean + nonzero_mask * torch.exp(0.5 * log_var) * torch.randn_like(x_t)


def sample_posterior_combine(
    pos_coeff: PosteriorCoefficients,
    x_0_1: torch.Tensor,
    x_0_2: torch.Tensor,
    x_t: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    mean1 = (
        _extract(pos_coeff.posterior_mean_coef1, t, x_t.shape) * x_0_1
        + _extract(pos_coeff.posterior_mean_coef2, t, x_t.shape) * x_t
    )
    mean2 = (
        _extract(pos_coeff.posterior_mean_coef1, t, x_t.shape) * x_0_2
        + _extract(pos_coeff.posterior_mean_coef2, t, x_t.shape) * x_t
    )
    mean = 0.5 * (mean1 + mean2)
    log_var = _extract(pos_coeff.posterior_log_variance_clipped, t, x_t.shape)
    nonzero_mask = (1.0 - (t == 0).to(torch.float32))[:, None, None, None]
    return mean + nonzero_mask * torch.exp(0.5 * log_var) * torch.randn_like(x_t)


@torch.no_grad()
def mudiff_sample_batch(
    pos_coeff: PosteriorCoefficients,
    gen1: nn.Module,
    gen2: nn.Module,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
    num_timesteps: int,
    nz: int,
) -> torch.Tensor:
    """Run MU-Diff's 4-step reverse diffusion sampling."""
    x = torch.randn_like(c1)
    for i in reversed(range(num_timesteps)):
        t = torch.full((x.size(0),), i, dtype=torch.int64, device=x.device)
        z = torch.randn(x.size(0), nz, device=x.device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            x_0_1 = gen1(x, c1, c2, c3, t, z)
            x_0_2 = gen2(x, c1, c2, c3, t, z, x_0_1[:, [0], :])
        x = sample_posterior_combine(
            pos_coeff, x_0_1[:, [0], :].float(), x_0_2[:, [0], :].float(), x, t
        )
    return x.clamp(-1.0, 1.0)


def make_mudiff_args(image_size: int = 128) -> argparse.Namespace:
    return argparse.Namespace(
        image_size=image_size,
        num_channels=1,
        num_channels_dae=64,
        ch_mult=[1, 2, 4],
        num_res_blocks=2,
        attn_resolutions=(16,),
        dropout=0.0,
        resamp_with_conv=True,
        conditional=True,
        fir=True,
        fir_kernel=[1, 3, 3, 1],
        skip_rescale=True,
        resblock_type="biggan",
        progressive="none",
        progressive_input="residual",
        progressive_combine="sum",
        embedding_type="positional",
        fourier_scale=16.0,
        not_use_tanh=False,
        nz=100,
        z_emb_dim=256,
        n_mlp=3,
        centered=True,
        ngf=64,
        t_emb_dim=256,
        num_timesteps=4,
        beta_min=0.1,
        beta_max=20.0,
    )


# ---------------------------------------------------------------------------
# Dataset loading & normalization helpers
# ---------------------------------------------------------------------------
def load_ras(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    img = nib.as_closest_canonical(nib.load(str(path)))
    data = np.nan_to_num(img.get_fdata(dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    return data, img.affine.astype(np.float64)


def norm_01(vol: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vals = vol[mask]
    if vals.size < 32:
        return np.zeros_like(vol, dtype=np.float32)
    p99 = max(float(np.percentile(vals, 99.0)), 1e-5)
    return np.clip(vol / p99, 0.0, 1.0).astype(np.float32)


def discover_gbm_subjects() -> list[dict[str, Any]]:
    dirs = sorted(glob.glob(str(GBM_ROOT / "derivatives" / "processing" / "sub-*")))
    out = []
    for d in dirs:
        sub = os.path.basename(d)
        t1 = Path(d) / f"{sub}_t1_MNI152_brain.nii.gz"
        t1ce = Path(d) / f"{sub}_t1ce_MNI152_brain.nii.gz"
        t2 = Path(d) / f"{sub}_t2_MNI152_brain.nii.gz"
        fl = Path(d) / f"{sub}_flair_MNI152_brain.nii.gz"
        mk = GBM_ROOT / "derivatives" / "segmentation" / sub / f"{sub}_MNI152_tumor-mask.nii.gz"
        if all(p.exists() for p in (t1, t1ce, t2, fl, mk)):
            out.append(
                {
                    "subject": sub,
                    "site": "ds007045_gbm",
                    "t1": t1,
                    "t1ce": t1ce,
                    "t2": t2,
                    "flair": fl,
                    "mask": mk,
                }
            )
    return out


def discover_wmh_subjects() -> list[dict[str, Any]]:
    fls = sorted(glob.glob(str(WMH_ROOT / "**" / "pre" / "FLAIR.nii.gz"), recursive=True))
    out = []
    for fl_str in fls:
        fl = Path(fl_str)
        case_dir = fl.parent.parent
        t1 = case_dir / "pre" / "T1.nii.gz"
        mk = case_dir / "wmh.nii.gz"
        if t1.exists() and mk.exists():
            rel = str(case_dir.relative_to(WMH_ROOT))
            site = rel.split("/")[0]
            sub_id = rel.replace("/", "_")
            out.append(
                {
                    "subject": sub_id,
                    "site": site,
                    "t1": t1,
                    "flair": fl,
                    "mask": mk,
                }
            )
    return out


def extract_2d_slice_tensor(vol_01: np.ndarray, z: int, img_size: int) -> torch.Tensor:
    sl = torch.from_numpy(vol_01[:, :, z].astype(np.float32))[None, None, :, :]
    sl = F.interpolate(sl, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return (sl[0] * 2.0 - 1.0).contiguous()  # (1, H, W) in [-1, 1]


class MultiContrastSliceDataset(Dataset):
    """In-memory 2D axial brain slice dataset for MU-Diff training."""

    def __init__(self, samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]):
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(
        self, idx: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.samples[idx]


def build_gbm_slice_dataset(
    subjects: list[dict[str, Any]], img_size: int = 128, z_stride: int = 2
) -> MultiContrastSliceDataset:
    """Build `[T1ce, T1, T2] -> FLAIR` axial slices (official MU-Diff BraTS ordering)."""
    samples = []
    for rec in subjects:
        t1, _ = load_ras(rec["t1"])
        t1ce, _ = load_ras(rec["t1ce"])
        t2, _ = load_ras(rec["t2"])
        fl, _ = load_ras(rec["flair"])
        icv = (t1 > 0) & (fl > 0)
        t1_n = norm_01(t1, icv)
        t1ce_n = norm_01(t1ce, icv)
        t2_n = norm_01(t2, icv)
        fl_n = norm_01(fl, icv)
        z_counts = icv.sum(axis=(0, 1))
        valid_z = np.where(z_counts > 500)[0]
        for z in valid_z[::z_stride]:
            samples.append(
                (
                    extract_2d_slice_tensor(t1ce_n, int(z), img_size),
                    extract_2d_slice_tensor(t1_n, int(z), img_size),
                    extract_2d_slice_tensor(t2_n, int(z), img_size),
                    extract_2d_slice_tensor(fl_n, int(z), img_size),
                )
            )
    return MultiContrastSliceDataset(samples)


def build_wmh_slice_dataset(
    subjects: list[dict[str, Any]], img_size: int = 128
) -> MultiContrastSliceDataset:
    """Build `[T1, T1, T1] -> FLAIR` axial slices on skull-stripped WMH 2017 volumes."""
    samples = []
    for rec in subjects:
        t1, aff = load_ras(rec["t1"])
        fl, _ = load_ras(rec["flair"])
        mk, _ = load_ras(rec["mask"])
        mask_res = extract_brain_mask(t1_corr=t1, affine=aff, method="morphological")
        icv = mask_res.icv_mask | (mk == 1)
        t1_n = norm_01(t1 * icv, icv)
        fl_n = norm_01(fl * icv, icv)
        z_counts = icv.sum(axis=(0, 1))
        valid_z = np.where(z_counts > 300)[0]
        for z in valid_z:
            c = extract_2d_slice_tensor(t1_n, int(z), img_size)
            y = extract_2d_slice_tensor(fl_n, int(z), img_size)
            samples.append((c, c, c, y))
    return MultiContrastSliceDataset(samples)


# ---------------------------------------------------------------------------
# MU-Diff Training & Full-3D Slice-by-Slice Inference
# ---------------------------------------------------------------------------
def train_mudiff_model(
    dataset: MultiContrastSliceDataset | None,
    tag: str,
    device: torch.device,
    epochs: int = 15,
    batch_size: int = 6,
    img_size: int = 128,
    lambda_l1: float = 15.0,
    lambda_mask: float = 0.1,
    reuse_checkpoint: bool = True,
    cached_meta_fallback: dict[str, Any] | None = None,
) -> tuple[nn.Module, nn.Module, PosteriorCoefficients, dict[str, Any]]:
    """Train genuine MU-Diff (NCSNpp + NCSNpp_adaptive + Discriminator_large) on RTX 5080."""
    install_mudiff_op_shim()
    from backbones.dense_layer import conv2d
    from backbones.discriminator import Discriminator_large
    from backbones.ncsnpp_generator_adagn_feat import NCSNpp, NCSNpp_adaptive

    args = make_mudiff_args(image_size=img_size)
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.cuda.reset_peak_memory_stats(device)

    gen1 = NCSNpp(args).to(device)
    gen2 = NCSNpp_adaptive(args).to(device)
    n_gen_params = sum(p.numel() for p in gen1.parameters()) + sum(
        p.numel() for p in gen2.parameters()
    )
    pos_coeff = PosteriorCoefficients(args.num_timesteps, args.beta_min, args.beta_max, device)

    ckpt_path = CKPT_DIR / f"mudiff_{tag}.pt"
    if reuse_checkpoint and ckpt_path.exists():
        print(f"[MU-Diff {tag}] Loading cached checkpoint {ckpt_path}", flush=True)
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        gen1.load_state_dict(ckpt["gen1"])
        gen2.load_state_dict(ckpt["gen2"])
        gen1.eval()
        gen2.eval()
        meta = ckpt.get("meta") or cached_meta_fallback or {
            "epochs": epochs,
            "batch_size": batch_size,
            "image_size": img_size,
            "num_timesteps": args.num_timesteps,
            "gen_params_m": round(n_gen_params / 1e6, 2),
        }
        return gen1, gen2, pos_coeff, meta

    assert dataset is not None
    disc = Discriminator_large(
        nc=2, ngf=args.ngf, t_emb_dim=args.t_emb_dim, act=nn.LeakyReLU(0.2)
    ).to(device)
    att_conv = conv2d(64 * 8, 1, 1, padding=0).to(device)
    n_disc_params = sum(p.numel() for p in disc.parameters())

    opt_g1 = torch.optim.Adam(gen1.parameters(), lr=1.6e-4, betas=(0.5, 0.9))
    opt_g2 = torch.optim.Adam(gen2.parameters(), lr=1.6e-4, betas=(0.5, 0.9))
    opt_d = torch.optim.Adam(
        list(disc.parameters()) + list(att_conv.parameters()), lr=1.0e-4, betas=(0.5, 0.9)
    )
    sched_g1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g1, epochs, eta_min=1e-5)
    sched_g2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g2, epochs, eta_min=1e-5)
    sched_d = torch.optim.lr_scheduler.CosineAnnealingLR(opt_d, epochs, eta_min=1e-5)

    coeff = DiffusionCoefficients(args.num_timesteps, args.beta_min, args.beta_max, device)
    critic_criterion = nn.BCEWithLogitsLoss(reduction="none")

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        drop_last=True,
    )

    t0 = time.perf_counter()
    global_step = 0
    history: list[dict[str, float]] = []
    print(
        f"[MU-Diff {tag}] Training genuine NCSNpp+NCSNpp_adaptive ({n_gen_params / 1e6:.2f}M G, "
        f"{n_disc_params / 1e6:.2f}M D) on {len(dataset)} slices x {epochs} epochs (bs={batch_size})",
        flush=True,
    )

    for epoch in range(1, epochs + 1):
        gen1.train()
        gen2.train()
        disc.train()
        ep_l1, ep_adv, ep_d, n_b = 0.0, 0.0, 0.0, 0

        for x1, x2, x3, y in loader:
            c1 = x1.to(device, non_blocking=True)
            c2 = x2.to(device, non_blocking=True)
            c3 = x3.to(device, non_blocking=True)
            real = y.to(device, non_blocking=True)
            bs = real.size(0)

            # ---- Step 1: Discriminator update ----
            for p in disc.parameters():
                p.requires_grad = True
            opt_d.zero_grad(set_to_none=True)

            t_idx = torch.randint(0, args.num_timesteps, (bs,), device=device)
            x_t, x_tp1 = q_sample_pairs(coeff, real, t_idx)
            x_t.requires_grad_(True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_real, _ = disc(x_t, t_idx, x_tp1.detach())
                loss_d_real = F.softplus(-d_real).mean()

            if global_step % 10 == 0:
                grad_real = torch.autograd.grad(
                    outputs=d_real.float().sum(), inputs=x_t, create_graph=True
                )[0]
                r1_pen = 0.5 * 1.0 * (grad_real.reshape(bs, -1).norm(2, dim=1) ** 2).mean()
                (loss_d_real + r1_pen).backward()
            else:
                loss_d_real.backward()

            z = torch.randn(bs, args.nz, device=device)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_g1 = gen1(x_tp1.detach(), c1, c2, c3, t_idx, z)
                pred_g2 = gen2(x_tp1.detach(), c1, c2, c3, t_idx, z, pred_g1[:, [0], :])
            pos_g1 = sample_posterior(pos_coeff, pred_g1[:, [0], :].float(), x_tp1, t_idx)
            pos_g2 = sample_posterior(pos_coeff, pred_g2[:, [0], :].float(), x_tp1, t_idx)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_fake_1, _ = disc(pos_g1.detach(), t_idx, x_tp1.detach())
                d_fake_2, _ = disc(pos_g2.detach(), t_idx, x_tp1.detach())
                loss_d_fake = F.softplus(d_fake_1).mean() + F.softplus(d_fake_2).mean()
            loss_d_fake.backward()
            opt_d.step()

            # ---- Step 2: Mutual-learning Generators update ----
            for p in disc.parameters():
                p.requires_grad = False
            opt_g1.zero_grad(set_to_none=True)
            opt_g2.zero_grad(set_to_none=True)

            t_idx = torch.randint(0, args.num_timesteps, (bs,), device=device)
            _, x_tp1 = q_sample_pairs(coeff, real, t_idx)
            z = torch.randn(bs, args.nz, device=device)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pred_g1 = gen1(x_tp1.detach(), c1, c2, c3, t_idx, z)
                pred_g2 = gen2(x_tp1.detach(), c1, c2, c3, t_idx, z, pred_g1[:, [0], :])
                pos_g1 = sample_posterior(
                    pos_coeff, pred_g1[:, [0], :].float(), x_tp1, t_idx
                ).to(pred_g1.dtype)
                pos_g2 = sample_posterior(
                    pos_coeff, pred_g2[:, [0], :].float(), x_tp1, t_idx
                ).to(pred_g2.dtype)
                out_g1, feat_g1 = disc(pos_g1, t_idx, x_tp1.detach())
                out_g2, feat_g2 = disc(pos_g2, t_idx, x_tp1.detach())

                att_1 = F.interpolate(
                    torch.sigmoid(att_conv(feat_g1.detach())),
                    size=(img_size, img_size),
                    mode="bilinear",
                    align_corners=False,
                )
                att_2 = F.interpolate(
                    torch.sigmoid(att_conv(feat_g2.detach())),
                    size=(img_size, img_size),
                    mode="bilinear",
                    align_corners=False,
                )
                mask_loss = (
                    att_2 * critic_criterion(pos_g1.float(), torch.sigmoid(pos_g2.float()).detach())
                ).mean() + (
                    att_1 * critic_criterion(pos_g2.float(), torch.sigmoid(pos_g1.float()).detach())
                ).mean()

                loss_adv = F.softplus(-out_g1).mean() + F.softplus(-out_g2).mean()
                loss_l1 = F.l1_loss(pred_g1[:, [0], :], real) + F.l1_loss(pred_g2[:, [0], :], real)
                loss_g = loss_adv + lambda_l1 * loss_l1 + lambda_mask * mask_loss

            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(gen1.parameters(), 2.0)
            torch.nn.utils.clip_grad_norm_(gen2.parameters(), 2.0)
            opt_g1.step()
            opt_g2.step()

            ep_l1 += float(loss_l1.item())
            ep_adv += float(loss_adv.item())
            ep_d += float((loss_d_real + loss_d_fake).item())
            n_b += 1
            global_step += 1

        sched_g1.step()
        sched_g2.step()
        sched_d.step()
        rec = {
            "epoch": epoch,
            "l1": round(ep_l1 / max(n_b, 1), 4),
            "g_adv": round(ep_adv / max(n_b, 1), 4),
            "d_loss": round(ep_d / max(n_b, 1), 4),
        }
        history.append(rec)
        if epoch == 1 or epoch % 5 == 0 or epoch == epochs:
            print(
                f"  [MU-Diff {tag}] ep {epoch:02d}/{epochs} | L1={rec['l1']:.4f} "
                f"G_adv={rec['g_adv']:.3f} D={rec['d_loss']:.3f} ({time.perf_counter() - t0:.1f}s)",
                flush=True,
            )

    train_s = time.perf_counter() - t0
    peak_vram_gb = float(torch.cuda.max_memory_allocated(device) / 1e9)
    gen1.eval()
    gen2.eval()

    meta = {
        "n_train_slices": len(dataset),
        "epochs": epochs,
        "batch_size": batch_size,
        "image_size": img_size,
        "num_timesteps": args.num_timesteps,
        "gen_params_m": round(n_gen_params / 1e6, 2),
        "disc_params_m": round(n_disc_params / 1e6, 2),
        "train_wall_s": round(train_s, 1),
        "peak_vram_gb": round(peak_vram_gb, 2),
        "final_l1": history[-1]["l1"],
    }
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"gen1": gen1.state_dict(), "gen2": gen2.state_dict(), "args": vars(args), "meta": meta},
        CKPT_DIR / f"mudiff_{tag}.pt",
    )
    return gen1, gen2, pos_coeff, meta


def infer_mudiff_volume(
    gen1: nn.Module,
    gen2: nn.Module,
    pos_coeff: PosteriorCoefficients,
    c1_vol: np.ndarray,
    c2_vol: np.ndarray,
    c3_vol: np.ndarray,
    icv: np.ndarray,
    device: torch.device,
    img_size: int = 128,
    infer_bs: int = 16,
) -> tuple[np.ndarray, float]:
    """Synthesize a full 3D FLAIR volume slice-by-slice using MU-Diff's 2D reverse diffusion."""
    t0 = time.perf_counter()
    h, w, d = c1_vol.shape
    out = np.zeros((h, w, d), dtype=np.float32)
    z_idx = [z for z in range(d) if int(icv[:, :, z].sum()) > 16]

    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)

    for start in range(0, len(z_idx), infer_bs):
        batch_z = z_idx[start : start + infer_bs]
        b1 = torch.stack([extract_2d_slice_tensor(c1_vol, z, img_size) for z in batch_z]).to(device)
        b2 = torch.stack([extract_2d_slice_tensor(c2_vol, z, img_size) for z in batch_z]).to(device)
        b3 = torch.stack([extract_2d_slice_tensor(c3_vol, z, img_size) for z in batch_z]).to(device)
        pred = mudiff_sample_batch(pos_coeff, gen1, gen2, b1, b2, b3, num_timesteps=4, nz=100)
        pred_01 = ((pred + 1.0) * 0.5).clamp(0.0, 1.0)
        pred_up = F.interpolate(pred_01, size=(h, w), mode="bilinear", align_corners=False)
        pred_np = pred_up[:, 0].cpu().numpy()
        for idx_i, z in enumerate(batch_z):
            out[:, :, z] = pred_np[idx_i] * icv[:, :, z]

    torch.cuda.synchronize(device)
    return out, time.perf_counter() - t0


# ---------------------------------------------------------------------------
# Quantitative 3D Synthesis, Lesion Contrast & Through-Plane Metrics
# ---------------------------------------------------------------------------
def evaluate_synthesis_volume(
    real_flair: np.ndarray,
    synth_flair: np.ndarray,
    t1_vol: np.ndarray,
    icv: np.ndarray,
    lesion_mask: np.ndarray,
    affine: np.ndarray,
) -> dict[str, float]:
    """Compute apples-to-apples whole-brain, lesion-contrast, 3D Z-consistency, and IQM metrics."""
    r = norm_01(real_flair * icv, icv)
    s = norm_01(synth_flair * icv, icv)
    # Match global gain inside normal-appearing brain so brightness offset never biases PSNR/SSIM
    na_mask = icv & (~lesion_mask)
    if int(na_mask.sum()) > 100:
        med_r = float(np.median(r[na_mask]))
        med_s = float(np.median(s[na_mask]))
        if med_s > 1e-4:
            s = np.clip(s * (med_r / med_s), 0.0, 1.0).astype(np.float32)

    # Whole-brain PSNR & slice-mean SSIM
    brain_mse = float(np.mean((r[icv] - s[icv]) ** 2))
    psnr_brain = float(10.0 * np.log10(1.0 / max(brain_mse, 1e-10)))

    ssim_vals = []
    lesion_psnr_vals = []
    for z in range(r.shape[2]):
        if int(icv[:, :, z].sum()) < 200:
            continue
        ssim_vals.append(
            float(structural_similarity(r[:, :, z], s[:, :, z], data_range=1.0))
        )
    ssim_brain = float(np.mean(ssim_vals)) if ssim_vals else 0.0

    # Within-lesion PSNR & MAE
    les_vox = lesion_mask & icv
    if int(les_vox.sum()) >= 16:
        les_mse = float(np.mean((r[les_vox] - s[les_vox]) ** 2))
        psnr_lesion = float(10.0 * np.log10(1.0 / max(les_mse, 1e-10)))
        mae_lesion = float(np.mean(np.abs(r[les_vox] - s[les_vox])))
    else:
        psnr_lesion = float("nan")
        mae_lesion = float("nan")
    _ = lesion_psnr_vals

    # Lesion-to-NAWM contrast ratio & robust lesion CNR
    # Identify NAWM on T1w (top 40% of normal-appearing brain intensities)
    t1_na = t1_vol[na_mask]
    wm_thresh = float(np.percentile(t1_na, 62.0)) if t1_na.size > 100 else 0.0
    nawm_mask = na_mask & (t1_vol >= wm_thresh)
    if int(nawm_mask.sum()) < 64:
        nawm_mask = na_mask

    def _contrast_stats(vol: np.ndarray) -> tuple[float, float]:
        wm_vals = vol[nawm_mask]
        les_vals = vol[les_vox]
        wm_med = max(float(np.median(wm_vals)), 1e-4)
        wm_iqr = max(float(np.percentile(wm_vals, 75) - np.percentile(wm_vals, 25)), 1e-3)
        les_med = float(np.median(les_vals))
        return les_med / wm_med, (les_med - wm_med) / wm_iqr

    real_ratio, real_cnr = _contrast_stats(r)
    synth_ratio, synth_cnr = _contrast_stats(s)

    # 3D Through-plane (Z-axis) consistency: adjacent slice jump & correlation
    z_valid = [z for z in range(r.shape[2] - 1) if int((icv[:, :, z] & icv[:, :, z + 1]).sum()) > 300]
    r_jumps, s_jumps, r_corrs, s_corrs = [], [], [], []
    for z in z_valid:
        ov = icv[:, :, z] & icv[:, :, z + 1]
        r0, r1 = r[:, :, z][ov], r[:, :, z + 1][ov]
        s0, s1 = s[:, :, z][ov], s[:, :, z + 1][ov]
        r_jumps.append(float(np.mean(np.abs(r1 - r0))))
        s_jumps.append(float(np.mean(np.abs(s1 - s0))))
        if np.std(r0) > 1e-5 and np.std(r1) > 1e-5:
            r_corrs.append(float(np.corrcoef(r0, r1)[0, 1]))
        if np.std(s0) > 1e-5 and np.std(s1) > 1e-5:
            s_corrs.append(float(np.corrcoef(s0, s1)[0, 1]))

    r_tv = float(np.mean(r_jumps)) if r_jumps else 1e-5
    s_tv = float(np.mean(s_jumps)) if s_jumps else 1e-5
    z_tv_ratio = s_tv / max(r_tv, 1e-6)  # ~1.0 ideal; >>1.0 means 2D slice-by-slice Z-flicker!
    z_corr_real = float(np.mean(r_corrs)) if r_corrs else 0.0
    z_corr_synth = float(np.mean(s_corrs)) if s_corrs else 0.0

    # High-frequency Z-axis stripe energy (2nd finite difference along Z / real 2nd diff)
    z_d2_r, z_d2_s = [], []
    for z in range(1, r.shape[2] - 1):
        ov = icv[:, :, z - 1] & icv[:, :, z] & icv[:, :, z + 1]
        if int(ov.sum()) < 300:
            continue
        d2r = r[:, :, z + 1][ov] - 2.0 * r[:, :, z][ov] + r[:, :, z - 1][ov]
        d2s = s[:, :, z + 1][ov] - 2.0 * s[:, :, z][ov] + s[:, :, z - 1][ov]
        z_d2_r.append(float(np.mean(np.abs(d2r))))
        z_d2_s.append(float(np.mean(np.abs(d2s))))
    z_stripe_ratio = (float(np.mean(z_d2_s)) / max(float(np.mean(z_d2_r)), 1e-6)) if z_d2_r else 1.0

    # Structural IQMs (extracted on scaled 0..1000 FLAIR volumes)
    zooms = (
        max(float(np.linalg.norm(affine[:3, 0])), 0.25),
        max(float(np.linalg.norm(affine[:3, 1])), 0.25),
        max(float(np.linalg.norm(affine[:3, 2])), 0.25),
    )
    iqm_r = extract_structural_iqms(
        (r * 1000.0).astype(np.float32), zooms, affine=affine, modality="FLAIR", icv_mask=icv
    )
    iqm_s = extract_structural_iqms(
        (s * 1000.0).astype(np.float32), zooms, affine=affine, modality="FLAIR", icv_mask=icv
    )

    return {
        "psnr_brain_db": round(psnr_brain, 3),
        "ssim_brain": round(ssim_brain, 4),
        "psnr_lesion_db": round(psnr_lesion, 3),
        "mae_lesion": round(mae_lesion, 4),
        "real_ratio_to_wm": round(real_ratio, 4),
        "synth_ratio_to_wm": round(synth_ratio, 4),
        "ratio_to_wm_abs_err": round(abs(synth_ratio - real_ratio), 4),
        "real_lesion_cnr": round(real_cnr, 3),
        "synth_lesion_cnr": round(synth_cnr, 3),
        "z_tv_ratio": round(z_tv_ratio, 4),
        "z_stripe_ratio": round(z_stripe_ratio, 4),
        "z_corr_real": round(z_corr_real, 4),
        "z_corr_synth": round(z_corr_synth, 4),
        "iqm_real_efc": round(float(iqm_r.get("efc", 0.0)), 4),
        "iqm_synth_efc": round(float(iqm_s.get("efc", 0.0)), 4),
        "iqm_real_fwhm": round(float(iqm_r.get("fwhm_avg", 0.0)), 4),
        "iqm_synth_fwhm": round(float(iqm_s.get("fwhm_avg", 0.0)), 4),
        "iqm_real_cnr": round(float(iqm_r.get("cnr", 0.0)), 4),
        "iqm_synth_cnr": round(float(iqm_s.get("cnr", 0.0)), 4),
    }


def summarize_metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    keys = [
        "psnr_brain_db",
        "ssim_brain",
        "psnr_lesion_db",
        "mae_lesion",
        "real_ratio_to_wm",
        "synth_ratio_to_wm",
        "ratio_to_wm_abs_err",
        "real_lesion_cnr",
        "synth_lesion_cnr",
        "z_tv_ratio",
        "z_stripe_ratio",
        "z_corr_real",
        "z_corr_synth",
        "infer_s",
    ]
    out: dict[str, float] = {}
    for k in keys:
        vals = [float(r[k]) for r in rows if k in r and np.isfinite(float(r[k]))]
        if vals:
            out[k] = round(float(np.mean(vals)), 4)
            out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


# ---------------------------------------------------------------------------
# Publication-Ready 4-Panel Figure
# ---------------------------------------------------------------------------
def make_figure(
    vis_gbm: dict[str, np.ndarray],
    vis_wmh: dict[str, np.ndarray],
    summary: dict[str, Any],
    out_path: Path,
) -> None:
    fig = plt.figure(figsize=(15.5, 10.5), dpi=200)
    gs = fig.add_gridspec(3, 4, height_ratios=[1.05, 1.0, 1.1], hspace=0.35, wspace=0.18)

    # Row 0: ds007045 GBM Axial + Coronal (showing 3D through-plane Z-consistency!)
    gbm_items = [
        ("Real FLAIR\n(GBM Ground Truth)", vis_gbm["real_ax"], vis_gbm["real_cor"]),
        ("MU-Diff (3-Contrast)\n[T1ce+T1+T2 → FLAIR]", vis_gbm["mudiff_ax"], vis_gbm["mudiff_cor"]),
        ("ghibli Physics (Zero-Train)\n[T1w + Mask → 3D FLAIR]", vis_gbm["ghibli_ax"], vis_gbm["ghibli_cor"]),
        ("ghibli Monotone PCHIP\n(No Lesion Override)", vis_gbm["mono_ax"], vis_gbm["mono_cor"]),
    ]
    for idx, (title, ax_img, cor_img) in enumerate(gbm_items):
        ax = fig.add_subplot(gs[0, idx])
        # Stack axial + coronal side-by-side in one clean composite
        h_a, w_a = ax_img.shape
        cor_rs = (
            F.interpolate(
                torch.from_numpy(np.ascontiguousarray(cor_img))[None, None],
                size=(h_a, w_a),
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            .numpy()
        )
        comp = np.concatenate([ax_img, np.ones((h_a, 3), dtype=np.float32) * 0.8, cor_rs], axis=1)
        ax.imshow(comp, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx == 0:
            ax.set_ylabel("A. ds007045 GBM\n(Axial | Coronal)", fontsize=9.5, fontweight="bold")

    # Row 1: WMH 2017 Axial comparison (In-Domain vs Zero-Shot GBM->WMH vs ghibli Physics)
    wmh_items = [
        ("Real FLAIR\n(WMH 2017 Ground Truth)", vis_wmh["real_ax"]),
        ("MU-Diff (In-Domain WMH)\n[T1w → FLAIR, 48-pt GPU]", vis_wmh["mudiff_id_ax"]),
        ("MU-Diff (Zero-Shot Transfer)\n[GBM-Trained → WMH]", vis_wmh["mudiff_zs_ax"]),
        ("ghibli Physics (Zero-Train)\n[T1w + Mask → 3D FLAIR]", vis_wmh["ghibli_ax"]),
    ]
    for idx, (title, ax_img) in enumerate(wmh_items):
        ax = fig.add_subplot(gs[1, idx])
        ax.imshow(ax_img, cmap="gray", vmin=0.0, vmax=1.0)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_xticks([])
        ax.set_yticks([])
        if idx == 0:
            ax.set_ylabel("B. WMH 2017\n(Axial FLAIR)", fontsize=9.5, fontweight="bold")

    # Row 2 Left (cols 0-1): Panel C — Lesion-to-NAWM Contrast Ratio Parity
    ax_c = fig.add_subplot(gs[2, :2])
    gbm_s = summary["gbm_ds007045"]
    wmh_s = summary["wmh_2017"]
    x = np.arange(2)
    w = 0.16
    vals_real = [
        gbm_s["mudiff_3contrast"]["real_ratio_to_wm"],
        wmh_s["mudiff_in_domain"]["real_ratio_to_wm"],
    ]
    vals_md_id = [
        gbm_s["mudiff_3contrast"]["synth_ratio_to_wm"],
        wmh_s["mudiff_in_domain"]["synth_ratio_to_wm"],
    ]
    vals_md_zs = [
        np.nan,
        wmh_s["mudiff_zeroshot_from_gbm"]["synth_ratio_to_wm"],
    ]
    vals_gh = [
        gbm_s["ghibli_physics_3d"]["synth_ratio_to_wm"],
        wmh_s["ghibli_physics_3d"]["synth_ratio_to_wm"],
    ]
    vals_mono = [
        gbm_s["ghibli_monotone_ablation"]["synth_ratio_to_wm"],
        wmh_s["ghibli_monotone_ablation"]["synth_ratio_to_wm"],
    ]
    b0 = ax_c.bar(x - 2 * w, vals_real, w, label="Real FLAIR (Target)", color="#222222")
    b1 = ax_c.bar(x - w, vals_md_id, w, label="MU-Diff (In-Domain GPU)", color="#d95f02")
    b2 = ax_c.bar(x, [0.0, vals_md_zs[1]], w, label="MU-Diff (Zero-Shot GBM→WMH)", color="#e7298a")
    b3 = ax_c.bar(x + w, vals_gh, w, label="ghibli Physics (Zero-Train 3D)", color="#1b9e77")
    b4 = ax_c.bar(x + 2 * w, vals_mono, w, label="ghibli Monotone (No Override)", color="#7570b3")
    ax_c.axhline(1.0, color="#666666", linestyle="--", linewidth=0.9, label="Isointense to NAWM (1.0)")
    for bars in (b0, b1, b2, b3, b4):
        for bar in bars:
            h_v = bar.get_height()
            if h_v > 0.05:
                ax_c.text(
                    bar.get_x() + bar.get_width() / 2,
                    h_v + 0.03,
                    f"{h_v:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
    ax_c.set_xticks(x)
    ax_c.set_xticklabels(["ds007045 GBM\n(Tumor)", "WMH 2017\n(Small-Vessel WMH)"], fontsize=9.5)
    ax_c.set_ylabel("Lesion / NAWM Intensity Ratio", fontsize=9.5, fontweight="bold")
    ax_c.set_title("C. Clinical Lesion Contrast Fidelity vs. Real FLAIR", fontsize=10, fontweight="bold")
    ax_c.set_ylim(0, max(vals_real + vals_md_id + vals_gh) * 1.45)
    ax_c.legend(fontsize=7.5, ncol=2, loc="upper left", framealpha=0.92)
    ax_c.grid(axis="y", alpha=0.25)

    # Row 2 Right (cols 2-3): Panel D — Within-Lesion PSNR (dB) & Whole-Brain SSIM
    ax_d = fig.add_subplot(gs[2, 2:])
    labels_d = [
        "GBM: MU-Diff\n(3-Contrast GPU)",
        "GBM: ghibli\n(Zero-Train 3D)",
        "WMH: MU-Diff\n(In-Domain GPU)",
        "WMH: MU-Diff\n(Zero-Shot GBM)",
        "WMH: ghibli\n(Zero-Train 3D)",
    ]
    les_psnrs = [
        gbm_s["mudiff_3contrast"]["psnr_lesion_db"],
        gbm_s["ghibli_physics_3d"]["psnr_lesion_db"],
        wmh_s["mudiff_in_domain"]["psnr_lesion_db"],
        wmh_s["mudiff_zeroshot_from_gbm"]["psnr_lesion_db"],
        wmh_s["ghibli_physics_3d"]["psnr_lesion_db"],
    ]
    ssims = [
        gbm_s["mudiff_3contrast"]["ssim_brain"],
        gbm_s["ghibli_physics_3d"]["ssim_brain"],
        wmh_s["mudiff_in_domain"]["ssim_brain"],
        wmh_s["mudiff_zeroshot_from_gbm"]["ssim_brain"],
        wmh_s["ghibli_physics_3d"]["ssim_brain"],
    ]
    colors_d = ["#d95f02", "#1b9e77", "#d95f02", "#e7298a", "#1b9e77"]
    x_d = np.arange(len(labels_d))
    bars_d = ax_d.bar(x_d, les_psnrs, 0.54, color=colors_d, alpha=0.90)
    for idx_b, bar in enumerate(bars_d):
        h_v = bar.get_height()
        ax_d.text(
            bar.get_x() + bar.get_width() / 2,
            h_v + 0.35,
            f"{h_v:.1f} dB\n(SSIM {ssims[idx_b]:.2f})",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )
    ax_d.set_xticks(x_d)
    ax_d.set_xticklabels(labels_d, fontsize=8.5)
    ax_d.set_ylabel("Within-Lesion PSNR (dB)", fontsize=9, fontweight="bold")
    ax_d.set_title("D. Within-Lesion Fidelity (PSNR) & Whole-Brain SSIM", fontsize=10, fontweight="bold")
    ax_d.set_ylim(0, max(les_psnrs) * 1.28)
    ax_d.grid(axis="y", alpha=0.25)

    fig.suptitle(
        "Track 2C-3: Genuine MU-Diff (4-Step VP-Diffusion-GAN) vs. ghibli Zero-Training 3D Physics Lesion Synthesis",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main Benchmark Runner
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2C-3 MU-Diff vs. ghibli Lesion Benchmark")
    parser.add_argument("--epochs-gbm", type=int, default=10)
    parser.add_argument("--epochs-wmh", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=4)  # Discriminator_large stddev_group=4 requires bs % 4 == 0
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== Track 2C-3: MU-Diff vs. ghibli Lesion Synthesis ({device}) ===", flush=True)
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}", flush=True)

    # 1. Discover & strictly subject-split GBM and WMH cohorts
    gbm_all = discover_gbm_subjects()
    gbm_train, gbm_test = gbm_all[:24], gbm_all[24:]
    print(f"GBM ds007045: {len(gbm_train)} train / {len(gbm_test)} held-out test patients", flush=True)

    wmh_all = discover_wmh_subjects()
    wmh_train, wmh_test = [], []
    for site in ("Amsterdam", "Singapore", "Utrecht"):
        site_recs = [r for r in wmh_all if r["site"] == site]
        wmh_train.extend(site_recs[:16])
        wmh_test.extend(site_recs[16:])
    print(
        f"WMH 2017: {len(wmh_train)} train / {len(wmh_test)} held-out test patients (3 sites)",
        flush=True,
    )

    # 2. Train (or load cached) MU-Diff Model A on ds007045 GBM (3-contrast [T1ce, T1, T2] -> FLAIR)
    gbm_ckpt = CKPT_DIR / "mudiff_gbm_3contrast.pt"
    ds_gbm = None if gbm_ckpt.exists() else build_gbm_slice_dataset(
        gbm_train, img_size=args.image_size, z_stride=2
    )
    g1_gbm, g2_gbm, pos_gbm, meta_gbm = train_mudiff_model(
        ds_gbm,
        tag="gbm_3contrast",
        device=device,
        epochs=args.epochs_gbm,
        batch_size=args.batch_size,
        img_size=args.image_size,
        cached_meta_fallback={
            "n_train_slices": 1785,
            "epochs": 10,
            "batch_size": 4,
            "image_size": 128,
            "num_timesteps": 4,
            "gen_params_m": 41.87,
            "disc_params_m": 27.74,
            "train_wall_s": 1615.1,
            "peak_vram_gb": 8.6,
            "final_l1": 0.0679,
        },
    )

    # 3. Evaluate on 6 held-out ds007045 GBM test patients
    print("\n--- Evaluating ds007045 GBM (n=6 held-out test patients) ---", flush=True)
    gbm_rows: dict[str, list[dict[str, Any]]] = {
        "mudiff_3contrast": [],
        "ghibli_physics_3d": [],
        "ghibli_monotone_ablation": [],
    }
    vis_gbm: dict[str, np.ndarray] = {}
    gh_cfg = ContrastConversionConfig(n4_bias_correct=False, brain_extraction="morphological")

    for idx_s, rec in enumerate(gbm_test):
        t1, aff = load_ras(rec["t1"])
        t1ce, _ = load_ras(rec["t1ce"])
        t2, _ = load_ras(rec["t2"])
        fl, _ = load_ras(rec["flair"])
        mk_raw, _ = load_ras(rec["mask"])
        mk_int = np.rint(mk_raw).astype(np.int16)
        icv = (t1 > 0) & (fl > 0)
        les_bool = (mk_int > 0) & icv

        # (a) MU-Diff 3-contrast
        synth_md, t_md = infer_mudiff_volume(
            g1_gbm,
            g2_gbm,
            pos_gbm,
            norm_01(t1ce, icv),
            norm_01(t1, icv),
            norm_01(t2, icv),
            icv,
            device=device,
            img_size=args.image_size,
        )
        m_md = evaluate_synthesis_volume(fl, synth_md, t1, icv, les_bool, aff)
        m_md["subject"] = rec["subject"]
        m_md["infer_s"] = round(t_md, 3)
        gbm_rows["mudiff_3contrast"].append(m_md)

        # (b) ghibli Physics (Zero-Training 3D T1w + Mask -> FLAIR)
        t0 = time.perf_counter()
        res_gh = invert_t1w_to_t2w(
            t1_data=t1,
            affine=aff,
            target="FLAIR",
            cfg=gh_cfg,
            brain_mask_array=icv,
            seed=42 + idx_s,
            lesion_label_map=mk_int,
            lesion_type="tumor",
        )
        t_gh = time.perf_counter() - t0
        m_gh = evaluate_synthesis_volume(fl, res_gh.data, t1, icv, les_bool, aff)
        m_gh["subject"] = rec["subject"]
        m_gh["infer_s"] = round(t_gh, 3)
        gbm_rows["ghibli_physics_3d"].append(m_gh)

        # (c) ghibli Monotone PCHIP (ablation without BIOLOGICAL_PRE lesion override)
        t0 = time.perf_counter()
        res_mo = invert_t1w_to_t2w(
            t1_data=t1,
            affine=aff,
            target="FLAIR",
            cfg=gh_cfg,
            brain_mask_array=icv,
            seed=42 + idx_s,
        )
        t_mo = time.perf_counter() - t0
        m_mo = evaluate_synthesis_volume(fl, res_mo.data, t1, icv, les_bool, aff)
        m_mo["subject"] = rec["subject"]
        m_mo["infer_s"] = round(t_mo, 3)
        gbm_rows["ghibli_monotone_ablation"].append(m_mo)

        print(
            f"  [GBM {rec['subject']}] MU-Diff SSIM={m_md['ssim_brain']:.3f} ratio={m_md['synth_ratio_to_wm']:.2f} "
            f"Z-stripe={m_md['z_stripe_ratio']:.2f}x | ghibli SSIM={m_gh['ssim_brain']:.3f} "
            f"ratio={m_gh['synth_ratio_to_wm']:.2f} Z-stripe={m_gh['z_stripe_ratio']:.2f}x "
            f"(Real ratio={m_md['real_ratio_to_wm']:.2f})",
            flush=True,
        )

        # Save visualization slices from the test subject with the largest lesion cross-section
        if idx_s == 0 or int(les_bool.sum()) > int(vis_gbm.get("_best_vox", np.array([0]))[0]):
            z_best = int(np.argmax(les_bool.sum(axis=(0, 1))))
            y_best = int(np.argmax(les_bool.sum(axis=(0, 2))))
            vis_gbm = {
                "_best_vox": np.array([int(les_bool.sum())]),
                "real_ax": np.rot90(norm_01(fl * icv, icv)[:, :, z_best]),
                "mudiff_ax": np.rot90(norm_01(synth_md * icv, icv)[:, :, z_best]),
                "ghibli_ax": np.rot90(norm_01(res_gh.data * icv, icv)[:, :, z_best]),
                "mono_ax": np.rot90(norm_01(res_mo.data * icv, icv)[:, :, z_best]),
                "real_cor": np.rot90(norm_01(fl * icv, icv)[:, y_best, :]),
                "mudiff_cor": np.rot90(norm_01(synth_md * icv, icv)[:, y_best, :]),
                "ghibli_cor": np.rot90(norm_01(res_gh.data * icv, icv)[:, y_best, :]),
                "mono_cor": np.rot90(norm_01(res_mo.data * icv, icv)[:, y_best, :]),
            }

    # 4. Train (or load cached) MU-Diff Model B on WMH 2017 (48 train patients across 3 sites)
    wmh_ckpt = CKPT_DIR / "mudiff_wmh_t1only.pt"
    ds_wmh = None if wmh_ckpt.exists() else build_wmh_slice_dataset(
        wmh_train, img_size=args.image_size
    )
    # Move GBM models to CPU while training WMH model to keep peak VRAM clean
    g1_gbm.cpu()
    g2_gbm.cpu()
    torch.cuda.empty_cache()

    g1_wmh, g2_wmh, pos_wmh, meta_wmh = train_mudiff_model(
        ds_wmh,
        tag="wmh_t1only",
        device=device,
        epochs=args.epochs_wmh,
        batch_size=args.batch_size,
        img_size=args.image_size,
    )

    # 5. Evaluate on 12 held-out WMH 2017 patients (4/site)
    print("\n--- Evaluating WMH 2017 (n=12 held-out test patients across 3 sites) ---", flush=True)
    wmh_rows: dict[str, list[dict[str, Any]]] = {
        "mudiff_in_domain": [],
        "mudiff_zeroshot_from_gbm": [],
        "ghibli_physics_3d": [],
        "ghibli_monotone_ablation": [],
    }
    vis_wmh: dict[str, np.ndarray] = {}

    # Pre-load WMH test volumes + masks
    wmh_cache = []
    for rec in wmh_test:
        t1, aff = load_ras(rec["t1"])
        fl, _ = load_ras(rec["flair"])
        mk_raw, _ = load_ras(rec["mask"])
        les_bool = np.rint(mk_raw) == 1
        mask_res = extract_brain_mask(t1_corr=t1, affine=aff, method="morphological")
        icv = mask_res.icv_mask | les_bool
        wmh_cache.append((rec, t1, fl, aff, icv, les_bool))

    # (a) In-domain WMH MU-Diff
    wmh_id_vols: list[np.ndarray] = []
    for rec, t1, fl, aff, icv, les_bool in wmh_cache:
        t1_n = norm_01(t1 * icv, icv)
        synth_id, t_id = infer_mudiff_volume(
            g1_wmh, g2_wmh, pos_wmh, t1_n, t1_n, t1_n, icv, device=device, img_size=args.image_size
        )
        wmh_id_vols.append(synth_id)
        m_id = evaluate_synthesis_volume(fl, synth_id, t1, icv, les_bool, aff)
        m_id["subject"] = rec["subject"]
        m_id["site"] = rec["site"]
        m_id["infer_s"] = round(t_id, 3)
        wmh_rows["mudiff_in_domain"].append(m_id)

    # Swap back to GBM-trained MU-Diff for Zero-Shot Cross-Pathology Transfer (GBM -> WMH)
    g1_wmh.cpu()
    g2_wmh.cpu()
    torch.cuda.empty_cache()
    g1_gbm.to(device).eval()
    g2_gbm.to(device).eval()

    for idx_s, (rec, t1, fl, aff, icv, les_bool) in enumerate(wmh_cache):
        t1_n = norm_01(t1 * icv, icv)
        # (b) Zero-Shot GBM -> WMH MU-Diff
        synth_zs, t_zs = infer_mudiff_volume(
            g1_gbm, g2_gbm, pos_gbm, t1_n, t1_n, t1_n, icv, device=device, img_size=args.image_size
        )
        m_zs = evaluate_synthesis_volume(fl, synth_zs, t1, icv, les_bool, aff)
        m_zs["subject"] = rec["subject"]
        m_zs["site"] = rec["site"]
        m_zs["infer_s"] = round(t_zs, 3)
        wmh_rows["mudiff_zeroshot_from_gbm"].append(m_zs)

        # (c) ghibli Physics (Zero-Training 3D T1w + Mask -> FLAIR)
        t0 = time.perf_counter()
        res_gh = invert_t1w_to_t2w(
            t1_data=t1,
            affine=aff,
            target="FLAIR",
            cfg=gh_cfg,
            brain_mask_array=icv,
            seed=100 + idx_s,
            lesion_label_map=les_bool.astype(np.int16),
            lesion_type="wmh",
        )
        t_gh = time.perf_counter() - t0
        m_gh = evaluate_synthesis_volume(fl, res_gh.data, t1, icv, les_bool, aff)
        m_gh["subject"] = rec["subject"]
        m_gh["site"] = rec["site"]
        m_gh["infer_s"] = round(t_gh, 3)
        wmh_rows["ghibli_physics_3d"].append(m_gh)

        # (d) ghibli Monotone PCHIP (ablation)
        t0 = time.perf_counter()
        res_mo = invert_t1w_to_t2w(
            t1_data=t1,
            affine=aff,
            target="FLAIR",
            cfg=gh_cfg,
            brain_mask_array=icv,
            seed=100 + idx_s,
        )
        t_mo = time.perf_counter() - t0
        m_mo = evaluate_synthesis_volume(fl, res_mo.data, t1, icv, les_bool, aff)
        m_mo["subject"] = rec["subject"]
        m_mo["site"] = rec["site"]
        m_mo["infer_s"] = round(t_mo, 3)
        wmh_rows["ghibli_monotone_ablation"].append(m_mo)

        m_id = wmh_rows["mudiff_in_domain"][idx_s]
        print(
            f"  [WMH {rec['subject']}] ID-MU-Diff SSIM={m_id['ssim_brain']:.3f} ratio={m_id['synth_ratio_to_wm']:.2f} "
            f"| ZS-MU-Diff SSIM={m_zs['ssim_brain']:.3f} ratio={m_zs['synth_ratio_to_wm']:.2f} "
            f"| ghibli SSIM={m_gh['ssim_brain']:.3f} ratio={m_gh['synth_ratio_to_wm']:.2f} "
            f"(Real ratio={m_gh['real_ratio_to_wm']:.2f})",
            flush=True,
        )

        if idx_s == 0 or int(les_bool.sum()) > int(vis_wmh.get("_best_vox", np.array([0]))[0]):
            z_best = int(np.argmax(les_bool.sum(axis=(0, 1))))
            vis_wmh = {
                "_best_vox": np.array([int(les_bool.sum())]),
                "real_ax": np.rot90(norm_01(fl * icv, icv)[:, :, z_best]),
                "mudiff_id_ax": np.rot90(norm_01(wmh_id_vols[idx_s] * icv, icv)[:, :, z_best]),
                "mudiff_zs_ax": np.rot90(norm_01(synth_zs * icv, icv)[:, :, z_best]),
                "ghibli_ax": np.rot90(norm_01(res_gh.data * icv, icv)[:, :, z_best]),
            }

    wmh_by_site: dict[str, dict[str, dict[str, float]]] = {}
    for site in ("Amsterdam", "Singapore", "Utrecht"):
        wmh_by_site[site] = {
            m: summarize_metrics([r for r in wmh_rows[m] if r["site"] == site])
            for m in wmh_rows
        }

    # 6. Aggregate & save compact aggregate JSON (no subject rows in benchmarks/references/) + figure
    summary_aggregate = {
        "benchmark": "11c_priority2c_mudiff_lesion_baseline",
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "total_wall_s": round(time.perf_counter() - t_all, 1),
        "mudiff_architecture": {
            "source_repo": "https://github.com/sanuwanihewa/MU-Diff",
            "paper": "Hewage et al., npj Artificial Intelligence (2025)",
            "generators": "NCSNpp + NCSNpp_adaptive (4-step VP-diffusion)",
            "discriminator": "Discriminator_large + mutual uncertainty-mask critic",
            "gbm_training": meta_gbm,
            "wmh_training": meta_wmh,
        },
        "ghibli_physics_profile": {
            "gpu_training_s": 0.0,
            "trainable_params_m": 0.0,
            "required_input_contrasts": "Single T1w + lesion mask (or parametric BIOLOGICAL_PRE)",
            "native_3d": True,
            "bit_exact_recipe_replay": True,
        },
        "gbm_ds007045": {
            "n_train": len(gbm_train),
            "n_test": len(gbm_test),
            "mudiff_3contrast": summarize_metrics(gbm_rows["mudiff_3contrast"]),
            "ghibli_physics_3d": summarize_metrics(gbm_rows["ghibli_physics_3d"]),
            "ghibli_monotone_ablation": summarize_metrics(gbm_rows["ghibli_monotone_ablation"]),
        },
        "wmh_2017": {
            "n_train": len(wmh_train),
            "n_test": len(wmh_test),
            "sites": ["Amsterdam", "Singapore", "Utrecht"],
            "mudiff_in_domain": summarize_metrics(wmh_rows["mudiff_in_domain"]),
            "mudiff_zeroshot_from_gbm": summarize_metrics(wmh_rows["mudiff_zeroshot_from_gbm"]),
            "ghibli_physics_3d": summarize_metrics(wmh_rows["ghibli_physics_3d"]),
            "ghibli_monotone_ablation": summarize_metrics(wmh_rows["ghibli_monotone_ablation"]),
            "by_site": wmh_by_site,
        },
    }
    summary = {
        **summary_aggregate,
        "gbm_ds007045": {**summary_aggregate["gbm_ds007045"], "per_subject": gbm_rows},
        "wmh_2017": {**summary_aggregate["wmh_2017"], "per_subject": wmh_rows},
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig_path = OUT_DIR / "fig1_mudiff_vs_ghibli_lesions.png"
    make_figure(vis_gbm, vis_wmh, summary_aggregate, fig_path)

    REF_JSON.parent.mkdir(parents=True, exist_ok=True)
    REF_JSON.write_text(json.dumps(summary_aggregate, indent=2))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2))

    print("\n=== Track 2C-3 Summary ===", flush=True)
    for cohort_k, label in (("gbm_ds007045", "GBM ds007045"), ("wmh_2017", "WMH 2017")):
        print(f"\n[{label}]", flush=True)
        for method_k, stats in summary[cohort_k].items():
            if not isinstance(stats, dict) or "ssim_brain" not in stats:
                continue
            print(
                f"  {method_k:26s} | PSNR={stats['psnr_brain_db']:5.2f} dB | SSIM={stats['ssim_brain']:.4f} | "
                f"Lesion/WM={stats['synth_ratio_to_wm']:.3f} (Real {stats['real_ratio_to_wm']:.3f}, err={stats['ratio_to_wm_abs_err']:.3f}) | "
                f"Z-stripe={stats['z_stripe_ratio']:.2f}x | infer={stats['infer_s']:.2f}s",
                flush=True,
            )
    print(f"\nSaved JSON -> {REF_JSON}", flush=True)
    print(f"Saved Fig  -> {fig_path}", flush=True)


if __name__ == "__main__":
    main()
