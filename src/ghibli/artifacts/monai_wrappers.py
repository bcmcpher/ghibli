"""MONAI-backed severity-calibrated MRI artifact transforms with CRN coupling & real-scan noise calibration."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from monai.transforms import GibbsNoise, KSpaceSpikeNoise, RandBiasField, RandRicianNoise

from ghibli.artifacts.base import BaseArtifactTransform, PipelineStage, ScanContext


def _to_channel_first_tensor(data: np.ndarray, device: torch.device) -> tuple[torch.Tensor, bool]:
    """Convert (X,Y,Z) or (X,Y,Z,T) numpy array to (C,X,Y,Z) torch tensor on device."""
    if data.ndim == 3:
        t = torch.from_numpy(np.ascontiguousarray(data[None, ...], dtype=np.float32)).to(device)
        return t, False
    t = torch.from_numpy(
        np.ascontiguousarray(np.moveaxis(data, -1, 0), dtype=np.float32)
    ).to(device)
    return t, True


def _from_channel_first_tensor(tensor: torch.Tensor | np.ndarray, was_4d: bool) -> np.ndarray:
    if isinstance(tensor, torch.Tensor):
        arr = tensor.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        arr = np.asarray(tensor, dtype=np.float32)
    if was_4d:
        return np.ascontiguousarray(np.moveaxis(arr, 0, -1))
    return np.ascontiguousarray(arr[0])


class GibbsRinging(BaseArtifactTransform):
    """K-space truncation Gibbs ringing via MONAI GibbsNoise."""

    name = "gibbs_ringing"
    stage = PipelineStage.KSPACE
    supported_modalities = ("T1w", "T2w", "FLAIR", "bold", "dwi")
    qc_weight = 0.85

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        amp_scale = float(self.params.get("amplitude_scale", 1.0))
        # Wave 2 zero-intercept curve exposes subtle partial-Fourier ringing (alpha ~0.10-0.30)
        # while retaining heavy truncation headroom (alpha ~0.75 at s=1.0).
        raw_alpha = float(
            self.params.get("alpha", (0.75 * (self.severity**0.70)) * amp_scale)
        )
        alpha = float(np.clip(raw_alpha, 0.01, 0.85))

        tensor, was_4d = _to_channel_first_tensor(ctx.data, ctx.torch_device)
        transform = GibbsNoise(alpha=alpha)
        out = transform(tensor)
        ctx.data = np.maximum(_from_channel_first_tensor(out, was_4d), 0.0)
        return {
            "engine": "monai.GibbsNoise",
            "alpha": round(alpha, 4),
            "amplitude_scale": round(amp_scale, 4),
        }


class RFSpike(BaseArtifactTransform):
    """K-space RF spike (herringbone striping) via MONAI KSpaceSpikeNoise.

    Pre-samples spike-location banks and 4D volume permutations once so coupled
    trajectories produce strictly nested spikes/volumes with monotonically increasing amplitude.
    """

    name = "rf_spike"
    stage = PipelineStage.KSPACE
    supported_modalities = ("T1w", "T2w", "FLAIR", "bold", "dwi")
    qc_weight = 1.05

    def _sample_spike_loc(
        self, shape: tuple[int, int, int], rng: np.random.Generator
    ) -> tuple[int, int, int]:
        center = np.array(shape, dtype=np.float64) / 2.0
        frac = rng.uniform(0.08, 0.32, size=3) * rng.choice([-1.0, 1.0], size=3)
        loc = np.round(center + frac * center).astype(int)
        loc = np.clip(loc, 2, np.array(shape) - 3)
        if np.all(np.abs(loc - center) < 2):
            loc[0] = int(np.clip(center[0] + max(3, int(shape[0] * 0.15)), 2, shape[0] - 3))
        return (int(loc[0]), int(loc[1]), int(loc[2]))

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        n_spikes = int(self.params.get("num_spikes", max(1, int(round(1 + 2 * self.severity)))))
        max_bank = max(4, n_spikes)
        shape = ctx.spatial_shape
        ref_vol = ctx.data[..., 0] if ctx.is_4d else ctx.data
        fft_ref = np.abs(np.fft.fftn(ref_vol))
        log_max = float(np.log(max(float(fft_ref.max()), 1.0)))
        amp_scale = float(self.params.get("amplitude_scale", 1.0))
        # Wave 1 lowered floor: spans subtle herringbone striping (~1.5% DC at s->0+) to catastrophic (~45% DC at s=1.0)
        default_k_intensity = log_max - 4.2 + 3.4 * self.severity + float(np.log(max(amp_scale, 1e-3)))
        k_intensity = float(self.params.get("k_intensity", default_k_intensity))

        locs: list[tuple[int, int, int]] = []
        affected_volumes: list[int] = []

        if not ctx.is_4d:
            bank = [self._sample_spike_loc(shape, ctx.rng) for _ in range(max_bank)]
            locs = bank[:n_spikes]
            tensor, _ = _to_channel_first_tensor(ctx.data, ctx.torch_device)
            loc_tuples = [(0, loc[0], loc[1], loc[2]) for loc in locs]
            tfm = KSpaceSpikeNoise(loc=loc_tuples, k_intensity=[k_intensity] * len(loc_tuples))
            out_spike = tfm(tensor)
            ctx.data = np.maximum(_from_channel_first_tensor(out_spike, False), 0.0)
        else:
            n_vols = ctx.data.shape[3]
            vol_perm = ctx.rng.permutation(n_vols)
            vol_banks = [
                [self._sample_spike_loc(shape, ctx.rng) for _ in range(max_bank)]
                for _ in range(n_vols)
            ]
            frac_vols = float(self.params.get("volume_fraction", 0.12 + 0.45 * self.severity))
            n_aff = max(1, min(n_vols, int(round(n_vols * frac_vols))))
            vol_indices = sorted(int(i) for i in vol_perm[:n_aff])
            affected_volumes = vol_indices
            out = ctx.data.copy()
            for v in vol_indices:
                vol_t = torch.from_numpy(np.ascontiguousarray(out[None, ..., v])).to(
                    ctx.torch_device
                )
                v_locs = vol_banks[v][:n_spikes]
                if len(locs) < 6:
                    locs.extend(v_locs)
                loc_tuples = [(0, loc[0], loc[1], loc[2]) for loc in v_locs]
                tfm = KSpaceSpikeNoise(loc=loc_tuples, k_intensity=[k_intensity] * len(loc_tuples))
                vol_out = tfm(vol_t)
                out[..., v] = np.maximum(_from_channel_first_tensor(vol_out, False), 0.0)
            ctx.data = out

        ctx.metadata["gt_rf_spike_locs"] = locs
        ctx.metadata["gt_rf_spike_volumes"] = affected_volumes
        return {
            "engine": "monai.KSpaceSpikeNoise",
            "num_spikes": n_spikes,
            "k_intensity_ln": round(k_intensity, 3),
            "sample_locs": [list(x) for x in locs[:4]],
            "affected_volumes_count": len(affected_volumes) if ctx.is_4d else 1,
        }


class BiasField(BaseArtifactTransform):
    """Smooth 3D multiplicative B1 bias field via MONAI RandBiasField.

    Draws a unit-normalized 3D log-polynomial basis from the trajectory seed and scales its
    amplitude monotonically with `severity` so spatial shading orientation stays locked across
    coupled dose steps.
    """

    name = "bias_field"
    stage = PipelineStage.BIAS_FIELD
    supported_modalities = ("T1w", "T2w", "FLAIR", "bold", "dwi")
    qc_weight = 0.85

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        degree = int(self.params.get("degree", 3))
        seed = ctx.spawn_seed()
        brain_mask = ctx.priors.brain_mask

        # Draw fixed-range polynomial basis independent of severity, then scale log-span monotonically
        ones = torch.ones((1, *ctx.spatial_shape), dtype=torch.float32, device=ctx.torch_device)
        tfm = RandBiasField(degree=degree, coeff_range=(-0.5, 0.5), prob=1.0)
        tfm.set_random_state(seed=seed)
        raw_field = tfm(ones)[0].detach().cpu().numpy().astype(np.float32)

        log_full = np.log(np.clip(raw_field, 1e-4, 1e4)).astype(np.float64)
        brain_log = log_full[brain_mask]
        med_log = float(np.median(brain_log))
        cur_span = float(np.percentile(brain_log, 95.0) - np.percentile(brain_log, 5.0))
        unit_rand_log = (log_full - med_log) / cur_span if cur_span > 1e-4 else np.zeros_like(log_full)

        # Site-vs-session bias composition: when an active site coil profile exists, perturb/amplify
        # the site's coil orientation by default (modeling head-positioning/loading shift + residual)
        has_site_bias = (
            ctx.site_bias_log_field is not None
            and ctx.site_bias_log_field.shape == ctx.spatial_shape
            and float(np.std(ctx.site_bias_log_field[brain_mask])) > 1e-4
        )
        default_mode = "site_perturbed" if has_site_bias else "independent"
        comp_mode = str(self.params.get("composition_mode", default_mode))
        site_coupling = float(np.clip(self.params.get("site_coupling", 0.65), 0.0, 1.0))

        if comp_mode == "site_perturbed" and has_site_bias and ctx.site_bias_log_field is not None:
            site_log = ctx.site_bias_log_field.astype(np.float64)
            s_brain = site_log[brain_mask]
            s_span = float(np.percentile(s_brain, 95.0) - np.percentile(s_brain, 5.0))
            if s_span > 1e-4:
                unit_site_log = (site_log - float(np.median(s_brain))) / s_span
                blended = site_coupling * unit_site_log + (1.0 - site_coupling) * unit_rand_log
                b_brain = blended[brain_mask]
                b_span = float(np.percentile(b_brain, 95.0) - np.percentile(b_brain, 5.0))
                unit_log = (blended - float(np.median(b_brain))) / max(b_span, 1e-4)
            else:
                comp_mode = "independent"
                unit_log = unit_rand_log
        else:
            comp_mode = "independent"
            unit_log = unit_rand_log

        # Wave 1 zero-intercept power law: spans subtle 1.5T (~1.12x at s=0.15) to extreme 3T/7T (~3.0x at s=1.0)
        amp_scale = float(self.params.get("amplitude_scale", 1.0))
        target_span = float(
            self.params.get("target_log_span", (1.10 * (self.severity**1.20)) * amp_scale)
        )
        session_log_field = np.clip(unit_log * target_span, -1.6, 1.6)
        field_3d = np.exp(session_log_field).astype(np.float32)

        brain_med = float(np.median(field_3d[brain_mask]))
        if brain_med > 1e-4:
            field_3d = field_3d / brain_med

        if ctx.is_4d:
            ctx.data = ctx.data * field_3d[..., None]
        else:
            ctx.data = ctx.data * field_3d

        brain_field = field_3d[brain_mask]
        field_range = float(np.percentile(brain_field, 98) - np.percentile(brain_field, 2))
        session_inu_span = float(np.percentile(brain_field, 95) - np.percentile(brain_field, 5))

        if has_site_bias and ctx.site_bias_log_field is not None:
            total_log = ctx.site_bias_log_field.astype(np.float64) + np.log(
                np.clip(field_3d, 1e-4, 1e4)
            )
            total_field = np.exp(np.clip(total_log, -2.0, 2.0)).astype(np.float32)
            t_med = float(np.median(total_field[brain_mask]))
            if t_med > 1e-4:
                total_field = total_field / t_med
            tb = total_field[brain_mask]
            total_inu_span = float(np.percentile(tb, 95) - np.percentile(tb, 5))
        else:
            total_inu_span = session_inu_span

        ctx.metadata["session_inu_span"] = round(session_inu_span, 4)
        ctx.metadata["total_inu_span"] = round(total_inu_span, 4)
        ctx.metadata["bias_composition_mode"] = comp_mode

        return {
            "engine": "monai.RandBiasField",
            "degree": degree,
            "composition_mode": comp_mode,
            "site_coupling": round(site_coupling, 3) if comp_mode == "site_perturbed" else 0.0,
            "target_log_span": round(target_span, 4),
            "site_inu_span": round(float(ctx.site_inu_span), 4),
            "session_inu_span": round(session_inu_span, 4),
            "total_inu_span": round(total_inu_span, 4),
            "realized_brain_field_range": round(field_range, 4),
        }


class RicianNoiseArtifact(BaseArtifactTransform):
    """Magnitude MRI Rician (or multi-coil Non-Central Chi) noise degrading SNR.

    Supports `noise_calibration="excess_variance"` (default) to subtract pre-existing
    native scanner noise sigma_0 in quadrature on real QC-passing scans, or `"additive"`.
    """

    name = "rician_noise"
    stage = PipelineStage.NOISE_DRIFT
    supported_modalities = ("T1w", "T2w", "FLAIR", "bold", "dwi")
    qc_weight = 1.0

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        from ghibli.artifacts.noise import apply_noncentral_chi_noise

        # Inherit active site coil geometry & g-factor unless explicitly overridden in params
        inherited_site_coil = False
        if "coil_count" in self.params:
            coil_count = int(self.params["coil_count"])
        elif ctx.site_coil_count is not None:
            coil_count = int(ctx.site_coil_count)
            inherited_site_coil = True
        else:
            coil_count = 1

        if "g_factor_strength" in self.params:
            g_factor_strength = float(self.params["g_factor_strength"])
        elif ctx.site_g_factor_strength is not None:
            g_factor_strength = float(ctx.site_g_factor_strength)
            inherited_site_coil = True
        else:
            g_factor_strength = 0.0

        # Wave 1 zero-intercept power law: spans subtle 3T (~1.1% at s=0.10) to extreme failure (22% at s=1.0)
        amp_scale = float(self.params.get("amplitude_scale", 1.0))
        sigma_rel = float(
            self.params.get("sigma_rel", (0.22 * (self.severity**1.30)) * amp_scale)
        )
        sigma_target = sigma_rel * ctx.priors.fg_median * ctx.site_gain

        # 3-tier quadrature noise accounting: native baseline + site noise floor + session excess
        native_scaled = ctx.baseline_noise_sigma * ctx.site_gain
        pre_existing_sq = native_scaled**2 + ctx.site_noise_sigma_abs**2
        if ctx.noise_calibration == "excess_variance" and pre_existing_sq > 0.0:
            excess_sq = sigma_target**2 - pre_existing_sq
            if excess_sq > 0.0:
                sigma_applied = float(np.sqrt(excess_sq))
            else:
                sigma_applied = float(0.15 * sigma_target)
        else:
            sigma_applied = float(sigma_target)

        total_noise_est = float(np.sqrt(pre_existing_sq + sigma_applied**2))

        if coil_count == 1 and g_factor_strength <= 0.0:
            tensor, was_4d = _to_channel_first_tensor(ctx.data, ctx.torch_device)
            tfm = RandRicianNoise(prob=1.0, mean=0.0, std=sigma_applied, sample_std=False)
            tfm.set_random_state(seed=ctx.spawn_seed())
            out = tfm(tensor)
            ctx.data = np.maximum(_from_channel_first_tensor(out, was_4d), 0.0)
            engine = "monai.RandRicianNoise"
        else:
            ctx.data = apply_noncentral_chi_noise(
                ctx.data,
                sigma=sigma_applied,
                coil_count=coil_count,
                g_factor_strength=g_factor_strength,
                seed=ctx.spawn_seed(),
                device=ctx.torch_device,
            )
            engine = "custom.NonCentralChiNoise"

        ctx.metadata["session_noise_sigma_abs"] = round(sigma_applied, 5)
        ctx.metadata["total_noise_sigma_est"] = round(total_noise_est, 5)

        return {
            "engine": engine,
            "sigma_rel": round(sigma_rel, 5),
            "sigma_target_abs": round(sigma_target, 5),
            "sigma_abs": round(sigma_applied, 5),
            "baseline_noise_sigma": round(ctx.baseline_noise_sigma, 5),
            "site_noise_sigma_abs": round(ctx.site_noise_sigma_abs, 5),
            "total_noise_sigma_est": round(total_noise_est, 5),
            "noise_calibration": ctx.noise_calibration,
            "coil_count": coil_count,
            "g_factor_strength": round(g_factor_strength, 3),
            "inherited_site_coil": inherited_site_coil,
        }
