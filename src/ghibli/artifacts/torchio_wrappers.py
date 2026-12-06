"""TorchIO-backed severity-calibrated MRI artifact transforms."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import SimpleITK as sitk
import torch
import torchio as tio

from ghibli.artifacts.base import BaseArtifactTransform, PipelineStage, ScanContext


class _PEAlignedMotion(tio.Motion):
    """TorchIO Motion subclass that splices 3D k-space segments along `pe_axis`.

    Upstream `torchio.Motion.add_artifact` hardcodes k-space segment splicing along the
    last spatial dimension (`shape[2]`, S-I in canonical RAS+), regardless of a scan's
    actual phase-encoding axis (`pe_axis`, typically A-P = 1 in MPRAGE/FLAIR). This
    subclass preserves TorchIO's exact SimpleITK 3D rigid pose resampling and center
    k-space anchoring while orienting motion ghosting/ringing strictly along `pe_axis`.
    """

    def __init__(self, *args: Any, pe_axis: int = 1, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.pe_axis = int(pe_axis)

    def add_artifact(
        self,
        image: sitk.Image,
        transforms: Any,
        times: np.ndarray,
        interpolation: str,
    ) -> torch.Tensor:
        images = self.resample_images(image, transforms, interpolation)
        spectra: list[torch.Tensor] = []
        for img in images:
            array = sitk.GetArrayFromImage(img).transpose()  # sitk (Z,Y,X) -> np (X,Y,Z)
            spectrum = self.fourier_transform(torch.from_numpy(array))
            spectra.append(spectrum)
        self.sort_spectra(spectra, times)
        result_spectrum = torch.empty_like(spectra[0])
        ax = self.pe_axis
        last_index = int(result_spectrum.shape[ax])
        indices_array = (last_index * times).astype(int)
        indices = [int(value) for value in indices_array.tolist()]
        indices.append(last_index)
        ini = 0
        for spectrum, fin in zip(spectra, indices, strict=True):
            sel: list[Any] = [slice(None), slice(None), slice(None)]
            sel[ax] = slice(ini, fin)
            result_spectrum[tuple(sel)] = spectrum[tuple(sel)]
            ini = fin
        result_image: torch.Tensor = self.inv_fourier_transform(result_spectrum).real.float()
        return result_image


def _run_torchio_transform(
    transform: tio.Transform,
    data: np.ndarray,
    affine: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Run a TorchIO transform deterministically on 3D (X,Y,Z) or 4D (X,Y,Z,T) data."""
    was_4d = data.ndim == 4
    if was_4d:
        tensor = torch.from_numpy(np.ascontiguousarray(np.moveaxis(data, -1, 0), dtype=np.float32))
    else:
        tensor = torch.from_numpy(np.ascontiguousarray(data[None, ...], dtype=np.float32))

    image = tio.ScalarImage(tensor=tensor, affine=affine)
    cpu_state = torch.random.get_rng_state()
    np_state = np.random.get_state()
    py_state = random.getstate()
    try:
        torch.manual_seed(seed)
        np.random.seed(seed % (2**32 - 1))
        random.seed(seed)
        out_img = transform(image)
    finally:
        torch.random.set_rng_state(cpu_state)
        np.random.set_state(np_state)
        random.setstate(py_state)

    out_arr = out_img.data.detach().cpu().numpy().astype(np.float32, copy=False)
    if was_4d:
        return np.ascontiguousarray(np.moveaxis(out_arr, 0, -1))
    return np.ascontiguousarray(out_arr[0])


class Motion3D(BaseArtifactTransform):
    """3D k-space intra-scan rigid head motion via deterministic CRN-scaled TorchIO Motion.

    Pre-samples unit rotation/translation directions and stratified k-space segment times
    from `ctx.rng`, then scales pose amplitudes smoothly from zero with a power-law curve
    (`4.4 * s^2.25` deg, `3.5 * s^2.25` mm) using cubic B-spline resampling (`bspline`)
    to avoid trilinear low-pass denoising/blur at mild-to-moderate displacements.

    Empirical calibration note:
        Default interior severities are anchored to MR-ART (Naras et al., 2022) clinical
        ratings (`s ≈ 0.40–0.50` → Score 2 moderate motion; `s ≈ 0.70–0.85` → Score 3
        severe motion) while intentionally preserving sub-clinical headroom below Score 2
        (`s < 0.30`) and extreme-motion headroom above Score 3 (`s > 0.85`). Because
        MR-ART is a single-site 3T Siemens Prisma instructed-motion study, all physical
        parameters remain directly overridable via `params` (`degrees`, `translation`,
        `amplitude_scale`, `num_transforms`, `times`, `image_interpolation`) so users can
        simulate regimes well outside MR-ART's observed bounds.
    """

    name = "motion_3d"
    stage = PipelineStage.KSPACE
    supported_modalities = ("T1w", "T2w", "FLAIR")
    qc_weight = 1.15

    # Calibrated zero-intercept power-law amplitude caps (MR-ART Stage 1B)
    DEFAULT_MAX_DEGREES: float = 4.4
    DEFAULT_MAX_TRANSLATION_MM: float = 3.5
    DEFAULT_SEVERITY_EXPONENT: float = 2.25

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        amp_scale = max(0.0, float(self.params.get("amplitude_scale", 1.0)))
        interp = str(self.params.get("image_interpolation", "bspline"))

        deg_param = self.params.get("degrees")
        trans_param = self.params.get("translation")
        times_param = self.params.get("times")

        # Infer segment count from explicit array overrides when num_transforms is omitted
        inferred_n: int | None = None
        if times_param is not None:
            inferred_n = int(len(times_param))
        elif deg_param is not None and not isinstance(deg_param, (int, float, np.integer, np.floating)):
            inferred_n = int(np.asarray(deg_param).shape[0])
        elif trans_param is not None and not isinstance(
            trans_param, (int, float, np.integer, np.floating)
        ):
            inferred_n = int(np.asarray(trans_param).shape[0])

        default_n = 6 if ctx.coupled_trajectory else max(2, int(round(3 + 5 * self.severity)))
        num_transforms = max(1, int(self.params.get("num_transforms", inferred_n or default_n)))

        # Pre-sample CRN unit pose directions & stratified k-space transition times
        signs_r = ctx.rng.choice([-1.0, 1.0], size=(num_transforms, 3))
        mags_r = ctx.rng.uniform(0.45, 1.0, size=(num_transforms, 3))
        signs_t = ctx.rng.choice([-1.0, 1.0], size=(num_transforms, 3))
        mags_t = ctx.rng.uniform(0.45, 1.0, size=(num_transforms, 3))

        if times_param is not None:
            times = np.sort(np.clip(np.asarray(times_param, dtype=np.float64), 0.01, 0.99))
            if len(times) != num_transforms:
                raise ValueError(
                    f"Motion3D `times` length ({len(times)}) must match `num_transforms` ({num_transforms})."
                )
        else:
            edges = np.linspace(0.12, 0.88, num_transforms + 1)
            times = np.array(
                [float(ctx.rng.uniform(edges[i], edges[i + 1])) for i in range(num_transforms)],
                dtype=np.float64,
            )

        scale_curve = self.severity**self.DEFAULT_SEVERITY_EXPONENT
        if deg_param is None:
            max_deg = self.DEFAULT_MAX_DEGREES * scale_curve * amp_scale
            degrees_arr = signs_r * mags_r * max_deg
        elif isinstance(deg_param, (int, float, np.integer, np.floating)):
            max_deg = float(deg_param) * amp_scale
            degrees_arr = signs_r * mags_r * max_deg
        else:
            degrees_arr = np.asarray(deg_param, dtype=np.float64) * amp_scale
            if degrees_arr.shape != (num_transforms, 3):
                raise ValueError(
                    f"Motion3D array `degrees` must have shape ({num_transforms}, 3), got {degrees_arr.shape}."
                )
            max_deg = float(np.max(np.abs(degrees_arr))) if degrees_arr.size else 0.0

        if trans_param is None:
            max_trans = self.DEFAULT_MAX_TRANSLATION_MM * scale_curve * amp_scale
            trans_arr = signs_t * mags_t * max_trans
        elif isinstance(trans_param, (int, float, np.integer, np.floating)):
            max_trans = float(trans_param) * amp_scale
            trans_arr = signs_t * mags_t * max_trans
        else:
            trans_arr = np.asarray(trans_param, dtype=np.float64) * amp_scale
            if trans_arr.shape != (num_transforms, 3):
                raise ValueError(
                    f"Motion3D array `translation` must have shape ({num_transforms}, 3), got {trans_arr.shape}."
                )
            max_trans = float(np.max(np.abs(trans_arr))) if trans_arr.size else 0.0

        pe_axis = int(self.params.get("pe_axis", ctx.pe_axis))
        tfm = _PEAlignedMotion(
            degrees=degrees_arr,
            translation=trans_arr,
            times=times,
            image_interpolation=interp,
            pe_axis=pe_axis,
        )
        ctx.data = np.maximum(
            _run_torchio_transform(tfm, ctx.data, ctx.affine, seed=ctx.spawn_seed()),
            0.0,
        )
        ctx.metadata["gt_motion3d_degrees"] = np.round(degrees_arr, 3).tolist()
        ctx.metadata["gt_motion3d_translation_mm"] = np.round(trans_arr, 3).tolist()
        ctx.metadata["gt_motion3d_times"] = [round(float(t), 4) for t in times]
        return {
            "engine": "torchio.Motion(pe_aligned)",
            "pe_axis": pe_axis,
            "degrees": round(max_deg, 3),
            "translation_mm": round(max_trans, 3),
            "amplitude_scale": round(amp_scale, 4),
            "num_transforms": num_transforms,
            "image_interpolation": interp,
            "times": [round(float(t), 3) for t in times],
        }


class Ghosting3D(BaseArtifactTransform):
    """Periodic k-space ghosting along phase-encoding axis via TorchIO RandomGhosting."""

    name = "ghosting_3d"
    stage = PipelineStage.KSPACE
    supported_modalities = ("T1w", "T2w", "FLAIR")
    qc_weight = 1.05

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        axis = int(self.params.get("axis", ctx.pe_axis))
        default_g = 4 if ctx.coupled_trajectory else max(2, int(round(2 + 4 * self.severity)))
        num_ghosts = int(self.params.get("num_ghosts", default_g))
        amp_scale = float(self.params.get("amplitude_scale", 1.0))
        # Wave 2 zero-intercept power law spans mild clinical periodic ghosting (~0.05-0.25 at low s)
        # up to severe periodic RF/motion instability (~1.20 at s=1.0).
        intensity = float(
            self.params.get("intensity", (1.20 * (self.severity**1.35)) * amp_scale)
        )

        tfm = tio.RandomGhosting(
            num_ghosts=(num_ghosts, num_ghosts),
            axes=(axis,),
            intensity=(intensity * 0.9, intensity),
            p=1.0,
        )
        ctx.data = np.maximum(
            _run_torchio_transform(tfm, ctx.data, ctx.affine, seed=ctx.spawn_seed()),
            0.0,
        )
        return {
            "engine": "torchio.RandomGhosting",
            "axis": axis,
            "num_ghosts": num_ghosts,
            "intensity": round(intensity, 4),
            "amplitude_scale": round(amp_scale, 4),
        }


class Anisotropy(BaseArtifactTransform):
    """Thick-slice / anisotropic resolution degradation via TorchIO RandomAnisotropy."""

    name = "anisotropy"
    stage = PipelineStage.KSPACE
    supported_modalities = ("T1w", "T2w", "FLAIR", "bold", "dwi")
    qc_weight = 0.85

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        axis = int(self.params.get("axis", ctx.slice_axis))
        downsampling = float(self.params.get("downsampling", 1.5 + 3.8 * self.severity))
        max_safe = max(1.5, ctx.spatial_shape[axis] / 8.0)
        downsampling = float(min(downsampling, max_safe))

        tfm = tio.RandomAnisotropy(
            axes=(axis,),
            downsampling=(downsampling, downsampling),
            image_interpolation="linear",
            p=1.0,
        )
        ctx.data = np.maximum(
            _run_torchio_transform(tfm, ctx.data, ctx.affine, seed=ctx.spawn_seed()),
            0.0,
        )
        return {
            "engine": "torchio.RandomAnisotropy",
            "axis": axis,
            "downsampling": round(downsampling, 3),
        }
