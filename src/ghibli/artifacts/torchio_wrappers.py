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


class _PEAlignedTremorMotion:
    """Continuous periodic/quasi-periodic k-space tremor simulator along `pe_axis`.

    Synthesizes `n_phase_bins` rigid 3D pose volumes spanning one full elliptical tremor
    oscillation cycle (cubic B-spline SimpleITK resampling), transforms each to 3D k-space,
    and splices every individual phase-encoding line `k_pe` according to the instantaneous
    4-6 Hz resting-tremor phase modulated by a slow waxing/waning envelope.
    """

    def __init__(
        self,
        peak_degrees: np.ndarray,
        peak_translation_mm: np.ndarray,
        orth_degrees: np.ndarray,
        orth_translation_mm: np.ndarray,
        tremor_hz: float,
        phase0_rad: float,
        mod_hz: float,
        mod_phase_rad: float,
        scan_duration_sec: float,
        pe_axis: int = 1,
        n_phase_bins: int = 12,
        image_interpolation: str = "bspline",
    ) -> None:
        self.peak_degrees = np.asarray(peak_degrees, dtype=np.float64)
        self.peak_translation_mm = np.asarray(peak_translation_mm, dtype=np.float64)
        self.orth_degrees = np.asarray(orth_degrees, dtype=np.float64)
        self.orth_translation_mm = np.asarray(orth_translation_mm, dtype=np.float64)
        self.tremor_hz = float(tremor_hz)
        self.phase0_rad = float(phase0_rad)
        self.mod_hz = float(mod_hz)
        self.mod_phase_rad = float(mod_phase_rad)
        self.scan_duration_sec = float(scan_duration_sec)
        self.pe_axis = int(pe_axis)
        self.n_phase_bins = max(4, int(n_phase_bins))
        self.image_interpolation = str(image_interpolation)

    def apply_array(self, data: np.ndarray, affine: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(np.ascontiguousarray(data[None, ...], dtype=np.float32))
        image = tio.ScalarImage(tensor=tensor, affine=affine)
        sitk_img = image.as_sitk()

        # Build phase-binned transforms along the tremor ellipse + baseline stationary pose
        phases = np.linspace(0.0, 2.0 * np.pi, self.n_phase_bins, endpoint=False)
        deg_bins = (
            np.sin(phases)[:, None] * self.peak_degrees[None, :]
            + np.cos(phases)[:, None] * self.orth_degrees[None, :]
        )
        trans_bins = (
            np.sin(phases)[:, None] * self.peak_translation_mm[None, :]
            + np.cos(phases)[:, None] * self.orth_translation_mm[None, :]
        )
        helper = tio.Motion(
            degrees=deg_bins,
            translation=trans_bins,
            times=np.linspace(0.05, 0.95, self.n_phase_bins),
            image_interpolation=self.image_interpolation,
        )
        transforms = helper.get_rigid_transforms(deg_bins, trans_bins, sitk_img)
        resampled = helper.resample_images(sitk_img, transforms, self.image_interpolation)

        # Stationary spectrum (index 0 in TorchIO resample_images) and M tremor phase spectra
        spectra: list[torch.Tensor] = []
        for img in resampled:
            arr = sitk.GetArrayFromImage(img).transpose()  # (Z,Y,X) -> (X,Y,Z)
            spectra.append(helper.fourier_transform(torch.from_numpy(arr)))

        base_spec = spectra[0]
        phase_specs = spectra[1:]
        m_bins = len(phase_specs)

        ax = self.pe_axis
        n_pe = int(base_spec.shape[ax])
        # Linear phase-encoding acquisition timeline across k-space
        t_lines = np.linspace(0.0, self.scan_duration_sec, n_pe, dtype=np.float64)
        inst_phase = (2.0 * np.pi * self.tremor_hz * t_lines + self.phase0_rad) % (2.0 * np.pi)
        bin_idx = (np.rint(inst_phase / (2.0 * np.pi) * m_bins).astype(int)) % m_bins

        # Waxing/waning resting-tremor amplitude envelope in [0.45, 1.0]
        env = 0.725 + 0.275 * np.sin(2.0 * np.pi * self.mod_hz * t_lines + self.mod_phase_rad)

        result_spec = torch.empty_like(base_spec)
        for k in range(n_pe):
            sel: list[Any] = [slice(None), slice(None), slice(None)]
            sel[ax] = k
            w = float(env[k])
            b = int(bin_idx[k])
            result_spec[tuple(sel)] = (1.0 - w) * base_spec[tuple(sel)] + w * phase_specs[b][
                tuple(sel)
            ]

        result_img: torch.Tensor = helper.inv_fourier_transform(result_spec).real.float()
        return np.asarray(result_img.detach().cpu().numpy(), dtype=np.float32)


class Motion3D(BaseArtifactTransform):
    """3D k-space intra-scan rigid head motion via deterministic CRN-scaled TorchIO Motion.

    Supports two motion profiles via `params["motion_profile"]`:
      - `"step_jerks"` (default): MR-ART calibrated discrete k-space segment transitions
        (`4.4 * s^2.25` deg, `3.5 * s^2.25` mm, cubic B-spline).
      - `"tremor"`: Parkinson's disease continuous periodic/quasi-periodic resting tremor
        (`4-6 Hz`, default `tremor_hz ~ Uniform(4.0, 6.0)` Hz) with slow waxing/waning
        modulation applied continuously line-by-line across k-space `pe_axis` via
        phase-binned 3D Fourier synthesis, producing dense phase-encoding ringing and blur.
    """

    name = "motion_3d"
    stage = PipelineStage.KSPACE
    supported_modalities = ("T1w", "T2w", "FLAIR")
    qc_weight = 1.15

    # Calibrated zero-intercept power-law amplitude caps (MR-ART Stage 1B)
    DEFAULT_MAX_DEGREES: float = 4.4
    DEFAULT_MAX_TRANSLATION_MM: float = 3.5
    DEFAULT_SEVERITY_EXPONENT: float = 2.25

    # PD resting tremor amplitude caps (smaller peak displacement, continuous across all PE lines)
    TREMOR_MAX_DEGREES: float = 2.4
    TREMOR_MAX_TRANSLATION_MM: float = 2.0
    TREMOR_SEVERITY_EXPONENT: float = 1.75

    def _apply_tremor_impl(self, ctx: ScanContext) -> dict[str, Any]:
        amp_scale = max(0.0, float(self.params.get("amplitude_scale", 1.0)))
        interp = str(self.params.get("image_interpolation", "bspline"))
        pe_axis = int(self.params.get("pe_axis", ctx.pe_axis))
        n_phase_bins = max(6, int(self.params.get("n_phase_bins", 12)))
        scan_dur = max(10.0, float(self.params.get("scan_duration_sec", 240.0)))

        # Pre-sample CRN tremor frequency, phases, and coupled nodding/yaw axis directions
        sampled_hz = float(ctx.rng.uniform(4.0, 6.0))
        tremor_hz = float(self.params.get("tremor_hz", sampled_hz))
        phase0 = float(self.params.get("phase0_rad", ctx.rng.uniform(0.0, 2.0 * np.pi)))
        mod_hz = float(self.params.get("mod_hz", ctx.rng.uniform(0.08, 0.25)))
        mod_phase = float(ctx.rng.uniform(0.0, 2.0 * np.pi))

        # Dominant pitch/yaw nodding tremor + smaller orthogonal coupling (elliptical trajectory)
        rot_dir = ctx.rng.normal(0.0, 1.0, size=3) * np.array([1.0, 0.45, 0.70])
        rot_dir /= float(np.linalg.norm(rot_dir)) + 1e-8
        orth_rot_dir = np.cross(rot_dir, np.array([0.0, 1.0, 0.0]))
        if float(np.linalg.norm(orth_rot_dir)) < 1e-4:
            orth_rot_dir = np.array([0.0, 0.0, 1.0])
        orth_rot_dir /= float(np.linalg.norm(orth_rot_dir)) + 1e-8

        trans_dir = ctx.rng.normal(0.0, 1.0, size=3) * np.array([0.45, 0.90, 1.0])
        trans_dir /= float(np.linalg.norm(trans_dir)) + 1e-8
        orth_trans_dir = np.cross(trans_dir, np.array([1.0, 0.0, 0.0]))
        if float(np.linalg.norm(orth_trans_dir)) < 1e-4:
            orth_trans_dir = np.array([0.0, 1.0, 0.0])
        orth_trans_dir /= float(np.linalg.norm(orth_trans_dir)) + 1e-8

        scale_curve = self.severity**self.TREMOR_SEVERITY_EXPONENT
        deg_param = self.params.get("degrees")
        trans_param = self.params.get("translation")
        max_deg = (
            float(deg_param) * amp_scale
            if isinstance(deg_param, (int, float, np.integer, np.floating))
            else self.TREMOR_MAX_DEGREES * scale_curve * amp_scale
        )
        max_trans = (
            float(trans_param) * amp_scale
            if isinstance(trans_param, (int, float, np.integer, np.floating))
            else self.TREMOR_MAX_TRANSLATION_MM * scale_curve * amp_scale
        )

        peak_deg = rot_dir * max_deg
        orth_deg = orth_rot_dir * (0.30 * max_deg)
        peak_trans = trans_dir * max_trans
        orth_trans = orth_trans_dir * (0.30 * max_trans)

        tfm = _PEAlignedTremorMotion(
            peak_degrees=peak_deg,
            peak_translation_mm=peak_trans,
            orth_degrees=orth_deg,
            orth_translation_mm=orth_trans,
            tremor_hz=tremor_hz,
            phase0_rad=phase0,
            mod_hz=mod_hz,
            mod_phase_rad=mod_phase,
            scan_duration_sec=scan_dur,
            pe_axis=pe_axis,
            n_phase_bins=n_phase_bins,
            image_interpolation=interp,
        )
        ctx.data = np.maximum(tfm.apply_array(ctx.data, ctx.affine), 0.0)
        ctx.metadata["gt_motion3d_profile"] = "tremor"
        ctx.metadata["gt_motion3d_tremor_hz"] = round(tremor_hz, 3)
        ctx.metadata["gt_motion3d_peak_degrees"] = np.round(peak_deg, 3).tolist()
        ctx.metadata["gt_motion3d_peak_translation_mm"] = np.round(peak_trans, 3).tolist()
        return {
            "engine": "custom.PEAlignedTremorMotion",
            "motion_profile": "tremor",
            "pe_axis": pe_axis,
            "tremor_hz": round(tremor_hz, 3),
            "mod_hz": round(mod_hz, 3),
            "scan_duration_sec": round(scan_dur, 1),
            "n_phase_bins": n_phase_bins,
            "degrees": round(max_deg, 3),
            "translation_mm": round(max_trans, 3),
            "amplitude_scale": round(amp_scale, 4),
            "image_interpolation": interp,
        }

    def _apply_impl(self, ctx: ScanContext) -> dict[str, Any]:
        profile = str(self.params.get("motion_profile", "step_jerks")).strip().lower()
        if profile == "tremor":
            return self._apply_tremor_impl(ctx)
        if profile != "step_jerks":
            raise ValueError(
                f"Unknown Motion3D motion_profile={profile!r}. Choose 'step_jerks' or 'tremor'."
            )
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
