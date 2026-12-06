"""Unit & physical-monotonicity tests for all 11 3D structural MRI artifacts."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from ghibli.artifacts.base import ScanContext
from ghibli.artifacts.registry import create_artifact
from ghibli.io.bids import discover_bids_scans, load_bids_scan
from ghibli.io.orientation import (
    canonicalize_to_ras,
    compute_anatomical_priors,
    resolve_encoding_axes,
)
from ghibli.iqm.structural import extract_structural_iqms
from ghibli.pipeline.labels import compute_fidelity_metrics

STRUCTURAL_ARTIFACTS = [
    "motion_3d",
    "ghosting_3d",
    "wrap_around",
    "bias_field",
    "rf_spike",
    "susceptibility_metal",
    "rician_noise",
    "fov_cropping",
    "gibbs_ringing",
    "anisotropy",
    "defacing_damage",
]


def _make_t1_context(bids_phantom_dir: Path, seed: int = 100) -> tuple[ScanContext, np.ndarray]:
    scans = discover_bids_scans(bids_phantom_dir, modalities=["T1w"])
    loaded = load_bids_scan(scans[0])
    data, affine, zooms = canonicalize_to_ras(loaded.img)
    pe, ro, sl = resolve_encoding_axes(loaded.sidecar, "T1w")
    priors = compute_anatomical_priors(data)
    ctx = ScanContext(
        data=data.copy(),
        affine=affine.copy(),
        zooms=zooms,
        modality="T1w",
        pe_axis=pe,
        readout_axis=ro,
        slice_axis=sl,
        priors=priors,
        rng=np.random.default_rng(seed),
        seed=seed,
        device="cpu",
    )
    return ctx, data


@pytest.mark.parametrize("artifact_name", STRUCTURAL_ARTIFACTS)
def test_structural_artifact_runs_and_is_deterministic(
    bids_phantom_dir: Path, artifact_name: str
) -> None:
    ctx_a, clean = _make_t1_context(bids_phantom_dir, seed=202)
    ctx_b, _ = _make_t1_context(bids_phantom_dir, seed=202)

    rec_a = create_artifact(artifact_name, severity=0.65).apply(ctx_a)
    rec_b = create_artifact(artifact_name, severity=0.65).apply(ctx_b)

    assert rec_a.name == artifact_name
    assert rec_a.severity == pytest.approx(0.65)
    assert np.all(np.isfinite(ctx_a.data))
    assert np.allclose(ctx_a.data, ctx_b.data, rtol=1e-4, atol=1e-3)
    assert float(np.mean(np.abs(ctx_a.data - clean))) > 1e-3
    assert rec_a.params == rec_b.params


def test_rician_noise_degrades_snrd_monotonically(bids_phantom_dir: Path) -> None:
    snrds = []
    bg_means = []
    for sev in (0.0, 0.35, 0.85):
        ctx, _ = _make_t1_context(bids_phantom_dir, seed=303)
        create_artifact("rician_noise", severity=sev).apply(ctx)
        iqm = extract_structural_iqms(ctx.data, zooms=ctx.zooms)
        snrds.append(iqm["snrd_total"])
        bg_means.append(iqm["summary_bg_mean"])

    assert snrds[0] > snrds[1] > snrds[2]
    assert bg_means[0] < bg_means[1] < bg_means[2]


def test_bias_field_increases_inu_and_cjv(bids_phantom_dir: Path) -> None:
    ctx_clean, _ = _make_t1_context(bids_phantom_dir, seed=404)
    iqm_clean = extract_structural_iqms(ctx_clean.data, zooms=ctx_clean.zooms)

    ctx_sev, _ = _make_t1_context(bids_phantom_dir, seed=404)
    create_artifact("bias_field", severity=0.85).apply(ctx_sev)
    iqm_sev = extract_structural_iqms(ctx_sev.data, zooms=ctx_sev.zooms)

    assert iqm_sev["inu_range"] > iqm_clean["inu_range"] * 1.4
    assert iqm_sev["cjv"] > iqm_clean["cjv"]


def test_anisotropy_increases_slice_fwhm(bids_phantom_dir: Path) -> None:
    ctx_clean, _ = _make_t1_context(bids_phantom_dir, seed=505)
    iqm_clean = extract_structural_iqms(ctx_clean.data, zooms=ctx_clean.zooms)

    ctx_aniso, _ = _make_t1_context(bids_phantom_dir, seed=505)
    create_artifact("anisotropy", severity=0.85).apply(ctx_aniso)
    iqm_aniso = extract_structural_iqms(ctx_aniso.data, zooms=ctx_aniso.zooms)

    assert iqm_aniso["fwhm_z"] > iqm_clean["fwhm_z"]


def test_defacing_damage_is_post_noise_zero_and_reduces_retention(bids_phantom_dir: Path) -> None:
    ctx, clean = _make_t1_context(bids_phantom_dir, seed=606)
    create_artifact("rician_noise", severity=0.30).apply(ctx)
    iqm_before = extract_structural_iqms(ctx.data, zooms=ctx.zooms)

    rec = create_artifact(
        "defacing_damage", severity=0.85, params={"pattern": "anterior_wedge"}
    ).apply(ctx)

    assert rec.params["brain_voxels_damaged_pct"] > 5.0
    fid = compute_fidelity_metrics(clean, ctx.data, ctx.priors)
    assert fid["brain_mask_retention"] < 0.95

    # Blind image-only anterior_inferior_zero_ratio jumps strictly from ~0 to >0.10
    iqm_after = extract_structural_iqms(ctx.data, zooms=ctx.zooms)
    assert iqm_before["anterior_inferior_zero_ratio"] < 0.01
    assert iqm_after["anterior_inferior_zero_ratio"] > 0.10


def test_fov_cropping_truncate_matrix_updates_affine(bids_phantom_dir: Path) -> None:
    ctx, clean = _make_t1_context(bids_phantom_dir, seed=707)
    orig_shape = ctx.data.shape
    orig_origin = ctx.affine[:3, 3].copy()

    rec = create_artifact(
        "fov_cropping",
        severity=0.75,
        params={"side": "inferior", "mode": "truncate_matrix"},
    ).apply(ctx)

    assert ctx.data.shape[2] < orig_shape[2]
    assert ctx.affine[2, 3] > orig_origin[2]
    assert rec.params["brain_voxels_clipped_pct"] > 5.0
    fid = compute_fidelity_metrics(clean, ctx.data, ctx.priors)
    assert fid["brain_mask_retention"] < 0.96


def test_structural_iqm_v2_mriqc_identities_and_schema(bids_phantom_dir: Path) -> None:
    """Verify Structural IQM v2 3-class identities, intensity harmonization, and schema version."""
    from ghibli.iqm.extractor import iqm_schema_name

    assert iqm_schema_name("T1w") == "nipreps_mriqc_structural_v2"
    ctx, _ = _make_t1_context(bids_phantom_dir, seed=808)
    iqm = extract_structural_iqms(ctx.data, zooms=ctx.zooms, affine=ctx.affine)

    # Exact MRIQC snr_total identity: mean of CSF, GM, WM SNRs
    expected_snr_total = (iqm["snr_csf"] + iqm["snr_gm"] + iqm["snr_wm"]) / 3.0
    assert iqm["snr_total"] == pytest.approx(expected_snr_total, abs=1e-4)

    # T1w tissue ordering & harmonization scale (p95(v_corr[icv]) -> 1000)
    assert iqm["summary_csf_mean"] < iqm["summary_gm_mean"] < iqm["summary_wm_mean"]
    assert 600.0 <= iqm["summary_wm_mean"] <= 1200.0
    assert 0.0 < iqm["wm2max"] <= 1.2
    assert iqm["cjv"] > 0.0 and iqm["cnr"] > 0.0
    assert iqm["fwhm_avg"] == pytest.approx(
        (iqm["fwhm_x"] + iqm["fwhm_y"] + iqm["fwhm_z"]) / 3.0, abs=1e-4
    )


def test_evac_device_bridged_module_roundtrips_cpu_tensors() -> None:
    """Verify _DeviceBridgedModule bridges CPU inputs/outputs cleanly on CPU and CUDA."""
    import torch

    from ghibli.synthesis.brain_mask import _DeviceBridgedModule

    target_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    inner = torch.nn.Conv3d(1, 2, kernel_size=3, padding=1)
    bridged = _DeviceBridgedModule(inner, target_dev)
    x_cpu = torch.randn(1, 1, 8, 8, 8, dtype=torch.float32)
    out = bridged(x_cpu)
    assert out.device.type == "cpu"
    assert not out.requires_grad
    assert out.shape == (1, 2, 8, 8, 8)
    assert np.all(np.isfinite(out.numpy()))


def test_motion_3d_calibrated_curve_and_unrestricted_overrides(bids_phantom_dir: Path) -> None:
    """Verify Motion3D zero-intercept CRN calibration and unrestricted physical overrides."""
    # 1. Coupled CRN trajectory: strictly monotonic pose caps and image deviation, identical times
    degs: list[float] = []
    diffs: list[float] = []
    times_seen: list[list[float]] = []
    for sev in (0.15, 0.45, 0.75, 1.0):
        ctx, clean = _make_t1_context(bids_phantom_dir, seed=909)
        ctx.coupled_trajectory = True
        rec = create_artifact("motion_3d", severity=sev).apply(ctx)
        degs.append(float(rec.params["degrees"]))
        diffs.append(float(np.mean(np.abs(ctx.data - clean))))
        times_seen.append(list(rec.params["times"]))
        assert rec.params["image_interpolation"] == "bspline"
        assert rec.params["num_transforms"] == 6

    assert degs[0] < 0.25 < degs[1] < degs[2] < degs[3]
    assert diffs[0] < diffs[1] < diffs[2] < diffs[3]
    assert all(t == times_seen[0] for t in times_seen[1:])

    # 2. amplitude_scale extends smoothly beyond MR-ART default range with identical CRN directions
    ctx_base, _ = _make_t1_context(bids_phantom_dir, seed=909)
    ctx_base.coupled_trajectory = True
    rec_base = create_artifact("motion_3d", severity=0.80).apply(ctx_base)

    ctx_scaled, _ = _make_t1_context(bids_phantom_dir, seed=909)
    ctx_scaled.coupled_trajectory = True
    rec_scaled = create_artifact(
        "motion_3d", severity=0.80, params={"amplitude_scale": 3.0}
    ).apply(ctx_scaled)
    assert rec_scaled.params["degrees"] == pytest.approx(rec_base.params["degrees"] * 3.0, abs=0.01)
    assert rec_scaled.params["translation_mm"] == pytest.approx(
        rec_base.params["translation_mm"] * 3.0, abs=0.01
    )

    # 3. Direct unrestricted physical overrides (extreme angles, explicit arrays, custom times & interp)
    exact_deg = [[12.0, -8.0, 5.0], [-10.0, 6.0, -4.0], [15.0, 0.0, -9.0]]
    exact_tr = [[9.0, -4.0, 3.0], [-7.0, 5.0, -2.0], [11.0, -3.0, 6.0]]
    exact_times = [0.22, 0.51, 0.78]
    ctx_ext, clean_ext = _make_t1_context(bids_phantom_dir, seed=910)
    rec_ext = create_artifact(
        "motion_3d",
        severity=0.25,
        params={
            "degrees": exact_deg,
            "translation": exact_tr,
            "times": exact_times,
            "image_interpolation": "linear",
        },
    ).apply(ctx_ext)
    assert rec_ext.params["num_transforms"] == 3
    assert rec_ext.params["degrees"] == pytest.approx(15.0, abs=1e-3)
    assert rec_ext.params["translation_mm"] == pytest.approx(11.0, abs=1e-3)
    assert rec_ext.params["image_interpolation"] == "linear"
    assert ctx_ext.metadata["gt_motion3d_degrees"] == exact_deg
    assert ctx_ext.metadata["gt_motion3d_translation_mm"] == exact_tr
    assert ctx_ext.metadata["gt_motion3d_times"] == exact_times
    assert float(np.mean(np.abs(ctx_ext.data - clean_ext))) > 1e-2

    # 4. Shape mismatch raises ValueError cleanly
    ctx_err, _ = _make_t1_context(bids_phantom_dir, seed=911)
    with pytest.raises(ValueError, match="times"):
        create_artifact(
            "motion_3d", severity=0.5, params={"num_transforms": 4, "times": [0.2, 0.6]}
        ).apply(ctx_err)


def test_wave2_zero_intercept_and_amplitude_scale_overrides(bids_phantom_dir: Path) -> None:
    """Wave 2 structural artifacts exhibit smooth low-severity floors and respect amplitude_scale."""
    # ghosting_3d
    ctx_g_lo, _ = _make_t1_context(bids_phantom_dir, seed=920)
    rec_g_lo = create_artifact("ghosting_3d", severity=0.15).apply(ctx_g_lo)
    ctx_g_hi, _ = _make_t1_context(bids_phantom_dir, seed=920)
    rec_g_hi = create_artifact("ghosting_3d", severity=0.75).apply(ctx_g_hi)
    ctx_g_sc, _ = _make_t1_context(bids_phantom_dir, seed=920)
    rec_g_sc = create_artifact("ghosting_3d", severity=0.50, params={"amplitude_scale": 1.5}).apply(
        ctx_g_sc
    )
    assert 0.0 < rec_g_lo.params["intensity"] < 0.12 < rec_g_hi.params["intensity"]
    assert rec_g_sc.params["amplitude_scale"] == pytest.approx(1.5)

    # gibbs_ringing
    ctx_gb_lo, _ = _make_t1_context(bids_phantom_dir, seed=921)
    rec_gb_lo = create_artifact("gibbs_ringing", severity=0.10).apply(ctx_gb_lo)
    ctx_gb_hi, _ = _make_t1_context(bids_phantom_dir, seed=921)
    rec_gb_hi = create_artifact("gibbs_ringing", severity=0.75).apply(ctx_gb_hi)
    assert 0.01 < rec_gb_lo.params["alpha"] < 0.20 < rec_gb_hi.params["alpha"]

    # wrap_around
    ctx_w_lo, _ = _make_t1_context(bids_phantom_dir, seed=922)
    rec_w_lo = create_artifact("wrap_around", severity=0.15).apply(ctx_w_lo)
    ctx_w_hi, _ = _make_t1_context(bids_phantom_dir, seed=922)
    rec_w_hi = create_artifact("wrap_around", severity=0.75).apply(ctx_w_hi)
    assert 0.01 < rec_w_lo.params["wrap_fraction"] < 0.05 < rec_w_hi.params["wrap_fraction"]

    # fov_cropping
    ctx_f_lo, _ = _make_t1_context(bids_phantom_dir, seed=923)
    rec_f_lo = create_artifact(
        "fov_cropping", severity=0.15, params={"side": "inferior"}
    ).apply(ctx_f_lo)
    ctx_f_hi, _ = _make_t1_context(bids_phantom_dir, seed=923)
    rec_f_hi = create_artifact(
        "fov_cropping", severity=0.75, params={"side": "inferior"}
    ).apply(ctx_f_hi)
    assert 0.01 < rec_f_lo.params["crop_fraction"] < 0.05 < rec_f_hi.params["crop_fraction"]

    # defacing_damage exposes subtle 0.5-3.5% orbitofrontal tip nicking at s=0.15
    ctx_d_lo, _ = _make_t1_context(bids_phantom_dir, seed=924)
    rec_d_lo = create_artifact(
        "defacing_damage", severity=0.15, params={"pattern": "anterior_wedge"}
    ).apply(ctx_d_lo)
    ctx_d_hi, _ = _make_t1_context(bids_phantom_dir, seed=924)
    rec_d_hi = create_artifact(
        "defacing_damage", severity=0.80, params={"pattern": "anterior_wedge"}
    ).apply(ctx_d_hi)
    assert 0.3 <= rec_d_lo.params["brain_voxels_damaged_pct"] <= 4.0
    assert (
        rec_d_hi.params["brain_voxels_damaged_pct"]
        > rec_d_lo.params["brain_voxels_damaged_pct"] + 5.0
    )


def test_t2w_and_flair_structural_iqm_polarity_and_identities(bids_phantom_dir: Path) -> None:
    """Verify T2w and FLAIR full-covariance GMM polarity ordering and MRIQC SNR identities."""
    ctx, _ = _make_t1_context(bids_phantom_dir, seed=930)
    t1 = ctx.data.astype(np.float32)
    mask = ctx.priors.brain_mask
    # Construct a synthetic T2w phantom by inverting tissue contrast inside the head
    head_max = float(np.percentile(t1[mask], 99.0))
    t2 = np.where(t1 > 0.05 * head_max, np.maximum(head_max * 1.15 - t1, 5.0), t1).astype(
        np.float32
    )

    iqm_t2 = extract_structural_iqms(t2, zooms=ctx.zooms, affine=ctx.affine, modality="T2w")
    assert iqm_t2["summary_wm_mean"] < iqm_t2["summary_gm_mean"] < iqm_t2["summary_csf_mean"]
    assert iqm_t2["snr_total"] == pytest.approx(
        (iqm_t2["snr_csf"] + iqm_t2["snr_gm"] + iqm_t2["snr_wm"]) / 3.0, abs=1e-4
    )
    assert iqm_t2["fwhm_avg"] > 0.0 and iqm_t2["cnr"] > 0.0 and iqm_t2["snrd_total"] > 0.0

    iqm_fl = extract_structural_iqms(t1, zooms=ctx.zooms, affine=ctx.affine, modality="FLAIR")
    assert iqm_fl["summary_csf_mean"] < iqm_fl["summary_wm_mean"] < iqm_fl["summary_gm_mean"]
    assert iqm_fl["snr_total"] == pytest.approx(
        (iqm_fl["snr_csf"] + iqm_fl["snr_gm"] + iqm_fl["snr_wm"]) / 3.0, abs=1e-4
    )


def test_motion3d_ghosting_aligns_with_pe_axis() -> None:
    """Verify Motion3D k-space segment transitions smear ghosting strictly along `pe_axis`."""
    g = np.mgrid[:64, :64, :64]
    r = np.sqrt((g[0] - 32) ** 2 + (g[1] - 32) ** 2 + (g[2] - 32) ** 2)
    vol = (r < 14).astype(np.float32) * 100.0
    aff = np.eye(4, dtype=np.float64)
    priors = compute_anatomical_priors(vol)

    for pe in (0, 1, 2):
        ctx = ScanContext(
            data=vol.copy(),
            affine=aff,
            zooms=(1.0, 1.0, 1.0),
            modality="T1w",
            pe_axis=pe,
            readout_axis=(pe + 1) % 3,
            slice_axis=(pe + 2) % 3,
            priors=priors,
            rng=np.random.default_rng(7),
            seed=7,
            device="cpu",
        )
        rec = create_artifact("motion_3d", severity=0.75).apply(ctx)
        assert rec.params["pe_axis"] == pe

        corridor_energies = []
        for ax in (0, 1, 2):
            m = np.abs(g[ax] - 32) >= 18
            for other in (0, 1, 2):
                if other != ax:
                    m &= np.abs(g[other] - 32) <= 10
            corridor_energies.append(float(np.mean(ctx.data[m] ** 2)))

        assert int(np.argmax(corridor_energies)) == pe
        other_max = max(e for i, e in enumerate(corridor_energies) if i != pe)
        assert corridor_energies[pe] > max(other_max * 20.0, 1.0)
