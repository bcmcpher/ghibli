"""Unit tests for Stage 3A BIOLOGICAL_PRE focal pathology / lesion synthesis & replay."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from ghibli.biology.lesions import apply_focal_lesion
from ghibli.config import (
    ArtifactSpec,
    BiologicalTransformConfig,
    LesionConfig,
    OutputConfig,
    SamplingPlanConfig,
    SimulationConfig,
    SiteProfileConfig,
)
from ghibli.iqm.structural import extract_structural_iqms
from ghibli.phantoms.synthetic import generate_synthetic_bids_cohort
from ghibli.pipeline.engine import run_simulation_plan
from ghibli.pipeline.replay import replay_scan
from ghibli.synthesis.contrast import invert_t1w_to_t2w


@pytest.fixture(scope="module")
def phantom_t1(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray, np.ndarray, tuple[float, float, float]]:
    bids_dir = tmp_path_factory.mktemp("lesion_phantom_bids")
    generate_synthetic_bids_cohort(bids_dir, n_subjects=1, anat_shape=(64, 72, 64), seed=17)
    t1_path = next(bids_dir.rglob("*_T1w.nii.gz"))
    img = nib.load(str(t1_path))
    data = np.asarray(img.dataobj, dtype=np.float32)
    aff = np.asarray(img.affine, dtype=np.float64)
    zooms = tuple(float(z) for z in img.header.get_zooms()[:3])
    return bids_dir, data, aff, zooms


def test_lesion_zero_volume_is_exact_noop(phantom_t1: tuple) -> None:
    _, data, aff, zooms = phantom_t1
    cfg = LesionConfig(lesion_type="wmh", target_volume_cm3=0.0)
    res = apply_focal_lesion(data, aff, zooms, cfg, modality="T1w", seed=42, device="cpu")
    assert res.applied is False
    assert res.n_lesion_voxels == 0
    assert np.array_equal(res.data, data)


@pytest.mark.parametrize(
    ("lesion_type", "target_cm3", "expected_t1_below_wm"),
    [
        ("wmh", 4.0, True),
        ("ms_plaque", 3.0, True),
        ("tumor", 8.0, True),
        ("resection_cavity", 6.0, True),
        ("stroke", 10.0, True),
        ("fcd", 2.0, True),
    ],
)
def test_all_six_lesion_classes_parametric_t1w(
    phantom_t1: tuple,
    lesion_type: str,
    target_cm3: float,
    expected_t1_below_wm: bool,
) -> None:
    _, data, aff, zooms = phantom_t1
    cfg = LesionConfig(lesion_type=lesion_type, target_volume_cm3=target_cm3, seed=101)
    res = apply_focal_lesion(data, aff, zooms, cfg, modality="T1w", seed=101, device="cpu")
    assert res.applied is True
    assert res.mask_source == "parametric"
    assert res.n_lesion_voxels > 20
    assert res.realized_volume_cm3 > 0.25 * target_cm3
    if expected_t1_below_wm:
        assert res.realized_ratio_to_wm < 1.02
    # Strictly deterministic on repeated calls
    res2 = apply_focal_lesion(data, aff, zooms, cfg, modality="T1w", seed=101, device="cpu")
    assert np.array_equal(res.data, res2.data)
    assert np.array_equal(res.lesion_label_map, res2.lesion_label_map)


def test_tumor_diffeomorphic_mass_effect(phantom_t1: tuple) -> None:
    _, data, aff, zooms = phantom_t1
    cfg = LesionConfig(lesion_type="tumor", target_volume_cm3=8.0, mass_effect_mm=3.5, seed=7)
    res = apply_focal_lesion(data, aff, zooms, cfg, modality="T1w", seed=7, device="cpu")
    assert res.applied is True
    assert res.min_jac_det > 0.14
    assert res.max_disp_mm > 0.2
    # All 3 BraTS tumor compartments present (1=core, 2=edema, 3=enhancing)
    uniq = set(np.unique(res.lesion_label_map).tolist())
    assert {1, 2, 3}.issubset(uniq)


def test_transplanted_real_mask_injection(phantom_t1: tuple, tmp_path: Path) -> None:
    _, data, aff, zooms = phantom_t1
    # Create a synthetic external NIfTI lesion mask (simulating real BraTS/ARC mask)
    ext_mask = np.zeros((48, 48, 48), dtype=np.int16)
    ext_mask[18:30, 18:28, 18:28] = 2
    ext_mask[21:27, 21:25, 21:25] = 1
    mask_path = tmp_path / "ext_tumor_mask.nii.gz"
    nib.save(nib.Nifti1Image(ext_mask, np.eye(4)), str(mask_path))

    cfg = LesionConfig(
        lesion_type="tumor",
        target_volume_cm3=5.0,
        mask_path=str(mask_path),
        hemisphere="left",
    )
    res = apply_focal_lesion(data, aff, zooms, cfg, modality="T1w", seed=55, device="cpu")
    assert res.applied is True
    assert res.mask_source == "transplanted"
    assert res.n_lesion_voxels > 20
    assert {1, 2}.issubset(set(np.unique(res.lesion_label_map).tolist()))


def test_non_monotone_cross_contrast_wmh_t1w_vs_flair(phantom_t1: tuple) -> None:
    """WMH is hypointense on T1w (<1.0x WM) yet strongly hyperintense on FLAIR (>1.35x WM)."""
    _, data, aff, zooms = phantom_t1
    cfg = LesionConfig(lesion_type="wmh", target_volume_cm3=5.0, seed=13)
    res_t1 = apply_focal_lesion(data, aff, zooms, cfg, modality="T1w", seed=13, device="cpu")
    assert res_t1.realized_ratio_to_wm < 0.95

    # Convert clean T1w -> FLAIR with lesion-aware non-monotone override
    flair_res = invert_t1w_to_t2w(
        data,
        aff,
        target="FLAIR",
        seed=13,
        lesion_label_map=res_t1.lesion_label_map,
        lesion_type="wmh",
    )
    les_mask = res_t1.lesion_label_map > 0
    healthy_brain = flair_res.icv_mask & (~les_mask)
    les_med = float(np.median(flair_res.data[les_mask]))
    brain_med = float(np.median(flair_res.data[healthy_brain]))
    # Strongly hyperintense on FLAIR (breaking healthy monotone T1w->FLAIR mapping!)
    assert les_med > 1.35 * brain_med


def test_lesion_pipeline_zero_defect_burden_and_bit_exact_replay(
    phantom_t1: tuple, tmp_path: Path
) -> None:
    bids_dir, _, _, _ = phantom_t1
    out_dir = tmp_path / "sim_out"
    manifest_path = tmp_path / "manifest.tsv"
    sim_cfg = SimulationConfig(
        global_seed=99,
        modalities=["T1w"],
        sites=[SiteProfileConfig(site_id="NativeClean", passthrough=True)],
        biology=BiologicalTransformConfig(
            lesion=LesionConfig(lesion_type="resection_cavity", target_volume_cm3=6.0, seed=99)
        ),
        sampling=SamplingPlanConfig(
            mode="dose_response",
            dose_severities=[0.0],
            artifacts=[ArtifactSpec(name="rician_noise")],
        ),
        output=OutputConfig(save_nifti=True, naming_scheme="acq_blinded"),
    )
    sim_res = run_simulation_plan(
        bids_dir=bids_dir,
        config=sim_cfg,
        out_dir=out_dir,
        manifest_out=manifest_path,
        workers=1,
        device="cpu",
    )
    assert len(sim_res.rows) == 1
    row = sim_res.rows[0]
    assert bool(row["bio_applied"]) is True
    assert row["bio_lesion_type"] == "resection_cavity"
    assert float(row["bio_lesion_realized_cm3"]) > 1.0
    # Pathology in BIOLOGICAL_PRE must NEVER count toward technical defect_burden
    assert float(row["defect_burden"]) == 0.0
    assert int(row["num_artifacts"]) == 0

    # Bit-exact deterministic replay directly from manifest.tsv
    saved_img = nib.load(str(out_dir / str(row["nifti_path"])))
    saved_arr = np.asarray(saved_img.dataobj, dtype=np.float32)
    replayed = replay_scan(manifest_path=manifest_path, scan_id=str(row["scan_id"]), device="cpu")
    assert np.array_equal(saved_arr, replayed.data)


def test_lesion_masked_iqm_extraction_backwards_compat(phantom_t1: tuple) -> None:
    _, data, aff, zooms = phantom_t1
    cfg = LesionConfig(lesion_type="resection_cavity", target_volume_cm3=10.0, seed=21)
    res = apply_focal_lesion(data, aff, zooms, cfg, modality="T1w", seed=21, device="cpu")
    iqm_unmasked = extract_structural_iqms(res.data, zooms=zooms, affine=aff, modality="T1w", device="cpu")
    iqm_masked = extract_structural_iqms(
        res.data,
        zooms=zooms,
        affine=aff,
        modality="T1w",
        exclude_mask=(res.lesion_label_map > 0),
        device="cpu",
    )
    assert np.isfinite(iqm_unmasked["cjv"]) and np.isfinite(iqm_masked["cjv"])
    # Excluding the cavity changes tissue statistics cleanly without breaking global metrics
    assert iqm_unmasked["efc"] == iqm_masked["efc"]
    assert iqm_unmasked["cjv"] != iqm_masked["cjv"]
