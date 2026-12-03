"""Unit and integration tests for BIOLOGICAL_PRE diffeomorphic brain atrophy & volumetrics."""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

from ghibli.biology import (
    apply_diffeomorphic_atrophy,
    extract_structural_volumetrics,
)
from ghibli.config import (
    AtrophyConfig,
    BiologicalTransformConfig,
    OutputConfig,
    SamplingPlanConfig,
    SimulationConfig,
    SiteProfileConfig,
)
from ghibli.io.bids import discover_bids_scans, load_bids_scan
from ghibli.io.orientation import canonicalize_to_ras
from ghibli.pipeline.engine import run_simulation_plan
from ghibli.pipeline.replay import replay_scan


def _load_first_phantom_t1(bids_phantom_dir: Path) -> tuple[np.ndarray, np.ndarray, tuple[float, float, float]]:
    scans = discover_bids_scans(bids_phantom_dir, modalities=["T1w"])
    assert scans
    loaded = load_bids_scan(scans[0])
    return canonicalize_to_ras(loaded.img)


def test_atrophy_zero_target_is_bit_for_bit_noop(bids_phantom_dir: Path) -> None:
    data, affine, zooms = _load_first_phantom_t1(bids_phantom_dir)
    res = apply_diffeomorphic_atrophy(
        data,
        affine,
        zooms,
        AtrophyConfig(target_gm_delta_pct=0.0, pattern="global"),
    )
    assert res.applied is False
    assert np.array_equal(res.warped_data, data)
    assert res.min_jac_det == 1.0
    assert res.realized_gm_delta_pct == 0.0


def test_global_atrophy_monotonic_diffeomorphic_and_icv_conserving(bids_phantom_dir: Path) -> None:
    data, affine, zooms = _load_first_phantom_t1(bids_phantom_dir)

    res_2 = apply_diffeomorphic_atrophy(
        data,
        affine,
        zooms,
        AtrophyConfig(target_gm_delta_pct=-2.0, pattern="global", smooth_sigma_mm=1.8),
    )
    res_6 = apply_diffeomorphic_atrophy(
        data,
        affine,
        zooms,
        AtrophyConfig(target_gm_delta_pct=-6.0, pattern="global", smooth_sigma_mm=1.8),
    )

    assert res_2.applied and res_6.applied
    # Monotonic GM & parenchymal volume contraction matching commanded targets
    assert -3.0 <= res_2.realized_gm_delta_pct <= -1.0
    assert -7.5 <= res_6.realized_gm_delta_pct <= -4.5
    assert res_6.realized_gm_delta_pct < res_2.realized_gm_delta_pct < 0.0

    # Compensatory CSF expansion and negative BPF shift
    assert res_6.realized_csf_delta_pct > res_2.realized_csf_delta_pct > 0.0
    assert res_6.realized_bpf_delta < res_2.realized_bpf_delta < 0.0

    # Topology preservation (strict diffeomorphism, zero folding) & Monro-Kellie ICV conservation
    assert res_2.min_jac_det > 0.4
    assert res_6.min_jac_det > 0.3
    assert abs(res_2.realized_icv_delta_pct) < 1.5
    assert abs(res_6.realized_icv_delta_pct) < 2.0

    # Exterior corner air voxels remain bit-for-bit untouched
    corner_diff = np.abs(res_6.warped_data[:3, :3, :3] - data[:3, :3, :3])
    assert float(np.max(corner_diff)) == 0.0

    # Blind soft-PVE volumetrics recover monotonic BPF and GM drop
    v0 = extract_structural_volumetrics(data, zooms, affine=affine)
    v2 = extract_structural_volumetrics(res_2.warped_data, zooms, affine=affine)
    v6 = extract_structural_volumetrics(res_6.warped_data, zooms, affine=affine)
    assert v6["gm_frac"] < v2["gm_frac"] < v0["gm_frac"]
    assert v6["bpf"] < v2["bpf"] < v0["bpf"]
    assert v6["csf_frac"] > v2["csf_frac"] > v0["csf_frac"]


def test_focal_medial_temporal_atrophy_is_localized(bids_phantom_dir: Path) -> None:
    data, affine, zooms = _load_first_phantom_t1(bids_phantom_dir)

    res = apply_diffeomorphic_atrophy(
        data,
        affine,
        zooms,
        AtrophyConfig(target_gm_delta_pct=-6.0, pattern="medial_temporal", smooth_sigma_mm=1.8),
    )
    assert res.applied
    assert res.min_jac_det > 0.3
    # Focal MTL ROI contracts near target while whole-brain GM shifts much less
    assert -8.0 <= res.realized_roi_gm_delta_pct <= -4.0
    assert abs(res.realized_gm_delta_pct) < 0.75 * abs(res.realized_roi_gm_delta_pct)


def test_biological_pre_pipeline_zero_defect_leakage_and_exact_replay(
    bids_phantom_dir: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "bio_sim"
    cfg = SimulationConfig(
        global_seed=123,
        modalities=["T1w"],
        sampling=SamplingPlanConfig(
            mode="dose_response",
            include_clean_baseline=True,
            dose_severities=[0.0],
            artifacts=[],
            shuffle_run_order=False,
        ),
        sites=[SiteProfileConfig(site_id="TestSite", contrast_gamma=0.95, noise_sigma_rel=0.008)],
        biology=BiologicalTransformConfig(
            atrophy=AtrophyConfig(target_gm_delta_pct=-4.0, pattern="global", smooth_sigma_mm=1.8)
        ),
        output=OutputConfig(save_nifti=True, extract_iqms=True, write_bids_metadata=True),
    )

    scans = discover_bids_scans(bids_phantom_dir, modalities=["T1w"])[:1]
    result = run_simulation_plan(
        bids_dir=bids_phantom_dir,
        config=cfg,
        out_dir=out_dir,
        workers=1,
        scans_override=scans,
    )
    assert result.n_scans_generated == 1

    manifest = pd.read_csv(result.manifest_path, sep="\t")
    row = manifest.iloc[0]
    assert bool(row["bio_applied"]) is True
    assert str(row["bio_atrophy_pattern"]) == "global"
    assert float(row["bio_realized_gm_delta_pct"]) < -2.0
    assert float(row["bio_min_jac_det"]) > 0.3

    # Critical contract: biological phenotype NEVER leaks into technical QC defect burden
    assert float(row["defect_burden"]) == 0.0
    assert int(row["num_artifacts"]) == 0
    assert str(row["primary_artifact"]) == "none"

    # Deterministic replay reproduces the biologically warped + site-transformed volume exactly
    nifti_on_disk = out_dir / str(row["nifti_path"])
    disk_data = np.asarray(nib.load(str(nifti_on_disk)).get_fdata(dtype=np.float32))
    replayed = replay_scan(result.manifest_path, scan_id=str(row["scan_id"]))
    assert np.allclose(replayed.data, disk_data, atol=1e-5)


def test_cli_extract_volumetrics(bids_phantom_dir: Path, tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from ghibli.cli import app

    out_tsv = tmp_path / "vols.tsv"
    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "extract-volumetrics",
            "--bids-dir",
            str(bids_phantom_dir),
            "--out",
            str(out_tsv),
            "--modality",
            "T1w",
            "--device",
            "cpu",
        ],
    )
    assert res.exit_code == 0, res.output
    assert out_tsv.exists()
    df = pd.read_csv(out_tsv, sep="\t")
    assert len(df) == 2
    assert {"vol_icv_ml", "vol_gm_frac", "vol_bpf", "vol_ventricle_frac", "vol_mtl_gm_frac"}.issubset(
        df.columns
    )
    assert (df["vol_bpf"] > 0.0).all()
