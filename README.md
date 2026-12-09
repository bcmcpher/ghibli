# `GHIBLI`: Generative Harmonization & Imaging Benchmark Library for IQMs

**GHIBLI** (`ghibli`) generates **blinded, leakage-free multimodal MRI BIDS datasets** (**T1w, T2w, FLAIR, 4D BOLD fMRI, and 4D DWI**) with controlled scanner/site effects, **coupled Common-Random-Numbers (CRN) dose-response artifact trajectories**, and optional continuous T1w→T2w/FLAIR/EPI contrast synthesis—natively loading and corrupting real `T1w`/`T2w`/`FLAIR`/`BOLD`/`DWI` acquisitions whenever present, while also supporting missing-modality synthesis **from as little as a clean `T1w` scan**.

It combines **MONAI**, **TorchIO**, **DIPY**, **SimpleITK**, and **custom MRI-physics operators** in a strict 7-stage causal acquisition order, records all injected artifact and site weights exclusively in a ground-truth **`manifest.tsv`** (keeping filenames and JSON sidecars completely clean for unbiased manual and AI evaluations), and provides decoupled post-hoc tools for **blind NiPreps-aligned IQM extraction** (MRIQC, fMRIPrep, QSIPrep), **IQM dose-response sensitivity ranking**, and **ComBat / CovBat multi-site harmonization auditing**.

---

## Installation

`ghibli` uses [`uv`](https://docs.astral.sh/uv/) and provides mutually exclusive PyTorch extras so the same `pyproject.toml` supports both **CPU-only** machines and **NVIDIA RTX 50-series (Blackwell `sm_120` / CUDA 12.8)** GPUs.

### Prerequisites
- Python `>= 3.10`
- `uv` (`>= 0.5`)

### CPU-Only Workstation
```bash
uv sync --extra cpu --extra harmonization --group dev
```

### NVIDIA RTX 5080 / Blackwell GPU Workstation (CUDA 12.8)
```bash
uv sync --extra cu128 --extra harmonization --group dev
```

> **Tip (`uv run`)**: After syncing `--extra cpu` or `--extra cu128`, pass `--no-sync` (or the same `--extra`) to `uv run` so `uv` preserves your chosen PyTorch wheel backend instead of re-resolving the default PyPI `torch` wheel.

---

## Input BIDS Structure & Real QC-Passing Scans

Provide a clean baseline BIDS dataset containing one or more real QC-passing subjects with any subset of the supported modalities (`T1w`, `T2w`, `FLAIR`, `bold`, `dwi`). Existing `ses-*` sessions are preserved untouched, and non-RAS scans (e.g., LPS/PIR) automatically have their `PhaseEncodingDirection`, `SliceEncodingDirection`, and voxel-space `.bvec` axes remapped into canonical RAS+ coordinates:

```text
my_bids/
├── dataset_description.json
└── sub-01/
    ├── anat/
    │   ├── sub-01_T1w.nii.gz
    │   ├── sub-01_T1w.json          # Recommended: PhaseEncodingDirection, SliceEncodingDirection
    │   ├── sub-01_desc-brain_mask.nii.gz  # Optional external brain/ICV mask (Option 2)
    │   ├── sub-01_T2w.nii.gz
    │   └── sub-01_FLAIR.nii.gz
    ├── func/
    │   ├── sub-01_task-rest_bold.nii.gz
    │   └── sub-01_task-rest_bold.json
    └── dwi/
        ├── sub-01_dwi.nii.gz
        ├── sub-01_dwi.json
        ├── sub-01_dwi.bval
        └── sub-01_dwi.bvec
```

### Naming Schemes & Zero-Leakage Policy (`output.naming_scheme`)

| Naming Scheme | Output Filename Example | Raw BIDS (`DatasetType`) | Leakage-Free? | Intended Use |
| :--- | :--- | :--- | :--- | :--- |
| `blinded` *(default)* | `sub-01_run-01[_desc-<Site>]_T1w.nii.gz` | `derivative` (`desc`) / `raw` (`none`) | **Yes** (shuffled `run-XX`) | Multi-site & combinatorial human/AI QC benchmarks |
| `acq_blinded` *(dose-response default)* | `sub-01_acq-v01_T1w.nii.gz` | **`raw`** (MRIQC / fMRIPrep / QSIPrep ready) | **Yes** (shuffled opaque `acq-vXX`) | Raw-BIDS dose-response & sensitivity sweeps with **zero severity leakage** |
| `unblinded_validation` *(opt-in only)* | `sub-01_acq-motion3d_run-01_T1w.nii.gz` | **`raw`** | **No** (explicitly embeds artifact & step order) | Internal debugging & visual validation ONLY |

> **Why `unblinded_validation` (and `include_severity_in_acq`) is disabled by default:**
> Embedding artifact identity, monotonic dose order, or severity values in BIDS filenames creates severe label leakage for human raters and vision-language models. Under both `blinded` and `acq_blinded`, filenames, JSON sidecars, and `*_scans.tsv` contain **zero** artifact or severity information—only `manifest.tsv` (saved outside the BIDS root via `--manifest-out`) maps each `acq-vXX` / `run-XX` scan to its `trajectory_id`, `target_artifact`, `dose_step`, `dose_level`, `baseline_scan_id`, and `sev_*` weights. Setting `include_severity_in_acq: true` is rejected by Pydantic unless `naming_scheme: unblinded_validation` is explicitly chosen.

- **DWI motion & `.bvec` behavior**: By default (`rotate_dwi_bvecs: false`), simulated inter-volume DWI motion leaves `.bvec` files **unrotated**, mirroring raw scanner acquisitions. Set `sampling.rotate_dwi_bvecs: true` when simulating motion-corrected/preprocessed datasets.
- **Real-scan noise calibration (`sampling.noise_calibration`)**: Defaults to `"excess_variance"`, estimating native baseline noise $\sigma_0$ on real QC-passing scans and subtracting it in quadrature when injecting `rician_noise` (while keeping $s=0$ untouched bit-for-bit under `sites: []` / `passthrough: true`).

---

## Quickstart (CLI)

### 1. (Optional) Standalone Continuous T1w → T2w / EPI Contrast Conversion
Convert a clean T1w NIfTI into continuous `T2w`, fat-suppressed $T_2^*$ `bold_s0`, or spin-echo `dwi_b0` contrast using N4ITK bias correction + ICV/bone/scalp separation (with optional external brain mask) + monotone decreasing PCHIP spline anchored to Bloch tissue signals:
```bash
uv run --no-sync ghibli convert-contrast \
  --t1w ./sub-01_T1w.nii.gz \
  --brain-mask ./sub-01_desc-brain_mask.nii.gz \
  --target T2w \
  --out ./sub-01_converted_T2w.nii.gz
```

### 2. (Optional) Complete Missing Modalities on Real Subjects or Synthesize a Cohort
Preserve real subjects' existing QC-passing modalities untouched (zero warp) and sequentially synthesize only missing modalities (`T1w → T2w → anti-aliased downsample → BOLD / DWI`):
```bash
uv run --no-sync ghibli synthesize-cohort \
  --seed-bids ./real_qc_passing_bids \
  --out ./completed_multimodal_bids \
  --preserve-real \
  --workers 4 \
  --device auto
```
Or expand **3–5+ structural seeds** into $N$ anatomically distinct warped subjects:
```bash
uv run --no-sync ghibli synthesize-cohort \
  --seed-bids ./clean_structural_seeds \
  --out ./synthetic_clean_cohort \
  --config configs/synthesize_cohort.yaml \
  --n-subjects 12 \
  --workers 4 \
  --device auto
```
*(Or create a quick offline synthetic phantom cohort for smoke tests via `uv run --no-sync ghibli init-phantom --out ./demo_bids --n-subjects 4`.)*

### 3. Generate Coupled Dose-Response or Multi-Site Blinded BIDS Scans + `manifest.tsv`
**Coupled dose-response sensitivity sweep (real QC-passing scans, raw-BIDS `acq_blinded`, passthrough $s=0$ baseline):**
```bash
uv run --no-sync ghibli generate \
  --bids-dir ./completed_multimodal_bids \
  --config configs/dose_response_sensitivity.yaml \
  --out-dir ./dose_bids \
  --manifest-out ./dose_manifest.tsv \
  --workers 4 \
  --device auto
```

**Multi-site factorial benchmark:**
```bash
uv run --no-sync ghibli generate \
  --bids-dir ./demo_bids \
  --config configs/default_multimodal.yaml \
  --out-dir ./demo_out \
  --manifest-out ./demo_manifest.tsv \
  --workers 4 \
  --device auto
```

### 3b. (Optional) Deterministic Zero-Disk Replay (`ghibli replay`)
Every `manifest.tsv` row records complete deterministic replay provenance (`seed`, `site_seed`, `coupled_trajectory`, `rotate_dwi_bvecs`, `noise_calibration`, `planned_artifacts_json`, and `brain_mask_path`) alongside `simulation_config_resolved.yaml`, with CPU-anchored Gaussian RNG draws for cross-device reproducibility. When running large sweeps with `output.save_nifti: false`, any simulated scan can be recreated bit-for-bit on demand from the read-only source NIfTI:
```bash
uv run --no-sync ghibli replay \
  --manifest ./demo_manifest.tsv \
  --scan-id sub-01_run-01_desc-Siemens3T32ch_T1w \
  --out ./replayed_scan.nii.gz
```

### 4. Independently Extract Blind NiPreps IQMs & Structural Volumetrics (or Run Real MRIQC / fMRIPrep / QSIPrep)
```bash
uv run --no-sync ghibli extract-iqms \
  --bids-dir ./dose_bids \
  --out ./dose_iqms.tsv \
  --workers 4

# Optional: blind intracranial soft-PVE volumetrics (ICV, GM/WM/CSF, BPF, ventricles, MTL)
uv run --no-sync ghibli extract-volumetrics \
  --bids-dir ./dose_bids \
  --out ./dose_volumetrics.tsv \
  --modality T1w \
  --workers 4
```

### 5. Analyze IQM Sensitivity Across Increasing Artifact Intensities
```bash
uv run --no-sync ghibli analyze-sensitivity \
  --manifest ./dose_manifest.tsv \
  --iqms ./dose_iqms.tsv \
  --out-dir ./dose_sensitivity_report \
  --modality T1w
```
Works with both `ghibli extract-iqms` TSVs and external **MRIQC / fMRIPrep / QSIPrep** group TSVs. Outputs `sensitivity_summary.tsv`, `sensitivity_matrix.tsv`, `sensitivity_report.json`, `sensitivity_heatmap.png`, and `dose_response_curves.png` (within-trajectory Spearman $\rho$, standardized slope, Cohen's $d$, Minimum Detectable Severity / LoD, and cross-artifact specificity).

### 6. Audit ComBat, CovBat & PCNtoolkit Normative Multi-Site Harmonization
```bash
uv run --no-sync ghibli verify-harmonization \
  --manifest ./demo_manifest.tsv \
  --iqms ./demo_iqms.tsv \
  --out-dir ./demo_harmonization_audit \
  --modality T1w \
  --include-normative \
  --out-of-sample
```
*(Omit `--include-normative` for ComBat vs. CovBat only; pass `--include-normative` with `--extra normative` installed to include PCNtoolkit Sinh-Arcsinh Warped BLR $Z$-scores and the two-stage `W-BLR + CovBat` Hybrid; pass `--out-of-sample` for strict leakage-free in-fold CV fitting each harmonizer exclusively on training folds.)*

### 7. (Optional) Benchmark Deterministic IQM Baseline
```bash
uv run --no-sync ghibli benchmark-deterministic \
  --manifest ./demo_manifest.tsv \
  --iqms ./demo_iqms.tsv \
  --out-dir ./demo_qc_benchmark \
  --modality T1w
```

---

## Supported Artifacts & Modality Compatibility

All artifacts map normalized severity $s \in [0, 1]$ monotonically to physical parameters (with Common-Random-Numbers trajectory coupling in `dose_response` mode) and execute in strict physical causal order (**Site Pre $\to$ Spatial/Field/4D $\to$ K-Space $\to$ Bias Field $\to$ Noise/Drift $\to$ Post-Recon Cropping/Defacing**):

| Artifact Name | Modalities | Engine | Physical Phenomenon |
| :--- | :--- | :--- | :--- |
| `motion_3d` | `T1w`, `T2w`, `FLAIR` | TorchIO (`Motion`, MR-ART calibrated) | Intra-scan 3D k-space rigid head motion (zero-intercept calibrated curve + unrestricted physical overrides) |
| `motion_4d` | `bold`, `dwi` | Custom (`dynamic4d`) | Inter-volume 6-DOF drift + jerks, Power FD, BOLD spin-history, unrotated DWI `.bvec` |
| `ghosting_3d` | `T1w`, `T2w`, `FLAIR` | TorchIO (`RandomGhosting`) | Periodic PE-axis k-space ghosting |
| `nyquist_n2_ghost` | `bold`, `dwi` | Custom (`kspace`) | EPI odd/even $k_{\text{PE}}$ phase-error $N/2$-shifted ghost |
| `wrap_around` | All 5 | Custom (`kspace`) | PE-axis FOV fold-over / circular aliasing |
| `bias_field` | All 5 | MONAI (`RandBiasField`) | Smooth 3D polynomial $B_1$ intensity inhomogeneity |
| `rf_spike` | All 5 | MONAI (`KSpaceSpikeNoise`) | Controlled k-space RF spikes (herringbone striping; transient in 4D) |
| `susceptibility_metal` | `T1w`, `T2w`, `FLAIR` | Custom (`physics`) | Localized 3D magnetic dipole void + bright pile-up rim + readout warp |
| `epi_susceptibility` | `bold`, `dwi` | Custom (`physics`) | Orbitofrontal/temporal $B_0$ PE distortion + Jacobian modulation + $T_2^*$ dropout |
| `eddy_currents_dwi` | `dwi` | Custom (`physics`) | Gradient-direction (`bvec`/`bval`) correlated PE shear/scale/translation |
| `dwi_slice_dropout` | `dwi` | Custom (`dynamic4d`) | High-$b$ intra-TR slice-wise signal dropout ("venetian blind") |
| `rician_noise` | All 5 | MONAI (`RandRicianNoise`) + Custom NC-$\chi$ | Magnitude Rician / multi-coil Non-Central $\chi$ noise (`excess_variance` or `additive`) |
| `temporal_drift` | `bold` | Custom (`noise`) | Low-frequency polynomial & sinusoidal BOLD scanner drift |
| `fov_cropping` | All 5 | Custom (`spatial`) | Superior/inferior/anterior/posterior brain slab cutoff (`zero_slab` or `truncate_matrix`) |
| `gibbs_ringing` | All 5 | MONAI (`GibbsNoise`) | Hard k-space low-pass truncation edge ringing |
| `anisotropy` | All 5 | TorchIO (`RandomAnisotropy`) | Thick-slice through-plane downsampling |
| `defacing_damage` | `T1w`, `T2w`, `FLAIR` | Custom (`spatial`) | Post-noise zero-valued RAS+ facial/orbitofrontal/ear defacing cuts |

---

## Getting Started Tutorial & End-to-End Verification

To verify all working paths from **any single clean 3D T1w NIfTI** (modality conversion to `T2w`/`FLAIR`/`bold`/`dwi`, all 17 artifacts at low/mid/high severities, multi-site simulation, IQM sensitivity, harmonization audit, and visual QA contact sheets), see [tutorials/getting_started/README.md](tutorials/getting_started/README.md):

```bash
uv run --no-sync python tutorials/getting_started/run_all.py \
  --t1w /path/to/clean_T1w.nii.gz \
  --out-dir tutorial_output/my_run \
  --workers 4
```

*(Pass `--use-phantom` to run end-to-end with zero external data.)*

---

## Empirical Benchmarks (MR-ART vs. Official MRIQC 24.0.2)

`benchmarks/01_mriqc_alignment.py` cross-validates `ghibli`'s blind structural IQM extractor (**v2**: EVAC+ ICV mask, 4-level N4ITK `FWHM=0.15`, spatial-MRF 3-class GMM, AFNI `3dFWHMx`) against official **MRIQC 24.0.2** and human motion ratings (Score 1/2/3) across all **436 MR-ART T1w scans** (148 subjects; **5.30 s/scan effective** on 4 CPU workers, ~100–150× faster than MRIQC).

- **Strong metric-level alignment (14 STRONG / 4 MODERATE / 4 GAP across 22 shared IQMs):**
  - Cross-sectional Spearman $\rho$: `cjv` **+0.983**, `summary_bg_stdv` **+0.975**, `summary_bg_p95` **+0.971**, `snrd_total` **+0.959**, `inu_med` **+0.958**, `cnr` **+0.941**, `wm2max` **+0.923**, `inu_range` **+0.913**, `fwhm_avg` **+0.827**, `fber` **+0.820**.
  - Within-subject paired motion deltas (`n = 288` pairs): `Δcjv` **+0.979**, `Δefc` **+0.967**, `Δcnr` **+0.960**, `Δinu_range` **+0.951**, `Δwm2max` **+0.887**, `Δfwhm_avg` **+0.855**, `Δsnrd_total` **+0.840**, `Δsnr_wm` **+0.771**.
- **Human motion discrimination & multivariate 5-fold subject-grouped CV parity:** `ghibli_shared` achieves **Macro-F1 = 0.747** / **QWK = 0.842** / **AUC (1 vs 2+3) = 0.940** / **AUC (3 vs 1+2) = 0.962** (vs. official **MRIQC 24.0.2**: `0.755` / `0.849` / `0.953` / `0.969`), matching or exceeding MRIQC's univariate Score 1 vs. 3 AUC on `cjv` (`0.988`), `snrd_total` (`0.998`), `cnr` (`0.968`), and `snr_wm` (`0.973`).

- **Stage 1B Empirical `motion_3d` Calibration (`benchmarks/02_motion_calibration.py`, `n = 25` clean MR-ART Score 1 subjects × 8 severities):** Calibrates PE-axis-aligned `Motion3D` (`4.4·s^2.25` deg, `3.5·s^2.25` mm, `n = 6` coupled k-space segments along `ctx.pe_axis`, `bspline` interpolation) so interior severities anchor cleanly to empirical MR-ART clinical grades (composite Score 2 crossing `s* = 0.464`, Score 3 `s* = 0.753`, within-subject monotonicity `ρ = 0.91–1.00`, smooth out-of-subject MR-ART classifier transfer `E[Score]: 1.29 → 1.87 → 2.60 → 3.00`) while preserving sub-clinical and above-Score-3 headroom plus unrestricted physical overrides (`amplitude_scale`, `degrees`, `translation`, `num_transforms`, `times`, `image_interpolation`, `pe_axis`).

- **Stage 2 Multi-Site Empirical Grounding, BOLD IQM v2 & Wave 1/2 Calibration (`benchmarks/03a_empirical_site_variance.py`, `benchmarks/03_harmonization_benchmark.py`):** Grounded across **1,230 real traveling-subject scans** (**ON-Harmony `ds004712`** `T1w`/`T2w`/`bold`/`dwi`, **SRPBS** 12 scanners `T1w`/`bold` + official MRIQC, and **SPINS `ds003011`** 3 mid-study scanner upgrades). Upgraded `SiteProfileConfig` with optional 4D EPI/DWI baselines and explicit site-vs-session `bias_field`/`rician_noise` decomposition, re-anchored Wave 1 & Wave 2 artifacts to smooth zero-intercept curves with `amplitude_scale` overrides, grounded `configs/sites_catalog.yaml` to 6 calibrated scanner profiles, and aligned **BOLD IQM v2** (`3dClipLevel` EPI automask + Nichols 2017 / Nipype robust DVARS) across all 405 SRPBS scans (`dvars_std` ρ `+0.947`, `dvars_nstd` `+0.962`, `tsnr` `+0.944`, `snr` `+0.854`, image-only `fd_mean` `+0.867`).

- **Stage 2B–2G Cross-Site Automated QC Transfer, 4-Modality `SHASH HBR` / `W-BLR` Normative Harmonization & DWI `b0_tsnr` (`benchmarks/04*.py`):** Quantifies raw unseen-scanner FPR collapse (`56%–100%` across 24+ real scanners), validates `DWI` against `ON-Harmony` FSL `eddy_qc` (`n = 165`) and `SPINS` containerized `QSIPrep 1.0.1 + FSL eddy` (`30/30`), introduces vendor-invariant within-brain **`b0_tsnr`** (`ρ: -0.461 → +0.889`, `3/3` upgrade parity), and benchmarks **`PCNtoolkit` Warped-BLR + CovBat Hybrid**, full 4-modality MCMC **`SHASH HBR`** (`0.0%` Shapiro non-Gaussian on `ON-Harmony T1w`/`bold`; `RF AUC 0.662 T2w / 0.517 bold`; `+0.244` higher strict-OOS `defect_burden R²` under confounding via hierarchical partial pooling; plus small-$N$ OOS CovBat failure analysis), and **Mode B unseen-site transfer** (`Stage 2G`: `8.5%–17.0%` real FPR, `Macro-F1 = 0.803` under Prevalence Shift, `n_cal = 4–5` calibration plateau).

- **Stage 2H–2I Full-Circle Mirror Twins, 3D & 4D `TSTR` & Official `MRIQC 24.0.2` External Audit (`benchmarks/05*.py`, `benchmarks/06*.py`):** Pairs every real finding with a simulated mirror twin; demonstrates 100% cross-cohort `ON-Harmony → ALL 436 Real MR-ART` `TSTR` (`quantile-pseudo CovBat + RF`: **`Macro-F1 = 0.765`, `QWK = 0.866`, `AUC = 0.954`**, `99.0%` of full-real `TRTR` `QWK` ceiling), 4D zero-shot `TSTR` (`Sim BOLD → 405 Real SRPBS` `fd ≥ 0.20 mm AUC = 0.820`; `Sim DWI → 30 Real SPINS` `eddy mean_fd ρ = +0.659`), exact `ρ = ±1.000` official containerized `MRIQC 24.0.2` monotonicity across all primary synthetic ramps, and `0.241 σ` (Score 2) / `0.422 σ` (Score 3) Wasserstein overlap with matched A/P air-ghosting orientation.

- **Stage 3B Longitudinal Diffeomorphic Atrophy & Biological Covariate Grounding (`src/ghibli/biology/`, `benchmarks/07_stage3b_atrophy_and_covariates.py`):** Adds `PipelineStage.BIOLOGICAL_PRE` (strictly upstream of `SITE_PRE`, excluded from `defect_burden`, bit-exact `ghibli replay`) with Monro-Kellie ICV-conserving global/MTL/frontal atrophy (`r = 0.9998`, `min det(J) = 0.229 > 0`, `|ΔICV| ≤ 0.58%`, zero `LR` QC FPR inflation), longitudinal `Trio → Prisma` upgrade recovery (`QC-Gated CovBat + Year MAE = 0.00264/yr`), real `MR-ART` `Age`/`Sex` preservation under 6-site confounding (`ComBat (No Covars)` erases 50% of Sex ICV `d`; `CovBat (Age + Sex)` restores `d = 1.785` & cuts site `η²` `16×`), and Reuter et al. (2015) motion pseudo-atrophy separation (`AUC = 0.992 LR / 0.911 HGB`).

- **Stage 3A Multi-Pathology Focal Lesions, Non-Monotone Contrast Physics & Lesion-Aware QC (`src/ghibli/biology/lesions.py`, `benchmarks/08*.py`):** Empirically grounded across **8 open-access clinical lesion cohorts** (`275` mask-annotated multi-contrast patients + `530` intact whole-head scans incl. all `170` 5-scanner `WMH 2017` patients across unseen `GE 1.5T` & `Philips PET/MR`); adds parametric & real-mask-transplanted `BIOLOGICAL_PRE` lesion injection (`LesionConfig`, diffeomorphic tumor mass effect `min det(J) = 0.180`, non-monotone `T1w → FLAIR/T2w` contrast overrides, bit-exact `ghibli replay`) plus **lesion-masked IQMs (`exclude_mask`)** that slash simulated artifact-free pathology FPR (`80 cm³` tumor `41.7% → 8.3%`, `105 cm³` stroke `25.0% → 0.0%`), cut 6-site simulated WMH selection bias **`2.4×`** (`-6.47% → -2.73%`), and reduce real 5-scanner `WMH 2017` `wblr_prob_LR` bias `-21%` (`0.326 → 0.256`), externally verified via official containerized `MRIQC 24.0.2` across `20` real multi-pathology scans, `18` synthetic scans, and all `20/20` unseen `GE 1.5T` & `Philips PET/MR` WMH scans (`0` crashes; `GE 1.5T` Raw FPR `70–100% → 10–30%` under Mode B `W-BLR`).

- **Stage 4 Comprehensive Blind IQM Suite (+32 Cross-Tool IQMs) & Large-Scale Real-Cohort Validation (`benchmarks/09*.py`, `n = 2,055` new scans across `IXI`, `OASIS-2`, and `ABIDE-I` + `871` multimodal parity checks):** Expands blind single-scan IQMs across all modalities (QSIPrep `cs_dmri` `dwi_contrast_ratio`/`fixel_coherence`/`fixel_chain_length`/`gradient_table_ratio` + Veraart MP-PCA; AFNI `gcor`/fBIRN `sfnr`/XCP-D `fd_dvars_corr`; CAT12 `cat_ncr`/`cat_icr`/`cat_res`, MRIQC `rpve_*`/`gsr_*`, MRQy `laplacian_var`/`tenengrad`, `gibbs_ringing_index`, `intensity_clip_fraction`) and validates across **IXI Lifespan** (`n = 563`, ages `20–86`, 3 hospital scanners: `CovBat Age+Sex OOS RF AUC = 0.550`, `Age ↔ GM_frac r = -0.817`; `SHASH HBR Skew = 0.069, SW% = 10.5%`; age-conditioned Mode B `W-BLR` eliminates healthy-aging FPR drift `ρ: +0.500 → +0.033`), **OASIS-2 Longitudinal** (`373` sessions / `150` subjects + `60` retest pairs: blind `BPF ↔ nWBV ρ = 0.894`, longitudinal `AD vs CN ΔBPF d = -0.735, AUC = 0.696` beating official `nWBV 0.606`, scan-rescan `ICC = 0.92–0.99`, staggered real-OASIS-2 upgrade stress test `motion AUC = 0.995` and `QC-Gated CovBat+Year` halving slope MAE `0.00193 → 0.00101/yr`), **ABIDE-I** (`1,101` scans, `17` sites, Esteban et al. 2017 human ratings: `SHASH HBR` lowest `RF Site AUC = 0.815 / Skew = 0.108`; `ghibli Expanded-31` beats Official MRIQC in LOSO — `0.753` per-site vs. `0.728`, new `rpve_wm` #3 univariately at `AUC = 0.740`; single-scanner `MR-ART` Mode B `W-BLR` reaches `0.798` pooled / `0.745` per-site with zero ABIDE-I fail labels; 60-scan synthetic `TSTR` `0.689` per-site), and **multimodal new-IQM real parity** (`SPINS` DWI `100%` flipped-`.bvec` detection & `3/3` `mppca_b0_snr` upgrade parity; `SRPBS` BOLD `gcor r = 0.962` vs. official MRIQC; `MR-ART` `cat_ncr` Score 1 vs. 3 `AUC = 0.984`).

- **Priority 2 / Track 2B Distributional, Longitudinal, Optimal-Transport & GPU `Adv-cVAE` Harmonization (`src/ghibli/harmonization/distributional.py`, `benchmarks/10a_priority2b_distributional_harmonization.py`):** Benchmarks 10 strictly leakage-free in-fold OOS methods (`ComBat-GAM`, `Longitudinal ComBat`, `Quantile W1`, `Ledoit-Wolf Bures-Wasserstein OT`, `Quantile + BW-OT`, GPU `Adversarial cVAE` on RTX 5080 vs. `ComBat`/`CovBat`/`W-BLR`): `Quantile + BW-OT` achieves the lowest `OOS RF Site AUC` across all 4 `ON-Harmony` modalities (`T1w 0.659`, `T2w 0.695`, `bold 0.536`, `dwi 0.701`) and 17-site `ABIDE-I` (`0.749`), `Longitudinal ComBat` maximizes traveling-subject 1-NN re-identification (`63.6% T1w`, `52.1% dwi`), and `Ledoit-Wolf BW-OT` (`R² = 0.853 / 0.560`) + GPU `Adv-cVAE` (`R² = 0.860 / 0.568`, `RF AUC 0.392 / 0.689`) eliminate small-$N$ `CovBat` OOS collapse (`R² = -3.86 / -3.52`).

- **Priority 2 / Track 2A Containerized External Downstream Audits (`benchmarks/10b`–`10e`):**
  - **Uniform `MRIQC 24.0.2` (`68/68` scans across `ABIDE-I`, `IXI`, `OASIS-2`, `SPINS` T1w+BOLD):** `21.7×` T1w / `59.5×` BOLD speedup; documents major `MRIQC 0.9 → 24.0.2` version drift on `ABIDE-I` (`fber ρ = -0.644` sign flip, `qi_1` collapse to `0.0` across all 62 T1w, 2× `cjv`/`cnr`/`snr` median shift) and strong `ghibli ↔ MRIQC 24.0.2` parity (`wm2max 0.951`, `cjv 0.883`, `SPINS` BOLD median `|ρ| = 0.886`).
  - **`SynthSeg 2.0` (`258/258` scans across `IXI`, `OASIS-2`, `MR-ART` + `Motion3D` twins, `Stage 3A` lesions):** Validates `ghibli` volumetrics (`eTIV ρ = 0.951`, `BPF 0.903`, `OASIS-2` longitudinal `BPF` slope `ρ = 0.653`), proves raw SynthSeg 99-ROI volumes retain 3-vendor batch effects (`RF Site AUC = 0.663 → 0.212` under `Quantile+BW-OT`), and exposes a double dissociation in `SynthSeg --qc` (blind to real `MR-ART` motion `ρ = -0.159, AUC = 0.542` despite `-1.4%` cortical / `-1.7%` hippocampal pseudo-atrophy, yet heavily confounded by stroke/resection lesions `ρ = -0.817 / -0.783`).
  - **`FastSurfer` GPU + `recon-surf` (`30/30` scans, `6` matched `MR-ART` subjects × Real Score 1/2/3 + `ghibli Motion3D` twins):** Confirms Reuter et al. (2015) cortical thinning parity (`Real Score 3: -5.46%` thickness / `-11.80%` cortex vol / `ΔEuler = -103.8` vs. `ghibli s = 0.75: -6.66%` / `-13.98%` / `ΔEuler = -99.5`; 3×–6× stronger motion bias than `SynthSeg 2.0`), with 5.5s blind `ghibli` IQMs matching 10-minute FreeSurfer `Euler number` (`cjv ρ = -0.809`, `cat_ncr` real motion `AUC = 0.972 / 1.000` vs. `Euler 0.958 / 1.000`).
  - **`fMRIPrep 24.1.1 + XCP-D 0.10.0` (`20/20` BOLD runs across `4` `ON-Harmony` 3-vendor traveling subjects + `ghibli Motion4D`/`GhostDrift`):** `11.6s` blind `ghibli` 4D IQMs (`~47×` faster) track official `fMRIPrep` confounds (`global_signal_cv ρ = +0.973`, `fd_dvars_corr ↔ FD ρ = +0.770`, `fd_mean ρ = +0.663`), beat `fMRIPrep` `FD`/`DVARS` on corrupted-run detection (`gsr_y / tsnr AUC = 0.948` vs. `0.708 / 0.635`), prove `Motion4D (s=0.65)` distorts Schaefer-100 connectomes (`r = 0.668`, `MAE = 0.259 z`) almost as strongly as switching vendors (`GE 0.601`, `Philips 0.560`), cut `QC-FC` edge bias `3.9×` (`6.18% → 1.58%`), and achieve `100%` corrupted recall (`0%` FPR) for blind QC-gated 3-vendor connectome fingerprinting (`58.3% Raw → 66.7% ComBat/BW-OT`, `Δr = +0.114 → +0.179`).

- **Priority 2 / Track 2D Dual-Index Scanner-Invariant Quality (`src/ghibli/iqm/quality_index.py`, CLI `ghibli qc-index`, `docs/site_invariant_iqms.md`, `benchmarks/10f`–`10h`):** Decouples scan quality into single-scan scanner-agnostic **`Q_abs ∈ [0, 100]`** (Tier-1 self-normalized IQMs with convex clean between-site penalty `wᵀ Σ_site w`, built-in 17-site `ABIDE-I` T1w preset) and site-/arbitrary-covariate-calibrated **`Q_rel_pct ∈ [0, 100]`** (exact $\chi^2_p$ survival percentile + `z_rel` + per-IQM `top3_culprits`). Boosts 17-site `ABIDE-I` unseen-site pooled LOSO AUC (`0.685 → 0.760` zero-shot `Q_abs` / `0.768` Dual-Index, beating `ComBat`/`CovBat`/`BW-OT`/`W-BLR` `0.652–0.687`), detects **whole-site hardware failure (`AUC = 0.820` T1w, `0.892` BOLD) where every harmonized-IQM method is blind (`0.494–0.552`)**, cuts unseen `IXI` 3-vendor leakage `4.7×` (`η²: 0.497 → 0.106`) and `SRPBS` 12-scanner BOLD leakage `5.6×` (`0.671 → 0.121`), calibrates non-circularly to `FastSurfer` (`-1.48%` thinning & `-36.9` Euler per 10-pt `Q_abs` drop; gating cuts thinning bias `2.2×` and `SynthSeg` pseudo-atrophy `3.0×`), proves `Q_rel_pct` small-$N$ (`AUC 0.975–0.990` at `n = 8–12`) & contamination robustness, verifies **`20/20` (`100%`) SHA-256 bit-exact zero-disk `ghibli replay`** across all 5 modalities (`13,661×` measured / `64,428×` 1,000-scan compression), and extends both OT harmonization (`Longitudinal Quantile + BW-OT` beating `Longitudinal ComBat` on both site removal and 1-NN identity) and longitudinal within-subject delta QC (`ΔQ_abs` `0.840` / `Q_rel_delta_pct` `0.877` vs. cross-sectional `0.726` on `OASIS-2`).

- **Priority 2 / Track 2C GPU Image-Space Deep Learning Competitors (`benchmarks/11a`–`11c`, RTX 5080):**
  - **MONAI 3D CNN Automated QC (`11a`):** `3D ResNet18` & `3D DenseNet121` match `ghibli` IQMs within-site on `MR-ART` (`QWK 0.859 / 0.877`), but collapse catastrophically zero-shot onto 17-site `ABIDE-I` (`AUC 0.414 / 0.453`, `83%–85%` clean FPR) and `Stage 3A` lesions (`33%–42%` FPR, `78%–89%` tumor/resection); even when trained directly on 17-site `ABIDE-I`, 3D CNNs reach only `0.609 / 0.638` unseen-site AUC (`IXI η² 0.684–0.744`), decisively outperformed by 17-weight convex **`Q_abs` (`0.760`, `IXI η² 0.106`)** and **`Dual-Index` (`0.768`)**.
  - **3D Residual U-Net Image-Space Harmonization + Official `SynthSeg 2.0` (`11b`, `100/100` runs):** Trained on `80` co-registered `ON-Harmony` traveling-subject pairs, pixel-level `3D U-Net` degrades `Q_abs` (`75.6 → 46.7`) and SSIM (`0.870 → 0.640`), fails to reduce cross-scanner `SynthSeg` 99-ROI volume CV (`1.018% Raw → 1.024% UNet3D` vs. **`0.489%` feature-space `BW-OT` / `Longitudinal BW-OT`**), worsens unseen `IXI` `cnr η²` (`0.191 → 0.644`), and **erases unseen clinical pathology (`96.2%` of chronic `ARC` stroke CNR and `61.7%` of `WMH 2017` CNR lost)** while `SynthSeg` cortex volume drift looks deceptively small (`0.19%–0.36%`).
  - **Genuine `MU-Diff` Multi-Contrast Diffusion-GAN vs. `ghibli` 3D Physics (`11c`, `ds007045` GBM + `WMH 2017`):** `MU-Diff` (`NCSNpp + NCSNpp_adaptive`, `41.87M` params, `26.9–39.8 min` RTX 5080 training) achieves higher in-domain whole-brain SSIM (`0.858` GBM 3-contrast / `0.834` WMH in-domain), whereas zero-training **`ghibli` 3D physics (`0s` GPU training, `0.91–1.59s` CPU, bit-exact `recipe.json` replay)** beats 3-contrast `MU-Diff` by **`+4.08 dB` within-tumor PSNR (`17.41` vs. `13.33 dB`)** and halves tumor-contrast error (`1.58` vs. real `1.44`, `MU-Diff 1.19`) from a single `T1w` + mask; meanwhile zero-shot cross-pathology `MU-Diff (GBM → WMH)` **completely erases WMH (`Ratio/WM = 1.000`, `Lesion PSNR 9.72 dB`)**, and `ghibli` outperforms even in-domain `T1w`-only `MU-Diff` on `Singapore`/`Utrecht` WMH contrast (`1.50–1.55` vs. real `1.42–1.47`, `MU-Diff 1.10–1.21`).

See [benchmarks/README.md](benchmarks/README.md) for the complete Stage 1A–Priority 2C tables and all tracked aggregate reference baselines under [`benchmarks/references/`](benchmarks/references/).

---

## Development & Quality Checks

```bash
# Static type checking (mypy with pydantic plugin)
uv run --no-sync mypy src/ghibli

# Linting (ruff)
uv run --no-sync ruff check src tests

# Full offline unit & integration test suite
uv run --no-sync pytest -v
```
