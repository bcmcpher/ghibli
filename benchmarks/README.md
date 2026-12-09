# `ghibli` Empirical Benchmarks

Reproducible benchmark scripts, lightweight aggregate reference baselines, and documentation validating `ghibli`'s built-in IQMs, artifact physics, multi-site harmonization, and interoperability against real datasets (such as MR-ART + official MRIQC 24.0.2).

> **Repository Hygiene:** Only lightweight Python scripts, YAML configs, documentation, and small aggregate reference JSONs (`benchmarks/references/`, no subject-level rows) live under `benchmarks/`. All generated datasets, extracted IQMs, MRIQC derivatives, figures, and reports are written to `benchmark_output/` (gitignored) or any custom `--out-dir` outside the repository.

## Benchmark Suite

| Script | Stage | Status | Description |
| :--- | :--- | :--- | :--- |
| `01_mriqc_alignment.py` | **Stage 1A** | **Completed (v1 & v2)** | Cross-validates `ghibli extract-iqms` against official **MRIQC 24.0.2** (`group_T1w.tsv`) and human ratings (`scores.tsv`) across all 436 MR-ART scans, reporting cross-sectional & within-subject motion-delta alignment, Score 1/2/3 ROC-AUC parity, and empirical motion-delta quantiles for Stage 1B calibration. |
| `02_motion_calibration.py` | **Stage 1B** | **Completed (v1)** | Empirically calibrates coupled CRN `motion_3d` dose-response curves against MR-ART Score 2/3 IQM delta IQRs and out-of-subject MR-ART clinical classifier transfer (`n = 25` Score 1 subjects × 8 severities = 200 scans), while verifying sub-clinical & above-Score-3 headroom and unrestricted physical parameter overrides. |
| `03a_empirical_site_variance.py` | **Stage 2 (2.1)** | **Completed (v1)** | Extracts blind `ghibli` IQMs across **1,055 real traveling-subject scans** (`ON-Harmony ds004712`, `SRPBS`, `SPINS ds003011`) across `T1w`, `bold`, and `dwi`, decomposing between-scanner, hardware-upgrade (`Trio → Prisma`), and within-scanner scan-rescan variance, plus 12-scanner `T1w` & `bold` cross-validation against official SRPBS MRIQC TSVs. |
| `03_harmonization_benchmark.py` | **Stage 2 (2.3)** | **Completed (v1)** | Non-circular validation of `configs/sites_catalog.yaml` (6 empirically grounded profiles), 4D EPI/DWI scanner baselines, and site-vs-session `bias_field`/`rician_noise` decomposition against real traveling-subject cohorts, comparing `Raw → ComBat → CovBat` site removal and `defect_burden R²` preservation across `T1w`, `bold`, and `dwi`. |
| `04_cross_site_qc_transfer.py` | **Stage 2B** | **Completed (v1)** | Benchmarks cross-site automated QC transfer (`Raw` vs. `ComBat` vs. `CovBat`) across 3 regimes: (1) real MR-ART Prisma QC model deployed onto 26 real unseen scanners (`ON-Harmony`, `SRPBS`, `SPINS`), (2) zero-shot MR-ART transfer onto 6 curated simulated scanners + prevalence-shift stress test, and (3) multimodal `T1w`/`bold`/`dwi` Leave-One-Site-Out & single-site defect regression. |
| `04b_nonlinear_and_robust_qc_transfer.py` | **Stage 2C** | **Completed (v1)** | Compares linear (`LR`/`Ridge`) vs. nonlinear (`RF`/`HGB`) QC models, zero-target-label prevalence-robust harmonization (`Trimmed` & `Iterative Pseudo-Clean`), and `ON-Harmony` IQMs vs. biological biomarkers (`FreeSurfer`, `DTI TBSS FA`, `rs-FC`). |
| `04c_dwi_t2w_qa_and_rsfc_benchmark.py` | **Stage 2D** | **Completed (v1)** | External `ON-Harmony` DWI (`eddy_qc`), `T2w`, and BOLD QA alignment, 4-modality vs. 4-biomarker Shapiro-Wilk non-Gaussianity audit, and seeded resting-state FC QC-gated harmonization (`n = 108` runs). |
| `04d_pcntoolkit_harmonization_benchmark.py` | **Stage 2E** | **Completed (v1)** | Head-to-head comparison of `ComBat`, `CovBat`, `PCNtoolkit` Sinh-Arcsinh Warped-BLR (`Y_harm` & $Z$-scores), and 2-stage `Hybrid (W-BLR Z + CovBat)` across real `ON-Harmony` (`T1w`/`T2w`/`bold`/`dwi`) and confounded 6-site simulated cohorts. |
| `04e_spins_qsiprep_dwi_alignment.py` | **Stage 2F** | **Completed (v1+wbSNR)** | Cross-validates `ghibli`'s blind raw-DWI IQMs (including vendor-invariant within-brain `b0_tsnr` & `snr_shell_high_wb`) against full containerized `pennlinc/qsiprep:1.0.1` + FSL `eddy` (`repol` + `cnr_maps`) across all `n = 30` `SPINS` traveling-subject scans (6 scanners, 2 vendors, 3 upgrades) and `n = 165` `ON-Harmony` scans (8 scanners, 3 vendors). |
| `04f_pcntoolkit_mode_b_transfer.py` | **Stage 2G** | **Completed (v1)** | Evaluates `PCNtoolkit` Mode B unseen-site normative transfer (`BLR` fit on clean reference scans + `BLR.transfer` per unseen scanner, Iterative Pseudo-Clean W-BLR Transfer, Hybrid `W-BLR + CovBat`, zero-defect-label Mahalanobis anomaly scoring, and clinical $n_{\text{cal}}$ calibration curves) across `MR-ART -> 24 real unseen scanners` and `6 simulated scanners` (Balanced & Prevalence-Shift). |
| `05_full_circle_mirror_twins.py` | **Stage 2H** | **Completed (v1)** | Full-circle real-vs-simulated supplemental mirror twins: `SPINS` DWI hardware-upgrade & GE air-masking mirror + DIPY `DTI FA` biomarker comparison (`n = 48`), 6-scanner simulated `T2w` harmonization mirror (`n = 90`), and 3-modality single-artifact vs. multi-artifact mixture sweep (`T1w`, `bold`, `dwi`). |
| `06_tstr_mriqc_and_realism_audit.py` | **Stage 2I** | **Completed (v1)** | Proves synthetic QC training utility & zero self-grading: Train-on-Synthetic Test-on-Real (`TSTR`) + low-label augmentation (`n_real ∈ {0,5,10,20,40}`) on real `MR-ART`, third-party official containerized **`MRIQC 24.0.2`** audit across 17 `ghibli` `T1w`/`bold` ramps, and Wasserstein-1 / PCA distributional overlap + matched visual contact sheet. |

Tracked aggregate reference baselines & literature reviews:
- **Stage 1A Structural IQM v2 (current):** [`references/mrart_stage1a_v2_baseline.json`](references/mrart_stage1a_v2_baseline.json)
- **Stage 1A Structural IQM v1 (pre-alignment archive):** [`references/mrart_stage1a_baseline.json`](references/mrart_stage1a_baseline.json)
- **Stage 1B `motion_3d` Calibration v1 (current):** [`references/mrart_stage1b_motion_calibration.json`](references/mrart_stage1b_motion_calibration.json)
- **Step 2B Empirical Bounds, Open Multi-Site Datasets & Site-vs-Session Review:** [`references/empirical_bounds/README.md`](references/empirical_bounds/README.md)
- **Stage 2 Empirical Traveling-Subject Site/Upgrade/Retest Targets (1,055 real scans):** [`references/stage2_empirical_site_targets.json`](references/stage2_empirical_site_targets.json)
- **Stage 2 Non-Circular Multi-Site & Harmonization Baseline (`T1w`, `bold`, `dwi`):** [`references/stage2_harmonization_baseline.json`](references/stage2_harmonization_baseline.json)
- **Stage 2B Cross-Site Automated QC Transfer Baseline:** [`references/stage2b_cross_site_qc_transfer.json`](references/stage2b_cross_site_qc_transfer.json)
- **Stage 2C Nonlinear QC, Robust Harmonization & IQMs vs. Biomarkers:** [`references/stage2c_nonlinear_and_robust_qc.json`](references/stage2c_nonlinear_and_robust_qc.json)
- **Stage 2D External DWI (`eddy_qc`)/`T2w` QA, Non-Gaussianity & Seeded rs-FC:** [`references/stage2d_dwi_t2w_qa_and_rsfc.json`](references/stage2d_dwi_t2w_qa_and_rsfc.json)
- **Stage 2E PCNtoolkit Warped-BLR & Hybrid Harmonization Comparison:** [`references/stage2e_pcntoolkit_comparison.json`](references/stage2e_pcntoolkit_comparison.json)
- **Stage 2F SPINS Traveling-Subject DWI Alignment vs. QSIPrep 1.0.1 + FSL `eddy` (incl. `b0_tsnr` & ON-Harmony cross-check):** [`references/stage2f_spins_qsiprep_dwi_alignment.json`](references/stage2f_spins_qsiprep_dwi_alignment.json)
- **Stage 2G PCNtoolkit Mode B Unseen-Site Normative Transfer:** [`references/stage2g_pcntoolkit_mode_b_transfer.json`](references/stage2g_pcntoolkit_mode_b_transfer.json)
- **Stage 2H Full-Circle Mirror Twins (`SPINS` DWI/DTI, `T2w` 6-Site & Multi-Artifact Mixtures):** [`references/stage2h_full_circle_mirror_twins.json`](references/stage2h_full_circle_mirror_twins.json)
- **Stage 2I TSTR, Low-Label Augmentation, Official `MRIQC 24.0.2` Audit & Realism:** [`references/stage2i_tstr_mriqc_realism.json`](references/stage2i_tstr_mriqc_realism.json)

---

## Stage 1A Results: `ghibli` Structural IQM v2 vs. MRIQC 24.0.2 on MR-ART (`n = 436` scans, 148 subjects)

- **Dataset:** MR-ART T1w (`acq-standard`: 148, `acq-headmotion1`: 141, `acq-headmotion2`: 147; human ratings Score 1: 129, Score 2: 109, Score 3: 198).
- **Runtime:** **5.30 s/scan effective** across 4 CPU workers (~38 min for all 436 scans; **27% faster** than v1's 7.28 s/scan and ~100–150× faster than full MRIQC).
- **Alignment tiers (22 shared structural IQMs):**
  - **v1 baseline:** `5 STRONG` / `7 MODERATE` / `10 GAP`
  - **v2 current:** **`14 STRONG`** (`ρ ≥ 0.75`) / **`4 MODERATE`** (`max(ρ, Δρ) ≥ 0.45`) / **`4 GAP`** (`max(ρ, Δρ) < 0.45`)
  - Of the 4 remaining `GAP` metrics, `qi_1` is identically `0.0` in MRIQC 24.0.2 across all 436 MR-ART scans (`ghibli` AUC `0.753 / 0.860`), and `qi_2` uses a Rayleigh L1 TV estimator (`ghibli` AUC `0.747 / 0.940` vs. MRIQC `0.625 / 0.734`).

### Multivariate QC Prediction Parity (5-Fold Subject-Grouped Logistic Regression CV)

| Feature Set | Features | Macro-F1 | QWK | AUC (1 vs 2+3) | AUC (3 vs 1+2) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `MRIQC_24.0.2_shared` | 21 | **0.7548** | **0.8485** | **0.9526** | **0.9685** |
| `ghibli_shared` *(v2)* | 21 | 0.7467 | 0.8417 | 0.9401 | 0.9621 |
| `ghibli_all_structural` *(v2)* | 30 | 0.7405 | 0.8381 | 0.9408 | 0.9643 |
| `ghibli_shared` *(v1 archive)* | 21 | 0.7472 | 0.8391 | 0.9411 | 0.9558 |

### Per-Metric Alignment & Human Motion Discrimination (v2, `n = 436` scans)

| Metric | Tier (v1 → v2) | Spearman ρ (v1 → v2) | Pearson r (v2) | Δ-Motion ρ (v1 → v2) | Scale (`v2`/MRIQC) | MRIQC AUC (1v2 / 1v3) | `ghibli` v2 AUC (1v2 / 1v3) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cjv` | `GAP` → **`STRONG`** | +0.053 → **+0.983** | +0.976 | -0.168 → **+0.979** | 0.974 | 0.819 / 0.985 | **0.827 / 0.988** |
| `summary_bg_stdv` | `STRONG` → **`STRONG`** | +0.870 → **+0.975** | +0.961 | +0.906 → **+0.986** | 1.324 | 0.847 / 0.994 | **0.857 / 0.998** |
| `summary_bg_p95` | `STRONG` → **`STRONG`** | +0.920 → **+0.971** | +0.967 | +0.947 → **+0.988** | 1.360 | 0.834 / 0.998 | **0.845 / 0.998** |
| `snrd_total` | `STRONG` → **`STRONG`** | +0.922 → **+0.959** | +0.962 | +0.669 → **+0.840** | 0.684 | 0.846 / 0.994 | **0.858 / 0.998** |
| `inu_med` | `MOD` → **`STRONG`** | +0.567 → **+0.958** | +0.962 | +0.803 → **+0.953** | 1.261 | 0.795 / 0.990 | 0.748 / 0.967 |
| `summary_bg_mean` | `STRONG` → **`STRONG`** | +0.877 → **+0.954** | +0.962 | +0.930 → **+0.982** | 1.748 | 0.808 / 0.996 | **0.839 / 0.996** |
| `cnr` | `GAP` → **`STRONG`** | +0.171 → **+0.941** | +0.945 | +0.014 → **+0.960** | 1.386 | 0.736 / 0.959 | **0.758 / 0.968** |
| `wm2max` | `MOD` → **`STRONG`** | +0.507 → **+0.923** | +0.931 | +0.065 → **+0.887** | 0.962 | 0.623 / 0.853 | 0.586 / 0.782 |
| `inu_range` | `GAP` → **`STRONG`** | +0.273 → **+0.913** | +0.927 | -0.191 → **+0.951** | 1.073 | 0.715 / 0.966 | 0.612 / 0.871 |
| `fwhm_y` | `GAP` → **`STRONG`** | +0.166 → **+0.858** | +0.903 | -0.106 → **+0.911** | 1.174 | 0.533 / 0.635 | **0.578 / 0.780** |
| `fwhm_x` | `GAP` → **`STRONG`** | +0.165 → **+0.848** | +0.887 | -0.213 → **+0.841** | 1.168 | 0.543 / 0.666 | **0.573 / 0.809** |
| `fwhm_avg` | `GAP` → **`STRONG`** | +0.270 → **+0.827** | +0.875 | -0.127 → **+0.855** | 1.175 | 0.526 / 0.616 | **0.579 / 0.780** |
| `fber` *(n=224)* | `STRONG` → **`STRONG`** | +0.786 → **+0.820** | +0.673 | +0.439 → **+0.577** | 0.202 | 0.660 / 0.930 | **0.881 / 0.996** |
| `fwhm_z` | `MOD` → **`STRONG`** | +0.492 → **+0.770** | +0.819 | +0.029 → **+0.759** | 1.180 | 0.509 / 0.522 | **0.571 / 0.725** |
| `snr_wm` | `GAP` → **`MODERATE`** | +0.437 → **+0.732** | +0.748 | +0.397 → **+0.771** | 1.142 | 0.665 / 0.871 | **0.751 / 0.973** |
| `snr_total` | `MOD` → **`MODERATE`** | +0.452 → **+0.714** | +0.728 | +0.477 → **+0.760** | 1.174 | 0.652 / 0.851 | **0.674 / 0.897** |
| `summary_wm_mean` | `MOD` → **`MODERATE`** | +0.171 → **+0.705** | +0.579 | +0.531 → **+0.674** | 0.992 | 0.709 / 0.915 | **0.806 / 0.989** |
| `efc` | `MOD` → **`MODERATE`** | +0.635 → +0.635 | +0.660 | +0.967 → **+0.967** | 0.812 | 0.580 / 0.794 | 0.569 / 0.697 |
| `summary_gm_mean` | `GAP` → `GAP` | +0.132 → +0.441 | +0.260 | +0.019 → -0.086 | 0.924 | 0.545 / 0.545 | 0.539 / 0.573 |
| `snr_gm` | `MOD` → `GAP` | +0.563 → +0.369 | +0.391 | +0.636 → +0.261 | 1.164 | 0.618 / 0.781 | 0.501 / 0.514 |
| `qi_2` | `GAP` → `GAP` | +0.312 → +0.224 | +0.199 | +0.022 → -0.152 | 319.606 | 0.625 / 0.734 | **0.747 / 0.940** |
| `qi_1` *(MRIQC=0)* | `GAP` → `GAP` | `nan` → `nan` | `nan` | `nan` → `nan` | `nan` | 0.500 / 0.500 | **0.753 / 0.860** |

### What Structural IQM v2 Fixed (vs. v1)

1. **Intracranial brain extraction + fast superior airmask:** Uses cached DIPY EVAC+ ICV extraction on human-scale T1w scans (separating the ~1.45 L intracranial cavity from ~2.45 L of neck/jaw/scalp fat) with morphological fallback on compact/non-T1w scans, a 2×-downsampled head envelope (~0.13 s), and an MRIQC-style superior "hat" airmask above the inferior ICV edge.
2. **4-level N4ITK inside ICV (`FWHM=0.15`):** Runs SimpleITK N4 (`[50, 50, 30, 20]`, `shrink<=4`) inside the ICV mask and computes raw `p95(bias) - p5(bias)` without dividing by `b_med` (`inu_med` ρ `0.567 → 0.958`, `inu_range` ρ `0.273 → 0.913`, Δρ `-0.191 → +0.951`).
3. **Spatial-MRF 3-class tied-covariance GMM + MRIQC formulas:** Segments CSF/GM/WM on `v_corr[icv]` with 3D Gaussian MRF smoothing (`sigma=1.0`), harmonizes ICV intensities (`p95 -> 1000`), and implements exact MRIQC formulas for `cjv` (`(wm_mad + gm_mad) / |wm_med - gm_med|`, ρ `0.053 → 0.983`), `cnr` (`0.171 → 0.941`), `snr_total = (snr_csf + snr_gm + snr_wm) / 3`, `snrd_total` (`0.922 → 0.959`), and `wm2max` (`p99.95` on `v_corr`, ρ `0.507 → 0.923`, Δρ `0.065 → 0.887`).
4. **AFNI `3dFWHMx` smoothness (`-4 ln(2)` on `v_corr[icv]`):** Eliminates the `1/√2` scale error and skull-edge bias, lifting all four FWHM metrics (`avg/x/y/z`) to `STRONG` (`ρ = +0.770` to `+0.858`, `Δρ = +0.759` to `+0.911`).

### Empirical MR-ART Motion-Delta Targets (for Stage 1B `motion_3d` Calibration)

Paired within-subject relative deltas (`(motion - standard) / |standard|`) from [`references/mrart_stage1a_v2_baseline.json`](references/mrart_stage1a_v2_baseline.json):

| Metric | MRIQC Median Rel Δ (Score 2 vs 1, n=66) | `ghibli` v2 Median Rel Δ (Score 2 vs 1) | MRIQC Median Rel Δ (Score 3 vs 1, n=158) | `ghibli` v2 Median Rel Δ (Score 3 vs 1) |
| :--- | ---: | ---: | ---: | ---: |
| `efc` | +2.28% (`[+1.56%, +3.11%]`) | +2.00% (`[+1.35%, +2.65%]`) | +5.29% (`[+3.87%, +7.67%]`) | +4.93% (`[+3.30%, +6.56%]`) |
| `snrd_total` | -44.96% (`[-58.51%, -35.36%]`) | -43.20% (`[-51.03%, -34.34%]`) | -77.78% (`[-86.68%, -68.01%]`) | -69.68% (`[-77.55%, -61.33%]`) |
| `cjv` | +14.90% (`[+10.71%, +22.74%]`) | +12.57% (`[+7.88%, +18.31%]`) | +40.81% (`[+28.61%, +56.57%]`) | +27.98% (`[+19.14%, +36.64%]`) |
| `snr_wm` | -5.62% (`[-8.58%, -1.82%]`) | -5.39% (`[-8.98%, -3.56%]`) | -18.88% (`[-27.16%, -9.86%]`) | -14.51% (`[-19.79%, -9.94%]`) |
| `cnr` | -10.77% (`[-15.62%, -7.04%]`) | -4.35% (`[-6.60%, -2.79%]`) | -31.60% (`[-43.78%, -23.35%]`) | -13.78% (`[-19.88%, -8.62%]`) |
| `inu_range` | +19.12% (`[+9.32%, +36.60%]`) | +10.21% (`[+2.50%, +23.96%]`) | +89.31% (`[+50.66%, +133.33%]`) | +37.47% (`[+21.64%, +63.74%]`) |
| `wm2max` | -3.49% (`[-6.23%, -1.83%]`) | -1.33% (`[-3.07%, -0.12%]`) | -15.98% (`[-22.30%, -10.29%]`) | -7.79% (`[-11.46%, -4.29%]`) |
| `fwhm_avg` | +0.26% (`[-0.72%, +1.05%]`) | -0.73% (`[-1.85%, +0.33%]`) | -2.21% (`[-6.33%, +0.22%]`) | -6.32% (`[-11.37%, -2.65%]`) |

---

## Quickstart (Stage 1A)

```bash
# Conservative default (2–4 CPU workers, resumable cache in benchmark_output/01_mriqc_alignment_v2)
uv run --no-sync python benchmarks/01_mriqc_alignment.py \
  --bids-dir ../data/mrart/bids \
  --mriqc-tsv ../data/nipoppy/derivatives/mriqc/24.0.2/output/group_T1w.tsv \
  --scores-tsv ../data/mrart/derivatives/scores.tsv \
  --out-dir benchmark_output/01_mriqc_alignment_v2 \
  --workers 4
```

Pass `--limit-subjects 30` for a quick ~90-scan preview before running all 148 subjects (436 scans). Re-running with the same `--out-dir` automatically reuses cached `ghibli_iqms.tsv` rows.

---

## Stage 1B Results: Empirical `motion_3d` Calibration vs. MR-ART (`n = 25` subjects, 200 scans)

`benchmarks/02_motion_calibration.py` sweeps coupled Common-Random-Numbers (CRN) `motion_3d` trajectories over $s \in \{0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0\}$ on `n = 25` clean MR-ART Score 1 (`acq-standard`) T1w scans (reusing cached Stage 1A v2 $s = 0$ baselines) and compares simulated IQM relative deltas and out-of-subject MR-ART clinical classifier transfer (`LogisticRegression` trained strictly on the `123` held-out MR-ART subjects / `361` scans) against empirical MR-ART Score 2 (`n = 66`) and Score 3 (`n = 158`) targets.

### Before vs. After Calibration (`Motion3D`)

| Configuration | Schedule & Engine | Score 2 Crossing `s*` (IQR) | Score 3 Crossing `s*` (IQR) | Below-Score-2 Headroom | Out-of-Subject Classifier Transfer `E[Score]` (`s = 0 → 0.15 → 0.30 → 0.45 → 0.60 → 1.0`) |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Uncalibrated baseline** *(12-subj pilot)* | `1.8 + 14.2·s^1.15` deg, `1.2 + 10.8·s^1.15` mm, `n = 4`, `linear` | `0.049` (`[0.039, 0.080]`) | `0.149` (`[0.119, 0.361]`) | 0 / 7 primary | `1.29 → 3.00 → 3.00 → 3.00 → 3.00 → 3.00` (instant saturation at `s = 0.15`) |
| **Calibrated v1** *(legacy axis-2 TorchIO)* | `4.4·s^2.25` deg, `3.5·s^2.25` mm, `n = 6` (coupled), `bspline` | `0.441` (`[0.404, 0.488]`) | `0.637` (`[0.630, 0.744]`) | 7 / 7 primary | `1.29 → 1.56 → 1.84 → 2.63 → 2.97 → 3.00` |
| **Calibrated v1.1 (PE-aligned)** *(current default, 25-subj)* | **`4.4·s^2.25` deg, `3.5·s^2.25` mm, `n = 6` (coupled), `bspline`, `pe_axis`** | **`0.464`** (`[0.435, 0.526]`) | **`0.753`** (`[0.691, 0.796]`) | **7 / 7 primary** | **`1.29 → 1.57 → 1.87 → 2.60 → 2.96 → 3.00`** (real cohort ref: Score 1 `1.29`, Score 2 `2.22`, Score 3 `2.84`) |

### Per-Metric Dose-Response Alignment & Monotonicity (`PE-aligned`, `n = 25` subjects)

| Metric | Primary Anchor | MR-ART Score 2 Med | MR-ART Score 3 Med | Sim `s = 0.15` | Sim `s = 0.45` | Sim `s = 0.75` | Sim `s = 1.00` | `s*` (Score 2) | `s*` (Score 3) | Within-Subj ρ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `efc` | Yes | +2.00% | +4.93% | +0.12% | +1.88% | +4.40% | +6.53% | 0.46 | 0.82 | **1.000** |
| `snrd_total` | Yes | -43.20% | -69.68% | +1.22% | -33.61% | -55.82% | -63.71% | 0.55 | *(in IQR)* | **0.976** |
| `cjv` | Yes | +12.57% | +27.98% | +0.24% | +15.37% | +35.49% | +43.46% | 0.42 | 0.62 | **1.000** |
| `cnr` | Yes | -4.35% | -13.78% | -0.15% | -1.50% | -12.78% | -18.94% | 0.53 | 0.79 | **0.929** |
| `snr_wm` | Yes | -5.39% | -14.51% | -0.41% | -5.26% | -11.72% | -14.09% | 0.45 | *(in IQR)* | **0.976** |
| `inu_range` | Yes | +10.21% | +37.47% | -0.12% | +14.17% | +40.74% | +58.49% | 0.41 | 0.72 | **0.905** |
| `wm2max` | Yes | -1.33% | -7.79% | +1.50% | -0.31% | -5.16% | -7.27% | 0.52 | *(in IQR)* | **0.786** |
| `fwhm_avg` | No | -0.73% | -6.32% | +0.25% | +9.24% | +11.78% | +8.62% | n/a | n/a | -0.690 |

- **Physics note (`bspline` vs. `linear`, and `fwhm_avg`):** Switching `Motion3D` from trilinear (`linear`) to cubic B-spline (`bspline`) interpolation cut artificial spatial resampling blur roughly in half and eliminated trilinear denoising sign-flips at mild displacements (`s <= 0.30`). Because `torchio.Motion` still applies spatial interpolation per k-space segment and takes the real component of the inverse FFT, `fwhm_avg` increases moderately (`+6%` to `+9%`) under simulation whereas real MR-ART 3D MPRAGE ringing slightly lowers AFNI `3dFWHMx` (`-6.3%` in Score 3). All 7 primary clinical motion IQMs (`efc`, `snrd_total`, `cjv`, `cnr`, `snr_wm`, `inu_range`, `wm2max`) match real MR-ART directionality and magnitude with within-subject monotonicity `ρ = 0.929–1.000`.

### Single-Study Scope Note & Unrestricted Physical Overrides

> **Important Scope Limitation:** MR-ART (Naras et al., 2022) is a single-site **3T Siemens Prisma** instructed-motion T1w study (`5` / `10` head nods). Anchoring `Motion3D`'s default interior severities (`s ≈ 0.40–0.50` → Score 2; `s ≈ 0.60–0.75` → Score 3) provides a realistic clinical default, NOT a hard ceiling.

- **Built-in headroom:** The zero-intercept curve preserves sub-clinical motion below Score 2 (`s < 0.30`, `< 0.3° / 0.25 mm`) and extreme-motion headroom above MR-ART Score 3 (`s = 0.85–1.00`, up to `4.4° / 3.5 mm`, exceeding MR-ART Score 3 medians on 5/7 primary IQMs and sitting inside Score 3 IQR on the other 2).
- **Unrestricted direct overrides:** Users simulating motion outside MR-ART's regime (e.g., pediatric/uncooperative `10–15°` motion or subtle sub-millimeter drift) can override any physical parameter via `ArtifactSpec.params`:
  - `amplitude_scale`: float multiplier on the calibrated curve (e.g., `{"amplitude_scale": 2.5}` scales `s = 1.0` to `11.0° / 8.75 mm` while keeping CRN coupling).
  - `degrees` & `translation`: scalar peak cap OR explicit `(N, 3)` per-segment Euler angles (deg) / translations (mm).
  - `num_transforms`, `times`: custom k-space segment count and transition times in `(0, 1)`.
  - `image_interpolation`: `"bspline"` *(default)* or `"linear"` (faster preview).

### Quickstart (Stage 1B)

```bash
uv run --no-sync python benchmarks/02_motion_calibration.py \
  --n-subjects 25 \
  --workers 8 \
  --tag calibrated_v1 \
  --out-dir benchmark_output/02_motion_calibration \
  --write-reference-json benchmarks/references/mrart_stage1b_motion_calibration.json
```

---

## Stage 2 Results: Empirical Multi-Site Grounding & Non-Circular Harmonization Benchmark

Stage 2 grounds `ghibli`'s scanner physics (`SiteProfileConfig`, `configs/sites_catalog.yaml`) and Wave 1/2 artifact curves against **1,230 real traveling-subject scans** across three independent open cohorts—**ON-Harmony (`OpenNeuro ds004712`)** (8 scanners, Siemens/GE/Philips, `165 T1w + 175 T2w + 106 bold + 165 dwi`, 9 subjects with 6 within-scanner repeats), **SRPBS Traveling Subject** (12 scanners + precomputed MRIQC `group_T1w.tsv` / `group_bold.tsv`), and **SPINS (`OpenNeuro ds003011`)** (3 mid-study hardware upgrades: `Siemens Tim Trio → Prisma`, `GE MR750 → Prisma`, `GE Signa HDxt → Prisma`).

### Key Empirical & Architectural Milestones (Phases 2.1–2.3 + BOLD IQM v2 / Wave 2)

1. **Empirical Site-vs-Session Variance Hierarchy Confirmed (ON-Harmony 6-Repeat Scan-Rescan):**
   - **Strongly site-tied (`Site / Retest SD`):** T1w `fwhm_avg` (**6.4×**, `Site η² = 0.951`, retest CV `1.05%`), `summary_bg_stdv` (**9.0×**, `η² = 0.927`), `wm2max` (**6.9×**, `η² = 0.884`), `inu_range` (**3.9×**, `η² = 0.732`, retest CV `12.6%`); T2w (`n = 175`, EVAC+ ICV) `summary_bg_stdv` (**12.0×**, `η² = 0.917`), `qi2` (**5.6×**, `η² = 0.975`), `efc` (**5.5×**, `η² = 0.805`), `fwhm_avg` (**3.8×**, `η² = 0.904`, retest CV `1.92%`); BOLD `gsr_y` (**8.1×**, `η² = 0.953`), `snr` (**6.6×**, `η² = 0.961`); DWI `raw_b0_snr` (**8.2×**, `η² = 0.941`), `efc_b0` (**8.4×**, `η² = 0.877`), `gsr_y_b0` (**6.2×**, `η² = 0.787`).
   - **Session/motion-dominated:** T1w `efc` (**0.96×**), BOLD `fd_mean` (**1.45×**), `aqi` (**0.96×**), `dvars_std` (**0.71×**), DWI `raw_num_bad_slices` (**0.96×**).
2. **External 12-Scanner MRIQC Cross-Check (`SRPBS`, `n = 106` unique T1w + `n = 405` BOLD):**
   - **T1w site-median Spearman ρ (`ghibli` vs. official MRIQC across 12 scanners):** `fber` **+0.958**, `wm2max` **+0.923**, `summary_bg_mean` **+0.902**, `cjv` **+0.888**, `snrd_total` **+0.888**, `cnr` **+0.881**, `summary_bg_stdv` **+0.818**, `fwhm_avg` **+0.768**, `snr_gm` **+0.740**.
   - **BOLD IQM v2 scan-level / site-median Spearman ρ (`ghibli` vs. official MRIQC across all 405 runs, 12 scanners):** Upgrading `src/ghibli/iqm/functional.py` with Otsu-seeded AFNI `3dClipLevel` EPI automasking, T1 non-steady-state dummy TR handling, scanner-gain-normalized (`median = 1000`) DVARS, and Nichols (2017) / Nipype robust IQR SD + unclipped lag-1 autocorrelation lifted **`dvars_std`** from `-0.155` → **`+0.947`** (site-median **`+0.979`**), **`dvars_nstd`** from `+0.222` → **`+0.962`**, **`dvars_vstd`** from `+0.189` → **`+0.797`**, **`snr`** from `+0.283` → **`+0.854`** (site-median **`+0.909`**), **`tsnr`** from `+0.837` → **`+0.944`** (site-median **`+0.986`**), and image-only **`fd_mean`** from `+0.791` → **`+0.867`** (site-median **`+0.951`**), alongside `efc` **+1.000**, `gsr_y` **+0.933**, `aor` **+0.916**, `aqi` **+0.896**, and `gsr_x` **+0.872**.
3. **Architecture & Calibration Upgrades:**
   - Extended `SiteProfileConfig` with optional, backward-compatible 4D EPI/DWI hardware baselines (`epi_pe_direction`, `epi_susceptibility_baseline`, `nyquist_ghost_baseline`, `drift_rate_baseline`, `eddy_baseline_scale`; strict no-op on 3D structural scans and `passthrough=True`).
   - Implemented explicit site-vs-session decomposition for `bias_field` (`composition_mode="site_perturbed"` coupling session shading to the active site coil profile + `site_inu_span` / `session_inu_span` / `total_inu_span` manifest provenance) and `rician_noise` (inheriting active site `coil_count` & `g_factor_strength` + 3-tier quadrature noise accounting in `manifest.tsv`).
   - Re-anchored Wave 1 (`bias_field`, `rician_noise`, `nyquist_n2_ghost`, `temporal_drift`, `eddy_currents_dwi`, `rf_spike`) and Wave 2 (`ghosting_3d`, `gibbs_ringing`, `wrap_around`, `fov_cropping`, `defacing_damage` including subtle `0.5–2%` tip nicking) artifacts to smooth zero-intercept curves with `amplitude_scale` overrides.
   - Grounded `configs/sites_catalog.yaml` to 6 empirically calibrated scanner profiles (fixing the inverted 1.5T vs. 3T $B_1$ bias, moderating PSF, populating 4D baselines, and adding `GE_3T_32ch` and `Siemens_3T_Trio_32ch` for Trio → Prisma upgrade benchmarking).

### Non-Circular Multi-Site & Harmonization Parity (`Raw → ComBat → CovBat`)

Tracked in [`references/stage2_empirical_site_targets.json`](references/stage2_empirical_site_targets.json) and [`references/stage2_harmonization_baseline.json`](references/stage2_harmonization_baseline.json):

| Cohort / Modality | Scans | Sites | Mean ANOVA F (`Raw → ComBat → CovBat`) | Raw Site η² | Cov Frobenius (`Raw → ComBat → CovBat`) | Site LR AUC (`Raw → CovBat`) | Site RF AUC (`Raw → ComBat → CovBat`) | Defect Burden R² (`Raw → CovBat`) |
| :--- | ---: | ---: | :--- | ---: | :--- | :--- | :--- | :--- |
| **ON-Harmony Real `T1w`** | 165 | 8 | `70.1 → 0.02 → 0.02` | 0.653 | `12.41 → 8.73 → 8.24` | `0.996 → 0.171` | `0.995 → 0.726 → 0.698` | *(clean real)* |
| **ON-Harmony Real `T2w`** | 175 | 8 | `208.1 → 0.01 → 0.01` | 0.696 | `17.62 → 9.63 → 9.33` | `0.998 → 0.155` | `0.999 → 0.848 → 0.802` | *(clean real)* |
| **SRPBS Real `T1w` (`ghibli` / MRIQC)** | 106 | 12 | `55.6 → 0.04 → 0.03` / `103.7 → 0.03 → 0.02` | 0.788 / 0.802 | `21.40 → 13.28 → 12.38` / `18.56 → 13.96 → 13.54` | `0.980 → 0.119` / `0.977 → 0.093` | `0.978 → 0.845 → 0.797` / `0.976 → 0.922 → 0.815` | *(clean real)* |
| **SPINS Real `T1w`** *(upgrades)* | 42 | 4 | `222.1 → 0.02 → 0.02` | 0.770 | `20.30 → 16.61 → 16.73` | `1.000 → 0.107` | `1.000 → 0.866 → 0.858` | *(clean real)* |
| **ghibli Sim Clean `T1w`** | 72 | 6 | `44.3 → 0.06 → 0.04` | 0.494 | `4.47 → 4.01 → 4.05` | `0.976 → 0.158` | `0.981 → 0.282 → 0.280` | *(clean sim)* |
| **ghibli Sim `T1w` + Artifacts** | 216 | 6 | `8.5 → 0.14 → 0.09` | 0.153 | `3.78 → 2.86 → 2.64` | `0.897 → 0.356` | `0.919 → 0.869 → 0.867` | **`0.727 → 0.825`** |
| **ON-Harmony Real `bold`** | 106 | 8 | `25.1 → 0.08 → 0.07` | 0.440 | `14.35 → 8.70 → 8.17` | `0.937 → 0.178` | `0.970 → 0.594 → 0.572` | *(clean real)* |
| **SRPBS Real `bold` (`ghibli` / MRIQC)** | 405 | 12 | `76.5 → 0.02 → 0.02` / `70.2 → 0.04 → 0.03` | 0.476 / 0.484 | `11.67 → 6.43 → 6.27` / `9.63 → 6.75 → 6.57` | `0.995 → 0.197` / `0.989 → 0.247` | `0.996 → 0.768 → 0.758` / `0.997 → 0.888 → 0.842` | *(clean real)* |
| **ghibli Sim `bold` + Artifacts** | 72 | 6 | `1.0 → 0.16 → 0.06` | 0.069 | `5.68 → 5.13 → 4.55` | `0.595 → 0.257` | `0.619 → 0.707 → 0.657` | **`0.854 → 0.873`** |
| **ON-Harmony Real `dwi`** | 165 | 8 | `128.4 → 0.05 → 0.05` | 0.638 | `7.87 → 5.57 → 5.47` | `0.976 → 0.195` | `0.997 → 0.968 → 0.809` | *(clean real)* |
| **ghibli Sim `dwi` + Artifacts** | 72 | 6 | `2.8 → 0.22 → 0.10` | 0.163 | `5.96 → 4.22 → 3.90` | `0.868 → 0.312` | `0.890 → 0.741 → 0.767` | **`0.618 → 0.717`** |

### Quickstart (Stage 2)

```bash
# Phase 2.1: Extract empirical site, upgrade & scan-rescan targets (resumable cache)
uv run --no-sync python benchmarks/03a_empirical_site_variance.py \
  --datasets on_harmony spins srpbs \
  --modalities T1w bold dwi \
  --workers 6

# Phase 2.3: Non-circular Stage 2 multi-site & harmonization benchmark
uv run --no-sync python benchmarks/03_harmonization_benchmark.py \
  --modalities T1w bold dwi \
  --n-t1-subjects 12 \
  --n-4d-subjects 6 \
  --workers 6
```

---

## Stage 2B Results: Cross-Site Automated QC Transfer (`Raw` vs. `ComBat` vs. `CovBat`)

Tracked in [`references/stage2b_cross_site_qc_transfer.json`](references/stage2b_cross_site_qc_transfer.json) (all simulated outputs strictly isolated under `benchmark_output/04_cross_site_qc_transfer/`):

1. **Experiment 1 — Real MR-ART Prisma Classifier → 26 Real Unseen Scanners (`ON-Harmony`, `SRPBS`, `SPINS`):**
   - **Raw deployment fails catastrophically on unseen scanners** (reproducing Esteban et al., 2017): clean traveling-subject false-positive rates hit **`73.9%`** on `ON-Harmony` (100% cross-site FPR range), **`80.2%`** on `SRPBS` (`18.9%` severe), and **`100.0%`** on `SPINS` (`64.3%` severe).
   - **Prevalence-mismatch warning:** Naive unlabeled pooling of motion-heavy MR-ART with 100%-clean unseen sites shifts the clean sites toward MR-ART's motion-heavy mean (`76%–100%` FPR). **Clean-anchored ComBat/CovBat** collapses clean FPR to **`7.1%–29.1%`** (ComBat) / **`26.2%–37.0%`** (CovBat), reduces severe FPR to **`0.0%–0.9%`**, and cuts `Site E[Score] SD` by **12×–22×** while keeping MR-ART CV AUC at **`0.963–0.992`**.
2. **Experiment 2 — Zero-Shot Transfer of Real MR-ART Classifier → 6 Curated Simulated Scanners (`n = 144` held-out scans, `400` strictly non-overlapping MR-ART training scans):**
   - **Raw:** `Macro-F1 = 0.213`, `QWK = 0.245`, `Clean FPR = 100.0%` (despite `AUC = 0.935`).
   - **Unsupervised ComBat / CovBat (zero target QC labels):** Rescues clinical transfer to **`Macro-F1 = 0.744 / 0.712`**, **`QWK = 0.809 / 0.798`**, **`Clean FPR = 41.7% / 35.4%`** with **`95.8%–99.0%` motion recall** (`Site FPR Range = 0.375 / 0.250`).
   - **Prevalence-shift stress test** (1 site at ~89% motion, 1 site at ~20% motion): Still rescues overall transfer (`Macro-F1 = 0.731 / 0.686`, `QWK = 0.797 / 0.781`), while transparently quantifying the prevalence-confounding penalty on worst-site F1 (`0.689 → 0.468`, with CovBat bounding `Site FPR Range` at `0.375` vs. ComBat `0.750`).
3. **Experiment 3 — Multimodal Leave-One-Site-Out (5→1) & Single-Site-Trained (1→5) `defect_burden R²`:**
   - **`T1w` (`n = 216`):** LOSO `R²` jumps **`0.618 → 0.816` (ComBat) / `0.814` (CovBat)** (`Worst-Site R²`: **`+0.019 → +0.749`**); Single-Site (1→5) Mean `R²` jumps **`0.535 → 0.773`**.
   - **`dwi` (`n = 72`):** LOSO `R²` jumps **`0.577 → 0.721` / `0.700`** (`Worst-Site R²`: **`0.243 → 0.522`**); Single-Site (1→5) Mean `R²` jumps **`0.411 → 0.632`**.
   - **`bold` (`n = 72`):** High baseline out-of-site transfer (`LOSO R² = 0.892 → 0.898` oracle), with Single-Site (1→5) Mean `R²` improving **`0.673 → 0.701 → 0.702`** (`0.759` oracle).

### Quickstart (Stage 2B)

```bash
uv run --no-sync python benchmarks/04_cross_site_qc_transfer.py \
  --n-exp2-subjects 12 \
  --workers 6
```

---

## Stage 2C Results: Nonlinear QC Models, Zero-Label Prevalence-Robust Harmonization & IQMs vs. Biomarkers

Tracked in [`references/stage2c_nonlinear_and_robust_qc.json`](references/stage2c_nonlinear_and_robust_qc.json) via [`04b_nonlinear_and_robust_qc_transfer.py`](04b_nonlinear_and_robust_qc_transfer.py):

1. **Linear (`LR`/`Ridge`) vs. Nonlinear (`RF`, `HGB`) QC Models After CovBat:**
   - **Zero-shot 6-site classification (`MR-ART → 6 sites`):** Shallow regularized boosting (`HGB`) paired with **Iterative Pseudo-Clean CovBat/ComBat** achieved the strongest overall transfer (**Balanced `Macro-F1 = 0.806`, `QWK = 0.821`, `Clean FPR = 8.3%`**; **Prevalence-Shift `Macro-F1 = 0.740`, `QWK = 0.771`, `Clean FPR = 9.5%`**), outperforming linear `LR` (`0.774` / `0.748`) and deep bagged trees (`RF`, which dropped to `0.43–0.47` under anchor-fitted harmonization due to sharp source-boundary overfitting).
   - **Multimodal LOSO regression (`Ridge` vs. `RF` vs. `HGB`):** On `T1w`, `Ridge + CovBat` achieved the highest worst-site `R²` (`0.782` vs. `RF 0.654` / `HGB 0.675`); on `dwi`, `Ridge + ComBat` reached `0.922` LOSO `R²` (`0.804` single-site), whereas tree regressors gained little or degraded slightly under ComBat/CovBat.
2. **Zero-Target-Label Prevalence-Robust Harmonization:**
   - **26 real clean scanners (`ON-Harmony`, `SRPBS`, `SPINS` — 50% vs. 0% motion mismatch):** `Trimmed Robust ComBat` (within-site MAD core, zero target labels) slashed Clean FPR from `88–100%` (naive pooled) to **`2.4%–21.8%` (LR)** and **`0.0%–17.6%` (RF)**, outperforming oracle covariate-adjusted ComBat (`16.7%–42.4%`). However, blind median trimming fails when `>50%` of a target site is corrupted (`Exp 2B` `Motion Recall = 0.39–0.55`).
   - **Iterative Pseudo-Clean Anchor-Fitted ComBat/CovBat** (zero target labels; Round 0 unsupervised ranking → Rounds 1–3 fit strictly on `MR-ART clean ∪ target pseudo-clean` with small-sample scale shrinkage) succeeds in **both** regimes: `4.8%–44.3%` FPR on clean real cohorts AND `8.3%–19.1%` Clean FPR / `0.806` (Balanced) / `0.740` (Prevalence-Shift) `Macro-F1` with `HGB`.
3. **IQMs vs. Biological Biomarkers on Identical `ON-Harmony` Scans (`n = 165`, 8 Scanners):**
   - Classical biological biomarkers (**`FreeSurfer` cortical thickness**, **`DTI TBSS FA`**, **`Resting-State fMRI FC`**) have smaller raw site shifts (`ANOVA F = 1.8–14.1`, `Site η² = 0.074–0.358`) and near-Gaussian distributions (`|Skew| = 0.20–0.29` for thickness/rs-FC), allowing ComBat/CovBat to erase **`Site RF AUC` completely to chance (`0.321–0.475`)**.
   - By contrast, **`T1w` IQMs** have `5×–40×` larger raw site shifts (`ANOVA F = 75.1`, `Site η² = 0.653`) and strong skewness (`|Skew| = 0.90`), leaving a persistent nonlinear `Site RF AUC = 0.730` after CovBat.

### Quickstart (Stage 2C)

```bash
uv run --no-sync python benchmarks/04b_nonlinear_and_robust_qc_transfer.py
```

---

## Stage 2D Results: External DWI (`eddy_qc`) & `T2w`/BOLD QA Cross-Check, Non-Gaussianity Audit & Seeded rs-FC

Tracked in [`references/stage2d_dwi_t2w_qa_and_rsfc.json`](references/stage2d_dwi_t2w_qa_and_rsfc.json) via [`04c_dwi_t2w_qa_and_rsfc_benchmark.py`](04c_dwi_t2w_qa_and_rsfc_benchmark.py):

1. **ON-Harmony External QA Cross-Check (`all_idps.csv`, 8 Scanners — Zero New Preprocessing):**
   - **DWI vs. Official FSL `eddy_qc` (`QUAD`, `n = 165`):** `mean_fd` vs. `dMRI_qc_mot_rel` (`scan ρ = +0.579`, **site-median `+0.786`**), `raw_num_bad_slices` vs. `dMRI_eddy_outlier` (`+0.463`, **site-median `+0.788`**), `raw_neighbor_corr` vs. `dMRI_qc_cnr_avg_2` (`+0.585`), `raw_b0_snr` vs. `dMRI_qc_cnr_avg_1` (`+0.516`).
   - **BOLD vs. MRIQC/UKB (`n = 99`):** `fwhm_avg` (`+0.979`), `efc` (`+0.977`), `snr` (`+0.962`), `tsnr` (`+0.849`), `fd_mean` vs. `rfMRI_head_motion` (`+0.738`).
   - **`T2w` vs. MRIQC `T2w_*` (`n = 165`, after EVAC+ ICV & full-covariance GMM fix):** Pooled `fwhm_avg` jumped `-0.025 → +0.697` (`fwhm_y +0.845` / `+0.857` site-median), `snrd_total` `+0.650`, `efc` `+0.552` (`0.523 vs. 0.528`). Stratifying by ON-Harmony `cohort` uncovered a 100% deterministic MRIQC tissue-polarity split across ON-Harmony's `T2_FLAIR` scans (named `_T2w.nii.gz` in BIDS): Cohort A (`80/80` MRIQC `dark=WM`) achieved `cnr +0.665` (site-median `+0.829`), `snrd_total +0.694` (`+0.829`), `snr_csf +0.644`, `snr_total +0.489`; Cohort B (`85/85` MRIQC `dark=CSF`) achieved **`efc +0.946`**, **`fwhm_avg +0.836`** (`+0.943` site-median), `fwhm_y +0.832`, `snr_total +0.613`.
2. **Multi-Modality Non-Gaussianity Audit (`ON-Harmony`):** `82.8%–96.6%` of acquisition IQMs across `T1w`/`T2w`/`bold`/`dwi` reject Shapiro-Wilk normality (`p < 0.01`, `|Skew| = 0.96–1.69`, `|Kurt| = 1.90–5.17`), vs. only `5.0%` of Fisher-$z$ `RestingState_fMRI_FC_d25` (`|Skew| = 0.197`, `|Kurt| = 0.453`) and `30.0%` of `FreeSurfer_Cortical_Thickness` (`|Skew| = 0.286`).
3. **Seeded Resting-State FC Preservation (`6 subj × 6 sites × 3 conditions = 108` runs):** Blind `ghibli` BOLD IQMs achieved **`100.0%` severe-corruption recall** and **`100.0%` clean retention**; ungated ComBat/CovBat barely improved corrupted rs-FC (`r = 0.626 → 0.633`, fingerprinting `45.4%`), whereas **Blind QC-Gated + CovBat** raised `Mean FC r` to **`0.723`**, cut Fisher-$z$ MAE by **`-20.0%`** (`0.392 → 0.314`), and lifted cross-site subject fingerprinting accuracy from **`45.4% → 59.7%`**.

### Quickstart (Stage 2D)

```bash
uv run --no-sync python benchmarks/04c_dwi_t2w_qa_and_rsfc_benchmark.py --n-subjects 6 --workers 6
```

---

## Stage 2E Results: PCNtoolkit Warped-BLR vs. ComBat, CovBat & `W-BLR + CovBat` Hybrid

Tracked in [`references/stage2e_pcntoolkit_comparison.json`](references/stage2e_pcntoolkit_comparison.json) via [`04d_pcntoolkit_harmonization_benchmark.py`](04d_pcntoolkit_harmonization_benchmark.py) (backed by optional extra `normative = ["pcntoolkit>=1.0.0"]` and `src/ghibli/harmonization/normative.py`):

1. **Real `ON-Harmony` (`T1w`/`T2w`/`bold`/`dwi`, 8 Scanners) — `Hybrid (W-BLR Z + CovBat)` Wins Across All 4 Modalities:**
   - **Non-Gaussianity & Heteroskedasticity:** Sinh-Arcsinh Warped BLR + CovBat collapses IQM skewness and Shapiro-Wilk non-Gaussianity (`T1w`: `|Skew| 0.829 → 0.181`, non-Gaussian `78.9% → 5.3%`; `bold`: `0.884 → 0.241`, `81.2% → 12.5%`; `T2w`: `1.079 → 0.323`, `100.0% → 21.1%`; `dwi`: `1.442 → 0.488`) and cuts Levene heteroskedasticity **3×–9×** below ComBat/CovBat.
   - **Multivariate Residual Site Detectability (`Site RF AUC`, Raw → CovBat → W-BLR Z → Hybrid):**
     - `T1w`: `0.995 → 0.734 → 0.645 →` **`0.645`** (`Cov Frob`: `12.41 → 8.24 → 7.43`)
     - `T2w`: `0.999 → 0.821 → 0.767 →` **`0.701`** (`Cov Frob`: `17.62 → 9.33 → 8.11`)
     - `bold`: `0.977 → 0.595 → 0.536 →` **`0.524`** (near chance `0.50`!)
     - `dwi`: `0.996 → 0.834 → 0.872 →` **`0.792`** (`Corr Frob`: CovBat degraded `4.60 → 5.06`; Hybrid fixed it to **`4.30`**!)
2. **Ground-Truth 6-Site Artifact Preservation & Site $\times$ Burden Confounding Stress Test:**
   - **Balanced `Sim T1w` (`n = 216`):** `W-BLR (Z)` achieved the highest `defect_burden R² = 0.823` (vs. Raw `0.768`, CovBat `0.806`), while `Hybrid` lowered `Site RF AUC` from `0.888 → 0.772` (`R² = 0.816`). On small-$N$ `Sim bold` (`n = 12/site`, tiny raw site `F = 0.90`), flexible warping slightly over-warps artifact tails (`R² = 0.719`), confirming W-BLR is best suited when $N_{\text{site}} \gtrsim 20\text{–}30$ and site variance is non-trivial.
   - **Confounded `Sim T1w` (`site-burden η² = 0.323`) & Strict In-Fold OOS 5-Fold CV:** Unadjusted pooled ComBat (`0.439`) and CovBat (`0.417`) severely strip out artifact signal (`-0.24` to `-0.26` R² drop from raw `0.673`), whereas `W-BLR (Z)` retains **`0.591`** (`+0.175` over CovBat) and `Hybrid` retains **`0.499`** with the lowest `Site RF AUC` (`0.828`). Enforcing strict leakage-free **in-fold OOS CV** (`fit_transform_combat_split` / `fit_transform_covbat_split` / `fit_transform_wblr_covbat_split`, also exposed via `ghibli verify-harmonization --out-of-sample`) removes pooled-ComBat's artificial `<0.50` linear site AUC and widens the advantage: **`W-BLR Z` OOS `R² = 0.486`** (`RF AUC = 0.889`) and **`W-BLR + CovBat` OOS `R² = 0.448`** (`RF AUC = 0.879`) vs. `ComBat OOS R² = 0.351` (`RF AUC = 0.949`) and `CovBat OOS R² = 0.332` (`RF AUC = 0.929`).
3. **Full 4-Modality `SHASH HBR` (MCMC via `nutpie`) & Multimodal Strict OOS CV Extension ([`04g_pcntoolkit_hbr_comparison.py`](04g_pcntoolkit_hbr_comparison.py) → [`references/stage2e_hbr_comparison.json`](references/stage2e_hbr_comparison.json)):**
   - **Real `ON-Harmony` All 4 Modalities (`65/65` `SHASHb` features converged, `0` fallbacks):** `SHASH HBR` / `SHASH HBR + CovBat` achieves the strongest marginal Gaussianization across every modality and sets new best multivariate marks on `T2w`, `bold`, and `dwi`:
     - `T1w` (`19` IQMs): `|Skew| 0.829 → 0.034`, `Shapiro 78.9% → 0.0%` (`HBR Z`), `RF AUC 0.995 → 0.646` (vs. `0.734` CovBat).
     - `T2w` (`19` IQMs): `|Skew| 1.079 → 0.049`, `Shapiro 100.0% → 5.3%`, **`RF AUC 0.999 → 0.662`** (beats `W-BLR+CovBat 0.701` and `CovBat 0.821`).
     - `bold` (`16` IQMs): `|Skew| 0.884 → 0.076`, **`Shapiro 81.2% → 0.0%`**, **`RF AUC 0.977 → 0.517`** (chance!).
     - `dwi` (`11` IQMs): `|Skew| 1.442 → 0.130`, `Shapiro 72.7% → 18.2%` (vs. `72.7%` CovBat), lowest **`CovF = 4.45`** (vs. `5.61` CovBat).
   - **Confounded 6-Site `T1w` (Strict 5-Fold OOS CV, 19 IQMs):** Hierarchical partial pooling preserves dramatically more confounded defect signal (**`SHASH HBR Z` OOS `R² = 0.576`** — `+0.244` over `CovBat` and `+0.090` over `W-BLR`; pooled `0.630`), while **`SHASH HBR + CovBat`** achieves the lowest OOS nonlinear `Site RF AUC` (`0.817` vs. `0.879` `W-BLR + CovBat`, `0.929` `CovBat`).
   - **Multimodal Balanced Strict OOS CV (`Sim T1w`, `Sim bold`, `Sim dwi`):** On well-powered `Sim T1w` (`n = 36/site`), all methods generalize smoothly (`W-BLR Z OOS R² = 0.818`, `SHASH HBR + CovBat` lowest OOS `RF AUC = 0.800` vs. `0.916` CovBat). On small-$N$ `Sim bold` & `Sim dwi` (`n_train = 9–10/site`), strict in-fold OOS CV uncovers severe **small-sample CovBat OOS overfitting** (`CovBat OOS R² = -0.299 / -2.346`, hidden under pooled evaluation), whereas `ComBat` (`0.721 / 0.729`) and `SHASH HBR Z` (`0.524 / 0.591`) remain stable.
   - **Real `WMH 2017` `3 → 5` Unseen-Scanner Transfer (`n_cal = 5`, incl. `GE 1.5T` & `Philips PET/MR`):** `Mode B W-BLR` outperforms `Mode B SHASH HBR` under tiny-calibration cross-field-strength shifts (`Site η² = 0.095` / `RF AUC = 0.704` in `4.3s` vs. `0.152` / `0.848` in `109.3s`) because HBR's hierarchical shrinkage pulls small-sample `1.5T`/`PET-MR` offsets back toward the `3T` hyperprior—yielding a clear practical selection rule (`SHASH HBR` for confounded cohorts with $N_{\text{site}} \ge 20$; `W-BLR` for fast scaling and small-$n_{\text{cal}}$ cross-field-strength transfer; avoid OOS CovBat when $N_{\text{site}} \lesssim 10$).

### Quickstart (Stage 2E)

```bash
uv run --no-sync python benchmarks/04d_pcntoolkit_harmonization_benchmark.py
uv run --no-sync python benchmarks/04g_pcntoolkit_hbr_comparison.py --n-jobs 4
```

---

## Stage 2F Results: SPINS Traveling-Subject DWI Alignment Against QSIPrep 1.0.1 + FSL `eddy` (`n = 30`)

Tracked in [`references/stage2f_spins_qsiprep_dwi_alignment.json`](references/stage2f_spins_qsiprep_dwi_alignment.json) via [`04e_spins_qsiprep_dwi_alignment.py`](04e_spins_qsiprep_dwi_alignment.py) (validated against `30/30` completed `pennlinc/qsiprep:1.0.1` + FSL `eddy` `repol`/`cnr_maps` sessions spanning 4 traveling phantoms, 6 scanners, 2 vendors, and 3 mid-study hardware upgrades):

1. **Zero-Preprocessing Algorithmic & Post-`eddy` CNR Parity (`n = 30`):**
   - `ghibli raw_neighbor_corr` (`<2 s/scan`, zero preprocessing) tracks QSIPrep **`t1_neighbor_corr`** at **`ρ = +0.954`** (`p = 3.8e-16`, `r = +0.947`; within-Siemens `+0.821`, within-GE `+0.886`), **`raw_masked_neighbor_corr`** at **`ρ = +0.941`** (`r = +0.961`), **`t1_masked_neighbor_corr`** at **`ρ = +0.903`**, and unmasked **`raw_neighbor_corr`** at **`ρ = +0.801`** (within-Siemens `+0.904`, within-GE `+0.854`).
   - Crucially, `ghibli raw_neighbor_corr` also tracks post-`eddy` **`CNR1_median`** ($b=1000$ CNR) at **`ρ = +0.880`** (`p = 1.4e-10`), **`CNR0_median`** ($b=0$ tSNR) at **`ρ = +0.827`**, MP-PCA **`DWIDenoise_change`** at **`ρ = -0.712`**, and **`MRDeGibbs_change`** at **`ρ = -0.589`**.
   - Blind shell-aware `mean_fd` aligns with post-`eddy` `mean_fd` (**`ρ = +0.651`**, within-Siemens **`+0.796`**) and `max_rel_translation` (**`ρ = +0.721`**); `raw_num_bad_slices` matches QSIPrep exactly on **`29 / 30` (`96.7%`)** scans.
2. **100% Mid-Study Hardware Upgrade Parity (`3 / 3` Upgrades & `6 / 6` Paired Within-Subject Trajectories):**
   - **`MRC → MRP` (`TrioTim 32ch → Prisma_fit 64ch`):** `ghibli NDC d = +3.93` vs. `QSIPrep T1 NDC +5.96` / `eddy CNR1 +1.72`; `ghibli mean_fd d = -5.52` vs. `eddy mean_fd -3.37`.
   - **`CMH → CMP` (`GE MR750 8ch → Prisma 64ch AC`):** `ghibli NDC d = +1.90` vs. `QSIPrep T1 NDC +4.74` / `eddy CNR1 +3.21`; `ghibli mean_fd d = -4.11` vs. `eddy mean_fd -0.78`.
   - **`ZHH → ZHP` (`GE Signa 8ch → Prisma 64ch SoS`):** `ghibli NDC d = +3.54` vs. `QSIPrep T1 NDC +6.00` / `eddy CNR1 +7.31`; `ghibli mean_fd d = -6.68` vs. `eddy mean_fd -1.78`.
   - Six-scanner `site_eta2` parity: `ghibli raw_neighbor_corr` (`0.808`) ↔ `raw_masked_neighbor_corr` (`0.906`), `t1_neighbor_corr` (`0.933`), `CNR1_median` (`0.850`); `piesno_sigma` (`0.941`) ↔ `DWIDenoise_change` (`0.940`).
3. **Cross-Vendor Background-Air Physics Discovery & Within-Brain Resolution (`b0_tsnr` / `snr_shell_high_wb`):**
   - Background-air SNR (`raw_b0_snr`, `snr_shell_high`) inverts across vendors (`ρ = -0.461 / -0.636`, flipping sign on `2/3` upgrades) because GE scanners apply **background air masking** (`CMH`/`ZHH` corner air median `= 0.0`, `nz = 62–78%`, artificially inflating air-based SNR to `31.6–38.4`), whereas Siemens 64ch Sum-of-Squares reconstructions (`MRP`/`ZHP`) exhibit a strong **non-central $\chi$ background floor** (corner air median `= 71–82`, depressing `N=1` PIESNO SNR to `13.5–16.3` despite achieving the highest within-brain `eddy CNR0 = 46.3–47.0` / `CNR1 = 2.61–3.01`). By contrast, Siemens Adaptive Combine (`CMP`) lowers the air floor ~9× (`corner = 9.0`), restoring positive agreement on `CMH → CMP` (`d = +1.53` vs. `+1.15`).
   - **Resolved via `compute_within_brain_b0_tsnr()` (`src/ghibli/iqm/diffusion.py`):** Restricting noise estimation strictly to a 2-voxel eroded interior brain mask, aligning $b=0$ volumes with brain-masked sub-voxel `phase_cross_correlation` + unitary `fourier_shift` (Parseval-preserving, zero interpolation smoothing), and computing the drift-immune successive-difference (von Neumann) noise estimator flips SPINS alignment from `ρ = -0.461 → +0.889` (`b0_tsnr` vs. `CNR0_median`, `p = 5.2e-11`, Siemens `+0.700`, GE `+0.943`) and `-0.636 → +0.876` (`snr_shell_high_wb` vs. `CNR1_median`, `p = 2.3e-10`), achieves **`3/3` (`100%`) positive upgrade parity** (`MRC→MRP +1.77`, `CMH→CMP +1.67`, `ZHH→ZHP +2.87`), and validates across all `8` Siemens/GE/Philips `ON-Harmony` scanners (`n = 165`, `b0_tsnr` vs. `eddy_b0_tsnr` `scan ρ = +0.731`, physical range `17.6–28.2` vs. `eddy` `14.9–30.7`; `snr_shell_high_wb` vs. `dMRI_qc_cnr_avg_2` `scan ρ = +0.634`).

### Quickstart (Stage 2F)

```bash
uv run --no-sync python benchmarks/04e_spins_qsiprep_dwi_alignment.py
```

---

## Stage 2G Results: PCNtoolkit Mode B Unseen-Site Normative QC Transfer

Tracked in [`references/stage2g_pcntoolkit_mode_b_transfer.json`](references/stage2g_pcntoolkit_mode_b_transfer.json) via [`04f_pcntoolkit_mode_b_transfer.py`](04f_pcntoolkit_mode_b_transfer.py) (backed by `transfer_normative_zscores()` in `src/ghibli/harmonization/normative.py`):

1. **Real Zero-Shot Transfer (`MR-ART Prisma` → `24 Unseen Real Scanners` across `ON-Harmony`, `SRPBS`, `SPINS`):**
   - `W-BLR Transfer` (fitting Sinh-Arcsinh Warped BLR on clean `MR-ART` Score 1 and adapting to unseen scanners via `BLR.transfer()`) slashes `HGB` Clean FPR (`Pred ≥ 2`) and cross-scanner FPR range dramatically below `Raw` and Stage 2C's `Iter-Pseudo CovBat`:
     - **`ON-Harmony` (8 scanners):** `Raw 56.4%` (`range 0.70`) → `Iter-Pseudo CovBat 40.0%` (`0.63`) → **`W-BLR Transfer (All) 8.5%` (`0.13`)** / `W-BLR (Iter) 20.0%` (`0.33`).
     - **`SRPBS` (12 scanners):** `Raw 73.6%` (`1.00`) → `Iter-Pseudo CovBat 30.2%` (`0.62`) → **`W-BLR Transfer (Iter) 17.0%`** / `W-BLR (All) 17.9%` (`0.44`).
     - **`SPINS` (4 scanners, `n ≥ 6`):** `Raw 100.0%` → `Iter-Pseudo CovBat 30.9%` (`0.56`) → **`W-BLR Transfer 9.5%` (`0.17`)** (`RF`: **`0.0%`** across all 4 scanners!).
2. **Simulated 6-Site Prevalence-Shift Stress Test (`20%–89%` Motion Across Unseen Scanners):**
   - Naive `W-BLR Transfer (All)` collapses when an unseen cohort is heavily motion-contaminated (`HGB Macro-F1 = 0.233`), confirming that `BLR.transfer` requires a clean-like local calibration subset.
   - **Zero-target-label Iterative Pseudo-Clean `W-BLR Transfer + Anchored CovBat` Hybrid** resolves this completely, achieving **`HGB Macro-F1 = 0.803`** and **`Clean FPR = 4.8%`** — outperforming Stage 2C's `Iter-Pseudo CovBat` (`0.740` / `9.5%`) by **`+0.063` Macro-F1** while halving false positives.
3. **Pure Zero-Defect-Label Normative Anomaly Scoring & Clinical Calibration Curve:**
   - Using **zero motion/artifact labels anywhere** (clean reference covariance + unseen-site `BLR.transfer` Mahalanobis $Z$-distance), zero-label anomaly scoring reaches **`ROC-AUC = 0.883`** (Balanced) and **`0.898`** (Prevalence-Shift; **`0.964`** for Severe Score 3), rising to **`0.964–0.972`** with clean calibration (`Oracle Cal`).
   - Strict held-out calibration curves (`n_cal ∈ {2, 3, 4, 5, 6}` clean scans/scanner, 5 seeds) show `Zero-Label Mahalanobis AUC` (`0.885–0.894`) and `HGB Macro-F1` (`0.661–0.678`) plateauing with as few as **4–5 local clean scans per unseen scanner**.

### Quickstart (Stage 2G)

```bash
uv run --no-sync python benchmarks/04f_pcntoolkit_mode_b_transfer.py
```

---

## Stage 2H Results: Full-Circle Real-vs-Simulated Supplemental Mirror Twins

Tracked in [`references/stage2h_full_circle_mirror_twins.json`](references/stage2h_full_circle_mirror_twins.json) via [`05_full_circle_mirror_twins.py`](05_full_circle_mirror_twins.py):

1. **Twin 5 — Simulated `SPINS` DWI Hardware Upgrades & Vendor Air-Floor Physics (`n = 48` DWI, 6 Simulated Scanners):**
   - Using `SiteProfileConfig.background_air_masking=True` (GE) vs. 64ch non-central $\chi$ SoS air floors (Siemens), within-brain `b0_tsnr`, `snr_shell_high_wb`, and `raw_neighbor_corr` achieve **`3 / 3` (`100%`) positive upgrade parity** (`Sim_MRC→MRP`: `+0.56 / +0.40 / +2.01`; `Sim_CMH→CMP`: `+1.94 / +1.67 / +9.26`; `Sim_ZHH→ZHP`: `+2.92 / +2.61 / +10.96`), while background-air `snr_shell_high` collapses on GE→SoS (`d = +0.35`, with noisier GE `Sim_CMH` `5.11` exceeding cleaner Siemens SoS `Sim_ZHP` `4.05` and `Sim_MRP` `4.59`).
   - **Twin 3b (`DWI IQMs` vs. DIPY `DTI FA` on the same 48 volumes):** Raw site shifts are **`13×` larger** in `Sim DWI IQMs` (`mean ANOVA F = 121.3`, `Site RF AUC = 0.980`) than in derived `Sim DTI FA` biomarkers (`mean ANOVA F = 9.1`, `Site RF AUC = 0.702`), mirroring real `ON-Harmony`.
2. **Twin 2 Completion — 6-Scanner Simulated `T2w` Cohort (`n = 90`):**
   - Mirrors `ON-Harmony T2w`: `Hybrid (W-BLR Z + CovBat)` achieves the lowest skewness (`0.470 → 0.276`), lowest covariance divergence (`9.45 → 7.12`), and lowest `Site RF AUC` (`0.994 → 0.291`) across all harmonizers (`ComBat 0.353`, `CovBat 0.353`, `W-BLR Z 0.323`).
3. **Twin 1 Extension — 3-Modality Multi-Artifact Mixture Sweep (`T1w`, `bold`, `dwi`):**
   - Sweeping single artifacts (`s ∈ {0.25, 0.50, 0.75}`) vs. pairwise and triple mixtures (`s = 0.50`) demonstrates selective IQM specificity (`nyquist_n2_ghost → gsr_y`, `dwi_slice_dropout → raw_num_bad_slices`, `motion_4d → fd_mean / b0_tsnr`) and physically realistic compound saturation (`T1w snrd_total ratio 0.677`, `BOLD tsnr ratio 0.801`, `DWI NDC ratio 0.823`).

### Quickstart (Stage 2H)

```bash
uv run --no-sync python benchmarks/05_full_circle_mirror_twins.py --workers 6
```

---

## Stage 2I Results: Train-on-Synthetic Test-on-Real (`TSTR`), Official `MRIQC 24.0.2` Audit & Visual/Distributional Realism

Tracked in [`references/stage2i_tstr_mriqc_realism.json`](references/stage2i_tstr_mriqc_realism.json) via [`06_tstr_mriqc_and_realism_audit.py`](06_tstr_mriqc_and_realism_audit.py):

1. **Train-on-Synthetic, Test-on-Real (`TSTR`) & Low-Label Augmentation on Real `MR-ART` (PE-aligned `Motion3D`, anchors `s ∈ {0.0, 0.45/0.46, 0.75}`):**
   - **Same-Scanner Clean-Only `TSTR` (zero real motion scans → `361` disjoint real `MR-ART` scans):** `RF` achieves **`Macro-F1 = 0.747`**, **`QWK = 0.855`**, **`AUC (1 vs 2/3) = 0.938`**, and **`AUC (3 vs 1/2) = 0.959`**—reaching **`97.7%`** of the full-real `TRTR` `QWK` ceiling (`0.875`) and exceeding the `TRTR` `AUC 1v23` (`0.935`); `LR` achieves **`AUC 1v23 = 0.935` / `AUC 3v12 = 0.968` / `QWK = 0.802`**.
   - **100% Cross-Cohort `T1w TSTR` (`ON-Harmony OXF1PRI` clean `T1w` + `ghibli` → ALL `436` real `MR-ART` scans, zero `MR-ART` scans in training):** Paired with zero-label **quantile-anchored pseudo-clean CovBat**, `RF` reaches **`Macro-F1 = 0.765`**, **`QWK = 0.866`**, **`AUC (1 vs 2/3) = 0.954`**, and **`AUC (3 vs 1/2) = 0.957`** (**`99.0%`** of full-real `RF TRTR` `QWK` ceiling `0.875`, exceeding `TRTR` `AUC 1v23 = 0.935`), and `HGB` reaches **`F1 = 0.751 / QWK = 0.840`** (exceeding full-real `HGB TRTR` `0.720 / 0.824`); even unharmonized `Raw LR` achieves `AUC = 0.948 / 0.965`.
   - **4D Zero-Shot `TSTR` (`Analysis 1D`: `BOLD` & `DWI`):** Training strictly on `72` synthetic 6-site `Sim BOLD` scans transfers zero-shot to all `405` real 12-scanner `SRPBS` BOLD scans against official MRIQC (`Raw` `fd_mean ≥ 0.20 mm` **`AUC = 0.820`**, `aqi ρ = +0.588`, `-tSNR +0.585`; `ComBat` lifts `fd_mean ρ = +0.550`, `dvars_nstd +0.570`, `aqi +0.608`, `-tSNR +0.598`); training on `72` `Sim DWI` scans transfers zero-shot to `30` real `SPINS` DWI scans tracking post-`eddy` **`mean_fd` at `ρ = +0.659`** (while raw burden transfer reproduces Stage 2F's GE-air-mask vs. Siemens-SoS SNR inversion).
   - **Low-Label Synthetic Augmentation (`n_real ∈ {0, 5, 10, 20, 40}` real MR-ART subjects, 83 held-out test subjects, 5 seeds):** Adding `75` `ghibli` synthetic scans improves held-out real `QWK` and `AUC` at **every** sample size for both `LR` (`n=5`: `QWK 0.764 → 0.826`, `AUC 0.920 → 0.942`; `n=40`: `F1 0.691 → 0.737`, `QWK 0.795 → 0.841`) and `HGB` (`n=5`: `F1 0.180 → 0.717`, `QWK 0.000 → 0.828`; `n=20`: `QWK 0.735 → 0.805`).
2. **Third-Party Official Containerized `MRIQC 24.0.2` External Audit (`10 T1w` + `7 bold` synthetic ramps, zero self-grading):**
   - Official `MRIQC` responds with **exact `ρ = ±1.000` monotonicity** to every primary `ghibli` ramp: PE-aligned `T1w motion_3d` (`cjv +1.000`, `snrd_total -1.000`, `snr_wm -1.000`), `T1w bias_field` (`inu_range +1.000`), `T1w rician_noise` (`snr_wm -1.000`, `summary_bg_stdv +1.000`), `BOLD motion_4d` (`fd_mean +1.000`, `dvars_nstd +1.000`, `tsnr -1.000`, `aqi +1.000`), and `BOLD nyquist_n2_ghost` (`gsr_y +1.000`, `efc +1.000`), with pooled `MRIQC ↔ ghibli` correlations of `0.855–0.988` (`T1w` primary IQMs) and `0.893–1.000` (`BOLD`).
3. **Distributional Overlap & Matched Visual Realism (`MR-ART` vs. PE-aligned `ghibli`):**
   - Across 7 primary motion IQMs in standardized real-MR-ART $z$-units, mean Wasserstein-1 distance is **`0.241 σ`** for `ghibli Score 2 ↔ Real Score 2` and **`0.422 σ`** for `ghibli Score 3 ↔ Real Score 3` (down `25%` from `0.560 σ` pre-PE-alignment, vs. `1.427 σ` for `Real Score 1 ↔ Real Score 3`), with matched anterior–posterior (`pe_axis=1`) air-ghosting orientation in `fig2_real_vs_ghibli_visual_strip.png`.

### Quickstart (Stage 2I)

```bash
uv run --no-sync python benchmarks/06_tstr_mriqc_and_realism_audit.py --workers 4
```

---

## Stage 3B Results: Longitudinal Diffeomorphic Atrophy, Biological Covariate Preservation & Motion Pseudo-Atrophy

Tracked in [`references/stage3b_atrophy_and_covariates.json`](references/stage3b_atrophy_and_covariates.json) via [`07_stage3b_atrophy_and_covariates.py`](07_stage3b_atrophy_and_covariates.py) (backed by `src/ghibli/biology/atrophy.py` and `src/ghibli/biology/volumetrics.py`, Stage `BIOLOGICAL_PRE = 5` strictly upstream of `SITE_PRE` and excluded from `defect_burden`):

1. **3B-1 — Biophysical Fidelity, Blind Volumetric Recovery & IQM Orthogonality (`n = 16` real `MR-ART` subjects × `{0%, -2%, -4%, -6%, -8%}` global + `-6%` focal `medial_temporal` = `96` scans):**
   - **100% strictly diffeomorphic & ICV-conserving:** `min det(J) = 0.229 > 0` everywhere across all 96 warps (median `0.444` at `-8%`, `0.793` at `-2%`); Monro-Kellie `max |ΔICV| = 0.58%`.
   - **Exact volume tracking:** Commanded vs. realized Jacobian GM loss achieves **`r = 0.9998`** (`0.00% → -1.95% → -3.98% → -5.97% → -7.97%`), blind soft-PVE recovery reaches **`r = 0.984`** (`ΔGM%`) and **`r = 0.984`** (`ΔBPF`), and ventricular expansion tracks monotonically (`ρ = -0.945`, `+29% → +113%`). Focal `-6%` `medial_temporal` achieves **`-5.87%`** ROI GM contraction vs. **`-0.29%`** global GM (`20×` localization; blind MTL `-2.80%` vs. global `-0.36%`).
   - **Zero false-positive QC inflation:** `cjv` (`0.578 → 0.572`) and `snrd_total` (`79.04 → 79.04`) remain flat across `-8%` global atrophy, and disjoint `MR-ART` `LR` QC FPR stays flat/declining (`6.25% → 0.00%`).
2. **3B-2 — Longitudinal Atrophy Across a Mid-Study `Trio → Prisma` Upgrade + 20% Clinical Motion (`n = 30 × 3` timepoints = `90` scans; 15 `CN` `-0.5%/yr` vs. 15 `AD/MCI` `-1.75%/yr`):**
   - Stage 2G **Mode B `W-BLR` Transfer QC gating** detects **`100.0%` (`6/6`)** of motion-corrupted follow-ups at **`14.3%`** clean FPR (whereas unanchored target-only ComBat flags `100%` of clean scans).
   - Running **`ComBat (No Year)`** absorbs progression into the mid-study upgrade, flipping `CN` `BPF` slope positive (`-0.00292 → +0.00062 / yr`) and inflating slope `MAE` **`2.6×`** (`0.00239 → 0.00611 / yr`). Pairing Mode B QC gating with `year`-adjusted harmonization restores accurate longitudinal slopes (**`QC-Gated CovBat + Year`: `MAE = 0.00264 / yr`, `CN vs AD d = 3.70, AUC = 1.000`**; `QC-Gated ComBat + Year`: `d = 3.70, AUC = 1.000`).
3. **3B-3 — Real `Age` & `Sex` Covariate Preservation Under 6-Site Confounding (`n = 119` clean real `MR-ART` subjects, real `age 18.15–74.80 yr`, `median 25.84`, `n >= 60: 7`, `76 F / 43 M`):**
   - Blind volumetrics cross-check strongly against official `MRIQC 24.0.2` (`gm_frac ↔ icvs_gm ρ = +0.740`, `bpf ↔ 1-icvs_csf ρ = +0.759`) and capture real single-scanner biology (`Sex ICV d = +1.771`, `Sex GM vol d = +1.296`, `Sex BPF d = -0.010`, `Age–GM% ρ = -0.678`, `Age–BPF ρ = -0.264 / -0.00791 per decade`).
   - Under strong 6-scanner confounding (`Site–Age η² = 0.285`, `Site–Sex η² = 0.523`, +14 motion scans caught at `92.9%` sensitivity / `6.7%` FPR by Mode B QC, `n = 99` retained), **`ComBat (No Covars)` erases 50% of the real Sex ICV effect (`1.771 → 0.893`)** and attenuates `Age–GM%` (`-0.678 → -0.524`). Covariate-aware **`CovBat (Age + Sex)`** (`Sex ICV d = 1.785`, `Age–BPF slope = -0.00821/dec`, **`residual Site η² = 0.0022` — `16×` removal**), **`ComBat (Age + Sex)`** (`η² = 0.0077`), and **`PCNtoolkit W-BLR (Age + Sex)`** (`Age–GM% ρ = -0.693`, `η² = 0.0061`) preserve biology while removing scanner variance.
4. **3B-4 — Motion-Induced "Pseudo-Atrophy" Stress Test (Reuter et al., 2015 Replication; `0%` True Atrophy, PE-Aligned `Motion3D`):**
   - Simulated `motion_3d` (`n = 16`, `s = 0.0 → 0.75`) produces apparent GM loss of **`-0.28%` (`s=0.20`) → `-2.74%` (`s=0.35`) → `-7.71%` (`s=0.55`) → `-8.07%` (`s=0.75`)**, closely matching real within-subject `MR-ART` human motion pseudo-atrophy (`Score 2: -3.26%`, `Score 3: -6.42%`, `n = 353` paired scans).
   - Disjoint blind `ghibli` QC separates true biological atrophy (`3B-1`) from motion pseudo-atrophy (`3B-4`) with **`ROC-AUC = 0.992` (`LR`) / `0.911` (`HGB`)**, slashing mean residual motion-induced GM error from **`-8.07%`** down to **`0.39%`**.
5. **3B External Audit (`07b_stage3b_mriqc_and_fwhm_audit.py` → [`references/stage3b_mriqc_and_fwhm_audit.json`](references/stage3b_mriqc_and_fwhm_audit.json)):**
   - **Official Containerized `MRIQC 24.0.2` Verification (`10` scans = 2 `MR-ART` subjects × `{0%, -2%, -4%, -6%, -8%}` global atrophy, zero self-grading):** Official `MRIQC` tissue fractions track commanded diffeomorphic atrophy with **exact `icvs_gm` `ρ = -1.000`** (`r = 0.947`), **`icvs_csf` `ρ = +0.950`**, and `ghibli ↔ MRIQC ΔBPF r = 0.893`, while official `cjv` shifts only `+3.8%` (`0.577 → 0.600`) and a disjoint **official-MRIQC `LR` classifier** (trained on the other 146 real `MR-ART` subjects) exhibits **`0.0%` FPR across all 10 scans** (`P = 0.140 → 0.148`; official-MRIQC `HGB` returns to `0.0%` at `-8%`, `P = 0.257 → 0.280`).
   - **`fwhm_avg` & `HGB` Decomposition (`n = 119` real `MR-ART` + `n = 8` zero-atrophy `+0.5 vox` spline controls):** Real human aging/CSF expansion increases `fwhm_avg` (`CSF ↔ ghibli fwhm_avg ρ = +0.471`, `CSF ↔ MRIQC fwhm_avg ρ = +0.250`, `+1.03 mm` per `+0.10` CSF), accounting for **`+0.39 mm` (~50%)** of the `+0.80 mm` `-8%` shift, while worst-case `+0.5 vox` cubic B-spline (`order=3`) accounts for **`+0.28 mm`** (`0.0%` `LR`/`HGB` FPR—vs. `+1.56 mm` for linear `order=1`). Feature ablation shows `3B-1` `HGB`'s `+2/16` FPR tick at `-8%` is driven by mild periventricular `iqm_snr_wm` variance (`13.04 → 12.35`), clamping which restores exact baseline FPR (`31.25% → 18.75%`).

### Quickstart (Stage 3B)

```bash
uv run --no-sync python benchmarks/07_stage3b_atrophy_and_covariates.py
uv run --no-sync python benchmarks/07b_stage3b_mriqc_and_fwhm_audit.py --nprocs 6
```

---

## Stage 3A Results: Multi-Pathology Real Lesion Audit, `BIOLOGICAL_PRE` Lesion Engine & Full-Circle Mirror Twins

Tracked in [`references/stage3a_real_lesion_audit.json`](references/stage3a_real_lesion_audit.json) (`08a_stage3a_real_lesion_audit.py`) and [`references/stage3a_lesion_full_circle.json`](references/stage3a_lesion_full_circle.json) (`08b_stage3a_lesion_simulation_and_full_circle.py`), backed by `src/ghibli/biology/lesions.py` (`LesionConfig`, `apply_focal_lesion`, `render_lesion_on_contrast`), non-monotone multi-contrast overrides in `src/ghibli/synthesis/contrast.py`, and lesion-masked IQM extraction (`exclude_mask`) in `src/ghibli/iqm/structural.py`.

1. **Real Multi-Pathology Empirical Grounding (`8` curated open-access cohorts, `21.6 GB`, `n = 275` mask-annotated multi-contrast patients + `n = 420` intact whole-head scans):**
   - **Non-Monotone Cross-Contrast Physics (`ratio_to_wm` medians):**
     - `WMH 2017` (`n = 60`, 3 vendors, median `15.1 cm³`): `T1w = 0.837× NAWM` (`z = -1.12`) vs. **`FLAIR = 1.828× NAWM`** (`1.365× GM`, `z = +4.89`).
     - `MSLesSeg` (`n = 40`, median `4.75 cm³`): **`T1w = 0.965× NAWM`** (T1-isointense, `z = -0.25`) vs. `T2w = 1.413×` / **`FLAIR = 1.613× NAWM`** (`z = +6.64`).
     - `ds007045` Multi-Institutional GBM (`n = 30`, 8 hospitals, median `81.4 cm³`): necrotic core (`T1w 0.713 / T2w 2.117 / FLAIR 1.611`), enhancing rim (`T1ce 1.533× GM`), peritumoral edema (`T1w 0.854 / T2w 1.562 / FLAIR 1.719`); consistent with intact `ds001226` glioma (`0.755×`) & meningioma (`0.744×`).
     - `EPISURG` Resection Cavities (`n = 40`, median `11.1 cm³`): deepest focal void (`T1w = 0.241× NAWM`, `z = -7.84`).
     - `ds004884` ARC Chronic Stroke (`n = 40`, median `107.0 cm³`): core `T1w = 0.481×` / `T2w = 2.336×` / heterogeneous `FLAIR = 1.220×` (`CV = 0.479`), plus 2-voxel perilesional gliosis rim (`T1w = 0.755×`).
     - `ds004199` Bonn FCD Type II (`n = 40`, median `2.44 cm³`): subtle cortical `T1w = 0.854×` (`1.078× GM`) / `FLAIR = 1.274× NAWM` (`z = +2.60`).
   - **Real Pathology-Induced QC False-Positive Bias, Focal Lesion Masking (`n = 145`) & Multi-Vendor `WMH 2017` Harmonization:**
     - Across intact patient cohorts, raw `MR-ART` QC suffers severe cross-scanner rejection (`68.6%–100%`), while **Mode B `W-BLR` transfer** exposes true pathology-driven FPR inflation: `EPISURG` paired pre-op (`7.5%` HGB) → post-op cavity (`20.0%` HGB; cavity volume ↔ `inu_range ρ = +0.368`, `wblr_prob_LR ρ = +0.281`); `ds001226` matched controls (`0.0%` HGB) → meningioma (`42.9%` HGB; tumor vol ↔ `efc ρ = +0.491`, `inu_range ρ = +0.424`); and `WMH 2017` **`WMH vol ↔ T1w cjv ρ = +0.503`** & **`wblr_prob_LR ρ = +0.449`** (preferentially flagging high-WMH patients!).
     - Running **lesion-masked IQMs (`exclude_mask`) across all `145` real focal non-aging patient scans** (`ds004884` stroke, `ds001226` tumors, `EPISURG` cavities, `ds004199` FCD) eliminates `ARC` stroke-volume `inu_range` bias (`ρ: +0.235 → +0.044`, `HGB FPR 42.5% → 37.5%`), lowers `BTC` tumor `inu_range` (`+0.424 → +0.332`) and `wblr_prob_LR` (`+0.321 → +0.262`) bias, and lowers `Bonn FCD` `cjv` bias (`+0.232 → +0.180`) while preserving sensitivity to genuine co-occurring clinical motion/hardware effects outside the lesion mask.
     - Across `WMH 2017`'s 3 real vendors (Philips/Siemens/GE), `Raw` Site RF AUC is `0.994` (`T1w`) / `1.000` (`FLAIR`); `CovBat + WMH` cuts `mean Site η²` `63×` (`0.468 → 0.0074`) while strengthening `cjv ↔ WMH vol` (`0.503 → 0.596`), and **`WBLR_WMH` (conditioned on `log_wmh_vol`)** achieves the lowest residual Site RF AUC (`0.642` `T1w` / `0.573` `FLAIR`) while orthogonalizing `Z`-scores against WMH volume (`ρ = 0.017`).
   - **Targeted Official Containerized `MRIQC 24.0.2` Real Audit (`24` stratified scans):** `20/24` completed cleanly (`ghibli ↔ MRIQC 24.0.2` `fwhm_avg ρ = +0.869`, `wm2max +0.806`, `inu_range +0.776`), confirming real pathology `cjv` inflation (controls `0.761` vs. tumor `1.196`, stroke `1.058`, WMH `0.826`), while `4/24` vendor-air-masked clinical scans (`3` `MSLesSeg_RAW`, `1` `ARC`) crashed `MRIQC`'s `ComputeQI2` (`MAD = 0.0 → NaN`), compared to `0` crashes in `ghibli`.
2. **Full-Circle Mirror Twins (`08b_stage3a_lesion_simulation_and_full_circle.py`, PE-Aligned `Motion3D`):**
   - **3A-1 (Real-vs-Simulated Non-Monotone Physics & Lesion-Masked QC Fix):** Parametric & real-transplanted `BIOLOGICAL_PRE` lesions match real 8-cohort `T1w` and `FLAIR` ratios across all 6 classes (`wmh`: `0.848 / 1.677` vs. real `0.837 / 1.828`; `ms_plaque`: `0.944 / 1.487` vs. `0.965 / 1.613`; `tumor`: `0.832 / 1.522` with diffeomorphic mass effect `min det(J) = 0.180 > 0`; `cavity`: `0.259 / 0.124`; `stroke`: `0.530 / 1.176`; `fcd`: `0.843 / 1.253`). Unmasked artifact-free `80 cm³` tumors (`LR FPR = 41.7%`, `HGB = 75.0%`) and `105 cm³` strokes (`LR FPR = 25.0%`) are slashed by **lesion-masked IQM extraction (`exclude_mask`)** to `8.3%` (`5×` reduction) and `0.0%` (`100%` eliminated), respectively, with `0.0%` `LR` FPR across all 6 transplanted-mask classes.
   - **3A-2 (Real Patient Scans + `ghibli` Artifacts, `n = 120` scans):** Lesion-masked QC preserves or improves real-scan `motion_3d` detection across clinical cohorts (`tumor LR AUC 0.938 → 0.969`, `tumor HGB AUC 0.781 → 0.938`, `fcd HGB 0.906`, `wmh HGB 0.859`, `stroke HGB 0.875–0.906`).
   - **3A-3 (Downstream 6-Site Clinical WMH Cohort & Selection Bias):** `Raw MR-ART QC` rejects `100%` of multi-site scans; `Mode B W-BLR` recovers **`100%` motion sensitivity**, and **lesion-masked `W-BLR`** cuts clinical WMH selection bias **`2.4×`** (`-6.47% → -2.73%`) and clean WMH FPR (`14.8% → 11.1%`).
   - **3A-4 (Paired Pre-Op Tumor → Post-Op Resection Cavity + `Trio → Prisma` Upgrade):** Mirrors real paired `EPISURG` (`n = 40`, `ΔBPF = -0.0087`) and `BTC` (`n = 19`, `ΔBPF = -0.0121`) surgical transitions while achieving **`ROC-AUC = 1.000`** post-op motion detection.
   - **Part E (Independent Official Containerized `MRIQC 24.0.2` Synthetic Audit, `18/18` scans):** `ghibli ↔ MRIQC` parity reaches `cnr ρ = +0.967`, `inu_range +0.964`, `fwhm_avg +0.748`; disjoint official-MRIQC `LR` & `HGB` classifiers exhibit **`0.0%` FPR across all 12 artifact-free synthetic lesion scans** (while `wmh25` triples `P(Artifact)` `0.112 → 0.338`, mirroring real `WMH 2017`) and **`100%` detection on `tumor45 + motion_3d` (`P = 0.999`)**.
3. **5-Scanner `WMH 2017` Unseen-Site Transfer Extension (`08c_stage3a_wmh_5scanner_transfer.py` → [`references/stage3a_wmh_5scanner_transfer.json`](references/stage3a_wmh_5scanner_transfer.json), `n = 170` patients, `340` scans across `5` clinical scanners incl. unseen `GE 1.5T` & `Philips VU PET/MR`):**
   - Non-monotone WMH contrast holds across all field strengths (`GE 1.5T`: `T1w 0.811× / FLAIR 1.923×`; `Philips PET/MR`: `0.942× / 1.929×`).
   - Pooled 5-scanner `CovBat_WMH` slashes `T1w Site η²` **`267×`** (`0.641 → 0.0024`, `RF AUC 0.999 → 0.749`) while preserving `cjv ↔ WMH vol` (`0.447 → 0.540`), and `WBLR_WMH` achieves the lowest `FLAIR Site RF AUC` (`0.707`) while orthogonalizing `Z`-scores against WMH load (`ρ = +0.025 / +0.044`).
   - Strict 3-training-scanner → 5-test-scanner (`n = 85` held-out, `n_cal = 5`) Mode B `W-BLR` transfer cuts `T1w Site η²` `6.8×` (`0.658 → 0.096`) and `FLAIR Site η²` `4.6×` (`0.576 → 0.124`), slashing zero-shot `MR-ART HGB` FPR on unseen **`GE 1.5T` (`100% → 10%`)** and **`Philips PET/MR` (`70% → 10%`)** while confirming residual `WMH vol ↔ wblr_prob_LR` selection bias (`ρ = +0.27 to +0.55` across 4/5 scanners).
   - **Real 5-Scanner Lesion-Masked QC (`exclude_mask`, `n = 170` patients / `340` scans; `169` world-affine + `1` SimpleITK rigid fallback, median `pre/T1` alignment `r = 0.880`, volume retention `1.000`):** Excluding WMH voxels directly reduces real-cohort selection bias without a covariate model (`WMH vol ↔ T1w cjv ρ: 0.447 → 0.403`, `Utrecht 0.513 → 0.427`; `WMH vol ↔ wblr_prob_LR ρ: 0.326 → 0.256` [`-21%`], `Singapore 0.293 → 0.198`, `Utrecht 0.273 → 0.206`; pooled `LR` FPR `30.6% → 28.2%`), cleanly separating **direct focal-lesion segmentation bias** (removed by `exclude_mask`) from **diffuse co-occurring aging/atrophy/motion frailty** in elderly vascular cohorts (fully orthogonalized via `WBLR_WMH`, `ρ = 0.025`).
   - **Official Containerized `MRIQC 24.0.2` External Audit on ALL `20/20` Unseen-Scanner `T1w` Scans (`10` `GE 1.5T` + `10` `Philips PET/MR`, `0` crashes):** Achieves strong cross-tool parity (`wm2max ρ = +0.943`, `efc +0.919`, `snrd_total +0.817`, `snr_wm +0.771`) and independently confirms the exact Mode B `W-BLR` unseen-scanner transfer rescue on official MRIQC features (`GE 1.5T` Raw FPR **`70% LR / 100% HGB` → `10% LR / 30% HGB`**; `Philips PET/MR` Raw FPR **`40% LR` → `10% LR`**).

### Quickstart (Stage 3A)

```bash
uv run --no-sync python benchmarks/stage3a_fetch_lesion_datasets.py --workers 8 --include-wmh-test
uv run --no-sync python benchmarks/08a_stage3a_real_lesion_audit.py --workers 8 --run-mriqc --mriqc-nprocs 6
uv run --no-sync python benchmarks/08b_stage3a_lesion_simulation_and_full_circle.py --workers 6 --run-mriqc --mriqc-nprocs 6
uv run --no-sync python benchmarks/08c_stage3a_wmh_5scanner_transfer.py --workers 8 --run-mriqc --mriqc-nprocs 6
```

---

## Stage 4 Results: Comprehensive Blind IQM Expansion & Large-Scale Real-Cohort External Validation (`n = 2,055` Scans Across IXI, OASIS-2 & ABIDE-I)

To ensure comprehensive cross-tool IQM coverage beyond MRIQC and validate `ghibli` at scale across independent real clinical and lifespan cohorts, we expanded the single-scan blind IQM suite across all three modalities (+32 strictly additive IQMs: `structural.py` +12 from **CAT12**, **MRIQC 24.0.2 rPVE/GSR**, **MRQy**, and physics-based **Gibbs/clipping**; `functional.py` +8 from **AFNI `gcor`/`3dToutcount`**, **fBIRN `sfnr`/`pct_drift`/`pct_fluctuation`**, **XCP-D `fd_dvars_corr`**, and EPI Venetian-blind/FOV checks; `diffusion.py` +12 from **QSIPrep / `cs_dmri` PR #1183** `dwi_contrast_ratio`/`fixel_coherence`/`fixel_chain_length`/`gradient_table_ratio`, **QSIPrep PR #1203** Veraart **MP-PCA** `mppca_sigma`/`mppca_rank_ratio`, **MRIQC-dMRI** `fa_degenerate_ppm`, and **DTIPrep/PreQual** `b0_drift_pct`/`interleaved_slice_ratio`) and evaluated three large open-access cohorts staged by [`stage4_fetch_external_cohorts.py`](stage4_fetch_external_cohorts.py):

1. **Stage 4A — IXI Lifespan Real Covariates & Multi-Vendor Harmonization (`09a_stage4_ixi_lifespan_covariates.py` → [`references/stage4_ixi_lifespan_covariates.json`](references/stage4_ixi_lifespan_covariates.json), `n = 581` extracted / `n = 563` with age `20.0–86.3 yr` & sex across 3 hospital scanners: `Guys Philips 1.5T` `n=314`, `HH Philips 3T` `n=181`, `IOP GE 1.5T` `n=68`):**
   - **Real Lifespan Normative Curves & Sex Dimorphism (`volumetrics`):** Raw blind `ghibli` soft-PVE volumetrics show strong biological signal (`Age ↔ BPF r = -0.760`, `Age ↔ GM_frac r = -0.732`, `Age ↔ Ventricle_frac r = +0.684`, `Sex ICV d = 1.676`, `Age CV R² = 0.763`) alongside substantial 3-scanner batch effects (`RF Site AUC = 0.916`, `Site η² = 0.148`).
   - **Covariate-Preserving Harmonization vs. Normative Z-Score Residualization (Validating Stage 3B-3 on Real Data):**
     - `CovBat (Age + Sex)` collapses scanner effects (`RF Site AUC 0.916 → 0.545`, strict 5-fold OOS **`0.550`**, `Site η² 0.148 → 0.0135`) while strengthening biological signal (`Age ↔ GM_frac r: -0.732 → -0.817`, `Sex ICV d = 1.679`, `OOS Age R² = 0.777` vs. `0.753` without covariates).
     - `W-BLR (Age + Sex)` (mapped back to anatomical scale) achieves the highest biological fidelity (`Age ↔ GM_frac r = -0.846`, `Age ↔ BPF r = -0.796`, `Sex ICV d = 1.780`, **`Age CV R² = 0.819`**) while dropping `RF Site AUC` to `0.571`.
     - By contrast, `W-BLR + CovBat` (normative Z-score residuals) intentionally orthogonalizes age & sex (`Age r = 0.008`, `Sex d = 0.009`, `RF AUC = 0.515`), clearly illustrating the operational distinction between covariate-preserving morphometric harmonization and covariate-residualized anomaly Z-scores.
   - **19 Structural IQMs & `SHASH HBR`:** `Raw` 3-scanner `RF Site AUC = 1.000`, `Skew = 0.833`, `SW% = 94.7%`; **`SHASH HBR (Age + Sex)`** achieves the lowest `RF Site AUC` (`0.930`), lowest skewness (`0.069`, 12× reduction), and lowest `SW%` (`10.5%` vs. `84.2%` ComBat/CovBat). Among the new IQMs, `cat_icr` isolates scanner coil inhomogeneity (`Site η² = 0.928`) while `rpve_gm` tracks cortical sulcal aging (`Age ρ = +0.759`) with low site bias (`rpve_wm Site η² = 0.023`).
   - **Real Unseen-Scanner `MR-ART → IXI` QC Transfer & Healthy-Aging Bias (`S3`, `n = 563`, ages `20–86`):** `Raw MR-ART` collapses (`67.5% LR / 72.5% HGB` overall FPR; `100%` on `IOP GE 1.5T`). Unconditioned `Mode B W-BLR` (`n_cal = 10`/site) slashes FPR (`1.95% LR / 11.55% HGB`) but unmasks **healthy-aging selection bias** (`Age ↔ P(Artifact) ρ = +0.500 LR / +0.389 HGB`; healthy adults `≥ 65 yr` suffer `6.5×` higher `HGB` FPR than `< 40 yr`: `19.4% vs. 3.0%`). **`Age-Conditioned Mode B W-BLR`** eliminates healthy-aging drift across all 3 vendors (`Age ρ: +0.500 → +0.033 LR`, `+0.389 → +0.013 HGB`; `≥ 65 yr` FPR `4.6% → 0.0% LR`, `19.4% → 9.3% HGB`).

2. **Stage 4B — OASIS-2 Longitudinal Neurodegeneration & Within-Session Test-Retest (`09b_stage4_oasis2_longitudinal_atrophy.py` → [`references/stage4_oasis2_longitudinal_atrophy.json`](references/stage4_oasis2_longitudinal_atrophy.json), `n = 373` sessions across `150` elderly adults `60–96 yr`: `72` Nondemented, `64` Demented, `14` Converted + `60` within-session `mpr-2` retest pairs):**
   - **Alignment with Official OASIS-2 Ground Truth (`n = 373`):** Strictly blind `ghibli` `BPF` correlates with official OASIS-2 `nWBV` at **`Spearman ρ = 0.894`** (`r = 0.876`) and tracks `Age` at `r = -0.468` (vs. official `nWBV r = -0.519`), `MMSE` at `r = +0.309`.
   - **Real Within-Subject Longitudinal Atrophy Slopes (`n = 150`, Validating Stage 3B-2):** `ΔBPF/yr` separates `Demented` (`-0.00699/yr`, 2.5× accelerated) from `Nondemented` (`-0.00277/yr`), with `Converted` intermediate (`-0.00382/yr`), achieving **`d = -0.735`, `ROC-AUC = 0.696`** (outperforming official `ΔnWBV/yr` `d = -0.472, AUC = 0.606`).
   - **Real Disease–Quality Confound, Mode B `W-BLR` & Staggered Real-OASIS-2 Upgrade Stress Test (`S2`):** `Demented` sessions exhibit worse blind IQMs (`cjv d = +0.754`, `cnr d = -0.684`, `cat_ncr d = +0.570`); raw `MR-ART` transfer rejects `100%` of scans and drops `2.4×` more AD (`16.4%`) than CN (`6.8%`), cutting `AD vs. CN` slope `AUC` (`0.696 → 0.638`). **`Mode B W-BLR`** slashes FPR (`100% → 1.05% CN / 0.0% AD LR`), recovers `AUC = 0.684` (`d = -0.701`), and **`Age+BPF-Conditioned Mode B W-BLR`** orthogonalizes `P(Artifact)` against brain atrophy (`ρ: -0.280 → +0.010`). On a **40-subject real-`OASIS-2` staggered Visit `≥ 2` scanner-upgrade + `Motion3D` stress test (`n = 103` sessions)**, blind sharpness/FWHM/Gibbs detection achieves **`ROC-AUC = 0.9947` (`90.0%` sensitivity, `0.0%` FPR)** and **`QC-Gated CovBat + Year`** cuts longitudinal `ΔBPF/yr` slope MAE nearly in half (**`0.00101/yr`** vs. `0.00193` raw / `0.00195` ComBat No Year / `0.00192` ungated CovBat+Year).
   - **Within-Session Test-Retest Reliability (`mpr-1` vs. `mpr-2`, `n = 60` pairs):** `vol_bpf` **`ICC(2,1) = 0.988`**, `vol_gm_frac` **`0.981`**, `vol_icv_ml` **`0.974`**, `vol_ventricle_frac` **`0.973`**, and the new blind IQMs show high scan-rescan reliability (`laplacian_var` **`0.989`**, `tenengrad` **`0.982`**, `rpve_gm` **`0.973`**, `cat_ncr` **`0.972`**, `gibbs_ringing_index` **`0.933`**, `cat_icr` **`0.919`**).

3. **Stage 4C — ABIDE-I 17-Site Large-Scale Human QC Ratings, `SHASH HBR` & Cross-Cohort Transfer (`09c_stage4_abide1_multisite_qc_and_tstr.py` → [`references/stage4_abide1_multisite_qc.json`](references/stage4_abide1_multisite_qc.json), `n = 1,101` T1w scans across `17` international sites, `360` Esteban et al. 2017 expert human fails):**
   - **Leave-One-Site-Out (LOSO) Real Human QC Prediction & New-IQM Lift:** `ghibli` surpasses official Esteban et al. (2017) MRIQC across unseen sites (`Official MRIQC` raw `RF = 0.734`, `HGB = 0.735`, `LR = 0.762`, mean per-site `0.726–0.728`): **`ghibli Core-19` reaches `RF pooled ROC-AUC = 0.814`**, and adding the 12 new blind IQMs (**`ghibli Expanded-31`**) lifts **`HGB` `0.762 → 0.788` (`PR-AUC 0.604 → 0.680`)**, **`LR` `0.674 → 0.768`**, **`RF PR-AUC 0.677 → 0.692`**, and achieves the **highest unseen-hospital mean per-site `ROC-AUC = 0.753`** (`RF + Site-Z`, vs. `0.742` Core-19 and `0.728` Official MRIQC). Univariately, new **`rpve_wm`** (`AUC = 0.740`) is the **#3 strongest single human-fail predictor** (after `cjv = 0.776` and `wm2max = 0.758`), alongside `rpve_gm` (`0.662`) and `gibbs_ringing_index` (`0.643`).
   - **17-Site Harmonization Scaling & `SHASH HBR` (`S1`):** `Raw` `RF Site AUC = 0.9995`, `Site η² = 0.714`, `KW% = 100%`; **`SHASH HBR`** achieves the **lowest pooled `RF Site AUC` (`0.815`)** and **lowest skewness (`0.108`, 9.5× drop)**, while **`W-BLR + CovBat`** cuts `Site η²` **`892×`** (`0.714 → 0.0008`), drops `KW%` to `5.3%`, and achieves the lowest strict 5-fold OOS `RF Site AUC` (**`0.877`** vs. `0.940` ComBat / `0.920` CovBat).
   - **Single-Scanner Real `MR-ART` (`S1`) vs. 60-Scan Synthetic `TSTR` → ALL `1,101` Real 17-Site ABIDE-I Scans:** Adapting a single-scanner `MR-ART` `RF` classifier with just `n_cal = 5` clean scans/site via **Mode B `W-BLR`** reaches **`pooled ROC-AUC = 0.798` / `mean per-site = 0.745`** (`+0.103` over raw `0.695`, `+0.170` over unsupervised CovBat `0.629`), **surpassing 16-site supervised Official Esteban et al. 2017 MRIQC (`0.734` pooled / `0.726` per-site) without seeing a single ABIDE-I fail label**. With zero real ABIDE-I scans or labels, 60-scan synthetic `ON-Harmony + ghibli Motion3D` `TSTR` (`Raw RF` **`mean per-site = 0.689`**) matches 436-scan raw real `MR-ART` (`0.686`).

4. **Stage 4D — Real-Data Multimodal Validation of All +32 New Blind IQMs (`S4`, `09d_stage4_new_iqm_real_validation.py` → [`references/stage4_new_iqm_real_validation.json`](references/stage4_new_iqm_real_validation.json)):**
   - **4D DWI (`SPINS`, `n = 30` across 6 scanners / 3 upgrades vs. `QSIPrep 1.0.1 + FSL eddy`):** New **`gradient_table_ratio`** detects flipped `.bvec` axes on **`100.0%` (`12/12`)** of real human brains (`intact = 1.000` vs. `flipped_x ∈ [1.715, 1.951]`; `fixel_chain_length` `20.09 → 11.04 mm`)—and caught a real `LAS → RAS` `.bvec` reorientation bug in `src/ghibli/iqm/extractor.py`! Background-free Veraart MP-PCA **`mppca_b0_snr`** achieves **`3/3` positive real scanner-upgrade parity** (`CMH→CMP 19.8→24.5`, `ZHH→ZHP 17.2→26.9`, `MRC→MRP 26.0→27.4`; `ρ = +0.838` vs. `b0_tsnr`, `mppca_sigma ρ = +0.561` vs. official `dwidenoise_change_mean`) even without multiple `b=0` volumes.
   - **4D BOLD (`SRPBS`, `n = 405` across 12 scanners vs. Official `MRIQC`):** New **`ghibli gcor`** matches official `MRIQC gcor` at **`Pearson r = 0.962` (`Spearman ρ = 0.928`)** (`mean 0.0411` vs. `0.0389`), alongside `sfnr ↔ tsnr ρ = +0.730` and `outlier_vol_frac ↔ aor ρ = +0.720`.
   - **3D Structural (`MR-ART`, `n = 436` vs. Official `MRIQC 24.0.2` & Score 1/2/3):** New **`cat_ncr`** achieves **`Score 1 vs. 3 Motion ROC-AUC = 0.984`** (alongside `rpve_gm 0.879`, `rpve_wm 0.840`, `laplacian_var 0.803`, `gibbs_ringing_index 0.796`, `cat_icr 0.794`), lifting 5-fold subject-grouped CV `RF QWK` (`0.8638 → 0.8686`) and `HGB Macro-F1` (`0.7308 → 0.7369`).

### Quickstart (Stage 4)

```bash
uv run --no-sync python benchmarks/stage4_fetch_external_cohorts.py --cohorts ixi oasis2 abide1 --workers 8
uv run --no-sync python benchmarks/09a_stage4_ixi_lifespan_covariates.py --workers 6 --run-hbr
uv run --no-sync python benchmarks/09b_stage4_oasis2_longitudinal_atrophy.py --workers 6 --n-retest 60
uv run --no-sync python benchmarks/09c_stage4_abide1_multisite_qc_and_tstr.py --workers 8 --run-hbr
uv run --no-sync python benchmarks/09d_stage4_new_iqm_real_validation.py --workers 6
```

---

## Priority 2 — Track 2B Results: Distributional, Longitudinal, Optimal-Transport & GPU `Adv-cVAE` Harmonization (`10a_priority2b_distributional_harmonization.py`)

Tracked in [`references/priority2b_distributional_harmonization.json`](references/priority2b_distributional_harmonization.json), backed by `src/ghibli/harmonization/distributional.py` (`ComBat-GAM`, `CovBat-GAM`, `Longitudinal ComBat`, `Quantile W1 Barycenter`, `Ledoit-Wolf Bures-Wasserstein OT` / `Quantile + BW-OT`, and GPU PyTorch `Site-Adversarial cVAE` with Gradient Reversal Layer — all strictly fit on training folds under 5-fold in-fold OOS CV):

1. **Real `ON-Harmony` 4 Modalities (Traveling Subjects, Strict 5-Fold OOS CV):**
   - **`Quantile + BW-OT` (`0.6 s`)** achieves the **lowest nonlinear `OOS RF Site AUC` across all 4 modalities**, far below `ComBat`/`CovBat`/`W-BLR+CovBat`: `T1w` **`0.659`** (vs. `0.857` CovBat), `T2w` **`0.695`** (vs. `0.906`), `bold` **`0.536`** (near chance, vs. `0.809`), and `dwi` **`0.701`** (vs. `0.934`).
   - **`Longitudinal ComBat`** (subject random intercepts) achieves the **highest cross-scanner traveling-subject 1-NN re-identification** on `T1w` (**`63.6%`** vs. `41.8%` raw), `bold` (`61.3%`), and `dwi` (**`52.1%`** vs. `33.9%` raw), documenting a clear **site-erasure vs. individual-identity Pareto frontier** (`Quantile+BW-OT` `47.3%`, `Adv-cVAE` `43.6%`).
2. **Real `IXI` Lifespan (`n = 563`, 3 Hospital Vendors, Ages `20–86`, Strict OOS CV):**
   - On **volumetrics**, **`BW-OT`** achieves the lowest `OOS RF Site AUC = 0.530` and `CovFrob = 1.649` while preserving full `OOS Age R² = 0.776` (matching `CovBat 0.777` & `ComBat-GAM 0.775`). On **19 structural IQMs**, `Quantile + BW-OT` drops `OOS RF Site AUC` from `1.000 → 0.849` (`Age R² = 0.693`, vs. `CovBat 0.977`).
   - *Methodological caveat exposed on `Adv-cVAE`:* Because a bottlenecked VAE compresses non-covariate residual variance before re-adding explicit biological covariate terms (`age`), apparent `OOS Age R²` is artificially inflated (`0.77 → 0.918` volumetrics, `0.69 → 0.945` IQMs)—highlighting why lossy neural harmonizers must always be audited on *unconditioned* targets (`Part D`) rather than passed-in covariates.
3. **Real `ABIDE-I` 17-Site Scaling (`n = 1,101`, Strict OOS CV):**
   - **`Quantile + BW-OT` (`3.3 s`)** achieves the **lowest 17-site `OOS RF Site AUC = 0.749`** (`CovFrob = 4.55`, beating `ComBat 0.939`, `CovBat 0.923`, `CovBat-GAM 0.916`, `W-BLR+CovBat 0.877`, `Adv-cVAE 0.787`), while `ComBat` / `ComBat-GAM` retain the highest pooled human-fail `ROC-AUC` (`0.789` vs. `0.721` `Quantile+BW-OT`) when fail prevalence varies sharply across sites.
4. **Small-$N$ Multimodal OOS Stress Test (`Sim T1w n=216`, `Sim bold n=72`, `Sim dwi n=72`, Unconditioned `defect_burden`):**
   - Both **`Ledoit-Wolf BW-OT` (`0.5 s`)** and GPU **`Adv-cVAE` (`2.2 s` on RTX 5080)** **completely solve small-$N$ `CovBat` OOS collapse** (`CovBat OOS R² = -3.865` BOLD / `-3.519` DWI; empirical `Quantile-W1` degrades at `n_train = 9`/site to `0.356 / -0.065`): **`BW-OT`** preserves `OOS defect_burden R² = 0.853` (BOLD) / `0.560` (DWI) with `Site η² ≤ 0.0024`, and **`Adv-cVAE`** achieves the top overall Pareto balance across all 3 modalities (`Sim T1w`: `RF AUC 0.604`, `R² 0.785`; `Sim bold`: `RF AUC 0.392`, `R² 0.860`; `Sim dwi`: `RF AUC 0.689`, `R² 0.568`).

```bash
uv run --no-sync python benchmarks/10a_priority2b_distributional_harmonization.py --device cuda --cvae-epochs 160
```

---

## Priority 2 — Track 2A Results: Containerized External Downstream Tools (`10b`–`10e`)

All containerized pipelines run strictly sequentially on `/media/data/qc-studio/data/nipoppy/containers/` with bounded CPU/RAM/GPU budgets:

1. **Track 2A-1 — Uniform Official `MRIQC 24.0.2` Cross-Cohort Audit (`10b_priority2a_uniform_mriqc24.py` → [`references/priority2a_uniform_mriqc24.json`](references/priority2a_uniform_mriqc24.json)):**
   - **100% completion (`68/68` scans across `ABIDE-I` 34 T1w [1 pass + 1 fail per 17 sites], `IXI` 12 T1w, `OASIS-2` 10 T1w, `SPINS` 6 T1w + 6 BOLD):** `ghibli` runs **21.7× faster** on T1w (`5.55s` vs. `120.4s`) and **59.5× faster** on BOLD (`2.13s` vs. `126.6s`).
   - **ABIDE-I MRIQC Version Drift (`0.9.x → 24.0.2`, `n = 34`):** `fber` flipped sign across MRIQC versions (`ρ = -0.644`), `qi_1` collapsed to `0.0` for all `62/62` T1w scans in MRIQC 24.0.2 (`AUC = 0.500`), and `cjv`/`cnr`/`snr` medians shifted ~2× (`cjv 0.375 → 0.631` vs. `ghibli 0.608`). `ghibli` aligns more closely with MRIQC 24.0.2 than MRIQC 0.9.x does on `cjv` (`0.868` vs. `0.798`), `inu_med` (`0.849` vs. `0.779`), `inu_range` (`0.880` vs. `0.822`), and `snr_csf` (`0.701` vs. `0.307`), while beating both on human-fail AUC (`rpve_gm 0.727`, `snr_csf 0.706`, `cjv 0.689`, `cnr 0.661`).
   - **Cross-Cohort Parity:** Pooled T1w (`n = 62`) `wm2max ρ = 0.951`, `inu_med 0.885`, `cjv 0.883`, `cnr 0.814`, `inu_range 0.807`, `snr_total 0.773`; `OASIS-2` median `|ρ| = 0.812`; `SPINS` 6-scanner BOLD median **`|ρ| = 0.886`** (`efc 1.000`, `tsnr 0.943`, `gcor 0.943`, `gsr_y 0.943`, `fd_mean 0.886`).

2. **Track 2A-2 — Official `SynthSeg 2.0` (`freesurfer_7.4.1.sif`) Downstream Volumetric & QC Audit (`10c_priority2a_synthseg_audit.py` → [`references/priority2a_synthseg_audit.json`](references/priority2a_synthseg_audit.json)):**
   - **258/258 scans (`100%` completion across 5 batches: `IXI 60`, `OASIS-2 105`, `MR-ART 45`, `Motion3D twins 12`, `Stage 3A lesions 36`):**
   - **Part A (`IXI`, `n = 60`):** `ghibli` lightweight volumetrics track `SynthSeg 2.0` closely (`eTIV ρ = 0.951`, `BPF 0.903`, `ventricles 0.875`, `cortex/GM 0.755`; aging `BPF vs. Age ρ = -0.780` vs. SynthSeg `-0.808`). Raw SynthSeg 99-ROI volumes still exhibit 3-vendor site leakage (`OOS RF Site AUC = 0.663`), eliminated by `ComBat`/`CovBat`/`BW-OT`/`Quantile+BW-OT` (`AUC = 0.212–0.358`) while improving `Age R²` (`0.724 → 0.763`) and `Sex AUC` (`0.879 → 0.937`).
   - **Part B (`OASIS-2`, `n = 105`, `30` longitudinal CN/AD subjects):** SynthSeg hippocampal atrophy separates AD vs. CN (`d = -0.830`, `AUC = 0.698`), outperforming clinical `nWBV` (`d = -0.621`, `AUC = 0.631`); `ghibli` longitudinal `vol_bpf` slopes correlate `ρ = 0.653` (`p = 9.0e-5`) with SynthSeg `BPF` slopes.
   - **Parts C & D — Devastating Double Dissociation in `SynthSeg --qc`:** `SynthSeg --qc` is nearly **blind to real clinical head motion** on `MR-ART` (`ρ = -0.159, p = 0.30`, `Score 1 vs 2+3 AUC = 0.542`, vs. `ghibli cat_ncr ρ = 0.876, AUC = 0.960 / 1.000`) even though motion induces real cortical/hippocampal pseudo-atrophy (`Real Score 3: -1.40%` cortex / `-1.74%` hipp; `ghibli Motion3D s=0.75: -2.23%` cortex, identical `ΔSynthSeg QC = -0.009`), while simultaneously being **heavily confounded by real brain pathology** (`ρ = -0.817` on chronic stroke `ARC`, `ρ = -0.783` on surgical resections `EPISURG`; pooled `ρ = -0.358, p = 0.032`).

3. **Track 2A-3 — Official `FastSurfer` GPU (`fastsurfer_latest.sif`, CUDA 13.2) Cortical Thickness & FreeSurfer Surface `Euler Number` Audit (`10d_priority2a_fastsurfer_audit.py` → [`references/priority2a_fastsurfer_audit.json`](references/priority2a_fastsurfer_audit.json)):**
   - **30/30 full GPU + `recon-surf` reconstructions (`100%` completion, `617.4s` median; `6` matched `MR-ART` subjects × Real Score 1/2/3 + `ghibli` PE-aligned `Motion3D` twins `s = 0.46, 0.75`):**
   - **Reuter et al. (2015) Cortical Thinning & Topological Defect Parity:** Severe motion (`Real Score 1→3` vs. `ghibli s = 0.75`) produces matched cortical thinning (**`-5.46%` (`-0.141 mm`)** vs. **`-6.66%` (`-0.171 mm`)**), cortex volume loss (`-11.80%` vs. `-13.98%`), surface area shift (`-6.42%` vs. `-6.96%`), lobar profile (temporal thins most `-11.42%` vs. `-13.49%`; occipital thickens `+2.70%` vs. `+8.80%`), and FreeSurfer surface **Euler number Δ = `-103.8`** vs. **`-99.5`** (matching within 4%!). Surface reconstruction suffers **3×–6× stronger motion pseudo-atrophy** than deep volumetric `SynthSeg 2.0` (`-0.77%` to `-1.84%`) on the exact same 6 subjects.
   - **Blind `ghibli` IQMs Match FreeSurfer Surface Euler Number 110× Faster:** Pooled `ghibli_cjv ↔ Euler ρ = -0.809` (`p = 6.4e-8`, vs. `SynthSeg --qc +0.495`); on real `MR-ART` (`n = 18`), 5.5-second `ghibli_cat_ncr` matches/exceeds 10-minute FreeSurfer `Euler` (`Score 1 vs 2+3 AUC = 0.972` vs. `0.958`, `Score 1 vs 3 = 1.000` for both; `SynthSeg --qc = 0.611 / 0.750`).

4. **Track 2A-4 — Official `fMRIPrep 24.1.1 + XCP-D 0.10.0` Resting-State Functional Connectome Audit (`10e_priority2a_fmriprep_xcpd_audit.py` → [`references/priority2a_fmriprep_xcpd_audit.json`](references/priority2a_fmriprep_xcpd_audit.json)):**
   - **20/20 BOLD runs (`100%` completion across `4` `ON-Harmony` 3-vendor traveling subjects × `5` sessions: `NOT1ACH` Philips, `NOT3GEM` GE, `OXF1PRI` Siemens, `ghibli Motion4D s=0.65`, `ghibli GhostDrift s=0.65`):** `11.6s/run` blind `ghibli` 4D IQMs (`~47×` faster than `fMRIPrep + XCP-D`).
   - **`ghibli ↔ fMRIPrep` Confound Alignment & Detection:** `global_signal_cv ρ = +0.973` (`p = 6.7e-13`), `fd_dvars_corr ↔ fMRIPrep FD ρ = +0.770` (`p = 7.2e-5`), image-only `fd_mean ρ = +0.663` (`p = 0.0014`); blind `ghibli_gsr_y` and `ghibli_tsnr` both detect corrupted runs at **`AUC = 0.948`** (beating `fMRIPrep` `fp_fd_mean = 0.708` and `fp_std_dvars = 0.635`).
   - **Schaefer-100 (`4S156Parcels` / `36P`) Connectome Distortion, `QC-FC` & Blind QC-Gated Fingerprinting:** `ghibli Motion4D (s=0.65)` degrades connectome correlation vs. clean Siemens (`r = 0.668`, `MAE = 0.259 z`) almost as strongly as switching vendors (`GE r = 0.601`, `Philips r = 0.560`), while `36P` regression absorbs slow `GhostDrift` (`r = 0.924`). `QC-FC` significantly biased edges drop **3.9×** (`6.18%` contaminated → `1.58%` clean). Blind `ghibli` 4D QC-gating achieves **`100%` corrupted recall (`8/8`) at `0.0%` clean FPR (`0/12`)**, and 3-vendor connectome harmonization raises 1-NN traveling-subject fingerprinting from **`58.3%` (`Raw`, `Δr = +0.114`) → `66.7%` (`ComBat Δr = +0.169`, `BW-OT Δr = +0.179`)**.

---

## Priority 2 — Track 2D Results: Dual-Index Scanner-Invariant Quality (`Q_abs` + `Q_rel`) (`10f_scanner_invariant_quality_index.py`)

Tracked in [`references/priority2_scanner_invariant_quality_index.json`](references/priority2_scanner_invariant_quality_index.json), backed by `src/ghibli/iqm/quality_index.py`, CLI `ghibli qc-index`, and documented in [`docs/site_invariant_iqms.md`](../docs/site_invariant_iqms.md):

- **Part A (Quality-to-Site Pareto Audit, 43 T1w + 23 BOLD + 18 DWI IQMs):** Top-4 "Golden Quadrant" T1w IQMs are all Tier-1 self-normalized (`cjv`, `rpve_wm`, `cnr`, `rpve_gm`), yet still carry `31–47%` clean scanner variance (`Tier 2` averages `67.4%`).
- **Part B (`ABIDE-I` 17-Site Unseen-Site LOSO, `n = 1,101`):** Dropping Tier-2 scanner-locked IQMs + adding the convex clean between-site penalty (`wᵀ Σ_site w`, `λ_site = 5`) boosts unseen-site pooled AUC from **`0.6848` (`All-43 Raw`) → `0.7604` (`Q_abs`, zero target-site scans!)** and **`0.7680` (`Dual-Index Q_abs + Q_rel`)**, beating all oracle harmonized-IQM baselines (`ComBat 0.679`, `CovBat 0.674`, `BW-OT 0.652`, `W-BLR 0.687`) while cutting cross-site FPR SD by 30% (`0.333 → 0.234`).
- **Parts C & D (Zero-Shot External Audit & Whole-Site Failure Stress Test):** On unseen 3-vendor `IXI`, `Tier-1 Q_abs (+Age Inv)` cuts vendor variance **4.7× (`η²: 0.497 → 0.106`)** while achieving zero-shot `MR-ART` `Score 1 vs 3 AUC = 0.950–0.958` and low Stage 3A lesion confounding (`|ρ| = 0.217`). On **whole-site hardware/protocol failure**, every site-harmonized method collapses to coin-flip (**`Q_rel 0.494`, `ComBat 0.503`, `CovBat 0.498`, `BW-OT 0.507`, `W-BLR 0.552`**), whereas **`Q_abs` catches the degraded site at `AUC = 0.820`**—while `(Q_abs, Q_rel_pct)` catches **both** transient artifacts (`0.940`) and whole-site failures (`0.820`).
- **Part E (Non-Circular Full-Circle Injected-Artifact & `FastSurfer` Calibration):** `Q_abs` correlates `ρ = +0.823` with FreeSurfer surface `Euler number`, and paired `ΔQ_abs` tracks **`ΔCortical Thickness (%)` (`ρ = +0.880`)** and **`ΔEuler` (`ρ = +0.856`)** (**`-1.48%` cortical thinning and `-36.9` surface Euler defects per 10-point `Q_abs` drop**). Across 5 multi-vendor injected artifact ramps (`s = 0.0 → 0.9`), destructive artifacts (`RicianNoise`, `Ghosting3D`, `Motion3D`) drive large `Q_abs` drops (`-36.2`, `-30.0`, `-21.4` pts) while subtle Tier-2 shifts (`BiasField`, `GibbsRinging`) are caught cleanly by exact $\chi^2_p$ `Q_rel_pct` (`ρ = -0.821`, `-0.842`) with accurate diagnostic `top3_culprits`.
- **4-Act Gap-Closure & Zero-Disk Replay Audit (`10g_narrative_gap_closure.py` → [`references/priority2_narrative_gap_closure.json`](references/priority2_narrative_gap_closure.json)):**
  1. *Paired Real-vs-Synthesized Modality Fidelity:* Matched `ON-Harmony` (`T2w`/`BOLD`/`DWI`) and `WMH 2017` (`FLAIR`) pairs confirm `10/11` artifact-response direction parity (`T2w Δefc +0.0132 vs +0.0130`, `BOLD Δfd +0.307 vs +0.262`, `DWI Δbad_slices +24.3 vs +23.8`).
  2. *Bit-Exact Zero-Disk Replay:* **`20/20` (`100%`) SHA-256 bit-exact** (`max_abs_diff = 0.0`) across all 5 modalities (`1.75–5.12 s/scan`), compressing `614.9 MB` NIfTI → `46.1 KB` provenance (**`13,661×`**, or **`64,428×`** for a 1,000-scan `90.35 GB → 1.44 MB` cohort).
  3. *`Q_rel_pct` Small-$N$ & Contamination Curve:* `AUC = 0.975–0.990` at `n = 8–12` (`0.993` at `n = 100`), resilient to `10–30%` unsupervised contamination (`IXI 0.931–0.880`, real `ABIDE NYU 0.725–0.677`); parametric $\chi^2_p$ `FPR@10%` converges from `0.51 → 0.116` (`n = 8 → 100`).
  4. *Multimodal `BOLD` & `DWI` Dual-Index:* `SRPBS` BOLD (`n = 405`, 12 scanners) LOSO `Q_abs = 0.880` (`Site η²` cut `5.6×`, whole-site failure `0.892` vs. `ComBat 0.507`); `SPINS` DWI `.bvec` flip (`1.000` Tier-1 / `0.978` `Q_rel_pct`) & `dwi_slice_dropout` (`1.000`).
  5. *`Q_abs` `N_sites` Elbow & Real 17-Site Ranking:* Generalization elbow at `N_sites = 3` (`0.631 → 0.710`, `MR-ART 0.848 → 0.940`), plateau at `10–12` (`0.756`); strictly OOF `Q_abs` ranks real 17-site `ABIDE-I` fail rates (`ρ = -0.314` vs. `ComBat +0.017`, `Q_rel_pct +0.282`).
  6. *Downstream Closure (`FastSurfer` + `SynthSeg 2.0`):* Zero-shot `Q_abs` gating cuts `FastSurfer` thinning bias **2.2× (`3.90% → 1.75%`)**, `Euler` defects **6.2× (`45.6 → 7.4`)**, and `SynthSeg` cortex pseudo-atrophy **3.0× (`0.73% → 0.25%`)**, and improves `OASIS-2` AD-vs-CN hippocampal `d` (`-0.645 → -0.746`).
- **Longitudinal OT & Longitudinal Dual-Index QC Audit (`10h_longitudinal_ot_and_qc.py` → [`references/priority2_longitudinal_ot_and_qc.json`](references/priority2_longitudinal_ot_and_qc.json)):**
  1. *`ON-Harmony` 4-Modality Pareto Frontier:* **`Longitudinal Quantile + BW-OT`** beats `Longitudinal ComBat` on **both** nonlinear site removal and 1-NN traveling-subject identity simultaneously (`T1w RF AUC 0.581 vs 0.711`, `1-NN 67.9% vs 65.5%`; `T2w 0.619 vs 0.863`, `43.4% vs 40.6%`; `bold 0.617 vs 0.785`, `37.7% vs 34.0%`), while **`Longitudinal BW-OT`** achieves the #1 1-NN identity across all 4 modalities (`73.3% T1w`, `53.7% T2w`, `49.1% bold`, `38.8% dwi`).
  2. *`OASIS-2` Follow-Up Motion Gating (`n = 103`):* Longitudinal within-subject **`ΔQ_abs` (`AUC = 0.840`)** and **`Q_rel_delta_pct` (`AUC = 0.877`)** decisively beat cross-sectional `Q_abs` (`0.726`) at catching follow-up motion spikes (`+0.11` to `+0.15` AUC); clean 1.5T scan-rescan median `|ΔQ_abs| = 6.68` pts.
  3. *`SPINS` Real Mid-Study Hardware Upgrades (`Trio → Prisma`):* **`Longitudinal BW-OT`** beats `Longitudinal ComBat` across all 3 modalities (`T1w 95.8% vs 91.7%`, `bold 83.3% vs 80.0%` with lower site spread `0.143 vs 0.240`, `dwi 83.3%` with `0.146 vs 0.208`).
  4. *Zero-Shot Longitudinal `B_abs` Brain-Age Velocity (`IXI n = 60` → unseen `OASIS-2 n = 105`):* Baseline `BAG_abs` separates AD vs. CN at **`d = +0.835`**; healthy controls track **`1.003` brain-years/yr** while AD progresses **41% faster (`1.413` brain-years/yr, `d = +0.382`)**.

```bash
uv run --no-sync python benchmarks/10b_priority2a_uniform_mriqc24.py --nprocs 8 --omp-nthreads 4 --mem-gb 20
uv run --no-sync python benchmarks/10c_priority2a_synthseg_audit.py --threads 6
uv run --no-sync python benchmarks/10d_priority2a_fastsurfer_audit.py --n-subjects 6 --threads 8
uv run --no-sync python benchmarks/10e_priority2a_fmriprep_xcpd_audit.py --limit-subjects 4 --nprocs 8 --omp-nthreads 4 --mem-mb 24000
uv run --no-sync python benchmarks/10f_scanner_invariant_quality_index.py
uv run --no-sync python benchmarks/10g_narrative_gap_closure.py --workers 4
uv run --no-sync python benchmarks/10h_longitudinal_ot_and_qc.py
```

---

## Priority 2 — Track 2C Results: GPU Image-Space Deep Learning Competitors (`11a`–`11c`, RTX 5080)

Strictly sequential GPU benchmarks on NVIDIA RTX 5080 (`torch 2.11.0+cu128`, `monai 1.6.2`) auditing end-to-end 3D deep learning baselines against `ghibli`'s physics forward model, Dual-Index `Q_abs` + `Q_rel_pct`, and feature-space Optimal Transport harmonization:

1. **Track 2C-1 — MONAI 3D CNN Automated MRI QC (`11a_priority2c_3d_cnn_qc_benchmark.py` → [`references/priority2c_3d_cnn_qc.json`](references/priority2c_3d_cnn_qc.json), `8,688s` RTX 5080):**
   - **Exp 1 (`MR-ART n = 436`, 5-fold subject-grouped CV):** Within a single scanner, end-to-end `3D DenseNet121` (`QWK = 0.877`, `Score 1 vs 3 AUC = 0.999`) and `3D ResNet18` (`QWK = 0.859`, `1v3 = 0.997`) match `ghibli` Expanded-31 IQMs (`QWK = 0.869`, `1v3 = 0.988`).
   - **Exp 2 (Zero-Shot Cross-Site & Lesion Transfer of `MR-ART` 3D CNNs):** Catastrophic collapse on unseen 17-site `ABIDE-I` (`ResNet18 pooled AUC = 0.414`, `85.3%` clean FPR, `Site η² = 0.696`; `DenseNet121 AUC = 0.453`, `82.9%` clean FPR, `η² = 0.655`) and severe false-positive pathology rejection on artifact-free `Stage 3A` lesions (`41.7%` / `33.3%` overall FPR; **`88.9%` resection cavities, `77.8%` tumors**).
   - **Exp 3 (`ABIDE-I n = 1,101`, 5-fold strictly site-grouped CV across 17 sites):** Even when trained directly on 17-site `ABIDE-I`, `3D ResNet18` (`0.609` pooled AUC, `IXI η² = 0.684`, zero-shot `MR-ART 1v3 = 0.695`) and `3D DenseNet121` (`0.638` pooled AUC, `IXI η² = 0.744`, `MR-ART 1v3 = 0.717`) are **decisively outperformed by 17-weight convex `Q_abs` (`0.760` pooled, `IXI η² = 0.106`, `MR-ART 1v3 = 0.958`) and `Dual-Index` (`0.768`)**.
   - **Exp 4 (`ghibli` 240-Scan Domain-Randomized `3D CNN TSTR`, `0` real labels):** `3D ResNet18` trained strictly on `ghibli`-synthesized scans reaches zero-shot `MR-ART 1v3 = 0.786` (`IXI` clean FPR `12.7%`)—beating `ABIDE`-trained `3D ResNet18` (`0.695`)—yet remains far behind physics-IQM `TSTR` (`QWK = 0.866`, `AUC = 0.954`).

2. **Track 2C-2 — 3D Residual U-Net Image-Space Harmonization + Official `SynthSeg 2.0` & Lesion Erasure Audit (`11b_priority2c_image_harmonization.py` → [`references/priority2c_image_harmonization.json`](references/priority2c_image_harmonization.json), `100/100` `SynthSeg 2.0` runs):**
   - Trained a 3D Residual U-Net (`45` epochs, `96³` native-resolution patches) on `80` rigidly co-registered `ON-Harmony` traveling-subject scanner pairs targeting canonical `OXF1PRI` (Siemens 3T Prisma), audited on `4` held-out traveling subjects (`24` scans), `18` unseen 3-vendor `IXI` scans, and `8` unseen real clinical lesion scans (`4` `ARC` stroke + `4` `WMH 2017`).
   - **Held-Out `ON-Harmony`:** `3D U-Net` reduces `cnr`/`snr`/`fwhm` `Site η²` (`0.341→0.196`, `0.254→0.152`, `0.612→0.255`) but **degrades `Q_abs` (`75.6 → 46.7`) and SSIM (`0.870 → 0.640`)**, and **fails to improve `SynthSeg 2.0` 99-ROI cross-scanner volume CV (`1.018% Raw → 1.024% UNet3D`, `RF AUC 0.150`)**—whereas **feature-space `ComBat` (`0.659%`) and `BW-OT` / `Longitudinal BW-OT` (`0.489%`, `RF AUC 0.091`) cut cross-scanner volume CV >2×** without touching voxels.
   - **Unseen 3-Vendor `IXI`:** Worsens `cnr η²` (`0.191 → 0.644`) and drops `Q_abs` (`54.3 → 46.1`).
   - **Zero-Shot Clinical Lesion Erasure:** Applying the healthy-trained `3D U-Net` to unseen clinical pathology **erases `96.2%` of chronic `ARC` stroke CNR (`2.805 → 0.094`, `3.8%` retention, `Q_abs 50.9 → 11.1`)** and **`61.7%` of `WMH 2017` CNR (`1.042 → 0.338`, `38.3%` retention)** while `SynthSeg 2.0` global cortex volume drift appears deceptively tiny (`0.19%–0.36%`).

3. **Track 2C-3 — Genuine `MU-Diff` Multi-Contrast Diffusion-GAN vs. `ghibli` Zero-Training 3D Physics Lesion Synthesis (`11c_priority2c_mudiff_lesion_baseline.py` → [`references/priority2c_mudiff_lesion_baseline.json`](references/priority2c_mudiff_lesion_baseline.json)):**
   - Benchmarks genuine `MU-Diff` (Hewage et al., *npj Artificial Intelligence* 2025; dual `NCSNpp` + `NCSNpp_adaptive` + `Discriminator_large` 4-step VP-diffusion-GAN, `41.87M` G / `27.74M` D params via pure-PyTorch `utils.op` shim on Blackwell RTX 5080) against zero-training **`ghibli` 3D Physics** (`invert_t1w_to_t2w` + `BIOLOGICAL_PRE` `render_lesion_on_contrast`) and **`ghibli` Monotone PCHIP** (ablation without lesion override) on strictly subject-split **`ds007045_gbm`** (`24` train / `6` test; `[T1ce, T1, T2] → FLAIR`) and 3-scanner **`WMH 2017`** (`48` train / `12` test; `T1w → FLAIR` + zero-shot `GBM → WMH` cross-pathology transfer).
   - **Complementary Trade-Off Proven Empirically:**
     - *In-Domain Whole-Brain Tone (`MU-Diff` strength):* Trained in-domain on GPU (`26.9 min` GBM / `39.8 min` WMH), `MU-Diff` achieves higher whole-brain `PSNR / SSIM` (`GBM`: `17.84 dB / 0.858` vs. `ghibli 13.75 dB / 0.783`; `WMH`: `17.99 dB / 0.834` vs. `ghibli 11.88 dB / 0.740`), including capturing `Amsterdam/GE3T`'s extreme `3.55×` FLAIR WMH gain (`3.03×`).
     - *Within-Lesion Fidelity, Cross-Pathology Generalization & Zero-Training Physics (`ghibli` strength):* On `ds007045_gbm`, zero-training **`ghibli` Physics (`0s` GPU training, `1.59s` CPU, single `T1w` + mask)** beats 3-contrast GPU `MU-Diff` by **`+4.08 dB` within-tumor PSNR (`17.41` vs. `13.33 dB`, `MAE 0.109` vs. `0.182`)** and cuts tumor-to-NAWM contrast error nearly in half (**`1.58` vs. real `1.44`, `err = 0.143`** vs. `MU-Diff 1.19, err = 0.254`; monotone ablation drops to `10.31 dB / 1.16`). On unseen `WMH 2017`, **zero-shot cross-pathology `MU-Diff (GBM → WMH)` completely erases lesions (`Ratio/WM = 1.000`, `Lesion PSNR = 9.72 dB`, `SSIM = 0.717`)**—beaten on every metric by zero-training `ghibli` (`Ratio/WM = 1.373`, `Lesion PSNR = 12.77 dB`, `SSIM = 0.740`, `0.91s` CPU)—and `ghibli` even outperforms in-domain `T1w`-only `MU-Diff` on `Singapore` (`ratio 1.55 vs real 1.47`, `MU-Diff 1.21`) and `Utrecht` (`ratio 1.50 vs real 1.42`, **`Lesion PSNR = 23.81 dB`** vs. `MU-Diff 18.56 dB / ratio 1.10`) while remaining natively 3D and bit-exact replayable via `recipe.json`.

```bash
uv run --no-sync python benchmarks/11a_priority2c_3d_cnn_qc_benchmark.py --epochs 24 --batch-size 8
uv run --no-sync python benchmarks/11b_priority2c_image_harmonization.py --epochs 45
uv run --no-sync python benchmarks/11c_priority2c_mudiff_lesion_baseline.py --epochs-gbm 10 --epochs-wmh 10 --batch-size 4 --image-size 128
```

---

## Priority 2 — Official-Tool Harmonization Verification (`11d`) & External `DS030` QC Validation (`11e`)

Closes all five peer-review scrutiny gaps using **official upstream R and Python packages** (zero reimplementation of external baselines via [`docker/Dockerfile.r_harmonizers`](docker/Dockerfile.r_harmonizers), [`docker/run_r_harmonizer.R`](docker/run_r_harmonizer.R), and [`docker/run_py_neuroharmonize.py`](docker/run_py_neuroharmonize.py)):

1. **Official-Tool Harmonization & `BW-OT` Scrutiny Audit (`11d_official_harmonization_and_bwot_audit.py` → [`references/priority2_official_harmonization_bwot_audit.json`](references/priority2_official_harmonization_bwot_audit.json)):**
   - **Part 1 (`ABIDE-I` FreeSurfer v6, `n = 1,034`, `17` sites, `84` cortical thickness + subcortical ROIs paired 1-to-1 with `12` `ghibli` IQMs):** `Quantile + BW-OT` (`RF = 0.713 [0.697, 0.731]`, `p = 0.005` vs. R `ComBat`) and `Shrink-Quantile + BW-OT` (`RF = 0.726`, `#1 Sex AUC = 0.779`, `Age R² = 0.562`, `6.3 s` CPU) beat official R `ComBat` (`0.735`), `CovBat` (`0.736`), Python `neuroHarmonize` (`0.755`), R `ComBat-GAM` (`0.758`), R `ComBatLS` (`0.762`, `285.3 s`), and IQM-only `BARTharm` (`0.778`, `2,170 s`). Official `DeepComBat` collapsed `Age R²` (`0.595 → 0.229`, `Site η² = 0.443`), while site-ID-free `BARTharm` reduced unseen-site `η²` (`0.188 → 0.155`).
   - **Part 2 (Balanced `IXI` `SynthSeg 2.0`, `n = 204`, `68/vendor`, `100` ROIs):** `Shrink-Quantile + BW-OT` (`1.8 s`) led `ComBat`/`CovBat`/`ComBatLS` across `RF Site AUC` (`0.545`), `CovFrob` (`15.98`), `Age R²` (`0.716`), and `#1 Sex AUC` (`0.903`), while official `ComBatLS` (`0.0955`) and pure `BW-OT` (`0.0966`) co-led biological scale preservation.
   - **Part 3 (Official Longitudinal Verification):** On crossed `ON-Harmony T1w`, `Longitudinal Shrink-Quantile + BW-OT` (`RF 0.735, 1-NN 58.8%`) strictly dominated official R `longCombat` (`0.793, 52.1%`) and `ComBatFamily::long_combat` (`0.823, 53.9%`); on nested (`subject ⊂ site`) `OASIS-2` AD atrophy (`n = 373`), it achieved `#1 slope ρ = 0.736` and `2.05×` lower slope MAE (`0.00288` vs. `0.00591`).
   - **Part 4 (Component Ablation, Small-$N$ Sweep & Null Type-I Error/Power):** On `Sim BOLD`/`DWI` (`n = 72`), official R `CovBat` collapsed (`R² = -2.31 / -4.32`), unregularized `BW-OT` exploded (`-246.6 / -102.0`), LW-only failed (`-0.04 / -0.30`), and **Double-Shrinkage `BW-OT` reached `+0.867 / +0.844`** (beating official `ComBat +0.701 / +0.467`). Across 30 Monte Carlo replicates under `75/25` site-group confounding, `BW-OT` (`FPR 0.018`) and `Shrink-Quantile + BW-OT` (`0.018`) strictly controlled null Type-I error (`< 0.05` vs. `Raw 0.364`) while delivering **`+9–12%` higher true-effect power (`0.484–0.502` vs. `0.380–0.396`)**.

2. **External Zero-Shot Human-Rated Clinical QC on `OpenNeuro DS030` (`11e_ds030_external_qc_validation.py` → [`references/priority2_ds030_external_qc_validation.json`](references/priority2_ds030_external_qc_validation.json), `n = 265`):**
   - Zero-shot `ABIDE-I → DS030` `ghibli All-43 LR` reaches `AUC = 0.820 [0.748, 0.891]` (Exclude vs. Accept), `0.782` (Exclude vs. All), and `0.695` (Ghosting), beating Official `MRIQC` (`RF 0.756 / 0.752 / 0.672`, `LR 0.693 / 0.695 / 0.610`) at ~`22×` speed.
   - Frozen `Q_abs` (`0.709 [0.609, 0.803]`) and `Dual-Index` (`0.726 [0.636, 0.821]`, `3×` lower `BMC/CCN η² = 0.0041` vs. `MRIQC RF 0.0122`) calibrate monotonically across unseen human ratings (`Exclude 82.9 < Doubtful 89.2 < Accept 90.1`), and paired 1,000-bootstrap `ABIDE-I` LOSO confirms `Q_abs = 0.7604 [0.7283, 0.7909]` vs. `Raw-43 0.7208 [0.6901, 0.7515]` (`p = 0.006`).

```bash
docker build -t ghibli-r-harmonizers:latest -f benchmarks/docker/Dockerfile.r_harmonizers benchmarks/docker
uv run --no-sync python benchmarks/11d_official_harmonization_and_bwot_audit.py
uv run --no-sync python benchmarks/11e_ds030_external_qc_validation.py --workers 4
```
