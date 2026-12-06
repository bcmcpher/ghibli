# `ghibli`: Manuscript Outline, Feature-Extraction Pipeline Guide & Multi-Scale Demo Catalog

> **Purpose:** Blueprint for an academic software-and-benchmark manuscript demonstrating that `ghibli` accurately reproduces real-world MRI artifact physics and multi-site scanner effects across `T1w`, `T2w`, `bold`, and `dwi`—paired with a concrete catalog of external QA/feature pipelines and multi-scale runnable demos.

---

## Part I. Manuscript Outline

### Target Venues & Positioning
- **Primary targets:** *Imaging Neuroscience* (MIT Press, Open Access), *NeuroImage* (Software/Methods), *GigaScience*, or *Medical Image Analysis*.
- **Working Title Candidates:**
  1. *GHIBLI: An Empirically Grounded, Deterministic Multi-Site MRI Artifact Simulator and Quality-Control Benchmark Suite*
  2. *Non-Circular Benchmarking of Automated MRI Quality Control and Multi-Site Harmonization Across Structural, Functional, and Diffusion MRI*
  3. *Bridging Acquisition Physics and Multi-Site Harmonization: Empirical Calibration, Non-Gaussian IQM Shifts, and Prevalence-Robust Automated MRI QC*
- **Core Thesis:** Automated MRI quality control (QC) and multi-site harmonization pipelines are routinely evaluated on circular synthetic assumptions or small single-site datasets. `ghibli` provides a fast (`~2–5 s/scan`), BIDS-native, zero-leakage, bit-exact replayable forward-proxy grounded directly in **2,086+ real scans across twelve independent open human cohorts** (`MR-ART`, `ON-Harmony`, `SRPBS`, `SPINS`, plus 8 clinical lesion cohorts spanning `WMH 2017` [5 scanners incl. `1.5T` & `PET/MR`], `MSLesSeg`, `ds007045`, `ds001226`, `ds002080`, `EPISURG`, `ds004884`, and `ds004199`), revealing actionable failure modes—including **why acquisition IQMs violate Gaussian ComBat/CovBat assumptions far more severely than biological biomarkers** and **how zero-target-label pseudo-clean harmonization and normative `W-BLR`/`SHASH HBR` modeling rescue cross-site automated QC under unequal artifact prevalence and clinical pathology**.

---

### Section-by-Section Manuscript Structure

#### 1. Introduction (~800 words)
- **The Multi-Site QC Bottleneck:** Large-scale consortia (UK Biobank, ABCD, ENIGMA, ADNI) rely on automated IQM-based QC (`MRIQC`, `fMRIPrep`, `QSIPrep`), yet cross-site classifier transfer degrades sharply on unseen scanners (Esteban et al., 2017) because hardware/protocol shifts rival or exceed moderate clinical artifact shifts.
- **The Circularity Trap in Simulation & Harmonization:** Naive image augmentations lack physical causal ordering and clinical severity anchors, while harmonizing synthetic Gaussian shifts validates ComBat/CovBat tautologically.
- **Ecosystem Niche:** Position `ghibli` alongside spin-level Bloch console simulators (`KomaMRI.jl`/`MRIsim.jl`, `SNAKE`) and learned domain-transfer models (`U-Net` acquisition mapping) as a **cohort-scale, interpretable, deterministic image/k-space forward-proxy** capable of sweeping thousands of BIDS scans with zero-disk bit-exact replay.
- **Contributions:** (1) 7-stage causal multimodal physics engine + zero-leakage BIDS & bit-exact `ghibli replay`; (2) empirically aligned blind structural (`v2`), functional (`BOLD v2`), and diffusion IQMs validated against official MRIQC & FSL `eddy_qc`; (3) non-circular calibration of 17 artifacts (`Motion3D` + Wave 1/2) and a 6-scanner catalog (`3D + 4D` hardware baselines + explicit site-vs-session decomposition); (4) systematic cross-site QC transfer & non-Gaussianity findings comparing IQMs against classical biological biomarkers (`FreeSurfer` cortical thickness, `DTI TBSS FA`, `resting-state fMRI FC`).

#### 2. Software Architecture & Physical Forward Model (~1,400 words)
- **Strict 7-Stage Causal Pipeline:** Input RAS+ canonicalization (remapping `PhaseEncodingDirection`, `SliceEncodingDirection`, `.bvec`) → `SITE_PRE` (coil $B_1$ shading, tissue $\gamma$/gain, PSF, 4D EPI PE polarity/susceptibility/Nyquist/DWI eddy baselines) → `SPATIAL_FIELD_4D` (4D AR(1) motion + spin-history, EPI $B_0$ warp + $T_2^*$ dropout, DWI eddy, metal dipole, wrap-around) → `KSPACE` (calibrated 3D k-space motion, ghosting, Gibbs, RF spikes, Nyquist N/2, slice anisotropy) → `BIAS_FIELD` (site-perturbed polynomial $B_1$ coupling) → `NOISE_DRIFT` (3-tier quadrature site + session multi-coil Non-Central $\chi$ + $g$-factor + BOLD drift) → `POST_RECON` (zero-valued FOV cropping & RAS+ defacing damage).
- **Common-Random-Numbers (CRN) Trajectory Coupling & Zero-Leakage BIDS:** How `acq_blinded` / `blinded` naming strips all severity/artifact metadata from filenames and JSON sidecars while isolating ground truth in `manifest.tsv`.
- **Deterministic Zero-Disk Replay (`ghibli replay`):** CPU-anchored `torch.Generator` draws, isolated `torch`/`numpy`/`random` states, complete manifest provenance (`seed`, `site_seed`, `planned_artifacts_json`, `brain_mask_path`), enabling terabyte-free cohort reproducibility (`np.array_equal` verified across `T1w`, `bold`, `dwi`).
- **Continuous Contrast Synthesis & Cohort Expansion (`ghibli synthesize-cohort`):** N4ITK + EVAC+ ICV extraction + monotone Bloch PCHIP spline (`T1w → T2w / FLAIR / bold_s0 / dwi_b0`) + smooth diffeomorphic warping (`--preserve-real` modality completion vs. multi-subject expansion).

#### 3. Empirical Grounding & Multi-Cohort Validation (~1,800 words)
- **3.1 Real Anchor Cohorts (`n = 1,666` scans):** Table 1 summarizing `MR-ART` (`n = 436` T1w + MRIQC 24.0.2 + clinical ratings), `ON-Harmony ds004712` (`n = 611` across `T1w`/`T2w`/`bold`/`dwi`, 8 scanners, 3 vendors, 6× scan-rescan repeats + UKB `all_idps.csv`), `SRPBS` (`n = 511` `T1w`/`bold`, 12 scanners + official MRIQC), and `SPINS ds003011` (`n = 108` `T1w`/`bold`/`dwi`, 3 longitudinal hardware upgrades).
- **3.2 Blind IQM Validation Across All Four Modalities:**
  - `T1w` IQM v2 vs. MRIQC 24.0.2 (`MR-ART n = 436`: 14/22 STRONG, multivariate QWK `0.842 vs. 0.849` at `~100–150×` speedup; `SRPBS n = 106` 12-scanner transfer `ρ = +0.74–0.96`).
  - `BOLD` IQM v2 vs. official MRIQC (`SRPBS n = 405`, 12 scanners: `dvars_std` `-0.155 → +0.947`, `dvars_nstd` `+0.962`, `tsnr` `+0.944`, `snr` `+0.854`, image-only `fd_mean` `+0.867`, plus voxel-unit `fwhm_*_vox` parity).
  - `T2w` & `DWI` external QA cross-validation across two independent multi-vendor cohorts: **`ON-Harmony`** (`all_idps.csv` MRIQC `T2w_*` & FSL `eddy_qc` QUAD, `n = 165`, Stage 2D) and **`SPINS`** (`n = 30` full containerized `pennlinc/qsiprep:1.0.1` + FSL `eddy` `repol`/`cnr_maps` across 6 scanners and 3 mid-study upgrades, Stage 2F — achieving `ρ = +0.954` vs. QSIPrep `t1_neighbor_corr`, `+0.941` vs. `raw_masked_neighbor_corr`, `+0.880` vs. post-`eddy` `CNR1_median`, `29/30` exact bad-slice parity, `3/3` upgrade Cohen's $d$ and `6/6` paired-subject trajectory agreement; resolving the GE air-masking vs. Siemens 64ch SoS background-air SNR inversion via unitary Fourier-aligned within-brain **`b0_tsnr`** [`ρ = -0.461 → +0.889` on SPINS, `+0.731` on ON-Harmony] and **`snr_shell_high_wb`** [`ρ = -0.636 → +0.876`]).
- **3.3 Clinical Artifact Calibration (`Motion3D` + Wave 1 & Wave 2):**
  - Stage 1B `Motion3D` calibration against MR-ART Score 2 (`s* = 0.44`) and Score 3 (`s* = 0.64`) empirical delta IQRs (`7/7` primary IQMs, within-subject `ρ = 0.93–1.00`, smooth classifier progression `E[Score] = 1.29 → 3.00`), plus unrestricted overrides (`amplitude_scale`, explicit pose arrays).
  - Wave 1 & Wave 2 smooth zero-intercept calibrations grounded in traveling-subject and literature bounds (`defacing_damage` `0.5–2%` tip nicking, `nyquist_n2_ghost` `1–5%` passing EPI, `temporal_drift` fBIRN/SNAKE bounds).
- **3.4 Empirical Site-vs-Session Variance Hierarchy & Scanner Upgrades:**
  - `ON-Harmony` 6-repeat decomposition across `T1w`, `T2w`, `bold`, `dwi` (`Site/Retest SD` `3.8×–12.0×` for hardware-tied metrics vs. `0.7×–1.5×` for motion/session metrics).
  - `SPINS` hardware upgrades (`Trio → Prisma`: `+53.7%` BOLD tSNR, `-70.4%` DWI ghosting, `+0.022` neighbor correlation) and `ON-Harmony` 32ch vs. 64ch $B_1$ gradient (`+44%` `inu_range`) anchoring `configs/sites_catalog.yaml`.

#### 4. Cross-Site Automated QC Transfer & Harmonization Findings (~1,600 words)
- **4.1 Non-Circular Multi-Site & Harmonization Parity (`Stage 2`):** Real vs. simulated `Site η²`, `ANOVA F`, `Cov Frobenius`, `Site LR/RF AUC`; showing ComBat/CovBat unmasks true continuous `defect_burden R²` (`T1w`: `0.727 → 0.825`, `bold`: `0.854 → 0.873`, `dwi`: `0.618 → 0.717`).
- **4.2 Catastrophic Raw Cross-Site QC Failure & Prevalence Confounding (`Stage 2B`):** MR-ART classifier deployed raw on 26 unseen real scanners (`73.9%–100%` clean FPR) and 6 simulated sites (`Macro-F1 = 0.213`); naive pooled ComBat fails under 50%-vs-0% prevalence mismatch (`76–100%` FPR).
- **4.3 Non-Gaussianity of IQMs vs. Biological Biomarkers & Nonlinear QC Models (`Stage 2C`):**
  - Direct comparison on identical `ON-Harmony` scans (`n = 165`, 8 scanners): classical biomarkers (`FreeSurfer` thickness, `DTI TBSS FA`, `rs-fMRI FC`) are near-Gaussian with moderate site shifts and have `Site RF AUC` erased to chance (`0.32–0.48`), whereas raw acquisition IQMs exhibit strong skewness and `5×–40×` larger scanner shifts leaving `Site RF AUC = 0.73` after CovBat.
  - Consequence for automated QC models: deep bagged trees (`RandomForest`) are more brittle under anchor-fitted harmonization than shallow regularized boosting (`HistGradientBoosting`) or linear models (`LogisticRegression`/`Ridge`), while **`HistGradientBoosting` + Iterative Pseudo-Clean CovBat/ComBat** achieves top zero-target-label performance (**Balanced `Macro-F1 = 0.806`, `QWK = 0.821`, `Clean FPR = 8.3%`**; **Prevalence-Shift `Macro-F1 = 0.740`, `Clean FPR = 9.5%`**).
- **4.4 Downstream Biomarker Protection (Seeded Resting-State FC, `Stage 2D`):** Showing how blind `ghibli` QC-gating before ComBat/CovBat protects resting-state functional connectivity fidelity and cross-site subject fingerprinting across corrupted multi-site cohorts.
- **4.5 Non-Gaussian Normative Harmonization, 4-Modality `SHASH HBR` Partial Pooling & Unseen-Site Mode B Transfer (`Stage 2E` & `Stage 2G`):** Head-to-head comparison of `ComBat`, `CovBat`, `PCNtoolkit` Sinh-Arcsinh Warped BLR (`Y_harmonized` and $Z$-scores), **`W-BLR + CovBat` Hybrid**, and full MCMC **`SHASH HBR`** (`SHASHbLikelihood` via `nutpie`, [`04g_pcntoolkit_hbr_comparison.py`](../benchmarks/04g_pcntoolkit_hbr_comparison.py)) across all **4 real `ON-Harmony` modalities** (`T1w`, `T2w`, `bold`, `dwi`, `65/65` `SHASHb` converged), 6-site simulated cohorts (both pooled and **strict leakage-free in-fold OOS CV**), and real `WMH 2017` `3 → 5` unseen-scanner transfer. Across real `ON-Harmony`, `SHASH HBR + CovBat` achieves `0.0%` Shapiro non-Gaussianity on `T1w`/`bold` and sets new lows on `T2w` (`Site RF AUC 0.662`), `bold` (`0.517`, chance), and `dwi` (`CovF 4.45`). Under strict in-fold OOS CV with site–quality confounding, hierarchical partial pooling in **`SHASH HBR Z`** preserves `+0.244` higher `defect_burden R²` than `CovBat` (`0.576` vs. `0.332`, `W-BLR Z = 0.486`), and small-$N$ OOS CV (`Sim bold`/`dwi`, `n_train = 9–10/site`) uncovers severe **small-sample CovBat OOS overfitting** (`R² = -0.30 / -2.35`, hidden under pooled evaluation) where `ComBat` and `SHASH HBR Z` stay stable. Conversely, for **tiny-calibration unseen-scanner transfer (`n_cal = 4–5`, incl. `3T → 1.5T`/`PET-MR`)**, **`Mode B W-BLR`** outperforms `HBR.transfer()` (`WMH 3→5 Site η² = 0.095` / `AUC = 0.704` in `4.3s` vs. `0.152` / `0.848` in `109.3s`).

- **4.6 Train-on-Synthetic Test-on-Real (`TSTR`, 3D & 4D), Official `MRIQC 24.0.2` External Audit & Distributional Realism (`Stage 2I`):** With PE-axis-aligned `Motion3D` (`s* = 0.464 / 0.753`), 100% cross-cohort `ON-Harmony → ALL 436 Real MR-ART` `TSTR` paired with quantile-anchored zero-label pseudo-clean CovBat reaches **`RF Macro-F1 = 0.765` / `QWK = 0.866` / `AUC = 0.954`** (`99.0%` of full-real `RF TRTR` `QWK` ceiling; `HGB F1 = 0.751 / QWK = 0.840`), same-scanner clean-only `RF TSTR` achieves `F1 = 0.747 / QWK = 0.855`, and **4D zero-shot `TSTR`** transfers cleanly from synthetic `Sim BOLD` to `405` real 12-scanner `SRPBS` BOLD scans (`fd_mean ≥ 0.20 mm` `AUC = 0.820`; `ComBat` `aqi ρ = +0.608`, `dvars +0.570`, `fd_mean +0.550`) and from `Sim DWI` to `30` real `SPINS` DWI scans (`eddy mean_fd ρ = +0.659`). Official containerized `MRIQC 24.0.2` exhibits exact `ρ = ±1.000` monotonicity across all primary `T1w` and `bold` synthetic ramps, and `MR-ART` vs. `ghibli` Wasserstein-1 distance is **`0.241 σ` (Score 2)** / **`0.422 σ` (Score 3)** with matched A/P air-ghosting orientation.
- **4.7 Longitudinal Diffeomorphic Atrophy, Real `Age`/`Sex` Preservation & Motion Pseudo-Atrophy (`Stage 3B`):** Pre-`SITE_PRE` `BIOLOGICAL_PRE` Monro-Kellie diffeomorphic atrophy (`r = 0.9998`, `min det(J) = 0.229 > 0`, `|ΔICV| ≤ 0.58%`, zero `LR` QC FPR inflation), longitudinal `Trio → Prisma` upgrade slope recovery (`QC-Gated CovBat + Year MAE = 0.00264/yr` vs. `ComBat (No Year)` `0.00611/yr` sign-flip), real `MR-ART` `Age`/`Sex` covariate preservation across 6 confounded scanners (`ComBat (No Covars)` erases `50%` of Sex ICV `d`; `CovBat (Age + Sex)` restores `d = 1.785` & slashes residual site `η²` `16×`), and Reuter et al. (2015) motion pseudo-atrophy replication (`AUC = 0.992 LR / 0.911 HGB` separating true atrophy from motion pseudo-atrophy).
- **4.8 Multi-Pathology Focal Lesions, Non-Monotone Cross-Contrast Physics & Lesion-Aware QC (`Stage 3A`):** Empirical grounding across **8 open-access clinical lesion cohorts** (`275` mask-annotated multi-contrast patients + `530` intact whole-head scans spanning `WMH 2017` [5 scanners, `n = 170` incl. unseen `GE 1.5T` & `Philips PET/MR`], `MSLesSeg`, `ds007045` GBM, `ds001226`/`ds002080` pre/post-op tumors, `EPISURG` cavities, `ds004884` stroke, `ds004199` FCD) quantifies exact non-monotone `T1w` vs. `FLAIR`/`T2w` inversions and real pathology-induced QC bias. Pre-`SITE_PRE` `BIOLOGICAL_PRE` lesion injection (`LesionConfig`, parametric + real-mask transplantation, diffeomorphic tumor mass effect `min det(J) = 0.180`, non-monotone `T1w→FLAIR/T2w` overrides) reproduces real contrast parity across all 6 classes, while **lesion-masked IQMs (`exclude_mask`)** slash artifact-free simulated pathology FPR (`80 cm³` tumor `41.7% → 8.3%`, `105 cm³` stroke `25.0% → 0.0%`), cut 6-site simulated WMH selection bias **`2.4×`** (`-6.47% → -2.73%`), eliminate real `ARC` stroke `inu_range` bias (`+0.235 → +0.044`), lower real `BTC` tumor (`+0.321 → +0.262`) and real 5-scanner `WMH 2017` (`0.326 → 0.256`, `-21%`) `wblr_prob_LR` bias; externally verified via official containerized `MRIQC 24.0.2` across `20` real multi-pathology scans, `18` synthetic scans, and **all `20/20` unseen `GE 1.5T` & `Philips PET/MR` WMH scans** (`0` crashes; `GE 1.5T` official-MRIQC Raw FPR `70% LR / 100% HGB → 10% LR / 30% HGB` under Mode B `W-BLR`).

#### 5. Multi-Scale Reproducible Benchmarks & Demo Workflows (~600 words)
- Concise walkthrough of the 5-scale demo suite (Section III below) illustrating single-scan severity ramps, artifact mixtures, single-to-cohort synthesis, multi-site scanner mapping, and zero-disk `ghibli replay`.

#### 6. Discussion, Limitations & Future Extensions (~900 words)
- **Practical Guidance for Multi-Site Neuroimaging Consortia:** (a) Never deploy unharmonized single-site IQM classifiers to unseen scanners; (b) never pool imbalanced cohorts blindly in ComBat—use anchor-fitted pseudo-clean harmonization or Mode B `W-BLR` transfer; (c) favor `HGB` or `LR`/`Ridge` over deep unregularized `RF` on harmonized IQMs; (d) gate severe artifacts before harmonizing downstream biological biomarkers (`rs-FC`, morphometry, DTI) and always include longitudinal/biological covariates (`year`, `age`, `sex`) when harmonizing across upgrades or confounded sites.
- **Transparent Scope & Limitations:** Single-study origin of MR-ART clinical labels (`3T Siemens Prisma`) and young-skewed age tail (`n = 7` clean subjects `≥ 60`), higher-dimensional nonlinear covariance of real vendor reconstruction filters vs. parametric site profiles, physical `mm` vs. `voxel` BOLD FWHM differences, and the healthy-volunteer scope prior to Stage 3A. *(Note: the earlier Stage 2I `Motion3D` PE-axis alignment item—plus `Motion4D` `slice_axis` spin-history and `EddyCurrentsDWI` `g[ro/pe/sl]` indexing—has been resolved and re-verified across Stage 1B and Stage 2I.)*
- **Future Extensions Beyond Stage 3A/3B (Priority 2):** Learned multi-contrast neural synthesis baselines such as **MU-Diff** (Dayarathna et al., 2025, *npj Artificial Intelligence*, [`discussions/03-simulating-lesions-addendum-mudiff.md`](../discussions/03-simulating-lesions-addendum-mudiff.md)) as optional generative alternatives to `ghibli`'s deterministic physics-prior lesion renderer, plus containerized downstream morphometry/segmentation (`SynthSeg`, `FastSurfer`, pretrained `nnU-Net`) and `fMRIPrep + XCP-D` Schaefer connectomes.

---

### Camera-Ready Figure & Table Plan (Mapped to Existing Generated Assets)

| Manuscript Asset | Source / Current Figure | Core Message |
| :--- | :--- | :--- |
| **Fig 1** | Architecture schematic (`BIOLOGICAL_PRE + 7-stage causal pipeline + CRN + zero-leakage BIDS + replay`) | System overview & ecosystem positioning |
| **Fig 2** | `01a_scatter_alignment.png` + `fig1_onharmony_dwi_t2w_qa_alignment.png` + `fig1_spins_qsiprep_dwi_alignment.png` | Multimodal blind IQM alignment (`T1w`, `T2w`, `bold v2`, `dwi`) vs. official MRIQC, FSL `eddy_qc` & `QSIPrep 1.0.1` (including SPINS upgrade parity & within-brain `b0_tsnr`) |
| **Fig 3** | `fig1_dose_response_vs_mrart.png` + `fig1_tstr_mriqc_and_realism.png` + `fig2_real_vs_ghibli_visual_strip.png` | Stage 1B `Motion3D` calibration, Stage 2I `TSTR` (`97.9%` TRTR ceiling), official `MRIQC 24.0.2` audit (`ρ = ±1.000`) & visual realism |
| **Fig 4** | `fig1_real_vs_sim_site_eta2.png` + `fig2_harmonization_parity.png` + `fig3_t1w_multisite_pca.png` | Non-circular real vs. simulated site $\eta^2$, ComBat/CovBat parity & defect-burden preservation |
| **Fig 5** | `fig1_real_cross_site_fpr_disparity.png` + `fig2_robust_prevalence_harmonization.png` + `fig1_pcntoolkit_mode_b_transfer.png` | Raw cross-site QC failure on 24+ unseen real scanners, `Iter-Pseudo CovBat`, and `PCNtoolkit Mode B` transfer + clinical calibration curve |
| **Fig 6** | `fig1_linear_vs_nonlinear_qc.png` + `fig3_iqms_vs_biomarkers_harmonization.png` + `fig1_pcntoolkit_vs_combat_covbat.png` | IQM non-Gaussianity vs. biological biomarkers, `LR`/`HGB`/`RF` transfer, and `W-BLR + CovBat` Hybrid superiority |
| **Fig 7** | `fig1_stage3b_atrophy_and_covariates.png` + `fig1_full_circle_mirror_twins.png` | Stage 3B longitudinal diffeomorphic atrophy, `Trio → Prisma` upgrade, real `Age`/`Sex` preservation, motion pseudo-atrophy (`AUC 0.991`) & full-circle mirror twins |
| **Fig 8** | `fig1_stage3a_real_lesion_audit.png` + `fig1_stage3a_full_circle.png` | Stage 3A 8-cohort real lesion physics (non-monotone `T1w` vs. `FLAIR`/`T2w`), multi-vendor `WMH 2017` harmonization, lesion-masked QC FPR reduction & clinical WMH selection bias |
| **Table 1–4** | Real datasets (`n=2,086+` across 12 cohorts), IQM alignment summary, Variance decomposition (`4` modalities), Multi-scale demo matrix | Complete reproducible quantitative reference |

---

## Part II. External Feature & QA Extraction Pipelines Worth Running

When extending `ghibli` validation to additional external ground-truth reference features or downstream biological phenotypes, the following containerized NiPreps / neuroimaging pipelines are prioritized by **value-per-compute-hour**:

| Priority | Pipeline & Container | Input Needed | Key Reference Features / QA Extracted | Specific Gap Closed for `ghibli` |
| :---: | :--- | :--- | :--- | :--- |
| **1 (Completed on SPINS)** | **QSIPrep + FSL `eddy` (`repol` + `cnr_maps`)** (`pennlinc/qsiprep:1.0.1`) | **Raw BIDS DWI** *(no pre-existing preprocessed DWI required!)* | Pre-eddy `raw_neighbor_corr`, `raw_num_bad_slices`, `t1_neighbor_corr` + post-eddy `mean_fd`, `CNR0/1_*` (`desc-image_qc.tsv`), `DWIDenoise_change`, `MRDeGibbs_change` | **Completed on `SPINS` (`30/30` scans, Stage 2F):** confirmed `ρ = +0.954` NDC parity, `ρ = +0.880` vs. post-`eddy` `CNR1`, `3/3` upgrade parity, and cross-vendor background-air SNR confound. Optional future extension: downstream DTI FA/MD extraction (`qsirecon`) under simulated artifacts. |
| **2** | **MRIQC (`24.x`)** (`nipreps/mriqc`) | **Raw BIDS `T1w`, `T2w`, `bold`** | Full official `group_{T1w,T2w,bold}.tsv` | Fills in official MRIQC reference TSVs on `SPINS` (currently missing precomputed MRIQC) and `ON-Harmony` full BOLD/T2w subsets, enabling uniform 3-cohort MRIQC parity. |
| **3** | **fMRIPrep + XCP-D** (`nipreps/fmriprep`, `pennlinc/xcp_d`) | **Raw BIDS `T1w` + `bold`** | 6-DOF MCFLIRT `framewise_displacement`, `std_dvars`, `tCompCor`/`aCompCor`, parcellated **Schaefer-100/200 resting-state FC matrices** (Fisher-$z$), ALFF, ReHo | Upgrades seeded resting-state FC benchmarking from native-space 16-ROI parcellations to standard MNI/Schaefer connectomes with full `fMRIPrep` nuisance regression—directly testing QC-gated harmonization on clinical rs-FC biomarkers. |
| **4** | **FreeSurfer (`7.4` / `FastSurfer`)** (`deepmi/fastsurfer`) | **Raw BIDS `T1w`** | Cortical thickness (`aparc`), subcortical volumes (`aseg`), Euler number (surface topology QC) | Directly benchmarks how `motion_3d`, `bias_field`, and Stage 3 **longitudinal atrophy + scanner upgrades** bias FreeSurfer cortical thickness and Euler numbers (`FastSurfer` runs in ~5 min/scan on GPU vs. ~6 h for classic `recon-all`). |
| **5** | **ANTs / SynthSeg** (`freesurfer/synthseg`) | **Raw BIDS `T1w` / `T2w` / `FLAIR`** | Fast (~15 s) contrast-agnostic subcortical/cortical volumes + automated QC score | Ideal fast morphometric downstream evaluator for **Stage 3A (Pathology)** and **Stage 3B (Longitudinal Atrophy)** across multi-contrast and low-resolution clinical scans. |

> **Completed DWI external QA validation:** Both `ON-Harmony` (`n = 165`, official FSL `eddy_qc` in `all_idps.csv`, Stage 2D) and **`SPINS` (`n = 30`, full containerized `pennlinc/qsiprep:1.0.1` + FSL `eddy`, Stage 2F)** are now complete and verified ([`docs/qsiprep_eddy_qc_plan.md`](qsiprep_eddy_qc_plan.md), [`benchmarks/references/stage2f_spins_qsiprep_dwi_alignment.json`](../benchmarks/references/stage2f_spins_qsiprep_dwi_alignment.json)).

---

## Part III. Proposed Multi-Scale Example Demos

Each demo below can live as a concise, self-contained runnable recipe under `tutorials/demos/` (YAML config + short driver script) using **only clean read-only inputs** (or `--use-phantom` offline), storing simulated outputs strictly under `demo_output/` (or zero-disk via `ghibli replay`):

### Demo 1 — Single Scan → Controlled Artifact Severity Ramp (`1 → K`)
- **Goal:** Show smooth, monotonic, CRN-coupled progression from clean ($s = 0$) through subtle clinical onset ($s = 0.15\text{–}0.30$) to severe failure ($s = 0.75\text{–}1.0$) on a single subject.
- **Scales & Artifacts:** 1 clean `T1w`, `bold`, or `dwi` scan × 8 severities `[0.0, 0.15, 0.30, 0.45, 0.60, 0.75, 0.90, 1.0]` for any single artifact (e.g., `motion_3d`, `defacing_damage` showing `0.5% → 20%` orbitofrontal overshoot, `nyquist_n2_ghost`, or `dwi_slice_dropout`), plus an override example (`params: {amplitude_scale: 2.5}` for extreme pediatric motion).
- **Outputs:** Zero-leakage `acq_blinded` BIDS + side-by-side slice/BG-boost strip + `ghibli analyze-sensitivity` dose-response curves, Spearman $\rho$, and Minimum Detectable Severity (LoD).
- **CLI Sketch:**
  ```bash
  uv run --no-sync ghibli generate --bids-dir ./one_subject_bids --config configs/dose_response_structural.yaml --out-dir ./demo_out/demo1_ramp --manifest-out ./demo_out/demo1_manifest.tsv
  uv run --no-sync ghibli extract-iqms --bids-dir ./demo_out/demo1_ramp --out ./demo_out/demo1_iqms.tsv
  uv run --no-sync ghibli analyze-sensitivity --manifest ./demo_out/demo1_manifest.tsv --iqms ./demo_out/demo1_iqms.tsv --out-dir ./demo_out/demo1_sensitivity --modality T1w
  ```

### Demo 2 — Single Scan → Controlled Artifact Mixtures (`1 → Compound Mixtures`)
- **Goal:** Demonstrate realistic multi-defect co-occurrence (how clinical scans rarely have a single isolated artifact) and test IQM specificity/interference when a primary artifact ramps on top of fixed background nuisance.
- **Mixtures Included:**
  - *Structural clinical bundle (`T1w`):* Swept `motion_3d` (`s ∈ [0..0.85]`) + fixed `bias_field` (`s = 0.35`) + fixed `rician_noise` (`s = 0.25`) + subtle `defacing_damage` (`s = 0.15`).
  - *Functional EPI bundle (`bold`):* Swept `motion_4d` (`s ∈ [0..0.85]`) + fixed `nyquist_n2_ghost` (`s = 0.25`) + `temporal_drift` (`s = 0.35`).
  - *Diffusion bundle (`dwi`):* Swept `dwi_slice_dropout` (`s ∈ [0..0.85]`) + fixed `eddy_currents_dwi` (`s = 0.35`) + `motion_4d` (`s = 0.30`, comparing `rotate_dwi_bvecs: false` vs. `true`).
- **Outputs:** `CompoundTrajectorySpec` grid + specificity heatmap showing which IQMs isolate the swept defect vs. respond to the background mixture.

### Demo 3 — Individual Seed(s) → Full Synthetic Multimodal Cohort (`1–3 Seeds → N Subjects × 5 Modalities`)
- **Goal:** Turn 1–3 clean real structural `T1w` scans into a realistic, anatomically diverse multi-subject multimodal BIDS sample (`T1w`, `T2w`, `FLAIR`, `bold`, `dwi`)—or complete missing modalities on an existing real cohort without warping real images.
- **Two Modes:**
  - *Cohort expansion:* `3` real clean `T1w` seeds → `N = 20` diffeomorphically distinct multimodal subjects via `ghibli synthesize-cohort --n-subjects 20 --warp-strength 0.5`.
  - *Modality completion (`--preserve-real`):* Keep real subjects' native `T1w`/`bold` untouched (`zero warp`) and synthesize missing `T2w`, `FLAIR`, and `dwi` via continuous Bloch PCHIP conversion.
- **Outputs:** Clean synthetic BIDS cohort + visual cross-subject anatomical diversity & contrast-fidelity contact sheet + ready input for Demos 4 & 5.

### Demo 4 — Single Subject / Full Sample → Multi-Site Scanner Mapping & Hardware Upgrades (`1 or N → 6 Scanners + Zero-Disk Replay`)
- **Goal:** Map either **one subject ("digital traveling human phantom")** OR a **full multi-subject sample** across all 6 empirically grounded scanners in `configs/sites_catalog.yaml` (`Siemens_3T_32ch`, `Siemens_3T_64ch_HighAccel`, `Siemens_3T_Trio_32ch`, `Philips_3T_16ch`, `GE_3T_32ch`, `GE_15T_8ch`)—including explicit longitudinal `Trio → Prisma` upgrade pairs.
- **Highlights:**
  - Explicit site-vs-session provenance inspection (`site_inu_span` vs. `session_inu_span`, `site_noise_sigma_abs` vs. `session_noise_sigma_abs`).
  - **Zero-disk cohort workflow (`output.save_nifti: false`):** Simulate 500+ multi-site scans storing *only* `manifest.tsv` (~1 MB) + `simulation_config_resolved.yaml`, then recreate any scan bit-for-bit on demand via `ghibli replay --manifest ... --scan-id ... --out ...`!
- **Outputs:** Cross-scanner visual + histogram grid, `ComBat` vs. `CovBat` PCA & audit via `ghibli verify-harmonization`, and bit-exact replay verification log.

### Demo 5 — End-to-End "Living Multi-Site Cohort" Benchmark (`Synthesis → 6 Scanners → Prevalence-Skewed Mixtures → Robust QC & rs-FC`)
- **Goal:** Flagship end-to-end showcase tying every component together: take a multi-subject multimodal sample (real or Demo 3 synthesized) → map across 6 scanners with **unequal site artifact prevalence** (e.g., 10% motion on `Siemens_3T_32ch`, 60% motion on `GE_15T_8ch`) → extract blind IQMs → run **Iterative Pseudo-Clean CovBat + HistGradientBoosting QC** → evaluate downstream seeded rs-FC preservation (`QC-gated` vs. `un-gated`).
- **Target Audience:** Methods researchers benchmarking new QC classifiers, harmonization algorithms, or neuroimaging foundation models.

---

### Demo Comparison Matrix

| Demo | Input Scale | Output Scale | Compute Time (6 CPU) | Disk Footprint (`save_nifti: true` / `false` + `replay`) | Key Capability Demonstrated |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **Demo 1: Severity Ramp** | 1 subject | 8 scans / artifact | ~25 s | ~80 MB / ~20 KB | Monotonic CRN trajectories, LoD/MDS, `acq_blinded` |
| **Demo 2: Artifact Mixtures** | 1 subject | 16–24 scans | ~60 s | ~200 MB / ~40 KB | `CompoundTrajectorySpec`, specificity, physical overrides |
| **Demo 3: Seed → Cohort** | 1–3 `T1w` seeds | 12–20 subj × 5 mods | ~3–6 min | ~1.5 GB *(clean cohort)* | Diffeomorphic expansion, Bloch PCHIP conversion, `--preserve-real` |
| **Demo 4: Multi-Site & Upgrades** | 1 or 12 subj | 6–216 scans × 6 sites | ~15 s – 6 min | ~2 GB / **~200 KB (`replay`)** | 6-scanner catalog, 4D baselines, site-vs-session split, `ghibli replay` |
| **Demo 5: Living Benchmark** | 12 subj × 3 mods | 216–360 scans | ~8–12 min | ~4 GB / **~500 KB (`replay`)** | Prevalence-skewed multi-site QC + robust CovBat + downstream rs-FC |

---

## Part IV. Full-Circle Real-vs-Simulated Supplemental Mirror Twins

While **Part III (Demos 1–5)** serves as the user-facing **documentation tutorial catalog**, the manuscript supplement pairs every real-dataset comparison with a **`ghibli`-generated mirror twin** demonstrating that the simulator reproduces each real empirical phenomenon under known ground truth:

| Mirror Twin | Real Empirical Benchmark Mirrored | `ghibli` Mirror Script & Tracked Reference | Core Full-Circle Finding Replicated |
| :--- | :--- | :--- | :--- |
| **Twin 1: Clinical Motion & Multi-Artifact Mixtures** | `MR-ART` (`n = 436` T1w Score 1/2/3) + multi-defect clinical co-occurrence | [`02_motion_calibration.py`](../benchmarks/02_motion_calibration.py) & [`05_full_circle_mirror_twins.py`](../benchmarks/05_full_circle_mirror_twins.py) (`Part C`) | Reproduces `MR-ART` Score 2/3 IQM delta IQRs (`AUC 0.994`) plus single-vs-mixture compound interactions across `T1w`, `bold`, and `dwi` without scanning for deliberate artifacts. |
| **Twin 2: 4-Modality Multi-Site & Harmonization** | `ON-Harmony` (`n = 611`, 8 scanners across `T1w`, `T2w`, `bold`, `dwi`) | [`03_harmonization_benchmark.py`](../benchmarks/03_harmonization_benchmark.py), [`04d`](../benchmarks/04d_pcntoolkit_harmonization_benchmark.py), & [`05` (`Part B`: 6-site `T2w`)](../benchmarks/05_full_circle_mirror_twins.py) | Replicates site-vs-session $\eta^2$, IQM non-Gaussianity, and `Hybrid (W-BLR Z + CovBat)` superiority across all 4 modalities (`Sim T2w`: `Skew 0.470 → 0.276`, `RF AUC 0.994 → 0.291`, `CovFrob 9.45 → 7.12`). |
| **Twin 3: IQMs vs. Derived Biological Biomarkers** | `ON-Harmony` (`n = 165`) IQMs vs. `FreeSurfer` / `DTI TBSS FA` / `rs-FC` | [`04c` (`Part C`: seeded `rs-FC`)](../benchmarks/04c_dwi_t2w_qa_and_rsfc_benchmark.py) & [`05` (`Part A`: DIPY `DTI FA`)](../benchmarks/05_full_circle_mirror_twins.py) | Mirrors `13×` larger raw site shift in `Sim DWI IQMs` (`F = 121.3`, `RF AUC 0.980`) vs. `Sim DTI FA` (`F = 9.1`, `RF AUC 0.702`), and `75% vs. 6%` non-Gaussianity in `Sim BOLD IQMs` vs. seeded `rs-FC` (`RF AUC 0.896 vs. 0.440`). |
| **Twin 4: Unseen-Scanner Zero-Shot & Mode B Transfer** | `MR-ART Prisma → 24 Unseen Real Scanners` (`ON-Harmony`, `SRPBS`, `SPINS`) | [`04`](../benchmarks/04_cross_site_qc_transfer.py), [`04b`](../benchmarks/04b_nonlinear_and_robust_qc_transfer.py), & [`04f`](../benchmarks/04f_pcntoolkit_mode_b_transfer.py) | Replicates raw FPR explosion, naive pooled ComBat/W-BLR breakdown under Prevalence Shift, `Iter-Pseudo W-BLR + CovBat` Hybrid rescue (`HGB Macro-F1 = 0.803`), and zero-label anomaly detection (`AUC 0.88–0.90`). |
| **Twin 5: `SPINS` DWI Upgrades & Vendor Air-Floor Physics** | `SPINS` (`n = 30`, 6 scanners, 3 upgrades vs. `QSIPrep 1.0.1` + FSL `eddy`) | [`05_full_circle_mirror_twins.py`](../benchmarks/05_full_circle_mirror_twins.py) (`Part A`, `n = 48` DWI) | Uses `background_air_masking` + 64ch non-central $\chi$ noise floors to reproduce `3/3` positive within-brain `b0_tsnr` / `snr_shell_high_wb` / `NDC` upgrade parity while background-air `snr_shell_high` collapses on GE→SoS (`d = +0.35`, with noisier `Sim_CMH` `5.11` exceeding cleaner `Sim_ZHP` `4.05` & `Sim_MRP` `4.59`). |
| **External Real-Cohort Validation (`n = 2,055` scans)** | `IXI` (`n = 581`, 3 scanners, ages `20–86`), `OASIS-2` (`373` longitudinal sessions, `150` subj + `60` retest), `ABIDE-I` (`1,101` scans, `17` sites, Esteban 2017 human ratings) | [`09a`](../benchmarks/09a_stage4_ixi_lifespan_covariates.py), [`09b`](../benchmarks/09b_stage4_oasis2_longitudinal_atrophy.py), [`09c`](../benchmarks/09c_stage4_abide1_multisite_qc_and_tstr.py) | Confirms Stage 3B-3 covariate preservation on real `IXI` (`CovBat Age+Sex` `OOS RF AUC = 0.550`, `Age↔GM r = -0.817`; `SHASH HBR` `Skew 0.069, SW% 10.5%`), Stage 3B-2 longitudinal AD atrophy & naive-QC selection bias on `OASIS-2` (`BPF↔nWBV ρ = 0.894`, `ΔBPF AD vs CN d = -0.735, AUC = 0.696`, test-retest `ICC 0.92–0.99`), and `ABIDE-I` 17-site LOSO human QC (`ghibli Expanded-31` beats Official MRIQC: pooled `RF AUC = 0.809 / PR-AUC 0.692`, mean per-site `0.753` vs. `0.728`; 60-scan zero-shot `TSTR` reaches `0.689` mean per-site AUC). |
