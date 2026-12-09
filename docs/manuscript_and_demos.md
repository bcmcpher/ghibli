# `ghibli`: Refactored Manuscript Narrative (4-Act Arc), External Pipeline Guide & Multi-Scale Demo Catalog

This document organizes the `ghibli` validation corpus (**>4,500 real multi-site scans** across 11 public neuroimaging cohorts + containerized `MRIQC 24.0.2`, `SynthSeg 2.0`, `FastSurfer`, `QSIPrep 1.0.1`, and `fMRIPrep 24.1.1 + XCP-D 0.10.0`) into a cohesive, problem-driven manuscript narrative, a camera-ready figure/table plan, and a catalog of multi-scale reproducible demos.

The companion slide deck source following the exact same 4-act discovery narrative lives in [`slides/ghibli_overview.md`](../slides/ghibli_overview.md) (built locally to gitignored `.pptx` via [`slides/build_slides.sh`](../slides/build_slides.sh)).

---

## Part I. Manuscript Narrative & Structure

### Target Venues & Positioning
- **Primary methods journal:** *Imaging Neuroscience* or *NeuroImage* (Software / Validation / Multi-Site Methodology article, ~6,500–7,500 words, 6–8 main figures + 4–6 tables).
- **Companion software paper:** *Journal of Open Source Software (JOSS)* or *Aperture Neuro* focusing on CLI/BIDS ergonomics (`ghibli generate`, `ghibli replay`, `ghibli extract-iqms`, `ghibli qc-index`, `ghibli verify-harmonization`).
- **Core Thesis:** Validating MRI quality control (QC) and multi-site harmonization pipelines requires known, continuously graded ground-truth artifacts *and* known, recoverable biological signals across heterogeneous scanners. `ghibli` provides a unified, zero-disk-replayable physical forward model (`BIOLOGICAL_PRE → SITE_PRE → Artifacts`), a fast NiPreps-aligned blind IQM suite, and a **Dual-Index Scanner-Invariant Quality Framework (`Q_abs` + `Q_rel_pct`)** that resolves both single-scanner artifact detection and whole-site hardware degradation.

### Structural Mapping: Unified Methods + 4-Act Results Spine
Reviewers in *Imaging Neuroscience* / *NeuroImage* expect a compact, unified **Methods** section upfront showing the complete causal pipeline, followed by **Results** organized along the natural **4-Act Problem → Solution → Next Bottleneck → Payoff** discovery arc:

---

#### Section 1. Introduction (~800 words)
- **Origin & Core Gap:** Developing and stress-testing automated MRI QA systems (such as `qc-studio`) exposes a fundamental data bottleneck: real neuroimaging cohorts rarely provide continuously graded ground-truth artifacts across modalities (`T1w`, `T2w`, `FLAIR`, `BOLD`, `DWI`), and when real artifacts do exist (e.g., `MR-ART`), they come from a single scanner.
- **The Multi-Site & Harmonization Dilemma:** Moving from a single scanner into multi-site consortia (`PPMI`, `ADNI`, `ENIGMA`, `ABIDE`, `IXI`) reveals that scanner/vendor effects (`Site η² = 0.45–0.80`) dwarf transient artifact signals and break raw QC transfer (`56%–100%` clean FPR). Applying statistical harmonization (`ComBat`, `CovBat`, `OT`, `W-BLR`, `HBR`, `Adv-cVAE`) removes site labels—but creates two hidden hazards: (1) nonlinear/lossy harmonizers can erase true biological signal without known ground truth to detect it, and (2) harmonizing IQMs across sites mathematically erases systemic whole-site hardware failures.
- **Contributions:** (1) A causally ordered, deterministically replayable 5-modality physics simulator (`ghibli`) incorporating biological ground truth (`BIOLOGICAL_PRE` atrophy & focal lesions) and empirically calibrated multi-site profiles; (2) a comprehensive blind IQM suite (`43` T1w, `23` BOLD, `26` DWI) validated against containerized `MRIQC 24.0.2`, `QSIPrep 1.0.1`, `SynthSeg 2.0`, `FastSurfer`, and `fMRIPrep + XCP-D`; (3) a strict out-of-sample (OOS) benchmark of 10 harmonization methods under known biological & artifact signal; and (4) the **Dual-Index Scanner-Invariant Quality Framework (`Q_abs` + `Q_rel_pct`, CLI `ghibli qc-index`)**.

---

#### Section 2. Unified Software Architecture & Causal Forward Model (~1,400 words)
Present the complete architecture cleanly in one schematic before walking through the 4 empirical acts:
1. **Strict Causal Execution Order & Bit-Exact Zero-Disk Replay (`ghibli replay`):**
   - `BIOLOGICAL_PRE` (Monro-Kellie ICV-conserving diffeomorphic atrophy; parametric & real-mask focal lesions `WMH`/`tumor`/`stroke`/`resection` with mass effect & non-monotone `T1w → FLAIR/T2w` contrast; strictly excluded from `defect_burden`)
   - `→ SITE_PRE` (6 empirically calibrated multi-vendor scanner profiles + hardware upgrade trajectories + optional 4D EPI/DWI hardware baselines)
   - `→ SPATIAL / 4D DYNAMIC` (`motion_4d`, `eddy_currents_dwi`, `dwi_slice_dropout`, `epi_susceptibility`, `susceptibility_metal`, `anisotropy`)
   - `→ K-SPACE` (PE-axis-aligned `motion_3d` calibrated to MR-ART with cubic B-spline interpolation & unrestricted physical overrides, `ghosting_3d`, `nyquist_n2_ghost`, `wrap_around`, `gibbs_ringing`, `rf_spike`)
   - `→ BIAS FIELD` (`bias_field` with explicit site-vs-session decomposition)
   - `→ NOISE & DRIFT` (`rician_noise` / multi-coil NC-$\chi$ with 3-tier quadrature accounting, `temporal_drift`)
   - `→ POST-RECON` (`fov_cropping`, `defacing_damage`).
   - Deterministic hierarchical SHA-256 RNG (`derive_seed`) + Common Random Numbers (CRN) coupling for dose-response ramps + lightweight `recipe.json` provenance enabling bit-exact zero-disk cohort replay.
2. **Native Multimodal Ingestion + Optional Synthesis from as Little as `T1w`:** `ghibli` natively loads and injects modality-specific artifacts into real `T1w`, `T2w`, `FLAIR`, `4D BOLD`, and `4D DWI` acquisitions whenever present (`--preserve-real`), and provides deterministic tissue-physics contrast conversion (`T1w → T2w / FLAIR / BOLD / DWI`) to synthesize any missing modalities from as little as a single clean `T1w` scan so multi-site QA stress-testing is never blocked by incomplete cohorts.
3. **Comprehensive Blind IQM & Volumetric Suite (`ghibli extract-iqms`, `ghibli extract-volumetrics`):**
   - `43` structural IQMs (EVAC+ ICV mask, N4ITK, spatial-MRF 3-class GMM, AFNI `3dFWHMx`, CAT12 `cat_ncr`/`cat_icr`/`cat_res`, MRIQC `rpve_*`/`gsr_*`, MRQy `laplacian_var`/`tenengrad`, `gibbs_ringing_index`, `intensity_clip_fraction`, optional `exclude_mask` lesion masking),
   - `23` BOLD IQMs (`3dClipLevel` EPI automask, Nichols 2017 / Nipype robust DVARS, image-only Power FD, AFNI `gcor`, fBIRN `sfnr`, XCP-D `fd_dvars_corr`),
   - `26` DWI IQMs (`b0_tsnr`, Veraart MP-PCA `mppca_b0_snr`, QSIPrep `cs_dmri` `dwi_contrast_ratio`/`fixel_coherence`/`fixel_chain_length`/`gradient_table_ratio` with RAS `.bvec` reorientation),
   - Lightweight blind soft-PVE volumetrics (`ICV`, `GM`, `WM`, `CSF`, `BPF`, ventricles, MTL).
4. **Harmonization & Dual-Index Quality (`src/ghibli/harmonization/`, `src/ghibli/iqm/quality_index.py`, `ghibli qc-index`):**
   - Strict leakage-free in-fold OOS implementations (`ComBat`, `CovBat`, `ComBat-GAM`, `CovBat-GAM`, `Longitudinal ComBat`, `Quantile W1`, `Ledoit-Wolf BW-OT`, `Quantile + BW-OT`, `PCNtoolkit W-BLR` & MCMC `SHASH HBR`, GPU `Adv-cVAE`).
   - Dual-Index Quality (`Q_abs ∈ [0, 100]` single-scan convex site-invariant usability; `Q_rel_pct ∈ [0, 100]` exact $\chi^2_p$ survival percentile + `z_rel` + `top3_culprits` for local sites with `n ≥ 8–15` scans).

---

#### Section 3. Results — The 4-Act Empirical Discovery Narrative (~2,800 words)

##### Act 1 (Section 3.1): Dosed Artifacts, Blind IQMs & External Pipeline Fidelity
*Origin: Stress-testing QC tools with known graded artifacts across modalities and proving realism against external third-party tools.*
- **Blind IQM Alignment vs. Official `MRIQC 24.0.2` (`MR-ART` `n = 436` + Uniform Cross-Cohort Audit `n = 68`):**
  - On `MR-ART` (`436` scans, `5.3s/scan`), `ghibli` matches `MRIQC 24.0.2` (`cjv ρ = 0.983`, `snrd 0.959`, `cnr 0.941`, `inu_range 0.913`) and achieves full multivariate CV parity (`QWK = 0.869` Expanded-31 vs. `0.849` MRIQC; new `cat_ncr` Score 1 vs. 3 `AUC = 0.984`).
  - Across **4 external cohorts (`68/68` uniform `MRIQC 24.0.2` runs: `ABIDE-I`, `IXI`, `OASIS-2`, `SPINS` T1w+BOLD)**, `ghibli` runs **21.7× faster** on T1w (`5.55s` vs. `120.4s`) and **59.5× faster** on BOLD (`2.13s` vs. `126.6s`) with `SPINS` 6-scanner BOLD median `|ρ| = 0.886` (`SRPBS` `n = 405`: `dvars_std 0.947`, `tsnr 0.944`, `gcor 0.962`).
  - **Empirical MRIQC Version Drift (`0.9.x → 24.0.2` on `ABIDE-I` `n = 34`):** Running uniform `MRIQC 24.0.2` proves `fber` flipped sign (`ρ = -0.644`), `qi_1` collapsed to `0.0` across all 62 T1w scans (`AUC = 0.500`), and `cjv`/`cnr`/`snr` medians shifted ~2×—explaining historical cross-study inconsistencies and demonstrating why version-controlled blind extraction is essential.
- **DWI & `QSIPrep 1.0.1 + FSL eddy` Grounding (`SPINS` `n = 30`, `ON-Harmony` `n = 165`):** Background-free `b0_tsnr` (`ρ = +0.889` vs. `eddy_qc`) and `mppca_b0_snr` achieve `3/3` real hardware-upgrade parity; `gradient_table_ratio` catches `100%` (`12/12`) real flipped `.bvec` axes (`1.000` intact vs. `1.72–1.95` flipped) and caught a real `LAS → RAS` `.bvec` orientation bug.
- **Physical Calibration & Downstream Morphometric Realism (`MR-ART` vs. `ghibli Motion3D` on `FastSurfer` & `SynthSeg 2.0`):**
  - `Motion3D` PE-aligned interior severities (`s* = 0.46` Score 2, `s* = 0.75` Score 3; within-subject monotonicity `ρ = 0.91–1.00`) reproduce Reuter et al. (2015) cortical thinning and surface topology degradation on **`FastSurfer` GPU + `recon-surf` (`30/30` scans)**: severe real motion (`Score 1→3`: **`-5.46%` thickness, `-11.80%` cortex vol, `ΔEuler = -103.8`**) matches `ghibli s = 0.75` (**`-6.66%` thickness, `-13.98%` cortex vol, `ΔEuler = -99.5`**, including lobar specificity: temporal `-11.4%` vs `-13.5%`, occipital `+2.7%` vs `+8.8%`)!
  - Blind 5.5s `ghibli` IQMs track 10-minute FreeSurfer `Euler number` (`cjv ρ = -0.809`, `cat_ncr` real motion `AUC = 0.972 / 1.000` vs. `Euler 0.958 / 1.000`, ~110× faster).
  - **Cross-Cohort `TSTR`:** Training purely on 60 clean `ON-Harmony` scans + `ghibli` artifacts transfers zero-shot to ALL `436` real `MR-ART` scans at `QWK = 0.866 / AUC = 0.954` (`99.0%` of full-real `TRTR` ceiling), and 4D synthetic `TSTR` transfers zero-shot to `405` real `SRPBS` BOLD (`AUC = 0.820`) and `30` real `SPINS` DWI (`ρ = 0.659`).
  - **Paired Modality Synthesis Fidelity & Bit-Exact Zero-Disk Replay (`10g`):** Comparing `ghibli`-synthesized `T2w`, `FLAIR`, `BOLD`, and `DWI` (generated from as little as clean `T1w`) against the *exact same subjects'* real acquired modalities (`ON-Harmony` + `WMH 2017`) confirms matched baseline IQMs (`T2w snrd 55.8 vs 56.0`, `FLAIR cjv 0.705 vs 0.714`, `BOLD tsnr 44.5 vs 40.4`, `DWI Δbad_slices +23.8 vs +24.3`) and **10/11 artifact response direction parity**. End-to-end `ghibli replay` across all 5 real modalities (`20/20` scans) verifies **`100%` SHA-256 bit-exact voxel reconstruction (`max_abs_diff = 0.0`)** in `1.75–5.12 s/scan` with **`13,661×` measured storage compression** (`614.9 MB` NIfTI → `46.1 KB` provenance; extrapolated `1,000`-scan multimodal cohort **`90.35 GB → 1.44 MB = 64,428×`**).
  - **`fMRIPrep 24.1.1 + XCP-D 0.10.0` Resting-State Connectomes (`20/20` BOLD runs, `4` `ON-Harmony` 3-vendor subjects × Real Philips/GE/Siemens + `ghibli Motion4D`/`GhostDrift`):** `11.6s` blind `ghibli` 4D IQMs (`~47×` faster) track official `fMRIPrep` confounds (`global_signal_cv ρ = +0.973`, `fd_dvars_corr ↔ FD ρ = +0.770`, `fd_mean ρ = +0.663`) and outperform `fMRIPrep` `FD`/`DVARS` on corrupted-run detection (`gsr_y / tsnr AUC = 0.948` vs. `0.708 / 0.635`). On `XCP-D` `36P` Schaefer-100 connectomes, `Motion4D (s=0.65)` distorts functional connectivity (`r = 0.668`, `MAE = 0.259 z`) almost as severely as switching vendors (`GE 0.601`, `Philips 0.560`), `QC-FC` edge bias drops **3.9×** (`6.18% → 1.58%`), and blind `ghibli` 4D QC-gating achieves **`100%` corrupted recall (`0%` clean FPR)** before 3-vendor connectome harmonization lifts 1-NN traveling-subject fingerprinting **`58.3% → 66.7%` (`Δr: +0.114 → +0.179` under `BW-OT`)**.

##### Act 2 (Section 3.2): Hitting the Multi-Site Wall (`1,230` Traveling-Subject Scans + `2,055` External Cohort Scans)
*Discovery: Real consortia (`PPMI`, `ADNI`, `ENIGMA`, `ABIDE`) are dominated by scanner/vendor signatures that break raw QC.*
- **Empirical Site-vs-Retest Hierarchy (`ON-Harmony`, `SRPBS`, `SPINS`):** Hardware-tied IQMs vary `4×–12×` more across scanners than across scan-rescan repeats (`Site η² = 0.65–0.98`), while session/motion IQMs (`fd_mean`, `dvars_std`, `raw_num_bad_slices`) remain session-dominated (`0.7–1.5×`).
- **Catastrophic Raw Unseen-Scanner QC Collapse:** Deploying a real `MR-ART` Prisma classifier raw onto 26 unseen real scanners yields **`73.9%–100.0%` clean false-positive rates** (`ON-Harmony 73.9%`, `SRPBS 80.2%`, `SPINS 100.0%`); raw `WMH 2017` unseen `GE 1.5T` hits `70%–100%` FPR.
- **Empirical Multi-Site Simulator Parity:** Grounding `configs/sites_catalog.yaml` reproduces real multi-site `RF Site AUC` (`0.89–0.98`) and harmonization behavior across `T1w`, `BOLD`, and `DWI` mirror twins.

##### Act 3 (Section 3.3): Harmonization Exploration & The "Recoverable Signal" Problem
*Discovery: Removing site labels is easy—preserving true biological & artifact signal under nonlinear/small-N/pathological regimes requires known ground truth.*
- **10-Method Strict-OOS Harmonization Frontier (`Track 2B`, `10a`):**
  - Across all 4 `ON-Harmony` modalities and 17-site `ABIDE-I` (`n = 1,101`), **`Quantile + BW-OT` (`0.6–3.3s`)** achieves the lowest nonlinear `OOS RF Site AUC` (`T1w 0.659`, `T2w 0.695`, `bold 0.536`, `dwi 0.701`, `ABIDE 0.749`), while **`Longitudinal ComBat`** maximizes traveling-subject 1-NN identity (`63.6% T1w`, `52.1% dwi`) and **`SHASH HBR`** achieves `0.0%` Shapiro non-Gaussianity and `+0.244` higher confounded OOS `R²`.
  - **Failure Modes Exposed by Recoverable Signal:** (a) Small-$N$ `CovBat` collapses completely out-of-sample (`Sim bold R² = -3.86`, `dwi = -3.52`), rescued cleanly by `Ledoit-Wolf BW-OT` (`0.853 / 0.560`) and GPU `Adv-cVAE` (`0.860 / 0.568`); (b) **Lossy VAE Residual-Compression Caveat:** `Adv-cVAE` inflates apparent `OOS Age R²` (`0.77 → 0.92` on `IXI`) by shrinking non-covariate variance before re-adding explicit covariates, proving neural harmonizers must always be audited on *unconditioned* targets (`defect_burden`); (c) `ComBat (No Covars)` erases `50%` of biological Sex ICV effect under site confounding.
- **Biological & Pathological Signal Preservation (`IXI`, `OASIS-2`, `Stage 3A` Lesions, `SynthSeg 2.0`):**
  - **`SynthSeg 2.0` (`258/258` scans):** `ghibli` lightweight volumetrics correlate `eTIV ρ = 0.951`, `BPF 0.903`, `OASIS-2` longitudinal `BPF` slope `0.653`. Raw `SynthSeg` 99-ROI volumes *still* leak 3-vendor site effects (`RF Site AUC = 0.663 → 0.212` under `Quantile+BW-OT`, lifting `Age R² 0.724 → 0.763` and `Sex AUC 0.879 → 0.937`).
  - **Longitudinal Atrophy & Staggered Hardware Upgrade (`OASIS-2` `n = 373` + `SynthSeg n = 105`):** Blind `QC-Gated CovBat + Year` detects injected upgrade motion (`AUC = 0.995`) and halves atrophy slope MAE (`0.00193 → 0.00101/yr`).
  - **Double Dissociation in `SynthSeg --qc` vs. Lesion-Masked `ghibli` QC (`Stage 3A`, `8` clinical lesion cohorts + `SynthSeg n = 36`):** `SynthSeg --qc` is **blind to real `MR-ART` head motion (`ρ = -0.159, AUC = 0.542`)** despite `-1.4%` cortical / `-1.7%` hippocampal pseudo-atrophy, yet **heavily confounded by real stroke (`ρ = -0.817`) and surgical cavities (`ρ = -0.783`)**. `ghibli` lesion-masked IQMs (`exclude_mask`) slash artifact-free pathology FPR (`tumor 41.7% → 8.3%`, `stroke 25.0% → 0.0%`) and cut 5-scanner `WMH 2017` lesion selection bias by `21%–58%`.
  - **Image-Space Deep Harmonization & Generative Synthesis Trade-Offs (`Track 2C`, `11b`–`11c`, RTX 5080):**
    - *3D Residual U-Net Image Harmonization (`11b`, `80` `ON-Harmony` pairs + `100/100` official `SynthSeg 2.0`):* Pixel-level harmonization degrades `Q_abs` (`75.6 → 46.7`) and SSIM (`0.870 → 0.640`), fails to improve `SynthSeg` 99-ROI cross-scanner volume CV (`1.018% Raw → 1.024% UNet3D` vs. **`0.489%` feature-space `BW-OT` / `Longitudinal BW-OT`**), worsens unseen `IXI` `cnr η²` (`0.191 → 0.644`), and **erases unseen clinical pathology (`96.2%` of chronic `ARC` stroke CNR and `61.7%` of `WMH 2017` CNR lost)** despite tiny global cortex drift (`0.19%–0.36%`).
    - *Genuine `MU-Diff` Multi-Contrast Diffusion-GAN vs. `ghibli` Zero-Training 3D Physics (`11c`, `ds007045` GBM + `WMH 2017`):* Trained in-domain on GPU (`41.87M` params, `26.9–39.8 min`), `MU-Diff` achieves higher whole-brain SSIM (`0.858` GBM / `0.834` WMH), whereas zero-training `ghibli` 3D physics (`0s` GPU, `0.91–1.59s` CPU, bit-exact `recipe.json` replay) beats 3-contrast `MU-Diff` by **`+4.08 dB` within-tumor PSNR (`17.41` vs. `13.33 dB`)** and halves tumor-contrast error (`1.58` vs. real `1.44`, `MU-Diff 1.19`) from a single `T1w` + mask; critically, zero-shot cross-pathology `MU-Diff (GBM → WMH)` **completely erases WMH (`Ratio/WM = 1.000`, `Lesion PSNR 9.72 dB`)**, while `ghibli` matches real WMH contrast on `Singapore` (`1.55 vs 1.47`) and `Utrecht` (`1.50 vs 1.42`, `Lesion PSNR 23.81 dB` vs. in-domain `MU-Diff 18.56 dB / 1.10`).
  - **Longitudinal Optimal Transport & Longitudinal Dual-Index QC (`10h`):** Extending `BW-OT` with subject random-intercept demeaning (`Longitudinal Quantile + BW-OT`) beats `Longitudinal ComBat` on **both** nonlinear site removal and 1-NN traveling-subject identity across `ON-Harmony` (`T1w RF AUC 0.581 vs 0.711`, `1-NN 67.9% vs 65.5%`; `T2w 0.619 vs 0.863`; `bold 0.617 vs 0.785`), and `Longitudinal BW-OT` leads `SPINS` real `Trio → Prisma` upgrades across all 3 modalities (`95.8% T1w`, `83.3% bold`, `83.3% dwi`). On `OASIS-2` follow-up motion gating (`n = 103`), within-subject **`ΔQ_abs` (`0.840`)** and **`Q_rel_delta_pct` (`0.877`)** decisively beat cross-sectional `Q_abs` (`0.726`).

##### Act 4 (Section 3.4): The Practical Payoff — Dual-Index Scanner-Invariant Quality (`Q_abs` + `Q_rel_pct`)
*Payoff: Synthesizing all lessons into a deployable 2-axis BIDS QC tool (`ghibli qc-index`) that works even on small single-site samples without going blind to whole-site failures.*
- **Quality-to-Site Pareto Audit (`43` T1w, `23` BOLD, `18` DWI):** Even the top 4 Tier-1 "Golden Quadrant" IQMs (`cjv`, `rpve_wm`, `cnr`, `rpve_gm`) carry `31–47%` clean scanner variance (`Tier 2` averages `67.4%`).
- **Why Harmonized IQMs Fail as Universal QC (and Why `(Q_abs, Q_rel)` Is Not `ComBat` at Another Step):** Unlike post-hoc batch subtraction (`ComBat`/`CovBat`), which shifts every site to a common grand mean and therefore erases systemic scanner degradation, `Q_abs` is a **training-time site-invariant projection** ($\mathbf{w}^\top\mathbf{\Sigma}_{\text{site}}\mathbf{w}$) that never centers scans by site, while `Q_rel_pct` serves as a single-site `CovBat`-like multivariate microscope (Ledoit-Wolf covariance + arbitrary `covar_cols`, requiring no multi-site pool; see [`docs/site_invariant_iqms.md` §2.4](site_invariant_iqms.md)). On 17-site `ABIDE-I` unseen-site LOSO (`n = 1,101`), zero-target-site **`Q_abs` (`Tier-1, λ_site = 5`) reaches `0.7604`** and **`Dual-Index (Q_abs + Q_rel)` reaches `0.7680` (#1 overall)**, beating Raw All-43 (`0.6848`) and every oracle harmonized-IQM baseline (`ComBat 0.679`, `CovBat 0.674`, `BW-OT 0.652`, `W-BLR 0.687`). On the **Whole-Site Hardware Failure Stress Test**, **every site-harmonized method is completely blind (`Q_rel 0.494`, `ComBat 0.503`, `CovBat 0.498`, `BW-OT 0.507`, `W-BLR 0.552`)**, whereas **`Q_abs` catches the degraded site at `AUC = 0.820`** while `Q_rel_pct` catches transient within-site artifacts at **`AUC = 0.940`**!
- **Cross-Era Hardware Ceiling & Non-Circular Full-Circle Validation:**
  - Clean 2022 3T Prisma (`Q_abs = 77.4`) drops 30 pts under severe motion (`47.6`, within-scanner `AUC = 0.958`), overlapping clean 2005 1.5T/3T `IXI` (`53.0`)—proving empirically why both `Q_abs` and `Q_rel_pct` are required.
  - Non-circular calibration to independent third-party **`FastSurfer`**: `Q_abs` correlates `ρ = +0.823` with surface `Euler number`, and paired `ΔQ_abs` tracks `ΔCortical Thickness (%)` (`ρ = +0.880`) and `ΔEuler` (`ρ = +0.856`)—**every 10-pt drop in `Q_abs` equals `-1.48%` artificial cortical thinning and `-36.9` surface Euler defects**.
  - Across 5 multi-vendor `ghibli`-injected artifact ramps (`s = 0.0 → 0.9`), destructive artifacts (`RicianNoise -36.2`, `Ghosting3D -30.0`, `Motion3D -21.4`) drive both axes while subtle Tier-2 artifacts (`BiasField`, `GibbsRinging`) are caught by `Q_rel_pct` (`ρ = -0.821 / -0.842`) with accurate diagnostic `top3_culprits`.
  - **Small-$N$/Contamination Curves, Multimodal (`BOLD`/`DWI`) Dual-Index, `N_sites` Elbow & Downstream Gating Closure (`10g`):**
    - `Q_rel_pct` achieves **`AUC = 0.975–0.990` at `n = 8–12` scans/site** (`0.993` at `n = 100`) and remains strong under **`10%–30%` unsupervised contamination** (`IXI AUC 0.931–0.880`; real `ABIDE NYU` `0.725–0.677`), while finite-sample ($n < p$) $\chi^2_p$ `FPR@10%` converges smoothly from `0.51 → 0.116` (`n = 8 → 100`).
    - Subsampling `ABIDE-I` proves the **`N_sites ≥ 3–4` floor (`0.631 → 0.710`, `MR-ART 0.848 → 0.940`)** and `10–12` site plateau (`0.756`), and strictly OOF `Q_abs` ranks real 17-site `ABIDE-I` fail rates (`ρ = -0.314` vs. `ComBat +0.017`, `Q_rel_pct +0.282`).
    - Multimodal proof: on `SRPBS` BOLD (`n = 405`, 12 scanners), LOSO `Q_abs` reaches **`0.880`** (`Site η²` cut **5.6×**, whole-site degradation **`0.892`** vs. `ComBat 0.507`); on `SPINS` DWI, Tier-1 `gradient_table_ratio` (`1.000`) & `Q_rel_pct` catch `.bvec` flips (`0.978`) and `dwi_slice_dropout` (**`1.000`**).
    - Downstream closure: zero-shot `Q_abs` gating cuts `FastSurfer` cortical thinning bias **2.2× (`3.90% → 1.75%`)**, `Euler` defects **6.2× (`45.6 → 7.4`)**, and `SynthSeg` cortex pseudo-atrophy **3.0× (`0.73% → 0.25%`)**, while boosting `OASIS-2` AD-vs-CN hippocampal `d` (`-0.645 → -0.746`; unmasked clinical lesion cavities still require `exclude_mask`).
    - **Head-to-Head vs. End-to-End 3D CNN Automated QC (`Track 2C-1`, `11a`):** While MONAI `3D ResNet18` / `3D DenseNet121` match `ghibli` IQMs within a single scanner (`MR-ART QWK 0.859 / 0.877`), they collapse catastrophically zero-shot onto 17-site `ABIDE-I` (`AUC 0.414 / 0.453`, `83%–85%` clean FPR) and reject `33%–42%` of artifact-free `Stage 3A` clinical lesion scans (`78%–89%` tumor/resection); even when trained directly on 17-site `ABIDE-I`, 3D CNNs achieve only `0.609 / 0.638` unseen-site AUC (`IXI η² 0.684–0.744`), decisively beaten by 17-weight convex **`Q_abs` (`0.760`, `IXI η² 0.106`)** and **`Dual-Index` (`0.768`)**.
  - Ready for direct BIDS deployment via `ghibli qc-index --bids-dir ...` (auto-parsing BIDS JSON sidecars and arbitrary `participants.tsv` covariates; see [`docs/site_invariant_iqms.md`](site_invariant_iqms.md)).

---

#### Section 4. Discussion, Limitations & Future Extensions (~900 words)
- Single-site calibration scope & unrestricted physical overrides; 17-year hardware-era overlap (`2005 1.5T` vs. `2022 3T`); lossy neural harmonizer auditing discipline (both feature-space `Adv-cVAE` residual compression and image-space `3D U-Net` clinical lesion erasure); complementary roles of in-domain generative diffusion (`MU-Diff`) vs. zero-training 3D physics (`ghibli`); BOLD/DWI `Q_abs` presets via `ghibli` physics `TSTR` or `HBN-POD2`/`ABCD`/`ADNI` ratings; MRIQC Web-API version-filtering requirement.

---

### Camera-Ready Main Figure & Table Plan (All Mapped to Existing Verified Assets)

| Figure | Act | Generated Asset on Disk | Core Message |
| :--- | :---: | :--- | :--- |
| **Fig 1** | Methods / Act 1 | `benchmark_output/06_tstr_mriqc_realism/fig2_real_vs_ghibli_visual_strip.png` + `02_motion_calibration/fig1_dose_response_vs_mrart.png` | Matched `sub-000103` real clinical motion vs. `ghibli Motion3D` visual realism (brain + 10× air-ghost boost) & empirical MR-ART dose-response calibration |
| **Fig 2** | Act 1 | `benchmark_output/10b_priority2a_uniform_mriqc24/fig1_uniform_mriqc24_audit.png` + `10d_priority2a_fastsurfer_audit/fig1_fastsurfer_audit.png` | Uniform `MRIQC 24.0.2` cross-cohort parity & `0.9 → 24.0.2` version drift; `FastSurfer` Reuter cortical thinning & FreeSurfer surface Euler parity (`110×` speedup) |
| **Fig 3** | Act 2 | `benchmark_output/05_full_circle_mirror_twins/fig1_full_circle_mirror_twins.png` + `04f_pcntoolkit_mode_b_transfer/fig1_pcntoolkit_mode_b_transfer.png` | Real vs. simulated multi-site mirror twins & unseen-scanner QC FPR collapse rescued by Mode B calibration (`n_cal = 4–5`) |
| **Fig 4** | Act 3 | `benchmark_output/10a_priority2b_distributional_harmonization/fig1_priority2b_distributional_harmonization.png` + `10h_longitudinal_ot_and_qc/fig1_longitudinal_ot_and_qc.png` | 10-method strict-OOS harmonization frontier (`Quantile+BW-OT`, `Longitudinal Quantile+BW-OT`, `Longitudinal ComBat`, `Adv-cVAE`, small-$N$ `CovBat` collapse rescue) |
| **Fig 5** | Act 3 | `benchmark_output/10c_priority2a_synthseg_audit/fig1_synthseg_audit.png` + `08c_stage3a_wmh_5scanner/fig2_wmh_5scanner_lesion_masking_and_mriqc.png` | `SynthSeg 2.0` (`n = 258`) 99-ROI harmonization, longitudinal AD atrophy, and `SynthSeg --qc` motion-blindness vs. lesion-confounding double dissociation |
| **Fig 6** | Act 4 | `benchmark_output/10f_scanner_invariant_quality_index/fig1_scanner_invariant_quality_index.png` | Quality-to-Site Pareto audit, why harmonized IQMs miss whole-site failure vs. `Q_abs`, Option A 4-quadrant triage, and full-circle 5-artifact trajectories |
| **Fig 7** | Act 1 / 3 | `benchmark_output/10e_priority2a_fmriprep_xcpd_audit/fig1_fmriprep_xcpd_audit.png` | `fMRIPrep 24.1.1 + XCP-D 0.10.0` (`20/20` runs) Schaefer-100 functional connectome distortion, `QC-FC` (`3.9×` reduction), and blind QC-gated 3-vendor fingerprinting |
| **Fig 8** | Act 3 / 4 | `benchmark_output/11a_priority2c_3d_cnn_qc/fig1_3d_cnn_qc_benchmark.png` + `11b_priority2c_image_harmonization/fig1_image_harmonization_audit.png` + `11c_priority2c_mudiff_lesion_baseline/fig1_mudiff_vs_ghibli_lesions.png` | Track 2C GPU image-space deep learning competitors: `3D CNN` cross-site & lesion collapse vs. `Q_abs`, `3D U-Net` `96%` stroke / `62%` WMH erasure vs. feature-space `BW-OT`, and `MU-Diff` vs. zero-training `ghibli` 3D physics |
| **Fig S1** *(Main or Supp)* | Act 1 / 4 | `benchmark_output/10g_narrative_gap_closure/fig1_narrative_gap_closure.png` | 6-panel gap-closure & replay audit: paired real-vs-synth modality fidelity, `20/20` SHA-256 bit-exact replay (`64,428×`), `Q_rel` small-$N$ curve, multimodal `BOLD`/`DWI` Dual-Index, `N_sites` elbow, and downstream `FastSurfer`/`SynthSeg` gating closure |

---

## Part II. External Containerized Feature & QA Pipelines (Status)

| Pipeline | Container SIF (`/media/data/qc-studio/data/nipoppy/containers/`) | Benchmark Script & Reference JSON | Status |
| :--- | :--- | :--- | :---: |
| **MRIQC 24.0.2** | `mriqc_24.0.2.sif` | `10b_priority2a_uniform_mriqc24.py` → `priority2a_uniform_mriqc24.json` | **Done (`68/68`)** |
| **SynthSeg 2.0** | `freesurfer_7.4.1.sif` | `10c_priority2a_synthseg_audit.py` → `priority2a_synthseg_audit.json` | **Done (`258/258`)** |
| **FastSurfer GPU** | `fastsurfer_latest.sif` | `10d_priority2a_fastsurfer_audit.py` → `priority2a_fastsurfer_audit.json` | **Done (`30/30`)** |
| **QSIPrep 1.0.1 + FSL eddy** | `pennlinc/qsiprep:1.0.1` | `04e_spins_qsiprep_dwi_alignment.py` → `stage2e_spins_qsiprep_dwi_alignment.json` | **Done (`30/30`)** |
| **fMRIPrep 24.1.1 + XCP-D 0.10.0** | `fmriprep_24.1.1.sif`, `xcp_d_0.10.0.sif` | `10e_priority2a_fmriprep_xcpd_audit.py` → `priority2a_fmriprep_xcpd_audit.json` | **Done (`20/20`)** |

---

## Part III. Multi-Scale Example Demos (`ghibli` User Workflows)

| Demo | Scale | Entry Command | Primary Takeaway |
| :--- | :--- | :--- | :--- |
| **Demo 1 — Single-Scan Artifact Ramp** | `1 → K` | `ghibli generate` (`dose_response` mode) | CRN-coupled monotonic IQM dose-response curves (`ρ = 0.91–1.00`) |
| **Demo 2 — Compound Artifact Mixtures** | `1 → M` | `ghibli generate` (`compound` mode) | Non-additive interaction effects (`Motion3D + BiasField + RicianNoise`) |
| **Demo 3 — Multimodal Completion (from as Little as `T1w`)** | `1–3 → N × 5` | `ghibli synthesize-cohort --preserve-real` | Preserves real `T2w`/`BOLD`/`DWI` when present and synthesizes missing modalities from as little as clean `T1w` |
| **Demo 4 — Multi-Site Mapping & Zero-Disk Replay** | `N → 6 sites` | `ghibli generate` + `ghibli replay` | Bit-exact reconstruction of 6-scanner cohorts & hardware upgrades from `recipe.json` |
| **Demo 5 — Living Multi-Site Harmonization Audit** | Full cohort | `ghibli verify-harmonization --include-normative --out-of-sample` | Leakage-free OOS comparison of `ComBat`, `CovBat`, `W-BLR`, `BW-OT` under recoverable biology |
| **Demo 6 — BIDS Dual-Index Scanner-Invariant QC** | `1` or `N` scans | `ghibli qc-index --bids-dir ... --covar-cols age,sex --plot-out ...` | Single-scan `Q_abs` + small-sample (`n ≥ 8`) `Q_rel_pct` 4-quadrant triage with `top3_culprits` |

---

## Part IV. Full-Circle Real-vs-Simulated Validation Principle

Every synthetic stress test in `ghibli` is paired with an independent real-cohort anchor and verified **non-circularly** (training `Q_abs` exclusively on real `ABIDE-I`, calibrating `ΔQ_abs` against independent third-party `FastSurfer`/`SynthSeg 2.0` outputs, freezing `Q_rel` strictly on clean real scans, and verifying negative controls across unseen clean vendors, aging/AD, and focal brain lesions; see [`docs/site_invariant_iqms.md`](site_invariant_iqms.md)).
