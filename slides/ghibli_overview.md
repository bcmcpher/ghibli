---
title: "GHIBLI: From Stress-Testing MRI QC to Scanner-Invariant Quality Assessment"
subtitle: "Generative Harmonization & Imaging Benchmark Library for IQMs"
author: "QC-Studio / GHIBLI Team"
date: "2026"
---

# The Starting Problem: Stress-Testing MRI QC Without Ground Truth

- **Origin:** We needed to stress-test `qc-studio` (and automated MRI QA pipelines) across realistic failure modes.
- **The Ground-Truth Bottleneck:**
  - Real cohorts rarely provide **continuously graded, known artifact doses** across modalities (`T1w`, `T2w`, `FLAIR`, `BOLD`, `DWI`).
  - When controlled real artifacts exist (`MR-ART`), they come from **one scanner and one contrast** (`3T Prisma T1w`).
  - Manual QC labels are scarce, noisy, and inconsistent across sites and software versions.
- **Core Goal:** Build a causally ordered physical forward model with known artifacts *and* known biology, fast NiPreps-aligned blind IQMs, and scanner-invariant QC validated across **>4,800 real multi-site scans**.

::: notes
Open with the practical motivation: this project started because evaluating MRI QC tools requires graded, known ground-truth artifacts that real clinical cohorts almost never provide.
:::

---

# Unified Architecture: 7-Stage Causal Forward Model & Dual-Index QC

![GHIBLI 7-Stage Causal Forward Model, Zero-Disk Replay, Blind IQMs, and Dual-Index QC](../benchmark_output/00_manuscript_figures/fig0_causal_architecture.png)

::: notes
Walk left-to-right across the 7 causal stages: BIOLOGICAL_PRE (diffeomorphic atrophy and 6 focal lesions excluded from defect_burden) -> SITE_PRE (6 empirically calibrated multi-vendor profiles) -> Spatial/4D -> K-space -> Bias -> Noise/Drift -> Post-Recon with opaque zero-leakage BIDS blinding and recipe.json provenance. Below, highlight the three decoupled downstream pillars: bit-exact zero-disk replay, fast blind IQMs/volumetrics, and strict OOS harmonization plus Dual-Index QC.
:::

---

# Act 1: Native Multimodal Artifacts + Synthesis from as Little as `T1w`

- **Flexible Multimodal Ingestion:** `ghibli` natively loads and corrupts real `T1w`, `T2w`, `FLAIR`, `4D BOLD`, and `4D DWI` acquisitions whenever present (`--preserve-real`), and can synthesize any missing modalities **from as little as a clean `T1w` scan** (`10/11` real-vs-synthesized artifact direction parity).
- **17 Causally Ordered Physical Artifacts** (`s ∈ [0, 1]`, Common Random Numbers):
  - *Spatial / 4D:* `motion_4d`, `eddy_currents_dwi`, `dwi_slice_dropout`, `epi_susceptibility`, `susceptibility_metal`, `anisotropy`
  - *K-Space:* PE-aligned `motion_3d` (cubic B-spline, calibrated to `MR-ART`), `ghosting_3d`, `nyquist_n2_ghost`, `wrap_around`, `gibbs_ringing`, `rf_spike`
  - *Bias / Noise / Post:* site-coupled `bias_field`, multi-coil NC-$\chi$ `rician_noise`, `temporal_drift`, `fov_cropping`, `defacing_damage`
- **Bit-Exact Zero-Disk Replay (`ghibli replay`):** **`20/20` (`100%`) SHA-256 bit-exact** (`max_abs_diff = 0.0`) across all 5 modalities (`1.75–5.12 s/scan`), compressing a 1,000-scan multimodal cohort **`64,428×` (`90.35 GB → 1.44 MB`)**.

::: notes
Emphasize that ghibli never forces synthetic modalities when real BOLD/DWI/T2w/FLAIR exist, yet removes cohort-completeness blockers when only T1w is available, while eliminating multi-terabyte storage via bit-exact recipe.json replay.
:::

---

# Act 1: Fast Blind IQMs vs. Uniform `MRIQC 24.0.2` (Version Drift Exposed)

![Uniform Official MRIQC 24.0.2 Cross-Cohort Audit](../benchmark_output/10b_priority2a_uniform_mriqc24/fig1_uniform_mriqc24_audit.png)

- **Speed & Cross-Cohort Parity (`68/68` uniform scans across `ABIDE-I`, `IXI`, `OASIS-2`, `SPINS`):** **`21.7×` faster** on `T1w` (`5.55 s` vs. `120.4 s`) and **`59.5×` faster** on `BOLD` (`2.13 s` vs. `126.6 s`); `T1w wm2max ρ = 0.951`, `cjv 0.883`, `SPINS` BOLD median **`|ρ| = 0.886`** (`SRPBS n = 405`: `dvars_std 0.947`, `gcor 0.962`).
- **Version Drift Caught Inside `MRIQC` (`0.9.x → 24.0.2` on `ABIDE-I`):** `fber` **flipped sign (`ρ = -0.644`)**, `qi_1` collapsed to `0.0` for all `62/62` `T1w` scans, and `cjv`/`cnr`/`snr` medians shifted ~`2×`.

::: notes
Why run uniform MRIQC 24.0.2 across four cohorts? To verify blind ghibli alignment outside MR-ART and remove cross-version noise. Doing so revealed major version drift inside MRIQC itself between 0.9.x and 24.0.2—proving why version-controlled blind extraction matters.
:::

---

# Act 1: Visual & Clinical Motion Realism (`MR-ART`)

![Real Clinical Motion vs. ghibli PE-Aligned Motion3D](../benchmark_output/06_tstr_mriqc_realism/fig2_real_vs_ghibli_visual_strip.png)

- Matched `MR-ART` `sub-000103`: real clinical instructed head motion (top) vs. `ghibli` PE-aligned `Motion3D` (bottom) in standard anatomical view and `10×` background-boosted air-ghosting view.
- Composite clinical crossings at `s* = 0.464` (Score 2) and `s* = 0.753` (Score 3); within-subject monotonicity `ρ = 0.91–1.00` across all 7 primary motion IQMs.

::: notes
Visual parity matters: standard brain views plus 10x boosted air views show matching intra-brain ringing and anisotropic anterior-posterior ghosting along the phase-encoding axis.
:::

---

# Act 1: Downstream Morphometric Realism on `FastSurfer` GPU (`30/30` Scans)

![FastSurfer GPU Cortical Thinning and FreeSurfer Surface Euler Parity](../benchmark_output/10d_priority2a_fastsurfer_audit/fig1_fastsurfer_audit.png)

- **Reuter et al. (2015) Thinning & Surface Topology Parity (`Real Score 3` vs. `ghibli s = 0.75`):**
  - Mean cortical thickness: **`-5.46%` (`-0.141 mm`)** vs. **`-6.66%` (`-0.171 mm`)** (including lobar pattern: temporal `-11.4%` vs `-13.5%`, occipital `+2.7%` vs `+8.8%`)
  - Cortex volume: **`-11.80%`** vs. **`-13.98%`** (`3×–6×` stronger than volumetric `SynthSeg 2.0`)
  - FreeSurfer **Euler number Δ:** **`-103.8`** vs. **`-99.5`** defects (**matching within `4%`!**)
- **110× Faster Euler Proxy:** `5.5 s` blind `ghibli_cat_ncr` matches 10-minute FreeSurfer `Euler` (`AUC = 0.972 / 1.000` vs. `0.958 / 1.000`).

::: notes
Independent third-party FastSurfer GPU + recon-surf reconstructions prove that ghibli Motion3D breaks cortical surface geometry in the exact anatomical pattern and magnitude of real clinical head motion—eliminating any concern of self-grading.
:::

---

# Act 1: Functional Connectome Realism (`fMRIPrep 24.1.1 + XCP-D 0.10.0`, `20/20` Runs)

![fMRIPrep + XCP-D 4D BOLD Alignment, Schaefer-100 Distortion, QC-FC Bias & Blind QC-Gated Fingerprinting](../benchmark_output/10e_priority2a_fmriprep_xcpd_audit/fig1_fmriprep_xcpd_audit.png)

- `11.6 s` blind `ghibli` 4D IQMs (`~47×` faster) track `fMRIPrep` (`global_signal_cv ρ = +0.973`, `fd_dvars_corr ↔ FD +0.770`) and catch corrupted runs at **`AUC = 0.948`** (vs. `fMRIPrep FD 0.708`).
- `Motion4D (s=0.65)` distorts `XCP-D 36P` Schaefer-100 connectomes (`r = 0.668`) almost as strongly as switching vendors (`GE 0.601`, `Philips 0.560`); blind QC-gating (`100%` recall / `0%` FPR) cuts `QC-FC` edge bias **`3.9×`** (`6.18% → 1.58%`) and lifts 3-vendor 1-NN fingerprinting **`58.3% → 66.7%`** (`BW-OT Δr: +0.114 → +0.179`).

::: notes
Extending external pipeline validation to 4D resting-state fMRI confirms that blind upstream 4D QC gating protects real Schaefer-100 functional connectomes and improves cross-vendor subject fingerprinting.
:::

---

# Act 2: Hitting the Multi-Site Wall (`1,230` Real Traveling-Subject Scans)

![Act 1 Structural IQM Alignment Leap and Act 2 Empirical Multi-Site Wall](../benchmark_output/00_manuscript_figures/fig1_stage1a_and_stage2_site_wall.png)

- **Empirical Site-vs-Session Hierarchy (`ON-Harmony`, `SRPBS`, `SPINS`):** Hardware-tied IQMs vary **`4×–12×`** more across scanners than across scan-rescan repeats (`Site η² = 0.65–0.98`), while session/motion IQMs stay at `0.7×–1.5×`.
- **Catastrophic Raw Unseen-Scanner Collapse:** Deploying a real `MR-ART` Prisma classifier raw onto 26 unseen real scanners flags **`73.9%` (`ON-Harmony`), `80.2%` (`SRPBS`), and `100.0%` (`SPINS`)** of clean scans as defective!

::: notes
This is the pivotal transition from single-scanner QC to multi-site consortia: most IQMs behave primarily as scanner fingerprints, causing raw classifiers to fail catastrophically on unseen hospitals.
:::

---

# Act 2: Multi-Site Mirror Twins & Unseen-Scanner Calibration (`n_cal = 4–5`)

![Full-Circle Real vs Simulated Multi-Site Mirror Twins](../benchmark_output/05_full_circle_mirror_twins/fig1_full_circle_mirror_twins.png)

- Grounded `configs/sites_catalog.yaml` with **6 calibrated scanner profiles + 3 real hardware upgrades** (`Trio/GE → Prisma`), mirroring real `RF Site AUC` (`0.89–0.98`) and DWI/DTI `FA` contrast.
- **Unseen-Scanner Normative Transfer (`Mode B W-BLR`):** Just **`n_cal = 4–5` clean local scans** cut real unseen-scanner FPR to `8.5%–17.0%`, lift zero-fail-label `MR-ART → 17-site ABIDE-I` transfer to **`0.798` pooled / `0.745` per-site** (beating 16-site supervised `MRIQC 0.734`), and `ON-Harmony → ALL 436 MR-ART` `TSTR` reaches **`QWK = 0.866 / AUC = 0.954` (`99.0%` of real ceiling)**.

::: notes
Mirror twins prove ghibli accurately reproduces real multi-site variance, and Mode B normative calibration shows a single-scanner model can adapt to a new hospital with only 4-5 clean scans—setting up Act 3's deeper audit of harmonization methods.
:::

---

# Act 3: Harmonization Exploration — And The "Recoverable Signal" Trap

- **The Question:** Can modern statistical, optimal-transport, normative, or deep harmonizers erase site effects cleanly across modalities and sample sizes?
- **The Hidden Trap Exposed by Ground-Truth Biology & Artifacts:**
  1. **Small-$N$ `CovBat` OOS collapse:** Unregularized covariance PCA explodes out-of-sample (`Sim BOLD R² = -3.86`, `DWI = -3.52`).
  2. **Confounded biology erasure:** Unconditioned `ComBat` erases **`50%`** of biological Sex ICV effect under site confounding.
  3. **Lossy neural residual compression:** GPU `Adv-cVAE` shrinks non-covariate variance before re-adding explicit `Age`, artificially inflating apparent `IXI Age R²` (`0.77 → 0.92`) unless audited on *unconditioned* targets!
- **Lesson:** Harmonizers must ALWAYS be benchmarked strictly out-of-sample on **known, recoverable, unconditioned ground truth** (`BIOLOGICAL_PRE` atrophy, focal lesions, `defect_burden`).

::: notes
Explain why ghibli added BIOLOGICAL_PRE atrophy and focal lesions: checking whether RF Site AUC drops to 0.50 is dangerously insufficient because a harmonizer can cheat by erasing real biological or clinical variance.
:::

---

# Act 3: 10-Method Strict-OOS Harmonization Frontier (`Track 2B`)

![Strict Out-of-Sample Multi-Site Harmonization Benchmark](../benchmark_output/10a_priority2b_distributional_harmonization/fig1_priority2b_distributional_harmonization.png)

- **`Quantile + Ledoit-Wolf BW-OT` (`0.6–3.3 s` CPU):** Lowest nonlinear `OOS RF Site AUC` across all 4 `ON-Harmony` modalities (`T1w 0.659`, `T2w 0.695`, `BOLD 0.536`, `DWI 0.701`) and 17-site `ABIDE-I` (`0.749` vs. `ComBat 0.939` / `CovBat 0.923`).
- **Small-$N$ Rescue:** `Ledoit-Wolf BW-OT` (`R² = 0.853 / 0.560`) and GPU `Adv-cVAE` (`0.860 / 0.568`) completely eliminate `CovBat`'s OOS collapse (`-3.86 / -3.52`).
- **Pareto Trade-Off Revealed:** `Quantile + BW-OT` maximized nonlinear site removal, while `Longitudinal ComBat` led traveling-subject 1-NN identity (`63.6% T1w`, `52.1% DWI`).

::: notes
All 10 methods are strictly fit on training folds only inside 5-fold CV. Highlight the Pareto frontier between site removal and individual identity—which directly motivates our Longitudinal Optimal Transport extension on the next slide.
:::

---

# Act 3: Breaking the Frontier — Longitudinal OT & Longitudinal `ΔQ_abs` (`10h`)

![Longitudinal Optimal Transport Harmonization and OASIS-2 Longitudinal ΔQ_abs Motion Gating](../benchmark_output/10h_longitudinal_ot_and_qc/fig1_longitudinal_ot_and_qc.png)

- **Breaking the Site vs. Identity Frontier (`ON-Harmony` 4 Modalities):** Adding subject random-intercept demeaning (**`Longitudinal Quantile + BW-OT`**) beats `Longitudinal ComBat` on **both** nonlinear site removal *and* 1-NN identity simultaneously (`T1w RF AUC 0.581 vs 0.711`, `1-NN 67.9% vs 65.5%`; `T2w 0.619 vs 0.863`; `BOLD 0.617 vs 0.785`), while **`Longitudinal BW-OT`** achieves #1 1-NN across all 4 modalities (`73.3% T1w`) and leads `SPINS` real `Trio → Prisma` upgrades across all 3 modalities (`95.8% T1w`, `83.3% BOLD/DWI`).
- **Longitudinal Follow-Up QC (`OASIS-2 n = 103`):** Within-subject **`ΔQ_abs` (`0.840`)** and **`Q_rel_delta_pct` (`0.877`)** decisively beat cross-sectional `Q_abs` (`0.726`) at catching follow-up motion spikes.

::: notes
When repeated subject visits exist, modeling subject intercepts inside BW-OT removes the site-erasure vs. identity trade-off—and tracking within-subject ΔQ_abs turns each patient's baseline into their own personalized QC reference.
:::

---

# Act 3 Deep Dive: Double-Shrinkage Bures-Wasserstein Optimal Transport (`BW-OT`)

Why does **`BW-OT` / `Shrink-Quantile + BW-OT`** outperform classical harmonizers while staying stable in small samples? Four closed-form, strictly train-fold stages:

1. **Covariate / LME Residualization:** Ridge-regularized biological covariates (linear or cubic B-splines) + optional adaptive ridge-BLUP subject random intercepts (`u_i = 0` for unseen test subjects).
2. **Optional Empirical-Bayes Shrinkage Quantile Alignment (`n_site ≥ 25`):** Shrinks each site's standardized monotone CDF toward the Wasserstein-1 barycenter by $w_s = n_s / (n_s + n_0)$—aligning skewness/kurtosis at moderate $N$ while reducing smoothly to an affine shift when small.
3. **Double-Shrinkage Site Covariance:** Blends per-site Ledoit-Wolf shrinkage with global covariance ($\tilde{\Sigma}_s = \alpha_s \hat{\Sigma}_s^{\text{LW}} + (1 - \alpha_s)\hat{\Sigma}_{\text{glob}}^{\text{LW}}$, $\alpha_s = \min(1, n_s/\max(2P,12))$)—eliminating small-$N$ `CovBat` collapse (`+0.867` vs. `-2.31` `Sim BOLD`).
4. **Unique Minimum-Displacement Monge-Brenier Map:** Computes the Alvarez-Esteban (2016) Bures-Wasserstein barycenter $\mathbf{B}$ and applies $\mathbf{A}_s = \tilde{\Sigma}_s^{-1/2}(\tilde{\Sigma}_s^{1/2}\mathbf{B}\tilde{\Sigma}_s^{1/2})^{1/2}\tilde{\Sigma}_s^{-1/2}$, uniquely minimizing $\mathbb{E}\|\mathbf{Z} - T_s(\mathbf{Z})\|_2^2$—preserving individual biology and lifting statistical power `+10–12%` at nominal Type-I error (`0.018 < 0.05`)!

::: notes
Walk through the 4 stages of BW-OT so reviewers see there is zero black-box magic: (1) biological/longitudinal residualization, (2) optional shrinkage 1D Wasserstein quantile alignment for n_site >= 25, (3) double covariance shrinkage fixing CovBat's small-N instability, and (4) the unique Monge-Brenier optimal transport map that aligns full site covariance with minimum squared distortion of biological coordinates.
:::

---

# Act 3: Official-Tool Harmonization Audit (`11d` — Zero Reimplementation)

![Official R and Python Harmonization Benchmark on ABIDE-I FreeSurfer v6 and IXI SynthSeg 2.0](../benchmark_output/11d_official_harmonization_and_bwot_audit/fig1_official_harmonization_bwot_audit.png)

- **Benchmarked Against Official Upstream Packages (`ghibli-r-harmonizers` + `neuroHarmonize`):** `ComBatFamily` (`ComBat`, `ComBat-GAM`, `CovBat`, **`ComBatLS`**), `neuroHarmonize`, `longCombat`, `DeepComBat`, and IQM-driven **`BARTharm`**.
- **Canonical `ABIDE-I` FreeSurfer v6 (`n = 1,034`, `17` sites, `84` IDPs):** **`Quantile + BW-OT` (`RF 0.713`, `p = 0.005` vs. R `ComBat`)** and **`Shrink-Quantile + BW-OT` (`RF 0.726`, `#1 Sex AUC 0.779`, `Age R² 0.562`, `6.3 s`)** beat official `ComBat` (`0.735`), `CovBat` (`0.736`), `neuroHarmonize` (`0.755`), `ComBat-GAM` (`0.758`), `ComBatLS` (`0.762`, `45×` slower), and `BARTharm` (`0.778`, `345×` slower), while official `DeepComBat` collapsed `Age R²` (`0.595 → 0.229`)!
- **Balanced `IXI` `SynthSeg 2.0` (`n = 204`, `68/vendor`, `100` ROIs):** `Shrink-Quantile + BW-OT` (`1.8 s`) beat `ComBat`/`CovBat`/`ComBatLS` on `RF AUC` (`0.545`), `CovFrob` (`15.98`), `Age R²` (`0.716`), and **`#1 Sex AUC` (`0.903`)**, while `ComBatLS` (`0.0955`) & pure `BW-OT` (`0.0966`) co-led biological scale preservation (see `S16` for ablation, Type-I error & `longCombat`).

::: notes
Directly answer the reviewer question: does BW-OT beat official upstream tools on real anatomical IDPs? Yes—tested inside a dedicated R container running official ComBatFamily/ComBatLS, BARTharm, DeepComBat, and longCombat plus official Python neuroHarmonize across 1,034 ABIDE-I FreeSurfer subjects and 204 balanced IXI SynthSeg scans. Highlight the honest regime guide: pure BW-OT for small sites (n_site < 25), Shrink-Quantile + BW-OT for n_site >= 25, ComBatLS when parametric covariate-scale modeling is prioritized, and BARTharm when categorical site IDs are missing or unseen.
:::

---

# Act 3: Clinical Biology & `SynthSeg 2.0` Double Dissociation (`258/258` Scans)

![SynthSeg 2.0 Volumetric Harmonization, Longitudinal Atrophy, Motion & Lesion Audit](../benchmark_output/10c_priority2a_synthseg_audit/fig1_synthseg_audit.png)

- **Volumetric Parity & Harmonization (`IXI n = 60`, `OASIS-2 n = 105`):** `ghibli` volumetrics track `SynthSeg 2.0` (`eTIV ρ = 0.951`, `BPF 0.903`, longitudinal `BPF` slope `0.653`); raw SynthSeg 99-ROI volumes still leak 3-vendor site (`RF AUC 0.663 → 0.212` under `Quantile + BW-OT`, lifting `Age R² 0.724 → 0.763`).
- **Devastating Double Dissociation in `SynthSeg --qc`:**
  - **Blind to real `MR-ART` head motion (`ρ = -0.159, AUC = 0.542`)** despite `-1.4%` cortical / `-1.7%` hippocampal pseudo-atrophy (`ghibli cat_ncr AUC = 0.960 / 1.000`).
  - **Heavily confounded by real brain pathology (`ρ = -0.817` `ARC` stroke, `-0.783` `EPISURG` cavities)** — whereas `ghibli` lesion-masked QC (`exclude_mask`) slashes pathology FPR (`tumor 41.7% → 8.3%`, `stroke 25% → 0%`, 5-scanner `WMH 2017` bias `-21%`).

::: notes
Running official SynthSeg 2.0 across 258 scans reveals two practical warnings: domain-randomized segmentation outputs still need multi-site harmonization, and SynthSeg --qc cannot replace upstream motion QC without falsely rejecting stroke and surgery patients.
:::

---

# Act 3 & Track 2C: Why Image-Space Deep Learning Doesn't Replace Physics & Feature-Space OT

Auditing three end-to-end GPU image-space competitors on NVIDIA RTX 5080 exposes severe cross-site and clinical-pathology failure modes (full figures in Supplemental Slides `S12`–`S14`):

| GPU Image-Space Competitor | Where It Works | Critical Failure Mode Exposed | `ghibli` / Feature-Space Winner |
| :--- | :--- | :--- | :--- |
| **3D Residual U-Net Image Harmonization** (`11b`, `100` `SynthSeg` runs) | Lowers `ON-Harmony` `cnr`/`fwhm` `η²` | Degrades `Q_abs` (`75.6→46.7`), no `SynthSeg` CV gain (`1.024%`), **erases `96.2%` stroke & `61.7%` WMH CNR!** | Feature-space **`BW-OT` / `Long. BW-OT`** (`0.489%` CV, zero voxel erasure) |
| **`MU-Diff` 4-Step Diffusion-GAN** (`41.87M` params, `11c`) | In-domain whole-brain SSIM (`0.858` GBM / `0.834` WMH, `27–40 min` GPU) | Zero-shot `GBM→WMH` **erases WMH (`Ratio/WM 1.00`, `9.7 dB`)**; under-contrasts GBM (`1.19`) & `Utrecht` WMH (`1.10`) | Zero-train **`ghibli` 3D Physics** (`+4.08 dB` GBM tumor PSNR, `1.50–1.58` contrast, `0 s` GPU, bit-exact replay) |
| **MONAI 3D CNN QC** (`ResNet18` / `DenseNet121`, `11a`) | Single-site `MR-ART` (`QWK 0.859 / 0.877`) | Zero-shot `ABIDE` collapse (`0.414 / 0.453`, `83–85%` FPR), `78–89%` tumor/resection FPR; 17-site CV only `0.609 / 0.638` | 17-weight **`Q_abs` (`0.760`, `IXI η² 0.106`)** & **`Dual-Index` (`0.768`)** |

::: notes
Synthesize the entire Track 2C GPU audit cleanly: image-space neural harmonizers silently erase clinical pathology while global cortex drift looks tiny; MU-Diff excels at in-domain global appearance but erases unseen pathology zero-shot; and 3D CNN QC memorizes scanner contrast and rejects tumors/resections. Point listeners to Supplemental Slides S12-S14 for full visual strips.
:::

---

# Act 4: One Last Trap — Harmonized IQMs Miss Whole-Site Failures

- **Question:** Since `ComBat` / `CovBat` / `BW-OT` / `W-BLR` remove site bias so well, can we simply harmonize IQMs across sites and run automated QC?
- **Empirical Answer:** **NO — every site-harmonized method goes `100%` blind to systemic whole-site hardware or protocol failures!**
  - If an entire hospital scanner develops a failing coil or blurry sequence, site harmonization centers that entire site to "average" (`AUC = 0.494–0.552`, literal coin flip!).
- **And Raw IQMs Aren't Enough Either:**
  - Even the top 4 Tier-1 self-normalized IQMs (`cjv`, `rpve_wm`, `cnr`, `rpve_gm`) carry **`31%–47%` clean scanner variance** (`Tier 2` averages `67.4%`).

::: notes
This is the bridge to the final payoff: harmonized IQMs solve within-site outlier detection but mathematically destroy whole-site failure detection, while raw IQMs leak scanner signatures.
:::

---

# Act 4: The Payoff — Dual-Index Scanner-Invariant Quality (`Q_abs` + `Q_rel_pct`)

Decouple scan quality into **two statistically native, `[0, 100]` axes** (top-right = clean pass):

| Axis | Inputs Required | What It Measures | What It Catches |
| :--- | :--- | :--- | :--- |
| **`Q_abs ∈ [0, 100]`** *(Single-scan floor)* | **1 scan** (17 Tier-1 IQMs + built-in 17-site `ABIDE-I` convex site-invariant weights $\mathbf{w}^\top\mathbf{\Sigma}_{\text{site}}\mathbf{w}$) | Absolute downstream usability (`100 × P_pass`) | Severe artifacts **AND whole-site hardware failures** (`AUC = 0.820–0.892`) |
| **`Q_rel_pct ∈ [0, 100]`** *(Local microscope)* | **`n ≥ 8–15` scans/site** (any modality: `T1w`/`BOLD`/`DWI`, arbitrary `covar_cols`) | Exact $\chi^2_p$ survival percentile of site- & covariate-residualized Mahalanobis distance + **`top3_culprits`** | Transient artifacts (`AUC = 0.940–0.990`) **AND subtle Tier-2 shifts** (mild bias/Gibbs) on modern 3T scanners |

- Also exposes **Option B** signed standard scores `(z_abs, z_rel)` centered at `(0, 0)`, per-IQM residualized Z-scores (`--out-components`), and longitudinal within-subject `ΔQ_abs` / `Q_rel_delta_pct`.

::: notes
Highlight immediate usability: Q_abs works on Day 1 from a single scan with zero target-site pool, and Q_rel_pct activates automatically once a local scanner reaches 8-15 scans, adjusting for any user-provided covariates.
:::

---

# Act 4: Is This Just `ComBat` at a Different Step?

**No.** Only `Q_rel` is a single-site statistical cousin of `ComBat`/`CovBat`; **`Q_abs` never shifts or centers scans by site.**

| Aspect | `ComBat` / `CovBat` | `Q_rel_pct` *(Local)* | `Q_abs` *(Absolute)* |
| :--- | :--- | :--- | :--- |
| **Mechanism** | Post-hoc batch subtraction to pooled grand mean/var | Single-site covariate regression + Ledoit-Wolf Mahalanobis | Fixed **site-invariant projection** learned at training time ($\mathbf{w}^\top\mathbf{\Sigma}_{\text{site}}\mathbf{w}$) |
| **Needs `site` at test time?** | Yes (multi-site pool) | Yes (`n ≥ 8–15`, 1 site only) | **No** (1 scan, unseen scanner) |
| **Transient artifact AUC** | `0.861` / `0.866` | **`0.940`** | `0.868` |
| **Whole-site failure AUC** | **`0.503` / `0.498` (blind)** | **`0.494` (blind)** | **`0.820`** |

- **Analogy:** `ComBat` re-zeros the scale in every room (erasing a broken room). `Q_abs` builds a temperature-invariant scale (**physical floor**), while `Q_rel_pct` acts as the **within-scanner microscope**.

::: notes
Directly preempt the most common reviewer question: Q_rel shares ComBat/CovBat's covariate residualization and covariance whitening locally on a single site without multi-site pooling, while Q_abs never centers by site—preserving an absolute physical floor.
:::

---

# Act 4: Non-Circular Validation & Whole-Site Failure Proof (`10f`)

![Dual-Index Pareto Audit, Whole-Site Failure Detection, 4-Quadrant Triage, and Injected Artifact Trajectories](../benchmark_output/10f_scanner_invariant_quality_index/fig1_scanner_invariant_quality_index.png)

::: notes
Walk through all 4 panels: (A) Quality-to-Site Pareto frontier of 43 T1w IQMs; (B) ComBat, CovBat, BW-OT, W-BLR, and Q_rel all collapse to ~0.50 AUC on whole-site failure while Q_abs achieves 0.820; (C) Option A 4-quadrant triage cleanly separating pass_clean, transient_artifact, and whole_site_degradation; (D) non-circular full-circle trajectories across 5 injected physics artifacts on 3 unseen IXI vendors.
:::

---

# Act 4: Quantitative Proof, `FastSurfer` Calibration & `3D CNN` Dominance

- **17-Site `ABIDE-I` Unseen-Site LOSO (`n = 1,101`):**
  - End-to-End `3D ResNet18` / `3D DenseNet121`: `0.609` / `0.638` (`IXI η² = 0.684–0.744`)
  - Raw All-43: `0.685` | Harmonized IQMs (`ComBat`/`CovBat`/`BW-OT`/`W-BLR`): `0.652–0.687`
  - **Zero-shot 17-weight `Q_abs`: `0.760` (`IXI η² = 0.106`)** | **`Dual-Index (Q_abs + Q_rel)`: `0.768` (#1 overall!)**
- **Non-Circular Physical Calibration to `FastSurfer` (`n = 30`):**
  - Zero-shot `Q_abs ↔ FreeSurfer Euler`: **`ρ = +0.823`**; paired `ΔQ_abs ↔ ΔCortical Thickness (%)`: **`ρ = +0.880`**
  - **Rule of thumb:** Every **10-point drop in `Q_abs`** $\approx$ **`-1.48%` artificial cortical thinning** and **`-36.9` surface Euler defects**.

::: notes
Emphasize non-circularity: Q_abs was trained strictly on real ABIDE-I scans, never saw MR-ART, IXI, FastSurfer, or ghibli synthetic scans, yet beats 17-site 3D CNNs and calibrates tightly to FastSurfer cortical thinning and Euler defects.
:::

---

# Act 4: Operational Closure — Small-$N$, Multimodal, Replay & Gating (`10g`)

![6-Panel Gap-Closure & Zero-Disk Replay Audit](../benchmark_output/10g_narrative_gap_closure/fig1_narrative_gap_closure.png)

::: notes
Walk through the 6 closing validations (10g): (A) 10/11 artifact response direction parity between real and synthesized-from-T1w modalities; (B) 20/20 (100%) SHA-256 bit-exact zero-disk replay across all 5 modalities (64,428x extrapolated compression); (C) Q_rel_pct hits AUC 0.975-0.990 at n=8-12 scans/site and survives 10-30% contamination; (D) Dual-Index generalizes to 405 real SRPBS BOLD runs (Q_abs LOSO 0.880, whole-site 0.892 vs ComBat 0.507) and SPINS DWI (1.000 dropout/.bvec flip); (E) Q_abs N_sites elbow at 3-4 sites, plateau at 10-12; (F) Downstream closure: Q_abs gating cuts FastSurfer cortical thinning bias 2.2x, Euler defects 6.2x, and SynthSeg pseudo-atrophy 3.0x.
:::

---

# Using `ghibli` Directly on Any BIDS Dataset (`ghibli qc-index`)

A **standard BIDS directory is sufficient**—scanner fingerprints auto-resolve from BIDS JSON sidecars and covariates auto-join from `participants.tsv`:

```bash
# End-to-end dual-index QC directly from a BIDS dataset
uv run ghibli qc-index \
  --bids-dir /path/to/bids \
  --covar-cols age,sex \
  --q-abs-thresh 50 --q-rel-pct-thresh 10 \
  --out qc_out/quality_scores.tsv \
  --out-components qc_out/quality_zscores.tsv \
  --plot-out qc_out/quality_quadrants.png
```

- **Outputs:** `q_abs`, `z_abs`, `q_rel_pct`, `z_rel`, `quadrant`, `top3_culprits`, per-IQM site-residualized Z-scores, and 4-quadrant scatter plot.
- **Built-in single-scan Python API:** `load_default_t1w_q_abs_model().predict_q_abs(df)`

::: notes
Show how little friction exists for end users: one BIDS command yields single-scan usability, local-scanner anomaly percentiles, diagnostic top-3 IQM culprits, and a ready-to-share quadrant plot.
:::

---

# Future Direction: Federated Deployment (`QC-Studio` + `Nipoppy` + `FedBioMed`)

`(Q_abs / B_abs)` + `(Q_rel / B_rel)` maps naturally onto federated neuroimaging consortia with **zero raw scans or subject rows leaving any site**:

| Layer | Local `Nipoppy` / `QC-Studio` Node | Central `FedBioMed` Aggregator | Why It Fits |
| :--- | :--- | :--- | :--- |
| **`Q_rel` / `B_rel`** | Fits covariate Ridge + Ledoit-Wolf $\hat{\mathbf{\Omega}}_s$ locally (`n ≥ 8–15`) | **0 rounds** (nothing shared) | Instant local outlier triage & `top3_culprits` on each site's scanner norm |
| **`Q_abs` (QC) & `B_abs` (e.g., Brain-Age)** | Sends only aggregate site moments (`n_s, sum_x, sum_x2, XᵀX, Xᵀy`) or 1-layer gradients | Builds exact $\mathbf{\Sigma}_{\text{site}}$ (`~17×17`) & broadcasts `~2 KB` linear weights | Strictly convex, CPU-only, bit-identical to pooled training (`fit_federated_b_abs`, `< 1e-6`) |
| **Consortium Gatekeeping** | Scores scans locally on Day 1 (even at `n = 1`) | Monitors per-site aggregate `Q_abs` mean | Flags **whole-site coil/protocol failures** before federated pooling; `ghibli` supplies cold-start training & pipeline stress-tests |

::: notes
Position this as the follow-up roadmap connecting ghibli into QC-Studio, Nipoppy, and FedBioMed (beyond the initial methods paper): Q_rel runs 100% locally in 0 rounds; Q_abs/B_abs is a tiny convex ~2 KB linear model trained from aggregate sufficient statistics with zero subject-level data leaving hospital firewalls; and B_abs generalizes cleanly to biomarkers like Brain-Age (see Supplemental Slide S15).
:::

---

# Summary & Key Takeaways

1. **Stress-Test First (`Act 1`):** Native 5-modality artifacts (plus missing-modality synthesis from `T1w`), `20/20` SHA-256 bit-exact replay (`64,428×`), and `22×–110×` faster blind IQMs grounded in `MRIQC 24.0.2`, `QSIPrep`, `FastSurfer`, and `fMRIPrep + XCP-D`.
2. **Respect Multi-Site Physics (`Act 2`):** Hardware variance (`4×–12×` retest SD) causes `74%–100%` raw clean FPR collapse across unseen scanners.
3. **Audit Recoverable Signal (`Act 3`):** `Longitudinal Quantile + BW-OT` breaks the site-vs-identity Pareto frontier, while lesion-masked QC protects pathology where `SynthSeg --qc` and image-space `3D U-Net` (`96%` stroke / `62%` WMH erasure) fail.
4. **Deploy Dual-Index QC (`Act 4`):** `ghibli qc-index` pairs single-scan `Q_abs` (beats 17-site `3D CNNs` `0.760` vs. `0.609–0.638`; catches whole-site failure `0.820–0.892`) with local `Q_rel_pct` (`0.940–0.990`) and longitudinal `ΔQ_abs` (`0.840–0.877`).
5. **Ready for Federated Consortia:** Exact sufficient-statistics `Q_abs` / `B_abs` primitives prepare `QC-Studio` + `Nipoppy` + `FedBioMed` follow-up deployment.

::: notes
Tie the four acts back to qc-studio, highlight that all Priority 2 tracks (2A, 2B, 2C, 2D) are complete and verified across >4,500 real scans, and invite questions (with complete backup slides S1-S15 ready below).
:::

---

# Supplemental / Backup Slides: Complete Experimental Audit

Every individual benchmark (`01` through `11c`) across **Stages 1–4** and **Priority 2 Tracks 2A–2D** is summarized with its figure on slides **`S1`–`S15`** below for Q&A or modular talk assembly:

- **`S1`–`S5` (Act 1 & Act 2):** `Motion3D` calibration (`02`), `SPINS` DWI vs. `QSIPrep` (`04e`), Mode B `W-BLR` transfer (`04f`), 4-modality MCMC `SHASH HBR` (`04g`), and cross-cohort `TSTR` + `MRIQC 24.0.2` audit (`06`).
- **`S6`–`S11` (Act 3 Biological & Real Cohorts):** Stage 3B diffeomorphic atrophy & covariates (`07`), Stage 3A 8-cohort lesion audit & mirror twins (`08a`/`08b`), 5-scanner `WMH 2017` masking (`08c`), `IXI` lifespan (`09a`), `OASIS-2` longitudinal AD (`09b`), and `ABIDE-I` 17-site scaling (`09c`).
- **`S12`–`S17` (Track 2C GPU Deep Learning, `BW-OT` Scrutiny, `DS030` External QC & Federated `B_abs`):** MONAI `3D CNN` QC (`11a`), `3D U-Net` image harmonization (`11b`), genuine `MU-Diff` lesion synthesis (`11c`), federated `B_abs` Brain-Age velocity (`10h`), `BW-OT` ablation/Type-I/longitudinal official audit (`11d`), and `DS030` external zero-shot QC validation (`11e`).

::: notes
Divider slide for backup material during Q&A.
:::

---

# S1 (Stage 1B): Empirical `Motion3D` Dose-Response Calibration (`02`)

![Stage 1B Motion3D Dose-Response Calibration vs. MR-ART Score 2/3 Targets](../benchmark_output/02_motion_calibration/fig1_dose_response_vs_mrart.png)

- `n = 25` clean `MR-ART` Score 1 subjects × 8 CRN-coupled severities (`200` scans): cubic B-spline PE-aligned `4.4·s^2.25` deg / `3.5·s^2.25` mm crosses Score 2 at `s* = 0.464` and Score 3 at `s* = 0.753` (`7/7` primary IQMs retain sub-Score-2 headroom, within-subject `ρ = 0.91–1.00`).
- Out-of-subject `MR-ART` classifier transfer advances smoothly (`E[Score]: 1.29 → 1.57 → 1.87 → 2.60 → 2.96 → 3.00`), with unrestricted `amplitude_scale` / `degrees` / `translation` overrides for extreme regimes.

::: notes
Backup slide for Stage 1B motion calibration details and unrestricted physical override API.
:::

---

# S2 (Stage 2F): Blind DWI Alignment vs. `QSIPrep 1.0.1 + FSL eddy` (`04e`)

![SPINS Traveling-Subject DWI Alignment vs. Containerized QSIPrep 1.0.1 and FSL eddy](../benchmark_output/04e_spins_qsiprep_dwi_alignment/fig1_spins_qsiprep_dwi_alignment.png)

- `30/30` `SPINS` traveling-subject DWI scans (6 scanners, 2 vendors, 3 hardware upgrades) + `165` `ON-Harmony` scans: naive air-background `raw_b0_snr` inverts across GE air masking (`ρ = -0.461`).
- Vendor-invariant within-brain **`b0_tsnr`** (`ρ = +0.889` vs. `eddy_qc`) and Veraart MP-PCA **`mppca_b0_snr`** achieve **`3/3` positive real upgrade parity**; `gradient_table_ratio` detects **`100%` (`12/12`)** flipped `.bvec` axes (`1.000` intact vs. `1.72–1.95` flipped).

::: notes
Backup slide for DWI IQM validation against full containerized QSIPrep 1.0.1 + FSL eddy.
:::

---

# S3 (Stage 2G): `PCNtoolkit` Mode B Unseen-Site Normative Transfer (`04f`)

![PCNtoolkit Mode B Unseen-Site Transfer and Clinical n_cal Calibration Curve](../benchmark_output/04f_pcntoolkit_mode_b_transfer/fig1_pcntoolkit_mode_b_transfer.png)

- Fitting `W-BLR` on clean reference scans and running `BLR.transfer` per unseen scanner cuts real unseen-scanner clean FPR (`24` scanners) to `8.5%–17.0%` and holds `Macro-F1 = 0.803` under extreme `20%–89%` prevalence shift.
- Clinical calibration curve plateaus rapidly at just **`n_cal = 4–5` clean local scans** per unseen hospital scanner.

::: notes
Backup slide for Mode B unseen-site normative adaptation and prevalence-shift stress tests.
:::

---

# S4 (Stage 2E/HBR): 4-Modality MCMC `SHASH HBR` vs. `W-BLR` / `ComBat` / `CovBat` (`04g`)

![4-Modality MCMC SHASH HBR vs. W-BLR, ComBat, and CovBat Harmonization](../benchmark_output/04g_pcntoolkit_hbr_comparison/fig1_shash_hbr_vs_wblr_combat_covbat.png)

- Full hierarchical Bayesian **`SHASH HBR`** achieves **`0.0%` Shapiro-Wilk non-Gaussianity** on `ON-Harmony` `T1w` and `BOLD`, reduces `T2w`/`BOLD` nonlinear `RF Site AUC` (`0.662` / `0.517`), and lifts strict-OOS confounded `defect_burden R²` by **`+0.244`** via hierarchical partial pooling.
- On 17-site `ABIDE-I` (`n = 1,101`), `SHASH HBR` yields the lowest pooled `RF Site AUC` (`0.815`) and lowest residual skewness (`0.108`, `9.5×` drop).

::: notes
Backup slide for full MCMC SHASH Hierarchical Bayesian Regression results across all 4 modalities.
:::

---

# S5 (Stage 2I): Cross-Cohort `TSTR`, Low-Label Augmentation & Official `MRIQC 24.0.2` (`06`)

![Cross-Cohort TSTR on Real MR-ART, Low-Label Augmentation, and Official MRIQC 24.0.2 Audit](../benchmark_output/06_tstr_mriqc_realism/fig1_tstr_mriqc_and_realism.png)

- **Zero-Shot Cross-Cohort `TSTR` (`ON-Harmony + ghibli → ALL 436 Real MR-ART`):** Reaches **`Macro-F1 = 0.765`, `QWK = 0.866`, `AUC = 0.954`** (`99.0%` of full-real `TRTR` ceiling) with zero real `MR-ART` labels; 4D `TSTR` transfers zero-shot to `405` real `SRPBS` BOLD (`AUC = 0.820`) and `30` real `SPINS` DWI (`ρ = +0.659`).
- **Zero Self-Grading:** Official containerized `MRIQC 24.0.2` confirms exact **`ρ = ±1.000`** monotonicity across all primary synthetic `T1w` and `BOLD` ramps (`0.241 σ` / `0.422 σ` Wasserstein overlap with real `MR-ART`).

::: notes
Backup slide demonstrating synthetic training utility (TSTR) and external MRIQC 24.0.2 monotonicity.
:::

---

# S6 (Stage 3B): Diffeomorphic Atrophy, Covariates & Motion Pseudo-Atrophy (`07`)

![Stage 3B Diffeomorphic Atrophy, Confounded Covariate Preservation, and Reuter Motion Pseudo-Atrophy](../benchmark_output/07_stage3b_atrophy_covariates/fig1_stage3b_atrophy_and_covariates.png)

- `BIOLOGICAL_PRE` Monro-Kellie diffeomorphic atrophy preserves ICV (`|ΔICV| ≤ 0.58%`, `min det(J) = 0.229 > 0`, target-vs-realized `r = 0.9998`) with **zero `LR` QC FPR inflation** and bit-exact `ghibli replay`.
- Under 6-site sex confounding, unconditioned `ComBat` erases `50%` of biological Sex ICV `d` (`CovBat Age+Sex` restores `d = 1.785` and cuts site `η²` `16×`); blind `ghibli` IQMs cleanly separate real atrophy from Reuter et al. (2015) motion pseudo-atrophy (`AUC = 0.992 LR`).

::: notes
Backup slide for Stage 3B BIOLOGICAL_PRE diffeomorphic atrophy and biological covariate grounding.
:::

---

# S7 (Stage 3A): 8-Cohort Real Lesion Physics & Full-Circle Lesion-Masked QC (`08a` / `08b`)

![Stage 3A Multi-Pathology Non-Monotone Lesion Physics and Lesion-Masked QC Mirror Twins](../benchmark_output/08b_stage3a_full_circle/fig1_stage3a_full_circle.png)

- Empirically anchored across **8 real clinical lesion cohorts (`275` masked multi-contrast patients + `530` whole-head scans)**: `WMH 2017`, `MSLesSeg`, `ds007045` GBM, `ds001226` BTC, `EPISURG`, `ds004884` `ARC` stroke, and `ds004199` Bonn FCD.
- Non-monotone cross-contrast priors (`T1w` hypointense/isointense vs. `FLAIR`/`T2w` hyperintense) + diffeomorphic tumor mass effect (`min det(J) = 0.180`) + lesion-masked IQMs (`exclude_mask`) slash artifact-free pathology FPR (`80 cm³` tumor `41.7% → 8.3%`, `105 cm³` stroke `25.0% → 0.0%`).

::: notes
Backup slide for Stage 3A multi-pathology lesion synthesis and lesion-masked QC validation.
:::

---

# S8 (Stage 3A): Real 5-Scanner `WMH 2017` Transfer & Selection-Bias Audit (`08c`)

![Real 5-Scanner WMH 2017 Lesion-Masked QC Selection Bias and MRIQC 24.0.2 Verification](../benchmark_output/08c_stage3a_wmh_5scanner/fig2_wmh_5scanner_lesion_masking_and_mriqc.png)

- Across all `170` patients from 5 clinical scanners (including unseen `GE 1.5T` and `Philips PET/MR`), Mode B `W-BLR` cuts unseen `GE 1.5T` Raw FPR from `70%–100% → 10%–30%` (verified `0` crashes in official `MRIQC 24.0.2` across `20/20` unseen scans).
- Lesion masking (`exclude_mask`) cuts real 5-scanner `wblr_prob_LR` lesion-volume selection bias **`21%`** (`0.326 → 0.256`) and 6-site simulated WMH selection bias **`2.4×`** (`-6.47% → -2.73%`).

::: notes
Backup slide for real 5-scanner WMH 2017 generalization and clinical selection-bias mitigation.
:::

---

# S9 (Stage 4A): `IXI` Lifespan Aging & Covariate-Conditioned QC (`09a`)

![IXI Lifespan Aging (n=563, Ages 20-86, 3 Vendors) Harmonization and Age-Conditioned QC](../benchmark_output/09a_stage4_ixi_lifespan_covariates/fig1_ixi_lifespan_and_harmonization.png)

- Across `n = 563` healthy `IXI` adults (ages `20–86`, 3 hospital vendors), `CovBat (Age + Sex)` drops volumetric `OOS RF Site AUC` to `0.550` while preserving lifespan aging (`Age ↔ GM_frac r = -0.817`) and Sex ICV dimorphism.
- Unconditioned QC exhibits severe healthy-aging FPR drift (`ρ = +0.500`), completely eliminated by age-conditioned Mode B `W-BLR` (`ρ = +0.033`).

::: notes
Backup slide for IXI lifespan aging and age-conditioned normative QC.
:::

---

# S10 (Stage 4B): `OASIS-2` Longitudinal AD Atrophy & Staggered Upgrade (`09b`)

![OASIS-2 Longitudinal AD Atrophy (373 Sessions) and Staggered Upgrade Motion Recovery](../benchmark_output/09b_stage4_oasis2_longitudinal_atrophy/fig1_oasis2_longitudinal_and_qc.png)

- Across `373` `OASIS-2` sessions (`150` CN/AD subjects + `60` retest pairs), blind `ghibli` `BPF` tracks official `nWBV` (`ρ = 0.894`, scan-rescan `ICC = 0.92–0.99`), and longitudinal `ΔBPF` separates AD vs. CN (`d = -0.735`, `AUC = 0.696`, beating official `nWBV 0.606`).
- Under a staggered real-`OASIS-2` scanner upgrade + injected follow-up motion, blind `QC-Gated CovBat + Year` catches motion at **`AUC = 0.995`** and **halves atrophy slope MAE** (`0.00193 → 0.00101 /yr`).

::: notes
Backup slide for OASIS-2 longitudinal Alzheimer's atrophy and staggered hardware-upgrade recovery.
:::

---

# S11 (Stage 4C): `ABIDE-I` 17-Site Scaling & `Expanded-31` Lift (`09c`)

![ABIDE-I 17-Site Scaling (n=1,101), Expanded-31 New-IQM Lift, and Cross-Site LOSO QC](../benchmark_output/09c_stage4_abide1_multisite_qc_and_tstr/fig1_abide1_multisite_qc_and_tstr.png)

- Across all `1,101` `ABIDE-I` scans (17 sites, Esteban et al. 2017 human ratings), adding the 12 new blind IQMs (**`Expanded-31`**) lifts `HGB` LOSO AUC `0.762 → 0.788` (`PR-AUC 0.604 → 0.680`), achieves top unseen-hospital mean per-site AUC (`0.753` vs. Official `MRIQC 0.728`), and ranks new `rpve_wm` #3 univariately (`AUC = 0.740`).
- Adapting single-scanner `MR-ART` via Mode B `W-BLR` (`n_cal = 5`, zero `ABIDE-I` fail labels) reaches `0.798` pooled / `0.745` per-site.

::: notes
Backup slide for 17-site ABIDE-I scaling and Expanded-31 blind IQM gains over Official MRIQC.
:::

---

# S12 (Track 2C-1): End-to-End MONAI `3D CNN` Automated MRI QC (`11a`)

![Track 2C-1 End-to-End MONAI 3D ResNet18 and DenseNet121 Automated MRI QC Benchmark](../benchmark_output/11a_priority2c_3d_cnn_qc/fig1_3d_cnn_qc_benchmark.png)

- **Exp 1 (`MR-ART n = 436`):** Within-site parity (`DenseNet121 QWK = 0.877`, `ResNet18 0.859` vs. `ghibli 0.869`).
- **Exp 2 (Zero-Shot Transfer):** Catastrophic collapse on 17-site `ABIDE-I` (`0.414 / 0.453`, `83%–85%` clean FPR) and `Stage 3A` clinical lesions (`88.9%` resection, `77.8%` tumor FPR).
- **Exp 3–4 (`ABIDE-I` 17-Site CV & `ghibli` 3D CNN `TSTR`):** Multi-site 3D CNNs achieve only `0.609 / 0.638` unseen-site AUC (`IXI η² 0.684–0.744`), decisively beaten by 17-weight convex **`Q_abs` (`0.760`, `η² 0.106`)** and **`Dual-Index` (`0.768`)**; `ghibli` 240-scan domain-randomized `3D ResNet18 TSTR` (`MR-ART 1v3 = 0.786`) beats `ABIDE`-trained `ResNet18` (`0.695`) but still trails physics-IQM `TSTR` (`0.954`).

::: notes
Backup slide for Track 2C-1 MONAI 3D CNN automated QC benchmark (8,688 s on RTX 5080).
:::

---

# S13 (Track 2C-2): GPU `3D Residual U-Net` Image Harmonization & Lesion Erasure (`11b`)

![Track 2C-2 GPU 3D Residual U-Net Image Harmonization, Official SynthSeg 2.0, and Lesion Erasure Audit](../benchmark_output/11b_priority2c_image_harmonization/fig1_image_harmonization_audit.png)

- Trained on `80` rigidly co-registered `ON-Harmony` traveling-subject pairs (`45` epochs, `96³` patches) + `100/100` official `SynthSeg 2.0` runs: `3D U-Net` degrades `Q_abs` (`75.6 → 46.7`) and SSIM (`0.870 → 0.640`), fails to improve `SynthSeg` 99-ROI volume CV (`1.018% Raw → 1.024% UNet3D` vs. **`0.489%` feature-space `BW-OT`**), and worsens unseen `IXI` `cnr η²` (`0.191 → 0.644`).
- **Zero-Shot Clinical Lesion Erasure:** Erases **`96.2%` of chronic `ARC` stroke CNR (`2.805 → 0.094`)** and **`61.7%` of `WMH 2017` CNR (`1.042 → 0.338`)** while global `SynthSeg` cortex drift looks deceptively tiny (`0.19%–0.36%`).

::: notes
Backup slide for Track 2C-2 3D Residual U-Net image-space harmonization audit and clinical lesion erasure.
:::

---

# S14 (Track 2C-3): Genuine `MU-Diff` Diffusion-GAN vs. `ghibli` 3D Physics (`11c`)

![Track 2C-3 Genuine MU-Diff Multi-Contrast Adversarial Diffusion vs. ghibli Zero-Training 3D Physics](../benchmark_output/11c_priority2c_mudiff_lesion_baseline/fig1_mudiff_vs_ghibli_lesions.png)

- Genuine `MU-Diff` (`NCSNpp + NCSNpp_adaptive + Discriminator_large`, `41.87M` G params, `26.9–39.8 min` RTX 5080) wins in-domain whole-brain SSIM (`0.858` GBM / `0.834` WMH).
- Zero-training **`ghibli` 3D Physics (`0 s` GPU, `0.91–1.59 s` CPU, single `T1w` + mask, bit-exact replay)** beats 3-contrast `MU-Diff` by **`+4.08 dB` within-tumor PSNR (`17.41` vs. `13.33 dB`)** and halves tumor-contrast error (`1.58` vs. real `1.44`, `MU-Diff 1.19`), avoids `MU-Diff`'s complete zero-shot `GBM → WMH` lesion erasure (`Ratio/WM 1.000`, `9.72 dB`), and beats even in-domain `T1w`-only `MU-Diff` on `Singapore`/`Utrecht` WMH contrast (`1.50–1.55` vs. `1.10–1.21`).

::: notes
Backup slide for Track 2C-3 MU-Diff vs. ghibli zero-training 3D physics multi-contrast lesion synthesis.
:::

---

# S15 (Federated Follow-Up): Longitudinal `B_abs` Brain-Age Velocity & Exact Federated Equivalence (`10h`)

- **Generalizing `(Q_abs, Q_rel)` to Continuous Biomarkers (`ScannerInvariantRegressor` / `B_abs`):**
  - Exact same convex between-site covariance penalty ($\mathbf{w}^\top\mathbf{\Sigma}_{\text{site}}\mathbf{w}$) applied to continuous clinical targets (e.g., Brain-Age from multi-site `SynthSeg` ROIs) with **exact sufficient-statistics federated fitting** (`compute_site_moments` → `aggregate_federated_moments` → `fit_federated_b_abs`, bit-identical to pooled `< 1e-6`, zero subject rows shared!).
- **Zero-Shot Longitudinal Proof (`IXI n = 60` 3 Vendors → Unseen `OASIS-2 n = 105` CN/AD):**
  - Baseline Brain-Age Gap (`BAG_abs`) separates AD vs. CN at **`Cohen's d = +0.835`** with zero `OASIS-2` training scans.
  - Longitudinal Brain-Age velocity (`predict_velocity`): healthy controls age at **`1.003` brain-years/year** while AD patients progress **`41%` faster (`1.413` brain-years/year, `d = +0.382`)**.

::: notes
Backup slide for the federated B_abs generalization supporting the follow-up QC-Studio + Nipoppy + FedBioMed paper.
:::

---

# S16 (`BW-OT` Scrutiny): Ablation, Small-$N$ Regime, Type-I Error & Official `longCombat` (`11d`)

![BW-OT Component Ablation, Small-N Sweep, Null Type-I Error/Power, and Official Longitudinal Verification](../benchmark_output/11d_official_harmonization_and_bwot_audit/fig2_bwot_ablation_type1_and_longitudinal.png)

- **Component Ablation (`Sim BOLD/DWI n = 72`, ~`9` train scans/site):** Official R `CovBat` collapses (`R² = -2.31 / -4.32`), unregularized `BW-OT` explodes (`-246.6 / -102.0`), LW-only fails (`-0.04 / -0.30`), whereas **Double-Shrinkage `BW-OT` achieves `+0.867 / +0.844`** (beating official `ComBat +0.701 / +0.467`). Small-$N$ sweep confirms: use pure `BW-OT` for $n_{\text{site}} < 25$ and `Shrink-Quantile + BW-OT` for $n_{\text{site}} \ge 25$.
- **Nominal Type-I Error & `+10–12%` Higher Power (`75/25` Confounding, 30 MC reps):** `BW-OT` (`FPR 0.018`, `Power 0.502`) and `Shrink-Quantile + BW-OT` (`0.018`, `0.484`) strictly control null false positives (`< 0.05`, vs. `Raw 0.364`) while outperforming official `ComBat`/`CovBat`/`ComBatLS` power (`0.380–0.396`).
- **Official Longitudinal Dominance:** `Longitudinal Shrink-Quantile + BW-OT` beats official `longCombat` REML & `ComBatFamily::long_combat` on both `ON-Harmony` axes (`RF 0.735, 1-NN 58.8%` vs. `0.793, 52.1%`) and cuts nested `OASIS-2` (`subject ⊂ site`) AD atrophy slope MAE **`2.05×`** (`0.00288` vs. `0.00591`).

::: notes
Backup slide for the full statistical scrutiny of BW-OT: double-shrinkage component ablation, small-N regime guide, Monte Carlo null Type-I error and statistical power under unbalanced site-group confounding, and crossed + nested longitudinal verification against official R longCombat.
:::

---

# S17 (Act 4 External): Zero-Shot Human-Rated QC on `OpenNeuro DS030` (`n = 265`, `11e`)

![OpenNeuro DS030 External Zero-Shot Clinical QC Validation vs Official MRIQC](../benchmark_output/11e_ds030_external_qc_validation/fig1_ds030_external_qc_validation.png)

- **Blind `ghibli` IQMs Beat Official `MRIQC` Zero-Shot (`ABIDE-I → DS030`, `n = 265`, 2 UCLA 3T Trio scanners, independent rater):** `ghibli All-43 LR` achieves **`AUC = 0.820 [0.748, 0.891]`** (Exclude vs. Accept), **`0.782`** (Exclude vs. All), and **`0.695`** (Ghosting)—outperforming Official `MRIQC` (`RF 0.756 / 0.752 / 0.672`; `LR 0.693 / 0.695 / 0.610`) at ~`22×` speed.
- **Frozen `Q_abs` & `Dual-Index` Monotonic Calibration & Honest Tier-1/Tier-2 Trade-Off:** Frozen single-scan `Q_abs` orders unseen human grades cleanly (`Exclude 82.9 < Doubtful 89.2 < Accept 90.1`; `AUC 0.709`, `Dual-Index 0.726` with **`3×` lower `BMC/CCN` scanner `η²` `0.0041` vs. `MRIQC RF 0.0122`**), while `DS030`'s homogeneous Siemens-Trio air ghosting illustrates why `Q_abs` omits Tier-2 background metrics to stay cross-vendor invariant and pairs with `Q_rel_pct` locally.
- **ABIDE-I Paired Bootstrap CI:** `Q_abs LOSO = 0.7604 [0.7283, 0.7909]` vs. `Raw-43 0.7208 [0.6901, 0.7515]` (`p = 0.006`).

::: notes
Backup slide showing completely external out-of-cohort human-rated QC validation on OpenNeuro DS030 (Esteban et al., 2017 held-out set) plus paired 1,000-bootstrap 95% CIs on ABIDE-I LOSO.
:::
