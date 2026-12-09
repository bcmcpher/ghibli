---
title: "GHIBLI: From Stress-Testing MRI QC to Scanner-Invariant Quality Assessment"
subtitle: "Generative Harmonization & Imaging Benchmark Library for IQMs"
author: "QC-Studio / GHIBLI Team"
date: "2026"
---

# The Starting Problem: Stress-Testing MRI QC Without Ground Truth

- **Origin:** We needed to stress-test `qc-studio` (and MRI QA pipelines) across realistic failure modes.
- **The Data Bottleneck:**
  - Real cohorts rarely include **continuously graded, known artifact doses**.
  - When real artifacts exist (e.g., `MR-ART`), they come from **one scanner and one modality** (`T1w`).
  - Manual QC labels are scarce, noisy, and inconsistent across studies.
- **Goal:** Start from clean scans, inject **physically grounded, known artifact doses**, and test whether blind IQMs and QA pipelines actually behave the way we assume.

::: notes
Start with the practical origin story: this entire project grew out of needing reliable stress tests for qc-studio when real datasets lacked controlled, graded artifacts across modalities.
:::

---

# Act 1: Native Multimodal Artifacts + Synthesis from as Little as `T1w`

- **Flexible Multimodal Ingestion:** `ghibli` natively loads and corrupts real `T1w`, `T2w`, `FLAIR`, `4D BOLD`, and `4D DWI` scans whenever present—and can synthesize any missing modalities **from as little as a clean `T1w` scan** so multi-site cohorts lacking `BOLD`/`DWI` never block QA testing.
- **17 Causally Ordered Physical Artifacts** (`s ∈ [0, 1]`, Common Random Numbers):
  - *Spatial / 4D:* `motion_4d`, `eddy_currents_dwi`, `dwi_slice_dropout`, `epi_susceptibility`, `susceptibility_metal`, `anisotropy`
  - *K-Space:* PE-aligned `motion_3d` (cubic B-spline, calibrated to `MR-ART`), `ghosting_3d`, `nyquist_n2_ghost`, `wrap_around`, `gibbs_ringing`, `rf_spike`
  - *Bias / Noise / Post:* `bias_field`, `rician_noise` (multi-coil NC-$\chi$), `temporal_drift`, `fov_cropping`, `defacing_damage`
- **Zero-Disk Reproducibility:** Every simulated scan logs a compact `recipe.json` for bit-exact `ghibli replay`.

::: notes
Highlight that ghibli natively corrupts real T1w, T2w, FLAIR, BOLD, and DWI scans whenever a dataset includes them, while deterministic physics transformations also let any lab synthesize missing modalities from as little as a clean T1w scan—with bit-exact zero-disk replay via recipe.json.
:::

---

# Act 1: Visual & Dose-Response Calibration to Real Clinical Motion (`MR-ART`)

![Real Clinical Motion vs. ghibli PE-Aligned Motion3D](../benchmark_output/06_tstr_mriqc_realism/fig2_real_vs_ghibli_visual_strip.png)

::: notes
Matched subject sub-000103 from MR-ART (top: real Score 1/2/3 instructed head nods) vs. ghibli PE-aligned Motion3D (bottom: s=0.00, 0.46, 0.75) in both standard anatomical view and 10x background-boosted air-ghosting view. Within-subject monotonicity rho = 0.91-1.00 across 7 primary IQMs.
:::

---

# Act 1: Fast Blind IQMs vs. Official `MRIQC 24.0.2` (Version Drift Exposed)

![Uniform Official MRIQC 24.0.2 Cross-Cohort Audit](../benchmark_output/10b_priority2a_uniform_mriqc24/fig1_uniform_mriqc24_audit.png)

- **Speedup (`68/68` uniform scans):** `ghibli` runs **21.7× faster** on `T1w` (`5.55s` vs `120.4s`) and **59.5× faster** on `BOLD` (`2.13s` vs `126.6s`).
- **Strong Parity:** Pooled `T1w` `wm2max ρ = 0.951`, `cjv 0.883`, `cnr 0.814`; `SPINS` 6-scanner BOLD median **`|ρ| = 0.886`** (`SRPBS n=405`: `dvars_std 0.947`, `gcor 0.962`).
- **Version Drift Caught on `ABIDE-I` (`0.9.x → 24.0.2`):** `fber` **flipped sign (`ρ = -0.644`)**, `qi_1` collapsed to `0.0` for all `62/62` `T1w` scans, and `cjv`/`cnr`/`snr` medians shifted ~2×.

::: notes
Uniformly running the exact same MRIQC 24.0.2 container across ABIDE-I, IXI, OASIS-2, and SPINS revealed dramatic drift inside MRIQC itself between 0.9.x (Esteban 2017) and 24.0.2, while confirming ghibli's 22-60x speedup and strong cross-cohort parity.
:::

---

# Act 1: Downstream Morphometric Realism on `FastSurfer` GPU (`30/30` Scans)

![FastSurfer GPU Cortical Thinning and FreeSurfer Surface Euler Parity](../benchmark_output/10d_priority2a_fastsurfer_audit/fig1_fastsurfer_audit.png)

- **Reuter et al. (2015) Thinning & Surface Topology Parity (`Real Score 3` vs. `ghibli s = 0.75`):**
  - Mean cortical thickness: **`-5.46%` (`-0.141 mm`)** vs. **`-6.66%` (`-0.171 mm`)**
  - Cortex volume: **`-11.80%`** vs. **`-13.98%`** (3×–6× worse than `SynthSeg 2.0`!)
  - FreeSurfer **Euler number Δ:** **`-103.8`** vs. **`-99.5`** holes (**matching within 4%!**)
- **110× Faster Euler Proxy:** 5.5s blind `ghibli_cat_ncr` matches 10-minute FreeSurfer `Euler` on real motion (`AUC = 0.972 / 1.000` vs `0.958 / 1.000`).

::: notes
Independent third-party FastSurfer GPU + recon-surf runs across 6 matched MR-ART subjects (30 total reconstructions) confirm that ghibli Motion3D reproduces not only global cortical thinning and Euler defects within 4%, but even the exact lobar pattern (temporal thins most, occipital paradoxically thickens).
:::

---

# Act 2: Hitting the Multi-Site Wall (`PPMI` / `ADNI` / `ENIGMA` / `ABIDE`)

- Once IQMs worked within a single scanner, real consortia immediately exposed a much larger problem: **scanner & vendor effects dwarf artifact signals**.
- **Empirical Grounding (`1,230` Traveling-Subject Scans: `ON-Harmony`, `SRPBS`, `SPINS`):**
  - Hardware-tied IQMs vary **4×–12×** more across scanners than across scan-rescan repeats (`Site η² = 0.65–0.98`).
  - Session-dominated IQMs (`fd_mean`, `dvars_std`, `raw_num_bad_slices`) stay at `0.7×–1.5×`.
- **Catastrophic Raw Unseen-Scanner QC Collapse:**
  - Deploying a real `MR-ART` Prisma classifier raw onto 26 unseen real scanners yields **`73.9%` (`ON-Harmony`), `80.2%` (`SRPBS`), and `100.0%` (`SPINS`) clean false-positive rates!**

::: notes
This was the pivotal second turn in developing ghibli: real users work on multi-site cohorts like PPMI, ADNI, ENIGMA, and ABIDE where raw single-scanner QC classifiers fail catastrophically.
:::

---

# Act 2: Mirror Twins — Grounding Multi-Site Physics in `ghibli`

![Full-Circle Real vs Simulated Multi-Site Mirror Twins](../benchmark_output/05_full_circle_mirror_twins/fig1_full_circle_mirror_twins.png)

- Grounded `configs/sites_catalog.yaml` with **6 empirically calibrated scanner profiles** + **3 real hardware upgrades** (`Trio → Prisma`, `MR750 → Prisma`, `HDxt → Prisma`).
- **DWI Upgrade Parity (`QSIPrep 1.0.1 + FSL eddy`, `SPINS` `30/30`):** Background-free `b0_tsnr` (`ρ = +0.889`) & `mppca_b0_snr` achieve `3/3` upgrade parity; `gradient_table_ratio` catches `100%` (`12/12`) flipped `.bvec` axes.
- **Zero-Shot Cross-Cohort `TSTR`:** 60 clean `ON-Harmony` scans + `ghibli` artifacts transfer zero-shot to ALL `436` real `MR-ART` scans at **`QWK = 0.866 / AUC = 0.954`** (`99.0%` of full-real ceiling).

::: notes
Pairing every real multi-site audit with a simulated mirror twin proves that ghibli reproduces empirical multi-site variance and enables realistic cross-site transfer testing.
:::

---

# Act 3: Exploring Harmonization — And The "Recoverable Signal" Trap

- **Natural Next Step:** Apply `ComBat` / `CovBat` (plus modern distributional, optimal-transport, normative, and neural methods) to remove multi-site effects.
- **The Subtle Trap We Discovered:** Checking whether site disappears (`RF Site AUC → 0.50`) is **dangerously insufficient**:
  1. Small-$N$ `CovBat` collapses out-of-sample (`Sim BOLD R² = -3.86`, `DWI = -3.52`).
  2. Unconditioned `ComBat` erases **50% of biological Sex ICV effect** under site confounding.
  3. Bottlenecked neural harmonizers (`Adv-cVAE`) **compress non-covariate residual variance**, artificially inflating `Age R²` (`0.77 → 0.92`) unless audited on *unconditioned* targets!
- **Solution:** Inject **known, recoverable biological & artifact ground truth** (`BIOLOGICAL_PRE` diffeomorphic atrophy, focal lesions, `defect_burden`).

::: notes
This explains why ghibli expanded beyond artifacts into BIOLOGICAL_PRE atrophy, lesions, and covariates: without known recoverable signal, you cannot tell whether a harmonizer is removing site noise or destroying biology.
:::

---

# Act 3: 10-Method Strict-OOS Harmonization Frontier (`Track 2B`)

![Strict Out-of-Sample Multi-Site Harmonization Benchmark](../benchmark_output/10a_priority2b_distributional_harmonization/fig1_priority2b_distributional_harmonization.png)

- **`Quantile + BW-OT` (`0.6–3.3s`):** Lowest nonlinear `OOS RF Site AUC` across all 4 `ON-Harmony` modalities (`T1w 0.659`, `T2w 0.695`, `bold 0.536`, `dwi 0.701`) and 17-site `ABIDE-I` (`0.749`).
- **`Longitudinal ComBat`:** Highest traveling-subject 1-NN identity (`63.6% T1w`, `52.1% dwi`), tracing a clear **site-erasure vs. identity Pareto frontier**.
- **Small-$N$ Rescue:** `Ledoit-Wolf BW-OT` (`R² = 0.853 / 0.560`) and GPU `Adv-cVAE` (`0.860 / 0.568`) completely eliminate `CovBat` OOS collapse.

::: notes
All 10 methods are evaluated strictly leakage-free inside 5-fold CV across ON-Harmony, IXI, ABIDE-I (1,101 scans, 17 sites), and small-N simulated cohorts.
:::

---

# Act 3: Downstream Biology & Pathology Audit (`SynthSeg 2.0`, `258/258` Scans)

![SynthSeg 2.0 Volumetric Harmonization, Longitudinal Atrophy, Motion & Lesion Audit](../benchmark_output/10c_priority2a_synthseg_audit/fig1_synthseg_audit.png)

- **Volumetric Parity & Harmonization (`IXI n=60`, `OASIS-2 n=105`):** `ghibli` tracks `SynthSeg 2.0` (`eTIV ρ = 0.951`, `BPF 0.903`, longitudinal `BPF` slope `0.653`); raw SynthSeg 99-ROI volumes still leak 3-vendor site (`RF AUC 0.663 → 0.212` under `Quantile+BW-OT`, lifting `Age R² 0.724 → 0.763`).
- **Devastating Double Dissociation in `SynthSeg --qc`:**
  - **Blind to real `MR-ART` head motion (`ρ = -0.159, AUC = 0.542`)** despite `-1.4%` cortical / `-1.7%` hippocampal pseudo-atrophy (`ghibli cat_ncr AUC = 0.960 / 1.000`).
  - **Heavily confounded by real brain pathology (`ρ = -0.817` stroke `ARC`, `-0.783` surgical cavities `EPISURG`)** — whereas `ghibli` lesion-masked QC (`exclude_mask`) slashes pathology FPR (`tumor 41.7% → 8.3%`, `stroke 25% → 0%`).

::: notes
SynthSeg 2.0 across 258 scans reveals one of our strongest clinical takeaways: you cannot rely on SynthSeg --qc to screen motion, AND it systematically penalizes real stroke and resection lesions.
:::

---

# Act 3: Longitudinal Upgrade & Functional Connectome Validation

- **Longitudinal `OASIS-2` (`373` sessions / `150` subjects + `SynthSeg n=105`):**
  - Blind `ghibli` `ΔBPF` separates AD vs. CN (`d = -0.735`, `AUC = 0.696`), matching `SynthSeg` hippocampal atrophy (`d = -0.830`, `AUC = 0.698`) and beating clinical `nWBV` (`0.631`).
  - Under staggered scanner upgrade + motion corruption, **blind `QC-Gated CovBat + Year`** flags motion (`AUC = 0.995`) and **halves atrophy slope MAE** (`0.00193 → 0.00101/yr`).
- **Resting-State Functional Connectomes (`fMRIPrep 24.1.1 + XCP-D 0.10.0`, `20/20` `ON-Harmony` 3-Vendor + `Motion4D`/`GhostDrift` Runs):**
  - `11.6s` blind `ghibli` IQMs (`~47×` faster) track `fMRIPrep` (`global_signal_cv ρ = +0.973`, `fd_dvars_corr ↔ FD ρ = +0.770`) and catch corrupted runs at **`AUC = 0.948`** (`gsr_y`/`tsnr` vs. `fMRIPrep FD 0.708`).
  - `Motion4D` distorts Schaefer-100 connectomes (`r = 0.668`) almost as strongly as switching vendors (`GE 0.601`, `Philips 0.560`); blind QC-gating achieves **`100%` recall / `0%` FPR**, cuts `QC-FC` edge bias **3.9× (`6.18% → 1.58%`)**, and lifts 3-vendor 1-NN fingerprinting **`58.3% → 66.7%`** (`BW-OT Δr: +0.114 → +0.179`).

::: notes
Both structural longitudinal atrophy and resting-state functional connectomes confirm the same principle: blind upstream QC gating protects downstream biological signal far better than naive pooling or post-hoc harmonization alone.
:::

---

# Act 3: `fMRIPrep 24.1.1 + XCP-D 0.10.0` Connectome Audit (`20/20` Runs)

![fMRIPrep + XCP-D 4D BOLD Alignment, Schaefer-100 Distortion, QC-FC Bias & Blind QC-Gated Fingerprinting](../benchmark_output/10e_priority2a_fmriprep_xcpd_audit/fig1_fmriprep_xcpd_audit.png)

::: notes
Walk through the 4 panels from our full 20-run fMRIPrep 24.1.1 + XCP-D 0.10.0 (36P, Schaefer-100) audit across 4 ON-Harmony 3-vendor traveling subjects + ghibli Motion4D and GhostDrift runs: blind ghibli alignment, connectome distortion parity with vendor shifts, 3.9x QC-FC reduction, and blind QC-gated 3-vendor connectome fingerprinting.
:::

---

# Act 4: One Last Trap — Harmonized IQMs Miss Whole-Site Failures

- **Question:** Since `ComBat` / `CovBat` / `BW-OT` / `W-BLR` remove site bias, can we just harmonize IQMs across sites and run QC on them?
- **Empirical Answer:** **NO — every site-harmonized method goes 100% blind to systemic whole-site hardware or protocol degradation!**
  - If an entire scanner has a failing coil or blurry sequence, within-site scaling / harmonization centers that entire site to "average" (`AUC = 0.494–0.552`, literal coin flip!).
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
| **`Q_abs ∈ [0, 100]`** *(Single-scan)* | **1 scan** (17 Tier-1 IQMs + built-in 17-site `ABIDE-I` convex site-invariant weights $\mathbf{w}^\top\mathbf{\Sigma}_{\text{site}}\mathbf{w}$) | Absolute downstream usability (`100 × P_pass`) | Severe artifacts **AND whole-site hardware failures** (`AUC = 0.820`) |
| **`Q_rel_pct ∈ [0, 100]`** *(Local site)* | **`n ≥ 8–15` scans/site** (any modality: `T1w`/`BOLD`/`DWI`, arbitrary `covar_cols`) | Exact $\chi^2_p$ survival percentile of site- & covariate-residualized Mahalanobis distance + **`top3_culprits`** | Transient artifacts (`AUC = 0.940`) **AND subtle Tier-2 shifts** (mild bias/Gibbs) on high-end 3T scanners |

- Also exposes **Option B** signed standard scores `(z_abs, z_rel)` centered at `(0, 0)` and full per-IQM residualized Z-scores (`--out-components`).

::: notes
Highlight the practical simplicity for end users: Q_abs works immediately on a single scan with zero target-site data, and Q_rel_pct activates automatically as soon as a single scanner has 8-15 scans, adjusting for any user-provided covariates like age, sex, or diagnosis.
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
Directly preempt the most common reviewer/audience question: "Isn't this just ComBat normalization on IQMs?" Explain the sharp mathematical distinction: ComBat assumes every site has the same true quality mean and shifts each site to the grand mean—which destroys whole-site hardware failure detection (AUC ~0.50). Q_rel shares ComBat/CovBat's covariate residualization and covariance whitening locally on a single site (beating univariate ComBat on transient artifacts, 0.940 vs 0.861, without needing multi-site pooling), while Q_abs never centers by site at all—it learns a fixed site-invariant direction during training so it retains an absolute physical floor (0.820 on whole-site failure) and works on a single scan from a brand-new scanner.
:::

---

# Act 4: Non-Circular Empirical Validation & Whole-Site Failure Proof

![Dual-Index Pareto Audit, Whole-Site Failure Detection, 4-Quadrant Triage, and Injected Artifact Trajectories](../benchmark_output/10f_scanner_invariant_quality_index/fig1_scanner_invariant_quality_index.png)

::: notes
Walk through all 4 panels: (A) Quality-to-Site Pareto frontier of 43 T1w IQMs; (B) ComBat, CovBat, BW-OT, W-BLR, and Q_rel all collapse to ~0.50 AUC on whole-site failure while Q_abs achieves 0.820; (C) Option A 4-quadrant triage cleanly separating pass_clean, transient_artifact, and whole_site_degradation; (D) non-circular full-circle trajectories across 5 injected physics artifacts on 3 unseen IXI vendors.
:::

---

# Act 4: Quantitative Proof & Physical `FastSurfer` Calibration

- **17-Site `ABIDE-I` Unseen-Site LOSO (`n = 1,101`):**
  - Raw All-43: `0.685` | `ComBat`/`CovBat`/`BW-OT`/`W-BLR`: `0.652–0.687`
  - **Zero-shot `Q_abs` (`λ_site = 5`): `0.760`** | **`Dual-Index (Q_abs + Q_rel)`: `0.768` (#1 overall!)**
- **Unseen 3-Vendor `IXI` (`n = 581`):** Cuts vendor variance **4.7× (`η²: 0.497 → 0.106`)**; low `Stage 3A` lesion confounding (`|ρ| = 0.217`).
- **Non-Circular Physical Calibration to `FastSurfer` (`n = 30`):**
  - Zero-shot `Q_abs ↔ FreeSurfer Euler`: **`ρ = +0.823`**
  - Paired `ΔQ_abs` tracks **`ΔCortical Thickness (%)` (`ρ = +0.880`)** and **`ΔEuler` (`ρ = +0.856`)**
  - **Rule of thumb:** Every **10-point drop in `Q_abs`** $\approx$ **`-1.48%` artificial cortical thinning** and **`-36.9` surface Euler defects**.

::: notes
Emphasize non-circularity: Q_abs was trained ONLY on real ABIDE-I scans, never saw MR-ART, IXI, FastSurfer, or any ghibli synthetic scan, yet calibrates tightly to FastSurfer cortical thinning and Euler defects.
:::

---

# Act 4 & Supplement: Sample-Size Stability, Multimodal Proof & Zero-Disk Replay

![6-Panel Gap-Closure & Zero-Disk Replay Audit](../benchmark_output/10g_narrative_gap_closure/fig1_narrative_gap_closure.png)

::: notes
Walk through the 6 closing validations (10g): (A) 10/11 artifact response direction parity between real acquired modalities and synthesized-from-T1w modalities; (B) 20/20 (100%) SHA-256 bit-exact zero-disk replay across all 5 modalities (13,661x measured, 64,428x extrapolated for 1,000 scans); (C) Q_rel_pct hits AUC 0.975-0.990 at n=8-12 scans/site and stays robust under 10-30% contamination; (D) Dual-Index generalizes to 405 real SRPBS BOLD runs (Q_abs LOSO 0.880, whole-site 0.892 vs ComBat 0.507) and SPINS DWI (1.000 AUC on slice dropout and .bvec flips); (E) Q_abs N_sites elbow at 3-4 sites, plateau at 10-12, and real 17-site ABIDE fail-rate ranking (rho=-0.314 vs ComBat +0.017); (F) Downstream closure: Q_abs gating cuts FastSurfer cortical thinning bias 2.2x (3.90% -> 1.75%) and SynthSeg pseudo-atrophy 3.0x.
:::

---

# Track 2C: Why Image-Space Deep Learning Doesn't Replace Physics & Dual-Index QC

Auditing three end-to-end GPU image-space competitors on NVIDIA RTX 5080 exposes severe cross-site and clinical-pathology failure modes:

| GPU Image-Space Competitor | Where It Works | Critical Failure Mode Exposed | `ghibli` / Feature-Space Winner |
| :--- | :--- | :--- | :--- |
| **MONAI 3D CNN QC** (`ResNet18` / `DenseNet121`, `11a`) | Single-site `MR-ART` (`QWK 0.859 / 0.877`) | Zero-shot `ABIDE` collapse (`0.414 / 0.453`, `83–85%` FPR), `78–89%` tumor/resection FPR; 17-site CV only `0.609 / 0.638` | 17-weight **`Q_abs` (`0.760`, `IXI η² 0.106`)** & **`Dual-Index` (`0.768`)** |
| **3D Residual U-Net Image Harmonization** (`11b`, `100` `SynthSeg` runs) | Lowers `ON-Harmony` `cnr`/`fwhm` `η²` | Degrades `Q_abs` (`75.6→46.7`), no `SynthSeg` CV gain (`1.024%`), **erases `96.2%` stroke & `61.7%` WMH CNR!** | Feature-space **`BW-OT` / `Long. BW-OT`** (`0.489%` CV, zero voxel erasure) |
| **`MU-Diff` 4-Step Diffusion-GAN** (`41.87M` params, `11c`) | In-domain whole-brain SSIM (`0.858` GBM / `0.834` WMH, `27–40 min` GPU) | Zero-shot `GBM→WMH` **erases WMH (`Ratio/WM 1.00`, `9.7 dB`)**; under-contrasts GBM (`1.19`) & `Utrecht` WMH (`1.10`) | Zero-train **`ghibli` 3D Physics** (`+4.08 dB` GBM tumor PSNR, `1.50–1.58` contrast, `0s` GPU, bit-exact replay) |

::: notes
Highlight why physics-based simulation and interpretable feature-space methods are not merely "simpler baselines" to image-space deep learning: 3D CNNs memorize scanner contrast and reject brain tumors/resections as artifacts; healthy-trained 3D U-Net image harmonizers silently erase 96% of chronic stroke and 62% of WMH contrast while SynthSeg global cortex drift looks deceptively small (0.2-0.4%); and MU-Diff shines for in-domain whole-brain appearance when GPU training data and multiple contrasts exist, whereas zero-training ghibli 3D physics excels on within-tumor fidelity (+4.1 dB), unseen pathologies, single-T1w operation, and bit-exact replay.
:::

---

# Track 2C Visual Audit: `MU-Diff` vs. `ghibli` Zero-Training 3D Physics (`11c`)

![MU-Diff Multi-Contrast Adversarial Diffusion vs. ghibli Zero-Training 3D Physics on ds007045 GBM and WMH 2017](../benchmark_output/11c_priority2c_mudiff_lesion_baseline/fig1_mudiff_vs_ghibli_lesions.png)

::: notes
Walk through the four panels: (A) On ds007045 GBM, 3-contrast MU-Diff gives smooth global tone (SSIM 0.86) but under-contrasts tumor (1.19 vs real 1.44, 13.3 dB lesion PSNR) and shows 2D slice striping in coronal view, whereas zero-training ghibli Physics matches tumor contrast (1.58, 17.4 dB) with razor-sharp 3D anatomy (and removing BIOLOGICAL_PRE turns the tumor dark at 10.3 dB); (B) Zero-shot GBM-trained MU-Diff completely misses WMH on unseen WMH 2017 (ratio 1.00), while ghibli works zero-shot from T1w + mask; (C-D) Quantitative contrast parity and within-lesion PSNR across both cohorts.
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
| **`Q_abs` (QC) & `B_abs` (e.g., Brain-Age)** | Sends only aggregate site moments (`n_s, sum_x, sum_x2, XᵀX, Xᵀy`) or 1-layer gradients | Builds exact $\mathbf{\Sigma}_{\text{site}}$ (`~17×17`) & broadcasts `~2 KB` linear weights | Strictly convex, CPU-only, bit-identical to pooled training (`fit_federated_b_abs`) |
| **Consortium Gatekeeping** | Scores scans locally on Day 1 (even at `n = 1`) | Monitors per-site aggregate `Q_abs` mean | Flags **whole-site coil/protocol failures** before federated pooling; `ghibli` supplies cold-start training & pipeline stress-tests |

::: notes
Position this as the natural follow-up roadmap connecting ghibli directly into QC-Studio, Nipoppy, and FedBioMed (beyond the initial methods paper): Q_rel runs 100% locally in 0 rounds; Q_abs/B_abs is a tiny convex ~2 KB linear model trained from aggregate site sufficient statistics with zero subject-level data leaving hospital firewalls; and ghibli both cold-starts initial multi-site weights and stress-tests the federated pipeline offline.
:::

---

# Summary & Next Steps

1. **Stress-Test First (`Act 1`):** Native 5-modality artifacts (plus missing-modality synthesis from as little as `T1w`), 17 replayable physics operators, and 22×–110× faster blind IQMs grounded in `MRIQC 24.0.2`, `QSIPrep`, `SynthSeg 2.0`, and `FastSurfer`.
2. **Respect Multi-Site Physics (`Act 2`):** Scanner signatures dominate raw IQMs (`56%–100%` raw FPR collapse across unseen scanners).
3. **Audit Recoverable Signal (`Act 3`):** `Quantile + BW-OT`, `Longitudinal Quantile + BW-OT`, `SHASH HBR`, and lesion-masked / QC-gated pipelines preserve real atrophy & pathology where naive harmonization, `SynthSeg --qc`, or image-space `3D U-Net` (`96%` stroke / `62%` WMH erasure) fail.
4. **Deploy Dual-Index QC (`Act 4`):** `ghibli qc-index` pairs single-scan `Q_abs` (catches whole-site failures; beats 17-site `3D CNNs` `0.760` vs. `0.609–0.638`) with small-sample `Q_rel_pct` (catches transient & subtle local outliers) and longitudinal `ΔQ_abs` (`0.840–0.877`).
5. **Complementary Deep Learning & Federated Roadmap (`Track 2C` + `FedBioMed`):** Track 2C proves zero-training `ghibli` physics + convex `Q_abs` + feature-space `BW-OT` dominate out-of-site generalization and pathology preservation, setting up zero-raw-data `QC-Studio` + `Nipoppy` + `FedBioMed` consortium deployment.

::: notes
Wrap up by tying all 4 acts and the completed Track 2C GPU competitor audits back to the original motivation—stress-testing qc-studio—and pointing to the open-source repo, CLI, and federated Nipoppy/FedBioMed roadmap.
:::
