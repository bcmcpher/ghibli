# Dual-Index Scanner-Invariant MRI Quality Assessment (`Q_abs` + `Q_rel`)

This document specifies the physics rationale, mathematical formulation, non-circular validation protocol, empirical benchmark results, and user guide (CLI + BIDS + Python API) for `ghibli`'s **Dual-Index Quality Framework** (`src/ghibli/iqm/quality_index.py`, CLI command `ghibli qc-index`).

---

## 1. Physics Motivation: Why Raw IQMs Cannot Be 100% Scanner-Invariant

Every raw MRI Image Quality Metric (IQM) entangles three distinct variance sources:

$$\text{IQM}(x) = f\!\Big(\underbrace{\text{Hardware / Sequence}}_{\text{coil, }B_0\text{, TR/TE, }R\text{, voxel size, filters}} \;+\; \underbrace{\text{Biology}}_{\text{age, atrophy, lesions}} \;+\; \underbrace{\text{Transient Artifact}}_{\text{motion, spikes, ghosting, drift}}\Big)$$

Empirical multi-site auditing across `ON-Harmony` (6 traveling-subject scanners), `IXI` (581 scans, 3 vendors), `ABIDE-I` (1,101 scans, 17 sites), and `MR-ART` (436 real clinical motion scans) separates `ghibli` IQMs into two operational tiers:

| Tier | Representative IQMs | Clean Multi-Site Variance (`Site η²`) | Role in Dual-Index QC |
| :--- | :--- | :---: | :--- |
| **Tier 1 (Self-Normalized / Dimensionless)** | **T1w:** `cjv`, `cnr`, `cat_ncr`, `cat_icr`, `rpve_wm/gm/csf`, `wm2max`, `gibbs_ringing_index`, `laplacian_var`, `tenengrad`, `gsr_x/y`, `edge_clip_fraction`, `intensity_clip_fraction`, `kspace_spike_ratio`, `high_freq_energy_ratio`<br>**BOLD:** `fd_mean/max/perc`, `dvars_std/vstd`, `gcor`, `fd_dvars_corr`, `gsr_x/y`, `temporal_drift_slope`, `global_signal_cv`, `aqi`, `aor`, `edge_clip_fraction`<br>**DWI:** `gradient_table_ratio`, `raw_neighbor_corr`, `raw_coherence_index`, `raw_num_bad_slices`, `signal_dropout_fraction`, `fixel_coherence`, `fa_degenerate_ppm`, `b0_drift_slope`, `ndc_shell_consistency` | Moderate (`0.31–0.56` median on T1w; near `0` for physical invariants like `gradient_table_ratio`) | Eligible for **`Q_abs`** (single-scan scanner-agnostic usability) **and** **`Q_rel`** |
| **Tier 2 (Hardware / Vendor-Coupled)** | **T1w:** `snr_wm/gm/csf/total`, `snrd_total`, `fber`, `efc`, `qi1`, `qi2`, `inu_med`, `inu_range`, `fwhm_avg/x/y/z`, `cat_res`, `summary_*`<br>**BOLD:** `tsnr`, `snr`, `fber`, `efc`, `fwhm_avg`, `sfnr`<br>**DWI:** `raw_b0_snr`, `snr_shell_high`, `b0_cnr`, `dwi_cnr` | High (`0.67` median on T1w; `RF Site AUC ≈ 0.90–0.99`) | Used **only** in site-calibrated **`Q_rel`** (excluded from raw `Q_abs`) |

Two empirical facts dictate the dual-index architecture:
1. **Raw IQMs always carry scanner signatures:** Even the top "Golden Quadrant" Tier-1 IQMs (`cjv η² = 0.403`, `rpve_wm η² = 0.311`, `cnr η² = 0.466`) still shift across 1.5T vs. 3T and MPRAGE vs. IR-SPGR because intrinsic GM/WM contrast depends on hardware and pulse sequence.
2. **Site harmonization (`ComBat`, `CovBat`, `BW-OT`, `W-BLR`) and pure within-site scaling (`Q_rel`) share a fatal blind spot — Whole-Site Failure:** Centering every scanner to its own mean/variance mathematically erases systemic hardware or protocol degradation (e.g., a broken coil or blurry sequence affecting an entire site drops every harmonized method to **coin-flip `AUC = 0.49–0.55`**!).

---

## 2. Mathematical Specification

### 2.1 `Q_abs` — Scanner-Agnostic Absolute Usability Index (`ScannerInvariantQualityModel`)
- **Purpose:** Answers *"Can downstream pipelines (FastSurfer, FreeSurfer, SynthSeg, fMRIPrep) trust this scan, regardless of whether degradation stems from subject motion or poor scanner hardware?"*
- **Input requirement:** **Single scan** (zero target-site scans or metadata needed at inference time). Uses only Tier-1 self-normalized IQMs plus pre-fitted multi-site linear weights.
- **Convex Training Objective (`link="cloglog"` default, `"logit"` legacy):** Given labeled quality scans $\{(\mathbf{x}_i, y_i)\}$ ($y_i = 1$ for fail/unusable) and clean multi-site reference scans $\{(\mathbf{x}_j^{\text{clean}}, s_j)\}$ spanning $S$ scanners:
  $$\min_{\mathbf{w}, b} \; \frac{1}{N}\sum_{i=1}^{N} w_i^{\text{bal}}\,\ell_{\text{link}}\!\big(y_i,\;\mathbf{w}^\top \tilde{\mathbf{x}}_i + b\big) \;+\; \frac{\lambda_{\text{ridge}}}{2}\|\mathbf{w}\|_2^2 \;+\; \frac{\lambda_{\text{site}}}{2}\,\mathbf{w}^\top \mathbf{\Sigma}_{\text{between-site}}^{\text{clean}}\,\mathbf{w} \;+\; \frac{\lambda_{\text{bio}}}{2}\,\mathbf{w}^\top \mathbf{\Sigma}_{\text{bio}}^{\text{clean}}\,\mathbf{w}$$
  where $\tilde{\mathbf{x}}$ is median/MAD robustly standardized (winsorized at $\pm 6\sigma$) and $\mathbf{\Sigma}_{\text{between-site}}^{\text{clean}} = \sum_{s=1}^{S}\frac{n_s}{N_{\text{clean}}}(\bar{\mathbf{z}}_s - \bar{\mathbf{z}})(\bar{\mathbf{z}}_s - \bar{\mathbf{z}})^\top$. The default **complementary log-log (`cloglog`)** link ($P_{\text{fail}} = 1 - \exp(-\exp(\eta))$, $Q_{\text{abs}} = 100\cdot\exp(-\exp(\eta))$) remains strictly convex while explicitly modeling console-screened left-skewed MRI quality distributions (cutting `DS030` `>90` ceiling saturation from `50.9% → 7.5%` and boosting `FastSurfer` Euler linearity `r: 0.835 → 0.882`). A 1D recalibration along the learned site-invariant direction $\mathbf{w}$ restores calibrated `[0, 100]` dynamic range without altering the invariant projection.
- **Outputs:**
  - **`q_abs` $\in [0, 100]$ (Option A default, higher = cleaner):** Calibrated usability probability $100\cdot(1 - P_{\text{fail}})$.
  - **`z_abs` $\in \mathbb{R}$ (Option B):** Signed usability score anchored so `0` is the exact `50%` boundary (`z_abs >= 0 <=> q_abs >= 50`, positive = cleaner, negative = degraded).
- **Built-in Multimodal & Clinical Presets (`load_default_q_abs_model`):** `ghibli qc-index` automatically dispatches physics-sign-constrained (`sign_constrained=True`) `cloglog` `Q_abs` presets by modality:
  - **T1w / structural (`DEFAULT_T1W_Q_ABS_PRESET`):** 17-site `ABIDE-I` (`n = 1,101`, `LOSO AUC = 0.7715`, `FastSurfer` Euler `r = 0.913`, `MR-ART 1v3 = 0.9603`; legacy `logit` available via `load_default_t1w_q_abs_model(link="logit")`).
  - **Clinical mask-free T1w (`DEFAULT_T1W_CLINICAL_Q_ABS_PRESET`, `--clinical-lesion-robust`):** Excludes tissue-PVE/CJV features confounded by strokes/WMH/resections (`3.6×` lower all-lesion bias, `3.8×` lower WMH bias, `ABIDE LOSO = 0.7167`, `MR-ART 1v3 = 0.8874`, zero lesion scans in training).
  - **BOLD (`DEFAULT_BOLD_Q_ABS_PRESET`):** 12-scanner `SRPBS` (`n = 405`, `LOSO AUC = 0.8677`, external `fMRIPrep` `AUC = 0.8646` / `Motion4D = 1.000`, `2.3×` lower unseen `ON-Harmony` `Site η²`).
  - **DWI (`DEFAULT_DWI_Q_ABS_PRESET`):** 8-scanner `ON-Harmony` FSL `eddy_qc` (`n = 165`) + deterministic `.bvec` flip invariant (external `SPINS QSIPrep mean_fd ρ = -0.798`, `12/12` flipped `.bvec` `AUC = 1.000`).

### 2.2 `Q_rel` — Site- & Covariate-Calibrated Anomaly Index (`SiteRelativeQualityCalibrator`)
- **Purpose:** Answers *"Is this scan anomalous relative to clean scans acquired on this exact scanner/sequence (after accounting for arbitrary biological covariates)?"*
- **Input requirement:** **`n ≥ 8–15` scans per scanner/sequence** (100% unsupervised — requires zero human ratings and works natively for **T1w, T2w, FLAIR, BOLD, and DWI**).
- **Arbitrary Covariate Adjustment:** Accepts any user-supplied `covar_cols` (e.g., `age`, `sex`, `eTIV`, `diagnosis`, `lesion_vol`, `TR`). Removes linear covariate trends per site via regularized Ridge regression before computing robust median/MAD site-standardized per-IQM Z-scores $\mathbf{z}_i \in \mathbb{R}^p$ across **all** available IQMs (Tier 1 + Tier 2).
- **Exact Multivariate Scoring & Attribution:** Fits a mean-centered Ledoit-Wolf shrinkage precision matrix $\hat{\mathbf{\Omega}}_s = \hat{\mathbf{\Sigma}}_s^{-1}$ per site and computes:
  - Per-IQM exact Mahalanobis contributions $c_{ij} = (z_{ij}-\mu_j)(\hat{\mathbf{\Omega}}_s (\mathbf{z}_i-\boldsymbol{\mu}))_j$ satisfying $\sum_j c_{ij} = D_i^2$, surfacing **`top3_culprits`** (e.g., `inu_range(+6.0σ), cat_icr(+6.0σ), inu_med(+3.8σ)`) and full per-IQM residualized Z-scores when `return_components=True`.
  - **`q_rel_pct` $\in [0, 100]$ (Option A default, higher = more typical):** Predictive log-Student-$t$ survival percentile calibrated from exact LOO (`n <= 60`) or deterministic 10-fold CV (`n > 60`) reference $D^2$ (`calibration_mode="loo_log_t"` default; legacy `"chi2"` supported). Eliminates both large-$N$ ceiling pile-up (`IXI` clean median `99.6 → 50.1`, `KS 0.551 → 0.051`) and small-$N$ tail inflation (`n = 8` `FPR@10%: 49.1% → 9.1%`), raising transient-motion recall at `q_rel_pct < 10` from `50.0% → 94.4%` (`benchmarks/13a_dual_index_calibration_audit.py`).
  - **`z_rel` $\in \mathbb{R}$ (Option B):** Signed directional within-site quality Z-score (`0` = site median, negative = degraded relative to site norm, positive = cleaner).
  - **`q_rel_mag`:** Normalized radial Mahalanobis distance $\sqrt{D_i^2 / p}$.

### 2.3 4-Quadrant Clinical Triage (`classify_dual_quality`)
Both **Option A (default: `q_abs` vs. `q_rel_pct`, both `[0, 100]`, top-right = clean pass)** and **Option B (`z_abs` vs. `z_rel`, centered at `(0, 0)`, top-right = clean pass)** partition scans into four actionable regimes using user-defined cutoffs (Option A defaults: `q_abs_thresh = 50.0`, `q_rel_pct_thresh = 10.0`):

| Quadrant | Option A Condition | Physical Meaning | Recommended Action |
| :--- | :--- | :--- | :--- |
| **`pass_clean`** | `q_abs ≥ 50` & `q_rel_pct ≥ 10` | Clean scan on a healthy scanner | Include in downstream analysis |
| **`transient_artifact`** | `q_abs < 50` & `q_rel_pct < 10` | Subject motion, spike, or ghosting | Exclude or flag (`top3_culprits` names the artifact) |
| **`whole_site_degradation`** | `q_abs < 50` & `q_rel_pct ≥ 10` | Systemic bad coil, low-SNR, or blurry site protocol (**invisible to harmonized IQMs & `Q_rel` alone**) | Audit site hardware/protocol before pooling |
| **`subtle_site_outlier`** | `q_abs ≥ 50` & `q_rel_pct < 10` | Mild artifact or protocol drift on a high-end 3T scanner | Inspect `top3_culprits` (e.g., mild bias field / Gibbs) |

### 2.4 How `(Q_abs, Q_rel)` Differs from `ComBat` / `CovBat` Normalization

A frequent conceptual question is whether `(Q_abs, Q_rel)` is simply applying `ComBat`-style batch correction at a different stage of the pipeline. **It is not:** only `Q_rel` is a statistical cousin of `ComBat`/`CovBat`, whereas `Q_abs` operates on a fundamentally different principle—and pairing them closes the blind spot that batch harmonization creates.

| Aspect | **`ComBat` / `CovBat`** | **`Q_rel`** (`SiteRelativeQualityCalibrator`) | **`Q_abs`** (`ScannerInvariantQualityModel`) |
| :--- | :--- | :--- | :--- |
| **Core operation** | Post-hoc batch subtraction: shifts & scales each site's IQMs to a pooled grand mean/variance (Empirical Bayes shrinkage across sites) | Single-site covariate regression + Ledoit-Wolf shrunk Mahalanobis distance from *that site's* own norm | **Training-time invariant projection:** maps raw dimensionless Tier-1 IQMs onto a fixed direction $\mathbf{w}$ penalized against clean between-site variance ($\mathbf{w}^\top \mathbf{\Sigma}_{\text{site}} \mathbf{w}$) |
| **Output** | Full table of "corrected" IQMs | Single within-site anomaly percentile (`q_rel_pct`) + `top3_culprits` (+ optional residualized per-IQM Z-scores) | Single absolute usability score (`q_abs ∈ [0, 100]`) |
| **Needs `site` label at test time?** | Yes (and multiple sites to pool) | Yes (`n ≥ 8–15` scans from that single site; no multi-site pool needed) | **No** — scores 1 scan from an unseen scanner with zero site centering |
| **Core assumption about sites** | Every site has the same true underlying quality distribution | Only asks *"is this scan unusual for this scanner?"* | Sites *may* differ in true physical quality; only *clean* scanner offsets are suppressed |
| **Transient artifact AUC** | `0.861` (`ComBat`) / `0.866` (`CovBat`) | **`0.940`** (multivariate covariance catches cross-IQM physics breaks) | `0.868` |
| **Whole-site failure AUC** | **`0.503` / `0.498` (blind)** | **`0.494` (blind)** | **`0.820` (catches broken site)** |

- **Why `Q_abs` is not `ComBat`:** `ComBat` *modifies the data per site* after the fact—like re-zeroing a scale in every room so every room's average reads `0`. `Q_abs` never shifts or centers a scan by its site; instead, it learns a fixed projection that collapses clean scanner differences into the nullspace while preserving true image degradation—like building a scale that is insensitive to room temperature in the first place.
- **Why `Q_rel` is a targeted local cousin of `CovBat`:** Like `ComBat`/`CovBat`, `Q_rel` removes site location/scale and preserves arbitrary biological covariates (`covar_cols`), and its Ledoit-Wolf covariance captures cross-IQM correlations that univariate `ComBat` misses (`AUC 0.940` vs. `0.861` on transient artifacts)—but without requiring multi-site pooling.
- **Why both axes are required:** Any per-site centering method (`ComBat`, `CovBat`, `BW-OT`, `W-BLR`, or `Q_rel` alone) erases systemic whole-site hardware failure (`AUC ≈ 0.50`). Conversely, `Q_abs` alone faces a real cross-era hardware overlap (`2005 1.5T IXI` clean `53.0` vs. `2022 3T Prisma` severe motion `47.6`). Together, **`Q_abs` enforces the absolute physical floor** while **`Q_rel` acts as the within-scanner microscope**.

---

## 3. Design FAQ & Methodological Guidance

- **Minimum `N_sites` to fit a new `Q_abs` preset:** Mathematical floor is `N_sites ≥ 3–4` distinct scanners/protocols ($\ge 10$ clean scans/site) so $\text{rank}(\mathbf{\Sigma}_{\text{between-site}}^{\text{clean}}) \ge 2$. Recommended for cross-vendor generalization: **`N_sites ≥ 8–15`** heterogeneous scanners. Crucially, the two terms decouple: labeled artifact scans can come from 1–2 sites (or `ghibli` physics corruptions), while $\mathbf{\Sigma}_{\text{between-site}}^{\text{clean}}$ requires only **unlabeled clean multi-site scans**.
- **Does `Q_abs` require manual human ratings for BOLD and DWI?** No. `Q_abs` only requires a quality target $y$, which may be: (1) manual human ratings (`ABIDE-I`, `MR-ART`, `DS030`, `CoRR`/`QAP`, `HBN-POD2`, or DUA cohorts `ADNI`/`ABCD`/`UKB`/`PPMI`), (2) objective downstream failure targets (FreeSurfer `Euler number`, fMRIPrep `meanFD`/`QC-FC`, QSIPrep slice-dropout), or (3) `ghibli` physics-injected multi-site `TSTR` training on clean multi-scanner BOLD/DWI cohorts. Meanwhile, **`Q_rel` is 100% unsupervised** and immediately uses modality-specific BOLD/DWI IQMs on any site with `n ≥ 8–15` scans.
- **What human rating quality is needed?** Coarse **binary (`pass`/`fail`)** or **3-point ordinal (`pass`/`doubtful`/`fail`)** ratings with a consistent rubric are ideal; convex regularized logistic loss tolerates ~10–15% label noise gracefully.
- **Can the official MRIQC Web-API database (>1M rows) be used?** It is well-suited for estimating **unsupervised** clean between-site covariance $\mathbf{\Sigma}_{\text{between-site}}^{\text{clean}}$, with three essential caveats: (1) most rows lack human QC labels, (2) rows mix MRIQC versions (`0.9.x → 24.x`) that exhibit severe metric drift (Track 2A-1 proved `fber` sign flips, `qi_1` collapses to `0`, and `cjv`/`snr` shift 2× across versions) so strict version filtering is mandatory, and (3) Web-API rows lack `ghibli`'s newer Tier-1 IQMs (`cat_ncr`, `gibbs_ringing_index`, `laplacian_var`).
- **Does this overwrite raw IQMs or create a new summary measure?** `Q_abs` creates a new scanner-invariant summary score while leaving raw IQMs untouched. `Q_rel` produces a site-relative summary score **and** (via `--out-components` / `return_components=True`) exports site- and covariate-residualized per-IQM Z-scores for diagnostic drill-down.

---

## 4. Non-Circular Full-Circle Validation Protocol

To evaluate `(Q_abs, Q_rel)` with injected artifacts **without circular logic**, `benchmarks/10f_scanner_invariant_quality_index.py` enforces **four strict separation barriers**:

1. **Zero Training-Test Cohort or Synthetic Overlap:** `Q_abs` weights are fitted **strictly on real human-rated `ABIDE-I` (`n = 1,101`, 17 sites)**. It never sees a single `IXI`, `MR-ART`, `ON-Harmony`, `OASIS-2`, `Stage 3A` lesion, or `ghibli`-synthesized image during training.
2. **Independent Third-Party Ground-Truth Anchoring:** On `MR-ART` (`6` subjects × 5 conditions = `30` scans), `Q_abs` is calibrated against **independent third-party FreeSurfer/FastSurfer surface reconstructions** (cortical thickness thinning `%` and surface `Euler number` topological defects) that share zero code or features with `ghibli`, comparing **real clinical instructed motion (`Score 1/2/3`)** side-by-side with **`ghibli` `Motion3D` twins (`s = 0.46, 0.75`)**.
3. **Clean-Only Reference Fitting for `Q_rel`:** On `IXI` (`n = 581`), `SiteRelativeQualityCalibrator` is fitted **exclusively on uncorrupted real scans** and frozen before scoring any injected artifact ramp (`s ∈ {0.0, 0.30, 0.60, 0.90}`).
4. **Negative Controls (Specificity Audits):** Verifies low false-positive drift across (a) unseen clean 3-vendor `IXI` scanners (`η² = 0.106–0.146` vs. `0.497` for raw All-43), (b) `OASIS-2` clinical aging/AD (`|d| = 0.49`), and (c) `Stage 3A` focal brain lesions (`n = 239`, `|ρ| = 0.217` vs. SynthSeg `--qc`'s `-0.817` on stroke).

---

## 5. Empirical Benchmark Summary (`benchmarks/references/priority2_scanner_invariant_quality_index.json`)

### 5.1 17-Site `ABIDE-I` Strictly Unseen-Site LOSO (`n = 1,101`) & Whole-Site Failure Stress Test
| Method | Needs Target-Site Scans? | `ABIDE-I` Unseen-Site Pooled AUC (↑) | `ABIDE-I` Clean FPR SD (↓) | Transient Artifact AUC (↑) | **Whole-Site Failure AUC (↑)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `All-43 Raw (λ = 0)` | No | `0.6848` | `0.333` | — | — |
| `ComBat-IQMs` (Oracle) | Yes | `0.6793` | `0.098` | `0.861` | **`0.503` (blind)** |
| `CovBat-IQMs` (Oracle) | Yes | `0.6736` | `0.105` | `0.866` | **`0.498` (blind)** |
| `BW-OT-IQMs` (Oracle) | Yes | `0.6523` | `0.082` | `0.871` | **`0.507` (blind)** |
| `W-BLR (PCN)` (Oracle) | Yes | `0.6866` | `0.086` | `0.905` | **`0.552` (blind)** |
| `Within-Site Q_rel (χ² pct)` | Yes | `0.6363` | `0.086` | **`0.940`** | **`0.494` (blind)** |
| **`Q_abs` (`Tier-1, λ_site=5`)** | **No (single scan)** | **`0.7604`** | `0.234` | `0.868` | **`0.820`** |
| **`Dual-Index (Q_abs + Q_rel)`** | Optional (`n ≥ 8`) | **`0.7680`** | `0.218` | **`0.940`** | **`0.820`** |

### 5.2 Cross-Era Hardware Ceiling & Downstream `FastSurfer` Physical Calibration
- **Cross-Era Hardware Reality (`Part D2`):** On the 0–100 `Q_abs` scale, clean 2022 3T Siemens Prisma (`MR-ART Score 1`) scores **`77.4`**, dropping 30 points under severe motion (`Score 3 = 47.6`, within-scanner `AUC = 0.958`)—physically overlapping clean 2005 1.5T/3T `IXI` (`53.0`, cross-era `AUC = 0.574`). Neither index alone solves both regimes: `Q_abs` catches whole-site hardware failure (`0.820`) and reflects true physical SNR/CNR fidelity, while `Q_rel` catches transient artifacts (`0.940`) even on high-end modern 3T scanners.
- **Physical `FastSurfer` Calibration (`n = 30`, `Part E`):** Zero-shot `Q_abs` correlates `ρ = +0.823` with FreeSurfer surface Euler number; paired `ΔQ_abs` tracks **`ΔCortical Thickness (%)` at `ρ = +0.880`** and **`ΔEuler` at `ρ = +0.856`**. **Every 10-point drop in `Q_abs` corresponds to `-1.48%` artificial cortical thinning and `-36.9` surface Euler defects.**
- **Full-Circle 5-Artifact Severity Ramps (`s = 0.0 → 0.9` across 3 IXI Vendors):**
  - `RicianNoise`: `ΔQ_abs = -36.2`, `Q_rel_pct ρ = -0.950`, culprits: `summary_wm_mean(-6.0σ), rpve_csf(+5.2σ), snr_total(-5.9σ)`
  - `Ghosting3D`: `ΔQ_abs = -30.0`, `Q_rel_pct ρ = -0.842`, culprits: `qi1(+6.0σ), snrd_total(-3.7σ), qi2(-6.0σ)`
  - `Motion3D`: `ΔQ_abs = -21.4`, `Q_rel_pct ρ = -0.885`, culprits: `qi1(+6.0σ), summary_csf_mean(+6.0σ), tenengrad(-4.0σ)`
  - `BiasField`: `ΔQ_abs = -6.1`, `Q_rel_pct ρ = -0.821`, culprits: `inu_range(+6.0σ), cat_icr(+6.0σ), inu_med(+3.8σ)`
  - `GibbsRinging`: `ΔQ_abs = -5.7`, `Q_rel_pct ρ = -0.842`, culprits: `snr_gm(+5.0σ), cat_ncr(-6.0σ), fwhm_y(+6.0σ)`

### 5.3 Sample-Size Stability, Multimodal (`BOLD`/`DWI`), Real-Site Ranking & Downstream Closure (`10g`, [`priority2_narrative_gap_closure.json`](../benchmarks/references/priority2_narrative_gap_closure.json))
- **`Q_rel_pct` Small-$N$ & Contamination Curves (`IXI` + `ABIDE-I NYU`):** Transient artifact **ranking AUC** reaches **`0.975 ± 0.019` at `n = 8`**, **`0.986` at `n = 10`**, **`0.990` at `n = 12`**, and **`0.993` at `n = 100`** (`p = 25` features + `age`/`sex` covariates). Because finite-sample ($n < p$) Mahalanobis variance inflates parametric $\chi^2_p$ tail rates at `n = 8–15` (`FPR@10% = 0.51 → 0.35`, converging cleanly to `0.158` at `n = 50` and `0.116` at `n = 100`), very small sites (`n = 8–20`) should rank/inspect the lowest `q_rel_pct` tail rather than rely on an unadjusted `10%` parametric cutoff. Under **`10%–30%` unsupervised artifact contamination** (`n = 15`), `Q_rel_pct` stays robust (`IXI AUC 0.991 → 0.931 / 0.911 / 0.880`; real `ABIDE NYU` fail AUC `0.747 → 0.725 / 0.691 / 0.677`).
- **`Q_abs` Minimum-$N_{\text{sites}}$ Elbow & Real 17-Site Ranking (`ABIDE-I`):** Training `Q_abs` across subsampled `ABIDE-I` sites jumps sharply from **`N_sites = 2` (`unseen AUC 0.631, MR-ART 1v3 0.848`) → `N_sites = 3` (`0.710, 0.940`)** and plateaus at **`N_sites = 10–12` (`0.756 / 0.744, 0.952–0.956`)**. On 100% real data (strictly OOF LOSO across all 17 `ABIDE-I` sites), site median `Q_abs` tracks true human site fail rates (**`ρ = -0.314`**, e.g. `UM 75.9% fail → Q_abs 10.5` vs. `USM 5.0% → 94.0`), whereas **`ComBat` collapses to `ρ = +0.017`** and **`Q_rel_pct` inverts to `+0.282`**.
- **Multimodal (`BOLD` & `DWI`) Dual-Index Proof:** On `405` real `SRPBS` BOLD runs (12 scanners, external MRIQC FD/DVARS labels), strictly unseen-site LOSO **`Q_abs (BOLD Tier-1)` achieves `AUC = 0.880`** (beating `ComBat` oracle `0.653`), cuts clean 12-scanner `Site η²` **5.6× (`0.671 → 0.121`)**, and catches whole-site BOLD degradation at **`AUC = 0.892`** (vs. `ComBat 0.507`). On `SPINS` DWI (`n = 30`), Tier-1 `gradient_table_ratio` (`1.000 → 1.877`) and unsupervised `Q_rel_pct` detect real `.bvec` axis flips at **`AUC = 1.000 / 0.978`** and `dwi_slice_dropout` at **`AUC = 1.000`** (`raw_num_bad_slices(+6.0σ), raw_coherence_index(-6.0σ), fixel_coherence(-4.1σ)`).
- **Downstream Morphometry Gating Closure (`FastSurfer n = 30`, `SynthSeg 2.0 n = 258`):**
  - On `FastSurfer` (`MR-ART`), gating top-50% by zero-shot `Q_abs` cuts cortical thinning bias **2.2× (`3.90% → 1.75%`)** and Euler defect bias **6.2× (`45.6 → 7.4`)** vs. `SynthSeg --qc` (`2.79%` / `16.3`).
  - On `SynthSeg` (`MR-ART n = 45`), `Q_abs` gating cuts cortex pseudo-atrophy **3.0× (`0.73% → 0.25%`)** and Score-3 leakage **3.8× (`33.3% → 8.7%` vs. `SynthSeg --qc 26.1%`)**; on `OASIS-2` (`n = 105`), `Q_abs` top-85% gating *increases* AD-vs-CN hippocampal separation (`d: -0.645 → -0.746` vs. `SynthSeg --qc -0.693`).
  - *Clinical lesion caveat:* Without `exclude_mask`, unmasked `Q_abs` is still depressed by large clinical cavities (`stroke ρ = -0.783`, `WMH -0.667`, `44.4% < 35`), reinforcing that clinical pathology cohorts should pair `Q_abs` with `exclude_mask` lesion masking and local `Q_rel_pct`.

---

## 6. User Guide: Running `Q_abs` and `Q_rel` on Any BIDS Dataset

A **standard BIDS directory is completely sufficient** to compute dual-index quality scores across subjects, sessions, and modalities:
- **Site/scanner resolution** happens automatically in priority order: (1) explicit `--site-col` (from `participants.tsv` or IQM table), (2) BIDS JSON sidecar hardware fingerprint (`Manufacturer + ManufacturersModelName + MagneticFieldStrength + DeviceSerialNumber`), or (3) `"single_site"` fallback.
- **Arbitrary covariates** (e.g., `age`, `sex`, `diagnosis`) are automatically joined from `<bids_dir>/participants.tsv` whenever `--covar-cols` is passed.
- **Graceful small-site handling:** If a site has fewer than `--min-site-n` (default `8`) scans, `Q_abs` is still computed for every structural scan (`quadrant = pass_abs_only / fail_abs_only`) and `q_rel_status` is transparently marked `insufficient_site_n`.

### 6.1 Command-Line Interface (`ghibli qc-index`)

**End-to-end directly from a BIDS directory (multi-session, multi-modality):**
```bash
uv run ghibli qc-index \
  --bids-dir /path/to/bids_dataset \
  --modality T1w \
  --covar-cols age,sex \
  --q-abs-thresh 50 \
  --q-rel-pct-thresh 10 \
  --out qc_out/quality_scores.tsv \
  --out-components qc_out/quality_zscores.tsv \
  --plot-out qc_out/quality_quadrants.png \
  --workers 4
```

**Instantaneous scoring from a pre-extracted IQMs TSV (skips NIfTI re-extraction):**
```bash
uv run ghibli qc-index \
  --iqms-tsv benchmark_output/09a_stage4_ixi_lifespan_covariates/ixi_features.tsv \
  --site-col site \
  --covar-cols age,sex \
  --q-abs-thresh 50 \
  --q-rel-pct-thresh 10 \
  --out qc_out/ixi_dual_qc.tsv \
  --out-components qc_out/ixi_zscores.tsv \
  --plot-out qc_out/ixi_quadrants.png
```

### 6.2 Output Columns (`quality_scores.tsv`)
- `scan_id`, `subject`, `session`, `modality`, `site`
- `q_abs` (`0–100`, Option A default), `z_abs` (Option B log-odds)
- `q_rel_pct` (`0–100` exact $\chi^2_p$ survival percentile, Option A default), `z_rel` (Option B signed quality Z), `q_rel_mag`, `q_rel_dir_z`, `q_rel_status`
- `quadrant` (`pass_clean`, `transient_artifact`, `whole_site_degradation`, `subtle_site_outlier`)
- `top3_culprits` (top-3 IQMs driving the within-site anomaly score with signed $\sigma$ shifts)
- Plus all raw `iqm_*` columns preserved intact.

### 6.3 Python API

```python
import pandas as pd
from ghibli.iqm import (
    load_default_t1w_q_abs_model,
    score_bids_quality,
    score_quality_table,
    ScannerInvariantQualityModel,
    SiteRelativeQualityCalibrator,
)

# 1) Single-scan zero-shot Q_abs (zero reference scans required)
model = load_default_t1w_q_abs_model()
one_scan = pd.DataFrame([{"cjv": 0.52, "cnr": 2.3, "rpve_wm": 0.35, "cat_ncr": 0.07}])
print("Q_abs (0-100):", model.predict_q_abs(one_scan)[0])
print("z_abs (log-odds):", model.predict_z_abs(one_scan)[0])

# 2) End-to-end BIDS cohort scoring (Q_abs + Q_rel_pct + z_rel + top3_culprits + plot)
scored = score_bids_quality(
    bids_dir="/path/to/bids",
    out_tsv="qc_out/scores.tsv",
    covar_cols=["age", "sex"],
    out_components_tsv="qc_out/zscores.tsv",
    plot_out="qc_out/quadrants.png",
    workers=4,
)

# 3) Custom Q_abs preset training on your own multi-site labeled cohort (any modality)
custom_q_abs = ScannerInvariantQualityModel(lambda_ridge=1.0, lambda_site=5.0).fit(
    df=train_df,
    feature_cols=tier1_cols,
    y_fail=train_df["human_fail"].to_numpy(),
    clean_ref_df=train_df[train_df["human_fail"] == 0],
    clean_site_col="site",
)
```
