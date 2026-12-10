# `ghibli` Post-Split Validation Roadmap

> **Scope:** Validation roadmap for **`ghibli`** following the separation of Bures-Wasserstein Optimal Transport (`BW-OT`) harmonization development into the standalone [`toho`](../../toho/docs/ROADMAP.md) package.
> **Core `ghibli` Identity:** Fast, blind multimodal MRI IQMs + Dual-Index Scanner-Invariant QC (`Q_abs` + `Q_rel_pct`) anchored by a causal, bit-exact replayable MRI artifact and pathology simulator.

---

## Priority Queue (Recommended Execution Order)

| Priority | Track | Goal | Data Readiness |
| :---: | :--- | :--- | :--- |
| **1 (Start here)** | **Track V1 — Dual-Index Calibration & Core Gaps** | Fix `Q_rel_pct` ceiling/small-$N$ miscalibration, account for `Q_abs` upper-tail skew, add `BOLD`/`DWI` `Q_abs` presets, and validate lesion-robust `Q_abs` | Ready now (local staged cohorts) |
| **2** | **Track V2 — External Multi-Site Human-Rated QC** | Zero-shot multi-vendor human-rated external validation + probability calibration (`HBN-POD2`, `CoRR`/`QAP`, `ADNI`/`ABCD`) | Requires dataset fetch |
| **3** | **Track V3 — Blinded Human-Rater Realism & Triage Audit** | Blinded human QC rater study on mixed real + `ghibli` scans (Turing check, severity monotonicity, 4-quadrant agreement) | Uses existing `MR-ART`/`DS030`/lesions + `ghibli` |
| **4** | **Track V4 — Expanded Downstream & Compound Artifacts** | Close DWI downstream loop (`QSIPrep` → DTI/tractography), scale `FastSurfer` (`n ≥ 100`), test non-motion & compound artifacts | Containerized pipelines ready locally |
| **5** | **Track V5 — In-the-Wild BIDS & Deployment Hardening** | Messy OpenNeuro BIDS edge-case torture suite + packaged `Docker`/`Apptainer` BIDS-App & 1,000-scan scale test | Minimal new data needed |

---

## Track V1 — Dual-Index Calibration, Skew Handling & Core Technical Gaps *(Start Here)*

### V1.1 — Fix `Q_rel_pct` Ceiling Compression & Small-$N$ Inflation (`SiteRelativeQualityCalibrator`) — *Completed*
- **Implemented (`src/ghibli/iqm/quality_index.py`, `calibration_mode="loo_log_t"` default; `"chi2"` legacy):**
  - Centers `Zr` prior to `LedoitWolf(assume_centered=True)`, computes full-pipeline exact LOO (`n <= 60`) or deterministic 10-fold CV (`n > 60`) reference $D^2$, and calibrates `q_rel_pct` via a robust MAD+IQR predictive log-Student-$t$ survival function (`df = max(n - 1, 3)` with predictive factor $\sqrt{1 + 1/n}$).
  - Adds cross-fitted `SiteRelativeQualityCalibrator.fit_transform()` (wired into `score_quality_table()`) and applies the same LOO log-$t$ null to `compute_longitudinal_qc_deltas()`.
- **Verified results (`benchmarks/13a_dual_index_calibration_audit.py` → [`validation_v1_dual_index_calibration.json`](../benchmarks/references/validation_v1_dual_index_calibration.json)):**
  - *Clean uniformity (`IXI` 5-fold OOS `n=581` / in-sample / `ABIDE-I` 17-site OOS `n=739`):* median `97.7 → 50.1` (`KS 0.551 → 0.051`, `>98%: 48.4% → 1.4%`), in-sample `99.1 → 50.0` (`KS 0.653 → 0.032`), `ABIDE-I` `94.7 → 49.3` (`KS 0.472 → 0.041`).
  - *Small-$N$ `FPR@10%` (`IXI Guys`):* `n=8: 49.1% → 9.1%`, `n=12: 31.1% → 12.3%`, `n=15: 25.1% → 14.7%`, `n=100: 11.8%` while transient AUC rises across every `n` (`0.9788 → 0.9935`).
  - *Whole-site stress plane (`10f` Part D pool):* clean `Q_rel_pct` median `99.6 → 52.4` (`>98%: 65.4% → 1.6%`), transient `Q_rel` AUC `0.940 → 0.960`, and transient recall at `Q_rel_pct < 10` jumps **`50.0% → 94.4%`**.

### V1.2 — Account for Upper-Tail Skew & Sigmoid Saturation in `Q_abs` (`ScannerInvariantQualityModel`) — *Completed*
- **Implemented (`src/ghibli/iqm/quality_index.py`, `link="cloglog"` default; `"logit"` legacy + `LEGACY_T1W_Q_ABS_PRESET_LOGIT`):**
  - Uses the strictly convex complementary log-log link on failure risk ($P_{\text{fail}} = 1 - \exp(-\exp(\eta))$, $Q_{\text{abs}} = 100\cdot\exp(-\exp(\eta))$) with `z_abs = -(eta - ln(ln 2))` so `z_abs == 0.0` remains aligned with `Q_abs == 50.0`.
  - Legacy preset dicts omitting `"link"` load automatically with `"logit"` for exact backward compatibility.
- **Verified results (`benchmarks/13a_dual_index_calibration_audit.py` → [`validation_v1_dual_index_calibration.json`](../benchmarks/references/validation_v1_dual_index_calibration.json)):**
  - *`ABIDE-I` 17-site LOSO (`n=1,101`):* AUC `0.7604 → 0.7630`, Brier `0.2032 → 0.2002`, ECE `0.1419 → 0.1343`, `>90%: 13.4% → 4.1%`.
  - *External zero-shot `DS030` (`n=265`):* Exclude-vs-Accept AUC `0.7093 → 0.7135`, Exclude-vs-All `0.6758 → 0.6813`, ECE `0.1589 → 0.1176` (`-26%`), `>90%` ceiling rate **`50.9% → 7.5%`**.
  - *`FastSurfer` (`n=30`) downstream linearity:* Pearson `r` with `mean_euler` improves **`0.835 → 0.882`** (`ρ: 0.823 → 0.827`); `MR-ART` 1v3 AUC remains `0.9578`.

### V1.3 — Validated Multimodal `Q_abs` Presets (`BOLD`, `DWI`, `T2w`/`FLAIR`)
- **Gap:** `src/ghibli/iqm/quality_index.py` currently ships only `DEFAULT_T1W_Q_ABS_PRESET`.
- **Deliverables:**
  - Train and cross-cohort validate a built-in **`BOLD` `Q_abs` preset** (cross-validated across `SRPBS` 12 scanners, `ON-Harmony`, `SPINS`, and `DS030` / `ABIDE` BOLD with `fMRIPrep` + consensus fail targets).
  - Train and validate a built-in **`DWI` `Q_abs` preset** (`ON-Harmony` 8 scanners + `SPINS` 3 upgrades + physics-injected `TSTR` + external multi-site DWI cohort).
  - Wire modality-aware preset dispatch into `score_quality_table()` and `ghibli qc-index`.

### V1.4 — Lesion-Robust `Q_abs` (With `exclude_mask` & Mask-Free Clinical Fallback)
- **Gap:** Unmasked `Q_abs` is depressed by large strokes (`ρ = -0.783`) and WMH (`-0.667`), whereas lesion masks rarely exist prior to QC.
- **Deliverables:**
  - Benchmark `Q_abs` with `exclude_mask` across `Stage 3A` (`n = 145`) and `WMH 2017` (`n = 170`).
  - Prototype and evaluate a **mask-free clinical fallback** (e.g., automated hemispheric-asymmetry / intensity-outlier exclusion mask or `top3_culprits` pathology-vs-artifact classifier).

---

## Track V2 — External Multi-Site, Multi-Vendor Human-Rated QC Validation
- Evaluate frozen `T1w` `(Q_abs, Q_rel_pct)` zero-shot on a large heterogeneous multi-site/multi-vendor human-rated cohort (**HBN-POD2**, **CoRR/QAP**, and/or DUA cohorts **ADNI** / **ABCD**).
- Measure unseen-site AUC, cross-site clean FPR variance, cross-lifespan drift (pediatric vs. aging), and `ECE`/Brier calibration vs. official `MRIQC 24.0.2`.

---

## Track V3 — Blinded Human-Rater Realism & Triage Audit
- Generate a blinded evaluation pack (`~80–120` scans, `acq_blinded` mode) mixing real `MR-ART` / `DS030` / clinical lesion scans with `ghibli`-simulated `Motion3D`, `Ghosting3D`, `BiasField`, `RicianNoise`, `GibbsRinging`, and transplanted lesions.
- Collect blinded ratings from `2–3` neuroimaging QC raters:
  1. Real-vs-simulated distinguishability (Turing realism check).
  2. Severity-grade monotonicity across non-motion artifacts.
  3. Agreement ($\kappa$ / QWK) between blinded human triage and `ghibli`'s 4-quadrant `(Q_abs, Q_rel_pct)` calls + `top3_culprits`.

---

## Track V4 — Expanded Downstream Pipeline & Compound-Artifact Coverage
- **DWI downstream closure:** Run `QSIPrep` + DTI (`FA`/`MD`) / CSD tractography metrics across `ghibli` DWI artifact ramps (`motion_4d`, `eddy_currents_dwi`, `dwi_slice_dropout`, `nyquist_n2_ghost`) and evaluate `Q_abs`/`Q_rel` gating.
- **Scale `FastSurfer` (`n = 30 → n ≥ 100`):** Multi-site calibration of `Q_abs` vs. cortical thinning & surface Euler number with tight CIs.
- **Non-motion & compound artifacts:** Run `motion_3d + bias_field + rician_noise`, `gibbs_ringing`, `anisotropy`, and `defacing_damage` through `FastSurfer` and `SynthSeg 2.0`.

---

## Track V5 — In-the-Wild BIDS & Deployment Hardening
- **Messy BIDS torture suite (`5–10` unseen OpenNeuro datasets):** Missing JSON sidecars (`infer_bids_site_labels` fallback), non-RAS orientations, 2D anisotropic clinical `T2w`/`FLAIR`, vendor air-masked / skull-stripped / defaced scans, multi-echo BOLD, multi-shell DWI.
- **Containerized BIDS-App (`Docker`/`Apptainer`):** Clean-environment CPU vs. GPU `ghibli replay` bit-exact verification and `1,000+` scan end-to-end runtime/memory scaling benchmark.

---

## Boundary with `toho`
- Harmonization extensions (`BW-OT-LS`, nested REML, `adapt_unseen_site`, 2-round federated `BW-OT`, continuous nuisance conditioning, multi-batch nesting) live exclusively in [`toho/docs/ROADMAP.md`](../../toho/docs/ROADMAP.md).
- `ghibli` retains only a lightweight compatibility/regression test once `ghibli.harmonization.distributional` wraps `toho`.
