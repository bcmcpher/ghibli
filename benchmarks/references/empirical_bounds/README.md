# Step 2B: Empirical Bounds, Open Multi-Site Datasets & Site-vs-Session Variance Review

> **Status:** Completed — Stage 2 (Phases 2.0–2.3), Stage 2B cross-site QC transfer, deterministic `ghibli replay`, BOLD IQM v2 alignment, and both Wave 1 & Wave 2 artifact calibrations are implemented and verified (`55/55` tests passing). Retained here as the permanent empirical reference archive.
> **Purpose:** Ground `ghibli`'s multi-site scanner profiles (`configs/sites_catalog.yaml`, `SiteProfileConfig`) and all 17 artifact severity curves in **real empirical ranges observed in traveling-subject ("human phantom"), physical phantom, and multi-site clinical cohorts**—avoiding circular validation against ComBat/CovBat statistical assumptions.

---

## Document Index

| Document | Focus | Intended Use |
| :--- | :--- | :--- |
| [01_traveling_subject_and_phantom_datasets.md](01_traveling_subject_and_phantom_datasets.md) | **Open Traveling-Subject & Physical Phantom Datasets** | Actionable catalog of publicly accessible multi-site human & physical phantom datasets (`ON-Harmony ds004712`, `SRPBS`, `SPINS ds003011`, `SIMON`, `DWI THP ds000206`, `MUSHAC`, `ISMRM/NIST`, `ADNI Magphan`, `fBIRN`) with accessions, modalities, vendor coverage, and DataLad/portal download paths. |
| [02_site_vs_session_variance.md](02_site_vs_session_variance.md) | **Site/Scanner-Level vs. Session/Subject-Level Variance** | Explicitly separates properties tied to a **scanner/site hardware+protocol baseline** (e.g., $B_1$ receive/transmit shading, coil thermal noise & $g$-factor, reconstruction PSF, $B_0$ PE bandwidth, gradient eddy currents) from **session/subject stochastic deviations** (motion, positioning-induced bias shifts, drift, spikes), audits `ghibli`'s current `SiteProfileConfig`, and proposes how site profiles should compose with per-session artifacts. |
| [03_artifact_physical_bounds.md](03_artifact_physical_bounds.md) | **Observed Empirical Bounds Across All 17 `ghibli` Artifacts** | Code-to-literature audit comparing every `ghibli` artifact's current $s \in [0, 1]$ parameter formulas against observed clinical typical ranges, extreme tails, and key citations—flagging likely over-/under-calibrated defaults and missing zero-intercepts/overrides. Includes a lower-priority appendix on **Pathology / Lesion & Tumor Mappings** (BraTS, ATLAS v2.0, WMH). |

---

## Executive Highlights from This Initial Pass

1. **Directly usable open BIDS traveling-subject datasets exist right now (no restrictive DUA required):**
   - **Top pick for multi-vendor 3T structural + fMRI + DWI:** **ON-Harmony (`OpenNeuro ds004712`)** — 20 traveling subjects across **6 scanners and all 3 major vendors (Siemens, GE, Philips)** with **within-scanner scan-rescan repeats**, UK Biobank-aligned T1w/T2w/dMRI/rs-fMRI/SWI in BIDS. Directly separates between-scanner vs. within-scanner variance!
   - **Top pick for immediate IQM-level cross-site benchmarking:** **SRPBS Traveling Subject** — 9 subjects × 12 3T scanners (411 scans, BIDS, ~19.1 GB) and **ships precomputed MRIQC `group_T1w.tsv` & `group_bold.tsv`**.
   - **Top pick for multi-vendor + hardware-upgrade longitudinal T1w/BOLD/DWI:** **SPINS Traveling Human Phantoms (`OpenNeuro ds003011`)** — 4 subjects scanned annually across GE 750w, Siemens Tim Trio, and upgraded Siemens Prisma.
   - **Top pick for extreme cross-platform / 1.5T+3T span:** **SIMON** (CONP / INDI) — 1 subject × 73+ sessions across 30+ scanners over 15+ years.
   - **Physical phantoms for pure hardware bounds (zero biological motion):** **ISMRM/NIST System Phantom** (public on `data.nist.gov`), **ADNI Magphan** (LONI IDA), and **fBIRN agar phantom** (Friedman & Glover 2006 bounds for drift, Nyquist ghosting, Weisskoff stability, tSNR).

2. **Site-level vs. session-level audit of `ghibli`'s current `SiteProfileConfig`:**
   - `ghibli` already splits site physics into a persistent site baseline (`SiteProfileConfig`) + small per-session stochastic perturbation (`jitter_scale`), which is structurally on the right track for structural T1w/T2w (`contrast_gamma`, `psf_sigma_vox`, `bias_coeffs`, `coil_count`, `noise_sigma_rel`, `g_factor_strength`, `voxel_scale`).
   - **Three concrete gaps surfaced by the literature review:**
     1. **`configs/sites_catalog.yaml` `psf_sigma_vox` for `GE_15T_8ch` (`[0.70, 0.70, 0.95]`) and `Philips_3T_16ch` (`[0.40, 0.45, 0.75]`)** may over-blur relative to real 3T/1.5T MPRAGE FWHM spreads (should be checked directly against `ON-Harmony ds004712` / `SRPBS` MRIQC `fwhm_*` IQRs!).
     2. **Scanner-tied vs. session-tied composition of `bias_field` and `rician_noise`:** Currently, applying `SiteProfileConfig` AND a per-session `bias_field` or `rician_noise` artifact multiplies/adds them independently without sharing coil geometry or reporting the site-vs-session variance split in `manifest.tsv`. Moreover, real 3T transmit/receive $B_1$ shading ($\pm 15\text{–}30\%$) is **stronger at 3T than 1.5T ($\pm 5\text{–}10\%$)** — notice `configs/sites_catalog.yaml` currently has *larger* `bias_coeffs` on `GE_15T_8ch` (`[-0.16, 0.14, -0.10]`, order 3) than on `Siemens_3T_32ch` (`[0.10, -0.06, 0.08]`, order 2), which is **inverted relative to 1.5T vs. 3T $B_1^+$ dielectric physics**!
     3. **4D EPI/DWI scanner-level baselines are not yet represented in `SiteProfileConfig`:** Scanner PE bandwidth (`epi_susceptibility`), gradient coil eddy currents (`eddy_currents_dwi`), baseline EPI Nyquist ghosting (`nyquist_n2_ghost`), and gradient-heating drift rate (`temporal_drift`) all have substantial site/scanner-level fixed components in real multi-site studies.

3. **Artifact physical bounds audit across all 17 artifacts:**
   - `motion_3d` is now empirically calibrated against MR-ART (Stage 1B, commit `93dd7e9`) with zero-intercept power law and unrestricted overrides.
   - Several other artifacts still have **non-zero step intercepts at $s \to 0^+$** or potentially hot defaults worth inspecting against real multi-site cohorts before Stage 2:
     - `rician_noise`: `sigma_rel = 0.018 + 0.22 * s^1.2` (starts at ~1.8% SNR≈55 and jumps to 24% SNR≈4; mild clinical 3T noise variation is ~0.5%–3%, extreme noisy clinical 1.5T/accelerated is ~5%–15%).
     - `bias_field`: `target_log_span = 0.20 + 0.90 * s` (`p95/p5` ratio `1.22×` at $s \to 0^+$ up to `3.00×` at $s = 1.0$; realistic clinical 1.5T/3T is `~1.10×–1.70×`, extreme 3T/7T/uncorrected surface coil is `~2.0×–3.0×`).
     - `temporal_drift`: `linear_amp = 0.02 + 0.14 * s` (`±4%` to `±32%` peak-to-peak across a run; fBIRN / modern 3T clinical drift is typically `0.5%–3%` over a 5–10 min run, extreme heating/7T `5%–15%`).
     - `nyquist_n2_ghost`: `phase_err = 0.18 + 1.15 * s` rad (already ~9% ghost intensity at $s \to 0^+$ and ~60% at $s = 1.0$; clinical EPI N/2 ghosting is typically `1%–5%` passing, `5%–15%` moderate, `>20%` severe).
     - `eddy_currents_dwi`: `max_shear = 0.015 + 0.075 * s` (`1.5%–9.0%`) and `max_scale = 0.015 + 0.065 * s` (`1.5%–8.0%`) — clinical modern 3T actively-shielded scanners are typically `0.5%–3%` (up to `5%` at high-$b$ or older hardware).

---

## Decisions Recorded & Synthesized for Stage 2

- [x] **Dataset selection for Stage 2 external validation:** Agreed
  - **ON-Harmony (`OpenNeuro ds004712`):** Primary multi-vendor 3T + within-scanner repeat anchor (`T1w`, `T2w`, `dMRI`, `rs-fMRI`, `SWI`); acquire via `datalad`.
  - **SRPBS Traveling Subject:** 12 scanners (Siemens, GE, Philips) + precomputed MRIQC TSVs (`T1w`, `rs-fMRI`); `.tar.gz` archive currently downloading to `<local_data_dir>/`.
  - **SPINS (`OpenNeuro ds003011`):** Longitudinal multi-vendor + **mid-study scanner upgrade (`Siemens Tim Trio → Siemens Prisma`)** quantification (`T1w`, `DWI`, `BOLD`); acquire via `datalad`.
  - **SIMON:** **Optional / low priority** (1.5T vs. 3T is less central for modern 3T research cohorts). Only pull a tiny isolated 1.5T-vs-3T T1w comparison subset if disk footprint is minimal; otherwise rely on published 1.5T literature bounds for legacy profile checks.
- [x] **Site-level vs. session-level decomposition priorities:**
  - `SiteProfileConfig` **will include optional scanner-level EPI/DWI defaults in Stage 2** (`epi_susceptibility_baseline`, `nyquist_ghost_baseline`, `drift_rate_baseline`, `eddy_baseline_scale`, `epi_pe_direction`, all defaulting to backward-compatible no-ops).
  - **Explicit site-vs-session decomposition for `bias_field` and `rician_noise`** (site coil-profile coupling, inherited `coil_count`/`g_factor_strength`, excess-variance accounting, and split variance logging in `manifest.tsv`) **will be implemented in Stage 2**.
- [x] **Artifact bounds to refine next:** Synthesized into **Wave 1 (Stage 2 coupled)** vs. **Wave 2 (optional follow-up)** in [03_artifact_physical_bounds.md](03_artifact_physical_bounds.md#L41-L55) *(pending quick confirmation of Wave 1 vs. Wave 2 scope)*.
- [x] **Additional papers / simulation frameworks from user review:** Synthesized into **Appendix B** of [03_artifact_physical_bounds.md](03_artifact_physical_bounds.md#L83-L95) (`SNAKE` fMRI simulator, `Khanal et al. 2017 / PMC5360759` longitudinal volumetric change, `MRIsim.jl`/`KomaMRI.jl`, Meta `active-mri-acquisition`, `CMPB 2024` U-Net acquisition mapping, and `Corsmed` 5-type simulator taxonomy).

---

## Refined Stage 2 Execution Plan

| Phase | Deliverable | Scope & Concrete Objectives |
| :--- | :--- | :--- |
| **Phase 2.0** | **Local Dataset Ingestion & Inventory** | 1. Finish & unpack `SRPBS_TS.tar.gz` into `<local_data_dir>/srpbs/` and inspect its precomputed MRIQC `group_T1w.tsv` / `group_bold.tsv`.<br>2. Install `ON-Harmony (ds004712)` and `SPINS (ds003011)` via `datalad` into `<local_data_dir>/` (using selective `datalad get` on BIDS metadata + needed modalities to manage disk space).<br>3. *(Optional)* Only if tiny and self-contained, pull a minimal 1.5T-vs-3T T1w pair from `SIMON`; otherwise skip. |
| **Phase 2.1** | **Empirical Multi-Site & Scan-Rescan Variance Extraction** (`benchmarks/03a_empirical_site_variance.py`) | 1. Extract `ghibli` IQMs on `ON-Harmony` (T1w + BOLD + DWI), `SPINS` (T1w + BOLD + DWI, isolating the **Trio → Prisma hardware upgrade**), and `SRPBS` (T1w + BOLD, cross-validating against SRPBS's precomputed MRIQC TSVs).<br>2. Decompose observed IQM variance into $\sigma^2_{\text{subject}}$, $\sigma^2_{\text{site/vendor}}$, $\sigma^2_{\text{upgrade}}$, and $\sigma^2_{\text{session/retest}}$ (location shifts, scale ratios, and **within-site IQM covariance matrices**).<br>3. Export lightweight aggregate targets to `benchmarks/references/stage2_empirical_site_targets.json` (no subject-level rows). |
| **Phase 2.2** | **Site-vs-Session Architecture, 4D Site Defaults & Wave 1 Artifact Calibration** | 1. Extend `SiteProfileConfig` (`src/ghibli/config.py`, `src/ghibli/sites/profiles.py`) with optional, backward-compatible 4D EPI/DWI scanner baselines (`epi_susceptibility_baseline`, `nyquist_ghost_baseline`, `drift_rate_baseline`, `eddy_baseline_scale`, `epi_pe_direction`).<br>2. Implement explicit site-vs-session composition for `bias_field` (site coil-profile perturbation + `site_inu_span` / `session_inu_span` logging) and `rician_noise` (inheriting active site `coil_count` & `g_factor_strength` + 3-tier quadrature noise accounting in `manifest.tsv`).<br>3. Calibrate Wave 1 artifacts (`bias_field`, `rician_noise`, `nyquist_n2_ghost`, `temporal_drift`, `eddy_currents_dwi`, `rf_spike`) to smooth zero-intercept curves + `amplitude_scale` overrides (informed by `SNAKE` / fBIRN / traveling-subject bounds).<br>4. Re-anchor `configs/sites_catalog.yaml` to Phase 2.1 empirical targets—fixing the inverted 1.5T/3T $B_1$ bias, tuning `psf_sigma_vox`, adding 4D baselines, and adding a realistic **3T scanner-upgrade pair** (`Siemens_3T_Trio` vs. `Siemens_3T_Prisma`) alongside Siemens/GE/Philips 3T profiles. |
| **Phase 2.3** | **Non-Circular Multi-Site Harmonization Benchmark** (`benchmarks/03_harmonization_benchmark.py`) | 1. Benchmark `ghibli`'s simulated multi-site IQM distributions (mean shift, variance ratio, covariance distance, site-decoder AUC) directly against real traveling-subject distributions from `ON-Harmony`, `SRPBS`, and `SPINS`.<br>2. Evaluate `ComBat` and `CovBat` harmonization on both **real traveling-subject cohorts** and **`ghibli` multi-site simulations** (with and without injected session artifacts): verify site-effect suppression, covariance alignment, and **preservation of true defect/QC sensitivity**.<br>3. Save tracked aggregate summary to `benchmarks/references/stage2_harmonization_baseline.json` and update `benchmarks/README.md`. |
| **Stage 3 (Roadmap)** | **Biological Ground Truth & High-Fidelity Extensions** | Deferred until after Stage 2: (a) **Pathology/Lesion injection** (BraTS, ATLAS v2.0, WMH) to measure false-positive QC rejection; (b) **Longitudinal volumetric change / atrophy** (Khanal et al., 2017 / `PMC5360759`) to test whether harmonization & QC preserve true atrophy across scanner upgrades; (c) optional cross-validation of 4D BOLD trajectories against `SNAKE` (`mind-inria/snake-fmri`). |
