# Step 2B: Empirical Bounds, Open Multi-Site Datasets & Site-vs-Session Variance Review

> **Status:** Initial literature & open-dataset pass (working reference for independent review and user annotation prior to Stage 2 / Priority 3 synthesis).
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

## Independent Exploration & User Notes (To Incorporate Before Stage 2)

Use this checklist to record findings from your independent exploration before we finalize the Stage 2 (`benchmarks/03_harmonization_benchmark.py`) design and `sites_catalog.yaml` updates:

- [ ] **Dataset selection for Stage 2 external validation:** Confirm which open traveling-subject dataset(s) to download locally under `<local_data_dir>/` (e.g., `ON-Harmony ds004712` via OpenNeuro/DataLad, `SRPBS`, and/or `SPINS ds003011`).
- [ ] **Site-level vs. session-level decomposition priorities:** Decide whether `SiteProfileConfig` should be extended to include optional scanner-level EPI/DWI defaults (and explicit site-vs-session decomposition for bias field & noise) before Stage 2, or keep Stage 2 structural-first (`T1w`) and stage 4D site parameters in a follow-up.
- [ ] **Artifact bounds to refine next:** Flag which of the remaining 16 artifacts (if any) should be re-anchored to zero-intercept curves or empirical ranges alongside `sites_catalog.yaml` before running Stage 2.
- [ ] **Additional papers / datasets from user review:** *(Add references, local dataset paths, or parameter notes here for synthesis.)*
