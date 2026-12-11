# `ghibli` Post-Split Validation Roadmap

> **Scope:** Validation roadmap for **`ghibli`** following the separation of Bures-Wasserstein Optimal Transport (`BW-OT`) harmonization development into the standalone [`toho`](../../toho/docs/ROADMAP.md) package.
> **Core `ghibli` Identity:** Fast, blind multimodal MRI IQMs + Dual-Index Scanner-Invariant QC (`Q_abs` + `Q_rel_pct`) anchored by a causal, bit-exact replayable MRI artifact and pathology simulator.

---

## Priority Queue (Recommended Execution Order)

| Priority | Track | Goal | Data Readiness |
| :---: | :--- | :--- | :--- |
| **1 (Completed)** | **Track V1 — Dual-Index Calibration & Core Gaps** | Fix `Q_rel_pct` ceiling/small-$N$ miscalibration, account for `Q_abs` upper-tail skew, add `BOLD`/`DWI` `Q_abs` presets, and validate lesion-robust `Q_abs` | **Completed (`13a` + `13b`)** |
| **2** | **Track V2 — External Multi-Site Human-Rated QC** | Zero-shot multi-vendor human-rated external validation + probability calibration (`HBN-POD2`, `CoRR`/`QAP`, `ADNI`/`ABCD`) | Requires dataset fetch |
| **3** | **Track V3 — Blinded Human-Rater Realism & Triage Audit** | Blinded human QC rater study on mixed real + `ghibli` scans (Turing check, severity monotonicity, 4-quadrant agreement) | Uses existing `MR-ART`/`DS030`/lesions + `ghibli` |
| **4** | **Track V4 — Expanded Downstream & Compound Artifacts** | Close DWI downstream loop (`QSIPrep` → DTI/tractography), scale `FastSurfer` (`n ≥ 100`), test non-motion & compound artifacts | Containerized pipelines ready locally |
| **5** | **Track V5 — In-the-Wild BIDS & Deployment Hardening** | Messy OpenNeuro BIDS edge-case torture suite + packaged `Docker`/`Apptainer` BIDS-App & HPC `ADNI`/`PPMI` batching | HPC sharding/merge ready ([`hpc_batch_workflow.md`](hpc_batch_workflow.md)); container build deferred |
| **6 (Completed)** | **Track V6 — Recoverable 4D Biological Signals & PD Tremor Physics** | Recoverable BOLD (`RSFC`/HRF) & DWI (`fwDTI`/DTI) biological injectors, single-ref/population cohort API, targeted defect rules, & PD `4–6 Hz` tremor preset | **Completed (`14a` + `v6.3`)** |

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

### V1.3 — Validated Multimodal `Q_abs` Presets (`BOLD` & `DWI`) & Auto-Dispatch — *Completed*
- **Implemented (`src/ghibli/iqm/quality_index.py`, `src/ghibli/iqm/__init__.py`):**
  - Added convex physics-sign bounds (`sign_constrained=True` via `L-BFGS-B` box constraints from `ARTIFACT_DIRECTION`) and updated `DWI_TIER1_SELF_NORMALIZED` + `ARTIFACT_DIRECTION` to match every real `extract_diffusion_iqms` column (`wm2max = -1`, `mean_fd`, `max_fd`, `b0_drift_pct`, `gsr_x/y_b0`, `spikes_ppm`, `interleaved_slice_ratio`, `mppca_rank_ratio`).
  - Shipped **`DEFAULT_BOLD_Q_ABS_PRESET`** (`SRPBS` 12 scanners, `n=405`, `lambda_site=15.0`, `sign_constrained=True`) and **`DEFAULT_DWI_Q_ABS_PRESET`** (`ON-Harmony` 8 scanners, `n=165`, FSL `eddy_qc` targets, `lambda_site=1.0`, `sign_constrained=True` + deterministic physical `.bvec` `gradient_table_ratio` invariant).
  - Wired unified `load_default_q_abs_model(modality=...)` automatic modality dispatch (`T1w`/`T2w`/`FLAIR`, `bold`, `dwi`) into `score_quality_table()` and `ghibli qc-index`.
- **Verified results (`benchmarks/13b_multimodal_and_lesion_qabs_audit.py` → [`validation_v1_multimodal_and_lesion_qabs.json`](../benchmarks/references/validation_v1_multimodal_and_lesion_qabs.json)):**
  - *`BOLD Q_abs`:* `SRPBS` 12-scanner LOSO `AUC = 0.8677`; cuts unseen `ON-Harmony` 6-scanner `Site η²` `0.707 → 0.304` (`2.3×`); external zero-shot `fMRIPrep 24.1.1 + XCP-D` corrupted-run `AUC = 0.8646` (vs. unconstrained `0.375`, `Motion4D = 1.000`, `Ghost+Drift = 0.729`, `ρ(FD) = -0.550`).
  - *`DWI Q_abs`:* `ON-Harmony` 8-scanner LOSO `AUC = 0.6585` (vs. unconstrained `0.314`); external zero-shot `SPINS` `QSIPrep 1.0.1 + FSL eddy` **`ρ(mean_fd) = -0.798`**, `ρ(eddy_sd) = -0.360`, and **`12/12` flipped `.bvec` `AUC = 1.000`** (`median 74.3 → 0.28`).

### V1.4 — Lesion-Robust `Q_abs` (`exclude_mask` & Mask-Free Clinical Preset) — *Completed*
- **Implemented (`src/ghibli/iqm/quality_index.py`, `src/ghibli/cli.py`):**
  - Upgraded `DEFAULT_T1W_Q_ABS_PRESET` with `sign_constrained=True` (`ABIDE-I` 17-site LOSO `0.7630 → 0.7715`, `MR-ART 1v3 = 0.9603`, `FastSurfer` Euler Pearson `r: 0.882 → 0.913`, `tumor ρ(vol): -0.200 → -0.017`).
  - Added mask-free clinical pathology-tolerant **`DEFAULT_T1W_CLINICAL_Q_ABS_PRESET`** (`load_default_t1w_q_abs_model(clinical_lesion_robust=True)` & CLI `ghibli qc-index --clinical-lesion-robust`), trained strictly on `ABIDE-I` (zero lesion scans in training) excluding tissue-PVE/CJV features (`rpve_*`, `cjv`) violated by large focal strokes, WMH, and surgical cavities.
  - Benchmarked oracle `exclude_mask` (boosts full-43 `stroke` `Q_abs` median `43.0 → 60.4`, halves `tumor ρ -0.217 → -0.117`) and documented an honest negative control for un-aligned raw voxel midsagittal flipping (`Dice = 0.03` on tilted clinical stroke scans despite `0.00 cm³` healthy FPR).
- **Verified results (`benchmarks/13b_multimodal_and_lesion_qabs_audit.py` + `benchmarks/13c_stage3a_wmh_full43_lesion_audit.py`):**
  - *Full-43 5-cohort clinical re-extraction (`n = 315`: `145` Stage 3A focal + `170` 5-scanner `WMH 2017`, [`validation_v1_stage3a_wmh_full43_lesions.json`](../benchmarks/references/validation_v1_stage3a_wmh_full43_lesions.json)):*
    - Overall across all `315` real clinical patients: `std_unmasked ρ(vol) = -0.2528` → `std_exclude_mask -0.1929` (eliminating `BTC tumor` bias `-0.1377 → +0.0023` and lifting `ARC stroke` median `42.4 → 46.2`, `<50: 72.5% → 60.0%`) → **mask-free `t1w_clinical ρ(vol) = +0.0061` (zero net volume bias!)**.
    - `WMH 2017` 5-scanner (`n = 170`): `std_unmasked -0.4340` → `std_exclude_mask -0.3701` → **mask-free `t1w_clinical -0.1137` (`3.8×` reduction)** → `clinical_exclude_mask -0.0875` (`5.0×`).
    - `Bonn FCD` (`n = 40`): `-0.1745` → **`+0.0116`** mask-free.
  - *Matched `n = 36` multi-pathology panel ([`validation_v1_multimodal_and_lesion_qabs.json`](../benchmarks/references/validation_v1_multimodal_and_lesion_qabs.json)):* Mask-free `t1w_clinical` retains `ABIDE-I LOSO = 0.7167`, `DS030 = 0.6939`, `MR-ART 1v3 = 0.8874`.

---

## Compute & Disk Sizing Reference (Remaining Local Additions + HPC ADNI)

Grounded in measured workstation timings (`RTX 5080`, 16 CPU cores, 123 GiB RAM, `1.7 TB` free on `/media/data`):
- `ghibli` blind IQM extraction: `T1w ≈ 3.1–5.3 s/scan` effective on 4–8 CPU workers (`~1.2 s/scan` on GPU EVAC+), `BOLD ≈ 11.6 s/run` (4D), `DWI ≈ 6–12 s/scan`.
- `FastSurfer` GPU (`recon-surf`, RTX 5080): `~5–8 min/scan`, `~300–450 MB/subject` permanent derivatives (`~200 MB` temp).
- `QSIPrep 1.0.1 + FSL eddy_openmp` (CPU, 4 threads/job × 3 parallel jobs): `~4–6 min/scan`, `~200–300 MB/scan` derivatives + `~1 GB/scan` transient workdir (deleted after run).

| Addition | Scale | Raw Disk | Derivatives + Scratch Disk | Compute (This Workstation) |
| :--- | :--- | :---: | :---: | :--- |
| **1. `FastSurfer` GPU (`DS030` + compound `ghibli`)** | `100–265` `DS030` + `30` compound | `0 GB` (staged) | `50–130 GB` perm + `15 GB` work | `11–35 h` on RTX 5080 (`~1–2` overnight runs) |
| **2. `QSIPrep 1.0.1` + `MRtrix3`/`DTI` (DWI downstream)** | `24–36` DWI runs | `0 GB` (staged) | `8–12 GB` perm + `30–40 GB` work (purgeable) | `2.5–4 h` on 12 CPU cores |
| **3. `HBN-POD2` (T1w + optional BOLD/DWI)** | `~2,600` T1w (`~4,500` w/ BOLD+DWI) | `25–35 GB` (T1w) / `180–250 GB` (all) | `< 1 GB` IQMs/scores | `~2.5–3.5 h` (T1w, 8 CPU) or `~45 min` (GPU); `+6–10 h` if BOLD+DWI |
| **4. `MASiVar` (`OpenNeuro ds003416`, DWI)** | `~315` multi-vendor DWI runs | `15–25 GB` | `< 0.5 GB` IQMs/scores | `~35–50 min` on 8 CPU cores |
| **5. `CoRR` (`n~1,500`) or `AOMIC` (`n~1,370`)** | `1,370–1,500` multimodal | `60–110 GB` (T1w+BOLD) / `~15 GB` (T1w only) | `< 1 GB` IQMs/scores | `~1.5–2 h` T1w (`+3–5 h` BOLD) on 8 CPU cores |
| **6. `7T` (`AHEAD`/`ds002702`) + 5 messy OpenNeuro BIDS** | `~150–250` scans | `15–35 GB` | `< 0.5 GB` IQMs/scores | `~15–30 min` on 8 CPU cores |
| **Total (All 6 local additions)** | — | **`~115–205 GB` (T1w+DWI+selected BOLD)** (up to `~420 GB` full) | **`~60–145 GB` perm** (fits easily in `1.7 TB` free) | **`~1–2` days** wall-clock |

### Containerized `ghibli` on Work HPC Cluster (`ADNI`)
- **Container footprint:** Single rootless Apptainer `.sif` image (`python:3.12` + `ghibli[cpu]` or `ghibli[cu128]` + pre-cached EVAC+ weights): **`~2.5 GB` (CPU-only)** or **`~6.5 GB` (CUDA)**.
- **Per-job resource profile (SLURM array, e.g., `50–100` subjects/task):**
  - *CPU array task (recommended for massive HPC throughput — zero GPU queue wait!):* `4` CPUs, `12–16 GB` RAM (`~2.5–3.5 GB/worker` peak for 3D N4+EVAC+ / 4D BOLD/DWI), `--workers 4 --device cpu`. Throughput: `~50–70` T1w/hour per array task (`~20–30` BOLD/DWI/hour).
  - *GPU array task (optional if GPU queue is idle):* `1` GPU + `2` CPUs + `12 GB` RAM, `--workers 1 --device cuda` (`~1.2 s/T1w`, ~`2,500–3,000` T1w/hour/GPU).
- **Total compute & disk for ADNI scales (read-only mount of existing HPC ADNI BIDS):**
  - *`5,000` sessions (e.g., ADNI1/GO/2 T1w):* `50` SLURM array tasks × `4` CPUs → **`~1.5–2 h` wall-clock** (`~350` CPU-hours total); output TSVs + plots = **`< 25 MB`**!
  - *`15,000` sessions (full ADNI1–4 longitudinal T1w + FLAIR):* `100` SLURM array tasks × `4` CPUs → **`~2.5–3.5 h` wall-clock** (`~1,000` CPU-hours total); output TSVs + plots = **`< 80 MB`**!
  - *`30,000` multimodal scans (T1w + FLAIR + BOLD + DWI):* `150` SLURM array tasks × `4` CPUs → **`~4–6 h` wall-clock** (`~2,800` CPU-hours total); output TSVs + audit plots = **`< 200 MB`**, scratch = **`0 GB`** (streaming read-only NIfTI ingestion, no intermediate image writes!).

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
- **OpenNeuro PD Mini-Consortium (`13d`, DONE):** `ds001907` (`18` T1w, `127` BOLD, `16` DWI), `ds004392` (`58` T1w, `58` BOLD, ages `55.1–89.0`, full `58/58` leading-zero-fixed join), `ds000245` (`45` T1w, `45` BOLD, CTL/ODN/ODP) — `367/367` scans extracted cleanly via sharded CPU extraction (`5.7 min` on 8 cores, 0 crashes), archived in [`benchmarks/references/validation_v5_openneuro_pd_initial_pass.json`](../benchmarks/references/validation_v5_openneuro_pd_initial_pass.json).
- **Aging-Invariant `T1w Q_abs` Promotion (`13e`, DONE):** Diagnosed healthy-aging T1w drift (`ds004392` `ρ = -0.520` vs. same-session `BOLD fd_mean ρ = +0.003`; identical `-7.5` pts/decade drift in `OASIS-2 CN 60–97`) and added external `bio_ref_df` regularization (`IXI` unlabeled `n = 563`, ages `20–86`) in [`src/ghibli/iqm/quality/q_abs.py`](../src/ghibli/iqm/quality/q_abs.py), archived in [`benchmarks/references/validation_v5_aging_invariant_qabs.json`](../benchmarks/references/validation_v5_aging_invariant_qabs.json). All built-in candidate presets are registered in `Q_ABS_PRESET_REGISTRY` (`ghibli list-presets` / `ghibli qc-index --preset <name>`) and summarized below for final pre-release pruning:

| Preset (`--preset`) | Modality | Feats | $\lambda_{\text{site}} / \lambda_{\text{bio}}$ | Build & Reference Cohorts | Target Use Case |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`t1w_default`** *(default)* | `T1w` | 17 | `5 / 25` | `ABIDE-I` (`n=1,101`, 17 sites) + unlabeled `IXI` (`n=563`, `[age, age²]`) | General-purpose cross-scanner & lifespan-balanced T1w QC (`ABIDE 0.778`, `FastSurfer r=0.937`, flat `IXI`, `-41%` aging slope, `-42%` lesion bias) |
| **`t1w_lifespan_linear`** | `T1w` | 17 | `5 / 25` | `ABIDE-I` (`n=1,101`) + unlabeled `IXI` (`n=563`, linear `[age]`) | High-motion-sensitivity lifespan compromise (`MR-ART 1v3 = 0.951`, `FastSurfer r = 0.939`, flat linear `IXI`) |
| **`t1w_motion_sensitive`** | `T1w` | 17 | `5 / 0` | `ABIDE-I` (`n=1,101`, 17 sites) only | Max T1w head-motion sensitivity (`MR-ART 1v3 = 0.960`, `DS030 = 0.712`) for narrow-age / pediatric / young-adult studies |
| **`t1w_clinical`** *(`--clinical-lesion-robust`)* | `T1w` | 13 | `5 / 25` | `ABIDE-I` (`n=1,101`, no `rpve_*/cjv`, 0 lesions) + unlabeled `IXI` (`[age, age²]`) | Mask-free clinical, aging, PD/AD (`PPMI`/`ADNI`), and focal/WMH lesion T1w QC (`OASIS-2 CN -1.1 pts/dec`, `WMH170 ρ = -0.070`, `Les315 ρ = +0.041`) |
| **`t1w_clinical_abide_only`** | `T1w` | 13 | `5 / 0` | `ABIDE-I` (`n=1,101`, no `rpve_*/cjv`) only | Pre-IXI baseline mask-free clinical comparator (`13b`/`13c` reference) |
| **`t1w_legacy_logit`** | `T1w` | 17 | `5 / 0` | `ABIDE-I` (`n=1,101`, unconstrained `logit`) | Pre-V1.1 symmetric logistic reproducibility baseline |
| **`bold_default`** *(default)* | `bold` | 12 | `15 / 0` | `SRPBS` (`n=405`, 12 scanners, multi-axis external MRIQC QA targets) | Cross-scanner BOLD fMRI motion, ghosting, and spike/drift QC (`SRPBS 0.868`, `fMRIPrep Motion4D 1.000`, empirically age-invariant) |
| **`dwi_default`** *(default)* | `dwi` | 14 | `1 / 0` | `ON-Harmony` (`n=165`, 8 scanners, FSL `eddy_qc` QUAD) + `.bvec` flip invariant | Cross-scanner DWI motion, slice-dropout, eddy, and `.bvec` flip QC (`SPINS FD ρ = -0.798`, flip `AUC = 1.000`) |

- **HPC `ADNI` & `PPMI` Batching Workflow:** Native subject-level array sharding (`ghibli extract-iqms --shard-index --num-shards`), embedded `sidecar_site` hardware fingerprinting, leading-zero-safe `ghibli merge-iqms`, and chained SLURM workflow documented in [`docs/hpc_batch_workflow.md`](hpc_batch_workflow.md). Container build (`Apptainer.ghibli_cpu.def`) deferred until initial real-data pass is reviewed.
- **Queued Candidate Datasets (Decision After Initial PD Pass):**
  - **`OASIS-3`** (`n > 1,300`, ages `42–95`, multi-scanner `1.5T`/`3T` longitudinal `T1w`/`T2w`/`FLAIR`/`BOLD`/`DWI` + shipped FreeSurfer; also enables dedicated `T2w`/`FLAIR` `Q_abs` preset audit).
  - **`MASiVar` (`OpenNeuro ds003416`)** (`319` multi-scanner repeat `3T` DWI scans; `10×` expansion of external `DWI Q_abs` + repeat-session ICC).
  - **`AHEAD` (`7T` Adult Lifespan, `n = 105`, ages `19–80`)** (ultra-high-field `7T` $B_1^+$ + subcortical iron boundary test).
  - **`HBN-POD2`** (`n ≈ 2,600+` multi-site `1.5T`/`3T` human-rated pediatric/high-motion `T1w` + `BOLD`/`DWI`), **`CoRR`** (`30+` scanners scan-rescan ICC) / **`AOMIC`** (`n ≈ 1,370` Philips 3T), and `4–5` messy clinical OpenNeuro BIDS datasets.

---

## Track V6 — Recoverable 4D Biological Signal Simulation & PD Tremor Physics

> **Motivation:** While `Stage 3A` (lesions) and `Stage 3B` (ICV-conserving atrophy) inject definable, recoverable ground-truth biological effects into 3D structural scans, `ghibli`'s current 4D synthesis ([`src/ghibli/synthesis/modalities.py`](../src/ghibli/synthesis/modalities.py)) uses independent random smooth GM fields for BOLD and spatially uniform constant diffusivities (`d_par = 1.7e-3`, `d_perp = 0.25e-3`, zero free-water compartment) for DWI. Adding **definable, recoverable ground-truth 4D effects** (operable on *both* real and synthesized 4D scans via `PipelineStage.BIOLOGICAL_PRE`) enables exact end-to-end recovery benchmarks of artifacts, QC gating, denoising, and harmonization.

### V6.1 — BOLD Recoverable Biological Signal Injection (`src/ghibli/biology/bold_signal.py`) — *Completed (Initial Pass)*
- **Implemented (`src/ghibli/biology/bold_signal.py`, `src/ghibli/biology/recovery.py`, `src/ghibli/synthesis/modalities.py`):**
  - Canonical template-free 12-ROI RAS+ functional parcellation (Motor/Striatal, DMN, Visual/Salience) + optional external `parcellation_nifti`.
  - Upgraded `synthesize_bold_4d()` (`realism_mode="structured"` default) with `1/f^α` scale-free pink + smooth bandpass ZCA-whitened correlated timecourses, structured baseline correlation matrix, subtle global signal, and ventral T2* susceptibility shading.
  - Added `BoldSignalConfig` to `BIOLOGICAL_PRE` (bit-exact `ghibli replay`): exact variance-preserving RSFC correlation-transport (`R_target^{1/2} R_0^{-1/2}`) and additive SPM double-gamma HRF task activation (`mode="rsfc" | "task_hrf" | "both"`).
- **Verified (`benchmarks/14a_v6_4d_effect_recovery.py` → [`validation_v6_4d_effect_recovery.json`](../benchmarks/references/validation_v6_4d_effect_recovery.json)):**
  - *Real resting-state BOLD (`ds000245` `sub-CTL01`, `198` TRs):* RSFC `Δr` `-0.15 → -0.1500`, `-0.30 → -0.2970`, unmodified DMN drift `0.00000`, `tSNR` conserved (`54.76 → 54.76`), `|ΔQ_abs| ≤ 0.027` pts; Task HRF `β` `0.5% → 0.486%`, `1.5% → 1.477%`, `2.5% → 2.460%` (`|ΔQ_abs| ≤ 0.173` pts).

### V6.2 — DWI Recoverable Microstructure & Free-Water (`fwDTI`) Injection (`src/ghibli/biology/dwi_signal.py`) — *Completed (Initial Pass)*
- **Implemented (`src/ghibli/biology/dwi_signal.py`, `src/ghibli/biology/recovery.py`, `src/ghibli/synthesis/modalities.py`):**
  - Canonical RAS+ tract & deep-GM ROI masks (`corpus_callosum`, `cst_left/right`, `slf_left/right`, `substantia_nigra_left/right`, `striatum`) + optional `roi_mask_nifti`.
  - Upgraded `synthesize_dwi_4d()` (`realism_mode="fw_tracts"` default) to the two-compartment bi-tensor free-water (`fwDTI`) forward model with tract-specific FA/MD, spatially realistic `f_FW`, and anatomically placed crossing zones.
  - Added `DwiSignalConfig` to `BIOLOGICAL_PRE` (bit-exact `ghibli replay`) using analytical bi-tensor/DTI signal-ratio scaling (leaving `b=0` and non-ROI voxels untouched, with explicit multi-shell vs. single-shell `f_FW` identifiability guardrail).
- **Verified (`benchmarks/14a_v6_4d_effect_recovery.py` → [`validation_v6_4d_effect_recovery.json`](../benchmarks/references/validation_v6_4d_effect_recovery.json)):**
  - *Real multi-shell DWI (`ON-Harmony` `sub-03286`, `b=0/1000/2000`, `107` vols):* SN `Δf_FW` `+0.05 → +0.0419`, `+0.10 → +0.0823`, `+0.15 → +0.1224` (`|ΔQ_abs| ≤ 0.001` pts); CC `ΔFA_tissue` `-0.05 → -0.0524`, `-0.10 → -0.1004`, `-0.15 → -0.1437` (`|ΔQ_abs| ≤ 0.003` pts).

### V6.2b — Single-Reference / Population Cohort Variability API & Bit-Exact Replay (`src/ghibli/synthesis/population.py`, `cohort.py`) — *Completed (Initial Pass)*
- **Implemented:**
  - `synthesize_cohort()` now accepts **either** a BIDS seed directory **or** a single reference T1w NIfTI file directly.
  - Added `PopulationConfig` (`default`, `pd_case_control`, `aging_lifespan`, `custom`), `GroupPhenotypeConfig`, `SubjectSpec`, `sample_population_specs()`, `global_volume_scale` (sex-conditioned volumetric scaling + random affine/diffeomorphic warps), and `replay_synthesized_subject()` (`ghibli replay-subject`) backed by `subject_specs.json`.
- **Verified (`benchmarks/14a_v6_4d_effect_recovery.py`, 1 real `ON-Harmony` T1w → `N = 20` `control` vs `pd`):**
  - *Sex volume scaling:* Male `1.077` vs. Female `0.969` (`r = 0.9336`); *Bit-exact replay:* `100%` (`T1w`, `bold`, `dwi` bit-identical).
  - *Per-subject blind recovery (`n = 20`):* BOLD `L_Putamen↔L_M1` `r = 0.947` (`RMSE 0.044`), DWI SN `f_FW` `r = 0.881` (`RMSE 0.051`), DWI SLF `FA_t` `r = 0.974` (`RMSE 0.018`).
  - *Closed-loop group comparison under 30% severe artifacts:* BOLD FC `d = -3.33` (`p = 7.0e-7`) collapses to `d = -0.37` (`p = 0.416`) unfiltered, restored by `Q_abs ≥ 50` gating to **`d = -2.97` (`p = 1.2e-4`)**; DWI SN `f_FW` `d = +2.47` (`p = 3.1e-5`) collapses to `d = +0.60` (`p = 0.199`) unfiltered, restored by `Q_abs ≥ 50` gating to **`d = +3.68` (`p = 2.2e-5`)**.

### V6.3 — Parkinson's Disease Periodic Resting-Tremor Motion Preset (`Motion3D` & `Motion4D`) & Targeted Cohort Defect API — *Completed*
- **Implemented (`src/ghibli/artifacts/torchio_wrappers.py`, `src/ghibli/artifacts/dynamic4d.py`, `src/ghibli/pipeline/targeted.py`, `tutorials/v6_custom_cohort_and_targeted_defects.py`):**
  - Added `motion_profile="tremor"` (`4–6 Hz` continuous periodic/quasi-periodic oscillation with slow waxing/waning modulation) to `Motion3D` (phase-binned line-by-line 3D k-space PE synthesis) and `Motion4D` (aliased continuous inter-TR oscillation + intra-TR interleaved-slice spin-history/phase-dispersion modulation), preserving CRN monotonicity and bit-exact `ghibli replay`.
  - Added declarative `DefectRule` + `build_targeted_recipes()` + `apply_targeted_defects()` (plus `recipes_override` in `run_simulation_plan()`) so users can synthesize a clean cohort first and then layer combinations of site profiles and cohort-wide, group-targeted, or scan-specific session defects while preserving `participants.tsv` covariates and bit-exact `replay_scan()`.
- **Verified ([`validation_v6_3_pd_tremor_qc.json`](../benchmarks/references/validation_v6_3_pd_tremor_qc.json)):**
  - *Real T1w (`ON-Harmony` `sub-03286`, `5 Hz` tremor):* monotonic `Q_abs` `69.6 → 68.6 → 65.5 → 53.5` (`cjv 0.555 → 0.734`, `efc 0.503 → 0.524`).
  - *Real BOLD (`ds000245` `sub-CTL01`, `5 Hz` tremor):* monotonic blind `fd_mean` `0.054 → 0.122 → 0.174 → 0.229 mm`, `BOLD Q_abs` `59.5 → 1.46 → 0.61`.
  - *Multi-shell DWI (`5 Hz` tremor):* monotonic blind `mean_fd` `0.000 → 0.019 → 0.085 → 0.158 mm`, `DWI Q_abs` `81.1 → 77.9 → 74.2 → 70.1`.

---

## Boundary with `toho`
- Harmonization extensions (`BW-OT-LS`, nested REML, `adapt_unseen_site`, 2-round federated `BW-OT`, continuous nuisance conditioning, multi-batch nesting) live exclusively in [`toho/docs/ROADMAP.md`](../../toho/docs/ROADMAP.md).
- `ghibli` retains only a lightweight compatibility/regression test once `ghibli.harmonization.distributional` wraps `toho`.
