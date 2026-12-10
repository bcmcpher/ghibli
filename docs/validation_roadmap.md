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
| **6** | **Track V6 — Recoverable 4D Biological Signals & PD Tremor Physics** | Add definable, recoverable ground-truth effects to BOLD (RSFC / HRF task) & DWI (`fwDTI` free-water / tract FA) + calibrated PD `4–6 Hz` tremor preset | Design tracked below |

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

### V6.1 — BOLD Recoverable Biological Signal Injection (`src/ghibli/biology/bold_signal.py`)
- **Ground-truth Resting-State Functional Connectivity (`RSFC`) Injector:**
  - Define an atlas-parcellated (e.g., Schaefer-100 / striato-cortical PD motor-network) target covariance/correlation matrix $\mathbf{\Sigma}_{\text{true}}$ with a controllable group/disease contrast $\Delta r_{\text{true}}$ (e.g., weakened posterior putamen ↔ SMA / motor-cortex coupling in PD, or aging DMN decoupling).
  - Generate realistic **`1/f^α` pink-noise + bandpass (`0.01–0.10 Hz`)** correlated parcel timecourses via Cholesky factor $\mathbf{L}_{\text{true}}$ with realistic region-specific hemodynamic lag and spatially smooth GM PVE weighting; support additive/blended injection into *real* resting-state BOLD runs (`BIOLOGICAL_PRE`) as well as upgraded `synthesize_bold_4d()`.
- **Ground-truth Task-Evoked HRF Activation Injector:**
  - Inject known block/event-related boxcar designs convolved with a canonical double-gamma HRF (`β_true` amplitude in `%` signal change, `0.5%–3.0%`) inside anatomically defined ROIs (e.g., motor cortex / striatum / visual cortex) with exact `manifest.tsv` provenance.
- **Validation benchmark:** Measure exact GLM `β̂` bias/SNR and RSFC `Δr̂` recovery error & statistical power before vs. after `motion_4d`, `nyquist_n2_ghost`, `temporal_drift`, `fMRIPrep`/`XCP-D` denoising, and `BOLD Q_abs` / `Q_rel_pct` gating.

### V6.2 — DWI Recoverable Microstructure & Free-Water (`fwDTI`) Injection (`src/ghibli/biology/dwi_signal.py`)
- **Bi-Tensor Free-Water (`fwDTI`) & Tract Microstructure Injector (PD & Aging Priority):**
  - Upgrade both `synthesize_dwi_4d()` and a new real-DWI `BIOLOGICAL_PRE` perturbation operator to the **two-compartment free-water diffusion model**:
    $$S(b, \mathbf{g}) = S_0 \Big[ f_{\text{FW}}(\mathbf{x})\, e^{-b D_{\text{iso}}} + \big(1 - f_{\text{FW}}(\mathbf{x})\big)\, e^{-b \mathbf{g}^\top \mathbf{D}_{\text{tissue}}(\mathbf{x}) \mathbf{g}} \Big]$$
    with $D_{\text{iso}} = 3.0 \times 10^{-3}\,\text{mm}^2/\text{s}$, spatially varying baseline $f_{\text{FW}}(\mathbf{x})$, and controllable ROI/tract-specific ground-truth biological shifts **`Δf_FW`** (e.g., `+0.05` to `+0.15` posterior substantia nigra / striatal free-water elevation in PD!) and **`ΔFA` / `ΔMD`** along anatomically anchored WM tracts (e.g., `JHU-ICBM` / `HCP-1065` FOD atlas rather than uniform diffusivities + random crossing blobs).
  - Support *real-DWI* signal-ratio perturbation (multiplying real baseline DWI volumes by the exact analytical attenuation ratio $S_{\text{target}}(b, \mathbf{g}) / S_{\text{base}}(b, \mathbf{g})$ estimated from the clean scan's local tensor fit!) so realistic scanner textures and anatomy are preserved while injecting a mathematically exact, bit-exact-replayable `Δf_FW` / `ΔFA` effect!
- **Validation benchmark:** Measure exact `f̂_FW`, `FA`, `MD`, and tractography recovery bias across `motion_4d`, `eddy_currents_dwi`, `dwi_slice_dropout`, `rician_noise`, multi-site scanner effects, `QSIPrep` preprocessing, and `DWI Q_abs` gating.

### V6.3 — Parkinson's Disease Periodic Resting-Tremor Motion Preset (`Motion3D` & `Motion4D`)
- **Gap:** Current `Motion3D` (`MR-ART` calibrated) models `n = 6` discrete step-jerks (instructed healthy nodding). Real PD resting tremor (`4–6 Hz`) and dyskinesia produce **continuous, higher-frequency periodic/quasi-periodic oscillations** across k-space lines (and continuous inter-volume jitter in 4D BOLD/DWI), generating denser ringing/blurring along the phase-encoding direction.
- **Deliverable:** Add a calibrated `motion_profile="tremor"` preset (with configurable frequency band / amplitude anchored to real OpenNeuro PD & `PPMI` IQM signatures) alongside the default `"step_jerks"` (`MR-ART`) profile, preserving bit-exact `ghibli replay` and testing whether `T1w`/`BOLD`/`DWI` `Q_abs` detects tremor across scanners.

---

## Boundary with `toho`
- Harmonization extensions (`BW-OT-LS`, nested REML, `adapt_unseen_site`, 2-round federated `BW-OT`, continuous nuisance conditioning, multi-batch nesting) live exclusively in [`toho/docs/ROADMAP.md`](../../toho/docs/ROADMAP.md).
- `ghibli` retains only a lightweight compatibility/regression test once `ghibli.harmonization.distributional` wraps `toho`.
