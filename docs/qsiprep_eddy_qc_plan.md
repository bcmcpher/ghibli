# Execution Plan: QSIPrep + FSL `eddy_qc` (`QUAD`) on `SPINS` DWI

> **Objective:** Generate independent, preprocessed diffusion QA references (**QSIPrep `*_desc-ImageQC_dwi.csv`** + **FSL `eddy_quad` `qc.json`**) on the **`SPINS` (`ds003011`)** traveling-subject DWI cohort (`n = 30` scans, 4 subjects, 3 mid-study scanner upgrades) so `ghibli`'s blind raw-DWI IQMs (`raw_b0_snr`, `snr_shell_high`, `raw_neighbor_corr`, `raw_num_bad_slices`, `mean_fd`, `piesno_sigma`, `efc_b0`) can be cross-validated across **intra-site scanner hardware upgrades** (`Siemens TrioTim → Prisma_fit`, `GE MR750 → Siemens Prisma`, `GE Signa HDxt → Siemens Prisma`) — complementing the 8-scanner `ON-Harmony` FSL `eddy_qc` validation (`n = 165`, Stage 2D).

---

## 1. Audited Host Environment & Dataset Readiness

All host and BIDS prerequisites were verified directly on this workstation:

| Component | Verified Status | Implication for Execution |
| :--- | :--- | :--- |
| **Container Runtimes** | `docker 29.10.1` (non-root accessible) & `apptainer 1.5.5` | Either Docker or rootless Apptainer `.sif` works out of the box; Apptainer is cleanest for host UID file ownership, Docker is fastest to start. |
| **Native FSL / QSIPrep** | Not installed on host | Run containerized `pennlinc/qsiprep` (bundles QSIPrep + FSL `eddy_openmp` + `eddy_quad` + MRtrix3 + ANTs). |
| **CPU & RAM** | `16` CPU cores, `123 GiB` RAM (`~93 GiB` available) | Comfortably supports `--nprocs 12 --omp-nthreads 4 --mem-mb 48000` (3 parallel `eddy_openmp` workers × 4 threads). |
| **GPU (`eddy_cuda` caveat)** | `NVIDIA GeForce RTX 5080` (`16 GiB`, driver `620.70.10`, Blackwell `sm_120`) | **Use CPU `eddy_openmp` (`"use_cuda": false`) by default.** Legacy FSL `eddy_cuda10.2`/`11.0` binaries in QSIPrep images frequently fail on Blackwell `sm_120` with `no kernel image available`. CPU `eddy_openmp` is deterministic and completes all 30 SPINS scans in ~2–3.5 hours. |
| **Free Disk Space** | `2.0 TB` free on `/media/data` | Ample space for derivatives (~5–8 GB), container image (~6 GB), and scratch workdir (~20–30 GB). |
| **FreeSurfer License** | **MISSING** (no `FS_LICENSE` / `~/license.txt` detected) | **Sole blocking prerequisite:** obtain a free academic `license.txt` (2 min) before running QSIPrep. |
| **SPINS Source BIDS (`ds003011`)** | `/media/data/qc-studio/data/spins` (DataLad / git-annex) | **30/30** DWIs materialized (`2.02 GB`), **30/30** have `.bval`/`.bvec`, `PhaseEncodingDirection` (`j` on GE, `j-` on Siemens), `TotalReadoutTime`/`EffectiveEchoSpacing`, and paired session `T1w` (`48` total, `0` missing). Single-shell `b = 0, 1000` (`65–66` vols, `2.0 mm` iso). **0 fieldmaps (`fmap/`)**. |
| **DataLad Symlink Check** | Relative symlinks (`../../../.git/annex/objects/...`) | Bind-mounting the canonical realpath `/media/data/qc-studio/data/spins:/data:ro` resolves every annex object cleanly inside the container with **strict read-only protection**. |

### SPINS DWI Upgrade Matrix (`n = 30`)

| Subject | Sessions (`n`) | Scanners & Upgrades Covered |
| :--- | :---: | :--- |
| `sub-01` | 6 | `Y1/Y2` pre-upgrade (`CMH` GE MR750, `MRC` Siemens TrioTim, `ZHH` GE Signa HDxt) |
| `sub-02` | 4 | `Y3/Y4` post-upgrade (`CMH` GE MR750 → `CMP` Prisma; `MRP` Prisma_fit; `ZHP` Prisma) |
| `sub-03` | 10 | Full longitudinal span across all 3 sites + all 3 upgrades (`Y1–Y4`) |
| `sub-04` | 10 | Full longitudinal span across all 3 sites + all 3 upgrades (`Y1–Y4`) |

---

## 2. Strict Storage Separation Layout

Never write derivatives, work directories, or caches inside `/media/data/qc-studio/data/`. Place all external QA artifacts under gitignored `benchmark_output/external_qa/`:

```text
/media/data/qc-studio/
├── data/spins/                                    # READ-ONLY mount (:ro)
└── ghibli/
    └── benchmark_output/
        └── external_qa/                           # Gitignored (under benchmark_output/)
            ├── containers/
            │   └── qsiprep_1.0.1.sif              # (~6 GB, if using Apptainer)
            ├── config/
            │   ├── fs_license.txt                 # FreeSurfer license (DO NOT COMMIT)
            │   └── eddy_params_cpu_cnr.json       # Enables repol + cnr_maps for eddy_quad
            ├── qsiprep_spins/                     # Final QSIPrep BIDS derivatives (~5-8 GB)
            ├── eddy_quad_spins/                   # Per-session FSL eddy_quad qc.json outputs (~0.2 GB)
            └── work_spins/                        # Scratch Nipype workdir (~20-30 GB; delete after QUAD)
```

---

## 3. Prerequisites & One-Time Setup

### Step 3.1 — Acquire FreeSurfer `license.txt` (Required)

1. Register for a free license at <https://surfer.nmr.mgh.harvard.edu/registration.html> (emailed immediately as a 4-line `license.txt`).
2. Save it outside git tracking:

```bash
mkdir -p benchmark_output/external_qa/{containers,config,qsiprep_spins,eddy_quad_spins,work_spins}
cp /path/to/downloaded/license.txt benchmark_output/external_qa/config/fs_license.txt
```

### Step 3.2 — Create `eddy_params_cpu_cnr.json`

Enabling `"repol": true` (outlier slice replacement) and `"cnr_maps": true` (shell-wise CNR maps) is required so `eddy_quad` can compute `qc_outliers_tot`, `qc_cnr_avg`, and `qc_snr_avg` matching ON-Harmony's `all_idps.csv` `dMRI_qc_*` columns:

```bash
cat <<'EOF' > benchmark_output/external_qa/config/eddy_params_cpu_cnr.json
{
  "flm": "linear",
  "slm": "none",
  "fep": false,
  "interp": "spline",
  "nvoxhp": 1000,
  "fudge_factor": 10,
  "dont_sep_offs_move": false,
  "dont_peas": false,
  "niter": 5,
  "method": "jac",
  "repol": true,
  "num_threads": 4,
  "is_shelled": true,
  "use_cuda": false,
  "cnr_maps": true,
  "residuals": false,
  "output_type": "NIFTI_GZ",
  "args": ""
}
EOF
```

### Step 3.3 — Pull the Pinned QSIPrep Container Image

Pin an explicit release tag (e.g., `pennlinc/qsiprep:1.0.1` — check Docker Hub for the latest `1.0.x` patch at execution time):

```bash
# Option A (Docker — fastest start)
docker pull pennlinc/qsiprep:1.0.1

# Option B (Apptainer — clean host UID ownership, HPC-portable)
apptainer build benchmark_output/external_qa/containers/qsiprep_1.0.1.sif \
    docker://pennlinc/qsiprep:1.0.1
```

---

## 4. Exact Execution Commands

### Mode A (Recommended): Full QSIPrep + `eddy` (`repol` + `cnr_maps`) + Paired T1w

Because SPINS has `0` fieldmaps (`fmap/`) and `30/30` paired T1w volumes, pass `--ignore fieldmaps` (or add `--use-syn-sdc` if fieldmap-less SyN distortion correction is also desired for downstream DTI/tractography):

#### Smoke Test First (1 Subject, `sub-02`, `n = 4` sessions — **Verified!**)

```bash
SPINS_DIR=/media/data/qc-studio/data/spins
EXT_DIR=/media/data/qc-studio/ghibli/benchmark_output/external_qa

docker run --rm -u $(id -u):$(id -g) \
  -e HOME=/tmp \
  -e TEMPLATEFLOW_HOME=/home/qsiprep/.cache/templateflow \
  -v "${SPINS_DIR}:/data:ro" \
  -v "${EXT_DIR}/qsiprep_spins:/out" \
  -v "${EXT_DIR}/work_spins:/work" \
  -v "${EXT_DIR}/config:/cfg:ro" \
  pennlinc/qsiprep:1.0.1 \
  /data /out participant \
  --participant-label 02 \
  --output-resolution 2.0 \
  --subject-anatomical-reference sessionwise \
  --separate-all-dwis \
  --hmc-model eddy \
  --eddy-config /cfg/eddy_params_cpu_cnr.json \
  --denoise-method dwidenoise \
  --unringing-method mrdegibbs \
  --ignore fieldmaps \
  --skip-bids-validation \
  --fs-license-file /cfg/fs_license.txt \
  --nprocs 12 --omp-nthreads 4 --mem 48000 \
  -w /work
```

*(Apptainer equivalent: replace `docker run ... pennlinc/qsiprep:1.0.1` with `apptainer run --cleanenv -B "${SPINS_DIR}:/data:ro" -B "${EXT_DIR}/qsiprep_spins:/out" -B "${EXT_DIR}/work_spins:/work" -B "${EXT_DIR}/config:/cfg:ro" "${EXT_DIR}/containers/qsiprep_1.0.1.sif"`.)*

#### Full SPINS Cohort Run (`sub-01`, `sub-03`, `sub-04` — `26` Remaining Sessions, Optimized Per Smoke Test)

> **Key timing & disk optimization learned from the `sub-02` smoke test (`3h 29m` total, `1.5 GB` out, `27 GB` work):**
> - Each `eddy_cpu` node (`--nthr=4`, 3 running concurrently) took **`21.5–27.2 min`**.
> - By contrast, `anat_nlin_normalization` (MNI152 nonlinear registration, not needed for ACPC DWI QC) took **`41.5 min` per session**, plus `22 min` for multi-run T1w template averaging.
> - Adding **`--skip-anat-based-spatial-normalization`** preserves full session-wise ACPC T1w alignment (`t1_neighbor_corr`, `t1_dice_distance`) and all `eddy` CNR/motion metrics while cutting remaining wall-clock time from ~18 hr to **~4–5 hr** (or add `--dwi-only` for **~3.5–4 hr**).
> - Running one subject at a time and clearing `work_spins/` between subjects keeps peak scratch disk under ~45 GB instead of ~200 GB.

```bash
for SUB in 01 03 04; do
  rm -rf "${EXT_DIR}/work_spins" && mkdir -p "${EXT_DIR}/work_spins"
  docker run --rm -u $(id -u):$(id -g) \
    -e HOME=/tmp \
    -e TEMPLATEFLOW_HOME=/home/qsiprep/.cache/templateflow \
    -v "${SPINS_DIR}:/data:ro" \
    -v "${EXT_DIR}/qsiprep_spins:/out" \
    -v "${EXT_DIR}/work_spins:/work" \
    -v "${EXT_DIR}/config:/cfg:ro" \
    pennlinc/qsiprep:1.0.1 \
    /data /out participant \
    --participant-label "${SUB}" \
    --output-resolution 2.0 \
    --subject-anatomical-reference sessionwise \
    --separate-all-dwis \
    --skip-anat-based-spatial-normalization \
    --hmc-model eddy \
    --eddy-config /cfg/eddy_params_cpu_cnr.json \
    --denoise-method dwidenoise \
    --unringing-method mrdegibbs \
    --ignore fieldmaps \
    --skip-bids-validation \
    --fs-license-file /cfg/fs_license.txt \
    --nprocs 12 --omp-nthreads 4 --mem 48000 \
    -w /work
done
```

---

## 5. Verified QSIPrep 1.0.1 QC Outputs (No Separate `eddy_quad` Pass Needed)

Verified directly on the `sub-02` smoke run (`4/4` sessions): when `"cnr_maps": true` and `"repol": true` are set in `eddy_params_cpu_cnr.json`, **QSIPrep 1.0.1 automatically aggregates all pre-eddy and post-eddy QA metrics** directly into BIDS derivatives under `qsiprep_spins/sub-*/ses-*/dwi/`:

- **`*_space-ACPC_desc-image_qc.tsv`** — single-row summary containing:
  - Raw & ACPC-aligned: `raw_neighbor_corr`, `raw_masked_neighbor_corr`, `raw_num_bad_slices`, `raw_coherence_index`, `t1_neighbor_corr`, `t1_dice_distance`
  - Post-`eddy` motion: `mean_fd`, `max_fd`, `max_rotation`, `max_translation`, `max_rel_rotation`, `max_rel_translation`
  - Post-`eddy` shell-wise SNR/CNR (direct `eddy_quad` equivalent): `CNR0_mean`, `CNR0_median`, `CNR0_standard_deviation` (`b=0` tSNR), `CNR1_mean`, `CNR1_median`, `CNR1_standard_deviation` (`b=1000` CNR)
- **`*_desc-confounds_timeseries.tsv`** — per-volume `framewise_displacement`, 6-DOF motion (`trans_*`, `rot_*`), `eddy_stdevs` (outlier slice count/severity per volume), `DWIDenoise_change`, and `MRDeGibbs_change`.
- **`*_space-ACPC_model-eddy_stat-cnr_dwimap.nii.gz`** — 4D voxelwise `eddy` CNR maps.
- *(Note: QSIPrep's `ExtendedEddy` removes `*.eddy_movement_rms` from the Nipype workdir after aggregating them into `desc-image_qc.tsv` and `desc-confounds_timeseries.tsv`, so standalone `eddy_quad` is unnecessary and `work_spins/` can be purged immediately after each subject completes.)*

---

## 6. Completed Execution Summary & Verified Resource Footprint

All **`30 / 30`** SPINS DWI sessions completed with exit code `0` using `pennlinc/qsiprep:1.0.1` (`--subject-anatomical-reference sessionwise`, `--separate-all-dwis`, `--hmc-model eddy`, `"repol": true`, `"cnr_maps": true`, CPU `eddy`, `--nprocs 12 --omp-nthreads 4 --mem 48000`, strictly `:ro` mount on `/media/data/qc-studio/data/spins`):

| Subject | Sessions (`n`) | Flag Profile | Wall-Clock Runtime | Exit Code | `*_space-ACPC_desc-image_qc.tsv` |
| :--- | :---: | :--- | :---: | :---: | :---: |
| `sub-02` *(smoke test)* | 4 | Full ACPC + MNI normalization | `3h 29m` | `0` | `4 / 4` |
| `sub-01` *(overnight batch)* | 6 | `--skip-anat-based-spatial-normalization` | `3h 27m` (`12,433 s`) | `0` | `6 / 6` |
| `sub-03` *(overnight batch)* | 10 | `--skip-anat-based-spatial-normalization` | `5h 01m` (`18,051 s`) | `0` | `10 / 10` |
| `sub-04` *(overnight batch)* | 10 | `--skip-anat-based-spatial-normalization` | `5h 08m` (`18,463 s`) | `0` | `10 / 10` |
| **Total SPINS Cohort** | **30** | **100% Complete (`work_spins/` purged)** | **`17h 05m` total** | **`0`** | **`30 / 30` (`6.5 GB` derivatives)** |

*(Optional Phase 2 Expansion: `ON-Harmony` DWI already ships official FSL `eddy_qc` in `all_idps.csv` for `n = 165`, which we already cross-checked in Stage 2D. Only run QSIPrep on `ON-Harmony` if you specifically want QSIPrep's `t1_neighbor_corr` / `raw_coherence_index` or harmonized preprocessed DWIs; with `330` multi-shell scans / `12.95 GB`, budget ~18–24 hours CPU or validate CUDA compatibility for `eddy_cuda`.)*

---

## 7. Completed `ghibli` Ingestion & Validation (`benchmarks/04e_spins_qsiprep_dwi_alignment.py`)

Implemented in [`benchmarks/04e_spins_qsiprep_dwi_alignment.py`](../benchmarks/04e_spins_qsiprep_dwi_alignment.py) (`1.07 s` runtime; aggregate reference tracked at [`benchmarks/references/stage2f_spins_qsiprep_dwi_alignment.json`](../benchmarks/references/stage2f_spins_qsiprep_dwi_alignment.json), zero subject rows committed), joining `benchmark_output/03a_empirical_site_variance/spins_dwi_iqms.tsv` (`n = 30`) against all 30 QSIPrep `*_space-ACPC_desc-image_qc.tsv` + `*_desc-confounds_timeseries.tsv` outputs:

| `ghibli` Blind DWI IQM | External Preprocessed QA Target | Pooled Spearman $\rho$ (`n=30`) | Within-Siemens / Within-GE (`n=15` each) | Key Takeaway |
| :--- | :--- | :---: | :---: | :--- |
| `iqm_raw_neighbor_corr` | `t1_neighbor_corr` / `raw_masked_neighbor_corr` | **`+0.954`** / **`+0.941`** | `+0.821 / +0.886` (`+0.893 / +0.732`) | Near-exact algorithmic parity across 6 scanners & 2 vendors |
| `iqm_raw_neighbor_corr` | `CNR1_median` (`b=1000`) / `CNR0_median` (`b=0`) | **`+0.880`** / **`+0.827`** | `+0.800 / +0.364` (`+0.593 / +0.621`) | Zero-preprocessing `<2 s` proxy for post-`eddy` shell CNR/tSNR |
| `iqm_raw_neighbor_corr` | `DWIDenoise_change` / `MRDeGibbs_change` | **`-0.712`** / **`-0.589`** | `-0.593 / -0.461` (`-0.543 / -0.086`) | Tracks MP-PCA noise & Gibbs ringing removed by preprocessing |
| `iqm_mean_fd` | `mean_fd` / `max_rel_translation` | **`+0.651`** / **`+0.721`** | `+0.796 / +0.357` (`+0.732 / +0.425`) | Blind motion proxy aligns with `eddy` motion & 3/3 upgrade drops |
| `iqm_raw_num_bad_slices` | `raw_num_bad_slices` | **29/30 (`96.7%`) exact** | `15/15` / `14/15` | Exact agreement (`0` vs `0` on 29 scans; 1 single-slice discrepancy) |
| `iqm_raw_b0_snr`, `iqm_snr_shell_high` | `CNR0_median`, `CNR1_median` | `-0.461` / `-0.636` | `-0.496 / +0.457` (`-0.461 / +0.200`) | **Cross-vendor background-air confound:** GE air masking (`air=0`, `nz=62–78%`) vs. Siemens 64ch SoS non-central $\chi$ floor (`air=71–82`) vs. Adaptive Combine (`CMP`, `air=9`) |

### Verification Checklist After Execution

- [x] `30/30` `*_space-ACPC_desc-image_qc.tsv` and `30/30` `*_desc-confounds_timeseries.tsv` files exist under `benchmark_output/external_qa/qsiprep_spins/` (`6.5 GB`, `work_spins/` purged).
- [x] Standalone `eddy_quad` post-pass confirmed unnecessary (QSIPrep `1.0.1` aggregates `CNR0/1_*`, `mean_fd`, `max_rel_*`, `eddy_stdevs`, and `DWIDenoise_change` natively into `desc-image_qc.tsv` + `desc-confounds_timeseries.tsv`).
- [x] `git status` in `/media/data/qc-studio/data/spins` shows zero untracked/modified files.
- [x] `benchmarks/04e_spins_qsiprep_dwi_alignment.py` verified scan-level Spearman $\rho$ (`+0.954` vs. `t1_neighbor_corr`, `+0.880` vs. `CNR1_median`), `3/3` upgrade Cohen's $d$ directional parity (`6/6` paired `sub-03`/`sub-04` trajectories on NDC), `site_eta2` parity (`0.808` vs. `0.850–0.933`), and vendor air-floor mechanism.
