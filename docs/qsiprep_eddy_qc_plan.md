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

#### Smoke Test First (1 Subject, `sub-02`, `n = 4` sessions, ~25–35 min)

```bash
SPINS_DIR=/media/data/qc-studio/data/spins
EXT_DIR=/media/data/qc-studio/ghibli/benchmark_output/external_qa

docker run --rm -u $(id -u):$(id -g) \
  -v "${SPINS_DIR}:/data:ro" \
  -v "${EXT_DIR}/qsiprep_spins:/out" \
  -v "${EXT_DIR}/work_spins:/work" \
  -v "${EXT_DIR}/config:/cfg:ro" \
  pennlinc/qsiprep:1.0.1 \
  /data /out participant \
  --participant-label 02 \
  --output-resolution 2.0 \
  --hmc-model eddy \
  --eddy-config /cfg/eddy_params_cpu_cnr.json \
  --denoise-method dwidenoise \
  --unringing-method mrdegibbs \
  --ignore fieldmaps \
  --skip-bids-validation \
  --fs-license-file /cfg/fs_license.txt \
  --nprocs 12 --omp-nthreads 4 --mem-mb 48000 \
  -w /work
```

*(Apptainer equivalent: replace `docker run ... pennlinc/qsiprep:1.0.1` with `apptainer run --cleanenv -B "${SPINS_DIR}:/data:ro" -B "${EXT_DIR}/qsiprep_spins:/out" -B "${EXT_DIR}/work_spins:/work" -B "${EXT_DIR}/config:/cfg:ro" "${EXT_DIR}/containers/qsiprep_1.0.1.sif"`.)*

#### Full SPINS Cohort Run (`sub-01` through `sub-04`, `n = 30` sessions, ~2.5–3.5 hr)

Remove `--participant-label 02` (or pass `--participant-label 01 03 04` after verifying `sub-02` outputs):

```bash
docker run --rm -u $(id -u):$(id -g) \
  -v "${SPINS_DIR}:/data:ro" \
  -v "${EXT_DIR}/qsiprep_spins:/out" \
  -v "${EXT_DIR}/work_spins:/work" \
  -v "${EXT_DIR}/config:/cfg:ro" \
  pennlinc/qsiprep:1.0.1 \
  /data /out participant \
  --participant-label 01 02 03 04 \
  --output-resolution 2.0 \
  --hmc-model eddy \
  --eddy-config /cfg/eddy_params_cpu_cnr.json \
  --denoise-method dwidenoise \
  --unringing-method mrdegibbs \
  --ignore fieldmaps \
  --skip-bids-validation \
  --fs-license-file /cfg/fs_license.txt \
  --nprocs 12 --omp-nthreads 4 --mem-mb 48000 \
  -w /work
```

> **Optional Ultra-Fast DWI-Only Mode (`--dwi-only`, ~1.5–2 hr):** If anatomical T1w registration is not needed, add `--dwi-only` to skip ANTs T1w processing while still running `dwidenoise` → `mrdegibbs` → FSL `eddy` and emitting `*_desc-ImageQC_dwi.csv`. However, keeping paired T1w processing adds only ~20 min total across 4 subjects and enables `t1_neighbor_corr` and `t1_dice_distance` checks.

---

## 5. Post-Run FSL `eddy_quad` Extraction (Zero Extra Installs)

QSIPrep writes `*_desc-ImageQC_dwi.csv` and `*_desc-confounds_timeseries.tsv` directly into `qsiprep_spins/sub-*/ses-*/dwi/`, and retains each session's `eddy` artifacts (`eddy_corrected.nii.gz`, `eddy_corrected.eddy_parameters`, `eddy_corrected.eddy_outlier_map`, `eddy_corrected.eddy_cnr_maps.nii.gz`, `eddy_index.txt`, `eddy_acqp.txt`) inside `work_spins/qsiprep_1_0_wf/.../eddy/`.

Before deleting `work_spins/`, run `eddy_quad` inside the exact same `pennlinc/qsiprep:1.0.1` container (~2 min total for all 30 sessions) to emit standard FSL `eddy_qc` `qc.json` files:

```bash
docker run --rm -u $(id -u):$(id -g) \
  -v "${EXT_DIR}/work_spins:/work:ro" \
  -v "${EXT_DIR}/eddy_quad_spins:/quad" \
  --entrypoint bash \
  pennlinc/qsiprep:1.0.1 -lc '
    set -euo pipefail
    for eddy_dir in $(find /work -type d -name "eddy" | sort); do
      # Extract sub/ses tag from Nipype node path
      tag=$(echo "$eddy_dir" | grep -oE "sub_[0-9]+.*ses_[A-Za-z0-9]+" | tr "/" "_" || basename "$(dirname "$eddy_dir")")
      base=$(ls "$eddy_dir"/eddy_corrected.nii.gz 2>/dev/null | sed "s/\.nii\.gz$//" || true)
      idx=$(ls "$eddy_dir"/*index*.txt 2>/dev/null | head -n1 || true)
      acqp=$(ls "$eddy_dir"/*acqp*.txt 2>/dev/null | head -n1 || true)
      mask=$(ls "$eddy_dir"/*mask*.nii.gz 2>/dev/null | head -n1 || true)
      bval=$(ls "$eddy_dir"/*.bval 2>/dev/null | head -n1 || true)
      bvec=$(ls "$eddy_dir"/*.bvec 2>/dev/null | head -n1 || true)
      if [[ -n "$base" && -n "$idx" && -n "$acqp" && -n "$mask" && -n "$bval" ]]; then
        eddy_quad "$base" \
          -idx "$idx" -par "$acqp" -m "$mask" -b "$bval" ${bvec:+-g "$bvec"} \
          -o "/quad/${tag}"
      fi
    done
  '
```

Once `eddy_quad_spins/*/qc.json` (`30/30`) and `qsiprep_spins/sub-*/ses-*/dwi/*_desc-ImageQC_dwi.csv` (`30/30`) are verified, `work_spins/` (~25 GB) can be safely deleted (`rm -rf benchmark_output/external_qa/work_spins`).

---

## 6. Resource Budget & Runtime Estimate

| Stage | Scope | Wall-Clock (CPU `12` procs / `4` OMP) | Peak RAM | Disk Footprint |
| :--- | :--- | :---: | :---: | :---: |
| Container pull | `pennlinc/qsiprep:1.0.1` | ~3–5 min | — | ~6 GB |
| Smoke test (`sub-02`) | 4 DWI sessions + T1w | ~25–35 min | ~18 GB | ~5 GB (`work` + `out`) |
| Full SPINS (`sub-01..04`) | 30 DWI sessions + T1w | ~2.5–3.5 hr | ~36–48 GB | ~25 GB `work`, ~6 GB `out` |
| `eddy_quad` batch pass | 30 `eddy` directories | ~2 min | <2 GB | ~0.2 GB |
| **Post-cleanup steady state** | Keep `qsiprep_spins` + `eddy_quad_spins` | — | — | **~6 GB total** |

*(Optional Phase 2 Expansion: `ON-Harmony` DWI already ships official FSL `eddy_qc` in `all_idps.csv` for `n = 165`, which we already cross-checked in Stage 2D. Only run QSIPrep on `ON-Harmony` if you specifically want QSIPrep's `t1_neighbor_corr` / `raw_coherence_index` or harmonized preprocessed DWIs; with `330` multi-shell scans / `12.95 GB`, budget ~18–24 hours CPU or validate CUDA compatibility for `eddy_cuda`.)*

---

## 7. Planned `ghibli` Ingestion & Validation (`benchmarks/04d_spins_qsiprep_dwi_alignment.py`)

Once the QSIPrep + `eddy_quad` run finishes, add a lightweight benchmark script (`benchmarks/04d_spins_qsiprep_dwi_alignment.py`, zero subject rows committed, aggregate JSON saved to `benchmarks/references/stage2e_spins_qsiprep_dwi_alignment.json`) that joins `benchmark_output/03a_empirical_site_variance/spins_dwi_iqms.tsv` (`n = 30`) against the new SPINS derivatives on `(subject, session)`:

| `ghibli` Blind DWI IQM | External Preprocessed QA Target | Primary Source | Validation Question |
| :--- | :--- | :--- | :--- |
| `iqm_raw_neighbor_corr` | `raw_neighbor_corr`, `t1_neighbor_corr`, `qc_cnr_avg[1]` | QSIPrep `ImageQC` + `eddy_quad` | Exact algorithmic parity + sensitivity to `Trio → Prisma` / `GE → Prisma` upgrade |
| `iqm_raw_num_bad_slices` | `raw_num_bad_slices`, `qc_outliers_tot` | QSIPrep `ImageQC` + `eddy_quad` | Exact parity on outlier/dropout slice counts |
| `iqm_mean_fd` | `mean_fd`, `qc_mot_rel`, `qc_mot_abs` | QSIPrep `ImageQC` + `eddy_quad` | Blind motion proxy alignment across vendors (`GE` vs `Siemens`) |
| `iqm_raw_b0_snr`, `iqm_snr_shell_high` | `qc_snr_avg[0]`, `qc_cnr_avg[1]` | `eddy_quad` `qc.json` | Shell-wise SNR/CNR gain across mid-study scanner upgrades |
| `iqm_piesno_sigma`, `iqm_efc_b0` | `qc_cnr_avg[1]`, `t1_dice_distance` | `eddy_quad` + QSIPrep | Noise floor & ghosting sensitivity during vendor transitions (`GE → Siemens`) |

### Verification Checklist After Execution

- [ ] `30/30` `*_desc-ImageQC_dwi.csv` files exist under `benchmark_output/external_qa/qsiprep_spins/`.
- [ ] `30/30` `qc.json` files exist under `benchmark_output/external_qa/eddy_quad_spins/`.
- [ ] `git status` in `/media/data/qc-studio/data/spins` shows zero untracked/modified files.
- [ ] `benchmarks/04d_spins_qsiprep_dwi_alignment.py` reports scan-level Spearman $\rho$, upgrade-direction Cohen's $d$ agreement (`Pre-Upgrade → Post-Upgrade`), and `site_eta2` parity.
