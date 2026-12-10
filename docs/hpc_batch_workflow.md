# HPC Batching & Merge Workflow for Large BIDS Cohorts (`ADNI` & `PPMI`)

> **Goal:** Run `ghibli` blindly across large longitudinal multi-site BIDS repositories (`ADNI`, `PPMI`) inside a single offline Apptainer container on a SLURM HPC cluster—with **zero raw image writes**, deterministic subject-level array sharding, automatic hardware site fingerprinting (`sidecar_site`), and a single post-merge Dual-Index (`Q_abs`, `Q_rel_pct`, longitudinal `ΔQ_abs`) scoring step.

---

## 1. Two-Stage Architecture

```text
Read-Only HPC BIDS (/adni_bids or /ppmi_bids)
   │
   ├─► [Stage A] SLURM Array Job (`--array=0-99`)
   │     Each task runs:
   │       ghibli extract-iqms --bids-dir /data --shard-index $SLURM_ARRAY_TASK_ID --num-shards 100 \
   │         --workers 4 --device cpu --out /work/shards/iqms_shard_${SLURM_ARRAY_TASK_ID}.tsv
   │     • Deterministic subject-level round-robin sharding (all sessions/modalities of a subject stay together)
   │     • Records `sidecar_site` (`Manufacturer_Model_FieldStrengthT_Serial`) from BIDS JSON sidecars in 0 ms
   │     • Follows symlinked DataLad / HPC subject directories safely (`os.walk(followlinks=True)`)
   │     • Streaming read-only ingestion: 0 GB intermediate image scratch
   │
   └─► [Stage B] Single Dependent Merge + Dual-Index QC Job (`--dependency=afterok:<ARRAY_JOBID>`)
         1. ghibli merge-iqms --inputs "/work/shards/iqms_shard_*.tsv" --out /out/cohort_iqms_merged.tsv
            (deduplicates retried shards on `(subject, session, modality, scan_id)`, sorts deterministically)
         2. ghibli qc-index --iqms-tsv /out/cohort_iqms_merged.tsv \
              --participants-tsv /data/participants.tsv \
              --subject-col subject --time-col session --covar-cols age,sex \
              --out /out/cohort_dual_qc.tsv \
              --out-components /out/cohort_zscores.tsv \
              --plot-out /out/cohort_quadrants.png
            (auto-uses `sidecar_site`, auto-dispatches T1w/BOLD/DWI `Q_abs` presets, computes
             LOO log-t `Q_rel_pct` + longitudinal `ΔQ_abs` / `q_rel_delta_pct`)
```

---

## 2. Container Blueprint (Deferred Build — Build Once When Ready)

Bake the EVAC+ brain-extraction weights into the image at build time so compute nodes run **100% offline** with zero HuggingFace/network calls:

```singularity
# Apptainer.ghibli_cpu.def  (~2.5 GB final .sif; zero GPU queue wait)
Bootstrap: docker
From: python:3.12-slim

%environment
    export OMP_NUM_THREADS=1
    export MKL_NUM_THREADS=1
    export OPENBLAS_NUM_THREADS=1
    export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
    export XDG_CACHE_HOME=/opt/ghibli_cache
    export HF_HOME=/opt/ghibli_cache/hf

%files
    . /opt/ghibli

%post
    apt-get update && apt-get install -y --no-install-recommends git libgomp1 && rm -rf /var/lib/apt/lists/*
    pip install --no-cache-dir uv
    cd /opt/ghibli
    uv pip install --system --no-cache ".[cpu]"
    mkdir -p /opt/ghibli_cache/hf
    # Pre-warm EVAC+ weights inside image so HPC compute nodes need zero internet access:
    python -c "import numpy as np; from ghibli.iqm.structural import extract_structural_iqms; v=np.zeros((64,64,64),np.float32); v[16:48,16:48,16:48]=100; extract_structural_iqms(v,(2.0,2.0,2.0),device='cpu')"
```

Build locally (or on a build node with network):
```bash
apptainer build ghibli_cpu.sif Apptainer.ghibli_cpu.def
```

---

## 3. Ready-to-Adapt SLURM Scripts (`ADNI` & `PPMI`)

### Stage A: `submit_extract_array.sbatch`
```bash
#!/bin/bash
#SBATCH --job-name=ghibli_extract
#SBATCH --array=0-99%50          # 100 shards, max 50 concurrent tasks (gentle on Lustre)
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/extract_%A_%a.out
#SBATCH --error=logs/extract_%A_%a.err

set -euo pipefail

SIF="/path/to/containers/ghibli_cpu.sif"
BIDS_DIR="/path/to/adni_or_ppmi_bids"        # mounted read-only!
OUT_DIR="/path/to/ghibli_out/adni"           # or /ppmi
NUM_SHARDS=100

mkdir -p "${OUT_DIR}/shards" logs
SHARD_TSV="${OUT_DIR}/shards/iqms_shard_$(printf '%04d' ${SLURM_ARRAY_TASK_ID}).tsv"

# Skip already-completed shard on job resubmission (idempotent preemption recovery)
if [[ -s "${SHARD_TSV}" ]]; then
    echo "Shard ${SLURM_ARRAY_TASK_ID} already complete: ${SHARD_TSV}"
    exit 0
fi

apptainer exec --cleanenv \
    -B "${BIDS_DIR}:/data:ro" \
    -B "${OUT_DIR}:/out:rw" \
    "${SIF}" \
    ghibli extract-iqms \
        --bids-dir /data \
        --shard-index "${SLURM_ARRAY_TASK_ID}" \
        --num-shards "${NUM_SHARDS}" \
        --workers 4 \
        --device cpu \
        --out "/out/shards/iqms_shard_$(printf '%04d' ${SLURM_ARRAY_TASK_ID}).tsv"
```

### Stage B: `submit_merge_and_qc.sbatch`
```bash
#!/bin/bash
#SBATCH --job-name=ghibli_merge_qc
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/merge_qc_%j.out

set -euo pipefail

SIF="/path/to/containers/ghibli_cpu.sif"
BIDS_DIR="/path/to/adni_or_ppmi_bids"
OUT_DIR="/path/to/ghibli_out/adni"

apptainer exec --cleanenv \
    -B "${BIDS_DIR}:/data:ro" \
    -B "${OUT_DIR}:/out:rw" \
    "${SIF}" bash -c '
        ghibli merge-iqms \
            --inputs "/out/shards/iqms_shard_*.tsv" \
            --out /out/cohort_iqms_merged.tsv

        # Standard Dual-Index QC (auto-uses sidecar_site, auto-dispatches T1w/BOLD/DWI presets)
        ghibli qc-index \
            --iqms-tsv /out/cohort_iqms_merged.tsv \
            --participants-tsv /data/participants.tsv \
            --subject-col subject \
            --time-col session \
            --covar-cols age,sex \
            --out /out/cohort_dual_qc_standard.tsv \
            --out-components /out/cohort_zscores.tsv \
            --plot-out /out/cohort_quadrants_standard.png

        # Mask-free clinical pathology-tolerant T1w pass (for heavy aging WMH / lacunes)
        ghibli qc-index \
            --iqms-tsv /out/cohort_iqms_merged.tsv \
            --participants-tsv /data/participants.tsv \
            --subject-col subject \
            --time-col session \
            --covar-cols age,sex \
            --clinical-lesion-robust \
            --out /out/cohort_dual_qc_clinical.tsv \
            --plot-out /out/cohort_quadrants_clinical.png
    '
```

Submit both stages chained automatically:
```bash
JOB_A=$(sbatch --parsable submit_extract_array.sbatch)
sbatch --dependency=afterok:${JOB_A} submit_merge_and_qc.sbatch
```

---

## 4. Study-Specific Notes (`ADNI` vs. `PPMI`)

| Cohort | Key External Anchors (Keep on HPC!) | Specific Validations to Run Post-Merge |
| :--- | :--- | :--- |
| **`ADNI`** | Mayo Clinic manual QC pass/fail grades (`MAYOADIRL_MRI_IMAGEQC`), `ADNIMERGE` (`AGE`, `PTGENDER`, `DX`, FreeSurfer volumes), `1.5T` vs. `3T` scanner metadata | 1. Zero-shot `Q_abs` & `Dual-Index` ROC-AUC + ECE vs. Mayo manual QC across `50+` clinical scanners.<br>2. Compare `standard` vs. `--clinical-lesion-robust` against WMH/atrophy burden.<br>3. Verify longitudinal `ΔQ_abs` & `q_rel_delta_pct` catch visit-level motion drops without attenuating true AD atrophy trajectories. |
| **`PPMI`** | `MDS-UPDRS` Part III & resting-tremor subscores, cohort group (`PD` / `Control` / `Prodromal`), multi-modal `T1w` + `BOLD` + `DWI` + longitudinal visits | 1. Correlate `T1w`/`BOLD`/`DWI` `Q_abs` with `MDS-UPDRS` tremor/motor severity across `30+` sites.<br>2. Audit whether longitudinal `ΔQ_abs` separates progressive PD tremor worsening from biological progression (protecting longitudinal `fwDTI` / cortical thinning slopes).<br>3. Verify automatic `T1w` + `BOLD` + `DWI` preset dispatch and `.bvec` flip detection (`gradient_table_ratio`) across all PPMI scanners. |

---

## 5. Sizing & DUA / Privacy Checklist
- **Disk:** `0 GB` intermediate image scratch; `< 25–200 MB` final TSVs + PNGs even for `30,000` scans.
- **Lustre safety:** Keep `OMP_NUM_THREADS=1`, throttle concurrency (`%50` on SLURM array), and never re-read 30k JSON sidecars during Stage B (`sidecar_site` is already embedded in each shard TSV).
- **DUA compliance:** Never export raw NIfTIs or subject-level IDs off the HPC; export only aggregate summary JSONs (site-level medians, AUCs, correlations, ECE, CIs) and anonymized distribution figures.
