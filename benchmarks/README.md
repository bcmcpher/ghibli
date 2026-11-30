# `ghibli` Empirical Benchmarks

Reproducible benchmark scripts, lightweight aggregate reference baselines, and documentation validating `ghibli`'s built-in IQMs, artifact physics, multi-site harmonization, and interoperability against real datasets (such as MR-ART + official MRIQC 24.0.2).

> **Repository Hygiene:** Only lightweight Python scripts, YAML configs, documentation, and small aggregate reference JSONs (`benchmarks/references/`, no subject-level rows) live under `benchmarks/`. All generated datasets, extracted IQMs, MRIQC derivatives, figures, and reports are written to `benchmark_output/` (gitignored) or any custom `--out-dir` outside the repository.

## Benchmark Suite

| Script | Stage | Status | Description |
| :--- | :--- | :--- | :--- |
| `01_mriqc_alignment.py` | **Stage 1A** | **Completed (v1 & v2)** | Cross-validates `ghibli extract-iqms` against official **MRIQC 24.0.2** (`group_T1w.tsv`) and human ratings (`scores.tsv`) across all 436 MR-ART scans, reporting cross-sectional & within-subject motion-delta alignment, Score 1/2/3 ROC-AUC parity, and empirical motion-delta quantiles for Stage 1B calibration. |

Tracked aggregate reference baselines:
- **Structural IQM v2 (current):** [`references/mrart_stage1a_v2_baseline.json`](references/mrart_stage1a_v2_baseline.json)
- **Structural IQM v1 (pre-alignment archive):** [`references/mrart_stage1a_baseline.json`](references/mrart_stage1a_baseline.json)

---

## Stage 1A Results: `ghibli` Structural IQM v2 vs. MRIQC 24.0.2 on MR-ART (`n = 436` scans, 148 subjects)

- **Dataset:** MR-ART T1w (`acq-standard`: 148, `acq-headmotion1`: 141, `acq-headmotion2`: 147; human ratings Score 1: 129, Score 2: 109, Score 3: 198).
- **Runtime:** **5.30 s/scan effective** across 4 CPU workers (~38 min for all 436 scans; **27% faster** than v1's 7.28 s/scan and ~100–150× faster than full MRIQC).
- **Alignment tiers (22 shared structural IQMs):**
  - **v1 baseline:** `5 STRONG` / `7 MODERATE` / `10 GAP`
  - **v2 current:** **`14 STRONG`** (`ρ ≥ 0.75`) / **`4 MODERATE`** (`max(ρ, Δρ) ≥ 0.45`) / **`4 GAP`** (`max(ρ, Δρ) < 0.45`)
  - Of the 4 remaining `GAP` metrics, `qi_1` is identically `0.0` in MRIQC 24.0.2 across all 436 MR-ART scans (`ghibli` AUC `0.753 / 0.860`), and `qi_2` uses a Rayleigh L1 TV estimator (`ghibli` AUC `0.747 / 0.940` vs. MRIQC `0.625 / 0.734`).

### Multivariate QC Prediction Parity (5-Fold Subject-Grouped Logistic Regression CV)

| Feature Set | Features | Macro-F1 | QWK | AUC (1 vs 2+3) | AUC (3 vs 1+2) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `MRIQC_24.0.2_shared` | 21 | **0.7548** | **0.8485** | **0.9526** | **0.9685** |
| `ghibli_shared` *(v2)* | 21 | 0.7467 | 0.8417 | 0.9401 | 0.9621 |
| `ghibli_all_structural` *(v2)* | 30 | 0.7405 | 0.8381 | 0.9408 | 0.9643 |
| `ghibli_shared` *(v1 archive)* | 21 | 0.7472 | 0.8391 | 0.9411 | 0.9558 |

### Per-Metric Alignment & Human Motion Discrimination (v2, `n = 436` scans)

| Metric | Tier (v1 → v2) | Spearman ρ (v1 → v2) | Pearson r (v2) | Δ-Motion ρ (v1 → v2) | Scale (`v2`/MRIQC) | MRIQC AUC (1v2 / 1v3) | `ghibli` v2 AUC (1v2 / 1v3) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cjv` | `GAP` → **`STRONG`** | +0.053 → **+0.983** | +0.976 | -0.168 → **+0.979** | 0.974 | 0.819 / 0.985 | **0.827 / 0.988** |
| `summary_bg_stdv` | `STRONG` → **`STRONG`** | +0.870 → **+0.975** | +0.961 | +0.906 → **+0.986** | 1.324 | 0.847 / 0.994 | **0.857 / 0.998** |
| `summary_bg_p95` | `STRONG` → **`STRONG`** | +0.920 → **+0.971** | +0.967 | +0.947 → **+0.988** | 1.360 | 0.834 / 0.998 | **0.845 / 0.998** |
| `snrd_total` | `STRONG` → **`STRONG`** | +0.922 → **+0.959** | +0.962 | +0.669 → **+0.840** | 0.684 | 0.846 / 0.994 | **0.858 / 0.998** |
| `inu_med` | `MOD` → **`STRONG`** | +0.567 → **+0.958** | +0.962 | +0.803 → **+0.953** | 1.261 | 0.795 / 0.990 | 0.748 / 0.967 |
| `summary_bg_mean` | `STRONG` → **`STRONG`** | +0.877 → **+0.954** | +0.962 | +0.930 → **+0.982** | 1.748 | 0.808 / 0.996 | **0.839 / 0.996** |
| `cnr` | `GAP` → **`STRONG`** | +0.171 → **+0.941** | +0.945 | +0.014 → **+0.960** | 1.386 | 0.736 / 0.959 | **0.758 / 0.968** |
| `wm2max` | `MOD` → **`STRONG`** | +0.507 → **+0.923** | +0.931 | +0.065 → **+0.887** | 0.962 | 0.623 / 0.853 | 0.586 / 0.782 |
| `inu_range` | `GAP` → **`STRONG`** | +0.273 → **+0.913** | +0.927 | -0.191 → **+0.951** | 1.073 | 0.715 / 0.966 | 0.612 / 0.871 |
| `fwhm_y` | `GAP` → **`STRONG`** | +0.166 → **+0.858** | +0.903 | -0.106 → **+0.911** | 1.174 | 0.533 / 0.635 | **0.578 / 0.780** |
| `fwhm_x` | `GAP` → **`STRONG`** | +0.165 → **+0.848** | +0.887 | -0.213 → **+0.841** | 1.168 | 0.543 / 0.666 | **0.573 / 0.809** |
| `fwhm_avg` | `GAP` → **`STRONG`** | +0.270 → **+0.827** | +0.875 | -0.127 → **+0.855** | 1.175 | 0.526 / 0.616 | **0.579 / 0.780** |
| `fber` *(n=224)* | `STRONG` → **`STRONG`** | +0.786 → **+0.820** | +0.673 | +0.439 → **+0.577** | 0.202 | 0.660 / 0.930 | **0.881 / 0.996** |
| `fwhm_z` | `MOD` → **`STRONG`** | +0.492 → **+0.770** | +0.819 | +0.029 → **+0.759** | 1.180 | 0.509 / 0.522 | **0.571 / 0.725** |
| `snr_wm` | `GAP` → **`MODERATE`** | +0.437 → **+0.732** | +0.748 | +0.397 → **+0.771** | 1.142 | 0.665 / 0.871 | **0.751 / 0.973** |
| `snr_total` | `MOD` → **`MODERATE`** | +0.452 → **+0.714** | +0.728 | +0.477 → **+0.760** | 1.174 | 0.652 / 0.851 | **0.674 / 0.897** |
| `summary_wm_mean` | `MOD` → **`MODERATE`** | +0.171 → **+0.705** | +0.579 | +0.531 → **+0.674** | 0.992 | 0.709 / 0.915 | **0.806 / 0.989** |
| `efc` | `MOD` → **`MODERATE`** | +0.635 → +0.635 | +0.660 | +0.967 → **+0.967** | 0.812 | 0.580 / 0.794 | 0.569 / 0.697 |
| `summary_gm_mean` | `GAP` → `GAP` | +0.132 → +0.441 | +0.260 | +0.019 → -0.086 | 0.924 | 0.545 / 0.545 | 0.539 / 0.573 |
| `snr_gm` | `MOD` → `GAP` | +0.563 → +0.369 | +0.391 | +0.636 → +0.261 | 1.164 | 0.618 / 0.781 | 0.501 / 0.514 |
| `qi_2` | `GAP` → `GAP` | +0.312 → +0.224 | +0.199 | +0.022 → -0.152 | 319.606 | 0.625 / 0.734 | **0.747 / 0.940** |
| `qi_1` *(MRIQC=0)* | `GAP` → `GAP` | `nan` → `nan` | `nan` | `nan` → `nan` | `nan` | 0.500 / 0.500 | **0.753 / 0.860** |

### What Structural IQM v2 Fixed (vs. v1)

1. **Intracranial brain extraction + fast superior airmask:** Uses cached DIPY EVAC+ ICV extraction on human-scale T1w scans (separating the ~1.45 L intracranial cavity from ~2.45 L of neck/jaw/scalp fat) with morphological fallback on compact/non-T1w scans, a 2×-downsampled head envelope (~0.13 s), and an MRIQC-style superior "hat" airmask above the inferior ICV edge.
2. **4-level N4ITK inside ICV (`FWHM=0.15`):** Runs SimpleITK N4 (`[50, 50, 30, 20]`, `shrink<=4`) inside the ICV mask and computes raw `p95(bias) - p5(bias)` without dividing by `b_med` (`inu_med` ρ `0.567 → 0.958`, `inu_range` ρ `0.273 → 0.913`, Δρ `-0.191 → +0.951`).
3. **Spatial-MRF 3-class tied-covariance GMM + MRIQC formulas:** Segments CSF/GM/WM on `v_corr[icv]` with 3D Gaussian MRF smoothing (`sigma=1.0`), harmonizes ICV intensities (`p95 -> 1000`), and implements exact MRIQC formulas for `cjv` (`(wm_mad + gm_mad) / |wm_med - gm_med|`, ρ `0.053 → 0.983`), `cnr` (`0.171 → 0.941`), `snr_total = (snr_csf + snr_gm + snr_wm) / 3`, `snrd_total` (`0.922 → 0.959`), and `wm2max` (`p99.95` on `v_corr`, ρ `0.507 → 0.923`, Δρ `0.065 → 0.887`).
4. **AFNI `3dFWHMx` smoothness (`-4 ln(2)` on `v_corr[icv]`):** Eliminates the `1/√2` scale error and skull-edge bias, lifting all four FWHM metrics (`avg/x/y/z`) to `STRONG` (`ρ = +0.770` to `+0.858`, `Δρ = +0.759` to `+0.911`).

### Empirical MR-ART Motion-Delta Targets (for Stage 1B `motion_3d` Calibration)

Paired within-subject relative deltas (`(motion - standard) / |standard|`) from [`references/mrart_stage1a_v2_baseline.json`](references/mrart_stage1a_v2_baseline.json):

| Metric | MRIQC Median Rel Δ (Score 2 vs 1, n=66) | `ghibli` v2 Median Rel Δ (Score 2 vs 1) | MRIQC Median Rel Δ (Score 3 vs 1, n=158) | `ghibli` v2 Median Rel Δ (Score 3 vs 1) |
| :--- | ---: | ---: | ---: | ---: |
| `efc` | +2.28% (`[+1.56%, +3.11%]`) | +2.00% (`[+1.35%, +2.65%]`) | +5.29% (`[+3.87%, +7.67%]`) | +4.93% (`[+3.30%, +6.56%]`) |
| `snrd_total` | -44.96% (`[-58.51%, -35.36%]`) | -43.20% (`[-51.03%, -34.34%]`) | -77.78% (`[-86.68%, -68.01%]`) | -69.68% (`[-77.55%, -61.33%]`) |
| `cjv` | +14.90% (`[+10.71%, +22.74%]`) | +12.57% (`[+7.88%, +18.31%]`) | +40.81% (`[+28.61%, +56.57%]`) | +27.98% (`[+19.14%, +36.64%]`) |
| `snr_wm` | -5.62% (`[-8.58%, -1.82%]`) | -5.39% (`[-8.98%, -3.56%]`) | -18.88% (`[-27.16%, -9.86%]`) | -14.51% (`[-19.79%, -9.94%]`) |
| `cnr` | -10.77% (`[-15.62%, -7.04%]`) | -4.35% (`[-6.60%, -2.79%]`) | -31.60% (`[-43.78%, -23.35%]`) | -13.78% (`[-19.88%, -8.62%]`) |
| `inu_range` | +19.12% (`[+9.32%, +36.60%]`) | +10.21% (`[+2.50%, +23.96%]`) | +89.31% (`[+50.66%, +133.33%]`) | +37.47% (`[+21.64%, +63.74%]`) |
| `wm2max` | -3.49% (`[-6.23%, -1.83%]`) | -1.33% (`[-3.07%, -0.12%]`) | -15.98% (`[-22.30%, -10.29%]`) | -7.79% (`[-11.46%, -4.29%]`) |
| `fwhm_avg` | +0.26% (`[-0.72%, +1.05%]`) | -0.73% (`[-1.85%, +0.33%]`) | -2.21% (`[-6.33%, +0.22%]`) | -6.32% (`[-11.37%, -2.65%]`) |

---

## Quickstart (Stage 1A)

```bash
# Conservative default (2–4 CPU workers, resumable cache in benchmark_output/01_mriqc_alignment_v2)
uv run --no-sync python benchmarks/01_mriqc_alignment.py \
  --bids-dir ../data/mrart/bids \
  --mriqc-tsv ../data/nipoppy/derivatives/mriqc/24.0.2/output/group_T1w.tsv \
  --scores-tsv ../data/mrart/derivatives/scores.tsv \
  --out-dir benchmark_output/01_mriqc_alignment_v2 \
  --workers 4
```

Pass `--limit-subjects 30` for a quick ~90-scan preview before running all 148 subjects (436 scans). Re-running with the same `--out-dir` automatically reuses cached `ghibli_iqms.tsv` rows.
