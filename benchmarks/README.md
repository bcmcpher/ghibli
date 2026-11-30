# `ghibli` Empirical Benchmarks

Reproducible benchmark scripts, lightweight aggregate reference baselines, and documentation validating `ghibli`'s built-in IQMs, artifact physics, multi-site harmonization, and interoperability against real datasets (such as MR-ART + official MRIQC 24.0.2).

> **Repository Hygiene:** Only lightweight Python scripts, YAML configs, documentation, and small aggregate reference JSONs (`benchmarks/references/`, no subject-level rows) live under `benchmarks/`. All generated datasets, extracted IQMs, MRIQC derivatives, figures, and reports are written to `benchmark_output/` (gitignored) or any custom `--out-dir` outside the repository.

## Benchmark Suite

| Script | Stage | Status | Description |
| :--- | :--- | :--- | :--- |
| `01_mriqc_alignment.py` | **Stage 1A** | **Completed (v1 baseline)** | Cross-validates `ghibli extract-iqms` against official **MRIQC 24.0.2** (`group_T1w.tsv`) and human ratings (`scores.tsv`) across all 436 MR-ART scans, reporting cross-sectional & within-subject motion-delta alignment, Score 1/2/3 ROC-AUC parity, and empirical motion-delta quantiles for Stage 1B calibration. |

Tracked aggregate reference baseline: [`references/mrart_stage1a_baseline.json`](references/mrart_stage1a_baseline.json).

---

## Stage 1A Results: `ghibli` vs. MRIQC 24.0.2 on MR-ART (`n = 436` scans, 148 subjects)

- **Dataset:** MR-ART T1w (`acq-standard`: 148, `acq-headmotion1`: 141, `acq-headmotion2`: 147; human ratings Score 1: 129, Score 2: 109, Score 3: 198).
- **Runtime:** 436 scans extracted in **3,174.5 s** across 4 CPU workers (**7.28 s/scan effective**, vs. ~15–30 min/scan for full MRIQC).
- **Alignment tiers (22 shared structural IQMs):** **5 STRONG** (`ρ ≥ 0.75`), **7 MODERATE** (`max(ρ, Δρ) ≥ 0.45`), **10 GAP** (`max(ρ, Δρ) < 0.45`, including `qi_1` where MRIQC 24.0.2 outputs constant `0.0` on all 436 Siemens MR-ART scans).

### Multivariate QC Prediction Parity (5-Fold Subject-Grouped Logistic Regression CV)

| Feature Set | Features | Macro-F1 | QWK | AUC (1 vs 2+3) | AUC (3 vs 1+2) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `MRIQC_24.0.2_shared` | 21 | **0.7548** | **0.8485** | **0.9526** | **0.9685** |
| `ghibli_shared` | 21 | 0.7472 | 0.8391 | 0.9411 | 0.9558 |
| `ghibli_all_structural` | 28 | 0.7371 | 0.8346 | 0.9376 | 0.9566 |

Despite running ~100× faster with zero external registration or brain-extraction pipeline, `ghibli`'s shared structural IQMs already land within **0.008–0.013** of official MRIQC 24.0.2 on Macro-F1, QWK, and binary motion-detection ROC-AUC.

### Per-Metric Alignment & Human Motion Discrimination

| Metric | Tier | Spearman ρ | Pearson r | Δ-Motion ρ | Scale (`ghibli`/MRIQC) | MRIQC AUC (1v2 / 1v3) | `ghibli` AUC (1v2 / 1v3) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `snrd_total` | `STRONG` | +0.922 | +0.897 | +0.669 | 0.532 | 0.846 / 0.994 | 0.797 / 0.988 |
| `summary_bg_p95` | `STRONG` | +0.920 | +0.899 | +0.947 | 0.625 | 0.834 / 0.998 | 0.809 / 0.989 |
| `summary_bg_mean` | `STRONG` | +0.877 | +0.837 | +0.930 | 0.707 | 0.808 / 0.996 | 0.781 / 0.962 |
| `summary_bg_stdv` | `STRONG` | +0.870 | +0.857 | +0.906 | 0.647 | 0.847 / 0.994 | 0.777 / 0.964 |
| `fber` *(n=224)* | `STRONG` | +0.786 | +0.602 | +0.439 | 0.160 | 0.660 / 0.930 | 0.857 / 0.987 |
| `efc` | `MODERATE` | +0.635 | +0.660 | **+0.967** | 0.812 | 0.580 / 0.794 | 0.569 / 0.697 |
| `inu_med` | `MODERATE` | +0.567 | +0.563 | +0.803 | 1.400 | 0.795 / 0.990 | 0.612 / 0.781 |
| `snr_gm` | `MODERATE` | +0.563 | +0.577 | +0.636 | 1.175 | 0.618 / 0.781 | 0.612 / 0.774 |
| `wm2max` | `MODERATE` | +0.507 | +0.561 | +0.065 | 1.026 | 0.623 / 0.853 | 0.516 / 0.507 |
| `fwhm_z` | `MODERATE` | +0.492 | +0.469 | +0.029 | 0.815 | 0.509 / 0.522 | 0.569 / 0.783 |
| `snr_total` | `MODERATE` | +0.452 | +0.460 | +0.477 | 0.309 | 0.652 / 0.851 | 0.539 / 0.644 |
| `summary_wm_mean` | `MODERATE` | +0.171 | +0.088 | +0.531 | 0.420 | 0.709 / 0.915 | 0.514 / 0.627 |
| `snr_wm` | `GAP` | +0.437 | +0.405 | +0.397 | 0.637 | 0.665 / 0.871 | 0.566 / 0.691 |
| `qi_2` | `GAP` | +0.312 | +0.280 | +0.022 | 290.940 | 0.625 / 0.734 | 0.726 / 0.954 |
| `inu_range` | `GAP` | +0.273 | +0.222 | -0.191 | 1.763 | 0.715 / 0.966 | 0.521 / 0.513 |
| `fwhm_avg` | `GAP` | +0.270 | +0.205 | -0.127 | 0.725 | 0.526 / 0.616 | 0.590 / 0.797 |
| `cnr` | `GAP` | +0.171 | +0.178 | +0.014 | 1.354 | 0.736 / 0.959 | 0.507 / 0.532 |
| `fwhm_y` | `GAP` | +0.166 | +0.094 | -0.106 | 0.686 | 0.533 / 0.635 | 0.589 / 0.800 |
| `fwhm_x` | `GAP` | +0.165 | +0.100 | -0.213 | 0.674 | 0.543 / 0.666 | 0.599 / 0.783 |
| `summary_gm_mean` | `GAP` | +0.132 | +0.087 | +0.019 | 0.344 | 0.545 / 0.545 | 0.527 / 0.695 |
| `cjv` | `GAP` | +0.053 | -0.006 | -0.168 | 1.006 | 0.819 / 0.985 | 0.505 / 0.526 |
| `qi_1` *(MRIQC=0)* | `GAP` | `nan` | `nan` | `nan` | `nan` | 0.500 / 0.500 | 0.734 / 0.728 |

### Diagnosed Root Causes of Stage 1A Alignment Gaps

1. **Hard intensity truncation + full-head mask (`cjv`, `cnr`, `snr_wm`, `snr_total`, `wm2max`, `summary_wm/gm_mean`):**
   - `extract_structural_iqms` currently calls `compute_anatomical_priors(v)` without intracranial brain extraction (`brain_mask = head_mask`, including neck/jaw/scalp fat) and splits WM/GM via hard percentile truncation (`[p25, split)` and `[split, p95]`).
   - Truncating a blurred unimodal histogram into two disjoint intervals artificially caps `wm_std` and `gm_std`, pinning `cjv` at `~0.65` and `cnr` at `~2.11` even under severe Score 3 motion (where MRIQC `cjv` jumps `0.54 → 0.78`, AUC `0.985`, and `cnr` drops `1.89 → 1.26`, AUC `0.959`).
   - Additionally, MRIQC defines `snr_total = (snr_csf + snr_gm + snr_wm) / 3` (verified to `1e-15`), whereas `ghibli` computes `fg_mean / fg_std` over the whole head (`~1.96` vs. MRIQC `~6.83`), and MRIQC normalizes brain intensities before computing `summary_wm_mean` / `summary_gm_mean`.
2. **N4ITK mask, FWHM, and median division (`inu_range`, `inu_med`):**
   - `compute_inu_n4` runs N4 over the full `head_mask` (neck dropoff dominates `p95 - p5`), uses `FWHM = 0.30` (vs. MRIQC/ANTs `0.15`), and divides `bias_arr` by `b_med` before taking `p95 - p5`—canceling the motion-induced bias shift (`ghibli` AUC `0.513` vs. MRIQC `0.966`).
3. **FWHM scaling factor & head-boundary blurring (`fwhm_avg`, `fwhm_x`, `fwhm_y`, `fwhm_z`):**
   - `ghibli` uses `-2 ln(2)` instead of AFNI `3dFWHMx`'s `-4 ln(2)`, producing an exact `1/√2 ≈ 0.707` scale offset (empirical median ratio `0.725`).
   - Computing FWHM on the unmasked head includes sharp skull/air edges that blur under motion (`ghibli` FWHM rises with motion, AUC `0.798`), whereas MRIQC's intracranial `3dFWHMx` slightly decreases under severe ringing (`d = -0.461`).
4. **Reference dataset / Mortamet formula quirks (`qi_1`, `qi_2`, `fber`):**
   - On MR-ART (Siemens prescan-normalized air), MRIQC 24.0.2 emits `qi_1 = 0.0` for all 436 scans and `fber = -1.0` sentinel for 212/436 (48.6%) scans, whereas `ghibli`'s `qi_1` (AUC `0.734/0.728`) and `fber` (AUC `0.857/0.987`) remain informative across all 436 scans.
   - `ghibli`'s `qi_2` computes L1 total variation against a 1-coil Rayleigh PDF (`~0.49–0.73`) rather than MRIQC's Mortamet upper-tail chi goodness-of-fit (`~0.002`), giving a `~291×` scale ratio despite strong Score 3 separation (`ghibli` AUC `0.954` vs. MRIQC `0.734`).

### Empirical MR-ART Motion-Delta Targets (for Stage 1B `motion_3d` Calibration)

Paired within-subject relative deltas (`(motion - standard) / |standard|`) from [`references/mrart_stage1a_baseline.json`](references/mrart_stage1a_baseline.json):

| Metric | MRIQC Median Rel Δ (Score 2 vs 1, n=66) | MRIQC Median Rel Δ (Score 3 vs 1, n=158) | `ghibli` Median Rel Δ (Score 2 vs 1) | `ghibli` Median Rel Δ (Score 3 vs 1) |
| :--- | ---: | ---: | ---: | ---: |
| `efc` | +2.28% (`[+1.56%, +3.11%]`) | +5.29% (`[+3.87%, +7.67%]`) | +2.00% | +4.93% |
| `snrd_total` | -44.96% (`[-58.51%, -35.36%]`) | -77.78% (`[-86.68%, -68.01%]`) | -33.85% | -59.39% |
| `cjv` | +14.90% (`[+10.71%, +22.74%]`) | +40.81% (`[+28.61%, +56.57%]`) | -0.18% *(gap)* | -0.69% *(gap)* |
| `cnr` | -10.77% (`[-15.62%, -7.04%]`) | -31.60% (`[-43.78%, -23.35%]`) | +0.10% *(gap)* | +0.06% *(gap)* |
| `inu_range` | +19.12% (`[+9.32%, +36.60%]`) | +89.31% (`[+50.66%, +133.33%]`) | +1.63% *(gap)* | -0.04% *(gap)* |
| `wm2max` | -3.49% (`[-6.23%, -1.83%]`) | -15.98% (`[-22.30%, -10.29%]`) | +0.36% *(gap)* | -0.12% *(gap)* |

---

## Quickstart (Stage 1A)

```bash
# Conservative default (2 CPU workers, resumable cache in benchmark_output/01_mriqc_alignment)
uv run --no-sync python benchmarks/01_mriqc_alignment.py \
  --bids-dir ../data/mrart/bids \
  --mriqc-tsv ../data/nipoppy/derivatives/mriqc/24.0.2/output/group_T1w.tsv \
  --scores-tsv ../data/mrart/derivatives/scores.tsv \
  --out-dir benchmark_output/01_mriqc_alignment \
  --workers 2
```

Pass `--limit-subjects 20` for a quick 60-scan preview before running all 148 subjects (436 scans). Re-running with the same `--out-dir` automatically reuses cached `ghibli_iqms.tsv` rows.
