# Harmonization Addendum — PCNtoolkit as an Additional Multi-Site Comparator to ComBat / CovBat

> **Merge note:** Standalone reference & evaluation addendum created to fold into the multi-site harmonization discussion / benchmark plan once the unsynced work from the other compute system is merged.

## Verdict

**Yes — PCNtoolkit is a high-value, scientifically complementary comparison to ComBat and CovBat**, not merely another batch-removal variant. While `ghibli`'s current harmonization module (`src/ghibli/harmonization/combat.py`, backed by `combatlearn`) compares marginal Empirical-Bayes location/scale removal (**ComBat**) against covariance-aware alignment (**CovBat**), **PCNtoolkit** introduces the **normative modeling** paradigm (**Warped Bayesian Linear Regression [W-BLR]** and **Hierarchical Bayesian Regression [HBR]**).

Comparing ComBat, CovBat, and PCNtoolkit side by side on `ghibli`'s ground-truth simulated multi-site IQMs exposes genuine trade-offs across **non-Gaussianity, multivariate covariance, site–quality confounding, and unseen-site generalization** that neither ComBat nor CovBat alone can surface.

## Software & Key References

- **Toolkit:** `pcntoolkit` (Predictive Clinical Neuroscience toolkit; v1.x object-oriented rewrite with `NormativeModel`, `BLR`, `HBR`, and `NormativeModel.harmonize(data, reference_batch_effect=...)`)
  - **Code:** [github.com/predictive-clinical-neuroscience/PCNtoolkit](https://github.com/predictive-clinical-neuroscience/PCNtoolkit)
  - **Docs:** [pcntoolkit.readthedocs.io](https://pcntoolkit.readthedocs.io/en/stable/)
- **HBR for multi-site neuroimaging:** Kia, S. M., et al. (2020). *Hierarchical Bayesian Regression for Multi-Site Normative Modeling of Neuroimaging Data.* MICCAI. DOI: [10.1007/978-3-030-59728-3_68](https://doi.org/10.1007/978-3-030-59728-3_68)
- **Warped BLR (scalable non-Gaussian):** Fraza, C. J., Dinga, R., Beckmann, C. F., & Marquand, A. F. (2021). *Warped Bayesian linear regression for normative modelling of big data.* *NeuroImage*, 245, 118715. DOI: [10.1016/j.neuroimage.2021.118715](https://doi.org/10.1016/j.neuroimage.2021.118715)
- **HBR vs. ComBat head-to-head:** Bayer, J. M. M., Kia, S. M., et al. (2022). *Accommodating site variation in neuroimaging data using normative and hierarchical Bayesian models.* *NeuroImage*, 264, 119699. DOI: [10.1016/j.neuroimage.2022.119699](https://doi.org/10.1016/j.neuroimage.2022.119699)
- **Federated HBR & unseen-site transfer:** Kia, S. M., et al. (2022). *Closing the life-cycle of normative modeling using federated hierarchical Bayesian regression.* *PLOS ONE*, 17(12), e0278776. DOI: [10.1371/journal.pone.0278776](https://doi.org/10.1371/journal.pone.0278776)
- **Protocol & best practices:** Rutherford, S., et al. (2022). *The normative modeling framework for computational psychiatry.* *Nature Protocols*, 17, 1711–1734. DOI: [10.1038/s41596-022-00696-5](https://doi.org/10.1038/s41596-022-00696-5)
- **Non-Gaussian SHASH HBR:** de Boer, A. A. A., Bayer, J. M. M., Kia, S. M., Rutherford, S., et al. (2024). *Non-Gaussian normative modelling with hierarchical Bayesian regression.* *Imaging Neuroscience*, 2, 1–36. DOI: [10.1162/imag_a_00132](https://doi.org/10.1162/imag_a_00132)
- *(Related lightweight bridge)* **ComBat-GAM:** Pomponio, R., et al. (2020). *Harmonization of large MRI datasets for the analysis of brain imaging patterns throughout the lifespan.* *NeuroImage*, 208, 116450. DOI: [10.1016/j.neuroimage.2019.116450](https://doi.org/10.1016/j.neuroimage.2019.116450)

## Methodological Comparison

| Dimension | ComBat (`combatlearn`, `fortin`) | CovBat (`combatlearn`, `chen`) | PCNtoolkit — Warped BLR / SHASH HBR (`pcntoolkit` v1.x) |
| :--- | :--- | :--- | :--- |
| **Core paradigm** | Empirical-Bayes additive & multiplicative batch removal | ComBat + PCA-space Empirical-Bayes covariance alignment | Normative regression modeling site as batch/random effects (partial pooling in HBR) |
| **Distributional assumptions** | Gaussian residuals; linear covariate effects | Gaussian residuals; linear PCA covariance adjustment | **Non-Gaussian & heteroskedastic** (sinh-arcsinh warping in W-BLR; SHASH / Beta likelihoods in HBR) |
| **Univariate vs. multivariate** | Univariate per IQM (EB shrinkage across features) | **Multivariate** (explicitly aligns inter-IQM covariance/correlation) | **Strictly univariate** (`NormativeModel` clones and fits one model per IQM independently) |
| **Site $\times$ covariate confounding** | Can over-correct or strip true variance when site correlates with covariates or trajectories are nonlinear (Bayer et al., 2022) | Same linear covariate model prior to PCA step | B-spline / nonlinear covariate basis + hierarchical random effects preserve biological/defect variance better under confounding |
| **Unseen / new scanner sites** | Cannot adapt to unseen sites without refitting | Cannot adapt to unseen sites without refitting | **Transfer learning / site adaptation** using a small local calibration set of clean scans (+ federated training) |
| **Primary outputs** | Harmonized IQMs in original units | Harmonized IQMs in original units | (1) Site-adjusted **deviation $Z$-scores / centiles**, and (2) Reference-site harmonized IQMs via `model.harmonize()` |
| **Compute & dependency footprint** | Very fast (ms–s); lightweight (`combatlearn`) | Fast (s); lightweight | **W-BLR:** fast analytical/optimizer fit. **HBR:** slow MCMC (`PyMC` / `PyTensor` / `nutpie`); heavy dependency stack |

## Relevance & Testable Hypotheses for `ghibli`

1. **Non-Gaussian, bounded, and heteroskedastic IQMs:**
   `ghibli`'s scanner profiles (`configs/sites_catalog.yaml`) apply nonlinear `contrast_gamma`, non-central $\chi$ coil noise, anisotropic PSF blurring, and peripheral `g_factor_strength`, producing right-skewed, positive-only, or bounded IQMs (e.g., `EFC` in `[0, 1]`, `FBER`, `qi_1`, `cjv`, `snr_total`). Testing **Warped BLR** and **SHASH HBR** directly quantifies how much marginal error stems from ComBat/CovBat's Gaussian assumption.
2. **Univariate non-Gaussianity vs. multivariate covariance (`audit.py`):**
   Because PCNtoolkit fits each IQM independently, it does **not** directly align cross-IQM residual covariance. `src/ghibli/harmonization/audit.py` already tracks both marginal metrics (`mean_anova_f`, `mean_levene_stat`) and multivariate metrics (`covariance_frobenius_dist`, `correlation_frobenius_dist`, `site_rf_auc`). This yields a crisp empirical test:
   - Does PCNtoolkit outperform ComBat on marginal location/scale/skewness and confounded `defect_burden_r2`?
   - Does CovBat still outperform univariate PCNtoolkit on `correlation_frobenius_dist` and nonlinear multivariate `site_rf_auc`?
   - Does a hybrid (PCNtoolkit marginal warping/Z-scoring + CovBat-style PC covariance harmonization) beat both?
3. **Two complementary evaluation modes:**
   - **Mode A — Direct harmonization comparator (apples-to-apples):** Fit `NormativeModel` (W-BLR / HBR) with `site_id` as batch effect and call `model.harmonize(data, reference_batch_effect=...)` to map IQMs onto a reference scanner, then score through the existing `_evaluate_stage()` pipeline in `audit.py`.
   - **Mode B — Normative QC & unseen-site transfer (unique to PCNtoolkit):** Fit a normative model strictly on **clean / QC-passing multi-site scans** (no defect labels required), adapt to a held-out **unseen scanner site** with a small clean calibration subset, and evaluate whether resulting per-scan **$Z$-scores** remove site bias while improving defect detection (`defect_burden_r2`, `qc_macro_f1`, `qc_cohen_kappa`).
4. **Stress-testing site $\times$ defect-burden confounding:**
   Current harmonization smoke tests (`tests/test_site_harmonization.py`, `tutorials/getting_started/04_multisite_simulation.py`) use balanced `multisite_factorial` designs. Real cohorts often confound scanner quality with artifact burden (e.g., higher motion/noise at 1.5T or clinical sites). Dialing synthetic site $\times$ `defect_burden` correlation in `ghibli` lets us directly benchmark ComBat/CovBat over-correction vs. HBR partial pooling against known ground truth.

## Practical Integration Notes

1. **Isolate dependencies as a separate optional extra:** Keep `harmonization = ["combatlearn>=2.0.0"]` lightweight in `pyproject.toml`, and place `pcntoolkit>=1.0.0` in a separate optional extra (e.g., `normative`) so `PyMC` / `PyTensor` / `ArviZ` are not pulled into standard installs.
2. **Scope to benchmarks, not fast unit tests:** Use **Warped BLR** as the fast PCNtoolkit baseline and **SHASH HBR** in dedicated `benchmarks/` scripts with adequate per-site sample sizes ($N_{\text{site}} \gtrsim 20\text{--}30+$; small 6–18 scan/site smoke cohorts are underpowered for HBR MCMC variance estimation).
3. **Enforce out-of-sample evaluation across all methods:** `audit.py` currently fits ComBat/CovBat on the full table before cross-validated site/QC scoring. Any formal benchmark comparing ComBat, CovBat, ComBat-GAM, and PCNtoolkit should fit harmonizers strictly inside training folds (plus leave-one-site-out + small calibration split for HBR adaptation) to prevent leakage and evaluate unseen-site generalization fairly.
