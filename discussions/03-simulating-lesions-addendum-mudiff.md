# Discussion 3 Addendum — Simulating Lesions: MU-Diff Reference

> **Merge note:** Standalone reference addendum created to fold into **Discussion 3 (`3 - simulating lesions`)** once the unsynced work from the other system is merged.

## Reference

- **Title:** *MU-Diff: a mutual learning diffusion model for synthetic MRI with application for brain lesions*
- **Authors:** Sanuwani Dayarathna (Sanuwani Hewa Munasinghe), Yicheng Wu, Jianfei Cai, Tien-Tsin Wong, Meng Law, Kh Tohidul Islam, Himashi Peiris, and Zhaolin Chen
- **Venue:** *npj Artificial Intelligence*, Vol. 1, Article 11 (2025)
- **DOI / URL:** [10.1038/s44387-025-00016-8](https://www.nature.com/articles/s44387-025-00016-8)
- **Official Code:** [github.com/sanuwanihewa/MU-Diff](https://github.com/sanuwanihewa/MU-Diff)

## Key Summary

Synthesizing brain lesions across multiple MRI contrasts is difficult because lesion appearance is highly heterogeneous and varies sharply across sequences, making it hard to preserve fine-grained pathological detail while leveraging complementary multi-contrast information.

**MU-Diff** addresses this with a **mutual learning adversarial diffusion** architecture:

- **Dual mutually trained denoising networks:** One network focuses on contrast-specific feature representations across heterogeneous MRI contrasts, while the second performs contrast-aware adaptation to capture subtle pathological variations.
- **Shared critic network:** Enforces cross-contrast consistency, drives collaborative learning between the two denoisers, and highlights critical lesion regions to guide targeted synthesis.
- **Empirical validation:** Benchmarked on two public brain lesion datasets (treating each contrast as a missing target) and validated on a brain tumor dataset as well as a multi-contrast healthy MRI dataset. The paper reports improved lesion synthesis accuracy and stronger downstream lesion segmentation performance relative to prior state-of-the-art synthesis baselines.

## Relevance to `ghibli` (Simulating Lesions)

1. **Multi-contrast lesion realism vs. healthy Bloch mapping:** `ghibli`'s current contrast conversion (`src/ghibli/synthesis/contrast.py`) maps healthy `T1w` intensities to `T2w` / `FLAIR` / EPI via N4-normalized, monotone Bloch-anchored PCHIP splines. Pathological tissue violates global healthy tissue-intensity monotonicity (e.g., hyperintense lesions on `FLAIR`/`T2w` that are hypointense or isointense on `T1w`), so cross-contrast lesion simulation needs either explicit lesion-aware physics/tissue priors or learned multi-contrast generative models like MU-Diff.
2. **Cross-contrast consistency & downstream QC/segmentation evaluation:** MU-Diff's evaluation emphasizes both synthesis fidelity across missing contrasts and downstream lesion segmentation utility—a useful framing if `ghibli` introduces simulated lesions to test how MRI artifacts and multi-site harmonization affect both blind IQMs and lesion-bearing clinical tasks.
3. **Reference baseline / design inspiration:** Provides a peer-reviewed diffusion baseline (with public PyTorch code) to compare against simpler parametric/physics-based lesion injection approaches in Discussion 3.
