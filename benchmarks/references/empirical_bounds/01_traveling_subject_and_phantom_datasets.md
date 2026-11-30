# 01. Open Traveling-Subject ("Human Phantom") & Physical Phantom Datasets

This catalog inventories publicly accessible multi-site MRI datasets suitable for:
1. Quantifying **real between-scanner / between-vendor IQM shifts** (location, scale, and covariance) without relying on synthetic ComBat/CovBat assumptions.
2. Separating **scanner/site-level systematic baselines** from **within-scanner scan-rescan (session-level) stochastic variability**.
3. Validating `ghibli`'s `SiteProfileConfig` (`configs/sites_catalog.yaml`) and Stage 2 ComBat/CovBat harmonization benchmarks (`benchmarks/03_harmonization_benchmark.py`).

---

## 1. Traveling-Subject ("Human Phantom") Multi-Site Datasets

| Dataset | Key Citation | Subjects / Sessions | Scanners & Vendors | Field Strengths | Modalities | Within-Scanner Repeats? | Format & Access | Fit for `ghibli` Stage 2 |
| :--- | :--- | :--- | :--- | :--- | :--- | :---: | :--- | :--- |
| **ON-Harmony** *(Oxford-Nottingham Harmonisation)* | Warrington et al. (2023, *Imaging Neuroscience*; 2024/2025 data release) | **20** healthy traveling subjects (Phases A & B) | **6** scanners across 5 sites — **Siemens, GE, Philips** (e.g., Prisma/Trio, Achieva, GE Premier) | 3T | **T1w, T2w, dMRI, rs-fMRI, SWI** (UK Biobank-aligned) | **Yes** (subset repeated on same scanner) | **BIDS** on **OpenNeuro `ds004712`** (public, no DUA; DataLad/CLI ready) | **Tier 1 (Best overall)** — all 3 vendors, 5 modalities, built-in scan-rescan repeats |
| **SRPBS Traveling Subject** *(DecNef Project)* | Tanaka et al. (2021, *Scientific Data* 8:227, DOI `10.1038/s41597-021-01004-8`) | **9** healthy traveling subjects (**411** scans) | **12** scanner setups across 9+ Japanese institutions (**Siemens, GE, Philips**) | 3T | **T1w** (defaced), **rs-fMRI**, optional `fmap` + **precomputed MRIQC `group_T1w.tsv` / `group_bold.tsv`** | **Yes** (multiple visits) | **BIDS** (~19.1 GB S3 archive) via [ATR BICR Portal](https://bicr-resource.atr.jp/) (free academic registration) | **Tier 1 (Best for immediate T1w/BOLD IQM validation)** — ships MRIQC TSVs out of the box |
| **SPINS Traveling Human Phantoms** | Hawco et al. (2018, 2022) | **4** healthy traveling human phantoms (annual 2014–2018) | **3+ sites** (CAMH, MPRC, Zucker Hillside) — **GE Discovery 750w, Siemens Tim Trio, Siemens Prisma** (captures mid-study hardware upgrade!) | 3T | **T1w (MPRAGE), DWI, rs-fMRI, task fMRI** | **Yes** (annual longitudinal repeats) | **BIDS** on **OpenNeuro `ds003011`** (public, DataLad/CLI ready) | **Tier 1 (Fast lightweight download)** — small footprint, captures vendor + Prisma upgrade |
| **SIMON** *(Single Individual volunteering for Multiple Observations across Networks)* | Duchesne et al. (2019, *Scientific Data* 6, PMC/Nature) | **1** healthy male volunteer (ages 29–46), **73+ sessions** over 15+ years | **30+ scanners** across networks — **Siemens, GE, Philips** (partially CDIP-harmonized) | **1.5T & 3T** | **T1w** (every session), T2w, PD, T2*, dMRI, rs-fMRI, QSM, ASL | **Yes** (longitudinal across same & different scanners) | NIfTI / DataLad via **CONP Portal** (`portal.conp.ca`) & **INDI / NITRC** (open access) | **Tier 1 (Best for 1.5T vs. 3T span)** — directly tests 1.5T/3T coil & $B_1$/SNR shifts |
| **DWI Traveling Human Phantom Study** | Magnotta et al. / OpenfMRI | Small traveling cohort across multiple centers | Multi-center, multi-vendor 3T | 3T | **DWI** + structural anatomy | Yes | **BIDS** on **OpenNeuro `ds000206`** (public) | **Tier 2** — focused on diffusion scalar & eddy/SNR cross-site reliability |
| **MUSHAC** *(Multi-Shell Diffusion MRI Harmonisation Challenge)* | Tax et al. (2019, *NeuroImage*); Ning et al. (2020, *NeuroImage*) | **14** traveling subjects (10 train / 4 test) | **Siemens Prisma** (standard & Connectom-like high-gradient) vs. **Siemens Connectom** (standard & state-of-the-art protocols) | 3T | Multi-shell **dMRI** ($b = 1200, 3000\text{ s/mm}^2$) | Yes | Challenge / Cardiff CUBRIC request portal | **Tier 2** — gold standard for dMRI gradient-hardware & angular/shell site effects |
| **Chinese Multi-Center Traveling-Subject Cohorts** (Tong et al. / Brain/MINDS Beyond) | Tong et al. (2020, *NeuroImage*); He et al. | 3–10+ traveling subjects across 10+ 3T centers | **Siemens, GE, Philips** (3T) | 3T | T1w, multi-shell dMRI, rs-fMRI | Yes | ScienceDB (`scidb.cn`) / institutional portals | **Tier 2** — useful secondary reference for cross-vendor dMRI/fMRI variance |

---

## 2. Physical Phantom Multi-Site Datasets (Pure Hardware Bounds — Zero Biological Variance)

Physical phantoms eliminate subject motion, physiology, and longitudinal aging, isolating pure **hardware + reconstruction variance** ($B_1$ shading, thermal SNR, gradient nonlinearity / voxel scaling, temporal drift, and Nyquist ghosting).

| Phantom Resource | Key Citation | What It Quantifies Directly | Field / Vendors | Access Path |
| :--- | :--- | :--- | :--- | :--- |
| **ISMRM/NIST MRI System Phantom** | Keenan et al. / NIST multi-site T1 & geometric benchmarks | Multi-site $T_1$/$T_2$/PD contrast fidelity, SNR, and 3D geometric accuracy across platforms | 1.5T & 3T (GE, Philips, Siemens) | **Open (Public Domain)** via [NIST Data Repository (`data.nist.gov`)](https://data.nist.gov) / `data.gov` (search: *"Multi-site, multi-platform comparison of MRI T1 measurement ISMRM/NIST system phantom"*) |
| **ADNI Magphan Physical Phantom** | Gunter et al. (2009, *Med Phys*); Jovicich et al. (2006, *NeuroImage*) | Gradient nonlinearity warping (`GradWarp`), **global linear voxel-scaling error** (typically `±0.5%–2%`), 1.5T vs. 3T SNR ratios, and RF $B_1$ uniformity over years of scanner drift | 1.5T & 3T (GE, Philips, Siemens across 50+ ADNI sites) | Managed open access via [ADNI LONI IDA (`adni.loni.usc.edu`)](https://adni.loni.usc.edu/) (standard DUA approval) |
| **fBIRN 17-cm Spherical Agar QA Phantom** | Friedman & Glover (2006, *JMRI* 23:827–839) | Multi-site EPI **temporal drift (%)**, **percent fluctuation (RMS stability)**, **Nyquist % ghosting**, **SFNR/tSNR**, and **Weisskoff spatial noise correlation radius** across 1.5T/3T/4T | 1.5T, 3T, 4T (GE, Siemens, Philips) | Historical archives via CONP / OpenNeuro QA mirrors / `birncommunity.org`; formulas widely implemented in `qa_calc_fbirn` and MRIQC |

---

## 3. Large Normative Multi-Site IQM Archives (Aggregate Multi-Site Reference Distributions)

When downloading raw multi-site NIfTIs is unnecessary, large open IQM tables directly quantify **real-world cross-site IQM location, scale, and covariance structure**:

1. **MRIQC Web API Normative Archive** — Esteban et al. (2019, *Scientific Data* 6:30, DOI `10.1038/s41597-019-0035-4`). Tens of thousands of crowdsourced `T1w`, `T2w`, and `BOLD` MRIQC IQM records with scanner metadata (`Manufacturer`, `ManufacturersModelName`, `MagneticFieldStrength`) and expert ratings.
2. **ABIDE I/II (17+ sites, $N = 1,102$ T1w)** — Esteban et al. (2017, *PLOS ONE*). Classic benchmark demonstrating strong intra-site QC accuracy vs. leave-one-site-out degradation driven by site shifts in `cjv`, `cnr`, `inu_*`, `fwhm_*`, and `efc`.
3. **ADNI Multi-Site Harmonization Benchmark (CovBat)** — Chen et al. (2022, *Human Brain Mapping*). Quantifies persistent **within-site feature covariance differences** across Siemens/GE/Philips 1.5T/3T scanners that survive mean/variance ComBat adjustment.

---

## 4. Practical Quick-Download Commands (for Independent Inspection)

All three OpenNeuro traveling-subject datasets can be inspected or downloaded directly into a read-only data directory (outside the git repository, e.g., `<local_data_dir>/`):

```bash
# 1. ON-Harmony (20 subjects x 6 scanners across Siemens/GE/Philips + within-scanner repeats, 5 modalities)
datalad install https://github.com/OpenNeuroDatasets/ds004712.git
# Or via OpenNeuro CLI / AWS S3 (no credentials required):
aws s3 ls --no-sign-request s3://openneuro.org/ds004712/

# 2. SPINS Traveling Human Phantoms (4 subjects x GE 750w + Siemens Trio/Prisma, T1w/DWI/BOLD)
aws s3 ls --no-sign-request s3://openneuro.org/ds003011/

# 3. DWI Traveling Human Phantom Study
aws s3 ls --no-sign-request s3://openneuro.org/ds000206/
```

---

## 5. Finalized Stage 2 Dataset Prioritization (User-Confirmed)

1. **Primary multimodal multi-vendor + scan-rescan anchor:** **`ON-Harmony (OpenNeuro ds004712)`** *(acquire via `datalad`)* — directly provides (a) all 3 major 3T vendors on the exact same 20 brains across `T1w`, `T2w`, `dMRI`, `rs-fMRI`, and `SWI`, (b) within-scanner scan-rescan repeats to measure true session-level variance $\sigma^2_{\text{session}}$ vs. site-level variance $\sigma^2_{\text{site}}$, and (c) clean BIDS sidecars with full acquisition metadata.
2. **Primary broad-scanner & precomputed MRIQC cross-check:** **`SRPBS Traveling Subject`** *(local `.tar.gz` archive downloading to `<local_data_dir>/`)* — 9 subjects × 12 3T scanners (Siemens, GE, Philips) with precomputed MRIQC `group_T1w.tsv` / `group_bold.tsv` to directly validate `ghibli` multi-site IQM covariance matrices against official MRIQC.
3. **Primary longitudinal & hardware-upgrade anchor:** **`SPINS Traveling Human Phantoms (OpenNeuro ds003011)`** *(acquire via `datalad`)* — small footprint (`T1w`, `DWI`, `BOLD`) that directly quantifies **within-vendor scanner upgrades (`Siemens Tim Trio → Siemens Prisma`)** alongside GE 750w.
4. **Optional / low-priority legacy 1.5T contrast check:** **`SIMON`** (CONP/INDI) — 1.5T vs. 3T contrast is lower priority for modern 3T research cohorts; only pull a small, isolated 1.5T-vs-3T T1w comparison subset if disk footprint is minimal, otherwise rely on published 1.5T literature ranges for legacy catalog profiles.

> **Local Reference Papers:** Full text PDFs for `ON-Harmony (2025)`, `SRPBS`, `SPINS`, and `SIMON` are stored locally under `<local_data_dir>/articles/` (outside the git repository) for parameter and protocol verification during Phase 2.1.
