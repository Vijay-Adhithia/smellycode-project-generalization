# Project-Level Generalization of a Lightweight Multi-Label Code-Smell Detector: An Empirical Study on SmellyCode++

**Authors:** C. Vijay Adhithia, Butra Madhu, D. C. Mukesh Anand Reddy, Kayam Sudharshan Reddy, and E. Vimal Raj
**Affiliation:** Department of Computer Science and Engineering, Mohan Babu University, Tirupati, Andhra Pradesh, India

---

## Overview
This repository contains the replication artifacts, verified result CSVs, split manifests, project-family mappings, and publication figures accompanying our empirical study of project-level generalization on **SmellyCode++**.

### Key Verified Findings
- **Level-Aware Reconstruction:** Separating class-level (Dataset A: 71,308 evaluated rows, 87 projects) and method-level (Dataset B: 37,370 evaluated rows, 86 projects) samples prevents structural false zeros present in merged tables (Dataset C: 109,022 rows, 97 projects).
- **Broadened 5-Fold Project GroupKFold Benchmark:** Comparing Random Forest and LightGBM across 15 structural metrics, MiniLM-Hybrid (399-D), and CodeBERT-Hybrid (783-D), LightGBM + CodeBERT-Hybrid achieves the highest Dataset A Validation-Tuned Macro-F1 (0.5608) and Macro-AP (0.5995), while Dataset B Tuned Macro-F1 remains tightly clustered (0.3293-0.3493).
- **Pooled vs. Per-Project Ranking Divergence (Dataset A, RF MiniLM-Hybrid vs. Metrics-Only):** A pooled fold-level AP gain (+0.0417) contrasts with a near-zero per-project paired mean (-0.0040, Wilcoxon p = 0.7063, n = 87), unrelated to project size (Spearman rho = -0.023, p = 0.8299).
- **Representation Fingerprinting (5-Seed, 95 Projects):** Project-ID linear probe accuracy is 59.81% +/- 0.43% for MiniLM, 25.40% +/- 0.40% for CodeBERT, and 6.13% +/- 0.14% for static metrics (majority baseline 4.57%, uniform chance 1.05%).
- **Corpus Connectivity Ablation (97 Projects):** Exact normalized shared code plus prefix grouping places 81 of 97 projects (99.16% of rows) into one connected component, making strict family-disjoint splitting degenerate at corpus scale.

## Repository Structure
```text
smellycode-project-generalization/
├── README.md                 # Study overview and reproduction steps
├── requirements.txt          # Pinned Python package versions
├── .gitignore                # Excludes large raw archives & cached embeddings
├── notebooks/                # End-to-end Google Colab experiment notebook
├── figures/                  # Publication-grade IEEE PDF figures (Figs. 1-4)
└── results/                  # Complete CSV outputs, split manifests & diagnostics
```

## Reproducing the Experiments
1. Install dependencies: ```pip install -r requirements.txt```
2. Download the upstream SmellyCode++ archive from: https://github.com/nawafalomari/code_smell_detection_dataset
3. Open notebooks/02_full_experiments.ipynb in Google Colab (T4 GPU recommended for MiniLM and CodeBERT embedding extraction).
