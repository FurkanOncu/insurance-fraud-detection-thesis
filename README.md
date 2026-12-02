# Detecting Insurance Fraud with Machine Learning

**MSc Thesis Codebase — Data Science & Society, Tilburg University**  
**Author:** Furkan Öncü

This repository contains the reproducible Python notebooks and analysis scripts for the MSc thesis *"Detecting Insurance Fraud with Machine Learning: To what extent can models detect fraud while remaining transparent about prediction drivers?"*

## Overview

The pipeline compares four classifier families (**Logistic Regression**, **XGBoost**, **CatBoost**, and the tabular deep-learning ensemble **TabM**) across five training conditions (**original imbalanced distribution**, **class weighting**, **random undersampling [RUS]**, **SMOTENC**, and **Geometric SMOTENC [G-SMOTENC]**) under a strict leakage-safe protocol:

- **Stratified split:** 70% training (`10,794` claims) / 10% validation (`1,542`) / 20% held-out test (`3,084`), `random_state = 42`.
- **Multiple imputation ($M = 20$):** Zero-coded ages (`Age == 0`) are multiply imputed using `IterativeImputer(BayesianRidge(), sample_posterior=True)` fitted strictly inside active training partitions and applied unchanged to held-out splits.
- **Tuning and validation:** Two-stage screening and refinement across five stratified cross-validation folds (AP), validation early stopping (unweighted log loss), and frozen MCC decision thresholds.
- **Final evaluation:** 20 configurations refitted across 20 combined development imputations (`12,336` claims; `400` component classifiers), evaluated once on the untouched test set with `2,000` paired bootstrap replicates, calibration checks, ROC operating-point analysis, and demographic/age-availability subgroup error breakdowns.
- **Explainability (SQ3):** Exact probability-scale native Independent TreeSHAP comparing `CatBoost Original` and `CatBoost + class weighting (weight = 2)` across all `3,084` test claims and 20 imputations.
- **Sensitivity ablation:** `no_imputation_experiment/` repeats the full 20-configuration pipeline while retaining `Age == 0` verbatim ($M = 1$).

## Repository Structure

```text
.
├── 01_eda.ipynb                          # Data audit, cleaning, FNOL exclusions, 70/10/20 split, EDA
├── 02a_age_mi_pilot.ipynb                # Pilot comparison of Age=0 handling (recorded band, median, MI-5/10/20)
├── 02_preprocessing.ipynb                # 5-fold CV joint tuning (two-stage screening & MI-20 refinement)
├── 03_validation.ipynb                   # Validation early stopping & frozen MCC threshold selection
├── 04_final_evaluation.ipynb             # 80% dev refit (400 models), held-out test evaluation, bootstrap & ROC
├── 05_shap.ipynb                         # Probability-scale Independent TreeSHAP & MI sign-cancellation analysis
├── scripts/
│   └── generate_supplementary_roc.py     # Standalone read-only ROC curves & FPR operating-point table script
├── no_imputation_experiment/
│   ├── 01_eda.ipynb                      # No-imputation ablation: cleaning & split (Age=0 retained)
│   ├── 02_preprocessing.ipynb            # No-imputation ablation: 5-fold CV tuning
│   ├── 03_validation.ipynb               # No-imputation ablation: early stopping & MCC thresholds
│   ├── 04_final_evaluation.ipynb         # No-imputation ablation: test evaluation & MI-20 comparison
│   └── README.md                         # Ablation setup details
├── requirements.txt                      # Verified Python package versions (Appendix B)
└── .gitignore
```

## Dataset

This study uses the historical automobile insurance `carclaims.csv` dataset (`15,420` claims; `5.99%` fraud-labelled), originally distributed with Angoss KnowledgeSEEKER software. Because public mirrors do not document the original redistribution licence, the raw CSV file is not stored in this repository.

To reproduce the experiments:
1. Download `carclaims.csv` from [Kaggle (Vehicle Insurance Fraud Detection)](https://www.kaggle.com/datasets/khusheekapoor/vehicle-insurance-fraud-detection).
2. Place `carclaims.csv` at `data/raw/carclaims.csv` (or in the repository root), and also inside `no_imputation_experiment/data/raw/carclaims.csv` if running the no-imputation ablation.

## Environment & Execution Order

All reported experiments were run with **Python 3.13.5** (CUDA-enabled GPU for XGBoost, CatBoost, and TabM). Install the verified libraries via:

```bash
pip install -r requirements.txt
```

*(Install PyTorch with CUDA support matching your system from [pytorch.org](https://pytorch.org/get-started/locally/) if using a GPU.)*

### Main MI-20 Pipeline
Run the notebooks in order from the repository root:
1. `01_eda.ipynb`
2. `02a_age_mi_pilot.ipynb`
3. `02_preprocessing.ipynb`
4. `03_validation.ipynb`
5. `04_final_evaluation.ipynb`
6. `05_shap.ipynb`

After `04_final_evaluation.ipynb` has written the test prediction artefacts, you can also run the standalone read-only ROC analysis script:

```bash
python scripts/generate_supplementary_roc.py
```

### No-Imputation Sensitivity Ablation
See [`no_imputation_experiment/README.md`](no_imputation_experiment/README.md) and run `01_eda.ipynb` through `04_final_evaluation.ipynb` inside `no_imputation_experiment/`.
