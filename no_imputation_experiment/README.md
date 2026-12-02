# No-Imputation Ablation Experiment (`Age == 0` Retained Verbatim)

This isolated folder mirrors the MSc thesis pipeline in the parent `new_data/` directory **without** `02a_age_mi_pilot.ipynb` and **without** multiple imputation (`M = 1` instead of `M = 20`).

## Purpose

Quantify the exact impact of imputing zero-coded ages (`Age == 0`: 221 training, 33 validation, 66 test; 320 total; 0 `NaN`s) on:
- 5-fold CV hyperparameter selection (`02_preprocessing.ipynb`)
- Validation early stopping and MCC threshold selection (`03_validation.ipynb`)
- Untouched test performance, paired bootstrap intervals, and `Age == 0` vs. `Age > 0` subgroup error rates (`04_final_evaluation.ipynb`)

## What Is Fixed vs. Changed Relative to the MI-20 Experiment

| Component | MI-20 Experiment (`../`) | No-Imputation Experiment (`./`) |
|---|---|---|
| Raw data | `data/raw/carclaims.csv` | Identical copy (SHA-256 verified) |
| Train / Val / Test split | 70 / 10 / 20 stratified (`random_state=42`) | Identical row-for-row |
| 5-fold CV splits | `StratifiedKFold(5, shuffle=True, random_state=42)` | Identical row-for-row |
| Predictors (26) | `AgeOfPolicyHolder` dropped; raw numeric `Age` joined | Identical (no `Age_was_zero` flag added) |
| `Age == 0` handling | 20× `IterativeImputer(BayesianRidge)` | **Kept literally as `0` (zero imputation)** |
| `02a_age_mi_pilot.ipynb` | Included | **Omitted** |
| Models & imbalance conditions | `lr`, `xgb`, `cat`, `tabm` × `original`, `weight`, `rus`, `smotenc`, `gsmotenc` (20 arms) | Identical |
| Search spaces, budgets & seed | 30 / 60 (TabM 15 / 30), `random_state=42`, weight-1 controls | Identical |
| Validation rules | Log-loss patience (`30` tree / `10` TabM), MCC threshold (`atol=1e-12`) | Identical |
| Paired bootstrap | 2,000 replicates, `RandomState(42)` | Identical |
| `05_shap.ipynb` | CatBoost Tree SHAP | Deferred until after reviewing `04_final_evaluation.ipynb` results |

## Execution Order

Run the four notebooks top-to-bottom using your Anaconda Python `3.13.5` (CUDA GPU) kernel with working directory set to `no_imputation_experiment/`:

1. `01_eda.ipynb` → exports `processed/carclaims-no-imputation-v1/` and `figures/`
2. `02_preprocessing.ipynb` → runs 5-fold CV search across all 20 arms and writes `thesis_checkpoints/thesis-notebooks-no-imputation-v1/development_manifest.json`
3. `03_validation.ipynb` → selects stopping lengths and MCC thresholds and writes `thesis_checkpoints/thesis-notebooks-no-imputation-v1/validation/validation_manifest.json`
4. `04_final_evaluation.ipynb` → refits all 20 models on combined train + validation (`12,336` claims), evaluates on the untouched test set (`3,084` claims), exports all tables/figures/SQ3 handoffs under `thesis_checkpoints/final-evaluation-no-imputation-v1/`, and prints a read-only side-by-side comparison (`ablation_no_imputation_vs_mi20.csv`) against the parent MI-20 results.

All intermediate checkpoints are saved atomically with SHA-256 verification so interrupted runs resume automatically.
