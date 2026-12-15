# NHANES Life Expectancy & Mortality Prediction

Machine learning portfolio project (*Intelligent Systems for Smart Health, 2026*) predicting 1-, 3-, 5-, and 10-year patient mortality from real-world **NHANES** (National Health and Nutrition Examination Survey) clinical and survey data.

## Overview

Working with lightly preprocessed NHANES data (`46,281` training samples, `93` features, plus a `1,000`-sample blinded holdout set), this notebook covers the full tabular ML workflow:

1. **Data Exploration & Quality Inspection** — Identifying missing values, corrupted near-zero measurements, NHANES special missing-value codes, and severe class imbalance across horizons (`1.1%` positive rate for 1-year mortality up to `13.3%` for 10-year mortality).
2. **Data Cleaning & Feature Selection** — Converting survey error codes to `NaN`, handling invalid values, median imputation, and selecting the top 30 predictive features using `SelectKBest(f_classif)` (e.g., `age`, `education`, blood markers such as `LBXGH`, `LBXRDW`, `LBXHGB`, medical history `MCQ*`, and blood pressure features).
3. **Stratified Splitting** — 70% train / 15% validation / 15% test split stratified on `death_5yr`.
4. **Baseline Modeling** — Separate Random Forest classifiers for `death_1yr`, `death_3yr`, `death_5yr`, and `death_10yr` tuned via Grid Search, demonstrating why raw accuracy is misleading under strong class imbalance.
5. **Imbalance Mitigation & Hyperparameter Tuning** — Comparing SMOTE oversampling against target-specific `class_weight` configurations and optimizing Random Forest models with `RandomizedSearchCV` (`balanced_accuracy` scoring).
6. **Model Explainability (SHAP)** — Global feature importance and individual patient-level SHAP explanations for `death_5yr`, highlighting `age` as the dominant predictor alongside secondary clinical risk factors.

## Test Set Results (Weighted Random Forest)

| Target | Test ROC-AUC | Test F1 | Class-1 Recall (Mortality) |
| :--- | :---: | :---: | :---: |
| `death_1yr` | 0.9248 | 0.1823 | 0.4800 |
| `death_3yr` | 0.9124 | 0.3431 | 0.7137 |
| `death_5yr` | 0.9010 | 0.4299 | 0.8093 |
| `death_10yr` | 0.9051 | 0.5339 | 0.8744 |

## Files

- `life_expectancy_prediction.py` — Standalone Python script containing the full cleaning, feature selection, training, evaluation, SHAP explainability, and holdout prediction pipeline.
- `ai_smart_health_portfolio_01_life_expectancy_template.ipynb` — Original Jupyter notebook with outputs, plots, and written analysis.

## Usage

```bash
python life_expectancy_prediction.py
```

## Requirements

- Python 3.10+
- `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `shap`, `tqdm`

> **Note:** The NHANES CSV dataset files are not included in this repository. To re-run the notebook, place the dataset files in the expected paths configured in the data-loading cell.
