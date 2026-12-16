# NHANES Life Expectancy & Mortality Prediction

Machine learning portfolio project (*Intelligent Systems for Smart Health, 2026*) predicting 1-, 3-, 5-, and 10-year patient mortality from real-world **NHANES** (National Health and Nutrition Examination Survey) clinical and survey data.

## Overview

Working with lightly preprocessed NHANES data (`46,281` training samples, `93` features, plus a `1,000`-sample blinded holdout set), this project covers the full tabular ML workflow:

1. **Data Exploration & Quality Inspection** — Identifying missing values, corrupted near-zero measurements, NHANES special missing-value codes, and severe class imbalance across horizons (`1.1%` positive rate for 1-year mortality up to `13.3%` for 10-year mortality).
2. **Data Cleaning & Feature Selection** — Converting survey error codes to `NaN`, handling invalid values, median imputation, and selecting the top 30 predictive features using `SelectKBest(f_classif)` (e.g., `age`, `education`, blood markers such as `LBXGH`, `LBXRDW`, `LBXHGB`, medical history `MCQ*`, and blood pressure features).
3. **Stratified Splitting** — 70% train / 15% validation / 15% test split stratified on `death_5yr`.
4. **Baseline Modeling** — Separate Random Forest classifiers for `death_1yr`, `death_3yr`, `death_5yr`, and `death_10yr` tuned via Grid Search, demonstrating why raw accuracy is misleading under strong class imbalance.
5. **Imbalance Mitigation & Hyperparameter Tuning** — Comparing SMOTE oversampling against target-specific `class_weight` configurations and optimizing Random Forest models with `RandomizedSearchCV` (`balanced_accuracy` scoring).
6. **Model Explainability (SHAP)** — Global feature importance and individual patient-level SHAP explanations for `death_5yr`, highlighting `age` as the dominant predictor alongside secondary clinical risk factors.

## Results

### 1. Baseline Random Forest (Unweighted, Validation Set)

Without class weighting, high overall accuracy hides poor minority-class detection—especially for 1-year mortality (`1.1%` positive rate):

| Target | Positive Rate | Val Accuracy | Val Precision | Val Recall | Val F1 | Val ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `death_1yr` | 1.1% | 0.9888 | 0.0000 | 0.0000 | 0.0000 | 0.8810 |
| `death_3yr` | 3.9% | 0.9618 | 0.5862 | 0.0630 | 0.1137 | 0.8814 |
| `death_5yr` | 6.8% | 0.9358 | 0.6000 | 0.1653 | 0.2591 | 0.8855 |
| `death_10yr` | 13.3% | 0.9071 | 0.7245 | 0.4686 | 0.5691 | 0.9078 |

### 2. Final Weighted Random Forest (Test Set)

Using target-specific `class_weight` (`1:90`, `1:25`, `1:18`, `1:10`) and `RandomizedSearchCV` optimizing `balanced_accuracy` substantially improved mortality recall across all horizons:

| Target | Test ROC-AUC | Test F1 | Class-1 Recall (Mortality) | Confusion Matrix (`TN / FP / FN / TP`) |
| :--- | :---: | :---: | :---: | :---: |
| `death_1yr` | **0.9248** | 0.1823 | 48.00% (`36 / 75`) | `6584 / 284 / 39 / 36` |
| `death_3yr` | **0.9124** | 0.3431 | 71.37% (`182 / 255`) | `6064 / 624 / 73 / 182` |
| `death_5yr` | **0.9010** | 0.4299 | 80.93% (`382 / 472`) | `5548 / 923 / 90 / 382` |
| `death_10yr` | **0.9051** | 0.5339 | 87.44% (`780 / 892`) | `4801 / 1250 / 112 / 780` |

### 3. SHAP Explainability & Key Takeaways

- **Strongest predictor**: Global SHAP analysis on `death_5yr` shows `age` is by far the most influential feature, followed by clinical blood markers and medical history indicators.
- **Individual explanations**: On the validation set, the highest-risk patient had a predicted 5-year mortality probability of `0.965` (older age with multiple compounding risk factors), whereas the lowest-risk patient had `0.038`.
- **Horizon difficulty**: 1-year mortality is the hardest target due to extreme class imbalance (`1.1%` positive cases), while 10-year mortality (`13.3%`) achieves the highest F1 and recall. Class weighting outperformed SMOTE, which distorted predictions by generating too many synthetic minority samples.

## Files

- `life_expectancy_prediction.py` — Standalone Python script containing the full cleaning, feature selection, training, evaluation, SHAP explainability, and holdout prediction pipeline.

## Usage

```bash
python life_expectancy_prediction.py
```

## Requirements

- Python 3.10+
- `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `shap`

> **Note:** The NHANES CSV dataset files are not included in this repository. To run the script, place the dataset files in the expected `DATA_DIR` path configured at the top of `life_expectancy_prediction.py`.
