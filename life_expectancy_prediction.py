from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    auc,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, train_test_split

DATA_DIR = Path("Zech_Theo")  # Adjust this path to your own dataset folder.

TARGET_COLS = ["death_1yr", "death_3yr", "death_5yr", "death_10yr"]

NA_CODES = {
    "education": {7: np.nan, 9: np.nan},
    "marital_status": {77: np.nan, 99: np.nan},
    "DIQ010": {7: np.nan, 9: np.nan},
    "DIQ050": {7: np.nan, 9: np.nan},
    "SMQ020": {7: np.nan, 9: np.nan},
    "HUQ010": {7: np.nan, 9: np.nan},
    "HUQ020": {7: np.nan, 9: np.nan},
    "HUQ030": {9: np.nan},
    "HUQ090": {7: np.nan, 9: np.nan},
    "DMDCITZN": {7: np.nan, 9: np.nan},
    "PFQ090": {7: np.nan, 9: np.nan},
    "HOQ065": {7: np.nan, 9: np.nan},
    "HOD050": {777: np.nan, 999: np.nan},
    "MCQ010": {7: np.nan, 9: np.nan},
    "MCQ053": {7: np.nan, 9: np.nan},
    "MCQ092": {7: np.nan, 9: np.nan},
    "MCQ160A": {9: np.nan},
    "MCQ160B": {9: np.nan},
    "MCQ160C": {9: np.nan},
    "MCQ160D": {9: np.nan},
    "MCQ160E": {9: np.nan},
    "MCQ160F": {9: np.nan},
    "MCQ160G": {9: np.nan},
    "MCQ160K": {9: np.nan},
    "MCQ160L": {9: np.nan},
    "MCQ220": {9: np.nan},
    "BPQ020": {9: np.nan},
    "WHC050": {7777: np.nan, 9999: np.nan, 77777: np.nan, 99999: np.nan},
}

CLASS_WEIGHTS = {
    "death_1yr": {0: 1, 1: 90},
    "death_3yr": {0: 1, 1: 25},
    "death_5yr": {0: 1, 1: 18},
    "death_10yr": {0: 1, 1: 10},
}


def load_datasets(data_dir: Path = DATA_DIR):
    df = pd.read_csv(data_dir / "train.csv")
    df_holdout = pd.read_csv(data_dir / "test_blinded.csv")
    col_info = pd.read_csv(data_dir / "column_info.csv", index_col=0)

    print("Training data shape:", df.shape)
    print("Holdout test data shape:", df_holdout.shape)
    print("Column info shape:", col_info.shape)
    return df, df_holdout, col_info


def clean_nhanes_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    feature_cols = df.columns.difference(TARGET_COLS)
    artifact_mask = (df[feature_cols] != 0) & (df[feature_cols].abs() < 1e-10)
    df[feature_cols] = df[feature_cols].mask(artifact_mask)
    df = df.replace(NA_CODES)
    return df


def inspect_data(df: pd.DataFrame, plot_heatmap: bool = False):
    print("\nMissing values per column (top 10):")
    print(df.isna().sum().sort_values(ascending=False).head(10))
    for target in TARGET_COLS:
        print(f"\nLabel distribution ({target}):")
        print(df[target].value_counts())

    if plot_heatmap:
        plt.figure(figsize=(50, 20))
        sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="Blues")
        plt.title("Correlation Heatmap")
        plt.show()


def prepare_data(df: pd.DataFrame, k_features: int = 30):
    X = df.drop(columns=TARGET_COLS)
    y = df[TARGET_COLS]

    X_imputed = X.fillna(X.median())
    selector = SelectKBest(score_func=f_classif, k=k_features)
    selector.fit(X_imputed, y["death_5yr"])

    selected_features = X_imputed.columns[selector.get_support()].tolist()
    print("Selected features:", selected_features)

    X_selected = X_imputed[selected_features]
    X_selected = X_selected.fillna(X_selected.median())

    X_train, X_temp, y_train, y_temp = train_test_split(
        X_selected,
        y,
        test_size=0.30,
        stratify=y["death_5yr"],
        random_state=42,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp["death_5yr"],
        random_state=42,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test, selected_features


def plot_evaluation(y_true, y_pred, y_proba, target: str):
    cm = confusion_matrix(y_true, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Überlebt", "Gestorben"])
    disp.plot(cmap="Blues")
    plt.title(f"Konfusionsmatrix – {target}")
    plt.show()

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = auc(fpr, tpr)
    plt.figure()
    plt.plot(fpr, tpr, label=f"ROC curve (AUC = {roc_auc:.2f})")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve – {target}")
    plt.legend()
    plt.grid()
    plt.show()


def train_baseline_models(X_train, y_train, X_val, y_val, show_plots: bool = True):
    param_grid = {
        "n_estimators": [100, 300],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 5],
    }

    first_models = {}
    for target in TARGET_COLS:
        print(f"\n================ Baseline: {target} ================\n")
        y_train_target = y_train[target]
        y_val_target = y_val[target]

        rf = RandomForestClassifier(random_state=42)
        grid = GridSearchCV(
            estimator=rf,
            param_grid=param_grid,
            scoring="f1",
            cv=3,
            n_jobs=-1,
        )
        grid.fit(X_train, y_train_target)
        best_model = grid.best_estimator_
        first_models[target] = best_model

        val_pred = best_model.predict(X_val)
        val_proba = best_model.predict_proba(X_val)[:, 1]

        print("Best params:", grid.best_params_)
        print("VAL Accuracy :", accuracy_score(y_val_target, val_pred))
        print("VAL F1       :", f1_score(y_val_target, val_pred))
        print("VAL Precision:", precision_score(y_val_target, val_pred, zero_division=0))
        print("VAL Recall   :", recall_score(y_val_target, val_pred, zero_division=0))
        print("VAL ROC-AUC  :", roc_auc_score(y_val_target, val_proba))
        print("Konfusionsmatrix:\n", confusion_matrix(y_val_target, val_pred))

        if show_plots:
            plot_evaluation(y_val_target, val_pred, val_proba, target)

    return first_models


def train_weighted_models(X_train, y_train, X_val, y_val, show_plots: bool = True):
    param_distributions = {
        "n_estimators": [100, 300, 500],
        "max_depth": [10, 20, None],
        "min_samples_leaf": [1, 5],
        "min_samples_split": [2, 10],
        "max_features": ["sqrt", "log2", 0.3],
    }

    models = {}
    for target in TARGET_COLS:
        print(f"\n{'=' * 52}\nWeighted Model: {target}\n{'=' * 52}")
        y_train_target = y_train[target]
        y_val_target = y_val[target]

        rf = RandomForestClassifier(
            class_weight=CLASS_WEIGHTS[target],
            random_state=42,
            n_jobs=-1,
        )
        search = RandomizedSearchCV(
            estimator=rf,
            param_distributions=param_distributions,
            n_iter=20,
            scoring="balanced_accuracy",
            cv=3,
            random_state=42,
            n_jobs=-1,
            verbose=1,
        )
        search.fit(X_train, y_train_target)

        best_model = search.best_estimator_
        models[target] = best_model

        val_proba = best_model.predict_proba(X_val)[:, 1]
        val_pred = best_model.predict(X_val)

        print(f"Best params : {search.best_params_}")
        print(f"VAL ROC-AUC : {roc_auc_score(y_val_target, val_proba):.4f}")
        print(f"VAL F1      : {f1_score(y_val_target, val_pred):.4f}")
        print(f"VAL Accuracy: {accuracy_score(y_val_target, val_pred):.4f}")
        print(classification_report(y_val_target, val_pred, digits=3))
        print("Konfusionsmatrix:\n", confusion_matrix(y_val_target, val_pred))

        if show_plots:
            plot_evaluation(y_val_target, val_pred, val_proba, target)

    return models


def evaluate_on_test(models: dict, X_test: pd.DataFrame, y_test: pd.DataFrame, show_plots: bool = True):
    for target, best_model in models.items():
        y_test_target = y_test[target]
        test_proba = best_model.predict_proba(X_test)[:, 1]
        test_pred = best_model.predict(X_test)

        print(f"\n================ TEST: {target} ================\n")
        print(f"TEST ROC-AUC: {roc_auc_score(y_test_target, test_proba):.4f}")
        print(f"TEST F1     : {f1_score(y_test_target, test_pred):.4f}")

        test_mask_1 = y_test_target == 1
        if test_mask_1.sum() > 0:
            test_accuracy_1 = accuracy_score(y_test_target[test_mask_1], test_pred[test_mask_1])
            print(
                f"TEST Accuracy (nur Klasse 1): {test_accuracy_1:.4f} "
                f"(basierend auf {test_mask_1.sum()} Todesfällen)"
            )

        cm = confusion_matrix(y_test_target, test_pred)
        print("Konfusionsmatrix:\n", cm)

        if show_plots:
            disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Überlebt", "Gestorben"])
            disp.plot(cmap="Blues")
            plt.title(f"Konfusionsmatrix – {target}")
            plt.show()


def explain_with_shap(model, X_val: pd.DataFrame, target: str = "death_5yr", show_plots: bool = True):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)

    if isinstance(shap_values, list):
        sv = shap_values[1]
        base_value = explainer.expected_value[1]
    else:
        sv = shap_values[:, :, 1]
        base_value = explainer.expected_value[1]

    shap.summary_plot(sv, X_val, plot_type="bar", max_display=30, show=False)
    plt.title(f"SHAP Feature Importance – {target}")
    plt.tight_layout()
    plt.savefig("shap_importance_bar.png", dpi=150, bbox_inches="tight")
    if show_plots:
        plt.show()
    plt.close()

    proba = model.predict_proba(X_val)[:, 1]
    idx_dies = int(np.argmax(proba))
    idx_survives = int(np.argmin(proba))

    print(
        f"Person 'stirbt'   – Zeilenindex {idx_dies}, "
        f"vorhergesagte Wahrscheinlichkeit: {proba[idx_dies]:.3f}"
    )
    print(
        f"Person 'überlebt' – Zeilenindex {idx_survives}, "
        f"vorhergesagte Wahrscheinlichkeit: {proba[idx_survives]:.3f}"
    )

    for label, idx in [("stirbt", idx_dies), ("ueberlebt", idx_survives)]:
        shap.waterfall_plot(
            shap.Explanation(
                values=sv[idx],
                base_values=base_value,
                data=X_val.iloc[idx],
                feature_names=X_val.columns.tolist(),
            ),
            show=False,
        )
        plt.title(f"SHAP – Person {label} (p={proba[idx]:.3f}) – {target}")
        plt.tight_layout()
        plt.savefig(f"shap_waterfall_{label}.png", dpi=150, bbox_inches="tight")
        if show_plots:
            plt.show()
        plt.close()


def predict_holdout(
    models: dict,
    df_holdout: pd.DataFrame,
    selected_features: list[str],
    output_path: Path = DATA_DIR / "predictions_on_test_blinded.csv",
) -> pd.DataFrame:
    seqn_original = df_holdout["SEQN"].copy()
    cleaned_holdout = clean_nhanes_data(df_holdout)

    X_holdout = cleaned_holdout[selected_features]
    X_holdout = X_holdout.fillna(X_holdout.median())

    predictions_df = pd.DataFrame({"SEQN": seqn_original})
    for target in TARGET_COLS:
        predictions_df[target] = models[target].predict(X_holdout)

    prediction_columns = ["SEQN"] + TARGET_COLS
    assert predictions_df.shape[0] == 1000, (
        f"Expected 1000 predictions, but got {predictions_df.shape[0]}."
    )
    assert set(predictions_df.columns) == set(prediction_columns), (
        f"Prediction columns are incorrect. Expected: {prediction_columns}, "
        f"Got: {list(predictions_df.columns)}"
    )
    assert set(predictions_df["SEQN"]) == set(df_holdout["SEQN"]), (
        "The SEQN values in the prediction file do not match the holdout test set."
    )
    assert predictions_df["SEQN"].is_unique, "SEQN values in the prediction file are not unique."
    assert predictions_df[TARGET_COLS].notna().all().all(), (
        "There are missing values in the predictions."
    )
    for col in TARGET_COLS:
        assert set(predictions_df[col].unique()).issubset({0, 1}), (
            f"Column {col} contains values other than 0 and 1."
        )

    predictions_df.to_csv(output_path, index=False)
    print(f"Saved predictions to: {output_path}")
    return predictions_df


def main():
    df, df_holdout, _ = load_datasets(DATA_DIR)
    df = clean_nhanes_data(df)
    inspect_data(df, plot_heatmap=False)

    X_train, X_val, X_test, y_train, y_val, y_test, selected_features = prepare_data(df)

    train_baseline_models(X_train, y_train, X_val, y_val)
    weighted_models = train_weighted_models(X_train, y_train, X_val, y_val)

    evaluate_on_test(weighted_models, X_test, y_test)
    explain_with_shap(weighted_models["death_5yr"], X_val, target="death_5yr")
    predict_holdout(weighted_models, df_holdout, selected_features)


if __name__ == "__main__":
    main()
