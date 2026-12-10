
"""
IoT-Fungal: 5-Fold Scenario-Wise Cross-Validation

Purpose:
- Evaluate environmental risk models on unseen scenarios.
- Prevent readings from the same scenario appearing in
  both training and validation folds.
- Compare Random Forest and XGBoost.

IMPORTANT:
This evaluates synthetic data only. It does not establish
real-world fungal detection accuracy.
"""

from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "synthetic" /
    "synthetic_grain_mildew.csv"
)

REPORT_DIR = (
    ROOT / "reports" / "scenario_cross_validation"
)

REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
N_SPLITS = 5

TARGET = "risk_class"
GROUP = "scenario_id"

CLASSES = [
    "LOW_RISK",
    "MODERATE_RISK",
    "HIGH_RISK"
]

FEATURES = [
    "temperature",
    "humidity",
    "mq135_response",
    "temperature_delta",
    "humidity_delta",
    "mq135_response_delta",
    "temperature_rolling_mean",
    "humidity_rolling_mean",
    "mq135_response_rolling_mean"
]

LABEL_MAPPING = {
    name: index
    for index, name in enumerate(CLASSES)
}

REVERSE_MAPPING = {
    index: name
    for name, index in LABEL_MAPPING.items()
}


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset():

    print("\nLoading synthetic dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required_columns = (
        FEATURES + [TARGET, GROUP, "data_source"]
    )

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    if not (
        df["data_source"] == "SYNTHETIC_SIMULATION"
    ).all():
        raise ValueError(
            "This script accepts synthetic data only."
        )

    if df[required_columns].isnull().any().any():
        raise ValueError(
            "Missing values detected."
        )

    # Each scenario must have exactly one risk label.
    labels_per_scenario = (
        df.groupby(GROUP)[TARGET].nunique()
    )

    if (labels_per_scenario != 1).any():
        raise ValueError(
            "A scenario contains multiple risk labels."
        )

    print(f"Records: {len(df)}")
    print(f"Scenarios: {df[GROUP].nunique()}")

    print("\nClass distribution:")
    print(df[TARGET].value_counts())

    return df


# --------------------------------------------------
# MODEL DEFINITIONS
# --------------------------------------------------

def create_models():

    models = {}

    models["RandomForest"] = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    try:
        from xgboost import XGBClassifier

        models["XGBoost"] = XGBClassifier(
            n_estimators=300,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            num_class=3,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=-1
        )

        print("\nXGBoost is available.")

    except ImportError:
        print(
            "\nXGBoost is not installed. "
            "Only Random Forest will be evaluated."
        )

    return models


# --------------------------------------------------
# CROSS-VALIDATION
# --------------------------------------------------

def evaluate_model(
    model_name,
    model,
    X,
    y,
    groups
):

    print("\n" + "=" * 65)
    print(f"{model_name.upper()} - 5 FOLD CROSS VALIDATION")
    print("=" * 65)

    group_kfold = GroupKFold(
        n_splits=N_SPLITS
    )

    fold_results = []
    all_actual = []
    all_predicted = []
    all_scenario_ids = []
    importance_values = []

    for fold_number, (train_idx, test_idx) in enumerate(
        group_kfold.split(X, y, groups),
        start=1
    ):

        print(f"\nProcessing Fold {fold_number}...")

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]
        y_test = y.iloc[test_idx]

        train_groups = set(
            groups.iloc[train_idx].unique()
        )

        test_groups = set(
            groups.iloc[test_idx].unique()
        )

        # Ensure no scenario leakage.
        assert train_groups.isdisjoint(test_groups)

        print(
            f"Training records: {len(train_idx)}"
        )
        print(
            f"Validation records: {len(test_idx)}"
        )
        print(
            f"Training scenarios: {len(train_groups)}"
        )
        print(
            f"Validation scenarios: {len(test_groups)}"
        )

        # Encode labels only for XGBoost.
        if model_name == "XGBoost":
            y_train_fit = y_train.map(
                LABEL_MAPPING
            )
        else:
            y_train_fit = y_train

        model.fit(
            X_train,
            y_train_fit
        )

        predictions = model.predict(X_test)

        if model_name == "XGBoost":
            predictions = np.array([
                REVERSE_MAPPING[int(value)]
                for value in predictions
            ])

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        balanced_accuracy = balanced_accuracy_score(
            y_test,
            predictions
        )

        print(f"Accuracy: {accuracy:.4f}")
        print(
            f"Balanced accuracy: {balanced_accuracy:.4f}"
        )

        fold_results.append({
            "model": model_name,
            "fold": fold_number,
            "accuracy": accuracy,
            "balanced_accuracy": balanced_accuracy,
            "training_scenarios": len(train_groups),
            "validation_scenarios": len(test_groups)
        })

        all_actual.extend(y_test.tolist())
        all_predicted.extend(predictions.tolist())

        all_scenario_ids.extend(
            groups.iloc[test_idx].tolist()
        )

        if hasattr(model, "feature_importances_"):
            importance_values.append(
                model.feature_importances_
            )

    # --------------------------------------------------
    # COMBINED OUT-OF-FOLD EVALUATION
    # --------------------------------------------------

    print("\n" + "-" * 65)
    print(f"{model_name} - COMBINED RESULTS")
    print("-" * 65)

    overall_accuracy = accuracy_score(
        all_actual,
        all_predicted
    )

    overall_balanced_accuracy = balanced_accuracy_score(
        all_actual,
        all_predicted
    )

    print(
        f"Overall accuracy: {overall_accuracy:.4f}"
    )

    print(
        f"Overall balanced accuracy: "
        f"{overall_balanced_accuracy:.4f}"
    )

    report = classification_report(
        all_actual,
        all_predicted,
        labels=CLASSES,
        target_names=CLASSES,
        zero_division=0
    )

    print("\nClassification report:")
    print(report)

    report_path = (
        REPORT_DIR /
        f"{model_name.lower()}_cv_report.txt"
    )

    report_path.write_text(
        report,
        encoding="utf-8"
    )

    # --------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------

    matrix = confusion_matrix(
        all_actual,
        all_predicted,
        labels=CLASSES
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASSES,
        columns=CLASSES
    )

    matrix_df.to_csv(
        REPORT_DIR /
        f"{model_name.lower()}_cv_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(8, 6))

    image = ax.imshow(
        matrix,
        cmap="Blues"
    )

    ax.set_title(
        f"{model_name} - 5 Fold Confusion Matrix"
    )

    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))

    ax.set_xticklabels(
        CLASSES,
        rotation=20,
        ha="right"
    )

    ax.set_yticklabels(CLASSES)

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        REPORT_DIR /
        f"{model_name.lower()}_cv_confusion_matrix.png",
        dpi=200
    )

    plt.close(fig)

    # --------------------------------------------------
    # FEATURE IMPORTANCE
    # --------------------------------------------------

    if importance_values:

        mean_importance = np.mean(
            importance_values,
            axis=0
        )

        importance_df = pd.DataFrame({
            "feature": FEATURES,
            "mean_importance": mean_importance
        }).sort_values(
            "mean_importance",
            ascending=False
        )

        importance_df.to_csv(
            REPORT_DIR /
            f"{model_name.lower()}_cv_feature_importance.csv",
            index=False
        )

        print("\nAverage feature importance:")
        print(
            importance_df.to_string(index=False)
        )

        fig, ax = plt.subplots(figsize=(9, 6))

        ax.barh(
            importance_df["feature"],
            importance_df["mean_importance"]
        )

        ax.invert_yaxis()

        ax.set_title(
            f"{model_name} - Average Feature Importance"
        )

        ax.set_xlabel("Mean importance across folds")

        fig.tight_layout()

        fig.savefig(
            REPORT_DIR /
            f"{model_name.lower()}_cv_feature_importance.png",
            dpi=200
        )

        plt.close(fig)

    # --------------------------------------------------
    # SAVE OUT-OF-FOLD PREDICTIONS
    # --------------------------------------------------

    predictions_df = pd.DataFrame({
        "scenario_id": all_scenario_ids,
        "actual_risk": all_actual,
        "predicted_risk": all_predicted,
        "correct": (
            np.array(all_actual) ==
            np.array(all_predicted)
        )
    })

    predictions_df.to_csv(
        REPORT_DIR /
        f"{model_name.lower()}_cv_predictions.csv",
        index=False
    )

    return fold_results, {
        "model": model_name,
        "overall_accuracy": overall_accuracy,
        "overall_balanced_accuracy":
            overall_balanced_accuracy,
        "mean_fold_accuracy": np.mean([
            row["accuracy"]
            for row in fold_results
        ]),
        "std_fold_accuracy": np.std([
            row["accuracy"]
            for row in fold_results
        ]),
        "mean_fold_balanced_accuracy": np.mean([
            row["balanced_accuracy"]
            for row in fold_results
        ])
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 65)
    print("IOT-FUNGAL SCENARIO-WISE CROSS VALIDATION")
    print("=" * 65)

    df = load_dataset()

    X = df[FEATURES]
    y = df[TARGET]
    groups = df[GROUP]

    unique_scenarios = df[GROUP].nunique()

    if unique_scenarios < N_SPLITS:
        raise ValueError(
            "Not enough scenarios for 5-fold validation."
        )

    models = create_models()

    all_fold_results = []
    all_model_summaries = []

    for model_name, model in models.items():

        fold_results, summary = evaluate_model(
            model_name,
            model,
            X,
            y,
            groups
        )

        all_fold_results.extend(fold_results)
        all_model_summaries.append(summary)

    # --------------------------------------------------
    # SAVE COMPARISON
    # --------------------------------------------------

    fold_df = pd.DataFrame(
        all_fold_results
    )

    summary_df = pd.DataFrame(
        all_model_summaries
    )

    fold_df.to_csv(
        REPORT_DIR / "all_fold_results.csv",
        index=False
    )

    summary_df.to_csv(
        REPORT_DIR / "cv_model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL MODEL COMPARISON")
    print("=" * 65)

    print(
        summary_df.to_string(index=False)
    )

    best_model = summary_df.sort_values(
        "overall_balanced_accuracy",
        ascending=False
    ).iloc[0]

    print("\nLeading model:")
    print(best_model["model"])

    print(
        "\nCross-validation completed successfully."
    )

    print("\nReports saved in:")
    print(REPORT_DIR)

    print("\nRESEARCH LIMITATION:")
    print(
        "These results evaluate performance across "
        "unseen synthetic scenarios generated using "
        "the same simulation assumptions. They do not "
        "represent real-world fungal detection accuracy."
    )


if __name__ == "__main__":
    main()
