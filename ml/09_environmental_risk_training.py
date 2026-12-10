
"""
IoT-Fungal: Environmental Risk Model Training
IMPORTANT: Evaluation is on synthetic scenarios only.
This is not proof of real-world fungal detection.
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "synthetic" / "synthetic_grain_mildew.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "environmental_risk"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42

TARGET = "risk_class"
GROUP = "scenario_id"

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

CLASSES = ["LOW_RISK", "MODERATE_RISK", "HIGH_RISK"]


def load_dataset():
    print("\nLoading synthetic environmental dataset...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    required = FEATURES + [TARGET, GROUP, "data_source"]
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    if not (df["data_source"] == "SYNTHETIC_SIMULATION").all():
        raise ValueError(
            "Unexpected data source. This script expects "
            "the synthetic dataset only."
        )

    if df[required].isnull().any().any():
        raise ValueError("Missing values found. Clean the dataset first.")

    print(f"Records: {len(df)}")
    print(f"Scenarios: {df[GROUP].nunique()}")
    print("\nClass distribution:")
    print(df[TARGET].value_counts())

    return df


def scenario_wise_split(df):
    """
    Select two complete scenarios from each class for testing.
    No scenario can occur in both train and test.
    """

    print("\nCreating scenario-wise train/test split...")

    rng = np.random.default_rng(RANDOM_STATE)

    scenario_table = (
        df[[GROUP, TARGET]]
        .drop_duplicates()
    )

    test_scenarios = []

    for class_name in CLASSES:
        available = scenario_table.loc[
            scenario_table[TARGET] == class_name,
            GROUP
        ].to_numpy()

        if len(available) < 3:
            raise ValueError(
                f"Not enough scenarios for {class_name}"
            )

        chosen = rng.choice(
            available,
            size=2,
            replace=False
        )

        test_scenarios.extend(chosen.tolist())

    test_scenarios = sorted(test_scenarios)

    test_mask = df[GROUP].isin(test_scenarios)

    train_df = df.loc[~test_mask].copy()
    test_df = df.loc[test_mask].copy()

    train_groups = set(train_df[GROUP].unique())
    test_groups = set(test_df[GROUP].unique())

    assert train_groups.isdisjoint(test_groups)

    print(f"Training records: {len(train_df)}")
    print(f"Testing records: {len(test_df)}")
    print(f"Training scenarios: {len(train_groups)}")
    print(f"Testing scenarios: {len(test_groups)}")

    print("\nTest scenarios:")
    for scenario in test_scenarios:
        print(f"  {scenario}")

    split_info = {
        "random_state": RANDOM_STATE,
        "training_scenarios": sorted(train_groups),
        "testing_scenarios": sorted(test_groups),
        "split_method": "scenario-wise, 2 test scenarios per class"
    }

    with open(
        REPORT_DIR / "scenario_split.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(split_info, file, indent=4)

    return train_df, test_df


def save_evaluation(name, model, X_test, y_test):
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_test, predictions
    )

    print(f"\n{'=' * 60}")
    print(f"{name} EVALUATION")
    print(f"{'=' * 60}")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Balanced accuracy: {balanced_accuracy:.4f}")

    report = classification_report(
        y_test,
        predictions,
        labels=CLASSES,
        target_names=CLASSES,
        zero_division=0
    )

    print("\nClassification report:")
    print(report)

    report_path = REPORT_DIR / f"{name.lower()}_report.txt"
    report_path.write_text(report, encoding="utf-8")

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASSES
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=CLASSES,
        columns=CLASSES
    )

    matrix_df.to_csv(
        REPORT_DIR / f"{name.lower()}_confusion_matrix.csv"
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(matrix, cmap="Blues")
    ax.set_title(f"{name} - Confusion Matrix")
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")

    ax.set_xticks(range(len(CLASSES)))
    ax.set_yticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES, rotation=20, ha="right")
    ax.set_yticklabels(CLASSES)

    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(
                j, i, str(matrix[i, j]),
                ha="center", va="center"
            )

    fig.colorbar(image, ax=ax)
    fig.tight_layout()

    fig.savefig(
        REPORT_DIR / f"{name.lower()}_confusion_matrix.png",
        dpi=200
    )
    plt.close(fig)

    return {
        "model": name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy
    }


def save_feature_importance(name, model):
    if not hasattr(model, "feature_importances_"):
        return

    importance = pd.DataFrame({
        "feature": FEATURES,
        "importance": model.feature_importances_
    }).sort_values(
        "importance",
        ascending=False
    )

    importance.to_csv(
        REPORT_DIR / f"{name.lower()}_feature_importance.csv",
        index=False
    )

    print("\nFeature importance:")
    print(importance.to_string(index=False))

    fig, ax = plt.subplots(figsize=(9, 5))

    ax.barh(
        importance["feature"],
        importance["importance"]
    )

    ax.invert_yaxis()
    ax.set_title(f"{name} - Feature Importance")
    ax.set_xlabel("Importance")

    fig.tight_layout()
    fig.savefig(
        REPORT_DIR / f"{name.lower()}_feature_importance.png",
        dpi=200
    )
    plt.close(fig)


def main():
    print("=" * 65)
    print("IOT-FUNGAL ENVIRONMENTAL RISK MODEL TRAINING")
    print("=" * 65)

    df = load_dataset()

    train_df, test_df = scenario_wise_split(df)

    X_train = train_df[FEATURES]
    y_train = train_df[TARGET]

    X_test = test_df[FEATURES]
    y_test = test_df[TARGET]

    results = []
    trained_models = {}

    # --------------------------------------------------
    # RANDOM FOREST
    # --------------------------------------------------

    print("\nTraining Random Forest...")

    rf = RandomForestClassifier(
        n_estimators=300,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    results.append(
        save_evaluation(
            "RandomForest",
            rf,
            X_test,
            y_test
        )
    )

    save_feature_importance("RandomForest", rf)
    trained_models["RandomForest"] = rf

    joblib.dump(
        rf,
        MODEL_DIR / "environmental_risk_random_forest.pkl"
    )

    # --------------------------------------------------
    # XGBOOST (OPTIONAL)
    # --------------------------------------------------

    try:
        from xgboost import XGBClassifier

        print("\nTraining XGBoost...")

        label_mapping = {
            class_name: index
            for index, class_name in enumerate(CLASSES)
        }

        reverse_mapping = {
            index: class_name
            for class_name, index in label_mapping.items()
        }

        y_train_encoded = y_train.map(label_mapping)

        xgb = XGBClassifier(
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

        xgb.fit(X_train, y_train_encoded)

        encoded_predictions = xgb.predict(X_test)
        predictions = [
            reverse_mapping[int(value)]
            for value in encoded_predictions
        ]

        # Evaluate using the same function and original labels.
        class XGBoostLabelAdapter:
            feature_importances_ = xgb.feature_importances_

            def predict(self, X):
                encoded = xgb.predict(X)
                return np.array([
                    reverse_mapping[int(value)]
                    for value in encoded
                ])

        adapter = XGBoostLabelAdapter()

        results.append(
            save_evaluation(
                "XGBoost",
                adapter,
                X_test,
                y_test
            )
        )

        save_feature_importance("XGBoost", adapter)
        trained_models["XGBoost"] = xgb

        joblib.dump(
            {
                "model": xgb,
                "label_mapping": label_mapping,
                "features": FEATURES
            },
            MODEL_DIR / "environmental_risk_xgboost.pkl"
        )

    except ImportError:
        print(
            "\nXGBoost is not installed. "
            "Random Forest training completed."
        )

    # --------------------------------------------------
    # MODEL COMPARISON
    # --------------------------------------------------

    comparison = pd.DataFrame(results)

    comparison = comparison.sort_values(
        "balanced_accuracy",
        ascending=False
    )

    comparison.to_csv(
        REPORT_DIR / "model_comparison.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("MODEL COMPARISON")
    print("=" * 65)
    print(comparison.to_string(index=False))

    best_name = comparison.iloc[0]["model"]
    best_model = trained_models[best_name]

    if best_name == "RandomForest":
        best_path = MODEL_DIR / "environmental_risk_best.pkl"
        joblib.dump(best_model, best_path)
    else:
        best_path = MODEL_DIR / "environmental_risk_best.pkl"
        joblib.dump(
            {
                "model": best_model,
                "label_mapping": {
                    class_name: index
                    for index, class_name in enumerate(CLASSES)
                },
                "features": FEATURES
            },
            best_path
        )

    print(f"\nBest model by balanced accuracy: {best_name}")
    print(f"Saved best model: {best_path}")

    print("\nIMPORTANT:")
    print(
        "These metrics measure performance on unseen "
        "synthetic scenarios only. They do not establish "
        "real-world fungal detection accuracy."
    )

    print("\nReports saved in:")
    print(REPORT_DIR)

    print("\nTraining completed.")


if __name__ == "__main__":
    main()
