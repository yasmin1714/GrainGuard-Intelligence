
import json
import os
import warnings

import joblib
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from sklearn.utils.class_weight import compute_sample_weight

warnings.filterwarnings("ignore")

# ============================================================
# 1. PATH CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "beef_experiment")
MODEL_DIR = os.path.join(BASE_DIR, "models", "beef_experiment")
REPORT_DIR = os.path.join(DATA_DIR, "evaluation")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

TRAIN_PATH = os.path.join(DATA_DIR, "beef_train.csv")
TEST_PATH = os.path.join(DATA_DIR, "beef_test.csv")
FEATURE_PATH = os.path.join(DATA_DIR, "beef_feature_columns.json")

# ============================================================
# 2. LOAD DATA
# ============================================================

print("\n" + "=" * 65)
print("BEEF FRESHNESS CLASSIFICATION - MODEL TRAINING")
print("=" * 65)

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

with open(FEATURE_PATH, "r") as f:
    feature_columns = json.load(f)

TARGET = "class"

X_train = train_df[feature_columns].copy()
y_train = train_df[TARGET].astype(int)

X_test = test_df[feature_columns].copy()
y_test = test_df[TARGET].astype(int)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Features:", len(feature_columns))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

# Verify expected classes
expected_classes = {1, 2, 3, 4}

if set(y_train.unique()) != expected_classes:
    raise ValueError("Training data must contain classes 1, 2, 3, 4.")

if set(y_test.unique()) != expected_classes:
    raise ValueError("Testing data must contain classes 1, 2, 3, 4.")

# ============================================================
# 3. DEFINE MODELS
# ============================================================

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

# Optional XGBoost
try:
    from xgboost import XGBClassifier

    models["XGBoost"] = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )

    print("\nXGBoost is available. It will be evaluated.")

except ImportError:
    print("\nXGBoost is not installed. Skipping XGBoost.")
    print("Install using: pip install xgboost")

# ============================================================
# 4. TRAIN AND EVALUATE MODELS
# ============================================================

results = []

best_model_name = None
best_model = None
best_macro_f1 = -1

class_names = [
    "Class 1 - Excellent",
    "Class 2 - Good",
    "Class 3 - Acceptable",
    "Class 4 - Spoiled"
]

for model_name, model in models.items():

    print("\n" + "-" * 65)
    print("TRAINING:", model_name)
    print("-" * 65)

    # --------------------------------------------------------
    # MODEL TRAINING
    # --------------------------------------------------------

    if model_name == "XGBoost":

        # XGBoost requires labels 0, 1, 2, 3.
        # Original dataset labels are 1, 2, 3, 4.

        y_train_xgb = y_train - 1

        sample_weights = compute_sample_weight(
            class_weight="balanced",
            y=y_train_xgb
        )

        model.fit(
            X_train,
            y_train_xgb,
            sample_weight=sample_weights
        )

        # Convert predictions back to original labels.
        y_pred = model.predict(X_test).astype(int) + 1

    else:

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

    # --------------------------------------------------------
    # EVALUATION METRICS
    # --------------------------------------------------------

    accuracy = accuracy_score(y_test, y_pred)

    balanced_acc = balanced_accuracy_score(
        y_test,
        y_pred
    )

    macro_f1 = f1_score(
        y_test,
        y_pred,
        average="macro"
    )

    weighted_f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )

    print("\nAccuracy:", round(accuracy, 4))
    print("Balanced Accuracy:", round(balanced_acc, 4))
    print("Macro F1:", round(macro_f1, 4))
    print("Weighted F1:", round(weighted_f1, 4))

    # --------------------------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------------------------

    report_text = classification_report(
        y_test,
        y_pred,
        labels=[1, 2, 3, 4],
        target_names=class_names,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report_text)

    report_dict = classification_report(
        y_test,
        y_pred,
        labels=[1, 2, 3, 4],
        target_names=class_names,
        output_dict=True,
        zero_division=0
    )

    # --------------------------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------------------------

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[1, 2, 3, 4]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual_1", "Actual_2", "Actual_3", "Actual_4"],
        columns=[
            "Predicted_1",
            "Predicted_2",
            "Predicted_3",
            "Predicted_4"
        ]
    )

    safe_name = model_name.lower().replace(" ", "_")

    cm_path = os.path.join(
        REPORT_DIR,
        f"{safe_name}_confusion_matrix.csv"
    )

    cm_df.to_csv(cm_path)

    # Save classification report
    report_path = os.path.join(
        REPORT_DIR,
        f"{safe_name}_classification_report.json"
    )

    with open(report_path, "w") as f:
        json.dump(report_dict, f, indent=4)

    # --------------------------------------------------------
    # SAVE MODEL
    # --------------------------------------------------------

    model_path = os.path.join(
        MODEL_DIR,
        f"{safe_name}.pkl"
    )

    joblib.dump(model, model_path)

    print("\nModel saved:", model_path)
    print("Confusion matrix saved:", cm_path)

    # --------------------------------------------------------
    # STORE METRICS
    # --------------------------------------------------------

    results.append({
        "model": model_name,
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    })

    # Select model using macro F1
    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1
        best_model_name = model_name
        best_model = model

# ============================================================
# 5. MODEL COMPARISON
# ============================================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="macro_f1",
    ascending=False
)

metrics_path = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

results_df.to_csv(metrics_path, index=False)

print("\n" + "=" * 65)
print("MODEL COMPARISON")
print("=" * 65)

print(results_df.to_string(index=False))

# ============================================================
# 6. SAVE BEST MODEL
# ============================================================

best_model_path = os.path.join(
    MODEL_DIR,
    "best_beef_freshness_model.pkl"
)

joblib.dump(best_model, best_model_path)

metadata = {
    "experiment": "Beef Freshness Classification",
    "best_model": best_model_name,
    "selection_metric": "macro_f1",
    "best_macro_f1": float(best_macro_f1),
    "classes": [1, 2, 3, 4],
    "features": feature_columns,
    "training_records": int(len(X_train)),
    "testing_records": int(len(X_test)),
    "dataset": "Public beef e-nose dataset",
    "not_for": "Warehouse fungal-risk prediction"
}

metadata_path = os.path.join(
    MODEL_DIR,
    "model_metadata.json"
)

with open(metadata_path, "w") as f:
    json.dump(metadata, f, indent=4)

# ============================================================
# 7. SAVE TRAINING SUMMARY
# ============================================================

summary_path = os.path.join(
    REPORT_DIR,
    "training_summary.txt"
)

with open(summary_path, "w") as f:

    f.write("BEEF FRESHNESS CLASSIFICATION - TRAINING SUMMARY\n")
    f.write("=" * 65 + "\n\n")

    f.write(f"Training records: {len(X_train)}\n")
    f.write(f"Testing records: {len(X_test)}\n")
    f.write(f"Number of features: {len(feature_columns)}\n\n")

    f.write("MODEL COMPARISON\n")
    f.write(results_df.to_string(index=False))

    f.write("\n\n")
    f.write(f"Best model: {best_model_name}\n")
    f.write(f"Best macro F1: {best_macro_f1:.4f}\n")

    f.write("\nThis experiment predicts beef freshness classes only.\n")
    f.write("It does not estimate fungal risk in warehouse grains.\n")

# ============================================================
# 8. FINAL OUTPUT
# ============================================================

print("\n" + "=" * 65)
print("TRAINING COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nBest model:", best_model_name)
print("Best macro F1:", round(best_macro_f1, 4))

print("\nComparison file:", metrics_path)
print("Best model:", best_model_path)
print("Metadata:", metadata_path)
print("Summary:", summary_path)

print("\nAll outputs saved successfully.")
