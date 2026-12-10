
"""
STEP 18: BEEF FRESHNESS - LEAKAGE-AWARE MODEL EVALUATION

Purpose:
1. Evaluate XGBoost using the original stratified random split.
2. Evaluate XGBoost using a chronological holdout based on minutes.
3. Compare accuracy, balanced accuracy, macro F1 and weighted F1.
4. Save confusion matrices, classification reports and models.

Important:
- This is a beef freshness experiment using a public e-nose dataset.
- It is NOT a warehouse fungal-risk classifier.
- No confirmed sample/session ID is available.
- Chronological evaluation is a time-based diagnostic, not a
  guaranteed sample-independent evaluation.
"""

import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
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

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "beef_enose",
    "beef_quality_4classes.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "beef_experiment",
    "step18_evaluation"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models",
    "beef_experiment",
    "step18"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. CONFIGURATION
# ============================================================

RANDOM_STATE = 42
TEST_SIZE = 0.20

FEATURES = [
    "Temperature",
    "Humidity",
    "Mq-2",
    "Mq-3",
    "Mq-4",
    "Mq-5",
    "Mq-135",
    "Mq-136",
    "Mq-137",
    "Mq-138",
    "temperature_zero_flag",
    "humidity_zero_flag"
]

SENSOR_COLUMNS = [
    "Temperature",
    "Humidity",
    "Mq-2",
    "Mq-3",
    "Mq-4",
    "Mq-5",
    "Mq-135",
    "Mq-136",
    "Mq-137",
    "Mq-138"
]

CLASS_LABELS = [1, 2, 3, 4]

CLASS_NAMES = [
    "Excellent",
    "Good",
    "Acceptable",
    "Spoiled"
]


# ============================================================
# 3. MODEL CONFIGURATION
# ============================================================

def create_model():

    return XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=4,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )


# ============================================================
# 4. LOAD DATASET
# ============================================================

print("\n" + "=" * 70)
print("STEP 18: BEEF FRESHNESS - LEAKAGE-AWARE EVALUATION")
print("=" * 70)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)


# ============================================================
# 5. NORMALIZE COLUMN NAMES
# ============================================================

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
    .str.lower()
)

rename_columns = {
    "temperature": "Temperature",
    "humidity": "Humidity",
    "mq-2": "Mq-2",
    "mq-3": "Mq-3",
    "mq-4": "Mq-4",
    "mq-5": "Mq-5",
    "mq-135": "Mq-135",
    "mq-136": "Mq-136",
    "mq-137": "Mq-137",
    "mq-138": "Mq-138"
}

df = df.rename(columns=rename_columns)

required_columns = (
    SENSOR_COLUMNS
    + ["class", "minutes"]
)

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

print("Required columns verified.")


# ============================================================
# 6. DATA PREPROCESSING
# ============================================================

for col in SENSOR_COLUMNS:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df["class"] = pd.to_numeric(
    df["class"],
    errors="coerce"
)

df["minutes"] = pd.to_numeric(
    df["minutes"],
    errors="coerce"
)

df = df.dropna(
    subset=["class", "minutes"]
).copy()

df["class"] = df["class"].astype(int)

if set(df["class"].unique()) != set(CLASS_LABELS):
    raise ValueError(
        "Dataset must contain all four classes: 1, 2, 3, 4."
    )

# Create flags before replacing zeros.
df["temperature_zero_flag"] = (
    df["Temperature"] == 0
).astype(int)

df["humidity_zero_flag"] = (
    df["Humidity"] == 0
).astype(int)

# Replace temperature and humidity zeros with missing values.
df.loc[
    df["Temperature"] == 0,
    "Temperature"
] = np.nan

df.loc[
    df["Humidity"] == 0,
    "Humidity"
] = np.nan

print("\nPreprocessing completed.")
print("Valid records:", len(df))

print("\nClass distribution:")
print(df["class"].value_counts().sort_index())


# ============================================================
# 7. EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    evaluation_name,
    X_train,
    X_test,
    y_train,
    y_test
):

    print("\n" + "-" * 70)
    print("EVALUATING:", evaluation_name)
    print("-" * 70)

    # Check whether every class is present.
    if set(y_train.unique()) != set(CLASS_LABELS):
        raise ValueError(
            f"{evaluation_name}: Training set does not contain "
            "all four classes."
        )

    if set(y_test.unique()) != set(CLASS_LABELS):
        raise ValueError(
            f"{evaluation_name}: Testing set does not contain "
            "all four classes."
        )

    # Fit imputer using training data only.
    imputer = SimpleImputer(strategy="median")

    X_train_processed = pd.DataFrame(
        imputer.fit_transform(X_train),
        columns=FEATURES,
        index=X_train.index
    )

    X_test_processed = pd.DataFrame(
        imputer.transform(X_test),
        columns=FEATURES,
        index=X_test.index
    )

    # XGBoost uses zero-indexed target classes.
    y_train_xgb = y_train - 1

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train_xgb
    )

    model = create_model()

    model.fit(
        X_train_processed,
        y_train_xgb,
        sample_weight=sample_weights
    )

    # Convert predictions back to classes 1-4.
    y_pred = model.predict(
        X_test_processed
    ).astype(int) + 1

    # Metrics.
    accuracy = accuracy_score(
        y_test,
        y_pred
    )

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

    print("\nAccuracy:", round(accuracy, 5))
    print("Balanced accuracy:", round(balanced_acc, 5))
    print("Macro F1:", round(macro_f1, 5))
    print("Weighted F1:", round(weighted_f1, 5))

    print("\nClassification report:")

    report = classification_report(
        y_test,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print(
        classification_report(
            y_test,
            y_pred,
            labels=CLASS_LABELS,
            target_names=CLASS_NAMES,
            zero_division=0
        )
    )

    # Confusion matrix.
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=CLASS_LABELS
    )

    safe_name = (
        evaluation_name.lower()
        .replace(" ", "_")
        .replace("-", "_")
    )

    cm_csv_path = os.path.join(
        OUTPUT_DIR,
        f"{safe_name}_confusion_matrix.csv"
    )

    pd.DataFrame(
        cm,
        index=CLASS_NAMES,
        columns=CLASS_NAMES
    ).to_csv(cm_csv_path)

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=CLASS_NAMES,
        yticklabels=CLASS_NAMES
    )

    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.title(f"Confusion Matrix - {evaluation_name}")

    plt.tight_layout()

    cm_plot_path = os.path.join(
        OUTPUT_DIR,
        f"{safe_name}_confusion_matrix.png"
    )

    plt.savefig(
        cm_plot_path,
        dpi=300
    )

    plt.close()

    # Save classification report.
    report_path = os.path.join(
        OUTPUT_DIR,
        f"{safe_name}_classification_report.json"
    )

    with open(report_path, "w") as file:
        json.dump(report, file, indent=4)

    # Save model and imputer separately.
    model_path = os.path.join(
        MODEL_DIR,
        f"{safe_name}_model.pkl"
    )

    imputer_path = os.path.join(
        MODEL_DIR,
        f"{safe_name}_imputer.pkl"
    )

    joblib.dump(model, model_path)
    joblib.dump(imputer, imputer_path)

    print("Confusion matrix saved:", cm_plot_path)
    print("Model saved:", model_path)

    return {
        "evaluation": evaluation_name,
        "train_records": len(X_train),
        "test_records": len(X_test),
        "accuracy": accuracy,
        "balanced_accuracy": balanced_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1
    }


# ============================================================
# 8. RANDOM STRATIFIED EVALUATION
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 1: RANDOM STRATIFIED SPLIT")
print("=" * 70)

X = df[FEATURES].copy()
y = df["class"].copy()

X_train_random, X_test_random, y_train_random, y_test_random = (
    train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )
)

random_result = evaluate_model(
    "Random Stratified",
    X_train_random,
    X_test_random,
    y_train_random,
    y_test_random
)


# ============================================================
# 9. CHRONOLOGICAL HOLDOUT
# ============================================================

print("\n" + "=" * 70)
print("EXPERIMENT 2: CHRONOLOGICAL HOLDOUT")
print("=" * 70)

# Sort by elapsed time.
df_time = df.sort_values(
    by="minutes"
).copy()

# Keep identical timestamps in the same partition.
unique_times = np.sort(
    df_time["minutes"].unique()
)

if len(unique_times) < 2:
    raise ValueError(
        "Not enough distinct minute values for chronological evaluation."
    )

split_index = int(
    len(unique_times) * (1 - TEST_SIZE)
)

split_index = max(
    1,
    min(split_index, len(unique_times) - 1)
)

time_boundary = unique_times[split_index]

train_time = df_time[
    df_time["minutes"] < time_boundary
].copy()

test_time = df_time[
    df_time["minutes"] >= time_boundary
].copy()

print("\nChronological boundary:", time_boundary)
print("Unique timestamps:", len(unique_times))

print("\nTraining time range:")
print(
    train_time["minutes"].min(),
    "to",
    train_time["minutes"].max()
)

print("\nTesting time range:")
print(
    test_time["minutes"].min(),
    "to",
    test_time["minutes"].max()
)

print("\nTraining records:", len(train_time))
print("Testing records:", len(test_time))

print("\nTraining classes:")
print(
    train_time["class"].value_counts().sort_index()
)

print("\nTesting classes:")
print(
    test_time["class"].value_counts().sort_index()
)


# ============================================================
# 10. RUN CHRONOLOGICAL EVALUATION IF VALID
# ============================================================

temporal_result = None

train_classes = set(train_time["class"].unique())
test_classes = set(test_time["class"].unique())

if (
    train_classes == set(CLASS_LABELS)
    and test_classes == set(CLASS_LABELS)
):

    X_train_time = train_time[FEATURES].copy()
    X_test_time = test_time[FEATURES].copy()

    y_train_time = train_time["class"].copy()
    y_test_time = test_time["class"].copy()

    temporal_result = evaluate_model(
        "Chronological Holdout",
        X_train_time,
        X_test_time,
        y_train_time,
        y_test_time
    )

else:

    print("\nCHRONOLOGICAL EVALUATION SKIPPED.")

    print(
        "The chronological training or testing partition "
        "does not contain all four classes."
    )

    print(
        "A four-class comparison would not be valid with "
        "this particular time boundary."
    )


# ============================================================
# 11. SAVE COMPARISON
# ============================================================

results = [random_result]

if temporal_result is not None:
    results.append(temporal_result)

results_df = pd.DataFrame(results)

comparison_path = os.path.join(
    OUTPUT_DIR,
    "step18_model_comparison.csv"
)

results_df.to_csv(
    comparison_path,
    index=False
)

print("\n" + "=" * 70)
print("STEP 18 MODEL COMPARISON")
print("=" * 70)

print(results_df.to_string(index=False))


# ============================================================
# 12. GENERATE COMPARISON CHARTS
# ============================================================

metrics = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1"
]

for metric in metrics:

    plt.figure(figsize=(9, 5))

    plt.bar(
        results_df["evaluation"],
        results_df[metric]
    )

    plt.ylabel(metric.replace("_", " ").title())
    plt.xlabel("Evaluation Method")

    plt.ylim(0, 1.05)

    plt.title(
        f"Beef Freshness - {metric.replace('_', ' ').title()}"
    )

    plt.xticks(rotation=10)

    plt.tight_layout()

    chart_path = os.path.join(
        OUTPUT_DIR,
        f"{metric}_comparison.png"
    )

    plt.savefig(
        chart_path,
        dpi=300
    )

    plt.close()


# ============================================================
# 13. SAVE EVALUATION NOTES
# ============================================================

notes_path = os.path.join(
    OUTPUT_DIR,
    "step18_evaluation_notes.txt"
)

with open(notes_path, "w", encoding="utf-8") as file:

    file.write(
        "STEP 18 - BEEF FRESHNESS MODEL EVALUATION\n"
    )

    file.write("=" * 65 + "\n\n")

    file.write(f"Dataset records: {len(df)}\n")
    file.write(f"Features: {len(FEATURES)}\n")
    file.write(f"Random state: {RANDOM_STATE}\n")
    file.write(f"Test size: {TEST_SIZE}\n\n")

    file.write("EVALUATION METHODS\n")
    file.write("-" * 40 + "\n")

    file.write(
        "1. Random stratified split: preserves class proportions.\n"
    )

    file.write(
        "2. Chronological holdout: trains on earlier minute values "
        "and tests on later minute values.\n\n"
    )

    file.write("LIMITATIONS\n")
    file.write("-" * 40 + "\n")

    file.write(
        "The dataset does not provide a confirmed sample/session "
        "identifier for group-based validation.\n"
    )

    file.write(
        "The chronological split is a time-based diagnostic and "
        "does not guarantee independent beef samples.\n"
    )

    file.write(
        "The minutes column is used only for splitting, not as "
        "a model input.\n"
    )

    file.write(
        "TVC and sl no are excluded from model inputs.\n"
    )

    file.write(
        "This experiment predicts beef freshness classes only. "
        "It does not predict fungal risk in warehouse grains.\n\n"
    )

    file.write("RESULTS\n")
    file.write("-" * 40 + "\n")

    file.write(
        results_df.to_string(index=False)
    )

print("\nEvaluation notes saved:", notes_path)


# ============================================================
# 14. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("STEP 18 COMPLETED")
print("=" * 70)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nModel directory:")
print(MODEL_DIR)

print("\nGenerated evaluation files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)

print("\nStep 18 finished successfully.")
