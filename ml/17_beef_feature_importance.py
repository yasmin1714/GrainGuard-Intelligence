
"""
STEP 17: BEEF FRESHNESS FEATURE IMPORTANCE AND SHAP EXPLAINABILITY

Uses:
- Original beef e-nose dataset
- Saved best XGBoost model
- Same stratified train/test split (80/20, random_state=42)
- XGBoost native TreeSHAP contributions (pred_contribs=True)

Important:
This experiment predicts beef freshness classes only.
It does not predict fungal risk in warehouse grains.
"""

import os
import warnings

import joblib
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import shap
import xgboost as xgb

from xgboost import DMatrix
from sklearn.model_selection import train_test_split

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

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "beef_experiment",
    "best_beef_freshness_model.pkl"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "beef_experiment",
    "feature_importance"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. FEATURE CONFIGURATION
# ============================================================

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

CLASS_NAMES = {
    1: "Class 1 - Excellent",
    2: "Class 2 - Good",
    3: "Class 3 - Acceptable",
    4: "Class 4 - Spoiled"
}


# ============================================================
# 3. LOAD DATA AND MODEL
# ============================================================

print("=" * 65)
print("BEEF FRESHNESS - FEATURE IMPORTANCE AND SHAP ANALYSIS")
print("=" * 65)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Saved model not found: {MODEL_PATH}")

df = pd.read_csv(DATA_PATH)

print("\nOriginal dataset shape:", df.shape)
print("Original columns:", df.columns.tolist())


# ============================================================
# 4. NORMALIZE COLUMN NAMES
# ============================================================

df.columns = df.columns.astype(str).str.strip().str.lower()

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

print("\nNormalized dataset columns:")
print(df.columns.tolist())


required_columns = SENSOR_COLUMNS + ["class"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        "Missing required dataset columns: "
        + ", ".join(missing_columns)
    )

print("\nDataset loaded successfully:", df.shape)

model = joblib.load(MODEL_PATH)

print("Saved best model loaded:", MODEL_PATH)


# ============================================================
# 5. RECREATE STEP 15 PREPROCESSING
# ============================================================

print("\nRecreating Step 15 preprocessing...")

for col in SENSOR_COLUMNS:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["class"] = pd.to_numeric(df["class"], errors="coerce")

df = df.dropna(subset=["class"]).copy()
df["class"] = df["class"].astype(int)

valid_classes = {1, 2, 3, 4}

if not set(df["class"].unique()).issubset(valid_classes):
    raise ValueError(
        f"Unexpected classes found: {sorted(df['class'].unique())}"
    )

# Create zero flags before replacing zeros.
df["temperature_zero_flag"] = (
    df["Temperature"] == 0
).astype(int)

df["humidity_zero_flag"] = (
    df["Humidity"] == 0
).astype(int)

# Replace only temperature and humidity zeros with missing values.
# MQ sensor zeros are preserved.
df.loc[df["Temperature"] == 0, "Temperature"] = np.nan
df.loc[df["Humidity"] == 0, "Humidity"] = np.nan

X = df[FEATURES].copy()
y = df["class"].copy()


# ============================================================
# 6. TRAIN/TEST SPLIT AND IMPUTATION
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Calculate imputation values using training data only.
imputation_values = X_train.median()

X_train = X_train.fillna(imputation_values)
X_test = X_test.fillna(imputation_values)

X_train = X_train[FEATURES]
X_test = X_test[FEATURES]

print("\nPreprocessing recreated successfully.")
print("Training records:", len(X_train))
print("Testing records:", len(X_test))
print("Number of features:", len(FEATURES))


# ============================================================
# 7. VERIFY MODEL FEATURE COMPATIBILITY
# ============================================================

if hasattr(model, "n_features_in_"):
    if model.n_features_in_ != len(FEATURES):
        raise ValueError(
            f"Model expects {model.n_features_in_} features, "
            f"but {len(FEATURES)} were supplied."
        )

if hasattr(model, "feature_names_in_"):
    model_features = list(model.feature_names_in_)

    if model_features != FEATURES:
        raise ValueError(
            "Model feature names/order do not match.\n"
            f"Model: {model_features}\n"
            f"Current: {FEATURES}"
        )

print("\nModel feature compatibility verified.")


# ============================================================
# 8. GET XGBOOST BOOSTER
# ============================================================

# XGBClassifier exposes get_booster().
# A native Booster can also be loaded directly.

if isinstance(model, xgb.Booster):
    booster = model

elif hasattr(model, "get_booster"):
    booster = model.get_booster()

else:
    raise TypeError(
        "The saved model is not a supported XGBoost model. "
        "Expected XGBClassifier or xgboost.Booster."
    )

print("XGBoost booster extracted successfully.")


# ============================================================
# 9. XGBOOST FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 65)
print("XGBOOST FEATURE IMPORTANCE")
print("=" * 65)

if hasattr(model, "feature_importances_"):
    importance_values = model.feature_importances_

else:
    # Fallback for a native Booster.
    raw_importance = booster.get_score(importance_type="gain")

    importance_values = np.array([
        raw_importance.get(f"f{i}", 0.0)
        for i in range(len(FEATURES))
    ])

if len(importance_values) != len(FEATURES):
    raise ValueError(
        "Feature importance count does not match feature count."
    )

importance_df = pd.DataFrame({
    "feature": FEATURES,
    "importance": importance_values
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
).reset_index(drop=True)

importance_path = os.path.join(
    OUTPUT_DIR,
    "xgboost_feature_importance.csv"
)

importance_df.to_csv(importance_path, index=False)

print("\nFeature ranking:")
print(importance_df.to_string(index=False))


# Feature importance chart.
plt.figure(figsize=(11, 7))

plt.barh(
    importance_df["feature"][::-1],
    importance_df["importance"][::-1]
)

plt.xlabel("Feature Importance")
plt.ylabel("Sensor Features")
plt.title("XGBoost Feature Importance - Beef Freshness")

plt.tight_layout()

importance_plot_path = os.path.join(
    OUTPUT_DIR,
    "xgboost_feature_importance.png"
)

plt.savefig(importance_plot_path, dpi=300)
plt.close()

print("\nFeature importance chart saved.")


# ============================================================
# 10. SHAP USING XGBOOST NATIVE CONTRIBUTIONS
# ============================================================

print("\n" + "=" * 65)
print("SHAP EXPLAINABILITY ANALYSIS")
print("=" * 65)

# Select a representative test subset.
sample_size = min(500, len(X_test))

X_sample = X_test.sample(
    n=sample_size,
    random_state=42
)

print("SHAP sample size:", len(X_sample))

# Convert data to XGBoost DMatrix.
# Feature names are retained for model compatibility.
dmatrix = DMatrix(
    X_sample,
    feature_names=FEATURES
)

print("\nCalculating native XGBoost TreeSHAP contributions...")

# Native XGBoost TreeSHAP.
# This avoids the TreeExplainer base_score parsing issue.
native_contributions = booster.predict(
    dmatrix,
    pred_contribs=True
)

native_contributions = np.asarray(native_contributions)

print("Raw SHAP contribution shape:", native_contributions.shape)


# ============================================================
# 11. NORMALIZE MULTICLASS SHAP OUTPUT SHAPE
# ============================================================

number_of_samples = len(X_sample)
number_of_features = len(FEATURES)

# Determine number of model classes.
if hasattr(model, "n_classes_"):
    number_of_classes = int(model.n_classes_)

elif hasattr(model, "classes_"):
    number_of_classes = len(model.classes_)

else:
    number_of_classes = 4

# Each class has one extra contribution for the bias/base value.
contributions_per_class = number_of_features + 1

if native_contributions.ndim == 2:

    expected_width = number_of_classes * contributions_per_class

    if native_contributions.shape != (
        number_of_samples,
        expected_width
    ):
        raise ValueError(
            "Unexpected flattened SHAP dimensions. "
            f"Expected {(number_of_samples, expected_width)}, "
            f"received {native_contributions.shape}."
        )

    # Reshape into samples x classes x (features + bias).
    native_contributions = native_contributions.reshape(
        number_of_samples,
        number_of_classes,
        contributions_per_class
    )

elif native_contributions.ndim == 3:

    # Expected format:
    # samples x classes x (features + bias)
    if native_contributions.shape == (
        number_of_samples,
        number_of_classes,
        contributions_per_class
    ):
        pass

    # Alternative format:
    # samples x (features + bias) x classes
    elif native_contributions.shape == (
        number_of_samples,
        contributions_per_class,
        number_of_classes
    ):
        native_contributions = np.transpose(
            native_contributions,
            (0, 2, 1)
        )

    else:
        raise ValueError(
            "Unexpected three-dimensional SHAP shape: "
            f"{native_contributions.shape}"
        )

else:
    raise ValueError(
        "Unsupported native SHAP output dimensions: "
        f"{native_contributions.ndim}"
    )


# Remove the final bias contribution.
# Retain only the 12 sensor/input feature contributions.
shap_by_class = [
    native_contributions[:, class_index, :number_of_features]
    for class_index in range(number_of_classes)
]

print("\nNative SHAP calculation completed.")

for class_index, values in enumerate(shap_by_class):
    print(
        f"Class output {class_index}: "
        f"SHAP shape = {values.shape}"
    )


# ============================================================
# 12. OVERALL SHAP FEATURE IMPORTANCE
# ============================================================

# Mean absolute SHAP across samples and classes.
mean_abs_shap = np.mean(
    [
        np.mean(np.abs(values), axis=0)
        for values in shap_by_class
    ],
    axis=0
)

shap_importance_df = pd.DataFrame({
    "feature": FEATURES,
    "mean_absolute_shap_value": mean_abs_shap
})

shap_importance_df = shap_importance_df.sort_values(
    by="mean_absolute_shap_value",
    ascending=False
).reset_index(drop=True)

shap_csv_path = os.path.join(
    OUTPUT_DIR,
    "shap_global_feature_importance.csv"
)

shap_importance_df.to_csv(shap_csv_path, index=False)

print("\nGlobal SHAP feature ranking:")
print(shap_importance_df.to_string(index=False))


# ============================================================
# 13. GLOBAL SHAP BAR CHART
# ============================================================

plt.figure(figsize=(11, 7))

plt.barh(
    shap_importance_df["feature"][::-1],
    shap_importance_df["mean_absolute_shap_value"][::-1]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Sensor Features")
plt.title("Global SHAP Feature Importance - Beef Freshness")

plt.tight_layout()

shap_bar_path = os.path.join(
    OUTPUT_DIR,
    "shap_global_importance.png"
)

plt.savefig(shap_bar_path, dpi=300)
plt.close()

print("\nGlobal SHAP chart saved.")


# ============================================================
# 14. CLASS-WISE SHAP SUMMARY PLOTS
# ============================================================

print("\nGenerating class-wise SHAP plots...")

for class_index, class_shap_values in enumerate(shap_by_class):

    # Internal XGBoost class output index is zero-based.
    # The original target classes are 1, 2, 3, and 4.
    original_class = class_index + 1

    class_label = CLASS_NAMES.get(
        original_class,
        f"Class {original_class}"
    )

    safe_name = (
        class_label.lower()
        .replace(" ", "_")
        .replace("-", "")
    )

    plt.figure(figsize=(11, 7))

    shap.summary_plot(
        class_shap_values,
        X_sample,
        show=False,
        plot_type="dot"
    )

    plt.title(f"SHAP Summary - {class_label}")
    plt.tight_layout()

    class_plot_path = os.path.join(
        OUTPUT_DIR,
        f"shap_summary_{safe_name}.png"
    )

    plt.savefig(
        class_plot_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Saved:", class_plot_path)


# ============================================================
# 15. SAVE GLOBAL SHAP VALUES
# ============================================================

shap_output = pd.DataFrame(
    mean_abs_shap.reshape(1, -1),
    columns=FEATURES
)

shap_output.insert(
    0,
    "analysis",
    "Mean absolute SHAP value across classes"
)

shap_values_path = os.path.join(
    OUTPUT_DIR,
    "shap_feature_values.csv"
)

shap_output.to_csv(shap_values_path, index=False)

print("\nGlobal SHAP values saved.")


# ============================================================
# 16. GENERATE SUMMARY REPORT
# ============================================================

top_xgb_feature = importance_df.iloc[0]["feature"]
top_shap_feature = shap_importance_df.iloc[0]["feature"]

report_path = os.path.join(
    OUTPUT_DIR,
    "feature_importance_report.txt"
)

with open(report_path, "w", encoding="utf-8") as file:

    file.write(
        "BEEF FRESHNESS CLASSIFICATION\n"
        "FEATURE IMPORTANCE AND SHAP ANALYSIS\n"
    )

    file.write("=" * 65 + "\n\n")

    file.write(f"Dataset records: {len(df)}\n")
    file.write(f"Training records: {len(X_train)}\n")
    file.write(f"Test records: {len(X_test)}\n")
    file.write(f"SHAP sample size: {len(X_sample)}\n")
    file.write(f"Number of features: {len(FEATURES)}\n")
    file.write(f"Number of classes: {number_of_classes}\n\n")

    file.write("TOP XGBOOST FEATURE\n")
    file.write("-" * 40 + "\n")
    file.write(f"{top_xgb_feature}\n\n")

    file.write("TOP GLOBAL SHAP FEATURE\n")
    file.write("-" * 40 + "\n")
    file.write(f"{top_shap_feature}\n\n")

    file.write("XGBOOST FEATURE IMPORTANCE RANKING\n")
    file.write("-" * 40 + "\n")
    file.write(importance_df.to_string(index=False))

    file.write("\n\nGLOBAL SHAP IMPORTANCE RANKING\n")
    file.write("-" * 40 + "\n")
    file.write(shap_importance_df.to_string(index=False))

    file.write("\n\nINTERPRETATION NOTES\n")
    file.write("-" * 40 + "\n")

    file.write(
        "XGBoost feature importance indicates how the fitted "
        "model uses features for its predictions.\n"
    )

    file.write(
        "Mean absolute SHAP values summarize the magnitude of "
        "feature contributions across samples and class outputs.\n"
    )

    file.write(
        "Positive and negative SHAP values indicate the direction "
        "of contribution relative to the corresponding class output.\n"
    )

    file.write(
        "These results describe beef freshness classification only. "
        "They must not be interpreted as warehouse fungal-risk "
        "detection.\n"
    )

print("\nSummary report saved:", report_path)


# ============================================================
# 17. COMPLETION
# ============================================================

print("\n" + "=" * 65)
print("STEP 17 COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nOutput directory:")
print(OUTPUT_DIR)

print("\nGenerated files:")

for filename in sorted(os.listdir(OUTPUT_DIR)):
    print("-", filename)

print("\nTop XGBoost feature:", top_xgb_feature)
print("Top SHAP feature:", top_shap_feature)

print("\nSHAP analysis used XGBoost native pred_contribs=True.")
