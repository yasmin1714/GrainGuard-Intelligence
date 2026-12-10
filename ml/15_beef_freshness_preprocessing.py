
"""
Step 15: Beef Freshness Dataset Preprocessing
IoT-Fungal Project

Experiment: Beef e-nose freshness classification

Important:
- class is the prediction target.
- TVC is excluded to prevent target leakage.
- MQ sensor zero readings are preserved.
- Temperature and humidity zero readings are flagged
  and treated as missing.
- Train/test split is stratified.
- Imputation values are learned from training data only.
"""

from pathlib import Path
import json
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "raw" / "beef_enose"
    / "beef_quality_4classes.csv"
)

OUTPUT_DIR = ROOT / "data" / "beef_experiment"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TEST_SIZE = 0.20

print("=" * 70)
print("STEP 15: BEEF FRESHNESS PREPROCESSING")
print("=" * 70)

# --------------------------------------------------
# 1. Load and normalize
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

df.columns = df.columns.astype(str).str.strip()

# Normalize column names for reliable processing
column_lookup = {col.lower(): col for col in df.columns}

print("\n[1] ORIGINAL DATASET")
print("Shape:", df.shape)
print("Columns:", df.columns.tolist())

required_columns = ["class", "temperature", "humidity", "tvc"]

for col in required_columns:
    if col not in column_lookup:
        raise ValueError(
            f"Required column '{col}' not found. "
            f"Available columns: {df.columns.tolist()}"
        )

target_col = column_lookup["class"]
temperature_col = column_lookup["temperature"]
humidity_col = column_lookup["humidity"]
tvc_col = column_lookup["tvc"]

# --------------------------------------------------
# 2. Convert relevant columns to numeric
# --------------------------------------------------

print("\n[2] NUMERIC CONVERSION")

for col in df.columns:
    if col.lower() not in ["class"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

df[target_col] = pd.to_numeric(
    df[target_col], errors="coerce"
)

if df[target_col].isna().any():
    raise ValueError("Target column contains invalid or missing labels.")

# Validate expected class labels
expected_classes = {1, 2, 3, 4}
actual_classes = set(df[target_col].unique())

if actual_classes != expected_classes:
    raise ValueError(
        f"Unexpected target classes: {actual_classes}. "
        f"Expected: {expected_classes}"
    )

print("Target classes validated:", sorted(actual_classes))

# --------------------------------------------------
# 3. Create environmental zero flags
# --------------------------------------------------

print("\n[3] ENVIRONMENTAL ZERO HANDLING")

df["temperature_zero_flag"] = (
    df[temperature_col] == 0
).astype(int)

df["humidity_zero_flag"] = (
    df[humidity_col] == 0
).astype(int)

temperature_zero_count = int(
    df["temperature_zero_flag"].sum()
)

humidity_zero_count = int(
    df["humidity_zero_flag"].sum()
)

print("Temperature zero readings:", temperature_zero_count)
print("Humidity zero readings:", humidity_zero_count)

# Treat these two environmental zero readings as missing
df.loc[df[temperature_col] == 0, temperature_col] = np.nan
df.loc[df[humidity_col] == 0, humidity_col] = np.nan

# --------------------------------------------------
# 4. Identify sensor features
# --------------------------------------------------

print("\n[4] FEATURE SELECTION")

excluded_columns = {
    "sl no",
    "minutes",
    "class",
    "tvc"
}

# Keep the environmental zero flags as additional
# data-quality indicators.
flag_features = [
    "temperature_zero_flag",
    "humidity_zero_flag"
]

sensor_features = [
    col for col in df.columns
    if col.lower().startswith("mq-")
]

environment_features = [
    temperature_col,
    humidity_col
]

feature_columns = (
    environment_features
    + sensor_features
    + flag_features
)

# Confirm no leakage columns are included
for col in feature_columns:
    if col.lower() in excluded_columns:
        raise ValueError(f"Leakage column detected: {col}")

print("Environmental features:", environment_features)
print("MQ sensor features:", sensor_features)
print("Data-quality flags:", flag_features)
print("Total model features:", len(feature_columns))

# --------------------------------------------------
# 5. Build feature matrix and target
# --------------------------------------------------

X = df[feature_columns].copy()
y = df[target_col].astype(int).copy()

# Reject non-finite sensor values
X = X.replace([np.inf, -np.inf], np.nan)

# --------------------------------------------------
# 6. Stratified train/test split
# --------------------------------------------------

print("\n[5] STRATIFIED TRAIN/TEST SPLIT")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

print("\nTraining class distribution:")
print(y_train.value_counts().sort_index())

print("\nTesting class distribution:")
print(y_test.value_counts().sort_index())

# --------------------------------------------------
# 7. Imputation
# --------------------------------------------------

print("\n[6] MISSING VALUE IMPUTATION")

# Fit only on training data to prevent leakage
imputer = SimpleImputer(strategy="median")

X_train_array = imputer.fit_transform(X_train)
X_test_array = imputer.transform(X_test)

X_train_clean = pd.DataFrame(
    X_train_array,
    columns=feature_columns,
    index=X_train.index
)

X_test_clean = pd.DataFrame(
    X_test_array,
    columns=feature_columns,
    index=X_test.index
)

print("Training missing values after imputation:",
      int(X_train_clean.isna().sum().sum()))

print("Testing missing values after imputation:",
      int(X_test_clean.isna().sum().sum()))

# --------------------------------------------------
# 8. Save clean datasets
# --------------------------------------------------

print("\n[7] SAVING PREPROCESSED DATA")

train_output = X_train_clean.copy()
train_output["class"] = y_train

test_output = X_test_clean.copy()
test_output["class"] = y_test

train_path = OUTPUT_DIR / "beef_train.csv"
test_path = OUTPUT_DIR / "beef_test.csv"

train_output.to_csv(train_path, index=False)
test_output.to_csv(test_path, index=False)

# Save feature names
with open(
    OUTPUT_DIR / "beef_feature_columns.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(feature_columns, file, indent=4)

# Save training medians
imputation_values = {
    col: float(value)
    for col, value in zip(
        feature_columns,
        imputer.statistics_
    )
}

with open(
    OUTPUT_DIR / "beef_imputation_values.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(imputation_values, file, indent=4)

# --------------------------------------------------
# 9. Save preprocessing report
# --------------------------------------------------

report_path = OUTPUT_DIR / "beef_preprocessing_report.txt"

with open(report_path, "w", encoding="utf-8") as file:

    file.write("BEEF FRESHNESS PREPROCESSING REPORT\n")
    file.write("=" * 65 + "\n\n")

    file.write(f"Original records: {len(df)}\n")
    file.write(f"Training records: {len(X_train_clean)}\n")
    file.write(f"Testing records: {len(X_test_clean)}\n")

    file.write(f"Original features: {len(feature_columns)}\n\n")

    file.write("FEATURES USED:\n")
    for col in feature_columns:
        file.write(f"- {col}\n")

    file.write("\nEXCLUDED COLUMNS:\n")
    file.write("- sl no\n")
    file.write("- minutes\n")
    file.write("- class (target)\n")
    file.write("- tvc (target leakage prevention)\n")

    file.write("\nZERO HANDLING:\n")
    file.write(f"Temperature zeros flagged: {temperature_zero_count}\n")
    file.write(f"Humidity zeros flagged: {humidity_zero_count}\n")
    file.write("MQ zero readings preserved without replacement.\n")

    file.write("\nIMPUTATION:\n")
    file.write("Median imputation fitted on training data only.\n")

    file.write("\nSPLIT:\n")
    file.write("80% training, 20% testing.\n")
    file.write("Stratified split, random_state=42.\n")

    file.write(
        "\nThis is a beef freshness experiment, "
        "not fungal-risk classification.\n"
    )

print("\n[8] COMPLETED")
print("-" * 70)

print("Saved files:")
for path in [
    train_path,
    test_path,
    OUTPUT_DIR / "beef_feature_columns.json",
    OUTPUT_DIR / "beef_imputation_values.json",
    report_path
]:
    print(path)

print("\nSTEP 15 COMPLETED SUCCESSFULLY.")
