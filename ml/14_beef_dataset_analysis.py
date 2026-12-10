
"""
Step 14: Beef E-nose Dataset Analysis
IoT-Fungal Project

Purpose:
- Inspect dataset structure and sensor columns.
- Analyze missing values, duplicate rows and zero readings.
- Examine class distribution.
- Identify potential target leakage.
- Save an initial dataset analysis report.

This is a separate beef freshness experiment.
It is NOT a fungal-risk classification experiment.
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "beef_enose" / "beef_quality_4classes.csv"
OUTPUT_DIR = ROOT / "data" / "beef_experiment"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("STEP 14: BEEF E-NOSE DATASET ANALYSIS")
print("=" * 65)

# --------------------------------------------------
# 1. Load dataset
# --------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Place beef_quality_4classes.csv in "
        "data/raw/beef_enose/"
    )

df = pd.read_csv(DATA_PATH)

# Normalize column names
df.columns = df.columns.astype(str).str.strip()

# Case-insensitive column lookup
column_lookup = {
    col.lower(): col
    for col in df.columns
}

print("\nNormalized column names:")
print(df.columns.tolist())

print("\n[1] DATASET OVERVIEW")
print("-" * 65)

print("Dataset shape:", df.shape)
print("Number of records:", len(df))
print("Number of columns:", len(df.columns))

print("\nColumn names:")
for column in df.columns:
    print(" -", column)

# --------------------------------------------------
# 2. Data types
# --------------------------------------------------

print("\n[2] DATA TYPES")
print("-" * 65)

print(df.dtypes)

# --------------------------------------------------
# 3. Missing values
# --------------------------------------------------

print("\n[3] MISSING VALUE ANALYSIS")
print("-" * 65)

missing = df.isnull().sum()

missing_report = pd.DataFrame({
    "column": missing.index,
    "missing_count": missing.values,
    "missing_percentage": (
        missing.values / len(df) * 100
    ).round(2)
})

print(missing_report.to_string(index=False))

missing_report.to_csv(
    OUTPUT_DIR / "missing_values.csv",
    index=False
)

# --------------------------------------------------
# 4. Duplicate records
# --------------------------------------------------

print("\n[4] DUPLICATE ANALYSIS")
print("-" * 65)

duplicate_count = df.duplicated().sum()

print("Duplicate rows:", duplicate_count)

# --------------------------------------------------
# 5. Target analysis
# --------------------------------------------------

print("\n[5] FRESHNESS CLASS DISTRIBUTION")
print("-" * 65)

target_column = column_lookup.get("class")

if target_column is None:
    raise ValueError(
        f"Target column not found. Available columns: {df.columns.tolist()}"
    )

class_counts = (
    df[target_column]
    .value_counts(dropna=False)
    .sort_index()
)

class_report = pd.DataFrame({
    "class": class_counts.index.astype(str),
    "record_count": class_counts.values,
    "percentage": (
        class_counts.values / len(df) * 100
    ).round(2)
})

print(class_report.to_string(index=False))

class_report.to_csv(
    OUTPUT_DIR / "class_distribution.csv",
    index=False
)

# --------------------------------------------------
# 6. Sensor feature inspection
# --------------------------------------------------

print("\n[6] NUMERIC FEATURE STATISTICS")
print("-" * 65)

numeric_df = df.select_dtypes(include=np.number)

statistics = numeric_df.describe().T

print(statistics.to_string())

statistics.to_csv(
    OUTPUT_DIR / "numeric_feature_statistics.csv"
)

# --------------------------------------------------
# 7. Zero-value analysis
# --------------------------------------------------

print("\n[7] ZERO VALUE ANALYSIS")
print("-" * 65)

zero_counts = (numeric_df == 0).sum()

zero_report = pd.DataFrame({
    "column": zero_counts.index,
    "zero_count": zero_counts.values,
    "zero_percentage": (
        zero_counts.values / len(df) * 100
    ).round(2)
})

zero_report = zero_report[
    zero_report["zero_count"] > 0
].sort_values(
    by="zero_count",
    ascending=False
)

if zero_report.empty:
    print("No zero values found.")
else:
    print(zero_report.to_string(index=False))

zero_report.to_csv(
    OUTPUT_DIR / "zero_value_analysis.csv",
    index=False
)

# --------------------------------------------------
# 8. Target leakage inspection
# --------------------------------------------------

tvc_column = column_lookup.get("tvc")

print("\n[8] TARGET LEAKAGE CHECK")
print("-" * 65)

print("Target column:", target_column)

if tvc_column is not None:
    print(f"TVC column detected: {tvc_column}")
    print("TVC must be excluded from model inputs.")

excluded_columns = [target_column]

if tvc_column is not None:
    excluded_columns.append(tvc_column)

print("Excluded columns:", excluded_columns)

# --------------------------------------------------
# 9. Sensor feature candidates
# --------------------------------------------------

print("\n[9] POTENTIAL SENSOR FEATURES")
print("-" * 65)

sensor_keywords = [
    "mq", "esp32", "dht", "sensor",
    "temperature", "humidity"
]

candidate_features = [
    col for col in df.columns
    if any(
        keyword in col.lower()
        for keyword in sensor_keywords
    )
]

print("Potential sensor columns:")
for col in candidate_features:
    print(" -", col)

# --------------------------------------------------
# 10. Save summary
# --------------------------------------------------

summary_path = OUTPUT_DIR / "beef_dataset_analysis.txt"

with open(summary_path, "w", encoding="utf-8") as file:

    file.write("BEEF E-NOSE DATASET ANALYSIS\n")
    file.write("=" * 60 + "\n\n")

    file.write(f"Records: {len(df)}\n")
    file.write(f"Columns: {len(df.columns)}\n")
    file.write(f"Duplicate rows: {duplicate_count}\n\n")

    file.write("CLASS DISTRIBUTION\n")
    file.write(class_report.to_string(index=False))
    file.write("\n\n")

    file.write("MISSING VALUES\n")
    file.write(missing_report.to_string(index=False))
    file.write("\n\n")

    file.write("POTENTIAL SENSOR FEATURES\n")
    file.write("\n".join(candidate_features))
    file.write("\n\n")

    file.write("TARGET LEAKAGE PRECAUTION\n")
    file.write(
        "Exclude class and TVC from model inputs. "
        "TVC is related to the class definition.\n"
    )

    file.write(
        "\nThis dataset is used for beef freshness "
        "classification, not fungal-risk estimation.\n"
    )

print("\n[10] OUTPUTS SAVED")
print("-" * 65)

for path in OUTPUT_DIR.iterdir():
    if path.is_file():
        print(path.relative_to(ROOT))

print("\nSTEP 14 COMPLETED SUCCESSFULLY.")
