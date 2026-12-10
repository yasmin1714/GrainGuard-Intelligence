
"""
IoT-FUNGAL: Warehouse Sensor Dataset Preprocessing
--------------------------------------------------
Cleans and prepares readings from three ESP32 warehouse nodes.
Preserves node identity and original sensor measurements.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import json

# -------------------------------------------------
# 1. PROJECT PATHS
# -------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = BASE_DIR / "data" / "warehouse_sensor_data.csv"

OUTPUT_DIR = BASE_DIR / "data" / "preprocessed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "warehouse_sensor_cleaned.csv"
REPORT_FILE = OUTPUT_DIR / "preprocessing_report.json"

# -------------------------------------------------
# 2. EXPECTED COLUMNS
# -------------------------------------------------

REQUIRED_COLUMNS = [
    "timestamp",
    "node_id",
    "temperature",
    "humidity",
    "mq135_raw",
    "mq135_voltage",
    "blynk_node_id"
]

NUMERIC_COLUMNS = [
    "temperature",
    "humidity",
    "mq135_raw",
    "mq135_voltage"
]

# Sensor validation limits
VALID_RANGES = {
    "temperature": (-10, 80),
    "humidity": (0, 100),
    "mq135_raw": (0, 4095),
    "mq135_voltage": (0, 3.3)
}

EXPECTED_NODES = ["NODE_01", "NODE_02", "NODE_03"]


# -------------------------------------------------
# 3. LOAD DATASET
# -------------------------------------------------

def load_dataset():

    print("\n[1] LOADING DATASET")
    print("-" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    print("Dataset loaded successfully.")
    print("Original records:", len(df))
    print("Columns:", list(df.columns))

    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    return df


# -------------------------------------------------
# 4. HANDLE MISSING VALUES
# -------------------------------------------------

def handle_missing_values(df):

    print("\n[2] MISSING VALUE HANDLING")
    print("-" * 55)

    missing_before = df.isnull().sum().to_dict()

    print("Missing values before processing:")
    print(df.isnull().sum())

    # Remove rows with missing essential information.
    essential_columns = [
        "timestamp",
        "node_id",
        *NUMERIC_COLUMNS
    ]

    df = df.dropna(subset=essential_columns).copy()

    print("\nMissing rows removed:", 
          sum(missing_before.values()) - df.isnull().sum().sum()
          if df.isnull().sum().sum() == 0 else "See report")

    return df, missing_before


# -------------------------------------------------
# 5. CONVERT DATA TYPES
# -------------------------------------------------

def convert_data_types(df):

    print("\n[3] DATA TYPE CONVERSION")
    print("-" * 55)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    for col in NUMERIC_COLUMNS:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df["node_id"] = df["node_id"].astype(str).str.strip()
    df["blynk_node_id"] = (
        df["blynk_node_id"].astype(str).str.strip()
    )

    # Remove rows with conversion failures.
    df = df.dropna(
        subset=["timestamp", "node_id", *NUMERIC_COLUMNS]
    ).copy()

    print("Data types converted successfully.")

    return df


# -------------------------------------------------
# 6. REMOVE DUPLICATE RECORDS
# -------------------------------------------------

def remove_duplicates(df):

    print("\n[4] DUPLICATE REMOVAL")
    print("-" * 55)

    before = len(df)

    df = df.drop_duplicates(
        subset=["timestamp", "node_id"],
        keep="last"
    ).copy()

    removed = before - len(df)

    print("Duplicates removed:", removed)
    print("Remaining records:", len(df))

    return df, removed


# -------------------------------------------------
# 7. VALIDATE SENSOR READINGS
# -------------------------------------------------

def validate_sensor_data(df):

    print("\n[5] SENSOR VALUE VALIDATION")
    print("-" * 55)

    invalid_counts = {}

    for column, (minimum, maximum) in VALID_RANGES.items():

        invalid_mask = ~df[column].between(
            minimum, maximum
        )

        invalid_counts[column] = int(invalid_mask.sum())

        print(
            f"{column}: {invalid_counts[column]} invalid readings"
        )

        df.loc[invalid_mask, column] = np.nan

    # Do not invent sensor measurements through imputation.
    before = len(df)

    df = df.dropna(
        subset=NUMERIC_COLUMNS
    ).copy()

    print("Invalid records removed:", before - len(df))

    return df, invalid_counts


# -------------------------------------------------
# 8. PRESERVE NODE IDENTITY
# -------------------------------------------------

def validate_nodes(df):

    print("\n[6] NODE IDENTITY CHECK")
    print("-" * 55)

    actual_nodes = sorted(df["node_id"].unique())

    print("Detected nodes:", actual_nodes)

    for node in EXPECTED_NODES:

        count = int((df["node_id"] == node).sum())

        print(f"{node}: {count} readings")

    unknown_nodes = [
        node for node in actual_nodes
        if node not in EXPECTED_NODES
    ]

    if unknown_nodes:
        raise ValueError(
            f"Unexpected node IDs: {unknown_nodes}"
        )

    # Check whether the Blynk and dataset node IDs match.
    mismatch_count = int(
        (df["node_id"] != df["blynk_node_id"]).sum()
    )

    print("Node ID mismatches:", mismatch_count)

    return df


# -------------------------------------------------
# 9. SORT DATA CHRONOLOGICALLY
# -------------------------------------------------

def sort_dataset(df):

    print("\n[7] CHRONOLOGICAL SORTING")
    print("-" * 55)

    df = df.sort_values(
        by=["timestamp", "node_id"]
    ).reset_index(drop=True)

    print("Dataset sorted successfully.")

    return df


# -------------------------------------------------
# 10. GENERATE PREPROCESSING REPORT
# -------------------------------------------------

def generate_report(
    df,
    original_count,
    missing_before,
    duplicates_removed,
    invalid_counts
):

    print("\n[8] PREPROCESSING SUMMARY")
    print("-" * 55)

    node_distribution = {
        str(node): int(count)
        for node, count in
        df["node_id"].value_counts().items()
    }

    report = {
        "project": "IoT-Fungal Warehouse Monitoring",

        "original_records": int(original_count),

        "final_records": int(len(df)),

        "removed_records": int(original_count - len(df)),

        "missing_values_before": {
            str(k): int(v)
            for k, v in missing_before.items()
        },

        "duplicates_removed": int(duplicates_removed),

        "invalid_sensor_readings": invalid_counts,

        "number_of_nodes": int(df["node_id"].nunique()),

        "node_distribution": node_distribution,

        "sensor_columns": NUMERIC_COLUMNS,

        "preserved_identity_columns": [
            "node_id",
            "blynk_node_id"
        ],

        "feature_scaling": "Not applied",

        "timestamp_timezone": "UTC"
    }

    with open(REPORT_FILE, "w") as file:

        json.dump(report, file, indent=4)

    print("Original records:", original_count)
    print("Final records:", len(df))
    print("Removed records:", original_count - len(df))
    print("Nodes:", df["node_id"].nunique())

    print("\nNode distribution:")
    print(df["node_id"].value_counts().sort_index())

    print("\nReport saved:", REPORT_FILE)


# -------------------------------------------------
# 11. SAVE CLEANED DATASET
# -------------------------------------------------

def save_dataset(df):

    print("\n[9] SAVING CLEANED DATASET")
    print("-" * 55)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Cleaned dataset saved successfully!")
    print("Location:", OUTPUT_FILE)


# -------------------------------------------------
# 12. MAIN EXECUTION
# -------------------------------------------------

def main():

    print("\n" + "=" * 60)
    print("       IoT-FUNGAL DATASET PREPROCESSING")
    print("=" * 60)

    df = load_dataset()

    original_count = len(df)

    df, missing_before = handle_missing_values(df)

    df = convert_data_types(df)

    df, duplicates_removed = remove_duplicates(df)

    df, invalid_counts = validate_sensor_data(df)

    df = validate_nodes(df)

    df = sort_dataset(df)

    generate_report(
        df,
        original_count,
        missing_before,
        duplicates_removed,
        invalid_counts
    )

    save_dataset(df)

    print("\n" + "=" * 60)
    print("DATASET PREPROCESSING COMPLETED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    main()
