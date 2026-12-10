
"""
IoT-FUNGAL: Warehouse Sensor Feature Engineering
-------------------------------------------------
Prepares sensor features for unsupervised anomaly detection.

Nodes:
    NODE_01
    NODE_02
    NODE_03

Preserves node identity and calculates node-specific
sensor changes and rolling environmental baselines.
"""

import pandas as pd
import numpy as np
import json

from pathlib import Path


# =================================================
# 1. PROJECT PATHS
# =================================================

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "data" / "preprocessed"
    / "warehouse_sensor_cleaned.csv"
)

OUTPUT_DIR = BASE_DIR / "data" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "warehouse_sensor_features.csv"

REPORT_FILE = OUTPUT_DIR / "feature_engineering_report.json"


# =================================================
# 2. CONFIGURATION
# =================================================

SENSOR_COLUMNS = [
    "temperature",
    "humidity",
    "mq135_raw"
]

IDENTITY_COLUMNS = [
    "node_id",
    "blynk_node_id"
]

ROLLING_WINDOW = 3

EXPECTED_NODES = [
    "NODE_01",
    "NODE_02",
    "NODE_03"
]


# =================================================
# 3. LOAD DATASET
# =================================================

def load_dataset():

    print("\n[1] LOADING CLEANED DATASET")
    print("-" * 55)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    df = df.dropna(
        subset=["timestamp", "node_id", *SENSOR_COLUMNS]
    ).copy()

    df = df.sort_values(
        ["node_id", "timestamp"]
    ).reset_index(drop=True)

    print("Dataset loaded successfully.")
    print("Records:", len(df))
    print("Nodes:", df["node_id"].nunique())

    return df


# =================================================
# 4. VALIDATE NODE IDENTITY
# =================================================

def validate_node_identity(df):

    print("\n[2] NODE IDENTITY VALIDATION")
    print("-" * 55)

    detected_nodes = sorted(df["node_id"].unique())

    print("Detected nodes:", detected_nodes)

    for node in EXPECTED_NODES:

        count = int(
            (df["node_id"] == node).sum()
        )

        print(f"{node}: {count} readings")

    if not set(detected_nodes).issubset(
        set(EXPECTED_NODES)
    ):
        raise ValueError("Unexpected node detected.")

    mismatch = (
        df["node_id"] != df["blynk_node_id"]
    ).sum()

    print("Node identity mismatches:", mismatch)

    if mismatch > 0:
        raise ValueError(
            "Dataset node IDs do not match Blynk node IDs."
        )

    return df


# =================================================
# 5. SENSOR CHANGE FEATURES
# =================================================

def calculate_sensor_deltas(df):

    print("\n[3] CALCULATING SENSOR DELTAS")
    print("-" * 55)

    for column in SENSOR_COLUMNS:

        delta_column = f"{column}_delta"

        df[delta_column] = (
            df.groupby("node_id")[column]
            .diff()
            .fillna(0)
        )

        print(
            f"Created feature: {delta_column}"
        )

    return df


# =================================================
# 6. ROLLING STATISTICS
# =================================================

def calculate_rolling_features(df):

    print("\n[4] CALCULATING ROLLING STATISTICS")
    print("-" * 55)

    for column in SENSOR_COLUMNS:

        mean_column = f"{column}_rolling_mean"

        std_column = f"{column}_rolling_std"

        # Use only previous readings.
        # Each node has its own independent baseline.

        previous_values = df.groupby(
            "node_id"
        )[column].shift(1)

        rolling_mean = previous_values.groupby(
            df["node_id"]
        ).transform(
            lambda s: s.rolling(
                window=ROLLING_WINDOW,
                min_periods=1
            ).mean()
        )

        rolling_std = previous_values.groupby(
            df["node_id"]
        ).transform(
            lambda s: s.rolling(
                window=ROLLING_WINDOW,
                min_periods=2
            ).std()
        )

        # For the first observation, use its own value
        # as the initial baseline.
        df[mean_column] = rolling_mean.fillna(
            df[column]
        )

        # Insufficient previous readings produce zero
        # historical variability.
        df[std_column] = rolling_std.fillna(0)

        print(f"Created feature: {mean_column}")
        print(f"Created feature: {std_column}")

    return df


# =================================================
# 7. FEATURE LIST
# =================================================

def get_feature_columns():

    features = []

    # Original sensor measurements
    features.extend(SENSOR_COLUMNS)

    # Changes between consecutive readings
    features.extend([
        f"{column}_delta"
        for column in SENSOR_COLUMNS
    ])

    # Historical rolling averages
    features.extend([
        f"{column}_rolling_mean"
        for column in SENSOR_COLUMNS
    ])

    # Historical rolling variability
    features.extend([
        f"{column}_rolling_std"
        for column in SENSOR_COLUMNS
    ])

    return features


# =================================================
# 8. FEATURE QUALITY CHECK
# =================================================

def check_feature_quality(df, feature_columns):

    print("\n[5] FEATURE QUALITY CHECK")
    print("-" * 55)

    missing_values = df[
        feature_columns
    ].isnull().sum()

    print("Missing feature values:")
    print(missing_values)

    if missing_values.sum() > 0:
        raise ValueError(
            "Missing values found in engineered features."
        )

    infinite_values = np.isinf(
        df[feature_columns].to_numpy()
    ).sum()

    print("\nInfinite values:", infinite_values)

    if infinite_values > 0:
        raise ValueError(
            "Infinite values found in features."
        )

    zero_variance = df[
        feature_columns
    ].columns[
        df[feature_columns].nunique() <= 1
    ].tolist()

    print("\nZero-variance features:")
    print(zero_variance)

    print(
        "\nFeature quality validation completed."
    )

    return zero_variance


# =================================================
# 9. SAVE FEATURE DATASET
# =================================================

def save_features(df, feature_columns):

    print("\n[6] SAVING ENGINEERED DATASET")
    print("-" * 55)

    # Preserve identity, timestamp and original voltage.
    output_columns = [
        "timestamp",
        *IDENTITY_COLUMNS,
        *SENSOR_COLUMNS,
        "mq135_voltage",
        *[
            column for column in feature_columns
            if column not in SENSOR_COLUMNS
        ]
    ]

    output_df = df[output_columns].copy()

    output_df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Feature dataset saved.")
    print("Location:", OUTPUT_FILE)

    return output_df


# =================================================
# 10. GENERATE REPORT
# =================================================

def generate_report(
    df,
    output_df,
    feature_columns,
    zero_variance
):

    print("\n[7] FEATURE ENGINEERING REPORT")
    print("-" * 55)

    node_distribution = {
        str(node): int(count)
        for node, count in
        df["node_id"].value_counts().items()
    }

    report = {

        "project": "IoT-Fungal Warehouse Monitoring",

        "task": "Unsupervised Anomaly Detection",

        "total_records": int(len(output_df)),

        "number_of_nodes": int(
            output_df["node_id"].nunique()
        ),

        "node_distribution": node_distribution,

        "original_sensor_features": SENSOR_COLUMNS,

        "engineered_features": feature_columns,

        "total_model_features": len(feature_columns),

        "rolling_window": ROLLING_WINDOW,

        "rolling_method": "Previous readings only",

        "node_specific_processing": True,

        "identity_preserved": IDENTITY_COLUMNS,

        "mq135_voltage_used_as_model_feature": False,

        "zero_variance_features": zero_variance,

        "missing_feature_values": int(
            output_df[feature_columns].isnull().sum().sum()
        ),

        "feature_scaling": "Not applied",

        "model_training": "Not performed"

    }

    with open(REPORT_FILE, "w") as file:

        json.dump(report, file, indent=4)

    print("Total records:", len(output_df))

    print(
        "Total model features:",
        len(feature_columns)
    )

    print("Zero-variance features:", len(zero_variance))

    print("\nNode distribution:")

    print(
        output_df["node_id"].value_counts().sort_index()
    )

    print("\nReport saved:", REPORT_FILE)


# =================================================
# 11. MAIN
# =================================================

def main():

    print("\n" + "=" * 60)

    print("       IoT-FUNGAL FEATURE ENGINEERING")

    print("=" * 60)

    df = load_dataset()

    df = validate_node_identity(df)

    df = calculate_sensor_deltas(df)

    df = calculate_rolling_features(df)

    feature_columns = get_feature_columns()

    zero_variance = check_feature_quality(
        df,
        feature_columns
    )

    output_df = save_features(
        df,
        feature_columns
    )

    generate_report(
        df,
        output_df,
        feature_columns,
        zero_variance
    )

    print("\n" + "=" * 60)

    print("FEATURE ENGINEERING COMPLETED SUCCESSFULLY!")

    print("=" * 60)


if __name__ == "__main__":
    main()
