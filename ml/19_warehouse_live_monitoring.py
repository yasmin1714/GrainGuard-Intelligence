
"""
STEP 19: REAL ESP32 WAREHOUSE DATA INTEGRATION

Purpose:
- Validate real ESP32 warehouse sensor readings.
- Monitor the three sensor nodes independently.
- Calculate collection intervals and data-quality indicators.
- Export clean data and node-health summaries.

This script does NOT:
- Predict fungal contamination.
- Apply the beef freshness model to warehouse readings.
- Apply the synthetic MQ135 scale to physical MQ135 readings.
- Declare a node faulty merely because readings are constant.
"""

import os
import json
import pandas as pd
import numpy as np
from datetime import datetime, timezone


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR,
    "data",
    "raw",
    "warehouse_sensor_data.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "warehouse_monitoring"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLEAN_PATH = os.path.join(
    OUTPUT_DIR,
    "warehouse_cleaned_data.csv"
)

QUALITY_PATH = os.path.join(
    OUTPUT_DIR,
    "warehouse_data_quality.csv"
)

NODE_REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "node_health_summary.csv"
)

REPORT_PATH = os.path.join(
    OUTPUT_DIR,
    "step19_monitoring_report.txt"
)

JSON_PATH = os.path.join(
    OUTPUT_DIR,
    "step19_monitoring_metadata.json"
)


# ============================================================
# 2. CONFIGURATION
# ============================================================

EXPECTED_NODES = [
    "NODE_01",
    "NODE_02",
    "NODE_03"
]

SENSOR_COLUMNS = [
    "temperature",
    "humidity",
    "mq135_raw",
    "mq135_voltage"
]

MIN_READINGS_FOR_MONITORING = 20

EXPECTED_INTERVAL_SECONDS = 60

# Broad validity checks, not fungal-risk thresholds.
VALID_RANGES = {
    "temperature": (-10, 60),
    "humidity": (0, 100),
    "mq135_raw": (0, 4095),
    "mq135_voltage": (0, 3.3)
}


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\n" + "=" * 70)
print("STEP 19: REAL ESP32 WAREHOUSE MONITORING")
print("=" * 70)

if not os.path.exists(INPUT_PATH):
    raise FileNotFoundError(
        f"Warehouse dataset not found: {INPUT_PATH}"
    )

df = pd.read_csv(INPUT_PATH)

print("\nOriginal records:", len(df))
print("Original columns:", df.columns.tolist())


# ============================================================
# 4. NORMALIZE COLUMNS
# ============================================================

df.columns = (
    df.columns
    .astype(str)
    .str.strip()
    .str.lower()
)

required_columns = [
    "timestamp",
    "node_id",
    *SENSOR_COLUMNS
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

# Preserve optional Blynk identity.
if "blynk_node_id" not in df.columns:
    df["blynk_node_id"] = ""


# ============================================================
# 5. DATA TYPE CONVERSION
# ============================================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"],
    errors="coerce",
    utc=True
)

df["node_id"] = (
    df["node_id"]
    .astype("string")
    .str.strip()
)

for col in SENSOR_COLUMNS:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df["blynk_node_id"] = (
    df["blynk_node_id"]
    .fillna("")
    .astype(str)
)


# ============================================================
# 6. INITIAL DATA QUALITY CHECKS
# ============================================================

quality = pd.DataFrame(index=df.index)

quality["missing_timestamp"] = (
    df["timestamp"].isna()
)

quality["missing_node_id"] = (
    df["node_id"].isna()
    | df["node_id"].eq("")
)

quality["missing_sensor_count"] = (
    df[SENSOR_COLUMNS].isna().sum(axis=1)
)

quality["invalid_sensor_count"] = 0

for col, (minimum, maximum) in VALID_RANGES.items():

    invalid = (
        df[col].notna()
        & (
            (df[col] < minimum)
            | (df[col] > maximum)
        )
    )

    quality["invalid_sensor_count"] += (
        invalid.astype(int)
    )

    quality[f"{col}_out_of_range"] = invalid

# Duplicate node + timestamp records.
quality["duplicate_node_timestamp"] = (
    df.duplicated(
        subset=["node_id", "timestamp"],
        keep="first"
    )
)

quality["has_quality_issue"] = (
    quality["missing_timestamp"]
    | quality["missing_node_id"]
    | (quality["missing_sensor_count"] > 0)
    | (quality["invalid_sensor_count"] > 0)
    | quality["duplicate_node_timestamp"]
)


# ============================================================
# 7. SAVE ROW-LEVEL QUALITY REPORT
# ============================================================

quality_output = pd.concat(
    [
        df[
            [
                "timestamp",
                "node_id",
                *SENSOR_COLUMNS
            ]
        ],
        quality
    ],
    axis=1
)

quality_output.to_csv(
    QUALITY_PATH,
    index=False
)

print("\nData quality report saved:", QUALITY_PATH)


# ============================================================
# 8. CLEAN DATA
# ============================================================

# Remove rows without valid identity or timestamp.
clean_df = df.dropna(
    subset=["timestamp", "node_id"]
).copy()

clean_df = clean_df[
    clean_df["node_id"] != ""
].copy()

# Remove duplicate node/timestamp records.
clean_df = clean_df.drop_duplicates(
    subset=["node_id", "timestamp"],
    keep="first"
)

# Remove physically out-of-range sensor readings.
for col, (minimum, maximum) in VALID_RANGES.items():

    clean_df.loc[
        (clean_df[col] < minimum)
        | (clean_df[col] > maximum),
        col
    ] = np.nan

clean_df = clean_df.sort_values(
    ["node_id", "timestamp"]
).reset_index(drop=True)

clean_df.to_csv(
    CLEAN_PATH,
    index=False
)

print("Clean records:", len(clean_df))
print("Clean dataset saved:", CLEAN_PATH)


# ============================================================
# 9. NODE-WISE MONITORING
# ============================================================

node_results = []

for node in EXPECTED_NODES:

    node_df = clean_df[
        clean_df["node_id"] == node
    ].copy()

    node_df = node_df.sort_values("timestamp")

    record_count = len(node_df)

    result = {
        "node_id": node,
        "records": record_count,
        "temperature_unique": 0,
        "humidity_unique": 0,
        "mq135_raw_unique": 0,
        "mq135_voltage_unique": 0,
        "missing_sensor_values": 0,
        "duplicate_records": 0,
        "median_interval_seconds": None,
        "maximum_gap_seconds": None,
        "gaps_over_2min": 0,
        "collection_status": "INSUFFICIENT_DATA",
        "variation_status": "NOT_EVALUATED"
    }

    if record_count == 0:
        node_results.append(result)
        continue

    # Sensor variation.
    for col in SENSOR_COLUMNS:

        result[f"{col}_unique"] = int(
            node_df[col].nunique(dropna=True)
        )

    result["missing_sensor_values"] = int(
        node_df[SENSOR_COLUMNS].isna().sum().sum()
    )

    result["duplicate_records"] = int(
        node_df.duplicated(
            subset=["timestamp"],
            keep="first"
        ).sum()
    )

    # Collection intervals.
    timestamps = (
        node_df["timestamp"]
        .dropna()
        .sort_values()
    )

    intervals = (
        timestamps.diff()
        .dt.total_seconds()
        .dropna()
    )

    if len(intervals) > 0:

        result["median_interval_seconds"] = round(
            float(intervals.median()),
            2
        )

        result["maximum_gap_seconds"] = round(
            float(intervals.max()),
            2
        )

        result["gaps_over_2min"] = int(
            (intervals > 120).sum()
        )

    # Determine whether readings vary.
    original_sensor_features = [
        "temperature",
        "humidity",
        "mq135_raw"
    ]

    varying_features = [
        col for col in original_sensor_features
        if node_df[col].nunique(dropna=True) > 1
    ]

    if len(varying_features) == 0:
        result["variation_status"] = (
            "NO_VARIATION_OBSERVED"
        )
    else:
        result["variation_status"] = (
            "VARIATION_OBSERVED"
        )

    # Data sufficiency.
    if record_count < MIN_READINGS_FOR_MONITORING:

        result["collection_status"] = (
            "INSUFFICIENT_DATA"
        )

    elif result["missing_sensor_values"] > 0:

        result["collection_status"] = (
            "CHECK_MISSING_READINGS"
        )

    else:

        result["collection_status"] = (
            "MONITORING_DATA_AVAILABLE"
        )

    node_results.append(result)


# ============================================================
# 10. SAVE NODE HEALTH SUMMARY
# ============================================================

node_report = pd.DataFrame(node_results)

node_report.to_csv(
    NODE_REPORT_PATH,
    index=False
)

print("\n" + "=" * 70)
print("NODE HEALTH SUMMARY")
print("=" * 70)

print(
    node_report[
        [
            "node_id",
            "records",
            "collection_status",
            "variation_status",
            "median_interval_seconds",
            "maximum_gap_seconds"
        ]
    ].to_string(index=False)
)

print("\nNode report saved:", NODE_REPORT_PATH)


# ============================================================
# 11. PROJECT SUMMARY
# ============================================================

total_records = len(df)
clean_records = len(clean_df)

total_missing = int(
    quality["missing_sensor_count"].sum()
)

total_invalid = int(
    quality["invalid_sensor_count"].sum()
)

total_duplicates = int(
    quality["duplicate_node_timestamp"].sum()
)

summary = {
    "project": "IoT-Fungal Warehouse Monitoring",
    "generated_at": datetime.now(
        timezone.utc
    ).isoformat(),
    "input_records": int(total_records),
    "clean_records": int(clean_records),
    "removed_records": int(
        total_records - clean_records
    ),
    "number_of_nodes": len(EXPECTED_NODES),
    "expected_interval_seconds": EXPECTED_INTERVAL_SECONDS,
    "minimum_readings_required": MIN_READINGS_FOR_MONITORING,
    "missing_sensor_values": total_missing,
    "invalid_sensor_values": total_invalid,
    "duplicate_node_timestamp_records": total_duplicates,
    "node_status": node_results,
    "fungal_prediction_performed": False,
    "mq135_calibration_performed": False,
    "interpretation": (
        "This pipeline monitors real ESP32 data quality and "
        "node-level collection. It does not diagnose fungal growth."
    )
}

with open(
    JSON_PATH,
    "w",
    encoding="utf-8"
) as file:

    json.dump(
        summary,
        file,
        indent=4,
        default=str
    )


# ============================================================
# 12. TEXT REPORT
# ============================================================

with open(
    REPORT_PATH,
    "w",
    encoding="utf-8"
) as file:

    file.write(
        "IOT-FUNGAL - STEP 19 WAREHOUSE MONITORING REPORT\n"
    )

    file.write("=" * 70 + "\n\n")

    file.write(f"Input records: {total_records}\n")
    file.write(f"Clean records: {clean_records}\n")
    file.write(
        f"Removed records: {total_records - clean_records}\n"
    )

    file.write(
        f"Missing sensor values: {total_missing}\n"
    )

    file.write(
        f"Invalid sensor values: {total_invalid}\n"
    )

    file.write(
        f"Duplicate node/timestamp records: {total_duplicates}\n\n"
    )

    file.write("NODE STATUS\n")
    file.write("-" * 70 + "\n")

    file.write(
        node_report.to_string(index=False)
    )

    file.write("\n\nLIMITATIONS\n")
    file.write("-" * 70 + "\n")

    file.write(
        "Constant sensor readings are not automatically sensor failures.\n"
    )

    file.write(
        "No fungal classification or fungal diagnosis was performed.\n"
    )

    file.write(
        "MQ135 raw readings have not been calibrated to the synthetic "
        "environmental model.\n"
    )

    file.write(
        "Node health describes collection and data quality only.\n"
    )


# ============================================================
# 13. COMPLETION
# ============================================================

print("\n" + "=" * 70)
print("STEP 19 COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nGenerated files:")

for path in [
    CLEAN_PATH,
    QUALITY_PATH,
    NODE_REPORT_PATH,
    REPORT_PATH,
    JSON_PATH
]:
    print("-", path)

print("\nNo fungal prediction was generated.")
