
"""
IoT-Fungal: Unified Inference and Data Integration Pipeline

Integrates:
1. Synthetic environmental risk model
2. Real ESP32 warehouse readings
3. Node health assessment

IMPORTANT:
- Synthetic predictions are demonstration outputs only.
- Real ESP32 fungal-risk inference is blocked until
  sensor feature compatibility is established.
- Similar readings across nodes are not automatically anomalies.
"""

from pathlib import Path
from datetime import datetime, timezone
import json
import joblib
import pandas as pd
import numpy as np

# ============================================================
# PATH CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

WAREHOUSE_PATH = (
    ROOT / "data" / "raw" / "warehouse_sensor_data.csv"
)

SYNTHETIC_PATH = (
    ROOT / "data" / "synthetic" /
    "synthetic_grain_mildew.csv"
)

MODEL_PATH = (
    ROOT / "models" / "environmental_risk_xgboost.pkl"
)

ENCODER_PATH = (
    ROOT / "models" / "risk_label_encoder.pkl"
)

OUTPUT_DIR = ROOT / "data" / "integration"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_READINGS = 20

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

SENSOR_COLUMNS = [
    "temperature",
    "humidity",
    "mq135_raw",
    "mq135_voltage"
]


# ============================================================
# LOAD MODEL
# ============================================================

def load_model():

    print("\n[1] LOADING ENVIRONMENTAL RISK MODEL")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    if not ENCODER_PATH.exists():
        raise FileNotFoundError(
            f"Label encoder not found: {ENCODER_PATH}"
        )

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    print("XGBoost model loaded successfully.")
    print("Label encoder loaded successfully.")
    print("Classes:", list(encoder.classes_))

    return model, encoder


# ============================================================
# LOAD DATA
# ============================================================

def load_datasets():

    print("\n[2] LOADING DATASETS")

    if not WAREHOUSE_PATH.exists():
        raise FileNotFoundError(
            f"Warehouse dataset not found: {WAREHOUSE_PATH}"
        )

    if not SYNTHETIC_PATH.exists():
        raise FileNotFoundError(
            f"Synthetic dataset not found: {SYNTHETIC_PATH}"
        )

    warehouse = pd.read_csv(WAREHOUSE_PATH)
    synthetic = pd.read_csv(SYNTHETIC_PATH)

    warehouse.columns = (
        warehouse.columns.str.strip().str.lower()
    )

    synthetic.columns = (
        synthetic.columns.str.strip().str.lower()
    )

    print("Warehouse records:", len(warehouse))
    print("Synthetic records:", len(synthetic))

    return warehouse, synthetic


# ============================================================
# VALIDATE SYNTHETIC MODEL INPUTS
# ============================================================

def synthetic_inference(model, encoder, synthetic):

    print("\n[3] SYNTHETIC MODEL VERIFICATION")

    missing = [
        feature for feature in FEATURES
        if feature not in synthetic.columns
    ]

    if missing:
        raise ValueError(
            f"Synthetic features missing: {missing}"
        )

    if not (
        synthetic["data_source"] == "SYNTHETIC_SIMULATION"
    ).all():
        raise ValueError(
            "Unexpected records in synthetic dataset."
        )

    # Take five records from each class.
    sample = (
        synthetic.groupby(
            "risk_class", group_keys=False
        )
        .head(5)
        .copy()
    )

    X = sample[FEATURES]

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Invalid numeric values in synthetic input."
        )

    encoded_predictions = model.predict(X)

    predictions = encoder.inverse_transform(
        np.asarray(encoded_predictions).astype(int)
    )

    probabilities = model.predict_proba(X)

    results = sample[
        ["scenario_id", "timestamp", "risk_class"]
    ].copy()

    results["predicted_risk"] = predictions
    results["prediction_source"] = "SYNTHETIC_SIMULATION"

    for index, class_name in enumerate(encoder.classes_):
        results[f"probability_{class_name}"] = (
            probabilities[:, index].round(4)
        )

    results["matches_simulated_label"] = (
        results["risk_class"] ==
        results["predicted_risk"]
    )

    output_path = (
        OUTPUT_DIR / "synthetic_environmental_inference.csv"
    )

    results.to_csv(output_path, index=False)

    agreement = results["matches_simulated_label"].mean()

    print("Synthetic demonstration records:", len(results))
    print(f"Agreement with simulated labels: {agreement:.2%}")
    print("Saved:", output_path)

    return results


# ============================================================
# REAL WAREHOUSE DATA VALIDATION
# ============================================================

def validate_warehouse(warehouse):

    print("\n[4] REAL ESP32 DATA VALIDATION")

    required = ["node_id", "timestamp"]

    for column in required:
        if column not in warehouse.columns:
            raise ValueError(
                f"Warehouse column missing: {column}"
            )

    warehouse = warehouse.copy()

    warehouse["timestamp"] = pd.to_datetime(
        warehouse["timestamp"],
        errors="coerce"
    )

    for column in SENSOR_COLUMNS:
        if column in warehouse.columns:
            warehouse[column] = pd.to_numeric(
                warehouse[column],
                errors="coerce"
            )

    print("Records:", len(warehouse))
    print("Nodes:", warehouse["node_id"].nunique())

    return warehouse


# ============================================================
# NODE HEALTH ANALYSIS
# ============================================================

def analyse_node_health(warehouse):

    print("\n[5] NODE HEALTH ANALYSIS")

    results = []

    for node_id, group in warehouse.groupby("node_id"):

        result = {
            "node_id": node_id,
            "record_count": len(group),
            "missing_sensor_values": 0,
            "duplicate_records": int(
                group.duplicated().sum()
            )
        }

        varying_features = 0
        available_features = 0

        for feature in SENSOR_COLUMNS:

            if feature not in group.columns:

                result[f"{feature}_unique"] = 0
                result[f"{feature}_std"] = np.nan
                result[f"{feature}_missing"] = len(group)

                continue

            values = group[feature]

            unique_count = values.nunique(dropna=True)

            result[f"{feature}_unique"] = unique_count
            result[f"{feature}_std"] = values.std()
            result[f"{feature}_missing"] = int(
                values.isna().sum()
            )

            result["missing_sensor_values"] += int(
                values.isna().sum()
            )

            if values.notna().any():

                available_features += 1

                if unique_count > 1:
                    varying_features += 1

        result["available_features"] = available_features
        result["varying_features"] = varying_features

        if len(group) < MIN_READINGS:

            status = "INSUFFICIENT_DATA"

        elif available_features == 0:

            status = "NO_VALID_SENSOR_DATA"

        elif varying_features == 0:

            status = "NO_VARIATION"

        else:

            status = "REQUIRES_MONITORING"

        result["node_status"] = status

        results.append(result)

    summary = pd.DataFrame(results)

    output_path = OUTPUT_DIR / "node_health_status.csv"

    summary.to_csv(output_path, index=False)

    print(summary[
        [
            "node_id",
            "record_count",
            "varying_features",
            "node_status"
        ]
    ].to_string(index=False))

    print("Saved:", output_path)

    return summary


# ============================================================
# COLLECTION QUALITY
# ============================================================

def analyse_collection(warehouse):

    print("\n[6] COLLECTION INTERVAL ANALYSIS")

    results = []

    for node_id, group in warehouse.groupby("node_id"):

        timestamps = (
            group["timestamp"]
            .dropna()
            .sort_values()
        )

        if len(timestamps) < 2:

            results.append({
                "node_id": node_id,
                "median_interval_seconds": np.nan,
                "maximum_gap_seconds": np.nan,
                "gaps_over_2min": np.nan
            })

            continue

        intervals = (
            timestamps.diff()
            .dt.total_seconds()
            .dropna()
        )

        results.append({
            "node_id": node_id,
            "median_interval_seconds": intervals.median(),
            "maximum_gap_seconds": intervals.max(),
            "gaps_over_2min": int(
                (intervals > 120).sum()
            )
        })

    collection_df = pd.DataFrame(results)

    output_path = (
        OUTPUT_DIR / "collection_quality.csv"
    )

    collection_df.to_csv(output_path, index=False)

    print(collection_df.to_string(index=False))

    return collection_df


# ============================================================
# REAL ENVIRONMENTAL INFERENCE COMPATIBILITY
# ============================================================

def check_real_inference_compatibility(warehouse):

    print("\n[7] REAL SENSOR-MODEL COMPATIBILITY")

    reasons = []

    required_model_features = FEATURES

    real_available = [
        column for column in SENSOR_COLUMNS
        if column in warehouse.columns
    ]

    if "mq135_raw" not in warehouse.columns:
        reasons.append(
            "MQ135 raw readings are unavailable."
        )

    if "mq135_voltage" not in warehouse.columns:
        reasons.append(
            "MQ135 voltage readings are unavailable."
        )

    reasons.append(
        "Synthetic mq135_response has not been calibrated "
        "against the physical ESP32 MQ135 measurements."
    )

    reasons.append(
        "The nine model features, including rolling means "
        "and temporal deltas, require a validated real-data "
        "feature-generation procedure."
    )

    compatibility = {
        "real_inference_allowed": False,
        "model_features": required_model_features,
        "available_real_sensor_columns": real_available,
        "mq135_scale_compatible": False,
        "reasons": reasons
    }

    print("Real environmental inference: BLOCKED")

    for reason in reasons:
        print("-", reason)

    return compatibility


# ============================================================
# SAVE INTEGRATION REPORT
# ============================================================

def save_integration_report(
    warehouse,
    synthetic,
    node_summary,
    collection_summary,
    compatibility
):

    print("\n[8] GENERATING INTEGRATION REPORT")

    report = []

    report.extend([
        "IOT-FUNGAL UNIFIED INFERENCE REPORT",
        "=" * 65,
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        "",
        "1. DATASET SUMMARY",
        "-" * 65,
        f"Real warehouse records: {len(warehouse)}",
        f"Real warehouse nodes: {warehouse['node_id'].nunique()}",
        f"Synthetic records: {len(synthetic)}",
        f"Synthetic scenarios: {synthetic['scenario_id'].nunique()}",
        "",
        "2. NODE HEALTH",
        "-" * 65
    ])

    for _, row in node_summary.iterrows():

        report.append(
            f"{row['node_id']}: {row['node_status']}"
        )

        report.append(
            f"Records: {row['record_count']}"
        )

        report.append(
            f"Varying features: {row['varying_features']}"
        )

    report.extend([
        "",
        "3. COLLECTION QUALITY",
        "-" * 65,
        collection_summary.to_string(index=False),
        "",
        "4. REAL ENVIRONMENTAL INFERENCE",
        "-" * 65,
        "Status: BLOCKED"
    ])

    for reason in compatibility["reasons"]:
        report.append(f"- {reason}")

    report.extend([
        "",
        "5. PROJECT COMPONENTS",
        "-" * 65,
        "Synthetic environmental risk classification:",
        "Model trained and synthetic inference verified.",
        "",
        "Real ESP32 node health:",
        "Data quality and collection monitoring completed.",
        "",
        "Public e-nose datasets:",
        "Kept as separate sensor-response/freshness analyses.",
        "",
        "6. RESEARCH LIMITATIONS",
        "-" * 65,
        "Synthetic predictions are not confirmed fungal diagnoses.",
        "Real ESP32 environmental-risk inference is disabled.",
        "Similar node readings may reflect similar test conditions.",
        "No real node anomaly model was fitted.",
        "Public beef freshness labels are not fungal-risk labels."
    ])

    report_path = (
        OUTPUT_DIR / "integration_report.txt"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write("\n".join(report))

    metadata_path = (
        OUTPUT_DIR / "integration_metadata.json"
    )

    with open(
        metadata_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            compatibility,
            file,
            indent=4
        )

    print("Report saved:", report_path)
    print("Metadata saved:", metadata_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("IOT-FUNGAL UNIFIED INFERENCE PIPELINE")
    print("=" * 65)

    model, encoder = load_model()

    warehouse, synthetic = load_datasets()

    synthetic_inference(
        model,
        encoder,
        synthetic
    )

    warehouse = validate_warehouse(warehouse)

    node_summary = analyse_node_health(
        warehouse
    )

    collection_summary = analyse_collection(
        warehouse
    )

    compatibility = check_real_inference_compatibility(
        warehouse
    )

    save_integration_report(
        warehouse,
        synthetic,
        node_summary,
        collection_summary,
        compatibility
    )

    print("\n" + "=" * 65)
    print("UNIFIED PIPELINE COMPLETED")
    print("=" * 65)

    print("\nSynthetic inference: COMPLETED")
    print("Real node health analysis: COMPLETED")
    print("Real fungal-risk inference: BLOCKED")
    print("\nOutput folder:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
