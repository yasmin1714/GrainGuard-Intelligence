
"""
IoT-FUNGAL: NODE-WISE ANOMALY DETECTION

Algorithm: Isolation Forest
Approach: Independent anomaly detection for each warehouse node.

Each node learns its own normal sensor baseline.
Node identity is preserved for Streamlit visualization.
"""

import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from datetime import datetime, timezone
from sklearn.ensemble import IsolationForest

warnings.filterwarnings("ignore")


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "features",
    "warehouse_sensor_features.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "data", "anomaly")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "warehouse_anomaly_results.csv"
)

REPORT_FILE = os.path.join(
    OUTPUT_DIR,
    "anomaly_detection_report.json"
)

# Minimum records required independently for each node.
MIN_SAMPLES_PER_NODE = 20

# Isolation Forest configuration
CONTAMINATION = 0.10
RANDOM_STATE = 42


# ============================================================
# MODEL FEATURES
# ============================================================

FEATURES = [
    "temperature",
    "humidity",
    "mq135_raw",

    "temperature_delta",
    "humidity_delta",
    "mq135_raw_delta",

    "temperature_rolling_mean",
    "humidity_rolling_mean",
    "mq135_raw_rolling_mean",

    "temperature_rolling_std",
    "humidity_rolling_std",
    "mq135_raw_rolling_std"
]


# ============================================================
# LOAD DATASET
# ============================================================

def load_dataset():

    print("\n[1] LOADING FEATURE DATASET")
    print("-" * 55)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Feature dataset not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = [
        "timestamp",
        "node_id",
        "blynk_node_id"
    ] + FEATURES

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )

    df = df.dropna(
        subset=["timestamp", "node_id", "blynk_node_id"]
    ).copy()

    for col in FEATURES:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df = df.dropna(subset=FEATURES).copy()

    df = df.sort_values(
        ["node_id", "timestamp"]
    ).reset_index(drop=True)

    print("Dataset loaded successfully.")
    print(f"Total records: {len(df)}")
    print(f"Detected nodes: {df['node_id'].nunique()}")

    return df


# ============================================================
# NODE IDENTITY VALIDATION
# ============================================================

def validate_nodes(df):

    print("\n[2] NODE IDENTITY VALIDATION")
    print("-" * 55)

    nodes = sorted(df["node_id"].unique())

    for node in nodes:

        node_df = df[df["node_id"] == node]

        print(
            f"{node}: {len(node_df)} readings"
        )

        if not (
            node_df["blynk_node_id"] == node
        ).all():

            raise ValueError(
                f"Node identity mismatch detected: {node}"
            )

    print("\nAll node identities validated.")

    return nodes


# ============================================================
# NODE-WISE ANOMALY DETECTION
# ============================================================

def detect_node_anomalies(df, nodes):

    print("\n[3] NODE-WISE ISOLATION FOREST")
    print("-" * 55)

    results = []

    node_reports = {}

    for node in nodes:

        print(f"\nProcessing {node}...")

        node_df = df[
            df["node_id"] == node
        ].copy()

        X = node_df[FEATURES].copy()

        sample_count = len(X)

        # Identify features having actual variation
        varying_features = [
            col for col in FEATURES
            if X[col].nunique() > 1
        ]

        # Initialize output columns
        node_df["anomaly_score"] = np.nan
        node_df["anomaly_prediction"] = 0

        node_df["anomaly_status"] = "NOT_EVALUATED"

        node_df["anomaly_label"] = "INSUFFICIENT_DATA"

        # ----------------------------------------------------
        # CHECK DATA AVAILABILITY
        # ----------------------------------------------------

        if sample_count < MIN_SAMPLES_PER_NODE:

            print(
                f"Insufficient readings: {sample_count}"
            )

            print(
                f"Required readings: {MIN_SAMPLES_PER_NODE}"
            )

            node_reports[node] = {
                "records": sample_count,
                "status": "INSUFFICIENT_DATA",
                "varying_features": varying_features,
                "anomalies": 0
            }

            results.append(node_df)

            continue

        # ----------------------------------------------------
        # CHECK FEATURE VARIATION
        # ----------------------------------------------------

        if len(varying_features) == 0:

            print(
                "No sensor variation detected."
            )

            print(
                "Cannot establish a meaningful anomaly boundary."
            )

            node_reports[node] = {
                "records": sample_count,
                "status": "INSUFFICIENT_VARIATION",
                "varying_features": [],
                "anomalies": 0
            }

            results.append(node_df)

            continue

        # Use only features that vary within this node.
        X_model = X[varying_features]

        # ----------------------------------------------------
        # TRAIN ISOLATION FOREST
        # ----------------------------------------------------

        model = IsolationForest(
            n_estimators=200,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE
        )

        model.fit(X_model)

        # Prediction:
        #  1 = Normal
        # -1 = Anomaly

        predictions = model.predict(X_model)

        # Lower decision_function means more anomalous.
        # Negating it makes higher scores more anomalous.

        scores = -model.decision_function(X_model)

        node_df["anomaly_score"] = scores

        node_df["anomaly_prediction"] = np.where(
            predictions == -1,
            1,
            0
        )

        node_df["anomaly_status"] = "EVALUATED"

        node_df["anomaly_label"] = np.where(
            predictions == -1,
            "ANOMALY",
            "NORMAL"
        )

        anomaly_count = int(
            (predictions == -1).sum()
        )

        normal_count = sample_count - anomaly_count

        # Save independent node model
        model_path = os.path.join(
            MODEL_DIR,
            f"isolation_forest_{node}.joblib"
        )

        joblib.dump(
            {
                "model": model,
                "features": varying_features,
                "node_id": node
            },
            model_path
        )

        print(f"Records processed: {sample_count}")
        print(f"Features used: {len(varying_features)}")
        print(f"Normal readings: {normal_count}")
        print(f"Anomalies detected: {anomaly_count}")

        node_reports[node] = {
            "records": sample_count,
            "status": "EVALUATED",
            "features_used": varying_features,
            "anomalies": anomaly_count,
            "normal_readings": normal_count,
            "model": model_path
        }

        results.append(node_df)

    final_df = pd.concat(
        results,
        ignore_index=True
    )

    return final_df, node_reports


# ============================================================
# SAVE ANOMALY RESULTS
# ============================================================

def save_results(df, node_reports):

    print("\n[4] SAVING ANOMALY RESULTS")
    print("-" * 55)

    df = df.sort_values(
        ["timestamp", "node_id"]
    ).reset_index(drop=True)

    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("Anomaly results saved:")
    print(OUTPUT_FILE)

    total_anomalies = int(
        (df["anomaly_prediction"] == 1).sum()
    )

    evaluated_records = int(
        (df["anomaly_status"] == "EVALUATED").sum()
    )

    report = {

        "project": "IoT-Fungal Warehouse Monitoring",

        "algorithm": "Isolation Forest",

        "approach": "Node-wise unsupervised anomaly detection",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "total_records": int(len(df)),

        "number_of_nodes": int(
            df["node_id"].nunique()
        ),

        "evaluated_records": evaluated_records,

        "total_anomalies": total_anomalies,

        "minimum_samples_per_node": MIN_SAMPLES_PER_NODE,

        "contamination": CONTAMINATION,

        "node_results": node_reports,

        "output_file": OUTPUT_FILE

    }

    with open(
        REPORT_FILE,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\nReport saved:")
    print(REPORT_FILE)

    return report


# ============================================================
# FINAL SUMMARY
# ============================================================

def display_summary(df, report):

    print("\n" + "=" * 60)

    print("       IoT-FUNGAL ANOMALY DETECTION REPORT")

    print("=" * 60)

    print(
        f"\nTotal records: {report['total_records']}"
    )

    print(
        f"Nodes detected: {report['number_of_nodes']}"
    )

    print(
        f"Evaluated records: {report['evaluated_records']}"
    )

    print(
        f"Total anomalies: {report['total_anomalies']}"
    )

    print("\nNODE-WISE RESULTS")
    print("-" * 60)

    for node, details in report["node_results"].items():

        print(f"\n{node}")

        print(
            f"Status: {details['status']}"
        )

        print(
            f"Records: {details['records']}"
        )

        print(
            f"Anomalies: {details['anomalies']}"
        )

    print("\nANOMALY DISTRIBUTION")
    print("-" * 60)

    print(
        df.groupby(
            ["node_id", "anomaly_label"],
            dropna=False
        ).size()
    )

    print("\n" + "=" * 60)

    print("ANOMALY DETECTION COMPLETED!")

    print("=" * 60)


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_dataset()

    nodes = validate_nodes(df)

    results, node_reports = detect_node_anomalies(
        df,
        nodes
    )

    report = save_results(
        results,
        node_reports
    )

    display_summary(
        results,
        report
    )


if __name__ == "__main__":

    main()
