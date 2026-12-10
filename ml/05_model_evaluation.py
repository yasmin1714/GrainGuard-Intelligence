
"""
IoT-FUNGAL WAREHOUSE MONITORING

05 - MODEL EVALUATION

Algorithm: Isolation Forest
Approach: Node-wise Unsupervised Anomaly Detection

IMPORTANT:
This script evaluates detection readiness and available results.
It does not calculate supervised classification metrics because
verified ground-truth anomaly labels are not available.
"""

import os
import json
import numpy as np
import pandas as pd

from datetime import datetime, timezone


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "anomaly",
    "warehouse_anomaly_results.csv"
)

ANOMALY_REPORT = os.path.join(
    BASE_DIR,
    "data",
    "anomaly",
    "anomaly_detection_report.json"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "evaluation"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

EVALUATION_REPORT = os.path.join(
    OUTPUT_DIR,
    "model_evaluation_report.json"
)

NODE_SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "node_evaluation_summary.csv"
)

MIN_SAMPLES_PER_NODE = 20

SENSOR_FEATURES = [
    "temperature",
    "humidity",
    "mq135_raw"
]


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():

    print("\n[1] LOADING ANOMALY RESULTS")
    print("-" * 60)

    if not os.path.exists(INPUT_FILE):
        raise FileNotFoundError(
            f"Anomaly results not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    if df.empty:
        raise ValueError("Anomaly dataset is empty.")

    required_columns = [
        "timestamp",
        "node_id",
        "blynk_node_id",
        "anomaly_score",
        "anomaly_prediction",
        "anomaly_status",
        "anomaly_label"
    ] + SENSOR_FEATURES

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns: {missing}"
        )

    df["timestamp"] = pd.to_datetime(
        df["timestamp"],
        errors="coerce",
        utc=True
    )

    for col in SENSOR_FEATURES + [
        "anomaly_score",
        "anomaly_prediction"
    ]:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    print("Dataset loaded successfully.")

    print(f"Total records: {len(df)}")

    print(
        f"Total nodes: {df['node_id'].nunique()}"
    )

    print(
        f"Columns: {len(df.columns)}"
    )

    return df


# ============================================================
# 2. LOAD DETECTION REPORT
# ============================================================

def load_anomaly_report():

    print("\n[2] LOADING DETECTION REPORT")
    print("-" * 60)

    if not os.path.exists(ANOMALY_REPORT):

        print("Previous detection report not found.")

        return {}

    with open(
        ANOMALY_REPORT,
        "r",
        encoding="utf-8"
    ) as file:

        report = json.load(file)

    print("Detection report loaded.")

    print(
        f"Algorithm: {report.get('algorithm', 'Unknown')}"
    )

    print(
        f"Evaluated records: "
        f"{report.get('evaluated_records', 0)}"
    )

    return report


# ============================================================
# 3. DATASET READINESS
# ============================================================

def evaluate_readiness(df):

    print("\n[3] DATASET READINESS")
    print("-" * 60)

    readiness = {}

    nodes = sorted(
        df["node_id"].dropna().unique()
    )

    for node in nodes:

        node_df = df[
            df["node_id"] == node
        ]

        count = len(node_df)

        varying_features = [
            feature
            for feature in SENSOR_FEATURES
            if node_df[feature].nunique() > 1
        ]

        sufficient_samples = (
            count >= MIN_SAMPLES_PER_NODE
        )

        sufficient_variation = (
            len(varying_features) > 0
        )

        ready = (
            sufficient_samples
            and sufficient_variation
        )

        readiness[node] = {

            "records": int(count),

            "required_records": MIN_SAMPLES_PER_NODE,

            "sufficient_samples": bool(
                sufficient_samples
            ),

            "varying_sensor_features": varying_features,

            "sufficient_variation": bool(
                sufficient_variation
            ),

            "ready_for_training": bool(ready)

        }

        print(f"\n{node}")

        print(f"Records: {count}")

        print(
            f"Varying features: {varying_features}"
        )

        print(
            f"Training readiness: "
            f"{'READY' if ready else 'NOT READY'}"
        )

    return readiness


# ============================================================
# 4. NODE-WISE EVALUATION
# ============================================================

def evaluate_nodes(df):

    print("\n[4] NODE-WISE EVALUATION")
    print("-" * 60)

    node_summaries = []

    for node in sorted(
        df["node_id"].dropna().unique()
    ):

        node_df = df[
            df["node_id"] == node
        ].copy()

        evaluated = node_df[
            node_df["anomaly_status"] == "EVALUATED"
        ]

        anomaly_count = int(
            (evaluated["anomaly_prediction"] == 1).sum()
        )

        normal_count = int(
            (evaluated["anomaly_prediction"] == 0).sum()
        )

        status_counts = (
            node_df["anomaly_status"]
            .value_counts()
            .to_dict()
        )

        score_values = (
            evaluated["anomaly_score"]
            .dropna()
        )

        if len(score_values) > 0:

            score_mean = float(
                score_values.mean()
            )

            score_min = float(
                score_values.min()
            )

            score_max = float(
                score_values.max()
            )

        else:

            score_mean = None
            score_min = None
            score_max = None

        summary = {

            "node_id": node,

            "total_records": int(len(node_df)),

            "evaluated_records": int(len(evaluated)),

            "normal_readings": normal_count,

            "anomaly_readings": anomaly_count,

            "anomaly_percentage": (
                round(
                    anomaly_count / len(evaluated) * 100,
                    2
                )
                if len(evaluated) > 0
                else None
            ),

            "average_anomaly_score": score_mean,

            "minimum_anomaly_score": score_min,

            "maximum_anomaly_score": score_max,

            "evaluation_status": (
                "EVALUATED"
                if len(evaluated) > 0
                else "NOT_EVALUATED"
            ),

            "status_distribution": status_counts

        }

        node_summaries.append(summary)

        print(f"\n{node}")

        print(
            f"Total records: {len(node_df)}"
        )

        print(
            f"Evaluated records: {len(evaluated)}"
        )

        print(
            f"Normal readings: {normal_count}"
        )

        print(
            f"Anomalies: {anomaly_count}"
        )

        print(
            f"Evaluation status: "
            f"{summary['evaluation_status']}"
        )

    return node_summaries


# ============================================================
# 5. ANOMALY SCORE ANALYSIS
# ============================================================

def evaluate_anomaly_scores(df):

    print("\n[5] ANOMALY SCORE ANALYSIS")
    print("-" * 60)

    evaluated = df[
        (df["anomaly_status"] == "EVALUATED")
        & (df["anomaly_score"].notna())
    ]

    if evaluated.empty:

        print(
            "No valid anomaly scores available."
        )

        print(
            "Score evaluation will be performed "
            "after successful model detection."
        )

        return {
            "available": False,
            "evaluated_score_count": 0,
            "message": "No evaluated anomaly scores available."
        }

    scores = evaluated["anomaly_score"]

    result = {

        "available": True,

        "evaluated_score_count": int(len(scores)),

        "mean": float(scores.mean()),

        "std": float(scores.std()),

        "minimum": float(scores.min()),

        "maximum": float(scores.max()),

        "median": float(scores.median())

    }

    print(f"Score count: {len(scores)}")

    print(f"Mean: {result['mean']:.5f}")

    print(f"Standard deviation: {result['std']:.5f}")

    print(f"Minimum: {result['minimum']:.5f}")

    print(f"Maximum: {result['maximum']:.5f}")

    return result


# ============================================================
# 6. SENSOR DATA QUALITY
# ============================================================

def evaluate_sensor_quality(df):

    print("\n[6] SENSOR DATA QUALITY")
    print("-" * 60)

    quality_report = {}

    for feature in SENSOR_FEATURES:

        missing = int(
            df[feature].isna().sum()
        )

        invalid = 0

        if feature == "temperature":

            invalid = int(
                (
                    (df[feature] < -10)
                    | (df[feature] > 80)
                ).sum()
            )

        elif feature == "humidity":

            invalid = int(
                (
                    (df[feature] < 0)
                    | (df[feature] > 100)
                ).sum()
            )

        elif feature == "mq135_raw":

            invalid = int(
                (
                    (df[feature] < 0)
                    | (df[feature] > 4095)
                ).sum()
            )

        quality_report[feature] = {

            "missing_values": missing,

            "invalid_readings": invalid,

            "unique_values": int(
                df[feature].nunique()
            )

        }

        print(f"\n{feature}")

        print(f"Missing: {missing}")

        print(f"Invalid: {invalid}")

        print(
            f"Unique values: "
            f"{df[feature].nunique()}"
        )

    return quality_report


# ============================================================
# 7. NODE IDENTITY VALIDATION
# ============================================================

def validate_identity(df):

    print("\n[7] NODE IDENTITY VALIDATION")
    print("-" * 60)

    mismatches = int(
        (
            df["node_id"].astype(str)
            != df["blynk_node_id"].astype(str)
        ).sum()
    )

    duplicate_readings = int(
        df.duplicated(
            subset=["node_id", "timestamp"]
        ).sum()
    )

    print(
        f"Node identity mismatches: {mismatches}"
    )

    print(
        f"Duplicate node timestamps: {duplicate_readings}"
    )

    return {

        "identity_mismatches": mismatches,

        "duplicate_node_timestamps": duplicate_readings,

        "identity_valid": mismatches == 0

    }


# ============================================================
# 8. SAVE EVALUATION REPORT
# ============================================================

def save_report(
    df,
    detection_report,
    readiness,
    node_summaries,
    score_report,
    quality_report,
    identity_report
):

    print("\n[8] GENERATING EVALUATION REPORT")
    print("-" * 60)

    evaluated_count = int(
        (df["anomaly_status"] == "EVALUATED").sum()
    )

    anomaly_count = int(
        (
            (df["anomaly_status"] == "EVALUATED")
            & (df["anomaly_prediction"] == 1)
        ).sum()
    )

    total_nodes = int(
        df["node_id"].nunique()
    )

    ready_nodes = sum(
        1
        for node in readiness.values()
        if node["ready_for_training"]
    )

    report = {

        "project": "IoT-Fungal Warehouse Monitoring",

        "evaluation_type": "Unsupervised anomaly detection evaluation",

        "algorithm": "Isolation Forest",

        "approach": "Independent node-wise anomaly detection",

        "generated_at": datetime.now(
            timezone.utc
        ).isoformat(),

        "dataset": {

            "total_records": int(len(df)),

            "number_of_nodes": total_nodes,

            "evaluated_records": evaluated_count,

            "total_anomalies": anomaly_count

        },

        "training_readiness": {

            "minimum_samples_per_node": MIN_SAMPLES_PER_NODE,

            "ready_nodes": ready_nodes,

            "total_nodes": total_nodes,

            "node_details": readiness

        },

        "node_evaluation": node_summaries,

        "anomaly_score_analysis": score_report,

        "sensor_quality": quality_report,

        "identity_validation": identity_report,

        "supervised_metrics": {

            "accuracy": None,

            "precision": None,

            "recall": None,

            "f1_score": None,

            "reason": (
                "Ground-truth anomaly labels are not available."
            )

        },

        "overall_status": (

            "EVALUATION_PENDING"
            if evaluated_count == 0
            else "INITIAL_UNSUPERVISED_EVALUATION_AVAILABLE"

        )

    }

    with open(
        EVALUATION_REPORT,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    summary_df = pd.DataFrame(
        node_summaries
    )

    summary_df = summary_df.drop(
        columns=["status_distribution"],
        errors="ignore"
    )

    summary_df.to_csv(
        NODE_SUMMARY_FILE,
        index=False
    )

    print(
        f"JSON report saved: {EVALUATION_REPORT}"
    )

    print(
        f"Node summary saved: {NODE_SUMMARY_FILE}"
    )

    return report


# ============================================================
# 9. FINAL SUMMARY
# ============================================================

def display_summary(report):

    print("\n" + "=" * 65)

    print("       IoT-FUNGAL MODEL EVALUATION REPORT")

    print("=" * 65)

    dataset = report["dataset"]

    print(
        f"\nTotal records: {dataset['total_records']}"
    )

    print(
        f"Total nodes: {dataset['number_of_nodes']}"
    )

    print(
        f"Evaluated records: {dataset['evaluated_records']}"
    )

    print(
        f"Detected anomalies: {dataset['total_anomalies']}"
    )

    readiness = report["training_readiness"]

    print("\nTRAINING READINESS")

    print(
        f"Ready nodes: {readiness['ready_nodes']}"
        f"/{readiness['total_nodes']}"
    )

    print("\nNODE-WISE RESULTS")

    for node in report["node_evaluation"]:

        print(
            f"{node['node_id']}: "
            f"{node['evaluation_status']} | "
            f"Records: {node['total_records']} | "
            f"Anomalies: {node['anomaly_readings']}"
        )

    print("\nSUPERVISED METRICS")

    print("Accuracy: Not available")

    print("Precision: Not available")

    print("Recall: Not available")

    print("F1-score: Not available")

    print(
        "\nReason: No verified ground-truth labels."
    )

    print("\nOVERALL STATUS")

    print(
        report["overall_status"]
    )

    print("\n" + "=" * 65)

    print("MODEL EVALUATION COMPLETED!")

    print("=" * 65)


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    detection_report = load_anomaly_report()

    readiness = evaluate_readiness(df)

    node_summaries = evaluate_nodes(df)

    score_report = evaluate_anomaly_scores(df)

    quality_report = evaluate_sensor_quality(df)

    identity_report = validate_identity(df)

    report = save_report(
        df,
        detection_report,
        readiness,
        node_summaries,
        score_report,
        quality_report,
        identity_report
    )

    display_summary(report)


if __name__ == "__main__":

    main()
