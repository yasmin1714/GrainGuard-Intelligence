
"""
IoT-Fungal Integrated Live Inference Engine
-------------------------------------------
ESP32 -> Blynk -> Python receiver -> CSV -> Isolation Forest

Existing grain and beef models are loaded read-only.
Node-wise anomaly models use the first 30 valid readings
as a fixed baseline.

Only unseen readings are classified.
"""

import json
import time
import hashlib
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.ensemble import IsolationForest


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_FILE = BASE_DIR / "data/raw/warehouse_sensor_data.csv"

OUTPUT_DIR = BASE_DIR / "data/live_inference"
MODEL_DIR = BASE_DIR / "models/live_anomaly"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

PREDICTION_FILE = OUTPUT_DIR / "live_predictions.csv"
EVENT_FILE = OUTPUT_DIR / "anomaly_events.csv"

GRAIN_MODEL_PATH = BASE_DIR / "models/environmental_risk_xgboost.pkl"
GRAIN_ENCODER_PATH = BASE_DIR / "models/risk_label_encoder.pkl"

BEEF_MODEL_PATH = (
    BASE_DIR
    / "models/beef_experiment/best_beef_freshness_model.pkl"
)

BEEF_METADATA_PATH = (
    BASE_DIR / "models/beef_experiment/model_metadata.json"
)


# ============================================================
# CONFIGURATION
# ============================================================

NODES = ["NODE_01", "NODE_02", "NODE_03"]

SENSORS = [
    "temperature",
    "humidity",
    "mq135_raw"
]

BASELINE_SIZE = 30
MIN_TRAINING_VARIATION = 2

CONTAMINATION = 0.05
RANDOM_STATE = 42

REFRESH_SECONDS = 15

PREDICTION_COLUMNS = [
    "timestamp",
    "node_id",
    "temperature",
    "humidity",
    "mq135_raw",
    "classification",
    "anomaly_score",
    "model"
]

EVENT_COLUMNS = PREDICTION_COLUMNS

# In-memory cache for models loaded during this run.
node_models = {}
node_model_fingerprints = {}


# ============================================================
# LOAD EXISTING MODELS - READ ONLY
# ============================================================

def load_existing_models():

    models = {}

    if GRAIN_MODEL_PATH.exists():
        models["grain"] = joblib.load(GRAIN_MODEL_PATH)
        print("[LOADED] Existing grain environmental model")
    else:
        print("[WARNING] Grain model not found")

    if GRAIN_ENCODER_PATH.exists():
        models["grain_encoder"] = joblib.load(
            GRAIN_ENCODER_PATH
        )
        print("[LOADED] Existing grain label encoder")
    else:
        print("[WARNING] Grain encoder not found")

    if BEEF_MODEL_PATH.exists():
        models["beef"] = joblib.load(BEEF_MODEL_PATH)
        print("[LOADED] Existing beef freshness model")
    else:
        print("[WARNING] Beef model not found")

    if BEEF_METADATA_PATH.exists():
        with open(BEEF_METADATA_PATH, "r", encoding="utf-8") as f:
            models["beef_metadata"] = json.load(f)

    return models


EXISTING_MODELS = load_existing_models()


# ============================================================
# MODEL AND BASELINE PATHS
# ============================================================

def node_model_path(node):
    return MODEL_DIR / f"{node.lower()}_isolation_forest.pkl"


def node_metadata_path(node):
    return MODEL_DIR / f"{node.lower()}_metadata.json"


# ============================================================
# RECORD IDENTIFICATION
# ============================================================

def record_key(node, timestamp):
    """
    Stable key for a sensor record.
    UTC timestamps are normalized before comparison.
    """

    ts = pd.to_datetime(timestamp, utc=True, errors="coerce")

    if pd.isna(ts):
        return None

    return f"{node}|{ts.isoformat()}"


def baseline_fingerprint(baseline):
    """
    Detect whether the first 30 baseline readings have changed.
    """

    content = baseline[
        ["timestamp", "node_id"] + SENSORS
    ].copy()

    content["timestamp"] = content["timestamp"].astype(str)

    raw = content.to_csv(index=False).encode("utf-8")

    return hashlib.sha256(raw).hexdigest()


# ============================================================
# SAVE HELPERS
# ============================================================

def save_json(path, data):

    temp_path = path.with_suffix(".tmp")

    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4)

    temp_path.replace(path)


def save_csv_safely(data, path):

    temp_path = path.with_suffix(".tmp")

    data.to_csv(temp_path, index=False)

    temp_path.replace(path)


# ============================================================
# LOAD OR TRAIN NODE MODEL
# ============================================================

def get_node_model(node, baseline):

    fingerprint = baseline_fingerprint(baseline)

    # Reuse model if already loaded and its baseline is unchanged.
    if (
        node in node_models
        and node_model_fingerprints.get(node) == fingerprint
    ):
        return node_models[node]

    model_path = node_model_path(node)
    metadata_path = node_metadata_path(node)

    metadata = {}

    if metadata_path.exists():
        try:
            with open(metadata_path, "r", encoding="utf-8") as f:
                metadata = json.load(f)
        except (json.JSONDecodeError, OSError):
            metadata = {}

    # Load a saved model only when it matches this exact baseline.
    if (
        model_path.exists()
        and metadata.get("baseline_fingerprint") == fingerprint
        and metadata.get("baseline_count") == BASELINE_SIZE
        and metadata.get("features") == SENSORS
    ):
        try:
            model = joblib.load(model_path)

            node_models[node] = model
            node_model_fingerprints[node] = fingerprint

            print(f"[LOADED] Saved anomaly model: {node}")

            return model

        except Exception as error:
            print(f"[WARNING] Could not load {node} model: {error}")

    # Check actual variation before fitting.
    X = baseline[SENSORS].astype(float)

    variation = X.nunique(dropna=True)

    varying_features = variation[
        variation >= MIN_TRAINING_VARIATION
    ].index.tolist()

    if not varying_features:
        print(
            f"[LEARNING] {node}: "
            "Baseline has no usable sensor variation"
        )
        return None

    # Isolation Forest can use all three channels.
    # Constant channels are harmless, but we report them.
    constant_features = [
        col for col in SENSORS
        if col not in varying_features
    ]

    if constant_features:
        print(
            f"[INFO] {node}: constant baseline channels: "
            f"{constant_features}"
        )

    model = IsolationForest(
        n_estimators=200,
        contamination=CONTAMINATION,
        random_state=RANDOM_STATE
    )

    model.fit(X)

    joblib.dump(model, model_path)

    metadata = {
        "node_id": node,
        "model": "Isolation Forest",
        "baseline_count": len(baseline),
        "baseline_first_timestamp": str(
            baseline.iloc[0]["timestamp"]
        ),
        "baseline_last_timestamp": str(
            baseline.iloc[-1]["timestamp"]
        ),
        "baseline_fingerprint": fingerprint,
        "features": SENSORS,
        "varying_features": varying_features,
        "constant_features": constant_features,
        "contamination": CONTAMINATION
    }

    save_json(metadata_path, metadata)

    node_models[node] = model
    node_model_fingerprints[node] = fingerprint

    print(f"[TRAINED] Anomaly model: {node}")
    print(f"[SAVED] Baseline metadata: {node}")

    return model


# ============================================================
# MODEL STATUS
# ============================================================

def get_grain_model_status():

    if "grain" not in EXISTING_MODELS:
        return "MODEL NOT FOUND"

    return (
        "AVAILABLE - SYNTHETIC DATA MODEL; "
        "REAL MQ135 INFERENCE NOT CALIBRATED"
    )


def get_beef_model_status():

    if "beef" not in EXISTING_MODELS:
        return "MODEL NOT FOUND"

    return (
        "AVAILABLE - BEEF E-NOSE EXPERIMENT; "
        "NOT A GRAIN CLASSIFIER"
    )


# ============================================================
# CLASSIFY ONE READING
# ============================================================

def classify_node(node, reading):

    model = node_models.get(node)

    if model is None:
        return {
            "classification": "BASELINE LEARNING",
            "anomaly_score": None,
            "model": "Isolation Forest"
        }

    X = pd.DataFrame(
        [[
            float(reading["temperature"]),
            float(reading["humidity"]),
            float(reading["mq135_raw"])
        ]],
        columns=SENSORS
    )

    prediction = int(model.predict(X)[0])

    score = float(model.decision_function(X)[0])

    classification = (
        "NORMAL" if prediction == 1 else "ANOMALY"
    )

    return {
        "classification": classification,
        "anomaly_score": score,
        "model": "Isolation Forest"
    }


# ============================================================
# READ AND VALIDATE SENSOR DATA
# ============================================================

def load_sensor_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Sensor CSV not found: {DATA_FILE}"
        )

    data = pd.read_csv(DATA_FILE)

    required = [
        "timestamp",
        "node_id",
        "temperature",
        "humidity",
        "mq135_raw"
    ]

    missing = [
        col for col in required
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing CSV columns: {missing}"
        )

    data["timestamp"] = pd.to_datetime(
        data["timestamp"],
        utc=True,
        errors="coerce"
    )

    for col in SENSORS:
        data[col] = pd.to_numeric(
            data[col],
            errors="coerce"
        )

    data = data.dropna(
        subset=["timestamp", "node_id"] + SENSORS
    )

    data["node_id"] = data["node_id"].astype(str)

    data = data[
        data["node_id"].isin(NODES)
    ].copy()

    # One reading per node and timestamp.
    data = (
        data.sort_values("timestamp")
        .drop_duplicates(
            subset=["node_id", "timestamp"],
            keep="last"
        )
        .reset_index(drop=True)
    )

    return data


# ============================================================
# LOAD EXISTING PREDICTIONS
# ============================================================

def load_existing_predictions():

    if not PREDICTION_FILE.exists():
        return pd.DataFrame(columns=PREDICTION_COLUMNS)

    try:
        old = pd.read_csv(PREDICTION_FILE)

        for col in PREDICTION_COLUMNS:
            if col not in old.columns:
                old[col] = np.nan

        old = old[PREDICTION_COLUMNS].copy()

        old["timestamp"] = pd.to_datetime(
            old["timestamp"],
            utc=True,
            errors="coerce"
        )

        old = old.dropna(
            subset=["timestamp", "node_id"]
        )

        old["node_id"] = old["node_id"].astype(str)

        return old.drop_duplicates(
            subset=["timestamp", "node_id"],
            keep="last"
        )

    except Exception as error:
        print(f"[WARNING] Could not read predictions: {error}")

        return pd.DataFrame(columns=PREDICTION_COLUMNS)


# ============================================================
# MAIN INFERENCE PIPELINE
# ============================================================

def run_inference():

    data = load_sensor_data()

    if data.empty:
        print("[WAITING] No valid ESP32 readings")
        return

    existing = load_existing_predictions()

    # Existing predictions are already processed.
    processed_keys = set()

    for _, row in existing.iterrows():

        key = record_key(
            row["node_id"],
            row["timestamp"]
        )

        if key:
            processed_keys.add(key)

    new_results = []

    print("\n" + "-" * 55)

    for node in NODES:

        node_data = data[
            data["node_id"] == node
        ].sort_values("timestamp").reset_index(drop=True)

        if node_data.empty:
            print(f"[WAITING] {node}: no readings")
            continue

        if len(node_data) < BASELINE_SIZE:
            print(
                f"[LEARNING] {node}: "
                f"{len(node_data)}/{BASELINE_SIZE} readings"
            )
            continue

        # Fixed baseline: first 30 valid readings.
        baseline = node_data.iloc[:BASELINE_SIZE].copy()

        model = get_node_model(node, baseline)

        if model is None:
            print(f"[LEARNING] {node}: baseline variation required")
            continue

        print(
            f"[READY] {node}: "
            f"{BASELINE_SIZE} baseline readings"
        )

        # Only records after the baseline are eligible.
        evaluation_data = node_data.iloc[BASELINE_SIZE:]

        node_new_count = 0

        for _, reading in evaluation_data.iterrows():

            key = record_key(
                node,
                reading["timestamp"]
            )

            if not key or key in processed_keys:
                continue

            result = classify_node(node, reading)

            new_results.append({
                "timestamp": reading["timestamp"].isoformat(),
                "node_id": node,
                "temperature": float(reading["temperature"]),
                "humidity": float(reading["humidity"]),
                "mq135_raw": float(reading["mq135_raw"]),
                "classification": result["classification"],
                "anomaly_score": result["anomaly_score"],
                "model": result["model"]
            })

            # Prevent duplicate processing in this same cycle.
            processed_keys.add(key)
            node_new_count += 1

        print(f"[NEW] {node}: {node_new_count} predictions")

    # --------------------------------------------------------
    # SAVE ONLY NEW PREDICTIONS
    # --------------------------------------------------------

    if new_results:

        new_df = pd.DataFrame(
            new_results,
            columns=PREDICTION_COLUMNS
        )

        combined = pd.concat(
            [existing, new_df],
            ignore_index=True
        )

        combined["timestamp"] = pd.to_datetime(
            combined["timestamp"],
            utc=True,
            errors="coerce"
        )

        combined = (
            combined.dropna(subset=["timestamp"])
            .drop_duplicates(
                subset=["timestamp", "node_id"],
                keep="last"
            )
            .sort_values(["timestamp", "node_id"])
            .reset_index(drop=True)
        )

        save_csv_safely(
            combined[PREDICTION_COLUMNS],
            PREDICTION_FILE
        )

        print(f"\n[APPENDED] {len(new_df)} new predictions")

    else:
        combined = existing.copy()
        print("\n[INFO] No new readings to classify")

    # --------------------------------------------------------
    # UPDATE ANOMALY EVENTS
    # --------------------------------------------------------

    if not combined.empty:

        anomaly_data = combined[
            combined["classification"].astype(str).str.upper()
            == "ANOMALY"
        ].copy()

    else:
        anomaly_data = pd.DataFrame(columns=EVENT_COLUMNS)

    save_csv_safely(
        anomaly_data[EVENT_COLUMNS],
        EVENT_FILE
    )

    # --------------------------------------------------------
    # ACCURATE COUNTERS
    # --------------------------------------------------------

    anomaly_count = len(anomaly_data)

    normal_count = (
        int(
            (
                combined["classification"].astype(str).str.upper()
                == "NORMAL"
            ).sum()
        )
        if not combined.empty else 0
    )

    print("\nINFERENCE COMPLETED")
    print("=" * 55)
    print("New predictions:", len(new_results))
    print("Total predictions:", len(combined))
    print("Normal:", normal_count)
    print("Anomalies:", anomaly_count)
    print("Prediction file:", PREDICTION_FILE)


# ============================================================
# EXECUTION
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("IOT-FUNGAL INTEGRATED INFERENCE ENGINE")
    print("=" * 60)

    print("\nGrain model:", get_grain_model_status())
    print("Beef model:", get_beef_model_status())

    print("\nLive anomaly detection: NODE-WISE")
    print("Baseline size:", BASELINE_SIZE)
    print("Refresh interval:", REFRESH_SECONDS, "seconds")

    while True:

        try:
            run_inference()

        except KeyboardInterrupt:
            print("\n[STOPPED] Inference engine stopped.")
            break

        except Exception as error:
            print("[INFERENCE ERROR]", repr(error))

        time.sleep(REFRESH_SECONDS)
