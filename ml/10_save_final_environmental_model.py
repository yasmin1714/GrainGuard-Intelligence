
from pathlib import Path
import json
import joblib
import pandas as pd

from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "synthetic" / "synthetic_grain_mildew.csv"
MODEL_DIR = ROOT / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "environmental_risk_xgboost.pkl"
ENCODER_PATH = MODEL_DIR / "risk_label_encoder.pkl"
METADATA_PATH = MODEL_DIR / "environmental_risk_metadata.json"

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

def main():
    print("=" * 65)
    print("FINAL ENVIRONMENTAL RISK MODEL TRAINING")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH)

    if not set(FEATURES + ["risk_class", "scenario_id"]).issubset(df.columns):
        raise ValueError("Required columns are missing from the dataset.")

    X = df[FEATURES].copy()
    y = df["risk_class"].copy()

    encoder = LabelEncoder()
    y_encoded = encoder.fit_transform(y)

    model = XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1
    )

    print(f"Training records: {len(df)}")
    print(f"Independent scenarios: {df['scenario_id'].nunique()}")
    print(f"Features: {len(FEATURES)}")

    model.fit(X, y_encoded)

    joblib.dump(model, MODEL_PATH)
    joblib.dump(encoder, ENCODER_PATH)

    metadata = {
        "model_name": "XGBoost Environmental Risk Classifier",
        "model_type": "synthetic_environmental_risk",
        "training_records": int(len(df)),
        "scenario_count": int(df["scenario_id"].nunique()),
        "features": FEATURES,
        "classes": encoder.classes_.tolist(),
        "training_data": "synthetic_grain_mildew.csv",
        "data_source": "SYNTHETIC_SIMULATION",
        "validation_note": (
            "Cross-validation metrics are synthetic-only. "
            "Real-world fungal-risk performance has not been established."
        )
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nMODEL SAVED SUCCESSFULLY")
    print("-" * 65)
    print(f"Model:    {MODEL_PATH}")
    print(f"Encoder:  {ENCODER_PATH}")
    print(f"Metadata: {METADATA_PATH}")

    print("\nModel classes:")
    for label in encoder.classes_:
        print(f"- {label}")

    print("\nThis model is trained on synthetic data only.")
    print("Do not interpret its predictions as confirmed fungal presence.")

if __name__ == "__main__":
    main()
