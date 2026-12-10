
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = (
    ROOT / "data" / "synthetic" / "synthetic_grain_mildew.csv"
)

MODEL_PATH = ROOT / "models" / "environmental_risk_xgboost.pkl"
ENCODER_PATH = ROOT / "models" / "risk_label_encoder.pkl"

OUTPUT_DIR = ROOT / "data" / "predictions"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
    print("IOT-FUNGAL SYNTHETIC MODEL INFERENCE TEST")
    print("=" * 65)

    # Load the synthetic dataset and saved artifacts
    df = pd.read_csv(DATA_PATH)
    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    # Select a small sample for pipeline verification
    sample = df.groupby("risk_class", group_keys=False).head(5)

    X = sample[FEATURES]

    # Generate predictions
    predictions_encoded = model.predict(X)
    predictions = encoder.inverse_transform(
        predictions_encoded.astype(int)
    )

    probabilities = model.predict_proba(X)

    results = sample[
        ["scenario_id", "timestamp", "risk_class"]
    ].copy()

    results["predicted_risk"] = predictions
    results["prediction_source"] = "SYNTHETIC_DEMO"

    # Add confidence values for each class
    for index, class_name in enumerate(encoder.classes_):
        results[f"probability_{class_name}"] = (
            probabilities[:, index].round(4)
        )

    results["prediction_matches_label"] = (
        results["risk_class"] == results["predicted_risk"]
    )

    output_path = OUTPUT_DIR / "synthetic_inference_test.csv"
    results.to_csv(output_path, index=False)

    print("\nMODEL LOADED SUCCESSFULLY")
    print("Input records:", len(sample))
    print("Input features:", len(FEATURES))

    print("\nPREDICTION RESULTS")
    print("-" * 65)
    print(
        results[
            [
                "scenario_id",
                "risk_class",
                "predicted_risk",
                "prediction_matches_label"
            ]
        ].to_string(index=False)
    )

    print("\nPREDICTION COUNTS")
    print(results["predicted_risk"].value_counts())

    print("\nPipeline agreement on selected synthetic records:",
          f"{results['prediction_matches_label'].mean() * 100:.2f}%")

    print("\nSaved output:", output_path)

    print("\nIMPORTANT:")
    print("These are synthetic-data demonstration predictions.")
    print("They do not establish real-world fungal detection accuracy.")
    print("Do not use this output as a prediction for ESP32 nodes.")

    print("\n" + "=" * 65)
    print("SYNTHETIC INFERENCE TEST COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
