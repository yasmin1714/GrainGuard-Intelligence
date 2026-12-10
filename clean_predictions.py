import pandas as pd
from pathlib import Path
prediction_file = Path("data/live_inference/live_predictions.csv")
event_file = Path("data/live_inference/anomaly_events.csv")
pred = pd.read_csv(prediction_file)
before = len(pred)
pred["timestamp"] = pd.to_datetime(
    pred["timestamp"], utc=True, errors="coerce"
)
pred = pred.dropna(subset=["timestamp", "node_id"])
pred = (
    pred.sort_values(["timestamp", "node_id"])
    .drop_duplicates(
        subset=["timestamp", "node_id"],
        keep="last"
    )
    .reset_index(drop=True)
)
pred["timestamp"] = pred["timestamp"].apply(
    lambda x: x.isoformat()
)
pred.to_csv(prediction_file, index=False)
events = pred[
    pred["classification"].astype(str).str.upper() == "ANOMALY"
].copy()
events.to_csv(event_file, index=False)
print("=" * 50)
print("PREDICTION CLEANUP COMPLETED")
print("=" * 50)
print("Before:", before)
print("After:", len(pred))
print("Removed duplicate rows:", before - len(pred))
print("\nPredictions per node:")
print(pred.groupby("node_id").size())
print("\nClassification counts:")
print(pred["classification"].value_counts())
