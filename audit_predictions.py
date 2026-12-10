import pandas as pd
raw = pd.read_csv("data/raw/warehouse_sensor_data.csv")
pred = pd.read_csv("data/live_inference/live_predictions.csv")
for df in [raw, pred]:
    df["timestamp"] = pd.to_datetime(
        df["timestamp"], utc=True, errors="coerce"
    )
print("=" * 60)
print("PREDICTION DUPLICATE AUDIT")
print("=" * 60)
for node in ["NODE_01", "NODE_02", "NODE_03"]:
    r = raw[raw.node_id == node].dropna(
        subset=["timestamp"]
    ).sort_values("timestamp")
    p = pred[pred.node_id == node].dropna(
        subset=["timestamp"]
    ).sort_values("timestamp")
    r_unique = r.drop_duplicates(
        subset=["node_id", "timestamp"], keep="last"
    )
    p_unique = p.drop_duplicates(
        subset=["node_id", "timestamp"], keep="last"
    )
    print(f"\n{node}")
    print("-" * 40)
    print("Raw rows:", len(r))
    print("Unique raw readings:", len(r_unique))
    print("Eligible unique readings:", max(0, len(r_unique) - 30))
    print("Prediction rows:", len(p))
    print("Unique predictions:", len(p_unique))
    print("Duplicate prediction rows:", len(p) - len(p_unique))
    raw_keys = set(zip(r_unique.node_id, r_unique.timestamp))
    pred_keys = set(zip(p_unique.node_id, p_unique.timestamp))
    print("Predictions matching raw data:", len(raw_keys & pred_keys))
    print("Predictions missing from raw data:", len(pred_keys - raw_keys))
    print("\nDuplicate prediction timestamps:")
    duplicates = p[
        p.duplicated(["node_id", "timestamp"], keep=False)
    ]
    if duplicates.empty:
        print("None")
    else:
        print(duplicates[
            ["timestamp", "node_id", "classification"]
        ].to_string(index=False))
