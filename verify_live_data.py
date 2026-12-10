import pandas as pd
raw = pd.read_csv("data/raw/warehouse_sensor_data.csv")
pred = pd.read_csv("data/live_inference/live_predictions.csv")
raw["timestamp"] = pd.to_datetime(raw["timestamp"], utc=True)
pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
for node in ["NODE_01", "NODE_02", "NODE_03"]:
    r = raw[raw.node_id == node].sort_values("timestamp")
    p = pred[pred.node_id == node].sort_values("timestamp")
    baseline = r.head(30)
    eligible = r.iloc[30:]
    print("\n", node)
    print("Raw readings:", len(r))
    print("Baseline readings:", len(baseline))
    print("Eligible readings:", len(eligible))
    print("Saved predictions:", len(p))
    if not eligible.empty:
        print("First eligible:", eligible.timestamp.min())
        print("Last eligible:", eligible.timestamp.max())
    if not p.empty:
        print("First prediction:", p.timestamp.min())
        print("Last prediction:", p.timestamp.max())
