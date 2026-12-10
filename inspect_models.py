import json
from pathlib import Path
base = Path(__file__).resolve().parent
files = [
    base / "models/environmental_risk_metadata.json",
    base / "models/beef_experiment/model_metadata.json"
]
for path in files:
    print("\n", "=" * 60)
    print(path)
    if path.exists():
        print(json.dumps(json.loads(path.read_text()), indent=2))
    else:
        print("FILE NOT FOUND")
