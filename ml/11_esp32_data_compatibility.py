
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

WAREHOUSE_CANDIDATES = [
    ROOT / "data" / "raw" / "warehouse_sensor_data.csv",
    ROOT / "data" / "warehouse_sensor_data.csv",
]

SYNTHETIC_PATH = (
    ROOT / "data" / "synthetic" / "synthetic_grain_mildew.csv"
)

OUTPUT_DIR = ROOT / "data" / "compatibility"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_READINGS_PER_NODE = 20

def locate_warehouse_file():
    for path in WAREHOUSE_CANDIDATES:
        if path.exists():
            return path

    raise FileNotFoundError(
        "Warehouse CSV not found. Checked:\n" +
        "\n".join(str(p) for p in WAREHOUSE_CANDIDATES)
    )


def load_data():
    warehouse_path = locate_warehouse_file()

    print(f"Warehouse data: {warehouse_path}")

    warehouse = pd.read_csv(warehouse_path)
    synthetic = pd.read_csv(SYNTHETIC_PATH)

    warehouse.columns = warehouse.columns.str.strip().str.lower()
    synthetic.columns = synthetic.columns.str.strip().str.lower()

    return warehouse, synthetic


def numeric_summary(series):
    values = pd.to_numeric(series, errors="coerce").dropna()

    if values.empty:
        return {
            "count": 0,
            "min": np.nan,
            "max": np.nan,
            "mean": np.nan,
            "std": np.nan,
            "unique_values": 0
        }

    return {
        "count": len(values),
        "min": values.min(),
        "max": values.max(),
        "mean": values.mean(),
        "std": values.std(),
        "unique_values": values.nunique()
    }


def compare_environmental_ranges(warehouse, synthetic):
    rows = []

    for feature in ["temperature", "humidity"]:
        if feature not in warehouse.columns:
            rows.append({
                "feature": feature,
                "warehouse_min": np.nan,
                "warehouse_max": np.nan,
                "synthetic_min": synthetic[feature].min(),
                "synthetic_max": synthetic[feature].max(),
                "range_overlap": "FEATURE_MISSING"
            })
            continue

        real_values = pd.to_numeric(
            warehouse[feature], errors="coerce"
        ).dropna()

        if real_values.empty:
            overlap = "NO_VALID_READINGS"
            real_min = np.nan
            real_max = np.nan
        else:
            real_min = real_values.min()
            real_max = real_values.max()

            syn_min = synthetic[feature].min()
            syn_max = synthetic[feature].max()

            overlap = (
                "OVERLAP"
                if max(real_min, syn_min) <= min(real_max, syn_max)
                else "NO_OVERLAP"
            )

        rows.append({
            "feature": feature,
            "warehouse_min": real_min,
            "warehouse_max": real_max,
            "synthetic_min": synthetic[feature].min(),
            "synthetic_max": synthetic[feature].max(),
            "range_overlap": overlap
        })

    return pd.DataFrame(rows)


def inspect_nodes(warehouse):
    if "node_id" not in warehouse.columns:
        raise ValueError(
            "The warehouse CSV must contain a node_id column."
        )

    required_features = [
        "temperature",
        "humidity",
        "mq135_raw",
        "mq135_voltage"
    ]

    rows = []

    for node_id, group in warehouse.groupby("node_id"):
        row = {
            "node_id": node_id,
            "record_count": len(group),
            "enough_readings": len(group) >= MIN_READINGS_PER_NODE
        }

        for feature in required_features:
            if feature in group.columns:
                summary = numeric_summary(group[feature])

                row[f"{feature}_min"] = summary["min"]
                row[f"{feature}_max"] = summary["max"]
                row[f"{feature}_mean"] = summary["mean"]
                row[f"{feature}_std"] = summary["std"]
                row[f"{feature}_unique"] = summary["unique_values"]
            else:
                row[f"{feature}_min"] = np.nan
                row[f"{feature}_max"] = np.nan
                row[f"{feature}_mean"] = np.nan
                row[f"{feature}_std"] = np.nan
                row[f"{feature}_unique"] = 0

        variation_features = [
            "temperature",
            "humidity",
            "mq135_raw"
        ]

        available = [
            feature for feature in variation_features
            if feature in group.columns
        ]

        has_variation = any(
            pd.to_numeric(group[feature], errors="coerce")
            .nunique(dropna=True) > 1
            for feature in available
        )

        row["has_sensor_variation"] = has_variation

        if len(group) < MIN_READINGS_PER_NODE:
            row["node_status"] = "INSUFFICIENT_DATA"
        elif not has_variation:
            row["node_status"] = "NO_SENSOR_VARIATION"
        else:
            row["node_status"] = "REQUIRES_FURTHER_VALIDATION"

        rows.append(row)

    return pd.DataFrame(rows)


def create_compatibility_report(warehouse, synthetic, node_summary,
                                range_comparison):
    report = []

    report.append("IOT-FUNGAL DATA COMPATIBILITY REPORT")
    report.append("=" * 65)

    report.append(f"Warehouse records: {len(warehouse)}")
    report.append(
        f"Warehouse nodes: {warehouse['node_id'].nunique()}"
    )
    report.append(f"Synthetic records: {len(synthetic)}")
    report.append(
        f"Synthetic scenarios: {synthetic['scenario_id'].nunique()}"
    )

    report.append("\n1. ENVIRONMENTAL FEATURE COMPARISON")
    report.append("-" * 65)

    for _, row in range_comparison.iterrows():
        report.append(
            f"{row['feature']}: {row['range_overlap']}"
        )
        report.append(
            f"  Warehouse range: {row['warehouse_min']} "
            f"to {row['warehouse_max']}"
        )
        report.append(
            f"  Synthetic range: {row['synthetic_min']} "
            f"to {row['synthetic_max']}"
        )

    report.append("\n2. MQ135 COMPATIBILITY")
    report.append("-" * 65)
    report.append(
        "Synthetic model feature: mq135_response"
    )
    report.append(
        "Warehouse features: mq135_raw and/or mq135_voltage"
    )
    report.append(
        "STATUS: NOT DIRECTLY COMPATIBLE"
    )
    report.append(
        "A calibration or validated feature transformation is "
        "required before using warehouse MQ135 readings."
    )

    report.append("\n3. NODE DATA QUALITY")
    report.append("-" * 65)

    for _, row in node_summary.iterrows():
        report.append(
            f"{row['node_id']}: {row['record_count']} records | "
            f"{row['node_status']}"
        )

    report.append("\n4. INFERENCE DECISION")
    report.append("-" * 65)
    report.append(
        "Real warehouse inference using the synthetic model "
        "is currently BLOCKED."
    )
    report.append(
        "Reasons: MQ135 feature-scale mismatch and the need "
        "to validate real sensor inputs."
    )
    report.append(
        "Node anomaly detection remains a separate analysis."
    )
    report.append(
        "Synthetic predictions must not be reported as "
        "confirmed fungal presence."
    )

    report_path = OUTPUT_DIR / "compatibility_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(report))

    print("\n".join(report))
    print(f"\nReport saved: {report_path}")


def main():
    print("=" * 65)
    print("IOT-FUNGAL ESP32 DATA COMPATIBILITY ANALYSIS")
    print("=" * 65)

    warehouse, synthetic = load_data()

    print("\nWarehouse shape:", warehouse.shape)
    print("Synthetic shape:", synthetic.shape)

    node_summary = inspect_nodes(warehouse)

    range_comparison = compare_environmental_ranges(
        warehouse, synthetic
    )

    node_path = OUTPUT_DIR / "node_data_quality.csv"
    range_path = OUTPUT_DIR / "environmental_range_comparison.csv"

    node_summary.to_csv(node_path, index=False)
    range_comparison.to_csv(range_path, index=False)

    create_compatibility_report(
        warehouse,
        synthetic,
        node_summary,
        range_comparison
    )

    print("\n" + "=" * 65)
    print("COMPATIBILITY ANALYSIS COMPLETED")
    print("=" * 65)
    print(f"Node summary: {node_path}")
    print(f"Range comparison: {range_path}")


if __name__ == "__main__":
    main()
