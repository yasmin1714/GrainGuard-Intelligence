
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "raw" / "warehouse_sensor_data.csv"
OUTPUT_DIR = ROOT / "data" / "node_health"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_READINGS = 20

SENSOR_COLUMNS = [
    "temperature",
    "humidity",
    "mq135_raw",
    "mq135_voltage"
]


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)
    df.columns = df.columns.str.strip().str.lower()

    required = ["node_id", "timestamp"]

    for column in required:
        if column not in df.columns:
            raise ValueError(f"Missing required column: {column}")

    df["timestamp"] = pd.to_datetime(
        df["timestamp"], errors="coerce"
    )

    for column in SENSOR_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            )

    return df


def analyse_node(node_id, group):
    result = {
        "node_id": node_id,
        "total_records": len(group),
        "missing_sensor_values": 0,
        "duplicate_records": int(group.duplicated().sum()),
        "first_reading": group["timestamp"].min(),
        "last_reading": group["timestamp"].max(),
        "collection_span_minutes": np.nan
    }

    valid_times = group["timestamp"].dropna()

    if len(valid_times) >= 2:
        span = valid_times.max() - valid_times.min()
        result["collection_span_minutes"] = (
            span.total_seconds() / 60
        )

    variation_count = 0
    available_count = 0

    for column in SENSOR_COLUMNS:
        if column not in group.columns:
            result[f"{column}_unique"] = 0
            result[f"{column}_std"] = np.nan
            result[f"{column}_missing"] = len(group)
            continue

        values = group[column]

        result[f"{column}_unique"] = int(
            values.nunique(dropna=True)
        )
        result[f"{column}_std"] = values.std()
        result[f"{column}_missing"] = int(values.isna().sum())

        result["missing_sensor_values"] += int(
            values.isna().sum()
        )

        if values.notna().any():
            available_count += 1

            if values.nunique(dropna=True) > 1:
                variation_count += 1

    result["available_sensor_features"] = available_count
    result["varying_sensor_features"] = variation_count

    enough_data = len(group) >= MIN_READINGS
    has_variation = variation_count > 0

    if not enough_data and not has_variation:
        status = "INSUFFICIENT_DATA_AND_NO_VARIATION"
    elif not enough_data:
        status = "INSUFFICIENT_DATA"
    elif not has_variation:
        status = "NO_VARIATION"
    else:
        status = "REQUIRES_MONITORING"

    result["node_status"] = status

    return result


def analyse_collection_gaps(df):
    rows = []

    for node_id, group in df.groupby("node_id"):
        times = (
            group["timestamp"]
            .dropna()
            .sort_values()
        )

        if len(times) < 2:
            rows.append({
                "node_id": node_id,
                "timestamp_count": len(times),
                "median_interval_seconds": np.nan,
                "maximum_gap_seconds": np.nan,
                "gap_count_over_2min": np.nan
            })
            continue

        intervals = times.diff().dt.total_seconds().dropna()

        rows.append({
            "node_id": node_id,
            "timestamp_count": len(times),
            "median_interval_seconds": intervals.median(),
            "maximum_gap_seconds": intervals.max(),
            "gap_count_over_2min": int(
                (intervals > 120).sum()
            )
        })

    return pd.DataFrame(rows)


def main():
    print("=" * 65)
    print("IOT-FUNGAL ESP32 NODE HEALTH ANALYSIS")
    print("=" * 65)

    df = load_data()

    print("\nDATASET OVERVIEW")
    print("-" * 65)
    print("Total records:", len(df))
    print("Total nodes:", df["node_id"].nunique())
    print("Columns:", list(df.columns))

    results = []

    for node_id, group in df.groupby("node_id"):
        results.append(analyse_node(node_id, group))

    summary = pd.DataFrame(results)

    gaps = analyse_collection_gaps(df)

    summary_path = OUTPUT_DIR / "node_health_summary.csv"
    gaps_path = OUTPUT_DIR / "node_collection_gaps.csv"

    summary.to_csv(summary_path, index=False)
    gaps.to_csv(gaps_path, index=False)

    report_lines = [
        "IOT-FUNGAL NODE HEALTH REPORT",
        "=" * 65,
        f"Total records: {len(df)}",
        f"Total nodes: {df['node_id'].nunique()}",
        "",
        "NODE STATUS",
        "-" * 65
    ]

    for _, row in summary.iterrows():
        report_lines.append(
            f"{row['node_id']}: {row['node_status']}"
        )
        report_lines.append(
            f"  Records: {row['total_records']}"
        )
        report_lines.append(
            f"  Varying sensor features: "
            f"{row['varying_sensor_features']}"
        )
        report_lines.append(
            f"  Missing sensor values: "
            f"{row['missing_sensor_values']}"
        )
        report_lines.append(
            f"  Duplicate records: {row['duplicate_records']}"
        )

    report_lines.extend([
        "",
        "COLLECTION GAP ANALYSIS",
        "-" * 65,
        gaps.to_string(index=False),
        "",
        "INTERPRETATION",
        "-" * 65,
        "This analysis describes data availability and variation.",
        "It does not diagnose fungal contamination.",
        "Insufficient or constant readings are not proof that a",
        "sensor is faulty or that warehouse conditions are normal.",
        "No anomaly-detection model was fitted."
    ])

    report_path = OUTPUT_DIR / "node_health_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("\n".join(report_lines))

    print("\nNODE HEALTH SUMMARY")
    print("-" * 65)

    display_columns = [
        "node_id",
        "total_records",
        "varying_sensor_features",
        "missing_sensor_values",
        "duplicate_records",
        "node_status"
    ]

    print(summary[display_columns].to_string(index=False))

    print("\nCOLLECTION GAP ANALYSIS")
    print("-" * 65)
    print(gaps.to_string(index=False))

    print("\nFILES SAVED")
    print(summary_path)
    print(gaps_path)
    print(report_path)

    print("\n" + "=" * 65)
    print("NODE HEALTH ANALYSIS COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
