
"""
IoT-Fungal: Public Dataset Inspection
--------------------------------------
Inspects:
1. Real ESP32 warehouse sensor data
2. Beef e-nose dataset
3. Food Freshness e-nose dataset

Supports CSV, XLSX and XLS files.

Outputs:
- File-level summaries
- Column-level data types and missing values
- Numeric feature statistics
- MQ135 distributions
- Duplicate analysis
- Time-series suitability checks
- Feature compatibility mapping

Original datasets are never modified.
"""

from pathlib import Path
import json
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------
# 1. PROJECT PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"

# Beef dataset
BEEF_DIR = DATA_DIR / "raw" / "beef_enose"

# Food freshness dataset
FOOD_DIR = DATA_DIR / "raw" / "food_freshness"

# ESP32 dataset: supports both existing and recommended locations
WAREHOUSE_CANDIDATES = [
    DATA_DIR / "raw" / "warehouse_sensor_data.csv",
    DATA_DIR / "warehouse_sensor_data.csv",
]

# Output folder
OUTPUT_DIR = DATA_DIR / "inspection"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}

# ---------------------------------------------------------
# 2. FILE DISCOVERY
# ---------------------------------------------------------

def discover_files(folder):
    """Find supported data files recursively."""

    if not folder.exists():
        print(f"[WARNING] Folder not found: {folder}")
        return []

    files = []

    for path in folder.rglob("*"):
        if not path.is_file():
            continue

        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue

        # Ignore Excel temporary files
        if path.name.startswith("~$"):
            continue

        files.append(path)

    return sorted(files)


def find_warehouse_file():
    """Find the existing warehouse CSV."""

    for path in WAREHOUSE_CANDIDATES:
        if path.exists():
            return path

    print("[WARNING] Warehouse sensor CSV not found.")
    return None


# ---------------------------------------------------------
# 3. FILE READING
# ---------------------------------------------------------

def load_file(path):
    """Load CSV or Excel file safely."""

    try:
        if path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(path, encoding="latin1")

        elif path.suffix.lower() in {".xlsx", ".xls"}:
            df = pd.read_excel(path)

        else:
            return None

        # Remove accidental spaces from column names
        df.columns = [str(c).strip() for c in df.columns]

        # Remove completely empty rows and columns
        df = df.dropna(how="all")
        df = df.dropna(axis=1, how="all")

        return df

    except Exception as exc:
        print(f"[ERROR] Could not read {path.name}: {exc}")
        return None


# ---------------------------------------------------------
# 4. COLUMN IDENTIFICATION
# ---------------------------------------------------------

def normalize_name(name):
    """Normalize a column name for matching."""

    return (
        str(name)
        .strip()
        .lower()
        .replace("_", "")
        .replace("-", "")
        .replace(" ", "")
    )


def identify_columns(df):
    """Identify relevant sensor and time columns."""

    result = {}

    aliases = {
        "temperature": [
            "temperature", "temp", "tempc"
        ],
        "humidity": [
            "humidity", "relativehumidity", "rh"
        ],
        "mq135": [
            "mq135", "mq135raw", "mq135response",
            "mq135resistance", "mq135voltage"
        ],
        "time": [
            "timestamp", "datetime", "time",
            "minutes", "minute", "ticks",
            "elapsedtime"
        ],
        "label": [
            "class", "label", "quality",
            "freshness", "risklabel"
        ],
        "tvc": [
            "tvc", "totalviablecount"
        ],
    }

    normalized = {
        normalize_name(column): column
        for column in df.columns
    }

    for feature, possible_names in aliases.items():
        for alias in possible_names:
            if alias in normalized:
                result[feature] = normalized[alias]
                break

    return result


# ---------------------------------------------------------
# 5. TIME-SERIES INSPECTION
# ---------------------------------------------------------

def inspect_time_series(df, time_column):
    """Evaluate whether a candidate column can represent time."""

    if not time_column:
        return {
            "time_column_found": False,
            "time_numeric": False,
            "time_parseable_datetime": False,
            "time_unique_values": 0,
            "time_monotonic": False,
            "time_suitable": False,
            "time_notes": "No recognized time column."
        }

    series = df[time_column]

    result = {
        "time_column_found": True,
        "time_numeric": False,
        "time_parseable_datetime": False,
        "time_unique_values": int(series.nunique(dropna=True)),
        "time_monotonic": False,
        "time_suitable": False,
        "time_notes": ""
    }

    numeric = pd.to_numeric(series, errors="coerce")

    # Check whether values are numeric
    if numeric.notna().mean() >= 0.8:
        result["time_numeric"] = True

        valid = numeric.dropna()

        if len(valid) > 1:
            result["time_monotonic"] = bool(
                valid.is_monotonic_increasing
            )

        result["time_suitable"] = (
            len(valid) > 1
            and valid.nunique() > 1
            and result["time_monotonic"]
        )

        result["time_notes"] = (
            "Numeric time candidate. Confirm units and sampling interval."
        )

    else:
        # Try parsing actual datetime values
        parsed = pd.to_datetime(series, errors="coerce")

        if parsed.notna().mean() >= 0.8:
            result["time_parseable_datetime"] = True

            valid = parsed.dropna()

            result["time_monotonic"] = bool(
                valid.is_monotonic_increasing
            )

            result["time_suitable"] = (
                len(valid) > 1
                and valid.nunique() > 1
                and result["time_monotonic"]
            )

            result["time_notes"] = "Datetime sequence detected."

        else:
            result["time_notes"] = (
                "Time column found, but values could not be interpreted reliably."
            )

    return result


# ---------------------------------------------------------
# 6. NUMERIC FEATURE STATISTICS
# ---------------------------------------------------------

def numeric_statistics(df, source_name, file_name):
    """Calculate statistics for numeric columns."""

    numeric_df = df.select_dtypes(include=[np.number])

    rows = []

    for column in numeric_df.columns:

        values = numeric_df[column].dropna()

        if len(values) == 0:
            continue

        rows.append({
            "source": source_name,
            "file": file_name,
            "feature": column,
            "count": int(values.count()),
            "mean": float(values.mean()),
            "std": float(values.std()) if len(values) > 1 else 0.0,
            "min": float(values.min()),
            "25_percentile": float(values.quantile(0.25)),
            "median": float(values.median()),
            "75_percentile": float(values.quantile(0.75)),
            "max": float(values.max()),
            "unique_values": int(values.nunique()),
            "zero_variance": bool(values.nunique() <= 1)
        })

    return rows


# ---------------------------------------------------------
# 7. MQ135 DISTRIBUTION
# ---------------------------------------------------------

def mq135_statistics(df, columns, source_name, file_name):
    """Inspect MQ135 values when the feature exists."""

    column = columns.get("mq135")

    if not column:
        return None

    values = pd.to_numeric(df[column], errors="coerce").dropna()

    if values.empty:
        return None

    return {
        "source": source_name,
        "file": file_name,
        "mq135_column": column,
        "count": int(values.count()),
        "mean": float(values.mean()),
        "std": float(values.std()) if len(values) > 1 else 0.0,
        "min": float(values.min()),
        "median": float(values.median()),
        "max": float(values.max()),
        "unique_values": int(values.nunique()),
        "zero_variance": bool(values.nunique() <= 1),
        "q05": float(values.quantile(0.05)),
        "q25": float(values.quantile(0.25)),
        "q75": float(values.quantile(0.75)),
        "q95": float(values.quantile(0.95))
    }


# ---------------------------------------------------------
# 8. INSPECT ONE DATASET FILE
# ---------------------------------------------------------

def inspect_dataset(path, source_name):

    print("\n" + "=" * 75)
    print(f"SOURCE: {source_name}")
    print(f"FILE: {path.name}")
    print("=" * 75)

    df = load_file(path)

    if df is None:
        return None

    row_count, column_count = df.shape

    print(f"Rows: {row_count:,}")
    print(f"Columns: {column_count}")
    print(f"Duplicate rows: {df.duplicated().sum():,}")
    print(f"Missing cells: {df.isna().sum().sum():,}")

    print("\nCOLUMN NAMES:")
    print(list(df.columns))

    print("\nDATA TYPES:")
    print(df.dtypes.to_string())

    print("\nMISSING VALUES:")
    print(df.isna().sum().to_string())

    print("\nNUMERIC SUMMARY:")
    print(df.describe(include="all").transpose().to_string())

    columns = identify_columns(df)

    print("\nIDENTIFIED FEATURES:")
    print(columns)

    time_result = inspect_time_series(
        df, columns.get("time")
    )

    print("\nTIME-SERIES INSPECTION:")
    print(json.dumps(time_result, indent=4))

    # Feature availability
    feature_availability = {
        "temperature_available": "temperature" in columns,
        "humidity_available": "humidity" in columns,
        "mq135_available": "mq135" in columns,
        "time_available": "time" in columns,
        "label_available": "label" in columns,
        "tvc_available": "tvc" in columns,
    }

    print("\nFEATURE AVAILABILITY:")
    print(json.dumps(feature_availability, indent=4))

    summary = {
        "source": source_name,
        "file": str(path.relative_to(PROJECT_ROOT)),
        "rows": row_count,
        "columns": column_count,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "identified_columns": json.dumps(columns),
        **feature_availability,
        **time_result
    }

    column_rows = []

    for column in df.columns:
        column_rows.append({
            "source": source_name,
            "file": path.name,
            "column": column,
            "dtype": str(df[column].dtype),
            "missing_count": int(df[column].isna().sum()),
            "missing_percentage": round(
                df[column].isna().mean() * 100, 2
            ),
            "unique_values": int(df[column].nunique(dropna=True))
        })

    stats = numeric_statistics(
        df, source_name, path.name
    )

    mq_stats = mq135_statistics(
        df, columns, source_name, path.name
    )

    return {
        "summary": summary,
        "columns": column_rows,
        "numeric_stats": stats,
        "mq135": mq_stats
    }


# ---------------------------------------------------------
# 9. FEATURE COMPATIBILITY
# ---------------------------------------------------------

def create_compatibility_report(summaries):

    rows = []

    features = [
        "temperature_available",
        "humidity_available",
        "mq135_available",
        "time_available",
        "label_available",
        "tvc_available"
    ]

    for summary in summaries:

        row = {
            "source": summary["source"],
            "file": summary["file"]
        }

        for feature in features:
            row[feature] = summary.get(feature, False)

        row["time_suitable"] = summary.get(
            "time_suitable", False
        )

        rows.append(row)

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# 10. MAIN
# ---------------------------------------------------------

def main():

    print("\nIoT-FUNGAL DATASET INSPECTION")
    print(f"Project: {PROJECT_ROOT}")

    all_results = []

    # A. Real warehouse ESP32 data
    warehouse_file = find_warehouse_file()

    if warehouse_file:
        result = inspect_dataset(
            warehouse_file, "REAL_WAREHOUSE"
        )

        if result:
            all_results.append(result)

    # B. Beef e-nose dataset
    beef_files = discover_files(BEEF_DIR)

    if not beef_files:
        print(f"\n[WARNING] No beef dataset files found in {BEEF_DIR}")

    for path in beef_files:
        result = inspect_dataset(path, "BEEF_ENOSE")

        if result:
            all_results.append(result)

    # C. Food freshness dataset
    food_files = discover_files(FOOD_DIR)

    if not food_files:
        print(f"\n[WARNING] No food freshness files found in {FOOD_DIR}")

    for path in food_files:
        result = inspect_dataset(path, "FOOD_FRESHNESS")

        if result:
            all_results.append(result)

    if not all_results:
        print("\n[ERROR] No datasets were successfully inspected.")
        return

    # Combine reports
    summaries = [
        result["summary"] for result in all_results
    ]

    columns = [
        row
        for result in all_results
        for row in result["columns"]
    ]

    numeric_stats = [
        row
        for result in all_results
        for row in result["numeric_stats"]
    ]

    mq_stats = [
        result["mq135"]
        for result in all_results
        if result["mq135"] is not None
    ]

    # Save reports
    pd.DataFrame(summaries).to_csv(
        OUTPUT_DIR / "dataset_summary.csv", index=False
    )

    pd.DataFrame(columns).to_csv(
        OUTPUT_DIR / "column_inspection.csv", index=False
    )

    pd.DataFrame(numeric_stats).to_csv(
        OUTPUT_DIR / "numeric_statistics.csv", index=False
    )

    pd.DataFrame(mq_stats).to_csv(
        OUTPUT_DIR / "mq135_statistics.csv", index=False
    )

    compatibility = create_compatibility_report(summaries)

    compatibility.to_csv(
        OUTPUT_DIR / "feature_compatibility.csv", index=False
    )

    print("\n" + "=" * 75)
    print("DATASET INSPECTION COMPLETED")
    print("=" * 75)

    print(f"Successfully inspected files: {len(all_results)}")
    print(f"Reports saved in: {OUTPUT_DIR}")

    print("\nGENERATED REPORTS:")
    for filename in [
        "dataset_summary.csv",
        "column_inspection.csv",
        "numeric_statistics.csv",
        "mq135_statistics.csv",
        "feature_compatibility.csv"
    ]:
        print(f" - {filename}")

    print("\nFEATURE COMPATIBILITY:")
    print(compatibility.to_string(index=False))


if __name__ == "__main__":
    main()
