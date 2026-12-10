
"""
IoT-Fungal: Detailed Public Data Validation
-------------------------------------------
Validates:
1. Beef e-nose dataset
2. All Food Freshness sample CSV files
3. Real ESP32 warehouse dataset

Checks:
- Dataset dimensions
- Missing and duplicate records
- Zero and suspicious readings
- Class distribution and TVC relationship
- MQ135 statistical distributions
- Time-series ordering and sampling gaps
- Feature compatibility

Does not modify original datasets.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd

# =========================================================
# 1. PROJECT PATHS
# =========================================================

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

BEEF_DIR = DATA / "raw" / "beef_enose"
FOOD_DIR = DATA / "raw" / "food_freshness"

WAREHOUSE_CANDIDATES = [
    DATA / "raw" / "warehouse_sensor_data.csv",
    DATA / "warehouse_sensor_data.csv",
]

OUTPUT = DATA / "detailed_validation"
OUTPUT.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. FILE READING
# =========================================================

def read_dataset(path):

    try:
        if path.suffix.lower() == ".csv":
            try:
                df = pd.read_csv(path, encoding="utf-8-sig")
            except UnicodeDecodeError:
                df = pd.read_csv(path, encoding="latin1")

        elif path.suffix.lower() in [".xlsx", ".xls"]:
            df = pd.read_excel(path)

        else:
            return None

        df.columns = [str(c).strip() for c in df.columns]

        return df.dropna(how="all")

    except Exception as e:
        print(f"[ERROR] {path.name}: {e}")
        return None


def find_warehouse():

    for path in WAREHOUSE_CANDIDATES:
        if path.exists():
            return path

    return None


def find_files(folder):

    if not folder.exists():
        print(f"[WARNING] Missing folder: {folder}")
        return []

    return sorted(
        p for p in folder.rglob("*")
        if p.is_file()
        and p.suffix.lower() in [".csv", ".xlsx", ".xls"]
        and not p.name.startswith("~$")
    )


# =========================================================
# 3. GENERAL DATASET REPORT
# =========================================================

def general_report(df, source, filename):

    numeric = df.select_dtypes(include=np.number)

    return {
        "source": source,
        "file": filename,
        "rows": len(df),
        "columns": len(df.columns),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "numeric_columns": len(numeric.columns),
        "column_names": ", ".join(df.columns)
    }


# =========================================================
# 4. BEEF DATASET VALIDATION
# =========================================================

def validate_beef(path):

    print("\n" + "=" * 70)
    print("BEEF E-NOSE VALIDATION")
    print("=" * 70)

    df = read_dataset(path)

    if df is None:
        return [], [], []

    # Clean column-name whitespace
    df.columns = [c.strip() for c in df.columns]

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))

    # Numeric conversion
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="ignore")

    report = general_report(df, "BEEF_ENOSE", path.name)

    # Zero-value analysis
    zero_rows = []

    for col in [
        "Temperature", "Humidity", "Mq-135",
        "Mq-2", "Mq-3", "Mq-4", "Mq-5",
        "Mq-136", "Mq-137", "Mq-138"
    ]:

        if col not in df.columns:
            continue

        values = pd.to_numeric(df[col], errors="coerce")

        zero_rows.append({
            "source": "BEEF_ENOSE",
            "file": path.name,
            "feature": col,
            "zero_count": int((values == 0).sum()),
            "zero_percentage": round(
                (values == 0).mean() * 100, 3
            ),
            "minimum": values.min(),
            "maximum": values.max()
        })

    print("\nZERO VALUE ANALYSIS")

    for row in zero_rows:
        print(
            row["feature"],
            "zeros:", row["zero_count"],
            "percentage:", row["zero_percentage"]
        )

    # Class distribution
    class_rows = []

    if "class" in df.columns:

        print("\nCLASS DISTRIBUTION")

        counts = df["class"].value_counts().sort_index()

        for label, count in counts.items():

            percentage = count / len(df) * 100

            print(
                f"Class {label}: {count} records "
                f"({percentage:.2f}%)"
            )

            class_rows.append({
                "source": "BEEF_ENOSE",
                "class": label,
                "count": int(count),
                "percentage": round(percentage, 2)
            })

    # TVC relationship
    tvc_rows = []

    if {"class", "tvc"}.issubset(df.columns):

        tvc_summary = df.groupby("class")["tvc"].agg(
            ["count", "min", "mean", "max"]
        )

        print("\nTVC BY CLASS")
        print(tvc_summary)

        for label, row in tvc_summary.iterrows():

            tvc_rows.append({
                "class": label,
                "count": int(row["count"]),
                "tvc_min": row["min"],
                "tvc_mean": row["mean"],
                "tvc_max": row["max"]
            })

    # MQ135 statistics by class
    mq_class_rows = []

    if {"class", "Mq-135"}.issubset(df.columns):

        mq_summary = df.groupby("class")["Mq-135"].agg(
            ["count", "mean", "std", "min", "max", "nunique"]
        )

        print("\nMQ135 BY CLASS")
        print(mq_summary)

        for label, row in mq_summary.iterrows():

            mq_class_rows.append({
                "class": label,
                "count": int(row["count"]),
                "mq135_mean": row["mean"],
                "mq135_std": row["std"],
                "mq135_min": row["min"],
                "mq135_max": row["max"],
                "mq135_unique": int(row["nunique"])
            })

    return (
        [report],
        zero_rows,
        class_rows,
        tvc_rows,
        mq_class_rows
    )


# =========================================================
# 5. FOOD FRESHNESS VALIDATION
# =========================================================

def validate_food(path):

    df = read_dataset(path)

    if df is None:
        return None, None, None

    required = "MQ135"

    if required not in df.columns:
        print(f"[WARNING] MQ135 missing in {path.name}")
        return None, None, None

    ticks = pd.to_numeric(
        df["Ticks"], errors="coerce"
    ) if "Ticks" in df.columns else pd.Series(dtype=float)

    mq = pd.to_numeric(df["MQ135"], errors="coerce")

    tick_diff = ticks.diff().dropna()

    valid_diffs = tick_diff[tick_diff > 0]

    time_report = {
        "source": "FOOD_FRESHNESS",
        "file": path.name,
        "rows": len(df),
        "ticks_present": "Ticks" in df.columns,
        "tick_unique": int(ticks.nunique()),
        "tick_min": ticks.min(),
        "tick_max": ticks.max(),
        "median_gap_ms": (
            float(valid_diffs.median())
            if len(valid_diffs) else None
        ),
        "mean_gap_ms": (
            float(valid_diffs.mean())
            if len(valid_diffs) else None
        ),
        "minimum_gap_ms": (
            float(valid_diffs.min())
            if len(valid_diffs) else None
        ),
        "maximum_gap_ms": (
            float(valid_diffs.max())
            if len(valid_diffs) else None
        ),
        "non_increasing_gaps": int((tick_diff <= 0).sum()),
        "positive_gaps": int((tick_diff > 0).sum())
    }

    mq_report = {
        "source": "FOOD_FRESHNESS",
        "file": path.name,
        "rows": len(df),
        "mq135_mean": mq.mean(),
        "mq135_std": mq.std(),
        "mq135_min": mq.min(),
        "mq135_median": mq.median(),
        "mq135_max": mq.max(),
        "mq135_unique": int(mq.nunique()),
        "mq135_zero_count": int((mq == 0).sum()),
        "mq135_missing": int(mq.isna().sum()),
        "mq135_zero_variance": bool(mq.nunique() <= 1)
    }

    print(
        f"{path.name}: {len(df):,} records | "
        f"MQ135 mean={mq.mean():.2f} | "
        f"MQ135 std={mq.std():.2f}"
    )

    return (
        general_report(df, "FOOD_FRESHNESS", path.name),
        time_report,
        mq_report
    )


# =========================================================
# 6. WAREHOUSE VALIDATION
# =========================================================

def validate_warehouse(path):

    print("\n" + "=" * 70)
    print("REAL ESP32 WAREHOUSE DATA")
    print("=" * 70)

    df = read_dataset(path)

    if df is None:
        return None, None

    print("Shape:", df.shape)
    print("Columns:", list(df.columns))

    report = general_report(
        df, "REAL_WAREHOUSE", path.name
    )

    # Per-node analysis
    node_column = next(
        (c for c in df.columns if c.lower() == "node_id"),
        None
    )

    node_rows = []

    if node_column:

        for node, group in df.groupby(node_column):

            for feature in [
                "temperature",
                "humidity",
                "mq135_raw",
                "mq135_voltage"
            ]:

                if feature not in group.columns:
                    continue

                values = pd.to_numeric(
                    group[feature], errors="coerce"
                ).dropna()

                node_rows.append({
                    "node_id": node,
                    "feature": feature,
                    "records": len(values),
                    "mean": values.mean(),
                    "std": values.std(),
                    "min": values.min(),
                    "max": values.max(),
                    "unique_values": int(values.nunique()),
                    "zero_variance": bool(values.nunique() <= 1)
                })

    else:
        print("[WARNING] node_id column not detected.")

    print("\nNODE-SPECIFIC SUMMARY")

    if node_rows:
        print(pd.DataFrame(node_rows).to_string(index=False))

    return report, node_rows


# =========================================================
# 7. MAIN
# =========================================================

def main():

    all_general = []
    all_zero = []
    all_classes = []
    all_tvc = []
    all_beef_mq = []
    all_food_time = []
    all_food_mq = []
    all_nodes = []

    # Beef
    beef_files = find_files(BEEF_DIR)

    for path in beef_files:

        result = validate_beef(path)

        if result:
            general, zeros, classes, tvc, beef_mq = result

            all_general.extend(general)
            all_zero.extend(zeros)
            all_classes.extend(classes)
            all_tvc.extend(tvc)
            all_beef_mq.extend(beef_mq)

    # Food freshness
    print("\n" + "=" * 70)
    print("FOOD FRESHNESS FILE VALIDATION")
    print("=" * 70)

    food_files = find_files(FOOD_DIR)

    for path in food_files:

        result = validate_food(path)

        if result:
            general, time_data, mq_data = result

            if general:
                all_general.append(general)

            if time_data:
                all_food_time.append(time_data)

            if mq_data:
                all_food_mq.append(mq_data)

    # Warehouse
    warehouse = find_warehouse()

    if warehouse:

        general, nodes = validate_warehouse(warehouse)

        if general:
            all_general.append(general)

        all_nodes.extend(nodes)

    else:
        print("[WARNING] Warehouse dataset not found.")

    # Save all reports
    reports = {
        "dataset_overview.csv": all_general,
        "beef_zero_analysis.csv": all_zero,
        "beef_class_distribution.csv": all_classes,
        "beef_tvc_by_class.csv": all_tvc,
        "beef_mq135_by_class.csv": all_beef_mq,
        "food_time_series.csv": all_food_time,
        "food_mq135_summary.csv": all_food_mq,
        "warehouse_node_summary.csv": all_nodes
    }

    for filename, rows in reports.items():

        pd.DataFrame(rows).to_csv(
            OUTPUT / filename,
            index=False
        )

    print("\n" + "=" * 70)
    print("DETAILED VALIDATION COMPLETED")
    print("=" * 70)

    print("Food files inspected:", len(food_files))
    print("Beef files inspected:", len(beef_files))
    print("Output folder:", OUTPUT)

    for filename in reports:
        print(" -", filename)


if __name__ == "__main__":
    main()
