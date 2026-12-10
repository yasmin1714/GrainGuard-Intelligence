
"""
IoT-FUNGAL
Dataset Analysis and Quality Assessment

Purpose:
1. Load warehouse sensor readings.
2. Analyze readings from all three nodes.
3. Check missing values and duplicates.
4. Analyze sensor distributions.
5. Examine correlations.
6. Save visualizations for future ML development.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "warehouse_sensor_data.csv"
)

OUTPUT_DIR = os.path.join(BASE_DIR, "ml", "analysis_results")

os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")


# ==========================================
# 1. LOAD DATASET
# ==========================================

print("\n" + "=" * 60)
print("       IoT-FUNGAL DATASET ANALYSIS")
print("=" * 60)

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

df = pd.read_csv(DATA_PATH)

print("\n[1] DATASET INFORMATION")
print("-" * 60)

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five records:")
print(df.head())


# ==========================================
# 2. DATA TYPE CONVERSION
# ==========================================

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

numeric_columns = [
    "temperature",
    "humidity",
    "mq135_raw",
    "mq135_voltage"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")


# ==========================================
# 3. MISSING VALUES
# ==========================================

print("\n[2] MISSING VALUE ANALYSIS")
print("-" * 60)

print(df.isnull().sum())

print("\nTotal missing values:", df.isnull().sum().sum())


# ==========================================
# 4. DUPLICATE RECORDS
# ==========================================

print("\n[3] DUPLICATE ANALYSIS")
print("-" * 60)

duplicates = df.duplicated().sum()

print("Duplicate records:", duplicates)


# ==========================================
# 5. STATISTICAL SUMMARY
# ==========================================

print("\n[4] STATISTICAL SUMMARY")
print("-" * 60)

print(df[numeric_columns].describe().round(3))

df[numeric_columns].describe().to_csv(
    os.path.join(OUTPUT_DIR, "statistical_summary.csv")
)


# ==========================================
# 6. NODE-WISE ANALYSIS
# ==========================================

print("\n[5] NODE-WISE ANALYSIS")
print("-" * 60)

node_summary = df.groupby("node_id")[
    numeric_columns
].agg(["count", "mean", "std", "min", "max"])

print(node_summary.round(3))

node_summary.to_csv(
    os.path.join(OUTPUT_DIR, "node_summary.csv")
)

print("\nRecords per node:")
print(df["node_id"].value_counts())


# ==========================================
# 7. SENSOR DISTRIBUTION
# ==========================================

print("\n[6] SENSOR DISTRIBUTION ANALYSIS")
print("-" * 60)

for col in numeric_columns:

    plt.figure(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=col,
        kde=len(df) >= 2,
        bins=min(20, max(1, len(df)))
    )

    plt.title(f"Distribution of {col}")
    plt.xlabel(col)
    plt.ylabel("Frequency")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, f"{col}_distribution.png")
    )

    plt.close()


# ==========================================
# 8. NODE-WISE SENSOR COMPARISON
# ==========================================

print("\n[7] NODE COMPARISON")
print("-" * 60)

for col in numeric_columns:

    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="node_id",
        y=col
    )

    plt.title(f"{col} Comparison Across Nodes")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, f"{col}_node_comparison.png")
    )

    plt.close()


# ==========================================
# 9. CORRELATION ANALYSIS
# ==========================================

print("\n[8] CORRELATION ANALYSIS")
print("-" * 60)

correlation = df[numeric_columns].corr()

print(correlation.round(3))

if len(df) >= 2:

    plt.figure(figsize=(8, 6))

    sns.heatmap(
        correlation,
        annot=True,
        cmap="coolwarm",
        fmt=".2f"
    )

    plt.title("Sensor Feature Correlation")

    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    )

    plt.close()


# ==========================================
# 10. TIME-SERIES ANALYSIS
# ==========================================

print("\n[9] TIME-SERIES ANALYSIS")
print("-" * 60)

time_df = df.dropna(subset=["timestamp"]).sort_values("timestamp")

for col in numeric_columns:

    plt.figure(figsize=(10, 5))

    for node in time_df["node_id"].dropna().unique():

        node_data = time_df[time_df["node_id"] == node]

        plt.plot(
            node_data["timestamp"],
            node_data[col],
            marker="o",
            label=node
        )

    plt.title(f"{col} Over Time")
    plt.xlabel("Timestamp")
    plt.ylabel(col)
    plt.legend()

    plt.xticks(rotation=30)
    plt.tight_layout()

    plt.savefig(
        os.path.join(OUTPUT_DIR, f"{col}_timeseries.png")
    )

    plt.close()


# ==========================================
# 11. DATA QUALITY CHECK
# ==========================================

print("\n[10] BASIC SENSOR QUALITY CHECK")
print("-" * 60)

checks = {
    "temperature": (df["temperature"].between(-10, 80)),
    "humidity": (df["humidity"].between(0, 100)),
    "mq135_raw": (df["mq135_raw"].between(0, 4095)),
    "mq135_voltage": (df["mq135_voltage"].between(0, 3.3))
}

for col, condition in checks.items():

    invalid_count = (
        df[col].notna() & ~condition
    ).sum()

    print(f"{col}: {invalid_count} invalid readings")


# ==========================================
# 12. FINAL REPORT
# ==========================================

print("\n" + "=" * 60)
print("              FINAL ANALYSIS REPORT")
print("=" * 60)

print("Total records:", len(df))
print("Number of nodes:", df["node_id"].nunique())
print("Missing values:", df.isnull().sum().sum())
print("Duplicate records:", duplicates)

print("\nNode distribution:")
print(df["node_id"].value_counts().to_string())

print("\nAnalysis results saved at:")
print(OUTPUT_DIR)

print("\nDataset analysis completed successfully!")
print("=" * 60)
