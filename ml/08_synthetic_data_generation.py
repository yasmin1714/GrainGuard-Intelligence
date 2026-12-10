
"""
IoT-Fungal
Synthetic Grain Warehouse Environmental Dataset Generator

Purpose:
Generate simulated time-series sensor data for developing
an environmental fungal-risk estimation prototype.

IMPORTANT:
- This is synthetic data.
- Labels are generated from illustrative environmental rules.
- It does NOT represent experimentally confirmed fungal growth.
- Synthetic data must not be presented as real fungal observations.
"""

from pathlib import Path

import numpy as np
import pandas as pd

# =========================================================
# 1. CONFIGURATION
# =========================================================

ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "data" / "synthetic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "synthetic_grain_mildew.csv"

RANDOM_SEED = 42

NUMBER_OF_SCENARIOS = 30
READINGS_PER_SCENARIO = 240

SAMPLING_INTERVAL_MINUTES = 10

rng = np.random.default_rng(RANDOM_SEED)

# =========================================================
# 2. SCENARIO PROFILES
# =========================================================

# These profiles are illustrative simulation assumptions.
# They are NOT validated biological thresholds.

SCENARIOS = {
    "LOW_RISK": {
        "temperature_range": (20.0, 27.0),
        "humidity_range": (35.0, 55.0),
        "gas_range": (300, 900),
    },

    "MODERATE_RISK": {
        "temperature_range": (24.0, 31.0),
        "humidity_range": (55.0, 72.0),
        "gas_range": (650, 1500),
    },

    "HIGH_RISK": {
        "temperature_range": (26.0, 34.0),
        "humidity_range": (72.0, 90.0),
        "gas_range": (1100, 2200),
    },
}

# Equal scenario allocation across classes
CLASS_NAMES = list(SCENARIOS.keys())

SCENARIOS_PER_CLASS = NUMBER_OF_SCENARIOS // len(CLASS_NAMES)

# =========================================================
# 3. SENSOR TIME-SERIES GENERATOR
# =========================================================

def generate_sensor_series(
    start_value,
    lower_limit,
    upper_limit,
    size,
    noise_std,
    drift
):
    """
    Generate a time-varying sensor sequence using
    gradual drift and random noise.
    """

    noise = rng.normal(0, noise_std, size)

    gradual_drift = np.linspace(
        0,
        drift,
        size
    )

    random_walk = np.cumsum(
        rng.normal(0, noise_std * 0.12, size)
    )

    values = (
        start_value
        + gradual_drift
        + random_walk
        + noise
    )

    return np.clip(
        values,
        lower_limit,
        upper_limit
    )


# =========================================================
# 4. GENERATE ONE SCENARIO
# =========================================================

def generate_scenario(scenario_id, risk_class):

    profile = SCENARIOS[risk_class]

    count = READINGS_PER_SCENARIO

    # Choose independent starting points
    temperature_start = rng.uniform(
        *profile["temperature_range"]
    )

    humidity_start = rng.uniform(
        *profile["humidity_range"]
    )

    gas_start = rng.uniform(
        *profile["gas_range"]
    )

    temperature = generate_sensor_series(
        start_value=temperature_start,
        lower_limit=10,
        upper_limit=45,
        size=count,
        noise_std=0.35,
        drift=rng.uniform(-1.0, 1.0)
    )

    humidity = generate_sensor_series(
        start_value=humidity_start,
        lower_limit=15,
        upper_limit=98,
        size=count,
        noise_std=1.1,
        drift=rng.uniform(-3.0, 3.0)
    )

    mq135 = generate_sensor_series(
        start_value=gas_start,
        lower_limit=100,
        upper_limit=3000,
        size=count,
        noise_std=25,
        drift=rng.uniform(-80, 80)
    )

    timestamps = pd.date_range(
        start="2026-01-01 00:00:00",
        periods=count,
        freq=f"{SAMPLING_INTERVAL_MINUTES}min"
    )

    df = pd.DataFrame({
        "timestamp": timestamps,
        "scenario_id": scenario_id,
        "temperature": temperature,
        "humidity": humidity,
        "mq135_response": mq135,
    })

    return df


# =========================================================
# 5. GENERATE ALL SCENARIOS
# =========================================================

def generate_dataset():

    datasets = []

    scenario_number = 1

    for risk_class in CLASS_NAMES:

        for _ in range(SCENARIOS_PER_CLASS):

            scenario_id = f"SCENARIO_{scenario_number:03d}"

            df = generate_scenario(
                scenario_id,
                risk_class
            )

            df["risk_class"] = risk_class

            datasets.append(df)

            scenario_number += 1

    result = pd.concat(
        datasets,
        ignore_index=True
    )

    # Sort observations within each scenario
    result = result.sort_values(
        ["scenario_id", "timestamp"]
    ).reset_index(drop=True)

    return result


# =========================================================
# 6. FEATURE ENGINEERING
# =========================================================

def add_features(df):

    df = df.copy()

    grouped = df.groupby("scenario_id", sort=False)

    # First differences
    for feature in [
        "temperature",
        "humidity",
        "mq135_response"
    ]:

        df[f"{feature}_delta"] = grouped[feature].diff().fillna(0)

    # Rolling averages
    for feature in [
        "temperature",
        "humidity",
        "mq135_response"
    ]:

        df[f"{feature}_rolling_mean"] = (
            df.groupby("scenario_id")[feature]
            .transform(
                lambda s: s.rolling(
                    window=6,
                    min_periods=1
                ).mean()
            )
        )

    # Data provenance
    df["data_source"] = "SYNTHETIC_SIMULATION"

    return df


# =========================================================
# 7. VALIDATION
# =========================================================

def validate_dataset(df):

    print("\nDATASET VALIDATION")
    print("-" * 60)

    print("Total records:", len(df))
    print("Total columns:", len(df.columns))

    print("\nClass distribution:")
    print(df["risk_class"].value_counts())

    print("\nScenario distribution:")
    print(
        df.groupby("risk_class")["scenario_id"]
        .nunique()
    )

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nDuplicate rows:", df.duplicated().sum())

    print("\nFeature statistics:")
    print(
        df.select_dtypes(include=np.number)
        .describe()
        .round(3)
        .to_string()
    )

    assert df["scenario_id"].nunique() == NUMBER_OF_SCENARIOS

    assert df["risk_class"].nunique() == 3

    assert not df.isna().any().any()

    assert not df.duplicated().any()


# =========================================================
# 8. MAIN
# =========================================================

def main():

    print("=" * 65)
    print("IoT-FUNGAL SYNTHETIC DATA GENERATION")
    print("=" * 65)

    print("Generating environmental sensor sequences...")

    df = generate_dataset()

    print("Engineering time-series features...")

    df = add_features(df)

    validate_dataset(df)

    # Save CSV
    df.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n" + "=" * 65)
    print("SYNTHETIC DATA GENERATION COMPLETED")
    print("=" * 65)

    print("Saved to:", OUTPUT_FILE)

    print("\nFinal shape:", df.shape)

    print("\nSample records:")
    print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
