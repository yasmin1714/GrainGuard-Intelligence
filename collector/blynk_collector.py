
import os
import csv
import time
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv

# ==========================================
# PROJECT CONFIGURATION
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parents[1]

load_dotenv(PROJECT_DIR / "config" / ".env")

# NEW: Use the same location as inference.py
DATA_DIR = PROJECT_DIR / "data" / "raw"
DATA_DIR.mkdir(parents=True, exist_ok=True)

CSV_FILE = DATA_DIR / "warehouse_sensor_data.csv"

# OLD CSV location
LEGACY_CSV_FILE = (
    PROJECT_DIR / "data" / "warehouse_sensor_data.csv"
)

BLYNK_URL = "https://blynk.cloud/external/api/getAll"

COLLECTION_INTERVAL = int(
    os.getenv("COLLECTION_INTERVAL", "60")
)

TIMEZONE = ZoneInfo(
    os.getenv("TIMEZONE", "Asia/Kolkata")
)

# ==========================================
# THREE WAREHOUSE NODES
# ==========================================

NODES = {
    "NODE_01": os.getenv("BLYNK_NODE1_TOKEN"),
    "NODE_02": os.getenv("BLYNK_NODE2_TOKEN"),
    "NODE_03": os.getenv("BLYNK_NODE3_TOKEN"),
}

# ==========================================
# CSV CONFIGURATION
# ==========================================

COLUMNS = [
    "timestamp",
    "node_id",
    "temperature",
    "humidity",
    "mq135_raw",
    "mq135_voltage",
    "blynk_node_id"
]


# ==========================================
# MIGRATE OLD CSV INTO NEW CSV
# ==========================================

def migrate_legacy_csv():

    if not LEGACY_CSV_FILE.exists():
        print("[INFO] No legacy CSV found. Migration skipped.")
        return

    print("\n[MIGRATION] Checking previous dataset...")

    existing_rows = []
    seen_keys = set()

    # Read destination CSV first
    if CSV_FILE.exists():

        with open(
            CSV_FILE, "r", newline="", encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            for row in reader:

                existing_rows.append(row)

                key = (
                    row.get("timestamp", ""),
                    row.get("node_id", "")
                )

                seen_keys.add(key)

    # Read legacy CSV and add only new records
    added = 0
    duplicates = 0

    with open(
        LEGACY_CSV_FILE, "r", newline="", encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            key = (
                row.get("timestamp", ""),
                row.get("node_id", "")
            )

            if not key[0] or not key[1]:
                print("[WARNING] Skipping row without timestamp/node ID")
                continue

            if key in seen_keys:
                duplicates += 1
                continue

            existing_rows.append(row)
            seen_keys.add(key)
            added += 1

    # Rewrite destination with merged data
    existing_rows.sort(
        key=lambda row: row.get("timestamp", "")
    )

    with open(
        CSV_FILE, "w", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS,
            extrasaction="ignore"
        )

        writer.writeheader()

        for row in existing_rows:
            writer.writerow({
                column: row.get(column, "")
                for column in COLUMNS
            })

    print("[MIGRATION] Completed successfully.")
    print(f"[MIGRATION] Old records added: {added}")
    print(f"[MIGRATION] Duplicates skipped: {duplicates}")
    print(f"[MIGRATION] Final records: {len(existing_rows)}")
    print(f"[MIGRATION] Destination: {CSV_FILE}")


# ==========================================
# INITIALIZE CSV
# ==========================================

def initialize_csv():

    if not CSV_FILE.exists():

        with open(
            CSV_FILE, "w", newline="", encoding="utf-8"
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=COLUMNS
            )

            writer.writeheader()

        print(f"[INFO] Created dataset: {CSV_FILE}")


# ==========================================
# FETCH DATA FROM BLYNK
# ==========================================

def fetch_node_data(node_id, auth_token):

    if not auth_token:
        print(f"[ERROR] Missing Auth Token for {node_id}")
        return None

    params = {
        "token": auth_token
    }

    try:

        response = requests.get(
            BLYNK_URL,
            params=params,
            timeout=15
        )

        response.raise_for_status()

        data = response.json()

        if "error" in data:
            print(f"[ERROR] Blynk API error for {node_id}: {data}")
            return None

        temperature = data.get("v0")
        humidity = data.get("v1")
        mq135_raw = data.get("v2")
        mq135_voltage = data.get("v3")
        blynk_node_id = data.get("v4", "")

        row = {
            "timestamp": datetime.now(TIMEZONE).isoformat(
                timespec="seconds"
            ),
            "node_id": node_id,
            "temperature": (
                float(temperature)
                if temperature is not None else ""
            ),
            "humidity": (
                float(humidity)
                if humidity is not None else ""
            ),
            "mq135_raw": (
                int(float(mq135_raw))
                if mq135_raw is not None else ""
            ),
            "mq135_voltage": (
                float(mq135_voltage)
                if mq135_voltage is not None else ""
            ),
            "blynk_node_id": str(blynk_node_id)
        }

        return row

    except requests.exceptions.RequestException as error:
        print(f"[ERROR] Connection failed for {node_id}: {error}")

    except (ValueError, TypeError) as error:
        print(f"[ERROR] Invalid sensor data for {node_id}: {error}")

    except Exception as error:
        print(f"[ERROR] Unexpected error for {node_id}: {error}")

    return None


# ==========================================
# SAVE DATA TO CSV
# ==========================================

def save_to_csv(rows):

    if not rows:
        return

    with open(
        CSV_FILE, "a", newline="", encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=COLUMNS
        )

        writer.writerows(rows)

    print(f"[SAVED] {len(rows)} node readings saved.")
    print(f"[INFO] Dataset: {CSV_FILE}")


# ==========================================
# COLLECT FROM ALL THREE NODES
# ==========================================

def collect_all_nodes():

    print("\n" + "=" * 55)
    print("       IoT-FUNGAL WAREHOUSE DATA COLLECTOR")
    print("=" * 55)

    collected_rows = []

    for node_id, token in NODES.items():

        print(f"\nFetching data from {node_id}...")

        row = fetch_node_data(node_id, token)

        if row is not None:

            collected_rows.append(row)

            print(f"Node ID       : {row['node_id']}")
            print(f"Temperature   : {row['temperature']} °C")
            print(f"Humidity      : {row['humidity']} %")
            print(f"MQ135 Raw     : {row['mq135_raw']}")
            print(f"MQ135 Voltage : {row['mq135_voltage']} V")
            print(f"Blynk Node ID : {row['blynk_node_id']}")

        else:
            print(f"[WARNING] No data collected from {node_id}")

    save_to_csv(collected_rows)


# ==========================================
# MAIN PROGRAM
# ==========================================

def main():

    print("Starting IoT-Fungal Data Collector...")

    missing_nodes = [
        node for node, token in NODES.items()
        if not token
    ]

    if missing_nodes:
        raise ValueError(
            f"Missing Blynk tokens for: {', '.join(missing_nodes)}"
        )

    # Migrate old data before starting collection
    migrate_legacy_csv()

    initialize_csv()

    print(f"Collection interval: {COLLECTION_INTERVAL} seconds")
    print(f"Dataset location: {CSV_FILE}")

    while True:

        start_time = time.time()

        collect_all_nodes()

        elapsed = time.time() - start_time

        sleep_time = max(
            0,
            COLLECTION_INTERVAL - elapsed
        )

        print(f"\nNext collection in {sleep_time:.1f} seconds.")

        time.sleep(sleep_time)


if __name__ == "__main__":
    main()
