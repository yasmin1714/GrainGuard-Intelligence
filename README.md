# GrainGuard Intelligence

**Multi-Node Warehouse Monitoring, Live Sensor Telemetry, and Environmental Anomaly Surveillance**

GrainGuard Intelligence is an end-to-end IoT and machine learning surveillance platform designed for early environmental anomaly detection in stored grain facilities. It combines a 3-node ESP32 + DHT11 + MQ135 hardware prototype, Blynk IoT Cloud telemetry, node-wise Isolation Forest anomaly detection, and an interactive 3D Digital Twin dashboard built with Streamlit and Plotly.

***Live Demo*** : https://www.youtube.com/shorts/S6Bl53s6W_I

---

## Key Features

- **Distributed Multi-Node Sensing:** Three independent ESP32 sensor nodes (`NODE_01`, `NODE_02`, `NODE_03`) deployed across baffled storage bays inside a scaled `48 × 30 × 11 cm` insulated warehouse prototype, sampling temperature, relative humidity, and MQ135 VOC/gas levels every 5 seconds.
- **Blynk IoT Cloud Telemetry:** Direct 2.4 GHz Wi-Fi streaming to Blynk IoT Cloud (`V0`–`V4` virtual pins) paired with a Python HTTPS collector (`collector/blynk_collector.py`) and independent hardware connectivity checks via `/external/api/isHardwareConnected`.
- **Hybrid Machine Learning & Anomaly Detection:**
  - **Live Anomaly Detection:** Node-specific Isolation Forest models (`models/live_anomaly/`) trained on real hardware baselines (`NORMAL` vs. `ANOMALY`).
  - **Synthetic Environmental Risk Evaluation:** XGBoost classifier (`95.69%` 5-fold scenario-wise cross-validation accuracy across `LOW_RISK`, `MODERATE_RISK`, `HIGH_RISK` regimes).
  - **Public E-Nose Benchmark & SHAP Explainability:** XGBoost classifier on the Mendeley Beef E-Nose dataset (`99.71%` test accuracy, `0.9956` macro-F1), with SHAP analysis confirming `MQ135` as the dominant gas-sensor predictor.
- **Interactive 3D Digital Twin & Surveillance Dashboard:** Streamlit workspace (`dashboard/app.py`) with 5-second auto-refresh, dark/light themes, 3D Plotly `Mesh3d` warehouse twin, 2D top-down floor plan, live sensor explorer, anomaly center, model registry, and one-click CSV/report exports.

---

## Prototype & Dashboard Gallery

### Physical Warehouse Prototype

| Interior Layout (`48 × 30 × 11 cm` Baffled Bays) | Exterior Kraft-Lined Insulated Enclosure |
| :---: | :---: |
| ![GrainGuard Prototype Interior](screenshots/WhatsApp%20Image%202026-12-10%20at%2016.37.14%20(1).jpeg) | ![GrainGuard Prototype Exterior](screenshots/WhatsApp%20Image%202026-12-10%20at%2016.37.14.jpeg) |

### Streamlit Intelligence Dashboard & 3D Digital Twin

#### Warehouse Overview & Live Telemetry
![Dashboard Overview](screenshots/1.png)

#### Interactive 3D Warehouse Digital Twin & 2D Floor Plan
| 3D Digital Twin (Dark Mode) | 2D Top-Down Floor Plan |
| :---: | :---: |
| ![3D Digital Twin Dark](screenshots/5.png) | ![2D Floor Plan](screenshots/6.png) |

| 3D Digital Twin (Light Mode) | Blynk IoT Cloud Device Fleet |
| :---: | :---: |
| ![3D Digital Twin Light](screenshots/18.png) | ![Blynk Device Fleet](screenshots/19.png) |

#### Live Sensor Explorer, Anomaly Center & Model Registry
| Live Sensor Explorer (MQ135 24h) | Anomaly Center Distribution |
| :---: | :---: |
| ![Live Sensor Explorer](screenshots/9.png) | ![Anomaly Center](screenshots/11.png) |

![Model Performance and Registry](screenshots/13.png)

---

## System Architecture

```text
ESP32 Nodes (NODE_01..03: DHT11 + MQ135)
   │  (2.4 GHz Wi-Fi, 5s interval, Blynk Virtual Pins V0–V4)
   ▼
Blynk IoT Cloud (HTTPS API + Hardware Status Endpoint)
   │
   ▼
Python Collector (collector/blynk_collector.py) ──▶ data/warehouse_sensor_data.csv
   │
   ▼
Live Inference Engine (inference/live_engine.py) ──▶ Node-wise Isolation Forest Models
   │
   ▼
Streamlit Dashboard & 3D Digital Twin (dashboard/app.py)
```

### Physical Prototype Geometry (`Origin 0,0,0` at Front-Left-Bottom)

| Structural Element | Dimensions | Coordinates (X, Y, Z) | Role |
| :--- | :--- | :--- | :--- |
| **Outer Warehouse Shell** | `48.0 × 30.0 × 11.0 cm` | `(0, 0, 0)` to `(48, 30, 11)` | 2.5 cm polystyrene foam + Kraft liner |
| **Internal Storage Volume** | `43.0 × 25.0 × 9.5 cm` | `(2.5, 2.5, 1.5)` to `(45.5, 27.5, 11.0)` | Three airflow-baffled storage bays |
| **Internal Partition A** | `13.5 × 2.5 × 7.5 cm` | `X: 14.5–17.0, Y: 2.5–16.0` | Separates Left Bay from Middle Bay |
| **Internal Partition B** | `17.5 × 2.5 × 7.5 cm` | `X: 27.5–30.0, Y: 10.0–27.5` | Separates Middle Bay from Right Bay |
| **NODE_01 (Left Bay)** | ESP32 + DHT11 + MQ135 | `X = 6.5, Y = 16.0, Z = 2.0 cm` | Front-left compartment probe |
| **NODE_02 (Middle Bay)** | ESP32 + DHT11 + MQ135 | `X = 21.5, Y = 13.0, Z = 2.0 cm` | Central compartment probe |
| **NODE_03 (Right Bay)** | ESP32 + DHT11 + MQ135 | `X = 35.5, Y = 13.0, Z = 2.0 cm` | Rear-right compartment probe |

### Blynk Virtual Pin Mapping

| Virtual Pin | Datastream | Type | Range | Sensor Source |
| :--- | :--- | :--- | :--- | :--- |
| `V0` | `Temperature` | Double | `-10` to `80 °C` | DHT11 ambient air temperature (GPIO 4) |
| `V1` | `Humidity` | Double | `0` to `100 %` | DHT11 relative humidity (GPIO 4) |
| `V2` | `MQ135_Raw` | Integer | `0` to `4095` | 12-bit ESP32 ADC raw gas response (GPIO 34) |
| `V3` | `MQ135_Voltage` | Double | `0.0` to `3.3 V` | Converted analog sensor output voltage |
| `V4` | `Node_ID` | String | `NODE_01..03` | Hardware zone identifier |

---

## Machine Learning Results

| Pipeline | Dataset / Split | Best Model | Key Metric |
| :--- | :--- | :--- | :--- |
| **Live Warehouse Anomaly Detection** | Real ESP32 Telemetry (362 records, 269 inferences) | Node-wise Isolation Forest | `268 NORMAL`, `1 ANOMALY` (`-0.1061` score on `NODE_01`) |
| **Synthetic Grain-Mildew Risk** | 30 independent scenarios (`7,200` records, 5-fold scenario CV) | XGBoost Classifier | `95.69%` accuracy, `0.96` macro-F1 |
| **Public Beef E-Nose Benchmark** | Mendeley Data (`20,815` records, 4 classes, leakage-free split) | XGBoost Classifier | `99.71%` accuracy, `0.9956` macro-F1 (`MQ135` top SHAP feature) |

---

## Repository Structure

```text
GrainGuard-Intelligence/
├── collector/
│   └── blynk_collector.py          # Polls Blynk Cloud HTTPS API & logs telemetry CSV
├── dashboard/
│   ├── app.py                      # Main Streamlit 3D Digital Twin & surveillance UI
│   └── app_backup.py               # Previous dashboard snapshot
├── inference/
│   └── live_engine.py              # Node-wise Isolation Forest live inference engine
├── ml/                             # Preprocessing, feature engineering, training & evaluation scripts
├── models/                         # Saved Isolation Forest, XGBoost, and benchmark model artifacts
├── data/                           # Live telemetry, synthetic scenarios, and evaluation outputs
├── reports/                        # Confusion matrices, feature importance & CV reports
├── screenshots/                    # Prototype photos & dashboard screenshots
├── requirements.txt                # Python dependencies
├── audit_predictions.py            # Prediction log auditing utility
├── clean_predictions.py            # Prediction log cleanup utility
├── inspect_models.py               # Model artifact inspection script
└── verify_live_data.py             # Live CSV telemetry verification script
```

---

## Getting Started

### 1. Clone & Install Dependencies

```bash
git clone https://github.com/yasmin1714/GrainGuard-Intelligence.git
cd GrainGuard-Intelligence
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Configure Environment Variables

Create `.env` (or `config/.env`, both excluded from Git) with your Blynk device tokens:

```env
BLYNK_SERVER_URL=https://blynk.cloud
BLYNK_NODE1_TOKEN=your_node_1_token
BLYNK_NODE2_TOKEN=your_node_2_token
BLYNK_NODE3_TOKEN=your_node_3_token
BLYNK_TOKEN_NODE_01=your_node_1_token
BLYNK_TOKEN_NODE_02=your_node_2_token
BLYNK_TOKEN_NODE_03=your_node_3_token
```

### 3. Run the Pipeline

```bash
# Terminal 1: Collect live telemetry from Blynk Cloud
python collector/blynk_collector.py

# Terminal 2: Run live Isolation Forest inference
python inference/live_engine.py

# Terminal 3: Launch the Streamlit 3D Digital Twin dashboard
streamlit run dashboard/app.py
```

---

## Project Team

- **Faculty Guide:** Dr. Vandana Sharma (Department of School of Sciences, CHRIST (Deemed to be University), Delhi NCR)
- **Team Members:**
  - Arpan Maiti (`25225006`)
  - Morgan John (`25225014`)
  - Devaragattu Yasmin (`25225010`)
