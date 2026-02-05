# EGM Health: Thanos, MinIO, and Docker Setup Guide

This document provides a comprehensive guide for setting up the data infrastructure using **Thanos**, **MinIO**, and **Docker**, followed by a multi-phase data analysis workflow for EGM Health datasets.

---

## 0. Project File Structure

This section outlines the directory structure of the EGM Health project.

```
EGM Health/
├── sakib/
│   ├── 00_tsdb_data_and_event_logs/
│   │   ├── 2025_04_04_prometheus_data/
│   │   ├── 2025_10_30_failure_data_prometheus/
│   │   └── 2025_11_12_pond_snapshots/
│   ├── 01_full_txt_data/
│   │   ├── 2025_04_04_prometheus_data/
│   │   ├── 2025_10_30_failure_data_prometheus/
│   │   └── 2025_11_12_pond_snapshots/
│   ├── 02_filtered_txt_data_by_instances/
│   │   ├── 2025_04_04_prometheus_data/
│   │   ├── 2025_10_30_failure_data_prometheus/
│   │   └── 2025_11_12_pond_snapshots/
│   ├── 03_filtered_txt_data_to_timestamped_CSVs/
│   │   ├── 2025_04_04_prometheus_data/
│   │   ├── 2025_10_30_failure_data_prometheus/
│   │   └── 2025_11_12_pond_snapshots/
│   ├── inputs/
│   ├── miscellaneous/
│   ├── results/
│   └── scripts/
│       ├── EDA/
│       ├── events-centric-patterns/
│       └── metric-value-forecasting/
```
---

## 1. Prerequisites

Before starting, ensure you have the following installed on your system:
*   **Docker**: [Install Docker Desktop](https://www.docker.com/products/docker-desktop/) and ensure it is running.

---

## 2. MinIO Setup

### 2.1 Download MinIO Client (mc)
1.  Download the MinIO console executable: [mc.exe](https://dl.min.io/client/mc/release/windows-amd64/mc.exe).
2.  Update your system's **PATH** environment variable to include the directory where `mc.exe` is located.

### 2.2 Initialize MinIO Server
1.  Create a working directory (e.g., `D:\2025_04_04_prometheus_data`).
2.  Open PowerShell in this directory and run the following command to start the MinIO container:

```powershell
docker run -p 9000:9000 -p 9001:9001 `
  --env MINIO_ROOT_USER=minioadmin `
  --env MINIO_ROOT_PASSWORD=minioadmin `
  --volume "${PWD}:/data" `
  quay.io/minio/minio `
  server /data --console-address ":9001"
```

> **Note**: This command creates a `data` folder in your directory and starts the MinIO server.

3.  Open a new PowerShell window and set the alias for your local MinIO instance:
```powershell
mc alias set local http://localhost:9000 minioadmin minioadmin
```

### 2.3 Configure MinIO via Browser
1.  Access the MinIO Console at [http://localhost:9001](http://localhost:9001).
2.  **Login Credentials**:
    *   **Username**: `minioadmin`
    *   **Password**: `minioadmin`
3.  Create a new bucket named `prometheus`.

---

## 3. Loading TSDB Data

### 3.1 Upload Prometheus TSDB Blocks
1.  Navigate to the directory containing your Prometheus TSDB data folder in PowerShell.
2.  Mirror the TSDB blocks to the MinIO bucket:
```powershell
mc mirror .\data local/prometheus
```
📦 This recursively copies all block folders (e.g., `01JNQF...`) to the `prometheus` bucket.

---

## 4. Thanos Configuration

### 4.1 Create Configuration Files
Create a directory (e.g., `C:\prometheus-data1-thanos-config`) and add the following two files:

#### `thanos-config.yaml`
This file configures Thanos to use MinIO as its S3 storage backend.
```yaml
type: S3
config:
  bucket: prometheus
  endpoint: host.docker.internal:9000
  access_key: minioadmin
  secret_key: minioadmin
  insecure: true
```

#### `docker-compose.yml`
This file defines the Thanos Store and Query services.
```yaml
version: '3.8'
services:
  store:
    image: quay.io/thanos/thanos:v0.34.1
    command:
      - store
      - --data-dir=/tmp
      - --objstore.config-file=/etc/thanos/config.yaml
      - --http-address=0.0.0.0:10902
      - --grpc-address=0.0.0.0:10901
    volumes:
      - ./thanos-config.yaml:/etc/thanos/config.yaml
  query:
    image: quay.io/thanos/thanos:v0.34.1
    command:
      - query
      - --http-address=0.0.0.0:9090
      - --grpc-address=0.0.0.0:10900
      - --store=store:10901
    ports:
      - "9090:9090"
    depends_on:
      - store
```

### 4.2 Start Thanos
1.  Open a Command Prompt in the directory containing these files.
2.  Run the following command:
```bash
docker-compose up
```
3.  Access the **Thanos Query UI** at [http://localhost:9090](http://localhost:9090).

---

## 5. Preliminary Data Analysis Workflow

Keep the docker containers running.

### Phase 1: Preliminary Analysis
1.  Open `00_phase1_preliminary_analysis.py`.
2.  Update the `OUT_DIR` and run the script.
3.  **Outputs**:
    *   `Instances_and_timespan.txt`: Contains instance names and data collection timeframes.
    *   `metrics.txt`: Lists all metrics in the dataset.

### Phase 2: Instance Selection
1.  Create `selected_instances.txt` in the appropriate results directory.
2.  List the EGMs to be analyzed (e.g., `EGM-Curve-Raja:8080`).
3.  Update `SELECTED_INSTANCES_FILE` and `OUT_DIR` in `00_phase_2_preliminary_data_analysis.py` and run it.

---

## 6. TSDB to CSV Conversion

### Step 1: Dump TSDB to OpenMetrics
Navigate to your TSDB data folder (ensure it is named `data`) and run:
```bash
promtool tsdb dump-openmetrics data > ..\..\01_full_txt_data\2025_04_04_prometheus_data\full_txt_data.txt
```

### Step 2: Filter Data by Instances
1.  Open `.\scripts\01_filter_txt_data_by_instances.py`.
2.  Update `input_path` and `output_path`.
3.  Run the script via terminal:
```bash
# Single instance
python 01_filter_txt_data_by_instances.py --instance EGM-Curve-Raja:8080

# Multiple instances
python 01_filter_txt_data_by_instances.py --instance EGM-Curve-Raja:8080 EGM-Curve-Sad:8080
```

### Step 3: Convert to Timestamped CSV
Update the paths (`INPUT_FILE`, `OUTPUT_DIR` and `TEMP_DIR`) in the conversion script and run it. This will generate one CSV per machine in the `03_filtered_txt_data_to_timestamped_CSVs` directory.

---

## 7. Exploratory Data Analysis (EDA)

Ensure the Docker containers are running before performing analysis:

| Analysis Type | Requirements | Output |
| :--- | :--- | :--- |
| **Univariate** | Update instance/metric paths and time range | Saved in `results` directory |
| **Bivariate** | Update time range and output path | Saved in `results` directory |
| **Multivariate** | Update time range and output path | Saved in `results` directory |

---

## 8. Metric Value Forecasting

Run the forecasting scripts by pointing to the specific EGM machine CSV:

```bash
# Example for Multivariate/Univariate Forecasting
python your_script.py --csv "D:\EGM Health\sakib\03_filtered_txt_data_to_timestamped_CSVs\2025_04_04_prometheus_data\EGM-Machine.csv"
```

---

## 9. Event-Centric Patterns

### Prerequisites
1.  Extract event names: Run `00_extract_event_names_from_event_logs.py`.
2.  Correct timestamps: Run `01_convert_to_pst`.

### Analysis Scripts
*   **Event Triggered Averaging**: Run `analyze_metrics_per_event-event_triggered_averaging.py`.
*   **Changepoint Detection**: Run `run_event_analysis_ag_events.py`.

> **Note**: For both scripts, ensure paths are updated and provide the metrics CSV location when prompted.
