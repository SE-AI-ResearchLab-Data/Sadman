import os
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timedelta
from scipy.stats import entropy as scipy_entropy
from pathlib import Path

# === Config ===
THANOS_URL = "http://localhost:9090/api/v1/query_range"

END = datetime(2025, 3, 22, 16, 30)  # Update if needed
START = END - timedelta(days=14)
STEP = "1h"

BASE_DIR = Path(__file__).resolve().parents[3]

# Instances file (one instance per line)
# Update if needed
instances_path = (
    BASE_DIR
    / "results"
    / "2025_04_04_prometheus_data"
    / "00_preliminary_analysis"
    / "selected_instances.txt"
)

# Create a txt file in input dir with one metric per line
# Use the metrics that are common in all the instances (It can be found in results\2025_04_04_prometheus_data\00_preliminary_analysis\phase2_selected_instances_metrics.txt)
metrics_path = BASE_DIR / "inputs" / "univariate_analysis" / "filtered_metrics_2025_04_04.txt"

output_dir = BASE_DIR / "results" / "2025_04_04_prometheus_data" / "EDA" / "univariate_analysis"
output_file = output_dir / "univariate_analysis.xlsx"
metrics_txt = output_dir / "univariate_metrics.txt"
metrics_top60_std_rate_txt = output_dir / "univariate_metrics_top60_std_x_rate.txt"

os.makedirs(output_dir, exist_ok=True)

# -------------------------
# DO NOT OVERWRITE (ONLY ADDITION)
# -------------------------
if os.path.exists(output_file):
    print(f"Output Excel already exists, skipping (no overwrite): {output_file}")
    raise SystemExit(0)

# -------------------------
# Load TARGET_INSTANCES from txt (one per line)
# -------------------------
if not instances_path.exists():
    raise SystemExit(f"selected_instances.txt not found at: {instances_path}")

with open(instances_path, "r", encoding="utf-8") as f:
    TARGET_INSTANCES = {line.strip() for line in f if line.strip() and not line.strip().startswith("#")}

if not TARGET_INSTANCES:
    raise SystemExit(f"No instances found in: {instances_path}")

# === Load Metrics ===
with open(metrics_path, "r", encoding="utf-8") as f:
    metrics = [line.strip() for line in f if line.strip()]

def fetch_metric_data(metric: str):
    params = {
        "query": metric,
        "start": START.isoformat() + "Z",
        "end": END.isoformat() + "Z",
        "step": STEP
    }
    r = requests.get(THANOS_URL, params=params, timeout=60)
    r.raise_for_status()
    return r.json().get("data", {}).get("result", [])

# === Main Stats ===
rows = []
raw_rows = []

for metric in metrics:
    print(f"Querying: {metric}")
    try:
        results = fetch_metric_data(metric)
    except Exception as e:
        print(f"Request error for {metric}: {e}")
        continue

    for series in results:
        instance = series.get("metric", {}).get("instance", "unknown")
        if instance not in TARGET_INSTANCES:
            continue
        try:
            values = [
                (datetime.fromtimestamp(float(t)), float(v))
                for t, v in series.get("values", [])
                if v not in ("NaN", "Inf", "-Inf")
            ]
            if len(values) < 5:
                continue

            df = pd.DataFrame(values, columns=["timestamp", "value"])
            df["delta"] = df["value"].diff().abs()

            avg = df["value"].mean()
            std = df["value"].std()
            rate = df["delta"].mean()

            counts, _ = np.histogram(df["value"], bins=10)
            ent = scipy_entropy(counts[counts > 0])

            # Collect raw rows for export
            for ts, val in zip(df["timestamp"], df["value"]):
                raw_rows.append({
                    "timestamp": ts,
                    "metric": metric,
                    "instance": instance,
                    "value": val
                })

            rows.append({
                "metric": metric,
                "instance": instance,
                "avg": avg,
                "std": std,
                "rate_of_change": rate,
                "entropy": ent
            })
        except Exception as e:
            print(f"Error for {metric} @ {instance}: {e}")

df_main = pd.DataFrame(rows)
if df_main.empty:
    raise SystemExit("No data collected. Check metrics, instances, or Thanos window.")

df_main.dropna(inplace=True)

# === New: product column & sorts ===
df_main["std_x_rate"] = df_main["std"] * df_main["rate_of_change"]

# Full table sorted by the new product
df_sorted_std_rate = df_main.sort_values("std_x_rate", ascending=False)

# Keep existing 'Top_50_Percent' by rate_of_change (currently top ~25% via //4)
df_top = df_main.sort_values("rate_of_change", ascending=False).head(len(df_main) // 4)

df_raw = pd.DataFrame(raw_rows)

# New: top 60 unique metrics by std_x_rate (one best instance per metric)
top60_unique_metrics_series = (
    df_sorted_std_rate
    .drop_duplicates(subset=["metric"], keep="first")
    .head(60)["metric"]
)

# === Save Outputs ===
with pd.ExcelWriter(output_file, engine="xlsxwriter") as writer:
    df_main.to_excel(writer, sheet_name="Metric_Instance_Stats", index=False)
    df_top.to_excel(writer, sheet_name="Top_50_Percent", index=False)
    df_raw.to_excel(writer, sheet_name="Raw_Export_for_PowerBI", index=False)

    # New sheets
    df_sorted_std_rate.to_excel(writer, sheet_name="Sorted_by_STDxRate", index=False)
    (df_sorted_std_rate
        .drop_duplicates(subset=["metric"], keep="first")
        .head(60)
        .to_excel(writer, sheet_name="Top60_Unique_STDxRate", index=False))

print(f"Excel saved to: {output_file}")

# === Save Metric Lists ===
# Existing shortlist (by rate_of_change)
if os.path.exists(metrics_txt):
    print(f"Metrics TXT already exists, skipping (no overwrite): {metrics_txt}")
else:
    df_top["metric"].drop_duplicates().to_csv(metrics_txt, index=False, header=False)
    print(f"Metric shortlist saved to: {metrics_txt}")

# New shortlist (by std_x_rate)
if os.path.exists(metrics_top60_std_rate_txt):
    print(f"Top-60 metrics TXT already exists, skipping (no overwrite): {metrics_top60_std_rate_txt}")
else:
    top60_unique_metrics_series.to_csv(metrics_top60_std_rate_txt, index=False, header=False)
    print(f"Top-60 metrics by (std*rate) saved to: {metrics_top60_std_rate_txt}")
