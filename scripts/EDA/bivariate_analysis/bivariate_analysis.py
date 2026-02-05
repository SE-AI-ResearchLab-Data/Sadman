import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from pathlib import Path

# --- Configuration ---
THANOS_URL = "http://localhost:9090/api/v1"

# Define time range for overall analysis
#Update if needed
end = datetime(2025, 3, 22, 16, 30)
start = end - timedelta(days=14)

# Step for initial metric query
step_seconds = 3600  # 1 hour

base_params = {
    'start': start.isoformat() + 'Z',
    'end': end.isoformat() + 'Z',
    'step': f'{int(step_seconds)}s'
}

# -------------------------
# Relative paths (ONLY ADDITION)
# Script is in: E:\EGM Health\sakib\scripts\EDA\bivariate_analysis
# -------------------------
BASE_DIR = Path(__file__).resolve().parents[3]
OUTPUT_DIR = BASE_DIR / "results" / "2025_04_04_prometheus_data" / "EDA" / "bivariate_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CORR_MATRIX_PNG = OUTPUT_DIR / "metric_correlation_matrix.png"
PAIRPLOT_PNG = OUTPUT_DIR / "metric_pairplot.png"

def get_all_metric_names(thanos_url):
    try:
        response = requests.get(f"{thanos_url}/label/__name__/values")
        response.raise_for_status()
        data = response.json()
        if data["status"] == "success":
            return data["data"]
        else:
            print(f"Error fetching metric names: {data.get('error')}")
            return []
    except requests.exceptions.RequestException as e:
        print(f"Request failed: {e}")
        return []

def query_thanos_range(metric_name, start_time, end_time, step, thanos_url):
    query = f"avg_over_time({metric_name}[{int(step)}s])"
    params = {
        "query": query,
        "start": start_time.isoformat() + "Z",
        "end": end_time.isoformat() + "Z",
        "step": f"{int(step)}s"
    }
    try:
        response = requests.get(f"{thanos_url}/query_range", params=params)
        response.raise_for_status()
        data = response.json()
        if data["status"] == "success" and data["data"]["result"]:
            series = data["data"]["result"][0]
            values = [(datetime.fromtimestamp(float(t)), float(v)) for t, v in series["values"]]
            return pd.DataFrame(values, columns=["timestamp", metric_name]).set_index("timestamp")
        else:
            print(f"No data or error for {metric_name}: {data.get('error', 'No result')}")
            return pd.DataFrame()
    except requests.exceptions.RequestException as e:
        print(f"Query failed for {metric_name}: {e}")
        return pd.DataFrame()

# Get all available metrics
all_available_metrics = get_all_metric_names(THANOS_URL)

metrics_for_failure_prediction = [
    "windows_memory_available_bytes",
    "windows_memory_committed_bytes",
    "windows_process_cpu_time_total",
    "windows_process_io_bytes_total",
    "windows_tcp_connections_established",
    "up",
    "go_goroutines",
    "process_cpu_seconds_total",
    "process_resident_memory_bytes",
    "process_virtual_memory_bytes",
    "scrape_duration_seconds",
    "scrape_samples_scraped"
]

metrics_to_analyze = [m for m in metrics_for_failure_prediction if m in all_available_metrics]

print(f"Analyzing {len(metrics_to_analyze)} selected metrics.")

# --- Collect data for multivariate analysis ---
all_metric_data_for_analysis = pd.DataFrame()

for metric in metrics_to_analyze:
    print(f"Collecting data for {metric}...")
    df_metric = query_thanos_range(metric, start, end, step_seconds, THANOS_URL)
    if not df_metric.empty:
        if all_metric_data_for_analysis.empty:
            all_metric_data_for_analysis = df_metric
        else:
            all_metric_data_for_analysis = pd.merge(
                all_metric_data_for_analysis,
                df_metric,
                left_index=True,
                right_index=True,
                how="outer"
            )

print("Data collection complete.")

if not all_metric_data_for_analysis.empty:
    all_metric_data_for_analysis.dropna(axis=1, how="all", inplace=True)
    all_metric_data_for_analysis.fillna(method="ffill", inplace=True)
    all_metric_data_for_analysis.fillna(method="bfill", inplace=True)
    all_metric_data_for_analysis.fillna(0, inplace=True)

    print("Performing multivariate analysis...")
    if len(all_metric_data_for_analysis.columns) > 1:
        correlation_matrix = all_metric_data_for_analysis.corr()

        # ---- Correlation matrix (NO OVERWRITE) ----
        if not CORR_MATRIX_PNG.exists():
            plt.figure(figsize=(16, 14))
            sns.heatmap(correlation_matrix, annot=True, cmap="coolwarm", fmt=".2f", linewidths=.5)
            plt.title("Correlation Matrix of Selected Metrics")
            plt.tight_layout()
            plt.savefig(CORR_MATRIX_PNG)
            plt.close()
            print(f"Saved {CORR_MATRIX_PNG}")
        else:
            print(f"⚠️ File already exists, skipping: {CORR_MATRIX_PNG}")

        # ---- Pairplot (NO OVERWRITE) ----
        if "up" in correlation_matrix.columns:
            top_correlated_metrics = correlation_matrix["up"].abs().sort_values(ascending=False).index[1:6].tolist()
        elif len(all_metric_data_for_analysis.columns) > 1:
            top_correlated_metrics = all_metric_data_for_analysis.var().sort_values(ascending=False).index[:5].tolist()
        else:
            top_correlated_metrics = []

        if top_correlated_metrics:
            if not PAIRPLOT_PNG.exists():
                sns.pairplot(all_metric_data_for_analysis[top_correlated_metrics].dropna())
                plt.suptitle("Pairplot of Top Correlated Metrics", y=1.02)
                plt.tight_layout()
                plt.savefig(PAIRPLOT_PNG)
                plt.close()
                print(f"Saved {PAIRPLOT_PNG}")
            else:
                print(f"⚠️ File already exists, skipping: {PAIRPLOT_PNG}")

        # ---- Scatter plots (NO OVERWRITE) ----
        correlated_pairs = correlation_matrix.unstack().sort_values(kind="quicksort", ascending=False)
        correlated_pairs = correlated_pairs[correlated_pairs != 1.0]
        correlated_pairs = correlated_pairs[correlated_pairs.index.map(lambda x: x[0] != x[1])]

        unique_pairs = []
        plotted_pairs = set()
        for (idx1, idx2), value in correlated_pairs.items():
            if (idx1, idx2) not in plotted_pairs and (idx2, idx1) not in plotted_pairs:
                unique_pairs.append(((idx1, idx2), value))
                plotted_pairs.add((idx1, idx2))
                plotted_pairs.add((idx2, idx1))
            if len(unique_pairs) >= 5:
                break

        for i, ((metric1, metric2), correlation_value) in enumerate(unique_pairs):
            scatter_png = OUTPUT_DIR / f"scatter_plot_{i+1}.png"
            if scatter_png.exists():
                print(f"⚠️ File already exists, skipping: {scatter_png}")
                continue

            plt.figure(figsize=(10, 8))
            sns.scatterplot(data=all_metric_data_for_analysis, x=metric1, y=metric2)
            plt.title(f'{metric1} vs {metric2} (Correlation: {correlation_value:.2f})')
            plt.xlabel(metric1)
            plt.ylabel(metric2)
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(scatter_png)
            plt.close()
            print(f"Saved {scatter_png}")

else:
    print("No data collected for multivariate analysis.")

print("Script execution complete.")