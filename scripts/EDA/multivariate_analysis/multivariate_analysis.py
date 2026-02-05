import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import openpyxl
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from pathlib import Path

# --- Configuration ---
THANOS_URL = "http://localhost:9090/api/v1"

# Define time range for overall analysis
end = datetime(2025, 3, 22, 16, 30)
start = end - timedelta(days=14)

# Step for initial metric query
step_seconds = 3600 # 1 hour

base_params = {
    'start': start.isoformat() + 'Z',
    'end': end.isoformat() + 'Z',
    'step': f'{int(step_seconds)}s'
}

BASE_DIR = Path(__file__).resolve().parents[3]
OUT_BASE_DIR = BASE_DIR / "results" / "2025_04_04_prometheus_data" / "EDA" / "multivariate_analysis"
OUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

def get_all_metric_names(thanos_url):
    """Fetches all available metric names from Thanos."""
    try:
        response = requests.get(f"{thanos_url}/label/__name__/values")
        response.raise_for_status()
        data = response.json()
        if data["status"] == "success":
            return data["data"]
        else:
            print(f"Error fetching metric names from Thanos: {data.get('error')}")
            return []
    except requests.exceptions.RequestException as e:
        print(f"Thanos query failed: {e}")
        return []

def query_thanos_range(metric_name, start_time, end_time, step, thanos_url):
    """Queries Thanos for a given metric over a time range."""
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
            series = data["data"]["result"][0] # Assuming one series per metric for simplicity
            values = [(datetime.fromtimestamp(float(t)), float(v)) for t, v in series["values"]]
            return pd.DataFrame(values, columns=["timestamp", metric_name]).set_index("timestamp")
        else:
            # print(f"No data or error for {metric_name}: {data.get('error', 'No result')}")
            return pd.DataFrame()
    except requests.exceptions.RequestException as e:
        print(f"Query failed for {metric_name}: {e}")
        return pd.DataFrame()

# --- Univariate Analysis ---
print("Performing univariate analysis...")

all_available_metrics = get_all_metric_names(THANOS_URL)
print(f"Found {len(all_available_metrics)} metrics available in Thanos.")

# Use all available metrics for univariate analysis
metrics_for_univariate_analysis = all_available_metrics
print(f"Analyzing {len(metrics_for_univariate_analysis)} metrics for univariate analysis.")

metric_stats = []
all_metric_data_univariate = pd.DataFrame()

if not metrics_for_univariate_analysis:
    print("No metrics available for univariate analysis. Exiting.")
    exit()

for metric in metrics_for_univariate_analysis:
    df_metric = query_thanos_range(metric, start, end, step_seconds, THANOS_URL)
    if not df_metric.empty:
        # Calculate basic statistics
        mean_val = df_metric[metric].mean()
        std_val = df_metric[metric].std()
        min_val = df_metric[metric].min()
        max_val = df_metric[metric].max()

        # Calculate rate of change (using diff and mean absolute change)
        rate_of_change = df_metric[metric].diff().abs().mean()

        metric_stats.append({
            'metric': metric,
            'mean': mean_val,
            'std': std_val,
            'min': min_val,
            'max': max_val,
            'rate_of_change': rate_of_change
        })
        
        # Prepare data for bivariate/multivariate analysis
        if all_metric_data_univariate.empty:
            all_metric_data_univariate = df_metric
        else:
            all_metric_data_univariate = pd.merge(all_metric_data_univariate, df_metric, left_index=True, right_index=True, how="outer")

stats_df = pd.DataFrame(metric_stats)

if stats_df.empty:
    print("No data collected for any metric. Exiting.")
    exit()

# Save univariate analysis results
_univar_csv = OUT_BASE_DIR / "univariate_analysis_results.csv"
if not _univar_csv.exists():
    stats_df.to_csv(_univar_csv, index=False)
    print("Saved univariate analysis results to univariate_analysis_results.csv")
else:
    print("Skipped writing univariate_analysis_results.csv (file already exists)")

# Filter top 60 metrics for bivariate analysis
# Criteria: prioritize metrics with higher variance and rate of change
stats_df['score'] = stats_df['std'].fillna(0) * stats_df['rate_of_change'].fillna(0) # Handle NaN std and rate_of_change
filtered_metrics_60 = stats_df.sort_values(by='score', ascending=False).head(60)['metric'].tolist()

print(f"Selected {len(filtered_metrics_60)} metrics for bivariate analysis.")
_bivar_txt = OUT_BASE_DIR / "metrics_for_bivariate_analysis.txt"
if not _bivar_txt.exists():
    with open(_bivar_txt, "w") as f:
        for metric in filtered_metrics_60:
            f.write(f"{metric}\n")
    print("Saved metrics for bivariate analysis to metrics_for_bivariate_analysis.txt")
else:
    print("Skipped writing metrics_for_bivariate_analysis.txt (file already exists)")

# --- Bivariate Analysis ---
print("Performing bivariate analysis...")

# Filter the collected data to only include the top 60 metrics
all_metric_data_bivariate = all_metric_data_univariate[filtered_metrics_60].copy()

# Clean and prepare data for correlation calculation
all_metric_data_bivariate.dropna(axis=1, how="all", inplace=True)
all_metric_data_bivariate.fillna(method="ffill", inplace=True)
all_metric_data_bivariate.fillna(method="bfill", inplace=True)
all_metric_data_bivariate.fillna(0, inplace=True)

if not all_metric_data_bivariate.empty and len(all_metric_data_bivariate.columns) > 1:
    correlation_matrix = all_metric_data_bivariate.corr()

    _corr_csv = OUT_BASE_DIR / "correlation_matrix_60_metrics.csv"
    if not _corr_csv.exists():
        correlation_matrix.to_csv(_corr_csv)
        print("Saved correlation matrix to correlation_matrix_60_metrics.csv")
    else:
        print("Skipped writing correlation_matrix_60_metrics.csv (file already exists)")

    plt.figure(figsize=(20, 18))
    sns.heatmap(correlation_matrix, annot=False, cmap="coolwarm", linewidths=.5)
    plt.title("Correlation Matrix of Top 60 Metrics")
    plt.tight_layout()

    _corr_png = OUT_BASE_DIR / "correlation_matrix_60_metrics.png"
    if not _corr_png.exists():
        plt.savefig(_corr_png)
        print("Saved correlation matrix heatmap to correlation_matrix_60_metrics.png")
    else:
        print("Skipped writing correlation_matrix_60_metrics.png (file already exists)")
    plt.close()

    # Filter 15 highly negatively correlated metrics.
    # We need to ensure we get unique metrics, not just pairs.
    flat_corr = correlation_matrix.unstack()
    negative_corr_series = flat_corr[(flat_corr < 0) & (flat_corr != -1.0)].sort_values(ascending=True)

    highly_negative_correlated_metrics_set = set()
    for (m1, m2), corr_val in negative_corr_series.items():
        if m1 != m2: # Exclude self-correlation
            highly_negative_correlated_metrics_set.add(m1)
            highly_negative_correlated_metrics_set.add(m2)
        if len(highly_negative_correlated_metrics_set) >= 15:
            break
    
    final_15_metrics = list(highly_negative_correlated_metrics_set)[:15]

    print(f"Selected {len(final_15_metrics)} highly negatively correlated metrics.")
    _multi_txt = OUT_BASE_DIR / "metrics_for_multivariate_analysis.txt"
    if not _multi_txt.exists():
        with open(_multi_txt, "w") as f:
            for metric in final_15_metrics:
                f.write(f"{metric}\n")
        print("Saved metrics for multivariate analysis to metrics_for_multivariate_analysis.txt")
    else:
        print("Skipped writing metrics_for_multivariate_analysis.txt (file already exists)")

    # --- Multivariate Analysis (Clustering) ---
    print("Performing multivariate analysis (clustering)...")
    # Filter the collected data to only include the 15 metrics for clustering
    all_metric_data_clustering = all_metric_data_univariate[final_15_metrics].copy()
    all_metric_data_clustering.dropna(axis=1, how="all", inplace=True)
    all_metric_data_clustering.fillna(method="ffill", inplace=True)
    all_metric_data_clustering.fillna(method="bfill", inplace=True)
    all_metric_data_clustering.fillna(0, inplace=True)

    if not all_metric_data_clustering.empty and len(all_metric_data_clustering.columns) > 1:
        # Standardize the data
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(all_metric_data_clustering)

        # Determine optimal number of clusters using Elbow Method (for demonstration)
        sse = []
        max_clusters = min(len(final_15_metrics), 10) # Max 10 clusters or number of metrics
        if max_clusters > 1:
            for k in range(1, max_clusters + 1):
                kmeans = KMeans(n_clusters=k, random_state=42, n_init=10) # n_init to suppress warning
                kmeans.fit(scaled_data)
                sse.append(kmeans.inertia_)

            plt.figure(figsize=(10, 6))
            plt.plot(range(1, max_clusters + 1), sse, marker='o')
            plt.title('Elbow Method for Optimal K')
            plt.xlabel('Number of Clusters (K)')
            plt.ylabel('SSE')
            plt.grid(True)

            _elbow_png = OUT_BASE_DIR / "elbow_method.png"
            if not _elbow_png.exists():
                plt.savefig(_elbow_png)
                print("Saved Elbow Method plot to elbow_method.png")
            else:
                print("Skipped writing elbow_method.png (file already exists)")
            plt.close()

            # Choose a reasonable K (e.g., 3 or 4, or based on elbow plot if clear)
            n_clusters = min(3, max_clusters) # Default to 3 clusters if possible
            if n_clusters > 0:
                kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
                clusters = kmeans.fit_predict(scaled_data)
                all_metric_data_clustering['Cluster'] = clusters

                # Visualize clusters (e.g., using PCA for 2D visualization)
                pca = PCA(n_components=2)
                principal_components = pca.fit_transform(scaled_data)
                pca_df = pd.DataFrame(data=principal_components, columns=['PC1', 'PC2'])
                pca_df['Cluster'] = clusters

                plt.figure(figsize=(10, 8))
                sns.scatterplot(x='PC1', y='PC2', hue='Cluster', data=pca_df, palette='viridis', s=100, alpha=0.7)
                plt.title(f'2D PCA of Metric Clusters (K={n_clusters})')
                plt.xlabel(f'Principal Component 1 ({pca.explained_variance_ratio_[0]*100:.2f}%)')
                plt.ylabel(f'Principal Component 2 ({pca.explained_variance_ratio_[1]*100:.2f}%)')
                plt.grid(True)

                _cluster_png = OUT_BASE_DIR / "metric_clusters_pca.png"
                if not _cluster_png.exists():
                    plt.savefig(_cluster_png)
                    print("Saved PCA cluster plot to metric_clusters_pca.png")
                else:
                    print("Skipped writing metric_clusters_pca.png (file already exists)")
                plt.close()
            else:
                print("Not enough clusters to perform KMeans.")
        else:
            print("Not enough metrics for clustering analysis.")
    else:
        print("Not enough data or columns for clustering analysis after cleaning.")
else:
    print("No data collected for bivariate or multivariate analysis.")

print("Script execution complete.")
