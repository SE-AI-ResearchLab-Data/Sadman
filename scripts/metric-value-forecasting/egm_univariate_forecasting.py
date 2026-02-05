# """
# EGM Univariate Forecasting
# --------------------------

# This script focuses on isolated, metric-by-metric forecasting without any
# contextual features. For each of the 5 target metrics we:

# 1. Split the metric series by time (TRAIN_FRACTION).
# 2. Fit ARIMA, Prophet, and Chronos using only the metric history.
# 3. Compute error metrics (MSE, RMSE, nRMSE_mean, MAPE, SMAPE).
# 4. Save per-model errors into `error_metrics_univariate.csv`.
# 5. Save actual vs prediction plots (prediction_plots_univariate/*.png).
# 6. Compare the univariate errors against the multivariate PCA results stored in
#    `error_metrics_pca40.csv` to discuss contextual vs. isolated performance.
# 7. Persist the contextual vs. isolated MAPE comparison table into
#    `mape_comparison_univariate_vs_multivariate.csv`.
# """

# import warnings

# warnings.filterwarnings("ignore")

# import os
# import re
# from math import sqrt
# from typing import Dict, List

# import matplotlib

# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# from sklearn.metrics import mean_squared_error

# # -------------------------------------------------------------------
# # Configuration
# # -------------------------------------------------------------------

# CSV_PATH = r"E:\EGM Health\sakib\03_filtered_txt_data_to_timestamped_CSVs\2025_04_04_prometheus_data\IGTEGM-30MUQJTK_8080.csv"
# TIMESTAMP_COL = "timestamp"

# TARGET_COLUMNS = [
#     "process_cpu_seconds_total__job_pushProxy",
#     "windows_memory_committed_bytes__job_pushProxy",
#     "windows_memory_available_bytes__job_pushProxy",
#     "windows_process_io_bytes_total__creating_process_id_3012__job_pushProxy__mode_read__process_tvnserver__process_id_5192",
#     "windows_process_cpu_time_total__creating_process_id_0__job_pushProxy__mode_privileged__process_Idle__process_id_0",
# ]

# TRAIN_FRACTION = 0.8
# ERROR_OUTPUT = "error_metrics_univariate.csv"
# MULTIVARIATE_ERROR_PATH = "error_metrics_pca40.csv"
# MAPE_COMPARISON_OUTPUT = "mape_comparison_univariate_vs_multivariate.csv"
# PLOT_DIR = "prediction_plots_univariate"
# ERROR_BAR_DIR = "error_barcharts"

# USE_ARIMA = True
# USE_PROPHET = True
# USE_CHRONOS = True

# # -------------------------------------------------------------------
# # Optional imports (ARIMA, Prophet, Chronos)
# # -------------------------------------------------------------------
# try:
#     from pmdarima import auto_arima

#     PMDARIMA_AVAILABLE = True
# except Exception:
#     PMDARIMA_AVAILABLE = False

# try:
#     from prophet import Prophet

#     PROPHET_AVAILABLE = True
# except Exception:
#     PROPHET_AVAILABLE = False

# try:
#     from chronos import Chronos2Pipeline

#     CHRONOS_AVAILABLE = True
# except Exception:
#     CHRONOS_AVAILABLE = False

# CHRONOS_PIPELINE = None


# def get_chronos_pipeline():
#     """Lazy-load the Chronos pipeline so we do it at most once."""
#     global CHRONOS_PIPELINE
#     if CHRONOS_PIPELINE is None:
#         if not CHRONOS_AVAILABLE:
#             raise ImportError(
#                 "chronos-forecasting is not installed. Please `pip install chronos-forecasting`."
#             )
#         CHRONOS_PIPELINE = Chronos2Pipeline.from_pretrained(
#             "s3://autogluon/chronos-2",
#             device_map="cpu",
#         )
#     return CHRONOS_PIPELINE


# # -------------------------------------------------------------------
# # Utilities
# # -------------------------------------------------------------------
# def train_test_split_time(df: pd.DataFrame, frac: float):
#     n = len(df)
#     split_idx = max(1, int(n * frac))
#     train_df = df.iloc[:split_idx].copy()
#     test_df = df.iloc[split_idx:].copy()
#     return train_df, test_df


# def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
#     mse = mean_squared_error(y_true, y_pred)
#     rmse = sqrt(mse)

#     mean_abs_true = np.mean(np.abs(y_true))
#     nrmse_mean = rmse / mean_abs_true if mean_abs_true != 0 else np.nan

#     nonzero_mask = y_true != 0
#     if np.any(nonzero_mask):
#         mape = (
#             np.mean(
#                 np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])
#             )
#             * 100
#         )
#     else:
#         mape = np.nan

#     denom = np.abs(y_true) + np.abs(y_pred)
#     valid = denom != 0
#     if np.any(valid):
#         smape = np.mean(2.0 * np.abs(y_true[valid] - y_pred[valid]) / denom[valid]) * 100
#     else:
#         smape = np.nan

#     return {
#         "mse": mse,
#         "rmse": rmse,
#         "nrmse_mean": nrmse_mean,
#         "mape": mape,
#         "smape": smape,
#     }


# def sanitize_filename(name: str) -> str:
#     safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
#     return safe or "metric"


# def metric_display_name(metric: str) -> str:
#     """Trim everything after '__' for concise plot labels."""
#     return metric.split("__")[0] if "__" in metric else metric


# def plot_mape_barchart(results_df: pd.DataFrame, metrics: List[str], output_path: str, chart_title: str):
#     if results_df.empty or "mape" not in results_df.columns:
#         print("No data available to draw MAPE bar chart.")
#         return

#     df = results_df.copy()
#     df["model_base"] = df["model"].str.split("_").str[0]
#     pivot = df.pivot_table(index="metric", columns="model_base", values="mape", aggfunc="first")

#     metric_order = [metric for metric in metrics if metric in pivot.index]
#     if not metric_order:
#         print("No overlapping metrics for MAPE bar chart.")
#         return

#     preferred_order = ["ARIMA", "Prophet", "Chronos"]
#     model_order = [m for m in preferred_order if m in pivot.columns]
#     model_order += [m for m in pivot.columns if m not in model_order]

#     x = np.arange(len(metric_order))
#     width = 0.8 / max(1, len(model_order))

#     plt.figure(figsize=(12, 5))
#     for idx, model in enumerate(model_order):
#         values = [pivot.loc[metric, model] if (metric in pivot.index and model in pivot.columns) else np.nan for metric in metric_order]
#         positions = x - 0.4 + width / 2 + idx * width
#         plt.bar(positions, values, width=width, label=model)

#     display_labels = [metric_display_name(metric) for metric in metric_order]
#     plt.xticks(x, display_labels, rotation=20, ha="right")
#     plt.ylabel("MAPE (%)")
#     plt.title(chart_title)
#     plt.legend()
#     plt.tight_layout()

#     os.makedirs(os.path.dirname(output_path), exist_ok=True)
#     plt.savefig(output_path)
#     plt.close()
#     print(f"Saved MAPE bar chart to: {output_path}")


# def generate_prediction_plots(plot_entries: List[Dict], output_dir: str = PLOT_DIR):
#     if not plot_entries:
#         print("\nNo prediction plots to generate.")
#         return

#     os.makedirs(output_dir, exist_ok=True)
#     print(f"\nSaving prediction plots into: {output_dir}")

#     for entry in plot_entries:
#         timestamps = entry["timestamps"]
#         actual = entry["actual"]
#         preds = entry["predictions"]

#         display_name = metric_display_name(entry["metric"])

#         plt.figure(figsize=(12, 4))
#         plt.plot(timestamps, actual, label="Actual", color="black", linewidth=1.5)

#         for model_name, model_preds in preds.items():
#             plt.plot(timestamps, model_preds, label=model_name, linewidth=1.2)

#         plt.title(f"{display_name} Predictions")
#         plt.xlabel("Timestamp")
#         plt.ylabel(display_name)
#         plt.legend()
#         plt.tight_layout()

#         safe_name = sanitize_filename(entry["metric"])
#         out_path = os.path.join(output_dir, f"{safe_name}_predictions.png")
#         plt.savefig(out_path)
#         plt.close()
#         print(f"  Saved plot: {out_path}")


# # -------------------------------------------------------------------
# # Forecasting helpers
# # -------------------------------------------------------------------
# def forecast_arima_univariate(y_train: np.ndarray, test_len: int):
#     if not PMDARIMA_AVAILABLE:
#         raise ImportError("pmdarima is not installed. Please `pip install pmdarima`.")

#     model = auto_arima(
#         y_train,
#         start_p=1,
#         start_q=1,
#         max_p=3,
#         max_q=3,
#         seasonal=False,
#         stepwise=True,
#         suppress_warnings=True,
#         error_action="ignore",
#         trace=False,
#     )
#     return model.predict(n_periods=test_len)


# def forecast_prophet_univariate(train_df: pd.DataFrame, test_df: pd.DataFrame):
#     if not PROPHET_AVAILABLE:
#         raise ImportError("prophet is not installed. Please `pip install prophet`.")

#     m = Prophet()
#     m.fit(train_df[["ds", "y"]])

#     full_df = pd.concat([train_df[["ds"]], test_df[["ds"]]], axis=0)
#     forecast_df = m.predict(full_df)
#     n_train = len(train_df)
#     return forecast_df["yhat"].values[n_train:]


# def forecast_chronos_univariate(train_df: pd.DataFrame, test_df: pd.DataFrame):
#     pipeline = get_chronos_pipeline()
#     prediction_length = len(test_df)
#     future_df = test_df.drop(columns=["target"])

#     pred_df = pipeline.predict_df(
#         train_df,
#         future_df=future_df,
#         prediction_length=prediction_length,
#         quantile_levels=[0.5],
#         id_column="id",
#         timestamp_column="timestamp",
#         target="target",
#     )

#     if "predictions" in pred_df.columns:
#         return pred_df["predictions"].values
#     if "0.5" in pred_df.columns:
#         return pred_df["0.5"].values
#     raise RuntimeError("Chronos output does not contain 'predictions' or '0.5' column.")


# # -------------------------------------------------------------------
# # Comparison helper
# # -------------------------------------------------------------------
# def compare_with_multivariate(
#     univariate_csv: str,
#     multivariate_csv: str,
#     mape_output_csv: str,
# ):
#     if not os.path.exists(multivariate_csv):
#         print(f"\nMultivariate metrics file '{multivariate_csv}' not found. Skipping comparison.")
#         return

#     try:
#         uni_df = pd.read_csv(univariate_csv)
#         multi_df = pd.read_csv(multivariate_csv)
#     except Exception as exc:
#         print(f"\nFailed to read comparison files: {exc}")
#         return

#     if uni_df.empty or multi_df.empty:
#         print("\nCannot compare: one of the metrics files is empty.")
#         return

#     print("\nContextual (multivariate) vs. isolated (univariate) RMSE comparison:")
#     headers = [
#         "metric",
#         "best_univariate_rmse",
#         "best_univariate_model",
#         "best_multivariate_rmse",
#         "best_multivariate_model",
#     ]
#     rows = []
#     mape_rows = []

#     uni_better = 0
#     multi_better = 0

#     for metric in TARGET_COLUMNS:
#         uni_metric = uni_df[uni_df["metric"] == metric]
#         multi_metric = multi_df[multi_df["metric"] == metric]
#         if uni_metric.empty or multi_metric.empty:
#             continue

#         uni_best_idx = uni_metric["rmse"].idxmin()
#         multi_best_idx = multi_metric["rmse"].idxmin()

#         uni_row = uni_metric.loc[uni_best_idx]
#         multi_row = multi_metric.loc[multi_best_idx]

#         rows.append(
#             (
#                 metric,
#                 round(uni_row["rmse"], 4),
#                 uni_row["model"],
#                 round(multi_row["rmse"], 4),
#                 multi_row["model"],
#             )
#         )

#         if uni_row["rmse"] < multi_row["rmse"]:
#             uni_better += 1
#         elif multi_row["rmse"] < uni_row["rmse"]:
#             multi_better += 1

#         # --- MAPE comparison ---
#         uni_mape_series = uni_metric["mape"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
#         multi_mape_series = multi_metric["mape"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
#         if not uni_mape_series.empty and not multi_mape_series.empty:
#             uni_mape_idx = uni_mape_series.idxmin()
#             multi_mape_idx = multi_mape_series.idxmin()
#             uni_mape_row = uni_metric.loc[uni_mape_idx]
#             multi_mape_row = multi_metric.loc[multi_mape_idx]
#             mape_rows.append(
#                 {
#                     "metric": metric,
#                     "univariate_model": uni_mape_row["model"],
#                     "univariate_mape": float(uni_mape_row["mape"]),
#                     "multivariate_model": multi_mape_row["model"],
#                     "multivariate_mape": float(multi_mape_row["mape"]),
#                 }
#             )

#     if rows:
#         comp_df = pd.DataFrame(rows, columns=headers)
#         print(comp_df.to_string(index=False))
#     if mape_rows:
#         mape_df = pd.DataFrame(mape_rows)
#         mape_df.to_csv(mape_output_csv, index=False)
#         print(f"\nSaved contextual vs. isolated MAPE comparison to: {mape_output_csv}")
#     else:
#         print("\nMAPE comparison skipped because valid MAPE values were unavailable.")

#     if multi_better > uni_better:
#         print(
#             f"\nIn {multi_better} out of {len(rows)} metrics, contextual (multivariate) "
#             "forecasting achieved lower RMSE than isolated univariate models, supporting "
#             "the hypothesis that multivariate context is beneficial."
#         )
#     elif uni_better > multi_better:
#         print(
#             f"\nUnivariate models outperformed multivariate ones on {uni_better} metrics, "
#             "suggesting that some signals may be predictable without contextual inputs."
#         )
#     else:
#         print(
#             "\nBoth approaches performed similarly across the evaluated metrics. "
#             "Consider combining them or tuning model hyperparameters further."
#         )


# # -------------------------------------------------------------------
# # Main
# # -------------------------------------------------------------------
# def main():
#     if not os.path.exists(CSV_PATH):
#         raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

#     df = pd.read_csv(CSV_PATH)
#     if TIMESTAMP_COL not in df.columns:
#         raise ValueError(f"Timestamp column '{TIMESTAMP_COL}' not found in CSV.")

#     df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
#     df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

#     results = []
#     plot_entries = []

#     for target_col in TARGET_COLUMNS:
#         print(f"\n=== Target: {target_col} ===")

#         if target_col not in df.columns:
#             print(f"  -> Column missing. Skipping {target_col}.")
#             continue

#         metric_df = df[[TIMESTAMP_COL, target_col]].dropna()
#         if len(metric_df) < 10:
#             print("  -> Not enough non-NaN samples for this metric. Skipping.")
#             continue

#         metric_df = metric_df.rename(columns={target_col: "value"})

#         train_df, test_df = train_test_split_time(metric_df, TRAIN_FRACTION)
#         if len(test_df) == 0:
#             print("  -> Test set is empty after split. Skipping.")
#             continue

#         y_train = train_df["value"].values
#         y_test = test_df["value"].values
#         timestamps_test = test_df[TIMESTAMP_COL].values

#         plot_entry = {
#             "metric": target_col,
#             "timestamps": timestamps_test,
#             "actual": y_test,
#             "predictions": {},
#         }

#         # ARIMA
#         if USE_ARIMA and PMDARIMA_AVAILABLE:
#             try:
#                 print("  -> ARIMA (univariate)...")
#                 y_pred = forecast_arima_univariate(y_train, len(y_test))
#                 metrics = compute_error_metrics(y_test, y_pred)
#                 model_label = "ARIMA_univariate"
#                 entry = {"metric": target_col, "model": model_label}
#                 entry.update(metrics)
#                 results.append(entry)
#                 plot_entry["predictions"][model_label] = y_pred
#             except Exception as exc:
#                 print(f"    [ARIMA] Failed: {exc}")
#         else:
#             print("  [ARIMA] Skipped (not enabled or pmdarima missing).")

#         # Prophet
#         if USE_PROPHET and PROPHET_AVAILABLE:
#             try:
#                 print("  -> Prophet (univariate)...")
#                 prophet_train = train_df.rename(columns={TIMESTAMP_COL: "ds", "value": "y"})
#                 prophet_test = test_df.rename(columns={TIMESTAMP_COL: "ds", "value": "y"})
#                 y_pred = forecast_prophet_univariate(prophet_train, prophet_test)
#                 metrics = compute_error_metrics(y_test, y_pred)
#                 model_label = "Prophet_univariate"
#                 entry = {"metric": target_col, "model": model_label}
#                 entry.update(metrics)
#                 results.append(entry)
#                 plot_entry["predictions"][model_label] = y_pred
#             except Exception as exc:
#                 print(f"    [Prophet] Failed: {exc}")
#         else:
#             print("  [Prophet] Skipped (not enabled or prophet missing).")

#         # Chronos
#         if USE_CHRONOS and CHRONOS_AVAILABLE:
#             try:
#                 print("  -> Chronos (univariate)...")
#                 chronos_train = pd.DataFrame(
#                     {
#                         "id": f"EGM-{sanitize_filename(target_col)}",
#                         "timestamp": train_df[TIMESTAMP_COL].values,
#                         "target": y_train,
#                     }
#                 )
#                 chronos_test = pd.DataFrame(
#                     {
#                         "id": f"EGM-{sanitize_filename(target_col)}",
#                         "timestamp": test_df[TIMESTAMP_COL].values,
#                         "target": y_test,
#                     }
#                 )
#                 y_pred = forecast_chronos_univariate(chronos_train, chronos_test)
#                 metrics = compute_error_metrics(y_test, y_pred)
#                 model_label = "Chronos_univariate"
#                 entry = {"metric": target_col, "model": model_label}
#                 entry.update(metrics)
#                 results.append(entry)
#                 plot_entry["predictions"][model_label] = y_pred
#             except Exception as exc:
#                 print(f"    [Chronos] Failed: {exc}")
#         else:
#             print("  [Chronos] Skipped (not enabled or chronos missing).")

#         if plot_entry["predictions"]:
#             plot_entries.append(plot_entry)

#     if results:
#         out_df = pd.DataFrame(results)
#         out_df.to_csv(ERROR_OUTPUT, index=False)
#         print(f"\nSaved error metrics to: {ERROR_OUTPUT}")
#         plot_mape_barchart(
#             out_df,
#             TARGET_COLUMNS,
#             os.path.join(ERROR_BAR_DIR, "mape_barchart_univariate.png"),
#             "Univariate Forecasting MAPE",
#         )
#     else:
#         print("\nNo results to save. All models failed or were skipped.")

#     generate_prediction_plots(plot_entries)
#     if os.path.exists(ERROR_OUTPUT):
#         compare_with_multivariate(
#             ERROR_OUTPUT,
#             MULTIVARIATE_ERROR_PATH,
#             MAPE_COMPARISON_OUTPUT,
#         )


# if __name__ == "__main__":
#     main()



# """
# EGM Univariate Forecasting
# --------------------------

# This script focuses on isolated, metric-by-metric forecasting without any
# contextual features. For each of the 5 target metrics we:

# 1. Split the metric series by time (TRAIN_FRACTION).
# 2. Fit ARIMA, Prophet, and Chronos using only the metric history.
# 3. Compute error metrics (MSE, RMSE, nRMSE_mean, MAPE, SMAPE).
# 4. Save per-model errors into `error_metrics_univariate.csv`.
# 5. Save actual vs prediction plots (prediction_plots_univariate/*.png).
# 6. Compare the univariate errors against the multivariate PCA results stored in
#    `error_metrics_pca40.csv` to discuss contextual vs. isolated performance.
# 7. Persist the contextual vs. isolated MAPE comparison table into
#    `mape_comparison_univariate_vs_multivariate.csv`.
# """

# import warnings

# warnings.filterwarnings("ignore")

# import os
# import re
# from math import sqrt
# from typing import Dict, List

# import matplotlib

# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# from sklearn.metrics import mean_squared_error
# from pathlib import Path

# # -------------------------------------------------------------------
# # Configuration
# # -------------------------------------------------------------------

# BASE_DIR = Path(__file__).resolve().parents[3]

# CSV_PATH = BASE_DIR / "03_filtered_txt_data_to_timestamped_CSVs" / "2025_04_04_prometheus_data" / "IGTEGM-30MUQJTK_8080.csv"
# TIMESTAMP_COL = "timestamp"

# CSV_STEM = Path(CSV_PATH).stem

# RESULTS_DIR = BASE_DIR / "results" / "2025_04_04_prometheus_data" / "univariate_forecasting" / CSV_STEM
# RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# TARGET_COLUMNS = [
#     "process_cpu_seconds_total__job_pushProxy",
#     "windows_memory_committed_bytes__job_pushProxy",
#     "windows_memory_available_bytes__job_pushProxy",
#     "windows_process_io_bytes_total__creating_process_id_3012__job_pushProxy__mode_read__process_tvnserver__process_id_5192",
#     "windows_process_cpu_time_total__creating_process_id_0__job_pushProxy__mode_privileged__process_Idle__process_id_0",
# ]

# TRAIN_FRACTION = 0.8

# ERROR_OUTPUT = str(RESULTS_DIR / "error_metrics_univariate.csv")
# MAPE_COMPARISON_OUTPUT = str(RESULTS_DIR / "mape_comparison_univariate_vs_multivariate.csv")
# PLOT_DIR = str(RESULTS_DIR / "prediction_plots_univariate")
# ERROR_BAR_DIR = str(RESULTS_DIR / "error_barcharts")

# # Multivariate metrics file (input for comparison)
# MULTIVARIATE_ERROR_PATH = str(
#     BASE_DIR / "results" / "2025_04_04_prometheus_data" / "multivariate_forecasting" / CSV_STEM / "error_metrics_pca40.csv"
# )

# USE_ARIMA = True
# USE_PROPHET = True
# USE_CHRONOS = True

# # -------------------------------------------------------------------
# # Optional imports (ARIMA, Prophet, Chronos)
# # -------------------------------------------------------------------
# try:
#     from pmdarima import auto_arima

#     PMDARIMA_AVAILABLE = True
# except Exception:
#     PMDARIMA_AVAILABLE = False

# try:
#     from prophet import Prophet

#     PROPHET_AVAILABLE = True
# except Exception:
#     PROPHET_AVAILABLE = False

# try:
#     from chronos import Chronos2Pipeline

#     CHRONOS_AVAILABLE = True
# except Exception:
#     CHRONOS_AVAILABLE = False

# CHRONOS_PIPELINE = None


# def get_chronos_pipeline():
#     """Lazy-load the Chronos pipeline so we do it at most once."""
#     global CHRONOS_PIPELINE
#     if CHRONOS_PIPELINE is None:
#         if not CHRONOS_AVAILABLE:
#             raise ImportError(
#                 "chronos-forecasting is not installed. Please `pip install chronos-forecasting`."
#             )
#         CHRONOS_PIPELINE = Chronos2Pipeline.from_pretrained(
#             "s3://autogluon/chronos-2",
#             device_map="cpu",
#         )
#     return CHRONOS_PIPELINE


# # -------------------------------------------------------------------
# # Utilities
# # -------------------------------------------------------------------
# def train_test_split_time(df: pd.DataFrame, frac: float):
#     n = len(df)
#     split_idx = max(1, int(n * frac))
#     train_df = df.iloc[:split_idx].copy()
#     test_df = df.iloc[split_idx:].copy()
#     return train_df, test_df


# def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
#     mse = mean_squared_error(y_true, y_pred)
#     rmse = sqrt(mse)

#     mean_abs_true = np.mean(np.abs(y_true))
#     nrmse_mean = rmse / mean_abs_true if mean_abs_true != 0 else np.nan

#     nonzero_mask = y_true != 0
#     if np.any(nonzero_mask):
#         mape = (
#             np.mean(
#                 np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])
#             )
#             * 100
#         )
#     else:
#         mape = np.nan

#     denom = np.abs(y_true) + np.abs(y_pred)
#     valid = denom != 0
#     if np.any(valid):
#         smape = np.mean(2.0 * np.abs(y_true[valid] - y_pred[valid]) / denom[valid]) * 100
#     else:
#         smape = np.nan

#     return {
#         "mse": mse,
#         "rmse": rmse,
#         "nrmse_mean": nrmse_mean,
#         "mape": mape,
#         "smape": smape,
#     }


# def sanitize_filename(name: str) -> str:
#     safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
#     return safe or "metric"


# def metric_display_name(metric: str) -> str:
#     """Trim everything after '__' for concise plot labels."""
#     return metric.split("__")[0] if "__" in metric else metric


# def plot_mape_barchart(results_df: pd.DataFrame, metrics: List[str], output_path: str, chart_title: str):
#     if results_df.empty or "mape" not in results_df.columns:
#         print("No data available to draw MAPE bar chart.")
#         return

#     df = results_df.copy()
#     df["model_base"] = df["model"].str.split("_").str[0]
#     pivot = df.pivot_table(index="metric", columns="model_base", values="mape", aggfunc="first")

#     metric_order = [metric for metric in metrics if metric in pivot.index]
#     if not metric_order:
#         print("No overlapping metrics for MAPE bar chart.")
#         return

#     preferred_order = ["ARIMA", "Prophet", "Chronos"]
#     model_order = [m for m in preferred_order if m in pivot.columns]
#     model_order += [m for m in pivot.columns if m not in model_order]

#     x = np.arange(len(metric_order))
#     width = 0.8 / max(1, len(model_order))

#     plt.figure(figsize=(12, 5))
#     for idx, model in enumerate(model_order):
#         values = [pivot.loc[metric, model] if (metric in pivot.index and model in pivot.columns) else np.nan for metric in metric_order]
#         positions = x - 0.4 + width / 2 + idx * width
#         plt.bar(positions, values, width=width, label=model)

#     display_labels = [metric_display_name(metric) for metric in metric_order]
#     plt.xticks(x, display_labels, rotation=20, ha="right")
#     plt.ylabel("MAPE (%)")
#     plt.title(chart_title)
#     plt.legend()
#     plt.tight_layout()

#     os.makedirs(os.path.dirname(output_path), exist_ok=True)
#     plt.savefig(output_path)
#     plt.close()
#     print(f"Saved MAPE bar chart to: {output_path}")


# def generate_prediction_plots(plot_entries: List[Dict], output_dir: str = PLOT_DIR):
#     if not plot_entries:
#         print("\nNo prediction plots to generate.")
#         return

#     os.makedirs(output_dir, exist_ok=True)
#     print(f"\nSaving prediction plots into: {output_dir}")

#     for entry in plot_entries:
#         timestamps = entry["timestamps"]
#         actual = entry["actual"]
#         preds = entry["predictions"]

#         display_name = metric_display_name(entry["metric"])

#         plt.figure(figsize=(12, 4))
#         plt.plot(timestamps, actual, label="Actual", color="black", linewidth=1.5)

#         for model_name, model_preds in preds.items():
#             plt.plot(timestamps, model_preds, label=model_name, linewidth=1.2)

#         plt.title(f"{display_name} Predictions")
#         plt.xlabel("Timestamp")
#         plt.ylabel(display_name)
#         plt.legend()
#         plt.tight_layout()

#         safe_name = sanitize_filename(entry["metric"])
#         out_path = os.path.join(output_dir, f"{safe_name}_predictions.png")
#         plt.savefig(out_path)
#         plt.close()
#         print(f"  Saved plot: {out_path}")


# # -------------------------------------------------------------------
# # Forecasting helpers
# # -------------------------------------------------------------------
# def forecast_arima_univariate(y_train: np.ndarray, test_len: int):
#     if not PMDARIMA_AVAILABLE:
#         raise ImportError("pmdarima is not installed. Please `pip install pmdarima`.")

#     model = auto_arima(
#         y_train,
#         start_p=1,
#         start_q=1,
#         max_p=3,
#         max_q=3,
#         seasonal=False,
#         stepwise=True,
#         suppress_warnings=True,
#         error_action="ignore",
#         trace=False,
#     )
#     return model.predict(n_periods=test_len)


# def forecast_prophet_univariate(train_df: pd.DataFrame, test_df: pd.DataFrame):
#     if not PROPHET_AVAILABLE:
#         raise ImportError("prophet is not installed. Please `pip install prophet`.")

#     m = Prophet()
#     m.fit(train_df[["ds", "y"]])

#     full_df = pd.concat([train_df[["ds"]], test_df[["ds"]]], axis=0)
#     forecast_df = m.predict(full_df)
#     n_train = len(train_df)
#     return forecast_df["yhat"].values[n_train:]


# def forecast_chronos_univariate(train_df: pd.DataFrame, test_df: pd.DataFrame):
#     pipeline = get_chronos_pipeline()
#     prediction_length = len(test_df)
#     future_df = test_df.drop(columns=["target"])

#     pred_df = pipeline.predict_df(
#         train_df,
#         future_df=future_df,
#         prediction_length=prediction_length,
#         quantile_levels=[0.5],
#         id_column="id",
#         timestamp_column="timestamp",
#         target="target",
#     )

#     if "predictions" in pred_df.columns:
#         return pred_df["predictions"].values
#     if "0.5" in pred_df.columns:
#         return pred_df["0.5"].values
#     raise RuntimeError("Chronos output does not contain 'predictions' or '0.5' column.")


# # -------------------------------------------------------------------
# # Comparison helper
# # -------------------------------------------------------------------
# def compare_with_multivariate(
#     univariate_csv: str,
#     multivariate_csv: str,
#     mape_output_csv: str,
# ):
#     if not os.path.exists(multivariate_csv):
#         print(f"\nMultivariate metrics file '{multivariate_csv}' not found. Skipping comparison.")
#         return

#     try:
#         uni_df = pd.read_csv(univariate_csv)
#         multi_df = pd.read_csv(multivariate_csv)
#     except Exception as exc:
#         print(f"\nFailed to read comparison files: {exc}")
#         return

#     if uni_df.empty or multi_df.empty:
#         print("\nCannot compare: one of the metrics files is empty.")
#         return

#     print("\nContextual (multivariate) vs. isolated (univariate) RMSE comparison:")
#     headers = [
#         "metric",
#         "best_univariate_rmse",
#         "best_univariate_model",
#         "best_multivariate_rmse",
#         "best_multivariate_model",
#     ]
#     rows = []
#     mape_rows = []

#     uni_better = 0
#     multi_better = 0

#     for metric in TARGET_COLUMNS:
#         uni_metric = uni_df[uni_df["metric"] == metric]
#         multi_metric = multi_df[multi_df["metric"] == metric]
#         if uni_metric.empty or multi_metric.empty:
#             continue

#         uni_best_idx = uni_metric["rmse"].idxmin()
#         multi_best_idx = multi_metric["rmse"].idxmin()

#         uni_row = uni_metric.loc[uni_best_idx]
#         multi_row = multi_metric.loc[multi_best_idx]

#         rows.append(
#             (
#                 metric,
#                 round(uni_row["rmse"], 4),
#                 uni_row["model"],
#                 round(multi_row["rmse"], 4),
#                 multi_row["model"],
#             )
#         )

#         if uni_row["rmse"] < multi_row["rmse"]:
#             uni_better += 1
#         elif multi_row["rmse"] < uni_row["rmse"]:
#             multi_better += 1

#         # --- MAPE comparison ---
#         uni_mape_series = uni_metric["mape"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
#         multi_mape_series = multi_metric["mape"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
#         if not uni_mape_series.empty and not multi_mape_series.empty:
#             uni_mape_idx = uni_mape_series.idxmin()
#             multi_mape_idx = multi_mape_series.idxmin()
#             uni_mape_row = uni_metric.loc[uni_mape_idx]
#             multi_mape_row = multi_metric.loc[multi_mape_idx]
#             mape_rows.append(
#                 {
#                     "metric": metric,
#                     "univariate_model": uni_mape_row["model"],
#                     "univariate_mape": float(uni_mape_row["mape"]),
#                     "multivariate_model": multi_mape_row["model"],
#                     "multivariate_mape": float(multi_mape_row["mape"]),
#                 }
#             )

#     if rows:
#         comp_df = pd.DataFrame(rows, columns=headers)
#         print(comp_df.to_string(index=False))
#     if mape_rows:
#         mape_df = pd.DataFrame(mape_rows)
#         mape_df.to_csv(mape_output_csv, index=False)
#         print(f"\nSaved contextual vs. isolated MAPE comparison to: {mape_output_csv}")
#     else:
#         print("\nMAPE comparison skipped because valid MAPE values were unavailable.")

#     if multi_better > uni_better:
#         print(
#             f"\nIn {multi_better} out of {len(rows)} metrics, contextual (multivariate) "
#             "forecasting achieved lower RMSE than isolated univariate models, supporting "
#             "the hypothesis that multivariate context is beneficial."
#         )
#     elif uni_better > multi_better:
#         print(
#             f"\nUnivariate models outperformed multivariate ones on {uni_better} metrics, "
#             "suggesting that some signals may be predictable without contextual inputs."
#         )
#     else:
#         print(
#             "\nBoth approaches performed similarly across the evaluated metrics. "
#             "Consider combining them or tuning model hyperparameters further."
#         )


# # -------------------------------------------------------------------
# # Main
# # -------------------------------------------------------------------
# def main():
#     if not os.path.exists(CSV_PATH):
#         raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

#     df = pd.read_csv(CSV_PATH)
#     if TIMESTAMP_COL not in df.columns:
#         raise ValueError(f"Timestamp column '{TIMESTAMP_COL}' not found in CSV.")

#     df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
#     df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

#     results = []
#     plot_entries = []

#     for target_col in TARGET_COLUMNS:
#         print(f"\n=== Target: {target_col} ===")

#         if target_col not in df.columns:
#             print(f"  -> Column missing. Skipping {target_col}.")
#             continue

#         metric_df = df[[TIMESTAMP_COL, target_col]].dropna()
#         if len(metric_df) < 10:
#             print("  -> Not enough non-NaN samples for this metric. Skipping.")
#             continue

#         metric_df = metric_df.rename(columns={target_col: "value"})

#         train_df, test_df = train_test_split_time(metric_df, TRAIN_FRACTION)
#         if len(test_df) == 0:
#             print("  -> Test set is empty after split. Skipping.")
#             continue

#         y_train = train_df["value"].values
#         y_test = test_df["value"].values
#         timestamps_test = test_df[TIMESTAMP_COL].values

#         plot_entry = {
#             "metric": target_col,
#             "timestamps": timestamps_test,
#             "actual": y_test,
#             "predictions": {},
#         }

#         # ARIMA
#         if USE_ARIMA and PMDARIMA_AVAILABLE:
#             try:
#                 print("  -> ARIMA (univariate)...")
#                 y_pred = forecast_arima_univariate(y_train, len(y_test))
#                 metrics = compute_error_metrics(y_test, y_pred)
#                 model_label = "ARIMA_univariate"
#                 entry = {"metric": target_col, "model": model_label}
#                 entry.update(metrics)
#                 results.append(entry)
#                 plot_entry["predictions"][model_label] = y_pred
#             except Exception as exc:
#                 print(f"    [ARIMA] Failed: {exc}")
#         else:
#             print("  [ARIMA] Skipped (not enabled or pmdarima missing).")

#         # Prophet
#         if USE_PROPHET and PROPHET_AVAILABLE:
#             try:
#                 print("  -> Prophet (univariate)...")
#                 prophet_train = train_df.rename(columns={TIMESTAMP_COL: "ds", "value": "y"})
#                 prophet_test = test_df.rename(columns={TIMESTAMP_COL: "ds", "value": "y"})
#                 y_pred = forecast_prophet_univariate(prophet_train, prophet_test)
#                 metrics = compute_error_metrics(y_test, y_pred)
#                 model_label = "Prophet_univariate"
#                 entry = {"metric": target_col, "model": model_label}
#                 entry.update(metrics)
#                 results.append(entry)
#                 plot_entry["predictions"][model_label] = y_pred
#             except Exception as exc:
#                 print(f"    [Prophet] Failed: {exc}")
#         else:
#             print("  [Prophet] Skipped (not enabled or prophet missing).")

#         # Chronos
#         if USE_CHRONOS and CHRONOS_AVAILABLE:
#             try:
#                 print("  -> Chronos (univariate)...")
#                 chronos_train = pd.DataFrame(
#                     {
#                         "id": f"EGM-{sanitize_filename(target_col)}",
#                         "timestamp": train_df[TIMESTAMP_COL].values,
#                         "target": y_train,
#                     }
#                 )
#                 chronos_test = pd.DataFrame(
#                     {
#                         "id": f"EGM-{sanitize_filename(target_col)}",
#                         "timestamp": test_df[TIMESTAMP_COL].values,
#                         "target": y_test,
#                     }
#                 )
#                 y_pred = forecast_chronos_univariate(chronos_train, chronos_test)
#                 metrics = compute_error_metrics(y_test, y_pred)
#                 model_label = "Chronos_univariate"
#                 entry = {"metric": target_col, "model": model_label}
#                 entry.update(metrics)
#                 results.append(entry)
#                 plot_entry["predictions"][model_label] = y_pred
#             except Exception as exc:
#                 print(f"    [Chronos] Failed: {exc}")
#         else:
#             print("  [Chronos] Skipped (not enabled or chronos missing).")

#         if plot_entry["predictions"]:
#             plot_entries.append(plot_entry)

#     if results:
#         out_df = pd.DataFrame(results)
#         out_df.to_csv(ERROR_OUTPUT, index=False)
#         print(f"\nSaved error metrics to: {ERROR_OUTPUT}")
#         plot_mape_barchart(
#             out_df,
#             TARGET_COLUMNS,
#             os.path.join(ERROR_BAR_DIR, "mape_barchart_univariate.png"),
#             "Univariate Forecasting MAPE",
#         )
#     else:
#         print("\nNo results to save. All models failed or were skipped.")

#     generate_prediction_plots(plot_entries)
#     if os.path.exists(ERROR_OUTPUT):
#         compare_with_multivariate(
#             ERROR_OUTPUT,
#             MULTIVARIATE_ERROR_PATH,
#             MAPE_COMPARISON_OUTPUT,
#         )


# if __name__ == "__main__":
#     main()
















































"""
EGM Univariate Forecasting
--------------------------

This script focuses on isolated, metric-by-metric forecasting without any
contextual features. For each of the 5 target metrics we:

1. Split the metric series by time (TRAIN_FRACTION).
2. Fit ARIMA, Prophet, and Chronos using only the metric history.
3. Compute error metrics (MSE, RMSE, nRMSE_mean, MAPE, SMAPE).
4. Save per-model errors into `error_metrics_univariate.csv`.
5. Save actual vs prediction plots (prediction_plots_univariate/*.png).
6. Compare the univariate errors against the multivariate PCA results stored in
   `error_metrics_pca40.csv` to discuss contextual vs. isolated performance.
7. Persist the contextual vs. isolated MAPE comparison table into
   `mape_comparison_univariate_vs_multivariate.csv`.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import re
import argparse
from math import sqrt
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from pathlib import Path

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[2]

# Read CSV path from user (via --csv); fallback to your previous default
_DEFAULT_CSV_PATH = (
    BASE_DIR
    / "03_filtered_txt_data_to_timestamped_CSVs"
    / "2025_04_04_prometheus_data"
    / "IGTEGM-30MUQJTK_8080.csv"
)

parser = argparse.ArgumentParser()
parser.add_argument(
    "--csv",
    type=str,
    default=str(_DEFAULT_CSV_PATH),
    help="Path to the input CSV file",
)
args, _ = parser.parse_known_args()

CSV_PATH = Path(args.csv)
TIMESTAMP_COL = "timestamp"

CSV_STEM = CSV_PATH.stem

RESULTS_DIR = (
    BASE_DIR
    / "results"
    / "2025_04_04_prometheus_data"
    / "univariate_forecasting"
    / CSV_STEM
)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TARGET_COLUMNS = [
    "process_cpu_seconds_total__job_pushProxy",
    "windows_memory_committed_bytes__job_pushProxy",
    "windows_memory_available_bytes__job_pushProxy",
    "windows_process_io_bytes_total__creating_process_id_3012__job_pushProxy__mode_read__process_tvnserver__process_id_5192",
    "windows_process_cpu_time_total__creating_process_id_0__job_pushProxy__mode_privileged__process_Idle__process_id_0",
]

TRAIN_FRACTION = 0.8

ERROR_OUTPUT = str(RESULTS_DIR / "error_metrics_univariate.csv")
MAPE_COMPARISON_OUTPUT = str(RESULTS_DIR / "mape_comparison_univariate_vs_multivariate.csv")
PLOT_DIR = str(RESULTS_DIR / "prediction_plots_univariate")
ERROR_BAR_DIR = str(RESULTS_DIR / "error_barcharts")

# Multivariate metrics file (input for comparison)
MULTIVARIATE_ERROR_PATH = str(
    BASE_DIR
    / "results"
    / "2025_04_04_prometheus_data"
    / "multivariate_forecasting"
    / CSV_STEM
    / "error_metrics_pca40.csv"
)

USE_ARIMA = True
USE_PROPHET = True
USE_CHRONOS = True

# -------------------------------------------------------------------
# Optional imports (ARIMA, Prophet, Chronos)
# -------------------------------------------------------------------
try:
    from pmdarima import auto_arima
    PMDARIMA_AVAILABLE = True
except Exception:
    PMDARIMA_AVAILABLE = False

try:
    from prophet import Prophet
    PROPHET_AVAILABLE = True
except Exception:
    PROPHET_AVAILABLE = False

try:
    from chronos import Chronos2Pipeline
    CHRONOS_AVAILABLE = True
except Exception:
    CHRONOS_AVAILABLE = False

CHRONOS_PIPELINE = None


def get_chronos_pipeline():
    """Lazy-load the Chronos pipeline so we do it at most once."""
    global CHRONOS_PIPELINE
    if CHRONOS_PIPELINE is None:
        if not CHRONOS_AVAILABLE:
            raise ImportError(
                "chronos-forecasting is not installed. Please `pip install chronos-forecasting`."
            )
        CHRONOS_PIPELINE = Chronos2Pipeline.from_pretrained(
            "s3://autogluon/chronos-2",
            device_map="cpu",
        )
    return CHRONOS_PIPELINE


# -------------------------------------------------------------------
# Utilities
# -------------------------------------------------------------------
def train_test_split_time(df: pd.DataFrame, frac: float):
    n = len(df)
    split_idx = max(1, int(n * frac))
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    rmse = sqrt(mse)

    mean_abs_true = np.mean(np.abs(y_true))
    nrmse_mean = rmse / mean_abs_true if mean_abs_true != 0 else np.nan

    nonzero_mask = y_true != 0
    if np.any(nonzero_mask):
        mape = (
            np.mean(
                np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])
            )
            * 100
        )
    else:
        mape = np.nan

    denom = np.abs(y_true) + np.abs(y_pred)
    valid = denom != 0
    if np.any(valid):
        smape = np.mean(2.0 * np.abs(y_true[valid] - y_pred[valid]) / denom[valid]) * 100
    else:
        smape = np.nan

    return {
        "mse": mse,
        "rmse": rmse,
        "nrmse_mean": nrmse_mean,
        "mape": mape,
        "smape": smape,
    }


def sanitize_filename(name: str) -> str:
    safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return safe or "metric"


def metric_display_name(metric: str) -> str:
    """Trim everything after '__' for concise plot labels."""
    return metric.split("__")[0] if "__" in metric else metric


def plot_mape_barchart(results_df: pd.DataFrame, metrics: List[str], output_path: str, chart_title: str):
    if results_df.empty or "mape" not in results_df.columns:
        print("No data available to draw MAPE bar chart.")
        return

    df = results_df.copy()
    df["model_base"] = df["model"].str.split("_").str[0]
    pivot = df.pivot_table(index="metric", columns="model_base", values="mape", aggfunc="first")

    metric_order = [metric for metric in metrics if metric in pivot.index]
    if not metric_order:
        print("No overlapping metrics for MAPE bar chart.")
        return

    preferred_order = ["ARIMA", "Prophet", "Chronos"]
    model_order = [m for m in preferred_order if m in pivot.columns]
    model_order += [m for m in pivot.columns if m not in model_order]

    x = np.arange(len(metric_order))
    width = 0.8 / max(1, len(model_order))

    plt.figure(figsize=(12, 5))
    for idx, model in enumerate(model_order):
        values = [
            pivot.loc[metric, model] if (metric in pivot.index and model in pivot.columns) else np.nan
            for metric in metric_order
        ]
        positions = x - 0.4 + width / 2 + idx * width
        plt.bar(positions, values, width=width, label=model)

    display_labels = [metric_display_name(metric) for metric in metric_order]
    plt.xticks(x, display_labels, rotation=20, ha="right")
    plt.ylabel("MAPE (%)")
    plt.title(chart_title)
    plt.legend()
    plt.tight_layout()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path)
    plt.close()
    print(f"Saved MAPE bar chart to: {output_path}")


def generate_prediction_plots(plot_entries: List[Dict], output_dir: str = PLOT_DIR):
    if not plot_entries:
        print("\nNo prediction plots to generate.")
        return

    os.makedirs(output_dir, exist_ok=True)
    print(f"\nSaving prediction plots into: {output_dir}")

    for entry in plot_entries:
        timestamps = entry["timestamps"]
        actual = entry["actual"]
        preds = entry["predictions"]

        display_name = metric_display_name(entry["metric"])

        plt.figure(figsize=(12, 4))
        plt.plot(timestamps, actual, label="Actual", color="black", linewidth=1.5)

        for model_name, model_preds in preds.items():
            plt.plot(timestamps, model_preds, label=model_name, linewidth=1.2)

        plt.title(f"{display_name} Predictions")
        plt.xlabel("Timestamp")
        plt.ylabel(display_name)
        plt.legend()
        plt.tight_layout()

        safe_name = sanitize_filename(entry["metric"])
        out_path = os.path.join(output_dir, f"{safe_name}_predictions.png")
        plt.savefig(out_path)
        plt.close()
        print(f"  Saved plot: {out_path}")


# -------------------------------------------------------------------
# Forecasting helpers
# -------------------------------------------------------------------
def forecast_arima_univariate(y_train: np.ndarray, test_len: int):
    if not PMDARIMA_AVAILABLE:
        raise ImportError("pmdarima is not installed. Please `pip install pmdarima`.")

    model = auto_arima(
        y_train,
        start_p=1,
        start_q=1,
        max_p=3,
        max_q=3,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        trace=False,
    )
    return model.predict(n_periods=test_len)


def forecast_prophet_univariate(train_df: pd.DataFrame, test_df: pd.DataFrame):
    if not PROPHET_AVAILABLE:
        raise ImportError("prophet is not installed. Please `pip install prophet`.")

    m = Prophet()
    m.fit(train_df[["ds", "y"]])

    full_df = pd.concat([train_df[["ds"]], test_df[["ds"]]], axis=0)
    forecast_df = m.predict(full_df)
    n_train = len(train_df)
    return forecast_df["yhat"].values[n_train:]


def forecast_chronos_univariate(train_df: pd.DataFrame, test_df: pd.DataFrame):
    pipeline = get_chronos_pipeline()
    prediction_length = len(test_df)
    future_df = test_df.drop(columns=["target"])

    pred_df = pipeline.predict_df(
        train_df,
        future_df=future_df,
        prediction_length=prediction_length,
        quantile_levels=[0.5],
        id_column="id",
        timestamp_column="timestamp",
        target="target",
    )

    if "predictions" in pred_df.columns:
        return pred_df["predictions"].values
    if "0.5" in pred_df.columns:
        return pred_df["0.5"].values
    raise RuntimeError("Chronos output does not contain 'predictions' or '0.5' column.")


# -------------------------------------------------------------------
# Comparison helper
# -------------------------------------------------------------------
def compare_with_multivariate(
    univariate_csv: str,
    multivariate_csv: str,
    mape_output_csv: str,
):
    if not os.path.exists(multivariate_csv):
        print(f"\nMultivariate metrics file '{multivariate_csv}' not found. Skipping comparison.")
        return

    try:
        uni_df = pd.read_csv(univariate_csv)
        multi_df = pd.read_csv(multivariate_csv)
    except Exception as exc:
        print(f"\nFailed to read comparison files: {exc}")
        return

    if uni_df.empty or multi_df.empty:
        print("\nCannot compare: one of the metrics files is empty.")
        return

    print("\nContextual (multivariate) vs. isolated (univariate) RMSE comparison:")
    headers = [
        "metric",
        "best_univariate_rmse",
        "best_univariate_model",
        "best_multivariate_rmse",
        "best_multivariate_model",
    ]
    rows = []
    mape_rows = []

    uni_better = 0
    multi_better = 0

    for metric in TARGET_COLUMNS:
        uni_metric = uni_df[uni_df["metric"] == metric]
        multi_metric = multi_df[multi_df["metric"] == metric]
        if uni_metric.empty or multi_metric.empty:
            continue

        uni_best_idx = uni_metric["rmse"].idxmin()
        multi_best_idx = multi_metric["rmse"].idxmin()

        uni_row = uni_metric.loc[uni_best_idx]
        multi_row = multi_metric.loc[multi_best_idx]

        rows.append(
            (
                metric,
                round(uni_row["rmse"], 4),
                uni_row["model"],
                round(multi_row["rmse"], 4),
                multi_row["model"],
            )
        )

        if uni_row["rmse"] < multi_row["rmse"]:
            uni_better += 1
        elif multi_row["rmse"] < uni_row["rmse"]:
            multi_better += 1

        uni_mape_series = uni_metric["mape"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        multi_mape_series = multi_metric["mape"].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
        if not uni_mape_series.empty and not multi_mape_series.empty:
            uni_mape_idx = uni_mape_series.idxmin()
            multi_mape_idx = multi_mape_series.idxmin()
            uni_mape_row = uni_metric.loc[uni_mape_idx]
            multi_mape_row = multi_metric.loc[multi_mape_idx]
            mape_rows.append(
                {
                    "metric": metric,
                    "univariate_model": uni_mape_row["model"],
                    "univariate_mape": float(uni_mape_row["mape"]),
                    "multivariate_model": multi_mape_row["model"],
                    "multivariate_mape": float(multi_mape_row["mape"]),
                }
            )

    if rows:
        comp_df = pd.DataFrame(rows, columns=headers)
        print(comp_df.to_string(index=False))
    if mape_rows:
        mape_df = pd.DataFrame(mape_rows)
        mape_df.to_csv(mape_output_csv, index=False)
        print(f"\nSaved contextual vs. isolated MAPE comparison to: {mape_output_csv}")
    else:
        print("\nMAPE comparison skipped because valid MAPE values were unavailable.")

    if multi_better > uni_better:
        print(
            f"\nIn {multi_better} out of {len(rows)} metrics, contextual (multivariate) "
            "forecasting achieved lower RMSE than isolated univariate models, supporting "
            "the hypothesis that multivariate context is beneficial."
        )
    elif uni_better > multi_better:
        print(
            f"\nUnivariate models outperformed multivariate ones on {uni_better} metrics, "
            "suggesting that some signals may be predictable without contextual inputs."
        )
    else:
        print(
            "\nBoth approaches performed similarly across the evaluated metrics. "
            "Consider combining them or tuning model hyperparameters further."
        )


# -------------------------------------------------------------------
# Main
# -------------------------------------------------------------------
def main():
    if not os.path.exists(CSV_PATH):
        raise FileNotFoundError(f"CSV file not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    if TIMESTAMP_COL not in df.columns:
        raise ValueError(f"Timestamp column '{TIMESTAMP_COL}' not found in CSV.")

    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    results = []
    plot_entries = []

    for target_col in TARGET_COLUMNS:
        print(f"\n=== Target: {target_col} ===")

        if target_col not in df.columns:
            print(f"  -> Column missing. Skipping {target_col}.")
            continue

        metric_df = df[[TIMESTAMP_COL, target_col]].dropna()
        if len(metric_df) < 10:
            print("  -> Not enough non-NaN samples for this metric. Skipping.")
            continue

        metric_df = metric_df.rename(columns={target_col: "value"})

        train_df, test_df = train_test_split_time(metric_df, TRAIN_FRACTION)
        if len(test_df) == 0:
            print("  -> Test set is empty after split. Skipping.")
            continue

        y_train = train_df["value"].values
        y_test = test_df["value"].values
        timestamps_test = test_df[TIMESTAMP_COL].values

        plot_entry = {
            "metric": target_col,
            "timestamps": timestamps_test,
            "actual": y_test,
            "predictions": {},
        }

        if USE_ARIMA and PMDARIMA_AVAILABLE:
            try:
                print("  -> ARIMA (univariate)...")
                y_pred = forecast_arima_univariate(y_train, len(y_test))
                metrics = compute_error_metrics(y_test, y_pred)
                model_label = "ARIMA_univariate"
                entry = {"metric": target_col, "model": model_label}
                entry.update(metrics)
                results.append(entry)
                plot_entry["predictions"][model_label] = y_pred
            except Exception as exc:
                print(f"    [ARIMA] Failed: {exc}")
        else:
            print("  [ARIMA] Skipped (not enabled or pmdarima missing).")

        if USE_PROPHET and PROPHET_AVAILABLE:
            try:
                print("  -> Prophet (univariate)...")
                prophet_train = train_df.rename(columns={TIMESTAMP_COL: "ds", "value": "y"})
                prophet_test = test_df.rename(columns={TIMESTAMP_COL: "ds", "value": "y"})
                y_pred = forecast_prophet_univariate(prophet_train, prophet_test)
                metrics = compute_error_metrics(y_test, y_pred)
                model_label = "Prophet_univariate"
                entry = {"metric": target_col, "model": model_label}
                entry.update(metrics)
                results.append(entry)
                plot_entry["predictions"][model_label] = y_pred
            except Exception as exc:
                print(f"    [Prophet] Failed: {exc}")
        else:
            print("  [Prophet] Skipped (not enabled or prophet missing).")

        if USE_CHRONOS and CHRONOS_AVAILABLE:
            try:
                print("  -> Chronos (univariate)...")
                chronos_train = pd.DataFrame(
                    {
                        "id": f"EGM-{sanitize_filename(target_col)}",
                        "timestamp": train_df[TIMESTAMP_COL].values,
                        "target": y_train,
                    }
                )
                chronos_test = pd.DataFrame(
                    {
                        "id": f"EGM-{sanitize_filename(target_col)}",
                        "timestamp": test_df[TIMESTAMP_COL].values,
                        "target": y_test,
                    }
                )
                y_pred = forecast_chronos_univariate(chronos_train, chronos_test)
                metrics = compute_error_metrics(y_test, y_pred)
                model_label = "Chronos_univariate"
                entry = {"metric": target_col, "model": model_label}
                entry.update(metrics)
                results.append(entry)
                plot_entry["predictions"][model_label] = y_pred
            except Exception as exc:
                print(f"    [Chronos] Failed: {exc}")
        else:
            print("  [Chronos] Skipped (not enabled or chronos missing).")

        if plot_entry["predictions"]:
            plot_entries.append(plot_entry)

    if results:
        out_df = pd.DataFrame(results)
        out_df.to_csv(ERROR_OUTPUT, index=False)
        print(f"\nSaved error metrics to: {ERROR_OUTPUT}")
        plot_mape_barchart(
            out_df,
            TARGET_COLUMNS,
            os.path.join(ERROR_BAR_DIR, "mape_barchart_univariate.png"),
            "Univariate Forecasting MAPE",
        )
    else:
        print("\nNo results to save. All models failed or were skipped.")

    generate_prediction_plots(plot_entries)
    if os.path.exists(ERROR_OUTPUT):
        compare_with_multivariate(
            ERROR_OUTPUT,
            MULTIVARIATE_ERROR_PATH,
            MAPE_COMPARISON_OUTPUT,
        )


if __name__ == "__main__":
    main()
