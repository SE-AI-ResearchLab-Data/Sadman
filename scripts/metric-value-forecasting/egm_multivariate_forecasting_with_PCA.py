"""
EGM Multivariate Forecasting with Contextual PCA
-----------------------------------

For each of the 5 target metrics, this script:

1. Uses ALL non-timestamp columns as raw features.
2. Splits the data into train/test by time (TRAIN_FRACTION).
3. Builds optional lag + rolling-stat features for the target, filters to the top correlated
   contextual signals, and fits StandardScaler + PCA retaining >=95% variance
   (capped at MAX_PCA_COMPONENTS) while keeping the raw target-history enrichments.
4. Transforms TRAIN/TEST exogenous into PCA component space.
5. Runs:
    - ARIMA (pmdarima) with PCA components as exogenous
    - Prophet with PCA components as regressors
    - Chronos (chronos-forecasting) with PCA components as covariates
6. Computes MSE/RMSE + normalized errors (nRMSE_mean, MAPE, SMAPE), and writes:
    error_metrics_pca40.csv
7. Saves PNG plots (prediction_plots/*.png) for each target showing
   actual vs. model predictions.
"""

import warnings
warnings.filterwarnings("ignore")

import os
import re
import numpy as np
import pandas as pd
from math import sqrt
from typing import List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from pathlib import Path
import argparse

# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent.parent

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

# Dynamic folder name based on CSV filename
CSV_STEM = Path(CSV_PATH).stem

# Output base directory (relative)
FORECAST_BASE_DIR = BASE_DIR / "results" / "2025_04_04_prometheus_data" / "multivariate_forecasting" / CSV_STEM

# Keep these as strings because later code uses os.path.join / os.makedirs
ERROR_BAR_DIR = str(FORECAST_BASE_DIR / "error_barcharts")
PREDICTION_PLOTS_DIR = str(FORECAST_BASE_DIR / "prediction_plots")

# -------------------------------------------------------------------
# Dynamic PCA configuration
# -------------------------------------------------------------------

MAX_PCA_COMPONENTS = 40          # absolute upper bound per metric
PCA_VARIANCE_THRESHOLD = 0.95    # retain >=95% variance

# Optional feature selection to keep the strongest contextual signals
USE_TOPK_FEATURES = True
TOP_K_FEATURES = 30

# Auto-regressive context (lagged copies of the target series)
TARGET_LAGS = [1, 2, 3, 6]

# Rolling statistics of the target to capture smoothed trends/volatility
TARGET_ROLLING_WINDOWS = [5, 15]

# Target metrics
TARGET_COLUMNS = [
    "process_cpu_seconds_total__job_pushProxy",
    "windows_memory_committed_bytes__job_pushProxy",
    "windows_memory_available_bytes__job_pushProxy",
    "windows_process_io_bytes_total__creating_process_id_3012__job_pushProxy__mode_read__process_tvnserver__process_id_5192",
    "windows_process_cpu_time_total__creating_process_id_0__job_pushProxy__mode_privileged__process_Idle__process_id_0",
]

# Time-based train/test split ratio
TRAIN_FRACTION = 0.8

# Toggle models
USE_ARIMA = True
USE_PROPHET = True
USE_CHRONOS = True

# ARIMA configuration tweaks (restrict contextual usage)
ARIMA_EXOG_MAX_COMPONENTS = 1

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


# -------------------------------------------------------------------
# Utility functions
# -------------------------------------------------------------------
def train_test_split_time(df: pd.DataFrame, frac: float):
    n = len(df)
    split_idx = int(n * frac)
    train_df = df.iloc[:split_idx].copy()
    test_df = df.iloc[split_idx:].copy()
    return train_df, test_df


def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    mse = mean_squared_error(y_true, y_pred)
    rmse = sqrt(mse)

    mean_abs_true = np.mean(np.abs(y_true))
    nrmse_mean = rmse / mean_abs_true if mean_abs_true != 0 else np.nan

    nonzero_mask = y_true != 0
    if np.any(nonzero_mask):
        mape = np.mean(np.abs((y_true[nonzero_mask] - y_pred[nonzero_mask]) / y_true[nonzero_mask])) * 100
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
    """Turn metric names into filesystem-safe slugs."""
    safe = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
    return safe or "metric"


def metric_display_name(metric: str) -> str:
    """Short label for plot titles/axes by trimming suffix after '__'."""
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


def generate_prediction_plots(plot_entries, output_dir=PREDICTION_PLOTS_DIR):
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


def select_top_correlated_features(
    exog_df: pd.DataFrame,
    target_series: pd.Series,
    train_mask: pd.Series,
    top_k: int,
) -> List[str]:
    """Return contextual feature names with highest absolute correlation to the target."""
    if top_k <= 0 or exog_df.shape[1] <= top_k:
        return exog_df.columns.tolist()

    train_exog = exog_df.loc[train_mask]
    train_target = target_series.loc[train_mask]
    scores: List[Tuple[str, float]] = []

    for col in train_exog.columns:
        series = train_exog[col]
        if series.nunique(dropna=True) <= 1:
            corr = 0.0
        else:
            corr = series.corr(train_target)
            if pd.isna(corr):
                corr = 0.0
        scores.append((col, abs(corr)))

    scores.sort(key=lambda item: item[1], reverse=True)
    selected = [col for col, _ in scores[:top_k]]
    return selected or exog_df.columns.tolist()


def compute_dynamic_pca(
    X_train_scaled: np.ndarray,
    X_test_scaled: np.ndarray,
    variance_threshold: float,
    max_components: int,
):
    """Fit PCA keeping enough components to satisfy the variance threshold."""
    if X_train_scaled.shape[1] == 0:
        return None, X_train_scaled, X_test_scaled, 0

    full_pca = PCA().fit(X_train_scaled)
    explained = np.cumsum(full_pca.explained_variance_ratio_)
    required = np.searchsorted(explained, variance_threshold) + 1
    n_components = min(max_components, X_train_scaled.shape[1], max(1, required))

    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train_scaled)
    X_test_pca = pca.transform(X_test_scaled)
    return pca, X_train_pca, X_test_pca, n_components


# -------------------------------------------------------------------
# ARIMA with PCA components as exogenous
# -------------------------------------------------------------------
def forecast_arima_with_pca(
    y_train: np.ndarray,
    y_test: np.ndarray,
    X_train_pca: np.ndarray,
    X_test_pca: np.ndarray,
):
    if not PMDARIMA_AVAILABLE:
        raise ImportError("pmdarima is not installed. Please `pip install pmdarima`.")

    X_train_used = X_train_pca
    X_test_used = X_test_pca
    if X_train_pca.ndim == 2 and X_train_pca.shape[1] > ARIMA_EXOG_MAX_COMPONENTS:
        X_train_used = X_train_pca[:, :ARIMA_EXOG_MAX_COMPONENTS]
        X_test_used = X_test_pca[:, :ARIMA_EXOG_MAX_COMPONENTS]

    model = auto_arima(
        y_train,
        X=X_train_used,
        start_p=0,
        start_q=0,
        max_p=1,
        max_q=1,
        max_order=1,
        seasonal=False,
        stepwise=True,
        suppress_warnings=True,
        error_action="ignore",
        trace=False,
    )
    y_pred = model.predict(n_periods=len(y_test), X=X_test_used)
    return y_pred


# -------------------------------------------------------------------
# Prophet with PCA components as regressors
# -------------------------------------------------------------------
def forecast_prophet_with_pca(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pca_cols: list,
):
    if not PROPHET_AVAILABLE:
        raise ImportError("prophet is not installed. Please `pip install prophet`.")

    m = Prophet()
    for col in pca_cols:
        m.add_regressor(col)

    m.fit(train_df)

    # Predict on full df (train + test) but we only evaluate on test portion
    full_df = pd.concat([train_df, test_df], axis=0)
    forecast_df = m.predict(full_df)

    # Align predictions with test period
    y_pred_full = forecast_df["yhat"].values
    n_train = len(train_df)
    y_pred_test = y_pred_full[n_train:]

    return y_pred_test


# -------------------------------------------------------------------
# Chronos with PCA components as covariates
# -------------------------------------------------------------------
def forecast_chronos_with_pca(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id_col: str = "id",
    ts_col: str = "timestamp",
    target_col: str = "target",
):
    if not CHRONOS_AVAILABLE:
        raise ImportError(
            "chronos-forecasting is not installed. Please `pip install chronos-forecasting`."
        )

    pipeline = Chronos2Pipeline.from_pretrained(
        "s3://autogluon/chronos-2",
        device_map="cpu",
    )

    prediction_length = len(test_df)

    # Chronos expects:
    #  - context_df (with target)
    #  - future_df (covariates, no target)
    future_df = test_df.drop(columns=[target_col])

    pred_df = pipeline.predict_df(
        train_df,
        future_df=future_df,
        prediction_length=prediction_length,
        quantile_levels=[0.5],
        id_column=id_col,
        timestamp_column=ts_col,
        target=target_col,
    )

    if "predictions" in pred_df.columns:
        y_pred = pred_df["predictions"].values
    elif "0.5" in pred_df.columns:
        y_pred = pred_df["0.5"].values
    else:
        raise RuntimeError("Chronos output does not contain 'predictions' or '0.5' column.")

    return y_pred


def main():
    # 1) Load data
    df = pd.read_csv(CSV_PATH)

    if TIMESTAMP_COL not in df.columns:
        raise ValueError(f"Timestamp column '{TIMESTAMP_COL}' not found in CSV.")

    df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL])
    df = df.sort_values(TIMESTAMP_COL).reset_index(drop=True)

    # All numeric feature columns (exclude timestamp)
    feature_cols = [c for c in df.columns if c != TIMESTAMP_COL]

    # Check target columns
    for col in TARGET_COLUMNS:
        if col not in df.columns:
            raise ValueError(f"Target column '{col}' not in dataset.")

    results = []
    plot_entries = []

    for target_col in TARGET_COLUMNS:
        print(f"\n=== Target: {target_col} ===")

        # Target series (drop rows with NaNs to keep models happy)
        y_series = df[target_col].astype(float)
        valid_mask = ~y_series.isna()
        if not valid_mask.all():
            dropped = len(y_series) - valid_mask.sum()
            print(f"  -> Skipping {dropped} rows with NaN target values.")

        y_clean = y_series.loc[valid_mask].reset_index(drop=True)

        # Exogenous raw features: ALL other columns except timestamp & target
        exog_cols = [c for c in feature_cols if c != target_col]
        exog_raw = df.loc[valid_mask, exog_cols].astype(float).reset_index(drop=True)

        timestamps = df.loc[valid_mask, TIMESTAMP_COL].copy().reset_index(drop=True)

        if len(y_clean) < 10:
            print("  -> Not enough non-NaN samples for this metric. Skipping.")
            continue

        combined_df = pd.concat(
            [
                pd.DataFrame({
                    "timestamp": timestamps,
                    "target": y_clean,
                }),
                exog_raw,
            ],
            axis=1,
        )

        enrichment_features = []
        max_history = 0

        if TARGET_LAGS:
            max_history = max(max_history, max(TARGET_LAGS))
            for lag in sorted(set(TARGET_LAGS)):
                col_name = f"{target_col}_lag{lag}"
                combined_df[col_name] = combined_df["target"].shift(lag)
                alias = f"{metric_display_name(target_col)}_lag{lag}"
                enrichment_features.append((col_name, alias))

        if TARGET_ROLLING_WINDOWS:
            max_history = max(max_history, max(TARGET_ROLLING_WINDOWS))
            for window in sorted(set(TARGET_ROLLING_WINDOWS)):
                mean_col = f"{target_col}_rollmean{window}"
                std_col = f"{target_col}_rollstd{window}"
                combined_df[mean_col] = combined_df["target"].rolling(window).mean()
                combined_df[std_col] = combined_df["target"].rolling(window).std()
                short_name = metric_display_name(target_col)
                enrichment_features.append((mean_col, f"{short_name}_rollmean{window}"))
                enrichment_features.append((std_col, f"{short_name}_rollstd{window}"))

        if max_history > 0:
            if len(combined_df) <= max_history:
                print("  -> Not enough samples after applying lag/rolling features. Skipping.")
                continue
            combined_df = combined_df.iloc[max_history:].reset_index(drop=True)
        else:
            combined_df = combined_df.reset_index(drop=True)

        timestamps = combined_df["timestamp"].reset_index(drop=True)
        y = combined_df["target"].values
        exog_raw = combined_df.drop(columns=["timestamp", "target"]).reset_index(drop=True)

        if len(y) < 10:
            print("  -> Not enough samples after history adjustment. Skipping.")
            continue

        # Build combined DataFrame for splitting
        combined = pd.DataFrame({
            "timestamp": timestamps,
            "target": y,
        })
        # We'll attach exog_raw after the split using indices
        train_idx = int(len(combined) * TRAIN_FRACTION)
        train_mask = combined.index < train_idx
        test_mask = ~train_mask

        if train_mask.sum() < 5 or test_mask.sum() < 5:
            print("  -> Train/test split too small. Skipping.")
            continue

        y_train = y[train_mask]
        y_test = y[test_mask]

        plot_entry = {
            "metric": target_col,
            "timestamps": timestamps.loc[test_mask].values,
            "actual": y_test,
            "predictions": {},
        }

        # Optional feature selection using only the training rows (always keep enrichment cols)
        enrichment_column_names = [col for col, _ in enrichment_features]
        if USE_TOPK_FEATURES and exog_raw.shape[1] > TOP_K_FEATURES:
            selected_cols = select_top_correlated_features(
                exog_raw,
                pd.Series(y),
                train_mask,
                TOP_K_FEATURES,
            )
            for col in enrichment_column_names:
                if col in exog_raw.columns and col not in selected_cols:
                    selected_cols.append(col)
            exog_context = exog_raw[selected_cols]
            print(f"  -> Using top {len(selected_cols)} correlated contextual features out of {len(exog_cols)} (enrichment forced).")
        else:
            exog_context = exog_raw
            print(f"  -> Using all {exog_context.shape[1]} contextual features.")

        # Separate target enrichment columns (lags/rollings) from broader context
        present_enrichment = [pair for pair in enrichment_features if pair[0] in exog_context.columns]
        enrichment_actual_cols = [col for col, _ in present_enrichment]
        enrichment_alias_cols = [alias for _, alias in present_enrichment]

        context_cols = [c for c in exog_context.columns if c not in enrichment_actual_cols]

        print("  -> Preprocessing contextual features (PCA + target enrichments)...")

        # Contextual (non-enrichment) block -> Impute + Scale + PCA
        X_train_pca = np.empty((len(y_train), 0))
        X_test_pca = np.empty((len(y_test), 0))
        pca_cols: List[str] = []
        n_components_used = 0

        if context_cols:
            X_train_context = exog_context.loc[train_mask, context_cols].values
            X_test_context = exog_context.loc[test_mask, context_cols].values

            context_imputer = SimpleImputer(strategy="median")
            X_train_context = context_imputer.fit_transform(X_train_context)
            X_test_context = context_imputer.transform(X_test_context)

            context_scaler = StandardScaler(with_mean=True, with_std=True)
            X_train_context = context_scaler.fit_transform(X_train_context)
            X_test_context = context_scaler.transform(X_test_context)

            _, X_train_pca, X_test_pca, n_components_used = compute_dynamic_pca(
                X_train_context,
                X_test_context,
                PCA_VARIANCE_THRESHOLD,
                MAX_PCA_COMPONENTS,
            )

            if n_components_used > 0:
                pca_cols = [f"PC{i+1}" for i in range(n_components_used)]
                print(
                    f"    PCA retained {n_components_used} components "
                    f"(>= {int(PCA_VARIANCE_THRESHOLD * 100)}% variance)."
                )
            else:
                print("    PCA skipped (no contextual components met the variance threshold).")

        # Target enrichment block -> Scale (optionally impute)
        X_train_enrichment = np.empty((len(y_train), 0))
        X_test_enrichment = np.empty((len(y_test), 0))

        if enrichment_actual_cols:
            enrich_train = exog_context.loc[train_mask, enrichment_actual_cols].values
            enrich_test = exog_context.loc[test_mask, enrichment_actual_cols].values

            enrich_imputer = SimpleImputer(strategy="median")
            enrich_train = enrich_imputer.fit_transform(enrich_train)
            enrich_test = enrich_imputer.transform(enrich_test)

            enrich_scaler = StandardScaler(with_mean=True, with_std=True)
            X_train_enrichment = enrich_scaler.fit_transform(enrich_train)
            X_test_enrichment = enrich_scaler.transform(enrich_test)

        # Combine PCA components + enrichment signals
        feature_blocks_train = []
        feature_blocks_test = []
        feature_names: List[str] = []

        if X_train_pca.size > 0:
            feature_blocks_train.append(X_train_pca)
            feature_blocks_test.append(X_test_pca)
            feature_names.extend(pca_cols)

        if X_train_enrichment.size > 0:
            feature_blocks_train.append(X_train_enrichment)
            feature_blocks_test.append(X_test_enrichment)
            feature_names.extend(enrichment_alias_cols)

        if not feature_blocks_train:
            print("  -> No contextual or enrichment features available after preprocessing. Skipping.")
            continue

        X_train_features = np.hstack(feature_blocks_train)
        X_test_features = np.hstack(feature_blocks_test)
        feature_dim = X_train_features.shape[1]

        print(f"    Final feature matrix has {feature_dim} columns ({len(pca_cols)} PCA + {len(enrichment_alias_cols)} enrichment).")

        # Prophet/Chronos train/test dataframes
        train_df_for_prophet = pd.DataFrame({
            "ds": timestamps.loc[train_mask].values,
            "y": y_train,
        })
        test_df_for_prophet = pd.DataFrame({
            "ds": timestamps.loc[test_mask].values,
            "y": y_test,
        })

        for i, col_name in enumerate(feature_names):
            train_df_for_prophet[col_name] = X_train_features[:, i]
            test_df_for_prophet[col_name] = X_test_features[:, i]

        # Chronos expects id, timestamp, target, + covariates
        train_df_for_chronos = pd.DataFrame({
            "id": "EGM-1",
            "timestamp": timestamps.loc[train_mask].values,
            "target": y_train,
        })
        test_df_for_chronos = pd.DataFrame({
            "id": "EGM-1",
            "timestamp": timestamps.loc[test_mask].values,
            "target": y_test,
        })
        for i, col_name in enumerate(feature_names):
            train_df_for_chronos[col_name] = X_train_features[:, i]
            test_df_for_chronos[col_name] = X_test_features[:, i]

        # -------------------------------
        # ARIMA
        # -------------------------------
        if USE_ARIMA and PMDARIMA_AVAILABLE:
            try:
                print("  -> ARIMA with contextual exogenous features...")
                y_pred = forecast_arima_with_pca(y_train, y_test, X_train_features, X_test_features)
                metrics = compute_error_metrics(y_test, y_pred)
                model_label = f"ARIMA_ctx{feature_dim}"
                entry = {"metric": target_col, "model": model_label}
                entry.update(metrics)
                results.append(entry)
                plot_entry["predictions"][model_label] = y_pred
            except Exception as e:
                print(f"    [ARIMA] Failed: {e}")
        else:
            print("  [ARIMA] Skipped (not enabled or pmdarima missing).")

        # -------------------------------
        # Prophet
        # -------------------------------
        if USE_PROPHET and PROPHET_AVAILABLE:
            try:
                print("  -> Prophet with contextual regressors...")
                y_pred = forecast_prophet_with_pca(
                    train_df_for_prophet,
                    test_df_for_prophet,
                    feature_names,
                )
                metrics = compute_error_metrics(y_test, y_pred)
                model_label = f"Prophet_ctx{feature_dim}"
                entry = {"metric": target_col, "model": model_label}
                entry.update(metrics)
                results.append(entry)
                plot_entry["predictions"][model_label] = y_pred
            except Exception as e:
                print(f"    [Prophet] Failed: {e}")
        else:
            print("  [Prophet] Skipped (not enabled or prophet missing).")

        # -------------------------------
        # Chronos
        # -------------------------------
        if USE_CHRONOS and CHRONOS_AVAILABLE:
            try:
                print("  -> Chronos with contextual covariates...")
                y_pred = forecast_chronos_with_pca(
                    train_df_for_chronos,
                    test_df_for_chronos,
                    id_col="id",
                    ts_col="timestamp",
                    target_col="target",
                )
                metrics = compute_error_metrics(y_test, y_pred)
                model_label = f"Chronos_ctx{feature_dim}"
                entry = {"metric": target_col, "model": model_label}
                entry.update(metrics)
                results.append(entry)
                plot_entry["predictions"][model_label] = y_pred
            except Exception as e:
                print(f"    [Chronos] Failed: {e}")
        else:
            print("  [Chronos] Skipped (not enabled or chronos missing).")

        if plot_entry["predictions"]:
            plot_entries.append(plot_entry)

    # Save results
    if results:
        out_df = pd.DataFrame(results)
        out_path = FORECAST_BASE_DIR / f"error_metrics_pca{MAX_PCA_COMPONENTS}.csv"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_df.to_csv(out_path, index=False)
        print(f"\nSaved error metrics to: {out_path}")
        plot_mape_barchart(
            out_df,
            TARGET_COLUMNS,
            os.path.join(ERROR_BAR_DIR, "mape_barchart_multivariate.png"),
            "Multivariate Forecasting MAPE",
        )
    else:
        print("\nNo results to save. All models failed or were skipped.")

    generate_prediction_plots(plot_entries)


if __name__ == "__main__":
    main()
