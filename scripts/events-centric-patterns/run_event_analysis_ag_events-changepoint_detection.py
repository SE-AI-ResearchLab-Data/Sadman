# """
# Change-point detection with event alignment.
# run_event_analysis_ag_events.py

# This script:
# 1) Loads metrics and runs statistical change-point detection (ruptures PELT if
#    available; falls back to a simple sliding-window detector otherwise).
# 2) Loads event timestamps from a ``.replayevents`` JSON file.
# 3) Builds a single combined plot showing robust-scaled metrics, their detected
#    change points, and event timestamps on the same timeline.
# 4) Saves a JSON summary that includes nearest-event distances for each change
#    point to help assess whether events precede/follow metric shifts.
# """

# from __future__ import annotations

# import json
# from pathlib import Path
# from typing import List, Optional

# import numpy as np
# import pandas as pd
# from collections import Counter


# # ---------------------------------------------------------------------------
# # Configuration

# # Metrics to analyse.
# METRIC_NAMES = [
#     # "windows_cpu_time_total__core_00__job_AscentPushProxyMetrics__mode_interrupt__original_target_IGTEGM00012994EDB2__source_AscentFoundation",
#     # "windows_memory_available_bytes__job_AscentPushProxyMetrics__original_target_IGTEGM00012994EDB2__source_AscentFoundation",
#     # "windows_memory_committed_bytes__job_AscentPushProxyMetrics__original_target_IGTEGM00012994EDB2__source_AscentFoundation",
#     # "windows_physical_disk_read_bytes_total__disk_29__job_AscentPushProxyMetrics__original_target_IGTEGM00012994EDB2__source_AscentFoundation",
#     # "windows_cpu_interrupts_total__core_00__job_AscentPushProxyMetrics__original_target_IGTEGM00012994EDB2__source_AscentFoundation",
#     # November 12 metrics
#     "windows_cpu_time_total__core_00__job_AscentMetrics__mode_interrupt",
#     "windows_memory_available_bytes__job_AscentMetrics",
#     "windows_memory_committed_bytes__job_AscentMetrics",
#     # "windows_physical_disk_read_bytes_total__disk_29__job_AscentMetrics",
#     "windows_cpu_interrupts_total__core_00__job_AscentMetrics"
# ]

# # Plot start filter; set to None to show full timeline.
# PLOT_START_TIME: pd.Timestamp | None = None

# # How close (in seconds) an event must be to count as "near" a change point.
# NEAR_EVENT_THRESHOLD_SECONDS = 10 * 60  # 10 minutes


# # ---------------------------------------------------------------------------
# # Loading helpers

# def load_metrics(csv_path: str) -> pd.DataFrame:
#     metrics = pd.read_csv(csv_path, parse_dates=["timestamp"])
#     return metrics


# def load_events(events_path: str) -> pd.DataFrame:
#     """Load events from the replayevents JSON file."""
#     with open(events_path, "r") as f:
#         data = json.load(f)
#     events = data.get("Events", [])
#     records = []
#     for ev in events:
#         # ts = ev.get("Timestamp_Updated") or ev.get("Timestamp")
#         ts = ev.get("Timestamp_Updated")
#         if ts is None:
#             continue
#         ts_parsed = pd.to_datetime(ts, utc=True).tz_convert(None)  # normalize to naive UTC to match metrics
#         records.append(
#             {
#                 "timestamp": ts_parsed,
#                 "name": ev.get("Name", "Unknown"),
#             }
#         )
#     df = pd.DataFrame(records)
#     if df.empty:
#         return df
#     return df.sort_values("timestamp").reset_index(drop=True)


# # ---------------------------------------------------------------------------
# # Utility functions

# def _display_name(metric: str) -> str:
#     """Trim metric name to prefix before double underscore for legend clarity."""
#     return metric.split("__", 1)[0]


# def _robust_scale(series: pd.Series) -> pd.Series:
#     """Center by median and scale by MAD to reduce outlier influence."""
#     med = series.median()
#     mad = (series - med).abs().median()
#     centered = series - med
#     if mad > 0:
#         return centered / mad
#     std = series.std()
#     return centered / std if std > 0 else centered


# def simple_change_point_detection(
#     series: pd.Series,
#     window: int = 20,
#     threshold: float = 3.0,
#     min_distance: int = 20,
# ) -> List[int]:
#     """Simple sliding-window based detector (fallback if ruptures unavailable)."""
#     values = series.values.astype(float)
#     n = len(values)
#     if n < 2 * window + 1:
#         return []
#     cumsum = np.cumsum(np.insert(values, 0, 0))
#     means = (cumsum[window:] - cumsum[:-window]) / window
#     diffs = means[window:] - means[:-window]
#     diffs = diffs[~np.isnan(diffs)]
#     if diffs.size == 0:
#         return []
#     std = np.std(diffs)
#     if std == 0:
#         return []
#     z = np.abs(diffs) / std
#     candidate_idx = np.where(z > threshold)[0] + 2 * window
#     change_points = []
#     last_cp = -min_distance
#     for idx in candidate_idx:
#         if idx - last_cp >= min_distance:
#             change_points.append(int(idx))
#             last_cp = idx
#     return change_points


# def ruptures_change_point_detection(
#     series: pd.Series,
#     model: str = "rbf",
#     penalty: float = 3.0,
# ) -> Optional[List[int]]:
#     """Use ruptures PELT if available; returns None if the lib is missing."""
#     try:
#         import ruptures as rpt
#     except Exception:
#         return None

#     values = series.values.astype(float)
#     if len(values) < 5:
#         return []
#     algo = rpt.Pelt(model=model).fit(values)
#     # ruptures returns end indices (1-based); drop final len entry
#     bkps = algo.predict(pen=penalty)
#     return [idx - 1 for idx in bkps if idx < len(values)]


# def nearest_past_event_info(
#     cp_times: List[pd.Timestamp], events_df: pd.DataFrame
# ) -> List[dict]:
#     """
#     For each change point time, find the nearest event(s) that occurred at or before it.

#     If multiple events share the most recent timestamp <= cp_time, all of them are returned.
#     """
#     if events_df.empty:
#         return []

#     out: List[dict] = []
#     for cp_time in cp_times:
#         past_events = events_df[events_df["timestamp"] <= cp_time]
#         if past_events.empty:
#             out.append({"cp_time": cp_time, "events": []})
#             continue

#         latest_ts = past_events["timestamp"].max()
#         tied = past_events[past_events["timestamp"] == latest_ts]

#         events_list = []
#         for _, row in tied.iterrows():
#             delta_seconds = int((cp_time - row["timestamp"]).total_seconds())
#             events_list.append(
#                 {
#                     "nearest_event_time": row["timestamp"],
#                     "nearest_event_name": str(row["name"]),
#                     "delta_seconds": delta_seconds,
#                     "near_event": delta_seconds <= NEAR_EVENT_THRESHOLD_SECONDS,
#                 }
#             )

#         out.append({"cp_time": cp_time, "events": events_list})

#     return out


# # ---------------------------------------------------------------------------
# # Summary helpers

# def _event_category(name: str) -> str:
#     """Roughly bucket events into categories for high-level reporting."""
#     if not name:
#         return "Other"
#     name_upper = name.upper()
#     if name_upper.startswith("IO\\") or name_upper.startswith("INPUT\\"):
#         return "Player Interaction"
#     if name_upper.startswith("CONTEXT\\") or name_upper.startswith("SYSTEM\\") or name_upper.startswith("TILT\\"):
#         return "System Error/Context"
#     if name_upper.startswith("SECURITY\\"):
#         return "Security/Compliance"
#     return "Other"


# def summarize_change_points(cp_results: list) -> dict:
#     """
#     Compute high-level stats:
#     - overall correlation rate (linked change points / total),
#     - category breakdown using the first linked event per change point
#       (to avoid double-counting).
#     """
#     total_cps = 0
#     linked_cps = 0
#     category_counts: Counter[str] = Counter()
#     category_examples: dict[str, Counter[str]] = {}

#     for result in cp_results:
#         cp_times = result.get("change_point_times", [])
#         nearest_list = result.get("nearest_events", [])
#         for idx, _ in enumerate(cp_times):
#             total_cps += 1
#             nearest_info = nearest_list[idx] if idx < len(nearest_list) else {"events": []}
#             events = nearest_info.get("events", [])
#             linked_events = [ev for ev in events if ev.get("near_event")]
#             if not linked_events:
#                 continue
#             linked_cps += 1
#             primary_name = str(linked_events[0].get("nearest_event_name", "")).strip()
#             category = _event_category(primary_name)
#             category_counts[category] += 1
#             if category not in category_examples:
#                 category_examples[category] = Counter()
#             category_examples[category][primary_name] += 1

#     correlation_rate = (linked_cps / total_cps * 100.0) if total_cps else 0.0
#     category_rows = []
#     for cat, count in category_counts.most_common():
#         pct = (count / linked_cps * 100.0) if linked_cps else 0.0
#         example, _ = category_examples.get(cat, Counter()).most_common(1)[0]
#         category_rows.append(
#             {
#                 "category": cat,
#                 "primary_example": example,
#                 "count": count,
#                 "percentage": pct,
#             }
#         )

#     return {
#         "total_change_points": total_cps,
#         "linked_change_points": linked_cps,
#         "correlation_rate_pct": correlation_rate,
#         "category_breakdown": category_rows,
#     }


# # ---------------------------------------------------------------------------
# # Plotting

# def plot_combined_change_points(
#     metrics_df: pd.DataFrame,
#     cp_results: list,
#     events_df: pd.DataFrame,
#     output_dir: Path,
#     start_time: pd.Timestamp | None = None,
# ) -> None:
#     """Create a single plot overlaying metrics, change points, and events."""
#     try:
#         import matplotlib.pyplot as plt
#     except Exception as exc:
#         print(f"matplotlib unavailable; skipping combined plot ({exc})")
#         return

#     metrics_df = metrics_df.set_index("timestamp")
#     output_dir.mkdir(parents=True, exist_ok=True)

#     plt.figure(figsize=(12, 6))
#     colors = plt.get_cmap("tab10").colors
#     plotted = 0

#     for idx, result in enumerate(cp_results):
#         metric = result["metric"]
#         if metric not in metrics_df.columns:
#             continue

#         series = metrics_df[metric]
#         if start_time is not None:
#             series = series[series.index >= start_time]
#         if series.dropna().empty:
#             continue

#         # Robust scale on non-NA values; keep full index to preserve x-limits even if trailing NAs exist.
#         scaled_non_na = _robust_scale(series.dropna())
#         scaled = pd.Series(index=series.index, dtype=float)
#         scaled.loc[scaled_non_na.index] = scaled_non_na

#         color = colors[idx % len(colors)]
#         plt.plot(
#             scaled.index,
#             scaled.values,
#             label=_display_name(metric),
#             linewidth=1.2,
#             color=color,
#         )

#         for cp_time in result.get("change_point_times", []):
#             if start_time is not None and cp_time < series.index.min():
#                 continue
#             plt.axvline(cp_time, color=color, linestyle="--", alpha=0.35, linewidth=1)

#         plotted += 1

#     if plotted == 0:
#         print("No data available to plot.")
#         plt.close()
#         return

#     plt.title("Combined metrics with change points and events (robust scaled)")
#     plt.xlabel("Time")
#     plt.ylabel("Standardized value")
#     plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0)
#     # Ensure full timeline is shown even if trailing NAs exist.
#     plt.xlim(metrics_df.index.min(), metrics_df.index.max())
#     plt.tight_layout()

#     out_path = output_dir / "combined_change_points_events.png"
#     plt.savefig(out_path, dpi=170, bbox_inches="tight")
#     plt.close()
#     print(f"Saved combined change-point + events plot: {out_path}")


# # ---------------------------------------------------------------------------
# # Main analysis

# def main(metrics_csv: str, events_path: str) -> None:
#     print(f"Loading metrics from {metrics_csv} ...")
#     metrics = load_metrics(metrics_csv)
#     plot_dir = Path("plots")

#     missing = [m for m in METRIC_NAMES if m not in metrics.columns]
#     if missing:
#         raise ValueError(f"The following metrics are not present in the CSV: {missing}")

#     print(f"Loading events from {events_path} ...")
#     events_df = load_events(events_path)
#     print(f"Loaded {len(events_df)} event(s)")
#     # Quick info on time coverage to catch truncated ranges.
#     print(
#         f"Metrics time span: {metrics['timestamp'].min()} -> {metrics['timestamp'].max()}"
#     )
#     if not events_df.empty:
#         print(
#             f"Events time span: {events_df['timestamp'].min()} -> {events_df['timestamp'].max()}"
#         )
#         # Restrict analysis window to 1 hour before first event through 1 hour after last event.
#         window_start = events_df["timestamp"].min() - pd.Timedelta(hours=.2)
#         window_end = events_df["timestamp"].max() + pd.Timedelta(hours=.2)
#         metrics_before = len(metrics)
#         metrics = metrics[
#             (metrics["timestamp"] >= window_start) & (metrics["timestamp"] <= window_end)
#         ]
#         events_df = events_df[
#             (events_df["timestamp"] >= window_start) & (events_df["timestamp"] <= window_end)
#         ]
#         print(
#             f"Restricting analysis to [{window_start}, {window_end}] -> "
#             f"kept {len(metrics)}/{metrics_before} metric rows"
#         )
#     else:
#         print("No events found; skipping time-window restriction.")

#     print("Running change-point detection for each metric ...")
#     cp_results = []
#     for m in METRIC_NAMES:
#         series = metrics.set_index("timestamp")[m]
#         series_no_na = series.dropna()

#         cp_idx = ruptures_change_point_detection(series_no_na, model="rbf", penalty=3.0)
#         method_used = "ruptures_pelt"
#         if cp_idx is None:
#             cp_idx = simple_change_point_detection(series_no_na, window=20, threshold=2, min_distance=20)
#             method_used = "simple"

#         cp_times = series_no_na.index[cp_idx].tolist()
#         nearest = nearest_past_event_info(cp_times, events_df)

#         cp_results.append(
#             {
#                 "metric": m,
#                 "method": method_used,
#                 "change_point_indices": cp_idx,
#                 "change_point_times": cp_times,
#                 "nearest_events": nearest,
#             }
#         )

#         print(f"Metric: {m}")
#         print(f"  Method: {method_used}")
#         print(f"  Detected {len(cp_idx)} change point(s)")
#         if cp_times:
#             print(f"  First few change point times: {cp_times[:5]}")

#     cp_file = "change_points_with_events.json"
#     with open(cp_file, "w") as f:
#         json.dump(cp_results, f, default=str, indent=2)
#     print(f"Change-point results saved to {cp_file}")

#     # Write a CSV with one row per change point, including nearest past events.
#     rows = []
#     for result in cp_results:
#         metric = result["metric"]
#         method = result["method"]
#         cp_indices = result["change_point_indices"]
#         cp_times = result["change_point_times"]
#         nearest_list = result["nearest_events"]

#         for idx, cp_time in enumerate(cp_times):
#             cp_idx = cp_indices[idx] if idx < len(cp_indices) else None
#             nearest_info = nearest_list[idx] if idx < len(nearest_list) else {"events": []}
#             events = nearest_info.get("events", [])

#             if not events:
#                 rows.append(
#                     {
#                         "metric": metric,
#                         "method": method,
#                         "change_point_index": cp_idx,
#                         "change_point_time": cp_time,
#                         "nearest_event_time": "",
#                         "nearest_event_name": "",
#                         "delta_seconds": "",
#                         "near_event": "",
#                     }
#                 )
#             else:
#                 for ev in events:
#                     rows.append(
#                         {
#                             "metric": metric,
#                             "method": method,
#                             "change_point_index": cp_idx,
#                             "change_point_time": cp_time,
#                             "nearest_event_time": ev["nearest_event_time"],
#                             "nearest_event_name": ev["nearest_event_name"],
#                             "delta_seconds": ev["delta_seconds"],
#                             "near_event": ev["near_event"],
#                         }
#                     )

#     metric_cp_csv = "metric_changepoints.csv"
#     pd.DataFrame(rows).to_csv(metric_cp_csv, index=False)
#     print(f"Per-change-point summary saved to {metric_cp_csv}")

#     # High-level summary (executive-style) -----------------------------------
#     summary = summarize_change_points(cp_results)
#     summary_file = "change_point_event_summary.json"
#     with open(summary_file, "w") as f:
#         json.dump(summary, f, indent=2)

#     print("\n=== High-level Summary (Change Points vs Events) ===")
#     total = summary["total_change_points"]
#     linked = summary["linked_change_points"]
#     rate = summary["correlation_rate_pct"]
#     print(f"Correlation rate: {rate:.2f}% ({linked} of {total} change points linked to an event)")
#     print("Top correlated event categories (by linked change points):")
#     for row in summary["category_breakdown"]:
#         cat = row["category"]
#         example = row["primary_example"]
#         count = row["count"]
#         pct = row["percentage"]
#         print(f"  - {cat}: {pct:.2f}% ({count} instances), primary example: {example}")

#     plot_combined_change_points(
#         metrics,
#         cp_results,
#         events_df,
#         plot_dir / "change_points",
#         start_time=PLOT_START_TIME,
#     )


# if __name__ == "__main__":
#     DEFAULT_METRICS_CSV = r"E:\EGM Health\sakib\inputs\2025_11_12_pond_snapshots\IGTEGM-00012994EDB2_9182.csv"
#     # DEFAULT_EVENTS_PATH = r"E:\EGM Health\sadman\failure_data_november_12\AutoplayDoorInterjections2\final_sample_tilt_events_changepoints12 to13_recorded-1762095723925_8_hoursPST.replayevents"
#     DEFAULT_EVENTS_PATH = r"E:\EGM Health\sakib\00_tsdb_data_and_event_logs\2025_11_12_pond_snapshots\AutoplayDoorInterjections2\recorded-1762095723925_8_hoursPST.replayevents"
#     main(metrics_csv=DEFAULT_METRICS_CSV, events_path=DEFAULT_EVENTS_PATH)



"""
Change-point detection with event alignment.
run_event_analysis_ag_events.py

This script:
1) Loads metrics and runs statistical change-point detection (ruptures PELT if
   available; falls back to a simple sliding-window detector otherwise).
2) Loads event timestamps from a ``.replayevents`` JSON file.
3) Builds a single combined plot showing robust-scaled metrics, their detected
   change points, and event timestamps on the same timeline.
4) Saves a JSON summary that includes nearest-event distances for each change
   point to help assess whether events precede/follow metric shifts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
from collections import Counter


# ---------------------------------------------------------------------------
# Configuration

def load_metric_names(txt_path: Path) -> list[str]:
    """
    Load metric names from a text file.
    Ignores empty lines and lines starting with '#'.
    """
    metrics = []
    with txt_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            metrics.append(line)
    return metrics


# Resolve paths relative to this script
BASE_DIR = Path(__file__).resolve().parents[2]

# Metrics list file (relative)
METRIC_NAMES_FILE = (
    BASE_DIR
    / "inputs"
    / "2025_11_12_pond_snapshots"
    / "metric_names_changepoint_detection.txt"
)

# Metrics to analyse (loaded from txt file).
METRIC_NAMES = load_metric_names(METRIC_NAMES_FILE)

# Plot start filter; set to None to show full timeline.
PLOT_START_TIME: pd.Timestamp | None = None

# How close (in seconds) an event must be to count as "near" a change point.
NEAR_EVENT_THRESHOLD_SECONDS = 10 * 60  # 10 minutes


# Output directory (relative -> resolves to requested E:\EGM Health\sakib\results\...)
OUTPUT_DIR = (
    BASE_DIR
    / "results"
    / "2025_11_12_pond_snapshots"
    / "events"
    / "changepoint-detection"
)


# ---------------------------------------------------------------------------
# Loading helpers

def load_metrics(csv_path: str) -> pd.DataFrame:
    metrics = pd.read_csv(csv_path, parse_dates=["timestamp"])
    return metrics


def load_events(events_path: str) -> pd.DataFrame:
    """Load events from the replayevents JSON file."""
    with open(events_path, "r") as f:
        data = json.load(f)
    events = data.get("Events", [])
    records = []
    for ev in events:
        # ts = ev.get("Timestamp_Updated") or ev.get("Timestamp")
        ts = ev.get("Timestamp_Updated")
        if ts is None:
            continue
        ts_parsed = pd.to_datetime(ts, utc=True).tz_convert(None)  # normalize to naive UTC to match metrics
        records.append(
            {
                "timestamp": ts_parsed,
                "name": ev.get("Name", "Unknown"),
            }
        )
    df = pd.DataFrame(records)
    if df.empty:
        return df
    return df.sort_values("timestamp").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Utility functions

def _display_name(metric: str) -> str:
    """Trim metric name to prefix before double underscore for legend clarity."""
    return metric.split("__", 1)[0]


def _robust_scale(series: pd.Series) -> pd.Series:
    """Center by median and scale by MAD to reduce outlier influence."""
    med = series.median()
    mad = (series - med).abs().median()
    centered = series - med
    if mad > 0:
        return centered / mad
    std = series.std()
    return centered / std if std > 0 else centered


def simple_change_point_detection(
    series: pd.Series,
    window: int = 20,
    threshold: float = 3.0,
    min_distance: int = 20,
) -> List[int]:
    """Simple sliding-window based detector (fallback if ruptures unavailable)."""
    values = series.values.astype(float)
    n = len(values)
    if n < 2 * window + 1:
        return []
    cumsum = np.cumsum(np.insert(values, 0, 0))
    means = (cumsum[window:] - cumsum[:-window]) / window
    diffs = means[window:] - means[:-window]
    diffs = diffs[~np.isnan(diffs)]
    if diffs.size == 0:
        return []
    std = np.std(diffs)
    if std == 0:
        return []
    z = np.abs(diffs) / std
    candidate_idx = np.where(z > threshold)[0] + 2 * window
    change_points = []
    last_cp = -min_distance
    for idx in candidate_idx:
        if idx - last_cp >= min_distance:
            change_points.append(int(idx))
            last_cp = idx
    return change_points


def ruptures_change_point_detection(
    series: pd.Series,
    model: str = "rbf",
    penalty: float = 3.0,
) -> Optional[List[int]]:
    """Use ruptures PELT if available; returns None if the lib is missing."""
    try:
        import ruptures as rpt
    except Exception:
        return None

    values = series.values.astype(float)
    if len(values) < 5:
        return []
    algo = rpt.Pelt(model=model).fit(values)
    # ruptures returns end indices (1-based); drop final len entry
    bkps = algo.predict(pen=penalty)
    return [idx - 1 for idx in bkps if idx < len(values)]


def nearest_past_event_info(
    cp_times: List[pd.Timestamp], events_df: pd.DataFrame
) -> List[dict]:
    """
    For each change point time, find the nearest event(s) that occurred at or before it.

    If multiple events share the most recent timestamp <= cp_time, all of them are returned.
    """
    if events_df.empty:
        return []

    out: List[dict] = []
    for cp_time in cp_times:
        past_events = events_df[events_df["timestamp"] <= cp_time]
        if past_events.empty:
            out.append({"cp_time": cp_time, "events": []})
            continue

        latest_ts = past_events["timestamp"].max()
        tied = past_events[past_events["timestamp"] == latest_ts]

        events_list = []
        for _, row in tied.iterrows():
            delta_seconds = int((cp_time - row["timestamp"]).total_seconds())
            events_list.append(
                {
                    "nearest_event_time": row["timestamp"],
                    "nearest_event_name": str(row["name"]),
                    "delta_seconds": delta_seconds,
                    "near_event": delta_seconds <= NEAR_EVENT_THRESHOLD_SECONDS,
                }
            )

        out.append({"cp_time": cp_time, "events": events_list})

    return out


# ---------------------------------------------------------------------------
# Summary helpers

def _event_category(name: str) -> str:
    """Roughly bucket events into categories for high-level reporting."""
    if not name:
        return "Other"
    name_upper = name.upper()
    if name_upper.startswith("IO\\") or name_upper.startswith("INPUT\\"):
        return "Player Interaction"
    if name_upper.startswith("CONTEXT\\") or name_upper.startswith("SYSTEM\\") or name_upper.startswith("TILT\\"):
        return "System Error/Context"
    if name_upper.startswith("SECURITY\\"):
        return "Security/Compliance"
    return "Other"


def summarize_change_points(cp_results: list) -> dict:
    """
    Compute high-level stats:
    - overall correlation rate (linked change points / total),
    - category breakdown using the first linked event per change point
      (to avoid double-counting).
    """
    total_cps = 0
    linked_cps = 0
    category_counts: Counter[str] = Counter()
    category_examples: dict[str, Counter[str]] = {}

    for result in cp_results:
        cp_times = result.get("change_point_times", [])
        nearest_list = result.get("nearest_events", [])
        for idx, _ in enumerate(cp_times):
            total_cps += 1
            nearest_info = nearest_list[idx] if idx < len(nearest_list) else {"events": []}
            events = nearest_info.get("events", [])
            linked_events = [ev for ev in events if ev.get("near_event")]
            if not linked_events:
                continue
            linked_cps += 1
            primary_name = str(linked_events[0].get("nearest_event_name", "")).strip()
            category = _event_category(primary_name)
            category_counts[category] += 1
            if category not in category_examples:
                category_examples[category] = Counter()
            category_examples[category][primary_name] += 1

    correlation_rate = (linked_cps / total_cps * 100.0) if total_cps else 0.0
    category_rows = []
    for cat, count in category_counts.most_common():
        pct = (count / linked_cps * 100.0) if linked_cps else 0.0
        example, _ = category_examples.get(cat, Counter()).most_common(1)[0]
        category_rows.append(
            {
                "category": cat,
                "primary_example": example,
                "count": count,
                "percentage": pct,
            }
        )

    return {
        "total_change_points": total_cps,
        "linked_change_points": linked_cps,
        "correlation_rate_pct": correlation_rate,
        "category_breakdown": category_rows,
    }


# ---------------------------------------------------------------------------
# Plotting

def plot_combined_change_points(
    metrics_df: pd.DataFrame,
    cp_results: list,
    events_df: pd.DataFrame,
    output_dir: Path,
    start_time: pd.Timestamp | None = None,
) -> None:
    """Create a single plot overlaying metrics, change points, and events."""
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib unavailable; skipping combined plot ({exc})")
        return

    metrics_df = metrics_df.set_index("timestamp")
    output_dir.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 6))
    colors = plt.get_cmap("tab10").colors
    plotted = 0

    for idx, result in enumerate(cp_results):
        metric = result["metric"]
        if metric not in metrics_df.columns:
            continue

        series = metrics_df[metric]
        if start_time is not None:
            series = series[series.index >= start_time]
        if series.dropna().empty:
            continue

        # Robust scale on non-NA values; keep full index to preserve x-limits even if trailing NAs exist.
        scaled_non_na = _robust_scale(series.dropna())
        scaled = pd.Series(index=series.index, dtype=float)
        scaled.loc[scaled_non_na.index] = scaled_non_na

        color = colors[idx % len(colors)]
        plt.plot(
            scaled.index,
            scaled.values,
            label=_display_name(metric),
            linewidth=1.2,
            color=color,
        )

        for cp_time in result.get("change_point_times", []):
            if start_time is not None and cp_time < series.index.min():
                continue
            plt.axvline(cp_time, color=color, linestyle="--", alpha=0.35, linewidth=1)

        plotted += 1

    if plotted == 0:
        print("No data available to plot.")
        plt.close()
        return

    plt.title("Combined metrics with change points and events (robust scaled)")
    plt.xlabel("Time")
    plt.ylabel("Standardized value")
    plt.legend(loc="upper left", bbox_to_anchor=(1.02, 1), borderaxespad=0.0)
    # Ensure full timeline is shown even if trailing NAs exist.
    plt.xlim(metrics_df.index.min(), metrics_df.index.max())
    plt.tight_layout()

    out_path = output_dir / "combined_change_points_events.png"
    plt.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close()
    print(f"Saved combined change-point + events plot: {out_path}")


# ---------------------------------------------------------------------------
# Main analysis

def main(metrics_csv: str, events_path: str) -> None:
    print(f"Loading metrics from {metrics_csv} ...")
    metrics = load_metrics(metrics_csv)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    plot_dir = OUTPUT_DIR / "plots"

    missing = [m for m in METRIC_NAMES if m not in metrics.columns]
    if missing:
        raise ValueError(f"The following metrics are not present in the CSV: {missing}")

    print(f"Loading events from {events_path} ...")
    events_df = load_events(events_path)
    print(f"Loaded {len(events_df)} event(s)")
    # Quick info on time coverage to catch truncated ranges.
    print(
        f"Metrics time span: {metrics['timestamp'].min()} -> {metrics['timestamp'].max()}"
    )
    if not events_df.empty:
        print(
            f"Events time span: {events_df['timestamp'].min()} -> {events_df['timestamp'].max()}"
        )
        # Restrict analysis window to 1 hour before first event through 1 hour after last event.
        window_start = events_df["timestamp"].min() - pd.Timedelta(hours=.2)
        window_end = events_df["timestamp"].max() + pd.Timedelta(hours=.2)
        metrics_before = len(metrics)
        metrics = metrics[
            (metrics["timestamp"] >= window_start) & (metrics["timestamp"] <= window_end)
        ]
        events_df = events_df[
            (events_df["timestamp"] >= window_start) & (events_df["timestamp"] <= window_end)
        ]
        print(
            f"Restricting analysis to [{window_start}, {window_end}] -> "
            f"kept {len(metrics)}/{metrics_before} metric rows"
        )
    else:
        print("No events found; skipping time-window restriction.")

    print("Running change-point detection for each metric ...")
    cp_results = []
    for m in METRIC_NAMES:
        series = metrics.set_index("timestamp")[m]
        series_no_na = series.dropna()

        cp_idx = ruptures_change_point_detection(series_no_na, model="rbf", penalty=3.0)
        method_used = "ruptures_pelt"
        if cp_idx is None:
            cp_idx = simple_change_point_detection(series_no_na, window=20, threshold=2, min_distance=20)
            method_used = "simple"

        cp_times = series_no_na.index[cp_idx].tolist()
        nearest = nearest_past_event_info(cp_times, events_df)

        cp_results.append(
            {
                "metric": m,
                "method": method_used,
                "change_point_indices": cp_idx,
                "change_point_times": cp_times,
                "nearest_events": nearest,
            }
        )

        print(f"Metric: {m}")
        print(f"  Method: {method_used}")
        print(f"  Detected {len(cp_idx)} change point(s)")
        if cp_times:
            print(f"  First few change point times: {cp_times[:5]}")

    cp_file = OUTPUT_DIR / "change_points_with_events.json"
    with open(cp_file, "w") as f:
        json.dump(cp_results, f, default=str, indent=2)
    print(f"Change-point results saved to {cp_file}")

    # Write a CSV with one row per change point, including nearest past events.
    rows = []
    for result in cp_results:
        metric = result["metric"]
        method = result["method"]
        cp_indices = result["change_point_indices"]
        cp_times = result["change_point_times"]
        nearest_list = result["nearest_events"]

        for idx, cp_time in enumerate(cp_times):
            cp_idx = cp_indices[idx] if idx < len(cp_indices) else None
            nearest_info = nearest_list[idx] if idx < len(nearest_list) else {"events": []}
            events = nearest_info.get("events", [])

            if not events:
                rows.append(
                    {
                        "metric": metric,
                        "method": method,
                        "change_point_index": cp_idx,
                        "change_point_time": cp_time,
                        "nearest_event_time": "",
                        "nearest_event_name": "",
                        "delta_seconds": "",
                        "near_event": "",
                    }
                )
            else:
                for ev in events:
                    rows.append(
                        {
                            "metric": metric,
                            "method": method,
                            "change_point_index": cp_idx,
                            "change_point_time": cp_time,
                            "nearest_event_time": ev["nearest_event_time"],
                            "nearest_event_name": ev["nearest_event_name"],
                            "delta_seconds": ev["delta_seconds"],
                            "near_event": ev["near_event"],
                        }
                    )

    metric_cp_csv = OUTPUT_DIR / "metric_changepoints.csv"
    pd.DataFrame(rows).to_csv(metric_cp_csv, index=False)
    print(f"Per-change-point summary saved to {metric_cp_csv}")

    # High-level summary (executive-style) -----------------------------------
    summary = summarize_change_points(cp_results)
    summary_file = OUTPUT_DIR / "change_point_event_summary.json"
    with open(summary_file, "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== High-level Summary (Change Points vs Events) ===")
    total = summary["total_change_points"]
    linked = summary["linked_change_points"]
    rate = summary["correlation_rate_pct"]
    print(f"Correlation rate: {rate:.2f}% ({linked} of {total} change points linked to an event)")
    print("Top correlated event categories (by linked change points):")
    for row in summary["category_breakdown"]:
        cat = row["category"]
        example = row["primary_example"]
        count = row["count"]
        pct = row["percentage"]
        print(f"  - {cat}: {pct:.2f}% ({count} instances), primary example: {example}")

    plot_combined_change_points(
        metrics,
        cp_results,
        events_df,
        plot_dir / "change_points",
        start_time=PLOT_START_TIME,
    )


if __name__ == "__main__":
    DEFAULT_METRICS_CSV = (
        BASE_DIR
        / "inputs"
        / "2025_11_12_pond_snapshots"
        / "EGM-00012994EDB2_9182.csv"
    )

    DEFAULT_METRICS_CSV = input(
        f"Enter METRICS_CSV path [default: {DEFAULT_METRICS_CSV}]: "
    ).strip()

    DEFAULT_EVENTS_PATH = (
        BASE_DIR
        / "00_tsdb_data_and_event_logs"
        / "2025_11_12_pond_snapshots"
        / "AutoplayDoorInterjections2"
        / "recorded-1762095723925_8_hoursPST.replayevents"
    )
    main(metrics_csv=str(DEFAULT_METRICS_CSV), events_path=str(DEFAULT_EVENTS_PATH))
