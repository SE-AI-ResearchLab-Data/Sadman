"""
Per-event metric visualization and extraction.
analyze_metrics_per_event.py
"""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


# =========================
# Helpers for relative paths
# =========================
BASE_DIR = Path(__file__).resolve().parents[2]


# =========================
# Read metric names from TXT
# =========================
def read_metric_names_txt(txt_path: Path) -> list[str]:
    """
    Reads metric names from a txt file.
    - ignores blank lines
    - ignores lines starting with '#'
    """
    if not txt_path.exists():
        raise FileNotFoundError(f"Metric names file not found: {txt_path}")

    metrics: list[str] = []
    for line in txt_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        metrics.append(line)
    return metrics


# =========================
# Load metrics + compute rates
# =========================
def load_metrics(csv_path: str, rate_bases: Iterable[str]) -> pd.DataFrame:
    """Read the metrics CSV and parse the ``timestamp`` column. Adds __rate columns for rate_bases."""
    metrics = pd.read_csv(csv_path, parse_dates=["timestamp"]).sort_values("timestamp")

    time_delta = metrics["timestamp"].diff().dt.total_seconds()

    def _add_rate_column(base_col: str, rate_col: str) -> None:
        if base_col not in metrics.columns:
            raise ValueError(f"Metric column '{base_col}' not found in {csv_path}")
        value_delta = metrics[base_col].diff()
        rate = value_delta / time_delta
        rate = rate.replace([np.inf, -np.inf], np.nan)
        rate[time_delta <= 0] = np.nan
        metrics[rate_col] = rate

    for base_col in rate_bases:
        _add_rate_column(base_col, f"{base_col}__rate")

    return metrics


def parse_events(event_json: dict) -> pd.DataFrame:
    """Flatten the event log JSON into a tidy dataframe."""
    rows = []
    for event in event_json.get("Events", []):
        if not event:
            continue
        ts_str = event.get("Timestamp_Updated")
        if not ts_str:
            continue
        ts = pd.to_datetime(ts_str)
        if ts.tzinfo is not None:
            ts = ts.tz_convert(None)
        data_dict = {}
        for item in event.get("Data", []):
            for k, v in item.items():
                data_dict[k] = v
        rows.append({"event_name": event.get("Name"), "time": ts, **data_dict})

    if not rows:
        return pd.DataFrame(columns=["event_name", "time"])

    df = pd.DataFrame(rows)
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce").dt.tz_convert(None)
    return df


def _slugify(text: str) -> str:
    keep = []
    for ch in text:
        if ch.isalnum() or ch in "-_":
            keep.append(ch)
        else:
            keep.append("_")
    return "".join(keep)


def _filter_events_within(metrics_df: pd.DataFrame, events_df: pd.DataFrame) -> pd.DataFrame:
    """Keep only events that occur within the metrics timeframe."""
    start_time = metrics_df["timestamp"].min()
    end_time = metrics_df["timestamp"].max()
    events_df = events_df.copy()
    events_df = events_df.dropna(subset=["time"])
    return events_df[(events_df["time"] >= start_time) & (events_df["time"] <= end_time)]


def collect_event_windows(
    metrics_df: pd.DataFrame,
    events_df: pd.DataFrame,
    metric_columns: Iterable[str],
    window: timedelta = timedelta(minutes=5),
    resample_freq: pd.Timedelta | None = None,
    normalize: bool = False,
) -> pd.DataFrame:
    """
    Extract metric values around each event.

    Returns a tidy dataframe with columns:
    event_id, event_name, event_time, relative_time, metric, value.
    """
    if "timestamp" not in metrics_df.columns:
        raise ValueError("metrics_df must contain a 'timestamp' column")

    extra_event_cols = [col for col in ["door", "action", "name"] if col in events_df.columns]
    metrics = metrics_df[["timestamp"] + list(metric_columns)].copy().sort_values("timestamp")
    valid_events = _filter_events_within(metrics, events_df)
    if valid_events.empty:
        return pd.DataFrame(columns=["event_id", "event_name", "event_time", "relative_time", "metric", "value"])

    if resample_freq is None:
        diffs = metrics["timestamp"].diff().dropna().dt.total_seconds()
        median_sec = diffs.median()
        if pd.isna(median_sec) or median_sec <= 0:
            raise ValueError("Unable to infer sampling frequency from timestamps")
        resample_freq = pd.Timedelta(seconds=float(median_sec))

    frames = []
    for idx, ev in valid_events.reset_index(drop=True).iterrows():
        ev_time = ev["time"]
        ev_name = ev.get("event_name") or ev.get("name") or "event"
        event_id = f"{idx:03d}_{_slugify(str(ev_name))}"

        mask = (metrics["timestamp"] >= ev_time - window) & (metrics["timestamp"] <= ev_time + window)
        seg = metrics.loc[mask, ["timestamp"] + list(metric_columns)].copy()
        if seg.empty:
            continue

        seg["relative_time"] = (seg["timestamp"] - ev_time).dt.total_seconds()
        seg = seg.drop(columns=["timestamp"]).set_index("relative_time")

        grid = np.arange(
            -window.total_seconds(),
            window.total_seconds() + resample_freq.total_seconds(),
            resample_freq.total_seconds(),
        )

        seg = seg.reindex(seg.index.union(grid)).interpolate(method="linear").reindex(grid)
        seg.index.name = "relative_time"

        if normalize:
            baseline = seg.loc[0, list(metric_columns)] if 0 in seg.index else seg.iloc[0][list(metric_columns)]
            seg[list(metric_columns)] = seg[list(metric_columns)] - baseline

        seg = seg.reset_index()
        seg["event_id"] = event_id
        seg["event_name"] = ev_name
        seg["event_time"] = ev_time
        for col in extra_event_cols:
            seg[col] = ev.get(col)

        long_seg = seg.melt(
            id_vars=["event_id", "event_name", "event_time", "relative_time"] + extra_event_cols,
            value_vars=list(metric_columns),
            var_name="metric",
            value_name="value",
        )
        frames.append(long_seg)

    if not frames:
        return pd.DataFrame(columns=["event_id", "event_name", "event_time", "relative_time", "metric", "value"])

    result = pd.concat(frames, ignore_index=True)
    return result.sort_values(["event_id", "metric", "relative_time"])


def summarize_per_event(long_df: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "event_id", "event_name", "event_time", "metric",
        "mean_before", "median_before", "q25_before", "q75_before", "min_before", "max_before",
        "ci95_low_before", "ci95_high_before",
        "mean_after", "median_after", "q25_after", "q75_after", "min_after", "max_after",
        "ci95_low_after", "ci95_high_after",
    ]
    if long_df.empty:
        return pd.DataFrame(columns=columns)

    def _stats(series: pd.Series) -> dict:
        n = series.count()
        mean = series.mean()
        std = series.std()
        sem = std / np.sqrt(n) if n > 0 else np.nan
        ci_low = mean - 1.96 * sem if n > 1 else np.nan
        ci_high = mean + 1.96 * sem if n > 1 else np.nan
        return {
            "mean": mean,
            "median": series.median(),
            "q25": series.quantile(0.25),
            "q75": series.quantile(0.75),
            "min": series.min(),
            "max": series.max(),
            "ci_low": ci_low,
            "ci_high": ci_high,
        }

    summaries = []
    grouped = long_df.groupby(["event_id", "event_name", "event_time", "metric"])
    for (event_id, event_name, event_time, metric), sub in grouped:
        before = sub[sub["relative_time"] <= 0]["value"]
        after = sub[sub["relative_time"] > 0]["value"]
        bstats = _stats(before)
        astats = _stats(after)
        summaries.append(
            {
                "event_id": event_id,
                "event_name": event_name,
                "event_time": event_time,
                "metric": metric,
                "mean_before": bstats["mean"],
                "median_before": bstats["median"],
                "q25_before": bstats["q25"],
                "q75_before": bstats["q75"],
                "min_before": bstats["min"],
                "max_before": bstats["max"],
                "ci95_low_before": bstats["ci_low"],
                "ci95_high_before": bstats["ci_high"],
                "mean_after": astats["mean"],
                "median_after": astats["median"],
                "q25_after": astats["q25"],
                "q75_after": astats["q75"],
                "min_after": astats["min"],
                "max_after": astats["max"],
                "ci95_low_after": astats["ci_low"],
                "ci95_high_after": astats["ci_high"],
            }
        )

    return pd.DataFrame(summaries, columns=columns)


def plot_per_event(long_df: pd.DataFrame, metrics: Iterable[str], output_dir: Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except Exception as exc:
        print(f"matplotlib unavailable; skipping per-event plots ({exc})")
        return

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = list(metrics)

    for event_id, ev_df in long_df.groupby("event_id"):
        ev_df = ev_df.copy()
        ev_df["relative_minutes"] = ev_df["relative_time"] / 60.0

        event_name = ev_df["event_name"].iloc[0]
        event_time = ev_df["event_time"].iloc[0]

        fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 2.5 * len(metrics)), sharex=True)
        if len(metrics) == 1:
            axes = [axes]

        for ax, metric in zip(axes, metrics):
            sub = ev_df[ev_df["metric"] == metric].sort_values("relative_minutes")
            ax.plot(sub["relative_minutes"], sub["value"], label=metric, linewidth=1.2)
            ax.axvline(0, color="k", linestyle=":", linewidth=1)

            pre = sub[sub["relative_time"] <= 0]["value"]
            post = sub[sub["relative_time"] > 0]["value"]

            if not pre.empty:
                pre_xmin = sub["relative_minutes"].min()
                pre_xmax = min(0, sub["relative_minutes"].max())
                ax.hlines(pre.mean(), pre_xmin, pre_xmax, color="C2", linestyle="-", linewidth=1, label="mean before")
                ax.hlines(pre.median(), pre_xmin, pre_xmax, color="C2", linestyle="--", linewidth=1, label="median before")
                ax.fill_between([pre_xmin, pre_xmax], pre.quantile(0.25), pre.quantile(0.75),
                                color="C2", alpha=0.15, label="IQR before")

            if not post.empty:
                post_xmin = max(0, sub["relative_minutes"].min())
                post_xmax = sub["relative_minutes"].max()
                ax.hlines(post.mean(), post_xmin, post_xmax, color="C3", linestyle="-", linewidth=1, label="mean after")
                ax.hlines(post.median(), post_xmin, post_xmax, color="C3", linestyle="--", linewidth=1, label="median after")
                ax.fill_between([post_xmin, post_xmax], post.quantile(0.25), post.quantile(0.75),
                                color="C3", alpha=0.15, label="IQR after")

            ax.set_ylabel(metric, fontsize=9)
            ax.legend(fontsize=7, loc="upper right")

        axes[-1].set_xlabel("Minutes relative to event")
        fig.suptitle(f"{event_id} @ {event_time} | {event_name}", fontsize=11)
        fig.tight_layout()
        fig.subplots_adjust(top=0.88)

        out_path = output_dir / f"{event_id}.png"
        plt.savefig(out_path, dpi=150)
        plt.close(fig)
        print(f"Saved per-event plot: {out_path}")


def main(
    metrics_csv: str,
    event_log_path: str,
    metric_names_txt: str,
    window_minutes: float,
    resample_seconds: float,
    normalize: bool,
    output_dir: Path,
) -> None:
    base_metrics = read_metric_names_txt(Path(metric_names_txt))

    rate_bases = [
        "windows_cpu_time_total__core_00__job_AscentMetrics__mode_interrupt",
        "windows_cpu_interrupts_total__core_00__job_AscentMetrics",
        "windows_gpu_engine_time_seconds__eng_0__engtype_3D__job_AscentMetrics__luid_0x00000000_0x0000EB2D__phys_0__process_id_3312",
    ]

    metric_columns: list[str] = []
    for m in base_metrics:
        if m in rate_bases:
            metric_columns.append(f"{m}__rate")
        else:
            metric_columns.append(m)

    print(f"Loading metrics from {metrics_csv} ...")
    metrics = load_metrics(metrics_csv, rate_bases=rate_bases)

    print(f"Loading events from {event_log_path} ...")
    with open(event_log_path, "r", encoding="utf-8") as f:
        events_json = json.load(f)
    events_df = parse_events(events_json)

    output_dir.mkdir(parents=True, exist_ok=True)

    long_df = collect_event_windows(
        metrics_df=metrics,
        events_df=events_df,
        metric_columns=metric_columns,
        window=timedelta(minutes=window_minutes),
        resample_freq=pd.Timedelta(seconds=resample_seconds),
        normalize=normalize,
    )

    windows_csv = output_dir / "nov_12_per_event_metric_windows.csv"
    long_df.to_csv(windows_csv, index=False)

    summary_df = summarize_per_event(long_df)
    summary_csv = output_dir / "nov_12_per_event_metric_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    plot_dir = output_dir / "plots" / "nov12_per_event"
    plot_per_event(long_df, metric_columns, plot_dir)


if __name__ == "__main__":
    INPUT_DIR = BASE_DIR / "inputs" / "2025_11_12_pond_snapshots"

    default_metrics_csv = INPUT_DIR / "EGM-00012994EDB2_9182.csv"
    user_metrics_csv = input(
        f"Enter METRICS_CSV path [default: {default_metrics_csv}]: "
    ).strip()

    METRICS_CSV = Path(user_metrics_csv) if user_metrics_csv else default_metrics_csv

    EVENT_LOG = INPUT_DIR / "sample_events_recorded-1762095723925_8_hoursPST.replayevents"
    METRIC_NAMES_TXT = INPUT_DIR / "metric_names_event_triggered_averaging.txt"

    OUTPUT_DIR = BASE_DIR / "results" / "2025_11_12_pond_snapshots" / "events" / "event-triggered-averaging"

    WINDOW_MINUTES = 0.5
    RESAMPLE_SECONDS = 1.0
    NORMALIZE = False

    main(
        metrics_csv=str(METRICS_CSV),
        event_log_path=str(EVENT_LOG),
        metric_names_txt=str(METRIC_NAMES_TXT),
        window_minutes=WINDOW_MINUTES,
        resample_seconds=RESAMPLE_SECONDS,
        normalize=NORMALIZE,
        output_dir=OUTPUT_DIR,
    )
