import requests
from datetime import datetime, timezone
from pathlib import Path

# -------------------------
# CONFIG
# -------------------------
BASE_URL = "http://localhost:9090"  # Thanos Querier
TIMEOUT = 30

# Script is in: E:\EGM Health\sakib\scripts
# So BASE_DIR becomes: E:\EGM Health\sakib
BASE_DIR = Path(__file__).resolve().parent.parent

# Output directory (relative to BASE_DIR)
OUT_DIR = BASE_DIR / "results" / "2025_11_12_pond_snapshots" / "00_preliminary_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

INSTANCES_TXT = OUT_DIR / "instances_and_timespan.txt"
METRICS_TXT = OUT_DIR / "metrics.txt"


# -------------------------
# Helpers
# -------------------------
def api_get(path: str):
    r = requests.get(f"{BASE_URL}{path}", timeout=TIMEOUT)
    r.raise_for_status()
    payload = r.json()
    if payload.get("status") != "success":
        raise RuntimeError(payload)
    return payload["data"]


def ms_to_iso(ms: int) -> str:
    return datetime.fromtimestamp(ms / 1000, tz=timezone.utc).isoformat(timespec="seconds")


def write_if_not_exists(path: Path, content: str):
    if path.exists():
        print(f"⚠️ File already exists, skipping (no overwrite): {path}")
        return
    path.write_text(content, encoding="utf-8")
    print(f"✅ Written: {path}")


# -------------------------
# Main
# -------------------------
def main():
    # 1) Instances
    instances = api_get("/api/v1/label/instance/values")

    # 2) Metrics
    metrics = api_get("/api/v1/label/__name__/values")

    # 3) Overall dataset timespan (from Thanos stores metadata)
    stores = api_get("/api/v1/stores").get("store", [])
    if not stores:
        raise RuntimeError("No stores found in Thanos Querier (/api/v1/stores returned empty).")

    min_time_ms = min(s["minTime"] for s in stores)
    max_time_ms = max(s["maxTime"] for s in stores)

    # Write metrics list (DO NOT overwrite)
    metrics_content = "\n".join(sorted(metrics)) + ("\n" if metrics else "")
    write_if_not_exists(METRICS_TXT, metrics_content)

    # Write instances + timespan (DO NOT overwrite)
    lines = []
    lines.append(f"Thanos Querier: {BASE_URL}")
    lines.append("")
    lines.append(f"Number of instances: {len(instances)}")
    lines.append("Instances:")
    for inst in sorted(instances):
        lines.append(f"  - {inst}")

    lines.append("")
    lines.append("Overall dataset timespan (from Thanos stores):")
    lines.append(f"  First timestamp (ms):  {min_time_ms}")
    lines.append(f"  First timestamp (UTC): {ms_to_iso(min_time_ms)}")
    lines.append(f"  Last timestamp  (ms):  {max_time_ms}")
    lines.append(f"  Last timestamp  (UTC): {ms_to_iso(max_time_ms)}")

    instances_content = "\n".join(lines) + "\n"
    write_if_not_exists(INSTANCES_TXT, instances_content)


if __name__ == "__main__":
    main()
