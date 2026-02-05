import requests
from pathlib import Path

# -------------------------
# CONFIG
# -------------------------
BASE_URL = "http://localhost:9090"  #  API endpoint (Prometheus/Thanos)
TIMEOUT = 60

BASE_DIR = Path(__file__).resolve().parent.parent

# Same output directory used in phase 1
OUT_DIR = BASE_DIR / "results" / "2025_11_12_pond_snapshots" / "00_preliminary_analysis"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# One instance per line
SELECTED_INSTANCES_FILE = BASE_DIR / "results" / "2025_11_12_pond_snapshots" / "00_preliminary_analysis" / "selected_instances.txt"

# Output file for phase 2 (DO NOT overwrite)
PHASE2_OUT = OUT_DIR / "phase2_selected_instances_metrics.txt"


# -------------------------
# Helpers
# -------------------------
def api_get(path: str, params=None):
    r = requests.get(f"{BASE_URL}{path}", params=params, timeout=TIMEOUT)
    r.raise_for_status()
    payload = r.json()
    if payload.get("status") != "success":
        raise RuntimeError(payload)
    return payload["data"]


def write_if_not_exists(path: Path, content: str):
    if path.exists():
        print(f"⚠️ File already exists, skipping (no overwrite): {path}")
        return
    path.write_text(content, encoding="utf-8")
    print(f"✅ Written: {path}")


def read_selected_instances(path: Path) -> list[str]:
    if not path.exists():
        raise FileNotFoundError(
            f"selected_instances.txt not found at:\n{path}\n"
            "Create it with one instance per line, then rerun."
        )

    instances = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        instances.append(line)

    if not instances:
        raise ValueError(f"{path} is empty. Add at least one instance.")
    return instances


def get_series_for_instance(instance: str) -> list[dict]:
    # WARNING: /series can be large, but instance filter keeps it manageable
    return api_get("/api/v1/series", params={"match[]": f'{{instance="{instance}"}}'})


def unique_metric_names_from_series(series_list: list[dict]) -> set[str]:
    return {s.get("__name__") for s in series_list if s.get("__name__")}


# -------------------------
# Main
# -------------------------
def main():
    selected_instances = read_selected_instances(SELECTED_INSTANCES_FILE)

    # Per-instance metric sets
    per_instance_metrics: dict[str, set[str]] = {}

    for inst in selected_instances:
        series = get_series_for_instance(inst)
        per_instance_metrics[inst] = unique_metric_names_from_series(series)

    sets = [per_instance_metrics[i] for i in selected_instances]
    union_metrics = set().union(*sets) if sets else set()
    common_metrics = set.intersection(*sets) if sets else set()

    # Build report
    lines = []
    lines.append(f"BASE_URL: {BASE_URL}")
    lines.append("")
    lines.append("PHASE 2: Selected instances metric analysis")
    lines.append("")
    lines.append(f"Selected instances count: {len(selected_instances)}")
    lines.append("Selected instances:")
    for inst in selected_instances:
        lines.append(f"{inst}")

    lines.append("")
    lines.append("Per-instance unique metrics:")
    for inst in selected_instances:
        mset = per_instance_metrics[inst]
        lines.append(f"Instance: {inst}")
        lines.append(f"Unique metrics (__name__): {len(mset)}")
        lines.append("Metric names:")
        for m in sorted(mset):
            lines.append(f"{m}")
        lines.append("")

    lines.append("Combined (union across selected instances):")
    lines.append(f"Unique metrics union: {len(union_metrics)}")
    lines.append("Union metric names:")
    for m in sorted(union_metrics):
        lines.append(f"{m}")

    lines.append("")
    lines.append("Common (intersection across selected instances):")
    lines.append(f"Metrics common to ALL selected instances: {len(common_metrics)}")
    lines.append("Common metric names:")
    for m in sorted(common_metrics):
        lines.append(f"{m}")

    write_if_not_exists(PHASE2_OUT, "\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
