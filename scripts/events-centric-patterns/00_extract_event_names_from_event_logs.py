import json
import os

# Folder where this script lives
BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# ↑ jumps from scripts/events-centric-patterns → sakib

log_path = os.path.join(
    BASE_DIR,
    "00_tsdb_data_and_event_logs",
    "2025_11_12_pond_snapshots",
    "AutoplayDoorInterjections2",
    "recorded-1762095723925.replayevents"
)

output_dir = os.path.join(
    BASE_DIR,
    "results",
    "2025_11_12_pond_snapshots",
    "events"
)

os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(output_dir, "unique_event_names.txt")

unique_names = set()

with open(log_path, "r", encoding="utf-8") as f:
    data = json.load(f)

for event in data.get("Events", []):
    name = event.get("Name", "")
    if name:
        unique_names.add(name)

with open(output_file, "w", encoding="utf-8") as f:
    f.write(f"Total Unique Names: {len(unique_names)}\n\n")
    for name in sorted(unique_names):
        f.write(name + "\n")

print("Done.")
