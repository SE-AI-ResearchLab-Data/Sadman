import json
from datetime import datetime, timedelta
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[2]

input_file = (
    BASE_DIR
    / "00_tsdb_data_and_event_logs"
    / "2025_11_12_pond_snapshots"
    / "AutoplayDoorInterjections2"
    / "recorded-1762095723925.replayevents"
)

output_file = (
    BASE_DIR
    / "00_tsdb_data_and_event_logs"
    / "2025_11_12_pond_snapshots"
    / "AutoplayDoorInterjections2"
    / "recorded-1762095723925_8_hoursPST.replayevents"
)

# Time difference (PST = UTC - 8 hours)
time_offset = timedelta(hours=8)

with open(input_file, "r", encoding="utf-8") as f:
    data = json.load(f)

for event in data.get("Events", []):
    ts = event.get("Timestamp")
    if ts:
        try:
            dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))  # parse ISO
            pst_time = dt - time_offset
            event["Timestamp_Updated"] = pst_time.isoformat()
        except Exception:
            pass  # skip invalid timestamps

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=4)

print("Conversion completed. New file saved at:")
print(output_file)
