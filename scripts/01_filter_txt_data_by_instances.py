from pathlib import Path
import argparse
import sys

# -------------------------
# Argument parsing
# -------------------------
parser = argparse.ArgumentParser(description="Filter Prometheus dump by instance label")
parser.add_argument(
    "--instance",
    nargs="+",
    required=True,
    help='Instance name(s), e.g. EGMEGM-01:8080'
)
args = parser.parse_args()

allowed_instances = args.instance

# -------------------------
# Paths (relative to script)
# -------------------------
BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "01_full_txt_data" / "2025_04_04_prometheus_data" / "full_txt_data.txt"
output_path = BASE_DIR / "02_filtered_txt_data_by_instances" / "2025_04_04_prometheus_data" / "filtered_txt_data_by_instances.txt"

output_path.parent.mkdir(parents=True, exist_ok=True)

# -------------------------
# Do NOT overwrite if file exists
# -------------------------
if output_path.exists():
    print(f"⚠️ Output file already exists, skipping (no overwrite): {output_path}")
    sys.exit(0)

last_written_line = None

with input_path.open('r', encoding='utf-8') as infile, \
     output_path.open('x', encoding='utf-8', newline='\n') as outfile:  # 'x' = fail if exists

    for line in infile:
        clean_line = line.rstrip('\r\n')
        if not clean_line:
            continue

        for instance in allowed_instances:
            if f'instance="{instance}"' in clean_line:
                outfile.write(clean_line + '\n')
                last_written_line = clean_line
                break

    if last_written_line != "# EOF":
        outfile.write("# EOF")
