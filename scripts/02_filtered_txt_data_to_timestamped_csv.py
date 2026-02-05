import re
import pandas as pd
from datetime import datetime
import os
import csv
from pathlib import Path

# INPUT_FILE = r"E:\EGM Health\sakib\02_filtered_txt_data_by_instances\2025_04_04_prometheus_data\filtered_txt_data_by_instances.txt"
# # INPUT_FILE = "G:\EGM\OneDrive_1_5-20-2025\IGT_prometheus_data\Filtered Data\\timestamped_db\\firstFiveLines.txt"
# OUTPUT_DIR = r"E:\EGM Health\sakib\03_filtered_txt_data_to_timestamped_CSVs\2025_04_04_prometheus_data"
# TEMP_DIR = r"E:\tmp"

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "02_filtered_txt_data_by_instances/2025_04_04_prometheus_data/filtered_txt_data_by_instances.txt"
OUTPUT_DIR = BASE_DIR / "03_filtered_txt_data_to_timestamped_CSVs/2025_04_04_prometheus_data"
TEMP_DIR = BASE_DIR / "tmp"


def process_prometheus_data_to_csv_streaming(input_filepath, output_dir, temp_dir):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)

    temp_files = {}
    temp_writers = {}

    try:
        with open(input_filepath, 'r', encoding='utf-8') as f:
            for line_num, raw_line in enumerate(f):
                line = raw_line.strip()

                if not line or line.startswith('#'):
                    continue

                try:
                    metric_match = re.match(r'([a-zA-Z_:][a-zA-Z0-9_:]*)', line)
                    if not metric_match:
                        raise ValueError("Could not extract metric name")
                    base_metric = metric_match.group(1)

                    labels_start = line.find('{')
                    labels_end = line.find('}')
                    if labels_start == -1 or labels_end == -1 or labels_start > labels_end:
                        labels_str = ""
                        full_metric_name = base_metric
                    else:
                        labels_str = line[labels_start + 1 : labels_end]

                        instance_match = re.search(r'instance="([^"]+)"', labels_str)
                        if not instance_match:
                            raise ValueError("Could not extract instance label")
                        instance = instance_match.group(1)

                        all_labels = re.findall(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"', labels_str)
                        filtered_labels = [(k, v) for k, v in all_labels if k != 'instance']

                        if filtered_labels:
                            label_suffix_parts = []
                            for k, v in filtered_labels:
                                cleaned_v = re.sub(r'[^a-zA-Z0-9_]', '', v)
                                label_suffix_parts.append(f"{k}_{cleaned_v}")
                            full_metric_name = f"{base_metric}__{'__'.join(label_suffix_parts)}"
                        else:
                            full_metric_name = base_metric

                    value_timestamp_str = line[labels_end + 1:].strip()
                    parts = value_timestamp_str.split()
                    if len(parts) < 2:
                        raise ValueError("Could not extract value and timestamp")

                    value = float(parts[0])
                    timestamp_sec = int(float(parts[1]))
                    timestamp = datetime.fromtimestamp(timestamp_sec).strftime('%Y-%m-%dT%H:%M:%S.%f')

                    if instance not in temp_files:
                        filename_instance = instance.replace(':', '_').replace('/', '_')
                        temp_filepath = os.path.join(temp_dir, f"{filename_instance}.tmp")
                        temp_files[instance] = open(temp_filepath, 'w', newline='', encoding='utf-8')
                        temp_writers[instance] = csv.writer(temp_files[instance])
                        temp_writers[instance].writerow(['timestamp', 'metric', 'value'])

                    temp_writers[instance].writerow([timestamp, full_metric_name, value])

                except Exception as e:
                    print(f"Skipped line {line_num + 1} due to error: {e}. Line: {line}")

    finally:
        for f_obj in temp_files.values():
            f_obj.close()

    # Now process each temporary file to create the final CSVs
    for instance in temp_files.keys():
        filename_instance = instance.replace(':', '_').replace('/', '_')
        temp_filepath = os.path.join(temp_dir, f"{filename_instance}.tmp")
        output_filepath = os.path.join(output_dir, f"{filename_instance}.csv")

        if os.path.exists(output_filepath):
            print(f"Output CSV already exists, skipping (no overwrite): {output_filepath}")
            continue

        if os.path.exists(temp_filepath) and os.path.getsize(temp_filepath) > 0:
            df = pd.read_csv(temp_filepath)

            df['timestamp'] = pd.to_datetime(df['timestamp'])
            df = df.sort_values(by='timestamp')

            df_pivot = df.pivot_table(
                index='timestamp',
                columns='metric',
                values='value',
                aggfunc='first'
            )
            df_pivot = df_pivot.reset_index()
            df_pivot.columns.name = None

            df_pivot['status'] = 1
            df_pivot['timestamp'] = df_pivot['timestamp'].dt.strftime('%Y-%m-%dT%H:%M:%S.%f')

            df_pivot.to_csv(output_filepath, index=False)
            print(f"Saved final data for instance {instance} to {output_filepath}")
        else:
            print(f"No data in temporary file for instance {instance}, skipping final CSV creation.")

    # Clean up temporary directory (UNCHANGED)
    for f_name in os.listdir(temp_dir):
        os.remove(os.path.join(temp_dir, f_name))
    os.rmdir(temp_dir)
    print(f"Cleaned up temporary directory: {temp_dir}")


if __name__ == "__main__":
    process_prometheus_data_to_csv_streaming(INPUT_FILE, OUTPUT_DIR, TEMP_DIR)
