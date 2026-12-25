#!/usr/bin/env python3
# ============================================================
# MERGE SAC 3 CHANNEL -> MSEED + RENAME STATION
# Input  : folder berisi file .sac (default: sac_data/Eqk_sample, bisa dioverride lewat env SAC_INPUT_DIR)
# Output : folder mseed (default: ./mseed, bisa dioverride lewat env MSEED_OUTPUT_DIR)
#
# Format input:
# 1.EHE.PG.sac
# 1.EHN.PG.sac
# 1.EHZ.PG.sac
#
# Output:
# N001.mseed
# N002.mseed
# ...
# N240.mseed
#
# Requirements:
# pip install obspy tqdm
# ============================================================

import os
import re
from glob import glob
from obspy import read, Stream
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_DIR = os.environ.get("SAC_INPUT_DIR", os.path.join("sac_data", "Eqk_sample"))
OUTPUT_DIR = os.environ.get("MSEED_OUTPUT_DIR", "mseed")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# COLLECT ALL SAC FILES
# ============================================================
all_sac_files = glob(os.path.join(INPUT_DIR, "*.sac"))

# Dictionary:
# key   = station number (1,2,3...)
# value = list of 3 channel files
station_files = {}

pattern = re.compile(r"(\d+)\.(EH[ENZ])\.PG\.sac$", re.IGNORECASE)

for file_path in all_sac_files:
    filename = os.path.basename(file_path)
    match = pattern.match(filename)

    if match:
        station_num = int(match.group(1))
        channel = match.group(2)

        if station_num not in station_files:
            station_files[station_num] = {}

        station_files[station_num][channel] = file_path

# ============================================================
# PROCESS EACH STATION
# ============================================================
stations_sorted = sorted(station_files.keys())

print(f"Total station ditemukan: {len(stations_sorted)}")

success_count = 0
failed_count = 0

for station_num in tqdm(stations_sorted, desc="Processing stations", unit="station"):
    channels = station_files[station_num]

    # Pastikan 3 channel lengkap
    required_channels = ["EHE", "EHN", "EHZ"]

    if not all(ch in channels for ch in required_channels):
        print(f"[WARNING] Station {station_num} tidak lengkap, dilewati.")
        failed_count += 1
        continue

    try:
        st = Stream()

        # ====================================================
        # READ EACH CHANNEL
        # ====================================================
        for ch in required_channels:
            tr = read(channels[ch])[0]

            # Rename station menjadi N001, N002, dst
            tr.stats.station = f"N{station_num:03d}"

            st += tr

        # ====================================================
        # SORT CHANNEL
        # ====================================================
        st.sort(keys=["channel"])

        # ====================================================
        # OUTPUT FILE
        # ====================================================
        output_file = os.path.join(
            OUTPUT_DIR,
            f"N{station_num:03d}.mseed"
        )

        # Write merged MiniSEED
        st.write(output_file, format="MSEED")

        success_count += 1

    except Exception as e:
        print(f"[ERROR] Station {station_num}: {e}")
        failed_count += 1

# ============================================================
# SUMMARY
# ============================================================
print("\n============================================================")
print("SELESAI")
print("============================================================")
print(f"Berhasil diproses : {success_count}")
print(f"Gagal / incomplete: {failed_count}")
print(f"Output folder     : {OUTPUT_DIR}")
print("============================================================")