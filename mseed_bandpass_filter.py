#!/usr/bin/env python3
# ============================================================
# FILTER BANDPASS + RESAMPLE MSEED
# Input  : folder mseed (default: ./mseed, bisa dioverride lewat env MSEED_INPUT_DIR)
# Output : folder resampled (default: ./resampled, bisa dioverride lewat env RESAMPLED_OUTPUT_DIR)
#
# Process:
# - Detrend
# - Taper
# - Bandpass 0.1 - 10 Hz
# - Resample to 100 Hz
# - Save as MiniSEED
#
# Requirements:
# pip install obspy tqdm
# ============================================================

import os
import glob
from obspy import read
from tqdm import tqdm

# ============================================================
# CONFIGURATION
# ============================================================
INPUT_DIR = os.environ.get("MSEED_INPUT_DIR", "mseed")
OUTPUT_DIR = os.environ.get("RESAMPLED_OUTPUT_DIR", "resampled")

BANDPASS_FREQMIN = 0.1
BANDPASS_FREQMAX = 10.0
TARGET_SAMPLING_RATE = 100.0

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# GET ALL MSEED FILES
# ============================================================
mseed_files = sorted(glob.glob(os.path.join(INPUT_DIR, "*.mseed")))

print("============================================================")
print(f"Total file ditemukan : {len(mseed_files)}")
print("============================================================")

success_count = 0
failed_count = 0

# ============================================================
# PROCESS FILES
# ============================================================
for file_path in tqdm(mseed_files, desc="Filtering & Resampling", unit="file"):

    try:
        file_name = os.path.basename(file_path)
        output_path = os.path.join(OUTPUT_DIR, file_name)

        # ====================================================
        # READ
        # ====================================================
        st = read(file_path)

        # Merge jika ada fragment
        st.merge(method=1, fill_value="interpolate")

        # ====================================================
        # PREPROCESS
        # ====================================================
        st.detrend("demean")
        st.detrend("linear")
        st.taper(max_percentage=0.05, type="hann")

        # ====================================================
        # BANDPASS FILTER
        # ====================================================
        st.filter(
            "bandpass",
            freqmin=BANDPASS_FREQMIN,
            freqmax=BANDPASS_FREQMAX,
            corners=4,
            zerophase=True
        )

        # ====================================================
        # RESAMPLE
        # ====================================================
        for tr in st:
            if tr.stats.sampling_rate != TARGET_SAMPLING_RATE:
                tr.resample(TARGET_SAMPLING_RATE)

        # ====================================================
        # SAVE OUTPUT
        # ====================================================
        st.write(output_path, format="MSEED")

        success_count += 1

    except Exception as e:
        print(f"\n[ERROR] {file_name}: {e}")
        failed_count += 1

# ============================================================
# SUMMARY
# ============================================================
print("\n============================================================")
print("SELESAI")
print("============================================================")
print(f"Berhasil : {success_count}")
print(f"Gagal    : {failed_count}")
print(f"Output   : {OUTPUT_DIR}")
print("============================================================")