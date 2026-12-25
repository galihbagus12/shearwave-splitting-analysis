#!/usr/bin/env python3
# ============================================================
# FINAL PICKING.PY (ADOPSI SCRIPT BERHASIL)
# ============================================================
# FIX:
# - Menggunakan workflow predictor yang sudah terbukti berhasil
# - CSV pick tidak kosong
# - Figure output aktif
# - probabilities.hdf5 dihapus
# - Output flatten otomatis
# - Rename hasil sesuai nama stasiun
# - Threshold kembali ke config stabil
# ============================================================

import os
import json
import time
import shutil
from tqdm import tqdm
from EQTransformer.core.predictor import predictor

# ============================================================
# CONFIG
# ============================================================
INPUT_DIR = os.environ.get("HDF5_INPUT_DIR", "hdf5")
OUTPUT_ROOT = os.environ.get("PICKS_OUTPUT_ROOT", os.path.join("output", "picks", "2016-03-21"))
MODEL_PATH = os.environ.get("EQT_MODEL_PATH", os.path.join("models", "EqT_original_model.h5"))

CHECKPOINT_FILE = os.path.join(
    OUTPUT_ROOT,
    "picking_checkpoint.json"
)

# ============================================================
# EQT CONFIG
# ============================================================
LOSS_WEIGHTS = [0.02, 0.40, 0.58]

DETECTION_THRESHOLD = 0.1
P_THRESHOLD = 0.1
S_THRESHOLD = 0.1

NUMBER_OF_PLOTS = 10
BATCH_SIZE = 64
NUMBER_OF_CPUS = 8

PLOT_MODE = "time"

# ============================================================
# PREPARE
# ============================================================
os.makedirs(OUTPUT_ROOT, exist_ok=True)

TEMP_INPUT = os.path.join(
    OUTPUT_ROOT,
    "_temp_eqt"
)

# ============================================================
# CHECKPOINT
# ============================================================
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r") as f:
                return json.load(f)
        except:
            return {}
    return {}


def save_checkpoint(data):
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(data, f, indent=2)


checkpoint = load_checkpoint()

# ============================================================
# FILE LIST
# ============================================================
hdf5_files = sorted([
    f for f in os.listdir(INPUT_DIR)
    if f.endswith(".hdf5")
])

print("============================================================")
print("EQTRANSFORMER PICKING")
print("============================================================")
print(f"Input folder : {INPUT_DIR}")
print(f"Output folder: {OUTPUT_ROOT}")
print(f"Total files  : {len(hdf5_files)}")
print("============================================================")

# ============================================================
# TEMP INIT
# ============================================================
if os.path.exists(TEMP_INPUT):
    shutil.rmtree(TEMP_INPUT)

os.makedirs(TEMP_INPUT)

success_count = 0
failed_count = 0

# ============================================================
# MAIN LOOP
# ============================================================
for hdf5_file in tqdm(
    hdf5_files,
    desc="Picking stations",
    unit="station"
):

    station = os.path.splitext(hdf5_file)[0]

    date = "2016-03-21"

    # Skip checkpoint
    if date in checkpoint and station in checkpoint.get(date, []):
        continue

    print(f"\n>>> Processing {station}")

    # ========================================================
    # CLEAR TEMP
    # ========================================================
    for tmp in os.listdir(TEMP_INPUT):
        tmp_path = os.path.join(TEMP_INPUT, tmp)

        try:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
            elif os.path.isdir(tmp_path):
                shutil.rmtree(tmp_path)
        except:
            pass

    # ========================================================
    # COPY SINGLE FILE
    # ========================================================
    base = station

    src_hdf5 = os.path.join(
        INPUT_DIR,
        f"{base}.hdf5"
    )

    src_csv = os.path.join(
        INPUT_DIR,
        f"{base}.csv"
    )

    shutil.copy(src_hdf5, TEMP_INPUT)

    if os.path.exists(src_csv):
        shutil.copy(src_csv, TEMP_INPUT)

    # ========================================================
    # OUTPUT
    # ========================================================
    station_out = os.path.join(
        OUTPUT_ROOT,
        f"{station}_outputs"
    )

    os.makedirs(station_out, exist_ok=True)

    # ========================================================
    # RUN PREDICTOR
    # ========================================================
    success = False

    for attempt in range(3):

        try:
            print(f"   Attempt {attempt+1}/3")

            predictor(
                input_dir=TEMP_INPUT,
                input_model=MODEL_PATH,
                output_dir=station_out,

                detection_threshold=DETECTION_THRESHOLD,
                P_threshold=P_THRESHOLD,
                S_threshold=S_THRESHOLD,

                loss_weights=LOSS_WEIGHTS,

                batch_size=BATCH_SIZE,
                number_of_cpus=NUMBER_OF_CPUS,

                number_of_plots=NUMBER_OF_PLOTS,
                plot_mode=PLOT_MODE
            )

            success = True
            print("   SUCCESS")
            break

        except Exception as e:
            print(f"   ERROR: {e}")

            if attempt < 2:
                print("   Retry 3 detik...")
                time.sleep(3)
            else:
                print("   FAILED TOTAL")

    # ========================================================
    # HANDLE OUTPUT
    # ========================================================
    if success:

        # ----------------------------------------------------
        # FLATTEN SUBDIR
        # ----------------------------------------------------
        for sub in os.listdir(station_out):

            sub_path = os.path.join(
                station_out,
                sub
            )

            if os.path.isdir(sub_path):

                for item in os.listdir(sub_path):

                    shutil.move(
                        os.path.join(sub_path, item),
                        station_out
                    )

                shutil.rmtree(sub_path)

        # ----------------------------------------------------
        # REMOVE probability hdf5
        # ----------------------------------------------------
        for file in os.listdir(station_out):

            if "probabilities" in file.lower():
                try:
                    os.remove(
                        os.path.join(
                            station_out,
                            file
                        )
                    )
                except:
                    pass

        # ----------------------------------------------------
        # RENAME FILES
        # ----------------------------------------------------
        for file in os.listdir(station_out):

            old_path = os.path.join(
                station_out,
                file
            )

            if file.endswith(".csv"):

                new_path = os.path.join(
                    station_out,
                    f"{station}.csv"
                )

                try:
                    if os.path.exists(new_path):
                        os.remove(new_path)

                    os.rename(
                        old_path,
                        new_path
                    )
                except:
                    pass

            elif file.endswith(".txt"):

                new_path = os.path.join(
                    station_out,
                    f"{station}.txt"
                )

                try:
                    if os.path.exists(new_path):
                        os.remove(new_path)

                    os.rename(
                        old_path,
                        new_path
                    )
                except:
                    pass

        # ----------------------------------------------------
        # CHECKPOINT
        # ----------------------------------------------------
        checkpoint.setdefault(date, [])

        if station not in checkpoint[date]:
            checkpoint[date].append(station)

        save_checkpoint(checkpoint)

        success_count += 1

    else:
        failed_count += 1

# ============================================================
# CLEAN TEMP
# ============================================================
if os.path.exists(TEMP_INPUT):
    shutil.rmtree(TEMP_INPUT)

# ============================================================
# SUMMARY
# ============================================================
print("\n============================================================")
print("SELESAI PICKING")
print("============================================================")
print(f"Berhasil : {success_count}")
print(f"Gagal    : {failed_count}")
print(f"Output   : {OUTPUT_ROOT}")
print("============================================================")