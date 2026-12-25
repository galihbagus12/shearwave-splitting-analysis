#!/usr/bin/env python3
# ============================================================
# FINAL BUILD_HDF5.PY (NODAL ARRAY VERSION)
# ============================================================
# REVISION:
# - Tambah metadata receiver_latitude
# - Tambah metadata receiver_longitude
# - Tambah metadata receiver_elevation_m
# - Format trace_name sesuai referensi:
#   N001_3M_HH_2016-03-21 07:37:29.000000
# - Tanpa normalisasi (sesuai referensi EqT)
# - Shape wajib (6000,3)
# - Window 60
# - Step 30
# - Menggunakan station_nodal.json
# ============================================================

import os
import json
import h5py
import numpy as np
import pandas as pd
from obspy import read
from tqdm import tqdm

# ============================================================
# CONFIG
# ============================================================
INPUT_DIR = os.environ.get("RESAMPLED_INPUT_DIR", "resampled")
OUTPUT_DIR = os.environ.get("HDF5_OUTPUT_DIR", "hdf5")
STATION_JSON = os.environ.get("STATION_JSON", "station_nodal.json")

WINDOW = 60
STEP = 30
TARGET_SR = 100
N_SAMPLES = WINDOW * TARGET_SR  # 6000

CHECKPOINT_FILE = os.path.join(
    OUTPUT_DIR,
    "checkpoint_hdf5.json"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# LOAD STATION METADATA
# ============================================================
with open(STATION_JSON, "r") as f:
    STATIONS = json.load(f)

# ============================================================
# CHECKPOINT
# ============================================================
def load_checkpoint():
    if os.path.exists(CHECKPOINT_FILE):
        try:
            with open(CHECKPOINT_FILE, "r") as f:
                return json.load(f)
        except:
            return {"completed": []}
    return {"completed": []}


def save_checkpoint(data):
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump(data, f, indent=2)


# ============================================================
# PREPROCESS
# ============================================================
def preprocess(tr):
    tr = tr.copy()
    tr.detrend("linear")
    tr.detrend("demean")
    return tr


# ============================================================
# PROCESS SINGLE FILE
# ============================================================
def process_file(mseed_path):

    st = read(mseed_path)
    st.merge(method=1, fill_value=0)
    st.sort()

    tr_z = preprocess(st.select(channel="*Z")[0])
    tr_n = preprocess(st.select(channel="*N")[0])
    tr_e = preprocess(st.select(channel="*E")[0])

    sr = tr_z.stats.sampling_rate

    if int(sr) != TARGET_SR:
        raise ValueError(
            f"{os.path.basename(mseed_path)} sampling rate {sr} != 100 Hz"
        )

    start = tr_z.stats.starttime
    end = tr_z.stats.endtime

    station = tr_z.stats.station

    # ========================================================
    # STATION METADATA
    # ========================================================
    if station not in STATIONS:
        raise KeyError(
            f"Station {station} tidak ditemukan di station_nodal.json"
        )

    station_meta = STATIONS[station]

    network = station_meta["network"]
    lat = station_meta["latitude"]
    lon = station_meta["longitude"]
    elev = station_meta["elevation_m"]

    base = os.path.splitext(
        os.path.basename(mseed_path)
    )[0]

    hdf5_file = os.path.join(
        OUTPUT_DIR,
        f"{base}.hdf5"
    )

    csv_file = os.path.join(
        OUTPUT_DIR,
        f"{base}.csv"
    )

    records = []

    # ========================================================
    # WRITE HDF5
    # ========================================================
    with h5py.File(hdf5_file, "w") as h5:

        data_group = h5.create_group("data")

        current = start

        while current + WINDOW <= end:

            win_start = current
            win_end = current + WINDOW

            z = tr_z.copy().trim(
                win_start,
                win_end,
                pad=True,
                fill_value=0
            )

            n = tr_n.copy().trim(
                win_start,
                win_end,
                pad=True,
                fill_value=0
            )

            e = tr_e.copy().trim(
                win_start,
                win_end,
                pad=True,
                fill_value=0
            )

            # ====================================================
            # EXACT LENGTH
            # ====================================================
            z_data = z.data[:N_SAMPLES]
            n_data = n.data[:N_SAMPLES]
            e_data = e.data[:N_SAMPLES]

            if len(z_data) < N_SAMPLES:
                z_data = np.pad(
                    z_data,
                    (0, N_SAMPLES - len(z_data))
                )

            if len(n_data) < N_SAMPLES:
                n_data = np.pad(
                    n_data,
                    (0, N_SAMPLES - len(n_data))
                )

            if len(e_data) < N_SAMPLES:
                e_data = np.pad(
                    e_data,
                    (0, N_SAMPLES - len(e_data))
                )

            segment = np.stack([
                z_data,
                n_data,
                e_data
            ], axis=-1).astype("float32")

            if segment.shape != (6000, 3):
                raise ValueError(
                    f"Invalid shape {segment.shape}"
                )

            # ====================================================
            # TRACE NAME FORMAT REFERENSI
            # ====================================================
            win_str = win_start.datetime.strftime(
                "%Y-%m-%d %H:%M:%S.%f"
            )

            trace_name = f"{station}_{network}_HH_{win_str}"

            dset = data_group.create_dataset(
                trace_name,
                data=segment,
                compression="gzip",
                compression_opts=7,
                shuffle=True
            )

            # ====================================================
            # REQUIRED ATTRIBUTES
            # ====================================================
            dset.attrs["trace_name"] = trace_name
            dset.attrs["trace_start_time"] = win_str
            dset.attrs["receiver_code"] = station
            dset.attrs["network_code"] = network
            dset.attrs["receiver_latitude"] = lat
            dset.attrs["receiver_longitude"] = lon
            dset.attrs["receiver_elevation_m"] = elev

            records.append({
                "trace_name": trace_name,
                "start_time": win_str,
                "station": station,
                "network": network
            })

            current += STEP

    # ========================================================
    # SAVE CSV
    # ========================================================
    pd.DataFrame(records).to_csv(
        csv_file,
        index=False
    )


# ============================================================
# MAIN
# ============================================================
def main():

    mseed_files = sorted([
        os.path.join(INPUT_DIR, f)
        for f in os.listdir(INPUT_DIR)
        if f.endswith(".mseed")
    ])

    checkpoint = load_checkpoint()
    completed = set(checkpoint["completed"])

    print("============================================================")
    print("BUILD HDF5 NODAL ARRAY MODE")
    print("============================================================")
    print(f"Window         : {WINDOW} sec")
    print(f"Step           : {STEP} sec")
    print(f"Samples/window : {N_SAMPLES}")
    print(f"Total files    : {len(mseed_files)}")
    print("============================================================")

    success = 0
    failed = 0

    for file_path in tqdm(
        mseed_files,
        desc="Building HDF5",
        unit="file"
    ):

        if file_path in completed:
            continue

        try:
            process_file(file_path)

            checkpoint["completed"].append(file_path)
            save_checkpoint(checkpoint)

            success += 1

        except Exception as e:
            print(
                f"\nERROR {os.path.basename(file_path)}: {e}"
            )
            failed += 1

    print("\n============================================================")
    print("SELESAI BUILD HDF5")
    print("============================================================")
    print(f"Berhasil : {success}")
    print(f"Gagal    : {failed}")
    print(f"Output   : {OUTPUT_DIR}")
    print("============================================================")


if __name__ == "__main__":
    main()