
from pathlib import Path

import wfdb
import numpy as np


# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "mit-bih-arrhythmia-database-1.0.0"


if not DATASET_DIR.exists():
    DATASET_DIR = BASE_DIR / "datasets/ecg_samples"


def get_record_names():
    """Return MIT-BIH recording names that have header files."""
    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"MIT-BIH dataset folder not found: {DATASET_DIR}"
        )

    return sorted(
        path.stem
        for path in DATASET_DIR.glob("*.hea")
        if (DATASET_DIR / f"{path.stem}.dat").exists()
    )


def inspect_record(record_name, duration_seconds=10):
    """
    Load an ECG recording and its beat annotations.

    Returns signal samples, sampling frequency, channel names,
    and annotation details for use by the WellSpan web interface.
    """
    available_records = get_record_names()

    if record_name not in available_records:
        raise ValueError(
            f"Recording '{record_name}' is unavailable. "
            f"Found {len(available_records)} recordings."
        )

    record_path = str(DATASET_DIR / record_name)

    record = wfdb.rdrecord(record_path)
    annotations = wfdb.rdann(record_path, "atr")

    if record.p_signal is None or len(record.p_signal) == 0:
        raise ValueError(f"No ECG signal found in record {record_name}.")

    sampling_frequency = float(record.fs)
    sample_count = min(
        len(record.p_signal),
        int(duration_seconds * sampling_frequency),
    )

    signal = record.p_signal[:sample_count, 0]
    end_time = sample_count / sampling_frequency

    annotation_details = []

    for sample, symbol in zip(annotations.sample, annotations.symbol):
        if sample >= sample_count:
            break

        annotation_details.append({
            "time_seconds": round(float(sample / sampling_frequency), 3),
            "sample": int(sample),
            "symbol": symbol,
        })

    return {
        "record_name": record_name,
        "sampling_frequency": sampling_frequency,
        "channel_names": record.sig_name,
        "units": record.units,
        "duration_seconds": round(end_time, 3),
        "signal": np.asarray(signal, dtype=float),
        "annotations": annotation_details,
    }


if __name__ == "__main__":
    records = get_record_names()
    print(f"MIT-BIH recordings found: {len(records)}")
    print("First 10 recordings:", records[:10])

    if records:
        result = inspect_record(records[0])

        print(f"\nRecording: {result['record_name']}")
        print(f"Sampling frequency: {result['sampling_frequency']} Hz")
        print(f"Channels: {result['channel_names']}")
        print(f"Annotations in displayed interval: {len(result['annotations'])}")
