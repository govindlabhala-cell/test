"""
=========================================================================
Project : Hb-PPG-XAI
Module  : Professional Preprocessing Pipeline
Author  : Shivam

Description
-----------
Preprocesses chunked PPG signals by applying:

1. Validation
2. Detrending
3. Butterworth Band-pass Filter
4. Z-score Normalization
5. Signal Quality Check

=========================================================================
"""

from pathlib import Path
from datetime import datetime
import logging
import time

import numpy as np
import pandas as pd

from scipy.signal import butter
from scipy.signal import filtfilt
from scipy.signal import detrend

from tqdm import tqdm


# =========================================================================
# CONFIGURATION
# =========================================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SAMPLING_RATE = 200

LOWCUT = 0.5

HIGHCUT = 8.0

FILTER_ORDER = 4


SPLITS = [

    "train",

    "validation",

    "test"

]


LOG_FILE = REPORT_DIR / "preprocessing.log"

logging.basicConfig(

    filename=LOG_FILE,

    level=logging.INFO,

    format="%(asctime)s | %(levelname)s | %(message)s",

    filemode="w"

)

LOGGER = logging.getLogger(__name__)


# =========================================================================
# HEADER
# =========================================================================

def print_header():

    print("=" * 70)

    print("Hb-PPG Professional Preprocessing Pipeline")

    print("=" * 70)

    print(f"Started : {datetime.now()}")

    print("=" * 70)

# =========================================================================
# VALIDATION
# =========================================================================

def validate_signal(signal: pd.DataFrame):
    """
    Validate one PPG chunk.
    """

    if signal.empty:
        raise ValueError("Empty dataframe.")

    if signal.shape[1] != 4:
        raise ValueError("Expected 4 wavelength columns.")

    if signal.isnull().values.any():
        raise ValueError("Missing values detected.")

    if np.isinf(signal.values).any():
        raise ValueError("Infinite values detected.")

    return True


# =========================================================================
# BUTTERWORTH FILTER
# =========================================================================

def butter_bandpass():

    nyquist = 0.5 * SAMPLING_RATE

    low = LOWCUT / nyquist

    high = HIGHCUT / nyquist

    b, a = butter(

        FILTER_ORDER,

        [low, high],

        btype="band"

    )

    return b, a


# =========================================================================
# DETREND SIGNAL
# =========================================================================

def detrend_signal(signal: np.ndarray):

    return detrend(signal)


# =========================================================================
# BANDPASS FILTER
# =========================================================================

def bandpass_filter(signal: np.ndarray):

    b, a = butter_bandpass()

    filtered = filtfilt(

        b,

        a,

        signal

    )

    return filtered


# =========================================================================
# Z-SCORE NORMALIZATION
# =========================================================================

def normalize_signal(signal: np.ndarray):

    mean = np.mean(signal)

    std = np.std(signal)

    if std == 0:

        return signal

    normalized = (

        signal - mean

    ) / std

    return normalized


# =========================================================================
# SIGNAL QUALITY CHECK
# =========================================================================

def signal_quality(signal: np.ndarray):

    if np.isnan(signal).any():

        return False

    if np.isinf(signal).any():

        return False

    if np.std(signal) < 1e-6:

        return False

    return True


# =========================================================================
# PREPROCESS ONE CHANNEL
# =========================================================================

def preprocess_channel(signal: np.ndarray):

    signal = detrend_signal(signal)

    signal = bandpass_filter(signal)

    signal = normalize_signal(signal)

    return signal
# =========================================================================
# PROCESS ONE CHUNK
# =========================================================================

def process_chunk(chunk_file: Path):
    """
    Load, preprocess and validate one chunk.
    """

    signal = pd.read_csv(chunk_file)

    validate_signal(signal)

    processed = pd.DataFrame()

    for column in signal.columns:

        channel = signal[column].values

        channel = preprocess_channel(channel)

        if not signal_quality(channel):

            raise ValueError(
                f"Poor signal quality : {column}"
            )

        processed[column] = channel

    return processed


# =========================================================================
# PROCESS DATASET
# =========================================================================

def process_dataset(split_name: str):

    input_directory = (
        PROCESSED_DIR /
        split_name /
        "chunks"
    )

    output_directory = (
        PROCESSED_DIR /
        split_name /
        "clean_chunks"
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    chunk_files = sorted(
        input_directory.glob("*.csv")
    )

    metadata = []

    failed = 0

    start = time.time()

    for chunk_file in tqdm(

            chunk_files,

            desc=split_name.upper()

    ):

        try:

            clean_signal = process_chunk(
                chunk_file
            )

            output_file = (
                output_directory /
                chunk_file.name
            )

            clean_signal.to_csv(

                output_file,

                index=False

            )

            metadata.append({

                "chunk_name":
                    chunk_file.name,

                "rows":
                    len(clean_signal),

                "columns":
                    clean_signal.shape[1],

                "status":
                    "Success"

            })

        except Exception as error:

            LOGGER.error(

                f"{chunk_file.name} : {error}"

            )

            metadata.append({

                "chunk_name":
                    chunk_file.name,

                "rows":
                    0,

                "columns":
                    0,

                "status":
                    "Failed"

            })

            failed += 1

    metadata = pd.DataFrame(metadata)

    metadata.to_csv(

        PROCESSED_DIR /
        split_name /
        "clean_chunk_metadata.csv",

        index=False

    )

    elapsed = time.time() - start

    return (

        len(chunk_files),

        failed,

        elapsed

    )
# =========================================================================
# GENERATE REPORT
# =========================================================================

def generate_report(
        split_name: str,
        total_chunks: int,
        failed_chunks: int,
        execution_time: float
):

    report = []

    report.append("=" * 70)
    report.append("Hb-PPG Preprocessing Report")
    report.append("=" * 70)

    report.append(
        f"Dataset          : {split_name}"
    )

    report.append(
        f"Total Chunks     : {total_chunks}"
    )

    report.append(
        f"Successful       : {total_chunks - failed_chunks}"
    )

    report.append(
        f"Failed           : {failed_chunks}"
    )

    report.append(
        f"Execution Time   : {execution_time:.2f} sec"
    )

    report.append(
        f"Generated On     : {datetime.now()}"
    )

    report.append("=" * 70)

    report_path = (
        PROCESSED_DIR /
        split_name /
        "preprocessing_report.txt"
    )

    with open(
            report_path,
            "w",
            encoding="utf-8"
    ) as file:

        file.write(
            "\n".join(report)
        )

    LOGGER.info(
        f"{split_name} report generated."
    )


# =========================================================================
# MAIN
# =========================================================================

def main():

    print_header()

    pipeline_start = time.time()

    LOGGER.info("=" * 70)
    LOGGER.info("Preprocessing Pipeline Started")
    LOGGER.info("=" * 70)

    for split_name in SPLITS:

        print()

        print("-" * 70)

        print(
            f"Processing {split_name.upper()} Dataset"
        )

        print("-" * 70)

        total_chunks, failed_chunks, execution_time = process_dataset(
            split_name
        )

        generate_report(
            split_name,
            total_chunks,
            failed_chunks,
            execution_time
        )

        print(
            f"{split_name.upper()} | "
            f"Chunks : {total_chunks} | "
            f"Failed : {failed_chunks}"
        )

    total_time = time.time() - pipeline_start

    LOGGER.info("=" * 70)
    LOGGER.info("Preprocessing Pipeline Finished")
    LOGGER.info(
        f"Total Time : {total_time:.2f} sec"
    )
    LOGGER.info("=" * 70)

    print()

    print("=" * 70)
    print("Preprocessing Completed Successfully")
    print("=" * 70)
    print(
        f"Total Execution Time : {total_time:.2f} sec"
    )
    print(
        f"Log File : {LOG_FILE}"
    )
    print("=" * 70)


# =========================================================================
# ENTRY POINT
# =========================================================================

if __name__ == "__main__":

    main()