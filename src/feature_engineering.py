"""
=========================================================================
Project : Hb-PPG-XAI
Module  : Professional Feature Engineering Pipeline
Author  : Govind

Description
-----------
Extract handcrafted features from cleaned PPG chunks.

Features
--------
Statistical Features
Time Domain Features
Frequency Domain Features

=========================================================================
"""

from pathlib import Path
from datetime import datetime
import logging
import time

import numpy as np
import pandas as pd

from scipy.stats import skew
from scipy.stats import kurtosis
from scipy.signal import find_peaks

from scipy.fft import rfft
from scipy.fft import rfftfreq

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

SPLITS = [

    "train",

    "validation",

    "test"

]

WAVELENGTHS = [

    "660",

    "730",

    "850",

    "940"

]

LOG_FILE = REPORT_DIR / "feature_engineering.log"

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

    print("Hb-PPG Professional Feature Engineering Pipeline")

    print("=" * 70)

    print(f"Started : {datetime.now()}")

    print("=" * 70)


# =========================================================================
# VALIDATION
# =========================================================================

def validate_signal(signal: pd.DataFrame):

    if signal.empty:

        raise ValueError(
            "Empty dataframe."
        )

    if signal.shape[1] != 4:

        raise ValueError(
            "Expected exactly 4 wavelength columns."
        )

    if signal.isnull().values.any():

        raise ValueError(
            "Missing values detected."
        )

    if np.isinf(signal.values).any():

        raise ValueError(
            "Infinite values detected."
        )

    return True


# =========================================================================
# LOAD CLEAN CHUNK
# =========================================================================

def load_chunk(chunk_path: Path):

    if not chunk_path.exists():

        raise FileNotFoundError(chunk_path)

    signal = pd.read_csv(chunk_path)

    validate_signal(signal)

    return signal
# =========================================================================
# STATISTICAL FEATURES
# =========================================================================

def statistical_features(signal: np.ndarray):

    features = {}

    features["mean"] = np.mean(signal)

    features["median"] = np.median(signal)

    features["std"] = np.std(signal)

    features["variance"] = np.var(signal)

    features["minimum"] = np.min(signal)

    features["maximum"] = np.max(signal)

    features["range"] = (
        np.max(signal) -
        np.min(signal)
    )

    features["rms"] = np.sqrt(
        np.mean(signal ** 2)
    )

    features["iqr"] = (
        np.percentile(signal, 75) -
        np.percentile(signal, 25)
    )

    features["skewness"] = skew(signal)

    features["kurtosis"] = kurtosis(signal)

    return features


# =========================================================================
# TIME DOMAIN FEATURES
# =========================================================================

def time_domain_features(signal: np.ndarray):

    features = {}

    peaks, _ = find_peaks(

        signal,

        distance=20

    )

    features["peak_count"] = len(peaks)

    if len(peaks) > 1:

        intervals = np.diff(peaks)

        features["mean_peak_interval"] = np.mean(
            intervals
        )

        features["std_peak_interval"] = np.std(
            intervals
        )

    else:

        features["mean_peak_interval"] = 0

        features["std_peak_interval"] = 0

    features["signal_energy"] = np.sum(

        signal ** 2

    )

    zero_crossings = np.where(

        np.diff(

            np.sign(signal)

        )

    )[0]

    features["zero_crossing_rate"] = len(

        zero_crossings

    )

    features["pulse_width"] = (

        np.mean(intervals)

        if len(peaks) > 1

        else 0

    )

    return features
# =========================================================================
# FREQUENCY DOMAIN FEATURES
# =========================================================================

def frequency_domain_features(signal: np.ndarray):

    features = {}

    fft_values = np.abs(

        rfft(signal)

    )

    frequencies = rfftfreq(

        len(signal),

        d=1 / SAMPLING_RATE

    )

    dominant_index = np.argmax(

        fft_values

    )

    features["dominant_frequency"] = (

        frequencies[dominant_index]

    )

    features["fft_energy"] = np.sum(

        fft_values ** 2

    )

    spectral_sum = np.sum(

        fft_values

    )

    if spectral_sum == 0:

        features["spectral_centroid"] = 0

    else:

        features["spectral_centroid"] = np.sum(

            frequencies * fft_values

        ) / spectral_sum

    probability = fft_values / (

        np.sum(fft_values) + 1e-12

    )

    features["spectral_entropy"] = -np.sum(

        probability *

        np.log2(

            probability + 1e-12

        )

    )

    mask = (

        (frequencies >= 0.5) &

        (frequencies <= 8)

    )

    features["band_power"] = np.sum(

        fft_values[mask] ** 2

    )

    return features


# =========================================================================
# EXTRACT FEATURES FROM ONE WAVELENGTH
# =========================================================================

def extract_channel_features(

        signal: np.ndarray

):

    features = {}

    features.update(

        statistical_features(signal)

    )

    features.update(

        time_domain_features(signal)

    )

    features.update(

        frequency_domain_features(signal)

    )

    return features


# =========================================================================
# EXTRACT FEATURES FROM ONE CHUNK
# =========================================================================

def extract_chunk_features(

        chunk: pd.DataFrame

):

    feature_vector = {}

    for column in chunk.columns:

        channel_features = extract_channel_features(

            chunk[column].values

        )

        prefix = str(column)

        for key, value in channel_features.items():

            feature_vector[

                f"{prefix}_{key}"

            ] = value

    return feature_vector
# =========================================================================
# PROCESS ONE FEATURE FILE
# =========================================================================

def process_chunk(chunk_path: Path):

    chunk = load_chunk(

        chunk_path

    )

    feature_vector = extract_chunk_features(

        chunk

    )

    feature_vector["chunk_name"] = (

        chunk_path.name

    )

    return feature_vector


# =========================================================================
# PROCESS DATASET
# =========================================================================

def process_dataset(

        split_name: str

):

    input_directory = (

        PROCESSED_DIR /

        split_name /

        "clean_chunks"

    )

    output_dataset = (

        PROCESSED_DIR /

        split_name /

        "feature_dataset.csv"

    )

    metadata_output = (

        PROCESSED_DIR /

        split_name /

        "feature_metadata.csv"

    )

    chunk_files = sorted(

        input_directory.glob("*.csv")

    )

    features = []

    metadata = []

    failed = 0

    start = time.time()

    for chunk_file in tqdm(

            chunk_files,

            desc=split_name.upper()

    ):

        try:

            feature_vector = process_chunk(

                chunk_file

            )

            features.append(

                feature_vector

            )

            metadata.append({

                "chunk_name":

                    chunk_file.name,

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

                "status":

                    "Failed"

            })

            failed += 1

    feature_dataset = pd.DataFrame(

        features

    )

    feature_dataset.to_csv(

        output_dataset,

        index=False

    )

    feature_metadata = pd.DataFrame(

        metadata

    )

    feature_metadata.to_csv(

        metadata_output,

        index=False

    )

    execution_time = (

        time.time() -

        start

    )

    return (

        len(chunk_files),

        failed,

        execution_time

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
    report.append("Hb-PPG Feature Engineering Report")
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

        "feature_report.txt"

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
# RUN ONE DATASET
# =========================================================================

def run_split(

        split_name: str

):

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

        f"{split_name.upper()} "

        f"| Chunks : {total_chunks} "

        f"| Failed : {failed_chunks}"

    )

    LOGGER.info(

        f"{split_name.upper()} Completed"

    )
# =========================================================================
# MAIN
# =========================================================================

# =========================================================================
# MAIN
# =========================================================================

def main():

    print_header()

    pipeline_start = time.time()

    LOGGER.info("=" * 70)
    LOGGER.info("Feature Engineering Pipeline Started")
    LOGGER.info("=" * 70)

    for split_name in SPLITS:

        print()

        print("-" * 70)

        print(f"Processing {split_name.upper()} Dataset")

        print("-" * 70)

        run_split(split_name)

    total_time = time.time() - pipeline_start

    LOGGER.info("=" * 70)
    LOGGER.info("Feature Engineering Pipeline Finished")
    LOGGER.info("=" * 70)

    print()

    print("=" * 70)
    print("Feature Engineering Completed Successfully")
    print("=" * 70)

    print(f"Execution Time : {total_time:.2f} sec")

    print(f"Log File : {LOG_FILE}")

    print("=" * 70)

# =========================================================================
# ENTRY POINT
# =========================================================================

if __name__ == "__main__":

    main()