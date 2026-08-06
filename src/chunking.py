# BLOCK 1

"""
=========================================================================
Hb-PPG-XAI
Professional Chunking Pipeline
Author : Govind
=========================================================================
"""

from pathlib import Path
from datetime import datetime
import logging
import time

import numpy as np
import pandas as pd
from tqdm import tqdm

# =========================================================================
# CONFIGURATION
# =========================================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

RAW_DATA_DIR = ROOT_DIR / "data" / "raw" / "data_csv"

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

REPORT_DIR = ROOT_DIR / "reports"

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

NUMBER_OF_CHUNKS = 6

SPLITS = {

    "train":
        PROCESSED_DIR /
        "train" /
        "train_metadata.csv",

    "validation":
        PROCESSED_DIR /
        "validation" /
        "validation_metadata.csv",

    "test":
        PROCESSED_DIR /
        "test" /
        "test_metadata.csv"

}

LOG_FILE = REPORT_DIR / "chunking.log"

logging.basicConfig(

    filename=LOG_FILE,

    level=logging.INFO,

    format="%(asctime)s | %(levelname)s | %(message)s",

    filemode="w"

)

LOGGER = logging.getLogger(__name__)


# =========================================================================
# PRINT HEADER
# =========================================================================

def print_header():

    print("=" * 70)

    print("Hb-PPG Professional Chunking Pipeline")

    print("=" * 70)

    print(f"Started : {datetime.now()}")

    print(f"Dataset : {RAW_DATA_DIR}")

    print(f"Output  : {PROCESSED_DIR}")

    print("=" * 70)


# =========================================================================
# DIRECTORY
# =========================================================================

def create_directory(path: Path):

    path.mkdir(

        parents=True,

        exist_ok=True

    )


# =========================================================================
# VALIDATION
# =========================================================================

def validate_signal(signal: pd.DataFrame):

    if signal.empty:

        raise ValueError(
            "Signal is empty."
        )

    if signal.shape[1] != 4:

        raise ValueError(
            "Signal must contain exactly 4 wavelength columns."
        )

    if signal.isnull().values.any():

        raise ValueError(
            "Missing values detected."
        )

    if np.isinf(signal.values).any():

        raise ValueError(
            "Infinite values detected."
        )

    for column in signal.columns:

        if not pd.api.types.is_numeric_dtype(
                signal[column]):

            raise TypeError(
                f"{column} is not numeric."
            )

    return True


# =========================================================================
# SUBJECT LOADER
# =========================================================================

def load_subject(subject_id: int):

    csv_file = RAW_DATA_DIR / f"{subject_id}.csv"

    if not csv_file.exists():

        raise FileNotFoundError(csv_file)

    signal = pd.read_csv(csv_file)

    validate_signal(signal)

    return signal


# =========================================================================
# SIGNAL CHUNKING
# =========================================================================

def split_signal(

        signal: pd.DataFrame,

        num_chunks: int = NUMBER_OF_CHUNKS

):

    validate_signal(signal)

    total_samples = len(signal)

    chunk_size = total_samples // num_chunks

    chunks = []

    for chunk_id in range(num_chunks):

        start = chunk_id * chunk_size

        if chunk_id == num_chunks - 1:

            end = total_samples

        else:

            end = (chunk_id + 1) * chunk_size

        chunk = signal.iloc[start:end].copy()

        chunks.append({

            "chunk_number": chunk_id + 1,

            "start_sample": start,

            "end_sample": end - 1,

            "num_samples": len(chunk),

            "data": chunk

        })

    return chunks


# =========================================================================
# SAVE CHUNK
# =========================================================================

def save_chunk(
        chunk: pd.DataFrame,
        output_file: Path
):

    create_directory(
        output_file.parent
    )

    chunk.to_csv(
        output_file,
        index=False
    )


# =========================================================================
# CREATE CHUNK FILENAME
# =========================================================================

def create_chunk_filename(
        subject_id: int,
        chunk_number: int
):

    return (
        f"subject_{subject_id:03d}"
        f"_chunk_{chunk_number:02d}.csv"
    )


# =========================================================================
# PROCESS DATASET
# =========================================================================

def process_dataset(
        split_name: str,
        metadata_path: Path
):

    LOGGER.info("=" * 70)
    LOGGER.info(f"Processing {split_name.upper()}")

    metadata = pd.read_csv(
        metadata_path
    )

    output_directory = (
        PROCESSED_DIR /
        split_name /
        "chunks"
    )

    create_directory(
        output_directory
    )

    chunk_metadata = []

    total_subjects = 0

    total_chunks = 0

    failed_subjects = 0

    start_time = time.time()

    for _, row in tqdm(

            metadata.iterrows(),

            total=len(metadata),

            desc=split_name.upper()

    ):

        subject_id = int(
            row["subject_id"]
        )

        try:

            signal = load_subject(
                subject_id
            )

            chunks = split_signal(
                signal
            )

            total_subjects += 1

        except Exception as error:

            LOGGER.error(

                f"Subject {subject_id} : {error}"

            )

            failed_subjects += 1

            continue

        for chunk in chunks:

            filename = create_chunk_filename(

                subject_id,

                chunk["chunk_number"]

            )

            output_file = (

                output_directory /

                filename

            )

            save_chunk(

                chunk["data"],

                output_file

            )

            total_chunks += 1

            chunk_metadata.append({

                "subject_id": subject_id,

                "split": split_name,

                "chunk_number": chunk["chunk_number"],

                "filename": filename,

                "start_sample": chunk["start_sample"],

                "end_sample": chunk["end_sample"],

                "num_samples": chunk["num_samples"],

                "hemoglobin": row["hemoglobin"],

                "blood_glucose": row["blood_glucose"],

                "signal_length": row["signal_length"]

            })

    execution_time = time.time() - start_time

    return (

        chunk_metadata,

        total_subjects,

        total_chunks,

        failed_subjects,

        execution_time

    )
# =========================================================================
# SAVE CHUNK METADATA
# =========================================================================

def save_chunk_metadata(
        split_name: str,
        chunk_metadata: list
):

    metadata_df = pd.DataFrame(
        chunk_metadata
    )

    output_file = (
        PROCESSED_DIR /
        split_name /
        "chunk_metadata.csv"
    )

    metadata_df.to_csv(
        output_file,
        index=False
    )

    LOGGER.info(
        f"Metadata Saved : {output_file}"
    )

    return metadata_df


# =========================================================================
# GENERATE REPORT
# =========================================================================

def generate_report(
        split_name: str,
        total_subjects: int,
        total_chunks: int,
        failed_subjects: int,
        execution_time: float
):

    report = []

    report.append("=" * 70)
    report.append("Hb-PPG Chunking Report")
    report.append("=" * 70)

    report.append(
        f"Dataset            : {split_name}"
    )

    report.append(
        f"Subjects Processed : {total_subjects}"
    )

    report.append(
        f"Chunks Created     : {total_chunks}"
    )

    report.append(
        f"Failed Subjects    : {failed_subjects}"
    )

    report.append(
        f"Execution Time     : {execution_time:.2f} sec"
    )

    report.append(
        f"Generated On       : {datetime.now()}"
    )

    report.append("=" * 70)

    report_path = (
        PROCESSED_DIR /
        split_name /
        "chunking_report.txt"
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
        f"Report Saved : {report_path}"
    )


# =========================================================================
# RUN ONE DATASET
# =========================================================================

def run_split(
        split_name: str,
        metadata_path: Path
):

    (

        chunk_metadata,

        total_subjects,

        total_chunks,

        failed_subjects,

        execution_time

    ) = process_dataset(

        split_name,

        metadata_path

    )

    save_chunk_metadata(

        split_name,

        chunk_metadata

    )

    generate_report(

        split_name,

        total_subjects,

        total_chunks,

        failed_subjects,

        execution_time

    )

    print(

        f"{split_name.upper()} "

        f"| Subjects : {total_subjects} "

        f"| Chunks : {total_chunks}"

    )

    LOGGER.info(

        f"{split_name.upper()} Completed"

    )
# =========================================================================
# MAIN
# =========================================================================

def main():

    print_header()

    pipeline_start = time.time()

    LOGGER.info("=" * 70)
    LOGGER.info("Chunking Pipeline Started")
    LOGGER.info("=" * 70)

    for split_name, metadata_path in SPLITS.items():

        print()

        print("-" * 70)

        print(
            f"Processing {split_name.upper()} Dataset"
        )

        print("-" * 70)

        if not metadata_path.exists():

            LOGGER.error(
                f"Metadata file not found : {metadata_path}"
            )

            print(
                f"Missing : {metadata_path}"
            )

            continue

        run_split(

            split_name,

            metadata_path

        )

    total_time = time.time() - pipeline_start

    LOGGER.info("=" * 70)
    LOGGER.info("Chunking Pipeline Finished")
    LOGGER.info(
        f"Total Time : {total_time:.2f} sec"
    )
    LOGGER.info("=" * 70)

    print()

    print("=" * 70)

    print("Chunking Completed Successfully")

    print("=" * 70)

    print(
        f"Execution Time : {total_time:.2f} sec"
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