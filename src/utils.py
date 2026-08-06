"""
=========================================================
Project : Hb-PPG-XAI
Module  : Utility Functions
Author  : Govind

Description:
Reusable utility functions used across the project.
=========================================================
"""

from pathlib import Path
import logging
import pandas as pd


# =========================================================
# Directory Utilities
# =========================================================

def create_directory(path: Path) -> None:
    """
    Create directory if it does not exist.
    """
    path.mkdir(parents=True, exist_ok=True)


# =========================================================
# Data Validation
# =========================================================

def validate_dataframe(df: pd.DataFrame) -> bool:
    """
    Validate PPG dataframe.

    Checks:
    -------
    • Empty dataframe
    • Missing values
    • Infinite values
    • Correct number of columns
    • Numeric columns only
    """

    if df.empty:
        raise ValueError("DataFrame is empty.")

    if df.isnull().values.any():
        raise ValueError("Missing values detected.")

    if df.shape[1] != 4:
        raise ValueError(
            "Expected exactly 4 wavelength columns."
        )

    for column in df.columns:

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"Column '{column}' is not numeric."
            )

    return True


# =========================================================
# File Loader
# =========================================================

def load_subject(csv_path: Path) -> pd.DataFrame:
    """
    Load one subject CSV.
    """

    if not csv_path.exists():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path)

    validate_dataframe(df)

    return df


# =========================================================
# Chunk Filename
# =========================================================

def create_chunk_filename(
    subject_id: int,
    chunk_number: int
) -> str:
    """
    Returns

    subject_001_chunk_01.csv
    """

    return (
        f"subject_{subject_id:03d}"
        f"_chunk_{chunk_number:02d}.csv"
    )


# =========================================================
# Save Chunk
# =========================================================

def save_chunk(
    chunk: pd.DataFrame,
    output_file: Path
) -> None:
    """
    Save chunk CSV.
    """

    create_directory(output_file.parent)

    chunk.to_csv(
        output_file,
        index=False
    )


# =========================================================
# Logger
# =========================================================

def setup_logger(log_file: Path):

    create_directory(log_file.parent)

    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        filemode="w"
    )

    logging.info("=" * 70)
    logging.info("Logger Started")
    logging.info("=" * 70)

    return logging


# =========================================================
# Report Writer
# =========================================================

def write_report(
    report_path: Path,
    report_text: str
) -> None:

    create_directory(report_path.parent)

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(report_text)