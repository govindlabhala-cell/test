"""
==============================================
Hb-PPG Dataset Validation
Author : Shivam
==============================================
"""

from pathlib import Path
import pandas as pd
from tqdm import tqdm


# -------------------------------------------------
# Configuration
# -------------------------------------------------

DATA_PATH = Path("data/raw/data_csv")

EXPECTED_COLUMNS = [
    "660nm",
    "730nm",
    "850nm",
    "940nm"
]


# -------------------------------------------------
# Validation
# -------------------------------------------------

def validate_dataset():

    csv_files = sorted(DATA_PATH.glob("*.csv"))

    print("=" * 60)
    print("Hb-PPG Dataset Validation")
    print("=" * 60)

    print(f"Dataset Path : {DATA_PATH}")
    print(f"CSV Files    : {len(csv_files)}")
    print()

    corrupted_files = []
    row_counts = []

    for file in tqdm(csv_files):

        try:

            df = pd.read_csv(file)

            # Check columns
            if list(df.columns) != EXPECTED_COLUMNS:

                corrupted_files.append(
                    (file.name, "Invalid Columns")
                )

            row_counts.append(len(df))

        except Exception as e:

            corrupted_files.append(
                (file.name, str(e))
            )

    print("\nValidation Report")
    print("-" * 60)

    print(f"Files Checked : {len(csv_files)}")

    print(f"Corrupted     : {len(corrupted_files)}")

    print(f"Unique Length : {set(row_counts)}")

    if corrupted_files:

        print("\nCorrupted Files\n")

        for item in corrupted_files:

            print(item)

    else:

        print("\nAll files passed validation.")

    print("=" * 60)


if __name__ == "__main__":
    validate_dataset()