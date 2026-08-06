"""
=========================================================
Project : Hb-PPG-XAI
Module  : Merge Features
Author  : Govind
=========================================================
"""

from pathlib import Path
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parent.parent

PROCESSED_DIR = ROOT_DIR / "data" / "processed"

SPLITS = [
    "train",
    "validation",
    "test"
]


def merge_split(split_name):

    print(f"\nProcessing {split_name.upper()}")

    split_path = PROCESSED_DIR / split_name

    features = pd.read_csv(
        split_path / "feature_dataset.csv"
    )

    metadata = pd.read_csv(
        split_path / "chunk_metadata.csv"
    )

    merged = features.merge(

        metadata,

        left_on="chunk_name",

        right_on="filename",

        how="inner"

    )

    columns = [

        "subject_id",

        "split",

        "chunk_number",

        "hemoglobin",

        "blood_glucose",

        "signal_length"

    ]

    feature_columns = [

        col

        for col in merged.columns

        if col.endswith(

            (
                "_mean",
                "_median",
                "_std",
                "_variance",
                "_minimum",
                "_maximum",
                "_range",
                "_rms",
                "_iqr",
                "_skewness",
                "_kurtosis",
                "_peak_count",
                "_mean_peak_interval",
                "_std_peak_interval",
                "_signal_energy",
                "_zero_crossing_rate",
                "_pulse_width",
                "_dominant_frequency",
                "_fft_energy",
                "_spectral_centroid",
                "_spectral_entropy",
                "_band_power"
            )

        )

    ]

    final_df = merged[
        columns + feature_columns
    ]

    output = split_path / "ml_dataset.csv"

    final_df.to_csv(
        output,
        index=False
    )

    print(f"Rows : {len(final_df)}")
    print(f"Columns : {len(final_df.columns)}")

    print(f"Saved : {output}")


def main():

    print("=" * 60)

    print("Merge Feature Pipeline")

    print("=" * 60)

    for split in SPLITS:

        merge_split(split)

    print("\nCompleted Successfully")


if __name__ == "__main__":

    main()