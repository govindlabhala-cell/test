"""
=========================================================
Hb-PPG Metadata Processing
Author  : Govind
Project : Hb-PPG XAI
=========================================================
"""

from pathlib import Path
import pandas as pd

# --------------------------------------------------------
# Configuration
# --------------------------------------------------------

EXCEL_PATH = Path("data/raw/subject information.xlsx")
CSV_PATH = Path("data/raw/data_csv")


# --------------------------------------------------------
# Load Metadata
# --------------------------------------------------------

def load_metadata():

    print("=" * 60)
    print("Loading Subject Information")
    print("=" * 60)

    df = pd.read_excel(EXCEL_PATH)

    print(f"Subjects Found : {len(df)}")
    print(f"Columns Found  : {len(df.columns)}")

    print("\nColumns\n")
    print(df.columns.tolist())

    return df


# --------------------------------------------------------
# Verify CSV files
# --------------------------------------------------------

def verify_subject_files(df):

    print("\n")
    print("=" * 60)
    print("Checking Subject Files")
    print("=" * 60)

    missing = []

    for subject_id in df.iloc[:, 0]:

        csv_file = CSV_PATH / f"{subject_id}.csv"

        if not csv_file.exists():

            missing.append(subject_id)

    print(f"CSV Files Found : {len(df)-len(missing)}")
    print(f"Missing Files   : {len(missing)}")

    if missing:

        print("\nMissing Subject IDs")

        print(missing)


# --------------------------------------------------------
# Missing Values
# --------------------------------------------------------

def missing_values(df):

    print("\n")
    print("=" * 60)
    print("Missing Values")
    print("=" * 60)

    print(df.isnull().sum())


# --------------------------------------------------------
# Clean Metadata
# --------------------------------------------------------

def clean_metadata(df):

    df = df.rename(columns={
        "ID": "subject_id",
        "Gender": "gender",
        "Age (year)": "age",
        "Height (cm)": "height_cm",
        "Weight (kg)": "weight_kg",
        "Hemoglobin (g/L)": "hemoglobin",
        "Blood glucose (mmol/L)": "blood_glucose",
        "SBP (mmHg)": "sbp",
        "DBP (mmHg)": "dbp",
        "Signal length (second)": "signal_length"
    })

    output_path = "data/raw/metadata.csv"

    df.to_csv(output_path, index=False)

    print("\nMetadata saved successfully.")
    print(f"Location : {output_path}")

    return df


# --------------------------------------------------------
# Main
# --------------------------------------------------------

if __name__ == "__main__":

    metadata = load_metadata()

    verify_subject_files(metadata)

    missing_values(metadata)

    metadata = clean_metadata(metadata)