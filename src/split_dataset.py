"""
=========================================================
Hb-PPG Dataset Split
Author  : Govind
Project : Hb-PPG XAI
=========================================================
"""

from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# --------------------------------------------------------
# Configuration
# --------------------------------------------------------

METADATA_PATH = Path("data/raw/metadata.csv")

OUTPUT_PATH = Path("data/processed")

TRAIN_PATH = OUTPUT_PATH / "train"
VAL_PATH = OUTPUT_PATH / "validation"
TEST_PATH = OUTPUT_PATH / "test"

RANDOM_STATE = 42


# --------------------------------------------------------
# Create Folders
# --------------------------------------------------------

TRAIN_PATH.mkdir(parents=True, exist_ok=True)
VAL_PATH.mkdir(parents=True, exist_ok=True)
TEST_PATH.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------------
# Load Metadata
# --------------------------------------------------------

metadata = pd.read_csv(METADATA_PATH)

print("=" * 60)
print("Hb-PPG Subject Split")
print("=" * 60)

print(f"Total Subjects : {len(metadata)}")


# --------------------------------------------------------
# Train / Test Split
# --------------------------------------------------------

train_df, temp_df = train_test_split(
    metadata,
    test_size=0.30,
    random_state=RANDOM_STATE,
    shuffle=True
)


val_df, test_df = train_test_split(
    temp_df,
    test_size=0.50,
    random_state=RANDOM_STATE,
    shuffle=True
)


# --------------------------------------------------------
# Save
# --------------------------------------------------------

train_df.to_csv(TRAIN_PATH / "train_metadata.csv", index=False)

val_df.to_csv(VAL_PATH / "validation_metadata.csv", index=False)

test_df.to_csv(TEST_PATH / "test_metadata.csv", index=False)


# --------------------------------------------------------
# Report
# --------------------------------------------------------

print("\nDataset Split Completed\n")

print(f"Training Subjects   : {len(train_df)}")

print(f"Validation Subjects : {len(val_df)}")

print(f"Testing Subjects    : {len(test_df)}")

print("\nSaved Successfully!")

print("=" * 60)