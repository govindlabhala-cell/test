"""
=========================================================
Project : Hb-PPG-XAI
Module  : Feature Selection
Author  : Govind
=========================================================
"""

from pathlib import Path

import pandas as pd
import numpy as np

from sklearn.feature_selection import VarianceThreshold
from sklearn.feature_selection import mutual_info_regression

from sklearn.ensemble import RandomForestRegressor


ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"

TARGET = "hemoglobin"

SPLITS = [
    "train",
    "validation",
    "test"
]
# =========================================================================
# LOAD DATASET
# =========================================================================

def load_dataset(split_name: str):

    dataset_path = (

        DATA_DIR /

        split_name /

        "ml_dataset.csv"

    )

    if not dataset_path.exists():

        raise FileNotFoundError(

            dataset_path

        )

    df = pd.read_csv(

        dataset_path

    )

    print(

        f"{split_name.upper()} Dataset Loaded"

    )

    print(

        f"Shape : {df.shape}"

    )

    return df


# =========================================================================
# SPLIT FEATURES & TARGET
# =========================================================================

def split_features_target(df):

    drop_columns = [

        "subject_id",

        "split",

        "chunk_number",

        "blood_glucose",

        "signal_length"

    ]

    X = df.drop(

        columns=drop_columns + [TARGET]

    )

    y = df[TARGET]

    print(

        f"Features : {X.shape[1]}"

    )

    print(

        f"Samples : {len(X)}"

    )

    return X, y


# =========================================================================
# REMOVE CONSTANT FEATURES
# =========================================================================

def remove_constant_features(X):

    selector = VarianceThreshold(

        threshold=0

    )

    selector.fit(X)

    selected_columns = X.columns[

        selector.get_support()

    ]

    X = X[selected_columns]

    print(

        f"After Constant Removal : {X.shape[1]}"

    )

    return X


# =========================================================================
# CORRELATION MATRIX
# =========================================================================

def correlation_matrix(X):

    corr = X.corr().abs()

    return corr
# =========================================================================
# REMOVE HIGHLY CORRELATED FEATURES
# =========================================================================

def remove_correlated_features(

        X,

        threshold=0.95

):

    corr = correlation_matrix(

        X

    )

    upper = corr.where(

        np.triu(

            np.ones(corr.shape),

            k=1

        ).astype(bool)

    )

    drop_columns = [

        column

        for column in upper.columns

        if any(

            upper[column] > threshold

        )

    ]

    X = X.drop(

        columns=drop_columns

    )

    print(

        f"After Correlation Removal : {X.shape[1]}"

    )

    return X, drop_columns


# =========================================================================
# MUTUAL INFORMATION
# =========================================================================

def mutual_information_selection(

        X,

        y

):

    scores = mutual_info_regression(

        X,

        y,

        random_state=42

    )

    mi = pd.DataFrame({

        "Feature": X.columns,

        "MI Score": scores

    })

    mi = mi.sort_values(

        by="MI Score",

        ascending=False

    )

    return mi


# =========================================================================
# RANDOM FOREST IMPORTANCE
# =========================================================================

def random_forest_importance(

        X,

        y

):

    model = RandomForestRegressor(

        n_estimators=300,

        random_state=42,

        n_jobs=-1

    )

    model.fit(

        X,

        y

    )

    importance = pd.DataFrame({

        "Feature": X.columns,

        "Importance": model.feature_importances_

    })

    importance = importance.sort_values(

        by="Importance",

        ascending=False

    )

    return importance


# =========================================================================
# SELECT TOP FEATURES
# =========================================================================

def select_top_features(

        importance,

        top_k=40

):

    return importance.head(

        top_k

    )["Feature"].tolist()
# =========================================================================
# SAVE RESULTS
# =========================================================================

def save_results(

        split_name,

        X,

        mi_scores,

        rf_importance,

        removed_features,

        selected_features

):

    output_dir = (

        DATA_DIR /

        split_name

    )

    # Selected Dataset
    selected_dataset = X[

        selected_features

    ]

    selected_dataset.to_csv(

        output_dir /

        "selected_features.csv",

        index=False

    )

    # Mutual Information
    mi_scores.to_csv(

        output_dir /

        "mutual_information.csv",

        index=False

    )

    # Random Forest Importance
    rf_importance.to_csv(

        output_dir /

        "feature_importance.csv",

        index=False

    )

    # Correlation Matrix
    X.corr().to_csv(

        output_dir /

        "correlation_matrix.csv"

    )

    # Removed Features
    pd.DataFrame({

        "Removed Features":

            removed_features

    }).to_csv(

        output_dir /

        "removed_features.csv",

        index=False

    )

    # Selected Feature Names
    pd.DataFrame({

        "Selected Features":

            selected_features

    }).to_csv(

        output_dir /

        "selected_feature_names.csv",

        index=False

    )

    print(

        f"{split_name.upper()} Results Saved"

    )


# =========================================================================
# PROCESS ONE SPLIT
# =========================================================================

# =========================================================================
# PROCESS TRAIN
# =========================================================================

def process_train():

    print("\n" + "=" * 60)
    print("Processing TRAIN")
    print("=" * 60)

    df = load_dataset("train")

    X, y = split_features_target(df)

    X = remove_constant_features(X)

    X, removed = remove_correlated_features(X)

    mi = mutual_information_selection(X, y)

    rf = random_forest_importance(X, y)

    selected = select_top_features(
        rf,
        top_k=40
    )

    save_results(
        "train",
        X,
        mi,
        rf,
        removed,
        selected
    )

    return selected
# =========================================================================
# APPLY TRAIN FEATURES
# =========================================================================

def apply_selected_features(

        split_name,

        selected_features

):

    print("\n" + "=" * 60)

    print(f"Processing {split_name.upper()}")

    print("=" * 60)

    df = load_dataset(split_name)

    X, y = split_features_target(df)

    X = X[selected_features]

    output_dir = DATA_DIR / split_name

    X.to_csv(

        output_dir / "selected_features.csv",

        index=False

    )

    print(

        f"{split_name.upper()} Saved"

    )
# =========================================================================
# MAIN
# =========================================================================

def main():

    print("=" * 70)

    print("Hb-PPG Feature Selection Pipeline")

    print("=" * 70)

    selected_features = process_train()

    apply_selected_features(

        "validation",

        selected_features

    )

    apply_selected_features(

        "test",

        selected_features

    )

    print()

    print("=" * 70)

    print("Feature Selection Completed Successfully")

    print("=" * 70)


if __name__ == "__main__":

    main()