"""
=========================================================================
Project : Hb-PPG-XAI
Module  : XGBoost Training
Author  : Govind

Description
-----------
Train and evaluate an XGBoost Regressor for
Hemoglobin prediction.
=========================================================================
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data" / "processed"

MODEL_DIR = ROOT_DIR / "models"

REPORT_DIR = ROOT_DIR / "reports"

MODEL_DIR.mkdir(
    parents=True,
    exist_ok=True
)

REPORT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

TARGET = "hemoglobin"
# =========================================================================
# LOAD DATA
# =========================================================================

def load_dataset(split_name: str):

    dataset_path = (

        DATA_DIR /

        split_name /

        "selected_features.csv"

    )

    if not dataset_path.exists():

        raise FileNotFoundError(dataset_path)

    return pd.read_csv(dataset_path)


def load_target(split_name: str):

    dataset_path = (

        DATA_DIR /

        split_name /

        "ml_dataset.csv"

    )

    df = pd.read_csv(dataset_path)

    return df[TARGET]


# =========================================================================
# LOAD TRAIN / VALIDATION / TEST
# =========================================================================

X_train = load_dataset("train")
X_val = load_dataset("validation")
X_test = load_dataset("test")

y_train = load_target("train")
y_val = load_target("validation")
y_test = load_target("test")

print("=" * 60)
print("Datasets Loaded")
print("=" * 60)

print(f"Train      : {X_train.shape}")
print(f"Validation : {X_val.shape}")
print(f"Test       : {X_test.shape}")
# =========================================================================
# TRAIN XGBOOST
# =========================================================================

print()

print("=" * 60)
print("Training XGBoost")
print("=" * 60)

model = XGBRegressor(

    objective="reg:squarederror",

    n_estimators=500,

    learning_rate=0.05,

    max_depth=6,

    min_child_weight=3,

    subsample=0.8,

    colsample_bytree=0.8,

    reg_alpha=0.1,

    reg_lambda=1.0,

    random_state=42,

    n_jobs=-1

)

model.fit(

    X_train,

    y_train,

    eval_set=[

        (X_train, y_train),

        (X_val, y_val)

    ],

    verbose=False

)

print("Training Completed Successfully")


# =========================================================================
# PREDICTIONS
# =========================================================================

train_predictions = model.predict(

    X_train

)

validation_predictions = model.predict(

    X_val

)

test_predictions = model.predict(

    X_test

)

print("Prediction Completed")

# =========================================================================
# EVALUATION
# =========================================================================

def evaluate_model(
        y_true,
        predictions,
        dataset_name
):

    mae = mean_absolute_error(
        y_true,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions
        )
    )

    r2 = r2_score(
        y_true,
        predictions
    )

    mape = (
        np.abs(
            (y_true - predictions) / y_true
        ).mean()
    ) * 100

    print()
    print("=" * 60)
    print(dataset_name)
    print("=" * 60)
    print(f"MAE  : {mae:.4f}")
    print(f"RMSE : {rmse:.4f}")
    print(f"R²   : {r2:.4f}")
    print(f"MAPE : {mape:.2f}%")

    return {
        "Dataset": dataset_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape
    }


# =========================================================================
# MODEL EVALUATION
# =========================================================================

train_results = evaluate_model(
    y_train,
    train_predictions,
    "TRAIN"
)

validation_results = evaluate_model(
    y_val,
    validation_predictions,
    "VALIDATION"
)

test_results = evaluate_model(
    y_test,
    test_predictions,
    "TEST"
)


# =========================================================================
# SAVE MODEL
# =========================================================================

model_path = MODEL_DIR / "xgboost_model.pkl"

joblib.dump(
    model,
    model_path
)

print()
print(f"Model Saved : {model_path}")


# =========================================================================
# SAVE REPORT
# =========================================================================

results = pd.DataFrame([
    train_results,
    validation_results,
    test_results
])

report_path = REPORT_DIR / "xgboost_results.csv"

results.to_csv(
    report_path,
    index=False
)

print(f"Results Saved : {report_path}")

print()
print("=" * 60)
print("XGBoost Training Completed Successfully")
print("=" * 60)